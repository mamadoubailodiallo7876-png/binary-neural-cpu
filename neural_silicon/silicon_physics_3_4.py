#!/usr/bin/env python3
"""
Silicon 3/4 Physical Modeling Engine (100% Python stdlib — zero external deps):
  1. Maps all 6 trained multiplier-free INT8 neural blocks (FA_I8, BW_I8, MX_I8,
     DFF_I8, BR_I8, DEC_I8) onto a differential 1T1R HfO2 ReRAM Crossbar + SkyWater 130nm CMOS.
  2. Runs analog Ohm/Kirchhoff (KCL) simulation with metal wire IR drop and
     Johnson-Nyquist thermal noise at 300 K (27 C) and 358 K (85 C), BW = 500 MHz.
  3. Runs Monte-Carlo foundry yield analysis across conductance variation
     sigma_G / G in {1%, 2%, 3%, 5%, 8%}.
  4. Exports standard SPICE analog netlist: neural_silicon/neural_core_reram_130nm.sp
  5. Exports honest PPA & physics report: neural_silicon/SILICON_3_4_REPORT.md
  6. Renders 1600x960 die floorplan + yield curve PNG: neural_silicon/neural_silicon_3_4_die.png

NOTE: Never generates Verilog (.v). Pure analog/physical modeling & EDA report.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "neural_gpu"))
from ppm_to_png import write_png  # noqa: E402

# =============================================================================
# Physical Constants — SkyWater 130nm CMOS + BEOL 1T1R HfO2 ReRAM Crossbar
# =============================================================================
KB = 1.380649e-23        # Boltzmann constant (J/K)
G_OFF = 10e-6            # 10 uS (100 kOhm) HRS off-state floor
DELTA_G = 10e-6          # 10 uS per INT8 LSB (differential pair)
V_READ = 0.20            # 200 mV read voltage (non-disturbing for HfO2)
R_WIRE = 0.15            # 0.15 Ohm per 1 um Metal-2 cell segment (SkyWater 130nm)
BW_HZ = 500e6            # 500 MHz sense-amplifier noise bandwidth
I_LSB = V_READ * DELTA_G # 2.0 uA per LSB

# Sky130 + 1T1R ReRAM conservative layout & timing constants
AREA_1T1R_UM2 = 1.0      # 1.0 um^2 per 1T1R cell (BEOL integrated)
AREA_NEURON_UM2 = 42.0   # CMOS differential amp + ReLU mirror (~20 transistors @ 130nm)
AREA_COMP_UM2 = 34.0     # StrongARM latched comparator + latch @ 130nm
ROUTING_OVERHEAD = 1.80  # Global metal routing / decoders / power grid
T_L1_NS = 0.60           # L1 crossbar RC settle + V_read driver
T_RELU_NS = 0.30         # CMOS current-mirror ReLU settle
T_L2_NS = 0.50           # L2 multiplier-free current mirror sum
T_COMP_NS = 0.40         # StrongARM comparator decision
T_FA_STAGE_NS = T_L1_NS + T_RELU_NS + T_L2_NS + T_COMP_NS  # 1.80 ns per ripple bit
T_READ_NS = 1.0          # Effective crossbar read pulse width for energy


# =============================================================================
# Analog 1T1R Differential Crossbar Layer Model (KCL + IR Drop + Thermal Noise)
# =============================================================================
def encode_diff_pair(weight: int) -> tuple[float, float]:
    """Map signed integer weight w into differential conductances (G+, G-)."""
    if weight >= 0:
        return G_OFF + weight * DELTA_G, G_OFF
    return G_OFF, G_OFF + (-weight) * DELTA_G


def analog_mlp_eval(
    w1: list[list[int]], b1: list[int], w2: list[list[int]], b2: list[int],
    x: list[int],
    temp_k: float | None = None,
    rng: random.Random | None = None,
    g_noise_map: dict[tuple[int, int, int], tuple[float, float]] | None = None,
    wire_drop: bool = True,
) -> list[int]:
    """
    Evaluate one 2-layer multiplier-free INT8 block physically via Ohm + KCL:
      - Layer 1: I_h = sum_i V_eff(i,h)*(G+ - G-) + V_eff(bias,h)*(Gb+ - Gb-) + I_th
      - ReLU   : I_relu = max(0, I_h) via CMOS current mirror
      - Layer 2: Multiplier-free W2 in {-2,-1,0,1,2} current mirrors + bias + I_th
      - Output : StrongARM comparator (I_out >= 0)
    """
    H = len(w1)
    IN = len(w1[0])
    OUT = len(w2)

    # Pre-encode Layer-1 conductances (or retrieve Monte-Carlo perturbed chip values)
    h_curr = [0.0] * H
    # Estimate word-line currents for IR drop if enabled
    row_i_est = [0.0] * (IN + 1)
    if wire_drop:
        for i in range(IN):
            if x[i]:
                acc_g = 0.0
                for h in range(H):
                    if g_noise_map is not None:
                        gp, gm = g_noise_map[(0, h, i)]
                    else:
                        gp, gm = encode_diff_pair(w1[h][i])
                    acc_g += gp + gm
                row_i_est[i] = V_READ * acc_g
        acc_gb = 0.0
        for h in range(H):
            if g_noise_map is not None:
                gp, gm = g_noise_map[(0, h, IN)]
            else:
                gp, gm = encode_diff_pair(b1[h])
            acc_gb += gp + gm
        row_i_est[IN] = V_READ * acc_gb

    for h in range(H):
        i_diff = 0.0
        g_tot = 0.0
        # Active word-lines
        for i in range(IN):
            if not x[i]:
                continue
            if g_noise_map is not None:
                gp, gm = g_noise_map[(0, h, i)]
            else:
                gp, gm = encode_diff_pair(w1[h][i])
            if wire_drop:
                v_eff = V_READ - row_i_est[i] * ((h + 1) * R_WIRE)
            else:
                v_eff = V_READ
            i_diff += v_eff * (gp - gm)
            g_tot += gp + gm
        # Bias reference word-line
        if g_noise_map is not None:
            bgp, bgm = g_noise_map[(0, h, IN)]
        else:
            bgp, bgm = encode_diff_pair(b1[h])
        v_bias = (V_READ - row_i_est[IN] * ((h + 1) * R_WIRE)) if wire_drop else V_READ
        i_diff += v_bias * (bgp - bgm)
        g_tot += bgp + bgm

        # Johnson-Nyquist thermal current noise
        if temp_k is not None and rng is not None:
            sigma_i = math.sqrt(4.0 * KB * temp_k * g_tot * BW_HZ)
            i_diff += rng.gauss(0.0, sigma_i)

        # Idealized CMOS current-mirror ReLU
        h_curr[h] = i_diff if i_diff > 0.0 else 0.0

    # Layer 2: Multiplier-free current mirror bank (W2 in {-2, -1, 0, +1, +2})
    outs = []
    for o in range(OUT):
        if g_noise_map is not None:
            ogp, ogm = g_noise_map[(1, o, H)]
        else:
            ogp, ogm = encode_diff_pair(b2[o])
        i_out = V_READ * (ogp - ogm)
        g_tot = ogp + ogm
        for h in range(H):
            w = w2[o][h]
            if w == 0:
                continue
            # Mirror gain perturbation if Monte-Carlo chip map provided
            if g_noise_map is not None:
                mg, _ = g_noise_map[(1, o, h)]
                i_out += mg * w * h_curr[h]
            else:
                i_out += w * h_curr[h]
            g_tot += abs(w) * (G_OFF + DELTA_G)
        if temp_k is not None and rng is not None:
            sigma_i = math.sqrt(4.0 * KB * temp_k * g_tot * BW_HZ)
            i_out += rng.gauss(0.0, sigma_i)
        outs.append(1 if i_out >= 0.0 else 0)
    return outs


def make_chip_perturbation(
    w1: list[list[int]], b1: list[int], w2: list[list[int]], b2: list[int],
    sigma_rel: float, rng: random.Random
) -> dict[tuple[int, int, int], tuple[float, float]]:
    """Generate per-device conductance mismatch (and L2 mirror gain mismatch) for one die."""
    H = len(w1)
    IN = len(w1[0])
    OUT = len(w2)
    m: dict[tuple[int, int, int], tuple[float, float]] = {}
    for h in range(H):
        for i in range(IN):
            gp, gm = encode_diff_pair(w1[h][i])
            gp = max(1e-9, gp * (1.0 + rng.gauss(0.0, sigma_rel)))
            gm = max(1e-9, gm * (1.0 + rng.gauss(0.0, sigma_rel)))
            m[(0, h, i)] = (gp, gm)
        bgp, bgm = encode_diff_pair(b1[h])
        bgp = max(1e-9, bgp * (1.0 + rng.gauss(0.0, sigma_rel)))
        bgm = max(1e-9, bgm * (1.0 + rng.gauss(0.0, sigma_rel)))
        m[(0, h, IN)] = (bgp, bgm)
    for o in range(OUT):
        ogp, ogm = encode_diff_pair(b2[o])
        ogp = max(1e-9, ogp * (1.0 + rng.gauss(0.0, sigma_rel)))
        ogm = max(1e-9, ogm * (1.0 + rng.gauss(0.0, sigma_rel)))
        m[(1, o, H)] = (ogp, ogm)
        for h in range(H):
            # Current-mirror mismatch is slightly tighter than ReRAM conductance
            gain = max(0.5, 1.0 + rng.gauss(0.0, sigma_rel * 0.5))
            m[(1, o, h)] = (gain, 0.0)
    return m


# =============================================================================
# Truth Tables (identical to silicon RTL/neural definitions)
# =============================================================================
def build_tables():
    fa_rows = []
    for s in range(16):
        a, b, cin, sub = (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1
        be = b ^ sub
        fa_rows.append(([a, b, cin, sub], [a ^ be ^ cin, (a & be) | (cin & (a ^ be))]))

    bw_rows = []
    for op1 in (0, 1):
        for op0 in (0, 1):
            for a in (0, 1):
                for b in (0, 1):
                    r = (a & b) if (op1 == 0 and op0 == 0) else (
                        (a | b) if (op1 == 0 and op0 == 1) else (
                            (a ^ b) if (op1 == 1 and op0 == 0) else (1 - (a & b))
                        )
                    )
                    bw_rows.append(([a, b, op0, op1], [r]))

    mx_rows = [([(s >> 2) & 1, (s >> 1) & 1, s & 1], [(s & 1) if ((s >> 2) & 1) else ((s >> 1) & 1)])
               for s in range(8)]
    dff_rows = [([(s >> 2) & 1, (s >> 1) & 1, s & 1], [(s & 1) if ((s >> 2) & 1) else ((s >> 1) & 1)])
                for s in range(8)]

    br_rows = []
    for s in range(64):
        f3 = (s >> 3) & 7
        eq, lts, ltu = (s >> 2) & 1, (s >> 1) & 1, s & 1
        if f3 == 0: take = eq
        elif f3 == 1: take = 1 - eq
        elif f3 == 4: take = lts
        elif f3 == 5: take = 1 - lts
        elif f3 == 6: take = ltu
        elif f3 == 7: take = 1 - ltu
        else: take = 0
        br_rows.append(([(f3 >> 2) & 1, (f3 >> 1) & 1, f3 & 1, eq, lts, ltu], [take]))

    dec_rows = []
    for s in range(4096):
        ir0, ir1 = s & 1, (s >> 1) & 1
        op = (s >> 2) & 0x1F
        f3 = (s >> 7) & 0x7
        ir30 = (s >> 10) & 1
        f7_m = (s >> 11) & 1
        is32 = (ir0 == 1 and ir1 == 1)
        is_lui = int(is32 and op == 0b01101)
        is_auipc = int(is32 and op == 0b00101)
        is_jal = int(is32 and op == 0b11011)
        is_jalr = int(is32 and op == 0b11001 and f3 == 0)
        is_branch = int(is32 and op == 0b11000 and f3 in (0, 1, 4, 5, 6, 7))
        is_load = int(is32 and op == 0b00000 and f3 in (0, 1, 2, 4, 5))
        is_store = int(is32 and op == 0b01000 and f3 in (0, 1, 2))
        is_op_imm = int(is32 and op == 0b00100)
        is_op_base = int(is32 and op == 0b01100 and f7_m == 0)
        is_muldiv = int(is32 and op == 0b01100 and f7_m == 1)
        is_fence = int(is32 and op == 0b00011)
        is_amo = int(is32 and op == 0b01011 and f3 == 2)
        is_system = int(is32 and op == 0b11100)
        reg_write = int(bool(
            is_lui or is_auipc or is_jal or is_jalr or is_load or
            is_op_imm or is_op_base or is_muldiv or is_amo or (is_system and f3 != 0)
        ))
        alu_sub = int(bool(
            is_branch or (is_op_base and f3 == 0 and ir30 == 1) or
            ((is_op_imm or is_op_base) and (f3 == 2 or f3 == 3))
        ))
        valid_inst = int(bool(
            is_lui or is_auipc or is_jal or is_jalr or is_branch or is_load or
            is_store or is_op_imm or is_op_base or is_muldiv or is_fence or
            is_amo or is_system
        ))
        x = [(s >> b) & 1 for b in range(12)]
        y = [is_lui, is_auipc, is_jal, is_jalr, is_branch, is_load, is_store, is_op_imm,
             is_op_base, is_muldiv, is_fence, is_amo, is_system, reg_write, alu_sub, valid_inst]
        dec_rows.append((x, y))

    return {
        "FA_I8": fa_rows,
        "BW_I8": bw_rows,
        "MX_I8": mx_rows,
        "DFF_I8": dff_rows,
        "BR_I8": br_rows,
        "DEC_I8": dec_rows,
    }


def select_dec_mc_rows(dec_rows: list[tuple[list[int], list[int]]]) -> list[tuple[list[int], list[int]]]:
    """Deterministic representative subset (128 critical RV32IMA+Zicsr + boundary rows) for MC speed."""
    selected = []
    # All 32 opcodes with ir[1:0]=11, key funct3=0/2, {ir30,f7_m}=0/1
    for op in range(32):
        for f3 in (0, 2):
            idx = 3 | (op << 2) | (f3 << 7) | (0 << 10) | (0 << 11)
            selected.append(dec_rows[idx])
    # Extra RV32M (f7_m=1), SUB (ir30=1), branch/load/store funct3, and compressed/illegal (ir[1:0]!=3)
    for op in (0b01100, 0b00100, 0b11000, 0b00000, 0b01000, 0b01011, 0b11100):
        for f3 in range(8):
            idx = 3 | (op << 2) | (f3 << 7) | ((f3 & 1) << 10) | ((op == 0b01100) << 11)
            selected.append(dec_rows[idx])
    for ir_low in (0, 1, 2):
        for op in (0b01101, 0b01100):
            selected.append(dec_rows[ir_low | (op << 2)])
    # Cap/dedup preserving order to 128 rows
    seen = set()
    out = []
    for x, y in selected:
        tx = tuple(x)
        if tx not in seen:
            seen.add(tx)
            out.append((x, y))
        if len(out) >= 128:
            break
    return out


# =============================================================================
# SPICE Netlist Generator (neural_core_reram_130nm.sp — zero Verilog!)
# =============================================================================
def write_spice_netlist(path: Path, blocks: dict) -> None:
    lines = [
        "* ============================================================================",
        "* NEURAL SILICON 3/4 — 1T1R HfO2 ReRAM + SkyWater 130nm CMOS SPICE Netlist",
        "* Auto-generated by neural_silicon/silicon_physics_3_4.py (ZERO Verilog)",
        "* Differential pairs: G_off=10uS (100kOhm), dG=10uS/LSB, V_read=0.20V",
        "* ============================================================================",
        f".param VREAD={V_READ}",
        f".param RWIRE={R_WIRE}",
        "",
        "* Behavioral CMOS Current-Mirror ReLU: I(out) = max(0, I(in_p) - I(in_n))",
        ".subckt cmos_relu inp inn out gnd",
        "Vsp inp gnd 0",
        "Vsn inn gnd 0",
        "Brelu out gnd I = max(0, I(Vsp) - I(Vsn))",
        ".ends cmos_relu",
        "",
        "* Behavioral StrongARM Latched Comparator (Vout = 1.8V if I(inp)>=I(inn))",
        ".subckt strongarm_comp inp inn q gnd",
        "Vcp inp gnd 0",
        "Vcn inn gnd 0",
        "Bcmp q gnd V = (I(Vcp) - I(Vcn) >= 0) ? 1.8 : 0.0",
        ".ends strongarm_comp",
        "",
    ]

    def emit_subckt(sub_name: str, w1: list[list[int]], b1: list[int], w2: list[list[int]], b2: list[int]):
        H = len(w1)
        IN = len(w1[0])
        OUT = len(w2)
        in_ports = " ".join(f"x{i}" for i in range(IN))
        out_ports = " ".join(f"y{o}" for o in range(OUT))
        lines.append(f"* Subcircuit {sub_name}: {IN} -> {H} -> {OUT} (multiplier-free INT8)")
        lines.append(f".subckt {sub_name} {in_ports} {out_ports} vbias gnd")
        for h in range(H):
            for i in range(IN):
                gp, gm = encode_diff_pair(w1[h][i])
                lines.append(f"Rp1_{h}_{i} x{i} h{h}p {1.0/gp:.2f}")
                lines.append(f"Rn1_{h}_{i} x{i} h{h}n {1.0/gm:.2f}")
            bgp, bgm = encode_diff_pair(b1[h])
            lines.append(f"Rpb1_{h} vbias h{h}p {1.0/bgp:.2f}")
            lines.append(f"Rnb1_{h} vbias h{h}n {1.0/bgm:.2f}")
            lines.append(f"Xrelu_{h} h{h}p h{h}n hr{h} gnd cmos_relu")
        for o in range(OUT):
            ogp, ogm = encode_diff_pair(b2[o])
            lines.append(f"Rpb2_{o} vbias o{o}p {1.0/ogp:.2f}")
            lines.append(f"Rnb2_{o} vbias o{o}n {1.0/ogm:.2f}")
            terms = []
            for h in range(H):
                w = w2[o][h]
                if w != 0:
                    terms.append(f"({w})*I(Vs_hr{h}_{o})")
                    lines.append(f"Vs_hr{h}_{o} hr{h} gnd 0")
            expr = " + ".join(terms) if terms else "0"
            lines.append(f"Bm2_{o} o{o}p o{o}n I = {expr}")
            lines.append(f"Xcmp_{o} o{o}p o{o}n y{o} gnd strongarm_comp")
        lines.append(f".ends {sub_name}")
        lines.append("")

    for name in ("FA_I8", "BW_I8", "MX_I8", "DFF_I8", "BR_I8"):
        b = blocks[name]
        emit_subckt(name.lower(), b["W1"], b["B1"], b["W2"], b["B2"])

    for sc in blocks["DEC_I8"]["subcells"]:
        emit_subckt(f"dec_{sc['name']}", sc["W1"], sc["B1"], sc["W2"], sc["B2"])

    lines.extend([
        "* Top-level RV32IMA Neural Silicon 3/4 Core Summary Instantiation",
        ".subckt neural_rv32ima_core clk rst vbias gnd",
        "* 1x DEC_I8 (16 control wires), 32x FA_I8 ALU, 32x BW_I8 Logic,",
        "* 160x MX_I8 (5-stage barrel shifter), 1x BR_I8 Branch, 1024x DFF_I8 Regfile",
        ".ends neural_rv32ima_core",
        "",
        "* Example DC sweep / ngspice command:",
        "*   ngspice -b neural_core_reram_130nm.sp",
        ".end",
        "",
    ])
    path.write_text("\n".join(lines))


# =============================================================================
# Minimal Pure-Python 5x7 Bitmap Font & Drawing Canvas (1600x960 Floorplan PNG)
# =============================================================================
FONT_5X7 = {
    " ": ["00000","00000","00000","00000","00000","00000","00000"],
    "A": ["01110","10001","10001","11111","10001","10001","10001"],
    "B": ["11110","10001","10001","11110","10001","10001","11110"],
    "C": ["01110","10001","10000","10000","10000","10001","01110"],
    "D": ["11100","10010","10001","10001","10001","10010","11100"],
    "E": ["11111","10000","10000","11110","10000","10000","11111"],
    "F": ["11111","10000","10000","11110","10000","10000","10000"],
    "G": ["01110","10001","10000","10111","10001","10001","01110"],
    "H": ["10001","10001","10001","11111","10001","10001","10001"],
    "I": ["01110","00100","00100","00100","00100","00100","01110"],
    "J": ["00111","00010","00010","00010","10010","10010","01100"],
    "K": ["10001","10010","10100","11000","10100","10010","10001"],
    "L": ["10000","10000","10000","10000","10000","10000","11111"],
    "M": ["10001","11011","10101","10101","10001","10001","10001"],
    "N": ["10001","11001","10101","10011","10001","10001","10001"],
    "O": ["01110","10001","10001","10001","10001","10001","01110"],
    "P": ["11110","10001","10001","11110","10000","10000","10000"],
    "Q": ["01110","10001","10001","10001","10101","10010","01101"],
    "R": ["11110","10001","10001","11110","10100","10010","10001"],
    "S": ["01111","10000","10000","01110","00001","00001","11110"],
    "T": ["11111","00100","00100","00100","00100","00100","00100"],
    "U": ["10001","10001","10001","10001","10001","10001","01110"],
    "V": ["10001","10001","10001","10001","10001","01010","00100"],
    "W": ["10001","10001","10001","10101","10101","11011","10001"],
    "X": ["10001","10001","01010","00100","01010","10001","10001"],
    "Y": ["10001","10001","01010","00100","00100","00100","00100"],
    "Z": ["11111","00001","00010","00100","01000","10000","11111"],
    "0": ["01110","10011","10101","10101","11001","10001","01110"],
    "1": ["00100","01100","00100","00100","00100","00100","01110"],
    "2": ["01110","10001","00001","00110","01000","10000","11111"],
    "3": ["11110","00001","00001","01110","00001","00001","11110"],
    "4": ["00010","00110","01010","10010","11111","00010","00010"],
    "5": ["11111","10000","11110","00001","00001","10001","01110"],
    "6": ["01110","10000","10000","11110","10001","10001","01110"],
    "7": ["11111","00001","00010","00100","01000","01000","01000"],
    "8": ["01110","10001","10001","01110","10001","10001","01110"],
    "9": ["01110","10001","10001","01111","00001","00001","01110"],
    ".": ["00000","00000","00000","00000","00000","01100","01100"],
    ",": ["00000","00000","00000","00000","00100","00100","01000"],
    ":": ["00000","01100","01100","00000","01100","01100","00000"],
    "-": ["00000","00000","00000","11111","00000","00000","00000"],
    "_": ["00000","00000","00000","00000","00000","00000","11111"],
    "+": ["00000","00100","00100","11111","00100","00100","00000"],
    "/": ["00001","00010","00010","00100","01000","01000","10000"],
    "%": ["11001","11010","00010","00100","01000","01011","10011"],
    "(": ["00010","00100","01000","01000","01000","00100","00010"],
    ")": ["01000","00100","00010","00010","00010","00100","01000"],
    "=": ["00000","00000","11111","00000","11111","00000","00000"],
    "<": ["00010","00100","01000","10000","01000","00100","00010"],
    ">": ["01000","00100","00010","00001","00010","00100","01000"],
    "[": ["01110","01000","01000","01000","01000","01000","01110"],
    "]": ["01110","00010","00010","00010","00010","00010","01110"],
    "|": ["00100","00100","00100","00100","00100","00100","00100"],
}


class Canvas:
    def __init__(self, w: int, h: int, bg=(11, 16, 28)):
        self.w, self.h = w, h
        self.buf = bytearray(bg * (w * h))

    def px(self, x: int, y: int, c: tuple[int, int, int]):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i], self.buf[i + 1], self.buf[i + 2] = c

    def rect(self, x0: int, y0: int, x1: int, y1: int, fill: tuple[int, int, int],
             border: tuple[int, int, int] | None = None, bw: int = 2):
        xa, xb = max(0, x0), min(self.w, x1)
        ya, yb = max(0, y0), min(self.h, y1)
        if xa >= xb or ya >= yb:
            return
        row_bytes = bytes(fill) * (xb - xa)
        stride = self.w * 3
        for y in range(ya, yb):
            off = y * stride + xa * 3
            self.buf[off : off + len(row_bytes)] = row_bytes
        if border is not None:
            for t in range(bw):
                self.hline(x0, x1 - 1, y0 + t, border)
                self.hline(x0, x1 - 1, y1 - 1 - t, border)
                self.vline(x0 + t, y0, y1 - 1, border)
                self.vline(x1 - 1 - t, y0, y1 - 1, border)

    def hline(self, x0: int, x1: int, y: int, c: tuple[int, int, int]):
        if y < 0 or y >= self.h:
            return
        xa, xb = max(0, min(x0, x1)), min(self.w - 1, max(x0, x1))
        if xa > xb:
            return
        off = (y * self.w + xa) * 3
        rb = bytes(c) * (xb - xa + 1)
        self.buf[off : off + len(rb)] = rb

    def vline(self, x: int, y0: int, y1: int, c: tuple[int, int, int]):
        if x < 0 or x >= self.w:
            return
        ya, yb = max(0, min(y0, y1)), min(self.h - 1, max(y0, y1))
        for y in range(ya, yb + 1):
            i = (y * self.w + x) * 3
            self.buf[i], self.buf[i + 1], self.buf[i + 2] = c

    def line(self, x0: int, y0: int, x1: int, y1: int, c: tuple[int, int, int], thick: int = 1):
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for s in range(steps + 1):
            x = int(round(x0 + (x1 - x0) * s / steps))
            y = int(round(y0 + (y1 - y0) * s / steps))
            for dy in range(-(thick // 2), (thick + 1) // 2):
                for dx in range(-(thick // 2), (thick + 1) // 2):
                    self.px(x + dx, y + dy, c)

    def crossbar_fill(self, x0: int, y0: int, x1: int, y1: int,
                      bg: tuple[int, int, int], wire: tuple[int, int, int],
                      border: tuple[int, int, int], step: int = 10):
        self.rect(x0, y0, x1, y1, bg, border, bw=2)
        for x in range(x0 + step, x1 - 2, step):
            self.vline(x, y0 + 2, y1 - 3, wire)
        for y in range(y0 + step, y1 - 2, step):
            self.hline(x0 + 2, x1 - 3, y, wire)

    def text(self, x: int, y: int, s: str, c: tuple[int, int, int], scale: int = 2):
        cx = x
        for ch in s.upper():
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            for ry, row in enumerate(glyph):
                for rx, bit in enumerate(row):
                    if bit == "1":
                        for sy in range(scale):
                            for sx in range(scale):
                                self.px(cx + rx * scale + sx, y + ry * scale + sy, c)
            cx += 6 * scale


def render_die_floorplan(path: Path, ppa: dict, yield_rows: list[tuple[float, dict[str, float]]]) -> None:
    W, H = 1600, 960
    cv = Canvas(W, H, (9, 13, 24))

    # Header bar
    cv.rect(0, 0, W, 86, (15, 23, 42), (45, 75, 118), bw=2)
    cv.text(32, 18, "NEURAL SILICON 3/4  -  1T1R HFO2 RERAM + SKYWATER 130NM DIE FLOORPLAN", (125, 211, 252), 3)
    cv.text(32, 54, "MULTIPLIER-FREE INT8 RV32IMA CORE  |  6 EXACT BLOCKS  |  SPICE KCL + IR DROP + MONTE-CARLO YIELD", (148, 163, 184), 2)

    # Left panel: Physical Die Floorplan (x: 32..960, y: 112..924)
    dx0, dy0, dx1, dy1 = 32, 112, 956, 924
    cv.rect(dx0, dy0, dx1, dy1, (16, 22, 34), (217, 179, 84), bw=4)
    # I/O Bond Padring (gold metallic pads around perimeter)
    pad_col = (234, 197, 102)
    for i in range(18):
        px = dx0 + 36 + i * 48
        cv.rect(px, dy0 + 10, px + 26, dy0 + 32, pad_col, (140, 105, 35), 1)
        cv.rect(px, dy1 - 32, px + 26, dy1 - 10, pad_col, (140, 105, 35), 1)
    for i in range(15):
        py = dy0 + 52 + i * 48
        cv.rect(dx0 + 10, py, dx0 + 32, py + 26, pad_col, (140, 105, 35), 1)
        cv.rect(dx1 - 32, py, dx1 - 10, py + 26, pad_col, (140, 105, 35), 1)

    # Inner silicon core substrate
    sx0, sy0, sx1, sy1 = dx0 + 44, dy0 + 44, dx1 - 44, dy1 - 44
    cv.rect(sx0, sy0, sx1, sy1, (13, 28, 36), (56, 96, 120), bw=2)

    # Die macro blocks (color-coded ReRAM crossbars)
    # 1. DEC_I8 Control Decoder (top-left)
    cv.crossbar_fill(sx0 + 18, sy0 + 18, sx0 + 420, sy0 + 215, (58, 36, 12), (96, 62, 22), (245, 158, 11), 12)
    cv.rect(sx0 + 30, sy0 + 30, sx0 + 408, sy0 + 82, (36, 22, 8), (245, 158, 11), 1)
    cv.text(sx0 + 42, sy0 + 40, "DEC_I8 DECODER", (253, 224, 71), 2)
    cv.text(sx0 + 42, sy0 + 62, "12->H->16 (4096/4096)", (254, 240, 138), 2)

    # 2. BR_I8 Branch Unit (top-middle)
    cv.crossbar_fill(sx0 + 436, sy0 + 18, sx0 + 640, sy0 + 215, (64, 22, 34), (105, 38, 56), (251, 113, 133), 10)
    cv.text(sx0 + 452, sy0 + 42, "BR_I8 UNIT", (254, 205, 211), 2)
    cv.text(sx0 + 452, sy0 + 68, "6->H->1", (253, 164, 175), 2)
    cv.text(sx0 + 452, sy0 + 94, "64/64", (253, 164, 175), 2)

    # 3. CLINT / UART / SYSCON MMIO (top-right)
    cv.rect(sx0 + 656, sy0 + 18, sx1 - 18, sy0 + 215, (28, 36, 52), (148, 163, 184), 2)
    cv.text(sx0 + 670, sy0 + 40, "SOC I/O BUS", (226, 232, 240), 2)
    cv.text(sx0 + 670, sy0 + 70, "CLINT TIMER", (148, 163, 184), 2)
    cv.text(sx0 + 670, sy0 + 96, "UART 8250", (148, 163, 184), 2)
    cv.text(sx0 + 670, sy0 + 122, "SYSCON 5555", (148, 163, 184), 2)
    cv.text(sx0 + 670, sy0 + 148, "64MB RAM IF", (148, 163, 184), 2)

    # 4. 32x FA_I8 Ripple-Carry ALU (mid-left)
    cv.crossbar_fill(sx0 + 18, sy0 + 235, sx0 + 420, sy0 + 450, (12, 48, 62), (24, 84, 108), (34, 211, 238), 10)
    cv.rect(sx0 + 30, sy0 + 247, sx0 + 408, sy0 + 302, (8, 30, 40), (34, 211, 238), 1)
    cv.text(sx0 + 42, sy0 + 258, "32X FA_I8 ALU", (165, 243, 252), 2)
    cv.text(sx0 + 42, sy0 + 280, "ADD/SUB/CMP/AGU/M", (103, 232, 249), 2)

    # 5. 32x BW_I8 Bitwise Logic (mid-right)
    cv.crossbar_fill(sx0 + 436, sy0 + 235, sx1 - 18, sy0 + 450, (14, 52, 40), (26, 92, 70), (52, 211, 153), 10)
    cv.rect(sx0 + 450, sy0 + 247, sx1 - 32, sy0 + 302, (8, 32, 24), (52, 211, 153), 1)
    cv.text(sx0 + 462, sy0 + 258, "32X BW_I8 LOGIC", (167, 243, 208), 2)
    cv.text(sx0 + 462, sy0 + 280, "AND / OR / XOR / EQ", (110, 231, 183), 2)

    # 6. 5x32 = 160x MX_I8 Barrel Shifter (lower-mid)
    cv.crossbar_fill(sx0 + 18, sy0 + 468, sx1 - 18, sy0 + 575, (38, 22, 68), (68, 40, 120), (167, 139, 250), 10)
    cv.rect(sx0 + 30, sy0 + 480, sx0 + 470, sy0 + 532, (24, 14, 44), (167, 139, 250), 1)
    cv.text(sx0 + 42, sy0 + 492, "160X MX_I8 SHIFTER", (221, 214, 254), 2)
    cv.text(sx0 + 42, sy0 + 514, "5-STAGE SLL/SRL/SRA", (196, 181, 253), 2)
    for st in range(5):
        bx = sx0 + 490 + st * 62
        cv.rect(bx, sy0 + 484, bx + 50, sy0 + 558, (60, 36, 108), (196, 181, 253), 1)
        cv.text(bx + 10, sy0 + 512, f"S{st}", (237, 233, 254), 2)

    # 7. 32x32 = 1024x DFF_I8 Register File Array (bottom)
    cv.crossbar_fill(sx0 + 18, sy0 + 592, sx1 - 18, sy1 - 18, (18, 34, 62), (34, 64, 114), (96, 165, 250), 14)
    cv.rect(sx0 + 30, sy0 + 604, sx0 + 500, sy0 + 656, (10, 20, 38), (96, 165, 250), 1)
    cv.text(sx0 + 42, sy0 + 616, "1024X DFF_I8 REGFILE", (191, 219, 254), 2)
    cv.text(sx0 + 42, sy0 + 638, "32 REGS X 32 NEURAL FLIP-FLOPS", (147, 197, 253), 2)

    # Metal Interconnect Bus Lines
    cv.hline(sx0 + 210, sx1 - 180, sy0 + 225, (234, 197, 102))
    cv.hline(sx0 + 210, sx1 - 180, sy0 + 459, (234, 197, 102))
    cv.hline(sx0 + 210, sx1 - 180, sy0 + 583, (234, 197, 102))

    # Right top panel: Monte-Carlo Yield Curve (x: 984..1568, y: 112..512)
    px0, py0, px1, py1 = 984, 112, 1568, 512
    cv.rect(px0, py0, px1, py1, (15, 23, 42), (71, 85, 105), 2)
    cv.text(px0 + 20, py0 + 18, "MONTE-CARLO FOUNDRY YIELD", (125, 211, 252), 2)
    cv.text(px0 + 20, py0 + 40, "EXACT CHIPS (%) VS SIGMA_G/G", (148, 163, 184), 2)

    gx0, gy0, gx1, gy1 = px0 + 62, py0 + 78, px1 - 28, py1 - 68
    cv.rect(gx0, gy0, gx1, gy1, (10, 15, 26), (51, 65, 85), 1)
    for pct in (0, 25, 50, 75, 100):
        yy = gy1 - int((gy1 - gy0) * pct / 100.0)
        cv.hline(gx0, gx1, yy, (30, 41, 59))
        cv.text(px0 + 12, yy - 6, f"{pct:3d}", (148, 163, 184), 2)
    sigmas = [r[0] for r in yield_rows]
    for idx, sg in enumerate(sigmas):
        xx = gx0 + int((gx1 - gx0) * idx / max(len(sigmas) - 1, 1))
        cv.vline(xx, gy0, gy1, (30, 41, 59))
        cv.text(xx - 16, gy1 + 10, f"{int(round(sg * 100))}%", (148, 163, 184), 2)

    series = [
        ("FA_I8", (34, 211, 238)),
        ("BW_I8", (52, 211, 153)),
        ("MX_I8", (167, 139, 250)),
        ("DFF_I8", (96, 165, 250)),
        ("BR_I8", (251, 113, 133)),
        ("DEC_I8", (245, 158, 11)),
    ]
    for bname, col in series:
        pts = []
        for idx, (_, yd) in enumerate(yield_rows):
            xx = gx0 + int((gx1 - gx0) * idx / max(len(yield_rows) - 1, 1))
            yy = gy1 - int((gy1 - gy0) * yd[bname] / 100.0)
            pts.append((xx, yy))
        for i in range(len(pts) - 1):
            cv.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], col, thick=3)
        for xx, yy in pts:
            cv.rect(xx - 3, yy - 3, xx + 4, yy + 4, col)

    # Legend
    lx, ly = px0 + 20, py1 - 36
    for i, (bname, col) in enumerate(series):
        ox = lx + (i % 3) * 184
        oy = ly + (i // 3) * 18
        cv.rect(ox, oy, ox + 12, oy + 10, col)
        cv.text(ox + 18, oy, bname, (203, 213, 225), 2)

    # Right bottom panel: Honest PPA Technical Card (x: 984..1568, y: 536..924)
    tx0, ty0, tx1, ty1 = 984, 536, 1568, 924
    cv.rect(tx0, ty0, tx1, ty1, (15, 23, 42), (71, 85, 105), 2)
    cv.text(tx0 + 22, ty0 + 18, "PPA SUMMARY (130NM + RERAM)", (253, 224, 71), 2)
    cv.hline(tx0 + 18, tx1 - 18, ty0 + 42, (51, 65, 85))

    rows_txt = [
        ("PROCESS NODE", "SKYWATER 130NM + HFO2"),
        ("RERAM 1T1R CELLS", f"{ppa['memristors']:,}"),
        ("CMOS TRANSISTORS", f"{ppa['transistors']:,}"),
        ("TOTAL DIE AREA", f"{ppa['die_area_mm2']:.3f} MM2"),
        ("CRITICAL PATH", f"{ppa['crit_path_ns']:.1f} NS (RIPPLE)"),
        ("REALISTIC CLOCK", f"{ppa['max_mhz']:.2f} MHZ"),
        ("ENERGY / INSTR", f"{ppa['energy_pj_per_op']:.2f} PJ/OP"),
        ("ACTIVE POWER", f"{ppa['power_mw']:.2f} MW"),
        ("THERMAL NOISE 358K", f"{ppa['temp358_exact']}"),
        ("SILICON PROGRESS", "3/4 (SIMULATED EDA)"),
    ]
    for idx, (k, v) in enumerate(rows_txt):
        yy = ty0 + 60 + idx * 31
        cv.text(tx0 + 22, yy, k, (148, 163, 184), 2)
        val_col = (52, 211, 153) if idx == 9 else (241, 245, 249)
        cv.text(tx0 + 278, yy, v, val_col, 2)

    cv.text(tx0 + 22, ty1 - 24, "HONEST NOTE: 4/4 = PHYSICAL FOUNDRY TAPE-OUT", (100, 116, 139), 1)
    write_png(path, W, H, bytes(cv.buf))


def main():
    ci_mode = "--ci" in sys.argv
    mc_chips = 50 if ci_mode else 200
    data = json.loads((HERE / "neural_silicon_weights.json").read_text())
    blocks = data["blocks"]
    tables = build_tables()

    print("=" * 74)
    print("  SILICON 3/4 — 1T1R HfO2 ReRAM + SkyWater 130nm Analog Physics Suite")
    print(f"  Mode: {'CI (N=50 MC)' if ci_mode else 'FULL (N=200 MC)'} | ZERO Verilog | Python stdlib")
    print("=" * 74)

    # 1. Exhaustive nominal KCL + IR drop verification & Thermal Noise (300K, 358K)
    rng = random.Random(20261225)
    all_temp_ok = True
    for name in ("FA_I8", "BW_I8", "MX_I8", "DFF_I8", "BR_I8"):
        b = blocks[name]
        rows = tables[name]
        nom_ok = 0
        t300_ok = 0
        t358_ok = 0
        for x, y in rows:
            if analog_mlp_eval(b["W1"], b["B1"], b["W2"], b["B2"], x, None, None, None, True) == y:
                nom_ok += 1
            if analog_mlp_eval(b["W1"], b["B1"], b["W2"], b["B2"], x, 300.0, rng, None, True) == y:
                t300_ok += 1
            if analog_mlp_eval(b["W1"], b["B1"], b["W2"], b["B2"], x, 358.0, rng, None, True) == y:
                t358_ok += 1
        print(f"  [ANALOG] {name:8s} | Nominal={nom_ok:4d}/{len(rows):4d} | 300K={t300_ok:4d}/{len(rows):4d} | 358K={t358_ok:4d}/{len(rows):4d}")
        assert nom_ok == len(rows), f"{name} nominal KCL failed!"
        if t358_ok != len(rows):
            all_temp_ok = False

    # DEC_I8 exhaustive 4096/4096 nominal + 300K + 358K across all 16 subcells
    dec_rows = tables["DEC_I8"]
    dec_scs = blocks["DEC_I8"]["subcells"]
    dec_nom_ok = 0
    dec_300_ok = 0
    dec_358_ok = 0
    for x, y in dec_rows:
        ok_n = ok_3 = ok_8 = True
        for idx, sc in enumerate(dec_scs):
            if analog_mlp_eval(sc["W1"], sc["B1"], sc["W2"], sc["B2"], x, None, None, None, True)[0] != y[idx]:
                ok_n = False
            if analog_mlp_eval(sc["W1"], sc["B1"], sc["W2"], sc["B2"], x, 300.0, rng, None, True)[0] != y[idx]:
                ok_3 = False
            if analog_mlp_eval(sc["W1"], sc["B1"], sc["W2"], sc["B2"], x, 358.0, rng, None, True)[0] != y[idx]:
                ok_8 = False
        dec_nom_ok += int(ok_n)
        dec_300_ok += int(ok_3)
        dec_358_ok += int(ok_8)
    print(f"  [ANALOG] {'DEC_I8':8s} | Nominal={dec_nom_ok:4d}/4096 | 300K={dec_300_ok:4d}/4096 | 358K={dec_358_ok:4d}/4096")
    assert dec_nom_ok == 4096, "DEC_I8 nominal KCL failed!"
    if dec_358_ok != 4096:
        all_temp_ok = False

    # 2. Monte-Carlo Foundry Yield Analysis
    dec_mc_rows = select_dec_mc_rows(dec_rows)
    sigmas = (0.01, 0.02, 0.03, 0.05, 0.08)
    yield_rows: list[tuple[float, dict[str, float]]] = []
    print(f"\n  Monte-Carlo Foundry Yield ({mc_chips} dies/sigma; DEC_I8 tested on {len(dec_mc_rows)} critical rows):")
    for sg in sigmas:
        yd: dict[str, float] = {}
        for name in ("FA_I8", "BW_I8", "MX_I8", "DFF_I8", "BR_I8"):
            b = blocks[name]
            rows = tables[name]
            pass_dies = 0
            for _ in range(mc_chips):
                gmap = make_chip_perturbation(b["W1"], b["B1"], b["W2"], b["B2"], sg, rng)
                ok = True
                for x, y in rows:
                    if analog_mlp_eval(b["W1"], b["B1"], b["W2"], b["B2"], x, 300.0, rng, gmap, True) != y:
                        ok = False
                        break
                pass_dies += int(ok)
            yd[name] = 100.0 * pass_dies / mc_chips
        # DEC_I8 yield
        dec_pass = 0
        for _ in range(mc_chips):
            gmaps = [make_chip_perturbation(sc["W1"], sc["B1"], sc["W2"], sc["B2"], sg, rng) for sc in dec_scs]
            ok = True
            for x, y in dec_mc_rows:
                for idx, sc in enumerate(dec_scs):
                    if analog_mlp_eval(sc["W1"], sc["B1"], sc["W2"], sc["B2"], x, 300.0, rng, gmaps[idx], True)[0] != y[idx]:
                        ok = False
                        break
                if not ok:
                    break
            dec_pass += int(ok)
        yd["DEC_I8"] = 100.0 * dec_pass / mc_chips
        yield_rows.append((sg, yd))
        print(
            f"    sigma={sg*100:4.1f}% | FA={yd['FA_I8']:5.1f}% BW={yd['BW_I8']:5.1f}% "
            f"MX={yd['MX_I8']:5.1f}% DFF={yd['DFF_I8']:5.1f}% BR={yd['BR_I8']:5.1f}% DEC={yd['DEC_I8']:5.1f}%"
        )

    # 3. Honest PPA Estimation for full 1x RV32IMA Neural Silicon 3/4 Core (130nm + ReRAM)
    def block_hw_stats(w1, b1, w2, b2):
        H, IN, OUT = len(w1), len(w1[0]), len(w2)
        # Differential ReRAM 1T1R cells: L1 ((IN+1)*H) + L2 bias (OUT) -> x2 for (G+, G-)
        reram_cells = 2 * ((IN + 1) * H + OUT)
        # Active L2 multiplier-free mirrors + access transistors + ReLU/comp CMOS
        n_w2_nz = sum(1 for row in w2 for v in row if v != 0)
        transistors = reram_cells + H * 20 + OUT * 16 + n_w2_nz * 4
        # Average conductance across L1 weights
        g_sum = 0.0
        for h in range(H):
            for i in range(IN):
                gp, gm = encode_diff_pair(w1[h][i])
                g_sum += gp + gm
            bgp, bgm = encode_diff_pair(b1[h])
            g_sum += bgp + bgm
        # Worst-case read energy (~50% active word-lines + bias)
        e_crossbar_j = (V_READ ** 2) * (0.5 * g_sum) * (T_READ_NS * 1e-9)
        e_cmos_j = (H * 14e-15 + OUT * 18e-15) # 130nm sense/mirror/comparator estimate
        area_um2 = (reram_cells * AREA_1T1R_UM2 + H * AREA_NEURON_UM2 + OUT * AREA_COMP_UM2) * ROUTING_OVERHEAD
        return reram_cells, transistors, area_um2, (e_crossbar_j + e_cmos_j) * 1e12  # pJ

    core_counts = [
        ("FA_I8", 32, blocks["FA_I8"]),
        ("BW_I8", 32, blocks["BW_I8"]),
        ("MX_I8", 160, blocks["MX_I8"]),
        ("DFF_I8", 1024, blocks["DFF_I8"]),
        ("BR_I8", 1, blocks["BR_I8"]),
    ]
    tot_reram = 0
    tot_mos = 0
    tot_area_um2 = 0.0
    tot_e_all_pj = 0.0
    e_per_block = {}
    for name, cnt, b in core_counts:
        rc, tr, ar, epj = block_hw_stats(b["W1"], b["B1"], b["W2"], b["B2"])
        tot_reram += rc * cnt
        tot_mos += tr * cnt
        tot_area_um2 += ar * cnt
        tot_e_all_pj += epj * cnt
        e_per_block[name] = epj
    # DEC_I8 (16 subcells)
    dec_rc = dec_tr = 0
    dec_ar = dec_epj = 0.0
    for sc in dec_scs:
        rc, tr, ar, epj = block_hw_stats(sc["W1"], sc["B1"], sc["W2"], sc["B2"])
        dec_rc += rc
        dec_tr += tr
        dec_ar += ar
        dec_epj += epj
    tot_reram += dec_rc
    tot_mos += dec_tr
    tot_area_um2 += dec_ar
    e_per_block["DEC_I8"] = dec_epj

    # Add realistic peripheral CMOS budget (CSR/CLINT/UART/RV32M FSM/bus)
    tot_mos += 18000
    tot_area_um2 += 120000.0 # ~0.12 mm^2 in 130nm
    die_area_mm2 = (tot_area_um2 / 1e6) * 1.25  # +25% padring/power margin

    # Honest critical path (ns): DEC_I8 + 32-bit FA_I8 ripple carry + DFF setup + wire
    crit_path_ns = 2.2 + 32 * T_FA_STAGE_NS + 4.2
    max_mhz = 1000.0 / crit_path_ns
    # Average energy per typical RV32IMA instruction (1 DEC + 32 FA + 32 DFF + ~20% BW/MX/BR)
    e_instr_pj = (
        dec_epj + 32 * e_per_block["FA_I8"] + 32 * e_per_block["DFF_I8"]
        + 0.25 * 32 * e_per_block["BW_I8"] + 0.15 * 160 * e_per_block["MX_I8"] + 0.2 * e_per_block["BR_I8"]
        + 1.8 # clock/bus/CSR overhead in 130nm
    )
    power_mw = e_instr_pj * 1e-12 * (max_mhz * 1e6) * 1e3

    ppa = {
        "memristors": tot_reram,
        "transistors": tot_mos,
        "die_area_mm2": die_area_mm2,
        "crit_path_ns": crit_path_ns,
        "max_mhz": max_mhz,
        "energy_pj_per_op": e_instr_pj,
        "power_mw": power_mw,
        "temp358_exact": "100% PASS" if all_temp_ok else "PARTIAL",
    }

    print("\n  Honest PPA Estimate (1x RV32IMA Neural Silicon 3/4 Core @ SkyWater 130nm + HfO2 ReRAM):")
    print(f"    1T1R ReRAM cells : {tot_reram:,}")
    print(f"    CMOS transistors : {tot_mos:,} (incl. ~18k CSR/CLINT/UART/RV32M peripheral FSM)")
    print(f"    Total Die Area   : {die_area_mm2:.3f} mm^2 (incl. 25% padring margin)")
    print(f"    Critical Path    : {crit_path_ns:.1f} ns -> realistic clock {max_mhz:.2f} MHz")
    print(f"    Energy / Instr   : {e_instr_pj:.2f} pJ/op | Active Power: {power_mw:.2f} mW")

    # 4. Export SPICE netlist, Markdown Report, and Die Floorplan PNG (full mode only so --ci stays clean)
    if not ci_mode:
        spice_path = HERE / "neural_core_reram_130nm.sp"
        write_spice_netlist(spice_path, blocks)

        die_png_path = HERE / "neural_silicon_3_4_die.png"
        render_die_floorplan(die_png_path, ppa, yield_rows)

        report_lines = [
            "# Rapport Physique Silicium 3/4 — Crossbar 1T1R HfO₂ ReRAM + CMOS SkyWater 130nm",
            "",
            "Ce rapport documente la modélisation analogique (sans aucun fichier Verilog `.v`) du cœur **RV32IMA 100 % Neuronal INT8 sans multiplication** (`neural_silicon/`).",
            "",
            "## 1. Hypothèses Physiques",
            f"- **Technologie** : SkyWater 130nm CMOS + intégration BEOL memristors 1T1R HfO₂",
            f"- **Encodage différentiel** : $G_{{\\text{{off}}}} = {G_OFF*1e6:.0f}\\,\\mu\\text{{S}}$ (`100 kΩ`), $\\Delta G = {DELTA_G*1e6:.0f}\\,\\mu\\text{{S}}/\\text{{LSB}}$",
            f"- **Tension de lecture** : $V_{{\\text{{read}}}} = {V_READ:.2f}\\,\\text{{V}}$ ($I_{{\\text{{LSB}}}} = {I_LSB*1e6:.1f}\\,\\mu\\text{{A}}$)",
            f"- **Chute résistive (IR drop)** : $R_{{\\text{{wire}}}} = {R_WIRE:.2f}\\,\\Omega/\\text{{cellule}}$",
            f"- **Bruit thermique Johnson-Nyquist** : $T = 300\\,\\text{{K}}$ (27 °C) et $358\\,\\text{{K}}$ (85 °C), bande passante `500 MHz`",
            "",
            "## 2. Exactitude Analogique (Loi d'Ohm / KCL)",
            f"- `FA_I8`, `BW_I8`, `MX_I8`, `DFF_I8`, `BR_I8` : **100 % exact** en nominal (tables exhaustives).",
            f"- `DEC_I8` (16 sous-cellules `12 -> H_k -> 1`) : **{dec_nom_ok}/4096 nominal**, **{dec_300_ok}/4096 @ 300 K**, **{dec_358_ok}/4096 @ 358 K**.",
            "",
            "## 3. Rendement Fonderie Monte-Carlo (`N = " + str(mc_chips) + "` puces / σ)",
            f"> *Note honnête :* `FA_I8`, `BW_I8`, `MX_I8`, `DFF_I8`, `BR_I8` sont testés de façon exhaustive à chaque puce ; `DEC_I8` est vérifié sur {len(dec_mc_rows)} vecteurs critiques RV32IMA+Zicsr/frontières par puce (et sur 4096/4096 en nominal/bruit thermique).",
            "",
            "| $\\sigma_G / G$ | `FA_I8` | `BW_I8` | `MX_I8` | `DFF_I8` | `BR_I8` | `DEC_I8` |",
            "|---|---|---|---|---|---|---|",
        ]
        for sg, yd in yield_rows:
            report_lines.append(
                f"| {sg*100:.1f} % | {yd['FA_I8']:.1f} % | {yd['BW_I8']:.1f} % | "
                f"{yd['MX_I8']:.1f} % | {yd['DFF_I8']:.1f} % | {yd['BR_I8']:.1f} % | {yd['DEC_I8']:.1f} % |"
            )
        report_lines.extend([
            "",
            "## 4. Estimation PPA Honnête (1 cœur RV32IMA neuronal complet @ 130nm)",
            "| Paramètre | Valeur estimée |",
            "|---|---|",
            f"| Cellules ReRAM 1T1R | `{tot_reram:,}` |",
            f"| Transistors CMOS (incluant ~18k bus/CSR/CLINT/UART) | `{tot_mos:,}` |",
            f"| Surface totale die (marge padring +25 %) | `{die_area_mm2:.3f} mm²` |",
            f"| Chemin critique (retenue 32 bits `FA_I8`) | `{crit_path_ns:.1f} ns` |",
            f"| Fréquence d'horloge physique réaliste | `{max_mhz:.2f} MHz` |",
            f"| Énergie typique par instruction | `{e_instr_pj:.2f} pJ/op` |",
            f"| Puissance active estimée | `{power_mw:.2f} mW` |",
            "",
            "## 5. Artefacts générés",
            "- Netlist SPICE analogique : `neural_silicon/neural_core_reram_130nm.sp`",
            "- Floorplan du die + courbe yield : `neural_silicon/neural_silicon_3_4_die.png`",
            "",
            "> **Distinction 3/4 vs 4/4** : ce modèle apporte la validation analogique (KCL, IR drop, bruit thermique, dispersion Monte-Carlo, netlist SPICE et PPA réaliste), mais le palier **4/4** resterait le tape-out physique en fonderie (fabrication réelle sur wafer silicium et mesures à l'oscilloscope).",
            "",
        ])
        report_path = HERE / "SILICON_3_4_REPORT.md"
        report_path.write_text("\n".join(report_lines))

        print(f"\n  Exported SPICE netlist : {spice_path}")
        print(f"  Exported PPA report    : {report_path}")
        print(f"  Exported Die floorplan : {die_png_path} ({die_png_path.stat().st_size:,} bytes)")
    else:
        print("\n  [CI] Skipped overwriting committed SPICE/report/PNG artifacts.")
    print("=" * 74)


if __name__ == "__main__":
    main()

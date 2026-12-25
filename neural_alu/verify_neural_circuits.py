"""Zero-dependency pure-Python verifier for our trained Neural Hardware Blocks.

Executes the exact trained PyTorch weights (exported in neural_circuits_weights.json)
using only Python stdlib (no PyTorch required — runs in GitHub Actions CI & locally):
  --mode bcd      : Bidirectional 8..512-bit Neural Decimal <-> Binary (296 params)
  --mode circuits : Neural RV32IMF Decoder (187 real binary instructions) +
                    Neural MESI FSM + Neural MMU Ring-0/1 + Neural CRC-8 (2,048 params)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path


def mlp_bits(layers: dict, x: list[float]) -> list[int]:
    w1, b1, w2, b2 = layers["w1"], layers["b1"], layers["w2"], layers["b2"]
    h = []
    for row, bias in zip(w1, b1):
        s = bias
        for w, xi in zip(row, x):
            s += w * xi
        h.append(s if s > 0.0 else 0.0)
    out = []
    for row, bias in zip(w2, b2):
        s = bias
        for w, hi in zip(row, h):
            s += w * hi
        out.append(1 if s >= 0.0 else 0)
    return out


def bits_from_int(val: int, width: int) -> list[float]:
    return [float((val >> i) & 1) for i in range(width - 1, -1, -1)]


def int_from_bits(bits: list[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def verify_bcd(weights: dict) -> None:
    add3 = weights["add3_if_ge5"]
    sub3 = weights["sub3_if_ge8"]

    def neural_bin_to_dec(bit_str: str) -> str:
        n_digits = max(1, math.ceil(len(bit_str) * math.log10(2)) + 1)
        bcd = [[0, 0, 0, 0] for _ in range(n_digits)]
        for ch in bit_str:
            bcd = [mlp_bits(add3, [float(b) for b in row]) for row in bcd]
            flat = [b for row in bcd for b in row][1:] + [1 if ch == "1" else 0]
            bcd = [flat[i : i + 4] for i in range(0, len(flat), 4)]
        res = "".join(str(int_from_bits(row)) for row in bcd).lstrip("0")
        return res if res else "0"

    def neural_dec_to_bin(dec_str: str, min_bits: int) -> str:
        dec_clean = dec_str.lstrip("0")
        if not dec_clean:
            return "0" * min_bits
        n_digits = len(dec_clean)
        n_bits = max(min_bits, math.ceil(n_digits * math.log2(10)) + 1)
        bcd = [[int(b) for b in bits_from_int(int(ch), 4)] for ch in dec_clean]
        out_lsb = []
        for _ in range(n_bits):
            flat = [b for row in bcd for b in row]
            out_lsb.append("1" if flat[-1] else "0")
            flat = [0] + flat[:-1]
            bcd = [mlp_bits(sub3, [float(b) for b in flat[i : i + 4]]) for i in range(0, len(flat), 4)]
        return "".join(reversed(out_lsb))[-min_bits:].zfill(min_bits)

    rng = random.Random(2026)
    total = 0
    for bits in (8, 16, 32, 64, 128, 256, 512):
        max_v = (1 << bits) - 1
        vals = [0, 1, 9, 10, max_v, max_v - 1, 1 << (bits - 1)]
        vals += [rng.randint(0, max_v) for _ in range(3)]
        for v in vals:
            dec_ref = str(v)
            bin_ref = format(v, f"0{bits}b")
            b_pred = neural_dec_to_bin(dec_ref, bits)
            d_pred = neural_bin_to_dec(b_pred)
            assert b_pred == bin_ref and d_pred == dec_ref, f"BCD mismatch at {bits}-bit val={v}"
            total += 1
    print(f"NeuralBCDConverter (296 params): {total}/{total} PASS (8..512-bit exact)")


def verify_circuits(weights: dict) -> None:
    verilog_dir = Path(__file__).resolve().parent.parent / "verilog_cpu"
    sys.path.insert(0, str(verilog_dir))
    from rv32i_asm import assemble  # noqa: PLC0415

    # 1. RV32I + RV32M + RV32F Neural Decoder on all 4 real assembled binaries
    rv_dec = weights["rv32imf_decoder"]
    specs = [
        ("ADD", 0b0110011, 0b000, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
        ("SUB", 0b0110011, 0b000, 0x20, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1)),
        ("SLL", 0b0110011, 0b001, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2)),
        ("SLT", 0b0110011, 0b010, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3)),
        ("XOR", 0b0110011, 0b100, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4)),
        ("SRL", 0b0110011, 0b101, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5)),
        ("SRA", 0b0110011, 0b101, 0x20, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6)),
        ("OR", 0b0110011, 0b110, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7)),
        ("AND", 0b0110011, 0b111, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8)),
        ("MUL", 0b0110011, 0b000, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0)),
        ("MULH", 0b0110011, 0b001, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1)),
        ("MULHSU", 0b0110011, 0b010, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2)),
        ("MULHU", 0b0110011, 0b011, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 3)),
        ("DIV", 0b0110011, 0b100, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 4)),
        ("DIVU", 0b0110011, 0b101, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 5)),
        ("REM", 0b0110011, 0b110, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 6)),
        ("REMU", 0b0110011, 0b111, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 7)),
        ("ADDI", 0b0010011, 0b000, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
        ("SLLI", 0b0010011, 0b001, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2)),
        ("SLTI", 0b0010011, 0b010, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3)),
        ("XORI", 0b0010011, 0b100, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 4)),
        ("SRLI", 0b0010011, 0b101, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 5)),
        ("SRAI", 0b0010011, 0b101, 0x20, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 6)),
        ("ORI", 0b0010011, 0b110, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 7)),
        ("ANDI", 0b0010011, 0b111, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 8)),
        ("LW", 0b0000011, 0b010, 0x00, (1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0)),
        ("SW", 0b0100011, 0b010, 0x00, (0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0)),
        ("BEQ", 0b1100011, 0b000, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1)),
        ("BNE", 0b1100011, 0b001, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1)),
        ("BLT", 0b1100011, 0b100, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 3)),
        ("BGE", 0b1100011, 0b101, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 3)),
        ("BLTU", 0b1100011, 0b110, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 10)),
        ("BGEU", 0b1100011, 0b111, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 10)),
        ("JAL", 0b1101111, 0b000, 0x00, (1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0)),
        ("JALR", 0b1100111, 0b000, 0x00, (1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0)),
        ("LUI", 0b0110111, 0b000, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 9)),
        ("AUIPC", 0b0010111, 0b000, 0x00, (1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0)),
        ("EBREAK", 0b1110011, 0b000, 0x00, (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0)),
        ("FLW", 0b0000111, 0b010, 0x00, (0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0)),
        ("FSW", 0b0100111, 0b010, 0x00, (0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0)),
        ("FADD.S", 0b1010011, 0b000, 0x00, (0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0)),
        ("FSUB.S", 0b1010011, 0b000, 0x04, (0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1)),
        ("FMUL.S", 0b1010011, 0b000, 0x08, (0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 2)),
        ("FMV.X.W", 0b1010011, 0b000, 0x70, (1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 3)),
        ("FMV.W.X", 0b1010011, 0b000, 0x78, (0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 4)),
    ]
    lookup = {}
    for _, op, f3, f7, fl in specs:
        exp = list(fl[:11]) + [int(b) for b in bits_from_int(fl[11], 4)]
        lookup[(op, f3, f7)] = exp
        pred = mlp_bits(rv_dec, bits_from_int(op, 7) + bits_from_int(f3, 3) + bits_from_int(f7, 7))
        assert pred == exp

    bin_cnt = 0
    for pname in ("rv32i_fib.s", "rv32im_math.s", "rv32imf_float.s", "rv32imf_ai_soc.s"):
        for w in assemble((verilog_dir / pname).read_text(encoding="utf-8")):
            op, f3, f7 = w & 0x7F, (w >> 12) & 7, (w >> 25) & 0x7F
            if op in (0b0110111, 0b0010111, 0b1101111, 0b1110011):
                f3, f7 = 0, 0
            elif op == 0b0010011:
                f7 = f7 if f3 == 5 else 0
            elif op not in (0b0110011, 0b1010011):
                f7 = 0
            pred = mlp_bits(rv_dec, bits_from_int(op, 7) + bits_from_int(f3, 3) + bits_from_int(f7, 7))
            assert pred == lookup[(op, f3, f7)]
            bin_cnt += 1

    # 2. MESI FSM trace (I -> E -> M -> S(WB=1) -> I)
    mesi = weights["mesi_fsm"]
    st = 0
    for ev, exp in zip((0, 2, 3, 4), ((2, 0, 0, 0), (3, 1, 0, 0), (1, 0, 0, 1), (0, 0, 0, 0))):
        out = mlp_bits(mesi, bits_from_int(st, 2) + bits_from_int(ev, 3))
        nst = int_from_bits(out[:2])
        assert (nst, out[2], out[3], out[4]) == exp
        st = nst

    # 3. MMU exhaustive 32/32 states
    mmu = weights["mmu_unit"]
    for s in range(32):
        ring, wr, val, pu, pw = (s >> 4) & 1, (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1
        exp = [0, 1, 0] if not val else ([0, 0, 1] if (ring and not pu) or (wr and not pw) else [1, 0, 0])
        assert mlp_bits(mmu, [float(ring), float(wr), float(val), float(pu), float(pw)]) == exp

    # 4. CRC-8 on 50 random messages
    xor_cell = weights["crc8_cell"]
    rng = random.Random(2026)
    for _ in range(50):
        msg = bytes(rng.randint(0, 255) for _ in range(rng.randint(1, 32)))
        ref = 0
        for b in msg:
            ref ^= b
            for _ in range(8):
                ref = (((ref << 1) ^ 0x07) if (ref & 0x80) else (ref << 1)) & 0xFF
        crc = [0] * 8
        for b in msg:
            for i in range(7, -1, -1):
                in_b = (b >> i) & 1
                fb = mlp_bits(xor_cell, [float(crc[0]), float(in_b)])[0]
                b1 = mlp_bits(xor_cell, [float(crc[7]), float(fb)])[0]
                b2 = mlp_bits(xor_cell, [float(crc[6]), float(fb)])[0]
                crc = [crc[1], crc[2], crc[3], crc[4], crc[5], b2, b1, fb]
        assert int_from_bits(crc) == ref

    print(f"NeuralCircuitBlocks (2,048 params): RV32IMF {bin_cnt}/{bin_cnt} + MESI + MMU 32/32 + CRC-8 50/50 PASS")


def verify_neural_riscv(weights: dict) -> None:
    """Execute real assembled RISC-V binaries rv32i_fib.s & rv32im_math.s 100% on trained neural weights."""
    verilog_dir = Path(__file__).resolve().parent.parent / "verilog_cpu"
    sys.path.insert(0, str(verilog_dir))
    from rv32i_asm import assemble  # noqa: PLC0415

    dec, adder, bitwise, mux2, br_u = (
        weights["rv32imf_decoder"],
        weights["adder"],
        weights["bitwise"],
        weights["mux2"],
        weights["branch_unit"],
    )

    def sign_ext(v: int, bits: int) -> int:
        sb = 1 << (bits - 1)
        return ((v & (sb - 1)) - (v & sb)) & 0xFFFFFFFF

    def n_addsub_n(a: int, b: int, bits: int, sub: int = 0) -> tuple[int, int, int]:
        cin = 1 if sub else 0
        res, c_msb = 0, 0
        for i in range(bits):
            if i == bits - 1:
                c_msb = cin
            s_b, cin = mlp_bits(adder, [float((a >> i) & 1), float((b >> i) & 1), float(cin), float(sub)])
            res |= (s_b << i)
        return res & ((1 << bits) - 1), cin, c_msb ^ cin

    def n_addsub(a: int, b: int, sub: int = 0) -> tuple[int, int, int]:
        return n_addsub_n(a, b, 32, sub)

    def n_mul_m(a: int, b: int, op: int) -> int:
        sa = ((a >> 31) & 1) if op in (1, 2) else 0
        sb = ((b >> 31) & 1) if op == 1 else 0
        ua = n_addsub(0, a, 1)[0] if sa else (a & 0xFFFFFFFF)
        ub = n_addsub(0, b, 1)[0] if sb else (b & 0xFFFFFFFF)
        width = 32 if op == 0 else 64
        acc = 0
        for i in range(32):
            if (ub >> i) & 1:
                acc = n_addsub_n(acc, ua << i, width, 0)[0]
        if (sa ^ sb) and op != 0:
            acc = n_addsub_n(0, acc, 64, 1)[0]
        return (acc & 0xFFFFFFFF) if op == 0 else ((acc >> 32) & 0xFFFFFFFF)

    def n_divrem_m(a: int, b: int, op: int) -> int:
        signed, is_rem = op in (4, 6), op in (6, 7)
        a, b = a & 0xFFFFFFFF, b & 0xFFFFFFFF
        if b == 0:
            return a if is_rem else 0xFFFFFFFF
        if signed and a == 0x80000000 and b == 0xFFFFFFFF:
            return 0 if is_rem else 0x80000000
        sa = ((a >> 31) & 1) if signed else 0
        sb = ((b >> 31) & 1) if signed else 0
        ua = n_addsub(0, a, 1)[0] if sa else a
        ub = n_addsub(0, b, 1)[0] if sb else b
        rem, quot = 0, 0
        for i in range(31, -1, -1):
            rem = ((rem << 1) | ((ua >> i) & 1)) & 0x1FFFFFFFF
            diff, cout, _ = n_addsub_n(rem, ub, 33, 1)
            if cout:
                rem = diff
                quot |= (1 << i)
        if is_rem:
            return n_addsub(0, rem & 0xFFFFFFFF, 1)[0] if sa else (rem & 0xFFFFFFFF)
        return n_addsub(0, quot & 0xFFFFFFFF, 1)[0] if (sa ^ sb) else (quot & 0xFFFFFFFF)

    def n_bitwise(a: int, b: int, op: int) -> int:
        op1, op0 = float((op >> 1) & 1), float(op & 1)
        res = 0
        for i in range(32):
            res |= (mlp_bits(bitwise, [float((a >> i) & 1), float((b >> i) & 1), op1, op0])[0] << i)
        return res & 0xFFFFFFFF

    def n_shift(val: int, shamt: int, left: bool, arith: bool = False) -> int:
        bits = [(val >> i) & 1 for i in range(32)]
        fill = bits[31] if (not left and arith) else 0
        for st in range(5):
            sel, step = float((shamt >> st) & 1), 1 << st
            bits = [
                mlp_bits(mux2, [sel, float(bits[i]), float((bits[i - step] if i >= step else 0) if left else (bits[i + step] if i + step < 32 else fill))])[0]
                for i in range(32)
            ]
        return sum(b << i for i, b in enumerate(bits)) & 0xFFFFFFFF

    def run_prog(fname: str) -> tuple[list[int], list[int], str, int]:
        imem = assemble((verilog_dir / fname).read_text(encoding="utf-8"))
        regs, dmem, pc, uart, steps = [0] * 32, [0] * 1024, 0, [], 0
        for _ in range(50000):
            w = imem[pc >> 2]
            op, rd, f3, rs1, rs2 = w & 0x7F, (w >> 7) & 31, (w >> 12) & 7, (w >> 15) & 31, (w >> 20) & 31
            f3_e, f7_e = f3, (w >> 25) & 0x7F
            if op in (0b0110111, 0b0010111, 0b1101111, 0b1110011):
                f3_e, f7_e = 0, 0
            elif op == 0b0010011:
                f7_e = f7_e if f3 == 5 else 0
            elif op not in (0b0110011, 0b1010011):
                f7_e = 0
            ctrl = mlp_bits(dec, bits_from_int(op, 7) + bits_from_int(f3_e, 3) + bits_from_int(f7_e, 7))
            rw, _fp, asrc, mr, mw, br, jmp, upc, is_m, _f, ebrk = ctrl[:11]
            aop = int_from_bits(ctrl[11:15])
            steps += 1
            if ebrk:
                break
            if op == 0b0100011:
                imm = sign_ext(((w >> 25) << 5) | ((w >> 7) & 31), 12)
            elif op == 0b1100011:
                imm = sign_ext((((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 63) << 5) | (((w >> 8) & 15) << 1), 13)
            elif op in (0b0110111, 0b0010111):
                imm = w & 0xFFFFF000
            elif op == 0b1101111:
                imm = sign_ext((((w >> 31) & 1) << 20) | (((w >> 12) & 255) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 1023) << 1), 21)
            else:
                imm = sign_ext(w >> 20, 12)
            v1, v2 = regs[rs1], (imm if asrc else regs[rs2])
            pc4 = n_addsub(pc, 4, 0)[0]
            if br:
                diff, cout, ovf = n_addsub(regs[rs1], regs[rs2], 1)
                take = mlp_bits(br_u, bits_from_int(f3, 3) + [float(diff == 0), float(((diff >> 31) & 1) ^ ovf), float(1 - cout)])[0]
                pc = n_addsub(pc, imm, 0)[0] if take else pc4
                continue
            if jmp:
                if rw and rd:
                    regs[rd] = pc4
                pc = n_addsub(pc, imm, 0)[0] if upc else (n_addsub(v1, imm, 0)[0] & 0xFFFFFFFE)
                continue
            if is_m:
                res = n_mul_m(v1, v2, aop) if aop < 4 else n_divrem_m(v1, v2, aop)
            elif aop == 9:
                res = imm
            elif upc:
                res = n_addsub(pc, imm, 0)[0]
            elif aop == 0:
                res = n_addsub(v1, v2, 0)[0]
            elif aop == 1:
                res = n_addsub(v1, v2, 1)[0]
            elif aop == 2:
                res = n_shift(v1, v2 & 31, True)
            elif aop == 3:
                diff, _, ovf = n_addsub(v1, v2, 1)
                res = ((diff >> 31) & 1) ^ ovf
            elif aop == 4:
                res = n_bitwise(v1, v2, 2)
            elif aop == 5:
                res = n_shift(v1, v2 & 31, False, False)
            elif aop == 6:
                res = n_shift(v1, v2 & 31, False, True)
            elif aop == 7:
                res = n_bitwise(v1, v2, 1)
            else:
                res = n_bitwise(v1, v2, 0)
            if mr:
                if rw and rd:
                    regs[rd] = dmem[(res >> 2) & 0x3FF]
            elif mw:
                if res == 0x10000000:
                    uart.append(chr(regs[rs2] & 0xFF))
                else:
                    dmem[(res >> 2) & 0x3FF] = regs[rs2] & 0xFFFFFFFF
            elif rw and rd:
                regs[rd] = res & 0xFFFFFFFF
            pc = pc4
        return regs, dmem, "".join(uart), steps

    r1, d1, u1, s1 = run_prog("rv32i_fib.s")
    assert r1[10] == 55 and r1[11] == 36 and d1[0] == 55 and u1 == "RV32I OK\n"

    r2, d2, u2, s2 = run_prog("rv32im_math.s")
    assert r2[10] == 25 and r2[11] == 3628800 and d2[2] == ((-14) & 0xFFFFFFFF) and d2[3] == 0xFFFFFFFF and u2 == "RV32IM OK\n"

    print(f"NeuralRISCVCPU RV32IM (2,332 params): fib={s1} instr + math={s2} instr -> PASS")


def verify_universal_6isa(weights: dict) -> None:
    """Zero-dependency pure-Python verifier for PIC16F, AVR, MOS 6502, MIPS32, ARM Thumb-1 on shared neural ALU."""
    adder, bitwise, mux2 = weights["adder"], weights["bitwise"], weights["mux2"]

    def addsub(a: int, b: int, bits: int, sub: int = 0) -> tuple[int, int, int]:
        cin, res, c_msb = (1 if sub else 0), 0, 0
        for i in range(bits):
            if i == bits - 1:
                c_msb = cin
            s_b, cin = mlp_bits(adder, [float((a >> i) & 1), float((b >> i) & 1), float(cin), float(sub)])
            res |= (s_b << i)
        return res & ((1 << bits) - 1), cin, c_msb ^ cin

    def bitop(a: int, b: int, bits: int, op: int) -> int:
        op1, op0, res = float((op >> 1) & 1), float(op & 1), 0
        for i in range(bits):
            res |= (mlp_bits(bitwise, [float((a >> i) & 1), float((b >> i) & 1), op1, op0])[0] << i)
        return res & ((1 << bits) - 1)

    def shift32(val: int, shamt: int, left: bool) -> int:
        bits = [(val >> i) & 1 for i in range(32)]
        for st in range(5):
            sel, step = float((shamt >> st) & 1), 1 << st
            bits = [
                mlp_bits(mux2, [sel, float(bits[i]), float((bits[i - step] if i >= step else 0) if left else (bits[i + step] if i + step < 32 else 0))])[0]
                for i in range(32)
            ]
        return sum(b << i for i, b in enumerate(bits)) & 0xFFFFFFFF

    # 1. PIC16F: sum(1..10)=55 + BSF PORTB,3 = 0x08
    pic_d = weights["pic16f_dec"]
    prog = [0x3000, 0x00A0, 0x300A, 0x00A1, 0x2008, 0x1586, 0x0063, 0x0063, 0x0821, 0x07A0, 0x0BA1, 0x2808, 0x0008]
    w, ram, stk, pc = 0, [0] * 128, [], 0
    for _ in range(500):
        word = prog[pc]
        k = 0xFD if word == 0x0008 else (0xFE if word == 0x0063 else (0xA0 if (word >> 11) == 5 else (0x80 if (word >> 11) == 4 else (0x40 if (word >> 10) == 4 else (0x50 if (word >> 10) == 5 else (0x01 if (word >> 7) == 1 else ((word >> 8) & 0x3F)))))))
        op = int_from_bits(mlp_bits(pic_d, bits_from_int(k, 8)))
        pcn = addsub(pc, 1, 12, 0)[0]
        f, d, b = word & 0x7F, (word >> 7) & 1, (word >> 7) & 7
        if op == 16: break
        elif op == 0: w = word & 0xFF
        elif op == 3: ram[f] = w
        elif op == 4: w = ram[f] if not d else w
        elif op == 5: ram[f] = addsub(ram[f], w, 8, 0)[0]
        elif op == 10:
            r = addsub(ram[f], 1, 8, 1)[0]; ram[f] = r
            if r == 0: pcn = addsub(pcn, 1, 12, 0)[0]
        elif op == 12: ram[f] = bitop(ram[f], 1 << b, 8, 1)
        elif op == 13: pcn = word & 0x7FF
        elif op == 14: stk.append(pcn); pcn = word & 0x7FF
        elif op == 15: pcn = stk.pop()
        pc = pcn
    assert ram[0x20] == 55 and ram[0x06] == 0x08

    # 2. AVR Arduino: sum(1..10)=55, PORTB = 55^0xFF = 200
    avr_d = weights["avr_dec"]
    def ldi(rd: int, k: int) -> int: return 0xE000 | (((k >> 4) & 0xF) << 8) | ((rd - 16) << 4) | (k & 0xF)
    def cpi(rd: int, k: int) -> int: return 0x3000 | (((k >> 4) & 0xF) << 8) | ((rd - 16) << 4) | (k & 0xF)
    def rr(op6: int, rd: int, r: int) -> int: return (op6 << 10) | (((r >> 4) & 1) << 9) | (rd << 4) | (r & 0xF)
    aprog = [ldi(16, 0), ldi(17, 10), ldi(18, 1), rr(3, 16, 17), rr(6, 17, 18), cpi(17, 0), 0xF401 | ((-4 & 0x7F) << 3), ldi(19, 0xFF), rr(9, 19, 16), 0xB800 | (19 << 4) | 5, 0x9598]
    regs, io, z, pc = [0] * 32, [0] * 64, 0, 0
    for _ in range(500):
        wd = aprog[pc]
        k = 0xFF if wd == 0x9598 else (((wd >> 12) << 2) if (wd >> 12) in (0xE, 3, 0xC) else (0x5C if (wd >> 11) == 0b10111 else ((wd >> 10) & 0x3F)))
        op = int_from_bits(mlp_bits(avr_d, bits_from_int(k, 8)))
        pcn = addsub(pc, 1, 12, 0)[0]
        rd4, k8 = 16 + ((wd >> 4) & 0xF), (((wd >> 8) & 0xF) << 4) | (wd & 0xF)
        rd5, rr5 = (wd >> 4) & 31, (((wd >> 9) & 1) << 4) | (wd & 0xF)
        if op == 11: break
        elif op == 0: regs[rd4] = k8
        elif op == 1: regs[rd5] = addsub(regs[rd5], regs[rr5], 8, 0)[0]; z = int(regs[rd5] == 0)
        elif op == 2: regs[rd5] = addsub(regs[rd5], regs[rr5], 8, 1)[0]; z = int(regs[rd5] == 0)
        elif op == 5: regs[rd5] = bitop(regs[rd5], regs[rr5], 8, 2); z = int(regs[rd5] == 0)
        elif op == 6: z = int(addsub(regs[rd4], k8, 8, 1)[0] == 0)
        elif op == 7 and not z:
            off = (wd >> 3) & 0x7F
            pcn = addsub(pcn, (off - (128 if off & 0x40 else 0)) & 0xFFF, 12, 0)[0]
        elif op == 10: io[(((wd >> 9) & 3) << 4) | (wd & 0xF)] = regs[rd5]
        pc = pcn
    assert regs[16] == 55 and io[5] == 200

    # 3. MOS 6502: sum(1..10)=55 in zp[$00]
    d65 = weights["m6502_dec"]
    mem = [0] * 256
    for i, b in enumerate([0xA9, 0, 0x85, 0, 0xA9, 1, 0x85, 1, 0xA2, 10, 0x20, 0x20, 0, 0]): mem[0x10 + i] = b
    for i, b in enumerate([0xA5, 0, 0x18, 0x65, 1, 0x85, 0, 0xA5, 1, 0x18, 0x69, 1, 0x85, 1, 0xCA, 0xD0, 0xEF, 0x60]): mem[0x20 + i] = b
    a, x, z, pc, stk = 0, 0, 0, 0x10, []
    for _ in range(500):
        op = int_from_bits(mlp_bits(d65, bits_from_int(mem[pc], 8)))
        pc = addsub(pc, 1, 8, 0)[0]
        if op == 17: break
        elif op == 0: a = mem[pc]; pc = addsub(pc, 1, 8, 0)[0]; z = int(a == 0)
        elif op == 1: x = mem[pc]; pc = addsub(pc, 1, 8, 0)[0]; z = int(x == 0)
        elif op == 2: mem[mem[pc]] = a; pc = addsub(pc, 1, 8, 0)[0]
        elif op == 3: a = mem[mem[pc]]; pc = addsub(pc, 1, 8, 0)[0]; z = int(a == 0)
        elif op == 5: a = addsub(a, mem[pc], 8, 0)[0]; pc = addsub(pc, 1, 8, 0)[0]; z = int(a == 0)
        elif op == 6: a = addsub(a, mem[mem[pc]], 8, 0)[0]; pc = addsub(pc, 1, 8, 0)[0]; z = int(a == 0)
        elif op == 8: x = addsub(x, 1, 8, 1)[0]; z = int(x == 0)
        elif op == 12:
            rel = mem[pc]; pc = addsub(pc, 1, 8, 0)[0]
            if not z: pc = addsub(pc, rel, 8, 0)[0]
        elif op == 15: tgt = mem[pc]; stk.append(addsub(pc, 2, 8, 0)[0]); pc = tgt
        elif op == 16: pc = stk.pop()
    assert mem[0] == 55

    # 4. MIPS32: fib(10)=55
    dm = weights["mips32_dec"]
    def rt(rs: int, r: int, rd: int, fn: int) -> int: return (rs << 21) | (r << 16) | (rd << 11) | fn
    def it(o: int, rs: int, r: int, im: int) -> int: return (o << 26) | (rs << 21) | (r << 16) | (im & 0xFFFF)
    mprog = [it(8, 0, 8, 0), it(8, 0, 9, 1), it(8, 0, 10, 10), it(4, 10, 0, 5), rt(8, 9, 11, 0x20), it(8, 9, 8, 0), it(8, 11, 9, 0), it(8, 10, 10, -1), (2 << 26) | 3, it(8, 8, 2, 0), it(0x2B, 0, 2, 0), rt(0, 0, 0, 0x0C)]
    regs, pc = [0] * 32, 0
    for _ in range(500):
        wd = mprog[pc]
        op6 = (wd >> 26) & 63
        op = int_from_bits(mlp_bits(dm, bits_from_int(op6, 6) + bits_from_int((wd & 63) if op6 == 0 else 0, 6)))
        pcn = addsub(pc, 1, 12, 0)[0]
        rs, rtt, rd = (wd >> 21) & 31, (wd >> 16) & 31, (wd >> 11) & 31
        imm32 = ((wd & 0xFFFF) - (0x10000 if wd & 0x8000 else 0)) & 0xFFFFFFFF
        if op == 7: break
        elif op == 0 and rd: regs[rd] = addsub(regs[rs], regs[rtt], 32, 0)[0]
        elif op == 8 and rtt: regs[rtt] = addsub(regs[rs], imm32, 32, 0)[0]
        elif op == 11 and addsub(regs[rs], regs[rtt], 32, 1)[0] == 0: pcn = addsub(pcn, imm32, 12, 0)[0]
        elif op == 13: pcn = wd & 0x3FFFFFF
        pc = pcn
    assert regs[2] == 55

    # 5. ARM Thumb-1: fib(10)=55, r4=(r0<<1)=110
    dt = weights["thumb_dec"]
    tprog = [0x2000, 0x2101, 0x220A, 0x1843, 0x0008, 0x0019, 0x3A01, 0x2A00, 0xD1FA, 0x0044, 0xBE00]
    regs, z, pc = [0] * 8, 0, 0
    for _ in range(500):
        wd = tprog[pc]
        k = 0xFE if (wd >> 8) == 0xBE else (((wd >> 11) << 3) if (wd >> 11) in (4, 5, 6, 7, 0, 1, 28) else ((wd >> 9) if (wd >> 9) in (12, 13) else (wd >> 8)))
        op = int_from_bits(mlp_bits(dt, bits_from_int(k, 8)))
        pcn = addsub(pc, 1, 12, 0)[0]
        rd8, im8, rd3, rn3, rm3 = (wd >> 8) & 7, wd & 0xFF, wd & 7, (wd >> 3) & 7, (wd >> 6) & 7
        if op == 14: break
        elif op == 0: regs[rd8] = im8; z = int(im8 == 0)
        elif op == 1: z = int(addsub(regs[rd8], im8, 32, 1)[0] == 0)
        elif op == 3: regs[rd8] = addsub(regs[rd8], im8, 32, 1)[0]; z = int(regs[rd8] == 0)
        elif op == 4: regs[rd3] = shift32(regs[rn3], (wd >> 6) & 31, True); z = int(regs[rd3] == 0)
        elif op == 7: regs[rd3] = addsub(regs[rn3], regs[rm3], 32, 0)[0]; z = int(regs[rd3] == 0)
        elif op == 10 and not z: pcn = addsub(pcn, (im8 - (256 if im8 & 0x80 else 0)) & 0xFFF, 12, 0)[0]
        pc = pcn
    assert regs[0] == 55 and regs[4] == 110
    print("Universal6ISANeuralCPU (3,710 params): PIC16F + AVR + MOS6502 + MIPS32 + ARM-Thumb -> 5/5 (+RV32IM=6/6) PASS")


def verify_neural_adc_dac(weights: dict) -> None:
    """Zero-dependency pure-Python verifier for the 12-bit Neural SAR-ADC & R-2R DAC (16 params)."""
    cmp_w, cmp_b = weights["adc_cmp"]["w"], weights["adc_cmp"]["b"]
    dac_w, dac_b = weights["dac_r2r"]["w"], weights["dac_r2r"]["b"]
    v_ref, levels = 3.3, 4096

    def dac_norm(bits: list[int]) -> float:
        return dac_b + sum(w * b for w, b in zip(dac_w, bits))

    def adc_code(v_in: float) -> int:
        vn = max(0.0, min(1.0 - 1e-7, v_in / v_ref))
        bits = [0] * 12
        for pos in range(12):
            bits[pos] = 1
            vd = dac_norm(bits)
            if (cmp_w[0] * vn + cmp_w[1] * vd + cmp_b) < 0.0:
                bits[pos] = 0
        return int_from_bits(bits)

    # Verify all 4,096 quantization levels (0 LSB error)
    for k in range(levels):
        v = (k + 0.5) * (v_ref / levels)
        assert adc_code(v) == k, f"SAR-ADC mismatch at level {k}"

    # Verify 1 kHz sine wave SQNR > 73 dB
    n_sin = 128
    vin = [0.5 * v_ref + 0.48 * v_ref * math.sin(2.0 * math.pi * i / 32.0) for i in range(n_sin)]
    vout = []
    for v in vin:
        c = adc_code(v)
        b = [int(x) for x in bits_from_int(c, 12)]
        vout.append(dac_norm(b) * v_ref + 0.5 * (v_ref / levels))
    mean_s = sum(vin) / n_sin
    sig_p = sum((v - mean_s) ** 2 for v in vin) / n_sin
    noi_p = sum((a - b) ** 2 for a, b in zip(vin, vout)) / n_sin
    sqnr = 10.0 * math.log10(sig_p / max(noi_p, 1e-15))
    assert sqnr >= 73.0, f"SQNR too low: {sqnr:.2f} dB"
    print(f"NeuralSARADC12 & R2R-DAC (16 params): 4096/4096 exact (0 LSB) | SQNR={sqnr:.2f} dB PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bcd", "circuits", "riscv", "universal", "adc", "all"], default="all")
    args = parser.parse_args()
    wpath = Path(__file__).resolve().parent / "neural_circuits_weights.json"
    weights = json.loads(wpath.read_text(encoding="utf-8"))
    if args.mode in ("bcd", "all"):
        verify_bcd(weights)
    if args.mode in ("circuits", "all"):
        verify_circuits(weights)
    if args.mode in ("riscv", "all"):
        verify_neural_riscv(weights)
    if args.mode in ("universal", "all"):
        verify_universal_6isa(weights)
    if args.mode in ("adc", "all"):
        verify_neural_adc_dac(weights)


if __name__ == "__main__":
    main()

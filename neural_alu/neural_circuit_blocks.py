"""Neural Electronic Circuit Suite: 4 real CPU/SoC hardware blocks learned to 100.00% exact.

Trains compact neural networks to replicate four core digital hardware blocks
from our Verilog RISC-V / OS / Coherent-Cache SoC:
  1. NeuralRV32IDecoder : RISC-V RV32I instruction decoder (11-bit -> 11 control signals)
  2. NeuralMESIFSM      : Dual-Core MESI Cache Coherency FSM (5-bit -> 5-bit state/bus)
  3. NeuralMMUUnit      : Ring-0/1 MMU Page Protection Unit (5-bit -> 3-bit allow/fault)
  4. NeuralCRC8Engine   : Bit-serial CRC-8 (poly 0x07) hardware engine (arbitrary message length)
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import torch
import torch.nn as nn


def bits_from_int(val: int, width: int) -> list[float]:
    return [float((val >> i) & 1) for i in range(width - 1, -1, -1)]


def int_from_bits(bits: list[int]) -> int:
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


class NeuralLogicBlock(nn.Module):
    """Compact 2-layer ReLU MLP learning an exact digital hardware truth table."""

    def __init__(self, in_bits: int, hidden: int, out_bits: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_bits, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_bits),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def forward_bits(self, x: torch.Tensor) -> torch.Tensor:
        return (self.net(x) >= 0.0).to(x.dtype)


def train_truth_table(
    model: NeuralLogicBlock,
    x_rows: list[list[float]],
    y_rows: list[list[float]],
    name: str,
    max_epochs: int = 4000,
    lr: float = 0.025,
) -> tuple[float, int]:
    x = torch.tensor(x_rows, dtype=torch.float32)
    y = torch.tensor(y_rows, dtype=torch.float32)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, max_epochs + 1):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()

        if epoch % 100 == 0:
            with torch.no_grad():
                preds = model.forward_bits(x)
                exact = (preds == y).all(dim=1).float().mean().item()
            if exact == 1.0 and loss.item() < 1e-3:
                return exact, epoch

    with torch.no_grad():
        preds = model.forward_bits(x)
        exact = (preds == y).all(dim=1).float().mean().item()
    return exact, max_epochs


# =============================================================================
# 1. Full RISC-V RV32I + RV32M + RV32F Instruction Decoder (44 instructions)
# =============================================================================
def extract_rv32imf_decode_bits(word: int) -> list[float]:
    """Extract canonical (opcode[6:0], funct3[2:0], funct7[6:0]) = 17 bits from a 32-bit RISC-V word."""
    op = word & 0x7F
    f3 = (word >> 12) & 0x7
    f7 = (word >> 25) & 0x7F
    # Mask immediate bits that share bit positions with funct3/funct7 in U/J/I/S/B formats
    if op in (0b0110111, 0b0010111, 0b1101111, 0b1110011):
        f3, f7 = 0, 0
    elif op == 0b0010011:
        f7 = f7 if f3 == 0b101 else 0
    elif op not in (0b0110011, 0b1010011):
        f7 = 0
    return bits_from_int(op, 7) + bits_from_int(f3, 3) + bits_from_int(f7, 7)


def build_rv32imf_decoder_table() -> tuple[list[list[float]], list[list[float]], dict[tuple[int, int, int], tuple[str, list[float]]]]:
    """Returns (X, Y, lookup) for all 44 RV32I + RV32M + RV32F instructions supported by rv32i_asm.py.
    X (17 bits): opcode[6:0], funct3[2:0], funct7[6:0]
    Y (15 bits): rw, fp_rw, asrc, mr, mw, br, jmp, upc, is_m, is_f, is_ebrk, alu_op[3:0]
    """
    specs = [
        # --- RV32I R-type (9) ---
        ("ADD",     0b0110011, 0b000, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
        ("SUB",     0b0110011, 0b000, 0x20, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1)),
        ("SLL",     0b0110011, 0b001, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2)),
        ("SLT",     0b0110011, 0b010, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3)),
        ("XOR",     0b0110011, 0b100, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4)),
        ("SRL",     0b0110011, 0b101, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5)),
        ("SRA",     0b0110011, 0b101, 0x20, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6)),
        ("OR",      0b0110011, 0b110, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7)),
        ("AND",     0b0110011, 0b111, 0x00, (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8)),
        # --- RV32M Multiply/Divide Extension (8) ---
        ("MUL",     0b0110011, 0b000, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0)),
        ("MULH",    0b0110011, 0b001, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1)),
        ("MULHSU",  0b0110011, 0b010, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2)),
        ("MULHU",   0b0110011, 0b011, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 3)),
        ("DIV",     0b0110011, 0b100, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 4)),
        ("DIVU",    0b0110011, 0b101, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 5)),
        ("REM",     0b0110011, 0b110, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 6)),
        ("REMU",    0b0110011, 0b111, 0x01, (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 7)),
        # --- RV32I I-type ALU (8) ---
        ("ADDI",    0b0010011, 0b000, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
        ("SLLI",    0b0010011, 0b001, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2)),
        ("SLTI",    0b0010011, 0b010, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3)),
        ("XORI",    0b0010011, 0b100, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 4)),
        ("SRLI",    0b0010011, 0b101, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 5)),
        ("SRAI",    0b0010011, 0b101, 0x20, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 6)),
        ("ORI",     0b0010011, 0b110, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 7)),
        ("ANDI",    0b0010011, 0b111, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 8)),
        # --- RV32I Memory, Branches, Jumps, Upper, System (12) ---
        ("LW",      0b0000011, 0b010, 0x00, (1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0)),
        ("SW",      0b0100011, 0b010, 0x00, (0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0)),
        ("BEQ",     0b1100011, 0b000, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1)),
        ("BNE",     0b1100011, 0b001, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1)),
        ("BLT",     0b1100011, 0b100, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 3)),
        ("BGE",     0b1100011, 0b101, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 3)),
        ("BLTU",    0b1100011, 0b110, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 10)),
        ("BGEU",    0b1100011, 0b111, 0x00, (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 10)),
        ("JAL",     0b1101111, 0b000, 0x00, (1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0)),
        ("JALR",    0b1100111, 0b000, 0x00, (1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0)),
        ("LUI",     0b0110111, 0b000, 0x00, (1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 9)),
        ("AUIPC",   0b0010111, 0b000, 0x00, (1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0)),
        ("EBREAK",  0b1110011, 0b000, 0x00, (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0)),
        # --- RV32F Single-Precision IEEE-754 Float Extension (7) ---
        ("FLW",     0b0000111, 0b010, 0x00, (0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0)),
        ("FSW",     0b0100111, 0b010, 0x00, (0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0)),
        ("FADD.S",  0b1010011, 0b000, 0x00, (0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0)),
        ("FSUB.S",  0b1010011, 0b000, 0x04, (0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1)),
        ("FMUL.S",  0b1010011, 0b000, 0x08, (0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 2)),
        ("FMV.X.W", 0b1010011, 0b000, 0x70, (1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 3)),
        ("FMV.W.X", 0b1010011, 0b000, 0x78, (0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 4)),
    ]
    x_rows, y_rows = [], []
    lookup: dict[tuple[int, int, int], tuple[str, list[float]]] = {}
    for name, op, f3, f7, flags in specs:
        rw, fp_rw, asrc, mr, mw, br, jmp, upc, is_m, is_f, is_ebrk, aop = flags
        x = bits_from_int(op, 7) + bits_from_int(f3, 3) + bits_from_int(f7, 7)
        y = [float(rw), float(fp_rw), float(asrc), float(mr), float(mw), float(br),
             float(jmp), float(upc), float(is_m), float(is_f), float(is_ebrk)] + bits_from_int(aop, 4)
        x_rows.append(x)
        y_rows.append(y)
        lookup[(op, f3, f7)] = (name, y)
    return x_rows, y_rows, lookup


# =============================================================================
# 2. Dual-Core MESI Cache Coherency FSM
# =============================================================================
MESI_NAMES = ["I", "S", "E", "M"]
MESI_EVENTS = ["PR_RD_EXCL", "PR_RD_SH", "PR_WR", "BUS_RD", "BUS_RDX", "BUS_UPGR"]


def build_mesi_table() -> tuple[list[list[float]], list[list[float]]]:
    """X (5 bits): state[1:0], event[2:0]
       Y (5 bits): next_state[1:0], cache_hit, bus_inv, bus_wb
    """
    I, S, E, M = 0, 1, 2, 3
    transitions = {
        (I, 0): (E, 0, 0, 0), (I, 1): (S, 0, 0, 0), (I, 2): (M, 0, 1, 0),
        (I, 3): (I, 0, 0, 0), (I, 4): (I, 0, 0, 0), (I, 5): (I, 0, 0, 0),
        (S, 0): (S, 1, 0, 0), (S, 1): (S, 1, 0, 0), (S, 2): (M, 1, 1, 0),
        (S, 3): (S, 0, 0, 0), (S, 4): (I, 0, 0, 0), (S, 5): (I, 0, 0, 0),
        (E, 0): (E, 1, 0, 0), (E, 1): (E, 1, 0, 0), (E, 2): (M, 1, 0, 0),
        (E, 3): (S, 0, 0, 0), (E, 4): (I, 0, 0, 0), (E, 5): (I, 0, 0, 0),
        (M, 0): (M, 1, 0, 0), (M, 1): (M, 1, 0, 0), (M, 2): (M, 1, 0, 0),
        (M, 3): (S, 0, 0, 1), (M, 4): (I, 0, 0, 1), (M, 5): (I, 0, 0, 1),
    }
    x_rows, y_rows = [], []
    for (st, ev), (nst, hit, inv, wb) in transitions.items():
        x_rows.append(bits_from_int(st, 2) + bits_from_int(ev, 3))
        y_rows.append(bits_from_int(nst, 2) + [float(hit), float(inv), float(wb)])
    return x_rows, y_rows


# =============================================================================
# 3. Ring-0/1 MMU Memory Protection Unit (exhaustive 32/32 states)
# =============================================================================
def build_mmu_table() -> tuple[list[list[float]], list[list[float]]]:
    x_rows, y_rows = [], []
    for s in range(32):
        ring, is_wr, valid, p_user, p_wr = (s >> 4) & 1, (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1
        if not valid:
            allow, pf, privf = 0, 1, 0
        elif (ring == 1 and not p_user) or (is_wr == 1 and not p_wr):
            allow, pf, privf = 0, 0, 1
        else:
            allow, pf, privf = 1, 0, 0
        x_rows.append([float(ring), float(is_wr), float(valid), float(p_user), float(p_wr)])
        y_rows.append([float(allow), float(pf), float(privf)])
    return x_rows, y_rows


# =============================================================================
# 4. Neural CRC-8 Engine (poly 0x07, arbitrary message length)
# =============================================================================
def build_xor_cell_table() -> tuple[list[list[float]], list[list[float]]]:
    return [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], [[0.0], [1.0], [1.0], [0.0]]


def ref_crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (((crc << 1) ^ 0x07) if (crc & 0x80) else (crc << 1)) & 0xFF
    return crc


@torch.no_grad()
def neural_crc8(xor_cell: NeuralLogicBlock, data: bytes) -> int:
    crc = [0.0] * 8
    for byte in data:
        for i in range(7, -1, -1):
            in_bit = float((byte >> i) & 1)
            fb = float(xor_cell.forward_bits(torch.tensor([[crc[0], in_bit]])).item())
            b1 = float(xor_cell.forward_bits(torch.tensor([[crc[7], fb]])).item())
            b2 = float(xor_cell.forward_bits(torch.tensor([[crc[6], fb]])).item())
            crc = [crc[1], crc[2], crc[3], crc[4], crc[5], b2, b1, fb]
    return int_from_bits([int(b) for b in crc])


def main() -> None:
    import sys
    verilog_dir = Path(__file__).resolve().parent.parent / "verilog_cpu"
    sys.path.insert(0, str(verilog_dir))
    from rv32i_asm import assemble  # noqa: PLC0415

    torch.manual_seed(42)
    t0 = time.perf_counter()

    # 1. Train Full RISC-V RV32I + RV32M + RV32F Decoder (45 instructions)
    rv_x, rv_y, rv_lookup = build_rv32imf_decoder_table()
    rv_dec = NeuralLogicBlock(17, 48, 15)
    rv_acc, rv_ep = train_truth_table(rv_dec, rv_x, rv_y, "NeuralRV32IMFDecoder")
    rv_params = sum(p.numel() for p in rv_dec.parameters())

    # 2. Train MESI Coherency FSM
    mesi_x, mesi_y = build_mesi_table()
    mesi_fsm = NeuralLogicBlock(5, 24, 5)
    mesi_acc, mesi_ep = train_truth_table(mesi_fsm, mesi_x, mesi_y, "NeuralMESIFSM")
    mesi_params = sum(p.numel() for p in mesi_fsm.parameters())

    # 3. Train MMU Protection Unit
    mmu_x, mmu_y = build_mmu_table()
    mmu_unit = NeuralLogicBlock(5, 16, 3)
    mmu_acc, mmu_ep = train_truth_table(mmu_unit, mmu_x, mmu_y, "NeuralMMUUnit")
    mmu_params = sum(p.numel() for p in mmu_unit.parameters())

    # 4. Train CRC-8 Neural Engine (XOR cell)
    xor_x, xor_y = build_xor_cell_table()
    xor_cell = NeuralLogicBlock(2, 8, 1)
    xor_acc, xor_ep = train_truth_table(xor_cell, xor_x, xor_y, "NeuralCRC8Cell")
    xor_params = sum(p.numel() for p in xor_cell.parameters())

    train_s = time.perf_counter() - t0
    total_params = rv_params + mesi_params + mmu_params + xor_params

    print("=== Neural Electronic Circuit Suite Training Summary ===")
    print(f"  1. NeuralRV32IMFDecoder : {rv_params:4d} params | ep={rv_ep:4d} | {rv_acc*100:.2f}% exact ({len(rv_lookup)}/{len(rv_lookup)} RV32I/M/F instructions)")
    print(f"  2. NeuralMESIFSM        : {mesi_params:4d} params | ep={mesi_ep:4d} | {mesi_acc*100:.2f}% exact (24/24 MESI transitions)")
    print(f"  3. NeuralMMUUnit        : {mmu_params:4d} params | ep={mmu_ep:4d} | {mmu_acc*100:.2f}% exact (32/32 Ring-0/1 MMU states)")
    print(f"  4. NeuralCRC8Engine     : {xor_params:4d} params | ep={xor_ep:4d} | {xor_acc*100:.2f}% exact (CRC-8 poly 0x07)")
    print(f"  TOTAL                   : {total_params:4d} params trained in {train_s:.2f}s")

    assert rv_acc == 1.0 and mesi_acc == 1.0 and mmu_acc == 1.0 and xor_acc == 1.0

    # A. Live verification on ALL 4 real RISC-V binaries in verilog_cpu/
    print("\n=== Live Neural Decoding of Real Assembled RISC-V Binaries ===")
    total_words = 0
    total_ok = 0
    showcase: list[str] = []
    for prog_name in ("rv32i_fib.s", "rv32im_math.s", "rv32imf_float.s", "rv32imf_ai_soc.s"):
        prog_path = verilog_dir / prog_name
        words = assemble(prog_path.read_text(encoding="utf-8"))
        prog_ok = 0
        for w in words:
            bits = extract_rv32imf_decode_bits(w)
            op = int_from_bits([int(b) for b in bits[:7]])
            f3 = int_from_bits([int(b) for b in bits[7:10]])
            f7 = int_from_bits([int(b) for b in bits[10:17]])
            instr_name, exp_y = rv_lookup[(op, f3, f7)]
            pred_y = rv_dec.forward_bits(torch.tensor([bits], dtype=torch.float32))[0].tolist()
            assert pred_y == exp_y, f"Decode mismatch on {prog_name} word 0x{w:08X} ({instr_name})"
            prog_ok += 1
            if instr_name in ("MUL", "DIV", "FADD.S", "FMUL.S", "FMV.X.W", "JAL") and len(showcase) < 6:
                ext = "F" if pred_y[9] else ("M" if pred_y[8] else "I")
                showcase.append(
                    f"  0x{w:08X} -> {instr_name:7s} [RV32{ext}] "
                    f"rw={int(pred_y[0])} fp_rw={int(pred_y[1])} memR={int(pred_y[3])} "
                    f"memW={int(pred_y[4])} jmp={int(pred_y[6])} alu_op={int_from_bits([int(b) for b in pred_y[11:15]])}"
                )
        total_words += len(words)
        total_ok += prog_ok
        print(f"  {prog_name:18s} : {prog_ok:3d}/{len(words):3d} instructions decoded 100.00% bit-exact")
    print(f"  TOTAL REAL BINARIES: {total_ok}/{total_words} (100.00%) PASS")
    print("Sample live decoded RV32I/M/F words:")
    for line in showcase:
        print(line)

    # B. MESI lifecycle trace
    state = 0
    trace_events = [0, 2, 3, 4]
    expected_trace = [(2, 0, 0, 0), (3, 1, 0, 0), (1, 0, 0, 1), (0, 0, 0, 0)]
    trace_labels = []
    for ev, exp in zip(trace_events, expected_trace):
        inp = torch.tensor([bits_from_int(state, 2) + bits_from_int(ev, 3)], dtype=torch.float32)
        out = [int(v) for v in mesi_fsm.forward_bits(inp)[0].tolist()]
        nst = int_from_bits(out[:2])
        assert (nst, out[2], out[3], out[4]) == exp
        trace_labels.append(f"{MESI_NAMES[state]}--{MESI_EVENTS[ev]}-->{MESI_NAMES[nst]}(WB={out[4]})")
        state = nst
    print(f"\n[MESI Live Trace]  PASS: {' | '.join(trace_labels)}")

    # C. CRC-8 stress test on 50 random messages
    rng = random.Random(2026)
    crc_pass = sum(
        1 for _ in range(50)
        if neural_crc8(xor_cell, msg := bytes(rng.randint(0, 255) for _ in range(rng.randint(1, 64)))) == ref_crc8(msg)
    )
    assert crc_pass == 50
    sample_msg = b"BINARY-NEURAL-CPU-RISCV"
    print(f"[CRC-8 Live Test]  PASS: {crc_pass}/50 random messages (1..64 bytes) 100.00% bit-exact")
    print(f"                   Sample {sample_msg!r} -> Neural CRC8 = 0x{neural_crc8(xor_cell, sample_msg):02X} (Ref = 0x{ref_crc8(sample_msg):02X})")

    ckpt = Path(__file__).resolve().parent / "best_neural_circuit_blocks.pt"
    torch.save(
        {
            "rv32imf_decoder": rv_dec.state_dict(),
            "mesi_fsm": mesi_fsm.state_dict(),
            "mmu_unit": mmu_unit.state_dict(),
            "crc8_cell": xor_cell.state_dict(),
        },
        ckpt,
    )
    print(f"\nSaved all 4 trained hardware blocks to {ckpt.name}")


if __name__ == "__main__":
    main()


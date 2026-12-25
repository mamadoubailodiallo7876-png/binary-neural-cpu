"""Neural Perceptron Branch Predictor (Jimenez & Lin, 2001 — used in AMD Zen CPUs).

Compares a classic 2-bit Saturating BHT (like our Verilog `riscv_rv32im_bp.v`) against
an online-learning INT8 Neural Perceptron Branch Predictor (64 perceptrons x 17 INT8 weights = 1,088 bytes)
across:
  1. Real RISC-V execution branch trace of `verilog_cpu/rv32i_fib.s` (recursive fib(10))
  2. Real RISC-V execution branch trace of `verilog_cpu/rv32im_math.s` (primes <= 100 + 10!)
  3. Hard Correlated & Periodic Branch Workloads (if/else correlations + period-5/7 loops)
     where classic 2-bit BHT struggles and the Neural Perceptron excels.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path


# =============================================================================
# 1. Classic 2-bit Saturating BHT (Baseline, identical to riscv_rv32im_bp.v)
# =============================================================================
class Classic2BitBHT:
    def __init__(self, entries: int = 64) -> None:
        self.mask = entries - 1
        self.table = [1] * entries  # 00=SNT, 01=WNT, 10=WT, 11=ST

    def predict(self, pc: int) -> bool:
        return self.table[(pc >> 2) & self.mask] >= 2

    def update(self, pc: int, taken: bool) -> None:
        idx = (pc >> 2) & self.mask
        if taken:
            if self.table[idx] < 3:
                self.table[idx] += 1
        else:
            if self.table[idx] > 0:
                self.table[idx] -= 1


# =============================================================================
# 2. Neural Perceptron Branch Predictor (INT8 weights, online learning)
# =============================================================================
class NeuralPerceptronBP:
    """Jimenez & Lin INT8 Perceptron Branch Predictor (64 entries x (H+1) INT8 weights)."""

    def __init__(self, entries: int = 64, history_len: int = 16) -> None:
        self.mask = entries - 1
        self.h = history_len
        self.theta = int(1.93 * history_len + 14)  # Optimal training threshold
        # Signed INT8 weights [-127, +127]: w[0] is bias, w[1..H] are GHR weights
        self.weights = [[0] * (history_len + 1) for _ in range(entries)]
        self.ghr = [-1] * history_len  # Global History Register (+1 = Taken, -1 = Not-Taken)
        self._last_y = 0

    @property
    def total_bytes(self) -> int:
        return len(self.weights) * (self.h + 1)

    def predict(self, pc: int) -> bool:
        w = self.weights[(pc >> 2) & self.mask]
        y = w[0]
        for i in range(self.h):
            y += w[i + 1] * self.ghr[i]
        self._last_y = y
        return y >= 0

    def update(self, pc: int, taken: bool) -> None:
        t = 1 if taken else -1
        pred_taken = self._last_y >= 0
        if (pred_taken != taken) or (abs(self._last_y) <= self.theta):
            w = self.weights[(pc >> 2) & self.mask]
            w[0] = max(-127, min(127, w[0] + t))
            for i in range(self.h):
                w[i + 1] = max(-127, min(127, w[i + 1] + t * self.ghr[i]))
        # Shift Global History Register
        self.ghr.pop()
        self.ghr.insert(0, t)


# =============================================================================
# Fast RISC-V RV32IM Branch Trace Collector (extracts real (pc, taken) traces)
# =============================================================================
def collect_riscv_branch_trace(asm_path: Path) -> list[tuple[int, bool]]:
    verilog_dir = asm_path.parent
    sys.path.insert(0, str(verilog_dir))
    from rv32i_asm import assemble  # noqa: PLC0415

    def sext(v: int, bits: int) -> int:
        sb = 1 << (bits - 1)
        return (v & (sb - 1)) - (v & sb)

    imem = assemble(asm_path.read_text(encoding="utf-8"))
    regs, dmem, pc = [0] * 32, [0] * 1024, 0
    trace: list[tuple[int, bool]] = []

    for _ in range(50000):
        w = imem[pc >> 2]
        op, rd, f3, rs1, rs2 = w & 0x7F, (w >> 7) & 31, (w >> 12) & 7, (w >> 15) & 31, (w >> 20) & 31
        f7 = (w >> 25) & 0x7F
        if op == 0b1110011:  # EBREAK
            break
        if op == 0b1100011:  # Branch
            imm = sext((((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 63) << 5) | (((w >> 8) & 15) << 1), 13)
            a, b = sext(regs[rs1], 32), sext(regs[rs2], 32)
            ua, ub = regs[rs1] & 0xFFFFFFFF, regs[rs2] & 0xFFFFFFFF
            taken = (
                (a == b) if f3 == 0 else
                (a != b) if f3 == 1 else
                (a < b) if f3 == 4 else
                (a >= b) if f3 == 5 else
                (ua < ub) if f3 == 6 else (ua >= ub)
            )
            trace.append((pc, taken))
            pc = (pc + imm) if taken else (pc + 4)
            continue
        if op == 0b1101111:  # JAL
            imm = sext((((w >> 31) & 1) << 20) | (((w >> 12) & 255) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 1023) << 1), 21)
            if rd: regs[rd] = (pc + 4) & 0xFFFFFFFF
            pc += imm
            continue
        if op == 0b1100111:  # JALR
            imm = sext(w >> 20, 12)
            tgt = (regs[rs1] + imm) & 0xFFFFFFFE
            if rd: regs[rd] = (pc + 4) & 0xFFFFFFFF
            pc = tgt
            continue
        if op == 0b0110111:  # LUI
            if rd: regs[rd] = w & 0xFFFFF000
        elif op == 0b0010011:  # I-ALU
            imm = sext(w >> 20, 12)
            v = regs[rs1]
            res = (v + imm) if f3 == 0 else ((v << (imm & 31)) if f3 == 1 else ((v ^ imm) if f3 == 4 else (v + imm)))
            if rd: regs[rd] = res & 0xFFFFFFFF
        elif op == 0b0110011:  # R-ALU + RV32M
            a, b = sext(regs[rs1], 32), sext(regs[rs2], 32)
            if f7 == 1:
                if f3 == 0: res = a * b
                elif f3 == 4: res = -1 if b == 0 else int(a / b)
                elif f3 == 6: res = a if b == 0 else (a - int(a / b) * b)
                else: res = 0
            else:
                res = (a + b) if (f3 == 0 and f7 == 0) else (a - b)
            if rd: regs[rd] = res & 0xFFFFFFFF
        elif op == 0b0000011:  # LW
            addr = (regs[rs1] + sext(w >> 20, 12)) & 0xFFFFFFFF
            if rd: regs[rd] = dmem[(addr >> 2) & 0x3FF]
        elif op == 0b0100011:  # SW
            imm = sext(((w >> 25) << 5) | ((w >> 7) & 31), 12)
            addr = (regs[rs1] + imm) & 0xFFFFFFFF
            if addr != 0x10000000:
                dmem[(addr >> 2) & 0x3FF] = regs[rs2] & 0xFFFFFFFF
        pc += 4
    return trace


def build_hard_correlated_trace(iterations: int = 400) -> list[tuple[int, bool]]:
    """Classic hard branch workload: alternating/periodic loops + correlated if/else branches."""
    trace: list[tuple[int, bool]] = []
    for i in range(iterations):
        # 1. Period-4 loop exit (T, T, T, NT) -> classic 2-bit BHT mispredicts every exit!
        c1 = (i % 4) != 3
        trace.append((0x100, c1))
        # 2. Alternating branch (T, NT, T, NT) -> 2-bit BHT fails ~50%!
        c2 = (i % 2) == 0
        trace.append((0x104, c2))
        # 3. Correlated branch: depends on previous two branches (c1 XOR c2)
        c3 = c1 ^ c2
        trace.append((0x108, c3))
        # 4. Period-5 inner loop (T, T, T, T, NT)
        c4 = (i % 5) != 4
        trace.append((0x10C, c4))
    return trace


def eval_predictor(pred, trace: list[tuple[int, bool]]) -> tuple[int, int, float]:
    hits = 0
    for pc, taken in trace:
        if pred.predict(pc) == taken:
            hits += 1
        pred.update(pc, taken)
    return hits, len(trace), 100.0 * hits / max(len(trace), 1)


def main() -> None:
    verilog_dir = Path(__file__).resolve().parent.parent / "verilog_cpu"
    t0 = time.perf_counter()

    workloads = [
        ("RISC-V rv32i_fib.s (fib(10))", collect_riscv_branch_trace(verilog_dir / "rv32i_fib.s")),
        ("RISC-V rv32im_math.s (Primes)", collect_riscv_branch_trace(verilog_dir / "rv32im_math.s")),
        ("Hard Correlated + Periodic", build_hard_correlated_trace(iterations=500)),
    ]

    print("=== Neural Perceptron Branch Predictor (AMD Zen style) vs Classic 2-bit BHT ===")
    print(f"  Perceptron config : 64 entries x 17 INT8 weights = 1,088 bytes (GHR = 16 bits)\n")

    tot_bht_h, tot_per_h, tot_n = 0, 0, 0
    for name, trace in workloads:
        bht = Classic2BitBHT(entries=64)
        per = NeuralPerceptronBP(entries=64, history_len=16)
        bh, n, b_acc = eval_predictor(bht, trace)
        ph, _, p_acc = eval_predictor(per, trace)
        tot_bht_h += bh
        tot_per_h += ph
        tot_n += n
        # 5-stage pipeline IPC impact (2-cycle flush penalty per misprediction)
        b_miss, p_miss = n - bh, n - ph
        flush_red = 100.0 * (b_miss - p_miss) / max(b_miss, 1)
        print(f"  [{name:30s}] ({n:4d} branches)")
        print(f"     2-bit BHT        : {bh:4d}/{n:4d} ({b_acc:6.2f}%) | {b_miss:4d} pipeline flushes")
        print(f"     Neural Perceptron: {ph:4d}/{n:4d} ({p_acc:6.2f}%) | {p_miss:4d} pipeline flushes (-{flush_red:.1f}% flushes)")

    b_tot = 100.0 * tot_bht_h / tot_n
    p_tot = 100.0 * tot_per_h / tot_n
    print(f"\n  OVERALL ({tot_n} branches in {(time.perf_counter()-t0)*1000:.1f} ms):")
    print(f"     Classic 2-bit BHT : {b_tot:.2f}% ({tot_n - tot_bht_h} mispredictions)")
    print(f"     Neural Perceptron : {p_tot:.2f}% ({tot_n - tot_per_h} mispredictions -> -{100.0*(tot_per_h - tot_bht_h)/max(tot_n - tot_bht_h, 1):.1f}% fewer flushes!)")

    assert p_tot > b_tot + 15.0, f"Perceptron should crush 2-bit BHT overall: {p_tot:.2f}% vs {b_tot:.2f}%"
    print("\n[NEURAL PERCEPTRON BRANCH PREDICTOR] PASS — Outperforms 2-bit BHT with online INT8 learning!")


if __name__ == "__main__":
    main()

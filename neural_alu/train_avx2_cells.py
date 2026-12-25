"""Train ultra-compact AVX2-aligned (8-neuron = 1 x 256-bit YMM register) 100%-exact neural cells.

Trains 3 hardware primitives with hidden=8 (exact 8-float AVX2 SIMD width):
  1. NeuralFullAdderSubCell_8 (58 params): 16/16 = 100.00% exact
  2. NeuralBitwiseCell_8      (49 params): 16/16 = 100.00% exact
  3. NeuralMux2Cell_8         (41 params):  8/8  = 100.00% exact
Total: 148 parameters (40% smaller than 244p, 1 single AVX2 __m256 register per cell!).

Exports transposed SIMD-ready weights to `neural_avx2_weights.h` for both the
Quad-Core AVX2 Neural RISC-V CPU and the AVX2 Neural 3D Raytracer GPU v3.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from neural_circuit_blocks import NeuralLogicBlock, train_truth_table
from neural_riscv_cpu import build_bitwise_table, build_full_adder_sub_table, build_mux2_table


def train_until_exact(in_b: int, hid: int, out_b: int, xs, ys, name: str) -> NeuralLogicBlock:
    for seed in range(1, 25):
        torch.manual_seed(seed * 17)
        m = NeuralLogicBlock(in_b, hid, out_b)
        acc, ep = train_truth_table(m, xs, ys, name, max_epochs=5000, lr=0.03)
        if acc == 1.0:
            p = sum(q.numel() for q in m.parameters())
            print(f"  [{name:24s}] {p:2d} params | seed={seed:2d} | ep={ep:4d} | 100.00% exact")
            return m
    raise RuntimeError(f"Failed to train {name} to 100% exact")


def fmt_1d(vec: list[float], name: str, align: bool = True) -> str:
    al = "alignas(32) " if align else ""
    return f"{al}static constexpr float {name}[{len(vec)}] = {{" + ", ".join(f"{v:.7f}f" for v in vec) + "};\n"


def fmt_2d_transposed(mat: list[list[float]], name: str) -> str:
    """Transpose (H x IN) -> (IN x H) so each input's weights across all 8 neurons are contiguous for AVX2!"""
    h, inp = len(mat), len(mat[0])
    rows = []
    for j in range(inp):
        col = [mat[i][j] for i in range(h)]
        rows.append("    {" + ", ".join(f"{v:.7f}f" for v in col) + "}")
    return f"alignas(32) static constexpr float {name}[{inp}][{h}] = {{\n" + ",\n".join(rows) + "\n};\n"


def fmt_2d(mat: list[list[float]], name: str) -> str:
    r, c = len(mat), len(mat[0])
    body = ",\n".join("    {" + ", ".join(f"{v:.7f}f" for v in row) + "}" for row in mat)
    return f"alignas(32) static constexpr float {name}[{r}][{c}] = {{\n{body}\n}};\n"


def main() -> None:
    t0 = time.perf_counter()
    print("=== Training Ultra-Compact 8-Neuron AVX2 Neural Cells ===")
    adder = train_until_exact(4, 8, 2, *build_full_adder_sub_table(), "NeuralFullAdderSub_8")
    bitwise = train_until_exact(4, 8, 1, *build_bitwise_table(), "NeuralBitwise_8")
    mux2 = train_until_exact(3, 8, 1, *build_mux2_table(), "NeuralMux2_8")
    print(f"  TOTAL: 148 params trained to 100.00% exact in {time.perf_counter() - t0:.2f}s")

    root = Path(__file__).resolve().parent
    torch.save(
        {"adder": adder.state_dict(), "bitwise": bitwise.state_dict(), "mux2": mux2.state_dict()},
        root / "best_neural_avx2_148p.pt",
    )

    # Export SIMD-contiguous header for C++ AVX2 CPU & GPU
    lines = [
        "// Auto-generated AVX2-aligned (8-float contiguous) 100%-exact PyTorch neural cells (148 params)",
        "#pragma once",
        "",
    ]
    for model, pref in ((adder, "ADD8"), (bitwise, "BIT8"), (mux2, "MUX8")):
        sd = model.state_dict()
        lines.append(fmt_2d_transposed(sd["net.0.weight"].tolist(), f"{pref}_W1T"))
        lines.append(fmt_1d(sd["net.0.bias"].tolist(), f"{pref}_B1"))
        lines.append(fmt_2d(sd["net.2.weight"].tolist(), f"{pref}_W2"))
        lines.append(fmt_1d(sd["net.2.bias"].tolist(), f"{pref}_B2", align=False))

    out = root / "neural_avx2_weights.h"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Exported SIMD-ready header: {out.name} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Train 100.00% EXACT Multiplier-Free INT8 Neural Logic Cells for 64-Wide AVX-512BW (__m512i / __mmask64)!
  - Every weight W1, B1, B2 is strict int8_t
  - Every Layer-2 weight W2 is in {-2, -1, 0, +1, +2} -> ZERO MULTIPLICATIONS in the entire network!
  - Strict int8 overflow verification: EVERY intermediate sum stays strictly inside [-127, +127]!
  - Enables 64 PARALLEL NEURAL CORES or 64 PARALLEL PIXELS in ONE single 512-bit ZMM register!
Exports neural_alu/neural_extreme_int8_weights.h.
"""
import os
import numpy as np
import torch
import torch.nn as nn


def ste_round_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    q = torch.clamp(torch.round(x), lo, hi)
    return x + (q - x).detach()


class Int8MultiplierFreeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(hidden, in_dim) * 3.0)
        self.b1 = nn.Parameter(torch.randn(hidden) * 2.0)
        self.w2 = nn.Parameter(torch.randn(out_dim, hidden) * 1.2)
        self.b2 = nn.Parameter(torch.randn(out_dim) * 2.0)

    def forward(self, x):
        qw1 = ste_round_clamp(self.w1, -12.0, 12.0)
        qb1 = ste_round_clamp(self.b1, -24.0, 24.0)
        qw2 = ste_round_clamp(self.w2, -2.0, 2.0)
        qb2 = ste_round_clamp(self.b2, -48.0, 48.0)
        h = torch.relu(x @ qw1.t() + qb1)
        return h @ qw2.t() + qb2

    def export_int8(self):
        return (
            torch.clamp(torch.round(self.w1), -12, 12).detach().cpu().numpy().astype(np.int32),
            torch.clamp(torch.round(self.b1), -24, 24).detach().cpu().numpy().astype(np.int32),
            torch.clamp(torch.round(self.w2), -2, 2).detach().cpu().numpy().astype(np.int32),
            torch.clamp(torch.round(self.b2), -48, 48).detach().cpu().numpy().astype(np.int32),
        )


def verify_int8_exact(qw1, qb1, qw2, qb2, X_list, Y_list):
    H, IN = qw1.shape
    OUT = qw2.shape[0]
    max_abs = 0
    min_margin = 10**9
    for x, y in zip(X_list, Y_list):
        h_vals = []
        for h in range(H):
            acc = int(qb1[h])
            max_abs = max(max_abs, abs(acc))
            for i in range(IN):
                if x[i]:
                    acc += int(qw1[h, i])
                    max_abs = max(max_abs, abs(acc))
            if acc < -127 or acc > 127:
                return False, max_abs, 0
            h_vals.append(max(0, acc))
        for o in range(OUT):
            acc = int(qb2[o])
            max_abs = max(max_abs, abs(acc))
            for h in range(H):
                w = int(qw2[o, h])
                hv = h_vals[h]
                if w == 1:
                    acc += hv
                elif w == -1:
                    acc -= hv
                elif w == 2:
                    acc += hv
                    max_abs = max(max_abs, abs(acc))
                    acc += hv
                elif w == -2:
                    acc -= hv
                    max_abs = max(max_abs, abs(acc))
                    acc -= hv
                max_abs = max(max_abs, abs(acc))
                if acc < -127 or acc > 127:
                    return False, max_abs, 0
            pred = 1 if acc >= 0 else 0
            if pred != int(y[o]):
                return False, max_abs, 0
            # Require strict margin >= 1 (0 is positive, so negative must be <= -1, positive >= 1)
            margin = acc if pred == 1 else -acc
            if acc == 0:
                margin = 0
            min_margin = min(min_margin, margin)
    return (max_abs <= 127 and min_margin >= 1), max_abs, min_margin


def train_int8_exact(name, X_list, Y_list, hidden, max_restarts=60):
    X = torch.tensor(X_list, dtype=torch.float32)
    Y = torch.tensor(Y_list, dtype=torch.float32)
    in_dim, out_dim = X.shape[1], Y.shape[1]
    loss_fn = nn.BCEWithLogitsLoss()

    for seed in range(max_restarts):
        torch.manual_seed(7000 + seed * 97)
        model = Int8MultiplierFreeMLP(in_dim, hidden, out_dim)
        opt = torch.optim.Adam(model.parameters(), lr=0.08)
        for epoch in range(1500):
            opt.zero_grad()
            logits = model(X)
            loss = loss_fn(logits, Y)
            loss.backward()
            opt.step()
            if (epoch + 1) % 100 == 0:
                qw1, qb1, qw2, qb2 = model.export_int8()
                ok, max_abs, margin = verify_int8_exact(qw1, qb1, qw2, qb2, X_list, Y_list)
                if ok:
                    n_params = qw1.size + qb1.size + qw2.size + qb2.size
                    print(
                        f"[PASS INT8-64W] {name:18s} | {in_dim}->{hidden}->{out_dim} ({n_params:2d}p) | "
                        f"exact={len(X_list)}/{len(X_list)} | max_abs={max_abs:3d}/127 | margin>={margin}"
                    )
                    return qw1, qb1, qw2, qb2
    raise RuntimeError(f"Failed to train INT8 multiplier-free {name}")


def main():
    fa_x, fa_y = [], []
    for sub in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                for cin in (0, 1):
                    be = b ^ sub
                    fa_x.append([a, b, cin, sub])
                    fa_y.append([a ^ be ^ cin, (a & be) | (cin & (a ^ be))])

    bw_x, bw_y = [], []
    for op1 in (0, 1):
        for op0 in (0, 1):
            for a in (0, 1):
                for b in (0, 1):
                    res = (a & b) if (op1 == 0 and op0 == 0) else (
                        (a | b) if (op1 == 0 and op0 == 1) else (
                            (a ^ b) if (op1 == 1 and op0 == 0) else (1 - (a & b))
                        )
                    )
                    bw_x.append([a, b, op0, op1])
                    bw_y.append([res])

    mx_x, mx_y = [], []
    for sel in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                mx_x.append([sel, a, b])
                mx_y.append([b if sel else a])

    fa_q = train_int8_exact("FA_I8_64W", fa_x, fa_y, hidden=6)
    bw_q = train_int8_exact("BW_I8_64W", bw_x, bw_y, hidden=5)
    mx_q = train_int8_exact("MX_I8_64W", mx_x, mx_y, hidden=4)

    def dump(prefix, q):
        qw1, qb1, qw2, qb2 = q
        H, IN = qw1.shape
        OUT = qw2.shape[0]
        lines = [f"// {prefix}: {IN}->{H}->{OUT} Multiplier-Free INT8 (W2 in {{-2,-1,0,1,2}}, zero overflow!)"]
        lines.append(f"static constexpr int {prefix}_H = {H};")
        lines.append(f"static constexpr int8_t {prefix}_W1[{H}][{IN}] = {{")
        for h in range(H):
            lines.append("    {" + ", ".join(str(int(qw1[h, i])) for i in range(IN)) + "},")
        lines.append("};")
        lines.append(f"static constexpr int8_t {prefix}_B1[{H}] = {{" + ", ".join(str(int(v)) for v in qb1) + "};")
        lines.append(f"static constexpr int8_t {prefix}_W2[{OUT}][{H}] = {{")
        for o in range(OUT):
            lines.append("    {" + ", ".join(str(int(qw2[o, h])) for h in range(H)) + "},")
        lines.append("};")
        lines.append(f"static constexpr int8_t {prefix}_B2[{OUT}] = {{" + ", ".join(str(int(v)) for v in qb2) + "};")
        lines.append("")
        return "\n".join(lines)

    base = os.path.dirname(os.path.abspath(__file__))
    out_h = os.path.join(base, "neural_extreme_int8_weights.h")
    with open(out_h, "w") as f:
        f.write("#pragma once\n#include <cstdint>\n")
        f.write("// Auto-generated by neural_alu/train_int8_64wide.py\n")
        f.write("// 100.00% EXACT Multiplier-Free INT8 Neural Cells for 64-Wide AVX-512BW (__m512i / __mmask64)!\n\n")
        f.write(dump("FA_I8", fa_q))
        f.write(dump("BW_I8", bw_q))
        f.write(dump("MX_I8", mx_q))
    print(f"[EXPORTED] {out_h}")


if __name__ == "__main__":
    main()

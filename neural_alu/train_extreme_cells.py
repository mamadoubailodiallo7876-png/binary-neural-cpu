#!/usr/bin/env python3
"""
Train ultra-minimal 100% EXACT Neural Logic Cells for AVX-512 16-wide SoA execution:
  - NeuralFullAdderSub_4 : 4 -> 4 (ReLU) -> 2  (30 params)  [a, b, cin, sub] -> [sum, cout]
  - NeuralBitwise_4      : 4 -> 4 (ReLU) -> 1  (25 params)  [a, b, op0, op1] -> [out] (AND/OR/XOR/NAND)
  - NeuralMux2_3         : 3 -> 3 (ReLU) -> 1  (16 params)  [sel, a, b] -> [out]
Total = 71 parameters! 100.00% exact on every truth-table entry.
Exports neural_alu/neural_extreme_weights.h for AVX-512 / AVX2 / scalar C++.
"""
import os
import sys
import torch
import torch.nn as nn


class MinimalMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def train_exact(name: str, X: torch.Tensor, Y: torch.Tensor, hidden: int, max_restarts: int = 40):
    in_dim = X.shape[1]
    out_dim = Y.shape[1]
    for seed in range(max_restarts):
        torch.manual_seed(1000 + seed * 37)
        model = MinimalMLP(in_dim, hidden, out_dim)
        opt = torch.optim.Adam(model.parameters(), lr=0.04)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500)
        loss_fn = nn.BCEWithLogitsLoss()

        for epoch in range(2500):
            opt.zero_grad()
            logits = model(X)
            loss = loss_fn(logits, Y)
            loss.backward()
            opt.step()
            sched.step()

            if (epoch + 1) % 250 == 0:
                with torch.no_grad():
                    exact = torch.equal((model(X) > 0.0).float(), Y)
                if exact:
                    # Polish margin for rock-solid FP32 safety
                    for _ in range(400):
                        opt.zero_grad()
                        l2 = loss_fn(model(X), Y)
                        l2.backward()
                        opt.step()
                    with torch.no_grad():
                        logits_final = model(X)
                        preds_final = (logits_final > 0.0).float()
                        min_margin = logits_final.abs().min().item()
                        if torch.equal(preds_final, Y) and min_margin > 2.0:
                            n_params = sum(p.numel() for p in model.parameters())
                            print(
                                f"[PASS] {name:22s} | {in_dim}->{hidden}->{out_dim} | "
                                f"{n_params:2d} params | seed={seed:2d} | "
                                f"exact={len(X)}/{len(X)} | min_margin={min_margin:.2f}"
                            )
                            return model
    raise RuntimeError(f"Failed to train {name} to 100% exactness with hidden={hidden}")


def build_datasets():
    # 1. Full Adder / Subtractor: [a, b, cin, sub] -> [sum, cout]
    fa_x, fa_y = [], []
    for sub in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                for cin in (0, 1):
                    be = b ^ sub
                    s = a ^ be ^ cin
                    co = (a & be) | (cin & (a ^ be))
                    fa_x.append([float(a), float(b), float(cin), float(sub)])
                    fa_y.append([float(s), float(co)])

    # 2. Bitwise 4-op: [a, b, op0, op1] -> [out]
    #    op=(0,0): AND, (1,0): OR, (0,1): XOR, (1,1): NAND
    bw_x, bw_y = [], []
    for op1 in (0, 1):
        for op0 in (0, 1):
            for a in (0, 1):
                for b in (0, 1):
                    if op1 == 0 and op0 == 0:
                        res = a & b
                    elif op1 == 0 and op0 == 1:
                        res = a | b
                    elif op1 == 1 and op0 == 0:
                        res = a ^ b
                    else:
                        res = 1 - (a & b)
                    bw_x.append([float(a), float(b), float(op0), float(op1)])
                    bw_y.append([float(res)])

    # 3. 2-to-1 Mux: [sel, a, b] -> [out] (sel=0 -> a, sel=1 -> b)
    mx_x, mx_y = [], []
    for sel in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                res = b if sel else a
                mx_x.append([float(sel), float(a), float(b)])
                mx_y.append([float(res)])

    return (
        (torch.tensor(fa_x), torch.tensor(fa_y)),
        (torch.tensor(bw_x), torch.tensor(bw_y)),
        (torch.tensor(mx_x), torch.tensor(mx_y)),
    )


def format_f32(v: float) -> str:
    return f"{v:.7f}f"


def export_header(fa, bw, mx, out_path: str):
    def dump_model(prefix: str, m: MinimalMLP):
        w1 = m.fc1.weight.detach().cpu().numpy()  # [H, IN]
        b1 = m.fc1.bias.detach().cpu().numpy()    # [H]
        w2 = m.fc2.weight.detach().cpu().numpy()  # [OUT, H]
        b2 = m.fc2.bias.detach().cpu().numpy()    # [OUT]
        H, IN = w1.shape
        OUT = w2.shape[0]
        lines = [f"// {prefix}: {IN} -> {H} (ReLU) -> {OUT} ({IN*H + H + H*OUT + OUT} params)"]
        lines.append(f"static constexpr int {prefix}_IN = {IN};")
        lines.append(f"static constexpr int {prefix}_H = {H};")
        lines.append(f"static constexpr int {prefix}_OUT = {OUT};")
        lines.append(f"static constexpr float {prefix}_W1[{H}][{IN}] = {{")
        for h in range(H):
            row = ", ".join(format_f32(float(w1[h, i])) for i in range(IN))
            lines.append(f"    {{{row}}},")
        lines.append("};")
        lines.append(
            f"static constexpr float {prefix}_B1[{H}] = {{"
            + ", ".join(format_f32(float(b1[h])) for h in range(H))
            + "};"
        )
        lines.append(f"static constexpr float {prefix}_W2[{OUT}][{H}] = {{")
        for o in range(OUT):
            row = ", ".join(format_f32(float(w2[o, h])) for h in range(H))
            lines.append(f"    {{{row}}},")
        lines.append("};")
        lines.append(
            f"static constexpr float {prefix}_B2[{OUT}] = {{"
            + ", ".join(format_f32(float(b2[o])) for o in range(OUT))
            + "};"
        )
        lines.append("")
        return "\n".join(lines)

    header = f"""#pragma once
// Auto-generated by neural_alu/train_extreme_cells.py
// Ultra-minimal 100.00% exact trained neural logic cells (71 parameters total)
// Designed for 16-wide AVX-512 / 8-wide AVX2 SoA parallel neural execution (ZERO horizontal sums!)

{dump_model("NEURAL_FA4", fa)}
{dump_model("NEURAL_BW4", bw)}
{dump_model("NEURAL_MX3", mx)}
"""
    with open(out_path, "w") as f:
        f.write(header)
    print(f"[EXPORTED] {out_path}")


def main():
    (fa_x, fa_y), (bw_x, bw_y), (mx_x, mx_y) = build_datasets()

    # Try ultra-minimal hidden sizes (4, 4, 3 -> 71 params total)
    fa = train_exact("NeuralFullAdderSub_4", fa_x, fa_y, hidden=4)
    bw = train_exact("NeuralBitwise_4", bw_x, bw_y, hidden=4)
    mx = train_exact("NeuralMux2_3", mx_x, mx_y, hidden=3)

    total = sum(
        sum(p.numel() for p in m.parameters()) for m in (fa, bw, mx)
    )
    print(f"\n=== TOTAL EXTREME NEURAL CELL SUITE: {total} PARAMETERS (100.00% EXACT) ===")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    pt_path = os.path.join(base_dir, "best_neural_extreme_71p.pt")
    h_path = os.path.join(base_dir, "neural_extreme_weights.h")

    torch.save({
        "fa4": fa.state_dict(),
        "bw4": bw.state_dict(),
        "mx3": mx.state_dict(),
        "total_params": total,
    }, pt_path)
    print(f"[SAVED] {pt_path}")
    export_header(fa, bw, mx, h_path)


if __name__ == "__main__":
    main()

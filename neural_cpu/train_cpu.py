"""Train all 5 neural modules of NeuralCPU from scratch on binary data with self-improvement."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from neural_cpu import (
    NeuralCPU,
    float_to_q4_12_bits,
    hamming74_encode_nibble,
    q4_12_bits_to_float,
)


def build_exact_cell_tables() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build exact binary truth tables for AddSub, Logic, Mux, and Hamming(7,4) with 0 or 1 bit flip."""
    # 1. AddSub (16 combos)
    xa, ya = [], []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                for m in (0, 1):
                    xa.append([a, b, c, m])
                    if m == 0:
                        s = a + b + c
                        ya.append([s & 1, 1 if s >= 2 else 0])
                    else:
                        d = a - b - c
                        ya.append([d & 1, 1 if d < 0 else 0])

    # 2. Universal Logic Cell (32 combos: a, b, 8 ops)
    xl, yl = [], []
    for a in (0, 1):
        for b in (0, 1):
            for op in range(8):
                xl.append([a, b, (op >> 2) & 1, (op >> 1) & 1, op & 1])
                if op == 0:
                    r = a & b
                elif op == 1:
                    r = a | b
                elif op == 2:
                    r = a ^ b
                elif op == 3:
                    r = 1 - (a & b)
                elif op == 4:
                    r = 1 - (a | b)
                elif op == 5:
                    r = 1 - (a ^ b)
                elif op == 6:
                    r = 1 - a
                else:
                    r = a & (1 - b)
                yl.append(r)

    # 3. Mux (8 combos)
    xm, ym = [], []
    for c in (0, 1):
        for x1 in (0, 1):
            for x0 in (0, 1):
                xm.append([c, x1, x0])
                ym.append(x1 if c == 1 else x0)

    # 4. Hamming(7,4) ECC: all 16 nibbles x (1 clean + 7 single-bit-corrupted) = 128 codewords!
    xh, yh = [], []
    for val in range(16):
        nib = [(val >> 3) & 1, (val >> 2) & 1, (val >> 1) & 1, val & 1]
        cw = hamming74_encode_nibble(nib)
        # Clean codeword
        xh.append(cw[:])
        yh.append(nib[:])
        # All 7 single-bit-flip corruptions
        for flip_pos in range(7):
            corrupted = cw[:]
            corrupted[flip_pos] ^= 1
            xh.append(corrupted)
            yh.append(nib[:])

    return {
        "addsub": (torch.tensor(xa, dtype=torch.float32), torch.tensor(ya, dtype=torch.float32)),
        "logic": (torch.tensor(xl, dtype=torch.float32), torch.tensor(yl, dtype=torch.float32)),
        "mux": (torch.tensor(xm, dtype=torch.float32), torch.tensor(ym, dtype=torch.float32)),
        "hamming": (torch.tensor(xh, dtype=torch.float32), torch.tensor(yh, dtype=torch.float32)),
    }


def build_sci_dataset(n_per_func: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate binary Q4.12 dataset for sin, cos, exp, ln."""
    rng = np.random.default_rng(seed)
    X_rows = []
    Y_rows = []

    ranges = [
        (0, -math.pi, math.pi, math.sin),
        (1, -math.pi, math.pi, math.cos),
        (2, -2.0, 2.0, math.exp),
        (3, 0.12, 7.5, math.log),
    ]
    for op_id, lo, hi, fn in ranges:
        xs = rng.uniform(lo, hi, size=n_per_func)
        op_bits = [float((op_id >> 1) & 1), float(op_id & 1)]
        for x in xs:
            xb = float_to_q4_12_bits(float(x))
            # Use quantized input value so target is exact for the binary input
            xq = q4_12_bits_to_float([int(b) for b in xb])
            if op_id == 3 and xq <= 0.01:
                xq = 0.05
                xb = float_to_q4_12_bits(xq)
            y = fn(xq)
            X_rows.append(xb + op_bits)
            Y_rows.append(float_to_q4_12_bits(float(y)))

    return torch.tensor(X_rows, dtype=torch.float32), torch.tensor(Y_rows, dtype=torch.float32)


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(42)
    t0 = time.time()
    out_dir = Path(__file__).resolve().parent

    cpu = NeuralCPU()
    n_params = sum(p.numel() for p in cpu.parameters())
    print(f"=== Entraînement complet du NeuralCPU ({n_params:,} paramètres au total) ===")

    # ------------------------------------------------------------------
    # Phase A: Train exact binary cells (AddSub, Logic, Mux, Hamming ECC)
    # ------------------------------------------------------------------
    tables = build_exact_cell_tables()
    exact_params = (
        list(cpu.addsub.parameters())
        + list(cpu.logic.parameters())
        + list(cpu.mux.parameters())
        + list(cpu.hamming.parameters())
    )
    opt_exact = torch.optim.AdamW(exact_params, lr=8e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    print("\n[Phase 1] Entraînement auto-vérifié des cellules binaires exactes (AddSub, Logic, Mux, Hamming ECC)...")
    for step in range(1, 351):
        opt_exact.zero_grad(set_to_none=True)
        xa, ya = tables["addsub"]
        xl, yl = tables["logic"]
        xm, ym = tables["mux"]
        xh, yh = tables["hamming"]

        loss = (
            bce(cpu.addsub.forward_logits(xa), ya)
            + bce(cpu.logic.forward_logits(xl), yl)
            + bce(cpu.mux.forward_logits(xm), ym)
            + 2.0 * bce(cpu.hamming.forward_logits(xh), yh)
        )
        loss.backward()
        opt_exact.step()

        if step in (50, 150, 350):
            with torch.no_grad():
                acc_a = ((torch.sigmoid(cpu.addsub.forward_logits(xa)) >= 0.5).float() == ya).all(dim=1).float().mean().item()
                acc_l = ((torch.sigmoid(cpu.logic.forward_logits(xl)) >= 0.5).float() == yl).float().mean().item()
                acc_m = ((torch.sigmoid(cpu.mux.forward_logits(xm)) >= 0.5).float() == ym).float().mean().item()
                acc_h = ((torch.sigmoid(cpu.hamming.forward_logits(xh)) >= 0.5).float() == yh).all(dim=1).float().mean().item()
            print(
                f"  Step {step:3d} | Loss: {loss.item():.5f} | "
                f"AddSub: {acc_a*100:.1f}% | Logic: {acc_l*100:.1f}% | Mux: {acc_m*100:.1f}% | Hamming(7,4): {acc_h*100:.1f}%"
            )

    # ------------------------------------------------------------------
    # Phase B: Train NeuralSciNet (sin, cos, exp, ln on Q4.12 binary)
    # ------------------------------------------------------------------
    print("\n[Phase 2] Entraînement du coprocesseur scientifique binaire (sin, cos, exp, ln en Q4.12)...")
    X_sci_train, Y_sci_train = build_sci_dataset(n_per_func=8000, seed=101)
    X_sci_test, Y_sci_test = build_sci_dataset(n_per_func=1000, seed=202)

    opt_sci = torch.optim.AdamW(cpu.sci.parameters(), lr=3e-3, weight_decay=1e-4)
    sched_sci = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sci, T_max=25)
    loader = DataLoader(TensorDataset(X_sci_train, Y_sci_train), batch_size=512, shuffle=True)

    # Bit-weighted BCE: higher bits matter exponentially more for numerical precision, while keeping all bits active
    bit_weights = torch.tensor([3.0] + [2.0 - 0.08 * i for i in range(15)], dtype=torch.float32)

    for epoch in range(1, 26):
        cpu.sci.train()
        running = 0.0
        for xb, yb in loader:
            opt_sci.zero_grad(set_to_none=True)
            logits = cpu.sci.forward_logits(xb)
            per_bit = nn.functional.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            loss = (per_bit * bit_weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cpu.sci.parameters(), 1.0)
            opt_sci.step()
            running += loss.item()
        sched_sci.step()

        if epoch in (1, 10, 20, 25):
            cpu.sci.eval()
            with torch.no_grad():
                pred_b = cpu.sci.predict_bits(X_sci_test)
                bit_acc = (pred_b == Y_sci_test.to(torch.int64)).float().mean().item()
                preds_f = [q4_12_bits_to_float(r) for r in pred_b.tolist()]
                trues_f = [q4_12_bits_to_float(r) for r in Y_sci_test.to(torch.int64).tolist()]
                mae = float(np.mean(np.abs(np.array(preds_f) - np.array(trues_f))))
            print(f"  Epoch {epoch:2d}/25 | Loss: {running/len(loader):.4f} | Test Bits: {bit_acc*100:.2f}% | MAE: {mae:.4f}")

    ckpt_path = out_dir / "best_neural_cpu.pt"
    torch.save({"model_state_dict": cpu.state_dict()}, ckpt_path)
    print(f"\nTerminé en {time.time() - t0:.1f}s ! NeuralCPU sauvegardé dans : {ckpt_path}")


if __name__ == "__main__":
    main()

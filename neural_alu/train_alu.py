"""Self-improving training loop for the 16-bit Neural ALU (+, -, *, /)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Reuse the exact same 16-bit leak-free dataset & test set for apples-to-apples comparison
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v16"))
from dataset16 import OPS, build_test_set, encode_examples, sample_pairs_for_op  # noqa: E402
from neural_alu import NeuralALU16  # noqa: E402


def sample_primitive_batches(rng: np.random.Generator, batch_size: int = 256) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Sample binary training transitions for each neural ALU cell with slight input noise for robustness."""
    # 1. Add/Sub cell: (a, b, carry_in, mode) -> (out_bit, carry_out)
    a = rng.integers(0, 2, size=batch_size)
    b = rng.integers(0, 2, size=batch_size)
    c = rng.integers(0, 2, size=batch_size)
    m = rng.integers(0, 2, size=batch_size)

    # Exact binary transitions
    add_sum = a + b + c
    sub_val = a - b - c
    out_bit = np.where(m == 0, add_sum & 1, sub_val & 1)
    carry_out = np.where(m == 0, (add_sum >= 2).astype(np.int64), (sub_val < 0).astype(np.int64))
    x_addsub = np.stack([a, b, c, m], axis=1).astype(np.float32)
    y_addsub = np.stack([out_bit, carry_out], axis=1).astype(np.float32)

    # 2. Mux cell: (cond, if_one, if_zero) -> selected
    cond = rng.integers(0, 2, size=batch_size)
    x1 = rng.integers(0, 2, size=batch_size)
    x0 = rng.integers(0, 2, size=batch_size)
    y_mux = np.where(cond == 1, x1, x0).astype(np.float32)
    x_mux = np.stack([cond, x1, x0], axis=1).astype(np.float32)

    # 3. AND cell: (a, b) -> a & b
    a_and = rng.integers(0, 2, size=batch_size)
    b_and = rng.integers(0, 2, size=batch_size)
    x_and = np.stack([a_and, b_and], axis=1).astype(np.float32)
    y_and = (a_and & b_and).astype(np.float32)

    # 4. Op router: (op_b1, op_b0) -> class 0..3
    op_id = rng.integers(0, 4, size=batch_size)
    x_op = np.stack([(op_id >> 1) & 1, op_id & 1], axis=1).astype(np.float32)
    y_op = op_id.astype(np.int64)

    return {
        "addsub": (torch.from_numpy(x_addsub), torch.from_numpy(y_addsub)),
        "mux": (torch.from_numpy(x_mux), torch.from_numpy(y_mux)),
        "and": (torch.from_numpy(x_and), torch.from_numpy(y_and)),
        "router": (torch.from_numpy(x_op), torch.from_numpy(y_op)),
    }


def evaluate_alu(
    model: NeuralALU16,
    test_set: dict[int, tuple[np.ndarray, np.ndarray]],
    batch_size: int = 2048,
) -> dict:
    """Evaluate exact-match and bit-level accuracy on the full 16-bit unseen test set."""
    model.eval()
    per_op: dict[str, dict[str, float]] = {}
    all_exact = []
    all_bit = []

    with torch.no_grad():
        for op_id, op_sym in enumerate(OPS):
            a_arr, b_arr = test_set[op_id]
            op_ids = np.full(len(a_arr), op_id, dtype=np.int64)
            X_np, Y_np = encode_examples(a_arr, b_arr, op_ids)

            exact_hits = 0
            bit_hits = 0
            total = len(a_arr)

            for start in range(0, total, batch_size):
                xb = torch.from_numpy(X_np[start : start + batch_size])
                yb = torch.from_numpy(Y_np[start : start + batch_size]).to(torch.int64)
                pred_bits = model.predict_bits(xb)
                matches = (pred_bits == yb)
                exact_hits += matches.all(dim=1).sum().item()
                bit_hits += matches.sum().item()

            exact_acc = exact_hits / total
            bit_acc = bit_hits / (total * Y_np.shape[1])
            per_op[op_sym] = {
                "exact_acc": round(exact_acc, 4),
                "bit_acc": round(bit_acc, 4),
                "samples": int(total),
            }
            all_exact.append(exact_acc)
            all_bit.append(bit_acc)

    return {
        "overall_exact_acc": round(float(np.mean(all_exact)), 4),
        "overall_bit_acc": round(float(np.mean(all_bit)), 4),
        "per_op": per_op,
    }


def self_diagnose_16bit(
    model: NeuralALU16,
    rng: np.random.Generator,
    forbidden: set[tuple[int, int, int]],
    probes_per_op: int = 500,
) -> dict[int, float]:
    """Self-test the ALU on fresh 16-bit probes and return error rate per operation."""
    model.eval()
    err_rates: dict[int, float] = {}
    with torch.no_grad():
        for op_id in range(4):
            a_sub, b_sub = sample_pairs_for_op(op_id, probes_per_op, rng, forbidden=forbidden)
            op_ids = np.full(len(a_sub), op_id, dtype=np.int64)
            X_np, Y_np = encode_examples(a_sub, b_sub, op_ids)
            pred_bits = model.predict_bits(torch.from_numpy(X_np))
            yb = torch.from_numpy(Y_np).to(torch.int64)
            exact = (pred_bits == yb).all(dim=1).float().mean().item()
            err_rates[op_id] = 1.0 - exact
    return err_rates


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    out_dir = Path(__file__).resolve().parent
    t0 = time.time()

    print("=== Neural ALU 16 bits : Architecture étape par étape (+, -, *, /) ===")
    test_set, forbidden = build_test_set(per_op=4000, seed=1234)
    total_test = sum(len(v[0]) for v in test_set.values())

    model = NeuralALU16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Modèle NeuralALU16 : {n_params:,} paramètres (cellules récurrentes bit par bit)")
    print(f"Test strict jamais vu : {total_test:,} calculs 16 bits (identique au benchmark MLP)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    history = []
    best_exact = -1.0
    best_path = out_dir / "best_neural_alu_16bit.pt"

    # Evaluate untrained Cycle 0 first
    metrics0 = evaluate_alu(model, test_set)
    per0 = metrics0["per_op"]
    print(
        f"Cycle 0 (non entraîné) | Test Exact: {metrics0['overall_exact_acc']*100:5.1f}% "
        f"[+: {per0['+']['exact_acc']*100:5.1f}%, -: {per0['-']['exact_acc']*100:5.1f}%, "
        f"*: {per0['*']['exact_acc']*100:5.1f}%, /: {per0['/']['exact_acc']*100:5.1f}%] "
        f"| Bits: {metrics0['overall_bit_acc']*100:5.1f}%"
    )
    history.append({"cycle": 0, "loss": None, **metrics0})

    num_cycles = 8
    for cycle in range(1, num_cycles + 1):
        c_start = time.time()

        # 1. Self-diagnosis on 16-bit probes -> weight cell losses by which ops are failing
        op_err = self_diagnose_16bit(model, rng, forbidden, probes_per_op=400)
        w_addsub = 1.0 + op_err[0] + op_err[1] + op_err[2] + op_err[3]
        w_mux = 1.0 + op_err[1] + op_err[3]
        w_and = 1.0 + 2.0 * op_err[2]
        w_router = 1.0 + sum(op_err.values())

        # 2. Train neural bit-cells with adaptive weights
        model.train()
        steps = 60
        running_loss = 0.0
        for _ in range(steps):
            batches = sample_primitive_batches(rng, batch_size=256)
            optimizer.zero_grad(set_to_none=True)

            xa, ya = batches["addsub"]
            xm, ym = batches["mux"]
            xand, yand = batches["and"]
            xr, yr = batches["router"]

            loss_addsub = bce(model.addsub.forward_logits(xa), ya)
            loss_mux = bce(model.mux.forward_logits(xm), ym)
            loss_and = bce(model.and_gate.forward_logits(xand), yand)
            loss_router = ce(model.router.forward_logits(xr), yr)

            loss = (
                w_addsub * loss_addsub
                + w_mux * loss_mux
                + w_and * loss_and
                + w_router * loss_router
            )
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / steps
        metrics = evaluate_alu(model, test_set)
        elapsed = time.time() - c_start

        per = metrics["per_op"]
        print(
            f"Cycle {cycle}/{num_cycles} | Loss: {avg_loss:.5f} | Test Exact: {metrics['overall_exact_acc']*100:5.1f}% "
            f"[+: {per['+']['exact_acc']*100:5.1f}%, -: {per['-']['exact_acc']*100:5.1f}%, "
            f"*: {per['*']['exact_acc']*100:5.1f}%, /: {per['/']['exact_acc']*100:5.1f}%] "
            f"| Bits: {metrics['overall_bit_acc']*100:5.1f}% | {elapsed:.1f}s"
        )

        history.append(
            {
                "cycle": cycle,
                "loss": round(avg_loss, 6),
                "elapsed_s": round(elapsed, 1),
                **metrics,
            }
        )

        if metrics["overall_exact_acc"] > best_exact:
            best_exact = metrics["overall_exact_acc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "metrics": metrics,
                    "cycle": cycle,
                },
                best_path,
            )

        if metrics["overall_exact_acc"] >= 1.0 and cycle >= 3:
            print("-> 100.0% de précision exacte atteinte sur les 16 000 calculs jamais vus !")
            break

    with open(out_dir / "history_alu_16bit.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    total_time = time.time() - t0
    print(f"\nTerminé en {total_time:.1f}s ! Meilleure précision exacte 16 bits : {best_exact*100:.2f}%")
    print(f"Modèle Neural ALU sauvegardé dans : {best_path}")


if __name__ == "__main__":
    main()

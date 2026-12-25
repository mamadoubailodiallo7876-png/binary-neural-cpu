"""Self-improving training loop for 16-bit binary arithmetic (+, -, *, /)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dataset16 import (
    OPS,
    build_test_set,
    encode_examples,
    sample_pairs_for_op,
)
from model16 import BinaryArithmeticNet16


def evaluate_model(
    model: BinaryArithmeticNet16,
    test_set: dict[int, tuple[np.ndarray, np.ndarray]],
    batch_size: int = 2048,
) -> dict:
    """Evaluate exact-match and bit-level accuracy per operation."""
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


def self_diagnose_and_mine_errors(
    model: BinaryArithmeticNet16,
    probes_per_op: int,
    rng: np.random.Generator,
    forbidden: set[tuple[int, int, int]],
    batch_size: int = 2048,
) -> tuple[dict[int, float], list[tuple[int, int, int]]]:
    """Probe model on fresh unseen 16-bit examples and mine mistakes."""
    model.eval()
    op_error_rates: dict[int, float] = {}
    hard_examples: list[tuple[int, int, int]] = []

    with torch.no_grad():
        for op_id in range(4):
            a_sub, b_sub = sample_pairs_for_op(op_id, probes_per_op, rng, forbidden=forbidden)
            op_ids = np.full(len(a_sub), op_id, dtype=np.int64)
            X_np, Y_np = encode_examples(a_sub, b_sub, op_ids)
            wrong_mask = np.zeros(len(a_sub), dtype=bool)

            for start in range(0, len(a_sub), batch_size):
                end = min(start + batch_size, len(a_sub))
                xb = torch.from_numpy(X_np[start:end])
                yb = torch.from_numpy(Y_np[start:end]).to(torch.int64)
                pred_bits = model.predict_bits(xb)
                exact = (pred_bits == yb).all(dim=1).numpy()
                wrong_mask[start:end] = ~exact

            op_error_rates[op_id] = float(wrong_mask.mean())
            for wi in np.nonzero(wrong_mask)[0]:
                hard_examples.append((int(a_sub[wi]), int(b_sub[wi]), op_id))

    return op_error_rates, hard_examples


def train_epochs(
    model: BinaryArithmeticNet16,
    optimizer: torch.optim.Optimizer,
    X_np: np.ndarray,
    Y_np: np.ndarray,
    epochs: int,
    batch_size: int = 1024,
) -> float:
    """Train model for a number of epochs and return final average BCE loss."""
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    dataset = TensorDataset(torch.from_numpy(X_np), torch.from_numpy(Y_np))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    last_loss = 0.0
    for _ in range(epochs):
        running_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        last_loss = running_loss / max(n_batches, 1)
    return last_loss


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    out_dir = Path(__file__).resolve().parent
    t0 = time.time()

    print("=== Préparation de l'univers binaire 16 bits (+, -, *, /) ===")
    test_set, forbidden = build_test_set(per_op=4000, seed=1234)
    total_test = sum(len(v[0]) for v in test_set.values())
    print(f"Univers 16 bits : ~17,18 milliards de calculs possibles | Test strict jamais vu : {total_test:,} calculs")

    model = BinaryArithmeticNet16(hidden_dim=512, num_blocks=5, dropout=0.0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Modèle BinaryArithmeticNet16 : {n_params:,} paramètres (34 bits -> 33 bits)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)

    hard_buffer: list[tuple[int, int, int]] = []
    total_seen = 0
    history = []
    best_score = -1.0
    best_path = out_dir / "best_model_16bit.pt"

    num_cycles = 8
    for cycle in range(num_cycles + 1):
        c_start = time.time()

        if cycle == 0:
            focus_probs = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
            fresh_budget = 24000
            epochs = 6
            lr = 2.0e-3
        else:
            op_err, new_hard = self_diagnose_and_mine_errors(
                model, probes_per_op=3000, rng=rng, forbidden=forbidden
            )
            hard_buffer.extend(new_hard)
            if len(hard_buffer) > 30000:
                # Keep most recent mistakes
                hard_buffer = hard_buffer[-30000:]

            # Adaptive focus proportional to error rate (with rehearsal floor 0.08)
            raw_weights = np.array([op_err[i] + 0.08 for i in range(4)], dtype=np.float64)
            focus_probs = raw_weights / raw_weights.sum()
            fresh_budget = 36000
            epochs = 5 if cycle < num_cycles else 7
            lr = 2.0e-3 * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * cycle / num_cycles)))

        for pg in optimizer.param_groups:
            pg["lr"] = float(lr)

        # Sample fresh 16-bit examples according to adaptive focus
        train_items: list[tuple[int, int, int]] = []
        for op_id in range(4):
            k = int(round(fresh_budget * focus_probs[op_id]))
            a_new, b_new = sample_pairs_for_op(op_id, k, rng, forbidden=forbidden)
            train_items.extend(zip(a_new.tolist(), b_new.tolist(), [op_id] * k))
            total_seen += k

        # Mix in hard examples from previous self-evaluations
        if hard_buffer:
            n_hard = min(len(hard_buffer), 16000)
            sel = rng.choice(len(hard_buffer), size=n_hard, replace=False)
            for idx in sel:
                train_items.append(hard_buffer[int(idx)])

        arr = np.array(train_items, dtype=np.int64)
        X_train, Y_train = encode_examples(arr[:, 0], arr[:, 1], arr[:, 2])

        loss = train_epochs(model, optimizer, X_train, Y_train, epochs=epochs, batch_size=1024)
        metrics = evaluate_model(model, test_set, batch_size=2048)

        elapsed = time.time() - c_start
        focus_info = {OPS[i]: round(float(focus_probs[i]), 3) for i in range(4)}
        record = {
            "cycle": cycle,
            "total_fresh_seen": total_seen,
            "cycle_batch_examples": len(train_items),
            "hard_buffer": len(hard_buffer),
            "focus_weights": focus_info,
            "lr": round(float(lr), 6),
            "loss": round(loss, 5),
            "elapsed_s": round(elapsed, 1),
            **metrics,
        }
        history.append(record)

        per = metrics["per_op"]
        print(
            f"Cycle {cycle}/{num_cycles} | Vus: {total_seen:7d} (hard:{len(hard_buffer):5d}) | "
            f"Loss: {loss:.4f} | Test Exact: {metrics['overall_exact_acc']*100:5.1f}% "
            f"[+: {per['+']['exact_acc']*100:5.1f}%, -: {per['-']['exact_acc']*100:5.1f}%, "
            f"*: {per['*']['exact_acc']*100:5.1f}%, /: {per['/']['exact_acc']*100:5.1f}%] "
            f"| Bits: {metrics['overall_bit_acc']*100:5.1f}% | {elapsed:.1f}s"
        )

        # Save best checkpoint (by overall exact acc, tie-break on bit acc)
        score = metrics["overall_exact_acc"] + 0.01 * metrics["overall_bit_acc"]
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hidden_dim": model.hidden_dim,
                    "num_blocks": model.num_blocks,
                    "metrics": metrics,
                    "cycle": cycle,
                },
                best_path,
            )

    with open(out_dir / "history_16bit.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    total_time = time.time() - t0
    best_exact = max(h["overall_exact_acc"] for h in history)
    best_bits = max(h["overall_bit_acc"] for h in history)
    print(f"\nTerminé en {total_time:.1f}s ! Meilleure précision exacte : {best_exact*100:.2f}% | Bits : {best_bits*100:.2f}%")
    print(f"Modèle 16 bits sauvegardé dans : {best_path}")


if __name__ == "__main__":
    main()

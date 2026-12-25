"""Self-improving training loop for 8-bit binary arithmetic (+, -, *, /)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import (
    OPS,
    build_universe_split,
    encode_examples,
)
from model import BinaryArithmeticNet


def evaluate_model(
    model: BinaryArithmeticNet,
    split: dict[int, tuple[np.ndarray, np.ndarray]],
    batch_size: int = 2048,
    max_per_op: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """Evaluate exact-match and bit-level accuracy per operation."""
    model.eval()
    per_op: dict[str, dict[str, float]] = {}
    all_exact = []
    all_bit = []

    with torch.no_grad():
        for op_id, op_sym in enumerate(OPS):
            a_arr, b_arr = split[op_id]
            if max_per_op is not None and len(a_arr) > max_per_op:
                idx = rng.choice(len(a_arr), size=max_per_op, replace=False) if rng is not None else np.arange(max_per_op)
                a_arr, b_arr = a_arr[idx], b_arr[idx]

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
    model: BinaryArithmeticNet,
    train_pool: dict[int, tuple[np.ndarray, np.ndarray]],
    probes_per_op: int,
    rng: np.random.Generator,
    batch_size: int = 2048,
) -> tuple[dict[int, float], list[tuple[int, int, int]]]:
    """Run self-evaluation on train_pool probes and return (op_error_rates, hard_examples)."""
    model.eval()
    op_error_rates: dict[int, float] = {}
    hard_examples: list[tuple[int, int, int]] = []

    with torch.no_grad():
        for op_id in range(4):
            a_pool, b_pool = train_pool[op_id]
            n_probe = min(probes_per_op, len(a_pool))
            idx = rng.choice(len(a_pool), size=n_probe, replace=False)
            a_sub = a_pool[idx]
            b_sub = b_pool[idx]
            op_ids = np.full(n_probe, op_id, dtype=np.int64)

            X_np, Y_np = encode_examples(a_sub, b_sub, op_ids)
            wrong_mask = np.zeros(n_probe, dtype=bool)

            for start in range(0, n_probe, batch_size):
                end = min(start + batch_size, n_probe)
                xb = torch.from_numpy(X_np[start:end])
                yb = torch.from_numpy(Y_np[start:end]).to(torch.int64)
                pred_bits = model.predict_bits(xb)
                exact = (pred_bits == yb).all(dim=1).numpy()
                wrong_mask[start:end] = ~exact

            err_rate = float(wrong_mask.mean())
            op_error_rates[op_id] = err_rate

            wrong_indices = np.nonzero(wrong_mask)[0]
            for wi in wrong_indices:
                hard_examples.append((int(a_sub[wi]), int(b_sub[wi]), op_id))

    return op_error_rates, hard_examples


def train_epochs(
    model: BinaryArithmeticNet,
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

    print("=== Préparation de l'univers binaire 8 bits (+, -, *, /) ===")
    splits = build_universe_split(test_ratio=0.10, seed=42)
    train_pool = splits["train_pool"]
    test_set = splits["test_set"]

    total_train_pool = sum(len(v[0]) for v in train_pool.values())
    total_test = sum(len(v[0]) for v in test_set.values())
    print(f"Pool d'entraînement : {total_train_pool:,} calculs | Test jamais vu : {total_test:,} calculs")

    model = BinaryArithmeticNet(hidden_dim=384, num_blocks=4, dropout=0.0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Modèle BinaryArithmeticNet : {n_params:,} paramètres")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)

    # Track seen training examples (stored as tuples) and hard-example replay buffer
    active_set: set[tuple[int, int, int]] = set()
    hard_buffer: set[tuple[int, int, int]] = set()

    # Cycle 0: Initial small balanced seed dataset (3,000 per op = 12,000 examples)
    for op_id in range(4):
        a_pool, b_pool = train_pool[op_id]
        idx = rng.choice(len(a_pool), size=3000, replace=False)
        for i in idx:
            active_set.add((int(a_pool[i]), int(b_pool[i]), op_id))

    history = []
    best_exact = -1.0
    best_path = out_dir / "best_model.pt"

    num_cycles = 8
    for cycle in range(num_cycles + 1):
        c_start = time.time()
        if cycle == 0:
            focus_info = {op: 0.25 for op in OPS}
            epochs = 8
            lr = 2.5e-3
        else:
            # 1. Self-diagnosis on train_pool probes
            op_err, new_hard = self_diagnose_and_mine_errors(
                model, train_pool, probes_per_op=4000, rng=rng
            )
            for ex in new_hard:
                hard_buffer.add(ex)
                active_set.add(ex)

            # Cap hard buffer to keep training focused on most recent/hardest mistakes
            if len(hard_buffer) > 30000:
                hard_list = list(hard_buffer)
                keep_idx = rng.choice(len(hard_list), size=30000, replace=False)
                hard_buffer = {hard_list[i] for i in keep_idx}

            # 2. Adaptive allocation: more new exercises on operations with higher error rate
            raw_weights = np.array([op_err[i] + 0.05 for i in range(4)], dtype=np.float64)
            probs = raw_weights / raw_weights.sum()
            focus_info = {OPS[i]: round(float(probs[i]), 3) for i in range(4)}

            new_budget = 14000
            for op_id in range(4):
                k = int(round(new_budget * probs[op_id]))
                a_pool, b_pool = train_pool[op_id]
                idx = rng.choice(len(a_pool), size=min(k, len(a_pool)), replace=False)
                for i in idx:
                    active_set.add((int(a_pool[i]), int(b_pool[i]), op_id))

            epochs = 6 if cycle < num_cycles else 10
            # Gentle cosine decay across cycles
            lr = 2.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * cycle / num_cycles)))

        for pg in optimizer.param_groups:
            pg["lr"] = float(lr)

        # Build training arrays: active_set + 1x oversampling of hard_buffer
        train_items = list(active_set)
        if hard_buffer:
            hard_sample = list(hard_buffer)
            if len(hard_sample) > 15000:
                sel = rng.choice(len(hard_sample), size=15000, replace=False)
                hard_sample = [hard_sample[i] for i in sel]
            train_items.extend(hard_sample)

        arr = np.array(train_items, dtype=np.int64)
        X_train, Y_train = encode_examples(arr[:, 0], arr[:, 1], arr[:, 2])

        loss = train_epochs(model, optimizer, X_train, Y_train, epochs=epochs, batch_size=1024)
        metrics = evaluate_model(model, test_set, batch_size=2048)

        elapsed = time.time() - c_start
        record = {
            "cycle": cycle,
            "active_examples": len(active_set),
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
            f"Cycle {cycle}/{num_cycles} | Ex: {len(active_set):6d} (hard:{len(hard_buffer):5d}) | "
            f"Loss: {loss:.4f} | Test Exact: {metrics['overall_exact_acc']*100:5.1f}% "
            f"[+: {per['+']['exact_acc']*100:5.1f}%, -: {per['-']['exact_acc']*100:5.1f}%, "
            f"*: {per['*']['exact_acc']*100:5.1f}%, /: {per['/']['exact_acc']*100:5.1f}%] "
            f"| Bits: {metrics['overall_bit_acc']*100:5.1f}% | {elapsed:.1f}s"
        )

        if metrics["overall_exact_acc"] > best_exact:
            best_exact = metrics["overall_exact_acc"]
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

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    total_time = time.time() - t0
    print(f"\nTerminé en {total_time:.1f}s ! Meilleure précision exacte (test jamais vu) : {best_exact*100:.2f}%")
    print(f"Modèle sauvegardé dans : {best_path}")


if __name__ == "__main__":
    main()

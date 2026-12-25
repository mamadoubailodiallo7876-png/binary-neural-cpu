"""Binary encoding, decoding, and leak-free on-the-fly sampling for 16-bit arithmetic."""

from __future__ import annotations

import numpy as np

BITS = 16
MAX_VAL = (1 << BITS) - 1  # 65535
OPS = ["+", "-", "*", "/"]
OP_TO_ID = {op: idx for idx, op in enumerate(OPS)}

INPUT_BITS = BITS + BITS + 2   # A (16) + B (16) + op (2) = 34 bits
OUTPUT_BITS = 1 + (BITS * 2)   # sign (1) + magnitude (32) = 33 bits


def int_to_bits_batch(values: np.ndarray, num_bits: int) -> np.ndarray:
    """Convert non-negative integer array (N,) to MSB-first binary matrix (N, num_bits) float32."""
    shifts = np.arange(num_bits - 1, -1, -1, dtype=np.int64)
    return ((values[:, None] >> shifts[None, :]) & 1).astype(np.float32)


def bits_to_int_batch(bits: np.ndarray) -> np.ndarray:
    """Convert MSB-first binary matrix (N, num_bits) of 0/1 to integer array (N,)."""
    num_bits = bits.shape[1]
    weights = (1 << np.arange(num_bits - 1, -1, -1, dtype=np.int64))
    return (bits.astype(np.int64) * weights[None, :]).sum(axis=1)


def compute_oracle(a: np.ndarray, b: np.ndarray, op_id: int) -> np.ndarray:
    """Compute exact 64-bit integer ground truth for an operation."""
    a64 = a.astype(np.int64)
    b64 = b.astype(np.int64)
    if op_id == 0:
        return a64 + b64
    if op_id == 1:
        return a64 - b64
    if op_id == 2:
        return a64 * b64
    if op_id == 3:
        return a64 // b64
    raise ValueError(f"Unknown op_id: {op_id}")


def encode_examples(a: np.ndarray, b: np.ndarray, op_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode arrays of (a, b, op_id) into X (N, 34) and Y (N, 33)."""
    n = len(a)
    a_bits = int_to_bits_batch(a.astype(np.int64), BITS)
    b_bits = int_to_bits_batch(b.astype(np.int64), BITS)
    op_bits = int_to_bits_batch(op_ids.astype(np.int64), 2)
    X = np.concatenate([a_bits, b_bits, op_bits], axis=1)

    results = np.empty(n, dtype=np.int64)
    for op_id in range(4):
        mask = op_ids == op_id
        if np.any(mask):
            results[mask] = compute_oracle(a[mask], b[mask], op_id)

    signs = (results < 0).astype(np.float32)[:, None]
    magnitudes = np.abs(results)
    mag_bits = int_to_bits_batch(magnitudes, BITS * 2)
    Y = np.concatenate([signs, mag_bits], axis=1)
    return X, Y


def decode_predictions(pred_bits: np.ndarray) -> np.ndarray:
    """Decode binary prediction matrix (N, 33) into signed integer array (N,)."""
    signs = pred_bits[:, 0].astype(np.int64)
    mags = bits_to_int_batch(pred_bits[:, 1:])
    return np.where(signs == 1, -mags, mags)


def format_bits(bits: np.ndarray) -> str:
    return "".join("1" if int(x) else "0" for x in bits)


def sample_pairs_for_op(
    op_id: int,
    n: int,
    rng: np.random.Generator,
    forbidden: set[tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample n valid 16-bit (a, b) pairs for op_id, avoiding any pair in forbidden.

    For division, mixes uniform pairs with smaller divisors so quotients span the full range.
    """
    a_list: list[int] = []
    b_list: list[int] = []

    while len(a_list) < n:
        need = int((n - len(a_list)) * 1.05) + 16
        a = rng.integers(0, MAX_VAL + 1, size=need, dtype=np.int64)
        if op_id == 3:
            # 50% full uniform divisor [1, 65535], 50% log-uniform / smaller divisors for rich quotients
            half = need // 2
            b_hi = rng.integers(1, MAX_VAL + 1, size=half, dtype=np.int64)
            exps = rng.uniform(0.0, 16.0, size=need - half)
            b_lo = np.clip(np.floor(2.0 ** exps).astype(np.int64), 1, MAX_VAL)
            b = np.concatenate([b_hi, b_lo])
        else:
            b = rng.integers(0, MAX_VAL + 1, size=need, dtype=np.int64)

        if forbidden is None:
            take = min(need, n - len(a_list))
            a_list.extend(a[:take].tolist())
            b_list.extend(b[:take].tolist())
        else:
            for ai, bi in zip(a.tolist(), b.tolist()):
                if (ai, bi, op_id) not in forbidden:
                    a_list.append(ai)
                    b_list.append(bi)
                    if len(a_list) == n:
                        break

    return np.array(a_list, dtype=np.int64), np.array(b_list, dtype=np.int64)


def build_test_set(per_op: int = 5000, seed: int = 1234) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], set[tuple[int, int, int]]]:
    """Build a strictly held-out 16-bit test set and its lookup set."""
    rng = np.random.default_rng(seed)
    test_set: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    forbidden: set[tuple[int, int, int]] = set()

    for op_id in range(4):
        a, b = sample_pairs_for_op(op_id, per_op, rng, forbidden=forbidden)
        test_set[op_id] = (a, b)
        for ai, bi in zip(a.tolist(), b.tolist()):
            forbidden.add((ai, bi, op_id))

    return test_set, forbidden

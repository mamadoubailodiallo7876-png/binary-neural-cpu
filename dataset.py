"""Binary encoding, decoding, and leak-free dataset generation for 8-bit arithmetic."""

from __future__ import annotations

import numpy as np

OPS = ["+", "-", "*", "/"]
OP_TO_ID = {op: idx for idx, op in enumerate(OPS)}
OP_TO_BITS = {
    0: (0, 0),  # +
    1: (0, 1),  # -
    2: (1, 0),  # *
    3: (1, 1),  # /
}

INPUT_BITS = 8 + 8 + 2  # A (8) + B (8) + op (2) = 18 bits
OUTPUT_BITS = 1 + 16    # sign (1) + magnitude (16) = 17 bits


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
    """Compute exact integer ground truth for an operation."""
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
    """Encode arrays of (a, b, op_id) into binary feature matrix X (N, 18) and target matrix Y (N, 17)."""
    n = len(a)
    a_bits = int_to_bits_batch(a.astype(np.int64), 8)
    b_bits = int_to_bits_batch(b.astype(np.int64), 8)
    op_bits = int_to_bits_batch(op_ids.astype(np.int64), 2)
    X = np.concatenate([a_bits, b_bits, op_bits], axis=1)

    results = np.empty(n, dtype=np.int64)
    for op_id in range(4):
        mask = op_ids == op_id
        if np.any(mask):
            results[mask] = compute_oracle(a[mask], b[mask], op_id)

    signs = (results < 0).astype(np.float32)[:, None]
    magnitudes = np.abs(results)
    mag_bits = int_to_bits_batch(magnitudes, 16)
    Y = np.concatenate([signs, mag_bits], axis=1)
    return X, Y


def decode_predictions(pred_bits: np.ndarray) -> np.ndarray:
    """Decode binary prediction matrix (N, 17) into signed integer array (N,)."""
    signs = pred_bits[:, 0].astype(np.int64)
    mags = bits_to_int_batch(pred_bits[:, 1:])
    return np.where(signs == 1, -mags, mags)


def format_bits(bits: np.ndarray) -> str:
    """Format a 1D array of 0/1 values as a binary string."""
    return "".join("1" if int(x) else "0" for x in bits)


def build_universe_split(test_ratio: float = 0.10, seed: int = 42) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Build complete 8-bit problem universe split into strictly disjoint train_pool and test_set.

    Returns a dict with keys 'train_pool' and 'test_set', each mapping op_id -> (a_arr, b_arr).
    """
    rng = np.random.default_rng(seed)
    train_pool: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    test_set: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    grid_a, grid_b = np.meshgrid(np.arange(256, dtype=np.int64), np.arange(256, dtype=np.int64), indexing="ij")
    all_a = grid_a.ravel()
    all_b = grid_b.ravel()

    for op_id in range(4):
        if op_id == 3:  # division: exclude b == 0
            valid = all_b > 0
            a_op = all_a[valid]
            b_op = all_b[valid]
        else:
            a_op = all_a
            b_op = all_b

        perm = rng.permutation(len(a_op))
        n_test = int(len(a_op) * test_ratio)
        test_idx = perm[:n_test]
        train_idx = perm[n_test:]

        test_set[op_id] = (a_op[test_idx], b_op[test_idx])
        train_pool[op_id] = (a_op[train_idx], b_op[train_idx])

    return {"train_pool": train_pool, "test_set": test_set}

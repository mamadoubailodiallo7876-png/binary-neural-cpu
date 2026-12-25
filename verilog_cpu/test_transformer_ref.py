"""Generate a real Transformer Scaled Dot-Product Self-Attention test (T=8 tokens, D=8 head dim)
comparing float32 PyTorch F.scaled_dot_product_attention against our bit-exact INT8 Hardware
Self-Attention engine (transformer_attn_engine.v: Q*K^T -> Hardware Exp LUT Softmax -> Attn*V).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

np.random.seed(42)

# Hardware exp LUT: round(255 * exp(-idx / 4.0)) for idx in 0..15
EXP_LUT = [int(round(255.0 * np.exp(-i / 4.0))) for i in range(16)]


def hw_self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-accurate replica of transformer_attn_engine.v (T=8, D=8)."""
    T, D = Q.shape
    scores = Q.astype(np.int32) @ K.astype(np.int32).T  # (8, 8)
    attn_q8 = np.zeros((T, T), dtype=np.int32)
    out = np.zeros((T, D), dtype=np.int8)

    for i in range(T):
        row = scores[i]
        m = int(np.max(row))
        w = np.zeros(T, dtype=np.int32)
        for j in range(T):
            diff = m - int(row[j])  # >= 0
            idx = diff >> 5         # divide by 32 (~scale factor for INT8 dot products)
            if idx > 15:
                idx = 15
            w[j] = EXP_LUT[idx]
        sum_w = int(np.sum(w))
        for j in range(T):
            attn_q8[i, j] = (int(w[j]) * 255) // sum_w

    for i in range(T):
        for d in range(D):
            acc = 0
            for j in range(T):
                acc += int(attn_q8[i, j]) * int(V[j, d])
            val = acc >> 8
            out[i, d] = np.int8(max(-127, min(127, val)))
    return out, attn_q8


def main() -> None:
    T, D = 8, 8
    # Structured associative-memory tokens: each query i strongly attends to key (7 - i)
    K = np.random.randint(-20, 21, size=(T, D), dtype=np.int8)
    V = np.random.randint(-60, 61, size=(T, D), dtype=np.int8)
    Q = np.zeros((T, D), dtype=np.int8)
    for i in range(T):
        # Query i = reversed Key (7 - i) + small noise
        noise = np.random.randint(-3, 4, size=(D,))
        Q[i] = np.clip(K[7 - i].astype(np.int32) + noise, -32, 32).astype(np.int8)

    hw_out, attn_q8 = hw_self_attention(Q, K, V)

    # Compare with float32 PyTorch Scaled Dot-Product Attention (scaled to same temperature)
    q_f = torch.tensor(Q, dtype=torch.float32) / np.sqrt(128.0 / np.sqrt(D))
    k_f = torch.tensor(K, dtype=torch.float32) / np.sqrt(128.0 / np.sqrt(D))
    v_f = torch.tensor(V, dtype=torch.float32)
    pt_out = F.scaled_dot_product_attention(q_f.unsqueeze(0), k_f.unsqueeze(0), v_f.unsqueeze(0)).squeeze(0).numpy()

    # Cosine similarity between Hardware INT8 Attention and Float32 PyTorch Attention
    cos_sim = float(
        np.dot(hw_out.astype(np.float32).ravel(), pt_out.ravel())
        / (np.linalg.norm(hw_out.astype(np.float32)) * np.linalg.norm(pt_out))
    )

    out_dir = Path(__file__).resolve().parent
    (out_dir / "attn_q.hex").write_text("\n".join(f"{int(v) & 0xFF:02X}" for v in Q.ravel()) + "\n")
    (out_dir / "attn_k.hex").write_text("\n".join(f"{int(v) & 0xFF:02X}" for v in K.ravel()) + "\n")
    (out_dir / "attn_v.hex").write_text("\n".join(f"{int(v) & 0xFF:02X}" for v in V.ravel()) + "\n")
    (out_dir / "attn_ref_out.hex").write_text("\n".join(f"{int(v) & 0xFF:02X}" for v in hw_out.ravel()) + "\n")

    print(f"Hardware Exp LUT (0..15): {EXP_LUT}")
    print(f"Cosine similarity vs PyTorch float32 F.scaled_dot_product_attention: {cos_sim:.4f}")
    print("Top attended key per query:", [int(np.argmax(attn_q8[i])) for i in range(T)], "(expected [7,6,5,4,3,2,1,0])")
    print("Exported attn_q.hex, attn_k.hex, attn_v.hex, attn_ref_out.hex")


if __name__ == "__main__":
    main()

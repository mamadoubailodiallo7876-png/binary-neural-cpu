"""Train a real Autoregressive Causal Transformer (Mini-LLM) in PyTorch:
  Vocab = 16 chars, Context = 8 tokens, d_model = 8, d_ff = 16 (ReLU), 1 Causal Attention Head.
  Architecture (bias-free, INT8-quantizable):
    X   = E_tok[tok] + E_pos[pos]                 (T x 8)
    Q,K,V = X @ W_q, X @ W_k, X @ W_v             (T x 8)
    A   = CausalSoftmax(Q @ K^T / scale) @ V      (T x 8)
    H1  = X + A                                   (Residual 1)
    F   = ReLU(H1 @ W_ff1) @ W_ff2                (8 -> 16 -> 8)
    H2  = H1 + F                                  (Residual 2)
    Logits = H2 @ W_lm                            (T x 16)

Exports bit-exact INT8 weights (.hex) for our synthesizable Verilog Mini-LLM chip (mini_llm_chip.v)!
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(123)
np.random.seed(123)

VOCAB = " ABCILMNOPRSUY!\n"  # 16 characters (IDs 0..15)
assert len(VOCAB) == 16
C2I = {c: i for i, c in enumerate(VOCAB)}
I2C = {i: c for i, c in enumerate(VOCAB)}

# 3 distinct 8-char sequences to learn autoregressively from 3-char prompts:
#   "AI " -> "AI SOC!\n"
#   "CPU" -> "CPU RUN\n"
#   "NPU" -> "NPU AI!\n"
SEQUENCES = [
    "AI SOC!\n",
    "CPU RUN\n",
    "NPU AI!\n",
]

EXP_LUT = [int(round(255.0 * np.exp(-i / 4.0))) for i in range(16)]


class MiniLLM(nn.Module):
    def __init__(self, vocab_size: int = 16, max_len: int = 8, d_model: int = 8, d_ff: int = 16) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.ff1 = nn.Linear(d_model, d_ff, bias=False)
        self.ff2 = nn.Linear(d_ff, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        q, k, v = self.wq(x), self.wk(x), self.wv(x)
        scores = (q @ k.transpose(-2, -1)) / np.sqrt(x.shape[-1])
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1) @ v
        h1 = x + attn
        ff = self.ff2(F.relu(self.ff1(h1)))
        h2 = h1 + ff
        return self.lm_head(h2)


def clamp_i8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, -127, 127).astype(np.int8)


def quantize_mat(w: np.ndarray, scale: float = 48.0) -> np.ndarray:
    return clamp_i8(np.round(w * scale))


def hw_mini_llm_next_token(
    tokens: list[int],
    E_tok: np.ndarray,
    E_pos: np.ndarray,
    W_q: np.ndarray,
    W_k: np.ndarray,
    W_v: np.ndarray,
    W_ff1: np.ndarray,
    W_ff2: np.ndarray,
    W_lm: np.ndarray,
) -> int:
    """Bit-exact integer replica of mini_llm_chip.v."""
    T = len(tokens)
    D = 8
    # 1. Embedding + Positional
    X = np.zeros((T, D), dtype=np.int8)
    for t in range(T):
        s = E_tok[tokens[t]].astype(np.int32) + E_pos[t].astype(np.int32)
        X[t] = clamp_i8(s)

    # 2. Q, K, V projections (shift >> 6)
    Q = clamp_i8((X.astype(np.int32) @ W_q.astype(np.int32)) >> 6)
    K = clamp_i8((X.astype(np.int32) @ W_k.astype(np.int32)) >> 6)
    V = clamp_i8((X.astype(np.int32) @ W_v.astype(np.int32)) >> 6)

    # 3. Causal Self-Attention for the LAST token (pos = T - 1) over keys 0..T-1
    last = T - 1
    scores = np.zeros(T, dtype=np.int32)
    for j in range(T):
        scores[j] = int(np.dot(Q[last].astype(np.int32), K[j].astype(np.int32)))

    m = int(np.max(scores))
    w = np.zeros(T, dtype=np.int32)
    for j in range(T):
        idx = (m - int(scores[j])) >> 5
        if idx > 15:
            idx = 15
        w[j] = EXP_LUT[idx]
    sum_w = int(np.sum(w))
    attn_q8 = [(int(w[j]) * 255) // sum_w for j in range(T)]

    attn_vec = np.zeros(D, dtype=np.int8)
    for d in range(D):
        acc = sum(attn_q8[j] * int(V[j, d]) for j in range(T))
        attn_vec[d] = np.int8(max(-127, min(127, acc >> 8)))

    # 4. Residual 1
    h1 = clamp_i8(X[last].astype(np.int32) + attn_vec.astype(np.int32))

    # 5. FFN: 8 -> 16 (ReLU, >>6) -> 8 (>>6) + Residual 2
    ff_h = np.maximum(0, (h1.astype(np.int32) @ W_ff1.astype(np.int32)) >> 6)
    ff_h = clamp_i8(ff_h)
    ff_o = clamp_i8((ff_h.astype(np.int32) @ W_ff2.astype(np.int32)) >> 6)
    h2 = clamp_i8(h1.astype(np.int32) + ff_o.astype(np.int32))

    # 6. LM Head (8 -> 16) + Argmax
    logits = h2.astype(np.int32) @ W_lm.astype(np.int32)
    return int(np.argmax(logits))


def main() -> None:
    data = torch.tensor([[C2I[c] for c in seq] for seq in SEQUENCES], dtype=torch.long)
    X_in = data[:, :-1]   # (3, 7)
    Y_tgt = data[:, 1:]   # (3, 7)

    model = MiniLLM()
    opt = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-4)
    for _ in range(600):
        opt.zero_grad()
        logits = model(X_in)
        loss = F.cross_entropy(logits.reshape(-1, 16), Y_tgt.reshape(-1))
        loss.backward()
        opt.step()

    # Quantize all matrices to INT8 (scale = 64.0 matches >> 6 shift cleanly!)
    scale = 64.0
    E_tok = quantize_mat(model.tok_emb.weight.detach().numpy(), scale=32.0)  # (16, 8)
    E_pos = quantize_mat(model.pos_emb.weight.detach().numpy(), scale=32.0)  # (8, 8)
    W_q = quantize_mat(model.wq.weight.detach().numpy().T, scale=scale)      # (8, 8)
    W_k = quantize_mat(model.wk.weight.detach().numpy().T, scale=scale)      # (8, 8)
    W_v = quantize_mat(model.wv.weight.detach().numpy().T, scale=scale)      # (8, 8)
    W_ff1 = quantize_mat(model.ff1.weight.detach().numpy().T, scale=scale)   # (8, 16)
    W_ff2 = quantize_mat(model.ff2.weight.detach().numpy().T, scale=scale)   # (16, 8)
    W_lm = quantize_mat(model.lm_head.weight.detach().numpy().T, scale=scale) # (8, 16)

    # Test autoregressive generation from 3-char prompts in bit-exact hardware integer math!
    all_ok = True
    for seq in SEQUENCES:
        toks = [C2I[c] for c in seq[:3]]
        while len(toks) < 8:
            nxt = hw_mini_llm_next_token(toks, E_tok, E_pos, W_q, W_k, W_v, W_ff1, W_ff2, W_lm)
            toks.append(nxt)
        gen = "".join(I2C[t] for t in toks)
        ok = gen == seq
        all_ok = all_ok and ok
        print(f"  Prompt {seq[:3]!r} -> Generated {gen!r} (expected {seq!r}) [{'OK' if ok else 'ERR'}]")

    assert all_ok, "INT8 quantized Mini-LLM failed to match target sequences!"

    out_dir = Path(__file__).resolve().parent

    def dump(name: str, arr: np.ndarray) -> None:
        (out_dir / name).write_text("\n".join(f"{int(v) & 0xFF:02X}" for v in arr.ravel()) + "\n")

    dump("llm_etok.hex", E_tok)
    dump("llm_epos.hex", E_pos)
    dump("llm_wq.hex", W_q)
    dump("llm_wk.hex", W_k)
    dump("llm_wv.hex", W_v)
    dump("llm_wff1.hex", W_ff1)
    dump("llm_wff2.hex", W_ff2)
    dump("llm_wlm.hex", W_lm)

    total_bytes = sum(a.size for a in [E_tok, E_pos, W_q, W_k, W_v, W_ff1, W_ff2, W_lm])
    print(f"Mini-LLM INT8 exported! Total weights: {total_bytes} bytes (100% exact autoregressive generation!)")


if __name__ == "__main__":
    main()

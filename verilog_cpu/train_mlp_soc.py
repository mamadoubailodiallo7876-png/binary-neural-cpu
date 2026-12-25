"""Train a real 2-Layer Deep MLP (64 -> 16 ReLU -> 10) in PyTorch on noisy/shifted 8x8 digits
and export INT8 quantized weights (W1, W2) + 64 test images for the Quad-Tile 1024-MAC AI SoC!

Hardware forward pass on soc_ai_chip_quad.v:
  Layer 1: H_int32 = ReLU(X_int8 @ W1_int8)        [64x64] x [64x16] -> [64x16]
  ReQuant: H_int8  = clamp(H_int32 >> shift, 0, 127)
  Layer 2: Y_int32 = H_int8 @ W2_int8              [64x16] x [16x16] -> [64x16] (10 classes)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)

# Clean 8x8 digit templates (0..9)
TEMPLATES = {
    0: [
        "00111100",
        "01100110",
        "01100110",
        "01100110",
        "01100110",
        "01100110",
        "01100110",
        "00111100",
    ],
    1: [
        "00011000",
        "00111000",
        "01111000",
        "00011000",
        "00011000",
        "00011000",
        "00011000",
        "01111110",
    ],
    2: [
        "00111100",
        "01100110",
        "00000110",
        "00001100",
        "00011000",
        "00110000",
        "01100000",
        "01111110",
    ],
    3: [
        "00111100",
        "01100110",
        "00000110",
        "00011100",
        "00000110",
        "00000110",
        "01100110",
        "00111100",
    ],
    4: [
        "00001100",
        "00011100",
        "00111100",
        "01101100",
        "01111110",
        "00001100",
        "00001100",
        "00001100",
    ],
    5: [
        "01111110",
        "01100000",
        "01111100",
        "00000110",
        "00000110",
        "00000110",
        "01100110",
        "00111100",
    ],
    6: [
        "00111100",
        "01100000",
        "01100000",
        "01111100",
        "01100110",
        "01100110",
        "01100110",
        "00111100",
    ],
    7: [
        "01111110",
        "00000110",
        "00001100",
        "00011000",
        "00011000",
        "00110000",
        "00110000",
        "00110000",
    ],
    8: [
        "00111100",
        "01100110",
        "01100110",
        "00111100",
        "01100110",
        "01100110",
        "01100110",
        "00111100",
    ],
    9: [
        "00111100",
        "01100110",
        "01100110",
        "00111110",
        "00000110",
        "00000110",
        "01100110",
        "00111100",
    ],
}


def make_sample(digit: int, rng: np.random.Generator, shift: bool = True, noise_prob: float = 0.06) -> np.ndarray:
    grid = np.array([[int(ch) for ch in row] for row in TEMPLATES[digit]], dtype=np.float32)
    if shift:
        dx = int(rng.choice([-1, 0, 0, 0, 1]))
        dy = int(rng.choice([-1, 0, 0, 0, 1]))
        grid = np.roll(grid, shift=(dy, dx), axis=(0, 1))
    flips = rng.random((8, 8)) < noise_prob
    grid = np.where(flips, 1.0 - grid, grid)
    # Encode as INT8-friendly bipolar values (-16 / +16) for high SNR in hardware
    return (grid * 32.0 - 16.0).reshape(-1)


def main() -> None:
    rng = np.random.default_rng(2026)

    # Generate 4,000 noisy & shifted training samples + 64 unseen test samples
    X_train, y_train = [], []
    for _ in range(400):
        for d in range(10):
            X_train.append(make_sample(d, rng, shift=True, noise_prob=0.06))
            y_train.append(d)
    X_train_t = torch.tensor(np.array(X_train), dtype=torch.float32) / 16.0
    y_train_t = torch.tensor(np.array(y_train), dtype=torch.long)

    # 2-Layer bias-free MLP: 64 -> 16 (ReLU) -> 10 (maps 1:1 to Quad-Tile NPU!)
    model = nn.Sequential(
        nn.Linear(64, 16, bias=False),
        nn.ReLU(),
        nn.Linear(16, 10, bias=False),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(250):
        opt.zero_grad()
        logits = model(X_train_t)
        loss = loss_fn(logits, y_train_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        train_acc = (model(X_train_t).argmax(dim=1) == y_train_t).float().mean().item()

    # Quantize W1 [64, 16] and W2 [16, 16] (padded to 16 cols) to signed INT8 [-127, 127]
    w1_f = model[0].weight.detach().numpy().T  # (64, 16)
    w2_f = model[2].weight.detach().numpy().T  # (16, 10)

    w1_q = np.clip(np.round(w1_f / np.max(np.abs(w1_f)) * 120.0), -127, 127).astype(np.int8)
    w2_q_10 = np.clip(np.round(w2_f / np.max(np.abs(w2_f)) * 120.0), -127, 127).astype(np.int8)
    w2_q = np.zeros((16, 16), dtype=np.int8)
    w2_q[:, :10] = w2_q_10

    # Generate 64 unseen noisy/shifted test digits (covering all 10 digits)
    X_test_i8 = np.zeros((64, 64), dtype=np.int8)
    y_test = np.zeros(64, dtype=np.int32)
    for i in range(64):
        d = i % 10
        X_test_i8[i] = make_sample(d, rng, shift=True, noise_prob=0.04).astype(np.int8)
        y_test[i] = d

    # Verify exact bit-accurate hardware INT8 -> INT32 -> shift -> INT8 -> INT32 inference!
    shift_bits = 8
    h_int32 = np.maximum(0, X_test_i8.astype(np.int32) @ w1_q.astype(np.int32))
    h_int8 = np.clip(h_int32 >> shift_bits, 0, 127).astype(np.int8)
    y_int32 = h_int8.astype(np.int32) @ w2_q.astype(np.int32)
    preds = y_int32[:, :10].argmax(axis=1)
    hw_hits = int((preds == y_test).sum())

    out_dir = Path(__file__).resolve().parent
    # Export hex files (8-bit two's complement hex per line)
    (out_dir / "mlp_w1.hex").write_text(
        "\n".join(f"{int(v) & 0xFF:02X}" for v in w1_q.reshape(-1)) + "\n", encoding="utf-8"
    )
    (out_dir / "mlp_w2.hex").write_text(
        "\n".join(f"{int(v) & 0xFF:02X}" for v in w2_q.reshape(-1)) + "\n", encoding="utf-8"
    )
    (out_dir / "mlp_inputs64.hex").write_text(
        "\n".join(f"{int(v) & 0xFF:02X}" for v in X_test_i8.reshape(-1)) + "\n", encoding="utf-8"
    )
    (out_dir / "mlp_labels64.hex").write_text(
        "\n".join(f"{int(v):02X}" for v in y_test) + "\n", encoding="utf-8"
    )

    print(f"2-Layer MLP (64->16 ReLU->10) trained! Train acc: {train_acc*100:.2f}%")
    print(f"Bit-accurate Hardware INT8 2-Layer (shift={shift_bits}): {hw_hits}/64 ({hw_hits/64*100:.1f}%)")
    print(f"Exported mlp_w1.hex (1024B), mlp_w2.hex (256B), mlp_inputs64.hex (4096B), mlp_labels64.hex (64B)")


if __name__ == "__main__":
    main()

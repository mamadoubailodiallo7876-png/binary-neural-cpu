"""Train a real 2D Convolutional Neural Network (CNN) in PyTorch:
  Input (1x8x8) -> Conv2d(1->4, 3x3, no bias) -> ReLU -> MaxPool2d(2x2) -> Flatten(36) -> Linear(36->10, no bias)

Exports bit-exact INT8 weights (cnn_kernels.hex, cnn_fc.hex) and 64 unseen noisy/shifted 8x8 digits
for our synthesizable Verilog 2D CNN accelerator (cnn_conv2d_engine.v).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from train_mlp_soc import TEMPLATES

torch.manual_seed(7)
np.random.seed(7)


def make_image_2d(digit: int, rng: np.random.Generator, noise_prob: float = 0.05) -> np.ndarray:
    grid = np.array([[int(ch) for ch in row] for row in TEMPLATES[digit]], dtype=np.float32)
    dx = int(rng.choice([-1, 0, 0, 1]))
    dy = int(rng.choice([-1, 0, 0, 1]))
    grid = np.roll(grid, shift=(dy, dx), axis=(0, 1))
    flips = rng.random((8, 8)) < noise_prob
    grid = np.where(flips, 1.0 - grid, grid)
    # Bipolar INT8-friendly encoding: -16 / +16
    return grid * 32.0 - 16.0


class TinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, kernel_size=3, bias=False)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(4 * 3 * 3, 10, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv(x)))
        return self.fc(x.flatten(1))


def hw_conv2d_maxpool_fc(
    img_i8: np.ndarray,
    k_i8: np.ndarray,
    fc_i8: np.ndarray,
    shift_bits: int = 7,
) -> tuple[int, np.ndarray]:
    """Exact bit-accurate replica of cnn_conv2d_engine.v."""
    # Conv2D: 4 filters x 6x6
    fmap = np.zeros((4, 6, 6), dtype=np.int8)
    for f in range(4):
        for r in range(6):
            for c in range(6):
                acc = int(np.sum(img_i8[r : r + 3, c : c + 3].astype(np.int32) * k_i8[f].astype(np.int32)))
                if acc < 0:
                    acc = 0
                q = acc >> shift_bits
                fmap[f, r, c] = min(127, q)
    # MaxPool 2x2: 4 filters x 3x3 = 36 features
    pooled = np.zeros((4, 3, 3), dtype=np.int8)
    for f in range(4):
        for r in range(3):
            for c in range(3):
                pooled[f, r, c] = np.max(fmap[f, 2 * r : 2 * r + 2, 2 * c : 2 * c + 2])
    flat = pooled.reshape(-1).astype(np.int32)
    scores = flat @ fc_i8.astype(np.int32)
    return int(np.argmax(scores)), scores


def main() -> None:
    rng = np.random.default_rng(2027)

    X_tr, y_tr = [], []
    for _ in range(500):
        for d in range(10):
            X_tr.append(make_image_2d(d, rng, noise_prob=0.05))
            y_tr.append(d)
    X_tr_t = torch.tensor(np.array(X_tr)[:, None, :, :], dtype=torch.float32) / 16.0
    y_tr_t = torch.tensor(np.array(y_tr), dtype=torch.long)

    model = TinyCNN()
    opt = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(250):
        opt.zero_grad()
        loss = loss_fn(model(X_tr_t), y_tr_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        tr_acc = (model(X_tr_t).argmax(dim=1) == y_tr_t).float().mean().item()

    # Quantize Conv2d kernels (4, 3, 3) and FC (36, 10) to signed INT8 [-127, 127]
    k_f = model.conv.weight.detach().numpy()[:, 0, :, :]  # (4, 3, 3)
    fc_f = model.fc.weight.detach().numpy().T              # (36, 10)

    k_i8 = np.clip(np.round(k_f / np.max(np.abs(k_f)) * 120.0), -127, 127).astype(np.int8)
    fc_i8 = np.clip(np.round(fc_f / np.max(np.abs(fc_f)) * 120.0), -127, 127).astype(np.int8)

    # Generate 64 unseen noisy & shifted 8x8 test digits
    X_te = np.zeros((64, 8, 8), dtype=np.int8)
    y_te = np.zeros(64, dtype=np.int32)
    hits = 0
    for i in range(64):
        d = i % 10
        X_te[i] = make_image_2d(d, rng, noise_prob=0.04).astype(np.int8)
        y_te[i] = d
        pred, _ = hw_conv2d_maxpool_fc(X_te[i], k_i8, fc_i8, shift_bits=7)
        if pred == d:
            hits += 1

    out_dir = Path(__file__).resolve().parent
    (out_dir / "cnn_kernels.hex").write_text(
        "\n".join(f"{int(v) & 0xFF:02X}" for v in k_i8.reshape(-1)) + "\n", encoding="utf-8"
    )
    (out_dir / "cnn_fc.hex").write_text(
        "\n".join(f"{int(v) & 0xFF:02X}" for v in fc_i8.reshape(-1)) + "\n", encoding="utf-8"
    )
    (out_dir / "cnn_inputs64.hex").write_text(
        "\n".join(f"{int(v) & 0xFF:02X}" for v in X_te.reshape(-1)) + "\n", encoding="utf-8"
    )
    (out_dir / "cnn_labels64.hex").write_text(
        "\n".join(f"{int(v):02X}" for v in y_te) + "\n", encoding="utf-8"
    )

    print(f"2D CNN (Conv3x3x4 -> ReLU -> MaxPool2x2 -> FC 36->10) trained! Train acc: {tr_acc*100:.2f}%")
    print(f"Bit-accurate Hardware INT8 CNN (shift=7): {hits}/64 ({hits/64*100:.1f}%)")
    print("Exported cnn_kernels.hex (36B), cnn_fc.hex (360B), cnn_inputs64.hex (4096B), cnn_labels64.hex (64B)")


if __name__ == "__main__":
    main()

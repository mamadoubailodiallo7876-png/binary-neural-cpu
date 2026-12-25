"""Train a real PyTorch 8x8 pixel digit classifier (0-9) and export quantized INT16 weights
+ noisy unseen test digits to .hex files for direct execution on our Verilog AI SoC!"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

# Clean 8x8 pixel templates for digits 0..9
DIGITS_8X8 = {
    0: [
        "  ####  ",
        " ##  ## ",
        "##    ##",
        "##    ##",
        "##    ##",
        "##    ##",
        " ##  ## ",
        "  ####  ",
    ],
    1: [
        "   ##   ",
        "  ###   ",
        " ####   ",
        "   ##   ",
        "   ##   ",
        "   ##   ",
        "   ##   ",
        " ###### ",
    ],
    2: [
        "  ####  ",
        " ##  ## ",
        "     ## ",
        "    ##  ",
        "   ##   ",
        "  ##    ",
        " ##     ",
        " ###### ",
    ],
    3: [
        "  ####  ",
        " ##  ## ",
        "     ## ",
        "   ###  ",
        "     ## ",
        "     ## ",
        " ##  ## ",
        "  ####  ",
    ],
    4: [
        "    ##  ",
        "   ###  ",
        "  ####  ",
        " ## ##  ",
        "####### ",
        "    ##  ",
        "    ##  ",
        "    ##  ",
    ],
    5: [
        " ###### ",
        " ##     ",
        " #####  ",
        "     ## ",
        "     ## ",
        "     ## ",
        " ##  ## ",
        "  ####  ",
    ],
    6: [
        "  ####  ",
        " ##     ",
        " ##     ",
        " #####  ",
        " ##  ## ",
        " ##  ## ",
        " ##  ## ",
        "  ####  ",
    ],
    7: [
        " ###### ",
        "     ## ",
        "    ##  ",
        "   ##   ",
        "   ##   ",
        "  ##    ",
        "  ##    ",
        "  ##    ",
    ],
    8: [
        "  ####  ",
        " ##  ## ",
        " ##  ## ",
        "  ####  ",
        " ##  ## ",
        " ##  ## ",
        " ##  ## ",
        "  ####  ",
    ],
    9: [
        "  ####  ",
        " ##  ## ",
        " ##  ## ",
        "  ##### ",
        "     ## ",
        "     ## ",
        " ##  ## ",
        "  ####  ",
    ],
}


def template_to_vec(d: int) -> np.ndarray:
    rows = DIGITS_8X8[d]
    return np.array([1.0 if ch == "#" else 0.0 for r in rows for ch in r], dtype=np.float32)


def sample_noisy_dataset(n_per_digit: int, flip_prob: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for d in range(10):
        base = template_to_vec(d)
        for _ in range(n_per_digit):
            noise = rng.random(64) < flip_prob
            x = np.where(noise, 1.0 - base, base).astype(np.float32)
            xs.append(x)
            ys.append(d)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def to_hex16(val: int) -> str:
    return f"{val & 0xFFFF:04X}"


def main() -> None:
    torch.manual_seed(42)
    out_dir = Path(__file__).resolve().parent

    X_tr, y_tr = sample_noisy_dataset(n_per_digit=300, flip_prob=0.10, seed=1)
    X_te, y_te = sample_noisy_dataset(n_per_digit=50, flip_prob=0.10, seed=2)

    # Single-layer linear classifier (64 -> 16) matching 1 pass of our 16x16 NPU (K=64, 16 output classes)
    model = nn.Linear(64, 16, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=1e-3)
    ce = nn.CrossEntropyLoss()

    Xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr)
    for _ in range(120):
        opt.zero_grad()
        loss = ce(model(Xt), yt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = model(torch.from_numpy(X_te)).argmax(dim=1).numpy()
        acc = (preds == y_te).mean()
    print(f"PyTorch 8x8 Digit Classifier trained -> Test accuracy (500 noisy digits) : {acc*100:.2f}%")

    # Quantize weights W [64 x 16] to signed INT16 (scale = 64)
    W_float = model.weight.detach().numpy().T  # (64, 16)
    W_int16 = np.clip(np.round(W_float * 64.0), -32000, 32000).astype(np.int32)
    # Suppress unused classes 10..15 with large negative weights so Argmax focuses on 0..9
    W_int16[:, 10:] = -200

    # Export soc_weights.hex (row-major 64*16 = 1024 signed 16-bit hex words)
    w_lines = [to_hex16(int(W_int16[k, c])) for k in range(64) for c in range(16)]
    (out_dir / "soc_weights.hex").write_text("\n".join(w_lines) + "\n", encoding="utf-8")

    # Generate 16 noisy test digits (digits 0..9 + 6 extra noisy digits) for a full 16-row NPU batch!
    rng = np.random.default_rng(2026)
    batch_labels = list(range(10)) + [3, 7, 0, 8, 5, 2]
    batch_imgs = []
    for d in batch_labels:
        base = template_to_vec(d)
        # Flip 4 random pixels (noisy!) in each 8x8 digit
        img = base.copy()
        flip_idx = rng.choice(64, size=4, replace=False)
        img[flip_idx] = 1.0 - img[flip_idx]
        batch_imgs.append(img.astype(np.int32))

    # Export soc_inputs.hex (16*64 = 1024 signed 16-bit hex words: 10 for pixel ON, 0 for OFF)
    a_lines = [to_hex16(int(batch_imgs[r][k] * 10)) for r in range(16) for k in range(64)]
    (out_dir / "soc_inputs.hex").write_text("\n".join(a_lines) + "\n", encoding="utf-8")

    # Export expected labels
    (out_dir / "soc_labels.hex").write_text("\n".join(f"{d:04X}" for d in batch_labels) + "\n", encoding="utf-8")
    print(f"Exported soc_weights.hex (1024 INT16), soc_inputs.hex (16 noisy 8x8 digits), soc_labels.hex")


if __name__ == "__main__":
    main()

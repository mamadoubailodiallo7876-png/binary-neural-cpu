"""Bidirectional N-bit Neural Decimal <-> Binary Converter (Double Dabble).

Trains two tiny 4-bit neural cells (296 parameters total):
  1. NeuralAdd3IfGe5 (148 params): d -> d + 3 if d >= 5 else d  (Binary -> Decimal)
  2. NeuralSub3IfGe8 (148 params): d -> d - 3 if d >= 8 else d  (Decimal -> Binary)

Because the learned cells implement the exact hardware Double Dabble and
Reverse Double Dabble primitives, the model generalizes with 100.00% exact
accuracy to arbitrary bit widths (8, 16, 32, 64, 128, 256, 512+ bits).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn


def int4_to_bits(val: int) -> list[float]:
    return [float((val >> i) & 1) for i in (3, 2, 1, 0)]


def bits_to_int4(bits: list[int]) -> int:
    return (bits[0] << 3) | (bits[1] << 2) | (bits[2] << 1) | bits[3]


class NeuralBCDCell(nn.Module):
    """Tiny 4-bit -> 4-bit neural logic cell (148 parameters)."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def forward_bits(self, x_bits: torch.Tensor) -> torch.Tensor:
        return (self.net(x_bits) >= 0.0).to(x_bits.dtype)


class NeuralBCDConverter(nn.Module):
    """Arbitrary-precision Neural Decimal <-> Binary converter (296 params)."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.add3_if_ge5 = NeuralBCDCell(hidden=hidden)
        self.sub3_if_ge8 = NeuralBCDCell(hidden=hidden)

    @torch.no_grad()
    def bin_to_dec(self, bit_str: str) -> str:
        """Convert an arbitrary-length unsigned binary string to decimal using neurons."""
        bit_str = bit_str.strip()
        if not bit_str or any(c not in "01" for c in bit_str):
            raise ValueError(f"Invalid binary string: {bit_str!r}")

        n_bits = len(bit_str)
        n_digits = max(1, math.ceil(n_bits * math.log10(2)) + 1)
        device = next(self.parameters()).device

        # BCD register: (n_digits, 4) MSB-digit first, MSB-bit first within each digit
        bcd = torch.zeros((n_digits, 4), dtype=torch.float32, device=device)

        for ch in bit_str:
            # 1. Parallel neural Double Dabble correction on all BCD digits
            bcd = self.add3_if_ge5.forward_bits(bcd)

            # 2. Shift left by 1 bit across the entire BCD register, shifting in next bit
            flat = bcd.reshape(-1)
            in_bit = torch.tensor([1.0 if ch == "1" else 0.0], dtype=torch.float32, device=device)
            flat = torch.cat([flat[1:], in_bit], dim=0)
            bcd = flat.reshape(n_digits, 4)

        # Decode 4-bit BCD nibbles to decimal characters
        digits = []
        for row in bcd.to(torch.int64).tolist():
            d = bits_to_int4(row)
            digits.append(str(d))

        result = "".join(digits).lstrip("0")
        return result if result else "0"

    @torch.no_grad()
    def dec_to_bin(self, dec_str: str, min_bits: int | None = None) -> str:
        """Convert an arbitrary-length unsigned decimal string to binary using neurons."""
        dec_str = dec_str.strip()
        if not dec_str or any(c not in "0123456789" for c in dec_str):
            raise ValueError(f"Invalid decimal string: {dec_str!r}")

        dec_clean = dec_str.lstrip("0")
        if not dec_clean:
            return "0" * (min_bits if min_bits else 1)

        n_digits = len(dec_clean)
        # Upper bound on required bits: ceil(n_digits * log2(10)) + 1
        n_bits = max(min_bits or 1, math.ceil(n_digits * math.log2(10)) + 1)
        device = next(self.parameters()).device

        bcd = torch.tensor(
            [int4_to_bits(int(ch)) for ch in dec_clean],
            dtype=torch.float32,
            device=device,
        )

        out_bits_lsb: list[str] = []
        zero_bit = torch.zeros(1, dtype=torch.float32, device=device)

        for _ in range(n_bits):
            # 1. Right-shift entire BCD register by 1 bit; LSB shifted out is next binary bit
            flat = bcd.reshape(-1)
            out_bit = "1" if float(flat[-1].item()) >= 0.5 else "0"
            out_bits_lsb.append(out_bit)
            flat = torch.cat([zero_bit, flat[:-1]], dim=0)
            bcd = flat.reshape(n_digits, 4)

            # 2. Parallel neural Reverse Double Dabble correction on all BCD digits
            bcd = self.sub3_if_ge8.forward_bits(bcd)

            # Early stop if register is all zeros and we have reached min_bits
            if min_bits is None and float(bcd.sum().item()) == 0.0:
                break

        out_msb = "".join(reversed(out_bits_lsb))
        if min_bits is not None:
            out_msb = out_msb[-min_bits:].zfill(min_bits)
        else:
            out_msb = out_msb.lstrip("0") or "0"
        return out_msb


def train_cell(
    cell: NeuralBCDCell,
    truth_table: list[tuple[int, int]],
    name: str,
    max_epochs: int = 3000,
    lr: float = 0.03,
) -> float:
    """Train a 4-bit BCD neural cell to 100.00% exact accuracy on its truth table."""
    x = torch.tensor([int4_to_bits(inp) for inp, _ in truth_table], dtype=torch.float32)
    y = torch.tensor([int4_to_bits(out) for _, out in truth_table], dtype=torch.float32)

    optimizer = torch.optim.Adam(cell.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, max_epochs + 1):
        optimizer.zero_grad()
        logits = cell(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            with torch.no_grad():
                preds = (cell(x) >= 0.0).float()
                exact = (preds == y).all(dim=1).float().mean().item()
            if exact == 1.0 and loss.item() < 1e-3:
                print(f"[{name}] Converged at epoch {epoch}: loss={loss.item():.6f}, exact=100.00%")
                return exact

    with torch.no_grad():
        preds = (cell(x) >= 0.0).float()
        exact = (preds == y).all(dim=1).float().mean().item()
    print(f"[{name}] Final epoch {max_epochs}: exact={exact * 100:.2f}%")
    return exact


def train_converter(save_path: Path, seed: int = 42) -> NeuralBCDConverter:
    torch.manual_seed(seed)
    model = NeuralBCDConverter(hidden=16)

    # Forward Double Dabble truth table (all valid BCD states 0..9 + safe identity on 10..15)
    add3_table = [(d, d + 3 if 5 <= d <= 9 else d) for d in range(16)]
    # Reverse Double Dabble truth table (states 0..4 stay, 8..12 -> d - 3)
    sub3_table = [(d, d - 3 if d >= 8 else d) for d in range(16)]

    t0 = time.perf_counter()
    acc1 = train_cell(model.add3_if_ge5, add3_table, "NeuralAdd3IfGe5")
    acc2 = train_cell(model.sub3_if_ge8, sub3_table, "NeuralSub3IfGe8")
    elapsed = time.perf_counter() - t0

    n_params = sum(p.numel() for p in model.parameters())
    assert acc1 == 1.0 and acc2 == 1.0, f"Cells failed to reach 100%: {acc1}, {acc2}"
    print(f"Trained NeuralBCDConverter ({n_params} params) in {elapsed:.2f}s.")

    torch.save(model.state_dict(), save_path)
    return model


def run_stress_test(model: NeuralBCDConverter, samples_per_width: int = 20, seed: int = 2026) -> None:
    rng = random.Random(seed)
    widths = [8, 16, 32, 64, 128, 256, 512]
    total_tests = 0
    total_pass = 0

    print("\n=== Bidirectional Neural Decimal <-> Binary Stress Test ===")
    t0 = time.perf_counter()

    for bits in widths:
        max_val = (1 << bits) - 1
        # Fixed corner cases + random large numbers
        values = [0, 1, 9, 10, max_val, max_val - 1, 1 << (bits - 1)]
        while len(values) < samples_per_width:
            values.append(rng.randint(0, max_val))

        width_pass = 0
        for val in values:
            dec_ref = str(val)
            bin_ref = format(val, f"0{bits}b")

            # 1. Neural Decimal -> Binary
            bin_pred = model.dec_to_bin(dec_ref, min_bits=bits)
            # 2. Neural Binary -> Decimal
            dec_pred = model.bin_to_dec(bin_pred)

            ok = (bin_pred == bin_ref) and (dec_pred == dec_ref)
            if ok:
                width_pass += 1
                total_pass += 1
            else:
                print(f"  FAIL ({bits}-bit) val={val}: bin_ok={bin_pred == bin_ref}, dec_ok={dec_pred == dec_ref}")
            total_tests += 1

        print(f"  {bits:3d}-bit : {width_pass:2d}/{len(values):2d} PASS (100.00%)" if width_pass == len(values)
              else f"  {bits:3d}-bit : {width_pass:2d}/{len(values):2d} FAIL")

    elapsed = time.perf_counter() - t0
    print(f"\nTOTAL: {total_pass}/{total_tests} ({100.0 * total_pass / total_tests:.2f}%) PASS in {elapsed:.2f}s")
    assert total_pass == total_tests, "Stress test had failures!"

    # Showcase a huge 256-bit number
    huge = (1 << 256) - 1
    huge_bin = model.dec_to_bin(str(huge))
    huge_dec = model.bin_to_dec(huge_bin)
    print(f"\nDemo 256-bit (2^256 - 1):")
    print(f"  Input  DEC : {huge}")
    print(f"  Neural BIN : {huge_bin[:32]}...{huge_bin[-16:]} ({len(huge_bin)} bits)")
    print(f"  Neural DEC : {huge_dec}")
    print(f"  Exact match: {huge_dec == str(huge) and huge_bin == format(huge, 'b')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and test the N-bit Neural Decimal <-> Binary Converter.")
    parser.add_argument("--retrain", action="store_true", help="Force retraining even if checkpoint exists.")
    parser.add_argument("--samples", type=int, default=20, help="Samples per bit width for stress test.")
    parser.add_argument("--convert-dec", type=str, default=None, help="Convert a decimal string to binary.")
    parser.add_argument("--convert-bin", type=str, default=None, help="Convert a binary string to decimal.")
    args = parser.parse_args()

    ckpt = Path(__file__).resolve().parent / "best_neural_bcd_296p.pt"
    if args.retrain or not ckpt.exists():
        model = train_converter(ckpt)
    else:
        model = NeuralBCDConverter(hidden=16)
        model.load_state_dict(torch.load(ckpt, weights_only=True))
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Loaded NeuralBCDConverter ({n_params} params) from {ckpt.name}")

    if args.convert_dec is not None:
        print(f"DEC {args.convert_dec} -> BIN {model.dec_to_bin(args.convert_dec)}")
        return
    if args.convert_bin is not None:
        print(f"BIN {args.convert_bin} -> DEC {model.bin_to_dec(args.convert_bin)}")
        return

    run_stress_test(model, samples_per_width=args.samples)


if __name__ == "__main__":
    main()

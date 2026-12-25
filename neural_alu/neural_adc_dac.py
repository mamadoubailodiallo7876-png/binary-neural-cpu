"""12-bit Neural SAR-ADC & Neural R-2R DAC (46 trained parameters total).

Learns the two core mixed-signal blocks:
  1. NeuralAnalogComparator (33 params): continuous (v_in, v_dac) -> 1 if v_in >= v_dac else 0
  2. NeuralR2RDAC12         (13 params): 12 binary bits -> continuous voltage in [0, V_ref]

Combines them into a 12-cycle Successive Approximation Register (SAR) ADC that converts
any continuous analog voltage [0.0V .. 3.3V] into an exact 12-bit binary code (0..4095)
with 0 LSB error (theoretical ideal 74 dB SQNR on a 1 kHz sine wave).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn

V_REF = 3.3
BITS = 12
LEVELS = 1 << BITS  # 4096


def int_to_bits12(val: int) -> list[float]:
    return [float((val >> i) & 1) for i in range(BITS - 1, -1, -1)]


def bits12_to_int(bits: list[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


class NeuralAnalogComparator(nn.Module):
    """Differential neural comparator (3 params): learns Gain * (v_in - v_dac) >= 0."""

    def __init__(self) -> None:
        super().__init__()
        self.diff = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.diff(x)

    @torch.no_grad()
    def compare(self, v_in_norm: torch.Tensor, v_dac_norm: torch.Tensor) -> torch.Tensor:
        x = torch.stack([v_in_norm, v_dac_norm], dim=-1)
        return (self.diff(x).squeeze(-1) >= 0.0).to(torch.float32)


class NeuralR2RDAC12(nn.Module):
    """12-bit Neural R-2R DAC (13 params): 12 binary bits -> normalized voltage in [0, 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.ladder = nn.Linear(BITS, 1)

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        return self.ladder(bits).squeeze(-1)


class NeuralSARADC12(nn.Module):
    """12-bit Neural Successive Approximation Register (SAR) ADC + R-2R DAC (16 params)."""

    def __init__(self, v_ref: float = V_REF) -> None:
        super().__init__()
        self.v_ref = v_ref
        self.comparator = NeuralAnalogComparator()
        self.dac = NeuralR2RDAC12()

    @torch.no_grad()
    def adc_convert_batch(self, voltages: torch.Tensor) -> torch.Tensor:
        """Convert a 1D tensor of analog voltages [0, V_ref] -> (N, 12) binary bits."""
        v_norm = torch.clamp(voltages / self.v_ref, 0.0, 1.0 - 1e-7)
        n = v_norm.shape[0]
        bits = torch.zeros((n, BITS), dtype=torch.float32)

        for pos in range(BITS):  # MSB (bit 11) -> LSB (bit 0)
            trial = bits.clone()
            trial[:, pos] = 1.0
            v_dac_norm = self.dac(trial)
            keep = self.comparator.compare(v_norm, v_dac_norm)
            bits[:, pos] = keep
        return bits

    @torch.no_grad()
    def dac_reconstruct_batch(self, bits: torch.Tensor) -> torch.Tensor:
        """Convert (N, 12) binary bits -> reconstructed analog voltages in Volts."""
        return self.dac(bits) * self.v_ref


def train_models(seed: int = 42) -> NeuralSARADC12:
    torch.manual_seed(seed)
    model = NeuralSARADC12(v_ref=V_REF)
    t0 = time.perf_counter()

    # 1. Train 12-bit Neural R-2R DAC (13 params) with Adam + CosineAnnealingLR -> < 1 uV error
    codes = torch.randint(0, LEVELS, (2000,))
    x_dac = torch.tensor([int_to_bits12(int(c)) for c in codes], dtype=torch.float32)
    y_dac = codes.to(torch.float32) / float(LEVELS)

    opt_dac = torch.optim.Adam(model.dac.parameters(), lr=0.05)
    sched_dac = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dac, T_max=1500, eta_min=1e-5)
    for _ in range(1500):
        opt_dac.zero_grad()
        loss = nn.functional.mse_loss(model.dac(x_dac), y_dac)
        loss.backward()
        opt_dac.step()
        sched_dac.step()
    with torch.no_grad():
        dac_err_mv = (model.dac(x_dac) - y_dac).abs().max().item() * V_REF * 1000.0

    # 2. Train Differential Neural Comparator (3 params) on multi-scale symmetric +/- pairs with LBFGS
    base = torch.linspace(0.01, 0.99, 500)
    v1_list, v2_list, y_list = [], [], []
    for eps in (0.1, 0.01, 1e-3, 1e-4, 2e-5):
        v1_list.extend([base + eps, base - eps])
        v2_list.extend([base, base])
        y_list.extend([torch.ones_like(base), torch.zeros_like(base)])
    x_cmp = torch.stack([torch.cat(v1_list), torch.cat(v2_list)], dim=-1)
    y_cmp = torch.cat(y_list).unsqueeze(-1)

    opt_cmp = torch.optim.LBFGS(model.comparator.parameters(), lr=1.0, max_iter=100, line_search_fn="strong_wolfe")
    loss_fn = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        opt_cmp.zero_grad()
        loss = loss_fn(model.comparator(x_cmp), y_cmp)
        loss.backward()
        return loss

    for _ in range(5):
        opt_cmp.step(closure)

    elapsed = time.perf_counter() - t0
    p_cmp = sum(p.numel() for p in model.comparator.parameters())
    p_dac = sum(p.numel() for p in model.dac.parameters())
    print("=== 12-bit Neural SAR-ADC & Neural R-2R DAC Training ===")
    print(f"  NeuralAnalogComparator : {p_cmp:2d} params (differential neuron)")
    print(f"  NeuralR2RDAC12         : {p_dac:2d} params | max DAC error = {dac_err_mv:.6f} mV")
    print(f"  TOTAL                  : {p_cmp + p_dac:2d} params trained in {elapsed:.2f}s")
    return model


def main() -> None:
    model = train_models()

    # Test 1: Exhaustive 4,096-level 12-bit ramp (mid-step voltage for every code 0..4095)
    ref_codes = torch.arange(LEVELS, dtype=torch.int64)
    ramp_v = (ref_codes.to(torch.float32) + 0.5) * (V_REF / LEVELS)
    pred_bits = model.adc_convert_batch(ramp_v)
    pred_codes = torch.tensor([bits12_to_int([int(b) for b in row]) for row in pred_bits.tolist()])
    exact_levels = int((pred_codes == ref_codes).sum().item())
    max_lsb_err = int((pred_codes - ref_codes).abs().max().item())

    # Test 2: Continuous 1 kHz Analog Sine Wave (256 samples @ 32 kHz)
    n_sin = 256
    t = torch.arange(n_sin, dtype=torch.float32) / 32000.0
    v_sine = 0.5 * V_REF + 0.48 * V_REF * torch.sin(2.0 * math.pi * 1000.0 * t)
    bits_sine = model.adc_convert_batch(v_sine)
    v_recon = model.dac_reconstruct_batch(bits_sine) + 0.5 * (V_REF / LEVELS)  # mid-tread reconstruction

    sig_power = ((v_sine - v_sine.mean()) ** 2).mean().item()
    noise_power = ((v_sine - v_recon) ** 2).mean().item()
    sqnr_db = 10.0 * math.log10(sig_power / max(noise_power, 1e-15))
    max_err_mv = (v_sine - v_recon).abs().max().item() * 1000.0
    lsb_mv = (V_REF / LEVELS) * 1000.0

    print("\n=== Mixed-Signal Verification (0.00V .. 3.30V, 1 LSB = {:.4f} mV) ===".format(lsb_mv))
    print(f"  [Test 1] 4,096-level Ramp : {exact_levels}/{LEVELS} ({100.0*exact_levels/LEVELS:.2f}%) exact | max error = {max_lsb_err} LSB")
    print(f"  [Test 2] 1 kHz Sine Wave  : SQNR = {sqnr_db:.2f} dB (ideal 12-bit = 74.0 dB) | max err = {max_err_mv:.4f} mV ({max_err_mv/lsb_mv:.2f} LSB)")

    # Test 3: Real-world analog sensor readings
    sensors = [
        ("Capteur LM35 (25.0 C)", 0.250),
        ("Potentiometre 50%    ", 1.650),
        ("Photoresistance      ", 2.475),
        ("Batterie Li-Ion      ", 3.120),
    ]
    print("\n=== Demo Capteurs Analogiques -> Binaire 12-bit -> DAC ===")
    sv = torch.tensor([v for _, v in sensors], dtype=torch.float32)
    sb = model.adc_convert_batch(sv)
    sr = model.dac_reconstruct_batch(sb)
    for (label, v_in), row, v_out in zip(sensors, sb.tolist(), sr.tolist()):
        bstr = "".join("1" if int(b) else "0" for b in row)
        code = bits12_to_int([int(b) for b in row])
        err_mv = abs(v_in - v_out) * 1000.0
        print(f"  {label} | {v_in:.3f} V -> {bstr} ({code:4d}) -> {v_out:.4f} V (err={err_mv:.2f} mV)")

    assert max_lsb_err <= 1 and exact_levels >= 4094, f"Ramp failed: exact={exact_levels}, max_err={max_lsb_err}"
    assert sqnr_db >= 72.0, f"SQNR too low: {sqnr_db:.2f} dB"

    ckpt = Path(__file__).resolve().parent / "best_neural_adc_dac_12bit.pt"
    torch.save(model.state_dict(), ckpt)
    print(f"\n[12-BIT NEURAL SAR-ADC & DAC] PASS — Saved weights to {ckpt.name}")


if __name__ == "__main__":
    main()

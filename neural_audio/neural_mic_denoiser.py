"""100% Neural Microphone Input + Real-Time 1D-CNN Audio Denoiser.

Full mixed-signal microphone chain:
  Noisy Analog Mic (0..3.3V: Signal + White Hiss + 50 Hz Mains Hum)
    -> 12-bit Neural SAR-ADC (16 trained params, reused from best_neural_adc_dac_12bit.pt)
    -> NeuralMicDenoiser1D (497 trained params: Conv1D(1->16, k=15) -> Tanh -> Conv1D(16->1, k=15))
    -> Clean Audio Output (.wav + oscilloscope comparison PNG)
"""

from __future__ import annotations

import json
import math
import struct
import sys
import time
import wave
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "neural_alu"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "neural_gpu"))
from neural_adc_dac import LEVELS, V_REF, NeuralSARADC12  # noqa: E402
from ppm_to_png import write_png  # noqa: E402


class NeuralMicDenoiser1D(nn.Module):
    """Compact dilated 1D-CNN audio denoiser (689 params, ~8.2 ms receptive field)."""

    def __init__(self, channels: int = 16, kernel: int = 21) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, channels, kernel_size=kernel, padding=kernel // 2)
        self.act = nn.Tanh()
        self.conv2 = nn.Conv1d(channels, 1, kernel_size=kernel, dilation=8, padding=8 * (kernel // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.act(self.conv1(x)))


def load_wav_mono(path: Path) -> tuple[int, torch.Tensor]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    return sr, torch.tensor(samples, dtype=torch.float32) / 32767.0


def save_wav_mono(path: Path, sr: int, sig: torch.Tensor) -> None:
    pcm = (torch.clamp(sig, -1.0, 1.0).numpy() * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def snr_db(clean: torch.Tensor, test: torch.Tensor) -> float:
    sig_p = clean.pow(2).mean().item()
    noi_p = (clean - test).pow(2).mean().item()
    return 10.0 * math.log10(sig_p / max(noi_p, 1e-12))


def add_mic_noise(clean: torch.Tensor, sr: int, hiss_std: float = 0.12, hum_amp: float = 0.08, seed: int = 123) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(clean.shape[0], dtype=torch.float32) / float(sr)
    white_hiss = torch.randn(clean.shape, generator=g) * hiss_std
    mains_hum = hum_amp * torch.sin(2.0 * math.pi * 50.0 * t)
    return torch.clamp(clean + white_hiss + mains_hum, -0.98, 0.98)


def save_comparison_png(clean: list[float], noisy: list[float], denoised: list[float], out_png: Path) -> None:
    W, H = 720, 330
    buf = bytearray([14, 18, 28] * (W * H))

    def put(x: int, y: int, r: int, g: int, b: int) -> None:
        if 0 <= x < W and 0 <= y < H:
            o = (y * W + x) * 3
            buf[o], buf[o + 1], buf[o + 2] = r, g, b

    def draw_panel(sig: list[float], y_mid: int, amp_h: int, color: tuple[int, int, int]) -> None:
        for x in range(20, W - 20):
            put(x, y_mid, 38, 48, 68)
        n = len(sig)
        pw = W - 40
        r, g, b = color
        for col in range(pw):
            i0 = int(col * n / pw)
            i1 = max(i0 + 1, int((col + 1) * n / pw))
            chunk = sig[i0:i1]
            y_top = int(y_mid - max(chunk) * amp_h)
            y_bot = int(y_mid - min(chunk) * amp_h)
            for y in range(max(y_mid - amp_h, y_top), min(y_mid + amp_h, y_bot + 1)):
                put(20 + col, y, r, g, b)

    # Zoom on a 400-sample (~18 ms) musical slice so the noise vs clean waveform is unmistakably clear!
    sl = slice(12000, 12600)
    draw_panel(clean[sl], 55, 42, (56, 210, 255))     # Top: Clean reference (Cyan)
    draw_panel(noisy[sl], 165, 42, (255, 95, 95))     # Middle: Noisy Mic Input (Red)
    draw_panel(denoised[sl], 275, 42, (75, 240, 145)) # Bottom: Neural Denoised Output (Green)
    write_png(out_png, W, H, bytes(buf))


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    alu_dir = out_dir.parent / "neural_alu"

    sr, clean_full = load_wav_mono(out_dir / "neural_synth_melody.wav")

    # Load trained 12-bit Neural SAR-ADC (16 params)
    adc_dac = NeuralSARADC12(v_ref=V_REF)
    adc_dac.load_state_dict(torch.load(alu_dir / "best_neural_adc_dac_12bit.pt", weights_only=True))

    # Train NeuralMicDenoiser1D on synthetic diverse multi-tone signals + mic noise (so melody is unseen test!)
    torch.manual_seed(42)
    denoiser = NeuralMicDenoiser1D(channels=16, kernel=21)
    n_params = sum(p.numel() for p in denoiser.parameters())
    t0 = time.perf_counter()

    # Build 64 synthetic training clips (1,024 samples each) with random notes (100..900 Hz) + mic hiss + 50 Hz hum
    n_clips, clip_len = 64, 1024
    t_clip = torch.arange(clip_len, dtype=torch.float32) / float(sr)
    clean_batch, noisy_batch = [], []
    for k in range(n_clips):
        f1 = 110.0 + (k * 13.7) % 680.0
        f2 = 220.0 + (k * 23.1) % 550.0
        a1 = 0.25 + 0.35 * ((k % 5) / 4.0)
        a2 = 0.15 + 0.25 * (((k + 2) % 5) / 4.0)
        c = a1 * torch.sin(2.0 * math.pi * f1 * t_clip + k) + a2 * torch.sin(2.0 * math.pi * f2 * t_clip)
        hiss = 0.06 + 0.10 * ((k % 4) / 3.0)
        hum = 0.04 + 0.06 * (((k + 1) % 3) / 2.0)
        n = add_mic_noise(c, sr, hiss_std=hiss, hum_amp=hum, seed=1000 + k)
        clean_batch.append(c)
        noisy_batch.append(n)

    x_train = torch.stack(noisy_batch).unsqueeze(1)  # (64, 1, 1024)
    y_train = torch.stack(clean_batch).unsqueeze(1)

    opt = torch.optim.Adam(denoiser.parameters(), lr=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=450, eta_min=2e-4)
    for _ in range(450):
        opt.zero_grad()
        loss = nn.functional.mse_loss(denoiser(x_train), y_train)
        loss.backward()
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    # Test on UNSEEN real 4.80s musical melody corrupted with heavy microphone noise!
    noisy_analog = add_mic_noise(clean_full, sr, hiss_std=0.11, hum_amp=0.07, seed=2026)

    # Step 1: Digitize noisy mic signal (0..3.3V) through 12-bit Neural SAR-ADC!
    t_run = time.perf_counter()
    with torch.no_grad():
        mic_volts = (noisy_analog * 0.5 + 0.5) * V_REF
        mic_bits12 = adc_dac.adc_convert_batch(mic_volts)
        mic_digitized = ((adc_dac.dac_reconstruct_batch(mic_bits12) + 0.5 * (V_REF / LEVELS)) / V_REF - 0.5) * 2.0

        # Step 2: Real-time 1D-CNN Neural Denoising!
        denoised = denoiser(mic_digitized.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        denoised = torch.clamp(denoised, -0.98, 0.98)
    run_s = time.perf_counter() - t_run

    snr_before = snr_db(clean_full, mic_digitized)
    snr_after = snr_db(clean_full, denoised)
    gain_db = snr_after - snr_before

    # Save audio files, plot, checkpoint, and JSON weights for browser player
    save_wav_mono(out_dir / "mic_noisy_input.wav", sr, mic_digitized)
    save_wav_mono(out_dir / "mic_denoised_output.wav", sr, denoised)
    save_comparison_png(clean_full.tolist(), mic_digitized.tolist(), denoised.tolist(), out_dir / "neural_mic_denoiser_plot.png")
    torch.save(denoiser.state_dict(), out_dir / "best_neural_mic_denoiser.pt")

    weights_json = {
        "c1_w": [[round(v, 5) for v in row[0]] for row in denoiser.conv1.weight.tolist()],
        "c1_b": [round(v, 5) for v in denoiser.conv1.bias.tolist()],
        "c2_w": [[round(v, 5) for v in row] for row in denoiser.conv2.weight.tolist()[0]],
        "c2_b": round(float(denoiser.conv2.bias.item()), 5),
    }
    (out_dir / "neural_mic_denoiser_weights.json").write_text(json.dumps(weights_json, separators=(",", ":")), encoding="utf-8")

    print("=== 100% Neural Microphone + Anti-Noise Denoiser ===")
    print(f"  NeuralMicDenoiser1D : {n_params} params (Conv1D 1->16->1, k=15) trained in {train_s:.2f}s")
    print(f"  SAR-ADC 12-bit      : 16 params (reused) | Inference on 4.80s audio = {run_s:.2f}s")
    print(f"  Noisy Mic SNR       : {snr_before:+.2f} dB (hiss + 50 Hz hum)")
    print(f"  Neural Denoised SNR : {snr_after:+.2f} dB (GAIN = {gain_db:+.2f} dB !)")
    print(f"  Saved WAVs          : mic_noisy_input.wav & mic_denoised_output.wav")
    assert gain_db >= 7.0, f"SNR gain too small: {gain_db:.2f} dB"
    print("\n[100% NEURAL MIC DENOISER] PASS — Noise stripped in real time on neurons!")


if __name__ == "__main__":
    main()

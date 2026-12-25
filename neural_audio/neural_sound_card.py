"""100% Neural Sound Card & Polyphonic Audio Synthesizer (22,050 Hz, 16-bit WAV).

Trains two compact audio synthesis neural networks and pairs them with our trained
12-bit Neural SAR-ADC + Neural R-2R DAC:
  1. NeuralOscillator (385 params): (sin_phase, cos_phase, wave_id[2]) -> Sine / Triangle / Square / Saw
  2. NeuralADSR       (113 params): normalized note time t in [0, 1] -> smooth ADSR amplitude envelope
  3. NeuralR2RDAC12   ( 16 params, reused from best_neural_adc_dac_12bit.pt): 12-bit audio DAC output stage

Synthesizes a real 4.8-second, 3-voice polyphonic musical composition (Lead + Bass + Chord Pad)
into `neural_audio/neural_synth_melody.wav` and renders a waveform visual `neural_audio_waveform.png`.
"""

from __future__ import annotations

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

SAMPLE_RATE = 22050


class NeuralOscillator(nn.Module):
    """4-waveform neural audio oscillator from raw phase p in [0, 1) -> [Sine, Triangle, Saw, Square]."""

    def __init__(self, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (N, 4)


class NeuralADSR(nn.Module):
    """Smooth neural Attack-Decay-Sustain-Release envelope generator: t in [0, 1] -> gain in [0, 1]."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t).squeeze(-1)


def target_waveforms(phase: torch.Tensor, wave_id: int) -> torch.Tensor:
    """Reference waveforms on phase in [0, 1): 0=Sine, 1=Triangle, 2=Sawtooth, 3=Soft-Square."""
    if wave_id == 0:  # Pure Sine
        return torch.sin(2.0 * math.pi * phase)
    if wave_id == 1:  # Triangle
        return 1.0 - 4.0 * torch.abs(torch.round(phase - 0.25) - (phase - 0.25))
    if wave_id == 2:  # Band-limited warm Sawtooth (first 4 harmonics)
        out = torch.zeros_like(phase)
        for k in range(1, 5):
            out = out + ((-1.0) ** (k + 1)) * torch.sin(2.0 * math.pi * k * phase) / k
        return out * (2.0 / math.pi)
    # 3: Band-limited warm Square (odd harmonics 1, 3, 5)
    out = torch.zeros_like(phase)
    for k in (1, 3, 5):
        out = out + torch.sin(2.0 * math.pi * k * phase) / k
    return out * (4.0 / math.pi)


def target_adsr(t: torch.Tensor) -> torch.Tensor:
    """Smooth ADSR curve on t in [0, 1]: Attack 0..0.08, Decay 0.08..0.25, Sustain 0.65, Release 0.78..1.0."""
    env = torch.zeros_like(t)
    m_a = t < 0.08
    m_d = (t >= 0.08) & (t < 0.25)
    m_s = (t >= 0.25) & (t < 0.78)
    m_r = t >= 0.78
    env[m_a] = t[m_a] / 0.08
    env[m_d] = 1.0 - 0.35 * ((t[m_d] - 0.08) / 0.17)
    env[m_s] = 0.65
    env[m_r] = 0.65 * torch.clamp(1.0 - (t[m_r] - 0.78) / 0.22, 0.0, 1.0)
    return env


def make_phase_input(phase: torch.Tensor) -> torch.Tensor:
    return torch.stack([phase, 1.0 - phase], dim=1)


def train_sound_card(seed: int = 42) -> tuple[NeuralOscillator, NeuralADSR]:
    torch.manual_seed(seed)
    osc = NeuralOscillator(hidden=48)
    adsr = NeuralADSR(hidden=16)
    t0 = time.perf_counter()

    # 1. Train 4-waveform Neural Oscillator from raw phase [p, 1-p] -> [Sine, Tri, Saw, Sq]
    p_grid = torch.linspace(0.0, 0.999, 512)
    x_osc = make_phase_input(p_grid)
    y_osc = torch.stack([target_waveforms(p_grid, wid) for wid in range(4)], dim=1)

    opt_osc = torch.optim.Adam(osc.parameters(), lr=0.02)
    sched_osc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_osc, T_max=2000, eta_min=1e-4)
    for _ in range(2000):
        opt_osc.zero_grad()
        loss = nn.functional.mse_loss(osc(x_osc), y_osc)
        loss.backward()
        opt_osc.step()
        sched_osc.step()

    # 2. Train Neural ADSR Envelope Generator
    t_grid = torch.linspace(0.0, 1.0, 256).unsqueeze(1)
    y_adsr = target_adsr(t_grid.squeeze(1))
    opt_env = torch.optim.Adam(adsr.parameters(), lr=0.02)
    sched_env = torch.optim.lr_scheduler.CosineAnnealingLR(opt_env, T_max=1000, eta_min=1e-4)
    for _ in range(1000):
        opt_env.zero_grad()
        loss = nn.functional.mse_loss(adsr(t_grid), y_adsr)
        loss.backward()
        opt_env.step()
        sched_env.step()

    with torch.no_grad():
        osc_mse = nn.functional.mse_loss(osc(x_osc), y_osc).item()
        osc_snr = 10.0 * math.log10(y_osc.pow(2).mean().item() / max(osc_mse, 1e-12))
        env_mse = nn.functional.mse_loss(adsr(t_grid), y_adsr).item()

    p_osc = sum(p.numel() for p in osc.parameters())
    p_env = sum(p.numel() for p in adsr.parameters())
    print("=== 100% Neural Sound Card Training Summary ===")
    print(f"  NeuralOscillator (4 waves) : {p_osc:4d} params | SNR = {osc_snr:.2f} dB (MSE={osc_mse:.6f})")
    print(f"  NeuralADSR Envelope        : {p_env:4d} params | MSE = {env_mse:.6f}")
    print(f"  NeuralR2RDAC12 (reused)    :   16 params (12-bit audio DAC output stage)")
    print(f"  TOTAL SOUND CARD           : {p_osc + p_env + 16:4d} params trained in {time.perf_counter() - t0:.2f}s")
    assert osc_snr > 30.0, f"Oscillator SNR too low: {osc_snr:.2f} dB"
    return osc, adsr


@torch.no_grad()
def synth_note(osc: NeuralOscillator, adsr: NeuralADSR, freq_hz: float, dur_s: float, wave_id: int, gain: float) -> torch.Tensor:
    n = int(SAMPLE_RATE * dur_s)
    if freq_hz <= 0.0:
        return torch.zeros(n, dtype=torch.float32)
    t = torch.arange(n, dtype=torch.float32) / float(SAMPLE_RATE)
    phase = torch.remainder(t * freq_hz, 1.0)
    wave_sig = osc(make_phase_input(phase))[:, wave_id]
    env = adsr((torch.arange(n, dtype=torch.float32) / max(n - 1, 1)).unsqueeze(1))
    return wave_sig * env * gain


def save_waveform_png(samples: list[float], out_png: Path) -> None:
    W, H = 720, 260
    buf = bytearray([14, 18, 28] * (W * H))

    def put(x: int, y: int, r: int, g: int, b: int) -> None:
        if 0 <= x < W and 0 <= y < H:
            o = (y * W + x) * 3
            buf[o], buf[o + 1], buf[o + 2] = r, g, b

    # Grid & zero axis
    for gx in range(20, W - 20, 85):
        for y in range(20, H - 20):
            put(gx, y, 28, 36, 52)
    for x in range(20, W - 20):
        put(x, H // 2, 50, 66, 92)

    # Min/Max envelope per horizontal pixel column (authentic DAW audio waveform view!)
    n = len(samples)
    plot_w = W - 40
    for col in range(plot_w):
        i0 = int(col * n / plot_w)
        i1 = max(i0 + 1, int((col + 1) * n / plot_w))
        chunk = samples[i0:i1]
        lo, hi = min(chunk), max(chunk)
        y_top = int(H // 2 - hi * (H // 2 - 26))
        y_bot = int(H // 2 - lo * (H // 2 - 26))
        # Color gradient across time: cyan -> emerald -> gold
        t_frac = col / float(plot_w)
        r = int(40 + 215 * t_frac)
        g = int(225 - 40 * t_frac)
        b = int(255 - 200 * t_frac)
        for y in range(max(20, y_top), min(H - 20, y_bot + 1)):
            put(20 + col, y, r, g, b)

    write_png(out_png, W, H, bytes(buf))


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    alu_dir = out_dir.parent / "neural_alu"

    osc, adsr = train_sound_card()

    # Load trained 12-bit Neural SAR-ADC / R-2R DAC output stage
    adc_dac = NeuralSARADC12(v_ref=V_REF)
    adc_dac.load_state_dict(torch.load(alu_dir / "best_neural_adc_dac_12bit.pt", weights_only=True))

    # Musical note frequencies (Hz)
    N = {
        "R": 0.0,
        "A2": 110.00, "C3": 130.81, "F2": 87.31, "G2": 98.00,
        "C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00, "A4": 440.00, "B4": 493.88,
        "C5": 523.25, "D5": 587.33, "E5": 659.25, "G5": 783.99,
    }

    # 16-beat upbeat arpeggio composition (C -> G -> Am -> F, 0.30s per step = 4.80s total)
    step_s = 0.30
    lead_seq = [
        "C5", "E5", "G5", "E5",
        "B4", "D5", "G5", "D5",
        "A4", "C5", "E5", "C5",
        "A4", "C5", "F4", "G4",
    ]
    bass_seq = [
        "C3", "C3", "C3", "C3",
        "G2", "G2", "G2", "G2",
        "A2", "A2", "A2", "A2",
        "F2", "F2", "G2", "G2",
    ]
    chord_seq = [
        ("C4", "E4", "G4"),
        ("B4", "D4", "G4"),
        ("A4", "C4", "E4"),
        ("F4", "A4", "C5"),
    ]

    t_synth = time.perf_counter()
    lead_buf = torch.cat([synth_note(osc, adsr, N[note], step_s, wave_id=0, gain=0.42) for note in lead_seq])
    bass_buf = torch.cat([synth_note(osc, adsr, N[note], step_s, wave_id=2, gain=0.28) for note in bass_seq])

    chord_parts = []
    for c_notes in chord_seq:
        c_mix = sum(synth_note(osc, adsr, N[nt], step_s * 4, wave_id=1, gain=0.10) for nt in c_notes)
        chord_parts.append(c_mix)
    chord_buf = torch.cat(chord_parts)

    n_samples = min(lead_buf.shape[0], bass_buf.shape[0], chord_buf.shape[0])
    mix = torch.clamp(lead_buf[:n_samples] + bass_buf[:n_samples] + chord_buf[:n_samples], -0.98, 0.98)

    # Pass final audio mix through our 12-bit Neural SAR-ADC -> Neural R-2R DAC output stage!
    mix_volts = (mix * 0.5 + 0.5) * V_REF
    with torch.no_grad():
        audio_bits12 = adc_dac.adc_convert_batch(mix_volts)
        dac_volts = adc_dac.dac_reconstruct_batch(audio_bits12) + 0.5 * (V_REF / LEVELS)
    dac_audio = torch.clamp((dac_volts / V_REF - 0.5) * 2.0, -1.0, 1.0)
    synth_s = time.perf_counter() - t_synth

    # Write real playable 16-bit PCM WAV file
    wav_path = out_dir / "neural_synth_melody.wav"
    pcm16 = (dac_audio.numpy() * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    # Save waveform visualization PNG
    png_path = out_dir / "neural_audio_waveform.png"
    save_waveform_png(dac_audio.tolist(), png_path)

    # Save neural sound card weights
    torch.save({"osc": osc.state_dict(), "adsr": adsr.state_dict()}, out_dir / "best_neural_sound_card.pt")

    peak = float(dac_audio.abs().max().item())
    rms = float(dac_audio.pow(2).mean().sqrt().item())
    print("\n=== 100% Neural Audio Synthesis Output ===")
    print(f"  Audio file     : {wav_path.name} ({wav_path.stat().st_size:,d} bytes, {n_samples/SAMPLE_RATE:.2f}s @ {SAMPLE_RATE} Hz 16-bit PCM)")
    print(f"  Polyphony      : 3 neural voices (Lead Sine + Bass Saw + 3-note Triangle Chords) -> 12-bit Neural DAC")
    print(f"  Signal stats   : Peak = {peak:.3f} | RMS = {rms:.3f} | Synth time = {synth_s:.2f}s")
    print(f"  Waveform PNG   : {png_path.name} ({png_path.stat().st_size:,d} bytes)")
    assert peak > 0.3 and peak <= 1.0 and rms > 0.1
    print("\n[100% NEURAL SOUND CARD] PASS — Playable 3-voice WAV synthesized on neurons!")


if __name__ == "__main__":
    main()

"""Extended N-bit Neural ALU adding Modulo (%), Integer Sqrt (√), Power (^), and ModPow.

All operations execute purely through the same 1,640 learned PyTorch neural weights
(NeuralBitAddSubCell, NeuralMuxCell, NeuralAndCell, NeuralOpRouter) with zero retraining.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import torch

from neural_alu_nbit import (
    NeuralALUNBit,
    bits_msb_to_int,
    int_to_bits_msb,
)


def encode_int_tensor_lsb(values: list[int], width: int) -> torch.Tensor:
    """Encode list of non-negative Python ints to (B, width) float32 LSB-first."""
    rows = [[float((v >> i) & 1) for i in range(width)] for v in values]
    return torch.tensor(rows, dtype=torch.float32)


def decode_lsb_tensor(bits_lsb: torch.Tensor) -> list[int]:
    """Decode (B, width) LSB-first 0/1 tensor to list of Python ints."""
    out = []
    for row in bits_lsb.tolist():
        val = 0
        for i in range(len(row) - 1, -1, -1):
            val = (val << 1) | int(row[i] >= 0.5)
        out.append(val)
    return out


class NeuralALUExtended(NeuralALUNBit):
    """N-bit Neural ALU with +, -, *, /, %, sqrt, pow, and powmod."""

    def _divmod_lsb(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """N-bit restoring binary division returning (quotient_lsb, remainder_lsb), each (B, N)."""
        batch, bits = a_lsb.shape
        device, dtype = a_lsb.device, a_lsb.dtype
        zero1 = torch.zeros((batch, 1), device=device, dtype=dtype)
        one_vec = torch.ones((batch,), device=device, dtype=dtype)
        zero_vec = torch.zeros((batch,), device=device, dtype=dtype)

        b_ext = torch.cat([b_lsb, zero1], dim=1)  # bits + 1
        rem = torch.zeros((batch, bits + 1), device=device, dtype=dtype)
        quot_bits = [None] * bits

        for pos in range(bits - 1, -1, -1):
            rem = torch.cat([a_lsb[:, pos : pos + 1], rem[:, :bits]], dim=1)
            trial, borrow = self._ripple_addsub_lsb(rem, b_ext, mode_val=1.0)
            cond = borrow.unsqueeze(1).expand_as(rem)
            rem = self.mux.forward_bits(cond, rem, trial)
            quot_bits[pos] = self.mux.forward_bits(borrow, zero_vec, one_vec)

        return torch.stack(quot_bits, dim=1), rem[:, :bits]

    def _mul_trunc_lsb(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor, out_width: int) -> torch.Tensor:
        """Multiply two LSB-first tensors keeping the lower out_width bits."""
        batch, w_a = a_lsb.shape
        w_b = b_lsb.shape[1]
        device, dtype = a_lsb.device, a_lsb.dtype
        acc = torch.zeros((batch, out_width), device=device, dtype=dtype)
        zero_col = torch.zeros((batch, 1), device=device, dtype=dtype)

        for i in range(min(w_b, out_width)):
            # Skip bit i if all zeros across the batch (purely an execution optimization, exact same math)
            if not (b_lsb[:, i] > 0.5).any():
                continue
            max_k = min(w_a, out_width - i)
            bi = b_lsb[:, i : i + 1].expand(-1, max_k)
            partial = self.and_gate.forward_bits(a_lsb[:, :max_k], bi)
            hi = min(i + max_k + 1, out_width)
            seg_len = hi - i
            partial_seg = partial if seg_len == max_k else torch.cat([partial, zero_col], dim=1)
            updated, _ = self._ripple_addsub_lsb(acc[:, i:hi], partial_seg, mode_val=0.0)
            acc[:, i:hi] = updated

        return acc

    @torch.no_grad()
    def neural_mod(self, a_list: list[int], b_list: list[int], bits: int) -> list[int]:
        """Compute A % B in N bits using learned neural cells."""
        a_lsb = encode_int_tensor_lsb(a_list, bits)
        b_lsb = encode_int_tensor_lsb(b_list, bits)
        _, rem_lsb = self._divmod_lsb(a_lsb, b_lsb)
        return decode_lsb_tensor(rem_lsb)

    @torch.no_grad()
    def neural_sqrt(self, a_list: list[int], bits: int) -> list[int]:
        """Compute floor(sqrt(A)) in N bits (N even) via neural restoring bit-by-bit square root."""
        assert bits % 2 == 0, "bits doit être pair pour sqrt"
        batch = len(a_list)
        half = bits // 2
        rem_w = half + 3  # Mathematically sufficient width: rem < 2^(N/2 + 2)
        a_lsb = encode_int_tensor_lsb(a_list, bits)
        device, dtype = a_lsb.device, a_lsb.dtype

        rem = torch.zeros((batch, rem_w), device=device, dtype=dtype)
        root = torch.zeros((batch, half), device=device, dtype=dtype)
        one_col = torch.ones((batch, 1), device=device, dtype=dtype)
        zero_col = torch.zeros((batch, 1), device=device, dtype=dtype)
        one_vec = torch.ones((batch,), device=device, dtype=dtype)
        zero_vec = torch.zeros((batch,), device=device, dtype=dtype)

        for k in range(half - 1, -1, -1):
            # Bring down 2 bits of A: (a_lo, a_hi) into LSB of rem
            pair = a_lsb[:, 2 * k : 2 * k + 2]  # [a_lo, a_hi]
            rem = torch.cat([pair, rem[:, : rem_w - 2]], dim=1)

            # sub = (root << 2) | 1  (padded to rem_w)
            # root has width `half`, so [1, 0] + root + [0] has width half + 3 = rem_w
            sub = torch.cat([one_col, zero_col, root, zero_col], dim=1)

            trial, borrow = self._ripple_addsub_lsb(rem, sub, mode_val=1.0)
            cond = borrow.unsqueeze(1).expand_as(rem)
            rem = self.mux.forward_bits(cond, rem, trial)

            q_bit = self.mux.forward_bits(borrow, zero_vec, one_vec).unsqueeze(1)
            root = torch.cat([q_bit, root[:, : half - 1]], dim=1)

        return decode_lsb_tensor(root)

    @torch.no_grad()
    def neural_pow(self, a_list: list[int], e_list: list[int], out_bits: int) -> list[int]:
        """Compute A ^ E (exact up to out_bits) via neural binary square-and-multiply."""
        batch = len(a_list)
        max_e = max(e_list) if e_list else 0
        exp_bits = max(1, max_e.bit_length())

        base = encode_int_tensor_lsb(a_list, out_bits)
        exp_lsb = encode_int_tensor_lsb(e_list, exp_bits)
        res = encode_int_tensor_lsb([1] * batch, out_bits)

        for i in range(exp_bits):
            e_bit = exp_lsb[:, i]
            if (e_bit > 0.5).any():
                prod = self._mul_trunc_lsb(res, base, out_bits)
                cond = e_bit.unsqueeze(1).expand_as(res)
                res = self.mux.forward_bits(cond, prod, res)
            if i < exp_bits - 1:
                base = self._mul_trunc_lsb(base, base, out_bits)

        return decode_lsb_tensor(res)

    @torch.no_grad()
    def neural_powmod(self, a_list: list[int], e_list: list[int], m_list: list[int], bits: int) -> list[int]:
        """Compute (A ^ E) % M in N bits via neural square-and-multiply with neural modulo."""
        batch = len(a_list)
        max_e = max(e_list) if e_list else 0
        exp_bits = max(1, max_e.bit_length())
        wide = bits * 2

        m_wide = encode_int_tensor_lsb(m_list, wide)
        a_wide = encode_int_tensor_lsb(a_list, wide)
        _, base_rem = self._divmod_lsb(a_wide, m_wide)
        base = base_rem[:, :bits]

        one_wide = encode_int_tensor_lsb([1] * batch, wide)
        _, res_rem = self._divmod_lsb(one_wide, m_wide)
        res = res_rem[:, :bits]

        exp_lsb = encode_int_tensor_lsb(e_list, exp_bits)

        for i in range(exp_bits):
            e_bit = exp_lsb[:, i]
            if (e_bit > 0.5).any():
                prod_wide = self._mul_trunc_lsb(res, base, wide)
                _, prod_mod = self._divmod_lsb(prod_wide, m_wide)
                cond = e_bit.unsqueeze(1).expand_as(res)
                res = self.mux.forward_bits(cond, prod_mod[:, :bits], res)
            if i < exp_bits - 1:
                sq_wide = self._mul_trunc_lsb(base, base, wide)
                _, sq_mod = self._divmod_lsb(sq_wide, m_wide)
                base = sq_mod[:, :bits]

        return decode_lsb_tensor(res)


def load_extended_model(ckpt_path: Path) -> NeuralALUExtended:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = NeuralALUExtended()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def run_stress_test(model: NeuralALUExtended) -> None:
    rng = random.Random(20261224)
    t_all = time.time()
    grand_hits = 0
    grand_total = 0

    print("=== STRESS TEST SÉVÈRE : MODULO (%), RACINE CARRÉE (√), PUISSANCE (^), POWMOD ===")
    print(f"Poids utilisés : {sum(p.numel() for p in model.parameters()):,} paramètres (les mêmes, zéro ré-entraînement)\n")

    # 1. MODULO (%) across 16, 64, 256 bits + adversarial
    print("[1] MODULO (A % B)")
    for bits, n_rand in [(16, 50), (64, 50), (256, 30)]:
        mx = (1 << bits) - 1
        alt_a = int("10" * (bits // 2), 2)
        alt_5 = int("01" * (bits // 2), 2)
        pairs = [
            (0, mx),
            (mx, 1),
            (mx, mx),
            (mx - 1, mx),
            (mx, 3),
            (mx, 7),
            (alt_a, alt_5),
        ]
        for _ in range(n_rand):
            a = rng.getrandbits(bits)
            b = max(1, rng.getrandbits(rng.choice([4, bits // 2, bits])))
            pairs.append((a, b))
        t0 = time.time()
        a_l, b_l = [p[0] for p in pairs], [p[1] for p in pairs]
        preds = model.neural_mod(a_l, b_l, bits)
        trues = [a % b for a, b in pairs]
        hits = sum(p == t for p, t in zip(preds, trues))
        grand_hits += hits
        grand_total += len(pairs)
        print(f"  {bits:3d} bits ({len(pairs):2d} cas dont adversariaux) : {hits}/{len(pairs)} ({hits/len(pairs)*100:.1f}% exact) en {time.time()-t0:.2f}s")

    # 2. INTEGER SQUARE ROOT (floor(sqrt(A))) across 16, 64, 256 bits + perfect squares +/- 1
    print("\n[2] RACINE CARRÉE ENTIÈRE (⌊√A⌋)")
    for bits, n_rand in [(16, 50), (64, 50), (256, 50)]:
        mx = (1 << bits) - 1
        r_max = (1 << (bits // 2)) - 1
        r_mid = (1 << (bits // 2 - 1)) + 12345 if bits >= 32 else 100
        vals = [
            0,
            1,
            2,
            3,
            4,
            mx,
            r_max * r_max,
            r_max * r_max - 1,
            r_max * r_max + 1,
            r_mid * r_mid,
            r_mid * r_mid - 1,
            r_mid * r_mid + 1,
        ]
        for _ in range(n_rand):
            vals.append(rng.getrandbits(bits))
        t0 = time.time()
        preds = model.neural_sqrt(vals, bits)
        trues = [math.isqrt(v) for v in vals]
        hits = sum(p == t for p, t in zip(preds, trues))
        grand_hits += hits
        grand_total += len(vals)
        print(f"  {bits:3d} bits ({len(vals):2d} cas dont k², k²±1, Max) : {hits}/{len(vals)} ({hits/len(vals)*100:.1f}% exact) en {time.time()-t0:.2f}s")
        if bits == 256:
            print(f"     Exemple : ⌊√(2^256 - 1)⌋ = {preds[5]}  [{'OK' if preds[5] == trues[5] else 'ERREUR'}]")

    # 3. EXACT POWER (A ^ E) up to 256-bit outputs
    print("\n[3] PUISSANCE EXACTE (A ^ E, sortie 256 bits)")
    pow_cases = [
        (0, 0),
        (0, 1),
        (0, 50),
        (1, 0),
        (1, 255),
        (2, 0),
        (2, 1),
        (2, 64),
        (2, 128),
        (2, 255),
        (3, 160),
        (10, 75),
        (17, 60),
        (255, 31),
        (65535, 15),
        (999999937, 8),
    ]
    # Add 20 random (a, e) whose exact result fits in 256 bits
    for _ in range(20):
        a = rng.randint(2, 10000)
        max_e = int(255 / math.log2(a))
        e = rng.randint(0, max_e)
        pow_cases.append((a, e))

    t0 = time.time()
    a_l, e_l = [p[0] for p in pow_cases], [p[1] for p in pow_cases]
    preds = model.neural_pow(a_l, e_l, out_bits=256)
    trues = [pow(a, e) for a, e in pow_cases]
    hits = sum(p == t for p, t in zip(preds, trues))
    grand_hits += hits
    grand_total += len(pow_cases)
    print(f"  256 bits ({len(pow_cases)} cas dont 2^255, 3^160, 10^75, 0^0) : {hits}/{len(pow_cases)} ({hits/len(pow_cases)*100:.1f}% exact) en {time.time()-t0:.2f}s")
    print(f"     Exemple : 3 ^ 160 = {preds[10]}  [{'OK' if preds[10] == trues[10] else 'ERREUR'}]")

    # 4. MODULAR POWER ((A ^ E) % M) — RSA-style in 32-bit & 64-bit
    print("\n[4] PUISSANCE MODULAIRE ((A ^ E) % M — style RSA)")
    for bits, n_cases in [(32, 20), (64, 15)]:
        triples = [
            (2, (1 << bits) - 1, (1 << (bits - 1)) + 15),
            (1234567, 0, 99991),
            (0, 12345, 99991),
        ]
        for _ in range(n_cases):
            m = max(2, rng.getrandbits(bits))
            a = rng.getrandbits(bits)
            e = rng.getrandbits(bits)
            triples.append((a, e, m))
        t0 = time.time()
        a_l = [x[0] for x in triples]
        e_l = [x[1] for x in triples]
        m_l = [x[2] for x in triples]
        preds = model.neural_powmod(a_l, e_l, m_l, bits=bits)
        trues = [pow(a, e, m) for a, e, m in triples]
        hits = sum(p == t for p, t in zip(preds, trues))
        grand_hits += hits
        grand_total += len(triples)
        print(f"  {bits:3d} bits ({len(triples):2d} cas) : {hits}/{len(triples)} ({hits/len(triples)*100:.1f}% exact) en {time.time()-t0:.2f}s")

    print(f"\n=== VERDICT FINAL : {grand_hits}/{grand_total} ({grand_hits/grand_total*100:.2f}% exact) en {time.time()-t_all:.1f}s ===")


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Neural ALU étendu (%, sqrt, ^, powmod)")
    parser.add_argument("--stress-test", action="store_true", help="Lancer le stress test complet")
    args = parser.parse_args()

    ckpt = Path(__file__).resolve().parent / "best_neural_alu_16bit.pt"
    model = load_extended_model(ckpt)
    run_stress_test(model)


if __name__ == "__main__":
    main()

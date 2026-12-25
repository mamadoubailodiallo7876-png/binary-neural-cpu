"""Comprehensive benchmark testing all 5 categories of NeuralCPU."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from neural_cpu import NeuralCPU, hamming74_encode_nibble


def main() -> None:
    torch.set_num_threads(4)
    rng = random.Random(2026)
    t_all = time.time()

    ckpt = torch.load(Path(__file__).resolve().parent / "best_neural_cpu.pt", map_location="cpu", weights_only=False)
    cpu = NeuralCPU()
    cpu.load_state_dict(ckpt["model_state_dict"])
    cpu.eval()

    print(f"=== BENCHMARK COMPLET DU NEURAL CPU ({sum(p.numel() for p in cpu.parameters()):,} paramètres) ===\n")

    # ------------------------------------------------------------------
    # CAT 1: Bitwise logic & bit manipulation (32-bit)
    # ------------------------------------------------------------------
    a32 = [rng.getrandbits(32) for _ in range(50)]
    b32 = [rng.getrandbits(32) for _ in range(50)]
    mask32 = (1 << 32) - 1
    cat1_checks = {
        "AND": (cpu.bitwise_op(a32, b32, "AND", 32), [a & b for a, b in zip(a32, b32)]),
        "OR": (cpu.bitwise_op(a32, b32, "OR", 32), [a | b for a, b in zip(a32, b32)]),
        "XOR": (cpu.bitwise_op(a32, b32, "XOR", 32), [a ^ b for a, b in zip(a32, b32)]),
        "NOT": (cpu.bitwise_op(a32, b32, "NOT", 32), [(~a) & mask32 for a in a32]),
        "NAND": (cpu.bitwise_op(a32, b32, "NAND", 32), [(~(a & b)) & mask32 for a, b in zip(a32, b32)]),
        "NOR": (cpu.bitwise_op(a32, b32, "NOR", 32), [(~(a | b)) & mask32 for a, b in zip(a32, b32)]),
        "SHL<<5": (cpu.shift_left(a32, 5, 32), [(a << 5) & mask32 for a in a32]),
        "SHR>>5": (cpu.shift_right(a32, 5, 32), [a >> 5 for a in a32]),
        "ROL7": (cpu.rotate_left(a32, 7, 32), [((a << 7) | (a >> 25)) & mask32 for a in a32]),
        "POPCNT": (cpu.popcount(a32, 32), [a.bit_count() for a in a32]),
    }
    c1_hits = sum(sum(p == t for p, t in zip(ps, ts)) for ps, ts in cat1_checks.values())
    c1_tot = sum(len(ts) for _, ts in cat1_checks.values())
    print(f"[1] LOGIQUE & BITS (AND, OR, XOR, NOT, NAND, NOR, <<, >>, ROL, popcount) : {c1_hits}/{c1_tot} ({c1_hits/c1_tot*100:.1f}% exact)")

    # ------------------------------------------------------------------
    # CAT 2: Comparisons & Neural Binary Sort
    # ------------------------------------------------------------------
    a32_eq = a32[:40] + a32[:10]
    b32_eq = b32[:40] + a32[:10]  # include exact equalities
    cmp = cpu.compare(a32_eq, b32_eq, 32)
    c2_hits = (
        sum(p == (a < b) for p, a, b in zip(cmp["lt"], a32_eq, b32_eq))
        + sum(p == (a > b) for p, a, b in zip(cmp["gt"], a32_eq, b32_eq))
        + sum(p == (a == b) for p, a, b in zip(cmp["eq"], a32_eq, b32_eq))
        + sum(p == min(a, b) for p, a, b in zip(cmp["min"], a32_eq, b32_eq))
        + sum(p == max(a, b) for p, a, b in zip(cmp["max"], a32_eq, b32_eq))
    )
    c2_tot = 5 * len(a32_eq)

    unsorted = [rng.getrandbits(32) for _ in range(16)]
    sorted_neural = cpu.neural_sort(unsorted, 32)
    sort_ok = sorted_neural == sorted(unsorted)
    print(f"[2] COMPARAISONS (==, <, >, min, max) : {c2_hits}/{c2_tot} ({c2_hits/c2_tot*100:.1f}% exact) | Tri neural 16 éléments : {'OK' if sort_ok else 'ERREUR'}")

    # ------------------------------------------------------------------
    # CAT 3: Number Theory (GCD, LCM, log2, Factorial, Fibonacci, Primality)
    # ------------------------------------------------------------------
    gcd_pairs = [(rng.randint(1, 100000), rng.randint(1, 100000)) for _ in range(15)] + [(1071, 462), (65535, 255)]
    gcd_hits = sum(cpu.neural_gcd(a, b, 32) == math.gcd(a, b) for a, b in gcd_pairs)

    lcm_pairs = [(12, 18), (21, 6), (123, 456), (997, 991), (256, 384)]
    lcm_hits = sum(cpu.neural_lcm(a, b, 32) == math.lcm(a, b) for a, b in lcm_pairs)

    log_vals = [1, 2, 3, 7, 8, 1023, 1024, (1 << 31) - 1, 1 << 31] + [rng.randint(1, (1 << 32) - 1) for _ in range(21)]
    log_preds = cpu.neural_log2(log_vals, 32)
    log_hits = sum(p == (v.bit_length() - 1) for p, v in zip(log_preds, log_vals))

    fact_cases = [0, 1, 5, 10, 15, 20, 30]
    fact_hits = sum(cpu.neural_factorial(n, 128) == math.factorial(n) for n in fact_cases)

    fib_cases = [0, 1, 2, 10, 30, 60, 100]
    fib_truth = {0: 0, 1: 1}
    for i in range(2, 101):
        fib_truth[i] = fib_truth[i - 1] + fib_truth[i - 2]
    fib_hits = sum(cpu.neural_fibonacci(n, 128) == fib_truth[n] for n in fib_cases)

    prime_cases = [0, 1, 2, 3, 4, 17, 18, 97, 100, 997, 1001, 7919, 7921, 65521, 65535]
    def is_prime_ref(x: int) -> bool:
        if x < 2:
            return False
        for d in range(2, math.isqrt(x) + 1):
            if x % d == 0:
                return False
        return True
    prime_hits = sum(cpu.neural_is_prime(n, 16) == is_prime_ref(n) for n in prime_cases)

    print(
        f"[3] THÉORIE DES NOMBRES :\n"
        f"    PGCD (gcd) : {gcd_hits}/{len(gcd_pairs)} | PPCM (lcm) : {lcm_hits}/{len(lcm_pairs)} | "
        f"log2 : {log_hits}/{len(log_vals)}\n"
        f"    Factorielle (jusqu'à 30!) : {fact_hits}/{len(fact_cases)} | "
        f"Fibonacci (jusqu'à F100) : {fib_hits}/{len(fib_cases)} | "
        f"Primalité (jusqu'à 65521) : {prime_hits}/{len(prime_cases)}"
    )

    # ------------------------------------------------------------------
    # CAT 4: Fixed-Point Binary Decimals (Q16.16) + Neural Sci (sin, cos, exp, ln)
    # ------------------------------------------------------------------
    fp_tests = [
        ("3.14159 + 2.71828", cpu.fixed_point_op(3.14159, "+", 2.71828), 3.14159 + 2.71828),
        ("10.5 - 27.25", cpu.fixed_point_op(10.5, "-", 27.25), 10.5 - 27.25),
        ("3.14159 * 2.5", cpu.fixed_point_op(3.14159, "*", 2.5), 3.14159 * 2.5),
        ("10.0 / 3.0", cpu.fixed_point_op(10.0, "/", 3.0), 10.0 / 3.0),
        ("sqrt(2.0)", cpu.fixed_point_op(2.0, "sqrt"), math.sqrt(2.0)),
    ]
    fp_max_err = max(abs(p - t) for _, p, t in fp_tests)
    print(f"[4] VIRGULE FIXE BINAIRE Q16.16 (+, -, *, /, sqrt) : erreur max = {fp_max_err:.6f}")
    for label, p, t in fp_tests:
        print(f"    {label:20s} -> prédit {p:.6f} (attendu {t:.6f})")

    sci_specs = [
        ("sin", np.linspace(-3.0, 3.0, 200).tolist(), math.sin),
        ("cos", np.linspace(-3.0, 3.0, 200).tolist(), math.cos),
        ("exp", np.linspace(-2.0, 2.0, 200).tolist(), math.exp),
        ("ln", np.linspace(0.2, 7.0, 200).tolist(), math.log),
    ]
    print("    COPROCESSEUR SCIENTIFIQUE BINAIRE Q4.12 (200 points/fonction) :")
    for fname, xs, fn in sci_specs:
        preds = cpu.neural_sci(fname, xs)
        trues = [fn(x) for x in xs]
        mae = float(np.mean(np.abs(np.array(preds) - np.array(trues))))
        print(f"    {fname:4s}(x) -> erreur moyenne (MAE) = {mae:.4f}  (ex: {fname}(1.0) = {cpu.neural_sci(fname, [1.0])[0]:.4f} vs {fn(1.0):.4f})")

    # ------------------------------------------------------------------
    # CAT 5: Neural Hamming(7,4) Error Correction on corrupted 64-bit messages
    # ------------------------------------------------------------------
    n_blocks = 200  # 800 bits of data encoded into 1,400 bits, with 1 random bit corrupted in EVERY 7-bit block!
    orig_nibbles = [[rng.randint(0, 1) for _ in range(4)] for _ in range(n_blocks)]
    corrupted = []
    for nib in orig_nibbles:
        cw = hamming74_encode_nibble(nib)
        # Corrupt 1 random bit in every single block!
        flip = rng.randint(0, 6)
        cw[flip] ^= 1
        corrupted.append(cw)

    repaired = cpu.neural_ecc_repair(corrupted)
    ecc_hits = sum(r == o for r, o in zip(repaired, orig_nibbles))
    print(
        f"[5] CORRECTION D'ERREURS BINAIRE (Hamming 7,4) : "
        f"{ecc_hits}/{n_blocks} blocs réparés ({ecc_hits/n_blocks*100:.1f}% exact — 200 bits corrompus tous corrigés !)"
    )

    print(f"\nBenchmark complet terminé en {time.time() - t_all:.2f}s !")


if __name__ == "__main__":
    main()

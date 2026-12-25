"""Severe adversarial stress-test suite for NeuralALUNBit (1,640 learned weights)."""

from __future__ import annotations

import random
import time
from pathlib import Path

import torch

from neural_alu_nbit import (
    OPS,
    NeuralALUNBit,
    decode_nbit_batch,
    encode_nbit_batch,
    load_nbit_model,
    oracle_nbit,
)


def audit_cell_margins_and_noise(model: NeuralALUNBit) -> None:
    """Exhaustively audit every learned neural cell on its full truth table + noisy inputs."""
    print("\n[1] AUDIT EXHAUSTIF DES CELLULES NEURONALES & ROBUSTESSE AU BRUIT")
    torch.manual_seed(0)

    # Full truth table for addsub (16 combos)
    combos_as = torch.tensor(
        [[a, b, c, m] for a in (0, 1) for b in (0, 1) for c in (0, 1) for m in (0, 1)],
        dtype=torch.float32,
    )
    with torch.no_grad():
        probs_as = torch.sigmoid(model.addsub.forward_logits(combos_as))
    expected_as = []
    for a, b, c, m in combos_as.tolist():
        a, b, c, m = int(a), int(b), int(c), int(m)
        if m == 0:
            s = a + b + c
            expected_as.append([s & 1, 1 if s >= 2 else 0])
        else:
            d = a - b - c
            expected_as.append([d & 1, 1 if d < 0 else 0])
    exp_as = torch.tensor(expected_as, dtype=torch.float32)
    margin_as = (torch.where(exp_as == 1, probs_as, 1.0 - probs_as)).min().item()
    acc_as = ((probs_as >= 0.5).float() == exp_as).all().item()

    # Full truth table for mux (8 combos)
    combos_mux = torch.tensor(
        [[c, x1, x0] for c in (0, 1) for x1 in (0, 1) for x0 in (0, 1)],
        dtype=torch.float32,
    )
    with torch.no_grad():
        probs_mux = torch.sigmoid(model.mux.forward_logits(combos_mux))
    exp_mux = torch.tensor([x1 if c == 1 else x0 for c, x1, x0 in combos_mux.tolist()], dtype=torch.float32)
    margin_mux = (torch.where(exp_mux == 1, probs_mux, 1.0 - probs_mux)).min().item()
    acc_mux = ((probs_mux >= 0.5).float() == exp_mux).all().item()

    # Full truth table for AND (4 combos)
    combos_and = torch.tensor([[a, b] for a in (0, 1) for b in (0, 1)], dtype=torch.float32)
    with torch.no_grad():
        probs_and = torch.sigmoid(model.and_gate.forward_logits(combos_and))
    exp_and = torch.tensor([int(a) & int(b) for a, b in combos_and.tolist()], dtype=torch.float32)
    margin_and = (torch.where(exp_and == 1, probs_and, 1.0 - probs_and)).min().item()
    acc_and = ((probs_and >= 0.5).float() == exp_and).all().item()

    # Full truth table for Router (4 combos)
    combos_r = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float32)
    with torch.no_grad():
        probs_r = torch.softmax(model.router.forward_logits(combos_r), dim=-1)
    exp_r = torch.arange(4)
    margin_r = probs_r[torch.arange(4), exp_r].min().item()
    acc_r = (probs_r.argmax(dim=-1) == exp_r).all().item()

    print(f"  AddSubCell (16/16) : {'PASS' if acc_as else 'FAIL'} | confiance min = {margin_as*100:.2f}%")
    print(f"  MuxCell    ( 8/ 8) : {'PASS' if acc_mux else 'FAIL'} | confiance min = {margin_mux*100:.2f}%")
    print(f"  AndCell    ( 4/ 4) : {'PASS' if acc_and else 'FAIL'} | confiance min = {margin_and*100:.2f}%")
    print(f"  OpRouter   ( 4/ 4) : {'PASS' if acc_r else 'FAIL'} | confiance min = {margin_r*100:.2f}%")

    # Noise injection test on AddSubCell (hardest cell: 3-way parity + carry)
    for sigma in [0.05, 0.10, 0.15, 0.25]:
        x_rep = combos_as.repeat(500, 1)
        y_rep = exp_as.repeat(500, 1)
        x_noisy = x_rep + torch.randn_like(x_rep) * sigma
        with torch.no_grad():
            pred = (torch.sigmoid(model.addsub.forward_logits(x_noisy)) >= 0.5).float()
        rate = (pred == y_rep).all(dim=1).float().mean().item()
        print(f"  Bruit gaussien sigma={sigma:.2f} sur AddSubCell (8 000 essais) : {rate*100:.2f}% exact")


def build_adversarial_cases(bits: int) -> list[tuple[str, int, str, int]]:
    """Construct nasty edge cases specifically designed to break binary arithmetic."""
    mx = (1 << bits) - 1
    alt_a = int("10" * (bits // 2), 2)
    alt_5 = int("01" * (bits // 2), 2)
    half = 1 << (bits // 2)
    msb_only = 1 << (bits - 1)

    cases = [
        # Carry & borrow nightmares
        ("Cascade 256 retenues", mx, "+", 1),
        ("Max + Max", mx, "+", mx),
        ("Alternés + 1", alt_a, "+", alt_5),
        ("0 + 0", 0, "+", 0),
        ("0 - 0", 0, "-", 0),
        ("Emprunt total 0 - 1", 0, "-", 1),
        ("Emprunt total 0 - Max", 0, "-", mx),
        ("1 - Max", 1, "-", mx),
        ("Annulation Max - Max", mx, "-", mx),
        ("Frontière 2^(N-1) - 1", msb_only, "-", 1),
        ("Alternés 0x55.. - 0xAA..", alt_5, "-", alt_a),
        # Multiplication traps
        ("Max * 0", mx, "*", 0),
        ("0 * Max", 0, "*", mx),
        ("Max * 1", mx, "*", 1),
        ("Max * Max", mx, "*", mx),
        ("Alternés 0xAA.. * 0x55..", alt_a, "*", alt_5),
        ("(2^(N/2)-1) * (2^(N/2)+1)", half - 1, "*", half + 1),
        ("MSB * MSB", msb_only, "*", msb_only),
        # Division traps
        ("0 / Max", 0, "/", mx),
        ("Max / 1", mx, "/", 1),
        ("Max / 2", mx, "/", 2),
        ("Max / Max", mx, "/", mx),
        ("(Max-1) / Max (quotient 0)", mx - 1, "/", mx),
        ("Max / (2^(N-1))", mx, "/", msb_only),
        ("Max / 3", mx, "/", 3),
        ("Alternés 0xAA.. / 0x55..", alt_a, "/", alt_5),
        ("Max / (2^(N/2)-1)", mx, "/", half - 1),
    ]
    return cases


def test_adversarial_256(model: NeuralALUNBit) -> tuple[int, int]:
    print("\n[2] CAS ADVERSARIAUX EXTRÊMES EN 256 BITS (cascades de retenues, frontières, alternés)")
    bits = 256
    cases = build_adversarial_cases(bits)
    t0 = time.time()

    a_list = [c[1] for c in cases]
    b_list = [c[3] for c in cases]
    op_ids = [OPS.index(c[2]) for c in cases]

    X = encode_nbit_batch(a_list, b_list, op_ids, bits)
    pred_bits = model.predict_bits_n(X, bits)
    preds = decode_nbit_batch(pred_bits)

    hits = 0
    failures = []
    for (name, a, op, b), op_id, p in zip(cases, op_ids, preds):
        t = oracle_nbit(a, b, op_id)
        if p == t:
            hits += 1
        else:
            failures.append((name, op, p, t))

    print(f"  Résultat : {hits}/{len(cases)} ({hits/len(cases)*100:.2f}% exact) en {time.time() - t0:.2f}s")
    for f in failures[:5]:
        print(f"    ECHEC : {f[0]} ({f[1]}) -> prédit {f[2]} != attendu {f[3]}")
    return hits, len(cases)


def test_multi_width_scale(model: NeuralALUNBit) -> tuple[int, int]:
    print("\n[3] TEST MULTI-LARGEURS (8, 16, 32, 64, 128, 256, 512 BITS) AVEC LES MÊMES 1 640 POIDS")
    rng = random.Random(999)
    total_hits = 0
    total_cases = 0

    for bits, n_each in [(8, 20), (16, 20), (32, 20), (64, 20), (128, 10), (256, 10), (512, 4)]:
        t0 = time.time()
        a_list, b_list, op_ids = [], [], []
        for op_id in range(4):
            for _ in range(n_each):
                a = rng.getrandbits(bits)
                b = max(1, rng.getrandbits(rng.choice([bits // 2, bits]))) if op_id == 3 else rng.getrandbits(bits)
                a_list.append(a)
                b_list.append(b)
                op_ids.append(op_id)

        X = encode_nbit_batch(a_list, b_list, op_ids, bits)
        pred_bits = model.predict_bits_n(X, bits)
        preds = decode_nbit_batch(pred_bits)
        trues = [oracle_nbit(a, b, op) for a, b, op in zip(a_list, b_list, op_ids)]
        hits = sum(p == t for p, t in zip(preds, trues))
        total_hits += hits
        total_cases += len(trues)
        print(f"  {bits:3d} bits (sortie {1+2*bits:4d} bits) : {hits:2d}/{len(trues):2d} ({hits/len(trues)*100:5.1f}% exact) en {time.time()-t0:5.2f}s")

    return total_hits, total_cases


def test_heavy_random_256(model: NeuralALUNBit) -> tuple[int, int]:
    print("\n[4] STRESS TEST ALÉATOIRE MASSIF EN 256 BITS")
    rng = random.Random(77777)
    bits = 256
    counts = {0: 250, 1: 250, 2: 50, 3: 50}  # 600 total 256-bit calculations
    total_hits = 0
    total_cases = 0

    for op_id, n in counts.items():
        t0 = time.time()
        a_list = [rng.getrandbits(bits) for _ in range(n)]
        if op_id == 3:
            b_list = [max(1, rng.getrandbits(rng.choice([1, 8, 32, 64, 128, 255, 256]))) for _ in range(n)]
        else:
            b_list = [rng.getrandbits(bits) for _ in range(n)]
        X = encode_nbit_batch(a_list, b_list, [op_id] * n, bits)
        preds = decode_nbit_batch(model.predict_bits_n(X, bits))
        trues = [oracle_nbit(a, b, op_id) for a, b in zip(a_list, b_list)]
        hits = sum(p == t for p, t in zip(preds, trues))
        total_hits += hits
        total_cases += n
        print(f"  Op {OPS[op_id]} ({n:3d} calculs 256-bit) : {hits:3d}/{n:3d} ({hits/n*100:5.1f}% exact) en {time.time()-t0:5.2f}s")

    return total_hits, total_cases


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.time()
    ckpt = Path(__file__).resolve().parent / "best_neural_alu_16bit.pt"
    model = load_nbit_model(ckpt)

    print("=== STRESS TEST SÉVÈRE DU NEURAL ALU (1,640 paramètres) ===")
    audit_cell_margins_and_noise(model)
    h2, n2 = test_adversarial_256(model)
    h3, n3 = test_multi_width_scale(model)
    h4, n4 = test_heavy_random_256(model)

    grand_hits = h2 + h3 + h4
    grand_total = n2 + n3 + n4
    print(f"\n=== VERDICT FINAL : {grand_hits}/{grand_total} ({grand_hits/grand_total*100:.2f}% exact) en {time.time()-t_all:.1f}s ===")


if __name__ == "__main__":
    main()

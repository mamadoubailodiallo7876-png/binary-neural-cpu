"""CLI to test the trained 16-bit binary arithmetic model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset16 import (
    MAX_VAL,
    OP_TO_ID,
    compute_oracle,
    decode_predictions,
    encode_examples,
    format_bits,
)
from model16 import BinaryArithmeticNet16


def load_model(checkpoint_path: Path) -> BinaryArithmeticNet16:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = BinaryArithmeticNet16(
        hidden_dim=ckpt["hidden_dim"],
        num_blocks=ckpt["num_blocks"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def run_prediction(model: BinaryArithmeticNet16, a: int, op: str, b: int) -> None:
    if not (0 <= a <= MAX_VAL and 0 <= b <= MAX_VAL):
        raise ValueError(f"Les nombres A et B doivent être entre 0 et {MAX_VAL} (16 bits).")
    if op not in OP_TO_ID:
        raise ValueError("Opération invalide. Utilisez +, -, *, ou /.")
    if op == "/" and b == 0:
        raise ValueError("Division par zéro impossible.")

    op_id = OP_TO_ID[op]
    X_np, Y_np = encode_examples(
        np.array([a], dtype=np.int64),
        np.array([b], dtype=np.int64),
        np.array([op_id], dtype=np.int64),
    )

    with torch.no_grad():
        pred_bits = model.predict_bits(torch.from_numpy(X_np)).numpy()

    pred_val = int(decode_predictions(pred_bits)[0])
    true_val = int(compute_oracle(np.array([a]), np.array([b]), op_id)[0])
    ok = pred_val == true_val

    a_bin = format_bits(X_np[0, :16])
    b_bin = format_bits(X_np[0, 16:32])
    op_bin = format_bits(X_np[0, 32:34])
    pred_bin = format_bits(pred_bits[0])
    true_bin = format_bits(Y_np[0])
    bit_match = int((pred_bits[0] == Y_np[0].astype(np.int64)).sum())

    status = "OK" if ok else f"ERREUR (attendu {true_val}, {bit_match}/33 bits justes)"
    print(f"Calcul : {a} {op} {b}")
    print(f"  Entrée binaire  : A={a_bin} | op={op_bin} | B={b_bin}")
    print(f"  Sortie prédite  : {pred_bin[0]}|{pred_bin[1:]}  -> {pred_val}")
    print(f"  Sortie attendue : {true_bin[0]}|{true_bin[1:]}  -> {true_val}  [{status}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tester le modèle d'arithmétique binaire 16 bits")
    parser.add_argument("a", nargs="?", type=int, help="Premier nombre (0-65535)")
    parser.add_argument("op", nargs="?", type=str, help="Opération (+, -, *, /)")
    parser.add_argument("b", nargs="?", type=int, help="Deuxième nombre (0-65535)")
    parser.add_argument("--demo", action="store_true", help="Lancer une série de tests variés")
    args = parser.parse_args()

    ckpt_path = Path(__file__).resolve().parent / "best_model_16bit.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {ckpt_path}. Lancez train_16bit.py d'abord.")

    model = load_model(ckpt_path)

    if args.demo or args.a is None:
        demos = [
            (12345, "+", 54321),
            (60000, "+", 5535),
            (50000, "-", 18432),
            (12000, "-", 45000),
            (1200, "*", 350),
            (40000, "*", 30000),
            (60000, "/", 250),
            (54321, "/", 123),
        ]
        for a, op, b in demos:
            run_prediction(model, a, op, b)
            print("-" * 72)
    else:
        run_prediction(model, args.a, args.op, args.b)


if __name__ == "__main__":
    main()

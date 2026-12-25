"""N-bit Neural ALU (8, 16, 32, 64, 128, 256+ bits) reusing the exact 1,640 learned weights."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch

from neural_alu import NeuralALU16

OPS = ["+", "-", "*", "/"]
OP_TO_ID = {op: idx for idx, op in enumerate(OPS)}


def int_to_bits_msb(value: int, num_bits: int) -> list[float]:
    return [float((value >> i) & 1) for i in range(num_bits - 1, -1, -1)]


def bits_msb_to_int(bits: list[int]) -> int:
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def encode_nbit_batch(
    a_list: list[int], b_list: list[int], op_ids: list[int], bits: int
) -> torch.Tensor:
    rows = []
    for a, b, op_id in zip(a_list, b_list, op_ids):
        rows.append(
            int_to_bits_msb(a, bits)
            + int_to_bits_msb(b, bits)
            + [float((op_id >> 1) & 1), float(op_id & 1)]
        )
    return torch.tensor(rows, dtype=torch.float32)


def decode_nbit_batch(pred_bits: torch.Tensor) -> list[int]:
    results = []
    for row in pred_bits.tolist():
        sign = int(row[0])
        mag = bits_msb_to_int(row[1:])
        results.append(-mag if sign == 1 else mag)
    return results


def oracle_nbit(a: int, b: int, op_id: int) -> int:
    if op_id == 0:
        return a + b
    if op_id == 1:
        return a - b
    if op_id == 2:
        return a * b
    if op_id == 3:
        return a // b
    raise ValueError(f"Unknown op_id: {op_id}")


class NeuralALUNBit(NeuralALU16):
    """Generalized N-bit Neural ALU sharing the exact same learned neural cells."""

    def _exec_add_n(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor, bits: int) -> torch.Tensor:
        batch = a_lsb.shape[0]
        device, dtype = a_lsb.device, a_lsb.dtype
        sum_n, carry = self._ripple_addsub_lsb(a_lsb, b_lsb, mode_val=0.0)
        pad = torch.zeros((batch, bits - 1), device=device, dtype=dtype)
        mag_lsb = torch.cat([sum_n, carry.unsqueeze(1), pad], dim=1)  # 2*bits
        sign = torch.zeros((batch, 1), device=device, dtype=dtype)
        return torch.cat([sign, torch.flip(mag_lsb, dims=[1])], dim=1)

    def _exec_sub_n(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor, bits: int) -> torch.Tensor:
        batch = a_lsb.shape[0]
        device, dtype = a_lsb.device, a_lsb.dtype
        diff_ab, borrow_ab = self._ripple_addsub_lsb(a_lsb, b_lsb, mode_val=1.0)
        diff_ba, _ = self._ripple_addsub_lsb(b_lsb, a_lsb, mode_val=1.0)
        cond = borrow_ab.unsqueeze(1).expand_as(diff_ab)
        mag_n = self.mux.forward_bits(cond, diff_ba, diff_ab)
        pad = torch.zeros((batch, bits), device=device, dtype=dtype)
        mag_lsb = torch.cat([mag_n, pad], dim=1)
        return torch.cat([borrow_ab.unsqueeze(1), torch.flip(mag_lsb, dims=[1])], dim=1)

    def _exec_mul_n(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor, bits: int) -> torch.Tensor:
        """N-bit neural shift-and-add multiplication -> (N, 1 + 2*bits) MSB-first."""
        batch = a_lsb.shape[0]
        device, dtype = a_lsb.device, a_lsb.dtype
        out_w = bits * 2
        acc = torch.zeros((batch, out_w), device=device, dtype=dtype)
        zero_col = torch.zeros((batch, 1), device=device, dtype=dtype)

        for i in range(bits):
            bi = b_lsb[:, i : i + 1].expand(-1, bits)
            partial_n = self.and_gate.forward_bits(a_lsb, bi)
            # Only slice [i : i + bits + 1] can be affected at step i (remaining upper bits are 0)
            hi = min(i + bits + 1, out_w)
            seg_len = hi - i
            partial_seg = partial_n if seg_len == bits else torch.cat([partial_n, zero_col], dim=1)
            acc_seg = acc[:, i:hi]
            updated, _ = self._ripple_addsub_lsb(acc_seg, partial_seg, mode_val=0.0)
            acc[:, i:hi] = updated

        sign = torch.zeros((batch, 1), device=device, dtype=dtype)
        return torch.cat([sign, torch.flip(acc, dims=[1])], dim=1)

    def _exec_div_n(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor, bits: int) -> torch.Tensor:
        """N-bit neural restoring binary long division -> (N, 1 + 2*bits) MSB-first."""
        batch = a_lsb.shape[0]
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

        quot_n = torch.stack(quot_bits, dim=1)
        pad = torch.zeros((batch, bits), device=device, dtype=dtype)
        mag_lsb = torch.cat([quot_n, pad], dim=1)
        sign = torch.zeros((batch, 1), device=device, dtype=dtype)
        return torch.cat([sign, torch.flip(mag_lsb, dims=[1])], dim=1)

    @torch.no_grad()
    def predict_bits_n(self, x: torch.Tensor, bits: int) -> torch.Tensor:
        a_msb = x[:, :bits]
        b_msb = x[:, bits : 2 * bits]
        op_bits = x[:, 2 * bits : 2 * bits + 2]

        a_lsb = torch.flip(a_msb, dims=[1])
        b_lsb = torch.flip(b_msb, dims=[1])
        gates = self.router.forward_onehot(op_bits)

        out = torch.zeros((x.shape[0], 1 + 2 * bits), device=x.device, dtype=x.dtype)
        ops_fns = [self._exec_add_n, self._exec_sub_n, self._exec_mul_n, self._exec_div_n]
        for op_id, fn in enumerate(ops_fns):
            mask = gates[:, op_id] > 0.5
            if mask.any():
                out[mask] = fn(a_lsb[mask], b_lsb[mask], bits)

        return out.to(torch.int64)


def load_nbit_model(ckpt_path: Path) -> NeuralALUNBit:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = NeuralALUNBit()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def run_benchmark(model: NeuralALUNBit, bits: int, per_op: int = 25) -> None:
    rng = random.Random(2026)
    max_val = (1 << bits) - 1
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== Benchmark Neural ALU en {bits} bits ({n_params:,} paramètres, zéro ré-entraînement) ===")
    print(f"Plage d'entrée : 0 .. 2^{bits}-1 (~{float(max_val):.3e}) | Sortie : {1 + 2*bits} bits")

    total_hits = 0
    total_tests = 0
    t_all = time.time()

    for op_id, sym in enumerate(OPS):
        a_list: list[int] = []
        b_list: list[int] = []
        # Include extreme edge cases first
        if op_id == 0:
            a_list.append(max_val)
            b_list.append(max_val)
        elif op_id == 1:
            a_list.append(0)
            b_list.append(max_val)
        elif op_id == 2:
            a_list.append(max_val)
            b_list.append(max_val)
        elif op_id == 3:
            a_list.append(max_val)
            b_list.append((1 << (bits // 2)) + 12345)

        while len(a_list) < per_op:
            a = rng.getrandbits(bits)
            if op_id == 3:
                # Mix full-width and medium-width divisors so quotients are huge and varied
                b_bits = rng.choice([bits // 4, bits // 2, bits])
                b = max(1, rng.getrandbits(b_bits))
            else:
                b = rng.getrandbits(bits)
            a_list.append(a)
            b_list.append(b)

        t0 = time.time()
        X = encode_nbit_batch(a_list, b_list, [op_id] * per_op, bits)
        pred_bits = model.predict_bits_n(X, bits)
        preds = decode_nbit_batch(pred_bits)
        trues = [oracle_nbit(a, b, op_id) for a, b in zip(a_list, b_list)]
        hits = sum(p == t for p, t in zip(preds, trues))
        dt = time.time() - t0
        total_hits += hits
        total_tests += per_op
        print(f"  Op {sym} : {hits}/{per_op} ({hits/per_op*100:.1f}% exact) en {dt:.2f}s")

        # Show 1 concrete example (edge case)
        a0, b0, p0, t0_val = a_list[0], b_list[0], preds[0], trues[0]
        print(f"     Exemple : {a0}")
        print(f"           {sym} {b0}")
        print(f"           = {p0}  [{'OK' if p0 == t0_val else 'ERREUR'}]")

    print(
        f"\nGlobal {bits} bits : {total_hits}/{total_tests} = {total_hits/total_tests*100:.2f}% exact "
        f"en {time.time() - t_all:.2f}s !"
    )


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Neural ALU N-bit (8, 16, 64, 256+ bits)")
    parser.add_argument("--bits", type=int, default=256, help="Largeur en bits (défaut: 256)")
    parser.add_argument("--per-op", type=int, default=25, help="Nombre de tests par opération")
    args = parser.parse_args()

    ckpt = Path(__file__).resolve().parent / "best_neural_alu_16bit.pt"
    model = load_nbit_model(ckpt)
    run_benchmark(model, bits=args.bits, per_op=args.per_op)


if __name__ == "__main__":
    main()

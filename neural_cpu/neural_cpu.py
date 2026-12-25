"""Complete Neural CPU & Coprocessor trained purely on binary data across 5 domains:
1. Bitwise logic & bit manipulation (AND, OR, XOR, NOT, NAND, NOR, XNOR, shifts, rotates, popcount)
2. Comparisons & neural binary sorting (==, <, >, min, max, sort)
3. Arithmetic & number theory (+, -, *, /, %, sqrt, pow, gcd, lcm, log2, factorial, fibonacci, is_prime)
4. Binary fixed-point decimals (Q16.16 +, -, *, /, sqrt) + Neural scientific functions (sin, cos, exp, ln)
5. Binary error correction (Neural Hamming(7,4) ECC decoder repairing corrupted bits)
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. LEARNED NEURAL PRIMITIVES (all trained from scratch on binary data)
# ---------------------------------------------------------------------------

class NeuralBitAddSubCell(nn.Module):
    """Learned 1-bit full adder/subtractor: (a, b, carry_in, mode) -> (out_bit, carry_out)."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward_bits(self, a: torch.Tensor, b: torch.Tensor, carry: torch.Tensor, mode: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.stack([a, b, carry, mode], dim=-1)
        bits = (torch.sigmoid(self.net(inp)) >= 0.5).to(a.dtype)
        return bits[..., 0], bits[..., 1]


class NeuralBitLogicCell(nn.Module):
    """Learned universal 1-bit logic unit: (a, b, op2, op1, op0) -> out_bit.

    op codes:
      0 (000): AND      4 (100): NOR
      1 (001): OR       5 (101): XNOR / EQ
      2 (010): XOR      6 (110): NOT A
      3 (011): NAND     7 (111): A & (~B)
    """

    def __init__(self, hidden_dim: int = 40) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def forward_bits(self, a: torch.Tensor, b: torch.Tensor, op_id: int) -> torch.Tensor:
        o2 = torch.full_like(a, float((op_id >> 2) & 1))
        o1 = torch.full_like(a, float((op_id >> 1) & 1))
        o0 = torch.full_like(a, float(op_id & 1))
        inp = torch.stack([a, b, o2, o1, o0], dim=-1)
        return (torch.sigmoid(self.net(inp)).squeeze(-1) >= 0.5).to(a.dtype)


class NeuralMuxCell(nn.Module):
    """Learned 1-bit multiplexer: (cond, if_one, if_zero) -> selected_bit."""

    def __init__(self, hidden_dim: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def forward_bits(self, cond: torch.Tensor, if_one: torch.Tensor, if_zero: torch.Tensor) -> torch.Tensor:
        inp = torch.stack([cond, if_one, if_zero], dim=-1)
        return (torch.sigmoid(self.net(inp)).squeeze(-1) >= 0.5).to(cond.dtype)


class NeuralHammingECCNet(nn.Module):
    """Learned Hamming(7,4) error-correcting decoder: 7 noisy/corrupted bits -> 4 repaired data bits."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def decode_bits(self, codeword7: torch.Tensor) -> torch.Tensor:
        return (torch.sigmoid(self.net(codeword7)) >= 0.5).to(codeword7.dtype)


class NeuralSciNet(nn.Module):
    """Learned binary scientific coprocessor on signed Q4.12 fixed-point (16 bits + 2 op bits -> 16 bits).

    op codes:
      0 (00): sin(x)   for x in [-pi, pi]
      1 (01): cos(x)   for x in [-pi, pi]
      2 (10): exp(x)   for x in [-2.0, 2.0]
      3 (11): ln(x)    for x in [0.1, 7.5]
    """

    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.in_proj = nn.Linear(18, hidden_dim)
        self.block1 = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))
        self.block2 = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))
        self.block3 = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 16)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        h = h + self.block3(h)
        return self.out_proj(self.out_norm(h))

    def predict_bits(self, x: torch.Tensor) -> torch.Tensor:
        return (torch.sigmoid(self.forward_logits(x)) >= 0.5).to(torch.int64)


# ---------------------------------------------------------------------------
# 2. BINARY ENCODING HELPERS
# ---------------------------------------------------------------------------

def encode_lsb(values: list[int], width: int) -> torch.Tensor:
    return torch.tensor([[float((v >> i) & 1) for i in range(width)] for v in values], dtype=torch.float32)


def decode_lsb(bits_lsb: torch.Tensor) -> list[int]:
    out = []
    for row in bits_lsb.tolist():
        val = 0
        for i in range(len(row) - 1, -1, -1):
            val = (val << 1) | int(row[i] >= 0.5)
        out.append(val)
    return out


def float_to_q4_12_bits(x: float) -> list[float]:
    """Encode float in [-8, 8) as 16-bit signed (1 sign + 15 magnitude Q3.12) MSB-first."""
    sign = 1.0 if x < 0 else 0.0
    mag = min(int(round(abs(x) * 4096)), (1 << 15) - 1)
    return [sign] + [float((mag >> i) & 1) for i in range(14, -1, -1)]


def q4_12_bits_to_float(bits: list[int]) -> float:
    sign = -1.0 if int(bits[0]) == 1 else 1.0
    mag = 0
    for b in bits[1:]:
        mag = (mag << 1) | int(b)
    return sign * (mag / 4096.0)


def hamming74_encode_nibble(d: list[int]) -> list[int]:
    """Standard Hamming(7,4) encoder for 4 data bits [d0, d1, d2, d3] -> 7-bit codeword."""
    d0, d1, d2, d3 = d
    p0 = d0 ^ d1 ^ d3
    p1 = d0 ^ d2 ^ d3
    p2 = d1 ^ d2 ^ d3
    return [p0, p1, d0, p2, d1, d2, d3]


# ---------------------------------------------------------------------------
# 3. COMPLETE NEURAL CPU
# ---------------------------------------------------------------------------

class NeuralCPU(nn.Module):
    """Full Neural CPU executing all 5 categories purely via learned PyTorch modules."""

    def __init__(self) -> None:
        super().__init__()
        self.addsub = NeuralBitAddSubCell(hidden_dim=32)
        self.logic = NeuralBitLogicCell(hidden_dim=40)
        self.mux = NeuralMuxCell(hidden_dim=24)
        self.hamming = NeuralHammingECCNet(hidden_dim=64)
        self.sci = NeuralSciNet(hidden_dim=256)

    # ---- Core ripple add/sub ----
    def _ripple_addsub_lsb(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor, mode_val: float) -> tuple[torch.Tensor, torch.Tensor]:
        batch, width = a_lsb.shape
        carry = torch.zeros(batch, device=a_lsb.device, dtype=a_lsb.dtype)
        mode = torch.full((batch,), mode_val, device=a_lsb.device, dtype=a_lsb.dtype)
        outs = []
        for i in range(width):
            bit_i, carry = self.addsub.forward_bits(a_lsb[:, i], b_lsb[:, i], carry, mode)
            outs.append(bit_i)
        return torch.stack(outs, dim=1), carry

    # ---- Category 1: Bitwise logic & bit manipulation ----
    @torch.no_grad()
    def bitwise_op(self, a_list: list[int], b_list: list[int], op_name: str, bits: int = 32) -> list[int]:
        op_map = {"AND": 0, "OR": 1, "XOR": 2, "NAND": 3, "NOR": 4, "XNOR": 5, "NOT": 6}
        op_id = op_map[op_name.upper()]
        a_lsb = encode_lsb(a_list, bits)
        b_lsb = encode_lsb(b_list, bits)
        out = self.logic.forward_bits(a_lsb, b_lsb, op_id)
        return decode_lsb(out)

    @torch.no_grad()
    def shift_left(self, a_list: list[int], k: int, bits: int = 32) -> list[int]:
        a_lsb = encode_lsb(a_list, bits)
        if k >= bits:
            return [0] * len(a_list)
        zeros = torch.zeros((len(a_list), k), dtype=a_lsb.dtype)
        shifted = torch.cat([zeros, a_lsb[:, : bits - k]], dim=1)
        return decode_lsb(shifted)

    @torch.no_grad()
    def shift_right(self, a_list: list[int], k: int, bits: int = 32) -> list[int]:
        a_lsb = encode_lsb(a_list, bits)
        if k >= bits:
            return [0] * len(a_list)
        zeros = torch.zeros((len(a_list), k), dtype=a_lsb.dtype)
        shifted = torch.cat([a_lsb[:, k:], zeros], dim=1)
        return decode_lsb(shifted)

    @torch.no_grad()
    def rotate_left(self, a_list: list[int], k: int, bits: int = 32) -> list[int]:
        k = k % bits
        a_lsb = encode_lsb(a_list, bits)
        if k == 0:
            return a_list[:]
        rot = torch.cat([a_lsb[:, bits - k :], a_lsb[:, : bits - k]], dim=1)
        return decode_lsb(rot)

    @torch.no_grad()
    def popcount(self, a_list: list[int], bits: int = 32) -> list[int]:
        """Count number of 1-bits using learned neural adder."""
        a_lsb = encode_lsb(a_list, bits)
        cnt_w = max(8, (bits + 1).bit_length() + 1)
        acc = torch.zeros((len(a_list), cnt_w), dtype=a_lsb.dtype)
        zeros_hi = torch.zeros((len(a_list), cnt_w - 1), dtype=a_lsb.dtype)
        for i in range(bits):
            inc = torch.cat([a_lsb[:, i : i + 1], zeros_hi], dim=1)
            acc, _ = self._ripple_addsub_lsb(acc, inc, mode_val=0.0)
        return decode_lsb(acc)

    # ---- Category 2: Comparisons & Neural Binary Sort ----
    @torch.no_grad()
    def compare(self, a_list: list[int], b_list: list[int], bits: int = 32) -> dict[str, list]:
        a_lsb = encode_lsb(a_list, bits)
        b_lsb = encode_lsb(b_list, bits)
        # a < b iff borrow_ab == 1; a > b iff borrow_ba == 1; a == b iff neither!
        _, lt = self._ripple_addsub_lsb(a_lsb, b_lsb, mode_val=1.0)
        _, gt = self._ripple_addsub_lsb(b_lsb, a_lsb, mode_val=1.0)
        eq = self.logic.forward_bits(lt, gt, 4)  # NOR(lt, gt)
        cond = lt.unsqueeze(1).expand_as(a_lsb)
        mn = self.mux.forward_bits(cond, a_lsb, b_lsb)
        mx = self.mux.forward_bits(cond, b_lsb, a_lsb)
        return {
            "lt": [bool(x >= 0.5) for x in lt.tolist()],
            "gt": [bool(x >= 0.5) for x in gt.tolist()],
            "eq": [bool(x >= 0.5) for x in eq.tolist()],
            "min": decode_lsb(mn),
            "max": decode_lsb(mx),
        }

    @torch.no_grad()
    def neural_sort(self, values: list[int], bits: int = 32) -> list[int]:
        """Sort a list of integers purely using neural compare-and-swap (odd-even sorting network)."""
        arr = encode_lsb(values, bits)  # (L, bits)
        n = len(values)
        for phase in range(n):
            start = phase % 2
            idx_a = list(range(start, n - 1, 2))
            if not idx_a:
                continue
            idx_b = [i + 1 for i in idx_a]
            va = arr[idx_a]
            vb = arr[idx_b]
            _, lt = self._ripple_addsub_lsb(va, vb, mode_val=1.0)
            cond = lt.unsqueeze(1).expand_as(va)
            arr[idx_a] = self.mux.forward_bits(cond, va, vb)
            arr[idx_b] = self.mux.forward_bits(cond, vb, va)
        return decode_lsb(arr)

    # ---- Category 3: Arithmetic & Number Theory ----
    def _add_lsb(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor) -> torch.Tensor:
        s, c = self._ripple_addsub_lsb(a_lsb, b_lsb, mode_val=0.0)
        return torch.cat([s, c.unsqueeze(1)], dim=1)

    def _mul_trunc_lsb(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor, out_width: int) -> torch.Tensor:
        batch, w_a = a_lsb.shape
        w_b = b_lsb.shape[1]
        acc = torch.zeros((batch, out_width), dtype=a_lsb.dtype)
        zero_col = torch.zeros((batch, 1), dtype=a_lsb.dtype)
        for i in range(min(w_b, out_width)):
            if not (b_lsb[:, i] > 0.5).any():
                continue
            max_k = min(w_a, out_width - i)
            bi = b_lsb[:, i : i + 1].expand(-1, max_k)
            partial = self.logic.forward_bits(a_lsb[:, :max_k], bi, 0)  # learned AND
            hi = min(i + max_k + 1, out_width)
            seg_len = hi - i
            partial_seg = partial if seg_len == max_k else torch.cat([partial, zero_col], dim=1)
            updated, _ = self._ripple_addsub_lsb(acc[:, i:hi], partial_seg, mode_val=0.0)
            acc[:, i:hi] = updated
        return acc

    def _divmod_lsb(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, bits = a_lsb.shape
        zero1 = torch.zeros((batch, 1), dtype=a_lsb.dtype)
        one_vec = torch.ones((batch,), dtype=a_lsb.dtype)
        zero_vec = torch.zeros((batch,), dtype=a_lsb.dtype)
        b_ext = torch.cat([b_lsb, zero1], dim=1)
        rem = torch.zeros((batch, bits + 1), dtype=a_lsb.dtype)
        quot_bits = [None] * bits
        for pos in range(bits - 1, -1, -1):
            rem = torch.cat([a_lsb[:, pos : pos + 1], rem[:, :bits]], dim=1)
            trial, borrow = self._ripple_addsub_lsb(rem, b_ext, mode_val=1.0)
            cond = borrow.unsqueeze(1).expand_as(rem)
            rem = self.mux.forward_bits(cond, rem, trial)
            quot_bits[pos] = self.mux.forward_bits(borrow, zero_vec, one_vec)
        return torch.stack(quot_bits, dim=1), rem[:, :bits]

    @torch.no_grad()
    def neural_mul(self, a_list: list[int], b_list: list[int], bits: int = 32) -> list[int]:
        return decode_lsb(self._mul_trunc_lsb(encode_lsb(a_list, bits), encode_lsb(b_list, bits), bits * 2))

    @torch.no_grad()
    def neural_divmod(self, a_list: list[int], b_list: list[int], bits: int = 32) -> tuple[list[int], list[int]]:
        q, r = self._divmod_lsb(encode_lsb(a_list, bits), encode_lsb(b_list, bits))
        return decode_lsb(q), decode_lsb(r)

    @torch.no_grad()
    def neural_sqrt(self, a_list: list[int], bits: int = 32) -> list[int]:
        half = bits // 2
        rem_w = half + 3
        a_lsb = encode_lsb(a_list, bits)
        batch = len(a_list)
        rem = torch.zeros((batch, rem_w), dtype=a_lsb.dtype)
        root = torch.zeros((batch, half), dtype=a_lsb.dtype)
        one_col = torch.ones((batch, 1), dtype=a_lsb.dtype)
        zero_col = torch.zeros((batch, 1), dtype=a_lsb.dtype)
        one_vec = torch.ones((batch,), dtype=a_lsb.dtype)
        zero_vec = torch.zeros((batch,), dtype=a_lsb.dtype)
        for k in range(half - 1, -1, -1):
            pair = a_lsb[:, 2 * k : 2 * k + 2]
            rem = torch.cat([pair, rem[:, : rem_w - 2]], dim=1)
            sub = torch.cat([one_col, zero_col, root, zero_col], dim=1)
            trial, borrow = self._ripple_addsub_lsb(rem, sub, mode_val=1.0)
            cond = borrow.unsqueeze(1).expand_as(rem)
            rem = self.mux.forward_bits(cond, rem, trial)
            q_bit = self.mux.forward_bits(borrow, zero_vec, one_vec).unsqueeze(1)
            root = torch.cat([q_bit, root[:, : half - 1]], dim=1)
        return decode_lsb(root)

    @torch.no_grad()
    def neural_log2(self, a_list: list[int], bits: int = 32) -> list[int]:
        """Compute floor(log2(A)) for A >= 1 purely via learned neural Mux selection."""
        a_lsb = encode_lsb(a_list, bits)
        out_w = max(8, bits.bit_length() + 1)
        res = torch.zeros((len(a_list), out_w), dtype=a_lsb.dtype)
        for pos in range(bits):
            pos_vec = encode_lsb([pos] * len(a_list), out_w)
            cond = a_lsb[:, pos : pos + 1].expand_as(res)
            res = self.mux.forward_bits(cond, pos_vec, res)
        return decode_lsb(res)

    @torch.no_grad()
    def neural_gcd(self, a: int, b: int, bits: int = 32) -> int:
        """Compute gcd(a, b) via Euclidean algorithm using neural modulo."""
        while b != 0:
            _, rem = self.neural_divmod([a], [b], bits=bits)
            a, b = b, rem[0]
        return a

    @torch.no_grad()
    def neural_lcm(self, a: int, b: int, bits: int = 32) -> int:
        if a == 0 or b == 0:
            return 0
        g = self.neural_gcd(a, b, bits=bits)
        q, _ = self.neural_divmod([a], [g], bits=bits)
        return self.neural_mul([q[0]], [b], bits=bits)[0]

    @torch.no_grad()
    def neural_factorial(self, n: int, out_bits: int = 128) -> int:
        res = encode_lsb([1], out_bits)
        for k in range(2, n + 1):
            k_lsb = encode_lsb([k], out_bits)
            res = self._mul_trunc_lsb(res, k_lsb, out_bits)
        return decode_lsb(res)[0]

    @torch.no_grad()
    def neural_fibonacci(self, n: int, out_bits: int = 128) -> int:
        if n <= 1:
            return n
        a = encode_lsb([0], out_bits)
        b = encode_lsb([1], out_bits)
        for _ in range(2, n + 1):
            c, _ = self._ripple_addsub_lsb(a, b, mode_val=0.0)
            a, b = b, c
        return decode_lsb(b)[0]

    @torch.no_grad()
    def neural_is_prime(self, n: int, bits: int = 16) -> bool:
        """Primality test using neural sqrt + batched neural modulo."""
        if n < 2:
            return False
        if n == 2:
            return True
        if self.neural_divmod([n], [2], bits=bits)[1][0] == 0:
            return False
        limit = self.neural_sqrt([n], bits=bits)[0]
        divisors = list(range(3, limit + 1, 2))
        if not divisors:
            return True
        _, rems = self.neural_divmod([n] * len(divisors), divisors, bits=bits)
        return all(r != 0 for r in rems)

    # ---- Category 4: Binary Fixed-Point Q16.16 + Neural Scientific (sin, cos, exp, ln) ----
    @torch.no_grad()
    def fixed_point_op(self, x: float, op: str, y: float = 0.0) -> float:
        """Execute +, -, *, /, sqrt on Q16.16 binary fixed-point decimals using neural cells."""
        SCALE = 1 << 16
        xi = int(round(abs(x) * SCALE))
        yi = int(round(abs(y) * SCALE))
        if op == "+":
            # Handle positive decimals cleanly
            s = decode_lsb(self._add_lsb(encode_lsb([xi], 32), encode_lsb([yi], 32)))[0]
            return s / SCALE
        if op == "-":
            a_l, b_l = encode_lsb([xi], 32), encode_lsb([yi], 32)
            d_ab, br = self._ripple_addsub_lsb(a_l, b_l, mode_val=1.0)
            d_ba, _ = self._ripple_addsub_lsb(b_l, a_l, mode_val=1.0)
            mag = decode_lsb(self.mux.forward_bits(br.unsqueeze(1).expand_as(d_ab), d_ba, d_ab))[0]
            return (-mag if br.item() >= 0.5 else mag) / SCALE
        if op == "*":
            prod = self._mul_trunc_lsb(encode_lsb([xi], 32), encode_lsb([yi], 32), 64)
            # Shift right by 16 bits (fixed-point rescale)
            res = decode_lsb(prod[:, 16:48])[0]
            sign = -1.0 if (x < 0) ^ (y < 0) else 1.0
            return sign * (res / SCALE)
        if op == "/":
            # (xi << 16) // yi in 48-bit neural division
            q, _ = self._divmod_lsb(encode_lsb([xi << 16], 48), encode_lsb([yi], 48))
            sign = -1.0 if (x < 0) ^ (y < 0) else 1.0
            return sign * (decode_lsb(q)[0] / SCALE)
        if op == "sqrt":
            # sqrt(xi << 16) in 48-bit neural sqrt
            r = self.neural_sqrt([xi << 16], bits=48)[0]
            return r / SCALE
        raise ValueError(f"Unsupported fixed-point op: {op}")

    @torch.no_grad()
    def neural_sci(self, func_name: str, values: list[float]) -> list[float]:
        """Compute sin, cos, exp, ln on Q4.12 binary inputs via learned NeuralSciNet."""
        op_map = {"sin": 0, "cos": 1, "exp": 2, "ln": 3}
        op_id = op_map[func_name]
        op_bits = [float((op_id >> 1) & 1), float(op_id & 1)]
        rows = [float_to_q4_12_bits(v) + op_bits for v in values]
        X = torch.tensor(rows, dtype=torch.float32)
        pred_bits = self.sci.predict_bits(X).tolist()
        return [q4_12_bits_to_float(row) for row in pred_bits]

    # ---- Category 5: Neural Hamming(7,4) Error Correction ----
    @torch.no_grad()
    def neural_ecc_repair(self, corrupted_codewords: list[list[int]]) -> list[list[int]]:
        """Repair corrupted 7-bit Hamming codewords into clean 4-bit nibbles via NeuralHammingECCNet."""
        X = torch.tensor(corrupted_codewords, dtype=torch.float32)
        repaired = self.hamming.decode_bits(X).to(torch.int64).tolist()
        return repaired

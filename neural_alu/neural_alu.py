"""Neural ALU for 16-bit binary arithmetic (+, -, *, /) using learned bit-level neural cells."""

from __future__ import annotations

import torch
import torch.nn as nn


class NeuralBitAddSubCell(nn.Module):
    """Learned 1-bit full adder/subtractor cell: (a, b, carry_in, mode) -> (out_bit, carry_out).

    mode = 0 -> addition (a + b + carry_in)
    mode = 1 -> subtraction (a - b - borrow_in)
    """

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
        probs = torch.sigmoid(self.net(inp))
        bits = (probs >= 0.5).to(a.dtype)
        return bits[..., 0], bits[..., 1]


class NeuralMuxCell(nn.Module):
    """Learned 1-bit multiplexer cell: (cond, if_one, if_zero) -> selected_bit."""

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
        probs = torch.sigmoid(self.net(inp)).squeeze(-1)
        return (probs >= 0.5).to(cond.dtype)


class NeuralAndCell(nn.Module):
    """Learned 1-bit AND gate cell: (a, b) -> a AND b."""

    def __init__(self, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def forward_bits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        inp = torch.stack([a, b], dim=-1)
        probs = torch.sigmoid(self.net(inp)).squeeze(-1)
        return (probs >= 0.5).to(a.dtype)


class NeuralOpRouter(nn.Module):
    """Learned 2-bit operation decoder: (op_b1, op_b0) -> 4-way one-hot operation selector."""

    def __init__(self, hidden_dim: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward_logits(self, op_bits: torch.Tensor) -> torch.Tensor:
        return self.net(op_bits)

    def forward_onehot(self, op_bits: torch.Tensor) -> torch.Tensor:
        idx = self.net(op_bits).argmax(dim=-1)
        return torch.nn.functional.one_hot(idx, num_classes=4).to(op_bits.dtype)


class NeuralALU16(nn.Module):
    """Step-by-step Neural ALU executing 16-bit +, -, *, / purely with learned neural cells.

    Input X: (N, 34) float32 MSB-first [A(16), B(16), op(2)]
    Output:  (N, 33) int64   MSB-first [sign(1), magnitude(32)]
    """

    def __init__(self) -> None:
        super().__init__()
        self.addsub = NeuralBitAddSubCell(hidden_dim=32)
        self.mux = NeuralMuxCell(hidden_dim=24)
        self.and_gate = NeuralAndCell(hidden_dim=16)
        self.router = NeuralOpRouter(hidden_dim=24)

    def _ripple_addsub_lsb(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor, mode_val: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Run learned add/sub cell recurrently from LSB to MSB across width W."""
        batch, width = a_lsb.shape
        device = a_lsb.device
        dtype = a_lsb.dtype
        carry = torch.zeros(batch, device=device, dtype=dtype)
        mode = torch.full((batch,), mode_val, device=device, dtype=dtype)
        out_bits = []
        for i in range(width):
            bit_i, carry = self.addsub.forward_bits(a_lsb[:, i], b_lsb[:, i], carry, mode)
            out_bits.append(bit_i)
        return torch.stack(out_bits, dim=1), carry

    def _exec_add(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor) -> torch.Tensor:
        """16-bit neural addition -> (N, 33) MSB-first [sign=0, mag(32)]."""
        batch = a_lsb.shape[0]
        device, dtype = a_lsb.device, a_lsb.dtype
        sum16, carry = self._ripple_addsub_lsb(a_lsb, b_lsb, mode_val=0.0)
        zeros15 = torch.zeros((batch, 15), device=device, dtype=dtype)
        mag_lsb = torch.cat([sum16, carry.unsqueeze(1), zeros15], dim=1)  # 32 bits LSB
        sign = torch.zeros((batch, 1), device=device, dtype=dtype)
        return torch.cat([sign, torch.flip(mag_lsb, dims=[1])], dim=1)

    def _exec_sub(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor) -> torch.Tensor:
        """16-bit neural signed subtraction -> (N, 33) MSB-first [sign, mag(32)]."""
        batch = a_lsb.shape[0]
        device, dtype = a_lsb.device, a_lsb.dtype
        diff_ab, borrow_ab = self._ripple_addsub_lsb(a_lsb, b_lsb, mode_val=1.0)
        diff_ba, _ = self._ripple_addsub_lsb(b_lsb, a_lsb, mode_val=1.0)
        # Select diff_ba when borrow_ab == 1 (A < B), else diff_ab
        cond = borrow_ab.unsqueeze(1).expand_as(diff_ab)
        mag16_lsb = self.mux.forward_bits(cond, diff_ba, diff_ab)
        zeros16 = torch.zeros((batch, 16), device=device, dtype=dtype)
        mag_lsb = torch.cat([mag16_lsb, zeros16], dim=1)
        return torch.cat([borrow_ab.unsqueeze(1), torch.flip(mag_lsb, dims=[1])], dim=1)

    def _exec_mul(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor) -> torch.Tensor:
        """16-bit neural shift-and-add multiplication -> (N, 33) MSB-first [sign=0, mag(32)]."""
        batch = a_lsb.shape[0]
        device, dtype = a_lsb.device, a_lsb.dtype
        acc = torch.zeros((batch, 32), device=device, dtype=dtype)
        for i in range(16):
            bi = b_lsb[:, i : i + 1].expand(-1, 16)
            partial16 = self.and_gate.forward_bits(a_lsb, bi)
            # Shift partial product left by i into 32-bit vector (LSB-first)
            partial32 = torch.zeros((batch, 32), device=device, dtype=dtype)
            partial32[:, i : i + 16] = partial16
            acc, _ = self._ripple_addsub_lsb(acc, partial32, mode_val=0.0)
        sign = torch.zeros((batch, 1), device=device, dtype=dtype)
        return torch.cat([sign, torch.flip(acc, dims=[1])], dim=1)

    def _exec_div(self, a_lsb: torch.Tensor, b_lsb: torch.Tensor) -> torch.Tensor:
        """16-bit neural restoring binary long division -> (N, 33) MSB-first [sign=0, mag(32)]."""
        batch = a_lsb.shape[0]
        device, dtype = a_lsb.device, a_lsb.dtype
        zero1 = torch.zeros((batch, 1), device=device, dtype=dtype)
        one1 = torch.ones((batch,), device=device, dtype=dtype)
        zero_vec = torch.zeros((batch,), device=device, dtype=dtype)

        b17_lsb = torch.cat([b_lsb, zero1], dim=1)  # 17-bit divisor (LSB-first)
        rem = torch.zeros((batch, 17), device=device, dtype=dtype)
        quot_bits = [None] * 16

        for pos in range(15, -1, -1):
            # Shift remainder left by 1 and insert a_lsb[:, pos] at LSB
            rem = torch.cat([a_lsb[:, pos : pos + 1], rem[:, :16]], dim=1)
            trial, borrow = self._ripple_addsub_lsb(rem, b17_lsb, mode_val=1.0)
            cond = borrow.unsqueeze(1).expand_as(rem)
            rem = self.mux.forward_bits(cond, rem, trial)
            # q_bit = 0 if borrow == 1 else 1
            quot_bits[pos] = self.mux.forward_bits(borrow, zero_vec, one1)

        quot16_lsb = torch.stack(quot_bits, dim=1)
        zeros16 = torch.zeros((batch, 16), device=device, dtype=dtype)
        mag_lsb = torch.cat([quot16_lsb, zeros16], dim=1)
        sign = torch.zeros((batch, 1), device=device, dtype=dtype)
        return torch.cat([sign, torch.flip(mag_lsb, dims=[1])], dim=1)

    @torch.no_grad()
    def predict_bits(self, x: torch.Tensor) -> torch.Tensor:
        """Execute full 16-bit neural ALU on batch X (N, 34) -> predicted bits (N, 33) int64."""
        a_msb = x[:, :16]
        b_msb = x[:, 16:32]
        op_bits = x[:, 32:34]

        a_lsb = torch.flip(a_msb, dims=[1])
        b_lsb = torch.flip(b_msb, dims=[1])

        gates = self.router.forward_onehot(op_bits)  # (N, 4)

        out = torch.zeros((x.shape[0], 33), device=x.device, dtype=x.dtype)
        # Only run each ALU circuit on the samples routed to it (fast & exact)
        for op_id, fn in enumerate([self._exec_add, self._exec_sub, self._exec_mul, self._exec_div]):
            mask = gates[:, op_id] > 0.5
            if mask.any():
                out[mask] = fn(a_lsb[mask], b_lsb[mask])

        return out.to(torch.int64)

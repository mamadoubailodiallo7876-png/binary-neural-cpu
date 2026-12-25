"""PyTorch neural network architecture for 16-bit binary arithmetic."""

from __future__ import annotations

import torch
import torch.nn as nn

from dataset16 import INPUT_BITS, OUTPUT_BITS


class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block with GELU activation."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class BinaryArithmeticNet16(nn.Module):
    """Neural network mapping 34 binary input bits (16+16+2) to 33 binary output logits (1+32)."""

    def __init__(self, hidden_dim: int = 512, num_blocks: int = 5, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.in_proj = nn.Linear(INPUT_BITS, hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, OUTPUT_BITS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        h = self.out_norm(h)
        return self.out_proj(h)

    @torch.no_grad()
    def predict_bits(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return (torch.sigmoid(logits) >= 0.5).to(torch.int64)

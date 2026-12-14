"""
PV-side calibration: a per-head dense INVERTIBLE matrix M on V's head_dim.

    O = P @ V = P @ (V @ M) @ M^-1 = (P @ V')  @ M^-1
    V' = V @ M           (quantized in place of V)
    O  = O_tilde @ M^-1  (M^-1 stays high precision; at deploy fold into W_o)

M is a *general* invertible matrix (NOT constrained orthogonal). It is
initialized to identity (start = no transform) and inverted with
``torch.linalg.inv`` (differentiable). A light anti-singular regularizer keeps
it well-conditioned without forcing orthogonality.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DenseInvertibleTransform(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, init: str = "identity"):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        eye = torch.eye(head_dim).unsqueeze(0).repeat(num_heads, 1, 1)
        if init == "identity":
            M = eye.clone()
        elif init == "noisy_identity":
            M = eye + 0.01 * torch.randn(num_heads, head_dim, head_dim)
        else:
            raise ValueError(f"unknown init: {init}")
        self.M = nn.Parameter(M)  # [H, D, D]

    def inverse(self) -> torch.Tensor:
        return torch.linalg.inv(self.M)

    def apply_v(self, v: torch.Tensor) -> torch.Tensor:
        """V @ M, v: [B, H, S, D] -> [B, H, S, D]."""
        return torch.einsum("bhsd,hde->bhse", v, self.M)

    def apply_inv(self, o: torch.Tensor, m_inv: torch.Tensor | None = None) -> torch.Tensor:
        """O_tilde @ M^-1, o: [B, H, S, D] -> [B, H, S, D]."""
        if m_inv is None:
            m_inv = self.inverse()
        return torch.einsum("bhsd,hde->bhse", o, m_inv)

    def reg_loss(self, w_inv: float = 1.0, w_fwd: float = 0.0) -> torch.Tensor:
        """Anti-singular regularizer. ``||M^-1||_F^2`` blows up as M -> singular,
        so penalizing it keeps M invertible/well-conditioned. Optionally also
        penalize ``||M||_F^2``. Does NOT push M toward orthogonal."""
        m_inv = self.inverse()
        loss = w_inv * m_inv.pow(2).mean()
        if w_fwd:
            loss = loss + w_fwd * self.M.pow(2).mean()
        return loss

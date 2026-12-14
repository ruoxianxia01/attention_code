"""
Trainable calibration parameters for one attention module.

QK side: per-head, per-pair 2x2 matrix [[a, -b], [b, a]].
  - Q transform: M @ x  (scale + rotate)
  - K transform: M^{-T} @ x = M / (a^2 + b^2)  (inverse scale + same rotate)
  - Mathematically equivalent to exp(alpha)*R(phi), but numerically stabler.
  - Initialized to a=1, b=0 (identity).

PV side: per-head [D, D] dense invertible matrix M.
  - V' = V @ M, O = O' @ M^{-1}

Fixed: pair_perm (computed from activation statistics, shared across heads).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .vmatrix import DenseInvertibleTransform


class AttnCalibParams(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, m_init: str = "identity"):
        super().__init__()
        assert head_dim % 2 == 0
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_pairs = head_dim // 2

        # QK side: [H, P, 2] where [:,;,0]=a, [:,:,1]=b; init a=1, b=0
        ab = torch.zeros(num_heads, self.num_pairs, 2)
        ab[..., 0] = 1.0
        self.ab = nn.Parameter(ab)

        # fixed pair permutation (shared across heads)
        self.register_buffer("pair_perm", torch.arange(self.num_pairs))

        # PV side
        self.vtransform = DenseInvertibleTransform(num_heads, head_dim, init=m_init)

    def set_pair_perm(self, perm: torch.Tensor) -> None:
        assert perm.numel() == self.num_pairs
        self.pair_perm = perm.to(device=self.pair_perm.device, dtype=torch.long)

    def ab_reg(self) -> torch.Tensor:
        """Regularizer: penalize deviation from identity (a=1, b=0)."""
        return ((self.ab[..., 0] - 1) ** 2).mean() + (self.ab[..., 1] ** 2).mean()

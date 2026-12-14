"""
RoPE-pair-level transforms for NVFP4-friendly QK calibration.

Two conventions for pairing head-dim channels into RoPE pairs:

  **Interleaved** (Wan, GPT-NeoX): pair ``i`` = channels ``2i, 2i+1``.
    Use: ``to_pairs`` / ``from_pairs`` / ``apply_pair_permutation`` / ``apply_ab_q`` / ``apply_ab_k``

  **Half** (Qwen3, LLaMA, rotate_half): pair ``i`` = channels ``i, i + d/2``.
    Use: ``to_pairs_half`` / ``from_pairs_half`` / ``apply_pair_perm_half`` / ``apply_ab_q_half`` / ``apply_ab_k_half``

Per-pair 2x2 matrix [[a, -b], [b, a]] (scale + rotation):
  - Q side: M @ x
  - K side: M^{-T} @ x = M / (a^2 + b^2)

These preserve post-RoPE QK scores exactly, provided the RoPE frequency table
is permuted with the SAME ``pair_perm``.
"""

from __future__ import annotations

import torch


def to_pairs(x: torch.Tensor) -> torch.Tensor:
    """[..., d] -> [..., d/2, 2]."""
    return x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)


def from_pairs(xp: torch.Tensor) -> torch.Tensor:
    """[..., d/2, 2] -> [..., d]."""
    return xp.reshape(*xp.shape[:-2], xp.shape[-2] * xp.shape[-1])


def apply_pair_permutation(x: torch.Tensor, pair_perm: torch.Tensor) -> torch.Tensor:
    """Reorder RoPE pairs of ``x`` by ``pair_perm`` (gather semantics).

    x: [..., d], pair_perm: [d/2] LongTensor.
    """
    pair_perm = pair_perm.to(device=x.device, dtype=torch.long)
    xp = to_pairs(x)
    xp = xp.index_select(-2, pair_perm)
    return from_pairs(xp)


def apply_ab_q(x: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Q-side per-pair transform: [[a, -b], [b, a]] @ [x0, x1]^T.

    x: [B, L, H, D] or [B, H, L, D].
    ab: [H, P, 2] where ab[:,:,0]=a, ab[:,:,1]=b.
    """
    xp = to_pairs(x)
    x0, x1 = xp[..., 0], xp[..., 1]

    a = ab[..., 0]
    b = ab[..., 1]

    r0 = a * x0 - b * x1
    r1 = b * x0 + a * x1
    return from_pairs(torch.stack([r0, r1], dim=-1))


def apply_ab_k(x: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """K-side per-pair transform: [[a, -b], [b, a]]^{-T} / (a^2+b^2) @ [x0, x1]^T.

    Since M = [[a,-b],[b,a]], M^{-T} = M / det(M) = M / (a^2+b^2).

    x: [B, L, H, D] or [B, H, L, D].
    ab: [H, P, 2] where ab[:,:,0]=a, ab[:,:,1]=b.
    """
    xp = to_pairs(x)
    x0, x1 = xp[..., 0], xp[..., 1]

    a = ab[..., 0]
    b = ab[..., 1]
    den = (a * a + b * b).clamp_min(1e-6)

    r0 = (a * x0 - b * x1) / den
    r1 = (b * x0 + a * x1) / den
    return from_pairs(torch.stack([r0, r1], dim=-1))


# ---------------------------------------------------------------------------
# Half convention (Qwen3, LLaMA, rotate_half): pair i = channels (i, i+d/2)
# ---------------------------------------------------------------------------

def to_pairs_half(x: torch.Tensor) -> torch.Tensor:
    """[..., d] -> [..., d/2, 2] using rotate_half convention."""
    half = x.shape[-1] // 2
    return torch.stack([x[..., :half], x[..., half:]], dim=-1)


def from_pairs_half(xp: torch.Tensor) -> torch.Tensor:
    """[..., d/2, 2] -> [..., d] using rotate_half convention."""
    return torch.cat([xp[..., 0], xp[..., 1]], dim=-1)


def apply_pair_perm_half(x: torch.Tensor, pair_perm: torch.Tensor) -> torch.Tensor:
    """Reorder RoPE pairs using rotate_half convention.

    x: [..., d], pair_perm: [d/2] LongTensor.
    """
    pair_perm = pair_perm.to(device=x.device, dtype=torch.long)
    xp = to_pairs_half(x)
    xp = xp.index_select(-2, pair_perm)
    return from_pairs_half(xp)


def apply_ab_q_half(x: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Q-side per-pair transform using rotate_half convention.

    x: [B, L, H, D] or [B, H, L, D].
    ab: [H, P, 2] where ab[:,:,0]=a, ab[:,:,1]=b.
    """
    xp = to_pairs_half(x)
    x0, x1 = xp[..., 0], xp[..., 1]
    a = ab[..., 0]
    b = ab[..., 1]
    r0 = a * x0 - b * x1
    r1 = b * x0 + a * x1
    return from_pairs_half(torch.stack([r0, r1], dim=-1))


def apply_ab_k_half(x: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """K-side per-pair transform using rotate_half convention.

    x: [B, L, H, D] or [B, H, L, D].
    ab: [H, P, 2] where ab[:,:,0]=a, ab[:,:,1]=b.
    """
    xp = to_pairs_half(x)
    x0, x1 = xp[..., 0], xp[..., 1]
    a = ab[..., 0]
    b = ab[..., 1]
    den = (a * a + b * b).clamp_min(1e-6)
    r0 = (a * x0 - b * x1) / den
    r1 = (b * x0 + a * x1) / den
    return from_pairs_half(torch.stack([r0, r1], dim=-1))

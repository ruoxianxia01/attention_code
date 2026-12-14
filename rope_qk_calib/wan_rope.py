"""
Wan2.1 3D RoPE reference implementation.

Faithful reimplementation of Wan2.1's 3D (t/h/w) RoPE from
``Wan2.1/wan/modules/model.py``. Does not import Wan2.1.

Key integration rule: when Q/K pairs are permuted by ``pair_perm``, the
assembled per-position complex freqs must be gathered along the pair dim
by the SAME permutation.
"""

from __future__ import annotations

from typing import Optional

import torch


def rope_params(max_seq_len: int, dim: int, theta: float = 10000.0,
                device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Complex RoPE table [max_seq_len, dim/2]."""
    idx = torch.arange(0, dim, 2, device=device, dtype=dtype) / dim
    freqs = torch.outer(
        torch.arange(max_seq_len, device=device, dtype=dtype),
        1.0 / torch.pow(torch.tensor(theta, device=device, dtype=dtype), idx),
    )
    return torch.polar(torch.ones_like(freqs), freqs)


def build_wan_freqs(head_dim: int, max_seq_len: int = 1024, theta: float = 10000.0,
                    device=None) -> torch.Tensor:
    """Assemble Wan's concatenated t/h/w freqs table, shape [max_seq_len, head_dim/2]."""
    d = head_dim
    return torch.cat([
        rope_params(max_seq_len, d - 4 * (d // 6), theta, device),
        rope_params(max_seq_len, 2 * (d // 6), theta, device),
        rope_params(max_seq_len, 2 * (d // 6), theta, device),
    ], dim=1)


def wan_rope_apply(x: torch.Tensor, grid, freqs: torch.Tensor,
                   pair_perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Apply Wan 3D RoPE to ``x`` [B, S, N, D], S = f*h*w.

    If ``pair_perm`` is given, the assembled per-position freqs are gathered
    along the pair dim by it.
    """
    B, S, N, D = x.shape
    c = D // 2
    f, h, w = grid
    assert f * h * w == S, f"grid {grid} does not match seq {S}"

    sp = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freqs_i = torch.cat([
        sp[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        sp[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        sp[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(S, 1, c)

    if pair_perm is not None:
        freqs_i = freqs_i[..., pair_perm.to(freqs_i.device)]

    x_c = torch.view_as_complex(x.float().reshape(B, S, N, c, 2).contiguous())
    x_c = x_c * freqs_i
    return torch.view_as_real(x_c).reshape(B, S, N, D).to(x.dtype)

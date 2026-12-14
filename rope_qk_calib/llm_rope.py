"""Standard 1D RoPE for LLMs (Qwen3, LLaMA, etc.).

Uses the 'rotate_half' convention (pair first-half with second-half dims),
matching the HuggingFace transformers implementation.
"""

from __future__ import annotations

from typing import Optional

import torch


def build_llm_freqs(head_dim: int, max_seq_len: int = 4096,
                    theta: float = 1e6, device=None) -> torch.Tensor:
    """Build cos/sin RoPE tables.

    Returns (cos, sin) each of shape [max_seq_len, head_dim].
    """
    half = head_dim // 2
    inv_freq = 1.0 / torch.pow(
        torch.tensor(theta, device=device, dtype=torch.float32),
        torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim,
    )
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [max_seq_len, half]
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def llm_rope_apply(x: torch.Tensor, freqs,
                   pair_perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Apply 1D RoPE to x [B, S, N, D] using rotate_half convention.

    freqs: (cos, sin) tuple from build_llm_freqs.
    pair_perm: if given, permutes the half-dim frequencies.
    """
    B, S, N, D = x.shape
    half = D // 2
    cos_table, sin_table = freqs
    cos = cos_table[:S]  # [S, half]
    sin = sin_table[:S]  # [S, half]
    if pair_perm is not None:
        cos = cos[:, pair_perm.to(cos.device)]
        sin = sin[:, pair_perm.to(sin.device)]
    # expand cos/sin to full head_dim: [cos, cos] for both halves
    cos = torch.cat([cos, cos], dim=-1).view(S, 1, D)  # [S, 1, D]
    sin = torch.cat([sin, sin], dim=-1).view(S, 1, D)  # [S, 1, D]
    out = x.float() * cos + _rotate_half(x.float()) * sin
    return out.to(x.dtype)

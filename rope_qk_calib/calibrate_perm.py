"""
Choosing the fixed RoPE-pair permutation ``P_pair`` from statistics.

The permutation reorders the ``d/2`` RoPE pairs so that each NVFP4 group of 16
head_dim elements (= 8 consecutive pairs) becomes easier to quantize. This is
the part the user wants to experiment with -- so the strategy is pluggable.

``P_pair`` is fixed (a buffer); only ``alpha`` / ``phi`` (and the V matrix) are
trained. The same permutation is shared by Q and K (and the RoPE freqs are
gathered by it), so it is also shared across heads here (Wan uses one freqs
table for all heads).
"""

from __future__ import annotations

import torch

from .pair_ops import to_pairs, to_pairs_half


def per_pair_stat(x: torch.Tensor, reduce: str = "amax") -> torch.Tensor:
    """Aggregate a per-pair magnitude statistic over all leading dims.

    ``x`` is ``[..., d]``; returns a 1-D tensor of length ``d/2``. For each pair
    we first take the max-abs over its 2 channels, then reduce over batch/seq/
    head dims with ``reduce`` in {"amax", "mean", "rms"}.
    """
    xp = to_pairs(x.float())              # [..., P, 2]
    pair_mag = xp.abs().amax(dim=-1)      # [..., P]
    dims = tuple(range(pair_mag.dim() - 1))
    if not dims:
        return pair_mag
    if reduce == "amax":
        return pair_mag.amax(dim=dims)
    if reduce == "mean":
        return pair_mag.mean(dim=dims)
    if reduce == "rms":
        return pair_mag.pow(2).mean(dim=dims).sqrt()
    raise ValueError(f"unknown reduce: {reduce}")


def per_pair_stat_half(x: torch.Tensor, reduce: str = "amax") -> torch.Tensor:
    """Same as per_pair_stat but using rotate_half convention."""
    xp = to_pairs_half(x.float())
    pair_mag = xp.abs().amax(dim=-1)
    dims = tuple(range(pair_mag.dim() - 1))
    if not dims:
        return pair_mag
    if reduce == "amax":
        return pair_mag.amax(dim=dims)
    if reduce == "mean":
        return pair_mag.mean(dim=dims)
    if reduce == "rms":
        return pair_mag.pow(2).mean(dim=dims).sqrt()
    raise ValueError(f"unknown reduce: {reduce}")


def combine_stats(*stats: torch.Tensor) -> torch.Tensor:
    """Combine several per-pair stats (e.g. Q and K) by elementwise max."""
    return torch.stack(list(stats), dim=0).amax(dim=0)


def compute_pair_permutation(
    stats: torch.Tensor, strategy: str = "sort_desc", group_pairs: int = 8
) -> torch.Tensor:
    """Return a gather permutation over pairs (length ``P``) given per-pair stats.

    Strategies (pluggable -- add more here):
      - "identity"  : no reordering (baseline).
      - "sort_desc" : sort pairs by descending magnitude (cluster similar
                      magnitudes together so a group is not dominated by one
                      outlier). Usually the best for per-group scaling.
      - "sort_asc"  : ascending sort.
      - "balanced"  : round-robin the magnitude-sorted pairs across groups so
                      each group gets a spread of magnitudes (for comparison).
    """
    P = stats.numel()
    if strategy == "identity":
        return torch.arange(P, device=stats.device)
    if strategy == "sort_desc":
        return torch.argsort(stats, descending=True)
    if strategy == "sort_asc":
        return torch.argsort(stats, descending=False)
    if strategy == "balanced":
        order = torch.argsort(stats, descending=True).tolist()
        n_groups = (P + group_pairs - 1) // group_pairs
        buckets = [[] for _ in range(n_groups)]
        for i, idx in enumerate(order):
            buckets[i % n_groups].append(idx)
        perm = [idx for b in buckets for idx in b]
        return torch.tensor(perm, device=stats.device, dtype=torch.long)
    raise ValueError(f"unknown strategy: {strategy}")


def group_amax_after_perm(stats: torch.Tensor, perm: torch.Tensor, group_pairs: int = 8):
    """Diagnostic: per-group max magnitude after applying ``perm`` (lower is
    generally better for quantization). Returns a 1-D tensor over groups."""
    s = stats[perm]
    P = s.numel()
    n_groups = (P + group_pairs - 1) // group_pairs
    pad = n_groups * group_pairs - P
    if pad:
        s = torch.cat([s, s.new_zeros(pad)])
    return s.view(n_groups, group_pairs).amax(dim=1)

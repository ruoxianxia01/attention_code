"""
RoPE-preserving QK calibration for NVFP4 attention.

Lightweight calibration scheme: freeze model weights, train small auxiliary
parameters (per-pair (a,b) matrix on QK + dense invertible matrix M on V)
that redistribute values to be more FP4-friendly. The actual FP4 fake
quantization is handled by FastVideo's attn_qat_train Triton kernel.

Core modules:
  AttnCalibParams               - trainable (a,b)/M + fixed pair_perm
  apply_pair_permutation        - reorder RoPE pairs
  apply_ab_q / apply_ab_k      - per-pair [[a,-b],[b,a]] transform on Q/K
  DenseInvertibleTransform      - per-head invertible matrix M on V
  per_pair_stat / compute_pair_permutation  - choose fixed pair_perm
  build_wan_freqs / wan_rope_apply          - Wan2.1 3D RoPE
  fuse_layer / fuse_v_proj / fuse_o_proj    - absorb params into weights
"""

from .pair_ops import (
    to_pairs,
    from_pairs,
    apply_pair_permutation,
    apply_ab_q,
    apply_ab_k,
    to_pairs_half,
    from_pairs_half,
    apply_pair_perm_half,
    apply_ab_q_half,
    apply_ab_k_half,
)
from .calibrate_perm import (
    per_pair_stat,
    per_pair_stat_half,
    combine_stats,
    compute_pair_permutation,
    group_amax_after_perm,
)
from .vmatrix import DenseInvertibleTransform
from .params import AttnCalibParams
from .wan_rope import (
    build_wan_freqs,
    wan_rope_apply,
)
from .llm_rope import (
    build_llm_freqs,
    llm_rope_apply,
)
from .fuse_weights import (
    ab_to_polar,
    build_perm_matrix,
    build_ab_matrix,
    build_qk_transform,
    fuse_qk_proj,
    fuse_proj_perm,
    fuse_bias_perm,
    fuse_norm_perm,
    fuse_norm_scale,
    fuse_v_proj,
    fuse_v_bias,
    fuse_o_proj,
    fuse_layer,
    compute_rope_phase,
    wan_rope_apply_fused,
    verify_qk_preservation,
    verify_vo_fusion,
    verify_full_fusion,
)

__all__ = [
    "to_pairs", "from_pairs",
    "apply_pair_permutation", "apply_ab_q", "apply_ab_k",
    "to_pairs_half", "from_pairs_half",
    "apply_pair_perm_half", "apply_ab_q_half", "apply_ab_k_half",
    "per_pair_stat", "per_pair_stat_half",
    "combine_stats", "compute_pair_permutation", "group_amax_after_perm",
    "DenseInvertibleTransform", "AttnCalibParams",
    "build_wan_freqs", "wan_rope_apply",
    "build_llm_freqs", "llm_rope_apply",
    "ab_to_polar", "build_perm_matrix", "build_ab_matrix", "build_qk_transform",
    "fuse_qk_proj", "fuse_proj_perm", "fuse_bias_perm", "fuse_norm_perm", "fuse_norm_scale",
    "fuse_v_proj", "fuse_v_bias", "fuse_o_proj", "fuse_layer",
    "compute_rope_phase", "wan_rope_apply_fused",
    "verify_qk_preservation", "verify_vo_fusion", "verify_full_fusion",
]

"""
Weight fusion: absorb calibration transforms into model projection weights.

After calibration, all learned parameters can be folded into existing model
components for zero-overhead inference:

  pair_perm        → fuse into W_q/W_k rows + norm gamma (RMS is perm-invariant)
  (a,b) scale r    → fuse into norm gamma  (Q: γ*r, K: γ/r)
  (a,b) rotation φ → fuse into RoPE as per-head phase offset
  V matrix M       → fuse into W_v: W_v_new[h] = M[h]^T @ W_v[h]
  O matrix M^{-1}  → fuse into W_o: W_o_new[:, h_cols] = W_o[:, h_cols] @ M[h]^{-T}

Key insight: the 2×2 per-pair matrix [[a,-b],[b,a]] in complex form is
z = a + bj = r·exp(jφ). In the RoPE+attention inner product:

  Q-side: z · q · exp(jθ) = r · q · exp(j(θ+φ))
  K-side: (z/|z|²) · k · exp(jθ) = (1/r) · k · exp(j(θ+φ))

  scale r   → absorbed into QK norm gamma (per-pair, per-head)
  rotation φ → absorbed into RoPE as phase offset (per-pair, per-head)

Without QK norm: entire perm+(a,b) fused into W_q/W_k directly.
"""

from __future__ import annotations

import torch


# ===================================================================
# Polar decomposition of (a,b)
# ===================================================================

def ab_to_polar(ab: torch.Tensor):
    """Decompose (a,b) matrix into scale and rotation.

    [[a,-b],[b,a]] = r · R(φ)  where r = √(a²+b²), φ = atan2(b,a).

    ab: [H, P, 2]
    Returns: (r, phi) each [H, P].
    """
    a, b = ab[..., 0], ab[..., 1]
    r = torch.sqrt(a * a + b * b).clamp_min(1e-8)
    phi = torch.atan2(b, a)
    return r, phi


# ===================================================================
# Building blocks: transform matrices
# ===================================================================

def build_perm_matrix(pair_perm: torch.Tensor, head_dim: int) -> torch.Tensor:
    """D×D permutation matrix from pair_perm [num_pairs].

    Semantics: x_out[2i:2i+2] = x_in[2*perm[i]:2*perm[i]+2].
    """
    D = head_dim
    P = pair_perm.long()
    mat = torch.zeros(D, D)
    idx = torch.arange(len(P))
    mat[2 * idx, 2 * P] = 1.0
    mat[2 * idx + 1, 2 * P + 1] = 1.0
    return mat


def build_ab_matrix(ab: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Block-diagonal D×D matrices from ab [H, P, 2].

    Each 2×2 block: [[a, -b], [b, a]].
    If inverse=True: blocks are [[a, -b], [b, a]] / (a²+b²)  (K-side).

    Returns: [H, D, D].
    """
    H, P, _ = ab.shape
    D = P * 2
    a, b = ab[..., 0].clone(), ab[..., 1].clone()

    if inverse:
        den = (a * a + b * b).clamp_min(1e-6)
        a = a / den
        b = b / den

    mat = torch.zeros(H, D, D, dtype=ab.dtype, device=ab.device)
    idx = torch.arange(P, device=ab.device)
    mat[:, 2 * idx, 2 * idx] = a
    mat[:, 2 * idx, 2 * idx + 1] = -b
    mat[:, 2 * idx + 1, 2 * idx] = b
    mat[:, 2 * idx + 1, 2 * idx + 1] = a
    return mat


def build_qk_transform(ab: torch.Tensor, pair_perm: torch.Tensor):
    """Complete per-head D×D transforms for Q and K.

    T_q = T_ab_q @ P   (Q-side)
    T_k = T_ab_k @ P   (K-side: inverse scale)

    Returns: (T_q, T_k), each [H, D, D].
    """
    D = ab.shape[1] * 2
    P = build_perm_matrix(pair_perm, D).to(dtype=ab.dtype, device=ab.device)
    T_q = build_ab_matrix(ab, inverse=False) @ P
    T_k = build_ab_matrix(ab, inverse=True) @ P
    return T_q, T_k


# ===================================================================
# Projection weight fusion
# ===================================================================

def fuse_qk_proj(weight: torch.Tensor, transform: torch.Tensor,
                 num_heads: int) -> torch.Tensor:
    """Fuse complete QK transform into projection weight (no-QK-norm case).

    q = x @ W.T  →  q_new = T @ q = x @ (T @ W).T
    W_new[h] = T[h] @ W[h]

    weight:    [H*D, model_dim]
    transform: [H, D, D]
    Returns:   [H*D, model_dim]
    """
    H = num_heads
    D = weight.shape[0] // H
    W = weight.float().view(H, D, -1)
    T = transform.float()
    W_new = torch.bmm(T, W)
    return W_new.reshape_as(weight).to(weight.dtype)


def fuse_proj_perm(weight: torch.Tensor, pair_perm: torch.Tensor,
                   num_heads: int) -> torch.Tensor:
    """Fuse pair permutation into projection weight rows (per head).

    Reorders output dimensions so that after projection, pairs are
    already in the permuted order. QK norm (RMS) is invariant to this.

    weight:    [H*D, model_dim]
    pair_perm: [num_pairs]
    Returns:   [H*D, model_dim]
    """
    P = pair_perm.long()
    H = num_heads
    model_dim = weight.shape[1]
    W = weight.view(H, -1, 2, model_dim)       # [H, num_pairs, 2, model_dim]
    W_new = W[:, P, :, :]                       # gather pairs by perm
    return W_new.reshape_as(weight).contiguous()


def fuse_bias_perm(bias: torch.Tensor, pair_perm: torch.Tensor,
                   num_heads: int) -> torch.Tensor:
    """Fuse pair permutation into projection bias.

    bias:      [H*D]
    pair_perm: [num_pairs]
    Returns:   [H*D]
    """
    P = pair_perm.long()
    H = num_heads
    b = bias.view(H, -1, 2)                    # [H, num_pairs, 2]
    return b[:, P, :].reshape_as(bias).contiguous()


def fuse_norm_perm(gamma: torch.Tensor, pair_perm: torch.Tensor,
                   num_heads: int) -> torch.Tensor:
    """Fuse pair permutation into RMSNorm weight (gamma).

    gamma:     [H*D] (full-dim norm) or [D] (per-head norm)
    pair_perm: [num_pairs]
    Returns:   permuted gamma, same shape.
    """
    P = pair_perm.long()
    D = len(P) * 2

    if gamma.shape[0] == D:
        g = gamma.view(-1, 2)
        return g[P].reshape_as(gamma)
    else:
        H = num_heads
        g = gamma.view(H, -1, 2)
        return g[:, P, :].reshape_as(gamma)


def fuse_norm_scale(gamma: torch.Tensor, ab: torch.Tensor,
                    num_heads: int, side: str = "q") -> torch.Tensor:
    """Absorb (a,b) scale factor r into QK norm gamma.

    r = √(a²+b²) per head per pair.
    Q-side: γ_new[h,2i:2i+2] = γ[h,2i:2i+2] * r[h,i]
    K-side: γ_new[h,2i:2i+2] = γ[h,2i:2i+2] / r[h,i]

    gamma: [H*D]
    ab:    [H, P, 2]
    Returns: scaled gamma [H*D].
    """
    r, _ = ab_to_polar(ab)
    if side == "k":
        r = 1.0 / r
    r_expand = r.unsqueeze(-1).expand(-1, -1, 2).reshape(-1)
    return (gamma.float() * r_expand.to(gamma.device).float()).to(gamma.dtype)


def fuse_v_proj(weight: torch.Tensor, M: torch.Tensor,
                num_heads: int) -> torch.Tensor:
    """Fuse V matrix M into V projection weight.

    v = x @ W_v.T,  v' = v @ M  ⟹  v' = x @ (M^T @ W_v).T
    W_v_new[h] = M[h]^T @ W_v[h]

    weight: [H*D, model_dim]
    M:      [H, D, D]
    Returns: [H*D, model_dim]
    """
    H = num_heads
    D = weight.shape[0] // H
    W = weight.float().view(H, D, -1)
    Mt = M.float().transpose(1, 2)
    W_new = torch.bmm(Mt, W)
    return W_new.reshape_as(weight).to(weight.dtype)


def fuse_v_bias(bias: torch.Tensor, M: torch.Tensor,
                num_heads: int) -> torch.Tensor:
    """Fuse V matrix M into V projection bias.

    v = x @ W_v.T + b,  v' = v @ M  ⟹  b_new[h] = b[h] @ M[h]

    bias: [H*D]
    M:    [H, D, D]
    Returns: [H*D]
    """
    H = num_heads
    D = bias.shape[0] // H
    b = bias.float().view(H, 1, D)             # [H, 1, D]
    b_new = torch.bmm(b, M.float()).squeeze(1)  # [H, D]
    return b_new.reshape_as(bias).to(bias.dtype)


def fuse_o_proj(weight: torch.Tensor, M: torch.Tensor,
                num_heads: int) -> torch.Tensor:
    """Fuse V inverse M^{-1} into O projection weight.

    o = o_tilde @ M^{-1},  out = o @ W_o.T
    ⟹ out = o_tilde @ (W_o @ M^{-T}).T
    W_o_new[:, h_cols] = W_o[:, h_cols] @ inv(M[h])^T

    weight: [model_dim, H*D]
    M:      [H, D, D]
    Returns: [model_dim, H*D]
    """
    H = num_heads
    model_dim, HD = weight.shape
    D = HD // H
    M_inv_T = torch.linalg.inv(M.float()).transpose(1, 2)  # [H, D, D]
    W = weight.float().view(model_dim, H, D)
    W_new = torch.einsum("mhd,hde->mhe", W, M_inv_T)
    return W_new.reshape_as(weight).to(weight.dtype)


# ===================================================================
# RoPE phase fusion
# ===================================================================

def compute_rope_phase(ab: torch.Tensor) -> torch.Tensor:
    """Extract per-head, per-pair RoPE phase offset from (a,b).

    φ = atan2(b, a): the rotation component of [[a,-b],[b,a]].

    ab: [H, P, 2]
    Returns: phi [H, P]  (radians)
    """
    _, phi = ab_to_polar(ab)
    return phi


def wan_rope_apply_fused(x: torch.Tensor, grid, freqs: torch.Tensor,
                         pair_perm: torch.Tensor,
                         rope_phase: torch.Tensor) -> torch.Tensor:
    """Apply Wan 3D RoPE with pair_perm and per-head phase offset fused in.

    Replaces the separate pair_perm + (a,b) transform + wan_rope_apply
    with a single operation: multiply by freqs[perm] * exp(j·φ).

    x:          [B, S, N, D]
    grid:       (f, h, w)
    freqs:      complex [max_seq_len, P]
    pair_perm:  [P]
    rope_phase: [N, P] per-head per-pair phase offset (from compute_rope_phase)
    Returns:    [B, S, N, D]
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
    ], dim=-1).reshape(S, 1, c)                   # [S, 1, P]

    freqs_i = freqs_i[..., pair_perm.long()]       # [S, 1, P] permuted

    phase = torch.polar(
        torch.ones_like(rope_phase), rope_phase,
    )                                              # [N, P] complex
    freqs_i = freqs_i * phase.unsqueeze(0)         # [S, N, P]

    x_c = torch.view_as_complex(
        x.float().reshape(B, S, N, c, 2).contiguous())
    x_c = x_c * freqs_i
    return torch.view_as_real(x_c).reshape(B, S, N, D).to(x.dtype)


# ===================================================================
# High-level per-layer fusion
# ===================================================================

def fuse_layer(params: dict, q_weight: torch.Tensor, k_weight: torch.Tensor,
               v_weight: torch.Tensor, o_weight: torch.Tensor,
               num_heads: int, norm_q_weight=None, norm_k_weight=None,
               q_bias=None, k_bias=None, v_bias=None, o_bias=None):
    """Fuse all calibration transforms for one attention layer.

    With QK norm (norm_q/k_weight provided):
      pair_perm    → W_q/W_k rows + bias + norm gamma
      (a,b) scale  → norm gamma (Q: ×r, K: ×1/r)
      (a,b) rotate → RoPE phase offset (stored as 'rope_phase')
      All three are zero-cost at inference.

    Without QK norm:
      pair_perm + (a,b) → fused entirely into W_q/W_k + bias

    V/O: M → W_v + bias_v, M^{-1} → W_o (bias_o unchanged)

    Args:
        params: dict with 'ab' [H,P,2], 'perm' [P], 'vmat_M' [H,D,D]
        q/k/v/o_weight: nn.Linear.weight tensors [H*D, model_dim]
        num_heads: number of attention heads
        norm_q/k_weight: RMSNorm.weight [H*D] if QK norm present
        q/k/v/o_bias: nn.Linear.bias tensors [H*D] or [model_dim], optional

    Returns dict with fused weights/biases/norm, plus:
        'pair_perm': for RoPE frequency permutation
        'rope_phase': [H, P] for RoPE phase offset
    """
    ab = params["ab"]
    perm = params["perm"]
    M = params["vmat_M"]

    result = {
        "v_weight": fuse_v_proj(v_weight, M, num_heads),
        "o_weight": fuse_o_proj(o_weight, M, num_heads),
        "pair_perm": perm,
        "rope_phase": compute_rope_phase(ab),
    }

    if v_bias is not None:
        result["v_bias"] = fuse_v_bias(v_bias, M, num_heads)
    if o_bias is not None:
        result["o_bias"] = o_bias  # unchanged

    if norm_q_weight is not None:
        result["q_weight"] = fuse_proj_perm(q_weight, perm, num_heads)
        result["k_weight"] = fuse_proj_perm(k_weight, perm, num_heads)
        gq = fuse_norm_perm(norm_q_weight, perm, num_heads)
        gk = fuse_norm_perm(norm_k_weight, perm, num_heads)
        result["norm_q_weight"] = fuse_norm_scale(gq, ab, num_heads, side="q")
        result["norm_k_weight"] = fuse_norm_scale(gk, ab, num_heads, side="k")
        if q_bias is not None:
            result["q_bias"] = fuse_bias_perm(q_bias, perm, num_heads)
        if k_bias is not None:
            result["k_bias"] = fuse_bias_perm(k_bias, perm, num_heads)
    else:
        T_q, T_k = build_qk_transform(ab, perm)
        result["q_weight"] = fuse_qk_proj(q_weight, T_q, num_heads)
        result["k_weight"] = fuse_qk_proj(k_weight, T_k, num_heads)
        if q_bias is not None:
            result["q_bias"] = fuse_qk_proj(
                q_bias.unsqueeze(1), T_q, num_heads).squeeze(1)
        if k_bias is not None:
            result["k_bias"] = fuse_qk_proj(
                k_bias.unsqueeze(1), T_k, num_heads).squeeze(1)

    return result


# ===================================================================
# Verification
# ===================================================================

def verify_qk_preservation(ab: torch.Tensor, pair_perm: torch.Tensor,
                           seq_len: int = 32) -> float:
    """Verify that (a,b) + perm transforms preserve Q@K^T scores.

    Returns max absolute difference (should be ~0).
    """
    H, P, _ = ab.shape
    D = P * 2
    q = torch.randn(1, seq_len, H, D, dtype=torch.float64)
    k = torch.randn(1, seq_len, H, D, dtype=torch.float64)
    ab_d = ab.double()

    from .pair_ops import apply_pair_permutation, apply_ab_q, apply_ab_k

    ab_bc = ab_d.view(1, 1, H, P, 2)
    qt = apply_ab_q(apply_pair_permutation(q, pair_perm), ab_bc)
    kt = apply_ab_k(apply_pair_permutation(k, pair_perm), ab_bc)

    score_orig = torch.einsum("bshd,bthd->bhst", q, k)
    score_xform = torch.einsum("bshd,bthd->bhst", qt, kt)
    return (score_orig - score_xform).abs().max().item()


def verify_vo_fusion(M: torch.Tensor, v_weight: torch.Tensor,
                     o_weight: torch.Tensor, num_heads: int,
                     seq_len: int = 32) -> float:
    """Verify that V/O fusion produces identical final output.

    Returns max absolute difference (should be ~0 up to float precision).
    """
    H = num_heads
    D = M.shape[1]
    model_dim = v_weight.shape[1]

    x = torch.randn(1, seq_len, model_dim, dtype=torch.float32)

    v_orig = (x @ v_weight.float().T).view(1, seq_len, H, D)
    v_transformed = torch.einsum("bshd,hde->bshe", v_orig, M.float())

    v_fused = fuse_v_proj(v_weight, M, H)
    v_direct = (x @ v_fused.float().T).view(1, seq_len, H, D)

    v_diff = (v_transformed - v_direct).abs().max().item()

    o_tilde = torch.randn(1, seq_len, H, D, dtype=torch.float32)
    M_inv = torch.linalg.inv(M.float())
    o_detransformed = torch.einsum("bshd,hde->bshe", o_tilde, M_inv)
    out_orig = o_detransformed.reshape(1, seq_len, -1) @ o_weight.float().T

    o_fused = fuse_o_proj(o_weight, M, H)
    out_direct = o_tilde.reshape(1, seq_len, -1) @ o_fused.float().T

    o_diff = (out_orig - out_direct).abs().max().item()
    return max(v_diff, o_diff)


def verify_full_fusion(ab: torch.Tensor, pair_perm: torch.Tensor,
                       q_weight: torch.Tensor, norm_q_gamma: torch.Tensor,
                       num_heads: int, grid=(4, 4, 4),
                       seq_len: int = None) -> float:
    """End-to-end verification: original pipeline vs fully-fused pipeline.

    Original:  q_raw → norm(γ) → pair_perm → (a,b) → RoPE(freqs, perm)
    Fused:     q_raw' → norm(γ') → RoPE_fused(freqs, perm, φ)

    Returns max absolute difference of the final RoPE'd output.
    """
    from .wan_rope import build_wan_freqs, wan_rope_apply
    from .pair_ops import apply_pair_permutation, apply_ab_q

    H = num_heads
    P = ab.shape[1]
    D = P * 2
    f, h, w = grid
    S = f * h * w if seq_len is None else seq_len
    if seq_len is None:
        seq_len = S
    model_dim = q_weight.shape[1]

    freqs = build_wan_freqs(D, max(f, h, w) + 1)
    x = torch.randn(1, seq_len, model_dim, dtype=torch.float32)

    # --- Original pipeline ---
    q_raw = (x @ q_weight.float().T).view(1, seq_len, H, D)
    rms = q_raw.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
    q_normed = q_raw * rms * norm_q_gamma.float().view(1, 1, H, D)
    q_perm = apply_pair_permutation(q_normed, pair_perm)
    ab_bc = ab.float().view(1, 1, H, P, 2)
    q_ab = apply_ab_q(q_perm, ab_bc)
    q_orig = wan_rope_apply(q_ab, grid, freqs, pair_perm)

    # --- Fused pipeline ---
    q_w_fused = fuse_proj_perm(q_weight, pair_perm, H)
    gq = fuse_norm_perm(norm_q_gamma, pair_perm, H)
    gq = fuse_norm_scale(gq, ab, H, side="q")
    phi = compute_rope_phase(ab)

    q_raw2 = (x @ q_w_fused.float().T).view(1, seq_len, H, D)
    rms2 = q_raw2.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
    q_normed2 = q_raw2 * rms2 * gq.float().view(1, 1, H, D)
    q_fused = wan_rope_apply_fused(q_normed2, grid, freqs, pair_perm, phi)

    return (q_orig - q_fused).abs().max().item()

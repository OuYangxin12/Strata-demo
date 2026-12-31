"""Pure PyTorch reference implementations of all Strata-Edu core operators.

These serve two roles:
1. Production CPU execution path (used both on CPU-only dev machines and inside
   the Ryzen 9 9950X concurrent CPU-miss expert pool).
2. Ground-truth mathematical oracle for verifying Triton GPU kernel parity on RTX 4090D.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F

from strata_edu.quant.q4 import (
    DEFAULT_GROUP_SIZE,
    ExpertBlobLayout,
    dequantize_q4_0,
    unpack_expert_blob_views,
)


def rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dimension."""
    x_f32 = x.to(torch.float32)
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * rstd * weight.to(torch.float32)).to(x.dtype)


def q4_linear_torch(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> torch.Tensor:
    """Group-wise INT4 dequantize + linear projection: Y = X @ dequant(W)^T.

    Args:
        x: [..., in_features]
        qweight: uint8 [out_features, in_features // 2]
        scales: float16 [out_features, in_features // group_size]
    """
    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1]).to(torch.float32)
    w_f32 = dequantize_q4_0(qweight, scales, group_size=group_size, dtype=torch.float32)
    y = F.linear(x_2d, w_f32)
    return y.reshape(*orig_shape, qweight.shape[0]).to(x.dtype)


def moe_blob_swiglu_torch(
    x: torch.Tensor,
    blob: torch.Tensor,
    layout: ExpertBlobLayout,
) -> torch.Tensor:
    """Evaluate a single Q4-packed SwiGLU expert from a flat uint8 blob."""
    gate_q, gate_s, up_q, up_s, down_q, down_s = unpack_expert_blob_views(blob, layout)
    gate = q4_linear_torch(x, gate_q, gate_s, group_size=layout.group_size)
    up = q4_linear_torch(x, up_q, up_s, group_size=layout.group_size)
    hidden = F.silu(gate.to(torch.float32)) * up.to(torch.float32)
    return q4_linear_torch(hidden.to(x.dtype), down_q, down_s, group_size=layout.group_size)


def moe_cached_expert_torch(
    x: torch.Tensor,
    arena_u8: torch.Tensor,
    slot_id: int,
    layout: ExpertBlobLayout,
) -> torch.Tensor:
    """Evaluate a slot-indexed VRAM/RAM resident expert directly from the flat arena."""
    start = slot_id * layout.slot_stride
    blob = arena_u8[start : start + layout.slot_stride]
    return moe_blob_swiglu_torch(x, blob, layout)


def quantize_kv_int8_torch(kv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token-head INT8 quantization for KV cache.

    Args:
        kv: [T, n_kv_heads, head_dim]
    Returns:
        kv_i8: int8 [T, n_kv_heads, head_dim]
        scales: float16 [T, n_kv_heads]
    """
    kv_f32 = kv.to(torch.float32)
    max_abs = kv_f32.abs().amax(dim=-1)
    scales_f32 = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    scales_f16 = scales_f32.to(torch.float16)
    inv_scale = 1.0 / scales_f16.to(torch.float32).unsqueeze(-1)
    kv_i8 = torch.round(kv_f32 * inv_scale).clamp(-127.0, 127.0).to(torch.int8)
    return kv_i8, scales_f16


def int8_kv_attention_torch(
    q: torch.Tensor,
    k_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_int8: torch.Tensor,
    v_scale: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """Causal GQA attention against an INT8 quantized KV cache.

    Args:
        q: [W, n_heads, head_dim]
        k_int8: int8 [max_seq, n_kv_heads, head_dim]
        k_scale: float16 [max_seq, n_kv_heads]
        v_int8: int8 [max_seq, n_kv_heads, head_dim]
        v_scale: float16 [max_seq, n_kv_heads]
        seq_lens: int32/int64 [W], valid prefix length for each query row w (1-indexed)
    Returns:
        out: [W, n_heads, head_dim]
    """
    W, n_heads, head_dim = q.shape
    n_kv_heads = k_int8.shape[1]
    group_ratio = n_heads // n_kv_heads
    sm_scale = 1.0 / math.sqrt(head_dim)

    max_len = int(seq_lens.max().item()) if W > 0 else 0
    if max_len == 0:
        return torch.zeros_like(q)

    # Dequantize active KV prefix [max_len, n_kv_heads, head_dim]
    k_f32 = k_int8[:max_len].to(torch.float32) * k_scale[:max_len].to(torch.float32).unsqueeze(-1)
    v_f32 = v_int8[:max_len].to(torch.float32) * v_scale[:max_len].to(torch.float32).unsqueeze(-1)

    if group_ratio > 1:
        k_f32 = k_f32.repeat_interleave(group_ratio, dim=1)  # [max_len, n_heads, head_dim]
        v_f32 = v_f32.repeat_interleave(group_ratio, dim=1)

    q_f32 = q.to(torch.float32)  # [W, n_heads, head_dim]
    # scores: [W, n_heads, max_len]
    scores = torch.einsum("whd,thd->wht", q_f32, k_f32) * sm_scale

    # Causal mask per row w: allow t < seq_lens[w]
    t_idx = torch.arange(max_len, device=q.device).unsqueeze(0)  # [1, max_len]
    valid = t_idx < seq_lens.to(q.device).unsqueeze(1)           # [W, max_len]
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("wht,thd->whd", probs, v_f32)
    return out.to(q.dtype)


def gdn_recurrent_step_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-token Gated DeltaNet (GDN) recurrent step.

    Mathematical rule (per head h):
        S_decayed = alpha[h] * S[h]                      # [d_k, d_v]
        pred      = S_decayed^T @ k[h]                   # [d_v]
        S_new     = S_decayed + outer(k[h], beta[h] * (v[h] - pred))
        out[h]    = S_new^T @ q[h]                       # [d_v]

    Args:
        q: [n_heads, d_k]
        k: [n_heads, d_k] (L2-normalized key)
        v: [n_heads, d_v]
        alpha: [n_heads] decay gate in (0, 1)
        beta: [n_heads] update rate in (0, 1)
        state: [n_heads, d_k, d_v] float32 recurrent state (returned updated, non-mutating copy)
    Returns:
        out: [n_heads, d_v]
        new_state: [n_heads, d_k, d_v] float32
    """
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    a_f = alpha.to(torch.float32).view(-1, 1, 1)
    b_f = beta.to(torch.float32).view(-1, 1)

    s_decayed = state.to(torch.float32) * a_f
    pred = torch.einsum("hkv,hk->hv", s_decayed, k_f)
    delta = b_f * (v_f - pred)
    new_state = s_decayed + torch.einsum("hk,hv->hkv", k_f, delta)
    out = torch.einsum("hkv,hk->hv", new_state, q_f)
    return out.to(q.dtype), new_state

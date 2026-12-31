"""Educational Triton GPU kernels for Strata-Edu (targeting RTX 4090D sm_89 + Windows 11).

All kernels are guarded so that importing this module succeeds even on CPU-only
machines without Triton installed. On CUDA GPUs with `triton` (Linux) or
`triton-windows` (Windows 11), every kernel runs natively on the GPU and is
numerically tested against `torch_ops.py`.

Implemented Triton Kernels:
1. `rmsnorm_triton`           - Fused single-pass RMSNorm.
2. `q4_linear_triton`         - Group-32 INT4 on-the-fly dequantize + linear projection.
3. `moe_cached_expert_triton` - Slot-indexed VRAM ExpertCache fused Gate/Up SwiGLU + Down Q4 GEMV.
4. `int8_kv_attention_triton` - Online-softmax GQA attention reading INT8 KV cache directly.
5. `gdn_recurrent_step_triton`- Fused Gated DeltaNet recurrent state update & query readout.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

from strata_edu.quant.q4 import DEFAULT_GROUP_SIZE, ExpertBlobLayout, unpack_expert_blob_views

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only / no-triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def is_triton_usable(device: torch.device | str | None = None) -> bool:
    """Return True when Triton is installed and CUDA is available for the target device."""
    if not TRITON_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is None:
        return True
    dev = torch.device(device)
    return dev.type == "cuda"


if TRITON_AVAILABLE:

    @triton.jit
    def _rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        stride_y,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(Y_ptr + row * stride_y + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _q4_linear_kernel(
        X_ptr,
        QW_ptr,
        S_ptr,
        Y_ptr,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_sn,
        stride_sk,
        stride_ym,
        stride_yn,
        GROUP_SIZE: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused Group-wise INT4 dequantization + matrix-vector / small-batch projection."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        half_g = tl.arange(0, HALF_GROUP)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        n_groups = K // GROUP_SIZE

        for g in range(0, n_groups):
            k_even = g * GROUP_SIZE + 2 * half_g
            k_odd = k_even + 1
            x_even = tl.load(X_ptr + pid_m * stride_xm + k_even * stride_xk).to(tl.float32)
            x_odd = tl.load(X_ptr + pid_m * stride_xm + k_odd * stride_xk).to(tl.float32)

            qw_ptrs = (
                QW_ptr
                + offs_n[:, None] * stride_qwn
                + (g * HALF_GROUP + half_g[None, :]) * stride_qwk
            )
            packed = tl.load(qw_ptrs, mask=mask_n[:, None], other=0).to(tl.int32)
            w_even = ((packed & 0x0F) - 8).to(tl.float32)
            w_odd = (((packed >> 4) & 0x0F) - 8).to(tl.float32)

            s = tl.load(S_ptr + offs_n * stride_sn + g * stride_sk, mask=mask_n, other=0.0).to(
                tl.float32
            )
            dot_g = tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)
            acc += dot_g * s

        tl.store(
            Y_ptr + pid_m * stride_ym + offs_n * stride_yn,
            acc.to(Y_ptr.dtype.element_ty),
            mask=mask_n,
        )

    @triton.jit
    def _q4_swiglu_gate_up_kernel(
        X_ptr,
        GateQW_ptr,
        GateS_ptr,
        UpQW_ptr,
        UpS_ptr,
        H_ptr,
        I,
        K,
        stride_xm,
        stride_xk,
        stride_qwi,
        stride_qwk,
        stride_si,
        stride_sk,
        stride_hm,
        stride_hi,
        GROUP_SIZE: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Fused Gate + Up Q4 dequantization and SiLU(gate) * up activation in one pass over X."""
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)

        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I
        half_g = tl.arange(0, HALF_GROUP)

        acc_gate = tl.zeros((BLOCK_I,), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_I,), dtype=tl.float32)
        n_groups = K // GROUP_SIZE

        for g in range(0, n_groups):
            k_even = g * GROUP_SIZE + 2 * half_g
            k_odd = k_even + 1
            x_even = tl.load(X_ptr + pid_m * stride_xm + k_even * stride_xk).to(tl.float32)
            x_odd = tl.load(X_ptr + pid_m * stride_xm + k_odd * stride_xk).to(tl.float32)

            qw_off = offs_i[:, None] * stride_qwi + (g * HALF_GROUP + half_g[None, :]) * stride_qwk
            s_off = offs_i * stride_si + g * stride_sk

            # Gate projection
            g_packed = tl.load(GateQW_ptr + qw_off, mask=mask_i[:, None], other=0).to(tl.int32)
            g_even = ((g_packed & 0x0F) - 8).to(tl.float32)
            g_odd = (((g_packed >> 4) & 0x0F) - 8).to(tl.float32)
            g_s = tl.load(GateS_ptr + s_off, mask=mask_i, other=0.0).to(tl.float32)
            acc_gate += tl.sum(g_even * x_even[None, :] + g_odd * x_odd[None, :], axis=1) * g_s

            # Up projection
            u_packed = tl.load(UpQW_ptr + qw_off, mask=mask_i[:, None], other=0).to(tl.int32)
            u_even = ((u_packed & 0x0F) - 8).to(tl.float32)
            u_odd = (((u_packed >> 4) & 0x0F) - 8).to(tl.float32)
            u_s = tl.load(UpS_ptr + s_off, mask=mask_i, other=0.0).to(tl.float32)
            acc_up += tl.sum(u_even * x_even[None, :] + u_odd * x_odd[None, :], axis=1) * u_s

        # Fused SwiGLU: silu(gate) * up
        h = (acc_gate * tl.sigmoid(acc_gate)) * acc_up
        tl.store(
            H_ptr + pid_m * stride_hm + offs_i * stride_hi,
            h.to(H_ptr.dtype.element_ty),
            mask=mask_i,
        )

    @triton.jit
    def _int8_kv_attention_kernel(
        Q_ptr,
        K_ptr,
        KS_ptr,
        V_ptr,
        VS_ptr,
        SeqLens_ptr,
        Out_ptr,
        stride_qw,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_kst,
        stride_ksh,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_vst,
        stride_vsh,
        stride_ow,
        stride_oh,
        stride_od,
        sm_scale,
        GROUP_RATIO: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Online-softmax causal GQA attention reading INT8 KV cache directly."""
        pid_w = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GROUP_RATIO

        seq_len = tl.load(SeqLens_ptr + pid_w)
        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(
            Q_ptr + pid_w * stride_qw + pid_h * stride_qh + offs_d * stride_qd
        ).to(tl.float32)

        m_i = -1e20
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        t_start = 0
        while t_start < seq_len:
            offs_t = t_start + tl.arange(0, BLOCK_T)
            mask_t = offs_t < seq_len

            k_i8 = tl.load(
                K_ptr + offs_t[:, None] * stride_kt + kv_h * stride_kh + offs_d[None, :] * stride_kd,
                mask=mask_t[:, None],
                other=0,
            ).to(tl.float32)
            k_s = tl.load(
                KS_ptr + offs_t * stride_kst + kv_h * stride_ksh,
                mask=mask_t,
                other=0.0,
            ).to(tl.float32)
            k = k_i8 * k_s[:, None]

            scores = tl.sum(k * q[None, :], axis=1) * sm_scale
            scores = tl.where(mask_t, scores, -1e20)

            m_block = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_block)
            alpha_corr = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            p = tl.where(mask_t, p, 0.0)

            v_i8 = tl.load(
                V_ptr + offs_t[:, None] * stride_vt + kv_h * stride_vh + offs_d[None, :] * stride_vd,
                mask=mask_t[:, None],
                other=0,
            ).to(tl.float32)
            v_s = tl.load(
                VS_ptr + offs_t * stride_vst + kv_h * stride_vsh,
                mask=mask_t,
                other=0.0,
            ).to(tl.float32)
            v = v_i8 * v_s[:, None]

            l_i = l_i * alpha_corr + tl.sum(p, axis=0)
            acc = acc * alpha_corr + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
            t_start += BLOCK_T

        out = acc / tl.maximum(l_i, 1e-12)
        tl.store(
            Out_ptr + pid_w * stride_ow + pid_h * stride_oh + offs_d * stride_od,
            out.to(Out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _gdn_recurrent_step_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Alpha_ptr,
        Beta_ptr,
        S_in_ptr,
        S_out_ptr,
        Out_ptr,
        stride_qh,
        stride_qk,
        stride_kh,
        stride_kk,
        stride_vh,
        stride_vv,
        stride_sh,
        stride_sk,
        stride_sv,
        stride_oh,
        stride_ov,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused Gated DeltaNet recurrent step over one (head, v-tile)."""
        pid_h = tl.program_id(0)
        pid_v = tl.program_id(1)

        offs_k = tl.arange(0, D_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < D_V

        q = tl.load(Q_ptr + pid_h * stride_qh + offs_k * stride_qk).to(tl.float32)
        k = tl.load(K_ptr + pid_h * stride_kh + offs_k * stride_kk).to(tl.float32)
        v = tl.load(V_ptr + pid_h * stride_vh + offs_v * stride_vv, mask=mask_v, other=0.0).to(
            tl.float32
        )
        alpha = tl.load(Alpha_ptr + pid_h).to(tl.float32)
        beta = tl.load(Beta_ptr + pid_h).to(tl.float32)

        s_ptrs = (
            S_in_ptr
            + pid_h * stride_sh
            + offs_k[:, None] * stride_sk
            + offs_v[None, :] * stride_sv
        )
        s = tl.load(s_ptrs, mask=mask_v[None, :], other=0.0).to(tl.float32)

        # Delta rule update
        s = s * alpha
        pred = tl.sum(s * k[:, None], axis=0)
        delta = beta * (v - pred)
        s = s + k[:, None] * delta[None, :]
        out = tl.sum(s * q[:, None], axis=0)

        s_out_ptrs = (
            S_out_ptr
            + pid_h * stride_sh
            + offs_k[:, None] * stride_sk
            + offs_v[None, :] * stride_sv
        )
        tl.store(s_out_ptrs, s, mask=mask_v[None, :])
        tl.store(
            Out_ptr + pid_h * stride_oh + offs_v * stride_ov,
            out.to(Out_ptr.dtype.element_ty),
            mask=mask_v,
        )


def _require_triton(tensor: torch.Tensor) -> None:
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "Triton is not installed. On Windows 11 + RTX 4090D install `triton-windows`; "
            "on Linux install `triton`, or use backend='torch'."
        )
    if not tensor.is_cuda:
        raise RuntimeError(f"Triton kernels require CUDA tensors, got device={tensor.device}")


def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    _require_triton(x)
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    y = torch.empty_like(x_2d)
    M, N = x_2d.shape
    block_size = triton.next_power_of_2(N)
    _rmsnorm_kernel[(M,)](
        x_2d,
        weight.contiguous(),
        y,
        x_2d.stride(0),
        y.stride(0),
        N,
        eps,
        BLOCK_SIZE=block_size,
    )
    return y.reshape(orig_shape)


def q4_linear_triton(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> torch.Tensor:
    _require_triton(x)
    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    M, K = x_2d.shape
    N = qweight.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    block_n = 32 if N >= 32 else triton.next_power_of_2(N)
    grid = (M, triton.cdiv(N, block_n))
    _q4_linear_kernel[grid](
        x_2d,
        qweight.contiguous(),
        scales.contiguous(),
        y,
        N,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        qweight.stride(0),
        qweight.stride(1),
        scales.stride(0),
        scales.stride(1),
        y.stride(0),
        y.stride(1),
        GROUP_SIZE=group_size,
        HALF_GROUP=group_size // 2,
        BLOCK_N=block_n,
    )
    return y.reshape(*orig_shape, N)


def moe_blob_swiglu_triton(
    x: torch.Tensor,
    blob: torch.Tensor,
    layout: ExpertBlobLayout,
) -> torch.Tensor:
    """Fused Q4 Gate+Up+SwiGLU followed by Q4 Down directly from a flat VRAM uint8 blob."""
    _require_triton(x)
    gate_q, gate_s, up_q, up_s, down_q, down_s = unpack_expert_blob_views(blob, layout)
    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    M, K = x_2d.shape
    I = layout.inter_dim
    h = torch.empty((M, I), device=x.device, dtype=x.dtype)
    block_i = 32 if I >= 32 else triton.next_power_of_2(I)
    grid = (M, triton.cdiv(I, block_i))
    _q4_swiglu_gate_up_kernel[grid](
        x_2d,
        gate_q,
        gate_s,
        up_q,
        up_s,
        h,
        I,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        gate_q.stride(0),
        gate_q.stride(1),
        gate_s.stride(0),
        gate_s.stride(1),
        h.stride(0),
        h.stride(1),
        GROUP_SIZE=layout.group_size,
        HALF_GROUP=layout.group_size // 2,
        BLOCK_I=block_i,
    )
    out = q4_linear_triton(h, down_q, down_s, group_size=layout.group_size)
    return out.reshape(*orig_shape, layout.hidden_dim)


def moe_cached_expert_triton(
    x: torch.Tensor,
    arena_u8: torch.Tensor,
    slot_id: int,
    layout: ExpertBlobLayout,
) -> torch.Tensor:
    """Evaluate a VRAM-resident expert directly out of ExpertCache's flat slot arena."""
    start = slot_id * layout.slot_stride
    blob = arena_u8[start : start + layout.slot_stride]
    return moe_blob_swiglu_triton(x, blob, layout)


def int8_kv_attention_triton(
    q: torch.Tensor,
    k_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_int8: torch.Tensor,
    v_scale: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    _require_triton(q)
    W, n_heads, head_dim = q.shape
    n_kv_heads = k_int8.shape[1]
    if head_dim & (head_dim - 1) != 0:
        raise ValueError(f"int8_kv_attention_triton requires power-of-2 head_dim, got {head_dim}")

    q_c = q.contiguous()
    k_c = k_int8.contiguous()
    ks_c = k_scale.contiguous()
    v_c = v_int8.contiguous()
    vs_c = v_scale.contiguous()
    lens_c = seq_lens.to(device=q.device, dtype=torch.int32).contiguous()
    out = torch.empty_like(q_c)

    sm_scale = 1.0 / math.sqrt(head_dim)
    _int8_kv_attention_kernel[(W, n_heads)](
        q_c,
        k_c,
        ks_c,
        v_c,
        vs_c,
        lens_c,
        out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        ks_c.stride(0),
        ks_c.stride(1),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        vs_c.stride(0),
        vs_c.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        sm_scale,
        GROUP_RATIO=n_heads // n_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_T=32,
    )
    return out


def gdn_recurrent_step_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _require_triton(q)
    n_heads, d_k = q.shape
    d_v = v.shape[-1]
    if d_k & (d_k - 1) != 0:
        raise ValueError(f"gdn_recurrent_step_triton requires power-of-2 d_k, got {d_k}")

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    a_c = alpha.contiguous()
    b_c = beta.contiguous()
    s_in = state.to(torch.float32).contiguous()
    s_out = torch.empty_like(s_in)
    out = torch.empty((n_heads, d_v), device=q.device, dtype=q.dtype)

    block_v = min(32, triton.next_power_of_2(d_v))
    grid = (n_heads, triton.cdiv(d_v, block_v))
    _gdn_recurrent_step_kernel[grid](
        q_c,
        k_c,
        v_c,
        a_c,
        b_c,
        s_in,
        s_out,
        out,
        q_c.stride(0),
        q_c.stride(1),
        k_c.stride(0),
        k_c.stride(1),
        v_c.stride(0),
        v_c.stride(1),
        s_in.stride(0),
        s_in.stride(1),
        s_in.stride(2),
        out.stride(0),
        out.stride(1),
        D_K=d_k,
        D_V=d_v,
        BLOCK_V=block_v,
    )
    return out, s_out

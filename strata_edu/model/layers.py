"""Model layers for Strata-Edu supporting:
1. Synthetic teaching Hybrid MoE (`arch_family="strata_edu"`),
2. Standard HuggingFace Sparse MoE (`arch_family="hf_moe"`: Qwen3-MoE / Qwen2-MoE / OLMoE),
3. Exact Qwen3.8-Flash-Next GGUF (`arch_family="qwen38_gguf"`: HC Gated Residual + Exact GDN + Gated QSA + MoE).

Routed MoE experts NEVER live inside nn.Module parameters: they are stored as Q4_0
`ExpertBlob`s across the 3-tier hierarchy (NVMe -> Pinned RAM -> VRAM ExpertCache)
and executed via `MoEDrive`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from strata_edu.kernels.ops import (
    BackendKind,
    gdn_recurrent_step,
    int8_kv_attention,
    quantize_kv_int8_torch,
    rmsnorm,
)
from strata_edu.model.config import HybridMoEConfig
from strata_edu.model.ple import PLELookup
from strata_edu.quant.q4 import pack_expert_blob


class RotaryEmbedding:
    """Precomputed RoPE cos/sin tables supporting both interleaved and NEOX half-split partial RoPE."""

    def __init__(
        self,
        rot_dim: int,
        max_seq_len: int,
        theta: float = 10000.0,
        interleaved: bool = True,
        device: torch.device | str = "cpu",
    ):
        self.rot_dim = rot_dim
        self.interleaved = interleaved
        half = rot_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [max_seq_len, rot_dim // 2]
        self.cos = torch.cos(freqs).to(device)
        self.sin = torch.sin(freqs).to(device)

    def to(self, device: torch.device | str) -> "RotaryEmbedding":
        self.cos = self.cos.to(device)
        self.sin = self.sin.to(device)
        return self

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply (partial) RoPE to x of shape [W, n_heads, head_dim] at integer `positions` [W]."""
        pos = positions.to(self.cos.device, dtype=torch.long)
        cos = self.cos.index_select(0, pos).unsqueeze(1)  # [W, 1, rot_dim / 2]
        sin = self.sin.index_select(0, pos).unsqueeze(1)

        head_dim = x.shape[-1]
        x_f32 = x.to(torch.float32)
        x_rot = x_f32[..., : self.rot_dim]
        x_pass = x_f32[..., self.rot_dim :] if self.rot_dim < head_dim else None

        if self.interleaved:
            x1 = x_rot[..., 0::2]
            x2 = x_rot[..., 1::2]
            y1 = x1 * cos - x2 * sin
            y2 = x1 * sin + x2 * cos
            y_rot = torch.stack((y1, y2), dim=-1).reshape_as(x_rot)
        else:
            # NEOX / HuggingFace half-split RoPE (Qwen2/3/3.8, OLMoE, LLaMA)
            half = self.rot_dim // 2
            x1 = x_rot[..., :half]
            x2 = x_rot[..., half:]
            y1 = x1 * cos - x2 * sin
            y2 = x2 * cos + x1 * sin
            y_rot = torch.cat((y1, y2), dim=-1)

        out = torch.cat((y_rot, x_pass), dim=-1) if x_pass is not None else y_rot
        return out.to(x.dtype)


class HyperConnectionGate(nn.Module):
    """Qwen3.8-Flash-Next Gated Residual (Hyper-Connection) `gr_read` / `gr_write`.

    Exact formulas from Strata `engine/include/strata/kernels/gr.hpp`:
      - Residual stack is `R` of shape `[W, hc, n_embd]`.
      - `gr_read(R)`:
          * `xn[c] = rmsnorm(R[c], w_norm[c*D:(c+1)*D])` per stream `c`
          * `lo = silu((xn @ w_down^T) / hc)`
          * `gate = sigmoid(lo @ w_up^T)`
          * `mixed = mean_c(xn[c] * gate[c])`
          * `inject = xn @ w_inject^T` (if `has_inject`)
      - `gr_write(R, block_out, inject)`:
          * `w[c] = 2 * sigmoid(inject[c] / hc)`
          * `R_out[c] = R[c] + block_out * w[c]`
    """

    def __init__(self, hidden_dim: int, hc: int, hc_lr: int, has_inject: bool = True, eps: float = 1e-6):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hc = hc
        self.hc_dim = hc * hidden_dim
        self.hc_lr = hc_lr
        self.eps = eps

        self.norm_weight = nn.Parameter(torch.ones(self.hc_dim))
        self.down = nn.Linear(self.hc_dim, hc_lr, bias=False)
        self.up = nn.Linear(hc_lr, self.hc_dim, bias=False)
        self.inject = nn.Linear(self.hc_dim, hc, bias=False) if has_inject else None

    def read(self, R: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Collapse `R [W, hc, D]` into `mixed [W, D]` and optional `inject [W, hc]`."""
        W = R.shape[0]
        r_f32 = R.to(torch.float32)  # [W, hc, D]
        w_norm = self.norm_weight.to(torch.float32).view(1, self.hc, self.hidden_dim)
        rstd = torch.rsqrt(r_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        xn = (r_f32 * rstd * w_norm).reshape(W, self.hc_dim)

        xn_cast = xn.to(self.down.weight.dtype)
        lo = F.silu(self.down(xn_cast).to(torch.float32) / float(self.hc))
        gate = torch.sigmoid(self.up(lo.to(self.up.weight.dtype)).to(torch.float32))
        mixed = (xn * gate).view(W, self.hc, self.hidden_dim).mean(dim=1)

        inj: Optional[torch.Tensor] = None
        if self.inject is not None:
            inj = self.inject(xn_cast).to(torch.float32)
        return mixed.to(R.dtype), inj

    def write(self, R: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        """Scatter `block_out [W, D]` back into `R [W, hc, D]` weighted by `2 * sigmoid(inject / hc)`."""
        w = (2.0 * torch.sigmoid(inject.to(torch.float32) / float(self.hc))).unsqueeze(-1)  # [W, hc, 1]
        out = R.to(torch.float32) + block_out.to(torch.float32).unsqueeze(1) * w
        return out.to(R.dtype)


@dataclass
class GDNStepSnapshots:
    """Per-row GDN state snapshots produced during a verify window of length W."""

    states: List[torch.Tensor]      # each [gdn_heads, d_k, d_v] float32
    conv_hists: List[torch.Tensor]  # each [gdn_conv_kernel - 1, conv_channels] float32


class GDNLayer(nn.Module):
    """Gated DeltaNet layer supporting both simplified teaching mode and exact Qwen3.8 GDN mode."""

    def __init__(self, cfg: HybridMoEConfig):
        super().__init__()
        self.v_heads = cfg.gdn_heads
        self.k_heads = cfg.effective_gdn_k_heads
        self.head_dim = cfg.gdn_head_dim
        self.value_dim = self.v_heads * self.head_dim
        self.qk_dim = self.k_heads * self.head_dim
        self.conv_kernel = cfg.gdn_conv_kernel
        self.exact_qwen38 = cfg.gdn_exact_qwen38
        self.rms_norm_eps = cfg.rms_norm_eps

        if self.exact_qwen38:
            # Exact Qwen3.8-Flash-Next GDN (`engine/include/strata/core/layer.hpp`)
            self.conv_channels = 2 * self.qk_dim + self.value_dim
            self.in_proj_qkv = nn.Linear(cfg.hidden_dim, self.conv_channels, bias=False)
            self.attn_gate = nn.Linear(cfg.hidden_dim, self.value_dim, bias=False)
            self.ssm_alpha = nn.Linear(cfg.hidden_dim, self.v_heads, bias=False)
            self.ssm_beta = nn.Linear(cfg.hidden_dim, self.v_heads, bias=False)
            self.ssm_a = nn.Parameter(torch.full((self.v_heads,), -0.5))
            self.ssm_dt_bias = nn.Parameter(torch.zeros(self.v_heads))
            self.ssm_norm = nn.Parameter(torch.ones(self.head_dim))
            self.conv_weight = nn.Parameter(torch.empty(self.conv_channels, self.conv_kernel))
            self.out_proj = nn.Linear(self.value_dim, cfg.hidden_dim, bias=False)
        else:
            self.conv_channels = self.value_dim
            self.in_proj_qkv = nn.Linear(cfg.hidden_dim, 3 * self.value_dim, bias=False)
            self.in_proj_ab = nn.Linear(cfg.hidden_dim, 2 * self.v_heads, bias=True)
            self.conv_weight = nn.Parameter(torch.empty(self.conv_channels, self.conv_kernel))
            self.out_proj = nn.Linear(self.value_dim, cfg.hidden_dim, bias=False)

    def forward_window(
        self,
        x: torch.Tensor,
        init_state: torch.Tensor,
        init_conv_hist: torch.Tensor,
        backend: BackendKind = "auto",
    ) -> Tuple[torch.Tensor, GDNStepSnapshots]:
        if self.exact_qwen38:
            return self._forward_window_qwen38(x, init_state, init_conv_hist, backend)
        return self._forward_window_simple(x, init_state, init_conv_hist, backend)

    def _forward_window_simple(
        self,
        x: torch.Tensor,
        init_state: torch.Tensor,
        init_conv_hist: torch.Tensor,
        backend: BackendKind,
    ) -> Tuple[torch.Tensor, GDNStepSnapshots]:
        W = x.shape[0]
        qkv = self.in_proj_qkv(x)
        q_all, k_all, v_all = qkv.split(self.value_dim, dim=-1)
        ab = self.in_proj_ab(x)
        alpha_all = torch.sigmoid(ab[:, : self.v_heads] + 1.5)
        beta_all = torch.sigmoid(ab[:, self.v_heads :])

        state = init_state
        conv_hist = init_conv_hist.to(torch.float32)
        conv_w = self.conv_weight.to(torch.float32)

        outs: List[torch.Tensor] = []
        state_snaps: List[torch.Tensor] = []
        conv_snaps: List[torch.Tensor] = []

        for i in range(W):
            k_cur = k_all[i].to(torch.float32)
            window_k = torch.cat([conv_hist, k_cur.unsqueeze(0)], dim=0)
            k_conv = F.silu((window_k.transpose(0, 1) * conv_w).sum(dim=-1))
            conv_hist = window_k[1:].contiguous()

            q_h = F.normalize(q_all[i].view(self.v_heads, self.head_dim).to(torch.float32), dim=-1, eps=1e-6)
            k_h = F.normalize(k_conv.view(self.v_heads, self.head_dim), dim=-1, eps=1e-6)
            v_h = v_all[i].view(self.v_heads, self.head_dim).to(x.dtype)

            out_h, state = gdn_recurrent_step(
                q_h.to(x.dtype),
                k_h.to(x.dtype),
                v_h,
                alpha_all[i],
                beta_all[i],
                state,
                backend=backend,
            )
            outs.append(out_h.reshape(self.value_dim))
            state_snaps.append(state)
            conv_snaps.append(conv_hist)

        y = torch.stack(outs, dim=0)
        return self.out_proj(y.to(x.dtype)), GDNStepSnapshots(states=state_snaps, conv_hists=conv_snaps)

    def _forward_window_qwen38(
        self,
        x: torch.Tensor,
        init_state: torch.Tensor,
        init_conv_hist: torch.Tensor,
        backend: BackendKind,
    ) -> Tuple[torch.Tensor, GDNStepSnapshots]:
        """Exact Qwen3.8-Flash-Next GDN order (Strata `layer.hpp` L10-L27):
        1. `qkv = attn_qkv @ x`
        2. causal depthwise conv1d over ALL `conv_channels` -> SiLU BEFORE split
        3. split `(q, k, v)`; L2-norm `q, k` only (`v` unnormalized); scale `q` by `1/sqrt(S)`
        4. `beta = sigmoid(ssm_beta @ x)`; `alpha = exp(softplus(ssm_alpha @ x + dt_bias) * ssm_a)`
        5. recurrent step (repeating `q, k` if `v_heads > k_heads`)
        6. `y = rmsnorm(o, ssm_norm) * sigmoid(attn_gate @ x)`; `out = ssm_out @ y`
        """
        W = x.shape[0]
        qkv_all = self.in_proj_qkv(x).to(torch.float32)  # [W, conv_channels]
        z_all = self.attn_gate(x).to(torch.float32)      # [W, value_dim]
        beta_all = torch.sigmoid(self.ssm_beta(x).to(torch.float32))
        gate_raw = F.softplus(self.ssm_alpha(x).to(torch.float32) + self.ssm_dt_bias.to(torch.float32))
        alpha_all = torch.exp(gate_raw * self.ssm_a.to(torch.float32)).clamp(1e-6, 1.0)

        state = init_state
        conv_hist = init_conv_hist.to(torch.float32)
        conv_w = self.conv_weight.to(torch.float32)
        q_scale = 1.0 / math.sqrt(self.head_dim)
        rep = self.v_heads // self.k_heads

        outs: List[torch.Tensor] = []
        state_snaps: List[torch.Tensor] = []
        conv_snaps: List[torch.Tensor] = []

        for i in range(W):
            win = torch.cat([conv_hist, qkv_all[i].unsqueeze(0)], dim=0)  # [K, conv_channels]
            h = F.silu((win.transpose(0, 1) * conv_w).sum(dim=-1))        # SiLU BEFORE split!
            conv_hist = win[1:].contiguous()

            q_raw = h[: self.qk_dim].view(self.k_heads, self.head_dim)
            k_raw = h[self.qk_dim : 2 * self.qk_dim].view(self.k_heads, self.head_dim)
            v_h = h[2 * self.qk_dim :].view(self.v_heads, self.head_dim)

            q_h = q_raw * torch.rsqrt(q_raw.square().sum(-1, keepdim=True) + self.rms_norm_eps) * q_scale
            k_h = k_raw * torch.rsqrt(k_raw.square().sum(-1, keepdim=True) + self.rms_norm_eps)
            if rep > 1:
                # Qwen3.8 GDN maps value head h to Q/K head h % k_heads.
                q_h = q_h.repeat(rep, 1)
                k_h = k_h.repeat(rep, 1)

            out_h, state = gdn_recurrent_step(
                q_h.to(x.dtype),
                k_h.to(x.dtype),
                v_h.to(x.dtype),
                alpha_all[i].to(x.dtype),
                beta_all[i].to(x.dtype),
                state,
                backend=backend,
            )
            # Per-head RMSNorm * sigmoid(z)
            o_norm = rmsnorm(out_h.to(torch.float32), self.ssm_norm.to(torch.float32), eps=self.rms_norm_eps, backend="torch")
            y_i = o_norm.reshape(self.value_dim) * torch.sigmoid(z_all[i])
            outs.append(y_i)
            state_snaps.append(state)
            conv_snaps.append(conv_hist)

        y = torch.stack(outs, dim=0)
        return self.out_proj(y.to(x.dtype)), GDNStepSnapshots(states=state_snaps, conv_hists=conv_snaps)


class QSALayer(nn.Module):
    """Full GQA Attention with INT8 KV Cache, optional Q/K RMSNorm, optional QKV bias, and optional Qwen3.8 Q-gate."""

    def __init__(self, cfg: HybridMoEConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.use_qk_norm = cfg.use_qk_norm
        self.gated_q = cfg.qsa_gated_q
        self.rms_norm_eps = cfg.rms_norm_eps

        q_out_dim = (2 if self.gated_q else 1) * self.n_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.hidden_dim, q_out_dim, bias=cfg.qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_dim, self.n_kv_heads * self.head_dim, bias=cfg.qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_dim, self.n_kv_heads * self.head_dim, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_dim, bias=False)

        if self.use_qk_norm:
            self.q_norm = nn.Parameter(torch.ones(self.head_dim))
            self.k_norm = nn.Parameter(torch.ones(self.head_dim))
        else:
            self.q_norm = None
            self.k_norm = None

    def forward_window(
        self,
        x: torch.Tensor,
        start_pos: int,
        rope: RotaryEmbedding,
        k_cache_i8: torch.Tensor,
        k_cache_scale: torch.Tensor,
        v_cache_i8: torch.Tensor,
        v_cache_scale: torch.Tensor,
        backend: BackendKind = "auto",
    ) -> torch.Tensor:
        W = x.shape[0]
        positions = torch.arange(start_pos, start_pos + W, device=x.device, dtype=torch.long)

        if self.gated_q:
            # Qwen3.8 QSA: `attn_q` produces [W, n_heads, 2 * head_dim] = (q | gate) per head
            q_full = self.q_proj(x).view(W, self.n_heads, 2, self.head_dim)
            q = q_full[:, :, 0, :].contiguous()
            q_gate = q_full[:, :, 1, :].contiguous()
        else:
            q = self.q_proj(x).view(W, self.n_heads, self.head_dim)
            q_gate = None

        k = self.k_proj(x).view(W, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(W, self.n_kv_heads, self.head_dim)

        if self.use_qk_norm and self.q_norm is not None and self.k_norm is not None:
            q = rmsnorm(q, self.q_norm, eps=self.rms_norm_eps, backend=backend)
            k = rmsnorm(k, self.k_norm, eps=self.rms_norm_eps, backend=backend)

        q = rope.apply(q, positions)
        k = rope.apply(k, positions)

        k_i8, k_s = quantize_kv_int8_torch(k)
        v_i8, v_s = quantize_kv_int8_torch(v)
        k_cache_i8[start_pos : start_pos + W].copy_(k_i8)
        k_cache_scale[start_pos : start_pos + W].copy_(k_s)
        v_cache_i8[start_pos : start_pos + W].copy_(v_i8)
        v_cache_scale[start_pos : start_pos + W].copy_(v_s)

        seq_lens = torch.arange(start_pos + 1, start_pos + W + 1, device=x.device, dtype=torch.int32)
        attn_out = int8_kv_attention(
            q,
            k_cache_i8,
            k_cache_scale,
            v_cache_i8,
            v_cache_scale,
            seq_lens,
            backend=backend,
        )
        if q_gate is not None:
            attn_out = (attn_out.to(torch.float32) * torch.sigmoid(q_gate.to(torch.float32))).to(x.dtype)
        return self.o_proj(attn_out.reshape(W, self.n_heads * self.head_dim))


class SharedExpertMLP(nn.Module):
    """Always-resident GPU shared SwiGLU expert (with optional sigmoid scalar gate for Qwen2-MoE / Qwen3.8)."""

    def __init__(self, hidden_dim: int, inter_dim: int, use_gate: bool = False):
        super().__init__()
        self.w_gate = nn.Linear(hidden_dim, inter_dim, bias=False)
        self.w_up = nn.Linear(hidden_dim, inter_dim, bias=False)
        self.w_down = nn.Linear(inter_dim, hidden_dim, bias=False)
        self.gate = nn.Linear(hidden_dim, 1, bias=False) if use_gate else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        if self.gate is not None:
            scale = torch.sigmoid(self.gate(x).to(torch.float32)).to(out.dtype)
            out = out * scale
        return out


class HybridMoEBlock(nn.Module):
    """One transformer layer supporting standard pre-norm residual OR Qwen3.8 HC gated residual."""

    def __init__(self, cfg: HybridMoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_qsa = cfg.is_qsa_layer(layer_idx)
        self.rms_norm_eps = cfg.rms_norm_eps
        self.has_hc = cfg.has_hyper_connections
        self.norm_topk_prob = cfg.norm_topk_prob

        if self.has_hc:
            self.hc_attn = HyperConnectionGate(cfg.hidden_dim, cfg.hc_count, cfg.hc_lr, has_inject=True, eps=cfg.rms_norm_eps)
            self.hc_ffn = HyperConnectionGate(cfg.hidden_dim, cfg.hc_count, cfg.hc_lr, has_inject=True, eps=cfg.rms_norm_eps)
            self.norm1 = None
            self.norm2 = None
        else:
            self.hc_attn = None
            self.hc_ffn = None
            self.norm1 = nn.Parameter(torch.ones(cfg.hidden_dim))
            self.norm2 = nn.Parameter(torch.ones(cfg.hidden_dim))

        self.mixer: nn.Module = QSALayer(cfg) if self.is_qsa else GDNLayer(cfg)
        self.router = nn.Linear(cfg.hidden_dim, cfg.n_experts, bias=cfg.router_bias)
        self.shared_expert = (
            SharedExpertMLP(cfg.hidden_dim, cfg.shared_inter_dim, use_gate=cfg.use_shared_expert_gate)
            if cfg.use_shared_expert
            else None
        )

    def route(self, x_norm: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Top-K expert indices [W, K] and routing weights [W, K].

        Matches HF Qwen3-MoE / Qwen2-MoE / OLMoE & Qwen3.8 convention:
        softmax over all experts -> select top_k -> optionally renormalize to sum=1.
        """
        logits = self.router(x_norm).to(torch.float32)
        probs = torch.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=top_k, dim=-1)
        if self.norm_topk_prob:
            top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return top_idx, top_vals


class HybridMoEDenseModel(nn.Module):
    """Holds all dense (resident) parameters for synthetic, HF Small-MoE, or Qwen3.8 GGUF models."""

    def __init__(self, cfg: HybridMoEConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.ple = (
            PLELookup(cfg.ple_table_size, cfg.ple_dim, cfg.hidden_dim, keep_table_on_cpu=True)
            if cfg.use_ple
            else None
        )
        self.layers = nn.ModuleList([HybridMoEBlock(cfg, i) for i in range(cfg.n_layers)])
        if cfg.has_hyper_connections:
            self.output_hc = HyperConnectionGate(
                cfg.hidden_dim, cfg.hc_count, cfg.hc_lr, has_inject=False, eps=cfg.rms_norm_eps
            )
            self.final_norm = None
        else:
            self.output_hc = None
            self.final_norm = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.rope = RotaryEmbedding(
            rot_dim=cfg.effective_rope_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
            interleaved=cfg.rope_interleaved,
        )

    def to_compute_device(self, device: torch.device | str, dtype: torch.dtype = torch.float16) -> "HybridMoEDenseModel":
        dev = torch.device(device)
        target_dtype = torch.float32 if dev.type == "cpu" else dtype
        self.to(device=dev, dtype=target_dtype)
        if self.ple is not None and self.ple.keep_table_on_cpu:
            self.ple.table = self.ple.table.to(device="cpu", dtype=torch.float16)
        self.rope.to(dev)
        return self


def build_synthetic_model_and_experts(
    cfg: HybridMoEConfig,
    seed: int = 42,
    zipf_skew: float = 1.25,
) -> Tuple[HybridMoEDenseModel, Dict[Tuple[int, int], torch.Tensor]]:
    """Deterministically build a synthetic HybridMoE model + Q4-packed routed experts."""
    gen = torch.Generator().manual_seed(seed)
    model = HybridMoEDenseModel(cfg)

    with torch.no_grad():
        scale = 1.0 / math.sqrt(cfg.hidden_dim)
        model.embed.weight.normal_(0.0, scale, generator=gen)
        model.lm_head.weight.normal_(0.0, scale, generator=gen)
        if model.final_norm is not None:
            model.final_norm.fill_(1.0)
        if model.output_hc is not None:
            model.output_hc.norm_weight.fill_(1.0)
            model.output_hc.down.weight.normal_(0.0, scale * 0.5, generator=gen)
            model.output_hc.up.weight.normal_(0.0, 1.0 / math.sqrt(cfg.hc_lr), generator=gen)

        if model.ple is not None:
            model.ple.table.copy_(
                torch.randn(cfg.ple_table_size, cfg.ple_dim, generator=gen).mul_(0.05).to(torch.float16)
            )
            model.ple.proj.weight.normal_(0.0, 1.0 / math.sqrt(cfg.ple_dim), generator=gen)
            model.ple.gate.fill_(0.1)

        ranks = torch.arange(1, cfg.n_experts + 1, dtype=torch.float32)
        base_zipf_bias = -zipf_skew * torch.log(ranks)

        for block in model.layers:
            if block.norm1 is not None:
                block.norm1.fill_(1.0)
                block.norm2.fill_(1.0)
            if block.hc_attn is not None and block.hc_ffn is not None:
                for hc in (block.hc_attn, block.hc_ffn):
                    hc.norm_weight.fill_(1.0)
                    hc.down.weight.normal_(0.0, scale * 0.5, generator=gen)
                    hc.up.weight.normal_(0.0, 1.0 / math.sqrt(cfg.hc_lr), generator=gen)
                    if hc.inject is not None:
                        hc.inject.weight.normal_(0.0, scale * 0.2, generator=gen)

            if isinstance(block.mixer, QSALayer):
                for lin in (block.mixer.q_proj, block.mixer.k_proj, block.mixer.v_proj, block.mixer.o_proj):
                    lin.weight.normal_(0.0, scale, generator=gen)
                    if lin.bias is not None:
                        lin.bias.zero_()
                if block.mixer.q_norm is not None:
                    block.mixer.q_norm.fill_(1.0)
                    block.mixer.k_norm.fill_(1.0)
            else:
                assert isinstance(block.mixer, GDNLayer)
                block.mixer.in_proj_qkv.weight.normal_(0.0, scale, generator=gen)
                block.mixer.conv_weight.normal_(0.0, 0.25, generator=gen)
                block.mixer.out_proj.weight.normal_(0.0, scale, generator=gen)
                if block.mixer.exact_qwen38:
                    block.mixer.attn_gate.weight.normal_(0.0, scale, generator=gen)
                    block.mixer.ssm_alpha.weight.normal_(0.0, scale, generator=gen)
                    block.mixer.ssm_beta.weight.normal_(0.0, scale, generator=gen)
                    block.mixer.ssm_a.fill_(-0.5)
                    block.mixer.ssm_dt_bias.zero_()
                    block.mixer.ssm_norm.fill_(1.0)
                else:
                    block.mixer.in_proj_ab.weight.normal_(0.0, scale, generator=gen)
                    block.mixer.in_proj_ab.bias.zero_()

            block.router.weight.normal_(0.0, scale * 0.5, generator=gen)
            if block.router.bias is not None:
                perm = torch.randperm(cfg.n_experts, generator=gen)
                shuffled_bias = torch.empty_like(base_zipf_bias)
                shuffled_bias[perm] = base_zipf_bias
                block.router.bias.copy_(shuffled_bias)

            if block.shared_expert is not None:
                block.shared_expert.w_gate.weight.normal_(0.0, scale, generator=gen)
                block.shared_expert.w_up.weight.normal_(0.0, scale, generator=gen)
                block.shared_expert.w_down.weight.normal_(0.0, 1.0 / math.sqrt(cfg.shared_inter_dim), generator=gen)
                if block.shared_expert.gate is not None:
                    block.shared_expert.gate.weight.normal_(0.0, scale, generator=gen)

        layout = cfg.expert_layout
        experts: Dict[Tuple[int, int], torch.Tensor] = {}
        e_scale_in = 1.0 / math.sqrt(cfg.hidden_dim)
        e_scale_out = 1.0 / math.sqrt(cfg.moe_inter_dim)
        for layer_idx in range(cfg.n_layers):
            for eid in range(cfg.n_experts):
                w_gate = torch.randn(cfg.moe_inter_dim, cfg.hidden_dim, generator=gen) * e_scale_in
                w_up = torch.randn(cfg.moe_inter_dim, cfg.hidden_dim, generator=gen) * e_scale_in
                w_down = torch.randn(cfg.hidden_dim, cfg.moe_inter_dim, generator=gen) * e_scale_out
                experts[(layer_idx, eid)] = pack_expert_blob(w_gate, w_up, w_down, layout)

    return model, experts

"""Hybrid Attention (GDN + QSA) + Sparse MoE model layers for Strata-Edu.

Key architectural fidelity to Strata (Qwen3.8-Flash-Next):
- Dense weights (embeddings, norms, attention/GDN projections, routers, shared experts,
  LM head) live in GPU VRAM (or compute device).
- Routed MoE experts do NOT live in nn.Module parameters: they are quantized to Q4_0
  `ExpertBlob`s and stored across the 3-tier hierarchy (NVMe -> Pinned RAM -> VRAM
  ExpertCache), invoked via `MoEDrive`.
- Every stateful layer (GDN and QSA) supports window-based speculative verification
  with exact rollback / commit at any accepted prefix length `keep in [1..W]`.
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
    """Precomputed RoPE cos/sin tables for QSA layers."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0, device: torch.device | str = "cpu"):
        half = head_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
        self.cos = torch.cos(freqs).to(device)
        self.sin = torch.sin(freqs).to(device)

    def to(self, device: torch.device | str) -> "RotaryEmbedding":
        self.cos = self.cos.to(device)
        self.sin = self.sin.to(device)
        return self

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to x of shape [W, n_heads, head_dim] at integer `positions` [W]."""
        pos = positions.to(self.cos.device, dtype=torch.long)
        cos = self.cos.index_select(0, pos).unsqueeze(1)  # [W, 1, D/2]
        sin = self.sin.index_select(0, pos).unsqueeze(1)
        x_f32 = x.to(torch.float32)
        x1 = x_f32[..., 0::2]
        x2 = x_f32[..., 1::2]
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        return torch.stack((y1, y2), dim=-1).reshape_as(x_f32).to(x.dtype)


@dataclass
class GDNStepSnapshots:
    """Per-row GDN state snapshots produced during a verify window of length W.

    If `keep` rows are accepted (`1 <= keep <= W`), `SessionState` simply commits
    `states[keep - 1]` and `conv_hists[keep - 1]`, discarding rejected draft rows!
    """

    states: List[torch.Tensor]      # each [gdn_heads, d_k, d_v] float32
    conv_hists: List[torch.Tensor]  # each [gdn_conv_kernel - 1, gdn_dim] float32


class GDNLayer(nn.Module):
    """Gated DeltaNet (linear recurrence + short causal depthwise conv) layer."""

    def __init__(self, cfg: HybridMoEConfig):
        super().__init__()
        self.n_heads = cfg.gdn_heads
        self.head_dim = cfg.gdn_head_dim
        self.gdn_dim = self.n_heads * self.head_dim
        self.conv_kernel = cfg.gdn_conv_kernel

        self.in_proj_qkv = nn.Linear(cfg.hidden_dim, 3 * self.gdn_dim, bias=False)
        self.in_proj_ab = nn.Linear(cfg.hidden_dim, 2 * self.n_heads, bias=True)
        # Depthwise causal conv over the concatenated QKV projection (or K/V channels)
        self.conv_weight = nn.Parameter(torch.empty(self.gdn_dim, self.conv_kernel))
        self.out_proj = nn.Linear(self.gdn_dim, cfg.hidden_dim, bias=False)

    def forward_window(
        self,
        x: torch.Tensor,
        init_state: torch.Tensor,
        init_conv_hist: torch.Tensor,
        backend: BackendKind = "auto",
    ) -> Tuple[torch.Tensor, GDNStepSnapshots]:
        """Run W consecutive rows sequentially through GDN, keeping rollback snapshots.

        Args:
            x: [W, hidden_dim]
            init_state: [gdn_heads, d_k, d_v] float32
            init_conv_hist: [conv_kernel - 1, gdn_dim] float32
        """
        W = x.shape[0]
        qkv = self.in_proj_qkv(x)  # [W, 3 * gdn_dim]
        q_all, k_all, v_all = qkv.split(self.gdn_dim, dim=-1)
        ab = self.in_proj_ab(x)  # [W, 2 * n_heads]
        alpha_all = torch.sigmoid(ab[:, : self.n_heads] + 1.5)  # bias toward retention (~0.8)
        beta_all = torch.sigmoid(ab[:, self.n_heads :])

        state = init_state
        conv_hist = init_conv_hist.to(torch.float32)
        conv_w = self.conv_weight.to(torch.float32)  # [gdn_dim, K]

        outs: List[torch.Tensor] = []
        state_snaps: List[torch.Tensor] = []
        conv_snaps: List[torch.Tensor] = []

        for i in range(W):
            # Causal depthwise conv over K stream with history [K-1, gdn_dim]
            k_cur = k_all[i].to(torch.float32)  # [gdn_dim]
            window_k = torch.cat([conv_hist, k_cur.unsqueeze(0)], dim=0)  # [K, gdn_dim]
            k_conv = F.silu((window_k.transpose(0, 1) * conv_w).sum(dim=-1))  # [gdn_dim]
            conv_hist = window_k[1:].contiguous()

            q_h = F.normalize(q_all[i].view(self.n_heads, self.head_dim).to(torch.float32), dim=-1, eps=1e-6)
            k_h = F.normalize(k_conv.view(self.n_heads, self.head_dim), dim=-1, eps=1e-6)
            v_h = v_all[i].view(self.n_heads, self.head_dim).to(x.dtype)

            out_h, state = gdn_recurrent_step(
                q_h.to(x.dtype),
                k_h.to(x.dtype),
                v_h,
                alpha_all[i],
                beta_all[i],
                state,
                backend=backend,
            )
            outs.append(out_h.reshape(self.gdn_dim))
            state_snaps.append(state)
            conv_snaps.append(conv_hist)

        y = torch.stack(outs, dim=0)  # [W, gdn_dim]
        return self.out_proj(y.to(x.dtype)), GDNStepSnapshots(states=state_snaps, conv_hists=conv_snaps)


class QSALayer(nn.Module):
    """Full Grouped-Query Attention (GQA) with RoPE and INT8 KV Cache."""

    def __init__(self, cfg: HybridMoEConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_dim, bias=False)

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
        """Write W rows into INT8 KV cache at [start_pos : start_pos + W] and run causal attention.

        Note on speculative rollback:
            Writing speculative rows into `[start_pos : start_pos + W]` is safe because
            the session's committed length is NOT incremented until `commit_window(keep)`
            runs; any rejected tail rows `[start_pos + keep : start_pos + W]` are simply
            overwritten on the next step!
        """
        W = x.shape[0]
        positions = torch.arange(start_pos, start_pos + W, device=x.device, dtype=torch.long)

        q = self.q_proj(x).view(W, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(W, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(W, self.n_kv_heads, self.head_dim)

        q = rope.apply(q, positions)
        k = rope.apply(k, positions)

        # Quantize K, V to INT8 and stage into KV cache at [start_pos : start_pos + W]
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
        return self.o_proj(attn_out.reshape(W, self.n_heads * self.head_dim))


class SharedExpertMLP(nn.Module):
    """Always-resident GPU shared SwiGLU expert (executed alongside routed experts)."""

    def __init__(self, hidden_dim: int, inter_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(hidden_dim, inter_dim, bias=False)
        self.w_up = nn.Linear(hidden_dim, inter_dim, bias=False)
        self.w_down = nn.Linear(inter_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class HybridMoEBlock(nn.Module):
    """One transformer layer: RMSNorm + (GDN or QSA) + RMSNorm + (Router + Shared + Routed MoE)."""

    def __init__(self, cfg: HybridMoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_qsa = cfg.is_qsa_layer(layer_idx)
        self.rms_norm_eps = cfg.rms_norm_eps

        self.norm1 = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.norm2 = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.mixer: nn.Module = QSALayer(cfg) if self.is_qsa else GDNLayer(cfg)

        # Router outputs logits over `n_experts`; bias models realistic Zipfian hot/cold skew
        self.router = nn.Linear(cfg.hidden_dim, cfg.n_experts, bias=True)
        self.shared_expert = SharedExpertMLP(cfg.hidden_dim, cfg.shared_inter_dim)

    def route(self, x_norm: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Top-K expert indices [W, K] and normalized routing weights [W, K]."""
        logits = self.router(x_norm).to(torch.float32)
        top_vals, top_idx = torch.topk(logits, k=top_k, dim=-1)
        weights = torch.softmax(top_vals, dim=-1)
        return top_idx, weights


class HybridMoEDenseModel(nn.Module):
    """Holds all dense (resident) parameters of the Strata-Edu Hybrid MoE model.

    Routed expert weights are intentionally NOT held here — they are packed as Q4_0
    blobs in `ExpertStore` (NVMe + Pinned RAM) and cached in `ExpertCache` (GPU VRAM).
    """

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
        self.final_norm = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)

    def to_compute_device(self, device: torch.device | str, dtype: torch.dtype = torch.float16) -> "HybridMoEDenseModel":
        dev = torch.device(device)
        # Keep float32 on CPU for speed & precision; float16 on CUDA (RTX 4090D)
        target_dtype = torch.float32 if dev.type == "cpu" else dtype
        self.to(device=dev, dtype=target_dtype)
        # Keep PLE lookup table on CPU if requested (mirrors Strata host/NVMe PLE tier)
        if self.ple is not None and self.ple.keep_table_on_cpu:
            self.ple.table = self.ple.table.to(device="cpu", dtype=torch.float16)
        self.rope.to(dev)
        return self


def build_synthetic_model_and_experts(
    cfg: HybridMoEConfig,
    seed: int = 42,
    zipf_skew: float = 1.25,
) -> Tuple[HybridMoEDenseModel, Dict[Tuple[int, int], torch.Tensor]]:
    """Deterministically build a synthetic HybridMoE model + Q4-packed routed experts.

    Why Zipfian router bias?
        In real MoE models (like Qwen3.8-Flash-Next), routing frequency is strongly skewed:
        a hot subset of experts handles 65%–90% of activations. Adding a gentle Zipfian
        router bias makes Strata's STRP profile warmup, VRAM cache hit rate, and online
        adaptive hot/cold swapping behave realistically in teaching demos!
    """
    gen = torch.Generator().manual_seed(seed)
    model = HybridMoEDenseModel(cfg)

    with torch.no_grad():
        scale = 1.0 / math.sqrt(cfg.hidden_dim)
        model.embed.weight.normal_(0.0, scale, generator=gen)
        model.lm_head.weight.normal_(0.0, scale, generator=gen)
        model.final_norm.fill_(1.0)

        if model.ple is not None:
            model.ple.table.copy_(
                torch.randn(cfg.ple_table_size, cfg.ple_dim, generator=gen).mul_(0.05).to(torch.float16)
            )
            model.ple.proj.weight.normal_(0.0, 1.0 / math.sqrt(cfg.ple_dim), generator=gen)
            model.ple.gate.fill_(0.1)

        # Build Zipfian router bias per layer (shuffled hot expert IDs per layer)
        ranks = torch.arange(1, cfg.n_experts + 1, dtype=torch.float32)
        base_zipf_bias = -zipf_skew * torch.log(ranks)

        for layer_idx, block in enumerate(model.layers):
            block.norm1.fill_(1.0)
            block.norm2.fill_(1.0)
            if isinstance(block.mixer, QSALayer):
                for lin in (block.mixer.q_proj, block.mixer.k_proj, block.mixer.v_proj, block.mixer.o_proj):
                    lin.weight.normal_(0.0, scale, generator=gen)
            else:
                assert isinstance(block.mixer, GDNLayer)
                block.mixer.in_proj_qkv.weight.normal_(0.0, scale, generator=gen)
                block.mixer.in_proj_ab.weight.normal_(0.0, scale, generator=gen)
                block.mixer.in_proj_ab.bias.zero_()
                block.mixer.conv_weight.normal_(0.0, 0.25, generator=gen)
                block.mixer.out_proj.weight.normal_(0.0, scale, generator=gen)

            block.router.weight.normal_(0.0, scale * 0.5, generator=gen)
            perm = torch.randperm(cfg.n_experts, generator=gen)
            shuffled_bias = torch.empty_like(base_zipf_bias)
            shuffled_bias[perm] = base_zipf_bias
            block.router.bias.copy_(shuffled_bias)

            block.shared_expert.w_gate.weight.normal_(0.0, scale, generator=gen)
            block.shared_expert.w_up.weight.normal_(0.0, scale, generator=gen)
            block.shared_expert.w_down.weight.normal_(0.0, 1.0 / math.sqrt(cfg.shared_inter_dim), generator=gen)

        # Generate and Q4-pack all (layer, expert) blobs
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

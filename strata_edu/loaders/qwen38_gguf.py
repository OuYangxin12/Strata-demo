"""Loader 2: Exact Qwen3.8-Flash-Next GGUF loader for Strata-Edu.

Directly aligned with Strata's `geometry.hpp`, `layout.cpp`, `gr.hpp`, and `layer.hpp`:
- Reads Qwen3.8 GGUF metadata (`<arch>.embedding_length`, `block_count`,
  `full_attention_interval`, `ssm.*`, `attention.*`, `hyper_connection.*`,
  `expert_count`, `expert_used_count`, `expert_feed_forward_length`, `rope.*`).
- Maps every Qwen3.8 dense tensor into `HybridMoEDenseModel` (HC gated residual,
  exact GDN conv->silu->split + softplus*ssm_a + ssm_norm*sigmoid(z), gated QSA
  with Q/K norm and partial NEOX RoPE, gated shared expert, `output_hc_*`, `output.weight`).
- Streams 3D stacked routed expert tensors `blk.{L}.ffn_{gate,up,down}_exps.weight`
  one expert slice at a time straight into Strata's Q4_0 `STRK` pack file (never
  materializing all 48 x 512 experts in FP32 RAM!).
- Also extracts the embedded GGUF vocabulary (`tokenizer.ggml.tokens`) into a usable tokenizer.
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from strata_edu.model.config import HybridMoEConfig
from strata_edu.model.layers import GDNLayer, HybridMoEDenseModel, QSALayer
from strata_edu.quant.q4 import DEFAULT_GROUP_SIZE, pack_expert_blob
from strata_edu.storage.expert_store import (
    STRK_HEADER_FMT,
    STRK_HEADER_SIZE,
    STRK_MAGIC,
    STRK_VERSION,
    ExpertStore,
)

from .gguf_io import ShardedGGUFReader, write_gguf


def parse_qwen38_gguf_config(
    metadata: Dict[str, Any],
    max_seq_len: Optional[int] = None,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> HybridMoEConfig:
    """Parse Qwen3.8-Flash-Next (`qwen4exp` / `qwen35moe` / `qwen38`) GGUF metadata into `HybridMoEConfig`."""
    arch = str(metadata.get("general.architecture", "qwen4exp"))

    def _get(suffix: str, default: Any = None) -> Any:
        key = f"{arch}.{suffix}"
        if key in metadata:
            return metadata[key]
        if suffix in metadata:
            return metadata[suffix]
        if default is not None:
            return default
        raise KeyError(f"Missing required GGUF metadata key: {key}")

    n_embd = int(_get("embedding_length"))
    n_layers = int(_get("block_count"))
    qsa_interval = int(_get("full_attention_interval", 4))
    tokens_list = metadata.get("tokenizer.ggml.tokens")
    vocab_size = len(tokens_list) if isinstance(tokens_list, list) and tokens_list else int(_get("vocab_size", 248320))

    # GDN geometry
    ssm_state = int(_get("ssm.state_size", 128))
    ssm_k_heads = int(_get("ssm.group_count", 16))
    ssm_v_heads = int(_get("ssm.time_step_rank", 48))
    ssm_d_conv = int(_get("ssm.conv_kernel", 4))

    # QSA geometry
    n_head = int(_get("attention.head_count"))
    n_head_kv = int(_get("attention.head_count_kv", 2))
    head_dim = int(_get("attention.key_length", n_embd // n_head))
    n_rot = int(_get("rope.dimension_count", head_dim))
    rope_theta = float(_get("rope.freq_base", 1e7))
    rms_eps = float(_get("attention.layer_norm_rms_epsilon", 1e-6))

    # Hyper-Connections (4 streams in Qwen3.8-Flash-Next)
    hc = int(_get("hyper_connection.count", 0))
    hc_lr = int(_get("hyper_connection.low_rank", 0))

    # MoE geometry
    n_expert = int(_get("expert_count"))
    top_k = int(_get("expert_used_count", 10))
    n_ff = int(_get("expert_feed_forward_length"))
    n_ff_shexp = int(_get("expert_shared_feed_forward_length", n_ff))

    ctx_len = int(_get("context_length", 32768))
    eff_max_seq = int(max_seq_len) if max_seq_len is not None else min(ctx_len, 4096)

    bos_id = metadata.get("tokenizer.ggml.bos_token_id")
    eos_id = metadata.get("tokenizer.ggml.eos_token_id")

    return HybridMoEConfig(
        arch_family="qwen38_gguf",
        vocab_size=vocab_size,
        n_layers=n_layers,
        hidden_dim=n_embd,
        n_heads=n_head,
        n_kv_heads=n_head_kv,
        head_dim=head_dim,
        qsa_every=qsa_interval,
        use_qk_norm=True,
        qkv_bias=False,
        qsa_gated_q=True,
        gdn_heads=ssm_v_heads,
        gdn_k_heads=ssm_k_heads,
        gdn_head_dim=ssm_state,
        gdn_conv_kernel=ssm_d_conv,
        gdn_exact_qwen38=True,
        hc_count=hc,
        hc_lr=hc_lr,
        n_experts=n_expert,
        top_k=top_k,
        moe_inter_dim=n_ff,
        shared_inter_dim=n_ff_shexp,
        use_shared_expert=True,
        use_shared_expert_gate=True,
        norm_topk_prob=True,
        router_bias=False,
        group_size=group_size,
        use_ple=False,
        max_seq_len=eff_max_seq,
        rope_theta=rope_theta,
        rope_dim=n_rot,
        rope_interleaved=False,
        rms_norm_eps=rms_eps,
        bos_token_id=int(bos_id) if bos_id is not None else None,
        eos_token_id=int(eos_id) if eos_id is not None else None,
    )


def _pack_matches_geometry(pack_path: Path, cfg: HybridMoEConfig) -> bool:
    if not pack_path.exists() or pack_path.stat().st_size < STRK_HEADER_SIZE:
        return False
    with open(pack_path, "rb") as f:
        magic, ver, nl, ne, h, inter, gs, stride = struct.unpack(STRK_HEADER_FMT, f.read(STRK_HEADER_SIZE))
    layout = cfg.expert_layout
    return (
        magic == STRK_MAGIC
        and ver == STRK_VERSION
        and (nl, ne, h, inter, gs, stride)
        == (cfg.n_layers, cfg.n_experts, layout.hidden_dim, layout.inter_dim, layout.group_size, layout.slot_stride)
    )


class _LazyGGUFStore(ExpertStore):
    """Convert routed experts on cache misses using the same Q4 layout as STRK."""

    def __init__(self, path, cfg, capacity, pin):
        super().__init__(cfg.n_layers, cfg.n_experts, cfg.expert_layout,
                         ram_capacity=capacity, pin_memory=pin)
        self.reader = ShardedGGUFReader(path)

    def _read_from_disk(self, layer: int, expert: int) -> torch.Tensor:
        blob = _pack_slice(self.reader, layer, expert, self.layout)
        self.stats.disk_reads += 1
        self.stats.disk_bytes_read += sum(
            self.reader.tensor_info(name).nbytes // self.n_experts for name in _expert_names(layer)
        )
        return blob

    def close(self):
        self.reader.close()
        super().close()


def _expert_names(layer):
    return [f"blk.{layer}.ffn_{part}_exps.weight" for part in ("gate", "up", "down")]


def _pack_slice(reader, layer, expert, layout):
    weights = [reader.read_3d_slice_f32(name, expert) for name in _expert_names(layer)]
    return pack_expert_blob(*weights, layout)


def load_qwen38_gguf_model_and_store(
    gguf_path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    pack_cache_path: Optional[str | os.PathLike[str]] = None,
    max_seq_len: Optional[int] = None,
    ram_capacity: Optional[int] = None,
    device: torch.device | str = "cpu",
    pin_memory: bool = True,
    group_size: int = DEFAULT_GROUP_SIZE,
    verbose: bool = False,
    lazy_experts: bool = False,
    native_experts: bool = False,
    ram_reserve_mib: int = 0,
) -> Tuple[HybridMoEConfig, HybridMoEDenseModel, ExpertStore, Dict[str, Any]]:
    """Load a Qwen3.8-Flash-Next GGUF file (single or multi-shard) into Strata-Edu."""
    if ram_reserve_mib < 0 or (ram_reserve_mib and not native_experts):
        raise ValueError("RAM reserve requires native experts and a nonnegative size")
    first_path = Path(gguf_path[0] if isinstance(gguf_path, (list, tuple)) else gguf_path)
    pack_path = (
        Path(pack_cache_path)
        if pack_cache_path is not None
        else first_path.with_suffix(".strata_edu.strk")
    )

    with ShardedGGUFReader(gguf_path) as reader, torch.no_grad():
        metadata = dict(reader.metadata)
        cfg = parse_qwen38_gguf_config(metadata, max_seq_len=max_seq_len, group_size=group_size)
        layout = cfg.expert_layout
        if native_experts:
            from strata_edu.storage.native_experts import NativeExpertStore, NativeLayout
            if pack_cache_path is not None:
                raise ValueError("Native GGUF experts cannot use a Q4 pack cache")
            native_layout = NativeLayout.inspect(reader, cfg)
        need_repack = not native_experts and not lazy_experts and not _pack_matches_geometry(pack_path, cfg)

        model = HybridMoEDenseModel(cfg)
        if reader.has_tensor("per_layer_token_embd.weight"):
            from strata_edu.model.ple import QwenPLE
            prefix = metadata["general.architecture"] + ".ple."
            model.qwen_ple = QwenPLE(reader, cfg, {
                k[len(prefix):]: v for k, v in metadata.items() if k.startswith(prefix)
            })

        # 1. Global tensors: token_embd, output_hc / output_norm, output.weight
        emb = reader.read_tensor_f32("token_embd.weight")
        model.embed.weight.copy_(emb)

        if cfg.has_hyper_connections and model.output_hc is not None:
            model.output_hc.norm_weight.copy_(reader.read_tensor_f32("output_hc_norm.weight"))
            model.output_hc.down.weight.copy_(reader.read_tensor_f32("output_hc_down.weight"))
            model.output_hc.up.weight.copy_(reader.read_tensor_f32("output_hc_up.weight"))
        elif model.final_norm is not None:
            model.final_norm.copy_(reader.read_tensor_f32("output_norm.weight"))

        if reader.has_tensor("output.weight"):
            model.lm_head.weight.copy_(reader.read_tensor_f32("output.weight"))
        else:
            model.lm_head.weight.copy_(emb)

        # 2. Per-layer dense weights (matching Strata `engine/src/core/layout.cpp`)
        for layer_idx, block in enumerate(model.layers):
            p = f"blk.{layer_idx}"
            if cfg.has_hyper_connections and block.hc_attn is not None and block.hc_ffn is not None:
                block.hc_attn.norm_weight.copy_(reader.read_tensor_f32(f"{p}.hc_attn_norm.weight"))
                block.hc_attn.down.weight.copy_(reader.read_tensor_f32(f"{p}.hc_attn_down.weight"))
                block.hc_attn.up.weight.copy_(reader.read_tensor_f32(f"{p}.hc_attn_up.weight"))
                assert block.hc_attn.inject is not None
                block.hc_attn.inject.weight.copy_(reader.read_tensor_f32(f"{p}.hc_attn_inject.weight"))

                block.hc_ffn.norm_weight.copy_(reader.read_tensor_f32(f"{p}.hc_ffn_norm.weight"))
                block.hc_ffn.down.weight.copy_(reader.read_tensor_f32(f"{p}.hc_ffn_down.weight"))
                block.hc_ffn.up.weight.copy_(reader.read_tensor_f32(f"{p}.hc_ffn_up.weight"))
                assert block.hc_ffn.inject is not None
                block.hc_ffn.inject.weight.copy_(reader.read_tensor_f32(f"{p}.hc_ffn_inject.weight"))
            else:
                assert block.norm1 is not None and block.norm2 is not None
                block.norm1.copy_(reader.read_tensor_f32(f"{p}.attn_norm.weight"))
                block.norm2.copy_(reader.read_tensor_f32(f"{p}.ffn_norm.weight"))

            if block.is_qsa:
                assert isinstance(block.mixer, QSALayer)
                block.mixer.q_proj.weight.copy_(reader.read_tensor_f32(f"{p}.attn_q.weight"))
                block.mixer.k_proj.weight.copy_(reader.read_tensor_f32(f"{p}.attn_k.weight"))
                block.mixer.v_proj.weight.copy_(reader.read_tensor_f32(f"{p}.attn_v.weight"))
                block.mixer.o_proj.weight.copy_(reader.read_tensor_f32(f"{p}.attn_output.weight"))
                if block.mixer.q_norm is not None and block.mixer.k_norm is not None:
                    block.mixer.q_norm.copy_(reader.read_tensor_f32(f"{p}.attn_q_norm.weight"))
                    block.mixer.k_norm.copy_(reader.read_tensor_f32(f"{p}.attn_k_norm.weight"))
            else:
                assert isinstance(block.mixer, GDNLayer)
                block.mixer.in_proj_qkv.weight.copy_(reader.read_tensor_f32(f"{p}.attn_qkv.weight"))
                block.mixer.attn_gate.weight.copy_(reader.read_tensor_f32(f"{p}.attn_gate.weight"))
                block.mixer.out_proj.weight.copy_(reader.read_tensor_f32(f"{p}.ssm_out.weight"))
                block.mixer.conv_weight.copy_(reader.read_tensor_f32(f"{p}.ssm_conv1d.weight"))
                block.mixer.ssm_alpha.weight.copy_(reader.read_tensor_f32(f"{p}.ssm_alpha.weight"))
                block.mixer.ssm_beta.weight.copy_(reader.read_tensor_f32(f"{p}.ssm_beta.weight"))
                block.mixer.ssm_a.copy_(reader.read_tensor_f32(f"{p}.ssm_a"))
                block.mixer.ssm_dt_bias.copy_(reader.read_tensor_f32(f"{p}.ssm_dt.bias"))
                block.mixer.ssm_norm.copy_(reader.read_tensor_f32(f"{p}.ssm_norm.weight"))

            # MoE router + gated shared expert
            block.router.weight.copy_(reader.read_tensor_f32(f"{p}.ffn_gate_inp.weight"))
            if block.shared_expert is not None:
                block.shared_expert.w_gate.weight.copy_(reader.read_tensor_f32(f"{p}.ffn_gate_shexp.weight"))
                block.shared_expert.w_up.weight.copy_(reader.read_tensor_f32(f"{p}.ffn_up_shexp.weight"))
                block.shared_expert.w_down.weight.copy_(reader.read_tensor_f32(f"{p}.ffn_down_shexp.weight"))
                if block.shared_expert.gate is not None:
                    sg = reader.read_tensor_f32(f"{p}.ffn_gate_inp_shexp.weight")
                    block.shared_expert.gate.weight.copy_(sg.reshape(1, cfg.hidden_dim))

        # 3. Stream 3D stacked routed experts one expert slice at a time into STRK Q4_0 pack
        if need_repack:
            pack_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = pack_path.with_suffix(pack_path.suffix + ".tmp")
            header = struct.pack(
                STRK_HEADER_FMT,
                STRK_MAGIC,
                STRK_VERSION,
                cfg.n_layers,
                cfg.n_experts,
                layout.hidden_dim,
                layout.inter_dim,
                layout.group_size,
                layout.slot_stride,
            )
            with open(tmp, "wb") as f:
                f.write(header)
                for layer_idx in range(cfg.n_layers):
                    if verbose:
                        print(f"[Qwen3.8 GGUF Pack] Repacking layer {layer_idx + 1}/{cfg.n_layers} ({cfg.n_experts} experts)...")
                    for eid in range(cfg.n_experts):
                        blob = _pack_slice(reader, layer_idx, eid, layout)
                        f.write(blob.numpy().tobytes())
            os.replace(tmp, pack_path)

    dev = torch.device(device)
    model.to_compute_device(dev)
    if native_experts:
        store = NativeExpertStore(gguf_path, cfg, native_layout,
                                  2048 if ram_capacity is None else ram_capacity,
                                  pin_memory and dev.type == "cuda", ram_reserve_mib * 2**20)
    elif lazy_experts:
        store = _LazyGGUFStore(gguf_path, cfg, ram_capacity if ram_capacity is not None else 128,
                               pin_memory and dev.type == "cuda")
    else:
        store = ExpertStore.from_pack(pack_path, ram_capacity=ram_capacity, pin_memory=(pin_memory and dev.type == "cuda"))
    return cfg, model, store, metadata


def write_synthetic_qwen38_gguf(
    dst_path: str | os.PathLike[str],
    cfg: Optional[HybridMoEConfig] = None,
    seed: int = 42,
    expert_qtype: str = "Q4_0",
) -> Path:
    """Create a genuine binary Qwen3.8-Flash-Next GGUF v3 file with exact Strata tensor names & shapes."""
    cfg = cfg or HybridMoEConfig.qwen38_tiny_gguf()
    gen = torch.Generator().manual_seed(seed)
    arch = "qwen4exp"

    # Build minimal readable byte-level vocab inside GGUF metadata
    vocab_tokens = ["<bos>", "<eos>", "<pad>", "<unk>"] + [
        chr(b) if 32 <= b < 127 else f"<0x{b:02X}>" for b in range(256)
    ]
    while len(vocab_tokens) < cfg.vocab_size:
        vocab_tokens.append(f"<tok_{len(vocab_tokens)}>")

    metadata: Dict[str, Any] = {
        "general.architecture": arch,
        "general.name": "Qwen3.8-Flash-Next-Tiny-Edu",
        f"{arch}.embedding_length": cfg.hidden_dim,
        f"{arch}.block_count": cfg.n_layers,
        f"{arch}.full_attention_interval": cfg.qsa_every,
        f"{arch}.context_length": cfg.max_seq_len,
        f"{arch}.attention.head_count": cfg.n_heads,
        f"{arch}.attention.head_count_kv": cfg.n_kv_heads,
        f"{arch}.attention.key_length": cfg.head_dim,
        f"{arch}.attention.layer_norm_rms_epsilon": cfg.rms_norm_eps,
        f"{arch}.rope.dimension_count": cfg.effective_rope_dim,
        f"{arch}.rope.freq_base": cfg.rope_theta,
        f"{arch}.ssm.state_size": cfg.gdn_head_dim,
        f"{arch}.ssm.group_count": cfg.effective_gdn_k_heads,
        f"{arch}.ssm.time_step_rank": cfg.gdn_heads,
        f"{arch}.ssm.conv_kernel": cfg.gdn_conv_kernel,
        f"{arch}.hyper_connection.count": cfg.hc_count,
        f"{arch}.hyper_connection.low_rank": cfg.hc_lr,
        f"{arch}.expert_count": cfg.n_experts,
        f"{arch}.expert_used_count": cfg.top_k,
        f"{arch}.expert_feed_forward_length": cfg.moe_inter_dim,
        f"{arch}.expert_shared_feed_forward_length": cfg.shared_inter_dim,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": vocab_tokens,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
    }

    s = 1.0 / math.sqrt(cfg.hidden_dim)
    hc_dim = cfg.hc_count * cfg.hidden_dim
    tensors: Dict[str, Tuple[torch.Tensor, str]] = {
        "token_embd.weight": (torch.randn(cfg.vocab_size, cfg.hidden_dim, generator=gen) * s, "F16"),
        "output.weight": (torch.randn(cfg.vocab_size, cfg.hidden_dim, generator=gen) * s, "F16"),
    }
    if cfg.has_hyper_connections:
        tensors["output_hc_norm.weight"] = (torch.ones(hc_dim), "F32")
        tensors["output_hc_down.weight"] = (torch.randn(cfg.hc_lr, hc_dim, generator=gen) * (s * 0.5), "BF16")
        tensors["output_hc_up.weight"] = (torch.randn(hc_dim, cfg.hc_lr, generator=gen) * (1.0 / math.sqrt(cfg.hc_lr)), "BF16")
    else:
        tensors["output_norm.weight"] = (torch.ones(cfg.hidden_dim), "F32")

    for l in range(cfg.n_layers):
        p = f"blk.{l}"
        if cfg.has_hyper_connections:
            for sub in ("attn", "ffn"):
                tensors[f"{p}.hc_{sub}_norm.weight"] = (torch.ones(hc_dim), "F32")
                tensors[f"{p}.hc_{sub}_down.weight"] = (torch.randn(cfg.hc_lr, hc_dim, generator=gen) * (s * 0.5), "BF16")
                tensors[f"{p}.hc_{sub}_up.weight"] = (torch.randn(hc_dim, cfg.hc_lr, generator=gen) * (1.0 / math.sqrt(cfg.hc_lr)), "BF16")
                tensors[f"{p}.hc_{sub}_inject.weight"] = (torch.randn(cfg.hc_count, hc_dim, generator=gen) * (s * 0.2), "BF16")
        else:
            tensors[f"{p}.attn_norm.weight"] = (torch.ones(cfg.hidden_dim), "F32")
            tensors[f"{p}.ffn_norm.weight"] = (torch.ones(cfg.hidden_dim), "F32")

        if cfg.is_qsa_layer(l):
            tensors[f"{p}.attn_q.weight"] = (torch.randn(2 * cfg.n_heads * cfg.head_dim, cfg.hidden_dim, generator=gen) * s, "F16")
            tensors[f"{p}.attn_k.weight"] = (torch.randn(cfg.n_kv_heads * cfg.head_dim, cfg.hidden_dim, generator=gen) * s, "F16")
            tensors[f"{p}.attn_v.weight"] = (torch.randn(cfg.n_kv_heads * cfg.head_dim, cfg.hidden_dim, generator=gen) * s, "F16")
            tensors[f"{p}.attn_output.weight"] = (torch.randn(cfg.hidden_dim, cfg.n_heads * cfg.head_dim, generator=gen) * s, "F16")
            tensors[f"{p}.attn_q_norm.weight"] = (torch.ones(cfg.head_dim), "F32")
            tensors[f"{p}.attn_k_norm.weight"] = (torch.ones(cfg.head_dim), "F32")
        else:
            conv_ch = cfg.gdn_conv_channels
            v_dim = cfg.gdn_value_dim
            tensors[f"{p}.attn_qkv.weight"] = (torch.randn(conv_ch, cfg.hidden_dim, generator=gen) * s, "F16")
            tensors[f"{p}.attn_gate.weight"] = (torch.randn(v_dim, cfg.hidden_dim, generator=gen) * s, "F16")
            tensors[f"{p}.ssm_out.weight"] = (torch.randn(cfg.hidden_dim, v_dim, generator=gen) * s, "F16")
            tensors[f"{p}.ssm_conv1d.weight"] = (torch.randn(conv_ch, cfg.gdn_conv_kernel, generator=gen) * 0.25, "F32")
            tensors[f"{p}.ssm_alpha.weight"] = (torch.randn(cfg.gdn_heads, cfg.hidden_dim, generator=gen) * s, "BF16")
            tensors[f"{p}.ssm_beta.weight"] = (torch.randn(cfg.gdn_heads, cfg.hidden_dim, generator=gen) * s, "BF16")
            tensors[f"{p}.ssm_a"] = (torch.full((cfg.gdn_heads,), -0.5), "F32")
            tensors[f"{p}.ssm_dt.bias"] = (torch.zeros(cfg.gdn_heads), "F32")
            tensors[f"{p}.ssm_norm.weight"] = (torch.ones(cfg.gdn_head_dim), "F32")

        tensors[f"{p}.ffn_gate_inp.weight"] = (torch.randn(cfg.n_experts, cfg.hidden_dim, generator=gen) * s, "BF16")
        tensors[f"{p}.ffn_gate_shexp.weight"] = (torch.randn(cfg.shared_inter_dim, cfg.hidden_dim, generator=gen) * s, "F16")
        tensors[f"{p}.ffn_up_shexp.weight"] = (torch.randn(cfg.shared_inter_dim, cfg.hidden_dim, generator=gen) * s, "F16")
        tensors[f"{p}.ffn_down_shexp.weight"] = (torch.randn(cfg.hidden_dim, cfg.shared_inter_dim, generator=gen) * s, "F16")
        tensors[f"{p}.ffn_gate_inp_shexp.weight"] = (torch.randn(cfg.hidden_dim, generator=gen) * s, "BF16")

        # 3D stacked routed experts: PyTorch shape [n_experts, out, in] -> GGUF shape [in, out, n_experts]
        tensors[f"{p}.ffn_gate_exps.weight"] = (
            torch.randn(cfg.n_experts, cfg.moe_inter_dim, cfg.hidden_dim, generator=gen) * s,
            expert_qtype,
        )
        tensors[f"{p}.ffn_up_exps.weight"] = (
            torch.randn(cfg.n_experts, cfg.moe_inter_dim, cfg.hidden_dim, generator=gen) * s,
            expert_qtype,
        )
        tensors[f"{p}.ffn_down_exps.weight"] = (
            torch.randn(cfg.n_experts, cfg.hidden_dim, cfg.moe_inter_dim, generator=gen) * s,
            expert_qtype,
        )

    return write_gguf(dst_path, metadata, tensors)

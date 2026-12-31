"""Loader 1: Real HuggingFace Small-MoE (`safetensors`) loader for Strata-Edu.

Supported HuggingFace Sparse MoE model families (auto-detected from `config.json`):
- `qwen3_moe` (e.g. Qwen3-30B-A3B): GQA + Q/K RMSNorm, no QKV bias, no shared expert, `norm_topk_prob=True`
- `qwen2_moe` (e.g. Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B): GQA + QKV bias + gated shared expert
- `olmoe`     (e.g. OLMoE-1B-7B): GQA + Q/K RMSNorm, no shared expert

Streaming conversion:
- Dense weights (embedding, norms, QKV/O, routers, optional shared experts, lm_head)
  are loaded directly into `HybridMoEDenseModel` on the compute device.
- Routed experts (`model.layers.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}.weight`)
  are streamed layer-by-layer from `.safetensors`, quantized to Group-32 Q4_0 `ExpertBlob`s,
  and written to a reusable `STRK` pack on disk for Strata's 3-tier `ExpertStore` + `ExpertCache`!
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from strata_edu.model.config import HybridMoEConfig
from strata_edu.model.layers import HybridMoEDenseModel, QSALayer
from strata_edu.quant.q4 import DEFAULT_GROUP_SIZE, ExpertBlobLayout, pack_expert_blob
from strata_edu.storage.expert_store import (
    STRK_HEADER_FMT,
    STRK_HEADER_SIZE,
    STRK_MAGIC,
    STRK_VERSION,
    ExpertStore,
)

from .safetensors_io import ShardedSafetensorsReader, save_safetensors


def parse_hf_moe_config(
    config_json: Dict[str, object],
    max_seq_len: Optional[int] = None,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> HybridMoEConfig:
    """Parse a HuggingFace `config.json` (`qwen3_moe`, `qwen2_moe`, `olmoe`, etc.) into `HybridMoEConfig`."""
    model_type = str(config_json.get("model_type", "")).lower()
    if model_type not in ("qwen3_moe", "qwen2_moe", "olmoe", "mixtral"):
        raise ValueError(
            f"Unsupported HF MoE model_type={model_type!r}. "
            "Supported: qwen3_moe (Qwen3-30B-A3B), qwen2_moe (Qwen1.5-MoE-A2.7B), olmoe (OLMoE-1B-7B)."
        )

    hidden_dim = int(config_json["hidden_size"])
    n_layers = int(config_json["num_hidden_layers"])
    n_heads = int(config_json["num_attention_heads"])
    n_kv_heads = int(config_json.get("num_key_value_heads", n_heads))
    head_dim = int(config_json.get("head_dim", hidden_dim // n_heads))
    vocab_size = int(config_json["vocab_size"])

    n_experts = int(config_json.get("num_experts", config_json.get("num_local_experts", 0)))
    top_k = int(config_json.get("num_experts_per_tok", 2))
    moe_inter_dim = int(config_json.get("moe_intermediate_size", config_json.get("intermediate_size", hidden_dim)))
    shared_inter_dim = int(config_json.get("shared_expert_intermediate_size", 0))

    use_qk_norm = model_type in ("qwen3_moe", "olmoe")
    qkv_bias = model_type == "qwen2_moe" or bool(config_json.get("attention_bias", False))
    use_shared_expert = shared_inter_dim > 0
    use_shared_gate = use_shared_expert and (model_type == "qwen2_moe")
    norm_topk_prob = bool(config_json.get("norm_topk_prob", model_type in ("qwen3_moe", "olmoe")))

    raw_max_pos = int(config_json.get("max_position_embeddings", 4096))
    eff_max_seq = int(max_seq_len) if max_seq_len is not None else min(raw_max_pos, 4096)

    bos_id = config_json.get("bos_token_id")
    eos_id = config_json.get("eos_token_id")
    if isinstance(eos_id, list):
        eos_id = eos_id[0] if eos_id else None

    return HybridMoEConfig(
        arch_family="hf_moe",
        vocab_size=vocab_size,
        n_layers=n_layers,
        hidden_dim=hidden_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        qsa_every=1,  # Standard HF MoE: all layers use full GQA attention
        use_qk_norm=use_qk_norm,
        qkv_bias=qkv_bias,
        qsa_gated_q=False,
        gdn_heads=1,
        gdn_head_dim=16,
        gdn_conv_kernel=4,
        gdn_exact_qwen38=False,
        hc_count=0,
        hc_lr=0,
        n_experts=n_experts,
        top_k=top_k,
        moe_inter_dim=moe_inter_dim,
        shared_inter_dim=shared_inter_dim if use_shared_expert else moe_inter_dim,
        use_shared_expert=use_shared_expert,
        use_shared_expert_gate=use_shared_gate,
        norm_topk_prob=norm_topk_prob,
        router_bias=False,
        group_size=group_size,
        use_ple=False,
        max_seq_len=eff_max_seq,
        rope_theta=float(config_json.get("rope_theta", 10000.0)),
        rope_dim=head_dim,
        rope_interleaved=False,  # HF Qwen/OLMoE use NEOX half-split RoPE
        rms_norm_eps=float(config_json.get("rms_norm_eps", 1e-6)),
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


def load_hf_moe_model_and_store(
    model_dir: str | os.PathLike[str],
    pack_cache_path: Optional[str | os.PathLike[str]] = None,
    max_seq_len: Optional[int] = None,
    ram_capacity: Optional[int] = None,
    device: torch.device | str = "cpu",
    pin_memory: bool = True,
    group_size: int = DEFAULT_GROUP_SIZE,
    verbose: bool = False,
) -> Tuple[HybridMoEConfig, HybridMoEDenseModel, ExpertStore]:
    """Load a HuggingFace Small-MoE directory (`config.json` + `.safetensors`) into Strata-Edu."""
    root = Path(model_dir)
    cfg_raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg = parse_hf_moe_config(cfg_raw, max_seq_len=max_seq_len, group_size=group_size)
    layout = cfg.expert_layout

    pack_path = Path(pack_cache_path) if pack_cache_path is not None else (root / "strata_edu_experts.strk")
    need_repack = not _pack_matches_geometry(pack_path, cfg)

    model = HybridMoEDenseModel(cfg)

    with ShardedSafetensorsReader(root) as reader, torch.no_grad():
        # 1. Embeddings & LM head
        embed_w = reader.get_tensor("model.embed_tokens.weight", dtype=torch.float32)
        model.embed.weight.copy_(embed_w)
        model.final_norm.copy_(reader.get_tensor("model.norm.weight", dtype=torch.float32))
        if reader.has_tensor("lm_head.weight"):
            model.lm_head.weight.copy_(reader.get_tensor("lm_head.weight", dtype=torch.float32))
        else:
            # Tied word embeddings
            model.lm_head.weight.copy_(embed_w)

        # 2. Per-layer dense weights
        for layer_idx, block in enumerate(model.layers):
            prefix = f"model.layers.{layer_idx}"
            assert block.norm1 is not None and block.norm2 is not None
            block.norm1.copy_(reader.get_tensor(f"{prefix}.input_layernorm.weight", dtype=torch.float32))
            block.norm2.copy_(reader.get_tensor(f"{prefix}.post_attention_layernorm.weight", dtype=torch.float32))

            assert isinstance(block.mixer, QSALayer)
            block.mixer.q_proj.weight.copy_(reader.get_tensor(f"{prefix}.self_attn.q_proj.weight", dtype=torch.float32))
            block.mixer.k_proj.weight.copy_(reader.get_tensor(f"{prefix}.self_attn.k_proj.weight", dtype=torch.float32))
            block.mixer.v_proj.weight.copy_(reader.get_tensor(f"{prefix}.self_attn.v_proj.weight", dtype=torch.float32))
            block.mixer.o_proj.weight.copy_(reader.get_tensor(f"{prefix}.self_attn.o_proj.weight", dtype=torch.float32))

            if cfg.qkv_bias:
                for proj_name, lin in (
                    ("q_proj", block.mixer.q_proj),
                    ("k_proj", block.mixer.k_proj),
                    ("v_proj", block.mixer.v_proj),
                ):
                    b_key = f"{prefix}.self_attn.{proj_name}.bias"
                    if lin.bias is not None and reader.has_tensor(b_key):
                        lin.bias.copy_(reader.get_tensor(b_key, dtype=torch.float32))

            if cfg.use_qk_norm and block.mixer.q_norm is not None and block.mixer.k_norm is not None:
                qn = reader.get_tensor(f"{prefix}.self_attn.q_norm.weight", dtype=torch.float32)
                kn = reader.get_tensor(f"{prefix}.self_attn.k_norm.weight", dtype=torch.float32)
                # OLMoE stores [n_heads * head_dim]; Qwen3-MoE stores [head_dim]
                if qn.numel() == cfg.n_heads * cfg.head_dim:
                    qn = qn.view(cfg.n_heads, cfg.head_dim).mean(dim=0)
                if kn.numel() == cfg.n_kv_heads * cfg.head_dim:
                    kn = kn.view(cfg.n_kv_heads, cfg.head_dim).mean(dim=0)
                block.mixer.q_norm.copy_(qn)
                block.mixer.k_norm.copy_(kn)

            # Router weight
            block.router.weight.copy_(reader.get_tensor(f"{prefix}.mlp.gate.weight", dtype=torch.float32))

            # Optional shared expert (Qwen2-MoE / Qwen1.5-MoE)
            if block.shared_expert is not None:
                block.shared_expert.w_gate.weight.copy_(
                    reader.get_tensor(f"{prefix}.mlp.shared_expert.gate_proj.weight", dtype=torch.float32)
                )
                block.shared_expert.w_up.weight.copy_(
                    reader.get_tensor(f"{prefix}.mlp.shared_expert.up_proj.weight", dtype=torch.float32)
                )
                block.shared_expert.w_down.weight.copy_(
                    reader.get_tensor(f"{prefix}.mlp.shared_expert.down_proj.weight", dtype=torch.float32)
                )
                if block.shared_expert.gate is not None:
                    sg = reader.get_tensor(f"{prefix}.mlp.shared_expert_gate.weight", dtype=torch.float32)
                    block.shared_expert.gate.weight.copy_(sg.reshape(1, cfg.hidden_dim))

        # 3. Stream routed experts layer-by-layer into STRK Q4_0 pack on disk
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
                        print(f"[HF-MoE Pack] Quantizing layer {layer_idx + 1}/{cfg.n_layers} ({cfg.n_experts} experts)...")
                    prefix = f"model.layers.{layer_idx}.mlp.experts"
                    for eid in range(cfg.n_experts):
                        wg = reader.get_tensor(f"{prefix}.{eid}.gate_proj.weight", dtype=torch.float32)
                        wu = reader.get_tensor(f"{prefix}.{eid}.up_proj.weight", dtype=torch.float32)
                        wd = reader.get_tensor(f"{prefix}.{eid}.down_proj.weight", dtype=torch.float32)
                        blob = pack_expert_blob(wg, wu, wd, layout)
                        f.write(blob.numpy().tobytes())
            os.replace(tmp, pack_path)

    dev = torch.device(device)
    model.to_compute_device(dev)
    store = ExpertStore.from_pack(pack_path, ram_capacity=ram_capacity, pin_memory=(pin_memory and dev.type == "cuda"))
    return cfg, model, store


def write_synthetic_hf_moe_checkpoint(
    dst_dir: str | os.PathLike[str],
    model_type: str = "qwen3_moe",
    seed: int = 42,
) -> Path:
    """Create a tiny, genuine HuggingFace-format Small-MoE checkpoint (`config.json` + `model.safetensors`).

    Useful for offline testing & teaching without downloading multi-GB weights.
    """
    out = Path(dst_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)

    hidden = 64
    n_layers = 2
    n_heads = 4
    n_kv_heads = 2
    head_dim = 16
    n_experts = 8
    top_k = 2
    moe_inter = 64
    vocab = 320
    has_shared = model_type == "qwen2_moe"
    has_qkv_bias = model_type == "qwen2_moe"
    has_qk_norm = model_type in ("qwen3_moe", "olmoe")

    cfg_json = {
        "model_type": model_type,
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": 64 if has_shared else 0,
        "norm_topk_prob": True,
        "max_position_embeddings": 512,
        "rope_theta": 1000000.0 if model_type == "qwen3_moe" else 10000.0,
        "rms_norm_eps": 1e-6,
        "bos_token_id": 0,
        "eos_token_id": 1,
    }
    (out / "config.json").write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")

    s = 1.0 / math.sqrt(hidden)
    tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn(vocab, hidden, generator=gen) * s).to(torch.float16),
        "model.norm.weight": torch.ones(hidden, dtype=torch.float32),
        "lm_head.weight": (torch.randn(vocab, hidden, generator=gen) * s).to(torch.float16),
    }

    for l in range(n_layers):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = (torch.randn(n_heads * head_dim, hidden, generator=gen) * s).to(torch.float16)
        tensors[f"{p}.self_attn.k_proj.weight"] = (torch.randn(n_kv_heads * head_dim, hidden, generator=gen) * s).to(torch.float16)
        tensors[f"{p}.self_attn.v_proj.weight"] = (torch.randn(n_kv_heads * head_dim, hidden, generator=gen) * s).to(torch.float16)
        tensors[f"{p}.self_attn.o_proj.weight"] = (torch.randn(hidden, n_heads * head_dim, generator=gen) * s).to(torch.float16)
        if has_qkv_bias:
            tensors[f"{p}.self_attn.q_proj.bias"] = torch.zeros(n_heads * head_dim, dtype=torch.float16)
            tensors[f"{p}.self_attn.k_proj.bias"] = torch.zeros(n_kv_heads * head_dim, dtype=torch.float16)
            tensors[f"{p}.self_attn.v_proj.bias"] = torch.zeros(n_kv_heads * head_dim, dtype=torch.float16)
        if has_qk_norm:
            tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones(head_dim, dtype=torch.float32)
            tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones(head_dim, dtype=torch.float32)

        tensors[f"{p}.mlp.gate.weight"] = (torch.randn(n_experts, hidden, generator=gen) * s).to(torch.float16)
        if has_shared:
            tensors[f"{p}.mlp.shared_expert.gate_proj.weight"] = (torch.randn(64, hidden, generator=gen) * s).to(torch.float16)
            tensors[f"{p}.mlp.shared_expert.up_proj.weight"] = (torch.randn(64, hidden, generator=gen) * s).to(torch.float16)
            tensors[f"{p}.mlp.shared_expert.down_proj.weight"] = (torch.randn(hidden, 64, generator=gen) * s).to(torch.float16)
            tensors[f"{p}.mlp.shared_expert_gate.weight"] = (torch.randn(1, hidden, generator=gen) * s).to(torch.float16)

        for e in range(n_experts):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (torch.randn(moe_inter, hidden, generator=gen) * s).to(torch.float16)
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = (torch.randn(moe_inter, hidden, generator=gen) * s).to(torch.float16)
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = (torch.randn(hidden, moe_inter, generator=gen) * s).to(torch.float16)

    save_safetensors(out / "model.safetensors", tensors)
    return out

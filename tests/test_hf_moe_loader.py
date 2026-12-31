"""Tests for Loader 1: HuggingFace Small-MoE (`qwen3_moe`, `qwen2_moe`, `olmoe`) safetensors loader."""

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from strata_edu.loaders.hf_moe import write_synthetic_hf_moe_checkpoint
from strata_edu.loaders.safetensors_io import ShardedSafetensorsReader, save_safetensors
from strata_edu.runtime.engine import StrataEngine


def _hf_moe_fp32_reference_logits(model_dir: Path, token_ids: list[int]) -> torch.Tensor:
    """Independent textbook HuggingFace FP32 forward pass (no Q4/INT8 quantization) as numerical oracle."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_type = cfg["model_type"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    n_experts = cfg["num_experts"]
    top_k = cfg["num_experts_per_tok"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    has_shared = cfg.get("shared_expert_intermediate_size", 0) > 0
    has_qk_norm = model_type in ("qwen3_moe", "olmoe")
    has_bias = model_type == "qwen2_moe"

    def _rms(x, w):
        r = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return x * r * w

    def _rope_neox(x, pos):
        half = head_dim // 2
        inv = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        freqs = torch.outer(pos.to(torch.float32), inv)
        c, s = freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    with ShardedSafetensorsReader(model_dir) as r:
        T = len(token_ids)
        pos = torch.arange(T)
        x = r.get_tensor("model.embed_tokens.weight", torch.float32)[token_ids]

        for l in range(n_layers):
            p = f"model.layers.{l}"
            h = _rms(x, r.get_tensor(f"{p}.input_layernorm.weight", torch.float32))
            q = F.linear(
                h,
                r.get_tensor(f"{p}.self_attn.q_proj.weight", torch.float32),
                r.get_tensor(f"{p}.self_attn.q_proj.bias", torch.float32) if has_bias else None,
            ).view(T, n_heads, head_dim)
            k = F.linear(
                h,
                r.get_tensor(f"{p}.self_attn.k_proj.weight", torch.float32),
                r.get_tensor(f"{p}.self_attn.k_proj.bias", torch.float32) if has_bias else None,
            ).view(T, n_kv, head_dim)
            v = F.linear(
                h,
                r.get_tensor(f"{p}.self_attn.v_proj.weight", torch.float32),
                r.get_tensor(f"{p}.self_attn.v_proj.bias", torch.float32) if has_bias else None,
            ).view(T, n_kv, head_dim)

            if has_qk_norm:
                q = _rms(q, r.get_tensor(f"{p}.self_attn.q_norm.weight", torch.float32))
                k = _rms(k, r.get_tensor(f"{p}.self_attn.k_norm.weight", torch.float32))

            q = _rope_neox(q, pos)
            k = _rope_neox(k, pos)
            k_rep = k.repeat_interleave(n_heads // n_kv, dim=1)
            v_rep = v.repeat_interleave(n_heads // n_kv, dim=1)

            scores = torch.einsum("thd,shd->hts", q, k_rep) / math.sqrt(head_dim)
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
            attn = torch.einsum("hts,shd->thd", torch.softmax(scores, dim=-1), v_rep)
            x = x + F.linear(attn.reshape(T, n_heads * head_dim), r.get_tensor(f"{p}.self_attn.o_proj.weight", torch.float32))

            h2 = _rms(x, r.get_tensor(f"{p}.post_attention_layernorm.weight", torch.float32))
            probs = torch.softmax(F.linear(h2, r.get_tensor(f"{p}.mlp.gate.weight", torch.float32)), dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)

            moe_out = torch.zeros_like(h2)
            for t in range(T):
                for j in range(top_k):
                    eid = int(ti[t, j].item())
                    wg = r.get_tensor(f"{p}.mlp.experts.{eid}.gate_proj.weight", torch.float32)
                    wu = r.get_tensor(f"{p}.mlp.experts.{eid}.up_proj.weight", torch.float32)
                    wd = r.get_tensor(f"{p}.mlp.experts.{eid}.down_proj.weight", torch.float32)
                    moe_out[t] += tw[t, j] * F.linear(F.silu(F.linear(h2[t], wg)) * F.linear(h2[t], wu), wd)

            if has_shared:
                sg = r.get_tensor(f"{p}.mlp.shared_expert.gate_proj.weight", torch.float32)
                su = r.get_tensor(f"{p}.mlp.shared_expert.up_proj.weight", torch.float32)
                sd = r.get_tensor(f"{p}.mlp.shared_expert.down_proj.weight", torch.float32)
                sh_out = F.linear(F.silu(F.linear(h2, sg)) * F.linear(h2, su), sd)
                sh_gate = torch.sigmoid(F.linear(h2, r.get_tensor(f"{p}.mlp.shared_expert_gate.weight", torch.float32)))
                moe_out = moe_out + sh_out * sh_gate
            x = x + moe_out

        x = _rms(x, r.get_tensor("model.norm.weight", torch.float32))
        return F.linear(x, r.get_tensor("lm_head.weight", torch.float32))


@pytest.mark.parametrize("model_type", ["qwen3_moe", "qwen2_moe", "olmoe"])
def test_hf_moe_loader_parity_and_speculative_decode(tmp_path: Path, model_type: str):
    ckpt_dir = write_synthetic_hf_moe_checkpoint(tmp_path / model_type, model_type=model_type, seed=17)
    prompt = [4, 12, 25, 38, 12, 25, 38, 50]

    ref_logits = _hf_moe_fp32_reference_logits(ckpt_dir, prompt)

    engine = StrataEngine.from_hf_moe(ckpt_dir, vram_slots=8, device="cpu", backend="torch")
    try:
        # Compare final-token logits against unquantized FP32 HuggingFace oracle
        res = engine.verifier.verify_window(engine.session, prompt, temperature=0.0)
        cos = F.cosine_similarity(ref_logits[-1], res.logits[-1].float(), dim=0).item()
        assert cos > 0.985, f"{model_type} cosine similarity too low: {cos}"

        # End-to-end speculative vs normal decode exact parity
        engine.reset_session()
        r_plain = engine.generate(prompt, max_new_tokens=10, use_spec=False, reuse_prefix=False, adapt_every=0)
        r_spec = engine.generate(prompt, max_new_tokens=10, use_spec=True, max_draft=3, reuse_prefix=False, adapt_every=0)
        assert r_spec.output_tokens == r_plain.output_tokens
        assert (ckpt_dir / "strata_edu_experts.strk").exists()
    finally:
        engine.close()

    # Second load reuses cached STRK pack cleanly
    engine2 = StrataEngine.from_hf_moe(ckpt_dir, vram_slots=8, device="cpu", backend="torch")
    try:
        r2 = engine2.generate(prompt, max_new_tokens=10, use_spec=False, reuse_prefix=False, adapt_every=0)
        assert r2.output_tokens == r_plain.output_tokens
    finally:
        engine2.close()


def test_sharded_safetensors_index_loading(tmp_path: Path):
    base_dir = write_synthetic_hf_moe_checkpoint(tmp_path / "single", model_type="qwen3_moe", seed=33)
    sharded_dir = tmp_path / "sharded"
    sharded_dir.mkdir()
    (sharded_dir / "config.json").write_text((base_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")

    # Split tensors across 2 shards with a standard `model.safetensors.index.json`
    shard1, shard2 = {}, {}
    weight_map = {}
    with ShardedSafetensorsReader(base_dir) as r:
        for i, name in enumerate(sorted(r.keys())):
            if i % 2 == 0:
                shard1[name] = r.get_tensor(name)
                weight_map[name] = "model-00001-of-00002.safetensors"
            else:
                shard2[name] = r.get_tensor(name)
                weight_map[name] = "model-00002-of-00002.safetensors"

    save_safetensors(sharded_dir / "model-00001-of-00002.safetensors", shard1)
    save_safetensors(sharded_dir / "model-00002-of-00002.safetensors", shard2)
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )

    e_single = StrataEngine.from_hf_moe(base_dir, vram_slots=8, device="cpu", backend="torch")
    e_shard = StrataEngine.from_hf_moe(sharded_dir, vram_slots=8, device="cpu", backend="torch")
    try:
        prompt = [5, 10, 15, 20, 25]
        r1 = e_single.generate(prompt, max_new_tokens=6, use_spec=False, adapt_every=0)
        r2 = e_shard.generate(prompt, max_new_tokens=6, use_spec=False, adapt_every=0)
        assert r1.output_tokens == r2.output_tokens
    finally:
        e_single.close()
        e_shard.close()

"""Tests for Loader 2: Exact Qwen3.8-Flash-Next GGUF v3 reader, tokenizer, layer math, and StrataEngine."""

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from strata_edu.loaders.gguf_io import ShardedGGUFReader, dequantize_ggml, quantize_ggml_q4_0, write_gguf
from strata_edu.loaders.qwen38_gguf import parse_qwen38_gguf_config, write_synthetic_qwen38_gguf
from strata_edu.model.config import HybridMoEConfig
from strata_edu.runtime.engine import StrataEngine
from strata_edu.serve.tokenizer import GGUFVocabTokenizer


def _qwen38_fp32_reference_logits(gguf_path: Path, token_ids: list[int]) -> torch.Tensor:
    """Independent FP32 reference of Qwen3.8-Flash-Next (`gr.hpp` + `layer.hpp` + `qsa.hpp`)."""
    with ShardedGGUFReader(gguf_path) as r:
        cfg = parse_qwen38_gguf_config(r.metadata)
        eps = cfg.rms_norm_eps
        hc = cfg.hc_count
        D = cfg.hidden_dim
        T = len(token_ids)

        def _rms(x, w):
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

        def _gr_read(R, wn, wd, wu, wi=None):
            # R: [T, hc, D]
            xn = (R * torch.rsqrt(R.pow(2).mean(dim=-1, keepdim=True) + eps) * wn.view(1, hc, D)).reshape(T, hc * D)
            lo = F.silu(F.linear(xn, wd) / float(hc))
            gate = torch.sigmoid(F.linear(lo, wu))
            mixed = (xn * gate).view(T, hc, D).mean(dim=1)
            inj = F.linear(xn, wi) if wi is not None else None
            return mixed, inj

        def _gr_write(R, block_out, inj):
            w = (2.0 * torch.sigmoid(inj / float(hc))).unsqueeze(-1)
            return R + block_out.unsqueeze(1) * w

        def _rope_partial(x, pos):
            n_rot = cfg.effective_rope_dim
            half = n_rot // 2
            inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, dtype=torch.float32) / half))
            freqs = torch.outer(pos.to(torch.float32), inv)
            c, s = freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)
            xr, xp = x[..., :n_rot], x[..., n_rot:]
            y1 = xr[..., :half] * c - xr[..., half:] * s
            y2 = xr[..., half:] * c + xr[..., :half] * s
            return torch.cat([y1, y2, xp], dim=-1)

        emb = r.read_tensor_f32("token_embd.weight")[token_ids]  # [T, D]
        R = emb.unsqueeze(1).expand(T, hc, D).clone()

        for l in range(cfg.n_layers):
            p = f"blk.{l}"
            h1, inj1 = _gr_read(
                R,
                r.read_tensor_f32(f"{p}.hc_attn_norm.weight"),
                r.read_tensor_f32(f"{p}.hc_attn_down.weight"),
                r.read_tensor_f32(f"{p}.hc_attn_up.weight"),
                r.read_tensor_f32(f"{p}.hc_attn_inject.weight"),
            )

            if cfg.is_qsa_layer(l):
                q_full = F.linear(h1, r.read_tensor_f32(f"{p}.attn_q.weight")).view(T, cfg.n_heads, 2, cfg.head_dim)
                q, q_gate = q_full[:, :, 0, :], q_full[:, :, 1, :]
                k = F.linear(h1, r.read_tensor_f32(f"{p}.attn_k.weight")).view(T, cfg.n_kv_heads, cfg.head_dim)
                v = F.linear(h1, r.read_tensor_f32(f"{p}.attn_v.weight")).view(T, cfg.n_kv_heads, cfg.head_dim)
                q = _rope_partial(_rms(q, r.read_tensor_f32(f"{p}.attn_q_norm.weight")), torch.arange(T))
                k = _rope_partial(_rms(k, r.read_tensor_f32(f"{p}.attn_k_norm.weight")), torch.arange(T))
                k_rep = k.repeat_interleave(cfg.n_heads // cfg.n_kv_heads, dim=1)
                v_rep = v.repeat_interleave(cfg.n_heads // cfg.n_kv_heads, dim=1)
                scores = torch.einsum("thd,shd->hts", q, k_rep) / math.sqrt(cfg.head_dim)
                causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
                attn = torch.einsum("hts,shd->thd", torch.softmax(scores, dim=-1), v_rep) * torch.sigmoid(q_gate)
                mix_out = F.linear(attn.reshape(T, cfg.n_heads * cfg.head_dim), r.read_tensor_f32(f"{p}.attn_output.weight"))
            else:
                qkv = F.linear(h1, r.read_tensor_f32(f"{p}.attn_qkv.weight"))
                z = F.linear(h1, r.read_tensor_f32(f"{p}.attn_gate.weight"))
                conv_w = r.read_tensor_f32(f"{p}.ssm_conv1d.weight")
                beta = torch.sigmoid(F.linear(h1, r.read_tensor_f32(f"{p}.ssm_beta.weight")))
                alpha = torch.exp(
                    F.softplus(F.linear(h1, r.read_tensor_f32(f"{p}.ssm_alpha.weight")) + r.read_tensor_f32(f"{p}.ssm_dt.bias"))
                    * r.read_tensor_f32(f"{p}.ssm_a")
                ).clamp(1e-6, 1.0)
                ssm_norm = r.read_tensor_f32(f"{p}.ssm_norm.weight")

                S = cfg.gdn_head_dim
                kh, vh = cfg.effective_gdn_k_heads, cfg.gdn_heads
                qk_dim = kh * S
                head_ids = torch.arange(vh) % kh
                state = torch.zeros(vh, S, S)
                hist = torch.zeros(cfg.gdn_conv_kernel - 1, cfg.gdn_conv_channels)
                ys = []
                for t in range(T):
                    win = torch.cat([hist, qkv[t].unsqueeze(0)], dim=0)
                    h_conv = F.silu((win.transpose(0, 1) * conv_w).sum(dim=-1))
                    hist = win[1:]
                    qk = h_conv[:2*qk_dim].view(2, kh, S)
                    qk = qk / torch.sqrt((qk ** 2).sum(-1, keepdim=True) + cfg.rms_norm_eps)
                    qt, kt = qk[0, head_ids] / math.sqrt(S), qk[1, head_ids]
                    vt = h_conv[2 * qk_dim :].view(vh, S)
                    state = state * alpha[t].view(vh, 1, 1)
                    pred = torch.einsum("hkv,hk->hv", state, kt)
                    state = state + torch.einsum("hk,hv->hkv", kt, beta[t].view(vh, 1) * (vt - pred))
                    ot = torch.einsum("hkv,hk->hv", state, qt)
                    ys.append(_rms(ot, ssm_norm).reshape(vh * S) * torch.sigmoid(z[t]))
                mix_out = F.linear(torch.stack(ys, dim=0), r.read_tensor_f32(f"{p}.ssm_out.weight"))

            R = _gr_write(R, mix_out, inj1)

            h2, inj2 = _gr_read(
                R,
                r.read_tensor_f32(f"{p}.hc_ffn_norm.weight"),
                r.read_tensor_f32(f"{p}.hc_ffn_down.weight"),
                r.read_tensor_f32(f"{p}.hc_ffn_up.weight"),
                r.read_tensor_f32(f"{p}.hc_ffn_inject.weight"),
            )
            probs = torch.softmax(F.linear(h2, r.read_tensor_f32(f"{p}.ffn_gate_inp.weight")), dim=-1)
            tw, ti = torch.topk(probs, k=cfg.top_k, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)

            sh = F.linear(
                F.silu(F.linear(h2, r.read_tensor_f32(f"{p}.ffn_gate_shexp.weight")))
                * F.linear(h2, r.read_tensor_f32(f"{p}.ffn_up_shexp.weight")),
                r.read_tensor_f32(f"{p}.ffn_down_shexp.weight"),
            )
            sh_gate = torch.sigmoid(F.linear(h2, r.read_tensor_f32(f"{p}.ffn_gate_inp_shexp.weight").unsqueeze(0)))
            moe_out = sh * sh_gate

            for t in range(T):
                for j in range(cfg.top_k):
                    eid = int(ti[t, j].item())
                    wg = r.read_3d_slice_f32(f"{p}.ffn_gate_exps.weight", eid)
                    wu = r.read_3d_slice_f32(f"{p}.ffn_up_exps.weight", eid)
                    wd = r.read_3d_slice_f32(f"{p}.ffn_down_exps.weight", eid)
                    moe_out[t] += tw[t, j] * F.linear(F.silu(F.linear(h2[t], wg)) * F.linear(h2[t], wu), wd)

            R = _gr_write(R, moe_out, inj2)

        x_final, _ = _gr_read(
            R,
            r.read_tensor_f32("output_hc_norm.weight"),
            r.read_tensor_f32("output_hc_down.weight"),
            r.read_tensor_f32("output_hc_up.weight"),
            None,
        )
        return F.linear(x_final, r.read_tensor_f32("output.weight"))


def test_gguf_q4_roundtrip_and_sharded_discovery(tmp_path: Path):
    torch.manual_seed(0)
    t_q4 = torch.randn(4, 64) * 0.2
    raw = quantize_ggml_q4_0(t_q4)
    rec = dequantize_ggml(raw, "Q4_0", (4, 64))
    assert F.cosine_similarity(t_q4.reshape(-1), rec.reshape(-1), dim=0).item() > 0.992

    # Multi-shard auto discovery `model-00001-of-00002.gguf` + `model-00002-of-00002.gguf`
    s1 = tmp_path / "demo-00001-of-00002.gguf"
    s2 = tmp_path / "demo-00002-of-00002.gguf"
    a = torch.randn(8, 32)
    b = torch.randn(4, 32)
    write_gguf(s1, {"general.architecture": "qwen4exp"}, {"tensor_a": (a, "F32")})
    write_gguf(s2, {"general.architecture": "qwen4exp"}, {"tensor_b": (b, "F16")})
    with ShardedGGUFReader(s1) as sr:
        assert sr.has_tensor("tensor_a") and sr.has_tensor("tensor_b")
        assert torch.allclose(sr.read_tensor_f32("tensor_a"), a)
        assert torch.allclose(sr.read_tensor_f32("tensor_b"), b.half().float())


def test_gguf_vocab_tokenizer_byte_and_bpe():
    # Byte-level GGUF vocab
    toks = ["<bos>", "<eos>", "<pad>", "<unk>"] + [chr(b) if 32 <= b < 127 else f"<0x{b:02X}>" for b in range(256)]
    tok = GGUFVocabTokenizer({"tokenizer.ggml.tokens": toks, "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1})
    ids = tok.encode("Hello Qwen3.8!", add_bos=True)
    assert ids[0] == 0
    assert tok.decode(ids, skip_special=True) == "Hello Qwen3.8!"

    # GPT-2 BPE merges vocab
    bpe_meta = {
        "tokenizer.ggml.tokens": ["<bos>", "<eos>", "h", "e", "l", "o", "Ġ", "he", "ll", "hell", "hello"],
        "tokenizer.ggml.merges": ["h e", "l l", "he ll", "hell o"],
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
    }
    bpe_tok = GGUFVocabTokenizer(bpe_meta)
    enc = bpe_tok.encode("hello hello", add_bos=False)
    assert bpe_tok.decode(enc) == "hello hello"


@pytest.mark.parametrize("lazy_experts", [False, True])
def test_qwen38_gguf_loader_exact_parity_spec_and_prefix_reuse(tmp_path: Path, lazy_experts):
    cfg = HybridMoEConfig.qwen38_tiny_gguf()
    gguf_path = write_synthetic_qwen38_gguf(tmp_path / "qwen38_tiny.gguf", cfg=cfg, seed=55, expert_qtype="Q4_0")
    prompt = [0, 72, 101, 108, 108, 111, 72, 101, 108, 108, 111]

    ref_logits = _qwen38_fp32_reference_logits(gguf_path, prompt)

    engine = StrataEngine.from_qwen38_gguf(gguf_path, vram_slots=12, device="cpu", backend="torch", lazy_experts=lazy_experts)
    try:
        if lazy_experts:
            assert not list(tmp_path.glob("*.strk*"))
        assert engine.cfg.arch_family == "qwen38_gguf"
        assert engine.cfg.hc_count == 4
        assert engine.cfg.gdn_exact_qwen38 is True
        assert engine.cfg.qsa_gated_q is True

        # 1. Numerical parity against independent FP32 Qwen3.8 reference
        vr = engine.verifier.verify_window(engine.session, prompt, temperature=0.0)
        cos = F.cosine_similarity(ref_logits[-1], vr.logits[-1].float(), dim=0).item()
        assert cos > 0.99, f"Qwen3.8 GGUF cosine similarity too low: {cos}"

        # 2. Speculative vs normal decode 100% exact parity (tests HC + exact GDN + QSA rollback!)
        engine.reset_session()
        r_plain = engine.generate(prompt, max_new_tokens=10, use_spec=False, reuse_prefix=False, adapt_every=0)
        r_spec = engine.generate(prompt, max_new_tokens=10, use_spec=True, max_draft=3, reuse_prefix=False, adapt_every=0)
        assert r_spec.output_tokens == r_plain.output_tokens

        # 3. Multi-turn prefix reuse 100% exact parity
        turn2 = prompt + r_plain.output_tokens + [33, 34, 35]
        r_reuse = engine.generate(turn2, max_new_tokens=6, use_spec=False, reuse_prefix=True, adapt_every=0)
        r_fresh = engine.generate(turn2, max_new_tokens=6, use_spec=False, reuse_prefix=False, adapt_every=0)
        assert r_reuse.reused_prefix == len(prompt) + len(r_plain.output_tokens) - 1
        assert r_reuse.output_tokens == r_fresh.output_tokens
    finally:
        engine.close()


def test_q2_0_signed_codes_and_gguf_bos_flag():
    import struct

    block = struct.pack("<e", 0.5) + bytes([0b11100100] * 16)
    decoded = dequantize_ggml(block, "Q2_0", (64,))
    torch.testing.assert_close(decoded, torch.tensor([-0.5, 0., 0.5, 1.] * 16))
    tok = GGUFVocabTokenizer({"tokenizer.ggml.tokens": ["<bos>", "a"],
                              "tokenizer.ggml.bos_token_id": 0,
                              "tokenizer.ggml.add_bos_token": False})
    assert tok.encode("a") == [1]


def test_gguf_ple_prefix_rollback(tmp_path, monkeypatch):
    from strata_edu.loaders import qwen38_gguf

    def with_ple(path, meta, tensors):
        params = dict(layers=[1], eos_token_id=9, layer_multipliers=[3, 5, 7],
                      head_offsets=[0, 11], head_vocab_sizes=[11, 13],
                      heads_per_ngram=1, ngram_size=3)
        meta.update({"qwen4exp.ple." + k: v for k, v in params.items()})
        gen = torch.Generator().manual_seed(123)
        tensors["per_layer_token_embd.weight"] = (torch.randn(24, 32, generator=gen), "F32")
        for name, shape in dict(key=(256, 64), value=(64, 64), conv1d=(256, 4),
                                norm_key=(256,), norm_query=(256,), norm_conv=(256,)).items():
            tensors[f"blk.1.ple_{name}.weight"] = (torch.randn(*shape, generator=gen) * 0.1, "F32")
        return write_gguf(path, meta, tensors)

    monkeypatch.setattr(qwen38_gguf, "write_gguf", with_ple)
    path = write_synthetic_qwen38_gguf(tmp_path / "ple.gguf")
    engine = StrataEngine.from_qwen38_gguf(path, device="cpu", backend="torch", lazy_experts=True)
    try:
        ple = engine.model.qwen_ple
        assert list(ple.rows([4, 9, 2])) == [(6 ^ 45) % 11, 11 + (6 ^ 45 ^ 63) % 13]
        state, verifier = engine.session, engine.verifier
        full = verifier.verify_window(state, [1, 2, 3, 4, 5], temperature=0.)
        verifier.commit_window(state, full, 3)
        assert state.ple_history.shape == (9, 4, 64)
        snap = state.snapshot()
        state.reset()
        state.restore(snap)
        tail = verifier.verify_window(state, [4, 5], temperature=0.)
        torch.testing.assert_close(tail.ple_rows[-2:], full.ple_rows[-2:], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(tail.logits, full.logits[-2:], atol=1e-4, rtol=1e-4)
    finally:
        engine.close()

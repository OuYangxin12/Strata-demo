"""PLE (N-gram Lookup Embedding) module inspired by Strata's Qwen3.8-Flash-Next PLE tier.

In Strata, PLE hashes a sliding 3-token window `(prev2, prev1, cur)` into a large
host/NVMe lookup table and injects a lightweight gated embedding residual at early
layers. Here we implement the exact sequence-dependent hash + gated projection
semantics so learners see why PLE state (`ple_prev = [t-2, t-1]`) belongs to
`SessionState` and must be rolled back on speculative reject!
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


def ngram_hash(prev2: int, prev1: int, cur: int, table_size: int) -> int:
    """Deterministic 3-gram hash matching Strata's sequence-state convention (-1 = BOS)."""
    # SplitMix-inspired integer mixing (pure Python, identical on CPU/GPU/Win/Linux)
    h = ((prev2 + 1) * 0x9E3779B1) ^ ((prev1 + 1) * 0x85EBCA77) ^ ((cur + 1) * 0xC2B2AE3D)
    h &= 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    return h % table_size


class PLELookup(nn.Module):
    """Host-backed or device-backed N-gram PLE table with gated residual projection."""

    def __init__(self, table_size: int, ple_dim: int, hidden_dim: int, keep_table_on_cpu: bool = True):
        super().__init__()
        self.table_size = table_size
        self.ple_dim = ple_dim
        self.hidden_dim = hidden_dim
        self.keep_table_on_cpu = keep_table_on_cpu

        # Kept on CPU by default to mirror Strata's host/NVMe PLE table (shard 2)
        self.register_buffer("table", torch.empty(table_size, ple_dim, dtype=torch.float16))
        self.proj = nn.Linear(ple_dim, hidden_dim, bias=False)
        self.gate = nn.Parameter(torch.full((1,), 0.1))

    def lookup_window(
        self,
        token_ids: List[int],
        ple_prev: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """Compute PLE residual for a window of tokens and return per-row updated `ple_prev`.

        Returns:
            residual: [W, hidden_dim] on `device` with `dtype`
            next_prevs: list of length W; `next_prevs[i]` is the `(prev2, prev1)` state
                        AFTER consuming `token_ids[i]`.
        """
        p2, p1 = ple_prev
        indices: List[int] = []
        next_prevs: List[Tuple[int, int]] = []
        for tok in token_ids:
            indices.append(ngram_hash(p2, p1, tok, self.table_size))
            p2, p1 = p1, tok
            next_prevs.append((p2, p1))

        idx_t = torch.tensor(indices, dtype=torch.long, device=self.table.device)
        emb = self.table.index_select(0, idx_t).to(device=device, dtype=self.proj.weight.dtype)
        out = self.proj(emb) * torch.tanh(self.gate)
        return out.to(dtype), next_prevs


class QwenPLE(nn.Module):
    """Read only the selected n-gram rows from the original GGUF shard."""

    def __init__(self, reader, cfg, meta):
        super().__init__()
        self.meta = meta
        self.eps = cfg.rms_norm_eps
        self.layer, = meta["layers"]
        name = "per_layer_token_embd.weight"
        owner = reader._tensor_owner[name]
        self.info = owner.tensors[name]
        self.path = owner.path
        self.base = owner.data_start + self.info.offset
        for part in ("key", "value", "norm_key", "norm_query", "norm_conv", "conv1d"):
            tensor = reader.read_tensor_f32(f"blk.{self.layer}.ple_{part}.weight")
            self.register_buffer(part, tensor)

    def rows(self, tokens):
        m = self.meta
        eos = m["eos_token_id"]
        a, b, c = m["layer_multipliers"]
        older, recent = tokens[-3:-1]
        if recent in (-1, eos):
            recent = older = eos
        if older == -1:
            older = eos
        pair = tokens[-1] * a ^ recent * b
        triple = pair ^ older * c
        for i, size in enumerate(m["head_vocab_sizes"]):
            h = pair if i < m["heads_per_ngram"] else triple
            yield m["head_offsets"][i] + (h % (1 << 64)) % size

    def forward(self, residual, previous, tokens, history):
        from strata_edu.loaders.gguf_io import dequantize_ggml

        count, width = self.info.torch_shape
        stride = self.info.nbytes // count
        ctx = [-1, -1, *previous[-2:]]
        data = bytearray()
        with self.path.open("rb") as f:
            for token in tokens:
                ctx.append(token)
                for row in self.rows(ctx):
                    if not 0 <= row < count:
                        raise ValueError("PLE row outside embedding table")
                    f.seek(self.base + row * stride)
                    data.extend(f.read(stride))
        w, hc, d = residual.shape
        emb = dequantize_ggml(data, self.info.type_name, (len(data) // stride, width))
        emb = emb.reshape(w, d).to(residual)

        def norm(x, gamma):
            x = x.reshape(w, hc, d).float()
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * gamma.view(hc, d)

        key = norm(emb @ self.key.T, self.norm_key)
        query = norm(residual, self.norm_query)
        score = (key * query).sum(-1, keepdim=True) / d**0.5
        gate = torch.sigmoid(score.sign() * score.abs().clamp_min(1e-6).sqrt())
        gated = gate * (emb @ self.value.T).unsqueeze(1)
        current = norm(gated, self.norm_conv)
        dilation = self.meta["ngram_size"]
        length = (self.conv1d.shape[1] - 1) * dilation
        if history is None:
            history = current.new_zeros(length, hc, d)
        padded = torch.cat((history, current))
        conv = sum(padded[i*dilation:i*dilation+w] * weight.reshape(hc, d)
                   for i, weight in enumerate(self.conv1d.T))
        return (residual + gated + torch.nn.functional.silu(conv)).to(residual), padded

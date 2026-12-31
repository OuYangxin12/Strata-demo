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

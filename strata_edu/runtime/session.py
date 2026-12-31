"""SessionState: Hybrid INT8 KV Cache + GDN Recurrent State + PLE History + Snapshots.

Directly mirrors Strata's `SessionState` (`engine/include/strata/core/session.hpp`) and
conversation prefix reuse (`conversation_snapshot.cpp`):
- QSA layers (1/4 of layers): store per-token-head INT8 K/V + float16 scales up to `max_seq_len`.
- GDN layers (3/4 of layers): store O(1) recurrent state `[gdn_heads, d_k, d_v]` and
  causal conv history `[conv_kernel - 1, gdn_dim]`.
- PLE state: tracks the last two committed token IDs `(prev2, prev1)` for 3-gram hashing.
- Checkpoints: snapshot/restore full session state so multi-turn prefix reuse works cleanly
  even with non-rewindable GDN recurrent layers!
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from strata_edu.model.config import HybridMoEConfig


@dataclass
class SessionSnapshot:
    """Deep-copied checkpoint of a SessionState at a specific committed token prefix."""

    committed_tokens: List[int]
    ple_prev: Tuple[int, int]
    gdn_state: torch.Tensor
    gdn_conv_hist: torch.Tensor
    qsa_k_i8: torch.Tensor
    qsa_k_scale: torch.Tensor
    qsa_v_i8: torch.Tensor
    qsa_v_scale: torch.Tensor
    ple_history: Optional[torch.Tensor] = None

    @property
    def seq_len(self) -> int:
        return len(self.committed_tokens)

    def save_to_disk(self, path: str | os.PathLike[str]) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "committed_tokens": list(self.committed_tokens),
            "ple_history": self.ple_history,
            "ple_prev": self.ple_prev,
            "gdn_state": self.gdn_state.detach().cpu(),
            "gdn_conv_hist": self.gdn_conv_hist.detach().cpu(),
            "qsa_k_i8": self.qsa_k_i8.detach().cpu(),
            "qsa_k_scale": self.qsa_k_scale.detach().cpu(),
            "qsa_v_i8": self.qsa_v_i8.detach().cpu(),
            "qsa_v_scale": self.qsa_v_scale.detach().cpu(),
        }
        torch.save(payload, dst)
        return dst

    @classmethod
    def load_from_disk(cls, path: str | os.PathLike[str]) -> "SessionSnapshot":
        data = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            committed_tokens=list(data["committed_tokens"]),
            ple_history=data.get("ple_history"),
            ple_prev=tuple(data["ple_prev"]),
            gdn_state=data["gdn_state"],
            gdn_conv_hist=data["gdn_conv_hist"],
            qsa_k_i8=data["qsa_k_i8"],
            qsa_k_scale=data["qsa_k_scale"],
            qsa_v_i8=data["qsa_v_i8"],
            qsa_v_scale=data["qsa_v_scale"],
        )


class SessionState:
    """Per-conversation sequence state for Strata-Edu."""

    def __init__(self, cfg: HybridMoEConfig, max_seq_len: Optional[int] = None, device: torch.device | str = "cpu"):
        self.cfg = cfg
        self.max_seq_len = int(max_seq_len if max_seq_len is not None else cfg.max_seq_len)
        self.device = torch.device(device)

        n_qsa = max(1, cfg.n_qsa_layers)
        n_gdn = max(1, cfg.n_gdn_layers)
        gdn_conv_ch = cfg.gdn_conv_channels

        # INT8 KV cache for QSA layers
        self.qsa_k_i8 = torch.zeros(
            (n_qsa, self.max_seq_len, cfg.n_kv_heads, cfg.head_dim), dtype=torch.int8, device=self.device
        )
        self.qsa_k_scale = torch.ones(
            (n_qsa, self.max_seq_len, cfg.n_kv_heads), dtype=torch.float16, device=self.device
        )
        self.qsa_v_i8 = torch.zeros(
            (n_qsa, self.max_seq_len, cfg.n_kv_heads, cfg.head_dim), dtype=torch.int8, device=self.device
        )
        self.qsa_v_scale = torch.ones(
            (n_qsa, self.max_seq_len, cfg.n_kv_heads), dtype=torch.float16, device=self.device
        )

        # GDN recurrent state + causal conv history
        self.gdn_state = torch.zeros(
            (n_gdn, cfg.gdn_heads, cfg.gdn_head_dim, cfg.gdn_head_dim), dtype=torch.float32, device=self.device
        )
        self.gdn_conv_hist = torch.zeros(
            (n_gdn, max(1, cfg.gdn_conv_kernel - 1), gdn_conv_ch), dtype=torch.float32, device=self.device
        )

        self.ple_history = None
        self.ple_prev: Tuple[int, int] = (-1, -1)
        self.committed_tokens: List[int] = []
        self._checkpoints: List[SessionSnapshot] = []

    @property
    def committed_len(self) -> int:
        return len(self.committed_tokens)

    def reset(self) -> None:
        self.qsa_k_i8.zero_()
        self.qsa_k_scale.fill_(1.0)
        self.qsa_v_i8.zero_()
        self.qsa_v_scale.fill_(1.0)
        self.gdn_state.zero_()
        self.gdn_conv_hist.zero_()
        self.ple_history = None
        self.ple_prev = (-1, -1)
        self.committed_tokens.clear()

    def snapshot(self) -> SessionSnapshot:
        """Capture an exact snapshot of the currently committed prefix (slice KV up to committed_len)."""
        n = self.committed_len
        return SessionSnapshot(
            committed_tokens=list(self.committed_tokens),
            ple_prev=self.ple_prev,
            ple_history=None if self.ple_history is None else self.ple_history.detach().cpu().clone(),
            gdn_state=self.gdn_state.detach().clone().cpu(),
            gdn_conv_hist=self.gdn_conv_hist.detach().clone().cpu(),
            qsa_k_i8=self.qsa_k_i8[:, :n].detach().clone().cpu(),
            qsa_k_scale=self.qsa_k_scale[:, :n].detach().clone().cpu(),
            qsa_v_i8=self.qsa_v_i8[:, :n].detach().clone().cpu(),
            qsa_v_scale=self.qsa_v_scale[:, :n].detach().clone().cpu(),
        )

    def restore(self, snap: SessionSnapshot) -> None:
        """Restore session state from a snapshot."""
        n = snap.seq_len
        if n > self.max_seq_len:
            raise ValueError(f"Snapshot length {n} exceeds session max_seq_len {self.max_seq_len}")
        self.reset()
        if n > 0:
            self.qsa_k_i8[:, :n].copy_(snap.qsa_k_i8.to(self.device))
            self.qsa_k_scale[:, :n].copy_(snap.qsa_k_scale.to(self.device))
            self.qsa_v_i8[:, :n].copy_(snap.qsa_v_i8.to(self.device))
            self.qsa_v_scale[:, :n].copy_(snap.qsa_v_scale.to(self.device))
        self.gdn_state.copy_(snap.gdn_state.to(self.device))
        self.gdn_conv_hist.copy_(snap.gdn_conv_hist.to(self.device))
        self.ple_prev = snap.ple_prev
        self.ple_history = None if snap.ple_history is None else snap.ple_history.to(self.device)
        self.committed_tokens = list(snap.committed_tokens)

    def save_checkpoint(self, max_checkpoints: int = 8) -> SessionSnapshot:
        """Record an in-memory checkpoint at the current committed boundary."""
        snap = self.snapshot()
        # Replace any existing checkpoint with the exact same token sequence
        self._checkpoints = [c for c in self._checkpoints if c.committed_tokens != snap.committed_tokens]
        self._checkpoints.append(snap)
        if len(self._checkpoints) > max_checkpoints:
            self._checkpoints.pop(0)
        return snap

    def resume_prefix(self, prompt_tokens: Sequence[int]) -> int:
        """Reuse the longest valid prefix strictly shorter than `len(prompt_tokens)`.

        Why strictly shorter (`< len(prompt_tokens)`)?
            Because Strata leaves the final prompt token uncommitted as the first decode
            window's `anchor`, which produces the very first generated token!
        """
        max_reusable = max(0, len(prompt_tokens) - 1)
        if max_reusable == 0:
            self.reset()
            return 0

        # 1. Check if current live state is already an exact valid prefix
        cur_n = self.committed_len
        if 0 < cur_n <= max_reusable and list(prompt_tokens[:cur_n]) == self.committed_tokens:
            return cur_n

        # 2. Otherwise search saved checkpoints for the longest exact prefix match
        best_snap: Optional[SessionSnapshot] = None
        for snap in self._checkpoints:
            sn = snap.seq_len
            if 0 < sn <= max_reusable and list(prompt_tokens[:sn]) == snap.committed_tokens:
                if best_snap is None or sn > best_snap.seq_len:
                    best_snap = snap

        if best_snap is not None:
            self.restore(best_snap)
            return best_snap.seq_len

        # 3. No compatible prefix found -> reset from scratch
        self.reset()
        return 0

    def kv_memory_bytes(self) -> int:
        """Total INT8 KV cache footprint in bytes."""
        return (
            self.qsa_k_i8.numel() * self.qsa_k_i8.element_size()
            + self.qsa_k_scale.numel() * self.qsa_k_scale.element_size()
            + self.qsa_v_i8.numel() * self.qsa_v_i8.element_size()
            + self.qsa_v_scale.numel() * self.qsa_v_scale.element_size()
        )

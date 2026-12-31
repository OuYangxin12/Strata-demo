"""Unified Verifier: shared forward pass for Prefill chunks, normal Decode (W=1), and Speculative Decode (W>=2).

Mirrors Strata's `Verifier::run` (`engine/src/core/verify.cpp`) and `commit_window`:
- `verify_window` runs a window of W tokens `[t_0, ..., t_{W-1}]` starting at
  `session.committed_len`, returning per-row logits, sampled/greedy next-token
  predictions, and rollback-safe GDN/PLE snapshots.
- `commit_window(session, result, keep)` commits ONLY the first `keep` rows
  (`1 <= keep <= W`) into `SessionState`, cleanly discarding any rejected drafts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from strata_edu.kernels.ops import BackendKind, rmsnorm
from strata_edu.model.layers import GDNLayer, GDNStepSnapshots, HybridMoEDenseModel, QSALayer
from strata_edu.runtime.moe_drive import MoEDrive
from strata_edu.runtime.session import SessionState


@dataclass
class VerifyResult:
    window_tokens: List[int]
    preds: List[int]
    logits: torch.Tensor
    pending_gdn: Dict[int, GDNStepSnapshots]
    pending_ple_prevs: Optional[List[Tuple[int, int]]]
    ple_rows: Optional[torch.Tensor] = None


def sample_next_tokens(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> List[int]:
    """Select next token IDs for each row of `logits [W, vocab_size]`."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1).to("cpu").tolist()

    scaled = logits.to(torch.float32) / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = cum_probs - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        sampled_rel = torch.multinomial(sorted_probs.cpu(), num_samples=1, generator=generator)
        chosen = sorted_idx.cpu().gather(-1, sampled_rel).squeeze(-1)
        return chosen.tolist()

    chosen = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).squeeze(-1)
    return chosen.tolist()


class Verifier:
    """Unified forward & commit coordinator over HybridMoEDenseModel + MoEDrive."""

    def __init__(
        self,
        model: HybridMoEDenseModel,
        drive: MoEDrive,
        device: torch.device | str = "cpu",
        backend: BackendKind = "auto",
    ):
        self.model = model
        self.drive = drive
        self.device = torch.device(device)
        self.backend: BackendKind = backend

    @torch.no_grad()
    def verify_window(
        self,
        session: SessionState,
        window_tokens: Sequence[int],
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: Optional[torch.Generator] = None,
        record_heat: bool = True,
        compute_logits: bool = True,
    ) -> VerifyResult:
        """Run one forward pass over `window_tokens` without advancing `session.committed_len`."""
        W = len(window_tokens)
        if W == 0:
            raise ValueError("verify_window requires at least 1 token")
        start_pos = session.committed_len
        if start_pos + W > session.max_seq_len:
            raise ValueError(
                f"Sequence overflow: committed_len ({start_pos}) + window ({W}) > max_seq_len ({session.max_seq_len})"
            )

        cfg = self.model.cfg
        tok_t = torch.tensor(window_tokens, dtype=torch.long, device=self.device)
        x = self.model.embed(tok_t)  # [W, hidden_dim]

        pending_ple_prevs: Optional[List[Tuple[int, int]]] = None
        if self.model.ple is not None:
            ple_res, pending_ple_prevs = self.model.ple.lookup_window(
                list(window_tokens), session.ple_prev, device=self.device, dtype=x.dtype
            )
            x = x + ple_res

        pending_gdn: Dict[int, GDNStepSnapshots] = {}
        self.drive.begin_window()

        # Qwen3.8 Hyper-Connection uses a stack of `hc` streams R[W, hc, D]; standard uses x[W, D]
        R: Optional[torch.Tensor] = (
            x.unsqueeze(1).expand(W, cfg.hc_count, cfg.hidden_dim).clone()
            if cfg.has_hyper_connections
            else None
        )

        ple_rows = None
        ple = getattr(self.model, "qwen_ple", None)
        for layer_idx, block in enumerate(self.model.layers):
            if ple is not None and layer_idx == ple.layer:
                R, ple_rows = ple(R, session.committed_tokens, window_tokens, session.ple_history)
            # 1. Pre-mixer norm / Hyper-Connection read
            if R is not None and block.hc_attn is not None:
                h1, inj1 = block.hc_attn.read(R)
            else:
                assert block.norm1 is not None
                h1 = rmsnorm(x, block.norm1, eps=cfg.rms_norm_eps, backend=self.backend)
                inj1 = None

            # Sequence mixer (GDN or QSA)
            if block.is_qsa:
                assert isinstance(block.mixer, QSALayer)
                qsa_ord = cfg.qsa_ordinal(layer_idx)
                mix_out = block.mixer.forward_window(
                    h1,
                    start_pos=start_pos,
                    rope=self.model.rope,
                    k_cache_i8=session.qsa_k_i8[qsa_ord],
                    k_cache_scale=session.qsa_k_scale[qsa_ord],
                    v_cache_i8=session.qsa_v_i8[qsa_ord],
                    v_cache_scale=session.qsa_v_scale[qsa_ord],
                    backend=self.backend,
                )
            else:
                assert isinstance(block.mixer, GDNLayer)
                gdn_ord = cfg.gdn_ordinal(layer_idx)
                mix_out, gdn_snaps = block.mixer.forward_window(
                    h1,
                    init_state=session.gdn_state[gdn_ord],
                    init_conv_hist=session.gdn_conv_hist[gdn_ord],
                    backend=self.backend,
                )
                pending_gdn[gdn_ord] = gdn_snaps

            if R is not None and block.hc_attn is not None and inj1 is not None:
                R = block.hc_attn.write(R, mix_out, inj1)
            else:
                x = x + mix_out

            # 2. Pre-FFN norm / Hyper-Connection read
            if R is not None and block.hc_ffn is not None:
                h2, inj2 = block.hc_ffn.read(R)
            else:
                assert block.norm2 is not None
                h2 = rmsnorm(x, block.norm2, eps=cfg.rms_norm_eps, backend=self.backend)
                inj2 = None

            # Sparse MoE FFN (Optional Shared Expert on GPU + Routed Experts via 3-way MoEDrive)
            top_idx, top_w = block.route(h2, top_k=cfg.top_k)
            routed_out = self.drive.forward_layer(
                layer_idx,
                h2,
                top_idx,
                top_w,
                record_heat=record_heat,
            )
            ffn_out = routed_out + block.shared_expert(h2) if block.shared_expert is not None else routed_out

            if R is not None and block.hc_ffn is not None and inj2 is not None:
                R = block.hc_ffn.write(R, ffn_out, inj2)
            else:
                x = x + ffn_out

        self.drive.end_window(active_rows=W)

        if compute_logits:
            if R is not None and self.model.output_hc is not None:
                x_final, _ = self.model.output_hc.read(R)
            else:
                assert self.model.final_norm is not None
                x_final = rmsnorm(x, self.model.final_norm, eps=cfg.rms_norm_eps, backend=self.backend)
            logits = self.model.lm_head(x_final)
            preds = sample_next_tokens(logits, temperature=temperature, top_p=top_p, generator=generator)
        else:
            logits = torch.empty((W, 0), device=self.device, dtype=x.dtype)
            preds = [-1] * W

        return VerifyResult(
            window_tokens=list(window_tokens),
            preds=preds,
            logits=logits,
            pending_gdn=pending_gdn,
            pending_ple_prevs=pending_ple_prevs,
            ple_rows=ple_rows,
        )

    def commit_window(self, session: SessionState, result: VerifyResult, keep: int) -> None:
        """Commit the first `keep` rows of `result` into `session` (rolling back any rejected tail)."""
        W = len(result.window_tokens)
        if keep <= 0:
            return
        if keep > W:
            raise ValueError(f"Cannot commit keep={keep} > window_len={W}")

        for gdn_ord, snaps in result.pending_gdn.items():
            session.gdn_state[gdn_ord].copy_(snaps.states[keep - 1])
            session.gdn_conv_hist[gdn_ord].copy_(snaps.conv_hists[keep - 1])

        if result.ple_rows is not None:
            history_len = len(result.ple_rows) - W
            session.ple_history = result.ple_rows[keep:keep + history_len].clone()
        if result.pending_ple_prevs is not None:
            session.ple_prev = result.pending_ple_prevs[keep - 1]

        session.committed_tokens.extend(result.window_tokens[:keep])

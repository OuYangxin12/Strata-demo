"""StrataEngine: Top-level inference engine tying together Prefill, Decode, Cache, Spec, and Telemetry.

Request lifecycle (matching Strata `docs/LITE.md`):
1. Prefix reuse: match incoming `prompt_tokens` against live session or saved checkpoints.
2. Chunked Prefill:
     - Temporarily borrow tail slots from `ExpertCache` (`lend_slots`) for prefill workspace.
     - Process `[reused_len .. len(prompt)-1)` in chunks of `prefill_chunk_size`.
     - Return borrowed slots (`return_slots`) before entering decode.
3. Decode Loop:
     - Start with `anchor = prompt[-1]`.
     - Each step: propose suffix drafts -> `Verifier.verify_window` -> `prefix_rows` ->
       `plan_commit` -> `Verifier.commit_window` -> emit accepted + bonus tokens ->
       periodic `ExpertCache.adapt_tick(store)` for online hot/cold VRAM swapping!
4. Save a turn-boundary checkpoint for multi-turn prefix reuse and return Telemetry.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from strata_edu.cache.expert_cache import ExpertCache
from strata_edu.cache.profile import read_expert_profile
from strata_edu.kernels.ops import BackendKind, TRITON_AVAILABLE, is_triton_usable
from strata_edu.loaders.hf_moe import load_hf_moe_model_and_store
from strata_edu.loaders.qwen38_gguf import load_qwen38_gguf_model_and_store
from strata_edu.model.config import HybridMoEConfig
from strata_edu.model.layers import HybridMoEDenseModel, build_synthetic_model_and_experts
from strata_edu.runtime.cpu_moe_pool import CpuExpertsConfig
from strata_edu.runtime.decode_window import plan_commit, prefix_rows, stage_prefix
from strata_edu.runtime.moe_drive import MoEDrive
from strata_edu.runtime.session import SessionState
from strata_edu.runtime.verifier import Verifier
from strata_edu.model.tokenizer import (
    ByteTokenizer,
    GGUFVocabTokenizer,
    TokenizerLike,
    load_hf_or_fallback_tokenizer,
)
from strata_edu.spec.suffix_drafter import SuffixDrafter
from strata_edu.storage.expert_store import ExpertStore, write_expert_pack


@dataclass
class GenerationResult:
    prompt_tokens: List[int]
    output_tokens: List[int]
    finish_reason: str  # "length" | "eos" | "stopped"
    reused_prefix: int
    prefill_tokens: int
    prefill_ms: float
    decode_ms: float
    decode_steps: int
    draft_proposed: int
    draft_accepted: int
    swaps_scheduled: int
    swaps_committed: int
    vram_hit_rate: float

    @property
    def decode_tps(self) -> float:
        return (len(self.output_tokens) / (self.decode_ms / 1000.0)) if self.decode_ms > 0 else 0.0

    @property
    def draft_accept_rate(self) -> float:
        return (self.draft_accepted / self.draft_proposed) if self.draft_proposed > 0 else 0.0


class StrataEngine:
    """Educational Strata-style hybrid MoE inference engine."""

    def __init__(
        self,
        cfg: HybridMoEConfig,
        model: HybridMoEDenseModel,
        store: ExpertStore,
        cache: ExpertCache,
        drive: MoEDrive,
        device: torch.device | str = "cpu",
        backend: BackendKind = "auto",
        eos_token_id: Optional[int] = None,
        tokenizer: Optional[TokenizerLike] = None,
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.backend: BackendKind = backend
        self.model = model
        self.store = store
        self.cache = cache
        self.drive = drive
        self.verifier = Verifier(model=model, drive=drive, device=self.device, backend=backend)
        self.drafter = SuffixDrafter(min_match=2, max_match=8, max_draft=4)
        self.session = SessionState(cfg, max_seq_len=cfg.max_seq_len, device=self.device)
        self.eos_token_id = eos_token_id if eos_token_id is not None else cfg.eos_token_id
        self.tokenizer: TokenizerLike = (
            tokenizer if tokenizer is not None else ByteTokenizer(vocab_size=max(260, cfg.vocab_size))
        )
        self._lock = threading.Lock()
        self.requests_completed = 0

    @classmethod
    def _assemble(
        cls,
        cfg: HybridMoEConfig,
        model: HybridMoEDenseModel,
        store: ExpertStore,
        dev: torch.device,
        vram_slots: Optional[int],
        profile_path: Optional[str | Path],
        backend: BackendKind,
        cpu_cfg: Optional[CpuExpertsConfig],
        explicit_pcie_frac: Optional[float],
        deterministic: bool,
        eos_token_id: Optional[int],
        tokenizer: Optional[TokenizerLike],
        vram_cache_mib: Optional[int] = None,
        async_dma: bool = True,
        adaptive_cache: bool = True,
        coordinate_cache: bool = True,
        prefetch_experts: bool = True,
    ) -> "StrataEngine":
        total = cfg.total_expert_pairs
        n_slots = total // 2 if vram_slots is None else max(0, min(int(vram_slots), total))
        if vram_cache_mib is not None:
            free, _ = torch.cuda.mem_get_info(dev)
            budget = min(vram_cache_mib * 2**20, max(0, free - 2 * 2**30))
            n_slots = min(total, budget // store.layout.slot_stride)
        cache = ExpertCache(
            n_slots=n_slots,
            n_layers=cfg.n_layers,
            n_experts=cfg.n_experts,
            layout=store.layout,
            device=dev,
        )
        cache.fill_on_miss = vram_cache_mib is not None
        if profile_path is not None and Path(profile_path).exists():
            ranked, _ = read_expert_profile(profile_path, cfg.n_layers, cfg.n_experts)
            cache.warmup_from_profile(ranked, store)
        elif n_slots > 0 and not cache.fill_on_miss:
            cache.warmup_default(store)

        drive = MoEDrive(
            async_dma=async_dma,
            cache=cache,
            store=store,
            layout=store.layout,
            device=dev,
            backend=backend,
            cpu_cfg=cpu_cfg,
            explicit_pcie_frac=explicit_pcie_frac,
            deterministic=deterministic,
        )
        drive.prefetch_experts = prefetch_experts and drive.native is not None
        if (adaptive_cache and drive.native is not None and cache.fill_on_miss
                and not cache.admissions and profile_path is None and n_slots >= cfg.n_layers):
            cache.layer_admission = True
            drive.coordinate_cache = coordinate_cache
            cache.heat_decay = 0.95
        return cls(
            cfg=cfg,
            model=model,
            store=store,
            cache=cache,
            drive=drive,
            device=dev,
            backend=backend,
            eos_token_id=eos_token_id,
            tokenizer=tokenizer,
        )

    @classmethod
    def from_hf_moe(
        cls,
        model_dir: str | Path,
        pack_cache_path: Optional[str | Path] = None,
        profile_path: Optional[str | Path] = None,
        vram_slots: Optional[int] = None,
        ram_capacity: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        device: str = "auto",
        backend: BackendKind = "auto",
        cpu_cfg: Optional[CpuExpertsConfig] = None,
        explicit_pcie_frac: Optional[float] = None,
        deterministic: bool = True,
        verbose: bool = False,
    ) -> "StrataEngine":
        """Load a real HuggingFace Small-MoE checkpoint (`Qwen3-MoE`, `Qwen2-MoE`, `OLMoE`)."""
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        cfg, model, store = load_hf_moe_model_and_store(
            model_dir=model_dir,
            pack_cache_path=pack_cache_path,
            max_seq_len=max_seq_len,
            ram_capacity=ram_capacity,
            device=dev,
            pin_memory=(dev.type == "cuda"),
            verbose=verbose,
        )
        tokenizer = load_hf_or_fallback_tokenizer(
            model_dir,
            vocab_size=cfg.vocab_size,
            bos_token_id=cfg.bos_token_id,
            eos_token_id=cfg.eos_token_id,
        )
        return cls._assemble(
            cfg=cfg,
            model=model,
            store=store,
            dev=dev,
            vram_slots=vram_slots,
            profile_path=profile_path,
            backend=backend,
            cpu_cfg=cpu_cfg,
            explicit_pcie_frac=explicit_pcie_frac,
            deterministic=deterministic,
            eos_token_id=cfg.eos_token_id,
            tokenizer=tokenizer,
        )

    @classmethod
    def from_qwen38_gguf(
        cls,
        gguf_path: str | Path | Sequence[str | Path],
        pack_cache_path: Optional[str | Path] = None,
        profile_path: Optional[str | Path] = None,
        vram_slots: Optional[int] = None,
        ram_capacity: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        device: str = "auto",
        backend: BackendKind = "auto",
        cpu_cfg: Optional[CpuExpertsConfig] = None,
        explicit_pcie_frac: Optional[float] = None,
        deterministic: bool = True,
        verbose: bool = False,
        lazy_experts: bool = False,
        native_experts: bool = False,
        ram_reserve_mib: int = 0,
        vram_cache_mib: Optional[int] = None,
        async_dma: bool = True,
        adaptive_cache: bool = True,
        coordinate_cache: bool = True,
        prefetch_experts: bool = True,
    ) -> "StrataEngine":
        """Load a Qwen3.8-Flash-Next GGUF model (single or multi-shard) into Strata-Edu."""
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        if vram_cache_mib is not None and (not native_experts or vram_slots is not None or vram_cache_mib <= 0):
            raise ValueError("Use a positive vram_cache_mib with native experts instead of vram_slots")
        if native_experts:
            if lazy_experts:
                raise ValueError("Choose either native GGUF or lazy Q4 experts")
            from strata_edu.kernels.ops import is_triton_usable
            if dev.type != "cuda" or backend == "torch" or not is_triton_usable("cuda"):
                raise ValueError("Native experts require CUDA and Triton")
            if explicit_pcie_frac not in (None, 1.0):
                raise ValueError("Native experts require all misses to run on GPU")
            explicit_pcie_frac = 1.0
        cfg, model, store, metadata = load_qwen38_gguf_model_and_store(
            gguf_path=gguf_path,
            pack_cache_path=pack_cache_path,
            max_seq_len=max_seq_len,
            ram_capacity=ram_capacity,
            device=dev,
            pin_memory=(dev.type == "cuda"),
            verbose=verbose,
            lazy_experts=lazy_experts,
            native_experts=native_experts,
            ram_reserve_mib=ram_reserve_mib,
        )
        tokenizer: TokenizerLike = (
            GGUFVocabTokenizer(metadata)
            if metadata.get("tokenizer.ggml.tokens")
            else ByteTokenizer(vocab_size=max(260, cfg.vocab_size))
        )
        return cls._assemble(
            cfg=cfg,
            model=model,
            store=store,
            dev=dev,
            async_dma=async_dma,
            adaptive_cache=adaptive_cache and native_experts,
            coordinate_cache=coordinate_cache,
            prefetch_experts=prefetch_experts,
            vram_cache_mib=vram_cache_mib,
            vram_slots=16 if (native_experts or lazy_experts) and vram_slots is None else vram_slots,
            profile_path=profile_path,
            backend=backend,
            cpu_cfg=cpu_cfg,
            explicit_pcie_frac=explicit_pcie_frac,
            deterministic=deterministic,
            eos_token_id=cfg.eos_token_id,
            tokenizer=tokenizer,
        )

    @classmethod
    def from_synthetic(
        cls,
        cfg: Optional[HybridMoEConfig] = None,
        vram_slots: Optional[int] = None,
        ram_capacity: Optional[int] = None,
        pack_path: Optional[str | Path] = None,
        profile_path: Optional[str | Path] = None,
        device: str = "auto",
        backend: BackendKind = "auto",
        seed: int = 42,
        cpu_cfg: Optional[CpuExpertsConfig] = None,
        explicit_pcie_frac: Optional[float] = None,
        deterministic: bool = True,
        eos_token_id: Optional[int] = None,
    ) -> "StrataEngine":
        """Build a ready-to-run StrataEngine from synthetic deterministic weights + 3-tier experts."""
        cfg = cfg or HybridMoEConfig.teaching()
        if device == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)

        model, experts = build_synthetic_model_and_experts(cfg, seed=seed)
        model.to_compute_device(dev)

        layout = cfg.expert_layout
        if pack_path is not None:
            write_expert_pack(pack_path, cfg.n_layers, cfg.n_experts, layout, experts)
            store = ExpertStore.from_pack(pack_path, ram_capacity=ram_capacity, pin_memory=(dev.type == "cuda"))
        else:
            store = ExpertStore(
                n_layers=cfg.n_layers,
                n_experts=cfg.n_experts,
                layout=layout,
                in_memory_experts=experts,
                ram_capacity=ram_capacity,
                pin_memory=(dev.type == "cuda"),
            )

        total = cfg.total_expert_pairs
        n_slots = total // 2 if vram_slots is None else max(0, min(int(vram_slots), total))
        cache = ExpertCache(
            n_slots=n_slots,
            n_layers=cfg.n_layers,
            n_experts=cfg.n_experts,
            layout=layout,
            device=dev,
        )

        if profile_path is not None and Path(profile_path).exists():
            ranked, _ = read_expert_profile(profile_path, cfg.n_layers, cfg.n_experts)
            cache.warmup_from_profile(ranked, store)
        elif n_slots > 0:
            cache.warmup_default(store)

        drive = MoEDrive(
            cache=cache,
            store=store,
            layout=layout,
            device=dev,
            backend=backend,
            cpu_cfg=cpu_cfg,
            explicit_pcie_frac=explicit_pcie_frac,
            deterministic=deterministic,
        )
        return cls(
            cfg=cfg,
            model=model,
            store=store,
            cache=cache,
            drive=drive,
            device=dev,
            backend=backend,
            eos_token_id=eos_token_id,
        )

    def reset_session(self) -> None:
        self.session.reset()

    def generate(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        use_spec: bool = True,
        max_draft: int = 4,
        prefill_chunk_size: int = 16,
        prefill_lend_slots: int = 0,
        adapt_every: int = 4,
        adapt_max_swaps: int = 2,
        reuse_prefix: bool = True,
        save_turn_checkpoint: bool = True,
        stop_event: Optional[threading.Event] = None,
        on_token: Optional[Callable[[int], None]] = None,
        seed: Optional[int] = None,
    ) -> GenerationResult:
        """Execute a complete Prefill + Unified Verify-Window Decode request."""
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")

        with self._lock:
            prompt = [int(t) for t in prompt_tokens]
            gen = torch.Generator().manual_seed(seed) if seed is not None else None

            # Track per-request deltas
            swaps_sched_0 = self.cache.stats.swaps_scheduled
            swaps_comm_0 = self.cache.stats.swaps_committed
            hits_0 = self.drive.stats.vram_hit_calls
            calls_0 = self.drive.stats.total_expert_calls

            # ------------------------------------------------------------------
            # 1. Prefix Resume (multi-turn KV + GDN + PLE reuse)
            # ------------------------------------------------------------------
            if reuse_prefix:
                reused = self.session.resume_prefix(prompt)
            else:
                self.session.reset()
                reused = 0

            # ------------------------------------------------------------------
            # 2. Chunked Prefill of [reused .. len(prompt) - 1) with Slot Borrowing
            # ------------------------------------------------------------------
            prefill_slice = prompt[reused:-1]
            t_pf0 = time.perf_counter()
            lent = 0
            if prefill_slice and prefill_lend_slots > 0 and self.cache.slots > 1:
                borrow = min(prefill_lend_slots, self.cache.slots - 1)
                _workspace = self.cache.lend_slots(borrow)
                lent = borrow

            try:
                chunk_sz = max(1, int(prefill_chunk_size))
                for start in range(0, len(prefill_slice), chunk_sz):
                    if stop_event is not None and stop_event.is_set():
                        break
                    chunk = prefill_slice[start : start + chunk_sz]
                    pf_res = self.verifier.verify_window(
                        self.session,
                        chunk,
                        temperature=0.0,
                        compute_logits=False,
                    )
                    self.verifier.commit_window(self.session, pf_res, keep=len(chunk))
            finally:
                if lent > 0:
                    self.cache.return_slots(store=self.store, restore_evicted=True)

            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

            if stop_event is not None and stop_event.is_set():
                return GenerationResult(
                    prompt_tokens=prompt,
                    output_tokens=[],
                    finish_reason="stopped",
                    reused_prefix=reused,
                    prefill_tokens=len(prefill_slice),
                    prefill_ms=prefill_ms,
                    decode_ms=0.0,
                    decode_steps=0,
                    draft_proposed=0,
                    draft_accepted=0,
                    swaps_scheduled=self.cache.stats.swaps_scheduled - swaps_sched_0,
                    swaps_committed=self.cache.stats.swaps_committed - swaps_comm_0,
                    vram_hit_rate=self._delta_hit_rate(hits_0, calls_0),
                )

            if save_turn_checkpoint and self.session.committed_len > 0:
                self.session.save_checkpoint()

            # ------------------------------------------------------------------
            # 3. Unified Verify-Window Decode Loop
            # ------------------------------------------------------------------
            t_dec0 = time.perf_counter()
            anchor = prompt[-1]
            output_tokens: List[int] = []
            decode_steps = 0
            draft_proposed = 0
            draft_accepted = 0
            finish_reason = "length"

            while len(output_tokens) < max_new_tokens:
                if stop_event is not None and stop_event.is_set():
                    finish_reason = "stopped"
                    break

                # Guard against context window overflow
                avail_ctx = self.session.max_seq_len - self.session.committed_len
                if avail_ctx <= 0:
                    finish_reason = "length"
                    break

                remaining_budget = max_new_tokens - len(output_tokens)
                # Note: speculative exact verification is mathematically exact for greedy (temp==0)
                can_spec = use_spec and max_draft > 0 and temperature <= 0.0 and remaining_budget > 1
                drafts: List[int] = []
                if can_spec:
                    cap = min(max_draft, remaining_budget - 1, avail_ctx - 1)
                    if cap > 0:
                        drafts = self.drafter.propose(self.session.committed_tokens, anchor, max_draft=cap)

                window = stage_prefix(anchor, drafts)
                draft_proposed += len(drafts)

                res = self.verifier.verify_window(
                    self.session,
                    window,
                    temperature=temperature,
                    top_p=top_p,
                    generator=gen,
                )

                if stop_event is not None and stop_event.is_set():
                    finish_reason = "stopped"
                    break

                keep = prefix_rows(window, res.preds, merged=False)
                commit = plan_commit(
                    accepted=keep,
                    outputs=res.preds,
                    produced=len(output_tokens),
                    max_new=max_new_tokens,
                    eos_token_id=self.eos_token_id,
                    merged=False,
                )
                self.verifier.commit_window(self.session, res, keep=commit.rows)
                draft_accepted += max(0, commit.rows - 1)

                emitted = res.preds[commit.first_output : commit.rows]
                for tok in emitted:
                    output_tokens.append(tok)
                    if on_token is not None:
                        on_token(tok)

                decode_steps += 1
                if commit.hit_eos:
                    finish_reason = "eos"
                    break

                anchor = res.preds[commit.rows - 1]

                # Online adaptive hot/cold VRAM swapping
                if not self.cache.layer_admission and adapt_every > 0 and (decode_steps % adapt_every == 0):
                    self.cache.adapt_tick(self.store, max_swaps=adapt_max_swaps)

            self.cache.apply_pending_swaps(block=False)
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

            if save_turn_checkpoint and self.session.committed_len > 0:
                self.session.save_checkpoint()

            self.requests_completed += 1
            return GenerationResult(
                prompt_tokens=prompt,
                output_tokens=output_tokens,
                finish_reason=finish_reason,
                reused_prefix=reused,
                prefill_tokens=len(prefill_slice),
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
                decode_steps=decode_steps,
                draft_proposed=draft_proposed,
                draft_accepted=draft_accepted,
                swaps_scheduled=self.cache.stats.swaps_scheduled - swaps_sched_0,
                swaps_committed=self.cache.stats.swaps_committed - swaps_comm_0,
                vram_hit_rate=self._delta_hit_rate(hits_0, calls_0),
            )

    def _delta_hit_rate(self, hits_0: int, calls_0: int) -> float:
        dh = self.drive.stats.vram_hit_calls - hits_0
        dc = self.drive.stats.total_expert_calls - calls_0
        return dh / dc if dc > 0 else 0.0

    def telemetry(self) -> Dict[str, Any]:
        """Return Strata-style runtime telemetry dictionary."""
        return {
            "device": str(self.device),
            "backend_requested": self.backend,
            "triton_available": TRITON_AVAILABLE,
            "triton_active": is_triton_usable(self.device) and self.backend != "torch",
            "requests_completed": self.requests_completed,
            "model": {
                "n_layers": self.cfg.n_layers,
                "n_qsa_layers": self.cfg.n_qsa_layers,
                "n_gdn_layers": self.cfg.n_gdn_layers,
                "n_experts": self.cfg.n_experts,
                "top_k": self.cfg.top_k,
                "hidden_dim": self.cfg.hidden_dim,
                "expert_blob_bytes": self.store.layout.slot_stride,
                "expert_format": "native_gguf" if self.drive.native is not None else "q4",
            },
            "tier0_vram_cache": {
                "slots": self.cache.slots,
                "full_slots": self.cache.full_slots,
                "resident": self.cache.resident_count,
                "pool_frac": round(self.cache.pool_frac, 4),
                "arena_bytes": self.cache.arena_bytes,
                "admissions": self.cache.admissions,
                "hits": self.cache.stats.hits,
                "misses": self.cache.stats.misses,
                "layer_admission": self.cache.layer_admission,
                "coordinate_cache": self.cache.layer_admission and self.drive.coordinate_cache,
                "replacements": self.cache.replacements,
                "hit_rate": round(self.cache.stats.hit_rate, 4),
                "swaps_scheduled": self.cache.stats.swaps_scheduled,
                "swaps_committed": self.cache.stats.swaps_committed,
                "slots_lent_total": self.cache.stats.slots_lent_total,
            },
            "tier1_2_store": {
                **(self.store.reserve_stats() if self.drive.native is not None else {}),
                "ram_capacity": self.store.ram_capacity,
                "ram_resident": self.store.ram_resident_count,
                "ram_hits": self.store.stats.ram_hits,
                "disk_reads": self.store.stats.disk_reads,
                "disk_bytes_read": self.store.stats.disk_bytes_read,
            },
            "drive": {
                "total_expert_calls": self.drive.stats.total_expert_calls,
                "async_dma": self.drive.async_dma and self.drive.grouped_native,
                "dma_batches": self.drive.stats.dma_batches,
                "dma_reuses": self.drive.stats.dma_reuses,
                "prefetch_experts": self.drive.prefetch_experts and self.drive.grouped_native,
                "single_groups": self.drive.stats.single_groups,
                "grouped_batches": self.drive.stats.grouped_batches,
                "plan_reason": self.drive.plan.reason,
                "cpu_miss_enabled": self.drive.miss_pool.cpu_miss_enabled,
                "pcie_frac": round(self.drive.miss_pool.cur_pcie_frac, 4),
                "vram_hit_calls": self.drive.stats.vram_hit_calls,
                "pcie_miss_calls": self.drive.stats.pcie_miss_calls,
                "cpu_miss_calls": self.drive.stats.cpu_miss_calls,
                "cpu_ms_total": round(self.drive.stats.cpu_ms_total, 2),
                "pcie_bytes_total": self.drive.stats.pcie_bytes_total,
            },
            "session": {
                "committed_len": self.session.committed_len,
                "max_seq_len": self.session.max_seq_len,
                "int8_kv_bytes": self.session.kv_memory_bytes(),
                "checkpoints": len(self.session._checkpoints),
            },
        }

    def close(self) -> None:
        self.cache.quiesce_swaps()
        self.drive.close()
        self.store.close()

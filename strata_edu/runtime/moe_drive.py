"""MoE Drive: 3-Way Hybrid Expert Execution (VRAM Hit + PCIe DMA Staging + CPU Pool).

Native grouped CUDA dispatch alternates two staging banks on a dedicated
DMA stream. The compute stream consumes a bank only after its ready event;
DMA waits for the last projection to release that bank before overwriting it.

Mirrors Strata's `Drive` (`engine/src/program/generate.cpp`):
For each layer and each window of tokens `X [W, hidden_dim]`:
1. Group routed `(row, k)` pairs by unique `expert_id` so every expert blob is read
   and computed AT MOST ONCE per window (amortizing bandwidth across speculative rows!).
2. Split unique experts using `ExpertCache.slot_of(layer, eid)`:
   - **Hit (`slot >= 0`)**: Execute directly on GPU VRAM using `moe_cached_expert` (Triton).
   - **Miss (`slot == -1`)**: Split according to `CpuMoeMissPool.cur_pcie_frac`:
       * **PCIe DMA Staging (`n_pcie` experts)**: Copy Q4 blobs from Tier 1 Pinned RAM
         into a fixed-size GPU staging buffer (`staging_arena`) and execute on GPU (Triton).
       * **CPU Concurrent Pool (`n_cpu` experts)**: Dispatch concurrently to `CpuExpertWorkerPool`
         while the GPU executes VRAM hits + PCIe staged experts, then scatter-add results back!
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from strata_edu.cache.expert_cache import NOT_RESIDENT, ExpertCache
from strata_edu.kernels.ops import BackendKind, moe_cached_expert
from strata_edu.quant.q4 import ExpertBlobLayout
from strata_edu.runtime.cpu_moe_pool import (
    CpuExpertsConfig,
    CpuExpertWorkerPool,
    CpuMoeActivationInput,
    CpuMoeMissPool,
    default_auto_cpu_miss_workers,
    plan_cpu_moe_activation,
)
from strata_edu.storage.expert_store import ExpertStore
from strata_edu.storage.native_experts import NativeLayout


@dataclass
class MoEDriveStats:
    total_expert_calls: int = 0
    grouped_batches: int = 0
    single_groups: int = 0
    dma_batches: int = 0
    dma_reuses: int = 0
    vram_hit_calls: int = 0
    pcie_miss_calls: int = 0
    cpu_miss_calls: int = 0
    cpu_ms_total: float = 0.0
    pcie_bytes_total: int = 0

    @property
    def hit_rate(self) -> float:
        return self.vram_hit_calls / self.total_expert_calls if self.total_expert_calls > 0 else 0.0


class MoEDrive:
    """Coordinates Tier 0 VRAM hits, Tier 1/2 PCIe DMA misses, and CPU-pool misses."""

    def __init__(
        self,
        cache: ExpertCache,
        store: ExpertStore,
        layout: ExpertBlobLayout | NativeLayout,
        device: torch.device | str = "cpu",
        backend: BackendKind = "auto",
        staging_cap: int = 16,
        cpu_cfg: Optional[CpuExpertsConfig] = None,
        link_gbs: float = 24.0,
        explicit_pcie_frac: Optional[float] = None,
        deterministic: bool = False,
        async_dma: bool = True,
    ):
        self.grouped_native = True
        self.adaptive_grouping = True
        self.coordinate_cache = True
        self.prefetch_experts = True
        self.stable_native_order = deterministic
        self.native = None
        if isinstance(layout, NativeLayout):
            from strata_edu.kernels.native_gguf import NativeKernels
            from strata_edu.loaders.gguf_io import strata_quant_tables
            tables = strata_quant_tables()
            if tables is None:
                raise RuntimeError("Set STRATA_TOOLS_DIR to the Strata terminal/tools directory")
            self.native = NativeKernels(device, tables)
            explicit_pcie_frac = 1.0
        self.cache = cache
        self.store = store
        self.layout = layout
        self.device = torch.device(device)
        self.backend: BackendKind = backend
        self.staging_cap = max(1, int(staging_cap))
        self.stats = MoEDriveStats()

        pcie_capable = self.device.type == "cuda"
        workers = default_auto_cpu_miss_workers()
        cfg = cpu_cfg or CpuExpertsConfig()

        plan = plan_cpu_moe_activation(
            CpuMoeActivationInput(
                cfg=cfg,
                pool_frac=cache.pool_frac,
                link_gbs=link_gbs,
                cpu_workers=workers,
                staging_cap=self.staging_cap,
                pcie_explicit=(explicit_pcie_frac is not None),
                explicit_pcie_frac=-1.0 if explicit_pcie_frac is None else explicit_pcie_frac,
                deterministic=deterministic,
                pcie_capable=pcie_capable,
            )
        )
        self.plan = plan
        self.miss_pool = CpuMoeMissPool()
        self.miss_pool.configure(
            plan=plan,
            link_gbs=link_gbs,
            blob_bytes=float(layout.slot_stride),
            staging_cap=self.staging_cap,
        )

        # Fixed-size GPU staging arena for PCIe-DMA missed experts (zero runtime malloc)
        self.staging_arena: Optional[torch.Tensor] = (
            torch.zeros(self.staging_cap * layout.slot_stride, dtype=torch.uint8, device=self.device)
            if pcie_capable
            else None
        )
        self._dma_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device) if pcie_capable else None
        )

        self.async_dma = async_dma and self.native is not None and pcie_capable
        self._banks = []
        self._next_bank = 0
        if self.async_dma:
            for arena in (self.staging_arena, torch.empty_like(self.staging_arena)):
                # Ready protects the reader, consumed protects the next writer.
                self._banks.append((arena, torch.cuda.Event(), torch.cuda.Event()))
                arena.record_stream(self._dma_stream)
            self.cache.arena.record_stream(self._dma_stream)
            self._dma_stream.wait_stream(torch.cuda.current_stream(self.device))

        n_cpu_workers = plan.worker_override if plan.worker_override > 0 else workers
        self.cpu_pool = CpuExpertWorkerPool(n_workers=n_cpu_workers, layout=layout)

        # Per-window counters for online self-calibration
        self._win_cpu_ms: float = 0.0
        self._win_cpu_jobs: int = 0
        self._win_total_misses: int = 0

    def _run_expert(self, x, arena, slot, layer):
        if self.native is None:
            return moe_cached_expert(x, arena, slot, self.layout, backend=self.backend)
        fmt = self.layout.layers[layer]
        start = slot * self.layout.slot_stride
        return self.native.expert(x, arena[start:start + fmt.nbytes], fmt)

    def _stage_blob(self, dst: torch.Tensor, host_blob: torch.Tensor) -> None:
        dst.copy_(host_blob, non_blocking=(self.device.type == "cuda"))

    def _upload_chunk(self, layer_idx, chunk, stage=None, admission=None):
        if stage is None:
            stage = self.staging_arena
        stride = self.layout.slot_stride
        destinations = []
        # Small decode batches rarely hide a worker hand-off.
        if (self.prefetch_experts and self.native is not None and self.grouped_native
                and len(chunk) >= 8):
            self.store.prefetch(layer_idx, chunk)
        for stage_slot, eid in enumerate(chunk):
            if self.coordinate_cache and admission and eid in admission:
                host_blob = self.store.take_for_gpu(layer_idx, eid)
            else:
                host_blob = self.store.get_blob(layer_idx, eid)
            slot = self.cache.admit(layer_idx, eid, host_blob, self._stage_blob, admission)
            if slot == NOT_RESIDENT:
                dst = stage[stage_slot * stride : stage_slot * stride + host_blob.numel()]
                self._stage_blob(dst, host_blob)
                destinations.append((stage, stage_slot))
            else:
                destinations.append((self.cache.arena, slot))
            self.stats.pcie_bytes_total += host_blob.numel()
        return destinations

    def _single_group(self, layer, x, weights, ids, record_heat):
        """One projection group for a unique top-k that fits in one bank.

        The blocking route read in forward_layer has drained the previous
        compute work (including its DMA waits). Keep copies on this stream
        when there is no next chunk to pipeline.
        """
        cache = self.cache
        if record_heat:
            cache.record_routing(layer, ids)
        slots = [cache.slot_of(layer, eid) for eid in ids]
        missing = [i for i, slot in enumerate(slots) if slot == NOT_RESIDENT]
        n = len(missing)
        top = len(ids)
        cache.stats.hits += top - n
        cache.stats.misses += n
        self.stats.total_expert_calls += top
        self.stats.vram_hit_calls += top - n
        self.stats.pcie_miss_calls += n
        self._win_total_misses += n
        if n:
            misses = [ids[i] for i in missing]
            admission = cache.plan_admission(layer, misses, set(ids)) if cache.layer_admission else None
            locations = self._upload_chunk(layer, misses, admission=admission)
            for pos, (arena, slot) in zip(missing, locations):
                slots[pos] = slot if arena is cache.arena else -1 - slot
        plan = self.native.upload_plan([(slot, i, i) for i, slot in enumerate(slots)])
        parts = torch.empty((top, x.shape[1] + 4), dtype=torch.float32, device=x.device)
        x = x.contiguous()
        self.native.grouped(x, cache.arena, self.staging_arena, self.layout.slot_stride,
                            self.layout.layers[layer], plan, weights.contiguous(), parts)
        self.stats.grouped_batches += 1
        self.stats.single_groups += 1
        return self.native.combine(x, parts, top)

    def _grouped_layer(self, layer, x, weights, refs, hits, misses):
        x, weights = x.contiguous(), weights.contiguous()
        rows, top = weights.shape
        parts = torch.empty((rows * top, x.shape[1] + 4), dtype=torch.float32, device=x.device)
        ranks = [0] * rows

        def prepare(experts):
            plan = []
            for eid, slot in experts:
                for row, pos in refs[eid]:
                    ref = row * top + pos
                    # In deterministic mode cache residency must not choose the
                    # floating-point sum order. Use router rank as the output slot.
                    dest = ref if self.stable_native_order else row * top + ranks[row]
                    plan.append((slot, ref, dest))
                    ranks[row] += 1
            return self.native.upload_plan(plan)

        def launch(plan, stage):
            self.native.grouped(x, self.cache.arena, stage,
                                self.layout.slot_stride, self.layout.layers[layer],
                                plan, weights, parts)
            self.stats.grouped_batches += 1

        if not misses:
            launch(prepare(hits), self.staging_arena)
            return self.native.combine(x, parts, top)

        admission = self.cache.plan_admission(layer, misses, refs) if self.cache.layer_admission else None
        compute = torch.cuda.current_stream(self.device)
        if self.async_dma:
            # Hits reference disjoint slots and can run while the first H2D is in flight.
            # Queue the tiny descriptor transfer before the bulk traffic. Submit
            # resident compute after starting DMA, without waiting for its bank.
            hit_plan = prepare(hits) if hits else None
            for start in range(0, len(misses), self.staging_cap):
                chunk = misses[start:start + self.staging_cap]
                stage, ready, consumed = self._banks[self._next_bank]
                self._next_bank ^= 1
                with torch.cuda.stream(self._dma_stream):
                    # Waiting on a never-recorded CUDA event is a no-op on first use.
                    self._dma_stream.wait_event(consumed)
                    locations = self._upload_chunk(layer, chunk, stage, admission)
                    ready.record(self._dma_stream)
                if start == 0 and hit_plan is not None:
                    launch(hit_plan, stage)
                miss_plan = prepare(self._miss_slots(chunk, locations, refs))
                compute.wait_event(ready)
                launch(miss_plan, stage)
                consumed.record(compute)
                if self.stats.dma_batches >= 2:
                    self.stats.dma_reuses += 1
                self.stats.dma_batches += 1
        else:
            for start in range(0, len(misses), self.staging_cap):
                chunk = misses[start:start + self.staging_cap]
                locations = self._upload_chunk(layer, chunk, admission=admission)
                experts = list(hits) if start == 0 else []
                experts.extend(self._miss_slots(chunk, locations, refs))
                launch(prepare(experts), self.staging_arena)
        return self.native.combine(x, parts, top)

    def _miss_slots(self, chunk, locations, refs):
        experts = []
        for eid, (arena, slot) in zip(chunk, locations):
            experts.append((eid, slot if arena is self.cache.arena else -1 - slot))
            self.stats.pcie_miss_calls += len(refs[eid])
        return experts

    def begin_window(self) -> None:
        self._win_cpu_ms = 0.0
        self._win_cpu_jobs = 0
        self._win_total_misses = 0

    def end_window(self, active_rows: int = 1) -> None:
        if self._win_cpu_jobs > 0:
            self.miss_pool.on_window(
                ms_cpu_run=self._win_cpu_ms,
                cpu_jobs=self._win_cpu_jobs,
                active_batch_rows=active_rows,
                total_miss_jobs=self._win_total_misses,
            )

    def _split_misses(self, miss_eids: List[int]) -> Tuple[List[int], List[int]]:
        """Split unique missed expert IDs into `(pcie_eids, cpu_eids)`."""
        if not miss_eids:
            return [], []
        if self.staging_arena is None or not self.plan.cpu_miss_enabled and self.device.type != "cuda":
            return [], miss_eids
        if self.staging_arena is None:
            return [], miss_eids

        frac = self.miss_pool.cur_pcie_frac
        if not self.miss_pool.cpu_miss_enabled or frac >= 1.0:
            # Pure PCIe DMA (chunked if exceeding staging_cap)
            return miss_eids, []
        if frac <= 0.0:
            return [], miss_eids

        n_pcie = int(round(len(miss_eids) * frac))
        n_pcie = min(n_pcie, self.staging_cap, len(miss_eids))
        return miss_eids[:n_pcie], miss_eids[n_pcie:]

    def forward_layer(
        self,
        layer_idx: int,
        x_norm: torch.Tensor,
        top_idx: torch.Tensor,
        top_weights: torch.Tensor,
        record_heat: bool = True,
    ) -> torch.Tensor:
        """Execute all routed experts for `layer_idx` across a window `x_norm [W, H]`.

        Args:
            x_norm: [W, hidden_dim] on `self.device`
            top_idx: [W, top_k] int64 expert indices
            top_weights: [W, top_k] float32 routing weights
        Returns:
            routed_out: [W, hidden_dim] on `self.device` with `x_norm.dtype`
        """
        W, H = x_norm.shape
        top_idx_cpu = top_idx.detach().to("cpu").tolist()
        top_w_f32 = top_weights.detach().to(device=self.device, dtype=torch.float32)

        if (W == 1 and self.native is not None and self.grouped_native
                and self.adaptive_grouping and self.stable_native_order):
            ids = top_idx_cpu[0]
            if len(ids) <= self.staging_cap and len(set(ids)) == len(ids):
                return self._single_group(layer_idx, x_norm, top_w_f32, ids, record_heat)

        # Group (row_idx, k_pos) by unique expert_id so each expert runs ONCE per window
        expert_to_refs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        all_routed_eids: List[int] = []
        for row_i, row_eids in enumerate(top_idx_cpu):
            for k_pos, eid in enumerate(row_eids):
                expert_to_refs[eid].append((row_i, k_pos))
                all_routed_eids.append(eid)

        if record_heat:
            self.cache.record_routing(layer_idx, all_routed_eids)

        hit_list: List[Tuple[int, int]] = []  # (eid, slot_id)
        miss_eids: List[int] = []
        for eid in expert_to_refs:
            slot = self.cache.slot_of(layer_idx, eid)
            if slot != NOT_RESIDENT:
                hit_list.append((eid, slot))
                self.cache.stats.hits += len(expert_to_refs[eid])
                self.stats.vram_hit_calls += len(expert_to_refs[eid])
            else:
                miss_eids.append(eid)
                self.cache.stats.misses += len(expert_to_refs[eid])
            self.stats.total_expert_calls += len(expert_to_refs[eid])

        self._win_total_misses += len(miss_eids)
        if self.native is not None and self.grouped_native:
            return self._grouped_layer(layer_idx, x_norm, top_w_f32, expert_to_refs, hit_list, miss_eids)

        # ------------------------------------------------------------------
        pcie_eids, cpu_eids = self._split_misses(miss_eids)
        # 1. Dispatch CPU-Miss Pool FIRST so CPU runs concurrently with GPU!
        # ------------------------------------------------------------------
        t_cpu0 = time.perf_counter()
        cpu_futures = []
        if cpu_eids:
            # Transfer window activations once to CPU float32
            x_cpu_all = x_norm.detach().to(device="cpu", dtype=torch.float32)
            cpu_jobs: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
            for eid in cpu_eids:
                rows = [r for (r, _) in expert_to_refs[eid]]
                x_sub_cpu = x_cpu_all[rows]
                blob_cpu = self.store.get_blob(layer_idx, eid)
                cpu_jobs.append((eid, x_sub_cpu, blob_cpu))
                self.stats.cpu_miss_calls += len(rows)
            cpu_futures = self.cpu_pool.submit_batch(cpu_jobs)

        out_acc = torch.zeros((W, H), device=self.device, dtype=torch.float32)

        # Scalar benchmark oracle only. Production native dispatch returns above.
        ordered = [[None] * top_w_f32.shape[1] for _ in range(W)] if (
            self.native is not None and self.stable_native_order) else None

        def _scatter_add(eid: int, y_sub: torch.Tensor) -> None:
            refs = expert_to_refs[eid]
            y_f32 = y_sub.to(device=self.device, dtype=torch.float32)
            for idx_in_sub, (row_i, k_pos) in enumerate(refs):
                if ordered is not None:
                    ordered[row_i][k_pos] = y_f32[idx_in_sub]
                else:
                    out_acc[row_i].add_(y_f32[idx_in_sub], alpha=float(top_w_f32[row_i, k_pos].item()))

        # ------------------------------------------------------------------
        # 2. Execute Tier 0 VRAM Hits directly from ExpertCache arena (Triton)
        # ------------------------------------------------------------------
        for eid, slot in hit_list:
            rows = [r for (r, _) in expert_to_refs[eid]]
            x_sub = x_norm[rows]
            y_sub = self._run_expert(x_sub, self.cache.arena, slot, layer_idx)
            _scatter_add(eid, y_sub)

        # ------------------------------------------------------------------
        # 3. Execute PCIe-DMA Misses via fixed GPU staging buffer (Triton)
        # ------------------------------------------------------------------
        if pcie_eids and self.staging_arena is not None:
            for chunk_start in range(0, len(pcie_eids), self.staging_cap):
                chunk = pcie_eids[chunk_start : chunk_start + self.staging_cap]
                destinations = self._upload_chunk(layer_idx, chunk)
                for stage_slot, eid in enumerate(chunk):
                    rows = [r for (r, _) in expert_to_refs[eid]]
                    x_sub = x_norm[rows]
                    arena, slot = destinations[stage_slot]
                    y_sub = self._run_expert(x_sub, arena, slot, layer_idx)
                    self.stats.pcie_miss_calls += len(rows)
                    _scatter_add(eid, y_sub)

        # ------------------------------------------------------------------
        # 4. Join CPU-Miss Pool results and merge back onto GPU
        # ------------------------------------------------------------------
        if cpu_futures:
            for eid, fut in cpu_futures:
                y_sub_cpu = fut.result()
                _scatter_add(eid, y_sub_cpu)
            cpu_ms = (time.perf_counter() - t_cpu0) * 1000.0
            self.stats.cpu_ms_total += cpu_ms
            self._win_cpu_ms += cpu_ms
            self._win_cpu_jobs += len(cpu_eids)

        if ordered is not None:
            for row, results in enumerate(ordered):
                for pos, result in enumerate(results):
                    out_acc[row].add_(result, alpha=float(top_w_f32[row, pos].item()))
        return out_acc.to(x_norm.dtype)

    def close(self) -> None:
        if self._banks:
            self._dma_stream.synchronize()
        self.cpu_pool.close()

"""Concurrent CPU-Miss MoE Policy, Online Self-Calibrator, and Ryzen 9950X Worker Pool.

Directly inspired by Strata's `engine/include/strata/core/cpu_moe_pool.hpp`:
- Zero overhead when 100% resident (`pool_frac >= cpu_on_pool_frac`): CPU pool stays dormant.
- When VRAM spills occur, dynamically splits missed experts between:
    * GPU PCIe DMA Staging (`pcie_frac` share)
    * Concurrent CPU Worker Pool (`1 - pcie_frac` share)
- Online self-calibrator (`CpuMoeMissPool.on_window`) measures observed CPU miss throughput
  against PCIe H2D link bandwidth (`link_gbs`) and adjusts `pcie_frac` in `[share_floor, share_ceiling]`
  (or jumps to `1.0` pure DMA on fast PCIe links when DMA clearly beats CPU and misses fit staging).
"""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Tuple

import torch

from strata_edu.kernels.torch_ops import moe_blob_swiglu_torch
from strata_edu.quant.q4 import ExpertBlobLayout


class CpuExpertsMode(str, Enum):
    AUTO = "auto"
    OFF = "off"
    FIXED = "fixed"


@dataclass
class CpuExpertsConfig:
    mode: CpuExpertsMode = CpuExpertsMode.AUTO
    forced_threads: int = 0


def parse_cpu_experts_env(value: Optional[str]) -> CpuExpertsConfig:
    """Parse STRATA_CPU_EXPERTS / --cpu-experts ('auto' | '0'/'off' | positive int N)."""
    if value is None:
        return CpuExpertsConfig(CpuExpertsMode.AUTO, 0)
    s = value.strip().lower()
    if s in ("", "auto"):
        return CpuExpertsConfig(CpuExpertsMode.AUTO, 0)
    if s in ("0", "off", "false", "no"):
        return CpuExpertsConfig(CpuExpertsMode.OFF, 0)
    try:
        n = int(s)
        if n >= 1:
            return CpuExpertsConfig(CpuExpertsMode.FIXED, min(n, 256))
    except ValueError:
        pass
    return CpuExpertsConfig(CpuExpertsMode.AUTO, 0)


def default_auto_cpu_miss_workers(detected_workers: Optional[int] = None, max_auto_workers: int = 16) -> int:
    """Cap default auto CPU-miss workers (16 matches Ryzen 9 9950X physical AVX-512 cores)."""
    cores = detected_workers if detected_workers is not None else (os.cpu_count() or 4)
    return max(1, min(cores, max_auto_workers))


@dataclass
class CpuMoePolicyThresholds:
    cpu_on_pool_frac: float = 0.99
    cpu_off_link_gbs: float = 10.0
    fast_link_ratio: float = 0.80
    share_ceiling: float = 0.95
    share_floor: float = 0.10
    batch_dma_max_rows: int = 4


@dataclass
class CpuMoeActivationInput:
    cfg: CpuExpertsConfig = field(default_factory=CpuExpertsConfig)
    pool_frac: float = 1.0
    link_gbs: float = 24.0  # Typical RTX 4090D PCIe 4.0 x16 pinned H2D (~24-26 GB/s)
    cpu_workers: int = 16   # Ryzen 9 9950X 16 physical cores
    batch_slots: int = 1
    staging_cap: int = 16
    discrete_gpu: bool = True
    pcie_explicit: bool = False
    explicit_pcie_frac: float = -1.0
    deterministic: bool = False
    pcie_capable: bool = True
    fallback_pcie_frac: float = 0.55
    thr: CpuMoePolicyThresholds = field(default_factory=CpuMoePolicyThresholds)


@dataclass
class CpuMoeActivationPlan:
    dormant: bool = True
    cpu_miss_enabled: bool = False
    self_calibrate: bool = False
    initial_pcie_frac: float = 0.0
    worker_override: int = 0
    reason: str = "resident"


def plan_cpu_moe_activation(inp: CpuMoeActivationInput) -> CpuMoeActivationPlan:
    """Pure deterministic planner mirroring Strata's `plan_cpu_moe_activation`."""
    # Invariant 1: 100% resident -> completely dormant (0 threads, 0 overhead)
    if inp.pool_frac >= inp.thr.cpu_on_pool_frac:
        return CpuMoeActivationPlan(
            dormant=True,
            cpu_miss_enabled=False,
            self_calibrate=False,
            initial_pcie_frac=1.0 if inp.pcie_capable else 0.0,
            reason="resident",
        )

    # Explicit --pcie-frac always overrides auto share
    if inp.pcie_explicit:
        frac = max(0.0, min(1.0, float(inp.explicit_pcie_frac)))
        cpu_on = (frac < 1.0) and (inp.cfg.mode != CpuExpertsMode.OFF)
        if not cpu_on and inp.pcie_capable:
            frac = 1.0
        return CpuMoeActivationPlan(
            dormant=not cpu_on,
            cpu_miss_enabled=cpu_on,
            self_calibrate=False,
            initial_pcie_frac=frac,
            worker_override=inp.cfg.forced_threads if inp.cfg.mode == CpuExpertsMode.FIXED else 0,
            reason="explicit_pcie_frac",
        )

    # Explicit CPU off -> pure PCIe DMA
    if inp.cfg.mode == CpuExpertsMode.OFF and inp.pcie_capable:
        return CpuMoeActivationPlan(
            dormant=True,
            cpu_miss_enabled=False,
            self_calibrate=False,
            initial_pcie_frac=1.0,
            reason="cpu_experts_off",
        )

    # No PCIe DMA capability (e.g., CPU-only machine) -> 100% CPU pool
    if not inp.pcie_capable:
        return CpuMoeActivationPlan(
            dormant=False,
            cpu_miss_enabled=True,
            self_calibrate=False,
            initial_pcie_frac=0.0,
            worker_override=inp.cfg.forced_threads if inp.cfg.mode == CpuExpertsMode.FIXED else 0,
            reason="no_pcie_dma",
        )

    # Fixed worker count -> concurrent CPU + PCIe hybrid
    if inp.cfg.mode == CpuExpertsMode.FIXED:
        return CpuMoeActivationPlan(
            dormant=False,
            cpu_miss_enabled=True,
            self_calibrate=not inp.deterministic,
            initial_pcie_frac=max(inp.thr.share_floor, min(inp.thr.share_ceiling, inp.fallback_pcie_frac)),
            worker_override=inp.cfg.forced_threads,
            reason="fixed_cpu_workers",
        )

    # Auto mode: choose initial share from link_gbs and enable online self-calibration
    if inp.link_gbs > 0.0:
        # Rough initial prior: compare PCIe link against ~35 GB/s DDR5 single-socket CPU expert read
        est_cpu_gbs = min(48.0, max(8.0, 2.5 * max(1, inp.cpu_workers)))
        init_frac = inp.link_gbs / (inp.link_gbs + est_cpu_gbs)
        init_frac = max(inp.thr.share_floor, min(inp.thr.share_ceiling, init_frac))
    else:
        init_frac = inp.fallback_pcie_frac

    return CpuMoeActivationPlan(
        dormant=False,
        cpu_miss_enabled=True,
        self_calibrate=(not inp.deterministic) and (inp.link_gbs > 0.0),
        initial_pcie_frac=init_frac,
        reason="auto_hybrid",
    )


class CpuMoeMissPool:
    """Online self-calibrator for concurrent CPU-miss vs PCIe-DMA miss splitting."""

    def __init__(self) -> None:
        self.dormant: bool = True
        self.cpu_miss_enabled: bool = False
        self.calibrating: bool = False
        self.link_gbs: float = 0.0
        self.blob_bytes: float = 0.0
        self.staging_cap: int = 16
        self.cur_pcie_frac: float = 0.0
        self.thr: CpuMoePolicyThresholds = CpuMoePolicyThresholds()
        self.updates: int = 0
        self._acc_ms: float = 0.0
        self._acc_jobs: int = 0
        self._acc_win: int = 0

    def configure(
        self,
        plan: CpuMoeActivationPlan,
        link_gbs: float,
        blob_bytes: float,
        staging_cap: int = 16,
        thr: Optional[CpuMoePolicyThresholds] = None,
    ) -> None:
        self.dormant = plan.dormant
        self.cpu_miss_enabled = plan.cpu_miss_enabled
        self.calibrating = plan.self_calibrate
        self.link_gbs = float(link_gbs)
        self.blob_bytes = float(blob_bytes)
        self.staging_cap = int(staging_cap)
        self.cur_pcie_frac = float(plan.initial_pcie_frac)
        self.thr = thr or CpuMoePolicyThresholds()
        self.updates = 0
        self._acc_ms = 0.0
        self._acc_jobs = 0
        self._acc_win = 0

    def on_window(
        self,
        ms_cpu_run: float,
        cpu_jobs: int,
        active_batch_rows: int = 1,
        total_miss_jobs: int = 0,
    ) -> Tuple[float, bool]:
        """Update calibration after a decode window.

        Returns:
            (new_pcie_frac, dma_won):
                `new_pcie_frac` is in [0.0, 1.0], or -1.0 if unchanged this window.
                `dma_won` is True if fast PCIe DMA decisively beats CPU-miss execution.
        """
        if not self.calibrating or cpu_jobs <= 0 or ms_cpu_run <= 0.0 or self.blob_bytes <= 0.0:
            return -1.0, False

        self._acc_ms += ms_cpu_run
        self._acc_jobs += cpu_jobs
        self._acc_win += 1

        # Aggregate over 4 windows before adjusting to smooth scheduling jitter
        if self._acc_win < 4:
            return -1.0, False

        total_bytes = self._acc_jobs * self.blob_bytes
        cpu_gbs = (total_bytes / 1e9) / (self._acc_ms / 1e3)
        self._acc_ms = 0.0
        self._acc_jobs = 0
        self._acc_win = 0

        # If PCIe link is fast and beats CPU throughput by fast_link_ratio, and misses fit staging:
        dma_won = False
        if (
            self.link_gbs >= self.thr.cpu_off_link_gbs
            and active_batch_rows <= self.thr.batch_dma_max_rows
            and total_miss_jobs <= self.staging_cap
            and self.link_gbs >= self.thr.fast_link_ratio * max(cpu_gbs, 1e-6)
            and self.link_gbs >= 20.0
            and cpu_gbs < self.link_gbs * 0.5
        ):
            self.cur_pcie_frac = 1.0
            self.updates += 1
            dma_won = True
            return self.cur_pcie_frac, dma_won

        # Ideal balanced share so GPU PCIe transfer time == CPU compute time:
        #   pcie_frac / link_gbs == (1 - pcie_frac) / cpu_gbs
        #   => pcie_frac = link_gbs / (link_gbs + cpu_gbs)
        target = self.link_gbs / max(self.link_gbs + cpu_gbs, 1e-6)
        target = max(self.thr.share_floor, min(self.thr.share_ceiling, target))
        # Exponential smoothing (0.5 old + 0.5 new)
        updated = 0.5 * self.cur_pcie_frac + 0.5 * target
        if abs(updated - self.cur_pcie_frac) < 0.02:
            return -1.0, False
        self.cur_pcie_frac = updated
        self.updates += 1
        return self.cur_pcie_frac, False


class CpuExpertWorkerPool:
    """Thread pool for evaluating missed Q4 MoE experts concurrently on CPU (Ryzen 9 9950X)."""

    def __init__(self, n_workers: int, layout: ExpertBlobLayout):
        self.n_workers = max(1, int(n_workers))
        self.layout = layout
        self._executor: Optional[ThreadPoolExecutor] = None

    def _ensure_pool(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.n_workers, thread_name_prefix="strata-cpu-moe")
        return self._executor

    def submit_batch(
        self,
        jobs: List[Tuple[int, torch.Tensor, torch.Tensor]],
    ) -> List[Tuple[int, Future[torch.Tensor]]]:
        """Asynchronously submit `(expert_id, x_cpu, blob_cpu)` jobs to the CPU worker pool.

        PyTorch C++ tensor ops release the Python GIL, so multiple threads evaluate
        distinct missed experts concurrently across CPU cores while the GPU runs VRAM hits!
        """
        if not jobs:
            return []
        if len(jobs) == 1 or self.n_workers == 1:
            # Avoid threadpool dispatch overhead for a single job
            eid, x_cpu, blob_cpu = jobs[0]
            fut: Future[torch.Tensor] = Future()
            fut.set_result(moe_blob_swiglu_torch(x_cpu, blob_cpu, self.layout))
            return [(eid, fut)]

        pool = self._ensure_pool()
        layout = self.layout
        futs: List[Tuple[int, Future[torch.Tensor]]] = []
        for eid, x_cpu, blob_cpu in jobs:
            futs.append((eid, pool.submit(moe_blob_swiglu_torch, x_cpu, blob_cpu, layout)))
        return futs

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

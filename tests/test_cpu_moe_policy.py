"""Unit tests for Strata's CpuMoeActivationPlan and CpuMoeMissPool online self-calibrator."""

from strata_edu.runtime.cpu_moe_pool import (
    CpuExpertsConfig,
    CpuExpertsMode,
    CpuMoeActivationInput,
    CpuMoeMissPool,
    default_auto_cpu_miss_workers,
    parse_cpu_experts_env,
    plan_cpu_moe_activation,
)


def test_parse_cpu_experts_env():
    assert parse_cpu_experts_env(None).mode == CpuExpertsMode.AUTO
    assert parse_cpu_experts_env("auto").mode == CpuExpertsMode.AUTO
    assert parse_cpu_experts_env("0").mode == CpuExpertsMode.OFF
    assert parse_cpu_experts_env("off").mode == CpuExpertsMode.OFF
    fixed = parse_cpu_experts_env("12")
    assert fixed.mode == CpuExpertsMode.FIXED and fixed.forced_threads == 12
    clamped = parse_cpu_experts_env("999")
    assert clamped.mode == CpuExpertsMode.FIXED and clamped.forced_threads == 256
    assert parse_cpu_experts_env("invalid").mode == CpuExpertsMode.AUTO
    assert default_auto_cpu_miss_workers(32, max_auto_workers=16) == 16


def test_plan_cpu_moe_activation_invariants():
    # 100% resident -> dormant, zero overhead
    p_res = plan_cpu_moe_activation(CpuMoeActivationInput(pool_frac=1.0))
    assert p_res.dormant is True
    assert p_res.cpu_miss_enabled is False
    assert p_res.reason == "resident"

    # Explicit CPU off -> pure PCIe DMA
    p_off = plan_cpu_moe_activation(
        CpuMoeActivationInput(cfg=CpuExpertsConfig(CpuExpertsMode.OFF), pool_frac=0.5, pcie_capable=True)
    )
    assert p_off.dormant is True
    assert p_off.initial_pcie_frac == 1.0

    # Explicit --pcie-frac override
    p_exp = plan_cpu_moe_activation(
        CpuMoeActivationInput(pool_frac=0.5, pcie_explicit=True, explicit_pcie_frac=0.35)
    )
    assert p_exp.cpu_miss_enabled is True
    assert p_exp.self_calibrate is False
    assert abs(p_exp.initial_pcie_frac - 0.35) < 1e-6

    # CPU-only machine (no PCIe DMA)
    p_cpu = plan_cpu_moe_activation(CpuMoeActivationInput(pool_frac=0.4, pcie_capable=False))
    assert p_cpu.cpu_miss_enabled is True
    assert p_cpu.initial_pcie_frac == 0.0

    # Auto hybrid on RTX 4090D + Ryzen 9950X
    p_auto = plan_cpu_moe_activation(
        CpuMoeActivationInput(pool_frac=0.5, link_gbs=25.0, cpu_workers=16, deterministic=False)
    )
    assert p_auto.cpu_miss_enabled is True
    assert p_auto.self_calibrate is True
    assert 0.10 <= p_auto.initial_pcie_frac <= 0.95


def test_cpu_moe_miss_pool_self_calibration():
    plan = plan_cpu_moe_activation(
        CpuMoeActivationInput(pool_frac=0.5, link_gbs=25.0, cpu_workers=16, deterministic=False)
    )
    pool = CpuMoeMissPool()
    pool.configure(plan, link_gbs=25.0, blob_bytes=1_000_000.0, staging_cap=16)

    # Simulate very slow CPU (1 MB / 5 ms = 0.2 GB/s << 25 GB/s PCIe 4.0) over 4 windows
    dma_won = False
    frac = -1.0
    for _ in range(4):
        frac, dma_won = pool.on_window(ms_cpu_run=5.0, cpu_jobs=1, active_batch_rows=1, total_miss_jobs=4)
    assert dma_won is True
    assert frac == 1.0
    assert pool.updates == 1

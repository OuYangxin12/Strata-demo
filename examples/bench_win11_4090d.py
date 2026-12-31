"""Windows 11 + RTX 4090D + Ryzen 9 9950X verification & micro-benchmark script.

Run this script on your target RTX 4090D Windows 11 machine to:
1. Verify all 5 Triton kernels against the PyTorch reference oracle on CUDA (sm_89).
2. Observe Triton vs PyTorch Q4 MoE expert latency and INT8 KV attention latency.
3. Run the `demo_4090d` 3-tier engine with real VRAM ExpertCache + Pinned Host RAM + CPU Pool.
"""

from __future__ import annotations

import time

import torch

from strata_edu.kernels.ops import TRITON_AVAILABLE, is_triton_usable
from strata_edu.kernels.torch_ops import (
    gdn_recurrent_step_torch,
    int8_kv_attention_torch,
    moe_cached_expert_torch,
    q4_linear_torch,
    quantize_kv_int8_torch,
    rmsnorm_torch,
)
from strata_edu.kernels.triton_ops import (
    gdn_recurrent_step_triton,
    int8_kv_attention_triton,
    moe_cached_expert_triton,
    q4_linear_triton,
    rmsnorm_triton,
)
from strata_edu.model.config import HybridMoEConfig
from strata_edu.quant.q4 import ExpertBlobLayout, pack_expert_blob, quantize_q4_0
from strata_edu.runtime.engine import StrataEngine


def verify_all_triton_kernels() -> None:
    if not is_triton_usable("cuda"):
        print(f"[SKIP] CUDA+Triton unavailable (cuda={torch.cuda.is_available()}, triton={TRITON_AVAILABLE}).")
        return

    dev = torch.device("cuda")
    print(f"[CUDA] Device: {torch.cuda.get_device_name(dev)}, capability={torch.cuda.get_device_capability(dev)}")
    torch.manual_seed(0)

    # 1. RMSNorm
    x = torch.randn(8, 1024, device=dev, dtype=torch.float16)
    w = torch.randn(1024, device=dev, dtype=torch.float16)
    diff = (rmsnorm_triton(x, w) - rmsnorm_torch(x, w)).abs().max().item()
    print(f"  [1/5] rmsnorm_triton max_abs_diff          = {diff:.6f}")
    assert diff < 1e-2

    # 2. Q4 Linear
    w_lin = torch.randn(512, 1024, device=dev, dtype=torch.float32) * 0.05
    qmat = quantize_q4_0(w_lin)
    y_tr = q4_linear_triton(x, qmat.qweight.to(dev), qmat.scales.to(dev))
    y_pt = q4_linear_torch(x, qmat.qweight.to(dev), qmat.scales.to(dev))
    diff = (y_tr - y_pt).abs().max().item()
    print(f"  [2/5] q4_linear_triton max_abs_diff        = {diff:.6f}")
    assert diff < 2e-2

    # 3. Slot-Indexed Cached Expert SwiGLU
    layout = ExpertBlobLayout.create(hidden_dim=1024, inter_dim=1024, group_size=32)
    blob = pack_expert_blob(
        torch.randn(1024, 1024) * 0.04,
        torch.randn(1024, 1024) * 0.04,
        torch.randn(1024, 1024) * 0.04,
        layout,
    )
    arena = torch.zeros(4 * layout.slot_stride, dtype=torch.uint8, device=dev)
    arena[2 * layout.slot_stride : 3 * layout.slot_stride].copy_(blob.to(dev))
    y_tr = moe_cached_expert_triton(x[:4], arena, slot_id=2, layout=layout)
    y_pt = moe_cached_expert_torch(x[:4], arena, slot_id=2, layout=layout)
    diff = (y_tr - y_pt).abs().max().item()
    print(f"  [3/5] moe_cached_expert_triton max_abs_diff= {diff:.6f}")
    assert diff < 3e-2

    # 4. INT8 KV Attention
    q = torch.randn(4, 16, 64, device=dev, dtype=torch.float16)
    k = torch.randn(128, 4, 64, device=dev, dtype=torch.float16)
    v = torch.randn(128, 4, 64, device=dev, dtype=torch.float16)
    k_i8, k_s = quantize_kv_int8_torch(k)
    v_i8, v_s = quantize_kv_int8_torch(v)
    lens = torch.tensor([125, 126, 127, 128], device=dev, dtype=torch.int32)
    y_tr = int8_kv_attention_triton(q, k_i8, k_s, v_i8, v_s, lens)
    y_pt = int8_kv_attention_torch(q, k_i8, k_s, v_i8, v_s, lens)
    diff = (y_tr - y_pt).abs().max().item()
    print(f"  [4/5] int8_kv_attention_triton max_abs_diff= {diff:.6f}")
    assert diff < 2e-2

    # 5. GDN Recurrent Step
    gq = torch.randn(8, 64, device=dev, dtype=torch.float16)
    gk = torch.nn.functional.normalize(torch.randn(8, 64, device=dev, dtype=torch.float32), dim=-1).to(torch.float16)
    gv = torch.randn(8, 64, device=dev, dtype=torch.float16)
    ga = torch.full((8,), 0.85, device=dev, dtype=torch.float16)
    gb = torch.full((8,), 0.35, device=dev, dtype=torch.float16)
    gs = torch.randn(8, 64, 64, device=dev, dtype=torch.float32) * 0.1
    o_tr, s_tr = gdn_recurrent_step_triton(gq, gk, gv, ga, gb, gs)
    o_pt, s_pt = gdn_recurrent_step_torch(gq, gk, gv, ga, gb, gs)
    diff_o = (o_tr - o_pt).abs().max().item()
    diff_s = (s_tr - s_pt).abs().max().item()
    print(f"  [5/5] gdn_recurrent_step_triton diff       = out:{diff_o:.6f}, state:{diff_s:.6f}")
    assert diff_o < 2e-2 and diff_s < 1e-4

    print("\nAll 5 Triton kernels PASSED numerical parity on CUDA!")


def run_engine_smoke() -> None:
    cfg = HybridMoEConfig.teaching()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    backend = "triton" if is_triton_usable("cuda") else "torch"
    engine = StrataEngine.from_synthetic(
        cfg=cfg,
        vram_slots=cfg.total_expert_pairs // 2,
        device=dev,
        backend=backend,
    )
    prompt = [10, 20, 30, 40, 50, 60, 70, 80] * 3
    t0 = time.perf_counter()
    res = engine.generate(prompt, max_new_tokens=32, use_spec=True)
    dt = (time.perf_counter() - t0) * 1000.0
    print(
        f"\n[Engine Smoke] device={dev}, backend={backend}, total={dt:.1f} ms, "
        f"decode_tps={res.decode_tps:.1f}, vram_hit_rate={res.vram_hit_rate:.1%}"
    )
    engine.close()


if __name__ == "__main__":
    verify_all_triton_kernels()
    run_engine_smoke()

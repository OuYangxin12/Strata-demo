"""Operator tests & Triton vs PyTorch numerical parity suite.

- On CPU-only environments: validates `triton_ops.py` AST/syntax, dispatcher fallback,
  and all 5 PyTorch reference operators (`rmsnorm`, `q4_linear`, `moe_cached_expert`,
  `int8_kv_attention`, `gdn_recurrent_step`).
- On CUDA + Triton (e.g., Windows 11 + RTX 4090D + triton-windows): automatically runs
  strict numerical parity tests comparing all 5 Triton kernels against PyTorch references!
"""

import ast
from pathlib import Path

import pytest
import torch

from strata_edu.kernels.ops import (
    gdn_recurrent_step,
    int8_kv_attention,
    is_triton_usable,
    moe_cached_expert,
    q4_linear,
    quantize_kv_int8_torch,
    resolve_backend,
    rmsnorm,
)
from strata_edu.kernels.torch_ops import (
    gdn_recurrent_step_torch,
    int8_kv_attention_torch,
    moe_cached_expert_torch,
    q4_linear_torch,
    rmsnorm_torch,
)
from strata_edu.kernels.triton_ops import (
    gdn_recurrent_step_triton,
    int8_kv_attention_triton,
    moe_cached_expert_triton,
    q4_linear_triton,
    rmsnorm_triton,
)
from strata_edu.quant.q4 import ExpertBlobLayout, pack_expert_blob, quantize_q4_0


def test_triton_ops_source_parses_cleanly():
    src = Path(__file__).resolve().parents[1] / "strata_edu" / "kernels" / "triton_ops.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for expected in (
        "rmsnorm_triton",
        "q4_linear_triton",
        "moe_cached_expert_triton",
        "int8_kv_attention_triton",
        "gdn_recurrent_step_triton",
    ):
        assert expected in fn_names


def test_cpu_reference_operators_and_dispatcher():
    torch.manual_seed(0)
    x = torch.randn(4, 64)
    w = torch.randn(64)
    assert resolve_backend("auto", x) == "torch"
    assert torch.allclose(rmsnorm(x, w, backend="auto"), rmsnorm_torch(x, w))

    qmat = quantize_q4_0(torch.randn(32, 64) * 0.1)
    y_q4 = q4_linear(x, qmat.qweight, qmat.scales, backend="auto")
    assert y_q4.shape == (4, 32)

    layout = ExpertBlobLayout.create(64, 64, 32)
    blob = pack_expert_blob(torch.randn(64, 64) * 0.1, torch.randn(64, 64) * 0.1, torch.randn(64, 64) * 0.1, layout)
    arena = torch.zeros(3 * layout.slot_stride, dtype=torch.uint8)
    arena[layout.slot_stride : 2 * layout.slot_stride].copy_(blob)
    y_moe = moe_cached_expert(x, arena, slot_id=1, layout=layout, backend="auto")
    assert y_moe.shape == (4, 64)

    q = torch.randn(3, 4, 16)
    k_i8, k_s = quantize_kv_int8_torch(torch.randn(10, 2, 16))
    v_i8, v_s = quantize_kv_int8_torch(torch.randn(10, 2, 16))
    lens = torch.tensor([8, 9, 10], dtype=torch.int32)
    y_attn = int8_kv_attention(q, k_i8, k_s, v_i8, v_s, lens, backend="auto")
    assert y_attn.shape == (3, 4, 16)

    gq = torch.randn(2, 16)
    gk = torch.nn.functional.normalize(torch.randn(2, 16), dim=-1)
    gv = torch.randn(2, 16)
    ga = torch.tensor([0.9, 0.8])
    gb = torch.tensor([0.3, 0.4])
    gs = torch.zeros(2, 16, 16)
    out_gdn, new_s = gdn_recurrent_step(gq, gk, gv, ga, gb, gs, backend="auto")
    assert out_gdn.shape == (2, 16) and new_s.shape == (2, 16, 16)


@pytest.mark.skipif(not is_triton_usable("cuda"), reason="Requires CUDA GPU + Triton (e.g. RTX 4090D + triton-windows)")
def test_all_five_triton_kernels_parity_on_cuda():
    dev = torch.device("cuda")
    torch.manual_seed(42)

    # 1. RMSNorm
    x = torch.randn(6, 256, device=dev, dtype=torch.float16)
    w = torch.randn(256, device=dev, dtype=torch.float16)
    assert torch.allclose(rmsnorm_triton(x, w), rmsnorm_torch(x, w), atol=1e-2, rtol=1e-2)

    # 2. Q4 Linear
    qmat = quantize_q4_0(torch.randn(128, 256) * 0.05)
    y_tr = q4_linear_triton(x, qmat.qweight.to(dev), qmat.scales.to(dev))
    y_pt = q4_linear_torch(x, qmat.qweight.to(dev), qmat.scales.to(dev))
    assert torch.allclose(y_tr, y_pt, atol=2e-2, rtol=2e-2)

    # 3. Cached Expert SwiGLU
    layout = ExpertBlobLayout.create(256, 256, 32)
    blob = pack_expert_blob(
        torch.randn(256, 256) * 0.05,
        torch.randn(256, 256) * 0.05,
        torch.randn(256, 256) * 0.05,
        layout,
    )
    arena = torch.zeros(3 * layout.slot_stride, dtype=torch.uint8, device=dev)
    arena[2 * layout.slot_stride : 3 * layout.slot_stride].copy_(blob.to(dev))
    y_tr = moe_cached_expert_triton(x[:3], arena, slot_id=2, layout=layout)
    y_pt = moe_cached_expert_torch(x[:3], arena, slot_id=2, layout=layout)
    assert torch.allclose(y_tr, y_pt, atol=3e-2, rtol=3e-2)

    # 4. INT8 KV Attention
    q = torch.randn(4, 8, 32, device=dev, dtype=torch.float16)
    k_i8, k_s = quantize_kv_int8_torch(torch.randn(64, 2, 32, device=dev, dtype=torch.float16))
    v_i8, v_s = quantize_kv_int8_torch(torch.randn(64, 2, 32, device=dev, dtype=torch.float16))
    lens = torch.tensor([61, 62, 63, 64], device=dev, dtype=torch.int32)
    y_tr = int8_kv_attention_triton(q, k_i8, k_s, v_i8, v_s, lens)
    y_pt = int8_kv_attention_torch(q, k_i8, k_s, v_i8, v_s, lens)
    assert torch.allclose(y_tr, y_pt, atol=2e-2, rtol=2e-2)

    # 5. GDN Recurrent Step
    gq = torch.randn(4, 32, device=dev, dtype=torch.float16)
    gk = torch.nn.functional.normalize(torch.randn(4, 32, device=dev, dtype=torch.float32), dim=-1).to(torch.float16)
    gv = torch.randn(4, 32, device=dev, dtype=torch.float16)
    ga = torch.full((4,), 0.85, device=dev, dtype=torch.float16)
    gb = torch.full((4,), 0.35, device=dev, dtype=torch.float16)
    gs = torch.randn(4, 32, 32, device=dev, dtype=torch.float32) * 0.1
    o_tr, s_tr = gdn_recurrent_step_triton(gq, gk, gv, ga, gb, gs)
    o_pt, s_pt = gdn_recurrent_step_torch(gq, gk, gv, ga, gb, gs)
    assert torch.allclose(o_tr, o_pt, atol=2e-2, rtol=2e-2)
    assert torch.allclose(s_tr, s_pt, atol=1e-4, rtol=1e-4)

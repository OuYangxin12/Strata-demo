"""Tests for Group-32 INT4 quantization, ExpertBlob packing, and 3-tier STRK ExpertStore."""

from pathlib import Path

import torch
import torch.nn.functional as F

from strata_edu.kernels.torch_ops import moe_blob_swiglu_torch
from strata_edu.quant.q4 import (
    ExpertBlobLayout,
    dequantize_q4_0,
    pack_expert_blob,
    quantize_q4_0,
    unpack_expert_blob_views,
)
from strata_edu.storage.expert_store import ExpertStore, write_expert_pack


def test_q4_roundtrip_accuracy_and_zero_group():
    torch.manual_seed(0)
    w = torch.randn(64, 128) * 0.1
    w[0, :32] = 0.0  # All-zero group edge case

    qmat = quantize_q4_0(w, group_size=32)
    assert qmat.qweight.dtype == torch.uint8
    assert qmat.qweight.shape == (64, 64)
    assert qmat.scales.dtype == torch.float16
    assert qmat.scales.shape == (64, 4)

    w_hat = dequantize_q4_0(qmat.qweight, qmat.scales, group_size=32)
    assert torch.allclose(w_hat[0, :32], torch.zeros(32))
    cos = F.cosine_similarity(w.reshape(-1), w_hat.reshape(-1), dim=0).item()
    assert cos > 0.992


def test_expert_blob_layout_alignment_and_swiglu_parity():
    layout = ExpertBlobLayout.create(hidden_dim=64, inter_dim=96, group_size=32)
    assert layout.slot_stride % 256 == 0
    for off in (
        layout.gate_q_off,
        layout.gate_s_off,
        layout.up_q_off,
        layout.up_s_off,
        layout.down_q_off,
        layout.down_s_off,
    ):
        assert off % 16 == 0

    torch.manual_seed(1)
    wg = torch.randn(96, 64) * 0.1
    wu = torch.randn(96, 64) * 0.1
    wd = torch.randn(64, 96) * 0.1
    blob = pack_expert_blob(wg, wu, wd, layout)
    assert blob.shape == (layout.slot_stride,)

    gq, gs, uq, us, dq, ds = unpack_expert_blob_views(blob, layout)
    x = torch.randn(3, 64)
    y_blob = moe_blob_swiglu_torch(x, blob, layout)

    # Exact match against manual dequantized SwiGLU
    wg_d = dequantize_q4_0(gq, gs, 32)
    wu_d = dequantize_q4_0(uq, us, 32)
    wd_d = dequantize_q4_0(dq, ds, 32)
    y_ref = F.linear(F.silu(F.linear(x, wg_d)) * F.linear(x, wu_d), wd_d)
    assert torch.allclose(y_blob, y_ref, atol=1e-5)


def test_strk_pack_and_three_tier_ram_disk_spilling(tmp_path: Path):
    layout = ExpertBlobLayout.create(hidden_dim=64, inter_dim=64, group_size=32)
    n_layers, n_experts = 2, 4
    torch.manual_seed(2)
    experts = {}
    for l in range(n_layers):
        for e in range(n_experts):
            experts[(l, e)] = pack_expert_blob(
                torch.randn(64, 64) * 0.1,
                torch.randn(64, 64) * 0.1,
                torch.randn(64, 64) * 0.1,
                layout,
            )

    pack_file = write_expert_pack(tmp_path / "test.strk", n_layers, n_experts, layout, experts)
    assert pack_file.exists()

    # Mode A: Full RAM complement (like Qwen3.8 on 64 GB DDR5)
    with ExpertStore.from_pack(pack_file, ram_capacity=None, pin_memory=False) as store_full:
        assert store_full.ram_resident_count == n_layers * n_experts
        reads_after_load = store_full.stats.disk_reads
        assert reads_after_load == n_layers * n_experts
        b = store_full.get_blob(1, 3)
        assert torch.equal(b, experts[(1, 3)])
        assert store_full.stats.disk_reads == reads_after_load  # Zero runtime disk spills
        assert store_full.stats.ram_hits == 1

    # Mode B: Partial Tier 1 RAM LRU backed by Tier 2 Disk STRK pack
    with ExpertStore.from_pack(pack_file, ram_capacity=2, pin_memory=False) as store_lru:
        assert store_lru.ram_resident_count == 0
        b0 = store_lru.get_blob(0, 0)
        b1 = store_lru.get_blob(0, 1)
        assert store_lru.stats.disk_reads == 2
        assert store_lru.is_in_ram(0, 0) and store_lru.is_in_ram(0, 1)

        # Touch (0, 0) -> RAM hit; now (0, 1) is LRU
        _ = store_lru.get_blob(0, 0)
        assert store_lru.stats.ram_hits == 1

        # Loading (1, 2) evicts (0, 1) from Tier 1 RAM
        b2 = store_lru.get_blob(1, 2)
        assert torch.equal(b0, experts[(0, 0)])
        assert torch.equal(b1, experts[(0, 1)])
        assert torch.equal(b2, experts[(1, 2)])
        assert not store_lru.is_in_ram(0, 1)
        assert store_lru.is_in_ram(0, 0) and store_lru.is_in_ram(1, 2)
        assert store_lru.stats.disk_reads == 3

"""Native GGUF regression tests. Set STRATA_TEST_GGUF to enable real-weight parity."""
import os
import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from strata_edu.kernels.ops import is_triton_usable
from strata_edu.loaders.gguf_io import GGUFTensorInfo, ShardedGGUFReader, strata_quant_tables
from strata_edu.loaders.qwen38_gguf import parse_qwen38_gguf_config
from strata_edu.storage.native_experts import NativeExpertStore, NativeLayout


def test_native_storage_without_conversion(monkeypatch):
    import strata_edu.storage.native_experts as module

    cfg = SimpleNamespace(hidden_dim=256, moe_inter_dim=64, n_layers=2, n_experts=2)
    owners = {}
    for layer, kind in enumerate(("IQ2_S", "IQ1_M")):
        for part, role in enumerate(("gate", "up", "down")):
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            shape = [64, 256, 2] if part == 2 else [256, 64, 2]
            info = GGUFTensorInfo(name, shape, 0, "Q2_0" if part == 2 else kind, 2)
            raw = b"abc" + b"".join(bytes([part + 3 * i]) * (info.nbytes // 2) for i in range(2))
            owners[name] = SimpleNamespace(tensors={name: info}, data_start=1, _mm=raw)
    reader = SimpleNamespace(_tensor_owner=owners, tensor_info=lambda n: owners[n].tensors[n],
                             close=lambda: None)
    monkeypatch.setattr(module, "ShardedGGUFReader", lambda path: reader)
    layout = NativeLayout.inspect(reader, cfg)
    with NativeExpertStore(None, cfg, layout, 1, False) as store:
        blob = store.get_blob(1, 1)
        offset = layout.layers[1].down_offset
        assert blob.numel() == layout.layers[1].nbytes < layout.slot_stride
        assert blob[[0, offset // 2, offset]].tolist() == [3, 4, 5]
        assert store.get_blob(1, 1) is blob
        store.get_blob(0, 0)
        assert store.ram_resident_count == 1
        assert store.stats.ram_hits == 1 and store.stats.disk_reads == 2
        with pytest.raises(IndexError):
            store.get_blob(0, 2)
    with NativeExpertStore(None, cfg, layout, 1, False, layout.slot_stride) as store:
        original = store.get_blob(1, 0)
        store.get_blob(0, 1)
        assert store.is_in_ram(1, 0)
        assert store.reserve_used == original.numel()
        assert torch.equal(store.get_blob(1, 0), original)
        assert store.reserve_hits == 1 and store.stats.disk_reads == 2
        assert store.stats.disk_bytes_read == sum(fmt.nbytes for fmt in layout.layers)
        store.get_blob(1, 1)
        assert not store.is_in_ram(0, 1)
        assert store.reserve_used <= store.reserve_limit
    assert store.reserve_used == 0
    with NativeExpertStore(None, cfg, layout, 1, False, layout.slot_stride) as store:
        first = store.get_blob(0, 0)
        second = store.get_blob(0, 1)
        assert torch.equal(store.take_for_gpu(0, 0), first)
        assert not store.is_in_ram(0, 0) and store.reserve_used == 0
        assert store.take_for_gpu(0, 1) is second
        assert not store.is_in_ram(0, 1)
        assert torch.equal(store.take_for_gpu(0, 0), first)
        assert store.gpu_bypasses == 3 and store.stats.disk_reads == 3
        assert store.ram_resident_count == 0
    reader.tensor_info("blk.0.ffn_gate_exps.weight").type_name = "Q4_0"
    with pytest.raises(ValueError, match="Unsupported"):
        NativeLayout.inspect(reader, cfg)


@pytest.mark.skipif(not os.getenv("STRATA_TEST_GGUF") or not is_triton_usable("cuda"),
                    reason="Requires STRATA_TEST_GGUF, CUDA and Triton")
def test_native_real_expert_parity():
    from strata_edu.kernels.native_gguf import NativeKernels

    path = os.environ["STRATA_TEST_GGUF"]
    kernels = NativeKernels("cuda", strata_quant_tables())
    with ShardedGGUFReader(path) as reader:
        cfg = parse_qwen38_gguf_config(reader.metadata)
        layout = NativeLayout.inspect(reader, cfg)
        seen = set()
        gen = torch.Generator().manual_seed(42)
        with NativeExpertStore(path, cfg, layout, 2, True) as store:
            for layer, fmt in enumerate(layout.layers):
                if fmt.kind in seen:
                    continue
                seen.add(fmt.kind)
                for eid in (0, cfg.n_experts - 1):
                    blob = store.get_blob(layer, eid).cuda()
                    gate, up, down = [reader.read_3d_slice_f32(
                        f"blk.{layer}.ffn_{role}_exps.weight", eid).cuda()
                        for role in ("gate", "up", "down")]
                    x = torch.randn(3, cfg.hidden_dim, generator=gen).half().cuda()
                    gu = kernels.linear(x, blob[:fmt.down_offset], fmt.kind, fmt.inter * 2)
                    ref = x.float() @ torch.cat([gate, up]).T
                    torch.testing.assert_close(gu, ref, atol=1e-4, rtol=1e-4)
                    a, b = ref.chunk(2, -1)
                    expected = (F.silu(a) * b) @ down.T
                    actual = kernels.expert(x, blob, fmt)
                    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            assert seen == {"IQ1_M", "IQ2_S", "IQ2_XXS"}


def test_bounded_prefetch_and_shutdown(monkeypatch):
    import strata_edu.storage.native_experts as module

    closed = []
    monkeypatch.setattr(module, "ShardedGGUFReader",
                        lambda path: SimpleNamespace(close=lambda: closed.append(True)))
    cfg = SimpleNamespace(n_layers=1, n_experts=12)
    store = NativeExpertStore(None, cfg, SimpleNamespace(slot_stride=1), 2, False, 2)
    started, release = threading.Event(), threading.Event()
    driver = threading.get_ident()

    def load(layer, eid, *, concurrent):
        assert not closed
        if eid == 6:
            assert concurrent
            assert threading.get_ident() != driver
            started.set()
            assert release.wait(5)
        if eid == 11:
            raise EOFError("truncated")
        return torch.tensor([eid], dtype=torch.uint8)

    monkeypatch.setattr(store, "_load_mapped", load)
    with store:
        for eid in (4, 5, 7):
            store.get_blob(0, eid)
        store.prefetch(0, [0, 1, 2, 3, 4, 5, 6, 7])
        assert started.wait(5)
        try:
            assert list(store._pending) == [(0, 6)]
            store.prefetch(0, list(range(12)))
            assert len(store._pending) == 4
            assert store.get_blob(0, 5).item() == 5
        finally:
            release.set()
        assert store.take_for_gpu(0, 6).item() == 6
        assert store.get_blob(0, 8).item() == 8
        assert store.prefetched == 2 and store.stats.disk_reads == 5
        store.prefetch(0, [0, 1, 11])
        with pytest.raises(EOFError, match="truncated"):
            store.get_blob(0, 11)
    assert closed == [True] and not store._pending and store._pool is None


@pytest.mark.skipif(not os.getenv("STRATA_TEST_GGUF") or not is_triton_usable("cuda"),
                    reason="Requires STRATA_TEST_GGUF, CUDA and Triton")
@pytest.mark.parametrize("stable", [False, True])
def test_grouped_native_mixed_routes(monkeypatch, stable):
    """Exercise multi-row routing, shared experts, cache hits and staging reuse."""
    from strata_edu.cache.expert_cache import ExpertCache
    from strata_edu.runtime.moe_drive import MoEDrive

    path = os.environ["STRATA_TEST_GGUF"]
    with ShardedGGUFReader(path) as reader:
        cfg = parse_qwen38_gguf_config(reader.metadata)
        layout = NativeLayout.inspect(reader, cfg)
    gen = torch.Generator().manual_seed(77)
    x = torch.randn(3, cfg.hidden_dim, generator=gen).half().cuda()
    ids = torch.stack([torch.arange(10), torch.arange(12, 2, -1), torch.arange(5, 15)]).cuda()
    scores = torch.randn(ids.shape, generator=gen).softmax(-1).cuda()
    seen = set()
    with NativeExpertStore(path, cfg, layout, 32, True) as store:
        for layer, fmt in enumerate(layout.layers):
            if fmt.kind in seen:
                continue
            seen.add(fmt.kind)
            cache = ExpertCache(4, cfg.n_layers, cfg.n_experts, layout, device="cuda")
            cache.warmup_from_profile([(layer, 2), (layer, 6)], store)
            drive = MoEDrive(cache, store, layout, device="cuda", backend="triton",
                             staging_cap=3, deterministic=stable)
            try:
                drive.grouped_native = False
                expected = drive.forward_layer(layer, x, ids, scores)
                drive.grouped_native = True
                uploads = []
                stage_blob = drive._stage_blob

                def checked_copy(dst, src):
                    assert torch.cuda.current_stream() == drive._dma_stream
                    uploads.append(dst.untyped_storage().data_ptr())
                    stage_blob(dst, src)

                with monkeypatch.context() as guard:
                    guard.setattr(drive, "_stage_blob", checked_copy)
                    def forbidden(*args, **kwargs):
                        raise AssertionError("per-expert synchronization or scalar fallback")
                    guard.setattr(torch.Tensor, "item", forbidden)
                    guard.setattr(drive, "_run_expert", forbidden)
                    actual = drive.forward_layer(layer, x, ids, scores)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                assert drive.stats.grouped_batches == 6  # hits + five DMA chunks
                assert drive.stats.dma_batches == 5 and drive.stats.dma_reuses == 3
                assert drive._banks[0][0].data_ptr() != drive._banks[1][0].data_ptr()
                assert uploads == [drive._banks[(i // 3) % 2][0].data_ptr() for i in range(13)]
                drive.async_dma = False
                sync = drive.forward_layer(layer, x, ids, scores)
                torch.testing.assert_close(sync, actual, rtol=0, atol=0)
                drive.async_dma = True
                cache.fill_on_miss = True
                single = drive.forward_layer(layer, x[:1], ids[:1], scores[:1])
                assert cache.admissions == 2
                torch.testing.assert_close(single, expected[:1], rtol=0, atol=0)
                if stable:
                    # Same router ranks, different partition between hits and misses.
                    rerouted = drive.forward_layer(layer, x, ids, scores)
                    torch.testing.assert_close(rerouted, expected, rtol=0, atol=0)
                if stable:
                    # One bank fits two hits and a miss. Compare with split DMA.
                    small = torch.tensor([[2, 6, 7]], device="cuda")
                    drive.adaptive_grouping = False
                    split = drive.forward_layer(layer, x[:1], small, scores[:1, :3])
                    drive.adaptive_grouping = True
                    groups = drive.stats.grouped_batches
                    merged = drive.forward_layer(layer, x[:1], small, scores[:1, :3])
                    assert drive.stats.grouped_batches == groups + 1
                    assert drive.stats.single_groups == 1
                    torch.testing.assert_close(merged, split, atol=0, rtol=0)
                    repeated = torch.tensor([[2, 2, 7]], device="cuda")
                    drive.forward_layer(layer, x[:1], repeated, scores[:1, :3])
                    assert drive.stats.single_groups == 1
                # The two new admissions are now hits; this route requires no staging.
                hids = torch.tensor([[2, 6, 0, 1]], device="cuda")
                weights = scores[:1, :4]
                batches = drive.stats.dma_batches
                before = drive.stats.pcie_bytes_total
                hit = drive.forward_layer(layer, x[:1], hids, weights)
                drive.grouped_native = False
                oracle = drive.forward_layer(layer, x[:1], hids, weights)
                assert drive.stats.pcie_bytes_total == before
                assert drive.stats.dma_batches == batches
                torch.testing.assert_close(hit, oracle, rtol=0, atol=0)
            finally:
                drive.close()

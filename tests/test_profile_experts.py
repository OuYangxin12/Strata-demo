import json
import sys
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from examples.profile_experts import Trace, main, overlap_ms
from examples.bench_continuous import compare
from strata_edu.kernels.ops import is_triton_usable
from strata_edu.loaders.qwen38_gguf import write_synthetic_qwen38_gguf


def test_copy_compute_overlap():
    assert overlap_ms([(1, 4), (6, 7)], [(0, 2), (3, 6.5)]) == 2.5
    assert overlap_ms([(1, 2)], [(2, 4)]) == 0


def test_continuous_report_rejects_unmatched_work():
    run = dict(tokens=[1, 2], finish="length", tps=2, prefill_ms=10, wall_s=1.01,
               total_expert_calls=10, disk_reads=3, pcie_bytes_total=1024)
    old = dict(model="test", gpu="gpu", torch="test", threads=1, prompt_ids=[3],
               max_new=2, slots=1, grouped=False, stable_order=True, runs=[run])
    new = dict(old, grouped=True, runs=[dict(run, tps=4)])
    assert compare(old, new)[0]["decode_speedup"] == 2
    assert compare(dict(old, grouped=True), dict(new, async_dma=True))[0]["decode_speedup"] == 2
    with pytest.raises(ValueError, match="token IDs"):
        compare(old, dict(new, runs=[dict(run, tokens=[1, 3])]))
    with pytest.raises(ValueError, match="pcie_bytes_total"):
        compare(old, dict(new, runs=[dict(run, pcie_bytes_total=0)]))
    adaptive = dict(new, adaptive_cache=True, runs=[dict(run, disk_reads=5, pcie_bytes_total=512)])
    assert compare(dict(old, grouped=True), adaptive)[0]["matched_tokens"] == 2
    with pytest.raises(ValueError, match="total_expert_calls"):
        compare(old, dict(adaptive, runs=[dict(run, total_expert_calls=1)]))
    coordinated = dict(new, coordinate_cache=True, runs=[dict(run, disk_reads=5)])
    assert compare(new, coordinated)[0]["matched_tokens"] == 2
    with pytest.raises(ValueError, match="disk_reads"):
        compare(coordinated, dict(coordinated, prefetch_experts=True, runs=[run]))
    with pytest.raises(ValueError, match="pcie_bytes_total"):
        compare(new, dict(coordinated, runs=[dict(run, pcie_bytes_total=0)]))
    changed = dict(run, tokens=[7, 8])
    with pytest.raises(ValueError, match="warming"):
        compare(dict(old, runs=[run, changed]), dict(new, runs=[run, changed]))


def test_nested_host_timers_are_exclusive_and_restore(monkeypatch):
    ticks = iter([0., .001, .004, .005])
    monkeypatch.setattr("examples.profile_experts.perf_counter", lambda: next(ticks))
    obj = SimpleNamespace(inner=lambda: 42)
    obj.outer = lambda: obj.inner()
    original = obj.inner
    trace = Trace()
    with ExitStack() as stack:
        for name in ("outer", "inner"):
            trace.watch(stack, obj, name, name)
        assert obj.outer() == 42
    assert obj.inner is original
    assert trace.host == pytest.approx({"inner": 3., "outer": 2.})


@pytest.mark.skipif(not is_triton_usable("cuda"), reason="Requires CUDA and Triton")
def test_profile_policies_on_tiny_gguf(tmp_path, monkeypatch):
    model = write_synthetic_qwen38_gguf(tmp_path / "tiny.gguf")
    output = tmp_path / "trace.json"
    monkeypatch.setattr(sys, "argv", ["profile", str(model), "--tokens", "1",
                                     "--output", str(output)])
    main()
    runs = json.loads(output.read_text(encoding="utf8"))["runs"]
    first, repeat, gpu, cpu, *controls = runs
    assert first["calls"]["pack_q4"] == first["counters"]["disk_reads"] > 0
    assert repeat["counters"]["disk_reads"] == 0
    assert gpu["counters"]["cpu_miss_calls"] == 0
    assert gpu["cuda_ms"]["h2d"] > 0
    assert cpu["counters"]["pcie_bytes_total"] == 0
    assert cpu["counters"]["cpu_miss_calls"] > 0
    assert len(controls) == 3
    assert all(not r["calls"] and not r["cuda_ms"] for r in controls)

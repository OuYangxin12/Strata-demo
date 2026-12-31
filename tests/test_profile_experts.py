import json
import sys
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from examples.profile_experts import Trace, main
from strata_edu.kernels.ops import is_triton_usable
from strata_edu.loaders.qwen38_gguf import write_synthetic_qwen38_gguf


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

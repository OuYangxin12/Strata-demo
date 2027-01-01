"""Single-process CUDA profiling for the Qwen GGUF lazy expert path."""
import argparse
from collections import Counter
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from strata_edu.loaders import gguf_io, qwen38_gguf
from strata_edu.runtime.engine import StrataEngine


def overlap_ms(transfers, groups):
    """Intersect two sorted lists of non-overlapping CUDA event intervals."""
    i = j = 0
    total = 0.
    while i < len(transfers) and j < len(groups):
        a, b = transfers[i]
        c, d = groups[j]
        total += max(0., min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


class Trace:
    """Exclusive host time on the driver thread; device intervals are separate."""

    def __init__(self):
        self.host = Counter()
        self.calls = Counter()
        self.events = []
        self.frames = []

    def watch(self, stack, obj, method, label, cuda=False):
        original = getattr(obj, method)

        def measured(*args, **kwargs):
            name = label(*args, **kwargs) if callable(label) else label
            self.calls[name] += 1
            start = perf_counter()
            self.frames.append(0.)
            if cuda:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
            try:
                return original(*args, **kwargs)
            finally:
                if cuda:
                    b.record()
                    self.events.append((name, a, b))
                elapsed = (perf_counter() - start) * 1000
                self.host[name] += elapsed - self.frames.pop()
                if self.frames:
                    self.frames[-1] += elapsed

        stack.enter_context(patch.object(obj, method, measured))

    def install(self, stack, e):
        watch = self.watch
        watch(stack, e.drive, "forward_layer", "dispatch_merge")
        watch(stack, e.store, "get_blob", "store")
        if e.drive.native is not None:
            watch(stack, e.store, "take_for_gpu", "store")
            watch(stack, e.store, "prefetch", "prefetch_submit")
        watch(stack, e.store, "_put_ram", "ram_insert")
        watch(stack, gguf_io.GGUFReader, "read_3d_slice_f32", "mapped_slice")
        watch(stack, gguf_io, "dequantize_ggml",
              lambda raw_bytes, type_name, shape: "dequant_" + type_name)
        watch(stack, qwen38_gguf, "pack_expert_blob", "pack_q4")
        watch(stack, e.drive.cpu_pool, "submit_batch", "cpu_submit")
        watch(stack, Future, "result", "cpu_join")
        watch(stack, e.drive, "_stage_blob", "h2d", True)
        watch(stack, e.drive, "_run_expert",
              lambda x, arena, *args, **kw: "gpu_resident" if arena is e.cache.arena else "gpu_miss", True)
        if e.drive.native is not None:
            watch(stack, e.drive.native, "grouped", "grouped_experts", True)
            watch(stack, e.drive.native, "combine", "gpu_combine", True)
        if hasattr(e.model, "qwen_ple"):
            watch(stack, e.model.qwen_ple, "forward", "ple")
        for block in e.model.layers:
            watch(stack, block.mixer, "forward_window", "qsa" if block.is_qsa else "gdn", True)
            watch(stack, block, "route", "router", True)
            if block.shared_expert is not None:
                watch(stack, block.shared_expert, "forward", "shared", True)

    def device_times(self):
        times = Counter()
        for name, a, b in self.events:
            times[name] += a.elapsed_time(b)
        if times["h2d"] and times["grouped_experts"]:
            origin = self.events[0][1]
            def intervals(label):
                return [(origin.elapsed_time(a), origin.elapsed_time(b))
                        for name, a, b in self.events if name == label]
            times["h2d_group_overlap"] = overlap_ms(intervals("h2d"), intervals("grouped_experts"))
        return dict(times)


def counters(engine):
    return {**asdict(engine.store.stats), **asdict(engine.drive.stats)}


def summarize(row):
    c = row["counters"]
    host = row["host_ms"]
    hits = c["ram_hits"]
    reads = c["disk_reads"]
    dequant = sum(v for k, v in host.items() if k.startswith("dequant_"))
    return dict(ram_hit_pct=100 * hits / max(1, reads + hits),
                vram_hit_pct=100 * c["vram_hit_calls"] / max(1, c["total_expert_calls"]),
                staging_mib=c["pcie_bytes_total"] / 2**20,
                dequant_ms=dequant if row["traced"] else None,
                conversion_pct=100 * (dequant + host.get("pack_q4", 0)) / row["wall_ms"]
                if row["traced"] else None)


def run(e, ids, length, name, fraction, trace_enabled=True):
    e.session.reset()
    e.drive.miss_pool.cur_pcie_frac = fraction
    trace = Trace()
    before = counters(e)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        if trace_enabled:
            trace.install(stack, e)
        start = perf_counter()
        result = e.generate(ids, max_new_tokens=length, use_spec=False, temperature=0.,
                            reuse_prefix=False, save_turn_checkpoint=False, adapt_every=0)
        torch.cuda.synchronize()
        wall = (perf_counter() - start) * 1000
    delta = {k: v - before[k] for k, v in counters(e).items() if k != "cpu_ms_total"}
    tokens = result.output_tokens
    host = dict(trace.host)
    if trace_enabled:
        host["other"] = wall - sum(host.values())
    return dict(name=name, traced=trace_enabled, pcie_fraction=fraction, wall_ms=wall,
                prefill_ms=result.prefill_ms, decode_ms=result.decode_ms,
                tokens=tokens, text=e.tokenizer.decode(tokens, skip_special=True),
                decode_tps=result.decode_tps, peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
                counters=delta, host_ms=host, calls=dict(trace.calls), cuda_ms=trace.device_times())


def print_summary(report):
    first = report["runs"][0]
    print(f'First request: GGUF decode + Q4 packing {first["summary"]["conversion_pct"]:.1f}%')
    print("Largest exclusive driver-thread intervals (ms):")
    for key, value in sorted(first["host_ms"].items(), key=lambda item: -item[1])[:6]:
        print(f"  {key:<22} {value:9.1f}")
    print("Uninstrumented medians (including any remaining RAM misses):")
    for policy in ("control", "gpu_control", "cpu_control"):
        rows = [r for r in report["runs"] if r["name"] == policy]
        if rows:
            ms = median(r["wall_ms"] for r in rows)
            speed = median(r["decode_tps"] for r in rows)
            reads = sum(r["counters"]["disk_reads"] for r in rows)
            print(f"  {policy:<14} {ms:9.1f} ms  {speed:6.2f} tok/s  misses={reads}")
    if any(not r["same_tokens"] for r in report["runs"]):
        print("WARNING: output tokens differ. Policies may have routed different workloads.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--native-experts", action="store_true", help="Profile compressed GPU experts only")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--ram-reserve-mib", type=int, default=0, help="Extra pageable native expert cache in MiB")
    parser.add_argument("--no-prefetch", action="store_true", help="Read experts on the driver thread")
    parser.add_argument("--independent-cache", action="store_true", help="Retain host copies of GPU admissions")
    parser.add_argument("--static-cache", action="store_true", help="Disable native per-layer admission")
    parser.add_argument("--split-decode", action="store_true", help="Disable single-token group merging")
    parser.add_argument("--sync-dma", action="store_true", help="Use one staging buffer on the compute stream")
    parser.add_argument("--ram-capacity", type=int, default=2048)
    vram = parser.add_mutually_exclusive_group()
    vram.add_argument("--vram-slots", type=int)
    vram.add_argument("--vram-cache-mib", type=int, help="Fill native GPU slots on demand within this MiB budget")
    parser.add_argument("--output", type=Path, default=Path("expert-profile.json"))
    parser.add_argument("--controls", type=int, default=1,
                        help="Uninstrumented repeats per miss policy")
    args = parser.parse_args()
    if args.vram_cache_mib is not None and (not args.native_experts or args.vram_cache_mib <= 0):
        parser.error("--vram-cache-mib requires native experts and a positive size")
    if args.ram_reserve_mib < 0 or (args.ram_reserve_mib and not args.native_experts):
        parser.error("--ram-reserve-mib requires native experts and a nonnegative size")
    if args.vram_slots is None and args.vram_cache_mib is None:
        args.vram_slots = 8
    if min(args.tokens, args.ram_capacity, args.vram_slots if args.vram_slots is not None else 1, args.controls) < 1:
        parser.error("tokens and capacities must be positive")
    if args.output.suffix.lower() != ".json":
        parser.error("--output must be a JSON file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    e = StrataEngine.from_qwen38_gguf(args.gguf, lazy_experts=not args.native_experts,
        async_dma=not args.sync_dma, adaptive_cache=not args.static_cache,
        coordinate_cache=not args.independent_cache, prefetch_experts=not args.no_prefetch,
        native_experts=args.native_experts,
        vram_cache_mib=args.vram_cache_mib, ram_reserve_mib=args.ram_reserve_mib, device="cuda",
        backend="triton", max_seq_len=128, vram_slots=args.vram_slots, ram_capacity=args.ram_capacity)
    try:
        torch.cuda.synchronize()
        ids = e.tokenizer.encode(args.prompt, add_bos=True)
        if not ids or len(ids) + args.tokens > 128:
            parser.error("use a nonempty prompt and at most 128 tokens total")
        e.drive.adaptive_grouping = not args.split_decode
        frac = e.drive.miss_pool.cur_pcie_frac
        report = dict(model=args.gguf.name, async_dma=e.drive.async_dma,
                      coordinate_cache=e.drive.coordinate_cache and e.cache.layer_admission,
                      prefetch_experts=e.drive.prefetch_experts,
                      adaptive_cache=e.cache.layer_admission, adaptive_grouping=e.drive.adaptive_grouping,
                      vram_cache_mib=args.vram_cache_mib, native_experts=args.native_experts, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      prompt=args.prompt, prompt_ids=ids, tokens=args.tokens, slots=e.cache.slots,
                      ram_capacity=e.store.ram_capacity, threads=torch.get_num_threads(),
                      workers=e.drive.cpu_pool.n_workers, load_s=perf_counter()-start, runs=[])
        print(report)
        cases = [("first", frac, True), ("repeat", frac, True),
                 ("gpu_misses", 1., True), ("cpu_misses", 0., True)]
        controls = [("control", frac, False), ("gpu_control", 1., False),
                    ("cpu_control", 0., False)]
        if args.native_experts:
            cases = cases[:2]
            controls = [("gpu_control", 1., False)]
        for i in range(args.controls):
            cases.extend(controls[i % 3:] + controls[:i % 3])
        for name, share, traced in cases:
            row = run(e, ids, args.tokens, name, share, traced)
            if args.native_experts:
                row["reserve"] = e.store.reserve_stats()
            row["gpu_cache"] = e.telemetry()["tier0_vram_cache"]
            row["summary"] = summarize(row)
            row["same_tokens"] = not report["runs"] or row["tokens"] == report["runs"][0]["tokens"]
            report["runs"].append(row)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
            print(f'{name:14} {row["wall_ms"]:9.1f} ms  {row["decode_tps"]:6.2f} tok/s  '
                  f'RAM hits {row["summary"]["ram_hit_pct"]:5.1f}%  '
                  f'GGUF misses {row["counters"]["disk_reads"]}  '
                  f'same tokens {row["same_tokens"]}', flush=True)
        print_summary(report)
    finally:
        e.close()


if __name__ == "__main__":
    main()

"""Fixed greedy continuous-generation workload for native GGUF experts."""
import argparse
import json
import time
from pathlib import Path

import torch

from strata_edu.runtime.engine import StrataEngine


PROMPT = """Write a detailed guide for students learning about the night sky. Explain how to find
the North Star, why the stars appear to move through the night, how to identify the phases of
the Moon, and how to tell planets apart from stars. Include practical observations that a beginner
can make from a city without a telescope. Give several examples for each topic, explain the science
behind each observation, and end with a week-long observing plan.

A beginner's guide to the night sky

1. Finding the North Star

The North Star, also known as Polaris, is"""


def compare(reference, candidate):
    """Reject mismatched workloads or outputs before reporting any speedups."""
    dma_comparison = (reference["grouped"] and not reference.get("async_dma", False)
                      and candidate.get("async_dma", False))
    policy_change = any(reference.get(k, False) != candidate.get(k, False)
                        for k in ("adaptive_cache", "adaptive_grouping", "coordinate_cache", "prefetch_experts"))
    if not candidate["grouped"] or (reference["grouped"] and not (dma_comparison or policy_change)):
        raise ValueError("Expected a grouped candidate and different execution policies")
    for field in ("model", "gpu", "torch", "threads", "prompt_ids", "max_new", "slots"):
        if reference[field] != candidate[field]:
            raise ValueError(f"Different {field}")
    if reference.get("stable_order", False) != candidate.get("stable_order", False):
        raise ValueError("Different accumulation orders")
    comparisons = []
    for i, (old, new) in enumerate(zip(reference["runs"], candidate["runs"], strict=True)):
        if len(old["tokens"]) != reference["max_new"] or old["finish"] != new["finish"]:
            raise ValueError(f"Run {i}: generation ended early or finish reasons differ")
        if old["tokens"] != new["tokens"]:
            raise ValueError(f"Run {i}: token IDs differ")
        if reference.get("stable_order") and old["tokens"] != reference["runs"][0]["tokens"]:
            raise ValueError(f"Run {i}: output changed after warming the cache")
        counters = ["total_expert_calls"]
        if reference.get("adaptive_cache", False) == candidate.get("adaptive_cache", False):
            counters.append("pcie_bytes_total")
            if reference.get("coordinate_cache", False) == candidate.get("coordinate_cache", False):
                counters.append("disk_reads")
        for key in counters:
            if old[key] != new[key]:
                raise ValueError(f"Run {i}: different {key}")
        comparisons.append(dict(run=i, matched_tokens=len(old["tokens"]),
                                decode_speedup=new["tps"] / old["tps"],
                                prefill_speedup=old["prefill_ms"] / new["prefill_ms"],
                                request_speedup=old["wall_s"] / new["wall_s"]))
    if not comparisons:
        raise ValueError("Empty benchmark")
    return comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-prefetch", action="store_true", help="Read all experts on the driver thread")
    p.add_argument("--independent-cache", action="store_true", help="Retain host copies of GPU admissions")
    p.add_argument("--static-cache", action="store_true", help="Keep the initial fill-on-miss slots")
    p.add_argument("--split-decode", action="store_true", help="Disable the single-token fast path")
    p.add_argument("--paired-dma", action="store_true",
                   help="Time async/sync/sync/async with static slots and split decode after warmup")
    p.add_argument("--sync-dma", action="store_true", help="Use one staging buffer on the compute stream")
    p.add_argument("--scalar", action="store_true", help="Use the original per-expert reference path")
    p.add_argument("--legacy-order", action="store_true", help="Accumulate hits before misses for historical comparisons")
    p.add_argument("--reference", type=Path, help="Compare with a scalar or synchronous grouped JSON report")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if args.output.suffix.lower() != ".json" or min(args.tokens, args.repeats) < 1:
        p.error("Expected JSON output and positive counts")
    if args.reference and (args.scalar or args.reference.resolve() == args.output.resolve()):
        p.error("Provide a separate reference file for a grouped run")
    if args.paired_dma and (args.sync_dma or args.scalar or args.repeats != 2 or args.legacy_order):
        p.error("--paired-dma needs default grouped, stable order and --repeats 2")
    if args.paired_dma:
        # Keep the work identical across repeated requests and exercise both streams.
        args.static_cache = args.split_decode = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    e = StrataEngine.from_qwen38_gguf(args.gguf, native_experts=True, device="cuda",
        backend="triton", async_dma=not (args.sync_dma or args.scalar), max_seq_len=1024, vram_cache_mib=4608,
        adaptive_cache=not (args.static_cache or args.scalar or args.legacy_order),
        ram_capacity=2048, ram_reserve_mib=4096)
    try:
        e.drive.prefetch_experts = not (args.no_prefetch or args.scalar)
        e.drive.coordinate_cache = e.cache.layer_admission and not args.independent_cache
        e.drive.grouped_native = not args.scalar
        e.drive.adaptive_grouping = not (args.split_decode or args.scalar or args.legacy_order)
        e.drive.stable_native_order = not args.legacy_order
        ids = e.tokenizer.encode(PROMPT, add_bos=True)
        torch.cuda.synchronize()
        data = dict(prefetch_experts=e.drive.prefetch_experts, coordinate_cache=e.drive.coordinate_cache,
                    adaptive_cache=e.cache.layer_admission, adaptive_grouping=e.drive.adaptive_grouping,
                    async_dma=e.drive.async_dma, grouped=not args.scalar, stable_order=not args.legacy_order, model=args.gguf.name, gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), threads=torch.get_num_threads(),
                    prompt=PROMPT, prompt_ids=ids, max_new=args.tokens, slots=e.cache.slots,
                    load_s=time.perf_counter()-start, runs=[])
        print("Loaded", data["load_s"], "slots", e.cache.slots, "prompt", len(ids))
        if len(ids) + args.tokens > 1024:
            p.error("Prompt and output exceed the context")
        modes = [e.drive.async_dma] * args.repeats
        if args.paired_dma:
            modes.extend([False, False, True])
            data["paired_controls"] = []
        for i, async_dma in enumerate(modes):
            e.drive.async_dma = async_dma
            e.session.reset()
            before = e.telemetry()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            r = e.generate(ids, max_new_tokens=args.tokens, temperature=0., use_spec=False,
                           reuse_prefix=False, save_turn_checkpoint=False, adapt_every=0)
            torch.cuda.synchronize()
            wall = time.perf_counter()-start
            after = e.telemetry()
            row = dict(async_dma=async_dma, wall_s=wall, prefill_ms=r.prefill_ms, decode_ms=r.decode_ms,
                       tps=r.decode_tps, tokens=r.output_tokens, finish=r.finish_reason,
                       text=e.tokenizer.decode(r.output_tokens, skip_special=True),
                       hit_rate=r.vram_hit_rate, peak_mib=torch.cuda.max_memory_allocated()/2**20)
            for group, key in [("drive", "pcie_bytes_total"), ("tier1_2_store", "disk_reads"),
                               ("tier1_2_store", "prefetched"), ("tier1_2_store", "prefetch_ready"),
                               ("tier1_2_store", "gpu_bypasses"), ("tier1_2_store", "ram_hits"),
                               ("tier0_vram_cache", "replacements"), ("drive", "single_groups"),
                               ("drive", "dma_batches"), ("drive", "dma_reuses"),
                               ("drive", "grouped_batches"), ("drive", "total_expert_calls")]:
                row[key] = after[group][key] - before[group][key]
            if i < args.repeats:
                data["runs"].append(row)
            else:
                data["paired_controls"].append(row)
            args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
            print(i, len(r.output_tokens), row["tps"], row["wall_s"], row["text"][:90])
    finally:
        e.close()
    if args.paired_dma:
        warm = [data["runs"][1]] + data["paired_controls"]
        for row in warm:
            for key in ("tokens", "pcie_bytes_total", "disk_reads", "total_expert_calls"):
                if row[key] != warm[0][key]:
                    raise ValueError(f"Different {key} in paired DMA runs")
        for mode in (False, True):
            rows = [r for r in warm if r["async_dma"] == mode]
            tps = sum(len(r["tokens"]) for r in rows) * 1000 / sum(r["decode_ms"] for r in rows)
            print(f"async_dma={mode} aggregate {tps:.3f} tok/s")
    if args.reference:
        for comparison in compare(json.loads(args.reference.read_text(encoding="utf8")), data):
            print(comparison)


if __name__ == "__main__":
    main()

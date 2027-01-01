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
    if reference["grouped"] or not candidate["grouped"]:
        raise ValueError("Expected scalar then grouped reports")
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
        for key in ("total_expert_calls", "disk_reads", "pcie_bytes_total"):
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
    p.add_argument("--scalar", action="store_true", help="Use the original per-expert reference path")
    p.add_argument("--legacy-order", action="store_true", help="Accumulate hits before misses for historical comparisons")
    p.add_argument("--reference", type=Path, help="Compare tokens and speed with a scalar JSON report")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if args.output.suffix.lower() != ".json" or min(args.tokens, args.repeats) < 1:
        p.error("Expected JSON output and positive counts")
    if args.reference and (args.scalar or args.reference.resolve() == args.output.resolve()):
        p.error("Provide a separate reference file for a grouped run")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    e = StrataEngine.from_qwen38_gguf(args.gguf, native_experts=True, device="cuda",
        backend="triton", max_seq_len=1024, vram_cache_mib=4608,
        ram_capacity=2048, ram_reserve_mib=4096)
    try:
        e.drive.grouped_native = not args.scalar
        e.drive.stable_native_order = not args.legacy_order
        ids = e.tokenizer.encode(PROMPT, add_bos=True)
        torch.cuda.synchronize()
        data = dict(grouped=not args.scalar, stable_order=not args.legacy_order, model=args.gguf.name, gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), threads=torch.get_num_threads(),
                    prompt=PROMPT, prompt_ids=ids, max_new=args.tokens, slots=e.cache.slots,
                    load_s=time.perf_counter()-start, runs=[])
        print("Loaded", data["load_s"], "slots", e.cache.slots, "prompt", len(ids))
        if len(ids) + args.tokens > 1024:
            p.error("Prompt and output exceed the context")
        for i in range(args.repeats):
            e.session.reset()
            before = e.telemetry()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            r = e.generate(ids, max_new_tokens=args.tokens, temperature=0., use_spec=False,
                           reuse_prefix=False, save_turn_checkpoint=False, adapt_every=0)
            torch.cuda.synchronize()
            wall = time.perf_counter()-start
            after = e.telemetry()
            row = dict(wall_s=wall, prefill_ms=r.prefill_ms, decode_ms=r.decode_ms,
                       tps=r.decode_tps, tokens=r.output_tokens, finish=r.finish_reason,
                       text=e.tokenizer.decode(r.output_tokens, skip_special=True),
                       hit_rate=r.vram_hit_rate, peak_mib=torch.cuda.max_memory_allocated()/2**20)
            for group, key in [("drive", "pcie_bytes_total"), ("tier1_2_store", "disk_reads"),
                               ("drive", "grouped_batches"), ("drive", "total_expert_calls")]:
                row[key] = after[group][key] - before[group][key]
            data["runs"].append(row)
            args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
            print(i, len(r.output_tokens), row["tps"], row["wall_s"], row["text"][:90])
    finally:
        e.close()
    if args.reference:
        for comparison in compare(json.loads(args.reference.read_text(encoding="utf8")), data):
            print(comparison)


if __name__ == "__main__":
    main()

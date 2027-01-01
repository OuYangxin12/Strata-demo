"""Unified CLI runner for both real model loaders:
  1. HuggingFace Small-MoE (`--hf-moe <dir>`): Qwen3-MoE / Qwen2-MoE / OLMoE `.safetensors`
  2. Qwen3.8-Flash-Next GGUF (`--qwen38-gguf <file.gguf>`): single or multi-shard GGUF v3

Examples:
  # Run a real HuggingFace Small-MoE (e.g. OLMoE-1B-7B, Qwen1.5-MoE-A2.7B, Qwen3-30B-A3B):
  python examples/run_model.py --hf-moe D:\\models\\OLMoE-1B-7B --prompt "Explain MoE caching:" --max-new 64

  # Run a real Qwen3.8-Flash-Next GGUF (single or shard-1):
  python examples/run_model.py --qwen38-gguf D:\\models\\Qwen3.8-Flash-Next-IQ2_XS-00001-of-00002.gguf --prompt "Hello!" --max-new 64

  # Offline self-check (generates tiny genuine HF safetensors + Qwen3.8 GGUF and runs both):
  python examples/run_model.py --self-demo
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from strata_edu.loaders.hf_moe import write_synthetic_hf_moe_checkpoint
from strata_edu.loaders.qwen38_gguf import write_synthetic_qwen38_gguf
from strata_edu.runtime.engine import StrataEngine


def _run_prompt(engine: StrataEngine, prompt: str, max_new: int, temperature: float, use_spec: bool) -> None:
    tok = engine.tokenizer
    prompt_ids = tok.encode(prompt, add_bos=True)
    print(
        f"[Model] arch={engine.cfg.arch_family}, layers={engine.cfg.n_layers} "
        f"(GDN={engine.cfg.n_gdn_layers}, QSA={engine.cfg.n_qsa_layers}, HC={engine.cfg.hc_count}), "
        f"experts={engine.cfg.n_experts} Top-{engine.cfg.top_k}, "
        f"vram_slots={engine.cache.slots}/{engine.cfg.total_expert_pairs}, device={engine.device}"
    )
    res = engine.generate(
        prompt_ids,
        max_new_tokens=max_new,
        temperature=temperature,
        use_spec=use_spec,
        prefill_lend_slots=max(0, min(2, engine.cache.slots // 4)),
    )
    text = tok.decode(res.output_tokens, skip_special=True)
    print(f"[Prompt ({len(prompt_ids)} tok)] {prompt}")
    print(f"[Output ({len(res.output_tokens)} tok, {res.finish_reason})] {text!r}")
    print(
        f"[Metrics] prefill={res.prefill_ms:.1f}ms, decode={res.decode_ms:.1f}ms ({res.decode_tps:.1f} tok/s), "
        f"vram_hit_rate={res.vram_hit_rate:.1%}, draft={res.draft_accepted}/{res.draft_proposed}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real HF Small-MoE or Qwen3.8-Flash-Next GGUF in Strata-Edu")
    parser.add_argument("--hf-moe", default=None, help="Path to HuggingFace Small-MoE directory")
    parser.add_argument("--qwen38-gguf", default=None, help="Path to Qwen3.8-Flash-Next GGUF file")
    parser.add_argument("--self-demo", action="store_true", help="Offline demo of both loaders using tiny real files")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--native-experts", action="store_true", help="Keep GGUF expert bytes intact and execute on CUDA/Triton")
    formats.add_argument("--lazy-experts", action="store_true", help="Convert Qwen GGUF experts on demand without building STRK")
    parser.add_argument("--pack-cache", default=None)
    parser.add_argument("--profile", default=None)
    vram = parser.add_mutually_exclusive_group()
    vram.add_argument("--vram-slots", type=int)
    vram.add_argument("--vram-cache-mib", type=int, help="Fill native GPU slots on demand within this MiB budget")
    parser.add_argument("--ram-reserve-mib", type=int, default=0, help="Extra pageable native expert cache in MiB")
    parser.add_argument("--no-prefetch", action="store_true", help="Read experts on the driver thread")
    parser.add_argument("--independent-cache", action="store_true", help="Retain host copies of GPU admissions")
    parser.add_argument("--static-cache", action="store_true", help="Disable native per-layer admission")
    parser.add_argument("--split-decode", action="store_true", help="Disable single-token group merging")
    parser.add_argument("--sync-dma", action="store_true", help="Use one staging buffer on the compute stream")
    parser.add_argument("--ram-capacity", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=["auto", "triton", "torch"], default="auto")
    parser.add_argument("--prompt", default="Strata hierarchical MoE inference:")
    parser.add_argument("--max-new", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-spec", action="store_true")
    parser.add_argument("--print-telemetry", action="store_true")
    args = parser.parse_args()
    if args.vram_cache_mib is not None and (not args.native_experts or args.vram_cache_mib <= 0):
        parser.error("--vram-cache-mib requires native experts and a positive size")
    if args.ram_reserve_mib < 0 or (args.ram_reserve_mib and not args.native_experts):
        parser.error("--ram-reserve-mib requires native experts and a nonnegative size")
    if args.native_experts and (not args.qwen38_gguf or args.self_demo or args.hf_moe or args.pack_cache):
        parser.error("--native-experts requires --qwen38-gguf without --pack-cache, --hf-moe or --self-demo")

    if args.self_demo or (not args.hf_moe and not args.qwen38_gguf):
        with tempfile.TemporaryDirectory(prefix="strata_edu_loaders_") as tmp:
            tmp_p = Path(tmp)
            print("=== [Loader 1] HuggingFace Small-MoE (Qwen3-MoE safetensors) ===")
            hf_dir = write_synthetic_hf_moe_checkpoint(tmp_p / "hf_qwen3_moe", model_type="qwen3_moe")
            e1 = StrataEngine.from_hf_moe(
                hf_dir, vram_slots=8, device=args.device, backend=args.backend, verbose=False
            )
            _run_prompt(e1, args.prompt, args.max_new, args.temperature, not args.no_spec)
            e1.close()

            print("\n=== [Loader 2] Qwen3.8-Flash-Next GGUF (HC + Exact GDN + Gated QSA + MoE) ===")
            gguf_file = write_synthetic_qwen38_gguf(tmp_p / "qwen38_tiny.gguf")
            e2 = StrataEngine.from_qwen38_gguf(
                gguf_file, vram_slots=12, device=args.device, backend=args.backend, verbose=False
            )
            _run_prompt(e2, args.prompt, args.max_new, args.temperature, not args.no_spec)
            e2.close()
        return

    if args.hf_moe:
        engine = StrataEngine.from_hf_moe(
            args.hf_moe,
            pack_cache_path=args.pack_cache,
            profile_path=args.profile,
            vram_slots=args.vram_slots,
            ram_capacity=args.ram_capacity,
            max_seq_len=args.max_seq_len,
            device=args.device,
            backend=args.backend,
            verbose=True,
        )
    else:
        engine = StrataEngine.from_qwen38_gguf(
            args.qwen38_gguf,
            lazy_experts=args.lazy_experts,
            async_dma=not args.sync_dma, adaptive_cache=not args.static_cache,
            coordinate_cache=not args.independent_cache, prefetch_experts=not args.no_prefetch,
            native_experts=args.native_experts,
            vram_cache_mib=args.vram_cache_mib, ram_reserve_mib=args.ram_reserve_mib,
            pack_cache_path=args.pack_cache,
            profile_path=args.profile,
            vram_slots=args.vram_slots,
            ram_capacity=args.ram_capacity,
            max_seq_len=args.max_seq_len,
            device=args.device,
            backend=args.backend,
            verbose=True,
        )

    try:
        engine.drive.adaptive_grouping = not args.split_decode
        _run_prompt(engine, args.prompt, args.max_new, args.temperature, not args.no_spec)
        if args.print_telemetry:
            print(json.dumps(engine.telemetry(), indent=2, ensure_ascii=False))
    finally:
        engine.close()


if __name__ == "__main__":
    main()

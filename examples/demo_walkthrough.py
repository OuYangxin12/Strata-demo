"""Interactive educational walkthrough demonstrating every core Strata idea end-to-end.

Walks through 6 live stages:
1. Packing Q4_0 experts into a Tier 2 NVMe STRK pack file & 3-tier hierarchy setup.
2. Comparing naive VRAM warmup vs STRP routing-profile warmup (observing real hit-rate gain!).
3. Chunked Prefill with ExpertCache tail slot borrowing (`lend_slots` / `return_slots`).
4. Hybrid VRAM Hit + PCIe DMA / CPU Miss execution & online `adapt_tick` hot/cold swapping.
5. Speculative Suffix-Draft Unified Verify Window vs Normal Decode (verifying 100% token parity!).
6. Multi-turn Prefix Reuse via SessionState checkpoints.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from strata_edu.cache.profile import read_expert_profile
from strata_edu.model.config import HybridMoEConfig
from strata_edu.runtime.engine import StrataEngine
from strata_edu.serve.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Strata-Edu end-to-end educational walkthrough")
    parser.add_argument("--preset", choices=["tiny", "teaching", "demo_4090d"], default="teaching")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=["auto", "triton", "torch"], default="auto")
    args = parser.parse_args()

    cfg = getattr(HybridMoEConfig, args.preset)()
    tok = ByteTokenizer(vocab_size=cfg.vocab_size)

    with tempfile.TemporaryDirectory(prefix="strata_edu_demo_") as tmpdir:
        pack_path = Path(tmpdir) / "experts.strk"
        profile_path = Path(tmpdir) / "expert-profile.strp"

        # Configure strict 3-tier hierarchy:
        #   Tier 0 VRAM = 35% of experts
        #   Tier 1 Host RAM = 75% of experts (forces observable Tier 2 Disk spills!)
        #   Tier 2 NVMe STRK pack = 100% of experts
        total_experts = cfg.total_expert_pairs
        vram_slots = max(4, int(total_experts * 0.35))
        ram_cap = max(vram_slots + 2, int(total_experts * 0.75))

        print("=" * 72)
        print("Strata-Edu 教学引擎全流程演示 (PyTorch + Triton)")
        print("=" * 72)
        print(
            f"模型几何: {cfg.n_layers} 层 ({cfg.n_gdn_layers} GDN + {cfg.n_qsa_layers} QSA), "
            f"MoE {cfg.n_experts} 专家 Top-{cfg.top_k}, hidden={cfg.hidden_dim}, "
            f"单专家 Q4 Blob={cfg.expert_layout.slot_stride} B"
        )
        print(
            f"三级存储预算: Tier0 VRAM={vram_slots}/{total_experts} 槽 ({vram_slots/total_experts:.0%}) | "
            f"Tier1 RAM={ram_cap}/{total_experts} | Tier2 Disk={pack_path.name}"
        )

        # Stage 1: Cold default warmup + learn routing profile
        engine = StrataEngine.from_synthetic(
            cfg=cfg,
            vram_slots=vram_slots,
            ram_capacity=ram_cap,
            pack_path=pack_path,
            device=args.device,
            backend=args.backend,
        )
        print(
            f"\n[阶段 1] 启动引擎: device={engine.device}, "
            f"triton_active={engine.telemetry()['triton_active']}, "
            f"drive_plan={engine.drive.plan.reason}"
        )

        prompt_1 = tok.encode("Strata hierarchical MoE inference with GDN and QSA INT8 KV cache. " * 2)
        res_cold = engine.generate(
            prompt_1,
            max_new_tokens=20,
            use_spec=False,
            prefill_chunk_size=16,
            prefill_lend_slots=max(1, vram_slots // 8),
            adapt_every=2,
            adapt_max_swaps=4,
        )
        print(
            f"[阶段 2] 默认填充(冷启动) + Prefill 借槽 + 在线热点换入:\n"
            f"         prefill={res_cold.prefill_tokens} tok ({res_cold.prefill_ms:.1f} ms), "
            f"decode={len(res_cold.output_tokens)} tok ({res_cold.decode_ms:.1f} ms, {res_cold.decode_tps:.1f} tok/s)\n"
            f"         VRAM 命中率={res_cold.vram_hit_rate:.1%}, 在线换入提交={res_cold.swaps_committed} 次, "
            f"Tier2 磁盘读取={engine.store.stats.disk_reads} 次"
        )

        # Save frequency/heat STRP profile (mirrors Strata's `tools/make_profile.py`)
        engine.cache.save_heat_profile(str(profile_path))
        ranked, _ = read_expert_profile(profile_path, cfg.n_layers, cfg.n_experts)
        print(f"[阶段 3] 导出学到的 STRP 热度 Profile -> {profile_path.name} (共排序 {len(ranked)} 对专家)")
        engine.close()

        # Stage 4: Warm start from STRP profile + compare Normal vs Speculative Decode
        engine_warm = StrataEngine.from_synthetic(
            cfg=cfg,
            vram_slots=vram_slots,
            ram_capacity=ram_cap,
            pack_path=pack_path,
            profile_path=profile_path,
            device=args.device,
            backend=args.backend,
        )
        res_nospec = engine_warm.generate(
            prompt_1,
            max_new_tokens=24,
            use_spec=False,
            reuse_prefix=False,
            adapt_every=0,
        )
        res_spec = engine_warm.generate(
            prompt_1,
            max_new_tokens=24,
            use_spec=True,
            max_draft=4,
            reuse_prefix=False,
            adapt_every=0,
        )
        parity_ok = res_nospec.output_tokens == res_spec.output_tokens
        print(
            f"\n[阶段 4] STRP Profile 预热 + 投机解码统一验证窗口一致性检查:\n"
            f"         Profile 预热后 VRAM 命中率={res_nospec.vram_hit_rate:.1%} (冷启动为 {res_cold.vram_hit_rate:.1%})\n"
            f"         普通解码步数={res_nospec.decode_steps}, 投机解码步数={res_spec.decode_steps} "
            f"(提议={res_spec.draft_proposed}, 接受={res_spec.draft_accepted})\n"
            f"         贪心逐 Token 100% 一致性校验: {'PASS ✓' if parity_ok else 'FAIL ✗'}"
        )

        # Stage 5: Multi-turn prefix reuse
        turn2_prompt = prompt_1 + res_spec.output_tokens + tok.encode(" Follow-up question!", add_bos=False)
        res_turn2 = engine_warm.generate(
            turn2_prompt,
            max_new_tokens=12,
            use_spec=True,
            reuse_prefix=True,
        )
        print(
            f"\n[阶段 5] 多轮对话前缀复用 (SessionState Checkpoint):\n"
            f"         Turn 2 总长度={len(turn2_prompt)} tok, 复用前缀={res_turn2.reused_prefix} tok, "
            f"增量 Prefill={res_turn2.prefill_tokens} tok"
        )

        print("\n[阶段 6] 完整运行遥测快照 (Telemetry):")
        print(json.dumps(engine_warm.telemetry(), indent=2, ensure_ascii=False))
        engine_warm.close()


if __name__ == "__main__":
    main()

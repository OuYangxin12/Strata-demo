"""End-to-end tests for Session snapshots, Prefix Reuse, Chunked Prefill Slot Borrowing, STOP, and Profile gain."""

import threading
from pathlib import Path

import torch

from strata_edu.model.config import HybridMoEConfig
from strata_edu.runtime.engine import StrataEngine
from strata_edu.runtime.session import SessionSnapshot


def test_prefix_reuse_exact_parity_and_checkpoint_disk_roundtrip(tmp_path: Path):
    cfg = HybridMoEConfig.tiny()
    engine_reuse = StrataEngine.from_synthetic(cfg=cfg, vram_slots=16, device="cpu", backend="torch", seed=7)
    engine_fresh = StrataEngine.from_synthetic(cfg=cfg, vram_slots=16, device="cpu", backend="torch", seed=7)

    turn1 = [10, 11, 12, 13, 14, 15]
    r1 = engine_reuse.generate(turn1, max_new_tokens=6, use_spec=False, adapt_every=0)
    assert r1.reused_prefix == 0

    # Save snapshot to disk and verify roundtrip restore
    snap_path = engine_reuse.session.snapshot().save_to_disk(tmp_path / "turn1.ckpt")
    loaded_snap = SessionSnapshot.load_from_disk(snap_path)
    assert loaded_snap.committed_tokens == engine_reuse.session.committed_tokens

    # Turn 2 continues Turn 1 + generated tokens + new user suffix
    turn2 = turn1 + r1.output_tokens + [20, 21, 22]
    r2_reuse = engine_reuse.generate(turn2, max_new_tokens=8, use_spec=False, reuse_prefix=True, adapt_every=0)
    r2_fresh = engine_fresh.generate(turn2, max_new_tokens=8, use_spec=False, reuse_prefix=False, adapt_every=0)

    assert r2_reuse.reused_prefix == len(turn1) + len(r1.output_tokens) - 1
    assert r2_reuse.output_tokens == r2_fresh.output_tokens

    # Branching Turn 3 sharing only Turn 1's prefill prefix [10..14] restores earlier checkpoint!
    turn3 = turn1[:5] + [88, 89, 90]
    r3_reuse = engine_reuse.generate(turn3, max_new_tokens=6, use_spec=False, reuse_prefix=True, adapt_every=0)
    r3_fresh = engine_fresh.generate(turn3, max_new_tokens=6, use_spec=False, reuse_prefix=False, adapt_every=0)
    assert r3_reuse.reused_prefix == 5
    assert r3_reuse.output_tokens == r3_fresh.output_tokens

    engine_reuse.close()
    engine_fresh.close()


def test_chunked_prefill_slot_borrowing_parity():
    cfg = HybridMoEConfig.tiny()
    e_borrow = StrataEngine.from_synthetic(cfg=cfg, vram_slots=12, device="cpu", backend="torch", seed=99)
    e_plain = StrataEngine.from_synthetic(cfg=cfg, vram_slots=12, device="cpu", backend="torch", seed=99)

    prompt = list(range(10, 35))
    r_borrow = e_borrow.generate(
        prompt, max_new_tokens=10, use_spec=False, prefill_chunk_size=4, prefill_lend_slots=4, adapt_every=0
    )
    r_plain = e_plain.generate(
        prompt, max_new_tokens=10, use_spec=False, prefill_chunk_size=64, prefill_lend_slots=0, adapt_every=0
    )

    assert r_borrow.output_tokens == r_plain.output_tokens
    assert e_borrow.cache.stats.slots_lent_total == 4
    assert e_borrow.cache.slots == 12  # Fully returned after prefill

    e_borrow.close()
    e_plain.close()


def test_stop_event_cancels_generation():
    cfg = HybridMoEConfig.tiny()
    engine = StrataEngine.from_synthetic(cfg=cfg, vram_slots=8, device="cpu", backend="torch", seed=5)
    stop = threading.Event()
    emitted = []

    def _on_tok(tid: int):
        emitted.append(tid)
        if len(emitted) >= 3:
            stop.set()

    res = engine.generate([4, 5, 6, 7], max_new_tokens=50, use_spec=False, stop_event=stop, on_token=_on_tok)
    assert res.finish_reason == "stopped"
    assert len(res.output_tokens) == 3
    engine.close()


def test_learned_strp_profile_improves_hit_rate(tmp_path: Path):
    cfg = HybridMoEConfig.tiny()  # 4 layers * 8 experts = 32 total
    profile_path = tmp_path / "heat.strp"
    prompt = [5, 10, 15, 20, 25, 30, 35, 40] * 2

    # Cold run with only 8 VRAM slots (25% of experts)
    e_cold = StrataEngine.from_synthetic(cfg=cfg, vram_slots=8, device="cpu", backend="torch", seed=42)
    r_cold = e_cold.generate(prompt, max_new_tokens=16, use_spec=False, adapt_every=0)
    # Save frequency/heat STRP profile (mirrors Strata's make_profile.py)
    e_cold.cache.save_heat_profile(str(profile_path))
    e_cold.close()

    # Warm run starting from frequency-ranked STRP profile
    e_warm = StrataEngine.from_synthetic(
        cfg=cfg, vram_slots=8, profile_path=profile_path, device="cpu", backend="torch", seed=42
    )
    r_warm = e_warm.generate(prompt, max_new_tokens=16, use_spec=False, adapt_every=0)
    e_warm.close()

    assert r_warm.vram_hit_rate > r_cold.vram_hit_rate
    assert r_warm.output_tokens == r_cold.output_tokens

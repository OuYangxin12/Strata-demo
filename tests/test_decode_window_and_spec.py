"""Tests for SuffixDrafter, DecodeWindow rules, and exact Speculative vs Normal Decode parity."""

import torch

from strata_edu.model.config import HybridMoEConfig
from strata_edu.runtime.decode_window import plan_commit, prefix_rows, stage_prefix
from strata_edu.runtime.engine import StrataEngine
from strata_edu.spec.suffix_drafter import SuffixDrafter


def test_suffix_drafter_longest_and_most_recent_match():
    drafter = SuffixDrafter(min_match=2, max_match=4, max_draft=3)
    # History contains [10, 20, 30, 99, 10, 20, 30, 40, 50, 60, 10, 20] and anchor=30
    history = [10, 20, 30, 99, 10, 20, 30, 40, 50, 60, 10, 20]
    drafts = drafter.propose(history, anchor=30)
    # Should match the MOST RECENT [10, 20, 30] and propose [40, 50, 60]
    assert drafts == [40, 50, 60]

    # No match returns empty
    assert drafter.propose([1, 2, 3], anchor=99) == []


def test_decode_window_rules():
    win = stage_prefix(anchor=7, drafts=[8, 9, 10])
    assert win == [7, 8, 9, 10]
    # Output[0]==8 (match), Output[1]==99 (mismatch) -> accept 2 rows (anchor + draft 8), emit [8, 99]
    assert prefix_rows(win, [8, 99, 10, 11]) == 2
    # All match -> accept all 4 rows
    assert prefix_rows(win, [8, 9, 10, 11]) == 4

    # Budget cap and EOS truncation
    plan = plan_commit(accepted=4, outputs=[8, 9, 1, 11], produced=0, max_new=10, eos_token_id=1)
    assert plan.rows == 3 and plan.hit_eos is True and plan.first_output == 0

    plan_cap = plan_commit(accepted=4, outputs=[8, 9, 10, 11], produced=8, max_new=10, eos_token_id=1)
    assert plan_cap.rows == 2 and plan_cap.hit_eos is False


def test_speculative_decode_exact_parity_with_normal_decode():
    cfg = HybridMoEConfig.tiny()
    engine_base = StrataEngine.from_synthetic(cfg=cfg, vram_slots=16, device="cpu", backend="torch", seed=123)
    engine_spec = StrataEngine.from_synthetic(cfg=cfg, vram_slots=16, device="cpu", backend="torch", seed=123)

    # Use a prompt with repeated n-grams so SuffixDrafter proposes real drafts
    prompt = [5, 12, 23, 34, 45, 5, 12, 23, 34, 45, 5, 12, 23]

    res_base = engine_base.generate(
        prompt, max_new_tokens=20, temperature=0.0, use_spec=False, adapt_every=0, reuse_prefix=False
    )
    res_spec = engine_spec.generate(
        prompt, max_new_tokens=20, temperature=0.0, use_spec=True, max_draft=4, adapt_every=0, reuse_prefix=False
    )

    assert res_spec.draft_proposed > 0
    # Strict token-by-token parity
    assert res_spec.output_tokens == res_base.output_tokens
    # Strict SessionState parity (proves rejected draft rows never polluted KV, GDN, or PLE!)
    assert engine_spec.session.committed_tokens == engine_base.session.committed_tokens
    assert engine_spec.session.ple_prev == engine_base.session.ple_prev
    n = engine_base.session.committed_len
    assert torch.allclose(engine_spec.session.gdn_state, engine_base.session.gdn_state, atol=1e-5)
    assert torch.equal(engine_spec.session.qsa_k_i8[:, :n], engine_base.session.qsa_k_i8[:, :n])
    assert torch.equal(engine_spec.session.qsa_v_i8[:, :n], engine_base.session.qsa_v_i8[:, :n])

    engine_base.close()
    engine_spec.close()

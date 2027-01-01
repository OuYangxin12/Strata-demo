"""Tests for STRP profile I/O, ExpertCache residency, Prefill slot borrowing, and online swapping."""

from pathlib import Path

import torch

from strata_edu.cache.expert_cache import NOT_RESIDENT, ExpertCache
from strata_edu.cache.profile import rank_learned_profile, read_expert_profile, write_expert_profile
from strata_edu.quant.q4 import ExpertBlobLayout, pack_expert_blob
from strata_edu.storage.expert_store import ExpertStore


def _make_store(n_layers: int = 2, n_experts: int = 6):
    layout = ExpertBlobLayout.create(hidden_dim=64, inter_dim=64, group_size=32)
    torch.manual_seed(7)
    experts = {
        (l, e): pack_expert_blob(
            torch.randn(64, 64) * 0.1,
            torch.randn(64, 64) * 0.1,
            torch.randn(64, 64) * 0.1,
            layout,
        )
        for l in range(n_layers)
        for e in range(n_experts)
    }
    store = ExpertStore(n_layers, n_experts, layout, in_memory_experts=experts, pin_memory=False)
    return layout, store


def test_strp_profile_roundtrip_and_ranking(tmp_path: Path):
    ranked = rank_learned_profile(
        n_layers=2,
        n_experts=3,
        resident_mask=[False, True, False, True, False, False],
        heat=[5.0, 2.0, 1.0, 10.0, 0.0, 0.0],
        prior=[(1, 2), (0, 2)],
    )
    # Resident first: (1, 0) [heat 10] then (0, 1) [heat 2]
    assert ranked[:2] == [(1, 0), (0, 1)]
    # Non-resident by heat: (0, 0) [5.0], (0, 2) [1.0], then by prior: (1, 2) before (1, 1)
    assert ranked[2:] == [(0, 0), (0, 2), (1, 2), (1, 1)]

    prof_file = write_expert_profile(tmp_path / "p.strp", 2, 3, ranked, slots=2)
    loaded, slots = read_expert_profile(prof_file, 2, 3)
    assert slots == 2
    assert loaded == ranked


def test_expert_cache_lend_return_slots():
    layout, store = _make_store(2, 4)
    cache = ExpertCache(n_slots=6, n_layers=2, n_experts=4, layout=layout, device="cpu")
    loaded = cache.warmup_default(store)
    assert loaded == 6
    assert cache.slots == 6
    # Slot 4 holds (1, 0), slot 5 holds (1, 1)
    assert cache.slot_of(1, 0) == 4
    assert cache.slot_of(1, 1) == 5

    # Borrow 2 tail slots for Chunked Prefill
    ws = cache.lend_slots(2)
    assert ws.numel() == 2 * layout.slot_stride
    assert cache.slots == 4
    assert cache.slot_of(1, 0) == NOT_RESIDENT
    assert cache.slot_of(1, 1) == NOT_RESIDENT
    assert cache.slot_of(0, 0) == 0  # Leading slots untouched

    # Return slots and restore evicted experts
    ret = cache.return_slots(store=store, restore_evicted=True)
    assert ret == 2
    assert cache.slots == 6
    assert cache.slot_of(1, 0) == 4
    assert cache.slot_of(1, 1) == 5
    store.close()


def test_expert_cache_online_heat_adapt_swap(tmp_path: Path):
    layout, store = _make_store(2, 4)
    cache = ExpertCache(n_slots=4, n_layers=2, n_experts=4, layout=layout, device="cpu")
    # Fill layer 0 experts (0,0)..(0,3); layer 1 experts are non-resident
    cache.warmup_default(store)
    assert cache.slot_of(1, 2) == NOT_RESIDENT

    # Repeatedly route to non-resident (1, 2) so its heat dwarfs cold (0, 0)
    for _ in range(10):
        cache.record_routing(1, [2])
        cache.record_routing(0, [1, 2, 3])  # (0, 0) stays ice-cold

    swapped = cache.adapt_tick(store, max_swaps=1, hysteresis=1.2, min_hot_heat=0.5)
    assert swapped == 1
    assert cache.slot_of(1, 2) != NOT_RESIDENT
    assert cache.slot_of(0, 0) == NOT_RESIDENT
    assert cache.stats.swaps_committed == 1

    # Export learned profile and verify (1, 2) ranks inside resident top-4
    prof_path = tmp_path / "learned.strp"
    cache.save_learned_profile(str(prof_path))
    ranked, slots = read_expert_profile(prof_path, 2, 4)
    assert slots == 4
    assert (1, 2) in ranked[:4]
    store.close()


def test_demand_cache_respects_warmup_loans_and_fallback():
    layout, store = _make_store()
    cache = ExpertCache(3, 2, 6, layout)
    cache.fill_on_miss = True
    cache.warmup_from_profile([(1, 2)], store)
    cache.lend_slots(1)

    def admit(eid):
        return cache.admit(0, eid, store.get_blob(0, eid), torch.Tensor.copy_)

    assert admit(3) == 1
    assert admit(4) == NOT_RESIDENT
    cache.return_slots(store)
    assert admit(4) == 2
    assert admit(5) == NOT_RESIDENT
    assert cache.admissions == 2
    assert cache.slot_of(1, 2) == 0
    assert torch.equal(cache._slot_view(2), store.get_blob(0, 4))
    assert cache.resident_count == 3


def test_layer_admission_protects_routes_and_borrowed_slots():
    layout = ExpertBlobLayout.create(hidden_dim=64, inter_dim=64, group_size=32)
    cache = ExpertCache(4, 2, 6, layout)
    blob = torch.zeros(layout.slot_stride, dtype=torch.uint8)
    cache.record_routing(1, [0, 1, 2, 2])
    plan = cache.plan_admission(1, [0, 1, 2], {0, 1, 2})
    assert plan == {2: 2, 0: 3}
    for eid in plan:
        cache.admit(1, eid, blob, torch.Tensor.copy_, plan)
    cache.record_routing(1, [0, 3, 3, 3])
    plan = cache.plan_admission(1, [3], {0, 3})
    assert plan == {3: 2}
    cache.admit(1, 3, blob, torch.Tensor.copy_, plan)
    assert cache.slot_of(1, 2) == NOT_RESIDENT
    assert cache.slot_of(1, 0) == 3 and cache.replacements == 1
    assert cache.plan_admission(1, [1], {1}) == {}
    cache.lend_slots(1)
    assert cache.plan_admission(1, [4], {4}) == {}

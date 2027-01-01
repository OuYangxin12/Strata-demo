"""Tier 0 GPU VRAM ExpertCache (slot arena, residency table, async hot/cold swap, Prefill slot borrowing).

Mirrors Strata's `ExpertCache` (`engine/include/strata/core/expert_cache.hpp`):
- Flat byte arena `arena[n_slots * slot_stride]` on GPU VRAM (or compute device).
- Fast O(1) residency lookup `slot_of[layer, expert] -> slot_id or -1 (NOT_RESIDENT)`.
- Static profile warmup (`warmup_from_profile`) to beat compulsory-miss hit rate.
- Prefill tail slot borrowing (`lend_slots` / `return_slots`): temporarily hands the
  tail of the VRAM arena to Chunked Prefill as scratch workspace, then restores slots.
- Online exponential-decay heat tracking (`record_routing`) + asynchronous CUDA-stream
  swapping (`adapt_tick` + `apply_pending_swaps`) with CUDA Event fencing so the
  residency table is NEVER flipped before the H2D copy finishes!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import torch

if TYPE_CHECKING:
    from strata_edu.storage.native_experts import NativeLayout

from strata_edu.cache.profile import rank_learned_profile, write_expert_profile
from strata_edu.quant.q4 import ExpertBlobLayout
from strata_edu.storage.expert_store import ExpertStore

NOT_RESIDENT = -1


@dataclass
class _PendingSwap:
    slot: int
    incoming: Tuple[int, int]
    evicted: Optional[Tuple[int, int]]
    event: Optional[torch.cuda.Event]


@dataclass
class ExpertCacheStats:
    hits: int = 0
    misses: int = 0
    swaps_scheduled: int = 0
    swaps_committed: int = 0
    slots_lent_total: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class ExpertCache:
    """Tier 0 VRAM-resident expert slot pool & residency table."""

    def __init__(
        self,
        n_slots: int,
        n_layers: int,
        n_experts: int,
        layout: ExpertBlobLayout | NativeLayout,
        device: torch.device | str = "cpu",
        heat_decay: float = 0.995,
    ):
        self.fill_on_miss = False
        self._fill_cursor = 0
        self.admissions = 0
        self.layer_admission = False
        self.replacements = 0
        self.full_slots = max(0, int(n_slots))
        self.live_slots = self.full_slots
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.layout = layout
        self.device = torch.device(device)
        self.heat_decay = heat_decay

        self.arena = torch.zeros(self.full_slots * layout.slot_stride, dtype=torch.uint8, device=self.device)
        self._slot_of = [[NOT_RESIDENT] * n_experts for _ in range(n_layers)]
        self._owner_of: List[Optional[Tuple[int, int]]] = [None] * self.full_slots
        self._heat = [[0.0] * n_experts for _ in range(n_layers)]
        self._prior_profile: List[Tuple[int, int]] = []
        self._borrowed_slots = 0
        self._evicted_by_loan: List[Tuple[int, Tuple[int, int]]] = []

        # Dedicated CUDA transfer stream for non-blocking hot/cold expert swaps
        self._copy_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._pending_swaps: List[_PendingSwap] = []
        self._locked_slots: set[int] = set()
        self.stats = ExpertCacheStats()

    @property
    def slots(self) -> int:
        return self.live_slots

    @property
    def resident_count(self) -> int:
        return sum(1 for s in range(self.live_slots) if self._owner_of[s] is not None)

    @property
    def pool_frac(self) -> float:
        total = self.n_layers * self.n_experts
        return self.live_slots / total if total > 0 else 1.0

    @property
    def arena_bytes(self) -> int:
        return self.live_slots * self.layout.slot_stride

    def slot_of(self, layer: int, expert: int) -> int:
        if 0 <= layer < self.n_layers and 0 <= expert < self.n_experts:
            slot = self._slot_of[layer][expert]
            if 0 <= slot < self.live_slots and slot not in self._locked_slots:
                return slot
        return NOT_RESIDENT

    def _slot_view(self, slot: int) -> torch.Tensor:
        start = slot * self.layout.slot_stride
        return self.arena[start : start + self.layout.slot_stride]

    def plan_admission(self, layer, misses, routed):
        """Reserve disjoint slots for this window before launching any copies.

        Divide the budget evenly so a large prefill cannot starve later layers.
        Never evict a hit (including hits in later chunks of this window).
        """
        if self._pending_swaps or self._borrowed_slots:
            return {}
        heat = self._heat[layer]
        start = layer * self.full_slots // self.n_layers
        stop = (layer + 1) * self.full_slots // self.n_layers
        victims = []
        for slot in range(start, stop):
            owner = self._owner_of[slot]
            if owner is None:
                victims.append((-1., slot))
            elif owner[0] == layer and owner[1] not in routed:
                victims.append((heat[owner[1]], slot))
        victims.sort()
        plan = {}
        for eid, (cold, slot) in zip(sorted(misses, key=heat.__getitem__, reverse=True), victims):
            if heat[eid] <= cold:
                break
            plan[eid] = slot
        return plan

    def admit(self, layer, expert, blob, copy, plan=None):
        if plan is not None:
            slot = plan.get(expert, NOT_RESIDENT)
            if slot == NOT_RESIDENT:
                return slot
            old = self._owner_of[slot]
            copy(self._slot_view(slot)[:blob.numel()], blob)
            if old is not None:
                self._slot_of[old[0]][old[1]] = NOT_RESIDENT
                self.replacements += 1
            self._owner_of[slot] = (layer, expert)
            self._slot_of[layer][expert] = slot
            self.admissions += 1
            return slot
        return self._admit_free(layer, expert, blob, copy)

    def _admit_free(self, layer, expert, blob, copy):
        """Fill a free slot on the provided copy stream. The caller fences reads. Never overwrite a live or borrowed slot."""
        if not self.fill_on_miss:
            return NOT_RESIDENT
        while self._fill_cursor < self.live_slots and self._owner_of[self._fill_cursor] is not None:
            self._fill_cursor += 1
        slot = self._fill_cursor
        if slot >= self.live_slots or self._pending_swaps:
            return NOT_RESIDENT
        copy(self._slot_view(slot)[:blob.numel()], blob)
        self._owner_of[slot] = (layer, expert)
        self._slot_of[layer][expert] = slot
        self._fill_cursor += 1
        self.admissions += 1
        return slot

    def _load_slot_sync(self, slot: int, layer: int, expert: int, store: ExpertStore) -> None:
        old = self._owner_of[slot]
        if old is not None:
            self._slot_of[old[0]][old[1]] = NOT_RESIDENT
        blob = store.get_blob(layer, expert)
        self._slot_view(slot)[:blob.numel()].copy_(blob, non_blocking=False)
        self._owner_of[slot] = (layer, expert)
        self._slot_of[layer][expert] = slot

    def warmup_from_profile(
        self,
        ranked_pairs: Sequence[Tuple[int, int]],
        store: ExpertStore,
    ) -> int:
        """Pre-populate Tier 0 VRAM slots according to a frequency-ranked STRP profile."""
        self.quiesce_swaps()
        self._prior_profile = list(ranked_pairs)
        loaded = 0
        for layer, eid in ranked_pairs:
            if loaded >= self.live_slots:
                break
            if not (0 <= layer < self.n_layers and 0 <= eid < self.n_experts):
                continue
            if self._slot_of[layer][eid] != NOT_RESIDENT:
                continue
            self._load_slot_sync(loaded, layer, eid, store)
            loaded += 1
        return loaded

    def warmup_default(self, store: ExpertStore) -> int:
        """Fill slots in simple `(layer, expert)` order when no profile is provided."""
        pairs = [(l, e) for l in range(self.n_layers) for e in range(self.n_experts)]
        return self.warmup_from_profile(pairs, store)

    # ------------------------------------------------------------------
    # Prefill Tail Slot Borrowing (Strata's `lend_slots` / `return_slots`)
    # ------------------------------------------------------------------
    def lend_slots(self, count: int) -> torch.Tensor:
        """Temporarily lend `count` tail slots from ExpertCache to Chunked Prefill.

        Returns a flat uint8 VRAM workspace slice backed by the borrowed slots.
        Any experts previously occupying those tail slots are temporarily marked
        non-resident (CPU/PCIe miss) until `return_slots()` restores them.
        """
        self.quiesce_swaps()
        if self._borrowed_slots > 0:
            raise RuntimeError("Slots are already lent out; call return_slots() first.")
        n = max(0, min(int(count), self.live_slots))
        if n == 0:
            return self.arena[0:0]

        new_live = self.live_slots - n
        self._evicted_by_loan.clear()
        for slot in range(new_live, self.live_slots):
            owner = self._owner_of[slot]
            if owner is not None:
                self._slot_of[owner[0]][owner[1]] = NOT_RESIDENT
                self._owner_of[slot] = None
                self._evicted_by_loan.append((slot, owner))

        self.live_slots = new_live
        self._borrowed_slots = n
        self.stats.slots_lent_total += n
        start = new_live * self.layout.slot_stride
        end = (new_live + n) * self.layout.slot_stride
        return self.arena[start:end]

    def return_slots(self, store: Optional[ExpertStore] = None, restore_evicted: bool = True) -> int:
        """Return borrowed tail slots after Prefill finishes (optionally reloading evicted experts)."""
        if self._borrowed_slots == 0:
            return 0
        returned = self._borrowed_slots
        self.live_slots += returned
        self._borrowed_slots = 0
        if restore_evicted and store is not None:
            for slot, (layer, eid) in self._evicted_by_loan:
                if slot < self.live_slots and self._slot_of[layer][eid] == NOT_RESIDENT:
                    self._load_slot_sync(slot, layer, eid, store)
        self._evicted_by_loan.clear()
        return returned

    # ------------------------------------------------------------------
    # Online Heat Tracking & Asynchronous Hot/Cold Expert Swapping
    # ------------------------------------------------------------------
    def record_routing(self, layer: int, expert_ids: Sequence[int]) -> None:
        """Update exponential-decay routing heat for a layer after a token/window."""
        row = self._heat[layer]
        decay = self.heat_decay
        for e in range(self.n_experts):
            row[e] *= decay
        for eid in expert_ids:
            if 0 <= eid < self.n_experts:
                row[eid] += 1.0

    def apply_pending_swaps(self, block: bool = False) -> int:
        """Commit any async H2D expert swaps whose CUDA event has completed."""
        if not self._pending_swaps:
            return 0
        committed = 0
        remaining: List[_PendingSwap] = []
        for swap in self._pending_swaps:
            ready = True
            if swap.event is not None:
                if block:
                    swap.event.synchronize()
                    ready = True
                else:
                    ready = bool(swap.event.query())
            if ready:
                layer, eid = swap.incoming
                self._owner_of[swap.slot] = (layer, eid)
                self._slot_of[layer][eid] = swap.slot
                self._locked_slots.discard(swap.slot)
                self.stats.swaps_committed += 1
                committed += 1
            else:
                remaining.append(swap)
        self._pending_swaps = remaining
        return committed

    def quiesce_swaps(self) -> int:
        """Wait for all in-flight async swaps to complete and commit them."""
        return self.apply_pending_swaps(block=True)

    def adapt_tick(
        self,
        store: ExpertStore,
        max_swaps: int = 2,
        hysteresis: float = 1.25,
        min_hot_heat: float = 0.5,
    ) -> int:
        """Schedule asynchronous hot-for-cold expert swaps between Tier 1 RAM and Tier 0 VRAM.

        Returns the number of new swaps scheduled this tick.
        """
        self.apply_pending_swaps(block=False)
        if self.fill_on_miss and self._fill_cursor < self.live_slots:
            return 0
        if self.live_slots == 0 or max_swaps <= 0:
            return 0

        # Gather empty slots first, then coldest unlocked resident slots
        free_slots = [
            s for s in range(self.live_slots) if self._owner_of[s] is None and s not in self._locked_slots
        ]
        resident_candidates: List[Tuple[float, int, Tuple[int, int]]] = []
        for s in range(self.live_slots):
            owner = self._owner_of[s]
            if owner is not None and s not in self._locked_slots:
                resident_candidates.append((self._heat[owner[0]][owner[1]], s, owner))
        resident_candidates.sort(key=lambda item: item[0])

        # Gather hottest non-resident experts (skip those already being swapped in)
        in_flight_keys = {sw.incoming for sw in self._pending_swaps}
        miss_candidates: List[Tuple[float, Tuple[int, int]]] = []
        for layer in range(self.n_layers):
            for eid in range(self.n_experts):
                if self._slot_of[layer][eid] == NOT_RESIDENT and (layer, eid) not in in_flight_keys:
                    h = self._heat[layer][eid]
                    if h >= min_hot_heat:
                        miss_candidates.append((h, (layer, eid)))
        miss_candidates.sort(key=lambda item: item[0], reverse=True)

        scheduled = 0
        res_idx = 0
        for hot_heat, (in_l, in_e) in miss_candidates:
            if scheduled >= max_swaps:
                break
            target_slot: Optional[int] = None
            evicted_owner: Optional[Tuple[int, int]] = None

            if free_slots:
                target_slot = free_slots.pop()
            elif res_idx < len(resident_candidates):
                cold_heat, cand_slot, cand_owner = resident_candidates[res_idx]
                if hot_heat >= max(min_hot_heat, cold_heat * hysteresis):
                    target_slot = cand_slot
                    evicted_owner = cand_owner
                    res_idx += 1
                else:
                    break
            else:
                break

            # Immediately detach evicted expert so compute stream won't read a slot mid-overwrite
            if evicted_owner is not None:
                self._slot_of[evicted_owner[0]][evicted_owner[1]] = NOT_RESIDENT
                self._owner_of[target_slot] = None
            self._locked_slots.add(target_slot)

            host_blob = store.get_blob(in_l, in_e)
            event: Optional[torch.cuda.Event] = None
            if self._copy_stream is not None:
                # Wait for any previous read of the evicted slot before replacing it.
                self._copy_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(self._copy_stream):
                    self._slot_view(target_slot)[:host_blob.numel()].copy_(host_blob, non_blocking=True)
                    event = torch.cuda.Event()
                    event.record(self._copy_stream)
            else:
                self._slot_view(target_slot)[:host_blob.numel()].copy_(host_blob, non_blocking=False)

            self._pending_swaps.append(
                _PendingSwap(slot=target_slot, incoming=(in_l, in_e), evicted=evicted_owner, event=event)
            )
            self.stats.swaps_scheduled += 1
            scheduled += 1

        # On CPU (no CUDA stream), commit immediately; on GPU, commit if already ready
        self.apply_pending_swaps(block=(self._copy_stream is None))
        return scheduled

    def learned_profile(self, resident_first: bool = True) -> List[Tuple[int, int]]:
        """Export routing profile as a Strata-style ranked list.

        - `resident_first=True`: mirrors Strata's `#477 --expert-profile-save`
          (keeps currently resident experts first, then orders by learned heat).
        - `resident_first=False`: mirrors Strata's offline `tools/make_profile.py`
          (ranks purely by observed routing heat across all layers, ignoring
          which experts happened to be resident during the profiling pass).
        """
        resident_mask = [False] * (self.n_layers * self.n_experts)
        flat_heat = [0.0] * (self.n_layers * self.n_experts)
        for layer in range(self.n_layers):
            for eid in range(self.n_experts):
                idx = layer * self.n_experts + eid
                if resident_first:
                    resident_mask[idx] = self._slot_of[layer][eid] != NOT_RESIDENT
                flat_heat[idx] = self._heat[layer][eid]
        return rank_learned_profile(self.n_layers, self.n_experts, resident_mask, flat_heat, self._prior_profile)

    def save_learned_profile(self, path: str, resident_first: bool = True) -> None:
        ranked = self.learned_profile(resident_first=resident_first)
        write_expert_profile(path, self.n_layers, self.n_experts, ranked, slots=self.live_slots)

    def save_heat_profile(self, path: str) -> None:
        """Export a pure frequency/heat-ranked STRP profile (mirrors `tools/make_profile.py`)."""
        self.save_learned_profile(path, resident_first=False)

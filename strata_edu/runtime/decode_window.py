"""Unified Decode Window rules faithfully mirroring Strata's `decode_window.hpp`.

In Strata, normal decode (W=1) and speculative decode (W>=2) share the exact same
window staging, prefix acceptance, and commit-range bounding rules:
  - Row 0 is always the live uncommitted `anchor` token.
  - Rows 1..W-1 are speculative draft candidates.
  - If row `k-1`'s model prediction `outputs[k-1]` matches `inputs[k]`, draft `k`
    is accepted; the first mismatch stops acceptance and row `k-1`'s prediction
    serves as the exact bonus token!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence


def stage_prefix(anchor: int, drafts: Sequence[int]) -> List[int]:
    """Assemble a decode verify window `[anchor, *drafts]`."""
    return [int(anchor)] + [int(d) for d in drafts]


def prefix_rows(inputs: Sequence[int], outputs: Sequence[int], merged: bool = False) -> int:
    """Count accepted rows in `[1..len(inputs)]` for greedy/exact speculative verification."""
    rows = len(inputs)
    if merged or rows <= 1:
        return rows
    keep = 1
    while keep < rows and inputs[keep] == outputs[keep - 1]:
        keep += 1
    return keep


@dataclass(frozen=True)
class CommitPlan:
    rows: int          # How many input rows to commit to SessionState (KV + GDN + PLE)
    first_output: int  # First output index in `outputs` to emit to caller
    hit_eos: bool      # Whether an EOS token terminated this window


def plan_commit(
    accepted: int,
    outputs: Sequence[int],
    produced: int,
    max_new: int,
    eos_token_id: Optional[int] = None,
    merged: bool = False,
) -> CommitPlan:
    """Bound accepted rows by remaining `max_new` budget and `eos_token_id`."""
    if merged:
        return CommitPlan(rows=accepted, first_output=max(0, accepted - 1), hit_eos=False)

    remaining = max(0, max_new - produced)
    rows = min(accepted, remaining)
    hit_eos = False
    if eos_token_id is not None:
        for i in range(rows):
            if outputs[i] == eos_token_id:
                rows = i + 1
                hit_eos = True
                break
    return CommitPlan(rows=rows, first_output=0, hit_eos=hit_eos)

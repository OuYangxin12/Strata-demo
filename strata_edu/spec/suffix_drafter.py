"""Zero-weight Suffix N-gram Drafter inspired by Strata's `suffix_drafter.cpp`.

Why zero-weight suffix drafting works so well in Strata:
- No extra draft model weights or VRAM needed.
- Searches the recent prompt + generated history for the longest matching suffix
  ending at the current `anchor` token and proposes the tokens that followed it.
- Particularly effective on code, structured JSON, multi-turn Q&A, and repetition.
"""

from __future__ import annotations

from typing import List, Sequence


class SuffixDrafter:
    """Proposes speculative token continuations by matching history suffixes."""

    def __init__(self, min_match: int = 2, max_match: int = 8, max_draft: int = 4):
        if min_match < 1:
            raise ValueError("min_match must be >= 1")
        self.min_match = min_match
        self.max_match = max(min_match, max_match)
        self.max_draft = max(0, max_draft)

    def propose(self, history: Sequence[int], anchor: int, max_draft: int | None = None) -> List[int]:
        """Given committed `history` and uncommitted `anchor`, return up to `limit` draft tokens."""
        limit = self.max_draft if max_draft is None else max(0, max_draft)
        if limit == 0:
            return []

        # Effective sequence up to and including the current anchor token
        seq = list(history) + [anchor]
        n = len(seq)
        if n < self.min_match + 1:
            return []

        hi = min(self.max_match, n - 1)
        # Prefer longest suffix match; within same length, prefer most recent occurrence
        for match_len in range(hi, self.min_match - 1, -1):
            suffix = seq[n - match_len : n]
            # Search backwards for an earlier occurrence that has at least 1 token after it
            for start in range(n - match_len - 1, -1, -1):
                if seq[start : start + match_len] == suffix:
                    after = start + match_len
                    # Do not propose past the anchor itself
                    avail = min(limit, n - 1 - after)
                    if avail > 0:
                        return seq[after : after + avail]
        return []

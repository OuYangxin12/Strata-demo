"""STRP expert routing profile I/O and learned-profile ranking.

Directly mirrors Strata's `expert_cache.hpp`:
    `profile.bin` layout:
      - Magic `b"STRP"`, version `1`, `n_layers`, `n_experts`, `slots`, `n_ranked` (uint32)
      - `n_ranked` pairs of `(uint16 layer, uint16 expert)` in descending frequency order
      - `n_layers * n_experts` int32 rank table (`-1` = unranked)
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import List, Sequence, Tuple

STRP_MAGIC = b"STRP"
STRP_VERSION = 1
STRP_HEADER_FMT = "<4s5I"


def rank_learned_profile(
    n_layers: int,
    n_experts: int,
    resident_mask: Sequence[bool],
    heat: Sequence[float],
    prior: Sequence[Tuple[int, int]] = (),
) -> List[Tuple[int, int]]:
    """Rank every (layer, expert) pair using Strata's exact `#477` tie-breaking policy:
    1. Currently VRAM-resident experts first
    2. Higher learned routing `heat` descending
    3. Better `prior` profile rank ascending
    4. Lexicographic `(layer, expert)` index ascending
    """
    total = n_layers * n_experts
    prior_rank = [total] * total
    for r, (layer, eid) in enumerate(prior):
        if 0 <= layer < n_layers and 0 <= eid < n_experts:
            idx = layer * n_experts + eid
            if prior_rank[idx] == total:
                prior_rank[idx] = r

    items = []
    for layer in range(n_layers):
        for eid in range(n_experts):
            idx = layer * n_experts + eid
            is_res = 1 if (idx < len(resident_mask) and resident_mask[idx]) else 0
            h = float(heat[idx]) if idx < len(heat) else 0.0
            items.append((-is_res, -h, prior_rank[idx], layer, eid))

    items.sort()
    return [(layer, eid) for (_, _, _, layer, eid) in items]


def write_expert_profile(
    path: str | os.PathLike[str],
    n_layers: int,
    n_experts: int,
    ranked: Sequence[Tuple[int, int]],
    slots: int | None = None,
) -> Path:
    """Atomically write a Strata-compatible STRP expert profile file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")

    n_ranked = len(ranked)
    n_slots = n_ranked if slots is None else int(slots)
    rank_table = [-1] * (n_layers * n_experts)
    for r, (layer, eid) in enumerate(ranked):
        if 0 <= layer < n_layers and 0 <= eid < n_experts:
            rank_table[layer * n_experts + eid] = r

    with open(tmp, "wb") as f:
        f.write(struct.pack(STRP_HEADER_FMT, STRP_MAGIC, STRP_VERSION, n_layers, n_experts, n_slots, n_ranked))
        for layer, eid in ranked:
            f.write(struct.pack("<2H", layer, eid))
        f.write(struct.pack(f"<{len(rank_table)}i", *rank_table))

    os.replace(tmp, dst)
    return dst


def read_expert_profile(
    path: str | os.PathLike[str],
    n_layers: int,
    n_experts: int,
) -> Tuple[List[Tuple[int, int]], int]:
    """Read a STRP expert profile and return `(ranked_pairs, slots)`."""
    src = Path(path)
    with open(src, "rb") as f:
        hdr_size = struct.calcsize(STRP_HEADER_FMT)
        hdr = f.read(hdr_size)
        if len(hdr) != hdr_size:
            raise ValueError(f"Truncated STRP header in {src}")
        magic, ver, nl, ne, slots, n_ranked = struct.unpack(STRP_HEADER_FMT, hdr)
        if magic != STRP_MAGIC or ver != STRP_VERSION:
            raise ValueError(f"Invalid STRP profile {src}: magic={magic!r}, version={ver}")
        if nl != n_layers or ne != n_experts:
            raise ValueError(
                f"STRP geometry ({nl}x{ne}) does not match model ({n_layers}x{n_experts})"
            )
        pair_bytes = f.read(n_ranked * 4)
        if len(pair_bytes) != n_ranked * 4:
            raise ValueError(f"Truncated STRP pair table in {src}")
        ranked = [
            struct.unpack_from("<2H", pair_bytes, i * 4)
            for i in range(n_ranked)
        ]
    return ranked, slots

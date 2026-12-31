"""Tier 2 (NVMe/Disk STRK pack) and Tier 1 (Host Pinned RAM) expert storage.

Mirrors Strata's `FileExpertSource` + resident RAM complement:
- On a 64 GB DDR5 + 24 GB RTX 4090D workstation (like Qwen3.8-Flash-Next IQ2_XS),
  all experts fit in Tier 1 Pinned Host RAM (`ram_capacity=None` -> full resident
  complement) with zero runtime disk spills.
- Setting a smaller `ram_capacity` enables full 3-tier teaching mode:
  Tier 0 (VRAM ExpertCache) -> Tier 1 (Host Pinned RAM LRU) -> Tier 2 (NVMe STRK mmap).
"""

from __future__ import annotations

import mmap
import os
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

if TYPE_CHECKING:
    from strata_edu.storage.native_experts import NativeLayout

from strata_edu.quant.q4 import ExpertBlobLayout

STRK_MAGIC = b"STRK"
STRK_VERSION = 1
STRK_HEADER_FMT = "<4s7I"  # magic, version, n_layers, n_experts, hidden_dim, inter_dim, group_size, slot_stride
STRK_HEADER_SIZE = struct.calcsize(STRK_HEADER_FMT)


def write_expert_pack(
    path: str | os.PathLike[str],
    n_layers: int,
    n_experts: int,
    layout: ExpertBlobLayout,
    experts: Dict[Tuple[int, int], torch.Tensor],
) -> Path:
    """Serialize all (layer, expert) Q4 blobs into a flat STRK binary pack file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")

    header = struct.pack(
        STRK_HEADER_FMT,
        STRK_MAGIC,
        STRK_VERSION,
        n_layers,
        n_experts,
        layout.hidden_dim,
        layout.inter_dim,
        layout.group_size,
        layout.slot_stride,
    )
    with open(tmp, "wb") as f:
        f.write(header)
        for layer in range(n_layers):
            for eid in range(n_experts):
                blob = experts[(layer, eid)].detach().to(device="cpu", dtype=torch.uint8).contiguous()
                if blob.numel() != layout.slot_stride:
                    raise ValueError(
                        f"Blob ({layer}, {eid}) has {blob.numel()} bytes, expected {layout.slot_stride}"
                    )
                f.write(blob.numpy().tobytes())
    os.replace(tmp, dst)
    return dst


@dataclass
class ExpertStoreStats:
    ram_hits: int = 0
    disk_reads: int = 0
    disk_bytes_read: int = 0


class ExpertStore:
    """Two lower tiers of Strata's expert hierarchy: Tier 1 Pinned Host RAM + Tier 2 NVMe STRK pack."""

    def __init__(
        self,
        n_layers: int,
        n_experts: int,
        layout: ExpertBlobLayout | NativeLayout,
        pack_path: Optional[str | os.PathLike[str]] = None,
        in_memory_experts: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        ram_capacity: Optional[int] = None,
        pin_memory: bool = True,
    ):
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.layout = layout
        self.total_experts = n_layers * n_experts
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.stats = ExpertStoreStats()

        self._pack_path: Optional[Path] = Path(pack_path) if pack_path is not None else None
        self._file = None
        self._mm: Optional[mmap.mmap] = None

        if self._pack_path is not None:
            if not isinstance(layout, ExpertBlobLayout):
                raise ValueError("STRK requires Q4 layout")
            self._open_pack(self._pack_path)

        # Tier 1 Host RAM cache:
        # If `ram_capacity` is None or >= total_experts, all experts reside in Host RAM.
        # Otherwise, Tier 1 acts as an LRU cache backed by Tier 2 STRK disk pack.
        self.ram_capacity = (
            self.total_experts if ram_capacity is None else max(1, min(int(ram_capacity), self.total_experts))
        )
        self._ram_lru: OrderedDict[Tuple[int, int], torch.Tensor] = OrderedDict()

        if in_memory_experts is not None:
            if self.ram_capacity < self.total_experts and self._pack_path is None:
                raise ValueError("Partial ram_capacity requires a disk `pack_path` backing store.")
            for key, blob in in_memory_experts.items():
                if len(self._ram_lru) < self.ram_capacity:
                    self._put_ram(key, blob)
        elif self._pack_path is not None and self.ram_capacity == self.total_experts:
            # Eagerly preload all experts into Host Pinned RAM (like Qwen3.8 on 64 GB DDR5)
            for layer in range(n_layers):
                for eid in range(n_experts):
                    self._put_ram((layer, eid), self._read_from_disk(layer, eid))

    def _open_pack(self, path: Path) -> None:
        self._file = open(path, "rb")
        header_bytes = self._file.read(STRK_HEADER_SIZE)
        if len(header_bytes) != STRK_HEADER_SIZE:
            raise ValueError(f"Truncated STRK header in {path}")
        magic, ver, nl, ne, h, inter, gs, stride = struct.unpack(STRK_HEADER_FMT, header_bytes)
        if magic != STRK_MAGIC or ver != STRK_VERSION:
            raise ValueError(f"Invalid STRK file {path}: magic={magic!r}, version={ver}")
        if (nl, ne, h, inter, gs, stride) != (
            self.n_layers,
            self.n_experts,
            self.layout.hidden_dim,
            self.layout.inter_dim,
            self.layout.group_size,
            self.layout.slot_stride,
        ):
            raise ValueError(f"STRK geometry mismatch in {path}")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

    @classmethod
    def from_pack(
        cls,
        pack_path: str | os.PathLike[str],
        ram_capacity: Optional[int] = None,
        pin_memory: bool = True,
    ) -> "ExpertStore":
        path = Path(pack_path)
        with open(path, "rb") as f:
            magic, ver, nl, ne, h, inter, gs, stride = struct.unpack(STRK_HEADER_FMT, f.read(STRK_HEADER_SIZE))
        if magic != STRK_MAGIC or ver != STRK_VERSION:
            raise ValueError(f"Invalid STRK file {path}")
        layout = ExpertBlobLayout.create(h, inter, gs)
        if layout.slot_stride != stride:
            raise ValueError(f"STRK stride {stride} != layout stride {layout.slot_stride}")
        return cls(
            n_layers=nl,
            n_experts=ne,
            layout=layout,
            pack_path=path,
            ram_capacity=ram_capacity,
            pin_memory=pin_memory,
        )

    def _alloc_host_blob(self, src: torch.Tensor) -> torch.Tensor:
        t = torch.empty(self.layout.slot_stride, dtype=torch.uint8, pin_memory=self.pin_memory)
        t.copy_(src.detach().to(device="cpu", dtype=torch.uint8))
        return t

    def _put_ram(self, key: Tuple[int, int], blob: torch.Tensor) -> torch.Tensor:
        if key in self._ram_lru:
            self._ram_lru.move_to_end(key)
            return self._ram_lru[key]
        if len(self._ram_lru) >= self.ram_capacity:
            self._ram_lru.popitem(last=False)
        pinned_blob = self._alloc_host_blob(blob)
        self._ram_lru[key] = pinned_blob
        return pinned_blob

    def _read_from_disk(self, layer: int, expert: int) -> torch.Tensor:
        if self._mm is None:
            raise KeyError(f"Expert ({layer}, {expert}) not in RAM and no disk pack attached")
        idx = layer * self.n_experts + expert
        offset = STRK_HEADER_SIZE + idx * self.layout.slot_stride
        raw = self._mm[offset : offset + self.layout.slot_stride]
        self.stats.disk_reads += 1
        self.stats.disk_bytes_read += self.layout.slot_stride
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)

    def is_in_ram(self, layer: int, expert: int) -> bool:
        return (layer, expert) in self._ram_lru

    @property
    def ram_resident_count(self) -> int:
        return len(self._ram_lru)

    def get_blob(self, layer: int, expert: int) -> torch.Tensor:
        """Fetch an expert blob from Tier 1 Pinned RAM (falling back to Tier 2 NVMe pack on miss)."""
        key = (layer, expert)
        blob = self._ram_lru.get(key)
        if blob is not None:
            self.stats.ram_hits += 1
            self._ram_lru.move_to_end(key)
            return blob
        disk_blob = self._read_from_disk(layer, expert)
        return self._put_ram(key, disk_blob)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "ExpertStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

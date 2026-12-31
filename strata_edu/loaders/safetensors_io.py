"""Zero-dependency Safetensors v1 reader & writer (supports single-file & sharded HF checkpoints).

Uses mmap random access so large MoE checkpoints (e.g. Qwen3-30B-A3B, Qwen1.5-MoE-A2.7B,
OLMoE-1B-7B) can be streamed layer-by-layer into Strata's Q4_0 `STRK` pack without
loading all FP16/BF16 experts into RAM at once.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

_ST_DTYPE_TO_TORCH: Dict[str, Tuple[torch.dtype, int]] = {
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "F64": (torch.float64, 8),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "I16": (torch.int16, 2),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}

_TORCH_TO_ST_DTYPE: Dict[torch.dtype, str] = {v[0]: k for k, v in _ST_DTYPE_TO_TORCH.items()}


def save_safetensors(path: str | os.PathLike[str], tensors: Dict[str, torch.Tensor]) -> Path:
    """Write a dict of CPU tensors to a standard HuggingFace `.safetensors` file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")

    header: Dict[str, object] = {}
    ordered: List[Tuple[str, bytes]] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().to("cpu").contiguous()
        st_dtype = _TORCH_TO_ST_DTYPE.get(t.dtype)
        if st_dtype is None:
            raise ValueError(f"Unsupported tensor dtype {t.dtype} for safetensors: {name}")
        raw = bytes(t.view(torch.uint8).numpy().tobytes())
        nbytes = len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        ordered.append((name, raw))
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, raw in ordered:
            f.write(raw)
    os.replace(tmp, dst)
    return dst


class SafetensorsFile:
    """Single mmap-backed `.safetensors` file reader."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack_from("<Q", self._mm, 0)[0]
        self._data_start = 8 + hdr_len
        raw_hdr = json.loads(self._mm[8 : 8 + hdr_len].decode("utf-8"))
        self.meta: Dict[str, dict] = {
            k: v for k, v in raw_hdr.items() if k != "__metadata__"
        }

    def keys(self) -> Iterable[str]:
        return self.meta.keys()

    def has_tensor(self, name: str) -> bool:
        return name in self.meta

    def get_tensor(self, name: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        info = self.meta[name]
        st_dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        torch_dtype, elem_size = _ST_DTYPE_TO_TORCH[st_dtype]
        raw = self._mm[self._data_start + start : self._data_start + end]
        # Copy out of mmap slice so the tensor stays valid after file close
        u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        t = u8.view(torch_dtype).reshape(shape)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class ShardedSafetensorsReader:
    """Unified reader for either single `model.safetensors` or sharded `model.safetensors.index.json`."""

    def __init__(self, model_dir: str | os.PathLike[str]):
        self.model_dir = Path(model_dir)
        self._files: Dict[str, SafetensorsFile] = {}
        self._weight_map: Dict[str, str] = {}

        index_file = self.model_dir / "model.safetensors.index.json"
        single_file = self.model_dir / "model.safetensors"
        if index_file.exists():
            index = json.loads(index_file.read_text(encoding="utf-8"))
            self._weight_map = dict(index["weight_map"])
        elif single_file.exists():
            sf = SafetensorsFile(single_file)
            self._files[single_file.name] = sf
            for k in sf.keys():
                self._weight_map[k] = single_file.name
        else:
            st_files = sorted(self.model_dir.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
            for p in st_files:
                sf = SafetensorsFile(p)
                self._files[p.name] = sf
                for k in sf.keys():
                    self._weight_map[k] = p.name

    def _open_shard(self, filename: str) -> SafetensorsFile:
        sf = self._files.get(filename)
        if sf is None:
            sf = SafetensorsFile(self.model_dir / filename)
            self._files[filename] = sf
        return sf

    def keys(self) -> Iterable[str]:
        return self._weight_map.keys()

    def has_tensor(self, name: str) -> bool:
        return name in self._weight_map

    def get_tensor(self, name: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        shard_name = self._weight_map[name]
        return self._open_shard(shard_name).get_tensor(name, dtype=dtype)

    def close(self) -> None:
        for sf in self._files.values():
            sf.close()
        self._files.clear()

    def __enter__(self) -> "ShardedSafetensorsReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

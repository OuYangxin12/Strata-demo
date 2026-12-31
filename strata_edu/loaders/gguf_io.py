"""Standalone GGUF v3 reader, writer, and dequantizer (supports Qwen3.8-Flash-Next GGUF).

Features:
- Pure Python + NumPy GGUF v3 parser (zero `gguf-py` / `ggml` dependency).
- Supports single-file and multi-shard GGUF files (e.g., `*-00001-of-00002.gguf`).
- Built-in dequantizers for F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K,
  Q5_K, Q6_K, and Q2_0 (Strata's 2-bit format).
- Automatically delegates IQ-grid formats (`IQ2_XS`, `IQ3_XXS`, `IQ4_XS`, `IQ4_NL`, etc.)
  to Strata's `strata_quants.py` if `STRATA_TOOLS_DIR` or sibling `../Strata/terminal/tools`
  is available on disk!
"""

from __future__ import annotations

import dataclasses
import importlib
import mmap
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian

GGML_TYPES: Dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
    42: "Q2_0",
}
GGML_NAME_TO_ID: Dict[str, int] = {v: k for k, v in GGML_TYPES.items()}

# (elements_per_block, bytes_per_block)
BLOCK_GEOMETRY: Dict[str, Tuple[int, int]] = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8),
    "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176),
    "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56), "Q2_0": (64, 18),
}

GGUF_META_TYPES: Dict[int, Tuple[str, Optional[int]]] = {
    0: ("u8", 1), 1: ("i8", 1), 2: ("u16", 2), 3: ("i16", 2), 4: ("u32", 4), 5: ("i32", 4),
    6: ("f32", 4), 7: ("bool", 1), 8: ("string", None), 9: ("array", None),
    10: ("u64", 8), 11: ("i64", 8), 12: ("f64", 8),
}
_META_FMT = {
    "u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i",
    "f32": "f", "bool": "?", "u64": "Q", "i64": "q", "f64": "d",
}


@dataclasses.dataclass
class GGUFTensorInfo:
    name: str
    gguf_shape: List[int]  # ggml order: [ne0 (contiguous), ne1, ne2, ...]
    type_id: int
    type_name: str
    offset: int

    @property
    def torch_shape(self) -> Tuple[int, ...]:
        """Row-major PyTorch/NumPy shape: reverse of ggml `[ne0, ne1, ...]`."""
        return tuple(reversed(self.gguf_shape))

    @property
    def elements(self) -> int:
        n = 1
        for d in self.gguf_shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        geom = BLOCK_GEOMETRY.get(self.type_name)
        if geom is None:
            raise ValueError(f"Unsupported GGUF quant type {self.type_name!r} for {self.name}")
        blk_e, blk_b = geom
        if self.elements % blk_e != 0:
            raise ValueError(f"Tensor {self.name} elements={self.elements} not divisible by block={blk_e}")
        return (self.elements // blk_e) * blk_b


# ------------------------------------------------------------------
# Dequantization kernels (NumPy float32) + optional Strata IQ hook
# ------------------------------------------------------------------
def _f16_col(b: np.ndarray, offset: int) -> np.ndarray:
    return np.ascontiguousarray(b[:, offset : offset + 2]).view(np.float16).astype(np.float32)


def _nib_ggml(qs: np.ndarray) -> np.ndarray:
    return np.concatenate([qs & 0x0F, qs >> 4], axis=1)


def _scale_min_k4(sc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = sc.shape[0]
    d, m, md = sc[:, 0:4], sc[:, 4:8], sc[:, 8:12]
    s = np.concatenate([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], axis=1)
    mn = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=1)
    return s.reshape(n, 8), mn.reshape(n, 8)


def strata_quant_tables():
    candidates: List[Path] = []
    env_dir = os.environ.get("STRATA_TOOLS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    # Auto-detect sibling `../Strata/terminal/tools` next to `Strata-demo`
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root.parent / "Strata" / "terminal" / "tools")

    for cand in candidates:
        if (cand / "strata_quants.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            return importlib.import_module("strata_quants")
    return None


def _try_strata_quants_dequant(raw_u8: np.ndarray, type_name: str) -> Optional[np.ndarray]:
    """Optional bridge to Strata's `strata_quants.py` for exotic IQ2_XS/IQ3_XXS/IQ4_XS grids."""
    mod = strata_quant_tables()
    return None if mod is None else mod.dequantize(raw_u8, type_name).astype(np.float32, copy=False)


def dequantize_ggml(raw_bytes: bytes | bytearray | memoryview, type_name: str, shape: Tuple[int, ...]) -> torch.Tensor:
    """Dequantize raw GGML tensor bytes into a float32 PyTorch tensor of `shape`."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if type_name == "F32":
        return torch.from_numpy(arr.view(np.float32).reshape(shape).copy())
    if type_name == "F16":
        return torch.from_numpy(arr.view(np.float16).astype(np.float32).reshape(shape))
    if type_name == "BF16":
        u32 = arr.view("<u2").astype(np.uint32) << 16
        return torch.from_numpy(u32.view(np.float32).reshape(shape).copy())
    if type_name == "F64":
        return torch.from_numpy(arr.view(np.float64).astype(np.float32).reshape(shape))

    blk_e, blk_b = BLOCK_GEOMETRY[type_name]
    b = arr.reshape(-1, blk_b)
    n = b.shape[0]

    if type_name == "Q4_0":
        d = _f16_col(b, 0)
        q = _nib_ggml(b[:, 2:]).astype(np.int8) - np.int8(8)
        out = d * q.astype(np.float32)
    elif type_name == "Q4_1":
        d, m = _f16_col(b, 0), _f16_col(b, 2)
        out = d * _nib_ggml(b[:, 4:]).astype(np.float32) + m
    elif type_name == "Q5_0":
        d = _f16_col(b, 0)
        qh = np.ascontiguousarray(b[:, 2:6]).view("<u4")
        hi = (((qh >> np.arange(32, dtype=np.uint32)) & np.uint32(1)).astype(np.uint8)) << np.uint8(4)
        q = (_nib_ggml(b[:, 6:]) | hi).astype(np.int8) - np.int8(16)
        out = d * q.astype(np.float32)
    elif type_name == "Q8_0":
        d = _f16_col(b, 0)
        out = np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(np.float32) * d
    elif type_name == "Q2_0":
        # Strata's Q2_0: 64 values per 18-byte block = fp16 scale (2B) + 16 bytes of 2-bit codes
        d = _f16_col(b, 0)
        qs = b[:, 2:18]
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4)
        q = ((qs[:, :, None] >> shifts) & np.uint8(3)).reshape(n, 64).astype(np.float32) - 1.0
        out = d * q
    elif type_name == "Q2_K":
        scales, qs = b[:, :16], b[:, 16:80]
        d, dmin = _f16_col(b, 80), _f16_col(b, 82)
        dl = (d * (scales & 0x0F).astype(np.float32)).reshape(n, 16, 1)
        ml = (dmin * (scales >> 4).astype(np.float32)).reshape(n, 16, 1)
        q = (qs.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(3)
        out = (dl * q.reshape(n, 16, 16).astype(np.float32) - ml).reshape(n, 256)
    elif type_name == "Q3_K":
        hmask, qs, sc = b[:, :32], b[:, 32:96], b[:, 96:108]
        d = _f16_col(b, 108)
        lo = (sc[:, :8].reshape(n, 1, 8) >> np.array([0, 4], dtype=np.uint8).reshape(1, 2, 1)).reshape(n, 16)
        hi = (sc[:, 8:].reshape(n, 1, 4) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 4, 1)).reshape(n, 16)
        s = ((lo & np.uint8(0x0F)) | ((hi & np.uint8(3)) << np.uint8(4))).astype(np.int8) - np.int8(32)
        dl = (d * s.astype(np.float32)).reshape(n, 16, 1)
        ql = (qs.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)).reshape(n, 16, 16) & np.uint8(3)
        qh = ((hmask.reshape(n, 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)).reshape(n, 16, 16) & np.uint8(1)) ^ np.uint8(1)
        out = (dl * (ql.astype(np.int8) - (qh << np.uint8(2)).astype(np.int8)).astype(np.float32)).reshape(n, 256)
    elif type_name == "Q4_K":
        d, dmin = _f16_col(b, 0), _f16_col(b, 2)
        s, m = _scale_min_k4(b[:, 4:16])
        dd = (d * s.astype(np.float32)).reshape(n, 8, 1)
        dm = (dmin * m.astype(np.float32)).reshape(n, 8, 1)
        q = ((b[:, 16:].reshape(n, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, 8, 32)
        out = (dd * q.astype(np.float32) - dm).reshape(n, 256)
    elif type_name == "Q5_K":
        d, dmin = _f16_col(b, 0), _f16_col(b, 2)
        s, m = _scale_min_k4(b[:, 4:16])
        dd = (d * s.astype(np.float32)).reshape(n, 8, 1)
        dm = (dmin * m.astype(np.float32)).reshape(n, 8, 1)
        qh, qs = b[:, 16:48], b[:, 48:]
        ql = ((qs.reshape(n, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, 8, 32)
        hb = ((qh.reshape(n, 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)) & np.uint8(1)).reshape(n, 8, 32)
        out = (dd * (ql | (hb << np.uint8(4))).astype(np.float32) - dm).reshape(n, 256)
    elif type_name == "Q6_K":
        ql, qh, sc, d = b[:, :128], b[:, 128:192], b[:, 192:208], _f16_col(b, 208)
        dl = (d * np.ascontiguousarray(sc).view(np.int8).astype(np.float32)).reshape(n, 16, 1)
        lo = ((ql.reshape(n, 2, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, 8, 32)
        hi = ((qh.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(3)).reshape(n, 8, 32)
        q = (lo | (hi << np.uint8(4))).astype(np.int8) - np.int8(32)
        out = (dl * q.reshape(n, 16, 16).astype(np.float32)).reshape(n, 256)
    else:
        delegated = _try_strata_quants_dequant(arr.reshape(shape[:-1] + (-1,)), type_name)
        if delegated is None:
            raise NotImplementedError(
                f"GGUF quant type {type_name!r} requires Strata's IQ grid tables. "
                "Set STRATA_TOOLS_DIR=/path/to/Strata/terminal/tools (or place Strata beside Strata-demo)."
            )
        out = delegated

    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32).reshape(shape))


def quantize_ggml_q4_0(tensor: torch.Tensor) -> bytes:
    """Encode a float tensor (last dim multiple of 32) into standard GGML Q4_0 blocks (18 B / 32 elems)."""
    arr = tensor.detach().to("cpu", dtype=torch.float32).numpy().reshape(-1, 32)
    max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
    # Use -8..7 symmetric scale
    d = np.where(max_abs > 0, max_abs / 7.0, 0.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(arr * inv_d) + 8.0, 0, 15).astype(np.uint8)
    # ggml Q4_0 order: low nibbles are elems 0..15, high nibbles are elems 16..31
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    d_bytes = np.ascontiguousarray(d).view(np.uint8).reshape(-1, 2)
    return np.concatenate([d_bytes, packed], axis=1).tobytes()


# ------------------------------------------------------------------
# GGUF v3 Reader (single-file & sharded)
# ------------------------------------------------------------------
class GGUFReader:
    """mmap-backed GGUF v3 file reader."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.metadata: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        self.version = 0
        self.alignment = 32
        self._fh = open(self.path, "rb")
        self._size = os.fstat(self._fh.fileno()).st_size
        self._pos = 0
        self._parse_header(self._fh)
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    def _read(self, fh, n: int) -> bytes:
        raw = fh.read(n)
        if len(raw) != n:
            raise ValueError(f"{self.path.name}: unexpected EOF reading {n} bytes at {self._pos}")
        self._pos += n
        return raw

    def _unpack(self, fh, fmt: str) -> tuple:
        return struct.unpack(fmt, self._read(fh, struct.calcsize(fmt)))

    def _str(self, fh) -> str:
        (n,) = self._unpack(fh, "<Q")
        return self._read(fh, n).decode("utf-8", errors="replace")

    def _value(self, fh) -> Any:
        (t,) = self._unpack(fh, "<I")
        name, _ = GGUF_META_TYPES[t]
        if name == "string":
            return self._str(fh)
        if name == "array":
            et, count = self._unpack(fh, "<IQ")
            ename, _ = GGUF_META_TYPES[et]
            if ename == "string":
                return [self._str(fh) for _ in range(count)]
            return list(self._unpack(fh, f"<{count}{_META_FMT[ename]}"))
        return self._unpack(fh, f"<{_META_FMT[name]}")[0]

    def _parse_header(self, fh) -> None:
        (magic,) = self._unpack(fh, "<I")
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path.name}: not a GGUF file (magic={magic:#x})")
        self.version, n_tensors, n_kv = self._unpack(fh, "<IQQ")
        if self.version != 3:
            raise ValueError(f"{self.path.name}: expected GGUF v3, got v{self.version}")
        for _ in range(n_kv):
            k = self._str(fh)
            self.metadata[k] = self._value(fh)
        for _ in range(n_tensors):
            name = self._str(fh)
            (n_dims,) = self._unpack(fh, "<I")
            shape = list(self._unpack(fh, f"<{n_dims}Q"))
            type_id, offset = self._unpack(fh, "<IQ")
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                gguf_shape=shape,
                type_id=type_id,
                type_name=GGML_TYPES.get(type_id, f"type{type_id}"),
                offset=offset,
            )
        align = self.metadata.get("general.alignment")
        if isinstance(align, int) and align > 0:
            self.alignment = align
        self.data_start = ((self._pos + self.alignment - 1) // self.alignment) * self.alignment

    def read_tensor_f32(self, name: str) -> torch.Tensor:
        info = self.tensors[name]
        start = self.data_start + info.offset
        raw = self._mm[start : start + info.nbytes]
        return dequantize_ggml(raw, info.type_name, info.torch_shape)

    def read_3d_slice_f32(self, name: str, outer_idx: int) -> torch.Tensor:
        """Read a single slice `[outer_idx]` of a 3D GGUF tensor (e.g. one expert of `ffn_*_exps.weight`).

        Avoids dequantizing all 512 experts at once — crucial for loading 68 GB Qwen3.8 GGUF on 64 GB RAM!
        """
        info = self.tensors[name]
        if len(info.gguf_shape) != 3:
            raise ValueError(f"Expected 3D tensor for slice read, got {name} shape={info.gguf_shape}")
        n_outer = info.gguf_shape[2]
        if not (0 <= outer_idx < n_outer):
            raise IndexError(f"outer_idx={outer_idx} out of range [0, {n_outer}) for {name}")
        slice_bytes = info.nbytes // n_outer
        start = self.data_start + info.offset + outer_idx * slice_bytes
        raw = self._mm[start : start + slice_bytes]
        slice_shape = (info.gguf_shape[1], info.gguf_shape[0])
        return dequantize_ggml(raw, info.type_name, slice_shape)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class ShardedGGUFReader:
    """Opens a single GGUF or auto-discovers sibling shards `*-00001-of-0000N.gguf`."""

    _SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

    def __init__(self, paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]):
        if isinstance(paths, (str, os.PathLike)):
            p0 = Path(paths)
            m = self._SHARD_RE.match(p0.name)
            if m:
                prefix, _, total_s = m.groups()
                total = int(total_s)
                shard_paths = [p0.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
                resolved = [p for p in shard_paths if p.exists()]
            else:
                resolved = [p0]
        else:
            resolved = [Path(p) for p in paths]

        if not resolved:
            raise FileNotFoundError(f"No GGUF files found for {paths}")

        self.readers = [GGUFReader(p) for p in resolved]
        self.metadata: Dict[str, Any] = {}
        self._tensor_owner: Dict[str, GGUFReader] = {}
        for r in self.readers:
            for k, v in r.metadata.items():
                self.metadata.setdefault(k, v)
            for name in r.tensors:
                self._tensor_owner[name] = r

    def has_tensor(self, name: str) -> bool:
        return name in self._tensor_owner

    def tensor_info(self, name: str) -> GGUFTensorInfo:
        return self._tensor_owner[name].tensors[name]

    def read_tensor_f32(self, name: str) -> torch.Tensor:
        return self._tensor_owner[name].read_tensor_f32(name)

    def read_3d_slice_f32(self, name: str, outer_idx: int) -> torch.Tensor:
        return self._tensor_owner[name].read_3d_slice_f32(name, outer_idx)

    def close(self) -> None:
        for r in self.readers:
            r.close()

    def __enter__(self) -> "ShardedGGUFReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ------------------------------------------------------------------
# Minimal GGUF v3 Writer (for synthetic Qwen3.8 GGUF tests & tooling)
# ------------------------------------------------------------------
def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_meta_value(v: Any) -> bytes:
    if isinstance(v, bool):
        return struct.pack("<I?", 7, v)
    if isinstance(v, int):
        return struct.pack("<IQ", 10, v) if v >= 0 else struct.pack("<Iq", 11, v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    if isinstance(v, str):
        return struct.pack("<I", 8) + _pack_gguf_str(v)
    if isinstance(v, list):
        if not v or isinstance(v[0], str):
            body = b"".join(_pack_gguf_str(str(x)) for x in v)
            return struct.pack("<IIQ", 9, 8, len(v)) + body
        if isinstance(v[0], int):
            body = struct.pack(f"<{len(v)}i", *v)
            return struct.pack("<IIQ", 9, 5, len(v)) + body
        if isinstance(v[0], float):
            body = struct.pack(f"<{len(v)}f", *v)
            return struct.pack("<IIQ", 9, 6, len(v)) + body
    raise TypeError(f"Unsupported GGUF metadata value: {type(v)}")


def write_gguf(
    path: str | os.PathLike[str],
    metadata: Dict[str, Any],
    tensors: Dict[str, Tuple[torch.Tensor, str]],
    alignment: int = 32,
) -> Path:
    """Write a genuine binary GGUF v3 file.

    Args:
        tensors: dict mapping tensor_name -> `(tensor_in_torch_shape, type_name)`
                 where `type_name` is `"F32"`, `"F16"`, `"BF16"`, or `"Q4_0"`.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")

    meta = dict(metadata)
    meta.setdefault("general.alignment", alignment)

    encoded_blobs: List[Tuple[str, List[int], int, bytes]] = []
    for name, (tensor, type_name) in tensors.items():
        t = tensor.detach().to("cpu").contiguous()
        gguf_shape = list(reversed(t.shape))
        type_id = GGML_NAME_TO_ID[type_name]
        if type_name == "F32":
            raw = t.to(torch.float32).numpy().tobytes()
        elif type_name == "F16":
            raw = t.to(torch.float16).numpy().tobytes()
        elif type_name == "BF16":
            raw = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        elif type_name == "Q4_0":
            raw = quantize_ggml_q4_0(t)
        else:
            raise ValueError(f"write_gguf does not support encoding {type_name!r}")
        encoded_blobs.append((name, gguf_shape, type_id, raw))

    # Build header + tensor directory
    buf = bytearray()
    buf.extend(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(encoded_blobs), len(meta)))
    for k, v in meta.items():
        buf.extend(_pack_gguf_str(k))
        buf.extend(_pack_gguf_meta_value(v))

    # Compute aligned tensor offsets
    offset = 0
    offsets: List[int] = []
    for _, _, _, raw in encoded_blobs:
        offsets.append(offset)
        offset = ((offset + len(raw) + alignment - 1) // alignment) * alignment

    for (name, gguf_shape, type_id, _), off in zip(encoded_blobs, offsets):
        buf.extend(_pack_gguf_str(name))
        buf.extend(struct.pack("<I", len(gguf_shape)))
        buf.extend(struct.pack(f"<{len(gguf_shape)}Q", *gguf_shape))
        buf.extend(struct.pack("<IQ", type_id, off))

    # Pad header to alignment
    pad = ((len(buf) + alignment - 1) // alignment) * alignment - len(buf)
    buf.extend(b"\x00" * pad)

    with open(tmp, "wb") as f:
        f.write(buf)
        written = 0
        for (_, _, _, raw), off in zip(encoded_blobs, offsets):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(raw)
            written += len(raw)
    os.replace(tmp, dst)
    return dst

"""Read routed GGUF experts without converting or padding their quantized bytes."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from strata_edu.loaders.gguf_io import ShardedGGUFReader
from strata_edu.storage.expert_store import ExpertStore


@dataclass(frozen=True)
class NativeLayer:
    kind: str
    inter: int
    down_offset: int
    nbytes: int


@dataclass(frozen=True)
class NativeLayout:
    layers: tuple[NativeLayer, ...]
    slot_stride: int

    @classmethod
    def inspect(cls, reader, cfg):
        h, d, n = cfg.hidden_dim, cfg.moe_inter_dim, cfg.n_experts
        layers = []
        for layer in range(cfg.n_layers):
            gate, up, down = [reader.tensor_info(f"blk.{layer}.ffn_{role}_exps.weight")
                              for role in ("gate", "up", "down")]
            if (gate.type_name not in ("IQ2_S", "IQ2_XXS", "IQ1_M") or
                    up.type_name != gate.type_name or down.type_name != "Q2_0" or
                    gate.torch_shape != (n, d, h) or up.torch_shape != gate.torch_shape or
                    down.torch_shape != (n, h, d) or h % 256 or d % 64):
                raise ValueError(f"Unsupported native expert layout at layer {layer}: "
                                 f"{gate.type_name}/{up.type_name}/{down.type_name}, {h}x{d}")
            offset = (gate.nbytes + up.nbytes) // n
            layers.append(NativeLayer(gate.type_name, d, offset, offset + down.nbytes // n))
        return cls(tuple(layers), max(fmt.nbytes for fmt in layers))


class NativeExpertStore(ExpertStore):
    def __init__(self, path, cfg, layout, capacity, pin, reserve_bytes=0):
        super().__init__(cfg.n_layers, cfg.n_experts, layout, ram_capacity=capacity, pin_memory=pin)
        if reserve_bytes < 0:
            raise ValueError("RAM reserve must be nonnegative")
        self.reserve_limit = reserve_bytes
        self.reserve_used = 0
        self.reserve_hits = 0
        self.gpu_bypasses = 0
        self.prefetched = self.prefetch_ready = 0
        self._pool = None
        self._pending = {}
        self._reserve = OrderedDict()
        self.reader = ShardedGGUFReader(path)

    def is_in_ram(self, layer, expert):
        return super().is_in_ram(layer, expert) or (layer, expert) in self._reserve

    def prefetch(self, layer, chunk):
        """Stage only confirmed cold routes. LRU updates stay on the driver thread."""
        if len(chunk) < 3:
            return
        for eid in chunk[len(chunk) // 2:]:
            key = (layer, eid)
            if len(self._pending) >= 4:
                break
            if key in self._pending or key in self._ram_lru or key in self._reserve:
                continue
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gguf-prefetch")
            self._pending[key] = self._pool.submit(self._load_mapped, layer, eid, concurrent=True)

    def take_for_gpu(self, layer, expert):
        """Transfer ownership to a resident GPU slot without polluting the host LRUs."""
        self.gpu_bypasses += 1
        key = (layer, expert)
        blob = self._ram_lru.pop(key, None)
        if blob is None:
            blob = self._reserve.pop(key, None)
            if blob is None:
                return self._read_from_disk(layer, expert)
            self.reserve_used -= blob.numel()
            self.reserve_hits += 1
            blob = self._alloc_host_blob(blob)
        self.stats.ram_hits += 1
        return blob

    def get_blob(self, layer, expert):
        key = (layer, expert)
        if not self.reserve_limit or key in self._ram_lru:
            return super().get_blob(layer, expert)
        blob = self._reserve.pop(key, None)
        if blob is None:
            blob = self._read_from_disk(layer, expert)
        else:
            self.reserve_used -= blob.numel()
            self.reserve_hits += 1
            self.stats.ram_hits += 1
        if len(self._ram_lru) >= self.ram_capacity:
            old_key, old = self._ram_lru.popitem(last=False)
            if old.numel() <= self.reserve_limit:
                while self.reserve_used + old.numel() > self.reserve_limit:
                    _, victim = self._reserve.popitem(last=False)
                    self.reserve_used -= victim.numel()
                # Keep the secondary tier pageable even when the hot tier is pinned.
                if old.is_pinned():
                    old = torch.empty_like(old, pin_memory=False).copy_(old)
                self._reserve[old_key] = old
                self.reserve_used += old.numel()
        return self._put_ram(key, blob)

    def reserve_stats(self):
        return dict(prefetched=self.prefetched, prefetch_ready=self.prefetch_ready,
                    gpu_bypasses=self.gpu_bypasses, reserve_limit_bytes=self.reserve_limit, reserve_used_bytes=self.reserve_used,
                    reserve_experts=len(self._reserve), reserve_hits=self.reserve_hits)


    def _read_from_disk(self, layer, expert):
        future = self._pending.pop((layer, expert), None)
        if future is None:
            blob = self._load_mapped(layer, expert, concurrent=bool(self._pending))
        else:
            self.prefetch_ready += int(future.done())
            blob = future.result()
            self.prefetched += 1
        self.stats.disk_reads += 1
        self.stats.disk_bytes_read += blob.numel()
        return blob

    def _load_mapped(self, layer, expert, *, concurrent=False):
        if not 0 <= layer < self.n_layers or not 0 <= expert < self.n_experts:
            raise IndexError(f"Invalid expert {layer}/{expert}")
        fmt = self.layout.layers[layer]
        # Copy each mapped slice straight into its final host allocation.
        # No mmap slice bytes, concatenation buffer or second pinning copy.
        blob = torch.empty(fmt.nbytes, dtype=torch.uint8, pin_memory=self.pin_memory)
        dst = blob.numpy() if concurrent else memoryview(blob.numpy())
        offset = 0
        for role in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            owner = self.reader._tensor_owner[name]
            info = owner.tensors[name]
            size = info.nbytes // self.n_experts
            start = owner.data_start + info.offset + expert * size
            if start + size > len(owner._mm):
                raise EOFError(f"Truncated GGUF expert {layer}/{expert}")
            if concurrent:
                # NumPy releases the GIL while the other thread reads its slices.
                src = np.frombuffer(owner._mm, dtype=np.uint8, count=size, offset=start)
                np.copyto(dst[offset:offset + size], src)
            else:
                dst[offset:offset + size] = memoryview(owner._mm)[start:start + size]
            offset += size
        if offset != fmt.nbytes:
            raise EOFError(f"Truncated GGUF expert {layer}/{expert}")
        return blob

    def _alloc_host_blob(self, src):
        return src.pin_memory() if self.pin_memory and not src.is_pinned() else src

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._pending.clear()
        self._reserve.clear()
        self._ram_lru.clear()
        self.reserve_used = 0
        self.reader.close()
        super().close()

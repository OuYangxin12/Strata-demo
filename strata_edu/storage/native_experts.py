"""Read routed GGUF experts without converting or padding their quantized bytes."""
from dataclasses import dataclass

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
    def __init__(self, path, cfg, layout, capacity, pin):
        super().__init__(cfg.n_layers, cfg.n_experts, layout, ram_capacity=capacity, pin_memory=pin)
        self.reader = ShardedGGUFReader(path)

    def _read_from_disk(self, layer, expert):
        if not 0 <= layer < self.n_layers or not 0 <= expert < self.n_experts:
            raise IndexError(f"Invalid expert {layer}/{expert}")
        fmt = self.layout.layers[layer]
        raw = bytearray()
        for role in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            owner = self.reader._tensor_owner[name]
            info = owner.tensors[name]
            size = info.nbytes // self.n_experts
            start = owner.data_start + info.offset + expert * size
            raw.extend(owner._mm[start:start + size])
        if len(raw) != fmt.nbytes:
            raise EOFError(f"Truncated GGUF expert {layer}/{expert}")
        self.stats.disk_reads += 1
        self.stats.disk_bytes_read += len(raw)
        return torch.frombuffer(raw, dtype=torch.uint8)

    def _alloc_host_blob(self, src):
        return src.pin_memory() if self.pin_memory else src

    def close(self):
        self.reader.close()
        super().close()

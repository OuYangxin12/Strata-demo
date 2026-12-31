"""Group-wise INT4 (Q4_0) quantization and fixed-stride ExpertBlob layout.

Teaching notes:
- In Strata, every routed MoE expert is serialized into a single fixed-stride
  byte blob so that NVMe pack files (Tier 2), Host Pinned RAM (Tier 1), GPU
  VRAM ExpertCache slots (Tier 0), and PCIe staging buffers all share the
  exact same binary layout with zero format conversion.
- Here we implement clean symmetric Group-32 INT4 quantization:
    * Each group of G=32 floats shares one float16 scale = max(|w|) / 7.
    * Quantized values in [-7, 7] are offset by +8 into [1, 15] (4-bit nibble).
    * Two adjacent values (2*j, 2*j+1) are packed into one uint8 byte:
          byte = low_nibble | (high_nibble << 4)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

DEFAULT_GROUP_SIZE = 32
SECTION_ALIGN = 16
SLOT_ALIGN = 256


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


@dataclass(frozen=True)
class Q4Matrix:
    """Group-wise INT4 quantized 2D weight matrix [out_features, in_features]."""

    qweight: torch.Tensor  # uint8  [out_features, in_features // 2]
    scales: torch.Tensor   # float16 [out_features, in_features // group_size]
    out_features: int
    in_features: int
    group_size: int = DEFAULT_GROUP_SIZE


def quantize_q4_0(weight: torch.Tensor, group_size: int = DEFAULT_GROUP_SIZE) -> Q4Matrix:
    """Quantize a 2D float weight [out_features, in_features] to Group-wise INT4."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by group_size ({group_size})")
    if group_size % 2 != 0:
        raise ValueError(f"group_size ({group_size}) must be even")

    w = weight.detach().to(torch.float32)
    n_groups = in_features // group_size
    w_grouped = w.view(out_features, n_groups, group_size)

    # Symmetric per-group scale in float16
    max_abs = w_grouped.abs().amax(dim=-1, keepdim=True)
    scales_f32 = torch.where(max_abs > 0, max_abs / 7.0, torch.ones_like(max_abs))
    scales_f16 = scales_f32.to(torch.float16).squeeze(-1).contiguous()
    # Re-cast scales back to f32 so quantization uses exact stored float16 scale
    inv_scale = 1.0 / scales_f16.to(torch.float32).unsqueeze(-1)

    q_signed = torch.round(w_grouped * inv_scale).clamp(-7.0, 7.0).to(torch.int16)
    q_unsigned = (q_signed + 8).to(torch.uint8).view(out_features, in_features)

    low = q_unsigned[:, 0::2]
    high = q_unsigned[:, 1::2]
    packed = (low | (high << 4)).contiguous()

    return Q4Matrix(
        qweight=packed,
        scales=scales_f16,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
    )


def dequantize_q4_0(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed uint8 [O, I//2] + float16 scales [O, I//G] to float [O, I]."""
    out_features, half_in = qweight.shape
    in_features = half_in * 2
    n_groups = in_features // group_size

    low = (qweight & 0x0F).to(torch.int16) - 8
    high = ((qweight >> 4) & 0x0F).to(torch.int16) - 8
    # Interleave low (even) and high (odd) nibbles back to [O, I]
    unpacked = torch.stack((low, high), dim=-1).reshape(out_features, n_groups, group_size)
    w = unpacked.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)
    return w.reshape(out_features, in_features).to(dtype)


@dataclass(frozen=True)
class ExpertBlobLayout:
    """Byte offsets of a single SwiGLU MoE expert (gate, up, down) inside a flat uint8 blob.

    Every sub-tensor is 16-byte aligned for clean coalesced GPU/CPU loads,
    and `slot_stride` is 256-byte aligned (mirroring Strata's `ExpertCache::slot_stride`).
    """

    hidden_dim: int
    inter_dim: int
    group_size: int

    gate_q_off: int
    gate_q_bytes: int
    gate_s_off: int
    gate_s_bytes: int

    up_q_off: int
    up_q_bytes: int
    up_s_off: int
    up_s_bytes: int

    down_q_off: int
    down_q_bytes: int
    down_s_off: int
    down_s_bytes: int

    raw_bytes: int
    slot_stride: int

    @classmethod
    def create(cls, hidden_dim: int, inter_dim: int, group_size: int = DEFAULT_GROUP_SIZE) -> "ExpertBlobLayout":
        if hidden_dim % group_size != 0 or inter_dim % group_size != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) and inter_dim ({inter_dim}) must be divisible by group_size ({group_size})"
            )

        cursor = 0
        # W_gate: [inter_dim, hidden_dim]
        gate_q_off = cursor
        gate_q_bytes = inter_dim * (hidden_dim // 2)
        cursor = _align_up(cursor + gate_q_bytes, SECTION_ALIGN)

        gate_s_off = cursor
        gate_s_bytes = inter_dim * (hidden_dim // group_size) * 2  # float16
        cursor = _align_up(cursor + gate_s_bytes, SECTION_ALIGN)

        # W_up: [inter_dim, hidden_dim]
        up_q_off = cursor
        up_q_bytes = inter_dim * (hidden_dim // 2)
        cursor = _align_up(cursor + up_q_bytes, SECTION_ALIGN)

        up_s_off = cursor
        up_s_bytes = inter_dim * (hidden_dim // group_size) * 2
        cursor = _align_up(cursor + up_s_bytes, SECTION_ALIGN)

        # W_down: [hidden_dim, inter_dim]
        down_q_off = cursor
        down_q_bytes = hidden_dim * (inter_dim // 2)
        cursor = _align_up(cursor + down_q_bytes, SECTION_ALIGN)

        down_s_off = cursor
        down_s_bytes = hidden_dim * (inter_dim // group_size) * 2
        cursor = _align_up(cursor + down_s_bytes, SECTION_ALIGN)

        raw_bytes = cursor
        slot_stride = _align_up(raw_bytes, SLOT_ALIGN)

        return cls(
            hidden_dim=hidden_dim,
            inter_dim=inter_dim,
            group_size=group_size,
            gate_q_off=gate_q_off,
            gate_q_bytes=gate_q_bytes,
            gate_s_off=gate_s_off,
            gate_s_bytes=gate_s_bytes,
            up_q_off=up_q_off,
            up_q_bytes=up_q_bytes,
            up_s_off=up_s_off,
            up_s_bytes=up_s_bytes,
            down_q_off=down_q_off,
            down_q_bytes=down_q_bytes,
            down_s_off=down_s_off,
            down_s_bytes=down_s_bytes,
            raw_bytes=raw_bytes,
            slot_stride=slot_stride,
        )


def pack_expert_blob(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    layout: ExpertBlobLayout,
) -> torch.Tensor:
    """Quantize and pack (w_gate, w_up, w_down) into a single uint8 tensor of size `layout.slot_stride`."""
    q_gate = quantize_q4_0(w_gate, layout.group_size)
    q_up = quantize_q4_0(w_up, layout.group_size)
    q_down = quantize_q4_0(w_down, layout.group_size)

    blob = torch.zeros(layout.slot_stride, dtype=torch.uint8)
    blob[layout.gate_q_off : layout.gate_q_off + layout.gate_q_bytes].copy_(q_gate.qweight.reshape(-1))
    blob[layout.gate_s_off : layout.gate_s_off + layout.gate_s_bytes].copy_(
        q_gate.scales.contiguous().view(torch.uint8).reshape(-1)
    )
    blob[layout.up_q_off : layout.up_q_off + layout.up_q_bytes].copy_(q_up.qweight.reshape(-1))
    blob[layout.up_s_off : layout.up_s_off + layout.up_s_bytes].copy_(
        q_up.scales.contiguous().view(torch.uint8).reshape(-1)
    )
    blob[layout.down_q_off : layout.down_q_off + layout.down_q_bytes].copy_(q_down.qweight.reshape(-1))
    blob[layout.down_s_off : layout.down_s_off + layout.down_s_bytes].copy_(
        q_down.scales.contiguous().view(torch.uint8).reshape(-1)
    )
    return blob


def unpack_expert_blob_views(
    blob: torch.Tensor,
    layout: ExpertBlobLayout,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return zero-copy views (gate_q, gate_s, up_q, up_s, down_q, down_s) from a flat uint8 blob."""
    H = layout.hidden_dim
    I = layout.inter_dim
    G = layout.group_size

    gate_q = blob[layout.gate_q_off : layout.gate_q_off + layout.gate_q_bytes].view(I, H // 2)
    gate_s = blob[layout.gate_s_off : layout.gate_s_off + layout.gate_s_bytes].view(torch.float16).view(I, H // G)

    up_q = blob[layout.up_q_off : layout.up_q_off + layout.up_q_bytes].view(I, H // 2)
    up_s = blob[layout.up_s_off : layout.up_s_off + layout.up_s_bytes].view(torch.float16).view(I, H // G)

    down_q = blob[layout.down_q_off : layout.down_q_off + layout.down_q_bytes].view(H, I // 2)
    down_s = blob[layout.down_s_off : layout.down_s_off + layout.down_s_bytes].view(torch.float16).view(H, I // G)

    return gate_q, gate_s, up_q, up_s, down_q, down_s

"""Unified kernel dispatcher (auto / triton / torch)."""

from __future__ import annotations

from typing import Literal, Tuple

import torch

from strata_edu.quant.q4 import DEFAULT_GROUP_SIZE, ExpertBlobLayout

from .torch_ops import (
    gdn_recurrent_step_torch,
    int8_kv_attention_torch,
    moe_blob_swiglu_torch,
    moe_cached_expert_torch,
    q4_linear_torch,
    quantize_kv_int8_torch,
    rmsnorm_torch,
)
from .triton_ops import (
    TRITON_AVAILABLE,
    gdn_recurrent_step_triton,
    int8_kv_attention_triton,
    is_triton_usable,
    moe_blob_swiglu_triton,
    moe_cached_expert_triton,
    q4_linear_triton,
    rmsnorm_triton,
)

BackendKind = Literal["auto", "triton", "torch"]


def resolve_backend(backend: BackendKind, tensor: torch.Tensor) -> Literal["triton", "torch"]:
    if backend == "torch":
        return "torch"
    if backend == "triton":
        if not is_triton_usable(tensor.device):
            raise RuntimeError(
                f"backend='triton' requested, but triton_available={TRITON_AVAILABLE} "
                f"and tensor.device={tensor.device}."
            )
        return "triton"
    return "triton" if is_triton_usable(tensor.device) else "torch"


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    backend: BackendKind = "auto",
) -> torch.Tensor:
    if resolve_backend(backend, x) == "triton":
        return rmsnorm_triton(x, weight, eps=eps)
    return rmsnorm_torch(x, weight, eps=eps)


def q4_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
    backend: BackendKind = "auto",
) -> torch.Tensor:
    if resolve_backend(backend, x) == "triton":
        return q4_linear_triton(x, qweight, scales, group_size=group_size)
    return q4_linear_torch(x, qweight, scales, group_size=group_size)


def moe_blob_swiglu(
    x: torch.Tensor,
    blob: torch.Tensor,
    layout: ExpertBlobLayout,
    backend: BackendKind = "auto",
) -> torch.Tensor:
    if resolve_backend(backend, x) == "triton":
        return moe_blob_swiglu_triton(x, blob, layout)
    return moe_blob_swiglu_torch(x, blob, layout)


def moe_cached_expert(
    x: torch.Tensor,
    arena_u8: torch.Tensor,
    slot_id: int,
    layout: ExpertBlobLayout,
    backend: BackendKind = "auto",
) -> torch.Tensor:
    if resolve_backend(backend, x) == "triton":
        return moe_cached_expert_triton(x, arena_u8, slot_id, layout)
    return moe_cached_expert_torch(x, arena_u8, slot_id, layout)


def int8_kv_attention(
    q: torch.Tensor,
    k_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_int8: torch.Tensor,
    v_scale: torch.Tensor,
    seq_lens: torch.Tensor,
    backend: BackendKind = "auto",
) -> torch.Tensor:
    if resolve_backend(backend, q) == "triton":
        return int8_kv_attention_triton(q, k_int8, k_scale, v_int8, v_scale, seq_lens)
    return int8_kv_attention_torch(q, k_int8, k_scale, v_int8, v_scale, seq_lens)


def gdn_recurrent_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    backend: BackendKind = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if resolve_backend(backend, q) == "triton":
        return gdn_recurrent_step_triton(q, k, v, alpha, beta, state)
    return gdn_recurrent_step_torch(q, k, v, alpha, beta, state)


__all__ = [
    "BackendKind",
    "TRITON_AVAILABLE",
    "is_triton_usable",
    "resolve_backend",
    "rmsnorm",
    "q4_linear",
    "moe_blob_swiglu",
    "moe_cached_expert",
    "quantize_kv_int8_torch",
    "int8_kv_attention",
    "gdn_recurrent_step",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather compact vocabulary candidates with one lossless TP message."""

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_f32_stacked(
    values,
    ids,
    stacked,
    ROWS,
    LOCAL_K,
    TP_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    per_rank = ROWS * LOCAL_K
    total = TP_SIZE * per_rank
    mask = idx < total
    r = idx // per_rank
    local_idx = idx - r * per_rank
    is_self = r == RANK
    val = tl.load(values + local_idx, mask=mask & is_self, other=0.0).to(tl.float32)
    tok = tl.load(ids + local_idx, mask=mask & is_self, other=0).to(tl.float32)
    # Output layout: [ROWS, TP_SIZE, LOCAL_K, 2] so rank-major gather dim is -1
    row = local_idx // LOCAL_K
    k = local_idx - row * LOCAL_K
    out_pair = (row * TP_SIZE + r) * LOCAL_K + k
    tl.store(stacked + out_pair * 2, tl.where(is_self, val, 0.0), mask=mask)
    tl.store(stacked + out_pair * 2 + 1, tl.where(is_self, tok, 0.0), mask=mask)


@triton.jit
def _unpack_f32_stacked(
    stacked,
    values,
    ids,
    COUNT,
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < COUNT
    val = tl.load(stacked + idx * 2, mask=mask, other=0.0)
    tok = tl.load(stacked + idx * 2 + 1, mask=mask, other=0.0)
    out_val = val.to(tl.float16) if HALF else val
    tl.store(values + idx, out_val, mask=mask)
    tl.store(ids + idx, tok.to(tl.int64), mask=mask)


def _try_custom_ar_topk_gather(
    values: torch.Tensor,
    ids: torch.Tensor,
    *,
    vocab_size: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Gather tiny top-k pairs over NVLink via 1-stage CustomAllReduce.

    Exact for all FP16/FP32 values (x + 0.0f == x) and all token IDs up to
    2^24 - 1 (exact in IEEE 754 FP32 mantissa). Replaces ~100-250us NCCL
    AllGather_RING_LL with a ~11us P2P push on SM70 NVLink.
    """
    if vocab_size >= (1 << 24):
        return None
    tp_group = get_tp_group()
    comm = getattr(tp_group, "device_communicator", None)
    ca = getattr(comm, "ca_comm", None)
    if ca is None or ca.disabled:
        return None
    rows, local_k = values.shape
    stacked = torch.empty(
        (rows, tp_size * local_k * 2), dtype=torch.float32, device=values.device
    )
    if not ca.should_custom_ar(stacked):
        return None
    rank = get_tensor_model_parallel_rank()
    total_pairs = rows * tp_size * local_k
    _pack_f32_stacked[(triton.cdiv(total_pairs, 256),)](
        values, ids, stacked, rows, local_k, tp_size, rank, 256
    )
    reduced = ca.custom_all_reduce(stacked)
    if reduced is None:
        return None
    result_values = torch.empty(
        (rows, local_k * tp_size), dtype=values.dtype, device=values.device
    )
    result_ids = torch.empty_like(result_values, dtype=torch.int64)
    _unpack_f32_stacked[(triton.cdiv(total_pairs, 256),)](
        reduced,
        result_values,
        result_ids,
        total_pairs,
        values.dtype == torch.float16,
        256,
    )
    return result_values, result_ids


@triton.jit
def _pack(values, ids, wire, COUNT, HALF: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < COUNT
    value = tl.load(values + index, mask, 0)
    bits = (
        value.to(tl.int16, bitcast=True).to(tl.int32)
        if HALF
        else value.to(tl.int32, bitcast=True)
    )
    token = tl.load(ids + index, mask, 0).to(tl.int32)
    tl.store(wire + index * 2, bits, mask)
    tl.store(wire + index * 2 + 1, token, mask)


@triton.jit
def _unpack(wire, values, ids, COUNT, HALF: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < COUNT
    bits = tl.load(wire + index * 2, mask, 0)
    token = tl.load(wire + index * 2 + 1, mask, 0)
    value = (
        bits.to(tl.int16).to(tl.float16, bitcast=True)
        if HALF
        else bits.to(tl.float32, bitcast=True)
    )
    tl.store(values + index, value, mask)
    tl.store(ids + index, token.to(tl.int64), mask)


def packed_topk_reason(
    values, ids, *, vocab_size: int, tp_size: int, enabled: bool = True
):
    if not enabled:
        return "disabled_by_policy"
    if not values.is_cuda or not current_platform.is_device_capability(
        70, device_id=values.device.index
    ):
        return "requires_sm70_cuda"
    if tp_size not in (2, 4):
        return "unmeasured_tp_size"
    if values.ndim != 2 or not 1 <= values.shape[0] <= 64:
        return "unmeasured_row_count"
    if not 1 <= values.shape[1] <= 128:
        return "unmeasured_candidate_count"
    if values.dtype not in (torch.float16, torch.float32):
        return "value_dtype"
    if ids.shape != values.shape or ids.dtype != torch.int64:
        return "token_id_layout"
    if (
        not values.is_contiguous()
        or not ids.is_contiguous()
        or ids.device != values.device
    ):
        return "candidate_layout"
    if not 0 < vocab_size < 2**31:
        return "vocabulary_exceeds_int32"
    return None


def gather_topk_pairs(
    values: torch.Tensor,
    ids: torch.Tensor,
    *,
    vocab_size: int,
    enabled: bool = True,
    selections: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return rank-major candidates; preserve the caller's global TopK order.

    IDs must be valid vocabulary indices or the -1 sentinel. Float values are
    transported as their original FP16/FP32 bits, never rounded. The returned
    dtype stays unchanged so the caller retains its TopK tie implementation.
    """
    tp_size = get_tensor_model_parallel_world_size()
    reason = packed_topk_reason(
        values, ids, vocab_size=vocab_size, tp_size=tp_size, enabled=enabled
    )
    if selections is not None and not torch.compiler.is_compiling():
        selections["compact_topk_pairs"] = {
            "enabled": reason is None,
            "reason": reason,
            "scope": "collective_capability",
            "rows": values.shape[0],
            "candidates": values.shape[-1],
            "tp_size": tp_size,
        }
    if reason is not None:
        return None
    p2p = _try_custom_ar_topk_gather(
        values, ids, vocab_size=vocab_size, tp_size=tp_size
    )
    if p2p is not None:
        return p2p
    rows, local_k = values.shape
    wire = torch.empty((rows, local_k * 2), dtype=torch.int32, device=values.device)
    _pack[(triton.cdiv(values.numel(), 256),)](
        values, ids, wire, values.numel(), values.dtype == torch.float16, 256
    )
    gathered = tensor_model_parallel_all_gather(wire, dim=-1)
    result_values = torch.empty(
        (rows, local_k * tp_size), dtype=values.dtype, device=values.device
    )
    result_ids = torch.empty_like(result_values, dtype=torch.int64)
    _unpack[(triton.cdiv(result_values.numel(), 256),)](
        gathered,
        result_values,
        result_ids,
        result_values.numel(),
        values.dtype == torch.float16,
        256,
    )
    return result_values, result_ids

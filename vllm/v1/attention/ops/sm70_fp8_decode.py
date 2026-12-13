# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native SM70 (Volta) FlashDecoding fast path for fp8_e5m2 KV cache."""
from __future__ import annotations

import os

import torch

_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def choose_sm70_fp8_decode_splits(
    num_seqs: int, num_kv_heads: int, sliding_window: int
) -> int:
    """Choose SM-saturating split count in [1, 128] for SM70 fp8_e5m2 decode."""
    if sliding_window > 0:
        max_useful = max(1, sliding_window // 32)
        target = max(
            1, (80 + num_seqs * num_kv_heads - 1) // (num_seqs * num_kv_heads)
        )
        return min(max_useful, min(128, max(8, target)))
    target = max(
        1, (80 + num_seqs * num_kv_heads - 1) // (num_seqs * num_kv_heads)
    )
    return min(128, max(16, target))


def _get_scratch(
    device: torch.device,
    num_seqs: int,
    num_q_heads: int,
    num_splits: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, num_seqs, num_q_heads, num_splits, head_dim)
    bufs = _SCRATCH.get(key)
    if bufs is None:
        part_out = torch.empty(
            (num_seqs, num_q_heads, num_splits, head_dim),
            dtype=torch.float32,
            device=device,
        )
        part_max = torch.empty(
            (num_seqs, num_q_heads, num_splits),
            dtype=torch.float32,
            device=device,
        )
        part_sum = torch.empty(
            (num_seqs, num_q_heads, num_splits),
            dtype=torch.float32,
            device=device,
        )
        bufs = (part_out, part_max, part_sum)
        _SCRATCH[key] = bufs
    return bufs


def try_sm70_fp8_e5m2_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    max_seqlen_q: int,
    seqused_k: torch.Tensor,
    softmax_scale: float,
    window_size: tuple[int, int] | None,
    block_table: torch.Tensor,
    softcap: float | None,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    alibi_slopes: torch.Tensor | None,
    output_scale: torch.Tensor | None,
    qq_bias: torch.Tensor | None,
    sinks: torch.Tensor | None,
    mm_prefix_range: torch.Tensor | None,
    chunk_lookback: int,
    is_fp8_per_tensor: bool,
) -> bool:
    """Run native SM70 fp8_e5m2 FlashDecoding when supported; return True if handled."""
    if os.environ.get("VLLM_SM70_FP8_E5M2_DECODE", "1") == "0":
        return False
    op = getattr(getattr(torch.ops, "_C", None), "sm70_fp8_e5m2_decode", None)
    if op is None:
        return False
    if (
        max_seqlen_q != 1
        or not is_fp8_per_tensor
        or not q.is_cuda
        or q.dtype not in (torch.float16, torch.float8_e5m2)
        or out.dtype != torch.float16
        or k.dtype != torch.float8_e5m2
        or v.dtype != torch.float8_e5m2
        or alibi_slopes is not None
        or sinks is not None
        or qq_bias is not None
        or mm_prefix_range is not None
        or output_scale is not None
        or chunk_lookback > -1
    ):
        return False

    num_seqs = int(seqused_k.shape[0])
    head_dim = int(q.shape[2])
    num_q_heads = int(q.shape[1])
    num_kv_heads = int(k.shape[2])
    gqa_ratio = num_q_heads // num_kv_heads
    if (
        int(q.shape[0]) != num_seqs
        or head_dim not in (128, 256, 512)
        or num_q_heads != num_kv_heads * gqa_ratio
        or not (1 <= gqa_ratio <= 32)
        or q.stride(2) != 1
        or out.stride(2) != 1
        or k.stride(3) != 1
        or v.stride(3) != 1
    ):
        return False

    window = (1 + window_size[0]) if (window_size is not None and window_size[0] >= 0) else 0
    num_splits = choose_sm70_fp8_decode_splits(num_seqs, num_kv_heads, window)
    part_out, part_max, part_sum = _get_scratch(
        q.device, num_seqs, num_q_heads, num_splits, head_dim
    )
    op(
        out,
        q,
        k,
        v,
        block_table,
        seqused_k,
        q_descale,
        k_descale,
        v_descale,
        part_out,
        part_max,
        part_sum,
        window,
        float(softmax_scale),
        float(softcap or 0.0),
    )
    return True

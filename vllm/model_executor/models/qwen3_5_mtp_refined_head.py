# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-vocabulary draft proposals followed by original-weight candidate scoring.

The target head uses its existing quantization method. Each draft scores the
complete vocabulary in NVFP4, selects candidates in vocabulary-stable order,
and recomputes their scores from the original effective FP16 weights.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn

import vllm.envs as envs
from vllm import _sm70_ops as sm70_ops
from vllm._sm70.policy import NativeBindings, call_native, register_policy_op
from vllm.config.sm70_native import capture_linear_native_config
from vllm.distributed.parallel_state import (
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_5_mtp_sm70_head import (
    _DEFAULT_RANKING,
    _hot_rows,
    _mtp_head_shard_rows,
    load_hot_ranking,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)
_CANDIDATES = 32
_GLOBAL_DRAFT_CANDIDATES = 128
_MAX_ROWS = 40


def _draft_candidate_count(vocab: int) -> int:
    # Preserve the global search budget when a rank owns a wider vocabulary
    # shard. Target certification retains its independent local shortlist.
    local = triton.cdiv(vocab * _GLOBAL_DRAFT_CANDIDATES, 248320)
    return triton.next_power_of_2(max(_CANDIDATES, local))


@triton.jit
def _score_id_keys(values, offsets, WideIds: tl.constexpr):
    # Wider vocabulary shards need 32 ID bits. Keep the compact key for
    # smaller shards, without aliasing tokens when the head is less sharded.
    # Signed zeros share a rank, and NaNs precede finite scores.
    bits = values.to(tl.uint16, bitcast=True).to(tl.uint32)
    ordered = tl.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits ^ 0x8000)
    ordered = tl.where(values == 0, 0x8000, ordered)
    ordered = tl.where(values != values, 0xFFFF, ordered)
    if WideIds:
        keys = ((ordered.to(tl.int64) - 0x8000) << 32) | (
            0xFFFFFFFF - offsets.to(tl.int64)
        )
    else:
        keys = ((ordered.to(tl.int32) - 0x8000) << 16) | (65535 - offsets).to(tl.int32)
    return keys


@triton.jit
def _topk_tiles(
    Logits,
    Scratch,
    Vocab: tl.constexpr,
    Tiles: tl.constexpr,
    Keep: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    offsets = tile * Block + tl.arange(0, Block)
    values = tl.load(
        Logits + row * Vocab + offsets, offsets < Vocab, other=-float("inf")
    )
    keys = _score_id_keys(values, offsets, WideIds)
    sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
    keys = tl.where(offsets < Vocab, keys, sentinel)
    selected = tl.topk(keys, Keep)
    lane = tl.arange(0, Keep)
    tl.store(Scratch + row * Tiles * Keep + tile * Keep + lane, selected)


@triton.jit
def _topk_stage(
    Src,
    Dst,
    Count: tl.constexpr,
    Stages: tl.constexpr,
    Keep: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
):
    row, stage = tl.program_id(0), tl.program_id(1)
    offsets = stage * Block + tl.arange(0, Block)
    sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
    keys = tl.load(Src + row * Count + offsets, offsets < Count, sentinel)
    selected = tl.topk(keys, Keep)
    lane = tl.arange(0, Keep)
    tl.store(Dst + row * Stages * Keep + stage * Keep + lane, selected)


@triton.jit
def _topk_merge(
    Scratch,
    Ids,
    Count: tl.constexpr,
    Keep: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, Block)
    sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
    keys = tl.load(Scratch + row * Count + offsets, offsets < Count, sentinel)
    keys = tl.topk(keys, Keep)
    id_mask: tl.constexpr = 0xFFFFFFFF if WideIds else 65535
    ids = id_mask - (keys & id_mask)
    lane = tl.arange(0, Keep)
    tl.store(Ids + row * Keep + lane, ids.to(tl.int32))


@triton.jit
def _rerank(
    X, Weight, Ids, Scores, Width: tl.constexpr, Keep: tl.constexpr, Block: tl.constexpr
):
    row, candidate = tl.program_id(0), tl.program_id(1)
    index = tl.load(Ids + row * Keep + candidate)
    col = tl.arange(0, Block)
    x = tl.load(X + row * Width + col, col < Width, 0).to(tl.float32)
    weight = tl.load(Weight + index * Width + col, col < Width, 0).to(tl.float32)
    score = tl.sum(x * weight, 0).to(tl.float16)
    tl.store(Scores + row * Keep + candidate, score)


@triton.jit
def _dequant_qpn8_rows_fp16(
    Codes,
    Scales,
    Out,
    RowStart,
    Width: tl.constexpr,
    Block: tl.constexpr,
):
    local_row = tl.program_id(0)
    row = RowStart + local_row
    col = tl.arange(0, Block)
    mask = col < Width
    tile = row >> 5
    col_in_tile = row & 31
    lane = (
        (col_in_tile & 3)
        | (((col_in_tile >> 3) & 3) << 2)
        | (((col_in_tile >> 2) & 1) << 4)
    )
    groups_k16 = Width >> 4
    group = col >> 4
    local = col & 7
    physical_k = (col & 8) + (local >> 1) + ((local & 1) << 2)
    packed_idx = (
        (tile.to(tl.int64) * groups_k16 + group.to(tl.int64)) * 32 + lane
    ) * 16 + physical_k.to(tl.int64)
    b = tl.load(Codes + packed_idx, mask, 0).to(tl.uint16)
    h_bits = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
    w_raw = h_bits.to(tl.float16, bitcast=True)
    scale = tl.load(Scales + row)
    w = w_raw * scale
    tl.store(Out + local_row.to(tl.int64) * Width + col, w, mask)


@triton.jit
def _rerank_qpn8_fp8(
    X,
    Codes,
    Scales,
    Ids,
    Scores,
    Width: tl.constexpr,
    Keep: tl.constexpr,
    Block: tl.constexpr,
):
    row, candidate = tl.program_id(0), tl.program_id(1)
    index = tl.load(Ids + row * Keep + candidate)
    col = tl.arange(0, Block)
    mask = col < Width
    x = tl.load(X + row * Width + col, mask, 0).to(tl.float32)
    tile = index >> 5
    col_in_tile = index & 31
    lane = (
        (col_in_tile & 3)
        | (((col_in_tile >> 3) & 3) << 2)
        | (((col_in_tile >> 2) & 1) << 4)
    )
    groups_k16 = Width >> 4
    group = col >> 4
    local = col & 7
    physical_k = (col & 8) + (local >> 1) + ((local & 1) << 2)
    packed_idx = (
        (tile.to(tl.int64) * groups_k16 + group.to(tl.int64)) * 32 + lane
    ) * 16 + physical_k.to(tl.int64)
    b = tl.load(Codes + packed_idx, mask, 0).to(tl.uint16)
    h_bits = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
    w_raw = h_bits.to(tl.float16, bitcast=True)
    scale = tl.load(Scales + index)
    weight = (w_raw * scale).to(tl.float32)
    score = tl.sum(x * weight, 0).to(tl.float16)
    tl.store(Scores + row * Keep + candidate, score)


@triton.jit
def _finish(
    Ids, Scores, Pairs, Keep: tl.constexpr, Start: tl.constexpr, Block: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.arange(0, Block)
    score = tl.load(Scores + row * Keep + lane, lane < Keep, other=-float("inf")).to(
        tl.float32
    )
    ids = tl.load(Ids + row * Keep + lane, lane < Keep, other=2147483647)
    nan = score != score
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    best = tl.max(tl.where(nan, -float("inf"), score), 0)
    winner = tl.where(has_nan, nan, score == best)
    best_id = tl.min(tl.where(winner, ids, 2147483647), 0)
    best = tl.where(has_nan, float("nan"), best)
    tl.store(Pairs + row * 2, best)
    tl.store(Pairs + row * 2 + 1, (best_id + Start).to(tl.float32))


def _select_candidates(logits, keep=_CANDIDATES):
    rows, vocab = logits.shape
    assert 32 <= vocab <= 2147483647
    if (
        logits.is_cuda
        and logits.dtype == torch.float16
        and logits.ndim == 2
        and logits.stride(1) == 1
        and 1 <= rows <= 64
        and keep in (32, 64)
        and keep <= vocab <= 524288
        and logits.stride(0) <= (2**31 - 1) // rows
        and hasattr(torch.ops._C, "sm70_compact_half_topk_ids_out")
        and current_platform.is_device_capability(70, device_id=logits.device.index)
    ):
        if vocab <= 65535:
            partial = torch.empty(
                (rows, ((vocab + 1023) // 1024) * keep),
                dtype=torch.uint32,
                device=logits.device,
            )
        elif vocab <= 131072 and keep == 32:
            partial = torch.empty(
                (rows, ((vocab + 2047) // 2048) * keep),
                dtype=torch.int64,
                device=logits.device,
            )
        elif vocab <= 262144:
            w1 = ((vocab + 2047) // 2048) * keep
            w2 = ((w1 + 2047) // 2048) * keep
            partial = torch.empty(
                (rows, w1 + w2),
                dtype=torch.int64,
                device=logits.device,
            )
        else:
            w1 = ((vocab + 1023) // 1024) * keep
            w2 = ((w1 + 1023) // 1024) * keep
            partial = torch.empty(
                (rows, w1 + w2),
                dtype=torch.int64,
                device=logits.device,
            )
        ids = torch.empty((rows, keep), device=logits.device, dtype=torch.int32)
        torch.ops._C.sm70_compact_half_topk_ids_out(logits, partial, ids, keep)
        return ids
    wide_ids = vocab > 65536
    tile_block = 2048 if (keep <= 32 and vocab > 32768) else 1024
    tiles = triton.cdiv(vocab, tile_block)
    count = tiles * keep
    scratch = torch.empty(
        rows,
        count,
        device=logits.device,
        dtype=torch.int64 if wide_ids else torch.int32,
    )
    ids = torch.empty(rows, keep, device=logits.device, dtype=torch.int32)
    _topk_tiles[(rows, tiles)](
        logits,
        scratch,
        vocab,
        tiles,
        keep,
        tile_block,
        wide_ids,
        num_warps=8 if tile_block > 1024 else 4,
    )
    while count > 1024:
        stages = triton.cdiv(count, 1024)
        reduced = torch.empty(
            rows, stages * keep, device=logits.device, dtype=scratch.dtype
        )
        _topk_stage[(rows, stages)](
            scratch, reduced, count, stages, keep, 1024, wide_ids, num_warps=4
        )
        scratch = reduced
        count = stages * keep
    merge_block = max(64, triton.next_power_of_2(count))
    _topk_merge[(rows,)](
        scratch,
        ids,
        count,
        keep,
        merge_block,
        wide_ids,
        num_warps=4 if merge_block <= 1024 else 8,
    )
    return ids


def _rerank_candidates(x, weight, ids, start, reference_mma=False):
    rows, keep = ids.shape
    scores = torch.empty(rows, keep, device=x.device, dtype=torch.float16)
    pairs = torch.empty(rows, 2, device=x.device, dtype=torch.float32)
    if reference_mma:
        torch.ops._C.sm70_fp16_candidate_scores_out(scores, x, weight, ids, True)
    else:
        _rerank[(rows, keep)](
            x, weight, ids, scores, x.shape[1], keep, 8192, num_warps=8
        )
    _finish[(rows,)](
        ids, scores, pairs, keep, start, triton.next_power_of_2(keep), num_warps=1
    )
    return pairs


def _refined_head(
    x,
    codes,
    scales,
    global_scale,
    weight,
    start,
    native_policy=None,
    reference_mma=False,
):
    x = x.contiguous()
    logits = torch.empty(
        x.shape[0], weight.shape[0], device=x.device, dtype=torch.float16
    )
    split_k = (
        16
        if (
            (x.shape[1] // 16) % 16 == 0
            and (x.shape[0] > 16 or weight.shape[0] >= 16384)
        )
        else 8
    )
    call_native(
        sm70_ops.nvfp4_qpn2_gemm_sm70_out,
        native_policy,
        logits,
        x,
        codes,
        scales,
        global_scale,
        split_k,
        2,
    )
    return _rerank_candidates(
        x,
        weight,
        _select_candidates(logits, _draft_candidate_count(weight.shape[0])),
        start,
        reference_mma,
    )


def _refined_head_fake(
    x,
    codes,
    scales,
    global_scale,
    weight,
    start,
    native_policy=None,
    reference_mma=False,
):
    return x.new_empty((x.shape[0], 2), dtype=torch.float32)


register_policy_op(
    "sm70_mtp_refined_head",
    "(Tensor x, Tensor codes, Tensor scales, float global_scale, Tensor weight, "
    "int start, str[]? native_policy=None, bool reference_mma=False) -> Tensor",
    _refined_head,
    _refined_head_fake,
)


def _refined_head_qpn8_fp8(
    x,
    codes,
    scales,
    global_scale,
    qpn8_codes,
    qpn8_scales,
    start,
    native_policy=None,
):
    x = x.contiguous()
    vocab = qpn8_scales.shape[0]
    logits = torch.empty(x.shape[0], vocab, device=x.device, dtype=torch.float16)
    split_k = (
        16
        if ((x.shape[1] // 16) % 16 == 0 and (x.shape[0] > 16 or vocab >= 16384))
        else 8
    )
    call_native(
        sm70_ops.nvfp4_qpn2_gemm_sm70_out,
        native_policy,
        logits,
        x,
        codes,
        scales,
        global_scale,
        split_k,
        2,
    )
    ids = _select_candidates(logits, _draft_candidate_count(vocab))
    rows, keep = ids.shape
    scores = torch.empty(rows, keep, device=x.device, dtype=torch.float16)
    pairs = torch.empty(rows, 2, device=x.device, dtype=torch.float32)
    block = max(128, triton.next_power_of_2(x.shape[1]))
    _rerank_qpn8_fp8[(rows, keep)](
        x,
        qpn8_codes,
        qpn8_scales,
        ids,
        scores,
        x.shape[1],
        keep,
        block,
        num_warps=8,
    )
    _finish[(rows,)](
        ids, scores, pairs, keep, start, triton.next_power_of_2(keep), num_warps=1
    )
    return pairs


def _refined_head_qpn8_fp8_fake(
    x,
    codes,
    scales,
    global_scale,
    qpn8_codes,
    qpn8_scales,
    start,
    native_policy=None,
):
    return x.new_empty((x.shape[0], 2), dtype=torch.float32)


register_policy_op(
    "sm70_mtp_refined_head_qpn8_fp8",
    "(Tensor x, Tensor codes, Tensor scales, float global_scale, "
    "Tensor qpn8_codes, Tensor qpn8_scales, int start, "
    "str[]? native_policy=None) -> Tensor",
    _refined_head_qpn8_fp8,
    _refined_head_qpn8_fp8_fake,
)


@triton.jit
def _remap_hot_pair_ids(Pairs, HotIds, HotCount: tl.constexpr):
    row = tl.program_id(0)
    local_id = tl.load(Pairs + row * 2 + 1).to(tl.int32)
    local_id = tl.maximum(0, tl.minimum(local_id, HotCount - 1))
    global_id = tl.load(HotIds + local_id)
    tl.store(Pairs + row * 2 + 1, global_id.to(tl.float32))


def _hot_nvfp4_head(
    x,
    codes,
    scales,
    global_scale,
    hot_ids,
    native_policy=None,
):
    x = x.contiguous()
    rows = x.shape[0]
    hot = hot_ids.shape[0]
    logits = torch.empty(rows, hot, device=x.device, dtype=torch.float16)
    split_k = (
        16 if ((x.shape[1] // 16) % 16 == 0 and (rows > 16 or hot >= 16384)) else 8
    )
    call_native(
        sm70_ops.nvfp4_qpn2_gemm_sm70_out,
        native_policy,
        logits,
        x,
        codes,
        scales,
        global_scale,
        split_k,
        2,
    )
    pairs = torch.empty((rows, 2), device=x.device, dtype=torch.float32)
    if hasattr(torch.ops._C, "sm70_mtp_hot_local_top1_out"):
        torch.ops._C.sm70_mtp_hot_local_top1_out(pairs, logits, hot_ids)
    else:
        partial = torch.empty(
            (rows, (hot + 511) // 512, 2), device=x.device, dtype=torch.float32
        )
        torch.ops._C.qwen38_mtp_local_top1_sm70_out(pairs, partial, logits, hot, 0)
        _remap_hot_pair_ids[(rows,)](pairs, hot_ids, hot, num_warps=1)
    return pairs


def _hot_nvfp4_head_fake(
    x,
    codes,
    scales,
    global_scale,
    hot_ids,
    native_policy=None,
):
    return x.new_empty((x.shape[0], 2), dtype=torch.float32)


register_policy_op(
    "sm70_mtp_hot_nvfp4_head",
    "(Tensor x, Tensor codes, Tensor scales, float global_scale, "
    "Tensor hot_ids, str[]? native_policy=None) -> Tensor",
    _hot_nvfp4_head,
    _hot_nvfp4_head_fake,
)


def _build_balanced_hot_vocab_ids(vocab: int, hot_total: int) -> torch.Tensor:
    """Build deterministic sorted global hot token IDs combining mandatory
    special tokens, top BPE English/code tokens, and frequency-ranked tokens
    (including Chinese/multilingual) from the shipped ranking asset."""
    seen = bytearray(vocab)
    selected: list[int] = []

    mandatory: list[int] = []
    ranking_list: list[int] = []
    if _DEFAULT_RANKING.is_file():
        obj = torch.load(str(_DEFAULT_RANKING), map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            if "mandatory_token_ids" in obj:
                mandatory = [int(v) for v in obj["mandatory_token_ids"].tolist()]
            if "global_ranking" in obj:
                ranking_list = [int(v) for v in obj["global_ranking"].tolist()]
        else:
            ranking_list = [
                int(v) for v in load_hot_ranking(str(_DEFAULT_RANKING)).tolist()
            ]
    else:
        mandatory = list(range(max(0, vocab - 280), vocab))

    for tid in mandatory:
        if 0 <= tid < vocab and not seen[tid]:
            seen[tid] = 1
            selected.append(tid)
            if len(selected) >= hot_total:
                break

    # Prioritize core BPE merge-order English/code tokens first so code
    # acceptance stays ~99.8%+, while reserving ~24K+ slots (for 73K total) for
    # frequency-ranked CJK, multilingual, and domain tokens (>= 65536).
    bpe_budget = min(49152, hot_total)
    for tid in range(min(bpe_budget, vocab)):
        if len(selected) >= hot_total:
            break
        if not seen[tid]:
            seen[tid] = 1
            selected.append(tid)

    for tid in ranking_list:
        if len(selected) >= hot_total:
            break
        if 0 <= tid < vocab and not seen[tid]:
            seen[tid] = 1
            selected.append(tid)

    if len(selected) < hot_total:
        for tid in range(vocab):
            if len(selected) >= hot_total:
                break
            if not seen[tid]:
                seen[tid] = 1
                selected.append(tid)

    selected.sort()
    return torch.tensor(selected, dtype=torch.int64)


class MTPRefinedHead(nn.Module):
    """Score original weights for candidates from a complete-vocabulary proposal."""

    @torch.inference_mode()
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head
        self.native_ops = NativeBindings(capture_linear_native_config("nvfp4").values)
        self.shard_indices = head.shard_indices
        self.start = self.shard_indices.org_vocab_start_index
        rows = self.shard_indices.org_vocab_end_index - self.start
        assert rows == _mtp_head_shard_rows(head)
        width = head.embedding_dim
        self.reference_mma = head.weight.dtype == torch.float16 and tuple(
            head.weight.shape
        ) == (rows, 5120)
        qpn8_scale_param = getattr(head, "weight_scale_inv", None)
        self.qpn8_channel_fp8 = bool(
            not self.reference_mma
            and getattr(head, "sm70_fp8_qpn8", False)
            and getattr(head, "sm70_fp8_channel_scale", False)
            and not getattr(head, "sm70_int8_qpn8", False)
            and head.weight.is_cuda
            and head.weight.dtype == torch.uint8
            and head.weight.numel() == rows * width
            and isinstance(qpn8_scale_param, torch.Tensor)
            and qpn8_scale_param.is_cuda
            and qpn8_scale_param.dtype == torch.float16
            and qpn8_scale_param.numel() == rows
            and rows % 32 == 0
            and width % 16 == 0
        )
        thresholds = torch.tensor(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=head.weight.device
        )
        self._hot_direct = False
        if model_parallel_is_initialized():
            tp_group = get_tp_group()
            world_size = tp_group.world_size
            tp_rank = tp_group.rank_in_group
        else:
            tp_group = None
            world_size = 1
            tp_rank = 0
        full_vocab = rows * world_size
        hot_total = int(envs.VLLM_SM70_MTP_HOT_NVFP4_VOCAB)
        use_hot_direct = bool(
            not self.qpn8_channel_fp8
            and full_vocab == 248320
            and 0 < hot_total < full_vocab
            and hot_total % (32 * world_size) == 0
            and hasattr(torch.ops._C, "qwen38_mtp_local_top1_sm70_out")
        )
        if use_hot_direct:
            per_rank = hot_total // world_size
            device = head.weight.device
            all_hot = _build_balanced_hot_vocab_ids(full_vocab, hot_total)
            owner = all_hot // rows
            owned_global = all_hot[owner == tp_rank]
            owned_local = (owned_global - self.start).to(device=device)
            dense = head.weight.detach() if self.reference_mma else None
            if dense is not None:
                local_max = (
                    float(dense[owned_local].abs().max().float().item())
                    if owned_local.numel() > 0
                    else 0.0
                )
            else:
                owned_fp16 = (
                    _hot_rows(head, owned_local)
                    if owned_local.numel() > 0
                    else torch.empty((0, width), dtype=torch.float16, device=device)
                )
                local_max = (
                    float(owned_fp16.abs().max().float().item())
                    if owned_fp16.numel() > 0
                    else 0.0
                )
            if world_size > 1 and tp_group is not None:
                max_t = torch.tensor([local_max], dtype=torch.float32, device=device)
                dist.all_reduce(
                    max_t, op=dist.ReduceOp.MAX, group=tp_group.device_group
                )
                local_max = float(max_t.item())
            global_scale = max(local_max, 1e-12) / 2688.0
            self.global_scale = global_scale

            n_owned = int(owned_local.numel())
            owned_packed = torch.empty(
                (n_owned, width // 2), device=device, dtype=torch.uint8
            )
            owned_scales = torch.empty(
                (n_owned, width // 16), device=device, dtype=torch.float8_e4m3fn
            )
            for begin in range(0, n_owned, 512):
                end = min(begin + 512, n_owned)
                chunk_fp16 = (
                    dense[owned_local[begin:end]]
                    if dense is not None
                    else owned_fp16[begin:end]
                )
                values = chunk_fp16.float().reshape(-1, width // 16, 16)
                scale = (values.abs().amax(-1) / 6 / global_scale).to(
                    torch.float8_e4m3fn
                )
                effective = (
                    (scale.float() * global_scale).half().float().clamp_min(1e-12)
                )
                code = torch.bucketize(
                    (values.abs() / effective.unsqueeze(-1)).contiguous(), thresholds
                ).to(torch.uint8)
                code |= (values < 0).to(torch.uint8) * 8
                flat = code.flatten(1)
                owned_packed[begin:end] = flat[:, ::2] | (flat[:, 1::2] << 4)
                owned_scales[begin:end] = scale

            my_start = tp_rank * per_rank
            my_end = my_start + per_rank
            if world_size == 1 or tp_group is None:
                my_packed = owned_packed
                my_scales = owned_scales
            else:
                my_packed = torch.empty(
                    (per_rank, width // 2), device=device, dtype=torch.uint8
                )
                my_scales = torch.empty(
                    (per_rank, width // 16), device=device, dtype=torch.float8_e4m3fn
                )
                chunk_sz = 4096
                for src in range(world_size):
                    src_positions = torch.nonzero(owner == src, as_tuple=False).reshape(
                        -1
                    )
                    src_count = int(src_positions.numel())
                    if src_count == 0:
                        continue
                    src_global_rank = tp_group.ranks[src]
                    for off in range(0, src_count, chunk_sz):
                        cur = min(chunk_sz, src_count - off)
                        if tp_rank == src:
                            buf_p = owned_packed[off : off + cur].contiguous()
                            buf_s = (
                                owned_scales[off : off + cur]
                                .view(torch.uint8)
                                .contiguous()
                            )
                        else:
                            buf_p = torch.empty(
                                (cur, width // 2), device=device, dtype=torch.uint8
                            )
                            buf_s = torch.empty(
                                (cur, width // 16), device=device, dtype=torch.uint8
                            )
                        dist.broadcast(
                            buf_p, src=src_global_rank, group=tp_group.device_group
                        )
                        dist.broadcast(
                            buf_s, src=src_global_rank, group=tp_group.device_group
                        )
                        pos_chunk = src_positions[off : off + cur]
                        hit = (pos_chunk >= my_start) & (pos_chunk < my_end)
                        if bool(hit.any()):
                            src_idx = (
                                torch.nonzero(hit, as_tuple=False)
                                .reshape(-1)
                                .to(device=device)
                            )
                            dst_idx = (pos_chunk[hit] - my_start).to(device=device)
                            my_packed[dst_idx] = buf_p[src_idx]
                            my_scales.view(torch.uint8)[dst_idx] = buf_s[src_idx]
                        del buf_p, buf_s
                del owned_packed, owned_scales
            codes, scales = torch.ops._C.nvfp4_qpn2_prepare_sm70(my_packed, my_scales)
            del my_packed, my_scales
            if (
                per_rank < 16384
                and hasattr(torch.ops._C, "nvfp4_qpn2_bundle_sm70")
                and per_rank % 32 == 0
                and width % 64 == 0
            ):
                codes, scales = torch.ops._C.nvfp4_qpn2_bundle_sm70(codes, scales)
            if device.type == "cuda":
                torch.accelerator.empty_cache()
            self.register_buffer("codes", codes, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            self.register_buffer(
                "hot_ids",
                all_hot[my_start:my_end].to(device=device, dtype=torch.int32),
                persistent=False,
            )
            self._hot_direct = True
            logger.info_once(
                "SM70 MTP balanced hot-vocabulary NVFP4 draft head enabled: "
                "%d total hot ids (%d rows/rank, direct NVFP4 top-1, "
                "zero target drift).",
                hot_total,
                per_rank,
            )
            return

        packed = torch.empty(
            rows, width // 2, device=head.weight.device, dtype=torch.uint8
        )
        raw_scales = torch.empty(
            rows, width // 16, device=head.weight.device, dtype=torch.float8_e4m3fn
        )
        if self.qpn8_channel_fp8:
            # Reuse the target head's resident QPN8 FP8 weights directly for
            # candidate reranking instead of retaining a full FP16 copy
            # (~1.18 GiB/GPU on TP2, ~0.59 GiB/GPU on TP4).
            qpn8_codes = head.weight.detach().contiguous().reshape(-1)
            qpn8_scales = qpn8_scale_param.detach().contiguous().reshape(-1)
            self.register_buffer("qpn8_codes", qpn8_codes, persistent=False)
            self.register_buffer("qpn8_scales", qpn8_scales, persistent=False)
            chunk_rows = 2048
            block = max(128, triton.next_power_of_2(width))
            scratch = torch.empty(
                (min(chunk_rows, rows), width),
                dtype=torch.float16,
                device=head.weight.device,
            )
            max_abs = 0.0
            for begin in range(0, rows, chunk_rows):
                cur = min(chunk_rows, rows - begin)
                chunk = scratch[:cur]
                _dequant_qpn8_rows_fp16[(cur,)](
                    qpn8_codes, qpn8_scales, chunk, begin, width, block, num_warps=8
                )
                chunk_max = float(chunk.abs().max().float().item())
                if chunk_max > max_abs:
                    max_abs = chunk_max
            global_scale = max(max_abs, 1e-12) / 2688
            self.global_scale = global_scale
            for begin in range(0, rows, chunk_rows):
                cur = min(chunk_rows, rows - begin)
                chunk = scratch[:cur]
                _dequant_qpn8_rows_fp16[(cur,)](
                    qpn8_codes, qpn8_scales, chunk, begin, width, block, num_warps=8
                )
                for sub in range(0, cur, 512):
                    sub_end = min(sub + 512, cur)
                    values = chunk[sub:sub_end].float().reshape(-1, width // 16, 16)
                    scale = (values.abs().amax(-1) / 6 / global_scale).to(
                        torch.float8_e4m3fn
                    )
                    effective = (
                        (scale.float() * global_scale).half().float().clamp_min(1e-12)
                    )
                    code = torch.bucketize(
                        (values.abs() / effective.unsqueeze(-1)).contiguous(),
                        thresholds,
                    ).to(torch.uint8)
                    code |= (values < 0).to(torch.uint8) * 8
                    flat = code.flatten(1)
                    packed[begin + sub : begin + sub_end] = flat[:, ::2] | (
                        flat[:, 1::2] << 4
                    )
                    raw_scales[begin + sub : begin + sub_end] = scale
            del scratch
        else:
            ids = torch.arange(rows, device=head.weight.device, dtype=torch.int64)
            # A dense head already owns the exact effective weights. Share its
            # storage and score it with the existing FP32 Tensor Core chain.
            dense = head.weight.detach() if self.reference_mma else _hot_rows(head, ids)
            self.register_buffer("dense", dense, persistent=False)
            global_scale = float(dense.abs().max().float().clamp_min(1e-12) / 2688)
            self.global_scale = global_scale
            for begin in range(0, rows, 512):
                values = dense[begin : begin + 512].float().reshape(-1, width // 16, 16)
                scale = (values.abs().amax(-1) / 6 / global_scale).to(
                    torch.float8_e4m3fn
                )
                effective = (
                    (scale.float() * global_scale).half().float().clamp_min(1e-12)
                )
                code = torch.bucketize(
                    (values.abs() / effective.unsqueeze(-1)).contiguous(), thresholds
                ).to(torch.uint8)
                code |= (values < 0).to(torch.uint8) * 8
                flat = code.flatten(1)
                packed[begin : begin + 512] = flat[:, ::2] | (flat[:, 1::2] << 4)
                raw_scales[begin : begin + 512] = scale
        codes, scales = torch.ops._C.nvfp4_qpn2_prepare_sm70(packed, raw_scales)
        del packed, raw_scales
        if (
            rows < 16384
            and hasattr(torch.ops._C, "nvfp4_qpn2_bundle_sm70")
            and rows % 32 == 0
            and width % 64 == 0
        ):
            codes, scales = torch.ops._C.nvfp4_qpn2_bundle_sm70(codes, scales)
        if head.weight.is_cuda:
            torch.accelerator.empty_cache()
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        logger.info_once(
            "SM70 MTP refined head enabled with full-vocabulary NVFP4 proposals "
            "and %d %soriginal-weight candidates per rank.",
            _draft_candidate_count(rows),
            "QPN8-FP8 (zero FP16 copy) " if self.qpn8_channel_fp8 else "",
        )

    @property
    def weight(self):
        return self.head.weight

    @property
    def quant_method(self):
        return self

    def apply(self, layer, x, bias=None):
        return self.head.quant_method.apply(self.head, x, bias)

    def maybe_get_sm70_lm_head_top1(self, hidden_states, bias=None):
        return None

    def maybe_get_sm70_lm_head_top1_pair(self, hidden_states, bias=None):
        if (
            bias is not None
            or hidden_states.ndim != 2
            or hidden_states.dtype != torch.float16
            or not 1 <= hidden_states.shape[0] <= _MAX_ROWS
        ):
            return None
        if self._hot_direct:
            return self.native_ops.invoke(
                torch.ops.vllm.sm70_mtp_hot_nvfp4_head,
                hidden_states,
                self.codes,
                self.scales,
                self.global_scale,
                self.hot_ids,
                self.native_ops.arguments,
            )
        if self.qpn8_channel_fp8:
            return self.native_ops.invoke(
                torch.ops.vllm.sm70_mtp_refined_head_qpn8_fp8,
                hidden_states,
                self.codes,
                self.scales,
                self.global_scale,
                self.qpn8_codes,
                self.qpn8_scales,
                self.start,
                self.native_ops.arguments,
            )
        return self.native_ops.invoke(
            torch.ops.vllm.sm70_mtp_refined_head,
            hidden_states,
            self.codes,
            self.scales,
            self.global_scale,
            self.dense,
            self.start,
            self.native_ops.arguments,
            self.reference_mma,
        )


def prepare_mtp_refined_head(
    head: nn.Module, vllm_config: VllmConfig
) -> MTPRefinedHead | None:
    """Prepare the qualified head using its actual vocabulary shard width."""
    weight = getattr(head, "weight", None)
    shard = getattr(head, "shard_indices", None)
    speculative = vllm_config.speculative_config
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or shard is None
        or not current_platform.is_device_capability(70)
        or envs.VLLM_BATCH_INVARIANT
        or vllm_config.model_config is None
        or vllm_config.model_config.dtype != torch.float16
        or vllm_config.lora_config is not None
        or speculative is None
        or speculative.method != "mtp"
        or speculative.draft_sample_method == "probabilistic"
        or _mtp_head_shard_rows(head) is None
    ):
        return None
    if weight.dtype == torch.float16 and not hasattr(
        torch.ops._C, "sm70_fp16_candidate_scores_out"
    ):
        logger.warning_once(
            "SM70 refined FP16 draft heads require the FP32 Tensor Core "
            "candidate scoring operator. Using the original head."
        )
        return None
    revision = getattr(torch.ops._C, "sm70_fp16_head_vocab_revision", None)
    if (
        weight.dtype == torch.float16
        and shard.org_vocab_end_index - shard.org_vocab_start_index > 65536
        and (revision is None or revision() < 1)
    ):
        return None
    if any(
        not hasattr(torch.ops._C, name)
        for name in ("nvfp4_qpn2_prepare_sm70", "nvfp4_qpn2_gemm_sm70_out")
    ):
        logger.warning_once("SM70 MTP refined head requires the NVFP4 QPN2 operators.")
        return None
    return MTPRefinedHead(head)


if hasattr(torch.ops._C, "sm70_compact_half_topk_ids_out"):

    @torch.library.register_fake("_C::sm70_compact_half_topk_ids_out")
    def _compact_half_topk_ids_fake(logits, partial, ids, k) -> None:
        return None

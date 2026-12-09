# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded vocabulary search for the original FP16 MTP target head.

For original weights W and QPN8 effective FP16 weights Q, Cauchy-Schwarz
bounds the score difference by ||x|| ||W-Q||. The stored coefficient also
covers arbitrary FP32 accumulation order and FP16 input subnormal flushing
for both projections. FP64 preparation rounds these positive coefficients
upward. Runtime bounds include input-norm and coarse-score rounding.

Candidates are selected by their upper bounds and scored from original weights
with FP32 Tensor Cores. The bounds include FP32 reduction-order differences.
A winner must strictly exceed every discarded upper
bound across TP ranks. Other rows execute the complete original-weight
projection before the normal global argmax. The device mask is graph-safe.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import torch
from torch import nn

import vllm.envs as envs
from vllm import _sm70_ops as sm70_ops
from vllm._sm70.policy import NativeBindings, call_native, register_policy_op
from vllm.config.sm70_native import capture_linear_native_config
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import (
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.qwen3_5_mtp_refined_head import (
    _score_id_keys,
    _topk_merge,
    _topk_stage,
)
from vllm.model_executor.models.qwen3_5_mtp_sm70_head import _mtp_head_shard_rows
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)
KEEP = 128
_CANDIDATE_TOPK_KEEP = 128
_MAX_BOUNDED_ROWS = 64

if hasattr(torch.ops._C, "sm70_bounded_upper_topk_out"):

    @torch.library.register_fake("_C::sm70_bounded_upper_topk_out")
    def _sm70_bounded_upper_topk_out_fake(
        x, coarse, coefficients, norms_out, ids_out, upper_out, valid_vocab, keep
    ):
        return None


if hasattr(torch.ops._C, "sm70_certify_local_topk_out"):

    @torch.library.register_fake("_C::sm70_certify_local_topk_out")
    def _sm70_certify_local_topk_out_fake(
        ids,
        scores,
        coarse,
        coefficients,
        norms,
        cert_vals,
        cert_ids,
        flags,
        k_req,
        start,
        tight_fp32,
    ):
        return None


if hasattr(torch.ops._C, "sm70_masked_topk_out"):

    @torch.library.register_fake("_C::sm70_masked_topk_out")
    def _sm70_masked_topk_out_fake(
        dense, flags, out_vals, out_ids, valid_vocab, k_req, start
    ):
        return None


if hasattr(torch.ops._C, "sm70_qpn8_m64_gemm_out"):

    @torch.library.register_fake("_C::sm70_qpn8_m64_gemm_out")
    def _sm70_qpn8_m64_gemm_out_fake(out, input, codes, group_scales):
        return None


@triton.jit
def _input_norms(X, Norms, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, Block)
    x = tl.load(X + row * Width + col, col < Width, 0).to(tl.float32)
    tiny = tl.where(tl.abs(x) < 0.00006103515625, x, 0.0)
    # 1 + 2^-10 covers even a serial 5120-term positive FP32 sum,
    # followed by sqrt and rounding. Nonfinite inputs force the dense path.
    norm = tl.sqrt(tl.sum(x * x, 0)) * 1.0009765625
    subnorm = tl.sqrt(tl.sum(tiny * tiny, 0)) * 1.0009765625
    bad = tl.sum(((x != x) | (tl.abs(x) == float("inf"))).to(tl.int32), 0) > 0
    tl.store(Norms + row * 2, tl.where(bad, float("inf"), norm))
    tl.store(Norms + row * 2 + 1, tl.where(bad, float("inf"), subnorm))


@triton.jit
def _compute_upper_bound(coarse, coefficient, norm_sum, xnorm, subnorm):
    error = (
        xnorm * coefficient
        + subnorm * norm_sum
        + tl.abs(coarse) * 0.0009765625
        + 0.000000059604644775390625
    )
    error = error * 1.0000038146972656
    upper = (coarse + error).to(tl.float16)
    bits = upper.to(tl.uint16, bitcast=True)
    next_bits = tl.where(upper < 0, bits - 1, bits + 1)
    next_bits = tl.where(upper == 0, 1, next_bits)
    next_bits = tl.where(upper == float("inf"), 0x7C00, next_bits)
    next_upper = next_bits.to(tl.uint16).to(tl.float16, bitcast=True)
    valid = (
        (coarse == coarse)
        & (tl.abs(coarse) != float("inf"))
        & (error == error)
        & (error != float("inf"))
    )
    return tl.where(valid, next_upper, float("inf"))


@triton.jit
def _upper_bounds(Coarse, Coeff, Norms, Upper, Vocab: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * 512 + tl.arange(0, 512)
    coarse = tl.load(Coarse + row * Vocab + col, col < Vocab, 0).to(tl.float32)
    coefficient = tl.load(Coeff + col * 2, col < Vocab, 0)
    norm_sum = tl.load(Coeff + col * 2 + 1, col < Vocab, 0)
    xnorm, subnorm = tl.load(Norms + row * 2), tl.load(Norms + row * 2 + 1)
    upper = _compute_upper_bound(coarse, coefficient, norm_sum, xnorm, subnorm)
    tl.store(Upper + row * Vocab + col, upper, col < Vocab)


@triton.jit
def _upper_topk_tiles(
    Coarse,
    Coeff,
    Norms,
    Upper,
    Scratch,
    Vocab: tl.constexpr,
    ValidVocab: tl.constexpr,
    Tiles: tl.constexpr,
    Keep: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
    StoreUpper: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * Block + tl.arange(0, Block)
    mask = col < Vocab
    valid_mask = col < ValidVocab
    coarse = tl.load(Coarse + row * Vocab + col, mask, 0).to(tl.float32)
    coefficient = tl.load(Coeff + col * 2, mask, 0)
    norm_sum = tl.load(Coeff + col * 2 + 1, mask, 0)
    xnorm, subnorm = tl.load(Norms + row * 2), tl.load(Norms + row * 2 + 1)
    upper = _compute_upper_bound(coarse, coefficient, norm_sum, xnorm, subnorm)
    if StoreUpper:
        tl.store(Upper + row * Vocab + col, upper, mask)
    values = tl.where(valid_mask, upper, -float("inf"))
    keys = _score_id_keys(values, col, WideIds)
    sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
    keys = tl.where(valid_mask, keys, sentinel)
    selected = tl.topk(keys, Keep)
    lane = tl.arange(0, Keep)
    tl.store(Scratch + row * Tiles * Keep + tile * Keep + lane, selected)


@triton.jit
def _finish_packet(
    Ids,
    Scores,
    Coarse,
    Coeff,
    Norms,
    Packet,
    Vocab: tl.constexpr,
    Keep: tl.constexpr,
    Start: tl.constexpr,
    Block: tl.constexpr,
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
    last = tl.load(Ids + row * Keep + Keep - 1)
    coarse = tl.load(Coarse + row * Vocab + last).to(tl.float32)
    coefficient = tl.load(Coeff + last * 2)
    norm_sum = tl.load(Coeff + last * 2 + 1)
    xnorm, subnorm = tl.load(Norms + row * 2), tl.load(Norms + row * 2 + 1)
    cutoff = _compute_upper_bound(coarse, coefficient, norm_sum, xnorm, subnorm).to(
        tl.float32
    )
    tl.store(Packet + row * 3, best)
    tl.store(Packet + row * 3 + 1, (best_id + Start).to(tl.float32))
    tl.store(Packet + row * 3 + 2, cutoff)


@triton.jit
def _candidate_packet(
    Pairs, Upper, Ids, Packet, Vocab: tl.constexpr, Keep: tl.constexpr
):
    row = tl.program_id(0)
    last = tl.load(Ids + row * Keep + Keep - 1)
    cutoff = tl.load(Upper + row * Vocab + last).to(tl.float32)
    tl.store(Packet + row * 3, tl.load(Pairs + row * 2))
    tl.store(Packet + row * 3 + 1, tl.load(Pairs + row * 2 + 1))
    tl.store(Packet + row * 3 + 2, cutoff)


@triton.jit
def _certify(Gathered, Flags, GlobalPairs, Ranks: tl.constexpr):
    row = tl.program_id(0)
    ranks = tl.arange(0, Ranks)
    value = tl.load(Gathered + row * Ranks * 3 + ranks * 3)
    ids = tl.load(Gathered + row * Ranks * 3 + ranks * 3 + 1).to(tl.int32)
    cutoff = tl.load(Gathered + row * Ranks * 3 + ranks * 3 + 2)
    best = tl.max(value, 0)
    best_id = tl.min(tl.where(value == best, ids, 2147483647), 0)
    valid = (
        tl.sum(((value != value) | (tl.abs(value) == float("inf"))).to(tl.int32), 0)
        == 0
    )
    flag = valid & (best > tl.max(cutoff, 0))
    tl.store(Flags + row, flag.to(tl.int32))
    tl.store(GlobalPairs + row * 2, best)
    tl.store(GlobalPairs + row * 2 + 1, best_id.to(tl.float32))


@triton.jit
def _masked_max_tiles(
    Dense,
    Flags,
    Scratch,
    Vocab: tl.constexpr,
    Tiles: tl.constexpr,
    WideIds: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    if tl.load(Flags + row) == 0:
        col = tile * 1024 + tl.arange(0, 1024)
        value = tl.load(Dense + row * Vocab + col, col < Vocab, -float("inf"))
        keys = _score_id_keys(value, col, WideIds)
        sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
        keys = tl.where(col < Vocab, keys, sentinel)
        tl.store(Scratch + row * Tiles + tile, tl.max(keys, 0))


@triton.jit
def _masked_max_finish(
    Dense,
    Flags,
    Scratch,
    GlobalPairs,
    Output,
    Vocab: tl.constexpr,
    Tiles: tl.constexpr,
    Start: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(Flags + row) != 0:
        value = tl.load(GlobalPairs + row * 2)
        token = tl.load(GlobalPairs + row * 2 + 1)
    else:
        offsets = tl.arange(0, Block)
        sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
        key = tl.max(
            tl.load(Scratch + row * Tiles + offsets, offsets < Tiles, sentinel), 0
        )
        id_mask: tl.constexpr = 0xFFFFFFFF if WideIds else 65535
        local_id = id_mask - (key & id_mask)
        value = tl.load(Dense + row * Vocab + local_id).to(tl.float32)
        token = (local_id + Start).to(tl.float32)
    tl.store(Output + row * 2, value)
    tl.store(Output + row * 2 + 1, token)


@triton.jit
def _unpack_score_id_keys(keys, WideIds: tl.constexpr):
    if WideIds:
        ukeys = keys.to(tl.uint64, bitcast=True)
        local_ids = (0xFFFFFFFF - (ukeys & 0xFFFFFFFF)).to(tl.int64)
        ordered = (((ukeys >> 32) & 0xFFFF) ^ 0x8000).to(tl.uint32)
    else:
        ukeys = keys.to(tl.uint32, bitcast=True)
        local_ids = (65535 - (ukeys & 0xFFFF)).to(tl.int64)
        ordered = (((ukeys >> 16) & 0xFFFF) ^ 0x8000).to(tl.uint32)
    fp16_bits = tl.where(ordered >= 0x8000, ordered ^ 0x8000, (~ordered) & 0xFFFF)
    fp16_bits = tl.where(ordered == 0xFFFF, 0x7E00, fp16_bits)
    vals = fp16_bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    return vals, local_ids


@triton.jit
def _certify_local_topk(
    Ids,
    Scores,
    Coarse,
    Coeff,
    Norms,
    CertVals,
    CertIds,
    Flags,
    Vocab: tl.constexpr,
    CandKeep: tl.constexpr,
    KReq: tl.constexpr,
    KPow2: tl.constexpr,
    Start: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
    TightFp32: tl.constexpr = False,
):
    row = tl.program_id(0)
    lane = tl.arange(0, Block)
    in_cand = lane < CandKeep
    cand_scores = tl.load(Scores + row * CandKeep + lane, in_cand, other=-float("inf"))
    cand_ids = tl.load(Ids + row * CandKeep + lane, in_cand, other=0)
    cand_f32 = cand_scores.to(tl.float32)
    bad = in_cand & ((cand_f32 != cand_f32) | (tl.abs(cand_f32) == float("inf")))
    valid = tl.sum(bad.to(tl.int32), 0) == 0

    keys = _score_id_keys(cand_scores, cand_ids, WideIds)
    sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
    keys = tl.where(in_cand, keys, sentinel)
    top_keys = tl.topk(keys, KPow2)
    top_vals, top_local_ids = _unpack_score_id_keys(top_keys, WideIds)

    out_lane = tl.arange(0, KPow2)
    kth_val = tl.sum(tl.where(out_lane == (KReq - 1), top_vals, 0.0), 0)
    last = tl.load(Ids + row * CandKeep + CandKeep - 1)
    coarse = tl.load(Coarse + row * Vocab + last).to(tl.float32)
    coefficient = tl.load(Coeff + last * 2)
    norm_sum = tl.load(Coeff + last * 2 + 1)
    xnorm, subnorm = tl.load(Norms + row * 2), tl.load(Norms + row * 2 + 1)
    cutoff = _compute_upper_bound(coarse, coefficient, norm_sum, xnorm, subnorm).to(
        tl.float32
    )
    if TightFp32:
        # Account for up to 1 FP16 ULP (2^-10 relative + 2^-14 subnormal)
        # between FP16-rounded kth_val and exact FP32 logit before certifying.
        cutoff = cutoff + tl.abs(cutoff) * 0.0009765625 + 6.103515625e-5
    flag = valid & (cutoff == cutoff) & (cutoff != float("inf")) & (kth_val > cutoff)
    tl.store(Flags + row, flag.to(tl.int32))
    out_mask = out_lane < KReq
    tl.store(CertVals + row * KReq + out_lane, top_vals, out_mask)
    tl.store(CertIds + row * KReq + out_lane, top_local_ids + Start, out_mask)


@triton.jit
def _masked_topk_tiles(
    Dense,
    Flags,
    Scratch,
    Vocab: tl.constexpr,
    ValidVocab: tl.constexpr,
    Tiles: tl.constexpr,
    Keep: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    if tl.load(Flags + row) == 0:
        offsets = tile * Block + tl.arange(0, Block)
        valid_mask = offsets < ValidVocab
        values = tl.load(Dense + row * Vocab + offsets, valid_mask, other=-float("inf"))
        keys = _score_id_keys(values, offsets, WideIds)
        sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
        keys = tl.where(valid_mask, keys, sentinel)
        selected = tl.topk(keys, Keep)
        lane = tl.arange(0, Keep)
        tl.store(Scratch + row * Tiles * Keep + tile * Keep + lane, selected)


@triton.jit
def _masked_topk_stage(
    Flags,
    Src,
    Dst,
    Count: tl.constexpr,
    Stages: tl.constexpr,
    Keep: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
):
    row, stage = tl.program_id(0), tl.program_id(1)
    if tl.load(Flags + row) == 0:
        offsets = stage * Block + tl.arange(0, Block)
        sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
        keys = tl.load(Src + row * Count + offsets, offsets < Count, sentinel)
        selected = tl.topk(keys, Keep)
        lane = tl.arange(0, Keep)
        tl.store(Dst + row * Stages * Keep + stage * Keep + lane, selected)


@triton.jit
def _masked_topk_finish(
    Flags,
    Scratch,
    OutVals,
    OutIds,
    Count: tl.constexpr,
    KReq: tl.constexpr,
    KPow2: tl.constexpr,
    Start: tl.constexpr,
    Block: tl.constexpr,
    WideIds: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(Flags + row) == 0:
        offsets = tl.arange(0, Block)
        sentinel: tl.constexpr = -9223372036854775808 if WideIds else -2147483648
        keys = tl.load(Scratch + row * Count + offsets, offsets < Count, sentinel)
        top_keys = tl.topk(keys, KPow2)
        top_vals, top_local_ids = _unpack_score_id_keys(top_keys, WideIds)
        out_lane = tl.arange(0, KPow2)
        out_mask = out_lane < KReq
        tl.store(OutVals + row * KReq + out_lane, top_vals, out_mask)
        tl.store(OutIds + row * KReq + out_lane, top_local_ids + Start, out_mask)


def _prepare_proposal(weight, native_ops):
    """Compute exact QPN8 effective weights and upward-rounded coefficients.

    Uses per-row K=128 signed INT8 QPN8 when K >= 256 and K % 128 == 0, which
    shrinks the Cauchy-Schwarz residual ||W - Q|| by ~20-30x at the same 1-byte
    weight bandwidth, keeping certification rates near 100% with zero bias.
    """
    vocab, width = weight.shape
    use_row_group_int8 = width >= 256 and width % 128 == 0
    coefficients = torch.empty(vocab, 2, device=weight.device, dtype=torch.float32)
    epsilon = 2**-23
    gamma = (2 * width * epsilon) / (1 - 2 * width * epsilon)
    if use_row_group_int8:
        k_groups = width // 128
        quant = torch.empty_like(weight, dtype=torch.int8)
        scales = torch.empty(vocab, k_groups, device=weight.device, dtype=torch.float32)
        for begin in range(0, vocab, 512):
            original = weight[begin : begin + 512]
            grouped = original.float().reshape(original.shape[0], k_groups, 128)
            scale = grouped.abs().amax(dim=-1) / 127.0
            safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            q = (
                torch.round(grouped / safe_scale.unsqueeze(-1))
                .clamp_(-127.0, 127.0)
                .to(torch.int8)
            )
            stored_scale = (scale * 128.0).clamp(-65504.0, 65504.0).half().float()
            represented = (
                ((q.float() / 128.0) * stored_scale.unsqueeze(-1))
                .half()
                .reshape(original.shape[0], width)
            )
            quant[begin : begin + 512] = q.reshape(original.shape[0], width)
            scales[begin : begin + 512] = scale
            residual = (original.double() - represented.double()).norm(dim=-1)
            norm_sum = original.double().norm(dim=-1) + represented.double().norm(
                dim=-1
            )
            subnorm_sum = torch.where(
                original.abs() < 2**-14, original, 0
            ).double().norm(dim=-1) + torch.where(
                represented.abs() < 2**-14, represented, 0
            ).double().norm(dim=-1)
            exact = torch.stack(
                (residual + gamma * norm_sum + subnorm_sum, norm_sum), -1
            )
            rounded = torch.nextafter(
                exact.float(), torch.full_like(exact.float(), float("inf"))
            )
            coefficients[begin : begin + 512] = rounded
    else:
        quant = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
        scales = torch.empty(vocab, 1, device=weight.device, dtype=torch.float32)
        for begin in range(0, vocab, 512):
            original = weight[begin : begin + 512]
            scale = original.float().abs().amax(-1, keepdim=True) / 448
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            codes = (original.float() / scale).to(torch.float8_e4m3fn)
            represented = ((codes.float() / 256) * (scale * 256).half().float()).half()
            quant[begin : begin + 512], scales[begin : begin + 512] = codes, scale
            residual = (original.double() - represented.double()).norm(dim=-1)
            norm_sum = original.double().norm(dim=-1) + represented.double().norm(
                dim=-1
            )
            subnorm_sum = torch.where(
                original.abs() < 2**-14, original, 0
            ).double().norm(dim=-1) + torch.where(
                represented.abs() < 2**-14, represented, 0
            ).double().norm(dim=-1)
            exact = torch.stack(
                (residual + gamma * norm_sum + subnorm_sum, norm_sum), -1
            )
            rounded = torch.nextafter(
                exact.float(), torch.full_like(exact.float(), float("inf"))
            )
            coefficients[begin : begin + 512] = rounded
    raw_scales = scales
    codes, scales = native_ops.fp8_qpn8_prepare_sm70(quant, raw_scales)
    del quant, raw_scales
    if weight.is_cuda:
        torch.accelerator.empty_cache()
    return codes, scales, coefficients


def _proposal(
    x,
    codes,
    scales,
    coefficients,
    native_policy=(),
    *,
    return_upper=True,
    keep: int = KEEP,
    valid_vocab: int | None = None,
):
    rows, vocab = x.size(0), codes.numel() // x.size(1)
    if valid_vocab is None:
        valid_vocab = vocab
    assert 32 <= vocab <= 2147483647
    coarse = torch.empty(rows, vocab, device=x.device, dtype=torch.float16)
    is_row_group_int8 = scales.ndim == 2 and scales.size(0) > 1
    chunk_step = 64 if (is_row_group_int8 and x.size(1) == 2048) else 40
    if (
        41 <= rows <= 64
        and not is_row_group_int8
        and not native_policy
        and x.is_cuda
        and x.dtype == torch.float16
        and x.size(1) >= 256
        and (x.size(1) % 256 == 0)
        and (vocab % 32 == 0)
        and hasattr(torch.ops._C, "sm70_qpn8_m64_gemm_out")
        and current_platform.is_device_capability(70, device_id=x.device.index)
    ):
        torch.ops._C.sm70_qpn8_m64_gemm_out(coarse, x.contiguous(), codes, scales)
    else:
        for start in range(0, rows, chunk_step):
            stop = min(start + chunk_step, rows)
            chunk_rows = stop - start
            prefetch = (
                not is_row_group_int8
                and vocab < 65536
                and chunk_rows <= (8 if x.size(1) in (2048, 2560) else 16)
            )
            if x.size(1) == 2048:
                split_k = 8 if chunk_rows <= 8 else 16
                nacc = 1 if chunk_rows <= 8 else 2
            else:
                split_k = 8 if (x.size(1) == 2560 and chunk_rows <= 16) else 16
                nacc = 1 if (vocab >= 65536 and chunk_rows <= 16) else 2
            call_native(
                sm70_ops.fp8_qpn8_gemm_sm70_out,
                native_policy,
                coarse[start:stop],
                x[start:stop],
                codes,
                scales,
                split_k,
                nacc,
                True,
                prefetch,
            )
    norms = torch.empty(rows, 2, device=x.device, dtype=torch.float32)
    upper = torch.empty_like(coarse) if return_upper else None
    ids = torch.empty(rows, keep, device=x.device, dtype=torch.int32)
    if (
        x.is_cuda
        and x.dtype == torch.float16
        and coarse.dtype == torch.float16
        and coefficients.dtype == torch.float32
        and keep in (32, 64, 128)
        and keep <= valid_vocab <= vocab <= 524288
        and hasattr(torch.ops._C, "sm70_bounded_upper_topk_out")
        and current_platform.is_device_capability(70, device_id=x.device.index)
    ):
        torch.ops._C.sm70_bounded_upper_topk_out(
            x.contiguous(),
            coarse,
            coefficients.contiguous(),
            norms,
            ids,
            upper,
            int(valid_vocab),
            int(keep),
        )
        return coarse, norms, upper, ids
    norm_block = max(1024, triton.next_power_of_2(x.size(1)))
    _input_norms[(rows,)](
        x, norms, x.size(1), norm_block, num_warps=4 if norm_block <= 4096 else 8
    )
    wide_ids = vocab > 65536
    tile_block = 2048 if (keep <= 32 and vocab > 32768) else 1024
    tiles = triton.cdiv(vocab, tile_block)
    count = tiles * keep
    scratch = torch.empty(
        rows,
        count,
        device=x.device,
        dtype=torch.int64 if wide_ids else torch.int32,
    )
    _upper_topk_tiles[(rows, tiles)](
        coarse,
        coefficients,
        norms,
        upper,
        scratch,
        vocab,
        valid_vocab,
        tiles,
        keep,
        tile_block,
        wide_ids,
        return_upper,
        num_warps=8 if (tile_block > 1024 or keep > 64) else 4,
    )
    while count > 1024:
        stages = triton.cdiv(count, 1024)
        reduced = torch.empty(rows, stages * keep, device=x.device, dtype=scratch.dtype)
        _topk_stage[(rows, stages)](
            scratch,
            reduced,
            count,
            stages,
            keep,
            1024,
            wide_ids,
            num_warps=8 if keep > 64 else 4,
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
        num_warps=4 if (merge_block <= 1024 and keep <= 64) else 8,
    )
    return coarse, norms, upper, ids


def _gather_bounded_packet(packet: torch.Tensor) -> torch.Tensor:
    if model_parallel_is_initialized():
        tp_group = get_tp_group()
        world_size = tp_group.world_size
        if world_size == 1:
            return packet
        ca = getattr(tp_group.device_communicator, "ca_comm", None)
        if (
            ca is not None
            and not ca.disabled
            and packet.is_cuda
            and (not torch.cuda.is_current_stream_capturing() or ca._IS_CAPTURING)
        ):
            rows = packet.size(0)
            stacked = packet.new_zeros((world_size, rows, 4))
            stacked[tp_group.rank_in_group, :, :3].copy_(packet)
            if ca.should_custom_ar(stacked):
                reduced = ca.custom_all_reduce(stacked)
                if reduced is not None:
                    return reduced[:, :, :3].movedim(0, 1).reshape(rows, world_size * 3)
    return tensor_model_parallel_all_gather(packet, dim=-1)


def _bounded_pair(
    x,
    weight,
    codes,
    scales,
    coefficients,
    start,
    native_policy=(),
    *,
    return_upper=True,
):
    x = x.contiguous()
    rows, vocab = x.size(0), weight.size(0)
    coarse, norms, upper, ids = _proposal(
        x, codes, scales, coefficients, native_policy, return_upper=return_upper
    )
    scores = torch.empty(rows, KEEP, device=x.device, dtype=torch.float16)
    torch.ops._C.sm70_fp16_candidate_scores_out(scores, x, weight, ids, True)
    packet = torch.empty(rows, 3, device=x.device, dtype=torch.float32)
    _finish_packet[(rows,)](
        ids,
        scores,
        coarse,
        coefficients,
        norms,
        packet,
        vocab,
        KEEP,
        start,
        max(32, triton.next_power_of_2(KEEP)),
        num_warps=2 if KEEP > 32 else 1,
    )
    gathered = _gather_bounded_packet(packet)
    flags = torch.empty(rows, device=x.device, dtype=torch.int32)
    global_pairs = torch.empty((rows, 2), device=x.device, dtype=torch.float32)
    _certify[(rows,)](gathered, flags, global_pairs, gathered.size(1) // 3, num_warps=1)
    dense = coarse
    torch.ops._C.sm70_fp16_masked_head_out(dense, x, weight, flags, True)
    tiles = triton.cdiv(vocab, 1024)
    wide_ids = vocab > 65536
    scratch = torch.empty(
        rows, tiles, device=x.device, dtype=torch.int64 if wide_ids else torch.int32
    )
    output = torch.empty_like(global_pairs)
    _masked_max_tiles[(rows, tiles)](
        dense, flags, scratch, vocab, tiles, wide_ids, num_warps=4
    )
    _masked_max_finish[(rows,)](
        dense,
        flags,
        scratch,
        global_pairs,
        output,
        vocab,
        tiles,
        start,
        triton.next_power_of_2(tiles),
        wide_ids,
        num_warps=2,
    )
    return output, flags, upper


def _bounded_head(x, weight, codes, scales, coefficients, start, native_policy=None):
    return _bounded_pair(
        x,
        weight,
        codes,
        scales,
        coefficients,
        start,
        native_policy,
        return_upper=False,
    )[0]


def _bounded_head_fake(
    x, weight, codes, scales, coefficients, start, native_policy=None
):
    return x.new_empty((x.shape[0], 2), dtype=torch.float32)


register_policy_op(
    "sm70_mtp_bounded_target_head",
    "(Tensor x, Tensor weight, Tensor codes, Tensor scales, Tensor coefficients, "
    "int start, str[]? native_policy=None) -> Tensor",
    _bounded_head,
    _bounded_head_fake,
)


def _bounded_local_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    coefficients: torch.Tensor,
    start: int,
    valid_vocab: int,
    k_req: int,
    native_policy=None,
    fp32_logits: bool = False,
    defer_sentinel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    rows, vocab = x.size(0), weight.size(0)
    cand_keep = _CANDIDATE_TOPK_KEEP
    coarse, norms, _, ids = _proposal(
        x,
        codes,
        scales,
        coefficients,
        native_policy or (),
        return_upper=False,
        keep=cand_keep,
        valid_vocab=valid_vocab,
    )
    scores = torch.empty(rows, cand_keep, device=x.device, dtype=torch.float16)
    torch.ops._C.sm70_fp16_candidate_scores_out(scores, x, weight, ids, True)

    out_vals = torch.empty(rows, k_req, device=x.device, dtype=torch.float32)
    out_ids = torch.empty(rows, k_req, device=x.device, dtype=torch.int64)
    flags = torch.empty(rows, device=x.device, dtype=torch.int32)
    is_sm70 = x.is_cuda and current_platform.is_device_capability(
        70, device_id=x.device.index
    )
    if (
        is_sm70
        and 1 <= cand_keep <= 128
        and 1 <= k_req <= cand_keep
        and vocab <= 524288
        and hasattr(torch.ops._C, "sm70_certify_local_topk_out")
    ):
        rev_fn = getattr(torch.ops._C, "sm70_fp16_head_vocab_revision", None)
        can_defer_fp32 = not fp32_logits or (rev_fn is not None and int(rev_fn()) >= 5)
        use_defer = bool(defer_sentinel and can_defer_fp32 and k_req == 24)
        torch.ops._C.sm70_certify_local_topk_out(
            ids,
            scores,
            coarse,
            coefficients.contiguous(),
            norms,
            out_vals,
            out_ids,
            flags,
            -int(k_req) if use_defer else int(k_req),
            int(start),
            bool(fp32_logits),
        )
        if use_defer:
            if fp32_logits:
                from vllm.model_executor.kernels.lm_head.fp32 import (
                    indexed_fp32_logits,
                )

                indexed_fp32_logits(x, weight, out_ids, out_vals, start=start)
            return out_vals, out_ids
    else:
        k_pow2 = max(2, triton.next_power_of_2(k_req))
        wide_ids = vocab > 65536
        cand_block = max(64, triton.next_power_of_2(cand_keep))
        _certify_local_topk[(rows,)](
            ids,
            scores,
            coarse,
            coefficients,
            norms,
            out_vals,
            out_ids,
            flags,
            vocab,
            cand_keep,
            k_req,
            k_pow2,
            start,
            cand_block,
            wide_ids,
            fp32_logits,
            num_warps=4,
        )

    dense = coarse
    torch.ops._C.sm70_fp16_masked_head_out(dense, x, weight, flags, True)
    if (
        is_sm70
        and 1 <= k_req <= 64
        and k_req <= valid_vocab <= vocab <= 524288
        and hasattr(torch.ops._C, "sm70_masked_topk_out")
    ):
        torch.ops._C.sm70_masked_topk_out(
            dense,
            flags,
            out_vals,
            out_ids,
            int(valid_vocab),
            int(k_req),
            int(start),
        )
    else:
        k_pow2 = max(2, triton.next_power_of_2(k_req))
        wide_ids = vocab > 65536
        tiles = triton.cdiv(vocab, 1024)
        count = tiles * k_pow2
        scratch = torch.empty(
            rows,
            count,
            device=x.device,
            dtype=torch.int64 if wide_ids else torch.int32,
        )
        _masked_topk_tiles[(rows, tiles)](
            dense,
            flags,
            scratch,
            vocab,
            valid_vocab,
            tiles,
            k_pow2,
            1024,
            wide_ids,
            num_warps=4,
        )
        while count > 1024:
            stages = triton.cdiv(count, 1024)
            reduced = torch.empty(
                rows, stages * k_pow2, device=x.device, dtype=scratch.dtype
            )
            _masked_topk_stage[(rows, stages)](
                flags,
                scratch,
                reduced,
                count,
                stages,
                k_pow2,
                1024,
                wide_ids,
                num_warps=4,
            )
            scratch = reduced
            count = stages * k_pow2
        merge_block = max(64, triton.next_power_of_2(count))
        _masked_topk_finish[(rows,)](
            flags,
            scratch,
            out_vals,
            out_ids,
            count,
            k_req,
            k_pow2,
            start,
            merge_block,
            wide_ids,
            num_warps=4 if merge_block <= 1024 else 8,
        )
    if fp32_logits:
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm.model_executor.kernels.lm_head.fp32 import indexed_fp32_logits

        indexed_fp32_logits(x, weight, out_ids, out_vals, start=start)
        # Re-sort descending by exact FP32 logits only when TP=1; TP>1 callers
        # immediately gather all shards and run global sort_topk_with_vocab_ties.
        if get_tensor_model_parallel_world_size() == 1:
            out_vals, order = torch.sort(out_vals, dim=-1, descending=True, stable=True)
            out_ids = out_ids.gather(-1, order)
    return out_vals, out_ids


class MTPBoundedTargetHead(nn.Module):
    """Preserve the dense head while owning disposable search weights."""

    @torch.inference_mode()
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head
        self.shard_indices = head.shard_indices
        self.start = self.shard_indices.org_vocab_start_index
        self._fp32_logits = bool(
            getattr(
                getattr(head, "_sm70_lm_head_state", None),
                "_sm70_dflash2_fp32_logits",
                False,
            )
        )
        self.native_ops = NativeBindings(capture_linear_native_config("fp8").values)
        codes, scales, coefficients = _prepare_proposal(
            head.weight.detach(), self.native_ops
        )
        head.weight._sm70_shared_qpn8 = (codes, scales)
        head._sm70_bounded_head_ref = weakref.ref(self)
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer("coefficients", coefficients, persistent=False)

    @property
    def weight(self):
        return self.head.weight

    @property
    def num_embeddings_padded(self):
        return self.head.num_embeddings_padded

    @property
    def quant_method(self):
        return self

    def apply(self, layer, x, bias=None):
        return self.head.quant_method.apply(self.head, x, bias)

    def maybe_get_sm70_lm_head_top1(self, hidden_states, bias=None):
        return self.head.maybe_get_sm70_lm_head_top1(hidden_states, bias)

    def maybe_get_sm70_dflash2_top20(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
        bias: torch.Tensor | None = None,
        *,
        defer_sentinel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        width = int(self.weight.shape[1])
        if (
            bias is not None
            or hidden_states.ndim < 2
            or width not in (2048, 2560, 5120)
            or hidden_states.shape[-1] != width
            or hidden_states.dtype != torch.float16
            or hidden_states.device != self.weight.device
        ):
            return None
        if width in (2048, 2560):
            revision = getattr(torch.ops._C, "sm70_fp16_head_vocab_revision", None)
            min_rev = 3 if width == 2048 else 2
            if revision is None or int(revision()) < min_rev:
                return None
        x_2d = hidden_states.reshape(-1, width)
        rows = int(x_2d.shape[0])
        vocab = int(self.weight.shape[0])
        num_pad = int(getattr(self.shard_indices, "num_org_vocab_padding", 0))
        valid_vocab = vocab - num_pad
        k_req = min(int(top_k), valid_vocab)
        max_rows = _MAX_BOUNDED_ROWS
        if (
            not 1 <= rows <= max_rows
            or not 1 <= k_req <= 64
            or valid_vocab < _CANDIDATE_TOPK_KEEP
        ):
            return None
        vals, ids = self.native_ops.invoke(
            _bounded_local_topk,
            x_2d,
            self.weight,
            self.codes,
            self.scales,
            self.coefficients,
            self.start,
            valid_vocab,
            k_req,
            self.native_ops.arguments,
            self._fp32_logits,
            defer_sentinel,
        )
        out_shape = (*hidden_states.shape[:-1], k_req)
        return vals.reshape(out_shape), ids.reshape(out_shape)

    def _run_bounded_target_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.native_ops.invoke(
            torch.ops.vllm.sm70_mtp_bounded_target_head,
            hidden_states,
            self.weight,
            self.codes,
            self.scales,
            self.coefficients,
            self.start,
            self.native_ops.arguments,
        )

    def maybe_get_sm70_dflash2_draft_topk(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
        bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Fast draft-only exact FP32 top-k rerank reusing the shared QPN8 pack.

        Skips target-only Cauchy-Schwarz certification & masked fallback kernels
        on the draft model while preserving exact FP32 logits for top-k candidates.
        """
        width = int(self.weight.shape[1])
        if (
            bias is not None
            or hidden_states.ndim < 2
            or width not in (2048, 2560, 5120)
            or hidden_states.shape[-1] != width
            or hidden_states.dtype != torch.float16
            or hidden_states.device != self.weight.device
        ):
            return None
        num_pad = int(getattr(self.shard_indices, "num_org_vocab_padding", 0))
        if num_pad != 0:
            return None
        x_2d = hidden_states.reshape(-1, width).contiguous()
        rows = int(x_2d.shape[0])
        vocab = int(self.weight.shape[0])
        k_req = min(int(top_k), vocab)
        if not 1 <= rows <= 64 or not 1 <= k_req <= 24:
            return None
        from vllm.model_executor.kernels.lm_head.fp32 import indexed_fp32_logits
        from vllm.model_executor.layers.sm70_compact_topk import compact_half_topk

        is_row_group_int8 = self.scales.ndim == 2 and self.scales.size(0) > 1
        is_row_group_int8_k2048 = x_2d.size(1) == 2048 and is_row_group_int8

        def _draft_qpn8_params(chunk_rows: int) -> tuple[int, int]:
            if width == 2048:
                return (8 if chunk_rows <= 8 else 16), (1 if chunk_rows <= 8 else 2)
            split_k = 8 if (width == 2560 and chunk_rows <= 16) else 16
            nacc = 1 if (vocab >= 65536 and chunk_rows <= 16) else 2
            return split_k, nacc

        if rows <= 40 or (rows <= 64 and is_row_group_int8_k2048):
            coarse = torch.empty((rows, vocab), device=x_2d.device, dtype=torch.float16)
            split_k, nacc = _draft_qpn8_params(rows)
            self.native_ops.invoke(
                call_native,
                sm70_ops.fp8_qpn8_gemm_sm70_out,
                self.native_ops.arguments,
                coarse,
                x_2d,
                self.codes,
                self.scales,
                split_k,
                nacc,
                True,
                False,
            )
        elif (
            not is_row_group_int8
            and vocab % 32 == 0
            and not self.native_ops.arguments
            and hasattr(torch.ops._C, "sm70_qpn8_m64_gemm_out")
        ):
            coarse = torch.empty((rows, vocab), device=x_2d.device, dtype=torch.float16)
            torch.ops._C.sm70_qpn8_m64_gemm_out(coarse, x_2d, self.codes, self.scales)
        else:
            coarse = torch.empty((rows, vocab), device=x_2d.device, dtype=torch.float16)
            for start in range(0, rows, 32):
                stop = min(start + 32, rows)
                chunk_rows = stop - start
                split_k, nacc = _draft_qpn8_params(chunk_rows)
                self.native_ops.invoke(
                    call_native,
                    sm70_ops.fp8_qpn8_gemm_sm70_out,
                    self.native_ops.arguments,
                    coarse[start:stop],
                    x_2d[start:stop],
                    self.codes,
                    self.scales,
                    split_k,
                    nacc,
                    True,
                    False,
                )
        cand_ids = None
        if (
            k_req <= 24
            and 64 <= vocab <= 131072
            and coarse.stride(1) == 1
            and hasattr(torch.ops._C, "sm70_compact_half_topk_ids_out")
        ):
            cand_k = 32
            if vocab <= 65535:
                partial = torch.empty(
                    (rows, ((vocab + 1023) // 1024) * cand_k),
                    dtype=torch.uint32,
                    device=x_2d.device,
                )
            else:
                partial = torch.empty(
                    (rows, ((vocab + 2047) // 2048) * cand_k),
                    dtype=torch.int64,
                    device=x_2d.device,
                )
            cand_ids_i32 = torch.empty(
                (rows, cand_k), dtype=torch.int32, device=x_2d.device
            )
            torch.ops._C.sm70_compact_half_topk_ids_out(
                coarse, partial, cand_ids_i32, cand_k
            )
            if (
                hasattr(torch.ops._C, "sm70_small_topk_f32_out")
                and hasattr(torch.ops._C, "sm70_indexed_fp32_logits_out")
                and rows <= 64
                and cand_k <= 128
                and k_req <= 32
            ):
                cand_ids = cand_ids_i32
            else:
                cand_ids = cand_ids_i32.to(torch.int64)
        if cand_ids is None:
            selected = compact_half_topk(coarse)
            if selected is None:
                return None
            _, cand_ids = selected
            cand_ids = cand_ids.contiguous()
        cand_fp32 = torch.empty(
            (rows, cand_ids.shape[1]), device=x_2d.device, dtype=torch.float32
        )
        indexed_fp32_logits(x_2d, self.weight, cand_ids, cand_fp32)
        if (
            rows <= 64
            and cand_ids.shape[1] <= 128
            and k_req <= 32
            and hasattr(torch.ops._C, "sm70_small_topk_f32_out")
        ):
            vals = torch.empty((rows, k_req), device=x_2d.device, dtype=torch.float32)
            ids = torch.empty((rows, k_req), device=x_2d.device, dtype=torch.int64)
            torch.ops._C.sm70_small_topk_f32_out(
                cand_fp32, cand_ids, vals, ids, k_req, int(self.start)
            )
        else:
            vals, pos = torch.topk(cand_fp32, k=k_req, dim=-1)
            ids = cand_ids.gather(-1, pos) + self.start
        out_shape = (*hidden_states.shape[:-1], k_req)
        return vals.reshape(out_shape), ids.reshape(out_shape)

    def maybe_get_sm70_lm_head_top1_pair(self, hidden_states, bias=None):
        width = int(self.weight.shape[1])
        if (
            bias is not None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] not in (2048, 2560, 5120)
            or hidden_states.shape[1] != width
            or not 1 <= hidden_states.shape[0] <= _MAX_BOUNDED_ROWS
            or hidden_states.dtype != torch.float16
            or hidden_states.device != self.weight.device
        ):
            return None
        if width == 2048 and hidden_states.shape[0] > 16:
            vocab = int(self.weight.shape[0])
            num_pad = int(getattr(self.shard_indices, "num_org_vocab_padding", 0))
            valid_vocab = vocab - num_pad
            if (
                valid_vocab >= _CANDIDATE_TOPK_KEEP
                and vocab <= 524288
                and hasattr(torch.ops._C, "sm70_bounded_upper_topk_out")
                and hasattr(torch.ops._C, "sm70_certify_local_topk_out")
                and hasattr(torch.ops._C, "sm70_masked_topk_out")
            ):
                vals, ids = self.native_ops.invoke(
                    _bounded_local_topk,
                    hidden_states,
                    self.weight,
                    self.codes,
                    self.scales,
                    self.coefficients,
                    self.start,
                    valid_vocab,
                    1,
                    self.native_ops.arguments,
                    False,
                    False,
                )
                return torch.stack([vals.squeeze(-1), ids.squeeze(-1).float()], dim=-1)
            logits = torch.mm(hidden_states, self.weight.t())
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")
            vals, ids = logits.max(dim=-1)
            return torch.stack([vals.float(), (ids + self.start).float()], dim=-1)
        return self._run_bounded_target_head(hidden_states)


def prepare_mtp_bounded_target_head(
    head: nn.Module, config: VllmConfig
) -> MTPBoundedTargetHead | None:
    weight = getattr(head, "weight", None)
    shard = getattr(head, "shard_indices", None)
    speculative = config.speculative_config
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.dtype != torch.float16
        or weight.ndim != 2
        or weight.shape[1] not in (2048, 2560, 5120)
        or not weight.is_contiguous()
        or shard is None
        or not isinstance(
            getattr(head, "quant_method", None), UnquantizedEmbeddingMethod
        )
        or not current_platform.is_device_capability(70)
        or envs.VLLM_BATCH_INVARIANT
        or config.lora_config is not None
        or speculative is None
        or speculative.method not in ("mtp", "dflash", "dflash2")
        or (
            speculative.method == "mtp"
            and speculative.draft_sample_method == "probabilistic"
        )
        or _mtp_head_shard_rows(head, embedding_dims=(2048, 2560, 5120))
        != weight.shape[0]
    ):
        return None
    # Old extensions only accept the original shard width. Keep their dense
    # fallback instead of admitting a wider shard to an incompatible binary.
    revision = getattr(torch.ops._C, "sm70_fp16_head_vocab_revision", None)
    rev = 0 if revision is None else int(revision())
    if weight.shape[1] == 2048 and rev < 3:
        return None
    if weight.shape[1] == 2560 and rev < 2:
        return None
    if weight.shape[0] != 62080 and rev < 1:
        return None
    state = getattr(head, "_sm70_lm_head_state", None)
    if getattr(state, "_sm70_f16_prepared", False) or getattr(
        state, "_sm70_dflash2_qpn8_rerank_prepared", False
    ):
        return None
    required = (
        "sm70_fp16_candidate_scores_out",
        "sm70_fp16_masked_head_out",
        "fp8_qpn8_prepare_sm70",
        "fp8_qpn8_gemm_sm70_out",
    )
    if any(not hasattr(torch.ops._C, name) for name in required):
        logger.warning_once(
            "SM70 bounded target head operators are unavailable. Using the dense head."
        )
        return None
    if not bool(torch.isfinite(weight).all()):
        logger.warning_once(
            "SM70 bounded target head requires finite weights. Using the dense head."
        )
        return None
    prepared = MTPBoundedTargetHead(head)
    logger.info_once(
        "SM70 MTP bounded target head prepared with original FP16 scoring "
        "and device-side full-vocabulary fallback."
    )
    return prepared

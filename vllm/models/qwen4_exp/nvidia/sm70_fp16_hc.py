# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in fused checkpoint-FP16 HyperConnection decode route for SM70."""

from __future__ import annotations

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics
from vllm.config import get_current_vllm_config
from vllm.config.execution_policy import layer_policy
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.fp16_gemv_silu import Sm70Fp16GemvSiluKernel
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .sm70_fp16_gemv import (
    Qwen38SM70FP16LinearMethod,
    _batch_runtime_contract,
    _exact_runtime_contract,
)

logger = init_logger(__name__)

_HC_COUNT = 4
_HC_DIM = 2560
_HC_RANK = 320
_HC_HIDDEN = _HC_COUNT * _HC_DIM


def _mtp_batch_runtime_contract(vllm_config=None) -> bool:
    if not _exact_runtime_contract(vllm_config) or envs.VLLM_BATCH_INVARIANT:
        return False
    config = vllm_config or get_current_vllm_config()
    speculative = config.speculative_config
    return bool(
        speculative is not None
        and getattr(speculative, "method", None) in ("mtp", "dflash")
        # M=5/10 arithmetic is checked at dispatch, independently of draft width.
        and not getattr(config.parallel_config, "use_ubatching", False)
    )


def _pack_hc_batch_weight(
    weight: torch.Tensor, role: str, rank: int | None
) -> torch.Tensor:
    """Lossless batch packs; keep checkpoint layout for M1 and prefill."""
    if weight.dtype != torch.float16 or (rank is not None and not 0 <= rank < 4):
        raise ValueError("HC batch packing requires FP16 and a TP4 rank")
    weight = weight.detach()
    if role == "down" and weight.shape in ((336, 10240), (272, 8192)):
        is_h2048 = weight.shape[1] == 8192
        kd = 8192 if is_h2048 else 10240
        kd_g = kd // 16
        local_lora = 64 if is_h2048 else 80
        copy_rows = 72 if is_h2048 else 88
        if rank is None:
            if is_h2048:
                raise ValueError("Replicated HC batch pack only supports hidden=2560")
            padded = weight.new_zeros((352, 10240))
            padded[:336].copy_(weight)
            return padded.reshape(11, 32, 640, 2, 8).permute(0, 2, 3, 1, 4).contiguous()
        padded = weight.new_zeros((96, kd))
        padded[:copy_rows].copy_(
            weight[rank * local_lora : rank * local_lora + copy_rows]
        )
        return padded.reshape(3, 32, kd_g, 2, 8).permute(0, 2, 3, 1, 4).contiguous()
    if role == "up" and weight.shape in ((10240, 320), (8192, 256)):
        is_h2048 = weight.shape[0] == 8192
        hd = 2048 if is_h2048 else 2560
        lora = 256 if is_h2048 else 320
        sw = hd // 4
        tiles = (hd if rank is None else sw) // 8
        lora_g = lora // 16
        shard = weight.reshape(4, hd, lora)
        if rank is not None:
            shard = shard[:, rank * sw : (rank + 1) * sw]
        return (
            shard.contiguous()
            .reshape(4, tiles, 8, lora_g, 2, 8)
            .permute(1, 3, 4, 0, 2, 5)
            .contiguous()
        )
    raise ValueError("Unsupported HC batch weight role/geometry")


def _prepare_hc_batch_weight(layer: nn.Module) -> None:
    from vllm import _custom_ops as ops
    from vllm.distributed.parallel_state import get_tp_group

    weight = layer.weight
    if not weight.is_cuda or weight.dtype != torch.float16:
        return
    if not ops.supports_sm70_qwen38_hc_batch():
        raise RuntimeError("Rebuild the SM70 extension for batched HC")
    hc_ll = getattr(get_tp_group().device_communicator, "hc_ll_comm", None)
    rank: int | None = get_tp_group().rank_in_group
    ll_admitted = hc_ll is not None and hc_ll.status["enabled"]
    if ll_admitted:
        assert hc_ll is not None
        rank = hc_ll.logical_rank
    ca = getattr(get_tp_group().device_communicator, "ca_comm", None)
    if (
        not ll_admitted
        and not (ca is not None and not ca.disabled and ca.fully_connected)
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        and ops.supports_sm70_qwen38_hc_replicated()
    ):
        rank = None
    layer.register_buffer(
        "_sm70_qwen38_hc_batch_packed",
        _pack_hc_batch_weight(weight, layer._sm70_qwen38_hc_batch_role, rank),
        persistent=False,
    )


def _batch_runtime_ok(x, packed_down, packed_up, concurrent_batch=False) -> bool:
    if x.ndim != 2:
        return False
    reduced = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    admitted = (
        layer_policy().batch_fastpath and not reduced and 2 <= x.shape[0] <= 16
        if concurrent_batch
        else layer_policy().hc_mtp_batch and reduced and 2 <= x.shape[0] <= 16
    )

    return bool(
        admitted
        and not envs.VLLM_BATCH_INVARIANT
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and x.shape[1] == _HC_HIDDEN
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and packed_down is not None
        and packed_up is not None
        and packed_down.shape == (3, 640, 2, 32, 8)
        and packed_up.shape == (80, 20, 2, 4, 8, 8)
        and all(
            w.device == x.device
            and w.dtype == x.dtype
            and w.is_contiguous()
            and w.data_ptr() % 16 == 0
            for w in (packed_down, packed_up)
        )
    )


def _replicated_runtime_ok(x, down, up, concurrent_batch):
    return bool(
        concurrent_batch
        and layer_policy().batch_fastpath
        and not envs.VLLM_BATCH_INVARIANT
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and x.ndim == 2
        and (2 <= x.shape[0] <= 16 or x.shape[0] == 20)
        and x.shape[1] == _HC_HIDDEN
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and down is not None
        and up is not None
        and down.shape == (11, 640, 2, 32, 8)
        and up.shape == (320, 20, 2, 4, 8, 8)
        and all(
            w.device == x.device
            and w.dtype == x.dtype
            and w.is_contiguous()
            and w.data_ptr() % 16 == 0
            for w in (down, up)
        )
    )


@triton.jit
def _qwen38_hc_down_silu_inject_kernel(
    x_ptr,
    weight_ptr,
    lora_ptr,
    injection_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RANK_VALUE: tl.constexpr,
    HC_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for block_start in tl.static_range(0, K, BLOCK_K):
        indices = block_start + offsets
        mask = indices < K
        x = tl.load(
            x_ptr + indices,
            mask=mask,
            other=0.0,
            eviction_policy="evict_last",
        )
        weight = tl.load(
            weight_ptr + row * K + indices,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc += x.to(tl.float32) * weight.to(tl.float32)

    # Preserve the baseline GEMV -> FP16 -> SiLU boundary.
    value = tl.sum(acc, axis=0).to(tl.float16).to(tl.float32)
    is_lora = row < RANK_VALUE
    scaled = value / HC_COUNT
    tl.store(lora_ptr + row, scaled * tl.sigmoid(scaled), mask=is_lora)
    tl.store(injection_ptr + row - RANK_VALUE, value, mask=~is_lora)


@triton.jit
def _qwen38_hc_down_local_shard_kernel(
    x_ptr,
    weight_ptr,
    output_ptr,
    TP_RANK: tl.constexpr,
):
    """Compute this TP rank's 80 low-rank rows and one injection row."""
    row = tl.program_id(0)
    active = row < 81
    checkpoint_row = tl.where(row < 80, TP_RANK * 80 + row, 320 + TP_RANK)
    offsets = tl.arange(0, 256)
    acc = tl.zeros((256,), dtype=tl.float32)
    for block_start in tl.static_range(0, 10240, 256):
        indices = block_start + offsets
        x = tl.load(
            x_ptr + indices,
            mask=active,
            other=0.0,
            eviction_policy="evict_last",
        )
        weight = tl.load(
            weight_ptr + checkpoint_row * 10240 + indices,
            mask=active,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc += x.to(tl.float32) * weight.to(tl.float32)

    # Match the replicated projection's FP16 materialization before SiLU.
    value = tl.sum(acc, axis=0).to(tl.float16).to(tl.float32)
    scaled = value / 4
    value = tl.where(row < 80, scaled * tl.sigmoid(scaled), value)
    tl.store(output_ptr + row, value, mask=active)
    # Keep the 88-element communication packet aligned to 16 bytes. Padding
    # is canonical zero and is discarded after the rank-ordered gather.
    tl.store(output_ptr + row, 0.0, mask=~active)


@triton.jit
def _qwen38_hc_up_local_gate_kernel(
    lora_ptr,
    weight_ptr,
    gate_ptr,
    TP_RANK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute the 2560 gate rows owned by this TP rank."""
    hidden = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets = tl.arange(0, 512)
    hidden_mask = hidden < 2560
    k_mask = offsets < 320
    lora = tl.load(
        lora_ptr + offsets,
        mask=k_mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)
    checkpoint_row = TP_RANK * 2560 + hidden
    weight = tl.load(
        weight_ptr + checkpoint_row[:, None] * 320 + offsets[None, :],
        mask=hidden_mask[:, None] & k_mask[None, :],
        other=0.0,
        eviction_policy="evict_first",
    )
    gate = tl.sum(lora[None, :] * weight.to(tl.float32), axis=1)
    # The communication kernel applies the original FP16 gate boundary,
    # sigmoid, rank-ordered FP32 FMA, and final FP16 materialization.
    tl.store(gate_ptr + hidden, gate, mask=hidden_mask)


@triton.jit
def _qwen38_hc_up_hidden_shard_kernel(
    lora_ptr,
    weight_ptr,
    branches_ptr,
    out_ptr,
    TP_RANK: tl.constexpr,
):
    """Mix all four branches locally for two of this rank's 640 hidden rows."""
    rows = tl.arange(0, 8)
    hidden = tl.program_id(0) * 2 + rows // 4
    checkpoint_row = (rows % 4) * 2560 + TP_RANK * 640 + hidden
    offsets = tl.arange(0, 512)
    lora = tl.load(lora_ptr + offsets, offsets < 320, 0).to(tl.float32)
    weight = tl.load(
        weight_ptr + checkpoint_row[:, None] * 320 + offsets[None, :],
        offsets[None, :] < 320,
        0,
    )
    # Keep the existing two-K-warp reduction, FP16 gate boundary, and
    # branch-ordered FP32 FMA. Only row ownership changes; weights are neither
    # repacked nor duplicated, and prefill keeps its original layout.
    gate = tl.sum(lora[None, :] * weight.to(tl.float32), axis=1)
    gate = gate.to(tl.float16).to(tl.float32).reshape((2, 4))
    branches = tl.load(branches_ptr + checkpoint_row).to(tl.float32).reshape((2, 4))
    result = tl.full((2,), 0, tl.float32)
    for branch in tl.static_range(4):
        index = tl.full((2, 1), branch, tl.int32)
        g = tl.gather(gate, index, 1).reshape((2,))
        x = tl.gather(branches, index, 1).reshape((2,))
        result = tl.fma(tl.sigmoid(g), x, result)
    tl.store(out_ptr + tl.program_id(0) * 2 + tl.arange(0, 2), result / 4)


@triton.jit
def _qwen38_hc_up_gate_mix_kernel(
    lora_ptr,
    weight_ptr,
    x_ptr,
    out_ptr,
    K: tl.constexpr,
    HC_DIMENSION: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    hidden = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    lora = tl.load(
        lora_ptr + offsets,
        mask=mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)

    result = 0.0
    for stream in tl.static_range(HC_COUNT):
        row = stream * HC_DIMENSION + hidden
        weight = tl.load(
            weight_ptr + row * K + offsets,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        )
        # Preserve the baseline GEMV -> FP16 gate -> sigmoid boundary.
        gate = tl.sum(lora * weight.to(tl.float32), axis=0)
        gate = gate.to(tl.float16).to(tl.float32)
        branch = tl.load(x_ptr + stream * HC_DIMENSION + hidden).to(tl.float32)
        result += tl.sigmoid(gate) * branch
    tl.store(out_ptr + hidden, result / HC_COUNT)


@triton.jit
def _qwen38_hc_up_gate_mix_row4_kernel(
    lora_ptr,
    weight_ptr,
    x_ptr,
    out_ptr,
    K: tl.constexpr,
    HC_DIMENSION: tl.constexpr,
    HC_COUNT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Reuse the low-rank input across four bitwise-equivalent output rows."""
    hidden = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets = tl.arange(0, BLOCK_K)
    hidden_mask = hidden < HC_DIMENSION
    k_mask = offsets < K
    lora = tl.load(
        lora_ptr + offsets,
        mask=k_mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)

    result = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for stream in tl.static_range(HC_COUNT):
        row = stream * HC_DIMENSION + hidden
        weight = tl.load(
            weight_ptr + row[:, None] * K + offsets[None, :],
            mask=hidden_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        # Keep the established FP32 reduction and FP16 gate boundary. Row
        # tiling changes only work assignment and shares the lora read.
        gate = tl.sum(lora[None, :] * weight.to(tl.float32), axis=1)
        gate = gate.to(tl.float16).to(tl.float32)
        branch = tl.load(
            x_ptr + stream * HC_DIMENSION + hidden,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        result += tl.sigmoid(gate) * branch
    tl.store(out_ptr + hidden, result / HC_COUNT, mask=hidden_mask)


def _runtime_ok(
    x: torch.Tensor, down_weight: torch.Tensor, up_weight: torch.Tensor
) -> bool:
    return bool(
        x.ndim == 2
        and x.shape == (1, _HC_HIDDEN)
        and down_weight.shape == (_HC_RANK + _HC_COUNT + 12, _HC_HIDDEN)
        and up_weight.shape == (_HC_HIDDEN, _HC_RANK)
        and x.dtype == torch.float16
        and down_weight.dtype == torch.float16
        and up_weight.dtype == torch.float16
        and x.is_cuda
        and down_weight.is_cuda
        and up_weight.is_cuda
        and x.is_contiguous()
        and down_weight.is_contiguous()
        and up_weight.is_contiguous()
        and x.device == down_weight.device == up_weight.device
    )


def _qwen38_sm70_fp16_fused_hc(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    packed_down: torch.Tensor | None = None,
    packed_up: torch.Tensor | None = None,
    concurrent_batch: bool = False,
    reassociated_down: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.distributed.parallel_state import (
        get_tp_group,
        model_parallel_is_initialized,
    )

    hc_ll = (
        getattr(get_tp_group().device_communicator, "hc_ll_comm", None)
        if model_parallel_is_initialized()
        else None
    )
    if (
        hc_ll is not None
        and hc_ll.status["enabled"]
        and concurrent_batch
        and x.ndim == 2
        and 1 <= x.shape[0] <= 64
        and x.shape[1] == _HC_HIDDEN
        and x.dtype == torch.float16
        and x.is_contiguous()
        and packed_down is not None
        and packed_down.shape == (3, 640, 2, 32, 8)
        and packed_up is not None
        and packed_up.shape == (80, 20, 2, 4, 8, 8)
    ):
        result = hc_ll.apply(x, packed_down, packed_up)
        logger.info_once(
            "SM70 TP4 HC uses two-launch LL shards over direct NVLink peers."
        )
        assert result is not None
        return result
    if _replicated_runtime_ok(x, packed_down, packed_up, concurrent_batch):
        from vllm import _custom_ops as ops

        if ops.supports_sm70_qwen38_hc_replicated():
            m = x.shape[0]
            partials = x.new_empty((20, m, 352), dtype=torch.float32)
            lora, block, injection = (x.new_empty((m, n)) for n in (320, 2560, 4))
            ops.sm70_qwen38_hc_replicated(
                x, packed_down, packed_up, partials, lora, block, injection
            )
            logger.info_once(
                "SM70 batched HC uses replicated FP32 MMA without TP transport."
            )
            return block, injection
    if _batch_runtime_ok(x, packed_down, packed_up, concurrent_batch):
        from vllm.distributed.parallel_state import get_tp_group

        custom_ar = getattr(get_tp_group().device_communicator, "ca_comm", None)
        if custom_ar is not None and custom_ar.can_sm70_qwen38_hc_batch(x):
            m = x.shape[0]
            partials = x.new_empty((20, m, 96), dtype=torch.float32)
            lora, local_block, block, injection = (
                x.new_empty((m, n)) for n in (320, 640, 2560, 4)
            )
            custom_ar.sm70_qwen38_hc_batch(
                x,
                packed_down,
                packed_up,
                partials,
                lora,
                local_block,
                block,
                injection,
                round_down_partials=not concurrent_batch,
                cooperative=not concurrent_batch and layer_policy().hc_cooperative,
                full_unroll=not concurrent_batch and layer_policy().hc_full_unroll,
                fused_chain=concurrent_batch,
            )
            logger.info_once(
                "SM70 TP4 batched HC enabled (FP32 concurrent partials=%s).",
                concurrent_batch,
            )
            return block, injection
        # Local MMA does not require a fully-connected IPC topology. For the
        # FP32-partial policy, transport disjoint Half output rows through the
        # TP group's admitted collective (including the verified-edge ring).
        # Each element has one contributor, preserving its Half value without
        # narrowing a sum of live contributions.
        from vllm import _custom_ops as ops

        group = get_tp_group()
        # The local+collective screen regressed M10. Keep it as a reference;
        # automatic non-mesh preparation uses the replicated FP32 route.
        if concurrent_batch and group.world_size == 4 and x.shape[0] == 5:
            if ops.supports_sm70_qwen38_hc_local():
                m = x.shape[0]
                partials = x.new_empty((20, m, 96), dtype=torch.float32)
                local_down = x.new_empty((m, 336))
                ops.sm70_qwen38_hc_down_local(
                    x, packed_down, partials, local_down, group.rank_in_group
                )
                gathered = group.all_reduce(local_down)
                lora = gathered[:, :320].contiguous()
                local_block = x.new_empty((m, 2560))
                ops.sm70_qwen38_hc_up_local(
                    lora, packed_up, x, local_block, group.rank_in_group
                )
                block = group.all_reduce(local_block)
                logger.info_once(
                    "SM70 TP4 batch HC uses local FP32 MMA and the admitted "
                    "TP collective; fully-connected IPC is unavailable."
                )
                return block, gathered[:, 320:324].contiguous()
            logger.warning_once(
                "SM70 TP4 local batch HC unavailable: packaged local operators "
                "missing; retaining dense HC projections."
            )
    if not _runtime_ok(x, down_weight, up_weight):
        # Preserve the ordinary projection and FP16 materialization boundaries
        # for prefill and any unsupported runtime shape. This fallback lives
        # inside the opaque op so a prefill-first dynamic compile cannot bake
        # the M > 1 decision into subsequent decode graphs.
        down_and_injection = torch.nn.functional.linear(x, down_weight)
        lora = torch.ops.vllm.qwen4_exp_hc_silu(
            down_and_injection[..., :_HC_RANK], _HC_COUNT
        )
        injection = down_and_injection[..., _HC_RANK : _HC_RANK + _HC_COUNT]
        gate = torch.nn.functional.linear(lora, up_weight)
        block = torch.ops.vllm.qwen4_exp_hc_gate_mix(x, gate, _HC_COUNT)
        return block, injection
    try:
        from vllm.distributed.parallel_state import get_tp_group

        device_communicator = get_tp_group().device_communicator
        custom_ar = getattr(device_communicator, "ca_comm", None)
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        custom_ar = None

    if custom_ar is not None and custom_ar.can_sm70_qwen38_hc_shard(x):
        tp_rank = int(custom_ar.rank)
        local_down = x.new_empty((1, 88))
        gathered_down = x.new_empty((1, 336))
        block = x.new_empty((1, _HC_DIM))
        if reassociated_down and Sm70Fp16GemvSiluKernel.can_implement(
            x, down_weight, local_down, 81, 80, tp_rank * 80, 320 + tp_rank, 4.0
        ):
            Sm70Fp16GemvSiluKernel.apply_out(
                x,
                down_weight,
                local_down,
                81,
                80,
                prefix_start=tp_rank * 80,
                suffix_start=320 + tp_rank,
                divisor=4.0,
            )
        else:
            _qwen38_hc_down_local_shard_kernel[(88,)](
                x,
                down_weight,
                local_down,
                TP_RANK=tp_rank,
                num_warps=4,
            )
        custom_ar.sm70_qwen38_hc_down_allgather(local_down, gathered_down)
        if custom_ar.supports_sm70_qwen38_hc_up_mix_allgather():
            custom_ar.sm70_qwen38_hc_up_mix_allgather(
                gathered_down, up_weight, x, block
            )
            logger.info_once(
                "SM70 Qwen3.8 exact TP4 fused FP16 HC up/mix/gather enabled."
            )
            return block, gathered_down[..., _HC_RANK : _HC_RANK + _HC_COUNT]
        if custom_ar.supports_sm70_qwen38_hc_output_allgather():
            local_block = x.new_empty((1, _HC_DIM // _HC_COUNT))
            _qwen38_hc_up_hidden_shard_kernel[(320,)](
                gathered_down,
                up_weight,
                x,
                local_block,
                TP_RANK=tp_rank,
                num_warps=8,
            )
            custom_ar.sm70_qwen38_hc_output_allgather(local_block, block)
            logger.info_once(
                "SM70 Qwen3.8 exact TP4 hidden-sharded FP16 HC route enabled."
            )
            return block, gathered_down[..., _HC_RANK : _HC_RANK + _HC_COUNT]

        # An older wheel/sidecar can still use the established gate-sharded
        # route. Never pass its opaque communicator to a different DSO.
        local_gate = x.new_empty((1, _HC_DIM))
        _qwen38_hc_up_local_gate_kernel[(triton.cdiv(_HC_DIM, 8),)](
            gathered_down,
            up_weight,
            local_gate,
            TP_RANK=tp_rank,
            BLOCK_N=8,
            num_warps=8,
        )
        custom_ar.sm70_qwen38_hc_gate_mix(local_gate, x, block)
        logger.info_once(
            "SM70 Qwen3.8 exact TP4-sharded checkpoint-FP16 HC route enabled."
        )
        return block, gathered_down[..., _HC_RANK : _HC_RANK + _HC_COUNT]

    lora = x.new_empty((1, _HC_RANK))
    injection = x.new_empty((1, _HC_COUNT))
    block = x.new_empty((1, _HC_DIM))
    if reassociated_down:
        projected = x.new_empty((1, _HC_RANK + _HC_COUNT))
        Sm70Fp16GemvSiluKernel.apply_out(
            x,
            down_weight,
            projected,
            _HC_RANK + _HC_COUNT,
            _HC_RANK,
            suffix_start=_HC_RANK,
            divisor=float(_HC_COUNT),
        )
        lora, injection = projected[:, :_HC_RANK], projected[:, _HC_RANK:]
    else:
        _qwen38_hc_down_silu_inject_kernel[(_HC_RANK + _HC_COUNT,)](
            x,
            down_weight,
            lora,
            injection,
            K=_HC_HIDDEN,
            BLOCK_K=256,
            RANK_VALUE=_HC_RANK,
            HC_COUNT=_HC_COUNT,
            num_warps=4,
        )
    _qwen38_hc_up_gate_mix_row4_kernel[(triton.cdiv(_HC_DIM, 4),)](
        lora,
        up_weight,
        x,
        block,
        K=_HC_RANK,
        HC_DIMENSION=_HC_DIM,
        HC_COUNT=_HC_COUNT,
        BLOCK_N=4,
        BLOCK_K=512,
        num_warps=8,
    )
    logger.info_once("SM70 Qwen3.8 fused checkpoint-FP16 HC M=1 route enabled.")
    return block, injection


def _qwen38_sm70_fp16_fused_hc_fake(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    packed_down: torch.Tensor | None = None,
    packed_up: torch.Tensor | None = None,
    concurrent_batch: bool = False,
    reassociated_down: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del down_weight, up_weight, packed_down, packed_up
    return (
        x.new_empty((*x.shape[:-1], _HC_DIM)),
        x.new_empty((*x.shape[:-1], _HC_COUNT)),
    )


direct_register_custom_op(
    op_name="qwen38_sm70_fp16_fused_hc",
    op_func=_qwen38_sm70_fp16_fused_hc,
    fake_impl=_qwen38_sm70_fp16_fused_hc_fake,
)


def maybe_apply_qwen38_sm70_fp16_fused_hc(
    down_layer: nn.Module,
    up_layer: nn.Module,
    x: torch.Tensor,
    enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not enabled or not use_sm70_decode_graph_semantics():
        return None
    # LoRA wrappers and quantized methods must retain their own forward path.
    # Enabling unrelated FP16 projections must never bypass adapter updates.
    if not all(
        isinstance(layer, LinearBase)
        and type(layer.quant_method)
        in (UnquantizedLinearMethod, Qwen38SM70FP16LinearMethod)
        for layer in (down_layer, up_layer)
    ):
        return None
    down_weight = getattr(down_layer, "weight", None)
    up_weight = getattr(up_layer, "weight", None)
    if down_weight is None or up_weight is None:
        return None
    if down_weight.dtype != torch.float16 or up_weight.dtype != torch.float16:
        return None
    if down_weight.shape != (
        _HC_RANK + _HC_COUNT + 12,
        _HC_HIDDEN,
    ) or up_weight.shape != (_HC_HIDDEN, _HC_RANK):
        return None
    return torch.ops.vllm.qwen38_sm70_fp16_fused_hc(
        x,
        down_weight,
        up_weight,
        getattr(down_layer, "_sm70_qwen38_hc_batch_packed", None),
        getattr(up_layer, "_sm70_qwen38_hc_batch_packed", None),
        getattr(down_layer, "_sm70_qwen38_hc_batch_concurrent", False),
        getattr(down_layer, "_sm70_fp16_gemv_silu_ranges", False),
    )


def maybe_apply_qwen38_sm70_fp16_fused_hc_no_combine(
    down_layer: nn.Module,
    up_layer: nn.Module,
    x: torch.Tensor,
    enabled: bool,
) -> torch.Tensor | None:
    if not enabled or not use_sm70_decode_graph_semantics():
        return None
    if not all(
        isinstance(layer, LinearBase)
        and type(layer.quant_method)
        in (UnquantizedLinearMethod, Qwen38SM70FP16LinearMethod)
        for layer in (down_layer, up_layer)
    ):
        return None
    down_weight = getattr(down_layer, "weight", None)
    up_weight = getattr(up_layer, "weight", None)
    if down_weight is None or up_weight is None:
        return None
    if down_weight.dtype != torch.float16 or up_weight.dtype != torch.float16:
        return None
    if down_weight.shape != (_HC_RANK, _HC_HIDDEN) or up_weight.shape != (
        _HC_HIDDEN,
        _HC_RANK,
    ):
        return None
    return torch.ops.vllm.qwen38_sm70_fp16_fused_hc_no_combine(
        x, down_weight, up_weight
    )


def _qwen38_sm70_fp16_fused_hc_no_combine(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    if (
        not envs.VLLM_BATCH_INVARIANT
        and x.ndim == 2
        and x.shape == (1, _HC_HIDDEN)
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and down_weight.is_cuda
        and up_weight.is_cuda
        and down_weight.is_contiguous()
        and up_weight.is_contiguous()
    ):
        lora = x.new_empty((1, _HC_RANK))
        block = x.new_empty((1, _HC_DIM))
        _qwen38_hc_down_silu_inject_kernel[(_HC_RANK,)](
            x,
            down_weight,
            lora,
            lora,
            K=_HC_HIDDEN,
            BLOCK_K=256,
            RANK_VALUE=_HC_RANK,
            HC_COUNT=_HC_COUNT,
            num_warps=4,
        )
        _qwen38_hc_up_gate_mix_row4_kernel[(triton.cdiv(_HC_DIM, 4),)](
            lora,
            up_weight,
            x,
            block,
            K=_HC_RANK,
            HC_DIMENSION=_HC_DIM,
            HC_COUNT=_HC_COUNT,
            BLOCK_N=4,
            BLOCK_K=512,
            num_warps=8,
        )
        return block
    down = torch.nn.functional.linear(x, down_weight)
    lora = torch.ops.vllm.qwen4_exp_hc_silu(down, _HC_COUNT)
    gate = torch.nn.functional.linear(lora, up_weight)
    return torch.ops.vllm.qwen4_exp_hc_gate_mix(x, gate, _HC_COUNT)


def _qwen38_sm70_fp16_fused_hc_no_combine_fake(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    del down_weight, up_weight
    return x.new_empty((*x.shape[:-1], _HC_DIM))


direct_register_custom_op(
    op_name="qwen38_sm70_fp16_fused_hc_no_combine",
    op_func=_qwen38_sm70_fp16_fused_hc_no_combine,
    fake_impl=_qwen38_sm70_fp16_fused_hc_no_combine_fake,
)


def enable_qwen38_sm70_fp16_fused_hc(
    module: nn.Module, dtype: torch.dtype, vllm_config=None
) -> None:
    """Mark exact base-model HC modules for the fused M=1 route."""
    if (
        not layer_policy().fused_hc
        or layer_policy().value("online_qpn8")
        or dtype != torch.float16
        or not current_platform.is_device_capability((7, 0))
        or not _exact_runtime_contract(vllm_config)
    ):
        return

    enabled_count = 0
    tp4 = (
        vllm_config or get_current_vllm_config()
    ).parallel_config.tensor_parallel_size == 4
    for child in module.modules():
        if (
            not getattr(child, "use_combine", True)
            and getattr(child, "lora_rank", None) == _HC_RANK
            and getattr(child, "hc_count", None) == _HC_COUNT
            and getattr(child, "hidden_size", None) == _HC_DIM
            and hasattr(child, "input_mix_weight_down")
            and hasattr(child, "input_mix_weight_up")
        ):
            child._sm70_qwen38_fp16_fused_hc_no_combine = True
            continue
        if not (
            getattr(child, "use_combine", False)
            and getattr(child, "lora_rank", None) == _HC_RANK
            and getattr(child, "hc_count", None) == _HC_COUNT
            and getattr(child, "hidden_size", None) == _HC_DIM
            and hasattr(child, "input_mix_weight_down_block_inject")
            and hasattr(child, "input_mix_weight_up")
        ):
            continue
        child._sm70_qwen38_fp16_fused_hc = True
        # The generic operator changes FP32 reduction association. Enable it
        # for the quality-equivalent no-speculative policy; verifier/draft and
        # batch-invariant execution retain their existing reductions.
        config = vllm_config or get_current_vllm_config()
        child.input_mix_weight_down_block_inject._sm70_fp16_gemv_silu_ranges = (
            config.speculative_config is None and not envs.VLLM_BATCH_INVARIANT
        )
        fp32_partials = (
            not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        )
        concurrent_batch = bool(
            layer_policy().batch_fastpath
            and _batch_runtime_contract(vllm_config)
            and tp4
            # The default worker disables FP16 partial reductions. Reuse the
            # batch operator's FP32-partial schedule for that MTP policy rather
            # than falling back to two full, replicated projections. The
            # legacy FP16-partial policy retains its own qualified schedule.
            and (
                not _mtp_batch_runtime_contract(vllm_config)
                or (layer_policy().hc_mtp_batch and fp32_partials)
            )
        )
        # Only HC's packed collective owns exactly four TP shards. Local router
        # and shared-expert kernels use the independent MTP admission above.
        if tp4 and (
            concurrent_batch
            or (
                layer_policy().hc_mtp_batch and _mtp_batch_runtime_contract(vllm_config)
            )
        ):
            for role, layer in (
                ("down", child.input_mix_weight_down_block_inject),
                ("up", child.input_mix_weight_up),
            ):
                if type(layer.quant_method) is UnquantizedLinearMethod:
                    layer.quant_method = Qwen38SM70FP16LinearMethod()
                if not isinstance(layer.quant_method, Qwen38SM70FP16LinearMethod):
                    raise RuntimeError("Batched HC requires checkpoint-FP16 linears")
                layer._sm70_qwen38_hc_batch_role = role
                layer._sm70_qwen38_hc_batch_concurrent = concurrent_batch
        enabled_count += 1

    if enabled_count:
        logger.info_once(
            "Prepared %d Qwen3.8 SM70 fused checkpoint-FP16 HC modules.",
            enabled_count,
        )


__all__ = [
    "_qwen38_hc_down_local_shard_kernel",
    "_qwen38_hc_up_local_gate_kernel",
    "enable_qwen38_sm70_fp16_fused_hc",
    "maybe_apply_qwen38_sm70_fp16_fused_hc",
    "maybe_apply_qwen38_sm70_fp16_fused_hc_no_combine",
]


def _unpack_hc_storage(down: torch.Tensor, up: torch.Tensor):
    """Recover local checkpoint rows, never the full replicated matrices."""
    if down.ndim == 6:
        nc = down.shape[0]
        kd = nc * 128
        hd = nc * 32
        up_warps = up.shape[1]
        lora = up_warps * 64
        copy_rows = 72 if hd == 2048 else 88
        return (
            down.reshape(nc, 3, 2, 2, 2, 2, 2, 4, 4, 8)
            .permute(1, 7, 6, 8, 2, 3, 0, 4, 5, 9)
            .contiguous()
            .reshape(96, kd)[:copy_rows],
            up.reshape(nc, up_warps, 4, 2, 2, 4, 4, 8)
            .permute(5, 0, 4, 6, 1, 2, 3, 7)
            .contiguous()
            .reshape(hd, lora),
        )
    kd = down.shape[1] * 16
    hd = kd // 4
    lora = up.shape[1] * 16
    copy_rows = 72 if hd == 2048 else 88
    return (
        down.permute(0, 3, 1, 2, 4).contiguous().reshape(96, kd)[:copy_rows],
        up.permute(3, 0, 4, 1, 2, 5).contiguous().reshape(hd, lora),
    )


def _logical_hc_rank_rows(value: torch.Tensor, order: tuple[int, ...]) -> torch.Tensor:
    """Restore logical ranks without creating a host index during capture."""
    if order == (0, 1, 2, 3):
        return value
    return torch.cat([value[:, rank : rank + 1] for rank in order], dim=1)


def _sharded_hc_project(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.distributed.parallel_state import get_tp_group

    from .ops.hc import hc_assemble_ranks, hc_gate_mix_local, hc_packet_silu

    group = get_tp_group()
    communicator = getattr(group.device_communicator, "hc_ll_comm", None)
    assert communicator is not None and communicator.status["enabled"]
    result = communicator.apply(x, down, up) if down.ndim == 5 else None
    if result is not None:
        return result
    # Keep large-M prefill usable without retaining replicated checkpoint banks.
    # The LL topology can reorder ranks; gathered rows must follow logical order.
    local_down, local_up = _unpack_hc_storage(down, up)
    lora_width = local_up.shape[1] // 4
    order = tuple(communicator.order)
    local = torch.mm(x, local_down.T)
    del local_down
    # Gather along rows (no reorder copy); one kernel takes the logical rank
    # order, applies the HC SiLU and extracts the injection logits.
    packet = group.all_gather(local, dim=0)
    del local
    lora, injection = hc_packet_silu(packet, order, 4, lora_width=lora_width)
    del packet
    local_gate = torch.mm(lora, local_up.T)
    del lora, local_up
    # The mix is elementwise per hidden column and this rank holds every
    # stream's gate for its columns: mix locally, gather the 4x narrower
    # result (rank-major rows) and assemble it in logical rank order.
    mixed = hc_gate_mix_local(x, local_gate, order.index(group.rank_in_group), 4)
    # Large prefill gates are no longer needed. Reclaim their storage before
    # allocating the full gathered block and its assembled output.
    del local_gate
    gathered = group.all_gather(mixed, dim=0)
    del mixed
    return hc_assemble_ranks(gathered, order), injection


def _sharded_hc_project_fake(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del down, up
    return x.new_empty((x.shape[0], x.shape[1] // 4)), x.new_empty((x.shape[0], 4))


direct_register_custom_op(
    op_name="qwen38_sharded_hc_project",
    op_func=_sharded_hc_project,
    fake_impl=_sharded_hc_project_fake,
)
sharded_hc_project = torch.ops.vllm.qwen38_sharded_hc_project


def _sharded_hc_project_sequence_rows(
    x: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    defer_min_m: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project row-owned residuals using transient copies of existing shards."""
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.runtime_resources import current_runtime_resources

    from .ops.hc import hc_gate_mix_gathered, hc_packet_silu

    defer_pull = defer_min_m > 0 and (x.shape[0] * 4) >= defer_min_m

    group = get_tp_group()
    communicator = getattr(group.device_communicator, "hc_ll_comm", None)
    if (
        group.world_size != 4
        or communicator is None
        or not communicator.status["enabled"]
    ):
        raise ValueError("HC sequence rows require qualified TP4 sharded transport")
    order = tuple(communicator.order)
    resources = current_runtime_resources()
    peer_owner = resources.get("hc_prefill_peer") if resources is not None else None
    if (
        peer_owner is not None
        and peer_owner.group is group
        and peer_owner.can_project(x, down, up)
    ):
        logger.info_once(
            "SM70 HC prefill uses lockless 4-GPU NVLink P2P weight/row projection."
        )
        return peer_owner.project_sequence_rows(
            x, down, up, order, defer_pull=defer_pull
        )
    if (
        peer_owner is not None
        and peer_owner.group is group
        and getattr(peer_owner, "p2p_enabled", False)
        and getattr(peer_owner, "hidden_size", 0) == 2048
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] == 8192
        and x.dtype == torch.float16
        and x.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()
        and hasattr(torch.ops.vllm_sm70_fn_prefill, "hc_split_silu_h256")
    ):
        w_key = (int(down.data_ptr()), int(up.data_ptr()))
        cache = getattr(peer_owner, "_h2048_sharded_cache", None)
        cached = cache.get(w_key) if cache is not None else None
        if cached is not None:
            full_down_ord, full_up_ord = cached
        else:
            local_down, local_up = _unpack_hc_storage(down, up)
            width = int(local_down.shape[0])
            full_down_raw = group.all_gather(local_down, dim=0)
            del local_down
            full_up_raw = group.all_gather(local_up, dim=0)
            del local_up
            full_down_ord = torch.zeros(
                (272, 8192), dtype=torch.float16, device=x.device
            )
            d_ranks = full_down_raw.view(4, width, 8192)
            full_down_ord[:256].copy_(d_ranks[list(order), :64, :].reshape(256, 8192))
            if width >= 68:
                full_down_ord[256:260].copy_(d_ranks[order[3], 64:68, :])
            del full_down_raw
            full_up_ord = (
                full_up_raw.view(4, 4, 512, 256)[list(order)]
                .transpose(0, 1)
                .contiguous()
                .view(8192, 256)
            )
            del full_up_raw
            if cache is not None and getattr(
                peer_owner, "_can_cache_h2048_sharded", False
            ):
                cache[w_key] = (full_down_ord, full_up_ord)
        m = x.shape[0]
        down_out = torch.mm(x, full_down_ord.T)
        lora = torch.empty((m, 256), dtype=torch.float16, device=x.device)
        injection = torch.empty((m, 4), dtype=torch.float16, device=x.device)
        torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(lora, injection, down_out)
        del down_out
        if peer_owner.can_up_gate_mix_h2048(x, lora, full_up_ord):
            block = peer_owner.up_gate_mix_h2048_allgather(
                x, lora, full_up_ord, defer_pull=defer_pull
            )
            return block, injection
    local_down, local_up = _unpack_hc_storage(down, up)
    lora_width = local_up.shape[1] // 4
    full_down = group.all_gather(local_down, dim=0)
    del local_down
    projected = torch.mm(x, full_down.T)
    del full_down
    lora, injection = hc_packet_silu(
        projected, order, 4, lora_width=lora_width, rank_columns=True
    )
    del projected
    full_up = group.all_gather(local_up, dim=0)
    del local_up
    gate = torch.mm(lora, full_up.T)
    del lora, full_up
    local_block = hc_gate_mix_gathered(x, gate, order)
    del gate
    block = group.all_gather(local_block, dim=0)
    logger.info_once("SM70 HC prefill keeps query rows local and gathers block inputs.")
    return block, injection


def _sharded_hc_project_sequence_rows_fake(
    x: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    defer_min_m: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    del down, up, defer_min_m
    return x.new_empty((4 * x.shape[0], x.shape[1] // 4)), x.new_empty((x.shape[0], 4))


direct_register_custom_op(
    op_name="qwen38_sharded_hc_project_sequence_rows",
    op_func=_sharded_hc_project_sequence_rows,
    fake_impl=_sharded_hc_project_sequence_rows_fake,
)
sharded_hc_project_sequence_rows = (
    torch.ops.vllm.qwen38_sharded_hc_project_sequence_rows
)


def prepare_sharded_hc_storage(model, vllm_config) -> None:
    """Replace replicated FP16 HC matrices with the existing lossless LL pack."""
    if vllm_config.kernel_config.hc_weight_storage != "sharded":
        return
    from vllm.distributed.parallel_state import get_tp_group

    from .hyperconnection import GatedResidual

    group = get_tp_group()
    communicator = getattr(group.device_communicator, "hc_ll_comm", None)
    if communicator is None or not communicator.status["enabled"]:
        reason = (
            "communicator_unavailable"
            if communicator is None
            else communicator.status["reason"]
        )
        if not getattr(vllm_config.kernel_config, "hc_weight_storage_auto", False):
            raise ValueError(
                f"Sharded HC storage requires qualified TP4 transport: {reason}"
            )
        target_dev = getattr(group.device_communicator, "device", None)
        if target_dev is not None:
            for module in model.modules():
                if not isinstance(module, GatedResidual):
                    continue
                down_layer = (
                    module.input_mix_weight_down_block_inject
                    if module.use_combine
                    else module.input_mix_weight_down
                )
                for layer in (down_layer, module.input_mix_weight_up):
                    if getattr(layer, "_hc_cpu_staging", False):
                        layer.weight = nn.Parameter(
                            layer.weight.detach().to(target_dev), requires_grad=False
                        )
                        layer._hc_cpu_staging = False
                        if (
                            getattr(layer, "_sm70_qwen38_hc_batch_role", None)
                            is not None
                        ):
                            _prepare_hc_batch_weight(layer)
        vllm_config.kernel_config.hc_weight_storage = "replicated"
        logger.info_once(
            "Retaining replicated HC weights (%s); TP4 LL transport unavailable.",
            reason,
        )
        return
    if vllm_config.lora_config is not None:
        raise ValueError("Sharded HC storage does not support LoRA adapters")
    count = 0
    for module in model.modules():
        if not isinstance(module, GatedResidual) or hasattr(module, "hc_shard_down"):
            continue
        if (module.hc_count, module.hidden_size, module.lora_rank) not in (
            (4, 2560, 320),
            (4, 2048, 256),
        ):
            if getattr(vllm_config.kernel_config, "hc_weight_storage_auto", False):
                vllm_config.kernel_config.hc_weight_storage = "replicated"
                logger.info_once(
                    "Retaining replicated HC weights for HC%d hidden=%d rank=%d "
                    "(sharded HC supports HC4 hidden=2560/2048 rank=320/256).",
                    module.hc_count,
                    module.hidden_size,
                    module.lora_rank,
                )
                return
            raise ValueError(
                "Sharded HC storage requires HC4 hidden=2560/2048 rank=320/256"
            )
        down_layer = (
            module.input_mix_weight_down_block_inject
            if module.use_combine
            else module.input_mix_weight_down
        )
        up_layer = module.input_mix_weight_up
        down = down_layer.weight
        up = up_layer.weight
        staged = all(
            getattr(layer, "_hc_cpu_staging", False) for layer in (down_layer, up_layer)
        )
        if (
            (not staged and not down.is_cuda)
            or down.dtype != torch.float16
            or up.dtype != torch.float16
        ):
            raise ValueError("Sharded HC storage requires FP16 checkpoint matrices")
        if not module.use_combine:
            down = torch.nn.functional.pad(down, (0, 0, 0, 16))
        rank = communicator.logical_rank
        use_hcx_bank = (
            hasattr(module, "_hcx_down")
            and getattr(
                getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 8
            )
            <= 1
        )
        module.register_buffer(
            "hc_shard_down",
            module._hcx_down
            if use_hcx_bank
            else _pack_hc_batch_weight(down, "down", rank).to(communicator.device),
            persistent=False,
        )
        module.register_buffer(
            "hc_shard_up",
            module._hcx_up
            if use_hcx_bank
            else _pack_hc_batch_weight(up, "up", rank).to(communicator.device),
            persistent=False,
        )
        for layer in (down_layer, up_layer):
            layer.register_parameter(
                "weight",
                nn.Parameter(layer.weight.new_empty((0,)), requires_grad=False),
            )
            # The ordinary dense provider borrows the former weight through
            # an unregistered reference. Both HC schedules now read the shard
            # bank, so this provider must not keep staged checkpoint pages.
            if hasattr(layer, "_sm70_dense_state"):
                del layer._sm70_dense_state
            if hasattr(layer, "_sm70_qwen38_hc_batch_packed"):
                delattr(layer, "_sm70_qwen38_hc_batch_packed")
        count += 1
    logger.info(
        "Prepared %d lossless HC shards; replicated projection banks released", count
    )

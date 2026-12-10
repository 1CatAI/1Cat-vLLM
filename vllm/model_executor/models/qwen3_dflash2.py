# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.config.sm70_dflash2 import (
    capture_sm70_dflash2_config,
    sm70_dflash2_enabled,
)
from vllm.config.sm70_runtime import capture_runtime_trace
from vllm.config.speculative import (
    get_dflash_num_query_tokens,
)
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.sm70_topk_gather import gather_topk_pairs
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.torch_utils import direct_register_custom_op

from .dflash_sm70 import (
    DFLASH_SM70_GATE_UP_INPUT_SCALE,
    DFLASH_SM70_WIDE_OUTPUT_SCALE,
    DFlashSM70MLP,
    DFlashSM70RMSNorm,
)
from .qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from .utils import maybe_prefix

logger = init_logger(__name__)


def _use_sm70_bf16_emulation(config) -> bool:
    declared_dtype = getattr(config, "dtype", None)
    if declared_dtype is None:
        declared_dtype = getattr(config, "torch_dtype", None)
    is_bf16 = declared_dtype is torch.bfloat16 or str(declared_dtype).lower() in {
        "bfloat16",
        "bf16",
        "torch.bfloat16",
    }
    policy = capture_sm70_dflash2_config()
    from vllm.config.sm70_dflash2 import dflash2_bf16_emulation

    enabled = dflash2_bf16_emulation(policy)
    if not (enabled and is_bf16 and current_platform.is_cuda()):
        return False
    # Native BF16 arithmetic arrives with SM80. Volta and Turing both run the
    # draft in FP16, so both need the range-preserving path: the criterion is
    # the missing capability, not one architecture number. Ask the device this
    # worker builds on; device 0 of the visibility list may be another card on
    # a node that mixes architectures.
    return not current_platform.has_device_capability(
        80, device_id=torch.accelerator.current_device_index()
    )


@cache
def _flashinfer_topk() -> Callable[..., tuple[torch.Tensor, torch.Tensor]] | None:
    """Return FlashInfer radix top-k only where the installed kernel can run.

    Presence is not a sufficient capability check: FlashInfer can be installed
    in the V100 environment while its radix top-k has no SM70 implementation.
    """
    if not current_platform.is_cuda():
        return None
    # Same rule as _use_sm70_bf16_emulation: ask the worker's own device, not
    # device 0 of the visibility list; the cache is per process, i.e. per
    # worker.
    if not current_platform.has_device_capability(
        80, device_id=torch.accelerator.current_device_index()
    ):
        logger.info_once(
            "DFlash2 disables FlashInfer top-k below SM80; using torch.topk."
        )
        return None
    if not has_flashinfer():
        logger.info_once(
            "FlashInfer is unavailable; the DFlash2 selector uses torch.topk."
        )
        return None
    from flashinfer import top_k

    return top_k


def _topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    impl = _flashinfer_topk()
    if impl is None or not scores.is_cuda:
        return torch.topk(scores, k, dim=-1)
    return impl(scores, k, sorted=True, deterministic=True)


@triton.jit
def _dflash_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    out_ptr,
    in_row_scale_ptr,
    x_stride0,
    d_stride0,
    d_stride1,
    d_stride2,
    H: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    OUT_SCALE: tl.constexpr,
    HAS_IN_ROW_SCALE: tl.constexpr,
    INV_IN_RESIDUAL_SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = col < H
    grp = col // GROUP_SIZE
    pos = row % BLOCK_SIZE

    x0 = tl.load(x_ptr + row * x_stride0 + col, mask=mask, other=0)
    if HAS_IN_ROW_SCALE:
        s0 = tl.load(in_row_scale_ptr + row).to(tl.float32) * INV_IN_RESIDUAL_SCALE
        x0 = (x0.to(tl.float32) * s0).to(x0.dtype)
    b0 = tl.load(base_ptr + col, mask=mask, other=0)
    d0 = tl.load(delta_ptr + row * d_stride0 + grp * d_stride2, mask=mask, other=0)
    acc = (b0 + d0) * x0

    for tap in tl.static_range(1, TAPS):
        if pos >= tap:
            xt = tl.load(x_ptr + (row - tap) * x_stride0 + col, mask=mask, other=0)
            if HAS_IN_ROW_SCALE:
                st = (
                    tl.load(in_row_scale_ptr + (row - tap)).to(tl.float32)
                    * INV_IN_RESIDUAL_SCALE
                )
                xt = (xt.to(tl.float32) * st).to(xt.dtype)
            bt = tl.load(base_ptr + tap * H + col, mask=mask, other=0)
            dt = tl.load(
                delta_ptr + row * d_stride0 + tap * d_stride1 + grp * d_stride2,
                mask=mask,
                other=0,
            )
            acc = acc + (bt + dt) * xt

    if OUT_SCALE != 1.0:
        acc = (acc.to(x0.dtype) * OUT_SCALE).to(x0.dtype)
    tl.store(out_ptr + row * H + col, acc, mask=mask)


def _dflash_grouped_conv_triton_op(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    output_scale: float = 1.0,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> torch.Tensor:
    m, h = hidden_states.shape
    out = torch.empty_like(hidden_states)
    if m == 0:
        return out
    if (
        hidden_states.dtype == torch.float16
        and delta.dtype == torch.float16
        and base.dtype == torch.float16
        and h % 8 == 0
        and group_size % 8 == 0
        and taps in (2, 4)
        and hasattr(torch.ops._C, "sm70_dflash_grouped_conv_out")
    ):
        torch.ops._C.sm70_dflash_grouped_conv_out(
            out,
            hidden_states,
            delta,
            base,
            block_size,
            num_groups,
            group_size,
            taps,
            float(output_scale),
            in_row_scales,
            float(in_residual_scale),
        )
        return out
    block_h = 256
    grid = (m, triton.cdiv(h, block_h))
    has_in_scale = in_row_scales is not None
    scale_ptr = in_row_scales if in_row_scales is not None else hidden_states
    _dflash_grouped_conv_kernel[grid](
        hidden_states,
        delta,
        base,
        out,
        scale_ptr,
        hidden_states.stride(0),
        delta.stride(0),
        delta.stride(1),
        delta.stride(2),
        H=h,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=taps,
        BLOCK_H=block_h,
        OUT_SCALE=float(output_scale),
        HAS_IN_ROW_SCALE=has_in_scale,
        INV_IN_RESIDUAL_SCALE=float(1.0 / in_residual_scale),
        num_warps=4,
    )
    return out


def _dflash_grouped_conv_triton_fake(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    output_scale: float = 1.0,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="sm70_dflash_grouped_conv",
    op_func=_dflash_grouped_conv_triton_op,
    fake_impl=_dflash_grouped_conv_triton_fake,
)


_DF2_AR_DATA_BYTES = 4 * 4 * 64 * 2048 * 2  # 4,194,304 B
_DF2_AR_CTRL_BYTES = 16384  # 16 KiB
_DF2_AR_IPC_CACHE: dict[int, tuple[list[int], int] | None] = {}


def _get_dflash2_tp4_ar_ipc(device: torch.device) -> tuple[list[int], int] | None:
    dev_idx = -1 if device.index is None else int(device.index)
    if dev_idx in _DF2_AR_IPC_CACHE:
        return _DF2_AR_IPC_CACHE[dev_idx]
    if torch.cuda.is_current_stream_capturing():
        return None
    if not (
        hasattr(torch.ops._C, "sm70_dflash2_tp4_ar_conv_rmsnorm_out")
        and hasattr(torch.ops._C, "sm70_dflash2_init_ipc_buffer")
    ):
        _DF2_AR_IPC_CACHE[dev_idx] = None
        return None
    try:
        import torch.distributed as dist

        from vllm.distributed import get_tp_group
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )
        from vllm.models.qwen4_exp.nvidia.sm70_hcx import get_hcx_runtime

        runtime = get_hcx_runtime(device)
        if runtime is None or not runtime.enabled or not runtime.full:
            _DF2_AR_IPC_CACHE[dev_idx] = None
            return None
        group = get_tp_group().cpu_group
        with torch.accelerator.device_index(dev_idx):
            ptrs = CustomAllreduce.create_shared_buffer(
                _DF2_AR_DATA_BYTES + _DF2_AR_CTRL_BYTES,
                group=group,
                peer_ranks={0, 1, 2, 3},
            )
            buffers = [int(p) if p else 0 for p in ptrs]
            if not all(buffers):
                _DF2_AR_IPC_CACHE[dev_idx] = None
                return None
            rk = int(runtime.logical_rank)
            torch.ops._C.sm70_dflash2_init_ipc_buffer(
                buffers[rk], _DF2_AR_DATA_BYTES, _DF2_AR_CTRL_BYTES
            )
            torch.accelerator.synchronize(device)
        dist.barrier(group=group)
        res = (buffers, rk)
        _DF2_AR_IPC_CACHE[dev_idx] = res
        return res
    except Exception:
        _DF2_AR_IPC_CACHE[dev_idx] = None
        return None


def _dflash_ar_conv_rmsnorm_op(
    partial: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    residual_scale: float,
    eps: float,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, h = partial.shape
    if (
        h == 2048
        and partial.is_cuda
        and partial.dtype == torch.float16
        and not torch.cuda.is_current_stream_capturing()
    ):
        _get_dflash2_tp4_ar_ipc(partial.device)
    if (
        16 <= m <= 64
        and (m % 8 == 0)
        and h == 2048
        and taps == 2
        and group_size == 16
        and num_groups == 128
        and partial.is_cuda
        and partial.dtype == torch.float16
        and delta.dtype == torch.float16
        and base.dtype == torch.float16
        and norm_weight.dtype == torch.float16
        and residual.dtype in (torch.float32, torch.float16)
    ):
        ar_ipc = _DF2_AR_IPC_CACHE.get(
            -1 if partial.device.index is None else int(partial.device.index)
        )
        if ar_ipc is not None:
            buffers, rk = ar_ipc
            partial_c = partial if partial.is_contiguous() else partial.contiguous()
            res_c = residual if residual.is_contiguous() else residual.contiguous()
            sc_c = (
                in_row_scales.contiguous()
                if in_row_scales is not None and not in_row_scales.is_contiguous()
                else in_row_scales
            )
            out_norm = partial_c.new_empty((m, h))
            out_res = partial_c.new_empty((m, h), dtype=torch.float32)
            torch.ops._C.sm70_dflash2_tp4_ar_conv_rmsnorm_out(
                out_norm,
                out_res,
                partial_c,
                delta,
                base,
                res_c,
                norm_weight,
                sc_c,
                float(1.0 / in_residual_scale),
                float(residual_scale),
                float(eps),
                int(block_size),
                buffers,
                int(rk),
            )
            return out_norm, out_res

    reduced = tensor_model_parallel_all_reduce(partial)
    return _dflash_conv_rmsnorm_op(
        reduced,
        delta,
        base,
        residual,
        norm_weight,
        block_size,
        num_groups,
        group_size,
        taps,
        residual_scale,
        eps,
        in_row_scales,
        in_residual_scale,
    )


def _dflash_ar_conv_rmsnorm_fake(
    partial: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    residual_scale: float,
    eps: float,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(partial),
        torch.empty_like(partial, dtype=torch.float32),
    )


direct_register_custom_op(
    op_name="sm70_dflash_ar_conv_rmsnorm",
    op_func=_dflash_ar_conv_rmsnorm_op,
    fake_impl=_dflash_ar_conv_rmsnorm_fake,
)


if hasattr(torch.ops._C, "sm70_dflash2_tp4_ar_conv_rmsnorm_out"):

    @torch.library.register_fake("_C::sm70_dflash2_tp4_ar_conv_rmsnorm_out")
    def _sm70_dflash2_tp4_ar_conv_rmsnorm_out_fake(
        out_norm,
        out_res,
        partial,
        delta,
        base,
        residual,
        norm_weight,
        in_row_scales,
        inv_in_res_scale,
        residual_scale,
        eps,
        block_size,
        buffers,
        rank,
    ):
        return None


if hasattr(torch.ops._C, "sm70_dflash_conv_rmsnorm_out"):

    @torch.library.register_fake("_C::sm70_dflash_conv_rmsnorm_out")
    def _sm70_dflash_conv_rmsnorm_out_fake(
        out_norm,
        out_res,
        hidden_states,
        delta,
        base,
        residual,
        norm_weight,
        block_size,
        num_groups,
        group_size,
        taps,
        residual_scale,
        eps,
        in_row_scales,
        in_residual_scale,
    ):
        return None


def _dflash_conv_rmsnorm_op(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    residual_scale: float,
    eps: float,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, h = hidden_states.shape
    out_norm = torch.empty_like(hidden_states)
    out_res = torch.empty_like(hidden_states, dtype=torch.float32)
    if m == 0:
        return out_norm, out_res
    if (
        hidden_states.is_cuda
        and hidden_states.dtype == torch.float16
        and delta.dtype == torch.float16
        and base.dtype == torch.float16
        and norm_weight.dtype == torch.float16
        and residual.dtype in (torch.float16, torch.float32)
        and h % 8 == 0
        and h <= 6144
        and group_size % 8 == 0
        and taps in (2, 4)
        and hasattr(torch.ops._C, "sm70_dflash_conv_rmsnorm_out")
    ):
        hs_c = (
            hidden_states
            if hidden_states.stride(-1) == 1
            else hidden_states.contiguous()
        )
        res_c = residual if residual.is_contiguous() else residual.contiguous()
        sc_c = (
            in_row_scales.contiguous()
            if in_row_scales is not None and not in_row_scales.is_contiguous()
            else in_row_scales
        )
        torch.ops._C.sm70_dflash_conv_rmsnorm_out(
            out_norm,
            out_res,
            hs_c,
            delta,
            base,
            res_c,
            norm_weight,
            int(block_size),
            int(num_groups),
            int(group_size),
            int(taps),
            float(residual_scale),
            float(eps),
            sc_c,
            float(in_residual_scale),
        )
        return out_norm, out_res

    conv_out = _dflash_grouped_conv_triton_op(
        hidden_states,
        delta,
        base,
        block_size,
        num_groups,
        group_size,
        taps,
        1.0,
        in_row_scales,
        in_residual_scale,
    )
    if h % 8 == 0 and h <= 6144 and hasattr(torch.ops._C, "sm70_dflash_rmsnorm_out"):
        torch.ops._C.sm70_dflash_rmsnorm_out(
            out_norm,
            out_res,
            conv_out.contiguous(),
            residual.contiguous(),
            norm_weight,
            float(eps),
            float(residual_scale),
            True,
        )
    else:
        from .dflash_sm70 import _dflash_rmsnorm_sm70_kernel, _num_warps

        _dflash_rmsnorm_sm70_kernel[(m,)](
            out_norm,
            out_res,
            conv_out.contiguous(),
            residual.contiguous(),
            norm_weight,
            n_cols=h,
            eps=eps,
            residual_scale=residual_scale,
            HAS_RESIDUAL=True,
            BLOCK_SIZE=triton.next_power_of_2(h),
            num_warps=_num_warps(h),
        )
    return out_norm, out_res


def _dflash_conv_rmsnorm_fake(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    residual_scale: float,
    eps: float,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(hidden_states),
        torch.empty_like(hidden_states, dtype=torch.float32),
    )


direct_register_custom_op(
    op_name="sm70_dflash_conv_rmsnorm",
    op_func=_dflash_conv_rmsnorm_op,
    fake_impl=_dflash_conv_rmsnorm_fake,
)


def _dflash2_conv_prepare_op(
    hidden_states: torch.Tensor,
    packed_perm: torch.Tensor,
    weight: torch.Tensor,
    base_s0: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    tile: int,
    warps: int,
    output_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = hidden_states.shape[0]
    conv_out = torch.empty_like(hidden_states)
    coeff_side1 = hidden_states.new_empty((m, taps, num_groups))
    if m == 0:
        return conv_out, coeff_side1
    torch.ops._C.sm70_dflash2_conv_prepare_dispatch_out(
        conv_out,
        coeff_side1,
        hidden_states,
        packed_perm,
        weight,
        base_s0,
        int(block_size),
        int(num_groups),
        int(group_size),
        int(taps),
        int(tile),
        int(warps),
        float(output_scale),
    )
    return conv_out, coeff_side1


def _dflash2_conv_prepare_fake(
    hidden_states: torch.Tensor,
    packed_perm: torch.Tensor,
    weight: torch.Tensor,
    base_s0: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    tile: int,
    warps: int,
    output_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(hidden_states),
        hidden_states.new_empty((hidden_states.shape[0], taps, num_groups)),
    )


direct_register_custom_op(
    op_name="sm70_dflash2_conv_prepare",
    op_func=_dflash2_conv_prepare_op,
    fake_impl=_dflash2_conv_prepare_fake,
)


def _dflash2_selector_prep_sharded_op(
    hidden_states_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    weight: torch.Tensor,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    vocab_size: int,
    sharded_start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, steps, top_k = candidate_ids.shape
    m_sel = batch * steps
    n_rank = weight.shape[0]
    total_lookup_rows = batch * (steps * top_k + 1 + (steps - 1) * top_k)
    hidden_out = hidden_states_2d.new_empty((m_sel, n_rank))
    lookup_out = hidden_states_2d.new_empty((total_lookup_rows, n_rank))
    if m_sel == 0:
        return hidden_out, lookup_out
    torch.ops._C.sm70_dflash2_selector_prep_sharded_out(
        hidden_out,
        lookup_out,
        hidden_states_2d,
        packed_weight,
        weight,
        pred_table,
        succ_table,
        candidate_ids,
        anchor_token_ids,
        int(vocab_size),
        int(sharded_start),
    )
    return hidden_out, lookup_out


def _dflash2_selector_prep_sharded_fake(
    hidden_states_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    weight: torch.Tensor,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    vocab_size: int,
    sharded_start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, steps, top_k = candidate_ids.shape
    n_rank = weight.shape[0]
    total_lookup_rows = batch * (steps * top_k + 1 + (steps - 1) * top_k)
    return (
        hidden_states_2d.new_empty((batch * steps, n_rank)),
        hidden_states_2d.new_empty((total_lookup_rows, n_rank)),
    )


direct_register_custom_op(
    op_name="sm70_dflash2_selector_prep_sharded",
    op_func=_dflash2_selector_prep_sharded_op,
    fake_impl=_dflash2_selector_prep_sharded_fake,
)


def _dflash2_score_edges_op(
    hidden_2d: torch.Tensor,
    unary_logits: torch.Tensor,
    lookup_reduced: torch.Tensor | None,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    batch, steps, top_k = candidate_ids.shape
    scores_out = unary_logits.new_empty((batch, steps, top_k, top_k))
    if batch * steps == 0:
        return scores_out
    torch.ops._C.sm70_dflash2_score_edges_out(
        scores_out,
        hidden_2d,
        unary_logits,
        lookup_reduced,
        pred_table,
        succ_table,
        candidate_ids,
        anchor_token_ids,
        int(vocab_size),
    )
    return scores_out


def _dflash2_score_edges_fake(
    hidden_2d: torch.Tensor,
    unary_logits: torch.Tensor,
    lookup_reduced: torch.Tensor | None,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    batch, steps, top_k = candidate_ids.shape
    return unary_logits.new_empty((batch, steps, top_k, top_k))


direct_register_custom_op(
    op_name="sm70_dflash2_score_edges",
    op_func=_dflash2_score_edges_op,
    fake_impl=_dflash2_score_edges_fake,
)


def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    *,
    output_scale: float = 1.0,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> torch.Tensor:
    if (
        hidden_states.is_cuda
        and hidden_states.ndim == 2
        and hidden_states.stride(-1) == 1
        and base.is_contiguous()
        and taps in (2, 4)
        and hidden_states.shape[1] == num_groups * group_size
    ):
        return torch.ops.vllm.sm70_dflash_grouped_conv(
            hidden_states,
            delta,
            base,
            block_size,
            num_groups,
            group_size,
            taps,
            output_scale,
            in_row_scales,
            in_residual_scale,
        )
    if in_row_scales is not None:
        hidden_states = (
            hidden_states.float() * (in_row_scales.reshape(-1, 1) / in_residual_scale)
        ).to(hidden_states.dtype)
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    out = output.flatten(-2)
    if output_scale != 1.0:
        out = out * output_scale
    return out


class DFlashGroupedConv(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        params_dtype: torch.dtype,
        prefix: str,
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, taps, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )

    def _convolve(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        side: int,
        *,
        output_scale: float = 1.0,
        in_row_scales: torch.Tensor | None = None,
        in_residual_scale: float = 1.0,
    ) -> torch.Tensor:
        return _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
            output_scale=output_scale,
            in_row_scales=in_row_scales,
            in_residual_scale=in_residual_scale,
        )

    def prepare(
        self, hidden_states: torch.Tensor, *, output_scale: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        packed_prep = getattr(
            self.kernel_projection, "_sm70_dflash2_conv_prepare_packed", None
        )
        if (
            packed_prep is not None
            and self.kernel_projection.weight.dtype == torch.float16
            and getattr(self.kernel_projection, "bias", None) is None
            and not envs.VLLM_BATCH_INVARIANT
            and hidden_states.is_cuda
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.kernel_projection.weight.shape[1]
            and hidden_states.dtype == torch.float16
            and self.base_kernel.dtype == torch.float16
            and self.base_kernel.is_contiguous()
            and hasattr(torch.ops._C, "sm70_dflash2_conv_prepare_dispatch_out")
        ):
            hs_c = (
                hidden_states
                if hidden_states.is_contiguous()
                else hidden_states.contiguous()
            )
            tile, warps = self.kernel_projection._sm70_dflash2_fp16_geometry
            return torch.ops.vllm.sm70_dflash2_conv_prepare(
                hs_c,
                packed_prep,
                self.kernel_projection.weight,
                self.base_kernel[0],
                self.block_size,
                self.num_groups,
                self.group_size,
                self.taps,
                tile,
                warps,
                float(output_scale),
            )
        coefficients = self.kernel_projection(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return (
            self._convolve(
                hidden_states, coefficients[:, 0], 0, output_scale=output_scale
            ),
            coefficients[:, 1],
        )

    def finish(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        in_row_scales: torch.Tensor | None = None,
        in_residual_scale: float = 1.0,
    ) -> torch.Tensor:
        return self._convolve(
            hidden_states,
            coefficients,
            1,
            in_row_scales=in_row_scales,
            in_residual_scale=in_residual_scale,
        )


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.use_sm70_bf16_emulation = _use_sm70_bf16_emulation(config)
        if self.use_sm70_bf16_emulation:
            runtime_dtype = vllm_config.model_config.dtype
            if runtime_dtype != torch.float16:
                raise ValueError(
                    "BF16 DFlash2 on SM70 requires FP16 runtime transport; "
                    f"got runtime dtype {runtime_dtype}."
                )
            self.self_attn.output_input_scale = DFLASH_SM70_WIDE_OUTPUT_SCALE
            self.mlp = DFlashSM70MLP(self.mlp)
            self.input_layernorm = DFlashSM70RMSNorm(
                config.hidden_size,
                config.rms_norm_eps,
                runtime_dtype,
            )
            self.post_attention_layernorm = DFlashSM70RMSNorm(
                config.hidden_size,
                config.rms_norm_eps,
                runtime_dtype,
            )
        self.self_attn._sm70_dflash2_qk_rope = bool(
            self.use_sm70_bf16_emulation
            and config.hidden_size in (2048, 5120)
            and vllm_config.speculative_config is not None
            and get_dflash_num_query_tokens(vllm_config.speculative_config) == 8
            and vllm_config.model_config.dtype == torch.float16
            and get_tensor_model_parallel_world_size() in (2, 4)
            and current_platform.is_device_capability(
                70, device_id=torch.accelerator.current_device_index()
            )
            and (self.self_attn.q_size, self.self_attn.kv_size)
            in {(512, 128), (1024, 128), (1024, 256), (2048, 512)}
            and self.self_attn.head_dim == 128
            and self.self_attn.is_neox_style
            and self.self_attn.rotary_emb.rotary_dim == 128
            and self.self_attn.attn.attn_backend.get_name() == "FLASH_ATTN_V100"
        )
        if self.self_attn._sm70_dflash2_qk_rope:
            # Import registers the cache-aware opaque op before model tracing.
            from vllm.model_executor.layers.attention import (
                sm70_dflash2_qk_rope,
            )

            logger.info_once(
                "SM70 DFlash2 fused Q/K norm, RoPE and KV publication enabled."
            )
            if self.self_attn.attention_sink_bias is None and hasattr(
                torch.ops._C, "sm70_dflash2_paged_gqa_m8_out"
            ):
                impl = getattr(self.self_attn.attn, "impl", None)
                win_fn = getattr(impl, "_flash_v100_window_size", None)
                if win_fn is not None:
                    win_l, win_r = win_fn(bool(self.self_attn.causal))
                elif self.self_attn.sliding_window is None:
                    win_l, win_r = -1, -1
                else:
                    win_l = int(self.self_attn.sliding_window) - 1
                    win_r = 0 if self.self_attn.causal else win_l
                sm70_dflash2_qk_rope.warm_paged_gqa_m8_workspace(
                    torch.device("cuda", torch.accelerator.current_device_index())
                )
                self.self_attn._sm70_dflash2_paged_gqa = (
                    int(win_l),
                    int(win_r),
                )
                logger.info_once(
                    "SM70 DFlash2 split-K HMMA paged GQA enabled (window=%s).",
                    self.self_attn._sm70_dflash2_paged_gqa,
                )
        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        conv_block_size = get_dflash_num_query_tokens(speculative_config)
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            # Keep the convolution boundary at the checkpoint-trained query block
            # (`1 + K` for fill-in, `K` for anchor-first) even when lookup
            # augments the target verification block.
            block_size=conv_block_size,
            params_dtype=vllm_config.model_config.dtype,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )

        if (
            self.use_sm70_bf16_emulation
            and get_tensor_model_parallel_world_size() in (2, 4)
            and current_platform.is_device_capability(
                70, device_id=torch.accelerator.current_device_index()
            )
        ):
            for projection in (
                self.self_attn.qkv_proj,
                self.self_attn.o_proj,
                self.mlp.gate_up_proj,
                self.mlp.down_proj,
            ):
                if isinstance(projection.quant_method, UnquantizedLinearMethod):
                    projection._sm70_dflash2_fp16_m8 = True
                    projection._sm70_dflash2_fp8_m8 = conv_block_size == 8
            for conv in (self.attention_conv, self.mlp_conv):
                conv_proj = conv.kernel_projection
                if isinstance(conv_proj.quant_method, UnquantizedLinearMethod):
                    conv_proj._sm70_dflash2_fp16_m8 = True
                    if conv.taps == 2 and conv.group_size == 16:
                        conv_proj._sm70_dflash2_conv_prepare_meta = (
                            conv.taps,
                            conv.num_groups,
                            conv.group_size,
                        )

        self._sm70_fused_ar_conv_norm = bool(
            self.use_sm70_bf16_emulation
            and isinstance(self.mlp, DFlashSM70MLP)
            and isinstance(self.post_attention_layernorm, DFlashSM70RMSNorm)
            and config.hidden_size == 2048
            and conv_block_size == 8
            and self.attention_conv.taps == 2
            and self.attention_conv.group_size == 16
            and self.mlp_conv.taps == 2
            and self.mlp_conv.group_size == 16
            and get_tensor_model_parallel_world_size() == 4
            and not envs.VLLM_BATCH_INVARIANT
            and current_platform.is_cuda()
            and current_platform.is_device_capability(
                70, device_id=torch.accelerator.current_device_index()
            )
            and _get_dflash2_tp4_ar_ipc(
                torch.device("cuda", torch.accelerator.current_device_index())
            )
            is not None
        )
        if self._sm70_fused_ar_conv_norm:
            self.self_attn.o_proj.reduce_results = False
            self.mlp.down_proj.reduce_results = False
            logger.info_once(
                "SM70 DFlash2 fused TP4 AllReduce + GroupedConv + "
                "BF16-RNE RMSNorm enabled."
            )
        self._sm70_fused_conv_norm = bool(
            not self._sm70_fused_ar_conv_norm
            and self.use_sm70_bf16_emulation
            and isinstance(self.mlp, DFlashSM70MLP)
            and isinstance(self.post_attention_layernorm, DFlashSM70RMSNorm)
            and config.hidden_size % 8 == 0
            and config.hidden_size <= 6144
            and self.attention_conv.taps in (2, 4)
            and self.attention_conv.group_size % 8 == 0
            and self.mlp_conv.taps in (2, 4)
            and self.mlp_conv.group_size % 8 == 0
            and hasattr(torch.ops._C, "sm70_dflash_conv_rmsnorm_out")
        )
        if self._sm70_fused_conv_norm:
            logger.info_once(
                "SM70 DFlash2 local fused GroupedConv + BF16-RNE RMSNorm enabled."
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        next_norm: DFlashSM70RMSNorm | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._sm70_fused_ar_conv_norm or self._sm70_fused_conv_norm
        ) and next_norm is not None:
            fused_op = (
                torch.ops.vllm.sm70_dflash_ar_conv_rmsnorm
                if self._sm70_fused_ar_conv_norm
                else torch.ops.vllm.sm70_dflash_conv_rmsnorm
            )
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)

            hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
            hidden_states = self.self_attn(
                positions=positions, hidden_states=hidden_states
            )
            hidden_states, residual = fused_op(
                hidden_states,
                coefficients,
                self.attention_conv.base_kernel[1],
                residual,
                self.post_attention_layernorm.weight,
                self.attention_conv.block_size,
                self.attention_conv.num_groups,
                self.attention_conv.group_size,
                self.attention_conv.taps,
                float(self.post_attention_layernorm.residual_scale),
                float(self.post_attention_layernorm.variance_epsilon),
                None,
                1.0,
            )

            hidden_states, coefficients = self.mlp_conv.prepare(
                hidden_states, output_scale=1.0 / DFLASH_SM70_GATE_UP_INPUT_SCALE
            )
            hidden_states, row_scales = self.mlp.forward_unscaled(
                hidden_states, pre_scaled=True
            )
            hidden_states, residual = fused_op(
                hidden_states,
                coefficients,
                self.mlp_conv.base_kernel[1],
                residual,
                next_norm.weight,
                self.mlp_conv.block_size,
                self.mlp_conv.num_groups,
                self.mlp_conv.group_size,
                self.mlp_conv.taps,
                float(next_norm.residual_scale),
                float(next_norm.variance_epsilon),
                row_scales,
                float(DFLASH_SM70_WIDE_OUTPUT_SCALE),
            )
            return hidden_states, residual

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        if self._sm70_fused_ar_conv_norm:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if self.use_sm70_bf16_emulation and isinstance(self.mlp, DFlashSM70MLP):
            hidden_states, coefficients = self.mlp_conv.prepare(
                hidden_states, output_scale=1.0 / DFLASH_SM70_GATE_UP_INPUT_SCALE
            )
            hidden_states, row_scales = self.mlp.forward_unscaled(
                hidden_states, pre_scaled=True
            )
            if self._sm70_fused_ar_conv_norm:
                hidden_states = tensor_model_parallel_all_reduce(hidden_states)
            hidden_states = self.mlp_conv.finish(
                hidden_states,
                coefficients,
                in_row_scales=row_scales,
                in_residual_scale=DFLASH_SM70_WIDE_OUTPUT_SCALE,
            )
        else:
            hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual


def _lookup_rows(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return table[ids]


def _lookup_sharded_rows_local(
    table: torch.Tensor,
    ids: torch.Tensor,
    start: int,
) -> torch.Tensor:
    local = ids - start
    owned = (local >= 0) & (local < table.shape[0])
    rows = table[local.clamp(0, table.shape[0] - 1)]
    return torch.where(owned[..., None], rows, torch.zeros_like(rows))


def _lookup_sharded_rows(
    table: torch.Tensor,
    ids: torch.Tensor,
    start: int,
    reduce: Callable[[torch.Tensor], torch.Tensor] = tensor_model_parallel_all_reduce,
) -> torch.Tensor:
    """Rows of a vocabulary-sharded table, replicated on every rank.

    Each id has exactly one owner; the other ranks contribute exact zeros, so
    the sum preserves finite nonzero values bitwise. Zero values are equal,
    but adding +0 from non-owners may clear an owner's negative-zero sign.
    """
    return reduce(_lookup_sharded_rows_local(table, ids, start))


def _score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
    vocab_size: int | None = None,
    lookup: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = _lookup_rows,
    sharded_start: int | None = None,
) -> torch.Tensor:
    if vocab_size is None:
        vocab_size = successor_table.shape[0]
    succ_ids = candidate_ids.clamp(0, vocab_size - 1)
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    ).clamp(0, vocab_size - 1)
    if sharded_start is not None:
        # Batch both sharded table lookups into a single TP all-reduce so
        # sharded_selector_codebook saves ~191 MiB/GPU at half the comm cost.
        succ_local = _lookup_sharded_rows_local(
            successor_table, succ_ids, sharded_start
        )
        pred_local = _lookup_sharded_rows_local(
            predecessor_table, predecessor_ids, sharded_start
        )
        reduced = tensor_model_parallel_all_reduce(
            torch.stack((succ_local, pred_local), dim=0)
        )
        successors, predecessors = reduced[0], reduced[1]
    else:
        successors = lookup(successor_table, succ_ids)
        predecessors = lookup(predecessor_table, predecessor_ids)
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )


@support_torch_compile
class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype,
        prefix: str,
        shard_codebooks: bool = False,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.vocab_size = vocab_size
        tp_size = get_tensor_model_parallel_world_size() if shard_codebooks else 1
        # Sharded: each rank keeps a contiguous 1/TP of the vocabulary rows.
        self.shard_codebooks = tp_size > 1
        self.rows_per_rank = -(-vocab_size // tp_size)
        self.vocab_start = (
            get_tensor_model_parallel_rank() * self.rows_per_rank
            if self.shard_codebooks
            else 0
        )
        self.predecessor_codebook = nn.Parameter(
            torch.empty(self.rows_per_rank, rank, dtype=params_dtype),
            requires_grad=False,
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(self.rows_per_rank, rank, dtype=params_dtype),
            requires_grad=False,
        )
        if self.shard_codebooks:
            for codebook in (self.predecessor_codebook, self.successor_codebook):
                set_weight_attrs(codebook, {"weight_loader": self._load_rows})
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.top_k == 16
            and self.predecessor_codebook.shape[1] == 256
            and not envs.VLLM_BATCH_INVARIANT
            and getattr(self.hidden_projection, "bias", None) is None
            and hidden_states.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.dtype == torch.float16
            and self.predecessor_codebook.dtype == torch.float16
            and self.successor_codebook.dtype == torch.float16
            and candidate_ids.ndim == 3
            and candidate_ids.dtype == torch.int64
            and unary_logits.shape == candidate_ids.shape
            and unary_logits.dtype == torch.float32
            and anchor_token_ids.ndim == 1
            and anchor_token_ids.dtype == torch.int64
            and hidden_states.shape[0] == candidate_ids.shape[0]
            and hidden_states.shape[1] == candidate_ids.shape[1]
            and candidate_ids.shape[1] >= 1
            and hasattr(torch.ops._C, "sm70_dflash2_score_edges_out")
        ):
            h_dim = hidden_states.shape[2]
            hs_2d = hidden_states.reshape(-1, h_dim).contiguous()
            cand_c = (
                candidate_ids
                if candidate_ids.is_contiguous()
                else candidate_ids.contiguous()
            )
            unary_c = (
                unary_logits
                if unary_logits.is_contiguous()
                else unary_logits.contiguous()
            )
            anchor_c = (
                anchor_token_ids
                if anchor_token_ids.is_contiguous()
                else anchor_token_ids.contiguous()
            )
            if self.shard_codebooks:
                packed_proj = getattr(
                    self.hidden_projection, "_sm70_dflash2_fp16_packed", None
                )
                geom = getattr(
                    self.hidden_projection, "_sm70_dflash2_fp16_geometry", None
                )
                if (
                    packed_proj is not None
                    and geom in {(8, 8), (8, 16)}
                    and hasattr(torch.ops._C, "sm70_dflash2_selector_prep_sharded_out")
                ):
                    hidden_2d, lookup_local = (
                        torch.ops.vllm.sm70_dflash2_selector_prep_sharded(
                            hs_2d,
                            packed_proj,
                            self.hidden_projection.weight,
                            self.predecessor_codebook,
                            self.successor_codebook,
                            cand_c,
                            anchor_c,
                            self.vocab_size,
                            self.vocab_start,
                        )
                    )
                    lookup_reduced = tensor_model_parallel_all_reduce(lookup_local)
                    return torch.ops.vllm.sm70_dflash2_score_edges(
                        hidden_2d,
                        unary_c,
                        lookup_reduced,
                        self.predecessor_codebook,
                        self.successor_codebook,
                        cand_c,
                        anchor_c,
                        self.vocab_size,
                    )
            else:
                hidden_2d = self.hidden_projection(hs_2d).contiguous()
                return torch.ops.vllm.sm70_dflash2_score_edges(
                    hidden_2d,
                    unary_c,
                    None,
                    self.predecessor_codebook,
                    self.successor_codebook,
                    cand_c,
                    anchor_c,
                    self.vocab_size,
                )

        if hidden_states.ndim == 3:
            hidden = self.hidden_projection(
                hidden_states.reshape(-1, hidden_states.shape[-1])
            ).view(*hidden_states.shape[:-1], -1)
        else:
            hidden = self.hidden_projection(hidden_states)
        return _score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
            self.vocab_size,
            self._lookup,
            sharded_start=self.vocab_start if self.shard_codebooks else None,
        )

    def _lookup(self, table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if self.shard_codebooks:
            return _lookup_sharded_rows(table, ids, self.vocab_start)
        return _lookup_rows(table, ids)

    def _load_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        expected_shape = (self.vocab_size, param.shape[1])
        if tuple(loaded_weight.shape) != expected_shape:
            raise ValueError(
                f"Expected full codebook shape {expected_shape}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        rows = loaded_weight[self.vocab_start : self.vocab_start + self.rows_per_rank]
        param.data.zero_()
        param.data[: rows.shape[0]].copy_(rows)


class DFlash2Qwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def _make_context_projection(
        self,
        *,
        vllm_config: VllmConfig,
        input_size: int,
        output_size: int,
        prefix: str,
    ) -> nn.Module:
        from vllm.model_executor.layers.quantization.gguf import GGUFConfig

        use_sharded_fc = (
            sm70_dflash2_enabled(
                "sharded_context_fc", capture_sm70_dflash2_config(vllm_config)
            )
            and (self.quant_config is None or isinstance(self.quant_config, GGUFConfig))
            and current_platform.is_cuda()
            and current_platform.is_device_capability(70)
            and vllm_config.parallel_config.tensor_parallel_size in (2, 4)
            and output_size % vllm_config.parallel_config.tensor_parallel_size == 0
            and (input_size, output_size)
            in {
                (25600, 5120),
                (20480, 4096),
                (10240, 2048),
            }
        )
        if not use_sharded_fc:
            return super()._make_context_projection(
                vllm_config=vllm_config,
                input_size=input_size,
                output_size=output_size,
                prefix=prefix,
            )

        use_p2p_fc = (
            (input_size, output_size) == (10240, 2048)
            and vllm_config.model_config.dtype == torch.float16
            and vllm_config.parallel_config.tensor_parallel_size == 4
            and self.quant_config is None
        )
        projection = ColumnParallelLinear(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            gather_output=not use_p2p_fc,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=prefix,
            return_bias=False,
        )
        if use_p2p_fc:
            projection._sm70_p2p_col_gather = True
            projection._sm70_dflash2_fp16_m8 = True
            logger.info_once(
                "Using TP4 FP16 M8 + P2P col-allgather DFlash2 context "
                "projection on SM70 (%d->%d).",
                input_size,
                output_size,
            )
        else:
            projection._sm70_f16_force_enable = True
            projection._sm70_f16_max_m = 64
            logger.info_once(
                "Using TP4 output-sharded DFlash2 target-hidden projection on SM70 "
                "(%d->%d plus compact all-gather).",
                input_size,
                output_size,
            )
        return projection

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        draft_config = self.config.dflash_config
        self.use_sm70_bf16_emulation = _use_sm70_bf16_emulation(self.config)
        if self.use_sm70_bf16_emulation:
            runtime_dtype = vllm_config.model_config.dtype
            self.hidden_norm = DFlashSM70RMSNorm(
                self.config.hidden_size,
                self.config.rms_norm_eps,
                runtime_dtype,
                residual_scale=1.0,
            )
            self.norm = DFlashSM70RMSNorm(
                self.config.hidden_size,
                self.config.rms_norm_eps,
                runtime_dtype,
            )
            logger.info_once(
                "Using range-preserving BF16 DFlash2 arithmetic on SM70 "
                "(FP32 residual, BF16 RNE, scaled FP16 projections)."
            )
        self.input_embedding_scale = float(
            draft_config.get("input_embedding_scale", 1.0)
        )
        # The selector is compiled separately from the draft backbone. A unique
        # model tag prevents the two incompatible input signatures from sharing
        # a persistent compile-cache namespace.
        with set_model_tag("dflash2_candidate_selector"):
            self.candidate_selector = CandidateSelector(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                rank=int(draft_config["selector_rank"]),
                top_k=int(draft_config["selector_top_k"]),
                params_dtype=vllm_config.model_config.dtype,
                prefix=maybe_prefix(prefix, "candidate_selector"),
                shard_codebooks=bool(
                    getattr(
                        capture_sm70_dflash2_config(vllm_config),
                        "sharded_selector_codebook",
                        False,
                    )
                ),
            )
            if (
                self.use_sm70_bf16_emulation
                and current_platform.is_device_capability(
                    70, device_id=torch.accelerator.current_device_index()
                )
                and isinstance(
                    self.candidate_selector.hidden_projection.quant_method,
                    UnquantizedLinearMethod,
                )
            ):
                self.candidate_selector.hidden_projection._sm70_dflash2_fp16_m8 = True

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().embed_input_ids(input_ids) * self.input_embedding_scale

    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
        if self.use_sm70_bf16_emulation:
            return self.hidden_norm(context_states)
        return super()._normalize_context_states(context_states)

    def compute_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        *,
        out_k: torch.Tensor | None = None,
        out_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_num_attn_layers"):
            self._build_fused_kv_buffers()
        if (
            hasattr(torch.ops._C, "sm70_dflash2_context_kv_post_out")
            and context_states.is_cuda
            and context_states.ndim == 2
            and context_states.dtype == torch.float16
            and context_positions.is_cuda
            and context_positions.ndim == 1
            and context_positions.shape[0] == context_states.shape[0]
            and context_positions.dtype in (torch.int32, torch.int64)
            and self._head_dim == 128
            and self._rope_head_size == 128
            and self._rope_is_neox
            and self._k_norm_weights.dtype == torch.float16
            and self._rope_cos_sin_cache.dtype in (torch.float16, torch.float32)
            and current_platform.is_device_capability(
                70, device_id=context_states.device.index
            )
            and not capture_runtime_trace().dflash.value("context_kv")
        ):
            num_ctx = context_states.shape[0]
            num_layers = self._num_attn_layers
            nkv = self._num_kv_heads
            if self._fused_kv_weight is None:
                self._fuse_dense_kv_weight(context_states.dtype, context_states.device)
            normed_context_states = self._normalize_context_states(context_states)
            packed_kv = getattr(self, "_sm70_fused_kv_m8_packed", None)
            if (
                packed_kv is None
                and not getattr(self, "_sm70_fused_kv_m8_checked", False)
                and self._fused_kv_bias is None
                and not torch.cuda.is_current_stream_capturing()
                and hasattr(torch.ops._C, "sm70_dflash2_fp16_dispatch_out")
            ):
                self._sm70_fused_kv_m8_checked = True
                from vllm.model_executor.layers.quantization.sm70_dflash2_fp16 import (
                    pack_dflash2_fp16_m8_weight,
                )

                packed_info = pack_dflash2_fp16_m8_weight(self._fused_kv_weight)
                if packed_info is not None:
                    packed_kv, self._sm70_fused_kv_m8_geom = packed_info
                    self._sm70_fused_kv_m8_packed = packed_kv
            if (
                packed_kv is not None
                and self._fused_kv_bias is None
                and normed_context_states.ndim == 2
                and normed_context_states.dtype == torch.float16
                and normed_context_states.is_contiguous()
                and 1 <= num_ctx <= 64
            ):
                all_kv_flat = normed_context_states.new_empty(
                    (num_ctx, self._fused_kv_weight.shape[0])
                )
                tile, warps = self._sm70_fused_kv_m8_geom
                cublas_route = False
                from vllm.model_executor.layers.quantization.sm70_dflash2_fp16 import (
                    dflash2_fp16_m8_cublas_route,
                )

                cublas_route = dflash2_fp16_m8_cublas_route(
                    all_kv_flat,
                    normed_context_states,
                    self._fused_kv_weight,
                )
                if not cublas_route:
                    torch.ops._C.sm70_dflash2_fp16_dispatch_out(
                        all_kv_flat,
                        normed_context_states,
                        packed_kv,
                        self._fused_kv_weight,
                        tile,
                        warps,
                    )
            else:
                all_kv_flat = F.linear(
                    normed_context_states, self._fused_kv_weight, self._fused_kv_bias
                )
            kv_shape = (num_layers, num_ctx, nkv, 128)
            all_k = (
                out_k
                if out_k is not None
                and out_k.shape == kv_shape
                and out_k.is_contiguous()
                else all_kv_flat.new_empty(kv_shape)
            )
            all_v = (
                out_v
                if out_v is not None
                and out_v.shape == kv_shape
                and out_v.is_contiguous()
                else all_kv_flat.new_empty(kv_shape)
            )
            torch.ops._C.sm70_dflash2_context_kv_post_out(
                all_k,
                all_v,
                all_kv_flat.contiguous(),
                self._k_norm_weights,
                context_positions.contiguous(),
                self._rope_cos_sin_cache.contiguous(),
                float(self._rms_norm_eps),
            )
            if out_k is not None and out_k.data_ptr() != all_k.data_ptr():
                out_k.copy_(all_k)
                all_k = out_k
            if out_v is not None and out_v.data_ptr() != all_v.data_ptr():
                out_v.copy_(all_v)
                all_v = out_v
            return all_k, all_v

        all_k, all_v = super().compute_context_kv(context_states, context_positions)
        if out_k is not None:
            out_k.copy_(all_k)
            all_k = out_k
        if out_v is not None:
            out_v.copy_(all_v)
            all_v = out_v
        return all_k, all_v

    def store_context_kv(
        self,
        all_k: torch.Tensor,
        all_v: torch.Tensor,
        context_slot_mapping: (
            torch.Tensor | list[torch.Tensor | None] | dict[str, torch.Tensor] | None
        ),
    ) -> None:
        if context_slot_mapping is None:
            return
        num_layers = self._num_attn_layers
        if isinstance(context_slot_mapping, dict):
            slots_list: list[torch.Tensor | None] = [
                context_slot_mapping[attn.layer_name] for attn in self._attn_layers
            ]
        elif isinstance(context_slot_mapping, (list, tuple)):
            slots_list = list(context_slot_mapping)
        else:
            slots_list = [context_slot_mapping] * num_layers

        if (
            1 <= num_layers <= 16
            and hasattr(torch.ops._C, "sm70_dflash2_store_context_kv_out")
            and all_k.is_cuda
            and all_v.is_cuda
            and all_k.dtype == torch.float16
            and all_v.dtype == torch.float16
            and all_k.ndim == 4
            and all_v.shape == all_k.shape
            and all_k.shape[0] == num_layers
            and all_k.shape[3] == 128
            and all_k.is_contiguous()
            and all_v.is_contiguous()
            and len(slots_list) == num_layers
            and all(
                isinstance(s, torch.Tensor)
                and s.is_cuda
                and s.dtype == torch.int64
                and s.ndim == 1
                and s.is_contiguous()
                for s in slots_list
            )
        ):
            from vllm.v1.attention.backends.flash_v100.impl import FlashAttnV100Impl

            s0 = slots_list[0]
            assert s0 is not None
            num_slots = s0.numel()
            nkv = all_k.shape[2]
            if 0 < num_slots <= all_k.shape[1] and all(
                s is not None and s.numel() == num_slots for s in slots_list
            ):
                kv_caches: list[torch.Tensor] = []
                ref_shape = None
                ref_strides = None
                ok = True
                for attn in self._attn_layers:
                    kv_cache = getattr(attn, "kv_cache", None)
                    impl = getattr(attn, "impl", None)
                    if not (
                        isinstance(impl, FlashAttnV100Impl)
                        and isinstance(kv_cache, torch.Tensor)
                        and kv_cache.is_cuda
                        and kv_cache.dtype == torch.float16
                        and kv_cache.ndim == 5
                        and kv_cache.numel() > 0
                        and (kv_cache.shape[1] == 2 or kv_cache.shape[0] == 2)
                    ):
                        ok = False
                        break
                    kc = (
                        kv_cache.select(1, 0)
                        if kv_cache.shape[1] == 2
                        else kv_cache.select(0, 0)
                    )
                    vc = (
                        kv_cache.select(1, 1)
                        if kv_cache.shape[1] == 2
                        else kv_cache.select(0, 1)
                    )
                    if not (
                        kc.shape[2:] == (nkv, 128)
                        and vc.shape == kc.shape
                        and kc.stride(3) == 1
                        and vc.stride(3) == 1
                        and kc.stride(0) % 8 == 0
                        and kc.stride(1) % 8 == 0
                        and kc.stride(2) % 8 == 0
                        and vc.stride(0) % 8 == 0
                        and vc.stride(1) % 8 == 0
                        and vc.stride(2) % 8 == 0
                        and (kc.data_ptr() & 15) == 0
                        and (vc.data_ptr() & 15) == 0
                    ):
                        ok = False
                        break
                    cur_strides = (kc.stride(), vc.stride())
                    if ref_shape is None:
                        ref_shape = kc.shape
                        ref_strides = cur_strides
                    elif kc.shape != ref_shape or cur_strides != ref_strides:
                        ok = False
                        break
                    kv_caches.append(kv_cache)
                if ok:
                    torch.ops._C.sm70_dflash2_store_context_kv_out(
                        all_k,
                        all_v,
                        kv_caches,
                        [s for s in slots_list if s is not None],
                    )
                    return

        super().store_context_kv(all_k, all_v, context_slot_mapping)


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    model_cls = DFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        from vllm.runtime_resources import runtime_resources_for

        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._runtime_resources = runtime_resources_for(vllm_config)
        self._packed_topk_enabled = vllm_config.kernel_config.sm70_packed_topk_gather
        self._packed_topk_selections = (
            vllm_config.kernel_config.collective_kernel_selections
        )
        self._sm70_dflash2_policy = capture_sm70_dflash2_config(vllm_config)
        draft_config = self.config.dflash_config
        self.output_multiplier = float(draft_config.get("output_multiplier", 1.0))
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        self.final_logit_softcapping = softcap if softcap > 0 else None

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def combine_hidden_states(
        self,
        hidden_states: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.model.use_aux_hidden_state or not getattr(
            self.model.fc, "_sm70_p2p_col_gather", False
        ):
            return super().combine_hidden_states(hidden_states, out=out)
        needs_squeeze = hidden_states.dim() == 1
        if needs_squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        if hidden_states.dtype != self.model.fc.weight.dtype:
            hidden_states = hidden_states.to(dtype=self.model.fc.weight.dtype)
        local_out = self.model.fc(hidden_states)
        m, c = local_out.shape
        target_2d = (
            out.unsqueeze(0)
            if (out is not None and needs_squeeze and out.ndim == 1)
            else out
        )
        valid_target = (
            target_2d
            if (
                target_2d is not None
                and target_2d.shape == (m, c * 4)
                and target_2d.dtype == local_out.dtype
                and target_2d.device == local_out.device
                and target_2d.is_contiguous()
            )
            else None
        )
        from vllm.models.qwen4_exp.nvidia.sm70_hcx import maybe_col_allgather

        result = maybe_col_allgather(local_out, out=valid_target)
        if result is None:
            resources = getattr(self, "_runtime_resources", None)
            if resources is None:
                from vllm.runtime_resources import current_runtime_resources

                resources = current_runtime_resources()
            peer_owner = (
                resources.get("hc_prefill_peer") if resources is not None else None
            )
            local_c = local_out if local_out.is_contiguous() else local_out.contiguous()
            if (
                peer_owner is not None
                and peer_owner.world_size == 4
                and peer_owner.can_allgather_cols_ag(local_c)
            ):
                target = (
                    valid_target
                    if valid_target is not None
                    else local_c.new_empty((m, c * 4))
                )
                result = peer_owner.allgather_cols_ag_into(target, local_c)
            else:
                from vllm.distributed.parallel_state import get_tp_group

                group = get_tp_group()
                w = group.world_size
                if w == 1:
                    result = local_c
                else:
                    gathered = group.all_gather(local_c, dim=0)
                    target = (
                        valid_target
                        if valid_target is not None
                        else local_c.new_empty((m, w * c))
                    )
                    target.view(m, w, c).copy_(gathered.view(w, m, c).transpose(0, 1))
                    del gathered
                    result = target
        if target_2d is not None and result.data_ptr() != target_2d.data_ptr():
            target_2d.copy_(result)
            result = target_2d
        if needs_squeeze:
            return out if out is not None else result.squeeze(0)
        return result

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        unquantized_head = isinstance(
            self.lm_head.quant_method,
            (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
        )
        if not unquantized_head:
            if not sm70_dflash2_enabled("quant_lm_head", self._sm70_dflash2_policy):
                raise ValueError(
                    "DFlash2 requires an unquantized target LM head for "
                    "candidate TopK; got "
                    f"{type(self.lm_head.quant_method).__name__}. Set "
                    "VLLM_SM70_DFLASH2_QUANT_LM_HEAD=1 to use the "
                    "dense-logit fallback over the quantized head."
                )
            logger.info_once(
                "VLLM_SM70_DFLASH2_QUANT_LM_HEAD=1: DFlash2 candidate TopK "
                "uses the dense-logit fallback over the quantized target "
                "LM head (%s).",
                type(self.lm_head.quant_method).__name__,
            )

        selector = self.model.candidate_selector
        draft_topk_fn = getattr(
            self.lm_head,
            "maybe_get_sm70_dflash2_draft_topk",
            self.lm_head.maybe_get_sm70_dflash2_top20,
        )
        local_candidates = (
            draft_topk_fn(hidden_states, selector.top_k) if unquantized_head else None
        )
        if local_candidates is None:
            logits = self.lm_head.quant_method.apply(
                self.lm_head, hidden_states, bias=None
            )
            num_pad = self.lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")
            values, ids = _topk(logits, selector.top_k)
            ids = ids.to(torch.int64) + self.lm_head.shard_indices.org_vocab_start_index
        else:
            values, ids = local_candidates

        if get_tensor_model_parallel_world_size() > 1:
            packed = gather_topk_pairs(
                values,
                ids,
                vocab_size=self.lm_head.num_embeddings_padded,
                enabled=self._packed_topk_enabled,
                selections=self._packed_topk_selections,
            )
            if packed is None:
                values = tensor_model_parallel_all_gather(values, dim=-1)
                ids = tensor_model_parallel_all_gather(ids, dim=-1)
            else:
                values, ids = packed

        if values.shape[-1] > selector.top_k:
            if (
                values.ndim == 2
                and values.dtype == torch.float32
                and ids.dtype == torch.int64
                and 1 <= values.shape[0] <= 64
                and values.shape[1] <= 128
                and selector.top_k <= 32
                and values.is_contiguous()
                and ids.is_contiguous()
                and hasattr(torch.ops._C, "sm70_small_topk_f32_out")
            ):
                top_vals = torch.empty(
                    (values.shape[0], selector.top_k),
                    device=values.device,
                    dtype=torch.float32,
                )
                top_ids = torch.empty(
                    (values.shape[0], selector.top_k),
                    device=ids.device,
                    dtype=torch.int64,
                )
                torch.ops._C.sm70_small_topk_f32_out(
                    values, ids, top_vals, top_ids, selector.top_k, 0
                )
                values, ids = top_vals, top_ids
            else:
                values, selected = _topk(values, selector.top_k)
                ids = ids.gather(-1, selected)

        values = values.float() * self.output_multiplier
        if self.final_logit_softcapping is not None:
            cap = self.final_logit_softcapping
            values = torch.tanh(values / cap) * cap
        return ids, values


EntryClass = DFlash2Qwen3ForCausalLM

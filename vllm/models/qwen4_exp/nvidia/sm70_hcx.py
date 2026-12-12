# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-launch TP4 HC chain for Qwen3.8 Flash-Next verification on SM70.

The block output reaching an HC ``combine_and_mix`` is left as a TP partial
(the producing projection skips its all-reduce). For M <= 8 one kernel does the
all-reduce, combine, grouped RMSNorm, HC down/SiLU and HC up/gate-mix
(``sm70_hcx_out``); larger batches all-reduce explicitly and run the existing
chain.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

HD, KD, LORA, INJ = 2560, 10240, 320, 4
HCX_MAX_M = 64
# Default batch cutoff for legacy 8-row group-loop HCX (e.g. H=2560).
# H=2048 full-mesh 1-hop uses a dedicated single-launch bulk kernel up to M=64.
HCX_BATCH_M = 8
HCX_H2048_1HOP_BATCH_M = 64
_H2048_1HOP_DEVICES: set[int] = set()
_OUTPUT_PROJECTIONS: dict[str, tuple] = {}
_MOE_RUNNERS: dict[str, Any] = {}
_FUSED_MOE_BLOCKS: dict[str, Any] = {}
_PREFILL_SEQUENCE_PARALLEL: ContextVar[bool] = ContextVar(
    "qwen4_exp_hc_prefill_sequence_parallel", default=False
)


def register_h2048_1hop_device(device: torch.device) -> None:
    if device.type == "cuda" and device.index is not None:
        _H2048_1HOP_DEVICES.add(int(device.index))


def hcx_batch_m_for(width: int, tensor: torch.Tensor) -> int:
    if width == 2048 and tensor.is_cuda and tensor.device.index in _H2048_1HOP_DEVICES:
        return HCX_H2048_1HOP_BATCH_M
    return HCX_BATCH_M


@contextmanager
def hc_prefill_sequence_parallel_context(enabled: bool):
    """Bind one qualified forward call; nested calls and exceptions restore it."""
    token = _PREFILL_SEQUENCE_PARALLEL.set(enabled)
    try:
        yield
    finally:
        _PREFILL_SEQUENCE_PARALLEL.reset(token)


def hc_prefill_sequence_parallel_active() -> bool:
    return _PREFILL_SEQUENCE_PARALLEL.get()


def get_ll_allreduce_comm():
    try:
        from vllm.distributed import get_tp_group

        comm = getattr(get_tp_group().device_communicator, "hc_ll_comm", None)
    except (AssertionError, AttributeError, RuntimeError):
        return None
    return comm if comm is not None and getattr(comm, "can_allreduce", False) else None


def can_defer_ll_allreduce(rows: int, batch_m: int = HCX_BATCH_M) -> bool:
    return (
        batch_m < rows <= 64
        and not hc_prefill_sequence_parallel_active()
        and get_ll_allreduce_comm() is not None
    )


# Legacy 8-row group regions (H=2560, up to 5 groups = 40 rows) + dedicated
# M<=8 and 9<=M<=64 4-page 0x7f7f-sentinel rings for H=2048 1-hop HCX.
HCX_GROUPS = 5
AR_M8_SENT_BYTES = 524288
AR_M64_SENT_BYTES = 4194304
AR_BYTES = HCX_GROUPS * 4 * 80 * 256 * 8 + AR_M64_SENT_BYTES
LORA_M8_SENT_BYTES = 32768
LORA_M64_SENT_BYTES = 262144
LORA_BYTES = HCX_GROUPS * 8 * 336 * 8 + LORA_M64_SENT_BYTES
HB_M8_SENT_BYTES = 131072
HB_M64_SENT_BYTES = 1048576
HB_BYTES = HCX_GROUPS * 8 * HD * 4 + HB_M64_SENT_BYTES
TOP1_ROWS = 64
TOP1_BYTES = 2 * 2 * TOP1_ROWS * 16
COL_AG_SLOT_BYTES = 131072 * 4 + 4096  # 528384 B (512 KiB tagged + 4 KiB mr)
COL_AG_BYTES = 2 * 4 * COL_AG_SLOT_BYTES + 512  # 4227584 B
_LANE_R = [(L & 3) + (4 if L & 16 else 0) for L in range(32)]
_LANE_Q = [(L >> 2) & 3 for L in range(32)]


def register_output_projection(name, layer, defer, *, prefill_only: bool = False):
    _OUTPUT_PROJECTIONS[name] = (layer, defer, prefill_only)


def is_output_projection_deferred(name: str | None) -> bool:
    if not name:
        return False
    entry = _OUTPUT_PROJECTIONS.get(name)
    if entry is None:
        return False
    prefill_only = entry[2] if len(entry) > 2 else False
    return bool(entry[1] and not prefill_only)


def register_moe_runner(name, runner):
    _MOE_RUNNERS[name] = runner


def register_fused_moe_block(name, moe_block):
    _FUSED_MOE_BLOCKS[name] = moe_block
    gate = getattr(moe_block, "gate", None)
    w = getattr(gate, "weight", None)
    if isinstance(w, torch.Tensor) and w.is_cuda:
        _get_router_plan_counter(w.device)


def _output_projection(x: torch.Tensor, name: str) -> torch.Tensor:
    # Resolve actual M inside the opaque op, rather than freezing a decode
    # choice while compiling a range that also includes C4 and prefill.
    entry = _OUTPUT_PROJECTIONS[name]
    layer, defer = entry[0], entry[1]
    prefill_only = entry[2] if len(entry) > 2 else False
    batch_m = hcx_batch_m_for(layer.output_size, x)
    if not prefill_only and 0 < x.shape[0] <= batch_m and defer:
        out = x.new_empty((x.shape[0], layer.output_size))
        out.reshape(-1)[: x.numel()].copy_(x.reshape(-1))
        return out
    if (
        hc_prefill_sequence_parallel_active()
        and x.ndim == 2
        and x.shape[0] >= 320
        and layer.output_size in (2048, 2560)
        and getattr(layer, "bias", None) is None
        and not getattr(layer, "reduce_results", False)
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.runtime_resources import current_runtime_resources

        from .sm70_fp16_gemv import Qwen38SM70FP16LinearMethod

        w = getattr(layer, "weight", None)
        resources = current_runtime_resources()
        owner = resources.get("hc_prefill_peer") if resources is not None else None
        if (
            owner is not None
            and getattr(owner, "p2p_enabled", False)
            and layer.output_size == getattr(owner, "hidden_size", 2560)
            and isinstance(
                getattr(layer, "quant_method", None),
                (UnquantizedLinearMethod, Qwen38SM70FP16LinearMethod),
            )
            and isinstance(w, torch.Tensor)
            and w.ndim == 2
            and w.shape == (layer.output_size, x.shape[1])
            and w.dtype == x.dtype == torch.float16
            and w.device == x.device
            and x.is_contiguous()
            and w.is_contiguous()
        ):
            m = x.shape[0]
            padded_rows = ((m + 3) // 4) * 4
            ipc_view = owner.get_next_rs_view(padded_rows)
            if ipc_view is not None:
                out_slice = ipc_view[:m]
                torch.mm(x, w.T, out=out_slice)
                if padded_rows > m:
                    ipc_view[m:padded_rows].zero_()
                owner.mark_rs_prestaged(
                    int(out_slice.data_ptr()),
                    0,
                    False,
                    int(ipc_view.data_ptr()),
                )
                return out_slice
    needs_allreduce = not hc_prefill_sequence_parallel_active() and (
        prefill_only
        or (x.shape[0] > batch_m and not can_defer_ll_allreduce(x.shape[0], batch_m))
    )
    if (
        not needs_allreduce
        and x.ndim == 2
        and getattr(layer, "bias", None) is None
        and not getattr(layer, "reduce_results", False)
    ):
        from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics

        out_qpn8_codes = getattr(layer, "_sm70_qwen4_out_qpn8_codes", None)
        out_qpn8_scales = getattr(layer, "_sm70_qwen4_out_qpn8_scales", None)
        rows = x.shape[0]
        if (
            use_sm70_decode_graph_semantics()
            and isinstance(out_qpn8_codes, torch.Tensor)
            and isinstance(out_qpn8_scales, torch.Tensor)
            and 1 <= rows <= 64
            and x.shape[1] == 1024
            and layer.output_size == 2048
            and x.dtype == torch.float16
            and x.is_contiguous()
        ):
            out = x.new_empty((rows, 2048))
            torch.ops._C.fp8_qpn8_dispatch_sm70_out(
                out, 0, x, out_qpn8_codes, out_qpn8_scales, 16, 2, False, False
            )
            return out
    projected, _ = layer(x)
    if needs_allreduce:
        from vllm.distributed import tensor_model_parallel_all_reduce

        projected = tensor_model_parallel_all_reduce(projected)
    return projected


def _output_projection_fake(x: torch.Tensor, name: str) -> torch.Tensor:
    layer = _OUTPUT_PROJECTIONS[name][0]
    return x.new_empty((x.shape[0], layer.output_size))


def _output_projection_out(out: torch.Tensor, x: torch.Tensor, name: str) -> None:
    entry = _OUTPUT_PROJECTIONS[name]
    layer, defer = entry[0], entry[1]
    prefill_only = entry[2] if len(entry) > 2 else False
    rows = x.shape[0]
    batch_m = hcx_batch_m_for(layer.output_size, x)
    if not prefill_only and 0 < rows <= batch_m and defer:
        if out.data_ptr() != x.data_ptr() or not x.is_contiguous():
            out.reshape(-1)[: x.numel()].copy_(x.reshape(-1))
        return
    needs_allreduce = not hc_prefill_sequence_parallel_active() and (
        prefill_only or (rows > batch_m and not can_defer_ll_allreduce(rows, batch_m))
    )
    from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics

    from .sm70_fp16_gemv import Qwen38SM70FP16LinearMethod, _qwen38_sm70_fp16_gemv_into

    if (
        not needs_allreduce
        and x.ndim == 2
        and getattr(layer, "bias", None) is None
        and not getattr(layer, "reduce_results", False)
        and isinstance(getattr(layer, "quant_method", None), Qwen38SM70FP16LinearMethod)
        and use_sm70_decode_graph_semantics()
    ):
        out_qpn8_codes = getattr(layer, "_sm70_qwen4_out_qpn8_codes", None)
        out_qpn8_scales = getattr(layer, "_sm70_qwen4_out_qpn8_scales", None)
        if (
            isinstance(out_qpn8_codes, torch.Tensor)
            and isinstance(out_qpn8_scales, torch.Tensor)
            and 1 <= rows <= 64
            and x.shape[1] == 1024
            and out.shape[1] == 2048
            and x.dtype == out.dtype == torch.float16
            and x.is_contiguous()
            and out.is_contiguous()
        ):
            torch.ops._C.fp8_qpn8_dispatch_sm70_out(
                out, 0, x, out_qpn8_codes, out_qpn8_scales, 16, 2, False, False
            )
            return
        _qwen38_sm70_fp16_gemv_into(
            out,
            x,
            layer.weight,
            getattr(layer, "prefix", ""),
            getattr(layer, "_sm70_qwen38_dense_batch", False),
        )
        return
    projected = _output_projection(x, name)
    out.copy_(projected)


def _output_projection_out_fake(out: torch.Tensor, x: torch.Tensor, name: str) -> None:
    del out, x, name


def _moe_output(
    shared: torch.Tensor | None, fused: torch.Tensor, name: str, trunc_size: int
) -> torch.Tensor:
    rows = fused.shape[0]
    batch_m = hcx_batch_m_for(trunc_size, fused)
    if (
        0 < rows <= batch_m
        or hc_prefill_sequence_parallel_active()
        or can_defer_ll_allreduce(rows, batch_m)
    ):
        # An owned payload makes both contributions explicit to the compiler
        # and graph allocator. Hidden references to producer temporaries are
        # unsafe: the memory planner cannot see those additional consumers.
        first = fused[..., :trunc_size]
        second = torch.zeros_like(first) if shared is None else shared[..., :trunc_size]
        return torch.cat((first, second), dim=0)
    runner = _MOE_RUNNERS[name]
    reduced = runner._maybe_sm70_moe_sum2_allreduce(shared, fused, trunc_size)
    if reduced is None:
        summed = fused if shared is None else shared + fused
        reduced = runner._maybe_reduce_final_output(summed, trunc_size)
    # Large batches retain the original reduction. The unused second plane
    # needs no initialization; the consumer reads only the first plane.
    payload = fused.new_empty((2 * rows, trunc_size))
    payload[:rows].copy_(reduced)
    return payload


def _moe_output_fake(shared, fused, name, trunc_size):
    return fused.new_empty((2 * fused.shape[0], trunc_size))


_ROUTED_F32_SCRATCH: dict[torch.device, torch.Tensor] = {}
_ROUTER_PLAN_COUNTERS: dict[torch.device, torch.Tensor] = {}


def _get_router_plan_counter(device: torch.device) -> torch.Tensor:
    counter = _ROUTER_PLAN_COUNTERS.get(device)
    if counter is None:
        counter = torch.zeros(1, dtype=torch.int32, device=device)
        _ROUTER_PLAN_COUNTERS[device] = counter
    return counter


def _get_routed_f32_scratch(device: torch.device) -> torch.Tensor:
    buf = _ROUTED_F32_SCRATCH.get(device)
    if buf is None:
        buf = torch.zeros((64, 2048), dtype=torch.float32, device=device)
        _ROUTED_F32_SCRATCH[device] = buf
    return buf


# Operators the M=2..8 fused gate in ``_fused_moe_decode`` requires.
_FP8_SHARED_GATE_OPS = (
    "qwen38_router_shared_up_batch_fp32_sm70_out",
    "nvfp4_select_and_plan_sm70_out",
    "nvfp4_grouped_w13_raw_preplanned_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_raw_shared_sm70_out",
)


def _is_aligned_fp16(weight, shape: tuple[int, ...]) -> bool:
    return (
        isinstance(weight, torch.Tensor)
        and tuple(weight.shape) == shape
        and weight.dtype == torch.float16
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


def _fp8_shared_config_reason(vllm_config) -> str | None:
    """First engine-wide term that keeps the FP8-shared handoff off."""
    from vllm import _custom_ops as ops
    from vllm.config.execution_policy import layer_policy
    from vllm.config.sm70_moe import moe_routing_policy

    from .sm70_fp16_gemv import _batch_runtime_contract

    if not vllm_config.kernel_config.sm70_hcx:
        return "sm70_hcx_disabled"
    if not layer_policy(vllm_config).batch_fastpath:
        return "batch_fastpath_disabled"
    if not _batch_runtime_contract(vllm_config):
        return "batch_runtime_contract"
    if torch.backends.cuda.matmul.allow_fp16_accumulation:
        return "fp16_accumulation_enabled"
    # Only the native top10_batch is repeated by the fused select+plan kernel;
    # without these two terms the unfused path selects with the Triton kernel.
    if not moe_routing_policy(vllm_config).value("exact_topk"):
        return "router_exact_topk_disabled"
    if not ops._load_native_sm70_router():
        return "native_router_missing"
    if not all(hasattr(torch.ops._C, name) for name in _FP8_SHARED_GATE_OPS):
        return "fused_decode_ops_missing"
    return None


def _fp8_shared_block_reason(moe_block) -> str | None:
    """First static fact that keeps one MoE block off the FP8-shared handoff.

    The handoff reuses the unfused path's own router and channel-FP8 gate/up
    calls. Each term states either that those calls are what runs today, or
    that today's routed half is the grouped W13 and batch-reduce W2 the fused
    launches repeat. Anything else keeps the unfused path. Both router
    layouts qualify: the block calls ``moe_block.gate`` itself, or the runner
    owns that same module and calls it (internal router).
    """
    from vllm import _sm70_ops as sm70_ops

    shared_expert = moe_block.shared_expert
    gate_up = getattr(shared_expert, "gate_up_proj", None)
    if not (
        getattr(gate_up, "sm70_fp8_qpn8", False)
        and getattr(gate_up, "sm70_fp8_gated_silu", False)
    ):
        return "gate_up_not_channel_fp8_qpn8"
    codes = getattr(gate_up, "weight", None)
    if not (
        isinstance(codes, torch.Tensor)
        and codes.dtype == torch.uint8
        and tuple(codes.shape) == (HD, 320)
    ):
        return "gate_up_code_layout"
    scales = getattr(gate_up, "weight_scale_inv", None)
    if not (
        isinstance(scales, torch.Tensor)
        and scales.dtype == torch.float16
        and tuple(scales.shape) == (1, 320)
    ):
        return "gate_up_scale_layout"
    if getattr(gate_up, "bias", None) is not None:
        return "gate_up_bias"
    if getattr(gate_up, "gather_output", False):
        return "gate_up_gather_output"
    if not (
        callable(getattr(gate_up, "forward_fused_silu_and_mul", None))
        and callable(
            getattr(
                getattr(gate_up, "quant_method", None),
                "apply_fused_silu_and_mul",
                None,
            )
        )
    ):
        return "gate_up_fused_silu_missing"
    if getattr(gate_up, "_sm70_mtp_shared_packed", None) is not None:
        # An FP16 pack already takes the four-launch path.
        return "fp16_shared_pack_present"
    down = getattr(shared_expert, "down_proj", None)
    if not _is_aligned_fp16(getattr(down, "weight", None), (HD, 160)):
        return "shared_down_layout"
    if getattr(down, "bias", None) is not None:
        return "shared_down_bias"
    if getattr(down, "reduce_results", False):
        # The fused launch writes the local partial; this layer all-reduces.
        return "shared_down_reduces"
    expert_gate = getattr(shared_expert, "expert_gate", None)
    if not _is_aligned_fp16(getattr(expert_gate, "weight", None), (1, HD)):
        return "shared_gate_layout"
    if getattr(expert_gate, "bias", None) is not None:
        return "shared_gate_bias"
    experts = moe_block.experts
    runner = getattr(experts, "runner", None)
    if getattr(experts, "is_internal_router", False):
        # The runner computes the logits. They are ``moe_block.gate(x)`` only
        # if it holds that module and does not fold the shared-expert gate
        # into one combined weight.
        if getattr(runner, "gate", None) is not moe_block.gate:
            return "router_gate_not_block_gate"
        if getattr(runner, "_fse_fuse_gate", False):
            return "router_fuses_shared_gate"
    router_w = getattr(moe_block.gate, "_sm70_mtp_router_packed", None)
    if router_w is None:
        router_w = getattr(moe_block.gate, "weight", None)
    if not (
        isinstance(router_w, torch.Tensor)
        and tuple(router_w.shape) in ((64, 40, 2, 4, 8, 8), (512, HD))
    ):
        return "router_weight_layout"
    if getattr(getattr(runner, "shared_experts", None), "_layer", None) is not (
        shared_expert
    ):
        # The shared term of the unfused output is the one the runner computes.
        return "shared_expert_not_runner_owned"
    router = getattr(runner, "router", None)
    if not (
        router is not None
        and int(getattr(router, "top_k", 0)) == 10
        and bool(getattr(router, "renormalize", False))
        and getattr(router, "scoring_func", None) == "softmax"
        and getattr(router, "e_score_correction_bias", None) is None
    ):
        return "router_not_softmax_top10"
    if getattr(router, "eplb_state", None) is not None:
        return "router_eplb"
    indices_type = getattr(router, "indices_type_getter", None)
    if indices_type is not None and indices_type() not in (None, torch.int32):
        # Other ids skip the native top-10 and the grouped batch route today.
        return "router_indices_dtype"
    if float(getattr(runner, "routed_scaling_factor", 1.0) or 1.0) != 1.0:
        return "routed_scaling_factor"
    if (
        getattr(runner, "routed_input_transform", None) is not None
        or getattr(runner, "routed_output_transform", None) is not None
    ):
        return "routed_transform"
    if not getattr(experts, "sm70_nvfp4_grouped_batch", False):
        return "experts_not_grouped_batch"
    if (
        int(getattr(experts, "sm70_nvfp4_num_experts", 0)),
        int(getattr(experts, "sm70_nvfp4_hidden_size", 0)),
        int(getattr(experts, "sm70_nvfp4_intermediate_size", 0)),
        int(getattr(experts, "sm70_nvfp4_top_k", 0)),
    ) != (512, HD, 160, 10):
        return "experts_shape"
    codec = getattr(experts, "sm70_fp4_codec", None)
    if codec is None:
        return "experts_codec_missing"
    if getattr(experts, "_nvfp4_grouped_rows", None) is None:
        return "experts_route_plan_missing"
    if getattr(experts, "sm70_fp4_decode_gemv", None) is not None:
        # That route is tried before the grouped batch the fused launches repeat.
        return "experts_decode_gemv_route"
    if not sm70_ops.has_nvfp4_grouped_batch_reduce_dispatch():
        return "batch_reduce_dispatch_missing"
    if codec.raw_scale and not codec.raw_fast_qpn:
        return "experts_raw_scale_without_fast_qpn"
    stage_ops = (
        (
            "nvfp4_grouped_w13_raw_preplanned_sm70_out",
            "nvfp4_grouped_w2_batch_reduce_raw_shared_sm70_out",
        )
        if codec.raw_scale
        else (
            "nvfp4_grouped_w13_preplanned_sm70_out",
            "nvfp4_grouped_w2_batch_reduce_shared_sm70_out",
        )
    )
    if not all(hasattr(torch.ops._C, name) for name in stage_ops):
        return "fused_w13_w2_ops_missing"
    return None


def attach_sm70_fused_decode_fp8_shared(model, vllm_config) -> int:
    """Admit MoE blocks with a channel-FP8 shared expert to the fused decode.

    Runs once after weight preparation, behind
    ``kernel_config.layer_execution.fused_moe_decode_fp8_shared``. An admitted
    block keeps the unfused path's router logits and QPN8 gate/up activation,
    the latter on the auxiliary stream when the unfused shared expert runs
    there, and hands them to the fused select+plan, W13 and W2+shared-down
    launches at M=2..8. Only that last launch changes arithmetic (shared down
    projection, gate and final add): a bounded difference, not bit-identical
    to the unfused path. Every other block keeps today's path and records why.
    """
    policy = vllm_config.kernel_config.layer_execution
    if policy.fused_moe_decode_fp8_shared is not True:
        return 0
    config_reason = _fp8_shared_config_reason(vllm_config)
    admitted = 0
    rejected: dict[str, int] = {}
    for module in model.modules():
        if (
            getattr(module, "_sm70_hcx_fused_moe_name", None) is None
            or getattr(module, "shared_expert", None) is None
        ):
            continue
        reason = config_reason or _fp8_shared_block_reason(module)
        module._sm70_fused_decode_fp8_shared = reason is None
        if reason is None:
            vars(module).pop("_sm70_fused_decode_fp8_shared_reason", None)
            admitted += 1
        else:
            module._sm70_fused_decode_fp8_shared_reason = reason
            rejected[reason] = rejected.get(reason, 0) + 1
    if admitted:
        logger.info_once(
            "SM70 Wave-5 FP8-shared MoE decode admitted for %d layers at M=2..8 "
            "(bounded-difference, not bit-identical: the fused shared down "
            "projection, gate and final add change summation order).",
            admitted,
        )
    if rejected:
        logger.warning_once(
            "SM70 Wave-5 FP8-shared MoE decode was requested but %d layers keep "
            "the unfused path (%s).",
            sum(rejected.values()),
            ", ".join(f"{name}={count}" for name, count in sorted(rejected.items())),
        )
    elif not admitted:
        logger.warning_once(
            "SM70 Wave-5 FP8-shared MoE decode was requested but no fused MoE "
            "decode block is registered; the unfused path is retained."
        )
    return admitted


def _fp8_shared_stage1_value(
    value, rows: int, width: int, device: torch.device
) -> torch.Tensor | None:
    """A stage-1 result in the layout the fused launches check, else ``None``.

    Admission fixed its shape and dtype. Contiguity and alignment are restored
    by a copy of the same values, never by a second projection.
    """
    if not (
        isinstance(value, torch.Tensor)
        and tuple(value.shape) == (rows, width)
        and value.dtype == torch.float16
        and value.device == device
    ):
        return None
    if not (value.is_contiguous() and value.data_ptr() % 16 == 0):
        value = value.clone(memory_format=torch.contiguous_format)
    return value


def _fp8_shared_join(stream) -> None:
    """Make the current stream wait for the auxiliary shared gate/up launch."""
    if stream is not None:
        from vllm.utils.torch_utils import current_stream

        current_stream().wait_stream(stream)


def _fp8_shared_handoff_stage1(
    moe_block, shared_expert, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, Any] | None:
    """Router logits and channel-FP8 shared activation of the unfused path.

    Both come from the calls that path itself makes at M=2..8, with the same
    operand: ``moe_block.gate``, which is the module an internal-router runner
    calls, and the QPN8 gated-SiLU gate/up. They are therefore bit-identical
    to it by construction. The gate/up stays on the stream the runner's shared
    expert uses: its auxiliary stream when that overlaps the router and the
    routed experts, forked at the runner's own sync point.

    Returns the two tensors and the stream to join before the activation is
    read (``None`` when it ran inline), or ``None`` to keep the unfused path.
    """
    from vllm import _prefill_custom_ops as prefill_ops
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExpertsOrder,
    )

    m = x.shape[0]
    shared = moe_block.experts.runner.shared_experts
    gate_up = shared_expert.gate_up_proj
    prefill_ops.wait_peer_prefill_if_needed(x)
    # The runner's own first step. With overlap it records ``x`` for the
    # auxiliary stream and makes that stream wait for the current one.
    shared.maybe_sync_shared_experts_stream(x)
    overlapped = (
        shared._determine_shared_experts_order(x)
        == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
    )
    stream = shared._stream if overlapped else None
    if stream is None:
        shared_act = _fp8_shared_stage1_value(
            gate_up.forward_fused_silu_and_mul(x), m, 160, x.device
        )
    else:
        with torch.cuda.stream(stream):
            shared_act = _fp8_shared_stage1_value(
                gate_up.forward_fused_silu_and_mul(x), m, 160, x.device
            )
    router_logits, _ = moe_block.gate(x)
    router_logits = _fp8_shared_stage1_value(router_logits, m, 512, x.device)
    for term, value, width in (
        ("router_logits", router_logits, 512),
        ("shared_act", shared_act, 160),
    ):
        if value is None:
            # Admission fixed both layouts, so this needs a projection that
            # changed its output after loading. Stage 1 ran for nothing and
            # the unfused path repeats it: the block leaves the handoff here,
            # which bounds that cost to this one call.
            _fp8_shared_join(stream)
            moe_block._sm70_fused_decode_fp8_shared = False
            moe_block._sm70_fused_decode_fp8_shared_reason = f"{term}_layout"
            logger.warning_once(
                "SM70 Wave-5 FP8-shared handoff declined for m=%d: %s is not an "
                "FP16 [%d, %d] tensor on the input device. The block keeps the "
                "unfused path from now on.",
                m,
                term,
                m,
                width,
            )
            return None
    return router_logits, shared_act, stream


def _fp8_shared_handoff_guard(moe_block, x: torch.Tensor) -> str | None:
    """First per-call guard that keeps an admitted block on the unfused path."""
    import vllm.envs as envs
    from vllm.config.sm70_runtime import capture_runtime_trace

    if not (
        x.ndim == 2
        and x.shape[1] == HD
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    ):
        return "input_layout"
    if torch.backends.cuda.matmul.allow_fp16_accumulation:
        return "fp16_accumulation_enabled"
    if envs.VLLM_BATCH_INVARIANT:
        return "batch_invariant"
    if capture_runtime_trace().qwen_mlp_internals:
        return "mlp_internals_trace"
    gate_up = moe_block.shared_expert.gate_up_proj
    if getattr(gate_up, "_sm70_mtp_shared_packed", None) is not None:
        return "fp16_shared_pack_present"
    router = getattr(moe_block.experts.runner, "router", None)
    if getattr(router, "capture_fn", None) is not None:
        # The routed-expert capture hook only runs in the unfused selection.
        return "router_capture"
    return None


def _fused_moe_decode(x: torch.Tensor, name: str) -> torch.Tensor:
    moe_block = _FUSED_MOE_BLOCKS[name]
    m = x.shape[0]
    layer = moe_block.experts
    shared_expert = moe_block.shared_expert
    if (
        1 <= m <= 64
        and x.ndim == 2
        and x.shape[1] == 2048
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and shared_expert is not None
        and hasattr(torch.ops._C, "qwen38_router_shared_up_batch_fp32_sm70_out")
        and hasattr(torch.ops._C, "qwen38_shared_down_gated_sm70_out")
        and hasattr(torch.ops._C, "skinny_moe_qpn_w13_silu_sm70")
        and hasattr(torch.ops._C, "skinny_moe_qpn_sm70")
    ):
        import vllm.envs as envs
        from vllm import _custom_ops as ops
        from vllm.config.sm70_runtime import capture_runtime_trace
        from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
            Nvfp4SkinnySm70Experts,
            skinny_w1_splitk,
            skinny_w2_splitk,
        )

        qm = getattr(layer, "quant_method", None)
        fused_experts = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
        router = getattr(getattr(layer, "runner", None), "router", None)
        is_nvfp4_skinny = isinstance(fused_experts, Nvfp4SkinnySm70Experts)
        is_fp8_skinny = bool(getattr(layer, "_sm70_fp8_skinny_ready", False))
        w1 = (
            getattr(layer, "w13_qpn8_codes", None)
            if is_fp8_skinny
            else getattr(layer, "w13_weight", None)
        )
        w2 = (
            getattr(layer, "w2_qpn8_codes", None)
            if is_fp8_skinny
            else getattr(layer, "w2_weight", None)
        )
        packed_shared = getattr(
            shared_expert.gate_up_proj, "_sm70_mtp_shared_packed", None
        )
        router_w = getattr(moe_block.gate, "_sm70_mtp_router_packed", None)
        if router_w is None:
            router_w = getattr(moe_block.gate, "weight", None)
        down_w = getattr(shared_expert.down_proj, "weight", None)
        gate_w = (
            getattr(shared_expert.expert_gate, "weight", None)
            if getattr(shared_expert, "expert_gate", None) is not None
            else None
        )
        valid_nvfp4_weights = (
            is_nvfp4_skinny
            and isinstance(w1, torch.Tensor)
            and isinstance(w2, torch.Tensor)
            and tuple(w1.shape) == (256, 256, 1024)
            and tuple(w2.shape) == (256, 2048, 64)
            and w1.dtype == w2.dtype == torch.uint8
        )
        valid_fp8_weights = (
            is_fp8_skinny
            and isinstance(w1, torch.Tensor)
            and isinstance(w2, torch.Tensor)
            and tuple(w1.shape) == (256, 8, 128, 32, 16)
            and tuple(w2.shape) == (256, 64, 8, 32, 16)
            and w1.dtype == w2.dtype == torch.uint8
        )
        if (
            not envs.VLLM_BATCH_INVARIANT
            and not capture_runtime_trace().qwen_mlp_internals
            and (valid_nvfp4_weights or valid_fp8_weights)
            and router is not None
            and int(getattr(router, "top_k", 0)) == 8
            and bool(getattr(router, "renormalize", False))
            and getattr(router, "scoring_func", None) == "softmax"
            and getattr(router, "e_score_correction_bias", None) is None
            and float(getattr(router, "routed_scaling_factor", 1.0) or 1.0) == 1.0
            and isinstance(packed_shared, torch.Tensor)
            and isinstance(router_w, torch.Tensor)
            and isinstance(down_w, torch.Tensor)
            and isinstance(gate_w, torch.Tensor)
            and tuple(packed_shared.shape) == (8, 128, 2, 32, 8)
            and tuple(router_w.shape) in ((32, 32, 2, 4, 8, 8), (256, 2048))
            and tuple(down_w.shape) == (2048, 128)
            and tuple(gate_w.shape) == (1, 2048)
            and down_w.dtype == gate_w.dtype == torch.float16
            and down_w.is_contiguous()
            and gate_w.is_contiguous()
            and down_w.data_ptr() % 16 == 0
            and gate_w.data_ptr() % 16 == 0
            and ops._load_native_sm70_router()
            and hasattr(torch.ops.vllm_sm70_router, "select_and_plan_e256_k8")
            and hasattr(torch.ops.vllm_sm70_router, "skinny_weighted_reduce_add")
        ):
            if valid_fp8_weights:
                w1_scales = layer.w13_qpn8_scales_h
                w2_scales = layer.w2_qpn8_scales_h
                g1_t = layer.w13_qpn8_dummy_g
                g2_t = layer.w2_qpn8_dummy_g
                scale_mode = 2
                w13_scale_mode = 2
            else:
                assert fused_experts is not None
                scales = fused_experts._get_scale_caches()
                w1_scales = scales.w1_scales_u8
                w2_scales = scales.w2_scales_u8
                g1_t = scales.g1_t
                g2_t = scales.g2_t
                scale_mode = fused_experts._scale_mode
                w13_scale_mode = getattr(fused_experts, "_w13_scale_mode", scale_mode)
            num_slots = m * 8
            router_logits = x.new_empty((m, 256))
            shared_act = x.new_empty((m, 128))
            topk_weights = torch.empty((m, 8), dtype=torch.float32, device=x.device)
            perm = torch.empty(num_slots, dtype=torch.int32, device=x.device)
            gids = torch.empty(num_slots, dtype=torch.int32, device=x.device)
            goff = torch.empty(num_slots + 1, dtype=torch.int32, device=x.device)
            if m <= 64 and hasattr(
                torch.ops._C, "qwen38_router_shared_up_plan_e256_sm70_out"
            ):
                torch.ops._C.qwen38_router_shared_up_plan_e256_sm70_out(
                    router_logits,
                    shared_act,
                    topk_weights,
                    perm,
                    gids,
                    goff,
                    _get_router_plan_counter(x.device),
                    x,
                    router_w,
                    packed_shared,
                )
            elif m <= 64:
                torch.ops._C.qwen38_router_shared_up_batch_fp32_sm70_out(
                    router_logits, shared_act, x, router_w, packed_shared
                )
                torch.ops.vllm_sm70_router.select_and_plan_e256_k8(
                    topk_weights, perm, gids, goff, router_logits
                )
            else:
                raw_router_w = getattr(moe_block.gate, "weight", None)
                if (
                    m > 16
                    and isinstance(raw_router_w, torch.Tensor)
                    and raw_router_w.shape == (256, 2048)
                    and raw_router_w.dtype == torch.float16
                    and raw_router_w.is_contiguous()
                ):
                    torch.mm(x, raw_router_w.t(), out=router_logits)
                else:
                    torch.ops._C.qwen38_router_batch_sm70_out(
                        router_logits, x, router_w
                    )
                torch.ops._C.qwen38_shared_up_batch_fp32_sm70_out(
                    shared_act,
                    torch.empty(0, dtype=torch.float32, device=x.device),
                    x,
                    packed_shared,
                )
                topk_ids = torch.empty((m, 8), dtype=torch.int32, device=x.device)
                source = torch.empty((m, 8), dtype=torch.int32, device=x.device)
                torch.ops.vllm_sm70_router.top8_e256_batch(
                    topk_weights, topk_ids, source, router_logits
                )
                torch.ops.vllm_sm70_router.plan_skinny_routes_e256(
                    perm, gids, goff, topk_ids.view(-1)
                )
            inter = x.new_empty((num_slots, 128))
            w1_splitk = (
                skinny_w1_splitk(m, 2048, scale_mode)
                if (m <= 8 or scale_mode == 2)
                else 8
            )
            torch.ops._C.skinny_moe_qpn_w13_silu_sm70(
                x,
                w1,
                w1_scales,
                g1_t,
                perm,
                gids,
                goff,
                8,
                inter,
                m,
                w1_splitk,
                w13_scale_mode,
            )
            out = x.new_empty((m, 2048))
            direct_push_rt = getattr(moe_block, "_sm70_hcx_direct_push_rt", None)
            max_direct_m = (
                HCX_H2048_1HOP_BATCH_M
                if getattr(direct_push_rt, "h2048_1hop_active", False)
                else HCX_BATCH_M
            )
            if (
                1 <= m <= max_direct_m
                and direct_push_rt is not None
                and direct_push_rt.enabled
                and hasattr(torch.ops._C, "skinny_moe_qpn_w2_reduce_shared_hcx_sm70")
            ):
                rk = direct_push_rt.logical_rank
                ar_s = direct_push_rt.ar_sentinel
                torch.ops._C.skinny_moe_qpn_w2_reduce_shared_hcx_sm70(
                    out,
                    inter,
                    w2,
                    w2_scales,
                    g2_t,
                    topk_weights,
                    perm,
                    gids,
                    goff,
                    x,
                    shared_act,
                    down_w,
                    gate_w,
                    scale_mode,
                    ar_s[rk ^ 1],
                    ar_s[rk ^ 2],
                    ar_s[rk ^ 3],
                    direct_push_rt.seq,
                    rk,
                )
                direct_push_rt._w2_prepushed_armed = True
                logger.info_once(
                    "SM70 Tier-7b W2->HCX direct NVLink ar push enabled (mode=%d).",
                    scale_mode,
                )
            elif m <= 64 and hasattr(
                torch.ops._C, "skinny_moe_qpn_w2_reduce_shared_sm70"
            ):
                torch.ops._C.skinny_moe_qpn_w2_reduce_shared_sm70(
                    out,
                    inter,
                    w2,
                    w2_scales,
                    g2_t,
                    topk_weights,
                    perm,
                    gids,
                    goff,
                    x,
                    shared_act,
                    down_w,
                    gate_w,
                    scale_mode,
                )
                logger.info_once(
                    "SM70 Tier-7 fused H=2048 MoE decode enabled "
                    "(4-launch M<=64, 3-in-1 w2+shared+reduce, mode=%d).",
                    scale_mode,
                )
            elif (
                not valid_fp8_weights
                and hasattr(torch.ops._C, "skinny_moe_qpn_w2_reduce_f32_sm70")
                and hasattr(torch.ops._C, "qwen38_shared_down_gated_add_f32_sm70_out")
            ):
                routed_f32 = _get_routed_f32_scratch(x.device)[:m]
                torch.ops._C.skinny_moe_qpn_w2_reduce_f32_sm70(
                    inter,
                    w2,
                    w2_scales,
                    g2_t,
                    perm,
                    gids,
                    goff,
                    topk_weights,
                    8,
                    routed_f32,
                    m,
                    scale_mode,
                )
                torch.ops._C.qwen38_shared_down_gated_add_f32_sm70_out(
                    out, x, shared_act, down_w, gate_w, routed_f32
                )
                logger.info_once(
                    "SM70 Tier-4 fused H=2048 MoE decode enabled "
                    "(5-launch M<=8 / 6-launch M<=64, zero-y2 FP32 reduce+shared_down)."
                )
            else:
                y2 = x.new_empty((num_slots, 2048))
                w2_splitk = skinny_w2_splitk(m, 128)
                torch.ops._C.skinny_moe_qpn_sm70(
                    inter,
                    w2,
                    w2_scales,
                    g2_t,
                    perm,
                    gids,
                    goff,
                    8,
                    y2,
                    True,
                    m,
                    w2_splitk,
                    1,
                    scale_mode,
                )
                torch.ops._C.qwen38_shared_down_gated_sm70_out(
                    out, x, shared_act, down_w, gate_w
                )
                torch.ops.vllm_sm70_router.skinny_weighted_reduce_add(
                    out, y2.view(m, 8, 2048), topk_weights
                )
                logger.info_once(
                    "SM70 Tier-4 fused H=2048 MoE decode enabled "
                    "(6-launch M<=8 / 8-launch M<=64, zero-cat single-plane LL)."
                )
            batch_m = hcx_batch_m_for(2048, x)
            if (
                m > batch_m
                and not hc_prefill_sequence_parallel_active()
                and not can_defer_ll_allreduce(m, batch_m)
            ):
                out = moe_block.experts.runner._maybe_reduce_final_output(out, 2048)
            return out
    handoff_ready = False
    if (
        2 <= m <= 8
        and x.ndim == 2
        and x.shape[1] == HD
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and shared_expert is not None
        and getattr(layer, "sm70_nvfp4_grouped_batch", False)
        and int(getattr(layer, "sm70_nvfp4_num_experts", 0)) == 512
        and int(getattr(layer, "sm70_nvfp4_hidden_size", 0)) == HD
        and int(getattr(layer, "sm70_nvfp4_intermediate_size", 0)) == 160
        and int(getattr(layer, "sm70_nvfp4_top_k", 0)) == 10
        and getattr(layer, "sm70_fp4_codec", None) is not None
        and getattr(layer, "_nvfp4_grouped_rows", None) is not None
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and hasattr(torch.ops._C, "qwen38_router_shared_up_batch_fp32_sm70_out")
        and hasattr(torch.ops._C, "nvfp4_select_and_plan_sm70_out")
        and hasattr(torch.ops._C, "nvfp4_grouped_w13_raw_preplanned_sm70_out")
        and hasattr(torch.ops._C, "nvfp4_grouped_w2_batch_reduce_raw_shared_sm70_out")
    ):
        import vllm.envs as envs
        from vllm.config.sm70_runtime import capture_runtime_trace

        packed_shared = getattr(
            shared_expert.gate_up_proj, "_sm70_mtp_shared_packed", None
        )
        router_w = getattr(moe_block.gate, "_sm70_mtp_router_packed", None)
        if router_w is None:
            router_w = getattr(moe_block.gate, "weight", None)
        down_w = getattr(shared_expert.down_proj, "weight", None)
        gate_w = (
            getattr(shared_expert.expert_gate, "weight", None)
            if getattr(shared_expert, "expert_gate", None) is not None
            else None
        )
        fused_ready = (
            not envs.VLLM_BATCH_INVARIANT
            and not capture_runtime_trace().qwen_mlp_internals
            and isinstance(packed_shared, torch.Tensor)
            and isinstance(router_w, torch.Tensor)
            and isinstance(down_w, torch.Tensor)
            and isinstance(gate_w, torch.Tensor)
            and tuple(packed_shared.shape) == (10, 160, 2, 32, 8)
            and tuple(router_w.shape) in ((64, 40, 2, 4, 8, 8), (512, HD))
            and tuple(down_w.shape) == (HD, 160)
            and tuple(gate_w.shape) == (1, HD)
            and down_w.dtype == gate_w.dtype == torch.float16
            and down_w.is_contiguous()
            and gate_w.is_contiguous()
            and down_w.data_ptr() % 16 == 0
            and gate_w.data_ptr() % 16 == 0
        )
        # A channel-FP8 shared expert has no FP16 pack. A block admitted at
        # load time hands the unfused path's own router logits and QPN8
        # gate/up activation to the launches below; only the last one (shared
        # down projection, gate and add) then differs from that path.
        handoff_ready = (
            not fused_ready
            and getattr(moe_block, "_sm70_fused_decode_fp8_shared", False)
            and _fp8_shared_handoff_guard(moe_block, x) is None
            and _is_aligned_fp16(down_w, (HD, 160))
            and _is_aligned_fp16(gate_w, (1, HD))
        )
        handoff = (
            _fp8_shared_handoff_stage1(moe_block, shared_expert, x)
            if handoff_ready
            else None
        )
        # The auxiliary stream that carries the handoff's shared activation.
        shared_stream = None
        if fused_ready or handoff is not None:
            from vllm.model_executor.layers.fused_moe.sm70.fp4_workspace import (
                NvFp4MoEWorkspace,
            )

            codec = layer.sm70_fp4_codec
            buffers = NvFp4MoEWorkspace.get_grouped(layer, m, need_routed=False)
            if handoff is not None:
                router_logits, shared_act, shared_stream = handoff
            else:
                router_logits = x.new_empty((m, 512))
                shared_act = x.new_empty((m, 160))
                if (
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
                    and m in (5, 10, 15, 20)
                ):
                    torch.ops._C.qwen38_router_shared_up_batch_sm70_out(
                        router_logits, shared_act, x, router_w, packed_shared
                    )
                else:
                    torch.ops._C.qwen38_router_shared_up_batch_fp32_sm70_out(
                        router_logits, shared_act, x, router_w, packed_shared
                    )
            topk_weights = torch.empty((m, 10), dtype=torch.float32, device=x.device)
            topk_ids = torch.empty((m, 10), dtype=torch.int32, device=x.device)
            source = torch.empty((m, 10), dtype=torch.int32, device=x.device)
            rows = layer._nvfp4_grouped_rows
            experts = layer._nvfp4_grouped_experts
            sizes = layer._nvfp4_grouped_sizes
            total = layer._nvfp4_grouped_total
            torch.ops._C.nvfp4_select_and_plan_sm70_out(
                topk_weights,
                topk_ids,
                source,
                rows,
                experts,
                sizes,
                total,
                router_logits,
            )
            interleaved = bool(
                getattr(layer, "sm70_nvfp4_qwen38_fused_swiglu_prefill", False)
            )
            w13_split_k = 8 if 6 <= m <= 8 else 4
            use_raw = bool(codec.raw_scale and codec.raw_fast_qpn)
            out = x.new_empty((m, HD))
            if use_raw:
                torch.ops._C.nvfp4_grouped_w13_raw_preplanned_sm70_out(
                    buffers["intermediate"],
                    x,
                    layer.w13_tm_weight,
                    layer.w13_raw_scale_codes,
                    layer.w13_raw_global_scales,
                    topk_ids.view(-1),
                    rows,
                    experts,
                    sizes,
                    total,
                    w13_split_k,
                    interleaved,
                )
                if shared_stream is not None:
                    _fp8_shared_join(shared_stream)
                torch.ops._C.nvfp4_grouped_w2_batch_reduce_raw_shared_sm70_out(
                    out,
                    buffers["intermediate"],
                    layer.w2_tm_weight,
                    layer.w2_raw_scale_codes,
                    layer.w2_raw_global_scales,
                    topk_weights,
                    rows,
                    experts,
                    sizes,
                    total,
                    x,
                    shared_act,
                    down_w,
                    gate_w,
                )
            else:
                torch.ops._C.nvfp4_grouped_w13_preplanned_sm70_out(
                    buffers["intermediate"],
                    x,
                    layer.w13_tm_weight,
                    layer.w13_tm_scales,
                    topk_ids.view(-1),
                    rows,
                    experts,
                    sizes,
                    total,
                    w13_split_k,
                    interleaved,
                )
                if shared_stream is not None:
                    _fp8_shared_join(shared_stream)
                torch.ops._C.nvfp4_grouped_w2_batch_reduce_shared_sm70_out(
                    out,
                    buffers["intermediate"],
                    layer.w2_tm_weight,
                    layer.w2_tm_scales,
                    topk_weights,
                    rows,
                    experts,
                    sizes,
                    total,
                    x,
                    shared_act,
                    down_w,
                    gate_w,
                )
            if handoff is not None:
                logger.info_once(
                    "SM70 Wave-5 FP8-shared MoE decode enabled (router -> "
                    "select+plan -> w13 -> w2+shared_down, QPN8 shared gate/up "
                    "%s; bounded-difference shared down/gate/add).",
                    "overlapped on the auxiliary stream"
                    if shared_stream is not None
                    else "inline before the router",
                )
            else:
                logger.info_once(
                    "SM70 Wave-5 fused 4-launch MoE decode enabled "
                    "(router+shared_up -> select+plan -> w13 -> w2+shared_down)."
                )
            return out

    # Fallback (M=1, M>8, or non-qualified shapes): return single-plane [M, HD].
    if 2 <= m <= 8:
        packed_shared_ok = shared_expert is not None and isinstance(
            getattr(
                getattr(shared_expert, "gate_up_proj", None),
                "_sm70_mtp_shared_packed",
                None,
            ),
            torch.Tensor,
        )
        logger.warning_once(
            "SM70 Wave-5 fallback for m=%d (grouped_batch=%s, codec=%s, "
            "rows=%s, shared=%s, packed_shared=%s).",
            m,
            getattr(layer, "sm70_nvfp4_grouped_batch", False),
            getattr(layer, "sm70_fp4_codec", None) is not None,
            getattr(layer, "_nvfp4_grouped_rows", None) is not None,
            shared_expert is not None,
            packed_shared_ok,
        )
        # Stage 1 names its own term and clears the stamp; every other
        # decline is a per-call guard or a weight that changed after loading.
        if not handoff_ready and getattr(
            moe_block, "_sm70_fused_decode_fp8_shared", False
        ):
            logger.warning_once(
                "SM70 Wave-5 FP8-shared handoff declined for m=%d: %s; keeping "
                "the unfused path.",
                m,
                _fp8_shared_handoff_guard(moe_block, x)
                or "load_time_contract_changed",
            )
    runner = moe_block.experts.runner
    if moe_block.experts.is_internal_router:
        router_logits = x
    else:
        router_logits, _ = moe_block.gate(x)
    shared, fused, hidden_dim = runner._forward_outputs(x, router_logits)
    batch_m = hcx_batch_m_for(hidden_dim, x)
    if (
        0 < m <= batch_m
        or hc_prefill_sequence_parallel_active()
        or can_defer_ll_allreduce(m, batch_m)
    ):
        first = fused[..., :hidden_dim]
        return first if shared is None else (first + shared[..., :hidden_dim])
    reduced = runner._maybe_sm70_moe_sum2_allreduce(shared, fused, hidden_dim)
    if reduced is None:
        summed = fused if shared is None else (shared + fused)
        reduced = runner._maybe_reduce_final_output(summed, hidden_dim)
    return reduced


def _fused_moe_decode_fake(x: torch.Tensor, name: str) -> torch.Tensor:
    del name
    return torch.empty_like(x)


direct_register_custom_op(
    "qwen38_sm70_hcx_output_projection",
    _output_projection,
    fake_impl=_output_projection_fake,
)
direct_register_custom_op(
    "qwen38_sm70_hcx_output_projection_out",
    _output_projection_out,
    mutates_args=["out"],
    fake_impl=_output_projection_out_fake,
)
direct_register_custom_op(
    "qwen38_sm70_hcx_moe_output",
    _moe_output,
    fake_impl=_moe_output_fake,
)
direct_register_custom_op(
    "qwen38_sm70_fused_moe_decode",
    _fused_moe_decode,
    fake_impl=_fused_moe_decode_fake,
)


def pack_down(w: torch.Tensor, rank: int) -> torch.Tensor:
    """[336, 10240] or [272, 8192] FP16 -> [NC cta, 6 warp, 4 kstep, 2, 32 lane, 8]."""
    assert w.dtype == torch.float16 and w.shape in ((336, 10240), (272, 8192))
    lw, kd = w.shape
    hd = kd // 4
    nc = hd // 32
    lora = hd // 8
    local_lora = lora // 4
    dev = w.device
    lane_r = torch.tensor(_LANE_R, device=dev)
    lane_q = torch.tensor(_LANE_Q, device=dev)
    n = torch.arange(96, device=dev)
    g = torch.where(n < local_lora, rank * local_lora + n, lora + n - local_lora)
    ok = (n < local_lora) | ((rank == 3) & (n < local_lora + 4))
    cols = torch.where(
        ok[:, None], w[g.clamp(max=lw - 1)], torch.zeros((), dtype=w.dtype, device=dev)
    )
    i = torch.arange(nc, device=dev).view(nc, 1, 1, 1, 1, 1)
    wp = torch.arange(6, device=dev).view(1, 6, 1, 1, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 4, 1, 1, 1)
    hl = torch.arange(2, device=dev).view(1, 1, 1, 2, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 1, 32, 1)
    j = torch.arange(8, device=dev).view(1, 1, 1, 1, 1, 8)
    tile, kh = wp >> 1, wp & 1
    nn = tile * 32 + (lane_q[lane] * 8 + lane_r[lane])
    kl = (kh * 4 + s) * 16 + hl * 8 + j
    k = (kl // 32) * hd + 32 * i + kl % 32
    return cols[nn, k].contiguous()


def pack_up(w: torch.Tensor, rank: int) -> torch.Tensor:
    """Pack [10240, 320] or [8192, 256] FP16 into [NC, UP_WARPS, 4, 2, 32, 8]."""
    assert w.dtype == torch.float16 and w.shape in ((10240, 320), (8192, 256))
    kd, lora = w.shape
    hd = kd // 4
    nc = hd // 32
    up_warps = lora // 64
    slice_w = hd // 4
    dev = w.device
    lane_r = torch.tensor(_LANE_R, device=dev)
    lane_q = torch.tensor(_LANE_Q, device=dev)
    i = torch.arange(nc, device=dev).view(nc, 1, 1, 1, 1, 1)
    uw = torch.arange(up_warps, device=dev).view(1, up_warps, 1, 1, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 4, 1, 1, 1)
    hl = torch.arange(2, device=dev).view(1, 1, 1, 2, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 1, 32, 1)
    j = torch.arange(8, device=dev).view(1, 1, 1, 1, 1, 8)
    row = lane_q[lane] * hd + slice_w * rank + 8 * i + lane_r[lane]
    k = (uw * 4 + s) * 16 + hl * 8 + j
    return w[row, k].contiguous()


def pack_down_1hop_fp16(
    w: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack sharded [272, 8192] HC down+inj weights in exact original FP16.

    Layout matches 16-warp hcx_kernel_h2048_m8_1hop_w16<..., FP16_W=true>:
    ``wd_fp16`` has shape ``[64 CTAs, 8 dw, 4 step8, 32 lanes, 8 halves]``
    (1.00 MiB/rank) and ``inj_w`` has shape ``[64 CTAs, 4 streams, 32 cols]``
    (16 KiB/rank), zero quantization.
    """
    assert w.dtype == torch.float16 and w.shape == (272, 8192)
    dev = w.device
    col_of_lane = torch.tensor(
        [q * 8 + r for q, r in zip(_LANE_Q, _LANE_R)], dtype=torch.long, device=dev
    )
    cols = w[rank * 64 : (rank + 1) * 64]
    # [2 tile_d, 32 cols, 2 kh, 2 shalf, 64 CTAs, 4 step8, 8 k] ->
    # [64 CTAs, 8 dw (2 tile_d * 2 kh * 2 shalf), 4 step8, 32 lanes, 8 k]
    wd_fp16 = (
        cols.view(2, 32, 2, 2, 64, 4, 8)
        .permute(4, 0, 2, 3, 5, 1, 6)
        .reshape(64, 8, 4, 32, 8)[:, :, :, col_of_lane, :]
        .contiguous()
    )
    inj_w = w[256 + rank].view(4, 64, 32).permute(1, 0, 2).contiguous()
    return wd_fp16, inj_w


def pack_up_1hop_fp16(w: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack interleaved sharded [8192, 256] HC up weights in exact original FP16.

    Layout matches 16-warp hcx_kernel_h2048_m8_1hop_w16<..., FP16_W=true>:
    ``wu_fp16`` has shape ``[64 CTAs, 8 wu_idx, 4 step8, 32 lanes, 8 halves]``
    (1.00 MiB/rank), zero quantization.
    """
    assert w.dtype == torch.float16 and w.shape == (8192, 256)
    dev = w.device
    col_of_lane = torch.tensor(
        [q * 8 + r for q, r in zip(_LANE_Q, _LANE_R)], dtype=torch.long, device=dev
    )
    # w: [4 streams, 64 CTAs, 4 ranks, 8 cols, 8 wu_idx, 4 step8, 8 k]
    wu_fp16 = (
        w.view(4, 64, 4, 8, 8, 4, 8)[:, :, rank, :, :, :, :]
        .permute(1, 3, 4, 0, 2, 5)
        .reshape(64, 8, 4, 32, 8)[:, :, :, col_of_lane, :]
        .contiguous()
    )
    wu_empty = torch.empty(0, dtype=torch.float16, device=dev)
    return wu_fp16, wu_empty


_OPROJ_TYPES = {8: 4, 12: 0, 13: 1, 14: 2}  # Q8_0, Q4_K, Q5_K, Q6_K -> dmv13


def pack_output_projection(layer, *, allow_h2048_qpn8: bool = False) -> tuple | None:
    """Pack eligible row-parallel output projections for fused HCX Stage 0."""
    if (
        allow_h2048_qpn8
        and getattr(layer, "bias", None) is None
        and getattr(layer, "output_size", None) == 2048
        and getattr(layer, "input_size_per_partition", None) == 1024
    ):
        # 1. Qwen4 H=2048 signed-INT8 row-group QPN8 (NVFP4 checkpoint FP16 attn)
        rg_codes = getattr(layer, "_sm70_qwen4_out_qpn8_codes", None)
        rg_scales = getattr(layer, "_sm70_qwen4_out_qpn8_scales", None)
        if (
            isinstance(rg_codes, torch.Tensor)
            and isinstance(rg_scales, torch.Tensor)
            and rg_codes.is_cuda
            and rg_codes.dtype == torch.uint8
            and rg_codes.numel() == 2048 * 1024
            and rg_scales.is_cuda
            and rg_scales.dtype == torch.float16
            and tuple(rg_scales.shape) == (8, 2048)
        ):
            empty_high = torch.empty(0, dtype=torch.uint8, device=rg_codes.device)
            return (
                1024,
                rg_codes.contiguous(),
                empty_high,
                rg_scales.contiguous(),
                100,
            )
        # 2. Qwen4 H=2048 Block-128x128 FP8 QPN8 (FP8 checkpoint attn)
        fp8_codes = getattr(layer, "_sm70_block_fp8_qpn8_packed_codes", None)
        fp8_scales = getattr(layer, "_sm70_block_fp8_qpn8_packed_scales", None)
        if fp8_codes is None and getattr(layer, "sm70_fp8_qpn8", False):
            fp8_codes = getattr(layer, "weight", None)
            fp8_scales = getattr(layer, "weight_scale_inv", None)
        if (
            isinstance(fp8_codes, torch.Tensor)
            and isinstance(fp8_scales, torch.Tensor)
            and fp8_codes.is_cuda
            and fp8_codes.dtype == torch.uint8
            and fp8_codes.numel() == 2048 * 1024
            and fp8_scales.is_cuda
            and fp8_scales.dtype == torch.float16
            and tuple(fp8_scales.shape) == (8, 64)
        ):
            empty_high = torch.empty(0, dtype=torch.uint8, device=fp8_codes.device)
            return (
                1024,
                fp8_codes.contiguous(),
                empty_high,
                fp8_scales.contiguous(),
                101,
            )

    import numpy as np

    from vllm.model_executor.layers.quantization import gguf_dmv13_dense as dense

    qweight = getattr(layer, "qweight", None)
    qtype = getattr(getattr(layer, "qweight_type", None), "weight_type", None)
    if qweight is None or qtype not in _OPROJ_TYPES:
        return None
    raw = qweight.detach()
    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[0] != HD:
        return None
    fmt, q, s, m, gs = dense.decode(raw.cpu().numpy(), qtype)
    if q.shape[1] % 128 or fmt != _OPROJ_TYPES[qtype]:
        return None
    layout = getattr(getattr(layer, "quant_method", None), "layout", None)
    if layout is not None:
        # The GEMV consumes input_to_gguf(x); fold that reorder into the columns
        # so the fused kernel can read the vLLM-ordered activation directly.
        order = (
            layout.input_to_gguf(torch.arange(q.shape[1], dtype=torch.float32)[None])[0]
            .round()
            .long()
            .numpy()
        )
        cols = np.argsort(order)
        if (cols.reshape(-1, gs) % gs != np.arange(gs)).any():
            return None
        q = q[:, cols]
        groups = cols.reshape(-1, gs)[:, 0] // gs
        s = s[:, groups]
        if m is not None:
            m = m[:, groups]
    codes, high, scale = dense.pack(fmt, q, s, m, gs)
    dev = raw.device
    return (
        q.shape[1],
        torch.from_numpy(np.ascontiguousarray(codes)).to(dev),
        torch.from_numpy(np.ascontiguousarray(high)).to(dev),
        torch.from_numpy(np.ascontiguousarray(scale)).to(dev),
        fmt,
    )


class Sm70HcxRuntime:
    """Peer buffers and scratch shared by every HCX call of one process."""

    def __init__(self, group, device: torch.device):
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )
        from vllm.distributed.device_communicators.sm70_ring import find_peer_order

        self.reason: str | None = None
        self.top1_enabled = False
        self.diagnostic = False
        self.local_schedule = False
        self.snapshots: dict[str, dict[str, torch.Tensor]] = {}
        self.group = group
        self.rank = dist.get_rank(group)
        if dist.get_world_size(group) != 4:
            self.reason = "requires_tp4"
            return
        if not hasattr(torch.ops._C, "sm70_hcx_out"):
            self.reason = "operator_missing"
            return
        import pynvml

        local = device.index
        uuids = [""] * 4
        dist.all_gather_object(
            uuids, current_platform.get_device_uuid(local), group=group
        )
        visible = {
            current_platform.get_device_uuid(i): i
            for i in range(torch.accelerator.device_count())
        }
        pynvml.nvmlInit()
        try:
            handles = [pynvml.nvmlDeviceGetHandleByUUID(u) for u in uuids]
            direct = [
                [
                    i == j
                    or pynvml.nvmlDeviceGetP2PStatus(
                        handles[i], handles[j], pynvml.NVML_P2P_CAPS_INDEX_NVLINK
                    )
                    == pynvml.NVML_P2P_STATUS_OK
                    for j in range(4)
                ]
                for i in range(4)
            ]
        finally:
            pynvml.nvmlShutdown()
        self.full = all(direct[i][j] for i in range(4) for j in range(4))
        order = (0, 1, 2, 3) if self.full else find_peer_order(direct)
        if order is None:
            self.reason = "requires_two_direct_nvlink_peers_per_rank"
            return
        self.logical_rank = order.index(self.rank)
        if self.full:
            peers = {0, 1, 2, 3}
        else:
            peers = {
                order[self.logical_rank ^ 1],
                order[self.logical_rank ^ 2],
                self.rank,
            }
        ok = all(
            torch.ops._C.sm70_ring_native_peer_atomics(local, visible[uuids[p]])
            for p in peers
            if p != self.rank
        )
        admitted = [False] * 4
        dist.all_gather_object(admitted, ok, group=group)
        if not all(admitted):
            self.reason = "direct_cuda_peer_access_unavailable"
            return
        total = AR_BYTES + LORA_BYTES + HB_BYTES + TOP1_BYTES + COL_AG_BYTES
        with torch.accelerator.device_index(local):
            pointers = CustomAllreduce.create_shared_buffer(
                total, group=group, peer_ranks=peers
            )
            base = [pointers[r] for r in order]
            ar_sent_bytes = AR_M8_SENT_BYTES + AR_M64_SENT_BYTES
            lora_sent_bytes = LORA_M8_SENT_BYTES + LORA_M64_SENT_BYTES
            hb_sent_bytes = HB_M8_SENT_BYTES + HB_M64_SENT_BYTES
            self.ar = [p if p else 0 for p in base]
            self.ar_sentinel = [p + AR_BYTES - ar_sent_bytes if p else 0 for p in base]
            self.lora = [p + AR_BYTES if p else 0 for p in base]
            self.lora_sentinel = [
                p + AR_BYTES + LORA_BYTES - lora_sent_bytes if p else 0 for p in base
            ]
            self.hb = [p + AR_BYTES + LORA_BYTES if p else 0 for p in base]
            self.hb_sentinel = [
                p + AR_BYTES + LORA_BYTES + HB_BYTES - hb_sent_bytes if p else 0
                for p in base
            ]
            self.top1_buffers = [
                p + AR_BYTES + LORA_BYTES + HB_BYTES if p else 0 for p in base
            ]
            self.col_ag_buffers = [
                p + AR_BYTES + LORA_BYTES + HB_BYTES + TOP1_BYTES if p else 0
                for p in base
            ]
            if hasattr(torch.ops._C, "sm70_hcx_init_sentinel_ar"):
                torch.ops._C.sm70_hcx_init_sentinel_ar(
                    self.ar_sentinel[self.logical_rank], ar_sent_bytes
                )
                torch.ops._C.sm70_hcx_init_sentinel_ar(
                    self.lora_sentinel[self.logical_rank], lora_sent_bytes
                )
                torch.ops._C.sm70_hcx_init_sentinel_ar(
                    self.hb_sentinel[self.logical_rank], hb_sent_bytes
                )
            self.top1_seq = torch.zeros(1, device=device, dtype=torch.int32)
            self.col_ag_seq = torch.zeros(1, device=device, dtype=torch.int32)
            self.xn = torch.zeros(
                HCX_GROUPS * 8, KD, device=device, dtype=torch.float16
            )
            self.sq = torch.zeros(
                max(HCX_GROUPS * 80 * 8 * 4, 64 * 64 * 4),
                device=device,
                dtype=torch.float32,
            )
            self.dpart = torch.zeros(
                HCX_GROUPS * 80 * 8 * 96 * 4, device=device, dtype=torch.float32
            )
            # Legacy arrival/reset counters, local-schedule cumulative
            # counter/base, and H=2048 M=8 CTA-0 lora-ready release word.
            self.bar = torch.zeros(5, device=device, dtype=torch.int32)
            # seq[0]: M<=8 + legacy epoch; seq[1]: 9<=M<=64 bulk 1-hop epoch.
            self.seq = torch.zeros(2, device=device, dtype=torch.int32)
            self._w2_prepushed_armed = False
            torch.accelerator.synchronize()
        dist.barrier(group=group)
        logger.info_once(
            "SM70 HCX enabled (logical rank order %s, full mesh=%s).",
            tuple(order),
            self.full,
        )

    @property
    def enabled(self) -> bool:
        return self.reason is None

    def consume_w2_prepushed(self) -> bool:
        armed = bool(getattr(self, "_w2_prepushed_armed", False))
        self._w2_prepushed_armed = False
        return armed

    def top1(self, pairs: torch.Tensor) -> torch.Tensor | None:
        """Global argmax ids from TP-local FP32 (value, id) pairs, or None."""
        if not self.enabled or not 1 <= pairs.shape[0] <= TOP1_ROWS:
            return None
        out = torch.empty(pairs.shape[0], dtype=torch.int64, device=pairs.device)
        torch.ops._C.sm70_top1x_out(
            out,
            pairs.float().contiguous(),
            self.top1_buffers,
            self.top1_seq,
            self.logical_rank,
        )
        return out

    def run(
        self,
        partial,
        hidden,
        injection,
        norm_weight,
        eps,
        packed_down,
        packed_up,
        oproj=None,
        secondary=None,
        snapshot_name=None,
        outputs=None,
    ):
        m = partial.shape[0]
        hd = partial.shape[1]
        ox = ocodes = ohigh = oscale = None
        ofmt = -1
        if oproj is not None:
            k, ocodes, ohigh, oscale, ofmt = oproj
            # hcxo computes the producer GEMV itself and never reads p0.
            ox = partial.reshape(-1)[: m * k].view(m, k)
        if outputs is None:
            hidden_out = torch.empty_like(hidden)
            block = partial.new_empty((m, hd))
            injection_out = partial.new_empty((m, INJ))
        else:
            # Row slices of the caller's contiguous outputs.
            hidden_out, block, injection_out = outputs
        max_chunk = 8 if hd == 2048 else HCX_GROUPS * 8
        if m > max_chunk:
            p_contig = partial if ox is not None else partial.contiguous()
            h_contig = hidden.contiguous()
            inj_contig = injection.contiguous()
            for s in range(0, m, max_chunk):
                e = min(s + max_chunk, m)
                torch.ops._C.sm70_hcx_out(
                    p_contig[s:e],
                    None if secondary is None else secondary[s:e].contiguous(),
                    h_contig[s:e],
                    inj_contig[s:e],
                    norm_weight,
                    eps,
                    packed_down,
                    packed_up,
                    hidden_out[s:e],
                    block[s:e],
                    injection_out[s:e],
                    self.xn,
                    self.sq,
                    self.dpart,
                    self.bar,
                    self.seq,
                    self.ar,
                    self.lora,
                    self.hb,
                    self.logical_rank,
                    None,
                    int(self.full),
                    None if ox is None else ox[s:e],
                    ocodes,
                    ohigh,
                    oscale,
                    ofmt,
                    None,
                    None,
                    1e-6,
                    None,
                    self.local_schedule,
                )
            return hidden_out, block, injection_out
        snapshot = None
        if self.diagnostic and m == 5 and snapshot_name is not None:
            if oproj is not None:
                raise RuntimeError("HCX diagnosis requires separate output projections")
            inputs = {"partial": partial, "hidden": hidden, "injection": injection}
            if secondary is not None:
                inputs["secondary"] = secondary
            snapshot = self.snapshots.setdefault(snapshot_name, {})
            for key, value in inputs.items():
                if key not in snapshot:
                    snapshot[key] = torch.empty_like(value)
                snapshot[key].copy_(value)
            if "epoch" not in snapshot:
                snapshot["epoch"] = torch.empty_like(self.seq)
            snapshot["epoch"].copy_(self.seq)
        torch.ops._C.sm70_hcx_out(
            partial if ox is not None else partial.contiguous(),
            secondary,
            hidden.contiguous(),
            injection.contiguous(),
            norm_weight,
            eps,
            packed_down,
            packed_up,
            hidden_out,
            block,
            injection_out,
            self.xn,
            self.sq,
            self.dpart,
            self.bar,
            self.seq,
            self.ar,
            self.lora,
            self.hb,
            self.logical_rank,
            None,
            int(self.full),
            ox,
            ocodes,
            ohigh,
            oscale,
            ofmt,
            None,
            None,
            1e-6,
            None,
            self.local_schedule,
        )
        if snapshot is not None:
            for key, value in (
                ("hidden_out", hidden_out),
                ("block_out", block),
                ("injection_out", injection_out),
            ):
                if key not in snapshot:
                    snapshot[key] = torch.empty_like(value)
                snapshot[key].copy_(value)
        return hidden_out, block, injection_out

    def run_1hop(
        self,
        partial,
        hidden,
        injection,
        norm_weight,
        eps,
        packed_1hop,
        oproj=None,
        secondary=None,
        outputs=None,
        ar_prepushed=False,
    ):
        m = partial.shape[0]
        ox = ocodes = oscale = None
        ofmt = -1
        if oproj is not None:
            k, ocodes, _ohigh, oscale, ofmt = oproj
            ox = partial.reshape(-1)[: m * k].view(m, k)
        if outputs is None:
            hidden_out = torch.empty_like(hidden)
            block = partial.new_empty((m, partial.shape[1]))
            injection_out = partial.new_empty((m, INJ))
        else:
            hidden_out, block, injection_out = outputs
        wd_q8, wd_sc, wu_q8, wu_sc = packed_1hop
        torch.ops._C.sm70_hcx_h2048_1hop_out(
            partial if ox is not None else partial.contiguous(),
            secondary,
            hidden.contiguous(),
            injection.contiguous(),
            norm_weight,
            eps,
            wd_q8,
            wd_sc,
            wu_q8,
            wu_sc,
            hidden_out,
            block,
            injection_out,
            self.sq,
            self.dpart,
            self.bar,
            self.seq,
            self.ar_sentinel,
            self.lora_sentinel,
            self.hb_sentinel,
            self.logical_rank,
            ox,
            ocodes,
            oscale,
            ofmt,
            ar_prepushed,
        )
        return hidden_out, block, injection_out


_RUNTIME: Sm70HcxRuntime | None = None


def current_hcx_runtime() -> Sm70HcxRuntime | None:
    return _RUNTIME


def get_hcx_runtime(device: torch.device) -> Sm70HcxRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        from vllm.distributed import get_tp_group

        _RUNTIME = Sm70HcxRuntime(get_tp_group().cpu_group, device)
    return _RUNTIME


def partial_moe_output(name, shared, routed, hidden_dim):
    return torch.ops.vllm.qwen38_sm70_hcx_moe_output(shared, routed, name, hidden_dim)


def partial_projection(name, hidden):
    return torch.ops.vllm.qwen38_sm70_hcx_output_projection(hidden, name)


def partial_projection_out(name, hidden, out):
    torch.ops.vllm.qwen38_sm70_hcx_output_projection_out(out, hidden, name)


def maybe_top1_exchange(local_pair):
    runtime = current_hcx_runtime()
    if runtime is None or not getattr(runtime, "top1_enabled", False):
        return None
    tokens = runtime.top1(local_pair)
    if tokens is not None:
        logger.info_once("SM70 two-hop top1 exchange enabled.")
    return tokens


if hasattr(torch.ops._C, "sm70_hcx_col_allgather_out"):

    @torch.library.register_fake("_C::sm70_hcx_col_allgather_out")
    def _sm70_hcx_col_allgather_out_fake(out, src, buffers, seq, rank):
        return None


if hasattr(torch.ops._C, "sm70_hcx_masked_allgather_f16_to_f32_out"):

    @torch.library.register_fake("_C::sm70_hcx_masked_allgather_f16_to_f32_out")
    def _sm70_hcx_masked_allgather_f16_to_f32_out_fake(
        out_f32, src_f16, guard_i32, buffers, seq, rank, valid_vocab
    ):
        return None


if hasattr(torch.ops._C, "sm70_dflash_ar_conv_rmsnorm_out"):

    @torch.library.register_fake("_C::sm70_dflash_ar_conv_rmsnorm_out")
    def _sm70_dflash_ar_conv_rmsnorm_out_fake(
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
        seq,
        rank,
    ):
        return None


def maybe_col_allgather(
    src: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor | None:
    """1-stage NVLink TP4 column AllGather [M, C] -> [M, 4*C] for FP16."""
    runtime = current_hcx_runtime()
    if (
        runtime is None
        or not runtime.enabled
        or not runtime.full
        or not src.is_cuda
        or src.dtype != torch.float16
        or src.ndim != 2
        or src.shape[0] < 1
        or src.shape[1] % 8 != 0
        or src.numel() > 131072
        or not hasattr(torch.ops._C, "sm70_hcx_col_allgather_out")
    ):
        return None
    src_c = src.contiguous()
    out_shape = (src_c.shape[0], src_c.shape[1] * 4)
    target = (
        out
        if (
            out is not None
            and out.shape == out_shape
            and out.dtype == torch.float16
            and out.device == src_c.device
            and out.is_contiguous()
        )
        else src_c.new_empty(out_shape)
    )
    torch.ops._C.sm70_hcx_col_allgather_out(
        target, src_c, runtime.col_ag_buffers, runtime.col_ag_seq, runtime.logical_rank
    )
    logger.info_once("SM70 NVLink P2P column AllGather enabled.")
    return target

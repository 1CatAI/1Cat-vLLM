# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp position-learning enhancement layers."""

import ctypes
import math
import os
import resource
import time
import weakref
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.config import (
    CacheConfig,
    CUDAGraphMode,
    ModelConfig,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.config.execution_policy import layer_policy, ple_policy
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.kernels.ple.disk_rows import (
    MappedRowGatherKernel,
    prepare_mapped_row_gather,
)
from vllm.model_executor.kernels.ple.ngram import (
    SM70_PLE_NGRAM,
    sm70_ple_ngram_ids,
)
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.ple_offload_layer import (
    PleOffloadLayer,
    is_offload_process,
    ple_offload_enabled,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    create_fp8_scale_parameter,
    create_fp8_weight_parameter,
    is_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.parameter import (
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)
from vllm.triton_utils import tl, triton
from vllm.utils.mem_utils import format_gib
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import (
    direct_register_custom_op,
    get_accelerator_view_from_cpu_tensor,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from ..common.ple import (
    PLE_SHARD_PREFIX,
    PLEDiskSegment,
    PLEPlacement,
    PLERemotePlacement,
    auto_ple_host_budget_bytes,
    available_host_bytes,
    cap_host_budget_bytes,
    copy_ple_embedding_shard_,
    copy_ple_embedding_shard_tiers_,
    kv_cache_bytes_for_max_model_len,
    plan_ple_disk_segments,
    plan_ple_placement,
    ple_cascade_configured,
    ple_disk_mask,
    ple_host_budget_bytes,
    ple_host_reserve_bytes,
    ple_vram_reserve_bytes,
    total_host_bytes,
)

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PLE_LAYER_PRIME = 10007
_MADV_RANDOM = 1
_MADV_DONTNEED = 4
# Offload-worker batches up to this size (four MTP4 verify requests = 20) hash
# n-grams in plain Python instead of many small Torch CPU ops.
_CPU_SMALL_NGRAM_TOKENS = 64

logger = init_logger(__name__)
_PLE_DIAGNOSTIC_BUFFERS: dict[str, torch.Tensor] = {}


def _ple_diagnostic_snapshot(tensor: torch.Tensor, label: str) -> torch.Tensor:
    # Return an owned clone: an unannotated custom-op output cannot alias its
    # input. The retained copy is diagnostic-only, outside speed comparisons.
    output = tensor.clone()
    if tensor.shape[0] == 5:
        if label not in _PLE_DIAGNOSTIC_BUFFERS:
            _PLE_DIAGNOSTIC_BUFFERS[label] = torch.empty_like(output)
        _PLE_DIAGNOSTIC_BUFFERS[label].copy_(output)
    return output


direct_register_custom_op(
    "qwen4_exp_ple_diagnostic_snapshot",
    _ple_diagnostic_snapshot,
    fake_impl=lambda tensor, label: torch.empty_like(tensor),
)


def snapshot_ple_diagnostic(
    tensor: torch.Tensor, label: str, enabled: bool
) -> torch.Tensor:
    if enabled and tensor.is_cuda:
        return torch.ops.vllm.qwen4_exp_ple_diagnostic_snapshot(tensor, label)
    return tensor


def _advise_random_file_access(tensor: torch.Tensor) -> str:
    """Require a lazy file mapping and disable destructive mmap read-around."""
    if tensor.device.type != "cpu" or tensor.is_meta:
        raise RuntimeError("PLE disk shards must be real CPU tensors")
    address = tensor.data_ptr()
    mapped_path = None
    with open("/proc/self/maps") as mappings:
        for line in mappings:
            fields = line.rstrip().split(maxsplit=5)
            start_text, end_text = fields[0].split("-", maxsplit=1)
            if int(start_text, 16) <= address < int(end_text, 16):
                # Shared anonymous memory shows up as "/dev/zero (deleted)".
                if (
                    len(fields) == 6
                    and fields[5].startswith("/")
                    and not fields[5].startswith("/dev/zero")
                ):
                    mapped_path = fields[5]
                break
    if mapped_path is None:
        raise RuntimeError(
            "VLLM_PLE_DISK_OFFLOAD requires lazy file-backed safetensor "
            "weights; eager or copied tensors are unsupported"
        )

    _madvise_mapped_tensor(tensor, _MADV_RANDOM)
    return mapped_path


def _madvise_mapped_tensor(tensor: torch.Tensor, advice: int) -> None:
    """Apply one madvise value to the pages a mapped CPU tensor covers."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    address = tensor.data_ptr()
    byte_count = tensor.numel() * tensor.element_size()
    aligned_address = address - address % page_size
    aligned_end = (address + byte_count + page_size - 1) // page_size * page_size
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.madvise(
        ctypes.c_void_p(aligned_address),
        ctypes.c_size_t(aligned_end - aligned_address),
        advice,
    ):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


@triton.jit
def _apply_float32_sign_bit(value, sign_bit):
    """Apply an FP8 sign bit without canonicalizing negative zero."""

    value_bits = tl.cast(value, tl.uint32, bitcast=True)
    signed_bits = value_bits | (sign_bit.to(tl.uint32) << 31)
    return tl.cast(signed_bits, tl.float32, bitcast=True)


@triton.jit
def _e4m3fn_byte_to_float(raw):
    """Decode E4M3FN bytes without requiring native FP8 on SM70."""

    raw_i32 = raw.to(tl.int32)
    sign_bit = (raw_i32 >> 7) & 1
    exponent = (raw_i32 >> 3) & 0x0F
    mantissa = raw_i32 & 0x07
    mantissa_f32 = mantissa.to(tl.float32)
    normal = (1.0 + mantissa_f32 * 0.125) * tl.exp2(exponent.to(tl.float32) - 7.0)
    subnormal = mantissa_f32 * 0.001953125  # 2**-9
    value = _apply_float32_sign_bit(
        tl.where(exponent == 0, subnormal, normal), sign_bit
    )
    is_nan = (exponent == 0x0F) & (mantissa == 0x07)
    return tl.where(is_nan, float("nan"), value)


@triton.jit
def _gather_ple_fp8_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    scale_ptr,
    output_ptr,
    embedding_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Gather and dequantize one PLE row per program from pinned host memory."""

    row_idx = tl.program_id(0)
    local_idx = tl.load(ids_ptr + row_idx)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    byte_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    raw = tl.load(
        byte_ptr + local_idx * embedding_dim + offsets,
        mask=mask,
        other=0,
    )
    scale = tl.load(scale_ptr).to(tl.float32)
    values = _e4m3fn_byte_to_float(raw) * scale
    tl.store(output_ptr + row_idx * embedding_dim + offsets, values, mask=mask)


@triton.jit
def _gather_ple_raw_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    STORAGE_DTYPE: tl.constexpr,
):
    """Gather one unquantized PLE row per program from pinned host memory."""

    row_idx = tl.program_id(0)
    local_idx = tl.load(ids_ptr + row_idx)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    typed_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(STORAGE_DTYPE))
    values = tl.load(
        typed_ptr + local_idx * embedding_dim + offsets,
        mask=mask,
        other=0,
    )
    tl.store(output_ptr + row_idx * embedding_dim + offsets, values, mask=mask)


@triton.jit
def _dequantize_ple_fp8_bytes_kernel(
    input_ptr,
    scale_ptr,
    output_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Dequantize raw E4M3FN bytes without exposing FP8 to SM70 Inductor."""

    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    raw = tl.load(input_ptr + offsets, mask=mask, other=0)
    scale = tl.load(scale_ptr).to(tl.float32)
    values = _e4m3fn_byte_to_float(raw) * scale
    tl.store(output_ptr + offsets, values, mask=mask)


@triton.jit
def _qwen38_ple_m1_ngram_ids_kernel(
    input_ids_ptr,
    ngram_context_ptr,
    multipliers_ptr,
    sizes_ptr,
    offsets_ptr,
    output_ptr,
    EOS_TOKEN_ID: tl.constexpr,
):
    """Compute the exact Qwen3.8 M=1 ngram-2/3 IDs in one launch."""

    head = tl.arange(0, 16)
    current = tl.load(input_ids_ptr).to(tl.int64)
    older = tl.load(ngram_context_ptr).to(tl.int64)
    previous = tl.load(ngram_context_ptr + 1).to(tl.int64)

    # ``compute_ngram_ids`` resets history at EOS. The immediately previous
    # token remains the ngram-2 source (and is itself EOS), while ngram-3 must
    # not reach across that boundary.
    older = tl.where(previous == EOS_TOKEN_ID, EOS_TOKEN_ID, older)
    multiplier0 = tl.load(multipliers_ptr).to(tl.int64)
    multiplier1 = tl.load(multipliers_ptr + 1).to(tl.int64)
    multiplier2 = tl.load(multipliers_ptr + 2).to(tl.int64)
    mixed2 = (current * multiplier0) ^ (previous * multiplier1)
    mixed3 = mixed2 ^ (older * multiplier2)
    mixed = tl.where(head < 8, mixed2, mixed3)

    size = tl.load(sizes_ptr + head).to(tl.int64)
    offset = tl.load(offsets_ptr + head).to(tl.int64)
    remainder = mixed % size
    # PTX signed remainder follows the dividend, whereas torch.remainder is
    # always non-negative for these positive vocabulary sizes.
    remainder = tl.where(remainder < 0, remainder + size, remainder)
    tl.store(output_ptr + head, remainder + offset)


@triton.jit
def _qwen38_ple_m1_short_conv_kernel(
    x_ptr,
    state_ptr,
    weight_ptr,
    output_ptr,
    state_index_ptr,
    has_initial_ptr,
    STATE_STRIDE_0: tl.constexpr,
    STATE_STRIDE_1: tl.constexpr,
    STATE_STRIDE_2: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fuse exact Qwen3.8 M=1 dilated conv and state-cache update."""

    hidden = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    hidden_mask = hidden < HIDDEN_SIZE
    state_index = tl.load(state_index_ptr).to(tl.int64)
    valid = state_index != NULL_STATE_ID
    safe_state_index = tl.where(valid, state_index, 0)
    use_initial = valid
    if HAS_INITIAL:
        use_initial &= tl.load(has_initial_ptr).to(tl.int1)
    state_base = safe_state_index * STATE_STRIDE_0 + hidden * STATE_STRIDE_1
    state_mask = hidden_mask & use_initial

    s0 = tl.load(state_ptr + state_base, mask=state_mask, other=0.0).to(tl.float32)
    s1 = tl.load(
        state_ptr + state_base + STATE_STRIDE_2,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    s2 = tl.load(
        state_ptr + state_base + 2 * STATE_STRIDE_2,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    s3 = tl.load(
        state_ptr + state_base + 3 * STATE_STRIDE_2,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    s4 = tl.load(
        state_ptr + state_base + 4 * STATE_STRIDE_2,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    s5 = tl.load(
        state_ptr + state_base + 5 * STATE_STRIDE_2,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    s6 = tl.load(
        state_ptr + state_base + 6 * STATE_STRIDE_2,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    s7 = tl.load(
        state_ptr + state_base + 7 * STATE_STRIDE_2,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    s8 = tl.load(
        state_ptr + state_base + 8 * STATE_STRIDE_2,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)
    x = tl.load(x_ptr + hidden, mask=hidden_mask, other=0.0).to(tl.float32)
    w0 = tl.load(weight_ptr + hidden * 4).to(tl.float32)
    w1 = tl.load(weight_ptr + hidden * 4 + 1).to(tl.float32)
    w2 = tl.load(weight_ptr + hidden * 4 + 2).to(tl.float32)
    w3 = tl.load(weight_ptr + hidden * 4 + 3).to(tl.float32)
    conv = s0 * w0
    conv += s3 * w1
    conv += s6 * w2
    conv += x * w3
    # Preserve the depthwise-conv FP16 output boundary. The caller deliberately
    # retains native F.silu because its SM70 rounding differs slightly from
    # Triton's sigmoid approximation.
    conv = conv.to(tl.float16)
    tl.store(output_ptr + hidden, tl.where(valid, conv, 0.0), mask=hidden_mask)

    update_mask = hidden_mask & valid
    tl.store(state_ptr + state_base, s1, mask=update_mask)
    tl.store(state_ptr + state_base + STATE_STRIDE_2, s2, mask=update_mask)
    tl.store(state_ptr + state_base + 2 * STATE_STRIDE_2, s3, mask=update_mask)
    tl.store(state_ptr + state_base + 3 * STATE_STRIDE_2, s4, mask=update_mask)
    tl.store(state_ptr + state_base + 4 * STATE_STRIDE_2, s5, mask=update_mask)
    tl.store(state_ptr + state_base + 5 * STATE_STRIDE_2, s6, mask=update_mask)
    tl.store(state_ptr + state_base + 6 * STATE_STRIDE_2, s7, mask=update_mask)
    tl.store(state_ptr + state_base + 7 * STATE_STRIDE_2, s8, mask=update_mask)
    tl.store(state_ptr + state_base + 8 * STATE_STRIDE_2, x, mask=update_mask)


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime_64(value: int) -> bool:
    if value < 2:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % prime == 0:
            return value == prime
    exponent = value - 1
    shifts = 0
    while exponent % 2 == 0:
        exponent //= 2
        shifts += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        witness = pow(base, exponent, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def _nth_prime_after(start: int, count: int) -> int:
    prime = int(start)
    for _ in range(count):
        candidate = prime + 1
        if candidate <= 2:
            prime = 2
            continue
        if candidate % 2 == 0:
            candidate += 1
        while not _is_prime_64(candidate):
            candidate += 2
        prime = candidate
    return prime


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float,
        group_size: int | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        if self.group_size is None:
            variance = hidden_states.square().mean(dim=-1, keepdim=True)
            normalized = hidden_states * torch.rsqrt(variance + self.eps)
        else:
            grouped = hidden_states.unflatten(
                -1, (hidden_states.shape[-1] // self.group_size, self.group_size)
            )
            variance = grouped.square().mean(dim=-1, keepdim=True)
            normalized = (grouped * torch.rsqrt(variance + self.eps)).flatten(-2)
        return (normalized * (1.0 + self.weight.float())).to(input_dtype)


class Qwen4ExpPLEFp8EmbeddingMethod(QuantizeMethodBase):
    """FP8 PLE embedding with one global checkpoint scale."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        weight_loader = extra_weight_attrs.get("weight_loader")
        weight = create_fp8_weight_parameter(
            sum(output_partition_sizes), input_size_per_partition, weight_loader
        )
        layer.register_parameter("weight", weight)

        weight_scale = create_fp8_scale_parameter(
            PerTensorScaleParameter,
            output_partition_sizes,
            input_size_per_partition,
            None,
            weight_loader,
            # Keep graph inputs in the requested model dtype. In particular,
            # an otherwise-FP16 graph cannot retain a BF16 scale parameter on
            # SM70 because Inductor rejects BF16 graph inputs there.
            scale_dtype=params_dtype,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("PLE FP8 weights only support embedding lookup")

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        pinned_lookup = getattr(layer, "embedding_lookup", None)
        if pinned_lookup is not None:
            return pinned_lookup(input_)
        get_accelerator_weight = getattr(layer, "get_accelerator_weight", None)
        weight = (
            get_accelerator_weight(input_.device)
            if get_accelerator_weight is not None
            else layer.weight
        )
        return F.embedding(input_, weight)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        prepare_accelerator_weight = getattr(layer, "prepare_accelerator_weight", None)
        if prepare_accelerator_weight is not None:
            prepare_accelerator_weight()


class Qwen4ExpPLERawEmbeddingMethod(QuantizeMethodBase):
    """Unquantized PLE embedding held at the model dtype.

    For checkpoints that ship the n-gram table in BF16/FP16 instead of FP8.
    Storage doubles to 2 bytes per element; the pinned-host UVA gather path is
    otherwise identical to the FP8 one, so decode keeps reading rows straight
    out of host memory instead of routing through the CPU-offload process.
    """

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )
        layer.register_parameter("weight", weight)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("PLE raw weights only support embedding lookup")

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        pinned_lookup = getattr(layer, "embedding_lookup", None)
        if pinned_lookup is not None:
            return pinned_lookup(input_)
        get_accelerator_weight = getattr(layer, "get_accelerator_weight", None)
        weight = (
            get_accelerator_weight(input_.device)
            if get_accelerator_weight is not None
            else layer.weight
        )
        return F.embedding(input_, weight)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        prepare_accelerator_weight = getattr(layer, "prepare_accelerator_weight", None)
        if prepare_accelerator_weight is not None:
            prepare_accelerator_weight()


# Unquantized pinned-host PLE storage dtypes and the names of their Triton
# element types. The types are looked up on use: without Triton, ``tl`` is a
# placeholder that has none of them, and this module still has to import.
_TRITON_STORAGE_DTYPES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_RAW_PLE_STORAGE_NAMES = ("", "bfloat16", "float16", "float32")


def _get_ple_embedding_quant_method(
    quant_config: QuantizationConfig | None,
    prefix: str,
    *,
    force_fp8_storage: bool = False,
) -> QuantizeMethodBase | None:
    """Select an embedding implementation that preserves checkpoint storage."""

    from vllm.model_executor.layers.quantization.gguf import (
        GGUFConfig,
    )

    if isinstance(quant_config, GGUFConfig):
        from .gguf_embedding import Qwen4ExpPLEGGUFEmbeddingMethod

        return Qwen4ExpPLEGGUFEmbeddingMethod(quant_config)

    if force_fp8_storage:
        return Qwen4ExpPLEFp8EmbeddingMethod()
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )

    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        # ModelOpt mixed-precision checkpoints (e.g. nvidia's Flash-Next NVFP4)
        # declare the FP8 PLE table per layer in quantized_layers instead of
        # setting ple_embedding_dtype in the model config.
        if quant_config.is_layer_excluded(prefix):
            return None
        if quant_config._resolve_quant_algo(prefix) != "FP8":
            return None
        return Qwen4ExpPLEFp8EmbeddingMethod()
    if not isinstance(quant_config, Fp8Config):
        return None
    if not quant_config.is_checkpoint_fp8_serialized:
        return None

    ignored_layers = quant_config.ignored_layers
    if is_layer_skipped(
        prefix,
        ignored_layers,
        quant_config.packed_modules_mapping,
    ):
        return None
    # PLE checkpoint shards form one runtime embedding parameter.
    shard_prefix = f"{prefix}.shard_"
    if any(name.startswith(shard_prefix) for name in ignored_layers):
        return None
    return Qwen4ExpPLEFp8EmbeddingMethod()


def _should_use_pinned_host_ple(config: Qwen4ExpTextConfig) -> bool:
    # The dedicated CPU-offload process owns and executes the embedding table
    # directly. The UVA pinned-host implementation is only for GPU execution.
    if is_offload_process():
        return False
    if ple_cascade_configured():
        return True
    explicit = getattr(config, "ple_offload_embedding", None)
    if explicit is not None:
        return bool(explicit)
    if not current_platform.is_cuda():
        return False
    # Decide on THIS worker's device: on a heterogeneous pipeline the PLE
    # stage is not necessarily device 0 of the visible list. Every
    # pre-Ampere card takes the split placement, not only exact Volta: the
    # generic path dequantizes the whole FP8 table to fp16 inside the
    # compiled graph (47.7 GiB for Qwen3.8 Flash Next), which none of them
    # can hold.
    capability = current_platform.get_device_capability(
        device_id=torch.accelerator.current_device_index()
    )
    return capability is not None and capability.major < 8


# cudaHostRegisterPortable | cudaHostRegisterMapped. On a UVA system this is
# what cudaHostRegisterDefault already means; it is spelled out because the
# UVA gather depends on the mapping (get_cuda_view_from_cpu_tensor asks
# cudaHostGetDevicePointer for the device address of registered memory).
_CUDA_HOST_REGISTER_PORTABLE_MAPPED = 0x01 | 0x02


def _unregister_host_ptr(ptr: int) -> None:
    # Runs only when the table is garbage collected; process exit releases
    # the registration together with the CUDA context.
    torch.cuda.cudart().cudaHostUnregister(ptr)


def _pin_host_tensor_exact(tensor: torch.Tensor) -> None:
    """Page-lock a CPU tensor at exactly its own size.

    ``pin_memory=True`` goes through torch's CachingHostAllocator, which
    rounds every request up to the next power of two before allocating
    (torch 2.10 ATen/core/CachingHostAllocator.h:251,278), so an 11.92 GiB
    per-rank PLE share pinned 16 GiB. Registering an ordinary allocation pins
    ``nbytes`` and nothing more -- the same bypass vLLM's
    simple_kv_offload/cuda_mem_ops.py:pin_tensor uses for its CPU KV cache.
    """
    ptr = tensor.data_ptr()
    err = torch.cuda.cudart().cudaHostRegister(
        ptr, tensor.nbytes, _CUDA_HOST_REGISTER_PORTABLE_MAPPED
    )
    if err.value != 0:
        raise RuntimeError(
            f"cudaHostRegister of the {format_gib(tensor.nbytes)} PLE host "
            f"share failed: {err}"
        )
    if not tensor.is_pinned():
        # get_cuda_view_from_cpu_tensor would otherwise take its unpinned
        # branch and cudaHostAlloc a second full copy of the table.
        torch.cuda.cudart().cudaHostUnregister(ptr)
        raise RuntimeError("PLE host share is not pinned after cudaHostRegister")
    finalizer = weakref.finalize(tensor, _unregister_host_ptr, ptr)
    # ``atexit`` is a documented writable property; typeshed's __slots__
    # declaration does not list it.
    finalizer.atexit = False  # type: ignore[misc]


class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """TP-sharded PLE table split between device memory and pinned host.

    Storage is FP8 with a global scale, or the checkpoint's unquantized
    BF16/FP16 dtype; placement, loading and the UVA gather are shared and only
    the gather kernel differs. The disk tier and the PLE offload worker's
    remote rows carry FP8 bytes only, so unquantized storage is limited to the
    device and pinned-host tiers and is rejected before any table is built
    when a disk tier is requested.

    The base embedding is constructed on the meta device, so nothing is
    allocated up front. The real tables are built lazily on the first
    checkpoint shard (or when the accelerator view is prepared), when every
    other weight of this pipeline stage is already placed and the automatic
    budget can measure the real headroom: rows that fit beside the weights,
    the KV cache of the requested context and a reserve stay in device
    memory, only the remainder goes to pinned host memory and is gathered
    through a stable UVA view. ``VLLM_QWEN4EXP_PLE_HOST_GIB`` fixes the host
    share instead. With the overflow cascade the rows beyond both tiers stay
    unallocated here and arrive from the PLE offload worker. Gathers always
    read both halves (an unused half reads row 0), because branching on the
    ids would need a device-to-host sync on every decode step.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        params_dtype: torch.dtype | None,
        padding_size: int,
        prefix: str,
        quant_method: QuantizeMethodBase,
    ) -> None:
        if not is_pin_memory_available():
            raise RuntimeError("Qwen4Exp PLE host offload requires pinned host memory")
        if not isinstance(
            quant_method,
            (Qwen4ExpPLEFp8EmbeddingMethod, Qwen4ExpPLERawEmbeddingMethod),
        ):
            raise NotImplementedError(
                "Qwen4Exp pinned-host PLE requires FP8 or unquantized storage"
            )
        self._is_fp8_storage = isinstance(quant_method, Qwen4ExpPLEFp8EmbeddingMethod)

        with torch.device("meta"):
            super().__init__(
                num_embeddings,
                embedding_dim,
                params_dtype=params_dtype,
                padding_size=padding_size,
                prefix=prefix,
                quant_method=quant_method,
            )

        meta_weight = self._parameters.get("weight")
        if not isinstance(meta_weight, torch.Tensor):
            raise RuntimeError("Qwen4Exp PLE meta weight was not initialized")
        self._meta_weight_shape = tuple(meta_weight.shape)
        # The gather op resolves this module by name at run time (see
        # qwen4_exp_ple_pinned_gather): a raw table pointer must never enter a
        # compiled graph, because a reloaded AOT artifact would carry the
        # address of a buffer that no longer exists in the new process.
        self.layer_name = prefix
        static_forward_context = (
            get_current_vllm_config().compilation_config.static_forward_context
        )
        if prefix in static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_forward_context[prefix] = self
        self._meta_weight_dtype = meta_weight.dtype
        # Placeholder parameter: keeps the loader contract (a CPU-resident
        # ``weight`` that must not be moved to the device) without holding
        # rows; the tables live in ple_device_table / ple_host_storage.
        placeholder = ModelWeightParameter(
            data=torch.empty(
                (0, self.embedding_dim),
                dtype=meta_weight.dtype,
                device="cpu",
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=self.weight_loader,
        )
        placeholder._vllm_keep_on_cpu = True
        self.weight = placeholder
        self.weight_scale: torch.Tensor | None
        if self._is_fp8_storage:
            self.weight_scale = create_fp8_scale_parameter(
                PerTensorScaleParameter,
                [self.num_embeddings_per_partition],
                self.embedding_dim,
                None,
                self.weight_loader,
                scale_dtype=params_dtype,
            )
        else:
            # Unquantized storage carries no global scale.
            self.weight_scale = None
        self._accelerator_weight_views: dict[int, torch.Tensor] = {}
        self._accelerator_weight_ptrs: dict[int, int] = {}
        # FP8 rows are emitted at the scale dtype, unquantized rows as stored.
        self._output_dtype = (
            self.weight_scale.dtype
            if self.weight_scale is not None
            else self._meta_weight_dtype
        )
        # Every placement figure is in bytes of the storage dtype: one per
        # element for FP8, two for an unquantized BF16/FP16 table.
        self._row_bytes = self.embedding_dim * meta_weight.element_size()
        self._device_rows = 0
        self._host_rows = 0
        self._disk_rows = 0
        self._device_table_ptr = 0
        self.ple_device_table: torch.Tensor | None = None
        self.ple_host_storage: torch.Tensor | None = None
        self._checkpoint_shard_loaded = False

    @property
    def local_rows(self) -> int:
        """Rows this rank holds itself: the device tier followed by the host tier."""
        self.materialize_tables()
        return self._device_rows + self._host_rows

    def _device_spill_bytes(self, device: torch.device, table_bytes: int) -> int:
        """Bytes of the table that do not fit beside the weights and the KV cache."""
        vllm_config = get_current_vllm_config()
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        kv_bytes = kv_cache_bytes_for_max_model_len(vllm_config)
        reserve_bytes = ple_vram_reserve_bytes(total_bytes)
        gmu = vllm_config.cache_config.gpu_memory_utilization
        spill = auto_ple_host_budget_bytes(
            table_bytes=table_bytes,
            device_total_bytes=total_bytes,
            device_allocated_bytes=total_bytes - free_bytes,
            gpu_memory_utilization=gmu,
            kv_cache_bytes=kv_bytes,
            reserve_bytes=reserve_bytes,
        )
        logger.info(
            "Qwen4Exp PLE auto placement: %s usable at gmu=%.2f, %s already "
            "allocated, %s KV for %d tokens, %s reserve -> %s of the table do "
            "not fit in device memory",
            format_gib(int(total_bytes * gmu)),
            gmu,
            format_gib(total_bytes - free_bytes),
            format_gib(kv_bytes),
            vllm_config.model_config.max_model_len,
            format_gib(reserve_bytes),
            format_gib(spill),
        )
        return spill

    def _cap_derived_host_budget(self, budget: int) -> int:
        """Bound a derived host budget by this rank's share of the host memory.

        What no longer spills to the host stays on the device or goes to the
        disk tier. A configured budget is checked once before the ranks start
        (check_ple_host_share) and used as given.
        """
        host_available = available_host_bytes()
        host_total = total_host_bytes()
        if not budget or host_available is None or host_total is None:
            return budget
        # The table lives on the first pipeline stage only, so its
        # tensor-parallel ranks are the ones sharing this host's memory.
        parallel = get_current_vllm_config().parallel_config
        ranks = min(parallel.tensor_parallel_size, parallel.local_world_size) * (
            parallel.data_parallel_size_local
        )
        host_reserve = ple_host_reserve_bytes(host_total)
        capped = cap_host_budget_bytes(
            budget_bytes=budget,
            available_bytes=host_available,
            reserve_bytes=host_reserve,
            ranks_sharing_host=ranks,
        )
        if capped == budget:
            return budget
        logger.warning(
            "Qwen4Exp PLE host budget cut from %s to %s: %s host memory "
            "available, %s kept in reserve, shared by %d tensor-parallel ranks. "
            "The rest of the table stays on the device or goes to the disk "
            "tier; if the requested context no longer fits, the KV allocator "
            "reports the reachable max_model_len.",
            format_gib(budget),
            format_gib(capped),
            format_gib(host_available),
            format_gib(host_reserve),
            ranks,
        )
        return capped

    def _plan_placement(self, device: torch.device) -> PLEPlacement:
        """Place the rows of this rank across the three tiers of the cascade.

        Without the cascade a configured host share leaves the device the rest
        unmeasured, as before. With the cascade the device tier is measured, so
        the rows beyond device and host are read from the mapped checkpoint on
        disk -- instead of overcommitting the device.
        """
        # Packed GGUF tables set _storage_dim; resident tables carry their
        # storage row bytes; anything else is one byte per element (FP8).
        row_bytes = getattr(
            self, "_storage_dim", getattr(self, "_row_bytes", self.embedding_dim)
        )
        total_rows = self._meta_weight_shape[0]
        table_bytes = total_rows * row_bytes
        runtime = get_current_vllm_config_or_none()
        if not getattr(self, "_is_fp8_storage", True) and (
            ple_cascade_configured()
            or (runtime is not None and runtime.kernel_config.ple_disk_only)
        ):
            # The disk tier is read by the PLE offload worker as raw FP8 bytes
            # and dequantized with the global scale; an unquantized table has
            # neither, so it must not be split onto that tier.
            raise NotImplementedError(
                "Qwen4Exp unquantized PLE storage "
                f"({self._meta_weight_dtype}) supports the device and "
                "pinned-host tiers only; disable the PLE disk tier "
                "(kernel_config.ple_disk_cascade / ple_disk_only)."
            )
        if runtime and runtime.kernel_config.ple_disk_only:
            return plan_ple_placement(
                total_rows=total_rows,
                row_bytes=row_bytes,
                host_budget_bytes=row_bytes,
                vram_budget_bytes=0,
                disk_allowed=True,
            )
        explicit_host = ple_host_budget_bytes()
        cascade = ple_cascade_configured()
        from vllm.model_executor.kernels.ple.gguf_pinned import pinned_decode_active

        hybrid = ple_policy().hybrid or pinned_decode_active()
        spill = None
        if cascade or (explicit_host is None and not hybrid):
            spill = self._device_spill_bytes(device, table_bytes)
        if explicit_host is not None:
            host_budget = explicit_host
        elif hybrid:
            # Cache pages are resolved after model loading. Hybrid placement
            # keeps the entire table on host and does not need a provisional
            # device/KV estimate, which can reject not-yet-padded CSA pages.
            host_budget = self._cap_derived_host_budget(table_bytes)
            logger.info(
                "Qwen4Exp hybrid PLE auto placement: %s of the table go to "
                "host memory before cache layout resolution",
                format_gib(host_budget),
            )
        else:
            assert spill is not None
            host_budget = self._cap_derived_host_budget(spill)
        vram_budget = None
        if cascade:
            assert spill is not None
            # A partial row of the spill still fits beside the rest on the
            # device, as it does without the cascade.
            vram_budget = table_bytes - (spill // row_bytes) * row_bytes
        placement = plan_ple_placement(
            total_rows=total_rows,
            row_bytes=row_bytes,
            host_budget_bytes=host_budget,
            vram_budget_bytes=vram_budget,
            disk_allowed=cascade,
        )
        if placement.disk_rows and not placement.local_rows:
            # The gathers of both resident tiers always run and read row 0.
            raise RuntimeError(
                "Qwen4Exp PLE cascade needs at least one resident row per rank; "
                "raise VLLM_QWEN4EXP_PLE_HOST_GIB or free device memory."
            )
        return placement

    def materialize_tables(self) -> None:
        """Allocate the device and host parts of the table (idempotent)."""
        if self.ple_device_table is not None:
            return
        device = torch.device("cuda", torch.accelerator.current_device_index())
        placement = self._plan_placement(device)
        device_table = torch.empty(
            (placement.vram_rows, self.embedding_dim),
            dtype=self._meta_weight_dtype,
            device=device,
        )
        host_storage = torch.empty(
            (placement.host_rows, self.embedding_dim),
            dtype=self._meta_weight_dtype,
            device="cpu",
        )
        if placement.host_rows > 0:
            _pin_host_tensor_exact(host_storage)
        # Publish only a complete allocation so a host allocation failure
        # cannot leave the idempotent path pointing at a half-built table.
        self.ple_device_table = device_table
        self.ple_host_storage = host_storage
        self._device_rows = placement.vram_rows
        self._host_rows = placement.host_rows
        self._disk_rows = placement.disk_rows
        # Cached as a plain int: torch.compile cannot trace data_ptr() inside
        # the forward, the same reason the host pointer is cached below.
        self._device_table_ptr = self.ple_device_table.data_ptr()
        logger.info(
            "Qwen4Exp PLE table placement: %d of %d rows in device memory "
            "(%s), %d rows in pinned host memory (%s), %d rows on the disk "
            "tier (%s), storage=%s",
            placement.vram_rows,
            placement.total_rows,
            format_gib(placement.vram_rows * self._row_bytes),
            placement.host_rows,
            format_gib(placement.host_rows * self._row_bytes),
            placement.disk_rows,
            format_gib(placement.disk_rows * self._row_bytes),
            self._meta_weight_dtype,
        )

    def load_shard(
        self,
        loaded_weight: torch.Tensor,
        *,
        checkpoint_start: int,
        tp_start: int,
        tp_end: int,
    ) -> int:
        """Copy one checkpoint shard into whichever resident tier owns its rows."""
        # The copy below would cast E4M3 rows to floating point, or the reverse,
        # without an error and without the global scale. Stop when the metadata
        # the table was built from does not describe the stored rows. A packed
        # GGUF table has no such flag and loads through its own weight_loader.
        is_fp8 = getattr(self, "_is_fp8_storage", None)
        expected = (torch.float8_e4m3fn,) if is_fp8 else tuple(_TRITON_STORAGE_DTYPES)
        if is_fp8 is not None and loaded_weight.dtype not in expected:
            raise ValueError(
                f"{self.layer_name}: the checkpoint stores PLE rows as "
                f"{loaded_weight.dtype}, but its metadata selected a "
                f"{self._meta_weight_dtype} table. The quantization config has "
                "to leave an unquantized table out, and an E4M3 table has to be "
                "declared by it or by ple_embedding_dtype='float8_e4m3fn'."
            )
        self.materialize_tables()
        assert self.ple_device_table is not None
        assert self.ple_host_storage is not None
        # The disk tier's rows stay in the checkpoint; the PLE offload worker
        # reads them in place.
        copied = copy_ple_embedding_shard_tiers_(
            [
                (self._device_rows, self.ple_device_table),
                (self._host_rows, self.ple_host_storage),
                (self._disk_rows, None),
            ],
            loaded_weight,
            checkpoint_start=checkpoint_start,
            tp_start=tp_start,
            tp_end=tp_end,
        )
        self._checkpoint_shard_loaded = True
        return copied

    def get_accelerator_weight(self, device: torch.device) -> torch.Tensor:
        if device.type != "cuda":
            raise RuntimeError(
                f"Qwen4Exp pinned-host PLE requires a CUDA input, got {device}"
            )
        device_index = (
            torch.accelerator.current_device_index()
            if device.index is None
            else device.index
        )
        view = self._accelerator_weight_views.get(device_index)
        if view is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Qwen4Exp PLE UVA view must be prepared before CUDA graph capture"
                )
            self.materialize_tables()
            assert self.ple_host_storage is not None
            if self.ple_host_storage.numel():
                with torch.accelerator.device_index(device_index):
                    view = get_accelerator_view_from_cpu_tensor(self.ple_host_storage)
            else:
                view = self.ple_host_storage
            self._accelerator_weight_views[device_index] = view
            self._accelerator_weight_ptrs[device_index] = view.data_ptr()
        return view

    def prepare_accelerator_weight(self) -> None:
        self.materialize_tables()
        if not self._checkpoint_shard_loaded and not self._accelerator_weight_views:
            # Dummy loading initializes only the zero-row parameter, not these
            # private tables. Ensure finite profiling data before graph capture.
            # Real checkpoints load in-place before this post-load callback.
            assert self.ple_device_table is not None
            assert self.ple_host_storage is not None
            self.ple_device_table.view(torch.uint8).zero_()
            self.ple_host_storage.view(torch.uint8).zero_()
        self.get_accelerator_weight(
            torch.device("cuda", torch.accelerator.current_device_index())
        )

    def forward(
        self, input_: torch.Tensor, remote_rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Gather, merging the rows the PLE offload worker delivered.

        Same masking and reduction as ``VocabParallelEmbedding.forward``. The
        worker's rows are merged by rank-local id, so that has to happen
        before the tensor-parallel reduce.
        """
        if remote_rows is None:
            return super().forward(input_)
        input_mask = None
        masked_input = input_
        if self.tp_size > 1:
            masked_input, input_mask = get_masked_input_and_mask(
                input_,
                self.shard_indices.org_vocab_start_index,
                self.shard_indices.org_vocab_end_index,
                self.shard_indices.num_org_vocab_padding,
                self.shard_indices.added_vocab_start_index,
                self.shard_indices.added_vocab_end_index,
            )
        output_parallel = self.embedding_lookup(masked_input.long(), remote_rows)
        if input_mask is not None:
            output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)
        return tensor_model_parallel_all_reduce(output_parallel)

    def embedding_lookup(
        self, input_: torch.Tensor, remote_rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Gather rows from the device/host split (FP8 rows come out scaled).

        Both gathers always run: branching on whether any id falls into the
        host half would need a device-to-host sync on every decode step. The
        unused gather reads row 0 and coalesces.

        ``remote_rows`` are the raw FP8 bytes the PLE offload worker wrote for
        this batch, one row per id in ``input_`` order. Ids beyond the resident
        rows read row 0 locally and take the worker's row in the final merge,
        dequantized by the same kernel arithmetic as the resident gathers.
        """

        device_index = (
            torch.accelerator.current_device_index()
            if input_.device.index is None
            else input_.device.index
        )
        host_ptr = self._accelerator_weight_ptrs.get(device_index)
        if host_ptr is None:
            self.get_accelerator_weight(input_.device)
            host_ptr = self._accelerator_weight_ptrs[device_index]
        if remote_rows is None and self._disk_rows:
            # Ids on the disk tier would read past the resident tables.
            raise RuntimeError(
                "Qwen4Exp PLE rows live on the disk tier, but the lookup got "
                "no rows from the PLE offload worker"
            )
        if remote_rows is not None and self.weight_scale is None:
            raise RuntimeError(
                "Qwen4Exp PLE offload worker rows are raw FP8 bytes; unquantized "
                "PLE storage cannot merge them"
            )
        flat_ids = input_.reshape(-1)
        on_remote = None
        if remote_rows is not None:
            on_remote = flat_ids >= self._device_rows + self._host_rows
            flat_ids = torch.where(on_remote, flat_ids.new_zeros(()), flat_ids)
        output = torch.empty(
            (*input_.shape, self.embedding_dim),
            dtype=self._output_dtype,
            device=input_.device,
        )
        out_flat = output.reshape(-1, self.embedding_dim)
        if self._host_rows == 0 or self._device_rows == 0:
            self._gather_rows(flat_ids, out_flat, self._host_rows != 0)
        else:
            boundary = self._device_rows
            on_host = flat_ids >= boundary
            zero = flat_ids.new_zeros(())
            device_ids = torch.where(on_host, zero, flat_ids)
            host_ids = torch.where(on_host, flat_ids - boundary, zero)
            host_out = torch.empty_like(out_flat)
            self._gather_rows(device_ids, out_flat, False)
            self._gather_rows(host_ids, host_out, True)
            out_flat.copy_(torch.where(on_host.unsqueeze(-1), host_out, out_flat))
        if on_remote is not None:
            assert remote_rows is not None
            if (
                remote_rows.dtype != torch.uint8
                or not remote_rows.is_contiguous()
                or remote_rows.numel() != out_flat.numel()
            ):
                raise ValueError(
                    "remote PLE rows must be contiguous raw FP8 bytes, one row "
                    f"per id: got {remote_rows.dtype} with {remote_rows.numel()} "
                    f"bytes for {out_flat.numel()} values"
                )
            remote_out = torch.empty_like(out_flat)
            torch.ops.vllm.qwen4_exp_ple_fp8_bytes_dequant(
                remote_rows, self.weight_scale, remote_out
            )
            out_flat.copy_(torch.where(on_remote.unsqueeze(-1), remote_out, out_flat))
        return output

    def _gather_rows(
        self, ids: torch.Tensor, out: torch.Tensor, use_host_table: bool
    ) -> None:
        """Gather from one half of the table with the op for its storage."""
        if self.weight_scale is None:
            torch.ops.vllm.qwen4_exp_ple_pinned_gather_raw(
                ids,
                out,
                self.layer_name,
                use_host_table,
                self.embedding_dim,
            )
        else:
            torch.ops.vllm.qwen4_exp_ple_pinned_gather(
                ids,
                out,
                self.weight_scale,
                self.layer_name,
                use_host_table,
                self.embedding_dim,
            )


class Qwen4ExpNGramEmbedding(PleOffloadLayer):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_dense_layer_id: int,
        max_total_tokens: int,
        max_num_reqs: int,
        prefix: str,
        layer_name: str,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.layer_name = layer_name
        self.embedding_dim = embedding_dim
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if embedding_dim % self.ngram_heads:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{embedding_dim} % {self.ngram_heads} != 0"
            )
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.eos_token_id = int(
            getattr(config, "gguf_ple_eos_token_id", self.eos_token_id)
        )
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        if self.split_ngram_parts <= 0:
            raise ValueError("split_ngram_parts must be positive")

        max_multiplier = ((1 << 63) - 1) // self.unigram_vocab_size
        half_bound = max(1, max_multiplier // 2)
        seed = int(getattr(config, "seed", None) or 1234)
        base_seed = seed + _PLE_LAYER_PRIME * ple_dense_layer_id
        multipliers = []
        for index in range(self.ngram_size):
            value = base_seed + _SPLITMIX_GAMMA * (index + 1)
            multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.long),
            persistent=True,
        )

        ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        sizes: list[int] = []
        offsets: list[int] = []
        offset = 0
        for local_head in range(self.ngram_heads):
            global_head = ple_dense_layer_id * self.ngram_heads + local_head
            size = _nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        if (constants := getattr(config, "gguf_ple_constants", None)) is not None:
            # A GGUF converter preserves the checkpoint's exact integer
            # constants. Never regenerate them from an assumed random seed.
            multipliers = constants["layer_multipliers"]
            sizes = constants["ngram_heads_vocab_sizes"]
            offsets = constants["ngram_heads_offsets"]
            self.layer_multipliers.copy_(
                torch.tensor(
                    multipliers,
                    dtype=torch.int64,
                    device=self.layer_multipliers.device,
                )
            )
            offset = offsets[-1] + sizes[-1]
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )
        divisor = int(config.make_ngram_vocab_size_divisible_by)
        padded_vocab_size = ((offset + divisor - 1) // divisor) * divisor
        embedding_prefix = f"{prefix}.ngram_embedding"
        ple_storage_dtype = str(
            getattr(config, "ple_embedding_dtype", "") or ""
        ).removeprefix("torch.")
        quant_method = _get_ple_embedding_quant_method(
            quant_config,
            embedding_prefix,
            force_fp8_storage=ple_storage_dtype == "float8_e4m3fn",
        )
        self._cascade = ple_cascade_configured()
        from vllm.model_executor.kernels.ple.gguf_pinned import pinned_decode_active

        self._pinned_decode = pinned_decode_active()

        self._remote_placements: list[PLERemotePlacement] = []
        self._disk_segments: list[PLEDiskSegment] = []
        self._disk_offload = bool(ple_policy().disk and is_offload_process())
        # The cascade worker keeps the checkpoint shards file-backed like the
        # disk lane: it serves only the rows the ranks do not hold and copies
        # none of the table into anonymous host memory.
        self._file_backed_shards = self._disk_offload or (
            self._cascade and is_offload_process()
        )
        self._disk_shards: list[torch.Tensor | None] = []
        self._disk_shard_arrays: list[np.ndarray] = []
        self._disk_shard_pointers: list[int] = []
        self._disk_mapped_paths: set[str] = set()
        self._disk_row_kernel: MappedRowGatherKernel | None = None
        runtime = get_current_vllm_config_or_none()
        # Read the disk-tier policy now: load_weights may run outside the config
        # context (direct loads, tests), and the admission record goes to the
        # engine's kernel config when there is one.
        self._kernel_config = getattr(runtime, "kernel_config", None)
        self._release_disk_pages = bool(
            getattr(self._kernel_config, "ple_disk_release_pages", False)
        )
        self._disk_row_gather = bool(
            getattr(self._kernel_config, "ple_disk_row_gather", True)
        )
        self._disk_prefetch_window_bytes = (
            getattr(self._kernel_config, "ple_disk_prefetch_window_kib", 0) << 10
        )
        self._disk_executor: ThreadPoolExecutor | None = None
        from .gguf_embedding import (
            Qwen4ExpPackedGGUFEmbedding,
            Qwen4ExpPLEGGUFEmbeddingMethod,
        )

        self._packed_gguf = isinstance(quant_method, Qwen4ExpPLEGGUFEmbeddingMethod)
        if self._packed_gguf:
            self._file_backed_shards = False
            self.ngram_embedding = Qwen4ExpPackedGGUFEmbedding(
                padded_vocab_size,
                self.head_dim,
                params_dtype,
                divisor,
                embedding_prefix,
                quant_method,
            )
        elif self._file_backed_shards:
            if quant_method is None:
                raise NotImplementedError(
                    "Qwen4Exp PLE file-backed shards require FP8 checkpoint storage"
                )
            with torch.device("meta"):
                self.ngram_embedding = VocabParallelEmbedding(
                    padded_vocab_size,
                    self.head_dim,
                    params_dtype=params_dtype,
                    padding_size=divisor,
                    prefix=embedding_prefix,
                    quant_method=quant_method,
                )
            self._disk_shards = [None] * self.split_ngram_parts
            shard_size = (
                self.ngram_embedding.org_vocab_size + self.split_ngram_parts - 1
            ) // self.split_ngram_parts
            self._disk_shard_size = shard_size
            self._disk_shard_boundaries = (
                torch.arange(
                    1,
                    self.split_ngram_parts,
                    dtype=torch.int64,
                )
                * shard_size
            )
            # The mmap reader is shared, so its thread pool serves the disk
            # lane and the cascade's disk tier alike.
            num_threads = envs.VLLM_PLE_DISK_OFFLOAD_NUM_THREADS
            if num_threads < 0:
                raise ValueError(
                    "VLLM_PLE_DISK_OFFLOAD_NUM_THREADS must be non-negative"
                )
            if num_threads == 0:
                num_threads = min(32, os.cpu_count() or 1)
            self._disk_executor = ThreadPoolExecutor(
                max_workers=num_threads,
                thread_name_prefix="ple-mmap",
            )
            logger.info(
                "Qwen4Exp PLE disk mmap enabled "
                "(shards=%d, mmap workers=%d, access=random).",
                self.split_ngram_parts,
                num_threads,
            )
        elif _should_use_pinned_host_ple(config):
            if quant_method is None:
                if ple_storage_dtype not in _RAW_PLE_STORAGE_NAMES:
                    raise NotImplementedError(
                        "Qwen4Exp pinned-host PLE does not support "
                        f"ple_embedding_dtype={ple_storage_dtype!r}"
                    )
                # Checkpoint ships the table unquantized: keep it on the same
                # pinned-host UVA path at the model dtype (2 bytes/element).
                quant_method = Qwen4ExpPLERawEmbeddingMethod()
            self.ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                padded_vocab_size,
                self.head_dim,
                params_dtype=params_dtype,
                padding_size=divisor,
                prefix=embedding_prefix,
                quant_method=quant_method,
            )
        else:
            self.ngram_embedding = VocabParallelEmbedding(
                padded_vocab_size,
                self.head_dim,
                params_dtype=params_dtype,
                padding_size=divisor,
                prefix=embedding_prefix,
                quant_method=quant_method,
            )
        self.register_buffer(
            "positions_buffer",
            torch.arange(max_total_tokens, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "padded_buffer",
            torch.full(
                (max_num_reqs, max_total_tokens),
                self.eos_token_id,
                dtype=torch.int64,
            ),
            persistent=False,
        )

    @classmethod
    def offload_keeps_local_tables(cls) -> bool:
        from vllm.model_executor.kernels.ple.gguf_pinned import pinned_decode_active

        return ple_cascade_configured() or pinned_decode_active()

    def remote_placement(self) -> PLERemotePlacement | None:
        """The rows of this rank the cascade worker has to serve."""
        # Whole-table offload skips the GPU placeholder's constructor.
        if not getattr(self, "_cascade", False):
            return None
        embedding = self.ngram_embedding
        if not isinstance(embedding, Qwen4ExpPinnedHostEmbedding):
            raise RuntimeError(
                "Qwen4Exp PLE cascade requires the split device/host table on "
                "the compute ranks"
            )
        return PLERemotePlacement(
            tp_start=embedding.shard_indices.org_vocab_start_index,
            tp_end=embedding.shard_indices.org_vocab_end_index,
            local_rows=embedding.local_rows,
        )

    def bind_remote_placements(self, placements: list[object]) -> None:
        """Take the ranks' row geometry inside the cascade worker."""
        if not self._cascade or not is_offload_process():
            raise RuntimeError(
                "remote PLE placements belong to the cascade offload worker"
            )
        bound: list[PLERemotePlacement] = []
        for tp_rank, placement in enumerate(placements):
            if not isinstance(placement, PLERemotePlacement):
                raise TypeError(
                    f"tensor-parallel rank {tp_rank} sent "
                    f"{type(placement).__name__} instead of PLERemotePlacement"
                )
            bound.append(placement)
        disk_segments = plan_ple_disk_segments(bound)
        disk_rows = sum(placement.remote_rows for placement in bound)
        logger.info(
            "Qwen4Exp PLE cascade worker: the ranks leave %d rows (%s) to the "
            "disk tier %s.",
            disk_rows,
            format_gib(disk_rows * self.head_dim),
            disk_segments,
        )
        self._disk_segments = disk_segments
        self._remote_placements = bound

    def needs_weight_prefault(self) -> bool:
        # Until placements arrive, retain the full CPU-table contract. A bound
        # empty disk tier only publishes zero rows; resident pinned/device rows
        # are already owned by the GPU workers and need no second RAM copy.
        return not self._remote_placements or bool(self._disk_segments)

    def _remote_lookup(self, ngram_ids: torch.Tensor, output: torch.Tensor) -> None:
        """Fill the worker's output with the rows the ranks left to it.

        One buffer serves every tensor-parallel rank: all segments are
        disjoint, and each rank merges only the slots of ids in its own
        segments. The other slots carry whatever the buffer held.
        """
        if not self._remote_placements:
            raise RuntimeError(
                "PLE cascade worker received a request before the ranks "
                "registered their placements"
            )
        output_rows = output.view(torch.uint8).reshape(-1, self.head_dim)
        flat_ids = ngram_ids.reshape(-1)
        if not self._disk_segments:
            # Every rank holds all of its rows, so the buffer carries none; the
            # copy and the signal still run so the ranks' waits are exercised.
            output_rows.zero_()
            return
        on_disk = ple_disk_mask(flat_ids, self._disk_segments).numpy()
        disk_ids = flat_ids.numpy()[on_disk]
        if disk_ids.size == 0:
            return
        # Read from the mapped checkpoint; only the ids that belong to the
        # disk tier are touched.
        output_rows.numpy()[on_disk] = self._gather_mapped_rows(disk_ids)

    @staticmethod
    def _shift_precompute(
        tokens: torch.Tensor, eos_token_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.dim() != 2:
            raise ValueError("tokens must be a 2D tensor")
        batch_size, seq_len = tokens.shape
        positions = torch.arange(seq_len, device=tokens.device, dtype=torch.int64)
        eos_positions = torch.where(tokens == eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [
                eos_positions.new_full((batch_size, 1), -1),
                previous_eos_inclusive[:, :-1],
            ],
            dim=1,
        )
        return positions, positions.unsqueeze(0) - previous_eos - 1

    @staticmethod
    def _shift_apply(
        tokens: torch.Tensor,
        positions: torch.Tensor,
        position_in_segment: torch.Tensor,
        shift: int,
        eos_token_id: int,
    ) -> torch.Tensor:
        if shift == 0:
            return tokens
        source = positions - shift
        gather_indices = source.clamp_min(0).unsqueeze(0).expand(tokens.shape[0], -1)
        shifted = tokens.gather(1, gather_indices)
        valid = (source.unsqueeze(0) >= 0) & (position_in_segment >= shift)
        return torch.where(valid, shifted, tokens.new_full((), eos_token_id))

    def _compute_ngram_ids_cpu_small(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Avoid many tiny Torch ops for CPU-offloaded speculative steps."""
        tokens = input_ids.tolist()
        starts = query_start_loc.tolist()
        context = ngram_context.tolist()
        num_tokens = len(tokens)
        num_reqs = len(starts) - 1
        max_seq_len = max(1, max(b - a for a, b in zip(starts, starts[1:])))
        num_valid_tokens = min(starts[-1], num_tokens)
        eos = self.eos_token_id
        packed = [[eos] * (max_seq_len + 2) for _ in range(num_reqs)]
        for req in range(num_reqs):
            packed[req][:2] = context[req]
            begin = min(starts[req], num_valid_tokens)
            end = min(starts[req + 1], num_valid_tokens)
            packed[req][2 : 2 + end - begin] = tokens[begin:end]

        multipliers = self.layer_multipliers.tolist()
        sizes = self.ngram_heads_vocab_sizes.tolist()
        offsets = self.ngram_heads_offsets.tolist()
        mask = (1 << 64) - 1
        sign = 1 << 63
        full = 1 << 64
        output: list[int] = []
        req = 0
        for pos in range(num_tokens):
            while req + 1 < num_reqs and pos >= starts[req + 1]:
                req += 1
            col = min(max(pos - starts[req], 0), max_seq_len - 1)
            seq = packed[req]
            current, previous = seq[col + 2], seq[col + 1]
            # A preceding EOS resets the history used by the trigram head.
            previous2 = eos if previous == eos else seq[col]
            mixed2 = ((current * multipliers[0]) & mask) ^ (
                (previous * multipliers[1]) & mask
            )
            mixed3 = mixed2 ^ ((previous2 * multipliers[2]) & mask)
            if mixed2 >= sign:
                mixed2 -= full
            if mixed3 >= sign:
                mixed3 -= full
            output.extend(mixed2 % sizes[h] + offsets[h] for h in range(8))
            output.extend(mixed3 % sizes[h] + offsets[h] for h in range(8, 16))
        return torch.tensor(output, dtype=torch.long).reshape(num_tokens, 16)

    def draft_prefetch_row_ids(
        self, tokens: list[int], context: list[int]
    ) -> np.ndarray:
        """Table rows of consecutive tokens following two context tokens.

        Used only to warm storage for drafted tokens; it shares the verify
        path's hashing, so prefetched rows are exactly the rows it will read.
        """
        if (
            not tokens
            or self.ngram_size != 3
            or self.heads_per_ngram != 8
            or self.ngram_heads != 16
        ):
            return np.empty(0, dtype=np.int64)
        rows = self._compute_ngram_ids_cpu_small(
            torch.tensor(tokens, dtype=torch.int64),
            torch.tensor([0, len(tokens)], dtype=torch.int64),
            torch.tensor([context], dtype=torch.int64),
        )
        return rows.numpy().reshape(-1)

    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Compute PLE indices for the current, unpadded request layout."""
        input_ids = input_ids.reshape(-1)
        num_reqs = query_start_loc.numel() - 1
        num_tokens = input_ids.shape[0]

        if num_tokens > self.positions_buffer.numel():
            raise ValueError(
                f"PLE received {num_tokens} tokens, but its workspace supports "
                f"at most {self.positions_buffer.numel()}"
            )
        if num_reqs > self.padded_buffer.shape[0]:
            raise ValueError(
                f"PLE received {num_reqs} requests, but its workspace supports "
                f"at most {self.padded_buffer.shape[0]}"
            )
        if num_reqs <= 0:
            raise ValueError("PLE requires at least one request")

        if (
            not is_offload_process()
            and input_ids.is_cuda
            and current_platform.is_device_capability((7, 0))
            and num_tokens == 1
            and num_reqs == 1
            and input_ids.dtype in (torch.int32, torch.int64)
            and self.ngram_size == 3
            and self.heads_per_ngram == 8
            and self.ngram_heads == 16
            and ngram_context.ndim == 2
            and ngram_context.shape[0] >= 1
            and ngram_context.shape[1] == 2
            and ngram_context.is_cuda
            and ngram_context.is_contiguous()
            and self.layer_multipliers.is_cuda
            and self.ngram_heads_vocab_sizes.is_cuda
            and self.ngram_heads_offsets.is_cuda
            and input_ids.device
            == ngram_context.device
            == self.layer_multipliers.device
            == self.ngram_heads_vocab_sizes.device
            == self.ngram_heads_offsets.device
        ):
            output = torch.empty((1, 16), dtype=torch.long, device=input_ids.device)
            _qwen38_ple_m1_ngram_ids_kernel[(1,)](
                input_ids,
                ngram_context,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
                output,
                EOS_TOKEN_ID=self.eos_token_id,
                num_warps=1,
            )
            logger.info_once("SM70 Qwen3.8 fused M=1 PLE ngram-ID path enabled.")
            return output

        if (
            not is_offload_process()
            and self.ngram_size == 3
            and self.heads_per_ngram == 8
        ):
            reason = SM70_PLE_NGRAM.reason(
                input_ids,
                query_start_loc,
                ngram_context,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            )
            if reason is None:
                logger.info_once("SM70 fused small-batch PLE ngram-ID path enabled.")
                return sm70_ple_ngram_ids(
                    input_ids,
                    query_start_loc,
                    ngram_context,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )
            logger.debug_once("SM70 small-batch PLE ngram-ID fallback: %s", reason)

        if (
            is_offload_process()
            and num_tokens <= _CPU_SMALL_NGRAM_TOKENS
            and self.ngram_size == 3
            and self.heads_per_ngram == 8
            and self.ngram_heads == 16
            and self.layer_multipliers.numel() == 3
            and self.ngram_heads_vocab_sizes.numel() == 16
            and self.ngram_heads_offsets.numel() == 16
            and input_ids.device.type == "cpu"
            and query_start_loc.device.type == "cpu"
            and ngram_context.device.type == "cpu"
            and input_ids.dtype in (torch.int32, torch.int64)
            and query_start_loc.dtype in (torch.int32, torch.int64)
            and ngram_context.dtype in (torch.int32, torch.int64)
            and ngram_context.ndim == 2
            and ngram_context.shape[0] >= num_reqs
            and ngram_context.shape[1] == 2
            and self.layer_multipliers.device.type == "cpu"
            and self.ngram_heads_vocab_sizes.device.type == "cpu"
            and self.ngram_heads_offsets.device.type == "cpu"
        ):
            return self._compute_ngram_ids_cpu_small(
                input_ids, query_start_loc, ngram_context
            )

        input_ids = input_ids.long()
        query_start_loc = query_start_loc.long()

        if is_offload_process():
            max_seq_len = max(
                1,
                int((query_start_loc[1:] - query_start_loc[:-1]).max().item()),
            )
            # CUDA-graph batches can include padded token IDs while
            # query_start_loc describes only real tokens. Do not let those
            # padded IDs overwrite the final real token after index clamping.
            num_valid_tokens = min(int(query_start_loc[-1].item()), num_tokens)
        else:
            # This method runs behind a splitting custom op on GPU, so request
            # dimensions are evaluated for every replay instead of being
            # specialized into a PIECEWISE graph keyed only by token count.
            max_seq_len = num_tokens
            num_valid_tokens = num_tokens

        positions = self.positions_buffer[:num_tokens]
        packed = self.padded_buffer[:num_reqs, :max_seq_len]
        packed.fill_(self.eos_token_id)
        request_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        request_indices.clamp_(max=num_reqs - 1)
        columns = (positions - query_start_loc[request_indices]).clamp(
            0, packed.shape[1] - 1
        )
        if is_offload_process():
            packed[request_indices[:num_valid_tokens], columns[:num_valid_tokens]] = (
                input_ids[:num_valid_tokens]
            )
        else:
            packed[request_indices, columns] = input_ids
        ngram_context = ngram_context[:num_reqs].to(
            device=input_ids.device, dtype=torch.long
        )

        context = torch.cat([ngram_context, packed], dim=-1)
        positions_2d, position_in_segment = self._shift_precompute(
            context, self.eos_token_id
        )
        shifted = [context]
        for shift in range(1, self.ngram_size):
            shifted.append(
                self._shift_apply(
                    context,
                    positions_2d,
                    position_in_segment,
                    shift,
                    self.eos_token_id,
                )
            )
        adjusted_columns = columns + self.ngram_size - 1
        id_blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for index in range(1, ngram):
                mixed = torch.bitwise_xor(
                    mixed, shifted[index] * self.layer_multipliers[index]
                )
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets
            id_blocks.append(ids[request_indices, adjusted_columns])
        return torch.cat(id_blocks, dim=-1)

    def _release_mapped_pages(self, shard: torch.Tensor) -> None:
        """Unmap the pages of a file-backed shard this process has read.

        Only with kernel_config.ple_disk_release_pages. The pages stay in the page
        cache, so reading them again is a cheap minor fault, but a mapped page
        is one the kernel keeps: with them mapped the offload worker held
        1.9 GiB of the checkpoint after twelve disk-tier requests while the
        kernel swapped other processes out (2026-09-23). The shards are
        private file mappings nobody writes, so the file still holds every
        byte.

        Only file-backed shards may be released: on anonymous memory
        MADV_DONTNEED discards the contents. Loading records the mapped file
        of every shard it accepts (_advise_random_file_access refuses others).
        """
        if self._release_disk_pages and self._disk_mapped_paths:
            _madvise_mapped_tensor(shard, _MADV_DONTNEED)

    def _gather_mapped_rows(self, flat_ids: np.ndarray) -> np.ndarray:
        """Read the given PLE rows from the mapped checkpoint shards.

        The native row gather copies the rows in address order and requests
        missing pages a bounded window ahead of the copy. Without it, short
        requests copy their rows straight from the retained mappings; longer
        ones read sorted unique ids per shard, which keeps the mmap reads
        local, and read the shards in parallel where a thread pool is
        configured. Shared by the whole-table disk lane and by the cascade's
        disk tier.
        """
        if any(shard is None for shard in self._disk_shards):
            raise RuntimeError("PLE disk lookup started before every shard was loaded")
        if self._disk_row_kernel is not None:
            rows = torch.empty(
                (flat_ids.size, self.head_dim), dtype=torch.uint8, device="cpu"
            )
            self._disk_row_kernel.apply(torch.from_numpy(flat_ids), rows)
            if self._release_disk_pages:
                for index in np.unique(flat_ids // self._disk_shard_size):
                    shard = self._disk_shards[int(index)]
                    assert shard is not None
                    self._release_mapped_pages(shard)
            return rows.numpy()
        shard_size = self._disk_shard_size

        # Decode moves only a few dozen rows. Per-shard NumPy dispatch and the
        # thread pool cost more than copying these FP8 rows from their retained
        # file mappings. Keep the deduplicated, parallel route for prefill.
        if flat_ids.size <= 128:
            min_id = int(flat_ids.min())
            max_id = int(flat_ids.max())
            if min_id < 0 or max_id >= self.ngram_embedding.org_vocab_size:
                raise IndexError(
                    "PLE disk row id out of range: "
                    f"[{min_id}, {max_id}] for "
                    f"{self.ngram_embedding.org_vocab_size} rows"
                )
            rows = np.empty((flat_ids.size, self.head_dim), dtype=np.uint8)
            row_bytes = self.head_dim
            rows_ptr = rows.ctypes.data
            touched_shards: set[int] = set()
            for output_row, row_id in enumerate(flat_ids.tolist()):
                shard_index, local_row = divmod(row_id, shard_size)
                ctypes.memmove(
                    rows_ptr + output_row * row_bytes,
                    self._disk_shard_pointers[shard_index] + local_row * row_bytes,
                    row_bytes,
                )
                touched_shards.add(shard_index)
            for shard_index in touched_shards:
                shard = self._disk_shards[shard_index]
                assert shard is not None
                self._release_mapped_pages(shard)
            return rows

        sorted_ids, inverse = np.unique(flat_ids, return_inverse=True)
        if sorted_ids[0] < 0 or sorted_ids[-1] >= self.ngram_embedding.org_vocab_size:
            raise IndexError(
                "PLE disk row id out of range: "
                f"[{sorted_ids[0]}, {sorted_ids[-1]}] for "
                f"{self.ngram_embedding.org_vocab_size} rows"
            )
        boundaries = self._disk_shard_boundaries.numpy()
        split_positions = np.searchsorted(sorted_ids, boundaries).tolist()
        starts = [0, *split_positions]
        ends = [*split_positions, sorted_ids.size]
        sorted_output = np.empty((sorted_ids.size, self.head_dim), dtype=np.uint8)

        tasks = [
            (shard_index, start, end)
            for shard_index, (start, end) in enumerate(zip(starts, ends, strict=True))
            if start != end
        ]

        def gather_shard(task: tuple[int, int, int]) -> None:
            shard_index, start, end = task
            shard = self._disk_shards[shard_index]
            assert shard is not None
            local_ids = sorted_ids[start:end] - shard_index * shard_size
            sorted_output[start:end] = self._disk_shard_arrays[shard_index][local_ids]
            self._release_mapped_pages(shard)

        executor = getattr(self, "_disk_executor", None)
        if executor is None or len(tasks) == 1:
            for task in tasks:
                gather_shard(task)
        else:
            for _ in executor.map(gather_shard, tasks):
                pass
        return np.take(sorted_output, inverse, axis=0)

    def _disk_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Gather mapped FP8 shard rows in logical-ID order (whole table)."""
        if output.dtype not in (torch.uint8, torch.float8_e4m3fn):
            raise RuntimeError("PLE disk lookup currently requires FP8 output")
        profile = envs.VLLM_PLE_DISK_OFFLOAD_PROFILE
        if profile:
            faults_before = resource.getrusage(resource.RUSAGE_SELF)
            started = time.perf_counter()
        flat_ids = ngram_ids.reshape(-1).numpy()
        if flat_ids.size == 0:
            return
        if self._disk_row_kernel is not None:
            self._disk_row_kernel.apply(ngram_ids, output.view(torch.uint8))
            if self._release_disk_pages:
                for index in np.unique(flat_ids // self._disk_shard_size):
                    shard = self._disk_shards[int(index)]
                    assert shard is not None
                    self._release_mapped_pages(shard)
        else:
            rows = self._gather_mapped_rows(flat_ids)
            output.view(torch.uint8).reshape(-1, self.head_dim).numpy()[:] = rows
        if profile:
            faults_after = resource.getrusage(resource.RUSAGE_SELF)
            logger.info(
                "PLE disk mmap gather: tokens=%d rows=%d wall=%.3f ms "
                "major_faults=%d minor_faults=%d",
                ngram_ids.shape[0],
                flat_ids.size,
                (time.perf_counter() - started) * 1000.0,
                faults_after.ru_majflt - faults_before.ru_majflt,
                faults_after.ru_minflt - faults_before.ru_minflt,
            )

    def forward_impl(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        output_buffer: torch.Tensor | None = None,
        *,
        ngram_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_ids = input_ids.reshape(-1)
        num_tokens = input_ids.shape[0]
        if ngram_ids is not None:
            # The caller ran qwen4_exp_compute_ple_ngram_ids for this request
            # layout already (qwen4_exp_ple_prefetch_finish).
            pass
        elif is_offload_process():
            ngram_ids = self.compute_ngram_ids(
                input_ids,
                query_start_loc,
                ngram_context,
            )
        else:
            ngram_ids = input_ids.new_empty(
                (num_tokens, self.ngram_heads),
                dtype=torch.long,
            )
            torch.ops.vllm.qwen4_exp_compute_ple_ngram_ids(
                input_ids,
                query_start_loc,
                ngram_context,
                ngram_ids,
                self.layer_name,
            )
        ngram_ids = snapshot_ple_diagnostic(
            ngram_ids,
            self.layer_name + ":02_ngram_ids",
            getattr(self, "_sm70_hcx_diagnostics", False),
        )
        if output_buffer is not None:
            if getattr(self, "_packed_result_layout", None) is not None:
                reader = self.ngram_embedding._cpu_reader
                if reader is None or not is_offload_process():
                    raise RuntimeError("Packed PLE result requires the CPU row owner")
                packed = reader.lookup_packed_iq4nl(ngram_ids.numpy())
                output = output_buffer[:num_tokens]
                output.copy_(torch.from_numpy(packed.reshape(num_tokens, -1)))
                return output
            output = output_buffer[:num_tokens, : self.embedding_dim]
            # Cross-process FP8 results travel as raw bytes. Keeping the IPC
            # buffers uint8 prevents TorchInductor from treating their graph
            # inputs as native FP8, which SM70 Triton does not support.
            embedding_output = (
                output.view(torch.float8_e4m3fn)
                if output.dtype == torch.uint8
                else output
            )
            if self._packed_gguf:
                ids = ngram_ids.reshape(-1)
                target = embedding_output.reshape(-1, self.head_dim)
                if self._cascade:
                    mask = ple_disk_mask(ids, self._disk_segments)
                    target[mask] = self.ngram_embedding.embedding_lookup(ids[mask])
                else:
                    target.copy_(self.ngram_embedding.embedding_lookup(ids))
            elif getattr(self, "_cascade", False):
                self._remote_lookup(ngram_ids, embedding_output)
            elif getattr(self, "_disk_offload", False):
                self._disk_embedding_lookup(ngram_ids, embedding_output)
            else:
                torch.index_select(
                    self.ngram_embedding.weight,
                    0,
                    ngram_ids.reshape(-1),
                    out=embedding_output.reshape(-1, self.head_dim),
                )
            return output
        if self._is_cpu_offloaded and getattr(self, "_cascade", False):
            # Cascade: the resident tiers are gathered here, the rows beyond
            # them arrive from the worker in the shared output buffer.
            remote_rows = self.wait_offloaded_output(hidden_states, num_tokens)
            return self.ngram_embedding(ngram_ids, remote_rows=remote_rows).flatten(-2)
        # Hybrid decode reads the complete device/pinned-host table locally.
        # Graph replay submits no remote request, so it must not wait for IPC.
        return self.ngram_embedding(ngram_ids).flatten(-2)

    def get_offload_output_dtype(self, default_dtype: torch.dtype) -> torch.dtype:
        """Transport quantized lookup results as opaque E4M3FN bytes."""
        if getattr(self, "_packed_result_layout", None) is not None:
            return torch.uint8
        embedding = getattr(self, "ngram_embedding", None)
        if getattr(self, "_packed_gguf", False):
            assert embedding is not None
            return embedding._output_dtype
        weight = getattr(embedding, "weight", None)
        if weight is not None and weight.dtype == torch.float8_e4m3fn:
            return torch.uint8
        if hasattr(self, "_offload_weight_scale"):
            return torch.uint8
        if weight is not None:
            return weight.dtype
        return default_dtype

    def get_offload_output_dim(self, default_dim: int) -> int:
        layout = getattr(self, "_packed_result_layout", None)
        return layout["packed_width"] if layout is not None else default_dim

    def offload_result_layout(self):
        return getattr(self, "_packed_result_layout", None)

    def bind_offload_result_layout(self, layout):
        if layout is None:
            self._packed_result_layout = None
            return
        reader = getattr(getattr(self, "ngram_embedding", None), "_cpu_reader", None)
        if (
            reader is None
            or not layout.get("enabled")
            or layout.get("operator") != "ple_decode_iq4nl_result_out"
            or layout.get("source_type") != 20
            or reader.source_type != 20
            or reader.hidden_size != layout.get("row_width")
            or self.head_dim != layout.get("row_width")
            or self.ngram_heads != layout.get("heads")
            or layout.get("packed_width") != self.ngram_heads * reader.data.shape[1]
            or layout.get("output_dtype") != "float16"
            or self.ngram_embedding._output_dtype != torch.float16
        ):
            raise ValueError("CPU PLE row storage disagrees with result decoder")
        self._packed_result_layout = dict(layout)

    def wait_offloaded_output(
        self, hidden_states: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        layout = getattr(self, "_packed_result_layout", None)
        if layout is None:
            return super().wait_offloaded_output(hidden_states, num_tokens)
        import vllm.model_executor.kernels.ple.gguf_packed_result  # noqa: F401

        workspace = self._packed_result_output
        cpu_output = getattr(self, "_cpu_output_buffer", None)
        if cpu_output is None:
            torch.ops.vllm.ple_offload_wait_decode_iq4nl(
                self._sem.flag_tensor,
                self._gpu_output_buffer,
                workspace,
                hidden_states,
                self._packed_result_codebook,
                layout["row_width"],
                None,
                num_tokens,
            )
        else:
            torch.ops.vllm.ple_offload_wait_decode_iq4nl(
                self._sem.flag_tensor,
                self._gpu_output_buffer,
                workspace,
                hidden_states,
                self._packed_result_codebook,
                layout["row_width"],
                cpu_output,
                num_tokens,
            )
        return workspace[:num_tokens]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load hash buffers and checkpoint-split embedding rows."""

        file_backed = getattr(self, "_file_backed_shards", False)

        # GPU workers keep only the scale required to dequantize the FP8 rows
        # returned by the CPU process. The embedding weights live exclusively
        # in that process.
        if (
            ple_offload_enabled()
            and not ple_policy().hybrid
            and not self.offload_keeps_local_tables()
            and not is_offload_process()
        ):
            retained: set[str] = set()
            for name, loaded_weight in weights:
                if name != "ngram_embedding.weight_scale":
                    continue
                # Match the resident FP8 embedding contract: its global scale
                # is a graph input in the model dtype. Retaining a checkpoint
                # BF16 scale in an otherwise-FP16 graph makes Inductor reject
                # SM70 before the explicit dequantization cast is lowered.
                scale_dtype = getattr(self, "_offload_model_dtype", loaded_weight.dtype)
                self.register_buffer(
                    "_offload_weight_scale",
                    loaded_weight.to(
                        device=torch.accelerator.current_accelerator(),
                        dtype=scale_dtype,
                    ),
                    persistent=False,
                )
                retained.add(name)
            return retained

        persistent_buffers = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        loaded: set[str] = set()
        regular_weights: list[tuple[str, torch.Tensor]] = []
        shard_prefix = PLE_SHARD_PREFIX

        for name, loaded_weight in weights:
            leaf_name = name.rsplit(".", 1)[-1]
            if leaf_name.startswith("hashstats_") or leaf_name == "token_lookup":
                continue
            if name in persistent_buffers:
                buffer = persistent_buffers[name]
                if buffer.shape != loaded_weight.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: expected "
                        f"{tuple(buffer.shape)}, got {tuple(loaded_weight.shape)}"
                    )
                buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
                loaded.add(name)
                continue
            if name.startswith(shard_prefix) and name.endswith(".weight"):
                shard_text = name[len(shard_prefix) : -len(".weight")]
                if not shard_text.isdigit():
                    regular_weights.append((name, loaded_weight))
                    continue
                shard_index = int(shard_text)
                if shard_index >= self.split_ngram_parts:
                    raise ValueError(
                        f"PLE embedding shard index {shard_index} exceeds "
                        f"split_ngram_parts={self.split_ngram_parts}"
                    )
                embedding = self.ngram_embedding
                shard_size = (
                    embedding.org_vocab_size + self.split_ngram_parts - 1
                ) // self.split_ngram_parts
                checkpoint_start = shard_index * shard_size
                expected_rows = max(
                    0,
                    min(shard_size, embedding.org_vocab_size - checkpoint_start),
                )
                expected_shape = (expected_rows, embedding.embedding_dim)
                if tuple(loaded_weight.shape) != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for PLE embedding shard {shard_index}: "
                        f"expected {expected_shape}, got "
                        f"{tuple(loaded_weight.shape)}"
                    )
                if file_backed:
                    if loaded_weight.dtype != embedding.weight.dtype:
                        raise ValueError(
                            "PLE disk shard dtype mismatch: expected "
                            f"{embedding.weight.dtype}, got {loaded_weight.dtype}"
                        )
                    mapped_path = _advise_random_file_access(loaded_weight)
                    self._disk_shards[shard_index] = loaded_weight
                    self._disk_mapped_paths.add(mapped_path)
                    loaded.add("ngram_embedding.weight")
                    continue
                if isinstance(embedding, Qwen4ExpPinnedHostEmbedding):
                    # Split placement: the embedding routes each shard into
                    # its device or host part (tables built on first shard).
                    embedding.load_shard(
                        loaded_weight,
                        checkpoint_start=checkpoint_start,
                        tp_start=embedding.shard_indices.org_vocab_start_index,
                        tp_end=embedding.shard_indices.org_vocab_end_index,
                    )
                else:
                    copy_ple_embedding_shard_(
                        embedding.weight.data,
                        loaded_weight,
                        checkpoint_start=checkpoint_start,
                        tp_start=embedding.shard_indices.org_vocab_start_index,
                        tp_end=embedding.shard_indices.org_vocab_end_index,
                    )
                loaded.add("ngram_embedding.weight")
                continue
            if file_backed and name == "ngram_embedding.weight_scale":
                self._disk_weight_scale = loaded_weight.clone()
                loaded.add(name)
                continue
            regular_weights.append((name, loaded_weight))

        if file_backed:
            missing_shards = [
                index for index, shard in enumerate(self._disk_shards) if shard is None
            ]
            if missing_shards:
                raise RuntimeError(
                    f"PLE disk offload did not load shards: {missing_shards}"
                )
            self._disk_shard_arrays = [
                shard.view(torch.uint8).numpy()
                for shard in self._disk_shards
                if shard is not None
            ]
            self._disk_shard_pointers = [
                array.ctypes.data for array in self._disk_shard_arrays
            ]
            self._disk_row_kernel, row_admission = prepare_mapped_row_gather(
                pointers=self._disk_shard_pointers,
                shard_size=self._disk_shard_size,
                num_rows=self.ngram_embedding.org_vocab_size,
                row_bytes=self.head_dim,
                file_backed=bool(self._disk_mapped_paths),
                enabled=self._disk_row_gather,
                cache_bytes=getattr(self._kernel_config, "ple_row_cache_mib", 0) << 20,
                prefetch_window_bytes=self._disk_prefetch_window_bytes,
            )
            if self._kernel_config is not None:
                self._kernel_config.ple_disk_row_readers[self.layer_name] = (
                    row_admission
                )
            logger.info("PLE mapped row-reader admission: %s", row_admission)
            mapped_gib = (
                sum(
                    shard.numel() * shard.element_size()
                    for shard in self._disk_shards
                    if shard is not None
                )
                / 2**30
            )
            logger.info(
                "Qwen4Exp PLE retained %.3f GiB across %d file-backed "
                "safetensor mappings without an anonymous table copy.",
                mapped_gib,
                len(self._disk_mapped_paths),
            )
        if regular_weights:
            loaded.update(AutoWeightsLoader(self).load_weights(regular_weights))
        return loaded


class Qwen4ExpPLELayer(nn.Module, MambaBase):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        vllm_config: VllmConfig,
        layer_idx: int = 0,
        ple_dense_layer_id: int | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.model_config: ModelConfig = model_config
        self.cache_config: CacheConfig = cache_config
        self.layer_idx = layer_idx
        self.ple_dense_layer_id = (
            int(ple_dense_layer_id)
            if ple_dense_layer_id is not None
            else int(layer_idx)
        )
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        self._prefill_short_conv = (
            vllm_config.kernel_config.layer_execution.ple_prefill_conv
        )
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self.activation = "silu"
        # The offload subprocess constructs the surrounding model on meta, but
        # its N-gram table must own real CPU storage. With offload disabled,
        # preserve the caller's existing device context (including SM70 UVA).
        ple_device = (
            torch.device(Qwen4ExpNGramEmbedding.get_target_device())
            if ple_offload_enabled()
            else nullcontext()
        )
        with ple_device:
            self.ple_embedding: nn.Module = Qwen4ExpNGramEmbedding(
                config,
                int(config.ple_embed_dim),
                self.ple_dense_layer_id,
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.scheduler_config.max_num_seqs,
                prefix=f"{prefix}.ple_embedding",
                layer_name=prefix,
                quant_config=quant_config,
                params_dtype=model_config.dtype,
            )
        # PleOffloadLayer skips the embedding subclass constructor in GPU
        # workers, so preserve the model-dtype scale contract explicitly for
        # its checkpoint-only load path.
        self.ple_embedding._offload_model_dtype = model_config.dtype
        from vllm.model_executor.kernels.ple.gguf_packed_result import (
            packed_result_layout,
        )

        self.ple_embedding._packed_result_layout = packed_result_layout(
            f"{prefix}.ple_embedding"
        )
        if (
            self.ple_embedding._packed_result_layout is not None
            and not is_offload_process()
        ):
            import gguf

            self.ple_embedding.register_buffer(
                "_packed_result_codebook",
                torch.tensor(gguf.quants.IQ4_NL.kvalues, dtype=torch.float32),
                persistent=False,
            )
            self.ple_embedding.register_buffer(
                "_packed_result_output",
                torch.empty(
                    (
                        vllm_config.scheduler_config.max_num_batched_tokens,
                        int(config.ple_embed_dim),
                    ),
                    dtype=torch.float16,
                ),
                persistent=False,
            )
        self._sm70_hcx_diagnostics = vllm_config.kernel_config.sm70_hcx_diagnostics
        self.ple_embedding._sm70_hcx_diagnostics = self._sm70_hcx_diagnostics
        self.key_proj = ReplicatedLinear(
            int(config.ple_embed_dim),
            self.hc_hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            int(config.ple_embed_dim),
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_args = (
            self.hc_hidden_size,
            config.rms_norm_eps,
            self.hidden_size,
            model_config.dtype,
        )
        self.norm_key = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_query = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_conv = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=self.conv_state_len,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=model_config.dtype,
        )
        nn.init.zeros_(self.conv1d.weight)
        self.conv1d.weight._no_reinit = True
        self.kv_cache = (torch.tensor([]),)
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def _get_embedding_weight_scale(self) -> torch.Tensor | None:
        embedding = getattr(self.ple_embedding, "ngram_embedding", None)
        weight_scale = getattr(embedding, "weight_scale", None)
        if weight_scale is not None:
            return weight_scale
        return getattr(self.ple_embedding, "_offload_weight_scale", None)

    def _dequantize_embeddings(
        self,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize PLE lookup output."""

        if embeddings.dtype == torch.uint8:
            weight_scale = self._get_embedding_weight_scale()
            if weight_scale is None:
                raise RuntimeError("FP8 PLE embedding is missing its global scale")
            if weight_scale.device != embeddings.device:
                raise RuntimeError(
                    "FP8 PLE embedding scale must be on the output device"
                )
            output = torch.empty_like(embeddings, dtype=output_dtype)
            torch.ops.vllm.qwen4_exp_ple_fp8_bytes_dequant(
                embeddings,
                weight_scale,
                output,
            )
            return output
        if not is_fp8(embeddings):
            return embeddings
        weight_scale = self._get_embedding_weight_scale()
        if weight_scale is None:
            raise RuntimeError("FP8 PLE embedding is missing its global scale")
        if weight_scale.device != embeddings.device:
            raise RuntimeError("FP8 PLE embedding scale must be on the output device")
        return embeddings.to(output_dtype) * weight_scale.to(output_dtype)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:
        return PleShortConvAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(self) -> Sequence[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.hc_hidden_size,
            conv_kernel=self.conv_state_len + 1,
            num_spec=self.num_spec_tokens,
        )

    def _apply_norm(
        self, norm: Qwen4ExpPLEGroupedNorm, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        shape = hidden_states.shape
        return norm(hidden_states.flatten(-2)).reshape(shape)

    def _short_conv_fallback(self, inputs: torch.Tensor) -> torch.Tensor:
        # Profiling / CUDA graph capture only; conv state is not updated.
        inputs_t = inputs.transpose(0, 1).unsqueeze(0)
        output = self.conv1d(inputs_t)[..., : inputs_t.size(-1)]
        return F.silu(output).squeeze(0).transpose(0, 1)

    def _short_conv_dilated_decode_batched(
        self,
        x_d: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        state_indices_tensor_d: torch.Tensor,
        has_initial_states_d: torch.Tensor | None,
    ) -> torch.Tensor:
        has_initial_ok = has_initial_states_d is None or (
            has_initial_states_d.numel() >= 1
            and has_initial_states_d.is_cuda
            and has_initial_states_d.is_contiguous()
        )
        if (
            current_platform.is_device_capability((7, 0))
            and x_d.shape == (1, 10240)
            and x_d.dtype == torch.float16
            and x_d.is_cuda
            and x_d.is_contiguous()
            and conv_state.ndim == 3
            and conv_state.shape[1] == 10240
            and conv_state.shape[2] == 9
            and conv_state.dtype == torch.float16
            and conv_state.is_cuda
            and conv_weights.shape == (10240, 4)
            and conv_weights.dtype == torch.float16
            and conv_weights.is_cuda
            and conv_weights.is_contiguous()
            and state_indices_tensor_d.numel() == 1
            and state_indices_tensor_d.dtype in (torch.int32, torch.int64)
            and state_indices_tensor_d.is_cuda
            and state_indices_tensor_d.is_contiguous()
            and has_initial_ok
            and x_d.device
            == conv_state.device
            == conv_weights.device
            == state_indices_tensor_d.device
            and (
                has_initial_states_d is None
                or has_initial_states_d.device == x_d.device
            )
        ):
            conv_output = torch.empty_like(x_d)
            has_initial_ptr = (
                state_indices_tensor_d
                if has_initial_states_d is None
                else has_initial_states_d
            )
            _qwen38_ple_m1_short_conv_kernel[(triton.cdiv(10240, 256),)](
                x_d,
                conv_state,
                conv_weights,
                conv_output,
                state_indices_tensor_d,
                has_initial_ptr,
                STATE_STRIDE_0=conv_state.stride(0),
                STATE_STRIDE_1=conv_state.stride(1),
                STATE_STRIDE_2=conv_state.stride(2),
                HAS_INITIAL=has_initial_states_d is not None,
                NULL_STATE_ID=NULL_BLOCK_ID,
                HIDDEN_SIZE=10240,
                BLOCK=256,
                num_warps=4,
            )
            logger.info_once(
                "SM70 Qwen3.8 fused M=1 PLE short-conv state path enabled."
            )
            return F.silu(conv_output)

        state_indices = state_indices_tensor_d.to(
            device=conv_state.device, dtype=torch.int64
        )
        # TODO: need double-check
        # FULL cudagraph padded decode rows use NULL_BLOCK_ID. Remap them to
        # slot 0 for a safe gather, then zero output and skip write-back.
        valid_state = state_indices != NULL_BLOCK_ID
        state_indices = torch.where(
            valid_state, state_indices, torch.zeros_like(state_indices)
        )
        if has_initial_states_d is None:
            has_initial_state = valid_state
        else:
            if has_initial_states_d.numel() < state_indices_tensor_d.numel():
                raise ValueError(
                    "has_initial_states_d size mismatch: "
                    f"got {has_initial_states_d.numel()}, "
                    f"need >= {state_indices_tensor_d.numel()}."
                )
            has_initial_state = has_initial_states_d[
                : state_indices_tensor_d.numel()
            ].to(device=conv_state.device, dtype=torch.bool)
            has_initial_state = has_initial_state & valid_state

        cached_state = conv_state.index_select(0, state_indices)
        state = cached_state[..., : self.conv_state_len].to(x_d.dtype)
        if self.conv_state_len > 0:
            initial_state = torch.where(
                has_initial_state.view(-1, 1, 1),
                state,
                torch.zeros_like(state),
            )
            history = torch.cat((initial_state, x_d.unsqueeze(-1)), dim=-1)
        else:
            history = x_d.unsqueeze(-1)

        conv_output = F.conv1d(
            history,
            conv_weights.unsqueeze(1).contiguous(),
            groups=history.size(1),
            dilation=self.short_conv_dilation,
        ).squeeze(-1)
        output = F.silu(conv_output)
        output = output * valid_state.view(-1, 1).to(output.dtype)

        if self.conv_state_len > 0:
            next_state = history[..., -self.conv_state_len :]
            # Padded rows are remapped to the reserved null slot. Preserve its
            # existing value while writing the new states for valid rows.
            existing_base_state = cached_state[..., : self.conv_state_len]
            safe_next_state = torch.where(
                valid_state.view(-1, 1, 1),
                next_state.to(conv_state.dtype),
                existing_base_state,
            )
            cached_state[..., : self.conv_state_len] = safe_next_state
            conv_state.index_copy_(0, state_indices, cached_state)

        return output

    def _short_conv_dilated_prefill_batched(
        self,
        x_p: torch.Tensor,
        metadata: PleShortConvAttentionMetadata,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        state_indices_tensor_p: torch.Tensor,
        num_prefills: int,
        num_decode_tokens: int,
        num_prefill_tokens: int,
        *,
        output_start: int = 0,
        output_rows: int | None = None,
    ) -> torch.Tensor:
        # ``non_spec_query_start_loc`` covers the non-spec (decode + prefill)
        # requests and equals ``query_start_loc`` when spec-decode is inactive.
        non_spec_query_start_loc = metadata.non_spec_query_start_loc
        if non_spec_query_start_loc is None:
            raise ValueError("query_start_loc is required for prefill short-conv")
        query_start_loc_p = (
            non_spec_query_start_loc[-num_prefills - 1 :] - num_decode_tokens
        )
        # The metadata builder guarantees that the prefill query offsets start
        # at 0 and end at num_prefill_tokens. Avoid reading those values here,
        # since doing so would force a device-to-host synchronization.
        has_initial_states_p = metadata.has_initial_states_p
        if has_initial_states_p is None:
            raise ValueError("has_initial_states_p is required for prefill short-conv")

        q_starts = query_start_loc_p.to(torch.int64)
        if state_indices_tensor_p.numel() < num_prefills:
            raise ValueError(
                "state_indices_tensor_p size mismatch: "
                f"got {state_indices_tensor_p.numel()}, "
                f"need >= {num_prefills}."
            )
        if has_initial_states_p.numel() < num_prefills:
            raise ValueError(
                "has_initial_states_p size mismatch: "
                f"got {has_initial_states_p.numel()}, "
                f"need >= {num_prefills}."
            )
        if num_prefills == 0 or x_p.numel() == 0:
            result = torch.empty_like(x_p)
            return _ple_output_rows(result, output_start, output_rows)
        lengths = q_starts[1:] - q_starts[:-1]
        # Use the CPU-computed packing width from the metadata builder instead
        # of synchronizing on lengths.max().
        max_len = metadata.max_prefill_query_len
        if max_len <= 0:
            result = torch.empty_like(x_p)
            return _ple_output_rows(result, output_start, output_rows)

        hidden_size = x_p.shape[1]
        state_len = self.conv_state_len
        if (
            getattr(self, "_prefill_short_conv", False)
            and current_platform.is_device_capability(70)
            and hidden_size in (8192, 10240)
            and state_len == 9
            and self.short_conv_dilation == 3
            and conv_weights.shape == (hidden_size, 4)
            and conv_state.ndim == 3
            and conv_state.shape[1] == hidden_size
            and conv_state.shape[2] >= state_len
            and x_p.stride(1) == 1
            and all(
                t.is_cuda and t.dtype == torch.float16
                for t in (x_p, conv_state, conv_weights)
            )
            and all(
                t.device == x_p.device
                for t in (
                    conv_state,
                    conv_weights,
                    q_starts,
                    state_indices_tensor_p,
                    has_initial_states_p,
                )
            )
            and state_indices_tensor_p.is_contiguous()
            and has_initial_states_p.is_contiguous()
        ):
            from vllm.model_executor.kernels.ple.short_conv import (
                dilated_prefill_short_conv,
            )

            logger.info_once(
                "Using SM70 PLE prefill convolution without padded history."
            )
            return dilated_prefill_short_conv(
                x_p,
                conv_state,
                conv_weights,
                q_starts,
                state_indices_tensor_p[:num_prefills],
                has_initial_states_p[:num_prefills],
                max_len,
                0,
                self.short_conv_dilation,
                NULL_BLOCK_ID,
                token_tile=16,
                output_start=output_start,
                output_rows=output_rows,
            )
        positions = torch.arange(
            num_prefill_tokens, device=x_p.device, dtype=torch.int64
        )
        req_indices = torch.searchsorted(q_starts[1:], positions, right=True)
        col_indices = positions - q_starts[req_indices]

        state_indices = state_indices_tensor_p[:num_prefills].to(
            device=conv_state.device, dtype=torch.int64
        )
        valid_state = state_indices != NULL_BLOCK_ID
        state_indices = torch.where(
            valid_state, state_indices, torch.zeros_like(state_indices)
        )
        has_initial = has_initial_states_p[:num_prefills].to(
            device=conv_state.device, dtype=torch.bool
        )

        chunk = self._short_conv_prefill_channel_chunk(
            num_prefills, max_len, num_prefill_tokens, hidden_size
        )
        if chunk is not None:
            result = self._short_conv_dilated_prefill_channel_chunks(
                x_p=x_p,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=state_indices,
                valid_state=valid_state,
                has_initial=has_initial,
                lengths=lengths,
                req_indices=req_indices,
                col_indices=col_indices,
                num_prefills=num_prefills,
                max_len=max_len,
                chunk=chunk,
            )
            return _ple_output_rows(result, output_start, output_rows)

        # Every [num_prefills, hidden, max_len] buffer here is as large as the
        # whole prefill batch, and a batched step runs max_num_seqs full state
        # blocks (4 x 1,600 tokens x 10,240 channels = 125 MiB each), a pattern
        # the profiling run never takes. Keep at most two alive: pack the
        # tokens straight into the channels-first history, take the next state
        # before the convolution, and free each buffer as soon as it is spent.
        history = x_p.new_zeros((num_prefills, hidden_size, state_len + max_len))
        history[..., state_len:].transpose(1, 2)[req_indices, col_indices] = x_p
        next_state = None
        if state_len > 0 and conv_state.shape[0] > 0:
            state = conv_state.index_select(0, state_indices)[..., :state_len].to(
                x_p.dtype
            )
            use_initial_mask = (valid_state & has_initial).view(num_prefills, 1, 1)
            history[..., :state_len] = torch.where(
                use_initial_mask,
                state,
                torch.zeros_like(state),
            )
            state_starts = lengths.to(device=history.device, dtype=torch.int64).view(
                num_prefills, 1, 1
            )
            state_offsets = torch.arange(
                state_len, device=history.device, dtype=torch.int64
            ).view(1, 1, state_len)
            next_state = history.gather(
                dim=2,
                index=(state_starts + state_offsets).expand(-1, hidden_size, -1),
            )

        conv_output = F.conv1d(
            history,
            conv_weights.unsqueeze(1).contiguous(),
            groups=hidden_size,
            dilation=self.short_conv_dilation,
        )
        del history
        F.silu(conv_output, inplace=True)
        # Only whole rows of requests without a valid state are zeroed: padding
        # columns past each request's length are never gathered below.
        conv_output.masked_fill_(
            ~valid_state.to(device=x_p.device).view(num_prefills, 1, 1), 0
        )
        output = conv_output.transpose(1, 2)[req_indices, col_indices]
        del conv_output

        if next_state is not None:
            # Write back without a host synchronization. Valid, non-empty rows
            # receive their new state; padding and zero-length rows keep the
            # current cache value.
            existing_state = conv_state.index_select(0, state_indices)
            existing_base_state = existing_state[..., :state_len]
            update_mask = valid_state & (lengths.to(device=conv_state.device) > 0)
            mask_3d = update_mask.view(num_prefills, 1, 1)
            safe_next_state = torch.where(
                mask_3d,
                next_state.to(conv_state.dtype),
                existing_base_state,
            )
            existing_state[..., :state_len] = safe_next_state
            if existing_state.size(-1) > state_len:
                existing_state[..., state_len:] = torch.where(
                    mask_3d,
                    torch.zeros_like(existing_state[..., state_len:]),
                    existing_state[..., state_len:],
                )
            conv_state.index_copy_(0, state_indices, existing_state)
        return _ple_output_rows(output, output_start, output_rows)

    def _short_conv_prefill_channel_chunk(
        self,
        num_prefills: int,
        max_len: int,
        num_prefill_tokens: int,
        hidden_size: int,
    ) -> int | None:
        """Channel chunk width for the batched prefill short-conv, or None.

        Padding every prefill to the longest one can make the packed history
        several times larger than the step itself, e.g. long chunked prefills
        next to short prompts. The profiling run never takes that shape, so at
        max_num_seqs=8 one such step ran out of memory. Keep each padded buffer
        at most half of one unpadded step by splitting channels; the
        convolution is depthwise, so per-channel arithmetic is unchanged.
        Long single prefills also need headroom: keep each temporary at most
        a quarter of the step instead of retaining two full-sized buffers.
        """
        if num_prefills <= 0 or (num_prefills == 1 and max_len < 4096):
            return None
        per_channel = num_prefills * (self.conv_state_len + max_len)
        divisor = 4 if num_prefills == 1 else 2
        budget = (num_prefill_tokens + self.conv_state_len) * hidden_size // divisor
        if per_channel * hidden_size <= budget:
            return None
        chunk = max(64, (budget // per_channel) // 64 * 64)
        return chunk if chunk < hidden_size else None

    def _short_conv_dilated_prefill_channel_chunks(
        self,
        x_p: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        state_indices: torch.Tensor,
        valid_state: torch.Tensor,
        has_initial: torch.Tensor,
        lengths: torch.Tensor,
        req_indices: torch.Tensor,
        col_indices: torch.Tensor,
        num_prefills: int,
        max_len: int,
        chunk: int,
    ) -> torch.Tensor:
        """Same result as the packed prefill path, ``chunk`` channels at a time."""
        hidden_size = x_p.shape[1]
        state_len = self.conv_state_len
        output = torch.empty_like(x_p)
        have_state = state_len > 0 and conv_state.shape[0] > 0
        if have_state:
            # Snapshot before any write-back; also the base of the write-back.
            existing_state = conv_state.index_select(0, state_indices)
            use_initial_mask = (valid_state & has_initial).view(num_prefills, 1, 1)
            state_starts = lengths.to(device=x_p.device, dtype=torch.int64).view(
                num_prefills, 1, 1
            )
            state_offsets = torch.arange(
                state_len, device=x_p.device, dtype=torch.int64
            ).view(1, 1, state_len)
            next_state = x_p.new_empty((num_prefills, hidden_size, state_len))
        invalid_rows = ~valid_state.to(device=x_p.device).view(num_prefills, 1, 1)
        weights = conv_weights.unsqueeze(1).contiguous()
        for c0 in range(0, hidden_size, chunk):
            c1 = min(hidden_size, c0 + chunk)
            width = c1 - c0
            history = x_p.new_zeros((num_prefills, width, state_len + max_len))
            history[..., state_len:].transpose(1, 2)[req_indices, col_indices] = x_p[
                :, c0:c1
            ]
            if have_state:
                state = existing_state[:, c0:c1, :state_len].to(x_p.dtype)
                history[..., :state_len] = torch.where(
                    use_initial_mask, state, torch.zeros_like(state)
                )
                next_state[:, c0:c1] = history.gather(
                    dim=2,
                    index=(state_starts + state_offsets).expand(-1, width, -1),
                )
            conv_output = F.conv1d(
                history,
                weights[c0:c1],
                groups=width,
                dilation=self.short_conv_dilation,
            )
            del history
            F.silu(conv_output, inplace=True)
            conv_output.masked_fill_(invalid_rows, 0)
            output[:, c0:c1] = conv_output.transpose(1, 2)[req_indices, col_indices]
            del conv_output
        if have_state:
            existing_base_state = existing_state[..., :state_len]
            update_mask = valid_state & (lengths.to(device=conv_state.device) > 0)
            mask_3d = update_mask.view(num_prefills, 1, 1)
            safe_next_state = torch.where(
                mask_3d,
                next_state.to(conv_state.dtype),
                existing_base_state,
            )
            existing_state[..., :state_len] = safe_next_state
            if existing_state.size(-1) > state_len:
                existing_state[..., state_len:] = torch.where(
                    mask_3d,
                    torch.zeros_like(existing_state[..., state_len:]),
                    existing_state[..., state_len:],
                )
            conv_state.index_copy_(0, state_indices, existing_state)
        return output

    def _short_conv_dilated_spec_batched(
        self,
        x_spec: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        spec_state_indices_tensor: torch.Tensor,
        spec_query_start_loc: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        spec_query_len: int,
    ) -> torch.Tensor:
        """Dilated short-conv for speculative-decode (MTP) requests.

        Each spec request feeds multiple (draft + 1) query tokens. The conv
        outputs are computed causally after rolling back the previous draft
        state by ``num_accepted_tokens - 1``. The current candidate inputs stay
        in the extended cache for the next forward, matching
        ``causal_conv1d_update``.

        ``spec_query_len`` (== num_speculative_tokens + 1) is the maximum query
        length and is a Python int, so no host synchronization is needed; this
        keeps the path safe for full CUDA-graph capture/replay where the buffers
        are padded at the request level.
        """
        num_reqs = spec_state_indices_tensor.numel()
        hidden_size = x_spec.size(-1)
        cap_qlen = conv_state.shape[-1] - 8
        if (
            layer_policy().value("ple_spec_conv")
            and 1 <= num_reqs <= 8
            and 5 <= cap_qlen <= 8
            and 1 <= spec_query_len <= cap_qlen
            and self.conv_state_len == 9
            and self.short_conv_dilation == 3
            and 1 <= x_spec.shape[0] <= 64
            and x_spec.shape[1] in (8192, 10240)
            and x_spec.is_cuda
            and x_spec.dtype == torch.float16
            and x_spec.is_contiguous()
            and conv_weights.shape == (x_spec.shape[1], 4)
            and conv_weights.dtype == torch.float16
            and conv_weights.is_contiguous()
            and conv_state.shape[1:] == (x_spec.shape[1], 8 + cap_qlen)
            and conv_state.dtype in (torch.float16, torch.float32)
            and all(
                t.dtype == torch.int32 and t.is_cuda and t.is_contiguous()
                for t in (
                    spec_state_indices_tensor,
                    spec_query_start_loc,
                    num_accepted_tokens,
                )
            )
            and current_platform.is_device_capability((7, 0))
        ):
            output = torch.empty_like(x_spec)
            torch.ops._C.qwen38_ple_spec_sm70_out(
                output,
                conv_state,
                x_spec,
                conv_weights,
                spec_state_indices_tensor,
                spec_query_start_loc,
                num_accepted_tokens,
            )
            logger.info_once(
                "SM70 MTP%d PLE rollback/conv/SiLU/state fusion enabled.",
                cap_qlen - 1,
            )
            return output
        # Use a fixed packing width instead of synchronizing on lengths.max().
        max_len = spec_query_len
        # Full CUDA graphs can pad these buffers. Only the first num_reqs
        # accepted-token counts belong to actual speculative requests.
        num_accepted_tokens = num_accepted_tokens[:num_reqs]
        q_starts = spec_query_start_loc[: num_reqs + 1].to(torch.int64)
        # Keep the number of real speculative tokens on the device.
        total_real_tokens = q_starts[num_reqs]

        state_indices = spec_state_indices_tensor.to(
            device=conv_state.device, dtype=torch.int64
        )
        valid_state = state_indices != NULL_BLOCK_ID
        state_indices = torch.where(
            valid_state, state_indices, torch.zeros_like(state_indices)
        )
        positions = torch.arange(
            x_spec.size(0), device=x_spec.device, dtype=torch.int64
        )
        # Route graph-padded token rows to the discarded dummy request so that
        # they cannot overwrite real packed data.
        req_indices = torch.searchsorted(q_starts[1:], positions, right=True)
        valid_tokens = (positions < total_real_tokens) & (req_indices < num_reqs)
        clamped_req_indices = req_indices.clamp_max(max(num_reqs - 1, 0))
        col_indices = (positions - q_starts[clamped_req_indices]).clamp_(0, max_len - 1)
        pack_req_indices = torch.where(
            valid_tokens,
            clamped_req_indices,
            torch.full_like(req_indices, num_reqs),
        )
        pack_col_indices = torch.where(
            valid_tokens, col_indices, torch.zeros_like(col_indices)
        )

        # The last request row is the dummy sink for graph padding.
        packed = x_spec.new_zeros((num_reqs + 1, max_len, hidden_size))
        packed[pack_req_indices, pack_col_indices] = x_spec
        packed = packed.transpose(1, 2).contiguous()

        if self.conv_state_len > 0:
            cached_state = conv_state.index_select(0, state_indices)
            rollback_offsets = num_accepted_tokens.to(
                device=conv_state.device, dtype=torch.int64
            ).sub(1)
            rollback_offsets = torch.where(
                valid_state,
                rollback_offsets.clamp_(0, max_len - 1),
                torch.zeros_like(rollback_offsets),
            )
            state_offsets = torch.arange(
                self.conv_state_len, device=conv_state.device, dtype=torch.int64
            ).view(1, 1, self.conv_state_len)
            rollback_indices = rollback_offsets.view(-1, 1, 1) + state_offsets
            state = cached_state.gather(
                2, rollback_indices.expand(-1, hidden_size, -1)
            ).to(x_spec.dtype)
            state = torch.where(
                valid_state.view(num_reqs, 1, 1),
                state,
                torch.zeros_like(state),
            )
            # Append a zeroed dummy-row state to match the [num_reqs + 1] pack.
            dummy_state = state.new_zeros((1, hidden_size, self.conv_state_len))
            state_full = torch.cat((state, dummy_state), dim=0)
            history = torch.cat((state_full, packed), dim=-1)
        else:
            history = packed

        conv_output = F.conv1d(
            history,
            conv_weights.unsqueeze(1).contiguous(),
            groups=history.size(1),
            dilation=self.short_conv_dilation,
        )
        conv_output = F.silu(conv_output).transpose(1, 2).contiguous()

        output = conv_output[pack_req_indices, pack_col_indices]
        output = output * valid_tokens.view(-1, 1).to(output.dtype)

        # Keep all current candidate inputs in the extended state. On the next
        # target forward, ``num_accepted_tokens - 1`` selects the rollback
        # window before processing the newly scheduled tokens.
        if self.conv_state_len > 0:
            state_capacity = self.conv_state_len + max_len - 1
            if conv_state.size(-1) < state_capacity:
                raise RuntimeError(
                    "PLE short-conv cache cannot retain speculative tokens: "
                    f"got {conv_state.size(-1)}, need {state_capacity}."
                )
            candidate_state = history[:num_reqs, :, 1 : state_capacity + 1]
            query_lengths = q_starts[1:] - q_starts[:-1]
            state_positions = torch.arange(
                state_capacity, device=history.device, dtype=torch.int64
            ).view(1, 1, state_capacity)
            update_lengths = (self.conv_state_len + query_lengths - 1).view(
                num_reqs, 1, 1
            )
            update_mask = valid_state.view(num_reqs, 1, 1) & (
                state_positions < update_lengths
            )
            existing_state = cached_state[..., :state_capacity]
            next_state = torch.where(
                update_mask,
                candidate_state.to(conv_state.dtype),
                existing_state,
            )
            cached_state[..., :state_capacity] = next_state
            conv_state.index_copy_(0, state_indices, cached_state)

        return output

    def _short_conv_dilated_dispatch(
        self,
        inputs: torch.Tensor,
        metadata: PleShortConvAttentionMetadata,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_prefills = metadata.num_prefills
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        num_prefill_tokens = metadata.num_prefill_tokens
        has_prefill = num_prefills > 0
        has_decode = num_decodes > 0
        has_spec = metadata.spec_sequence_masks is not None
        x = inputs[: metadata.num_actual_tokens]

        # Split spec / non-spec tokens.
        if has_spec:
            if has_prefill or has_decode:
                assert metadata.spec_token_indx is not None
                assert metadata.non_spec_token_indx is not None
                x_spec = x.index_select(0, metadata.spec_token_indx.long())
                x_non_spec = x.index_select(0, metadata.non_spec_token_indx.long())
            else:
                x_spec = x
                x_non_spec = None
        else:
            x_spec = None
            x_non_spec = x

        spec_output = None
        # 1. Run the multi-query speculative-decode part.
        if has_spec:
            assert metadata.spec_state_indices_tensor is not None
            assert metadata.spec_query_start_loc is not None
            assert metadata.num_accepted_tokens is not None
            spec_output = self._short_conv_dilated_spec_batched(
                x_spec=x_spec,
                conv_state=conv_state,
                conv_weights=conv_weights,
                spec_state_indices_tensor=metadata.spec_state_indices_tensor[
                    : metadata.num_spec_decodes
                ],
                spec_query_start_loc=metadata.spec_query_start_loc,
                num_accepted_tokens=metadata.num_accepted_tokens,
                spec_query_len=metadata.spec_query_len,
            )

        # 2. Run regular decode and prefill requests.
        conv_out_non_spec = None
        state_indices_tensor = metadata.state_indices_tensor
        if x_non_spec is not None:
            assert state_indices_tensor is not None
            if has_prefill:
                state_indices_tensor_d, state_indices_tensor_p = torch.split(
                    state_indices_tensor,
                    [num_decodes, num_prefills],
                    dim=0,
                )
                x_d, x_p = torch.split(
                    x_non_spec,
                    [num_decode_tokens, num_prefill_tokens],
                    dim=0,
                )
                non_spec_parts: list[torch.Tensor] = []
                if has_decode:
                    non_spec_parts.append(
                        self._short_conv_dilated_decode_batched(
                            x_d=x_d,
                            conv_state=conv_state,
                            conv_weights=conv_weights,
                            state_indices_tensor_d=state_indices_tensor_d,
                            has_initial_states_d=metadata.has_initial_states_d,
                        )
                    )
                non_spec_parts.append(
                    self._short_conv_dilated_prefill_batched(
                        x_p=x_p,
                        metadata=metadata,
                        conv_state=conv_state,
                        conv_weights=conv_weights,
                        state_indices_tensor_p=state_indices_tensor_p,
                        num_prefills=num_prefills,
                        num_decode_tokens=num_decode_tokens,
                        num_prefill_tokens=num_prefill_tokens,
                    )
                )
                # A single part is already the result; vstack would copy it.
                conv_out_non_spec = (
                    non_spec_parts[0]
                    if len(non_spec_parts) == 1
                    else torch.vstack(non_spec_parts)
                )
            else:
                conv_out_non_spec = self._short_conv_dilated_decode_batched(
                    x_d=x_non_spec,
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices_tensor_d=state_indices_tensor[: x_non_spec.size(0)],
                    has_initial_states_d=metadata.has_initial_states_d,
                )

        # 3. Merge both parts back into the original token order.
        if has_spec and conv_out_non_spec is not None:
            assert metadata.spec_token_indx is not None
            assert metadata.non_spec_token_indx is not None
            assert spec_output is not None
            output = x.new_empty((metadata.num_actual_tokens, x.size(-1)))
            output.index_copy_(0, metadata.spec_token_indx, spec_output)
            output.index_copy_(0, metadata.non_spec_token_indx, conv_out_non_spec)
            return output
        elif has_spec:
            assert spec_output is not None
            return spec_output
        if conv_out_non_spec is None:
            return x
        return conv_out_non_spec

    def _short_conv(
        self,
        inputs: torch.Tensor,
        *,
        output_start: int = 0,
        output_rows: int | None = None,
    ) -> torch.Tensor:
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return _ple_output_rows(
                self._short_conv_fallback(inputs), output_start, output_rows
            )

        if not isinstance(attn_metadata, dict):
            raise RuntimeError(
                "PLE short-conv expects per-layer attention metadata dict "
                f"during inference, got {type(attn_metadata).__name__}."
            )

        layer_attn_metadata = attn_metadata.get(self.prefix)
        if layer_attn_metadata is None:
            raise RuntimeError(
                f"Missing short-conv metadata for layer '{self.prefix}'. "
                "This would bypass conv-state updates and is not allowed."
            )
        if not isinstance(layer_attn_metadata, PleShortConvAttentionMetadata):
            raise TypeError(
                "Expected PleShortConvAttentionMetadata for layer "
                f"'{self.prefix}', got "
                f"{type(layer_attn_metadata).__name__}."
            )

        conv_state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        conv_weights = self.conv1d.weight.squeeze(1)

        state_capacity = self.conv_state_len + self.num_spec_tokens
        if state_capacity > 0:
            if conv_state.size(-1) < state_capacity:
                raise RuntimeError(
                    "PLE short-conv cache is smaller than expected for "
                    f"dilated convolution: got {conv_state.size(-1)}, "
                    f"expect at least {state_capacity}."
                )
            conv_state = conv_state[..., -state_capacity:]
        if (
            output_rows is not None
            and layer_attn_metadata.num_prefills > 0
            and layer_attn_metadata.num_decodes == 0
            and layer_attn_metadata.spec_sequence_masks is None
        ):
            assert layer_attn_metadata.state_indices_tensor is not None
            return self._short_conv_dilated_prefill_batched(
                inputs[: layer_attn_metadata.num_actual_tokens],
                layer_attn_metadata,
                conv_state,
                conv_weights.to(dtype=inputs.dtype),
                layer_attn_metadata.state_indices_tensor,
                layer_attn_metadata.num_prefills,
                0,
                layer_attn_metadata.num_prefill_tokens,
                output_start=output_start,
                output_rows=output_rows,
            )
        result = self._short_conv_dilated_dispatch(
            inputs,
            layer_attn_metadata,
            conv_state,
            conv_weights.to(dtype=inputs.dtype),
        )
        return _ple_output_rows(result, output_start, output_rows)

    def _supports_sm70_ple_prefetch(self) -> bool:
        """Whether Layer-0/Layer-1 async pinned-host PLE gather can run."""
        if self._sm70_hcx_diagnostics:
            return False
        ple_emb = self.ple_embedding
        if not hasattr(ple_emb, "embedding_dim"):
            return False
        table = getattr(ple_emb, "ngram_embedding", None)
        if not isinstance(table, Qwen4ExpPinnedHostEmbedding):
            return False
        if _ple_prefetch_storage(table) is None:
            # No prefetch gather reads this table's rows (packed GGUF, or an
            # unquantized dtype other than FP16): keep the synchronous lookup.
            return False
        if getattr(ple_emb, "_is_cpu_offloaded", False):
            return bool(
                (ple_policy().hybrid or getattr(ple_emb, "_pinned_decode", False))
                and not getattr(ple_emb, "_cascade", False)
            )
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        *,
        hc_sequence_parallel: bool = False,
        prefetch_token: torch.Tensor | None = None,
    ) -> torch.Tensor:
        diagnostic = self._sm70_hcx_diagnostics
        input_ids = input_ids.reshape(-1)
        input_ids = snapshot_ple_diagnostic(
            input_ids, self.prefix + ":02_input_ids", diagnostic
        )
        if hc_sequence_parallel:
            from vllm.distributed import get_tp_group

            tp_size = get_tp_group().world_size
            expected_rows = (input_ids.shape[0] + tp_size - 1) // tp_size
        else:
            tp_size = 1
            expected_rows = input_ids.shape[0]
        if expected_rows != hidden_states.shape[0]:
            raise ValueError(
                f"PLE expects {expected_rows} hidden rows for "
                f"{input_ids.shape[0]} query tokens, got {hidden_states.shape[0]}"
            )
        if (
            prefetch_token is not None
            and not diagnostic
            and not hc_sequence_parallel
            and hasattr(self.ple_embedding, "embedding_dim")
        ):
            # Without a pending prefetch the finish op takes the synchronous
            # lookup. Its IDs depend on the request layout, which a PIECEWISE
            # graph is not keyed by, so they stay behind the splitting op as
            # in the lookup's own forward; the finish op, which is captured,
            # only gathers from them. The ID op does nothing while this
            # forward's prefetch is pending.
            ngram_ids = input_ids.new_empty(
                (input_ids.shape[0], self.ple_embedding.ngram_heads),
                dtype=torch.long,
            )
            torch.ops.vllm.qwen4_exp_compute_ple_ngram_ids(
                input_ids,
                query_start_loc,
                ngram_context,
                ngram_ids,
                self.prefix,
            )
            embeddings = torch.ops.vllm.qwen4_exp_ple_prefetch_finish(
                prefetch_token,
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
                ngram_ids,
                self.prefix,
                self.ple_embedding.embedding_dim,
            )
        else:
            embeddings = self.ple_embedding(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )
        if not diagnostic:
            gated_value, normalized = torch.ops.vllm.qwen4_exp_ple_kv_gate_norm(
                embeddings,
                hidden_states,
                self.prefix,
                hc_sequence_parallel,
            )
            if hc_sequence_parallel:
                from vllm.distributed import get_tp_group

                from .sm70_hc_prefill_peer import hc_sequence_allgather_rows

                normalized = hc_sequence_allgather_rows(normalized, input_ids.shape[0])
                return torch.ops.vllm.qwen4_exp_ple_short_conv_rows(
                    normalized,
                    self.prefix,
                    get_tp_group().rank_in_group,
                    tp_size,
                    gated_value,
                )
            torch.ops.vllm.qwen4_exp_ple_short_conv_add_inplace(
                normalized,
                gated_value,
                self.prefix,
            )
            return gated_value
        embeddings = snapshot_ple_diagnostic(
            embeddings, self.prefix + ":02_embeddings", diagnostic
        )
        embeddings = self._dequantize_embeddings(embeddings, hidden_states.dtype)
        if hc_sequence_parallel:
            from .sm70_hc_prefill_peer import hc_sequence_shard_rows

            # Lookup/offload keeps its full-row ABI. Projection, gate and
            # grouped norms are row independent and need only this TP owner.
            embeddings = hc_sequence_shard_rows(embeddings)
        if hasattr(self, "ple_shard_kv"):
            from vllm.distributed import get_tp_group

            group = get_tp_group()
            communicator = getattr(group.device_communicator, "hc_ll_comm", None)
            assert communicator is not None
            order = tuple(communicator.order)
            local_kv = _unpack_ple_shard_kv(self.ple_shard_kv)
            if hc_sequence_parallel:
                from .sm70_hc_prefill_peer import hc_sequence_allgather_rows

                gathered_w = hc_sequence_allgather_rows(
                    local_kv, 4 * local_kv.shape[0]
                ).reshape(4, 3200, 1024)
                key_w = torch.cat([gathered_w[r, :2560] for r in order], dim=0)
                val_w = torch.cat([gathered_w[r, 2560:] for r in order], dim=0)
                key = torch.mm(embeddings, key_w.T)
                value = torch.mm(embeddings, val_w.T)
            else:
                local_out = torch.mm(embeddings, local_kv.T)
                gathered = group.all_gather(local_out, dim=0).reshape(
                    4, embeddings.shape[0], 3200
                )
                key = torch.cat([gathered[r, :, :2560] for r in order], dim=-1)
                value = torch.cat([gathered[r, :, 2560:] for r in order], dim=-1)
        else:
            key, _ = self.key_proj(embeddings)
            value, _ = self.value_proj(embeddings)
        key = snapshot_ple_diagnostic(key, self.prefix + ":03_key", diagnostic)
        value = snapshot_ple_diagnostic(value, self.prefix + ":04_value", diagnostic)
        token_count = hidden_states.shape[0]
        key = key.reshape(token_count, self.hc_count, self.hidden_size)
        query = hidden_states.reshape(token_count, self.hc_count, self.hidden_size)
        key = self._apply_norm(self.norm_key, key)
        query = self._apply_norm(self.norm_query, query)
        key = snapshot_ple_diagnostic(key, self.prefix + ":05_key_norm", diagnostic)
        query = snapshot_ple_diagnostic(
            query, self.prefix + ":06_query_norm", diagnostic
        )
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = torch.sigmoid(gate.sign() * gate.abs().clamp_min(1e-6).sqrt())
        gated_value = gate * value.unsqueeze(-2)
        normalized = self._apply_norm(self.norm_conv, gated_value).flatten(-2)
        normalized = snapshot_ple_diagnostic(
            normalized, self.prefix + ":07_conv_input", diagnostic
        )
        if hc_sequence_parallel:
            from .sm70_hc_prefill_peer import hc_sequence_allgather_rows

            # Convolution and its commit retain the original complete query,
            # segment metadata, causal history and state owner. Padding is not
            # committed; the returned residual is local again.
            normalized = hc_sequence_allgather_rows(normalized, input_ids.shape[0])
        if hc_sequence_parallel:
            # Each TP owner emits only its residual rows. The existing family
            # still reads the full causal input and commits every base state.
            conv_output = torch.ops.vllm.qwen4_exp_ple_short_conv_rows(
                normalized, self.prefix, get_tp_group().rank_in_group, tp_size
            )
        else:
            conv_output = torch.zeros_like(normalized)
            torch.ops.vllm.qwen4_exp_ple_short_conv(
                normalized,
                conv_output,
                self.prefix,
            )
        conv_output = snapshot_ple_diagnostic(
            conv_output, self.prefix + ":08_conv_output", diagnostic
        )
        return gated_value.flatten(-2) + conv_output


def _unpack_ple_shard_kv(packed_kv: torch.Tensor) -> torch.Tensor:
    return packed_kv.permute(0, 3, 1, 2, 4).contiguous().reshape(3200, 1024)


def prepare_sm70_ple_storage(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Shard TP4 replicated PLE key/value projections onto the SM70 LL bus."""
    if (
        vllm_config.kernel_config.hc_weight_storage != "sharded"
        or vllm_config.lora_config is not None
        or vllm_config.kernel_config.sm70_hcx_diagnostics
        or not hasattr(torch.ops._C, "qwen38_ple_kv_proj_tp4_sm70_out")
        or not hasattr(torch.ops._C, "qwen38_ple_gate_norm_sm70_out")
    ):
        return
    from vllm.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    communicator = getattr(group.device_communicator, "hc_ll_comm", None)
    if (
        communicator is None
        or not communicator.status["enabled"]
        or getattr(communicator, "ple_pointers", None) is None
    ):
        return
    rk = communicator.logical_rank
    count = 0
    for module in model.modules():
        if not isinstance(module, Qwen4ExpPLELayer) or hasattr(module, "ple_shard_kv"):
            continue
        kw = getattr(module.key_proj, "weight", None)
        vw = getattr(module.value_proj, "weight", None)
        if not (
            (module.hc_count, module.hidden_size, module.hc_hidden_size)
            == (4, 2560, 10240)
            and isinstance(kw, torch.Tensor)
            and isinstance(vw, torch.Tensor)
            and kw.is_cuda
            and vw.is_cuda
            and kw.dtype == vw.dtype == torch.float16
            and kw.shape == (10240, 1024)
            and vw.shape == (2560, 1024)
            and getattr(module.key_proj, "bias", None) is None
            and getattr(module.value_proj, "bias", None) is None
            and isinstance(module.key_proj.quant_method, UnquantizedLinearMethod)
            and isinstance(module.value_proj.quant_method, UnquantizedLinearMethod)
        ):
            continue
        local_kv = torch.cat(
            (
                kw.detach()[rk * 2560 : (rk + 1) * 2560],
                vw.detach()[rk * 640 : (rk + 1) * 640],
            ),
            dim=0,
        )
        packed_kv = (
            local_kv.reshape(100, 32, 64, 2, 8)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
            .to(communicator.device)
        )
        module.register_buffer("ple_shard_kv", packed_kv, persistent=False)
        for layer in (module.key_proj, module.value_proj):
            layer.register_parameter(
                "weight",
                nn.Parameter(layer.weight.new_empty((0,)), requires_grad=False),
            )
            if hasattr(layer, "_sm70_dense_state"):
                del layer._sm70_dense_state
        count += 1
    if count:
        logger.info(
            "Prepared %d lossless SM70 PLE KV shards; replicated banks released",
            count,
        )


def _ple_eager_gate_norm(
    layer: Qwen4ExpPLELayer,
    hidden_states: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    token_count = hidden_states.shape[0]
    key_3d = key.reshape(token_count, layer.hc_count, layer.hidden_size)
    query_3d = hidden_states.reshape(token_count, layer.hc_count, layer.hidden_size)
    key_norm = layer._apply_norm(layer.norm_key, key_3d)
    query_norm = layer._apply_norm(layer.norm_query, query_3d)
    gate = (key_norm * query_norm).sum(dim=-1, keepdim=True) / math.sqrt(
        layer.hidden_size
    )
    gate = torch.sigmoid(gate.sign() * gate.abs().clamp_min(1e-6).sqrt())
    gated_value = gate * value.unsqueeze(-2)
    normalized = layer._apply_norm(layer.norm_conv, gated_value).flatten(-2)
    return gated_value.flatten(-2), normalized


def _ple_gate_norm_or_eager(
    layer: Qwen4ExpPLELayer,
    hidden_states: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sm70_ok: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = hidden_states.shape[0]
    total_hd = int(hidden_states.shape[1]) if hidden_states.ndim == 2 else 0
    hd = total_hd // 4
    if (
        sm70_ok
        and total_hd in (8192, 10240)
        and 1 <= m <= 64
        and key.shape == (m, total_hd)
        and value.shape == (m, hd)
        and key.dtype == value.dtype == torch.float16
        and key.is_contiguous()
        and value.is_contiguous()
        and key.data_ptr() % 16 == 0
        and value.data_ptr() % 16 == 0
    ):
        gated_value = hidden_states.new_empty((m, total_hd))
        normalized = hidden_states.new_empty((m, total_hd))
        torch.ops._C.qwen38_ple_gate_norm_sm70_out(
            gated_value,
            normalized,
            hidden_states,
            key,
            value,
            0,
            hidden_states,
            layer.norm_key.weight,
            layer.norm_query.weight,
            layer.norm_conv.weight,
            float(layer.norm_key.eps),
        )
        return gated_value, normalized
    return _ple_eager_gate_norm(layer, hidden_states, key, value)


def qwen4_exp_ple_kv_gate_norm(
    embeddings: torch.Tensor,
    hidden_states: torch.Tensor,
    layer_name: str,
    hc_sequence_parallel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer = get_forward_context().no_compile_layers[layer_name]
    m = hidden_states.shape[0]
    total_hd = int(hidden_states.shape[1]) if hidden_states.ndim == 2 else 0
    hd = total_hd // 4
    sm70_ok = bool(
        not envs.VLLM_BATCH_INVARIANT
        and current_platform.is_device_capability((7, 0))
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.float16
        and hidden_states.ndim == 2
        and total_hd in (8192, 10240)
        and hidden_states.is_contiguous()
        and hidden_states.data_ptr() % 16 == 0
        and layer.norm_key.weight.shape == (total_hd,)
        and layer.norm_key.weight.dtype == torch.float16
        and layer.norm_key.weight.is_contiguous()
        and layer.norm_query.weight.is_contiguous()
        and layer.norm_conv.weight.is_contiguous()
        and hasattr(torch.ops._C, "qwen38_ple_gate_norm_sm70_out")
    )
    if hasattr(layer, "ple_shard_kv"):
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        communicator = getattr(group.device_communicator, "hc_ll_comm", None)
        assert communicator is not None
        if (
            not hc_sequence_parallel
            and sm70_ok
            and total_hd == 10240
            and 1 <= m <= 64
            and not torch.backends.cuda.matmul.allow_fp16_accumulation
            and embeddings.ndim == 2
            and embeddings.shape == (m, 1024)
            and embeddings.is_cuda
            and embeddings.is_contiguous()
            and embeddings.dtype in (torch.uint8, torch.float16)
            and embeddings.data_ptr() % (8 if embeddings.dtype == torch.uint8 else 16)
            == 0
            and hasattr(communicator, "apply_ple")
        ):
            scale = (
                layer._get_embedding_weight_scale()
                if embeddings.dtype == torch.uint8
                else None
            )
            if embeddings.dtype != torch.uint8 or (
                scale is not None
                and scale.is_cuda
                and scale.device == embeddings.device
                and scale.numel() == 1
                and scale.dtype in (torch.float16, torch.float32)
            ):
                result = communicator.apply_ple(
                    embeddings,
                    scale,
                    layer.ple_shard_kv,
                    hidden_states,
                    layer.norm_key.weight,
                    layer.norm_query.weight,
                    layer.norm_conv.weight,
                    float(layer.norm_key.eps),
                )
                if result is not None:
                    logger.info_once(
                        "SM70 Qwen3.8 sharded TP4 PLE KV+gate+norm fusion enabled."
                    )
                    return result
        order = tuple(communicator.order)
        local_kv = _unpack_ple_shard_kv(layer.ple_shard_kv)
        if hc_sequence_parallel:
            from .sm70_hc_prefill_peer import hc_sequence_allgather_rows

            rk = group.rank_in_group
            r0 = min(embeddings.shape[0], rk * m)
            r1 = min(embeddings.shape[0], (rk + 1) * m)
            local_emb = embeddings[r0:r1]
            if local_emb.shape[0] < m:
                local_emb = F.pad(local_emb, (0, 0, 0, m - local_emb.shape[0]))
            emb_fp16 = layer._dequantize_embeddings(local_emb, hidden_states.dtype)
            gathered_w = hc_sequence_allgather_rows(
                local_kv, 4 * local_kv.shape[0]
            ).reshape(4, 3200, 1024)
            del local_kv
            key_w = torch.cat([gathered_w[r, :2560] for r in order], dim=0)
            val_w = torch.cat([gathered_w[r, 2560:] for r in order], dim=0)
            del gathered_w
            key = torch.mm(emb_fp16, key_w.T)
            value = torch.mm(emb_fp16, val_w.T)
            del key_w, val_w
        else:
            emb_fp16 = layer._dequantize_embeddings(embeddings, hidden_states.dtype)
            local_out = torch.mm(emb_fp16, local_kv.T)
            del local_kv
            gathered = group.all_gather(local_out, dim=0).reshape(4, m, 3200)
            del local_out
            key = torch.cat([gathered[r, :, :2560] for r in order], dim=-1).contiguous()
            value = torch.cat(
                [gathered[r, :, 2560:] for r in order], dim=-1
            ).contiguous()
            del gathered
        return _ple_gate_norm_or_eager(layer, hidden_states, key, value, sm70_ok)

    kw = getattr(layer.key_proj, "weight", None)
    vw = getattr(layer.value_proj, "weight", None)
    emb_dim = int(embeddings.shape[1]) if embeddings.ndim == 2 else 0
    if (
        not hc_sequence_parallel
        and sm70_ok
        and 1 <= m <= 64
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
        and hasattr(torch.ops._C, "qwen38_ple_kv_proj_local_sm70_out")
        and embeddings.ndim == 2
        and (
            (total_hd == 10240 and emb_dim == 1024)
            or (total_hd == 8192 and emb_dim == 1024)
        )
        and embeddings.is_cuda
        and embeddings.is_contiguous()
        and embeddings.dtype in (torch.uint8, torch.float16)
        and embeddings.data_ptr() % (8 if embeddings.dtype == torch.uint8 else 16) == 0
        and isinstance(kw, torch.Tensor)
        and isinstance(vw, torch.Tensor)
        and kw.shape == (total_hd, emb_dim)
        and vw.shape == (hd, emb_dim)
        and kw.dtype == vw.dtype == torch.float16
        and kw.is_contiguous()
        and vw.is_contiguous()
        and kw.data_ptr() % 16 == 0
        and vw.data_ptr() % 16 == 0
        and getattr(layer.key_proj, "bias", None) is None
        and getattr(layer.value_proj, "bias", None) is None
        and isinstance(layer.key_proj.quant_method, UnquantizedLinearMethod)
        and isinstance(layer.value_proj.quant_method, UnquantizedLinearMethod)
    ):
        scale = (
            layer._get_embedding_weight_scale()
            if embeddings.dtype == torch.uint8
            else hidden_states
        )
        if embeddings.dtype != torch.uint8 or (
            scale is not None
            and scale.is_cuda
            and scale.device == embeddings.device
            and scale.numel() == 1
            and scale.dtype in (torch.float16, torch.float32)
        ):
            key = hidden_states.new_empty((m, total_hd))
            value = hidden_states.new_empty((m, hd))
            assert scale is not None
            torch.ops._C.qwen38_ple_kv_proj_local_sm70_out(
                key, value, embeddings, scale, kw, vw
            )
            logger.info_once(
                "SM70 Qwen4 local PLE KV+gate+norm fusion enabled (hd=%d, emb=%d).",
                hd,
                emb_dim,
            )
            return _ple_gate_norm_or_eager(layer, hidden_states, key, value, sm70_ok)

    if hc_sequence_parallel:
        from vllm.distributed import get_tp_group

        rk = get_tp_group().rank_in_group
        r0 = min(embeddings.shape[0], rk * m)
        r1 = min(embeddings.shape[0], (rk + 1) * m)
        local_emb = embeddings[r0:r1]
        if local_emb.shape[0] < m:
            local_emb = F.pad(local_emb, (0, 0, 0, m - local_emb.shape[0]))
        emb_fp16 = layer._dequantize_embeddings(local_emb, hidden_states.dtype)
    else:
        emb_fp16 = layer._dequantize_embeddings(embeddings, hidden_states.dtype)
    if (
        not hc_sequence_parallel
        and total_hd == 8192
        and hd == 2048
        and emb_dim == 2048
        and emb_fp16.dtype == torch.float16
        and emb_fp16.is_contiguous()
        and isinstance(kw, torch.Tensor)
        and isinstance(vw, torch.Tensor)
        and kw.shape == (8192, 2048)
        and vw.shape == (2048, 2048)
        and getattr(layer.key_proj, "bias", None) is None
        and getattr(layer.value_proj, "bias", None) is None
        and hasattr(torch.ops._C, "sm70_dflash2_fp16_dispatch_out")
    ):
        from .sm70_hcx import current_hcx_runtime, maybe_col_allgather

        rt = current_hcx_runtime()
        if rt is not None and rt.enabled and rt.full:
            sharded_m8 = getattr(layer, "_sm70_ple_tp4_fp16_m8", None)
            if sharded_m8 is None and not torch.cuda.is_current_stream_capturing():
                from vllm.model_executor.layers.quantization.sm70_dflash2_fp16 import (
                    pack_dflash2_fp16_m8_weight,
                )

                rk = rt.logical_rank
                kw_local = kw.detach()[rk * 2048 : (rk + 1) * 2048].contiguous()
                vw_local = vw.detach()[rk * 512 : (rk + 1) * 512].contiguous()
                kp = pack_dflash2_fp16_m8_weight(kw_local)
                vp = pack_dflash2_fp16_m8_weight(vw_local)
                if kp is not None and vp is not None:
                    sharded_m8 = (kp[0], kp[1], kw_local, vp[0], vp[1], vw_local)
                    layer._sm70_ple_tp4_fp16_m8 = sharded_m8
                    logger.info_once(
                        "SM70 Qwen4 TP4-sharded FP16 M<=64 PLE KV enabled "
                        "(4x less HBM2 traffic, lossless FP16)."
                    )
            if sharded_m8 is not None and 1 <= m <= 64:
                (
                    k_packed,
                    (k_tile, k_warps),
                    kw_local,
                    v_packed,
                    (v_tile, v_warps),
                    vw_local,
                ) = sharded_m8
                key_local = emb_fp16.new_empty((m, 2048))
                torch.ops._C.sm70_dflash2_fp16_dispatch_out(
                    key_local, emb_fp16, k_packed, kw_local, k_tile, k_warps
                )
                key = maybe_col_allgather(key_local)
                if key is None and m > 16:
                    chunks = [
                        maybe_col_allgather(key_local[s : min(s + 16, m)])
                        for s in range(0, m, 16)
                    ]
                    if all(c is not None for c in chunks):
                        key = torch.cat(chunks, dim=0)
                val_local = emb_fp16.new_empty((m, 512))
                torch.ops._C.sm70_dflash2_fp16_dispatch_out(
                    val_local, emb_fp16, v_packed, vw_local, v_tile, v_warps
                )
                value = maybe_col_allgather(val_local)
                if key is not None and value is not None:
                    return _ple_gate_norm_or_eager(
                        layer, hidden_states, key, value, sm70_ok
                    )
    key, _ = layer.key_proj(emb_fp16)
    value, _ = layer.value_proj(emb_fp16)
    return _ple_gate_norm_or_eager(layer, hidden_states, key, value, sm70_ok)


def qwen4_exp_ple_kv_gate_norm_fake(
    embeddings: torch.Tensor,
    hidden_states: torch.Tensor,
    layer_name: str,
    hc_sequence_parallel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del embeddings, layer_name, hc_sequence_parallel
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="qwen4_exp_ple_kv_gate_norm",
    op_func=qwen4_exp_ple_kv_gate_norm,
    fake_impl=qwen4_exp_ple_kv_gate_norm_fake,
)


def qwen4_exp_ple_short_conv_add_inplace(
    inputs: torch.Tensor,
    residual_inout: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context = get_forward_context()
    layer = forward_context.no_compile_layers[layer_name]
    attn_metadata = forward_context.attn_metadata
    if (
        isinstance(attn_metadata, dict)
        and isinstance(
            meta := attn_metadata.get(layer.prefix), PleShortConvAttentionMetadata
        )
        and meta.num_prefills == 0
        and meta.num_decodes == 0
        and meta.spec_sequence_masks is not None
        and meta.num_actual_tokens == inputs.shape[0]
        and layer_policy().value("ple_spec_conv")
        and hasattr(torch.ops._C, "qwen38_ple_spec_add_sm70_out")
        and meta.spec_state_indices_tensor is not None
        and meta.spec_query_start_loc is not None
        and meta.num_accepted_tokens is not None
    ):
        spec_ids = meta.spec_state_indices_tensor[: meta.num_spec_decodes]
        conv_state = layer.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        state_capacity = layer.conv_state_len + layer.num_spec_tokens
        if state_capacity > 0 and conv_state.size(-1) >= state_capacity:
            conv_state = conv_state[..., -state_capacity:]
        conv_weights = layer.conv1d.weight.squeeze(1)
        cap_qlen = conv_state.shape[-1] - 8
        if (
            1 <= spec_ids.numel() <= 8
            and 5 <= cap_qlen <= 8
            and 1 <= meta.spec_query_len <= cap_qlen
            and layer.conv_state_len == 9
            and layer.short_conv_dilation == 3
            and 1 <= inputs.shape[0] <= 64
            and inputs.shape[1] in (8192, 10240)
            and inputs.is_cuda
            and inputs.dtype == torch.float16
            and inputs.is_contiguous()
            and residual_inout.shape == inputs.shape
            and residual_inout.dtype == torch.float16
            and residual_inout.is_contiguous()
            and conv_weights.shape == (inputs.shape[1], 4)
            and conv_weights.dtype == torch.float16
            and conv_weights.is_contiguous()
            and conv_state.shape[1:] == (inputs.shape[1], 8 + cap_qlen)
            and conv_state.dtype in (torch.float16, torch.float32)
            and all(
                t.dtype == torch.int32 and t.is_cuda and t.is_contiguous()
                for t in (
                    spec_ids,
                    meta.spec_query_start_loc,
                    meta.num_accepted_tokens,
                )
            )
            and current_platform.is_device_capability((7, 0))
        ):
            torch.ops._C.qwen38_ple_spec_add_sm70_out(
                residual_inout,
                conv_state,
                inputs,
                conv_weights,
                spec_ids,
                meta.spec_query_start_loc,
                meta.num_accepted_tokens,
            )
            logger.info_once(
                "SM70 MTP%d PLE rollback/conv/SiLU/state/residual-add fusion enabled.",
                cap_qlen - 1,
            )
            return
    result = layer._short_conv(inputs)
    residual_inout[: result.shape[0]].add_(result)


def qwen4_exp_ple_short_conv_add_inplace_fake(
    inputs: torch.Tensor,
    residual_inout: torch.Tensor,
    layer_name: str,
) -> None:
    del inputs, residual_inout, layer_name
    return


direct_register_custom_op(
    op_name="qwen4_exp_ple_short_conv_add_inplace",
    op_func=qwen4_exp_ple_short_conv_add_inplace,
    mutates_args=["residual_inout"],
    fake_impl=qwen4_exp_ple_short_conv_add_inplace_fake,
)


def qwen4_exp_ple_short_conv(
    inputs: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    result = layer._short_conv(inputs)
    output[: result.shape[0]].copy_(result)


def qwen4_exp_ple_short_conv_fake(
    inputs: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return


def qwen4_exp_ple_short_conv_result(
    inputs: torch.Tensor, layer_name: str
) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    result = layer._short_conv(inputs)
    if result.shape == inputs.shape:
        return result
    # Keep the old initialized-padding contract for padded or profiling calls.
    output = torch.zeros_like(inputs)
    output[: result.shape[0]].copy_(result)
    return output


def qwen4_exp_ple_short_conv_result_fake(inputs, layer_name):
    return torch.empty_like(inputs)


def _ple_output_rows(result, start, rows):
    if rows is None:
        return result
    output = result.new_zeros((rows, result.shape[1]))
    count = max(0, min(rows, result.shape[0] - start))
    output[:count].copy_(result[start : start + count])
    return output


def qwen4_exp_ple_short_conv_rows(
    inputs: torch.Tensor,
    layer_name: str,
    rank: int,
    parts: int,
    gated_value: torch.Tensor | None = None,
) -> torch.Tensor:
    if parts < 1 or not 0 <= rank < parts:
        raise ValueError("PLE output owner must be inside its partition range")
    rows = (inputs.shape[0] + parts - 1) // parts
    layer = get_forward_context().no_compile_layers[layer_name]
    output = layer._short_conv(inputs, output_start=rank * rows, output_rows=rows)
    # Finish the PLE residual at its model dtype before adding it to the
    # decoder state. Inductor can otherwise fuse both additions in FP32.
    return output if gated_value is None else gated_value + output


def qwen4_exp_ple_short_conv_rows_fake(
    inputs, layer_name, rank, parts, gated_value=None
):
    if parts < 1 or not 0 <= rank < parts:
        raise ValueError("PLE output owner must be inside its partition range")
    return inputs.new_empty(((inputs.shape[0] + parts - 1) // parts, inputs.shape[1]))


direct_register_custom_op(
    op_name="qwen4_exp_ple_short_conv_rows",
    op_func=qwen4_exp_ple_short_conv_rows,
    fake_impl=qwen4_exp_ple_short_conv_rows_fake,
)


direct_register_custom_op(
    op_name="qwen4_exp_ple_short_conv_result",
    op_func=qwen4_exp_ple_short_conv_result,
    fake_impl=qwen4_exp_ple_short_conv_result_fake,
)


def qwen4_exp_compute_ple_ngram_ids(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    """Compute request-dependent PLE IDs outside PIECEWISE CUDA graphs."""
    layer = get_forward_context().no_compile_layers[layer_name]
    if _ple_prefetch_pending(layer) is not None:
        # This forward's prefetch gathered the rows from IDs of its own, and
        # the finish op that follows does not read ``output``.
        return
    ngram_ids = layer.ple_embedding.compute_ngram_ids(
        input_ids,
        query_start_loc,
        ngram_context,
    )
    output.copy_(ngram_ids)


def qwen4_exp_compute_ple_ngram_ids_fake(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return


def qwen4_exp_ple_pinned_gather(
    input_ids: torch.Tensor,
    output: torch.Tensor,
    weight_scale: torch.Tensor,
    layer_name: str,
    use_host_table: bool,
    embedding_dim: int,
) -> None:
    if input_ids.numel() == 0:
        return
    # Resolve the table pointer here, inside the opaque op, so that neither
    # torch.compile nor a serialized AOT artifact ever sees the address.
    table = get_forward_context().no_compile_layers[layer_name]
    if use_host_table:
        device_index = (
            torch.accelerator.current_device_index()
            if input_ids.device.index is None
            else input_ids.device.index
        )
        weight_ptr = table._accelerator_weight_ptrs[device_index]
    else:
        weight_ptr = table._device_table_ptr
    block_d = triton.next_power_of_2(embedding_dim)
    _gather_ple_fp8_from_pinned_kernel[(input_ids.numel(),)](
        weight_ptr,
        input_ids,
        weight_scale,
        output,
        embedding_dim=embedding_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )


def qwen4_exp_ple_pinned_gather_fake(
    input_ids: torch.Tensor,
    output: torch.Tensor,
    weight_scale: torch.Tensor,
    layer_name: str,
    use_host_table: bool,
    embedding_dim: int,
) -> None:
    return


def qwen4_exp_ple_pinned_gather_raw(
    input_ids: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    use_host_table: bool,
    embedding_dim: int,
) -> None:
    if input_ids.numel() == 0:
        return
    storage_dtype = _TRITON_STORAGE_DTYPES.get(output.dtype)
    if storage_dtype is None:
        raise NotImplementedError(
            f"Qwen4Exp pinned-host PLE raw gather does not support {output.dtype}"
        )
    # Same contract as qwen4_exp_ple_pinned_gather: the table pointer is
    # resolved here, inside the opaque op, never traced into a graph.
    table = get_forward_context().no_compile_layers[layer_name]
    if use_host_table:
        device_index = (
            torch.accelerator.current_device_index()
            if input_ids.device.index is None
            else input_ids.device.index
        )
        weight_ptr = table._accelerator_weight_ptrs[device_index]
    else:
        weight_ptr = table._device_table_ptr
    block_d = triton.next_power_of_2(embedding_dim)
    _gather_ple_raw_from_pinned_kernel[(input_ids.numel(),)](
        weight_ptr,
        input_ids,
        output,
        embedding_dim=embedding_dim,
        BLOCK_D=block_d,
        STORAGE_DTYPE=getattr(tl, storage_dtype),
        num_warps=4,
    )


def qwen4_exp_ple_pinned_gather_raw_fake(
    input_ids: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
    use_host_table: bool,
    embedding_dim: int,
) -> None:
    return


def qwen4_exp_ple_fp8_bytes_dequant(
    input_bytes: torch.Tensor,
    weight_scale: torch.Tensor,
    output: torch.Tensor,
) -> None:
    if input_bytes.dtype != torch.uint8:
        raise TypeError(
            f"Qwen4Exp PLE byte dequant expects uint8 input, got {input_bytes.dtype}"
        )
    if input_bytes.numel() == 0:
        return
    block = 1024
    _dequantize_ple_fp8_bytes_kernel[(triton.cdiv(input_bytes.numel(), block),)](
        input_bytes,
        weight_scale,
        output,
        input_bytes.numel(),
        BLOCK=block,
        num_warps=4,
    )


def qwen4_exp_ple_fp8_bytes_dequant_fake(
    input_bytes: torch.Tensor,
    weight_scale: torch.Tensor,
    output: torch.Tensor,
) -> None:
    return


direct_register_custom_op(
    op_name="qwen4_exp_compute_ple_ngram_ids",
    op_func=qwen4_exp_compute_ple_ngram_ids,
    mutates_args=["output"],
    fake_impl=qwen4_exp_compute_ple_ngram_ids_fake,
)


direct_register_custom_op(
    op_name="qwen4_exp_ple_pinned_gather",
    op_func=qwen4_exp_ple_pinned_gather,
    mutates_args=["output"],
    fake_impl=qwen4_exp_ple_pinned_gather_fake,
)


direct_register_custom_op(
    op_name="qwen4_exp_ple_pinned_gather_raw",
    op_func=qwen4_exp_ple_pinned_gather_raw,
    mutates_args=["output"],
    fake_impl=qwen4_exp_ple_pinned_gather_raw_fake,
)


direct_register_custom_op(
    op_name="qwen4_exp_ple_fp8_bytes_dequant",
    op_func=qwen4_exp_ple_fp8_bytes_dequant,
    mutates_args=["output"],
    fake_impl=qwen4_exp_ple_fp8_bytes_dequant_fake,
)


_PLE_PREFETCH_MAX_TOKENS = 64


def _ple_prefetch_storage(table: object) -> str | None:
    """Row format the async pinned-host prefetch can gather from ``table``.

    "fp8": E4M3 bytes with the global checkpoint scale. "raw": unquantized
    FP16 rows, emitted as stored. None for everything else, so the prefetch
    declines and the synchronous lookup runs: a packed GGUF table subclasses
    the pinned-host embedding but holds codebook bytes and no storage flag,
    and an unquantized BF16/FP32 table is not what the FP16 prefetch buffer
    carries. A table has to state its storage; it is never inferred from a
    missing scale.
    """
    if not isinstance(table, Qwen4ExpPinnedHostEmbedding):
        return None
    is_fp8 = getattr(table, "_is_fp8_storage", None)
    scale = getattr(table, "weight_scale", None)
    if (
        is_fp8 is True
        and scale is not None
        and table._meta_weight_dtype == torch.float8_e4m3fn
    ):
        return "fp8"
    if (
        is_fp8 is False
        and scale is None
        and table._meta_weight_dtype == torch.float16
        and table._output_dtype == torch.float16
    ):
        return "raw"
    return None


def _ple_prefetch_admission(table: object) -> str | None:
    """Storage of a table the async prefetch may gather now, else None.

    Besides a storage a prefetch gather reads, the whole table has to sit in
    pinned host memory (no device rows, no disk tier) and emit FP16.
    """
    storage = _ple_prefetch_storage(table)
    if (
        storage is None
        or not isinstance(table, Qwen4ExpPinnedHostEmbedding)
        or table._disk_rows != 0
        or table._host_rows == 0
        or table._device_rows != 0
        or table._output_dtype != torch.float16
    ):
        return None
    return storage


def _ple_prefetch_gather_rows(
    storage: str,
    table: Qwen4ExpPinnedHostEmbedding,
    host_ptr: int,
    flat_ids: torch.Tensor,
    flat_mask: torch.Tensor | None,
    out_flat: torch.Tensor,
) -> bool:
    """Gather the prefetched rows with the kernel for the table's storage.

    Returns True when the gather already zeroed the rows other ranks own.
    """
    if storage == "raw":
        # The synchronous lookup's own gather (_gather_rows): same function,
        # kernel and constants, so these are the rows it would have returned.
        qwen4_exp_ple_pinned_gather_raw(
            flat_ids, out_flat, table.layer_name, True, table.embedding_dim
        )
        return False
    if storage != "fp8":
        raise NotImplementedError(
            f"Qwen4Exp PLE prefetch has no gather for {storage!r} storage"
        )
    if (
        hasattr(torch.ops._C, "qwen38_ple_gather_pinned_fp8_sm70_out")
        and table.embedding_dim % 16 == 0
        and 128 % (table.embedding_dim // 16) == 0
        and int(host_ptr) % 16 == 0
    ):
        torch.ops._C.qwen38_ple_gather_pinned_fp8_sm70_out(
            int(host_ptr),
            flat_ids,
            flat_mask,
            table.weight_scale,
            out_flat,
        )
        return True
    block_d = triton.next_power_of_2(table.embedding_dim)
    _gather_ple_fp8_from_pinned_kernel[(flat_ids.numel(),)](
        host_ptr,
        flat_ids,
        table.weight_scale,
        out_flat,
        embedding_dim=table.embedding_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return False


def _ensure_ple_prefetch_state(
    layer: Qwen4ExpPLELayer, device: torch.device, emb_dim: int, dtype: torch.dtype
):
    state = getattr(layer, "_sm70_ple_prefetch_state", None)
    if state is None or state["device"] != device:
        state = {
            "device": device,
            "stream": torch.cuda.Stream(device=device),
            "ev_start": torch.cuda.Event(),
            "ev_done": torch.cuda.Event(),
            "buf": torch.empty(
                (_PLE_PREFETCH_MAX_TOKENS, emb_dim), dtype=dtype, device=device
            ),
            "active": False,
            "owner": None,
        }
        layer._sm70_ple_prefetch_state = state
    return state


def _ple_prefetch_splits_across_graphs(forward_context: ForwardContext) -> bool:
    """Whether the prefetch start and finish ops land in different CUDA graphs.

    Layer 0 runs between the two ops and holds graph-splitting ops (its
    attention), so a PIECEWISE forward captures and replays them in separate
    graphs with eager ops in between. Work the start op forked onto the
    auxiliary stream would still be unjoined when its graph's capture ends
    (cudaErrorStreamCaptureUnjoined), and the n-gram IDs it computes depend
    on the request layout, which such a graph is not keyed by. An eager
    forward and a FULL graph, which is captured around the whole forward with
    NONE or FULL in the context, keep both ops in one stream context.
    """
    return forward_context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE


def _ple_prefetch_pending(layer: object) -> dict | None:
    """State of a prefetch the current forward started and has not consumed.

    Anything else is dropped: a flag another forward left behind (it never
    reached its finish op), and any flag in a PIECEWISE forward, where the
    start op forks nothing and its body does not run on replay to clear one.
    """
    state = getattr(layer, "_sm70_ple_prefetch_state", None)
    if state is None or not state.get("active", False):
        return None
    forward_context = get_forward_context()
    owned = state.get("owner") is forward_context
    if not owned or _ple_prefetch_splits_across_graphs(forward_context):
        state["active"] = False
        state["owner"] = None
        return None
    return state


def qwen4_exp_ple_prefetch_start(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """Overlap pinned-host PLE PCIe gather on an aux CUDA stream with Layer 0."""
    token = input_ids.new_empty((1,), dtype=torch.uint8)
    forward_context = get_forward_context()
    layer = forward_context.no_compile_layers[layer_name]
    state = getattr(layer, "_sm70_ple_prefetch_state", None)
    if state is not None:
        state["active"] = False
        state["owner"] = None
    if _ple_prefetch_splits_across_graphs(forward_context):
        logger.info_once(
            "SM70 Layer-0/Layer-1 async PLE prefetch is not used in PIECEWISE "
            "CUDA graphs; they take the synchronous lookup."
        )
        return token
    ids_1d = input_ids.reshape(-1)
    m = int(ids_1d.shape[0])
    if (
        not (1 <= m <= _PLE_PREFETCH_MAX_TOKENS)
        or not ids_1d.is_cuda
        or is_offload_process()
        or layer._sm70_hcx_diagnostics
        or not current_platform.is_device_capability((7, 0))
    ):
        return token
    ple_emb = layer.ple_embedding
    table = getattr(ple_emb, "ngram_embedding", None)
    storage = _ple_prefetch_admission(table)
    if storage is None or not isinstance(table, Qwen4ExpPinnedHostEmbedding):
        return token
    # Skip if offload worker owns this forward (non-decode-graph prefill or cascade).
    if getattr(ple_emb, "_is_cpu_offloaded", False):
        from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics

        if not (
            (ple_policy().hybrid or getattr(ple_emb, "_pinned_decode", False))
            and use_sm70_decode_graph_semantics()
            and not getattr(ple_emb, "_cascade", False)
        ):
            return token
    device = ids_1d.device
    device_index = (
        torch.accelerator.current_device_index()
        if device.index is None
        else device.index
    )
    host_ptr = table._accelerator_weight_ptrs.get(device_index)
    if host_ptr is None:
        table.get_accelerator_weight(device)
        host_ptr = table._accelerator_weight_ptrs.get(device_index)
    if host_ptr is None:
        return token

    state = _ensure_ple_prefetch_state(
        layer, device, ple_emb.embedding_dim, table._output_dtype
    )
    cur_stream = torch.cuda.current_stream(device)
    aux_stream = state["stream"]
    state["ev_start"].record(cur_stream)
    out_slice = state["buf"][:m]
    with torch.cuda.stream(aux_stream):
        aux_stream.wait_event(state["ev_start"])
        ngram_ids = ple_emb.compute_ngram_ids(ids_1d, query_start_loc, ngram_context)
        input_mask = None
        masked_input = ngram_ids
        if table.tp_size > 1:
            masked_input, input_mask = get_masked_input_and_mask(
                ngram_ids,
                table.shard_indices.org_vocab_start_index,
                table.shard_indices.org_vocab_end_index,
                table.shard_indices.num_org_vocab_padding,
                table.shard_indices.added_vocab_start_index,
                table.shard_indices.added_vocab_end_index,
            )
        flat_ids = masked_input.long().reshape(-1).contiguous()
        out_flat = out_slice.view(-1, table.embedding_dim)
        flat_mask = (
            input_mask.reshape(-1).contiguous() if input_mask is not None else None
        )
        masked = _ple_prefetch_gather_rows(
            storage, table, host_ptr, flat_ids, flat_mask, out_flat
        )
        if input_mask is not None and not masked:
            out_slice.view(m, ple_emb.ngram_heads, table.embedding_dim).masked_fill_(
                input_mask.unsqueeze(-1), 0
            )
        state["ev_done"].record(aux_stream)
    state["active"] = True
    state["owner"] = forward_context
    logger.info_once(
        "SM70 Layer-0/Layer-1 async PLE pinned-host gather overlap enabled (%s rows).",
        storage,
    )
    return token


def qwen4_exp_ple_prefetch_start_fake(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    del query_start_loc, ngram_context, layer_name
    return input_ids.new_empty((1,), dtype=torch.uint8)


def qwen4_exp_ple_prefetch_finish(
    prefetch_token: torch.Tensor,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    ngram_ids: torch.Tensor,
    layer_name: str,
    embedding_dim: int,
) -> torch.Tensor:
    del prefetch_token, embedding_dim
    layer = get_forward_context().no_compile_layers[layer_name]
    state = _ple_prefetch_pending(layer)
    if state is not None:
        state["active"] = False
        state["owner"] = None
        m = int(input_ids.reshape(-1).shape[0])
        torch.cuda.current_stream(hidden_states.device).wait_event(state["ev_done"])
        out_slice = state["buf"][:m]
        table = layer.ple_embedding.ngram_embedding
        if table.tp_size > 1:
            return tensor_model_parallel_all_reduce(out_slice)
        return out_slice.clone()
    # ngram_ids were filled by the splitting op in front of this one, so a
    # graph that captures this lookup holds nothing of the request layout.
    return layer.ple_embedding(
        hidden_states,
        input_ids,
        query_start_loc,
        ngram_context,
        ngram_ids=ngram_ids,
    )


def qwen4_exp_ple_prefetch_finish_fake(
    prefetch_token: torch.Tensor,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    ngram_ids: torch.Tensor,
    layer_name: str,
    embedding_dim: int,
) -> torch.Tensor:
    del prefetch_token, query_start_loc, ngram_context, ngram_ids, layer_name
    return hidden_states.new_empty(
        (input_ids.reshape(-1).shape[0], embedding_dim),
        dtype=hidden_states.dtype,
    )


direct_register_custom_op(
    op_name="qwen4_exp_ple_prefetch_start",
    op_func=qwen4_exp_ple_prefetch_start,
    fake_impl=qwen4_exp_ple_prefetch_start_fake,
)


direct_register_custom_op(
    op_name="qwen4_exp_ple_prefetch_finish",
    op_func=qwen4_exp_ple_prefetch_finish,
    fake_impl=qwen4_exp_ple_prefetch_finish_fake,
)


direct_register_custom_op(
    op_name="qwen4_exp_ple_short_conv",
    op_func=qwen4_exp_ple_short_conv,
    mutates_args=["output"],
    fake_impl=qwen4_exp_ple_short_conv_fake,
)


__all__ = [
    "Qwen4ExpNGramEmbedding",
    "Qwen4ExpPLEGroupedNorm",
    "Qwen4ExpPLELayer",
]

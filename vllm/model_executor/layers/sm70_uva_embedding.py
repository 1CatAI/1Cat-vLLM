# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 CUDA UVA zero-copy pinned-host embedding offload.

On tight-VRAM SM70 deployments (e.g. 2x16 GB V100 running 27B + MTP4),
``VocabParallelEmbedding`` holds ~1.18 GiB/GPU of FP16 weights solely for a
sparse row lookup (1-5 rows per decode step = 10-50 KB). Moving this table into
CUDA UVA-mapped pinned host memory frees the entire GPU weight footprint while
keeping the lookup 100% GPU-driven, bit-exact FP16, torch.compile / AOT-safe,
and CUDA-Graph capture/replay safe (~12 us per 5-token MTP4 step on V100).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch
from torch.nn.parameter import Parameter

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_TIGHT_VRAM_THRESHOLD_BYTES = 18 << 30
_MIN_AUTO_OFFLOAD_BYTES = 256 << 20
_MIN_HOST_RAM_HEADROOM_BYTES = 2 << 30
_CUDART: ctypes.CDLL | None = None


def _get_cudart() -> ctypes.CDLL | None:
    global _CUDART
    if _CUDART is None:
        try:
            _CUDART = ctypes.CDLL("libcudart.so")
        except OSError:
            return None
    return _CUDART


def _available_host_ram_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except OSError:
        pass
    return None


@triton.jit
def _sm70_uva_embedding_kernel(
    Ids,
    HostWeightPtrBuf,
    Out,
    VocabRows,
    Hidden: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, Block)
    mask = col < Hidden
    tok = tl.load(Ids + row).to(tl.int64)
    in_range = (tok >= 0) & (tok < VocabRows)
    safe_tok = tl.where(in_range, tok, 0)
    # Load the UVA-mapped host pointer from a 1-element GPU buffer so
    # torch.compile / AOT artifacts never bake a process-specific raw address.
    w_ptr = tl.load(HostWeightPtrBuf).to(tl.pointer_type(tl.float16))
    val = tl.load(w_ptr + safe_tok * Hidden + col, mask & in_range, 0.0)
    tl.store(Out + row.to(tl.int64) * Hidden + col, val, mask)


def _sm70_uva_embedding_impl(
    input_ids: torch.Tensor,
    host_weight_ptr_gpu: torch.Tensor,
    vocab_rows: int,
    hidden_size: int,
) -> torch.Tensor:
    orig_shape = input_ids.shape
    flat_ids = input_ids.reshape(-1).contiguous()
    num_tokens = flat_ids.numel()
    out = torch.empty(
        (num_tokens, hidden_size), dtype=torch.float16, device=input_ids.device
    )
    if num_tokens > 0:
        block = max(128, triton.next_power_of_2(hidden_size))
        _sm70_uva_embedding_kernel[(num_tokens,)](
            flat_ids,
            host_weight_ptr_gpu,
            out,
            vocab_rows,
            hidden_size,
            block,
            num_warps=8,
        )
    return out.view(*orig_shape, hidden_size)


def _sm70_uva_embedding_fake(
    input_ids: torch.Tensor,
    host_weight_ptr_gpu: torch.Tensor,
    vocab_rows: int,
    hidden_size: int,
) -> torch.Tensor:
    return torch.empty(
        (*input_ids.shape, hidden_size), dtype=torch.float16, device=input_ids.device
    )


direct_register_custom_op(
    op_name="sm70_uva_embedding",
    op_func=_sm70_uva_embedding_impl,
    fake_impl=_sm70_uva_embedding_fake,
)


def _uva_embed_offload_requested(device: torch.device, weight_bytes: int) -> bool:
    raw = os.environ.get("VLLM_SM70_UVA_EMBED_OFFLOAD", "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    if weight_bytes < _MIN_AUTO_OFFLOAD_BYTES:
        return False
    from vllm.runtime_resources import get_device_gpu_memory_budget_bytes

    dev_idx = device.index or 0
    budget = get_device_gpu_memory_budget_bytes(dev_idx)
    if isinstance(budget, int) and budget > 0:
        return budget <= _TIGHT_VRAM_THRESHOLD_BYTES
    try:
        return (
            torch.cuda.get_device_properties(device).total_memory
            <= _TIGHT_VRAM_THRESHOLD_BYTES
        )
    except Exception:
        return False


def _is_tied_word_embeddings(device: torch.device) -> bool:
    from vllm.config import get_current_vllm_config_or_none
    from vllm.runtime_resources import get_device_tie_word_embeddings

    cfg = get_current_vllm_config_or_none()
    if cfg is not None:
        model_cfg = getattr(cfg, "model_config", None)
        text_cfg = getattr(model_cfg, "hf_text_config", None)
        if text_cfg is not None:
            return bool(getattr(text_cfg, "tie_word_embeddings", False))
    tied = get_device_tie_word_embeddings(device.index or 0)
    # Fail closed (treat as tied) if unknown, so we never offload a shared lm_head.
    return True if tied is None else bool(tied)


def maybe_offload_sm70_uva_embedding(layer: torch.nn.Module) -> bool:
    """Offload a large non-tied SM70 FP16 embed_tokens shard to UVA pinned RAM."""
    if getattr(layer, "_sm70_uva_host_weight_ptr_gpu", None) is not None:
        return True
    # Never touch ParallelLMHead or non-embed_tokens modules.
    if layer.__class__.__name__ == "ParallelLMHead":
        return False
    prefix = getattr(layer, "prefix", "") or ""
    if prefix.rsplit(".", 1)[-1] != "embed_tokens":
        return False
    weight = getattr(layer, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.float16
        or weight.numel() == 0
    ):
        return False
    device = weight.device
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability(70, device_id=device.index)
    ):
        return False
    if _is_tied_word_embeddings(device):
        return False
    weight_bytes = weight.numel() * weight.element_size()
    if not _uva_embed_offload_requested(device, weight_bytes):
        return False

    avail_ram = _available_host_ram_bytes()
    if avail_ram is not None and avail_ram < (
        2 * weight_bytes + _MIN_HOST_RAM_HEADROOM_BYTES
    ):
        logger.warning_once(
            "Skipping SM70 UVA embed_tokens offload (need %.1f MiB headroom, "
            "host MemAvailable=%.1f MiB).",
            (2 * weight_bytes + _MIN_HOST_RAM_HEADROOM_BYTES) / (1024 * 1024),
            avail_ram / (1024 * 1024),
        )
        return False

    cudart = _get_cudart()
    if cudart is None:
        return False

    rows, hidden = int(weight.shape[0]), int(weight.shape[1])
    try:
        host_weight = torch.empty((rows, hidden), dtype=torch.float16, pin_memory=True)
        host_weight.copy_(weight.detach(), non_blocking=False)
        dev_ptr = ctypes.c_void_p()
        err = cudart.cudaHostGetDevicePointer(
            ctypes.byref(dev_ptr), ctypes.c_void_p(host_weight.data_ptr()), 0
        )
        if err != 0 or not dev_ptr.value:
            logger.warning_once(
                "SM70 UVA embed_tokens offload unavailable "
                "(cudaHostGetDevicePointer err=%d); keeping weight on GPU.",
                int(err),
            )
            del host_weight
            return False
    except Exception as exc:
        logger.warning_once(
            "SM70 UVA embed_tokens offload failed (%s); keeping weight on GPU.", exc
        )
        return False

    ptr_gpu = torch.tensor([int(dev_ptr.value)], dtype=torch.int64, device=device)
    layer._sm70_uva_host_weight_cpu = host_weight
    layer._sm70_uva_vocab_rows = rows
    layer._sm70_uva_hidden_size = hidden
    layer.register_buffer("_sm70_uva_host_weight_ptr_gpu", ptr_gpu, persistent=False)
    # Replace the GPU weight with a 0-row stub preserving device & dtype metadata,
    # then flush the caching allocator so KV cache sizing immediately reclaims it.
    layer.weight = Parameter(
        torch.empty((0, hidden), dtype=torch.float16, device=device),
        requires_grad=False,
    )
    del weight
    torch.cuda.empty_cache()
    logger.info_once(
        "SM70 UVA zero-copy embed_tokens offload enabled for %s: "
        "moved [%d, %d] FP16 (%.1f MiB/GPU) to pinned host memory "
        "(CUDA-graph safe, 0 MiB GPU VRAM).",
        prefix or "embed_tokens",
        rows,
        hidden,
        weight_bytes / (1024 * 1024),
    )
    return True

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact FP16 storage for the small DFlash2 verifier's dense projections."""


import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# For M > 32, dispatch resident FP16 DFlash2 projections to cuBLAS instead of
# the custom M=9..64 WMMA kernel (3-8x faster on SM70 with zero extra VRAM;
# below 32 rows the custom M8/WMMA path remains faster).
_DFLASH2_FP16_CUBLAS_MIN_ROWS = 32


def dflash2_fp16_m8_cublas_route(
    output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    """Run the FP16 projection on cuBLAS instead of the custom WMMA kernel.

    Returns True when the cuBLAS route ran.  The caller must have verified
    that the weight is a resident, contiguous FP16 matrix; the arithmetic is
    the same product, only the accumulation order differs.
    """
    if x.shape[0] <= _DFLASH2_FP16_CUBLAS_MIN_ROWS:
        return False
    if (
        weight.dtype != torch.float16
        or weight.ndim != 2
        or not weight.is_contiguous()
        or not weight.is_cuda
        or x.dtype != torch.float16
        or x.ndim != 2
        or not x.is_contiguous()
        or weight.shape[1] != x.shape[1]
        or weight.shape[0] != output.shape[1]
    ):
        return False
    torch.mm(x, weight.t(), out=output)
    return True

# Each geometry was measured at M8 with unchanged loaded FP16 weight shards.
_GEOMETRY = {
    # Qwen3.8-27B DFlash2 (H=5120)
    (256, 5120): (8, 16),
    (1280, 5120): (16, 16),
    (1536, 5120): (32, 16),
    (5120, 1024): (32, 8),
    (8704, 5120): (32, 16),
    (5120, 4352): (32, 8),
    # Qwen4-35B-A3B DFlash2 (H=2048)
    (256, 2048): (8, 8),
    (512, 2048): (8, 8),
    (512, 10240): (8, 16),
    (768, 2048): (32, 16),
    (1280, 2048): (8, 8),
    (2048, 512): (32, 8),
    (2048, 2048): (32, 16),
    (3072, 2048): (32, 16),
    (2048, 1536): (32, 8),
}


def pack_dflash2_fp16_m8_weight(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, int]] | None:
    if (
        weight.ndim != 2
        or weight.dtype != torch.float16
        or not weight.is_cuda
        or not weight.is_contiguous()
        or not current_platform.is_device_capability(70, device_id=weight.device.index)
    ):
        return None
    geometry = _GEOMETRY.get(tuple(weight.shape))
    if geometry is None:
        return None
    tile, _ = geometry
    n, k = weight.shape
    slots = torch.arange(tile, device=weight.device)
    if tile == 32:
        columns = (slots & 3) | ((slots & 12) << 1) | ((slots & 16) >> 2)
    elif tile == 16:
        columns = (slots & 3) | ((slots & 4) << 1) | ((slots & 8) >> 1)
    else:
        columns = slots
    packed = (
        weight.view(n // tile, tile, k // 16, 16)
        .permute(0, 2, 1, 3)
        .index_select(2, columns)
        .contiguous()
    )
    return packed, geometry


def prepare_dflash2_fp16_m8(layer: torch.nn.Module) -> bool:
    if not getattr(layer, "_sm70_dflash2_fp16_m8", False):
        return False
    if envs.VLLM_BATCH_INVARIANT:
        return False
    if not hasattr(torch.ops._C, "sm70_dflash2_fp16_dispatch_out"):
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    conv_meta = getattr(layer, "_sm70_dflash2_conv_prepare_meta", None)
    if (
        conv_meta is not None
        and hasattr(torch.ops._C, "sm70_dflash2_conv_prepare_dispatch_out")
        and layer.weight.ndim == 2
        and layer.weight.dtype == torch.float16
        and layer.weight.is_cuda
        and layer.weight.is_contiguous()
        and tuple(layer.weight.shape) in {(512, 2048), (1280, 5120)}
    ):
        taps, num_groups, group_size = conv_meta
        n, k = layer.weight.shape
        if (
            taps == 2
            and group_size == 16
            and n == 2 * taps * num_groups
            and k == num_groups * group_size
        ):
            w_perm = (
                layer.weight.view(2, taps, num_groups, k)
                .permute(2, 0, 1, 3)
                .reshape(n, k)
                .contiguous()
            )
            packed_info = pack_dflash2_fp16_m8_weight(w_perm)
            if packed_info is not None:
                packed_perm, geometry = packed_info
                tile, warps = geometry
                layer.register_buffer(
                    "_sm70_dflash2_conv_prepare_packed", packed_perm, persistent=False
                )
                layer._sm70_dflash2_fp16_geometry = geometry
                logger.info_once(
                    "SM70 DFlash2 fused conv-prepare FP16 M8 layout prepared: "
                    "N%d/K%d, tile=%d, warps=%d.",
                    n,
                    k,
                    tile,
                    warps,
                )
                return True
    packed_info = pack_dflash2_fp16_m8_weight(layer.weight)
    if packed_info is None:
        return False
    packed, geometry = packed_info
    n, k = layer.weight.shape
    tile, warps = geometry
    # Retain the original matrix for prefill, batched drafting, and context KV.
    layer.register_buffer("_sm70_dflash2_fp16_packed", packed, persistent=False)
    layer._sm70_dflash2_fp16_geometry = geometry
    logger.info_once(
        "SM70 DFlash2 FP16 M8 layout prepared: N%d/K%d, tile=%d, warps=%d.",
        n,
        k,
        tile,
        warps,
    )
    return True


def apply_dflash2_fp16_m8(
    layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | None:
    packed = getattr(layer, "_sm70_dflash2_fp16_packed", None)
    if (
        packed is None
        # A later preparation stage may select a quantized weight layout.
        or layer.weight.dtype != torch.float16
        or bias is not None
        or envs.VLLM_BATCH_INVARIANT
        or x.ndim != 2
        or x.shape[1] != layer.weight.shape[1]
        or x.dtype != torch.float16
        or not x.is_contiguous()
    ):
        return None
    if not torch.compiler.is_compiling() and not (1 <= x.shape[0] <= 64):
        return None
    output = x.new_empty((x.shape[0], layer.weight.shape[0]))
    if dflash2_fp16_m8_cublas_route(output, x, layer.weight):
        return output
    tile, warps = layer._sm70_dflash2_fp16_geometry
    torch.ops._C.sm70_dflash2_fp16_dispatch_out(
        output, x, packed, layer.weight, tile, warps
    )
    return output


if hasattr(torch.ops._C, "sm70_dflash2_fp16_m8_out"):

    @torch.library.register_fake("_C::sm70_dflash2_fp16_m8_out")
    def _fake(output, input, packed, tile, warps) -> None:
        return None


if hasattr(torch.ops._C, "sm70_dflash2_fp16_dispatch_out"):

    @torch.library.register_fake("_C::sm70_dflash2_fp16_dispatch_out")
    def _fake_dispatch(output, input, packed, weight, tile, warps) -> None:
        return None


if hasattr(torch.ops._C, "sm70_dflash2_conv_prepare_dispatch_out"):

    @torch.library.register_fake("_C::sm70_dflash2_conv_prepare_dispatch_out")
    def _fake_conv_prepare_dispatch(
        conv_out,
        coeff_side1,
        input,
        packed_perm,
        weight,
        base_s0,
        block_size,
        num_groups,
        group_size,
        taps,
        tile,
        warps,
        output_scale,
    ) -> None:
        return None


if hasattr(torch.ops._C, "sm70_dflash2_selector_prep_sharded_out"):

    @torch.library.register_fake("_C::sm70_dflash2_selector_prep_sharded_out")
    def _fake_selector_prep_sharded(
        hidden_out,
        lookup_out,
        hidden_in,
        packed_weight,
        weight,
        pred_table,
        succ_table,
        candidate_ids,
        anchor_ids,
        vocab_size,
        sharded_start,
    ) -> None:
        return None


if hasattr(torch.ops._C, "sm70_dflash2_score_edges_out"):

    @torch.library.register_fake("_C::sm70_dflash2_score_edges_out")
    def _fake_score_edges(
        scores_out,
        hidden,
        unary_logits,
        lookup_reduced,
        pred_table,
        succ_table,
        candidate_ids,
        anchor_ids,
        vocab_size,
    ) -> None:
        return None


if hasattr(torch.ops._C, "sm70_dflash2_context_kv_post_out"):

    @torch.library.register_fake("_C::sm70_dflash2_context_kv_post_out")
    def _fake_context_kv_post(
        all_k_out,
        all_v_out,
        all_kv_flat,
        k_norm_weight,
        positions,
        cos_sin,
        eps,
    ) -> None:
        return None


if hasattr(torch.ops._C, "sm70_dflash2_store_context_kv_out"):

    @torch.library.register_fake("_C::sm70_dflash2_store_context_kv_out")
    def _fake_store_context_kv(
        all_k,
        all_v,
        kv_caches,
        slot_mappings,
    ) -> None:
        return None


if hasattr(torch.ops._C, "sm70_dflash2_fp16_wmma_scaled_out"):

    @torch.library.register_fake("_C::sm70_dflash2_fp16_wmma_scaled_out")
    def _fake_wmma_scaled(output, input, weight, inv_input_scale) -> None:
        return None

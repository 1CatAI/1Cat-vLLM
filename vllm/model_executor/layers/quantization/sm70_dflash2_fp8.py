# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Channel-FP8 M8 projection route for the SM70 DFlash2 decoder.

Only the four large decoder projections are quantized. The decoder sees eight
query rows per drafting request, so batches of up to four requests (M=8..32 in
steps of eight) use the same FP8 weights a single request does. The existing
FP16 matrices remain available for context preparation and other row counts.
The FP8 layout replaces the FP16 M8 packing. Norms and the LM head are outside
this route.
"""

import torch

import vllm.envs as envs
from vllm import _sm70_ops as ops
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_SHAPES = {
    # Qwen3.8-27B DFlash2 (H=5120)
    (1536, 5120): 16,
    (5120, 1024): 16,
    (8704, 5120): 8,
    (5120, 4352): 16,
    (3072, 5120): 16,
    (5120, 2048): 16,
    (17408, 5120): 8,
    (5120, 8704): 16,
    # Qwen4-35B-A3B DFlash2 (H=2048, I=6144, 16Q/2KV, head_dim=128)
    (768, 2048): 16,
    (2048, 512): 16,
    (3072, 2048): 16,
    (2048, 1536): 16,
    (1280, 2048): 16,
    (2048, 1024): 16,
    (6144, 2048): 16,
    (2048, 3072): 16,
}


def _fp8_rows(rows: int) -> bool:
    return 0 < rows <= 64 and rows % 8 == 0


def _dispatch(
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    split: int,
) -> torch.Tensor:
    rows = x.shape[0]
    output = x.new_empty((rows, weight.shape[0]))
    if _fp8_rows(rows):
        if (
            rows > 32
            and x.shape[1] >= 256
            and x.shape[1] % 256 == 0
            and weight.shape[0] % 32 == 0
            and hasattr(torch.ops._C, "sm70_qpn8_m64_gemm_out")
        ):
            torch.ops._C.sm70_qpn8_m64_gemm_out(output, x, codes, scales)
            return output
        # M=17..32 native two-phase requires multiples of 8 (or split 12/16);
        # chunk non-multiple-of-8 M>16 into <=16 rows which support any M=1..16.
        step = 32 if (rows % 8 == 0) else 16
        for start in range(0, rows, step):
            end = min(start + step, rows)
            chunk_rows = end - start
            chunk_split = 16 if (chunk_rows > 16 and split < 12) else split
            nacc = 1 if chunk_rows <= 8 else 2
            ops.fp8_qpn8_gemm_sm70_out(
                output[start:end],
                x[start:end],
                codes,
                scales,
                chunk_split,
                nacc,
                True,
                False,
            )
    else:
        # This is the same mm_out used by the old FP16 M8 dispatch fallback.
        torch.mm(x, weight.t(), out=output)
    return output


def _dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    split: int,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="sm70_dflash2_fp8_m8_dispatch",
    op_func=_dispatch,
    fake_impl=_dispatch_fake,
)


@torch.no_grad()
def prepare_dflash2_fp8_m8(layer: torch.nn.Module) -> bool:
    if getattr(layer, "_sm70_dflash2_fp8_codes", None) is not None:
        return True
    if (
        not getattr(layer, "_sm70_dflash2_fp8_m8", False)
        or envs.VLLM_BATCH_INVARIANT
        or getattr(layer, "bias", None) is not None
    ):
        return False
    weight = layer.weight
    if (
        weight.dtype != torch.float16
        or not weight.is_cuda
        or weight.ndim != 2
        or not weight.is_contiguous()
        or not current_platform.is_device_capability(70, device_id=weight.device.index)
        or not hasattr(torch.ops._C, "fp8_qpn8_prepare_sm70")
        or not hasattr(torch.ops._C, "fp8_qpn8_gemm_sm70_out")
    ):
        return False
    split = _SHAPES.get(tuple(weight.shape))
    if split is None:
        return False
    dense = weight.float()
    scales = dense.abs().amax(1, keepdim=True) / 448.0
    # Zero channels retain exact zero codes. Keep the smallest nonzero FP16
    # scale representable by the QPN8 channel-scale storage.
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    scales = scales.clamp_min(2.0**-24)
    quantized = (dense / scales).to(torch.float8_e4m3fn)
    codes, packed_scales = ops.fp8_qpn8_prepare_sm70(quantized, scales)
    layer.register_buffer("_sm70_dflash2_fp8_codes", codes, persistent=False)
    layer.register_buffer("_sm70_dflash2_fp8_scales", packed_scales, persistent=False)
    layer._sm70_dflash2_fp8_split = split
    try:
        from vllm.model_executor.models.qwen3_dflash import (
            _get_lossless_scaled_fp8_scales,
        )

        _get_lossless_scaled_fp8_scales(layer._sm70_dflash2_fp8_scales, 256.0)
    except Exception:
        pass
    logger.info_once("SM70 DFlash2 channel-FP8 M8 decoder projections prepared.")
    return True


def apply_dflash2_fp8_m8(
    layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | None:
    codes = getattr(layer, "_sm70_dflash2_fp8_codes", None)
    if (
        codes is None
        or bias is not None
        or envs.VLLM_BATCH_INVARIANT
        or getattr(layer, "_sm70_f16_prepared", False)
        or x.ndim != 2
        or x.dtype != torch.float16
        or x.shape[1] != layer.weight.shape[1]
        or not x.is_contiguous()
    ):
        return None
    if not torch.compiler.is_compiling() and not _fp8_rows(x.shape[0]):
        return None
    return torch.ops.vllm.sm70_dflash2_fp8_m8_dispatch(
        x,
        layer.weight,
        codes,
        layer._sm70_dflash2_fp8_scales,
        layer._sm70_dflash2_fp8_split,
    )

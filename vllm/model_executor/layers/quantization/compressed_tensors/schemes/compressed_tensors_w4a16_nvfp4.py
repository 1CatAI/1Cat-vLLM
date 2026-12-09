# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable

import torch
from torch.nn.parameter import Parameter

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import try_prepare_sm70_qpn2_linear
from vllm.model_executor.layers.quantization import sm70_turbomind as sm70_tm
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsScheme,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_fp4_layer_for_marlin,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)

__all__ = ["CompressedTensorsW4A16Fp4"]

logger = init_logger(__name__)


class CompressedTensorsW4A16Fp4(CompressedTensorsScheme):
    def __init__(self):
        self.group_size = 16
        self.qpn2_kernel = None

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition

        # Weight
        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_packed", weight)

        # Global Weight Scale
        weight_global_scale = PerTensorScaleParameter(
            data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_global_scale", weight_global_scale)

        # Per Group Weight Scale
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // self.group_size,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Process parameters for marlin repacking

        # Rename weight_packed to weight that marlin expects
        layer.weight = Parameter(layer.weight_packed.data, requires_grad=False)
        del layer.weight_packed
        # ct stores the inverse of what is expected by the marlin kernel
        layer.weight_global_scale = Parameter(
            1.0 / layer.weight_global_scale.max().to(torch.float32), requires_grad=False
        )

        if sm70_tm.is_exact_sm70_cuda(layer.weight, sm70_tm.format_enabled("nvfp4")):
            self.qpn2_kernel = try_prepare_sm70_qpn2_linear(layer, self.group_size)
            if self.qpn2_kernel is not None:
                return
            logger.info_once(
                "SM70 compressed-tensors NVFP4 TurboMind W4A16 dense path enabled."
            )
            sm70_tm.prepare_nvfp4_linear(layer)
            layer.weight = Parameter(
                torch.empty(0, dtype=torch.uint8, device=layer.weight.device),
                requires_grad=False,
            )
            layer.weight_scale = Parameter(
                torch.empty(
                    0, dtype=torch.float8_e4m3fn, device=layer.weight_scale.device
                ),
                requires_grad=False,
            )
            return

        prepare_fp4_layer_for_marlin(layer)

    def apply_fused_silu_and_mul(self, layer, x):
        if self.qpn2_kernel is not None:
            return self.qpn2_kernel.apply_fused_silu_and_mul(layer, x)
        return None

    def supports_direct_output(self, layer):
        return self.qpn2_kernel is not None and self.qpn2_kernel.supports_direct_output(
            layer
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.qpn2_kernel is not None:
            return self.qpn2_kernel.apply_weights(layer, x, bias, output=output)
        if output is not None:
            raise ValueError("Direct output requires a prepared QPN2 projection.")
        if sm70_tm.has_prepared_linear(layer):
            return sm70_tm.apply_prepared_linear(layer, x, bias)
        return apply_fp4_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=layer.weight_global_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )

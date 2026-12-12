# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM70 Marlin dense and MoE dispatches add the bias after the GEMM.

In the SM70 Marlin build the loader helpers (marlin_permute_bias,
marlin_permute_scales) return the logical column order, the order the SM70
kernels read and write, so the dispatch adds the bias as it is.
The weights are packed the way the loader packs them (gptq_marlin_repack and
awq_marlin_repack), which is the layout the SM70 kernels read; MoE weights are
the per-expert dense layout, stacked.
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_scale_perms,
    marlin_make_workspace_new,
    marlin_permute_bias,
    marlin_permute_scales,
    marlin_zero_points,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    marlin_quant_fp8_torch,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    awq_pack,
    gptq_pack,
    gptq_quantize_weights,
    quantize_weights,
)
from vllm.scalar_type import ScalarType, scalar_types

pytestmark = pytest.mark.skipif(
    not ops.sm70_marlin_available(), reason="Needs the SM70 Marlin build."
)

SIZE_K, SIZE_N = 1024, 2048


def _marlin_column_order(bias: torch.Tensor) -> torch.Tensor:
    """Bias in the permuted column order of the generic Marlin kernels."""
    _, scale_perm_single = get_scale_perms()
    return bias.reshape((-1, len(scale_perm_single)))[:, scale_perm_single].reshape(
        bias.shape
    )


def _pack(kind: str, group_size: int):
    device = torch.device("cuda")
    weight = torch.randn((SIZE_K, SIZE_N), dtype=torch.float16, device=device)
    empty = torch.empty(0, dtype=torch.int32, device=device)
    if kind == "fp8":
        weight_ref, q_weight, scales = marlin_quant_fp8_torch(weight.T, group_size)
        return scalar_types.float8_e4m3fn, weight_ref, q_weight, scales, None
    groups = SIZE_K if group_size == -1 else group_size
    if kind == "uint4b8":
        quant_type = scalar_types.uint4b8
        weight_ref, q_w, scales, _, _ = gptq_quantize_weights(
            weight, quant_type, groups, False
        )
        q_weight = ops.gptq_marlin_repack(
            gptq_pack(q_w, 4, SIZE_K, SIZE_N), empty, SIZE_K, SIZE_N, 4
        )
        zero_points = None
    else:
        quant_type = scalar_types.uint4
        weight_ref, q_w, scales, zp = quantize_weights(
            weight, quant_type, groups, zero_points=True
        )
        q_weight = ops.awq_marlin_repack(
            awq_pack(q_w, 4, SIZE_K, SIZE_N), SIZE_K, SIZE_N, 4
        )
        zero_points = marlin_zero_points(zp, SIZE_K // groups, SIZE_N, 4)
    scales = marlin_permute_scales(scales, SIZE_K, SIZE_N, group_size)
    return quant_type, weight_ref, q_weight, scales, zero_points


def _gemm(
    quant_type: ScalarType,
    activation: torch.Tensor,
    q_weight: torch.Tensor,
    scales: torch.Tensor,
    zero_points: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return ops.marlin_gemm(
        activation,
        None,
        q_weight,
        bias,
        scales,
        None,
        None,
        zero_points,
        None,
        None,
        marlin_make_workspace_new(activation.device),
        quant_type,
        activation.shape[0],
        SIZE_N,
        SIZE_K,
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )


def _relative_error(output: torch.Tensor, reference: torch.Tensor) -> float:
    difference = torch.mean(torch.abs(output.float() - reference.float()))
    return (difference / torch.mean(torch.abs(reference.float()))).item()


@pytest.mark.parametrize(
    "kind,group_size",
    [("fp8", -1), ("fp8", 128), ("uint4b8", 128), ("uint4b8", -1), ("uint4", 128)],
)
@pytest.mark.parametrize("size_m", [1, 16, 256])
def test_sm70_marlin_bias_is_added_in_logical_columns(
    kind: str, group_size: int, size_m: int
) -> None:
    torch.manual_seed(20261114)
    quant_type, weight_ref, q_weight, scales, zero_points = _pack(kind, group_size)
    activation = torch.randn((size_m, SIZE_K), dtype=torch.float16, device="cuda")
    bias = torch.randn(SIZE_N, dtype=torch.float16, device="cuda") * 10

    without_bias = _gemm(quant_type, activation, q_weight, scales, zero_points, None)
    with_bias = _gemm(
        quant_type,
        activation,
        q_weight,
        scales,
        zero_points,
        marlin_permute_bias(bias),
    )
    marlin_ordered = _gemm(
        quant_type,
        activation,
        q_weight,
        scales,
        zero_points,
        _marlin_column_order(bias),
    )

    # The bias is added in fp16 to the finished output.
    expected = (without_bias.float() + bias.float()).half()
    torch.testing.assert_close(with_bias, expected, rtol=0, atol=0)
    # Marlin's column order, the one the dispatch used to undo, is the wrong order now.
    assert not torch.equal(marlin_ordered, expected)
    reference = torch.matmul(activation, weight_ref) + bias
    assert _relative_error(with_bias, reference) < 0.04


def test_sm70_marlin_bias_survives_graph_replay() -> None:
    torch.manual_seed(20261115)
    quant_type, weight_ref, q_weight, scales, _ = _pack("fp8", 128)
    activation = torch.randn((16, SIZE_K), dtype=torch.float16, device="cuda")
    bias = torch.randn(SIZE_N, dtype=torch.float16, device="cuda") * 10
    marlin_bias = marlin_permute_bias(bias)

    _gemm(quant_type, activation, q_weight, scales, None, marlin_bias)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _gemm(quant_type, activation, q_weight, scales, None, marlin_bias)

    for _ in range(3):
        activation.copy_(torch.randn_like(activation))
        graph.replay()
        eager = _gemm(quant_type, activation, q_weight, scales, None, marlin_bias)
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)


NUM_EXPERTS, TOP_K, MOE_BLOCK = 4, 2, 16


def _pack_experts(kind: str, group_size: int, num_experts: int):
    packed = [_pack(kind, group_size) for _ in range(num_experts)]
    quant_type = packed[0][0]
    weight_ref, q_weight, scales, zero_points = (
        None if parts[0] is None else torch.stack(parts)
        for parts in zip(*(item[1:] for item in packed))
    )
    return quant_type, weight_ref, q_weight, scales, zero_points


def _moe_gemm(
    quant_type: ScalarType,
    activation: torch.Tensor,
    q_weight: torch.Tensor,
    scales: torch.Tensor,
    zero_points: torch.Tensor | None,
    bias: torch.Tensor | None,
    routing: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    topk_weights: torch.Tensor,
    mul_topk_weights: bool,
) -> torch.Tensor:
    sorted_ids, expert_ids, padded = routing
    # Rows of experts outside this rank are never written.
    output = torch.zeros(
        (activation.shape[0] * TOP_K, SIZE_N), dtype=torch.float16, device="cuda"
    )
    return ops.moe_wna16_marlin_gemm(
        activation,
        output,
        q_weight,
        bias,
        scales,
        None,
        None,
        zero_points,
        None,
        None,
        marlin_make_workspace_new(activation.device, 4),
        sorted_ids,
        expert_ids,
        padded,
        topk_weights,
        moe_block_size=MOE_BLOCK,
        top_k=TOP_K,
        mul_topk_weights=mul_topk_weights,
        b_q_type=quant_type,
        size_m=activation.shape[0],
        size_n=SIZE_N,
        size_k=SIZE_K,
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )


@pytest.mark.parametrize(
    "kind,group_size", [("fp8", 128), ("uint4b8", 128), ("uint4", 128)]
)
@pytest.mark.parametrize("size_m", [1, 16, 64])
@pytest.mark.parametrize("mul_topk_weights", [False, True])
@pytest.mark.parametrize("expert_parallel", [False, True])
def test_sm70_marlin_moe_bias_follows_routing(
    kind: str,
    group_size: int,
    size_m: int,
    mul_topk_weights: bool,
    expert_parallel: bool,
) -> None:
    torch.manual_seed(20261116)
    # With expert parallelism this rank holds global experts 1 and 3 only.
    local_experts = [1, 3] if expert_parallel else list(range(NUM_EXPERTS))
    quant_type, weight_ref, q_weight, scales, zero_points = _pack_experts(
        kind, group_size, len(local_experts)
    )
    activation = torch.randn((size_m, SIZE_K), dtype=torch.float16, device="cuda")
    bias = torch.randn((len(local_experts), SIZE_N), dtype=torch.float16, device="cuda")
    marlin_bias = torch.stack([marlin_permute_bias(row) for row in bias])
    topk_ids = torch.stack(
        [torch.randperm(NUM_EXPERTS, device="cuda")[:TOP_K] for _ in range(size_m)]
    ).to(torch.int32)
    topk_weights = torch.rand((size_m, TOP_K), dtype=torch.float32, device="cuda")
    expert_map = None
    if expert_parallel:
        expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device="cuda")
        expert_map[local_experts] = torch.arange(
            len(local_experts), dtype=torch.int32, device="cuda"
        )
    routing = moe_align_block_size(topk_ids, MOE_BLOCK, NUM_EXPERTS, expert_map)

    def run(row_bias: torch.Tensor | None) -> torch.Tensor:
        return _moe_gemm(
            quant_type,
            activation,
            q_weight,
            scales,
            zero_points,
            row_bias,
            routing,
            topk_weights,
            mul_topk_weights,
        )

    without_bias = run(None)
    with_bias = run(marlin_bias)
    marlin_ordered = run(torch.stack([_marlin_column_order(row) for row in bias]))

    flat_experts = topk_ids.flatten().long()
    local = torch.full((NUM_EXPERTS,), -1, dtype=torch.long, device="cuda")
    local[local_experts] = torch.arange(len(local_experts), device="cuda")
    row_expert = local[flat_experts]
    on_rank = row_expert >= 0
    row_weight = (
        topk_weights.flatten()
        if mul_topk_weights
        else torch.ones(size_m * TOP_K, device="cuda")
    )
    # Upstream order: (A W + bias[e]) * w; the SM70 output is scaled already.
    # The kernel adds bias * w with one fused multiply-add: exact in float64
    # here, then rounded to fp32 and to fp16 as the kernel does.
    row_bias = bias[row_expert.clamp(min=0)].double() * row_weight[:, None].double()
    expected = (without_bias.double() + row_bias * on_rank[:, None]).float().half()
    torch.testing.assert_close(with_bias, expected, rtol=0, atol=0)
    # Rows of other ranks' experts stay untouched.
    assert torch.equal(with_bias[~on_rank], without_bias[~on_rank])
    assert not torch.equal(marlin_ordered, expected)

    tokens = torch.arange(size_m * TOP_K, device="cuda") // TOP_K
    reference = torch.stack(
        [
            (activation[tokens[r]] @ weight_ref[row_expert[r]] + bias[row_expert[r]])
            * row_weight[r]
            for r in range(size_m * TOP_K)
            if on_rank[r]
        ]
    )
    assert _relative_error(with_bias[on_rank], reference) < 0.04

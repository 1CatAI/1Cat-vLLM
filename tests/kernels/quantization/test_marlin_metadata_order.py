# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Marlin loader helpers follow the column order the native build reads.

The SM70 Marlin build reads scales and bias in logical column order, the generic
Marlin kernels in Marlin's permuted order. The helpers pick the order through
ops.marlin_metadata_logical_order(); these tests set it by hand, so they run on
the CPU in every build. The gate itself asks the dense and the MoE extension and
rejects a pair that disagrees.
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_scale_perms,
    marlin_moe_permute_scales,
    marlin_permute_bias,
    marlin_permute_scales,
)

SIZE_K = 256
SIZE_N = 128
NUM_EXPERTS = 3


def _set_order(monkeypatch: pytest.MonkeyPatch, logical: bool) -> None:
    monkeypatch.setattr(ops, "marlin_metadata_logical_order", lambda: logical)


@pytest.mark.parametrize("group_size", [64, -1])
def test_scales_follow_the_build(
    monkeypatch: pytest.MonkeyPatch, group_size: int
) -> None:
    groups = SIZE_K // group_size if group_size > 0 else 1
    scales = torch.randn((groups, SIZE_N))
    scale_perm, scale_perm_single = get_scale_perms()
    perm = scale_perm if group_size > 0 else scale_perm_single

    _set_order(monkeypatch, True)
    logical = marlin_permute_scales(scales, SIZE_K, SIZE_N, group_size)
    torch.testing.assert_close(logical, scales, rtol=0, atol=0)

    _set_order(monkeypatch, False)
    permuted = marlin_permute_scales(scales, SIZE_K, SIZE_N, group_size)
    expected = scales.reshape((-1, len(perm)))[:, perm].reshape((-1, SIZE_N))
    torch.testing.assert_close(permuted, expected, rtol=0, atol=0)
    assert not torch.equal(permuted, logical)


def test_bias_follows_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    bias = torch.randn(SIZE_N)
    _, scale_perm_single = get_scale_perms()

    _set_order(monkeypatch, True)
    torch.testing.assert_close(marlin_permute_bias(bias), bias, rtol=0, atol=0)

    _set_order(monkeypatch, False)
    permuted = marlin_permute_bias(bias)
    expected = bias.reshape((-1, len(scale_perm_single)))[:, scale_perm_single]
    torch.testing.assert_close(permuted, expected.reshape(bias.shape), rtol=0, atol=0)
    assert not torch.equal(permuted, bias)


@pytest.mark.parametrize("logical", [True, False])
def test_moe_scales_equal_the_dense_scales_per_expert(
    monkeypatch: pytest.MonkeyPatch, logical: bool
) -> None:
    group_size = 64
    scales = torch.randn((NUM_EXPERTS, SIZE_K // group_size, SIZE_N))
    _set_order(monkeypatch, logical)

    moe = marlin_moe_permute_scales(scales, SIZE_K, SIZE_N, group_size)
    dense = torch.stack(
        [marlin_permute_scales(s, SIZE_K, SIZE_N, group_size) for s in scales]
    )
    assert moe.shape == scales.shape
    torch.testing.assert_close(moe, dense, rtol=0, atol=0)


def _answer_gate(
    monkeypatch: pytest.MonkeyPatch, dense: bool, moe: bool, moe_marlin_built: bool
) -> bool:
    answers = {
        "sm70_marlin_metadata_logical": dense,
        "sm70_marlin_moe_metadata_logical": moe,
    }
    monkeypatch.setattr(ops, "_native_flag", lambda namespace, op: answers[op])
    monkeypatch.setattr(ops, "_moe_marlin_built", lambda: moe_marlin_built)
    return ops.marlin_metadata_logical_order.__wrapped__()


@pytest.mark.parametrize("logical", [True, False])
def test_gate_follows_matching_extensions(
    monkeypatch: pytest.MonkeyPatch, logical: bool
) -> None:
    assert _answer_gate(monkeypatch, logical, logical, True) is logical


def test_gate_without_a_moe_marlin_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _answer_gate(monkeypatch, True, False, False) is True


@pytest.mark.parametrize("dense, moe", [(True, False), (False, True)])
def test_gate_rejects_extensions_from_different_builds(
    monkeypatch: pytest.MonkeyPatch, dense: bool, moe: bool
) -> None:
    with pytest.raises(RuntimeError, match="disagree"):
        _answer_gate(monkeypatch, dense, moe, True)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The routing-group kernels against their torch reference on the CPU (Triton
interpreter, no GPU needed).

The interpreter runs the kernels' logic (sort keys, tie order, block counts,
placement, group scatter, padding lanes), not the GPU's sort/gather/histogram
lowering; that part is covered by test_sm70_group_routing.py on CUDA and the
CUDA-graph micro-benchmark.

    TRITON_INTERPRET=1 pytest tests/kernels/moe/test_sm70_group_routing_cpu.py
"""

import os
import sys

import pytest

if "triton" in sys.modules and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip(
        "needs TRITON_INTERPRET=1 in the environment: triton was imported "
        "before this file could turn the interpreter on",
        allow_module_level=True,
    )
os.environ["TRITON_INTERPRET"] = "1"  # before the kernel is decorated

import torch  # noqa: E402

from vllm.model_executor.layers.fused_moe.sm70 import routing as ROUTING  # noqa: E402


def _assert_same(topk_ids: torch.Tensor, num_experts: int) -> None:
    got = ROUTING.group_routing(topk_ids, num_experts)
    expected = ROUTING.group_routing_reference(topk_ids)
    for name, value, reference in zip(("perm", "gids", "goff"), got, expected):
        assert value.dtype == torch.int32
        assert torch.equal(value, reference), (name, value, reference)


def _random_routing(tokens, top_k, experts, seed) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    scores = torch.rand(tokens, experts, generator=generator)
    return scores.topk(top_k, dim=-1).indices.to(torch.int32)


def _slot_routing(kind: str, slots: int, experts: int, seed: int) -> torch.Tensor:
    """One expert id per slot: uniform, Zipf-skewed, all on the last expert, or
    only every fourth expert used (the others empty)."""
    generator = torch.Generator().manual_seed(seed)
    if kind == "uniform":
        ids = torch.randint(0, experts, (slots,), generator=generator)
    elif kind == "zipf":
        weights = 1.0 / torch.arange(1, experts + 1, dtype=torch.float64) ** 1.2
        hot = torch.multinomial(weights, slots, replacement=True, generator=generator)
        ids = torch.randperm(experts, generator=generator)[hot]
    elif kind == "one_expert":
        ids = torch.full((slots,), experts - 1)
    else:
        used = (experts + 3) // 4
        ids = torch.randint(0, used, (slots,), generator=generator) * 4
    return ids.to(torch.int32).reshape(-1, 1)


# (experts, top_k): GLM-5.3-Flash, DeepSeek-V4-Flash, a small-expert model.
_MODEL_SHAPES = [(288, 8), (256, 6), (9, 8)]
# Both ends of each kernel path: one warp, one program, blocks of slots. The
# interpreter stops at 4096 slots; test_sm70_group_routing.py goes to 16384.
_SLOT_COUNTS = [1, 128, 129, 512, 513, 4096]
_ROUTING_KINDS = ["uniform", "zipf", "one_expert", "empty_experts"]


@pytest.mark.parametrize("experts,top_k", _MODEL_SHAPES)
@pytest.mark.parametrize("tokens", [1, 2, 3, 5, 6, 8, 15, 16, 17, 64, 65, 200])
def test_random_routing_matches_the_reference(tokens, experts, top_k):
    for seed in range(3):
        _assert_same(_random_routing(tokens, top_k, experts, seed), experts)


@pytest.mark.parametrize("kind", _ROUTING_KINDS)
@pytest.mark.parametrize("experts", [8, 256, 288, 512])
@pytest.mark.parametrize("slots", _SLOT_COUNTS)
def test_slot_routings_match_the_reference(slots, experts, kind):
    _assert_same(_slot_routing(kind, slots, experts, seed=slots + experts), experts)


@pytest.mark.parametrize("slots", [1, 2, 3, 7, 8, 33, 64, 127, 128, 300, 700])
def test_many_ties_with_few_experts(slots):
    generator = torch.Generator().manual_seed(slots)
    for experts in (1, 2, 3, 5):
        ids = torch.randint(0, experts, (slots,), generator=generator)
        _assert_same(ids.to(torch.int32).reshape(1, -1), experts)


@pytest.mark.parametrize("slots", [1, 8, 64, 128, 512, 2048])
def test_all_slots_on_one_expert(slots):
    for expert in (0, 7, 287):
        _assert_same(torch.full((1, slots), expert, dtype=torch.int32), 288)


@pytest.mark.parametrize("slots", [8, 64, 128, 256, 1024])
def test_all_slots_on_distinct_experts_in_reverse_order(slots):
    ids = torch.arange(slots, dtype=torch.int32).flip(0) * 2 + 1
    _assert_same(ids.reshape(1, -1), 2 * slots + 1)


@pytest.mark.parametrize("slots", [8, 300, 1000])
def test_experts_at_the_ends_of_the_range(slots):
    for experts in (288, 512, 4096):
        ids = torch.tensor([0, experts - 1, 0, experts - 1, 1]).repeat(slots)
        _assert_same(ids[:slots].to(torch.int32).reshape(1, -1), experts)


def test_int64_ids_and_a_slot_count_off_the_power_of_two():
    _assert_same(_random_routing(5, 6, 288, seed=3).to(torch.int64), 288)
    _assert_same(_random_routing(173, 6, 288, seed=3).to(torch.int64), 288)


@pytest.mark.parametrize("tokens", [17, 64, 65, 512])
def test_routings_beyond_one_warp_run_a_kernel(tokens, monkeypatch):
    """More slots than one warp sorts still run a kernel, not the torch ops."""
    ids = _random_routing(tokens, 8, 288, seed=5)
    expected = ROUTING.group_routing_reference(ids)

    def no_reference(topk_ids):
        raise AssertionError("group_routing fell back to the torch reference")

    monkeypatch.setattr(ROUTING, "group_routing_reference", no_reference)
    got = ROUTING.group_routing(ids, 288)
    for value, reference in zip(got, expected):
        assert torch.equal(value, reference)

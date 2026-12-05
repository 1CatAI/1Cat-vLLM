# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The routing-group kernels against the torch reference that defines their result."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.sm70 import routing as ROUTING
from vllm.model_executor.layers.fused_moe.sm70.routing import (
    group_routing,
    group_routing_reference,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _routing(tokens: int, top_k: int, experts: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, experts, device="cuda", generator=generator)
    return scores.topk(top_k, dim=-1).indices.to(torch.int32)


def _slot_routing(kind: str, slots: int, experts: int, seed: int) -> torch.Tensor:
    """One expert id per slot: uniform, Zipf-skewed, all on the last expert, or
    only every fourth expert used (the others empty)."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    if kind == "uniform":
        ids = torch.randint(0, experts, (slots,), device="cuda", generator=generator)
    elif kind == "zipf":
        weights = 1.0 / torch.arange(1, experts + 1, device="cuda").double() ** 1.2
        hot = torch.multinomial(weights, slots, replacement=True, generator=generator)
        ids = torch.randperm(experts, device="cuda", generator=generator)[hot]
    elif kind == "one_expert":
        ids = torch.full((slots,), experts - 1, device="cuda")
    else:
        used = (experts + 3) // 4
        ids = torch.randint(0, used, (slots,), device="cuda", generator=generator) * 4
    return ids.to(torch.int32).reshape(-1, 1)


def _assert_same(topk_ids: torch.Tensor, num_experts: int) -> None:
    got = group_routing(topk_ids, num_experts)
    expected = group_routing_reference(topk_ids)
    for name, value, reference in zip(("perm", "gids", "goff"), got, expected):
        assert value.dtype == torch.int32
        assert torch.equal(value, reference), name


@pytest.mark.parametrize("tokens", [1, 2, 3, 5, 8, 15, 16, 17, 64, 65, 200])
@pytest.mark.parametrize("experts", [9, 64, 288])
def test_random_routing_matches_the_reference(tokens, experts):
    for seed in range(8):
        _assert_same(_routing(tokens, min(8, experts), experts, seed), experts)


@pytest.mark.parametrize("kind", ["uniform", "zipf", "one_expert", "empty_experts"])
@pytest.mark.parametrize("experts", [8, 256, 288, 512])
@pytest.mark.parametrize("slots", [1, 128, 129, 512, 513, 4096, 8192, 12288, 16384])
def test_slot_routings_match_the_reference(slots, experts, kind):
    for seed in range(4):
        _assert_same(_slot_routing(kind, slots, experts, seed), experts)


@pytest.mark.parametrize("tokens", [1, 4, 16, 64, 1024])
def test_all_slots_on_one_expert(tokens):
    ids = torch.full((tokens, 8), 7, dtype=torch.int32, device="cuda")
    _assert_same(ids, 288)


def test_all_slots_on_distinct_experts():
    ids = torch.arange(64, dtype=torch.int32, device="cuda").flip(0).reshape(8, 8)
    _assert_same(ids, 64)


def test_int64_ids_and_a_slot_count_off_the_power_of_two():
    _assert_same(_routing(5, 6, 288, seed=3).to(torch.int64), 288)
    _assert_same(_routing(173, 6, 288, seed=3).to(torch.int64), 288)


@pytest.mark.parametrize("tokens", [17, 64, 65, 1024, 2048])
def test_routings_beyond_one_warp_run_a_kernel(tokens, monkeypatch):
    """More slots than one warp sorts still run a kernel, not the torch ops."""
    ids = _routing(tokens, 8, 288, seed=5)
    expected = group_routing_reference(ids)

    def no_reference(topk_ids):
        raise AssertionError("group_routing fell back to the torch reference")

    monkeypatch.setattr(ROUTING, "group_routing_reference", no_reference)
    got = ROUTING.group_routing(ids, 288)
    for value, reference in zip(got, expected):
        assert torch.equal(value, reference)


def test_replays_in_a_cuda_graph():
    """The block path allocates its count rows inside the captured call."""
    ids = _slot_routing("zipf", 8192, 288, seed=1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = group_routing(ids, 288)
    ids.copy_(_slot_routing("uniform", 8192, 288, seed=2))
    graph.replay()
    for value, reference in zip(captured, group_routing_reference(ids)):
        assert torch.equal(value, reference)

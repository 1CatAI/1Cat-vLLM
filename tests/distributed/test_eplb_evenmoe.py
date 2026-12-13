# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import get_args

import pytest
import torch

from vllm.config.parallel import EPLBPolicyOption
from vllm.distributed.eplb.eplb_state import compute_logical_maps
from vllm.distributed.eplb.policy import (
    EPLB_POLICIES,
    DefaultEplbPolicy,
    EvenMoEEplbPolicy,
    EvenMoEVecEplbPolicy,
)


def test_eplb_policy_registry_matches_option_literal():
    assert set(EPLB_POLICIES.keys()) == set(get_args(EPLBPolicyOption))
    assert EPLB_POLICIES["evenmoe"] is EvenMoEEplbPolicy
    assert EPLB_POLICIES["evenmoe_vec"] is EvenMoEVecEplbPolicy


def test_evenmoe_eplb_matches_default_on_reference_weights():
    pytest.importorskip("evenmoe")
    weight = torch.tensor(
        [
            [90, 132, 40, 61, 104, 165, 39, 4, 73, 56, 183, 86],
            [20, 107, 104, 64, 19, 197, 187, 157, 172, 86, 16, 27],
        ]
    )
    num_replicas, num_groups, num_nodes, num_ranks = 16, 4, 2, 8

    ref = DefaultEplbPolicy.rebalance_experts(
        weight, num_replicas, num_groups, num_nodes, num_ranks
    )
    em = EvenMoEEplbPolicy.rebalance_experts(
        weight, num_replicas, num_groups, num_nodes, num_ranks
    )
    assert em.shape == ref.shape == (2, 16)
    assert em.dtype == torch.int64
    assert torch.equal(em, ref)

    em_vec = EvenMoEVecEplbPolicy.rebalance_experts(
        weight, num_replicas, num_groups, num_nodes, num_ranks
    )
    assert em_vec.shape == (2, 16)
    assert em_vec.dtype == torch.int64
    _, logcnt = compute_logical_maps(em_vec, weight.shape[-1])
    assert torch.all(logcnt >= 1)
    assert int(logcnt.sum().item()) == num_replicas * weight.shape[0]


def test_evenmoe_eplb_preserves_intragpu_slots():
    pytest.importorskip("evenmoe")
    weight = torch.tensor([[100, 90, 80, 10, 5, 5, 5, 5]])
    num_replicas, num_groups, num_nodes, num_ranks = 10, 2, 1, 2
    old_map = torch.tensor([[7, 1, 0, 2, 3, 4, 5, 6, 0, 1]], dtype=torch.int64)

    for policy_cls in (EvenMoEEplbPolicy, EvenMoEVecEplbPolicy):
        out = policy_cls.rebalance_experts(
            weight,
            num_replicas,
            num_groups,
            num_nodes,
            num_ranks,
            old_global_expert_indices=old_map,
        )
        assert out.shape == (1, 10)
        # Verify every logical expert remains covered
        assert set(out[0].tolist()) == set(range(8))
        # Verify slot preservation invariant for remained experts per rank
        slots_per_gpu = num_replicas // num_ranks
        for g in range(num_ranks):
            old_seg = old_map[0, g * slots_per_gpu : (g + 1) * slots_per_gpu].tolist()
            new_seg = out[0, g * slots_per_gpu : (g + 1) * slots_per_gpu].tolist()
            for e in set(old_seg) & set(new_seg):
                assert new_seg[old_seg.index(e)] == e


def test_evenmoe_eplb_global_fallback_and_cuda_input():
    pytest.importorskip("evenmoe")
    weight_cpu = torch.tensor(
        [
            [200, 150, 100, 50, 25, 12],
            [12, 25, 50, 100, 150, 200],
        ],
        dtype=torch.float32,
    )
    for policy_cls in (EvenMoEEplbPolicy, EvenMoEVecEplbPolicy):
        # Non-divisible num_groups % num_nodes falls back to global balancing safely
        out = policy_cls.rebalance_experts(weight_cpu, 10, 3, 2, 2)
        assert out.shape == (2, 10)
        assert out.device.type == "cpu"
        _, logcnt = compute_logical_maps(out, 6)
        assert torch.all(logcnt >= 1)

        if torch.cuda.is_available():
            out_cuda = policy_cls.rebalance_experts(
                weight_cpu.cuda(), 10, 3, 2, 2
            )
            assert out_cuda.shape == (2, 10)
            assert out_cuda.device.type == "cpu"
            assert torch.equal(out_cuda, out)

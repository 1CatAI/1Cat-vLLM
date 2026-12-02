# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EvenMoE EPLB placement policy adapter for vLLM.

Integrates ai-dynamo/evenmoe's L1 EPLB placement planners (``auto``/``deepseek``
and vectorized ``deepseek_vec``) behind vLLM's ``AbstractEplbPolicy`` interface,
while preserving ``DefaultEplbPolicy.preserve_intragpu_slots`` semantics.
"""

from __future__ import annotations

import torch

from .abstract import AbstractEplbPolicy
from .default import DefaultEplbPolicy


def _import_evenmoe():
    try:
        from evenmoe import MoELoadBalancer
        from evenmoe.adapters.vllm import (
            to_placement_request,
            to_vllm_physical_to_logical,
        )
    except ImportError as exc:
        raise ImportError(
            "Using EPLB policy 'evenmoe' / 'evenmoe_vec' requires the "
            "'evenmoe' package (`ai-dynamo/evenmoe`). Install it or set "
            "eplb_config.policy='default'."
        ) from exc
    return MoELoadBalancer, to_placement_request, to_vllm_physical_to_logical


class EvenMoEEplbPolicy(AbstractEplbPolicy):
    """Expert parallelism load balancer backed by ``evenmoe`` (``auto``)."""

    _algorithm: str = "auto"

    @classmethod
    def _resolve_algorithm(cls, num_groups: int, num_nodes: int) -> str:
        if cls._algorithm == "deepseek_vec":
            return (
                "deepseek_vec_hierarchical"
                if num_groups % num_nodes == 0
                else "deepseek_vec"
            )
        return cls._algorithm

    @classmethod
    def rebalance_experts(
        cls,
        weight: torch.Tensor,
        num_replicas: int,
        num_groups: int,
        num_nodes: int,
        num_ranks: int,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        MoELoadBalancer, to_placement_request, to_vllm_physical_to_logical = (
            _import_evenmoe()
        )
        effective_groups = num_groups if (num_groups % num_nodes == 0) else 1
        effective_nodes = num_nodes if (num_groups % num_nodes == 0) else 1
        algorithm = cls._resolve_algorithm(effective_groups, effective_nodes)

        weight_cpu = weight.detach().to(device="cpu", dtype=torch.float32)
        request = to_placement_request(
            weight_cpu,
            num_replicas=num_replicas,
            num_ranks=num_ranks,
            num_groups=effective_groups,
            num_nodes=effective_nodes,
            algorithm=algorithm,
            old_physical_to_logical_map=(
                old_global_expert_indices.detach().cpu()
                if old_global_expert_indices is not None
                else None
            ),
        )
        plan = MoELoadBalancer().plan_placement(request)
        phy2log = to_vllm_physical_to_logical(plan).to(
            device="cpu", dtype=torch.int64
        )

        if old_global_expert_indices is not None:
            phy2log_np = DefaultEplbPolicy.preserve_intragpu_slots(
                phy2log.numpy(),
                num_ranks,
                old_global_expert_indices.detach().cpu().numpy(),
            )
            phy2log = torch.from_numpy(phy2log_np)

        return phy2log


class EvenMoEVecEplbPolicy(EvenMoEEplbPolicy):
    """Vectorized fast EPLB planner backed by ``evenmoe`` (``deepseek_vec``)."""

    _algorithm: str = "deepseek_vec"

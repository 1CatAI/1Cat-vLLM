# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-rank and four-rank FP16 all-reduce through pinned host memory
(csrc/host_reduce.cu) for GPU groups that NCCL cannot connect peer to peer."""

import os
import uuid
from contextlib import suppress
from typing import Any

import torch
import torch.distributed as dist

from vllm.config import get_current_vllm_config_or_none
from vllm.config.kernel import HostReduceConfig
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.platforms import current_platform

_OPS_2 = ("host_reduce_open", "host_reduce_close", "host_reduce_out")
_OPS_4 = ("host_reduce4_open", "host_reduce4_close", "host_reduce4_out")


def _nccl_all_peer_access(group, device: torch.device) -> bool:
    """Whether NCCL may connect all ranks in the group peer to peer;
    NCCL_P2P_DISABLE turns it off regardless of the hardware."""
    world_size = dist.get_world_size(group)
    local = device.index
    if local is None:
        local = torch.accelerator.current_device_index()
    uuids = [""] * world_size
    dist.all_gather_object(uuids, current_platform.get_device_uuid(local), group=group)
    visible = {
        current_platform.get_device_uuid(i): i
        for i in range(torch.accelerator.device_count())
    }
    rank = dist.get_rank(group)
    for r in range(world_size):
        if r == rank:
            continue
        peer = visible.get(uuids[r])
        if peer is None or not torch.cuda.can_device_access_peer(local, peer):
            return False
    return True


class HostReduceCommunicator:
    def __init__(self, group, device: torch.device, name: str):
        self.group = group
        self.device = device
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.handle: int | None = None
        self.has_sum2: bool = hasattr(torch.ops._C, "host_reduce4_sum2_out")
        self.status: dict[str, Any] = {
            "enabled": False,
            "reason": None,
            "scope": "collective_capability",
        }
        cfg = get_current_vllm_config_or_none()
        self.policy = cfg.kernel_config.host_reduce if cfg else HostReduceConfig()
        self.max_bytes = self.policy.max_bytes
        p2p_disabled = os.environ.get("NCCL_P2P_DISABLE", "0") not in ("", "0")

        reason = None
        if not self.policy.enabled:
            reason = "disabled_by_configuration"
        elif self.world_size not in (2, 4):
            reason = "requires_two_or_four_ranks"
        elif self.world_size == 4 and not self.policy.enable_tp4:
            reason = "tp4_disabled_by_configuration"
        elif not current_platform.is_cuda():
            reason = "requires_cuda"
        else:
            req_ops = _OPS_2 if self.world_size == 2 else _OPS_4
            if missing := [op for op in req_ops if not hasattr(torch.ops._C, op)]:
                reason = "operator_missing:" + ",".join(missing)

        if self.world_size in (2, 4):
            policy = (
                self.max_bytes,
                self.policy.striped_min_bytes,
                self.has_sum2,
                p2p_disabled,
            )
            decisions = [None] * self.world_size
            dist.all_gather_object(decisions, (reason, policy), group=group)
            reason = next((r for r, _ in decisions if r is not None), None)
            if reason is None and any(p != policy for _, p in decisions):
                reason = "inconsistent_rank_configuration"
            if reason is None:
                same_node = in_the_same_node_as(group, source_rank=0)
                if len(same_node) != self.world_size or not all(same_node):
                    reason = "not_in_the_same_node"
            if reason is None and not p2p_disabled:
                access = [False] * self.world_size
                dist.all_gather_object(
                    access, _nccl_all_peer_access(group, device), group=group
                )
                if any(access) if self.world_size == 2 else all(access):
                    reason = "peer_access_available"
        if reason is None:
            self._open()
        self.status.update(
            enabled=reason is None,
            reason=reason,
            max_bytes=self.max_bytes,
            world_size=self.world_size,
            has_sum2=self.has_sum2,
        )
        if cfg:
            cfg.kernel_config.collective_kernel_selections[name] = self.status

    def _open(self) -> None:
        paths = [f"/dev/shm/vllm_host_reduce_{uuid.uuid4().hex}"]
        dist.broadcast_object_list(
            paths, src=dist.get_global_rank(self.group, 0), group=self.group
        )
        with torch.accelerator.device_index(self.device.index):
            if self.world_size == 2:
                self.handle = torch.ops._C.host_reduce_open(
                    paths[0], self.rank, self.max_bytes
                )
            else:
                self.handle = torch.ops._C.host_reduce4_open(
                    paths[0],
                    self.rank,
                    self.world_size,
                    self.max_bytes,
                    self.policy.striped_min_bytes,
                )
        dist.barrier(group=self.group)
        if self.rank == 0:
            with suppress(FileNotFoundError):
                os.unlink(paths[0])
        self.status.update(dtype="float16", transport="pinned_host_memory")

    def rejection_reason(self, tensor: torch.Tensor) -> str | None:
        if not self.status["enabled"]:
            return self.status["reason"]
        if tensor.dtype != torch.float16:
            return "fp16_input_required"
        if tensor.device != self.device or not tensor.is_contiguous():
            return "requires_contiguous_local_cuda_input"
        nbytes = tensor.numel() * tensor.element_size()
        if not 0 < nbytes <= self.max_bytes or nbytes % 16:
            return "payload_outside_channel"
        if tensor.data_ptr() % 16:
            return "requires_16_byte_alignment"
        return None

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor | None:
        if self.rejection_reason(tensor) is not None:
            return None
        output = torch.empty_like(tensor)
        if self.world_size == 4:
            torch.ops._C.host_reduce4_out(output, tensor, self.handle)
        else:
            torch.ops._C.host_reduce_out(output, tensor, self.handle)
        return output

    def all_reduce_sum2(
        self, tensor_a: torch.Tensor, tensor_b: torch.Tensor
    ) -> torch.Tensor | None:
        if not self.has_sum2:
            return None
        if tensor_a.shape != tensor_b.shape or tensor_a.dtype != tensor_b.dtype:
            return None
        if self.rejection_reason(tensor_a) is not None:
            return None
        if self.rejection_reason(tensor_b) is not None:
            return None
        output = torch.empty_like(tensor_a)
        if self.world_size != 4:
            return None
        torch.ops._C.host_reduce4_sum2_out(output, tensor_a, tensor_b, self.handle)
        return output

    def close(self) -> None:
        if self.handle is not None:
            if self.world_size == 4:
                torch.ops._C.host_reduce4_close(self.handle)
            else:
                torch.ops._C.host_reduce_close(self.handle)
            self.handle = None

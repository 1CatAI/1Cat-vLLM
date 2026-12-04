# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline parallelism utilities for the V2 model runner."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from vllm.distributed.parallel_state import get_pp_group
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import async_copy_to_gpu
from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass
class PendingRecv:
    """One deferred PP sampled-output update."""

    event: torch.cuda.Event
    sampled_tokens: torch.Tensor
    draft_tokens: torch.Tensor | None
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    need_sampled_mask: np.ndarray
    gen_at_receive_np: np.ndarray


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    that produce a sampled token this step, and therefore must have that token
    (and the draft block proposed from it) propagated to the earlier PP stages.
    Returns None if no request in the batch produces a sample."""

    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    produces_sample = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    return produces_sample if produces_sample.any() else None


def _pack_token_packet(
    sampled_token_ids: torch.Tensor,
    draft_token_ids: torch.Tensor | None,
    max_sample_len: int,
    max_draft_len: int,
) -> torch.Tensor:
    if sampled_token_ids.dtype != torch.int64 or sampled_token_ids.ndim != 2:
        raise ValueError("sampled_token_ids must be a 2D int64 tensor")
    if sampled_token_ids.shape[1] > max_sample_len:
        raise ValueError("sampled token width exceeds the PP receive contract")
    if max_draft_len:
        if draft_token_ids is None:
            raise ValueError("DFlash PP broadcast requires next-step draft tokens")
        if draft_token_ids.dtype != torch.int64 or draft_token_ids.ndim != 2:
            raise ValueError("draft_token_ids must be a 2D int64 tensor")
        if draft_token_ids.shape != (sampled_token_ids.shape[0], max_draft_len):
            raise ValueError("draft token shape does not match the PP contract")

    packet = sampled_token_ids.new_full(
        (sampled_token_ids.shape[0], max_sample_len + max_draft_len), -1
    )
    packet[:, : sampled_token_ids.shape[1]].copy_(sampled_token_ids)
    if draft_token_ids is not None:
        packet[:, max_sample_len:].copy_(draft_token_ids)
    return packet


@triton.jit
def _scatter_draft_tokens_kernel(
    dst_ptr,
    dst_stride,
    idx_mapping_ptr,
    src_ptr,
    src_stride,
    width,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    col = tl.arange(0, BLOCK_SIZE)
    mask = col < width
    values = tl.load(src_ptr + row * src_stride + col, mask=mask)
    tl.store(dst_ptr + req_state_idx * dst_stride + col, values, mask=mask)


def scatter_draft_tokens(
    dst: torch.Tensor, idx_mapping: torch.Tensor, src: torch.Tensor | None
) -> None:
    if src is None or src.shape[1] == 0 or idx_mapping.shape[0] == 0:
        return
    width = src.shape[1]
    _scatter_draft_tokens_kernel[(idx_mapping.shape[0],)](
        dst,
        dst.stride(0),
        idx_mapping,
        src,
        src.stride(0),
        width,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )


class PPHandler:
    """Pipeline sampled/draft transport with a PP-depth deferred slot ring."""

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ) -> None:
        pp = get_pp_group()
        self.is_last_rank = pp.is_last_rank
        self.last_rank = pp.last_rank
        self.max_sample_len = num_speculative_steps + 1
        self.max_draft_len = num_speculative_steps
        self.packet_width = self.max_sample_len + self.max_draft_len
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)

        self.pp_world_size = pp.world_size
        self.queue: deque[PendingRecv] = deque()
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)
        self.broadcast_group = pp.make_sibling_device_group(
            group_desc="pp_sampled_draft_broadcast"
        )

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def _materialize_slot(
        self, slot: PendingRecv
    ) -> dict[str, torch.Tensor | None] | None:
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        if exclude_mask.any():
            if exclude_mask.all():
                return None
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_copy_to_gpu(idx_mapping_np, device=self.device)

        self.main_stream.wait_event(slot.event)
        return {
            "sampled_tokens": slot.sampled_tokens,
            "draft_tokens": slot.draft_tokens,
            "num_sampled": slot.num_sampled,
            "num_rejected": slot.num_rejected,
            "idx_mapping": idx_mapping,
        }

    def drain_ready_sampled_outputs(
        self, scheduled_req_indices: set[int] | None = None
    ) -> list[dict[str, torch.Tensor | None]]:
        """Drain queued receives needed by scheduled requests or already ready.

        A fixed-depth ring of size ``pp.world_size`` delays broadcasts by
        ``pp.world_size - 1`` steps whenever fewer than ``pp.world_size``
        microbatches are in flight (e.g. C=1 on PP=3), causing non-last ranks
        to read stale draft/sampled tokens (#1678). Draining FIFO up to the
        newest slot overlapping ``scheduled_req_indices`` (plus any already
        completed leading slots or full-pipeline backpressure) delivers every
        broadcast on time without adding bubbles at full occupancy.
        """
        if not self.queue:
            return []

        drain_count = 0
        if scheduled_req_indices:
            for i, slot in enumerate(self.queue):
                if any(
                    int(idx) in scheduled_req_indices for idx in slot.idx_mapping_np
                ):
                    drain_count = i + 1
        if len(self.queue) >= self.pp_world_size:
            drain_count = max(drain_count, len(self.queue) - self.pp_world_size + 1)

        outputs: list[dict[str, torch.Tensor | None]] = []
        idx = 0
        while self.queue:
            if idx >= drain_count and not self.queue[0].event.query():
                break
            slot = self.queue.popleft()
            idx += 1
            materialized = self._materialize_slot(slot)
            if materialized is not None:
                outputs.append(materialized)
        return outputs

    def get_prev_sampled_outputs(self) -> dict[str, torch.Tensor | None] | None:
        """Consume the oldest queued receive (legacy single-slot entrypoint)."""
        if not self.queue:
            return None
        slot = self.queue.popleft()
        return self._materialize_slot(slot)

    def receive(self, input_batch: InputBatch) -> bool:
        """Queue a non-last-rank receive; return whether every row is decode."""
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            return False

        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]
        num_reqs = input_batch.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            token_packet = torch.empty(
                num_reqs,
                self.packet_width,
                dtype=torch.int64,
                device=self.device,
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            torch.distributed.broadcast(
                token_packet, src=self.last_rank, group=self.broadcast_group
            )
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined.unbind(dim=0)
            sampled_tokens = token_packet[:, : self.max_sample_len]
            draft_tokens = (
                token_packet[:, self.max_sample_len :] if self.max_draft_len else None
            )
            token_packet.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)

        self.queue.append(
            PendingRecv(
                event=event,
                sampled_tokens=sampled_tokens,
                draft_tokens=draft_tokens,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                idx_mapping=input_batch.idx_mapping,
                idx_mapping_np=input_batch.idx_mapping_np,
                need_sampled_mask=need_sampled_mask,
                gen_at_receive_np=gen_at_receive_np,
            )
        )
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
        draft_token_ids: torch.Tensor | None = None,
    ) -> None:
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            return
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            token_packet = _pack_token_packet(
                sampled_token_ids,
                draft_token_ids,
                self.max_sample_len,
                self.max_draft_len,
            )
            torch.distributed.broadcast(
                token_packet, src=self.last_rank, group=self.broadcast_group
            )
            combined = torch.stack((num_sampled, num_rejected), dim=0)
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            for tensor in (
                token_packet,
                sampled_token_ids,
                num_sampled,
                num_rejected,
            ):
                tensor.record_stream(self.broadcast_stream)
            if draft_token_ids is not None:
                draft_token_ids.record_stream(self.broadcast_stream)

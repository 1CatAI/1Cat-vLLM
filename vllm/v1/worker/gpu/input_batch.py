# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils import random_uuid
from vllm.utils.platform_utils import is_pin_memory_available


class InputBuffers:
    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        device: torch.device,
    ):
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.device = device

        self.input_ids = torch.zeros(max_num_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        # Pack query_start_loc, idx_mapping, and cu_num_logits into one
        # contiguous device buffer fed by an 8-slot pinned CPU staging ring so
        # prepare_inputs issues 1 async HtoD copy instead of 3 unpinned copies.
        qsl_len = max_num_reqs + 1
        packed_len = qsl_len + max_num_reqs + qsl_len
        self._packed_meta_gpu = torch.zeros(
            packed_len, dtype=torch.int32, device=device
        )
        self.query_start_loc = self._packed_meta_gpu[:qsl_len]
        self.idx_mapping = self._packed_meta_gpu[qsl_len : qsl_len + max_num_reqs]
        self.cu_num_logits = self._packed_meta_gpu[qsl_len + max_num_reqs :]
        use_pin = device.type == "cuda" and is_pin_memory_available()
        self._packed_meta_cpu_ring = [
            torch.empty(packed_len, dtype=torch.int32, pin_memory=use_pin)
            for _ in range(8)
        ]
        self._packed_meta_cpu_np = [t.numpy() for t in self._packed_meta_cpu_ring]
        self._packed_meta_ring_idx = 0
        self._packed_meta_valid = False
        self._packed_meta_last_num_reqs = -1
        self._packed_meta_last_qsl_obj: np.ndarray | None = None
        self._packed_meta_last_cu_obj: np.ndarray | None = None
        self._packed_meta_last_idx_bytes: bytes = b""
        self._packed_meta_last_qsl_bytes: bytes = b""
        self._packed_meta_last_cu_bytes: bytes = b""

        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # Pre-allocated buffer for per-step num_rejected output.
        self.num_rejected = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # DCP: per-request local seq_lens buffer
        self.dcp_local_seq_lens = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        max_logits = max(max_num_tokens, max_num_reqs * 32)
        self.expanded_idx_mapping = torch.zeros(
            max_logits, dtype=torch.int32, device=device
        )
        self.expanded_local_pos = torch.zeros(
            max_logits, dtype=torch.int32, device=device
        )
        self.zero_local_pos = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self.logits_indices = torch.zeros(max_logits, dtype=torch.int64, device=device)

    def invalidate_packed_meta_cache(self) -> None:
        self._packed_meta_valid = False

    def ensure_logits_capacity(self, total_num_logits: int) -> None:
        if total_num_logits <= self.logits_indices.shape[0]:
            return
        cap = max(total_num_logits, self.logits_indices.shape[0] * 2)
        self.expanded_idx_mapping = torch.zeros(
            cap, dtype=torch.int32, device=self.device
        )
        self.expanded_local_pos = torch.zeros(
            cap, dtype=torch.int32, device=self.device
        )
        self.logits_indices = torch.zeros(cap, dtype=torch.int64, device=self.device)

    def copy_packed_metadata_to_gpu(
        self,
        query_start_loc_full_np: np.ndarray,
        idx_mapping_np: np.ndarray,
        cu_num_logits_np: np.ndarray,
        num_reqs_padded: int,
        *,
        immutable_meta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_reqs = idx_mapping_np.shape[0]
        idx_bytes = idx_mapping_np.tobytes()
        qsl_ro = immutable_meta or not query_start_loc_full_np.flags.writeable
        cu_ro = immutable_meta or not cu_num_logits_np.flags.writeable
        if (
            self._packed_meta_valid
            and num_reqs == self._packed_meta_last_num_reqs
            and idx_bytes == self._packed_meta_last_idx_bytes
        ):
            qsl_same = (
                qsl_ro and query_start_loc_full_np is self._packed_meta_last_qsl_obj
            ) or (query_start_loc_full_np.tobytes() == self._packed_meta_last_qsl_bytes)
            if qsl_same:
                cu_same = (
                    cu_ro and cu_num_logits_np is self._packed_meta_last_cu_obj
                ) or (cu_num_logits_np.tobytes() == self._packed_meta_last_cu_bytes)
                if cu_same:
                    return (
                        self.query_start_loc[: num_reqs_padded + 1],
                        self.idx_mapping[:num_reqs],
                        self.cu_num_logits[: num_reqs + 1],
                    )

        qsl_len = self.max_num_reqs + 1
        slot = self._packed_meta_ring_idx & 7
        self._packed_meta_ring_idx = slot + 1
        stage_cpu = self._packed_meta_cpu_ring[slot]
        stage_np = self._packed_meta_cpu_np[slot]

        cu_offset = qsl_len + self.max_num_reqs
        total_copy_len = cu_offset + num_reqs + 1
        stage_np[:qsl_len] = query_start_loc_full_np
        stage_np[qsl_len : qsl_len + num_reqs] = idx_mapping_np
        stage_np[cu_offset:total_copy_len] = cu_num_logits_np
        self._packed_meta_gpu[:total_copy_len].copy_(
            stage_cpu[:total_copy_len], non_blocking=True
        )
        self._packed_meta_valid = True
        self._packed_meta_last_num_reqs = num_reqs
        self._packed_meta_last_idx_bytes = idx_bytes
        self._packed_meta_last_qsl_obj = query_start_loc_full_np if qsl_ro else None
        self._packed_meta_last_cu_obj = cu_num_logits_np if cu_ro else None
        self._packed_meta_last_qsl_bytes = query_start_loc_full_np.tobytes()
        self._packed_meta_last_cu_bytes = cu_num_logits_np.tobytes()
        return (
            self.query_start_loc[: num_reqs_padded + 1],
            self.idx_mapping[:num_reqs],
            self.cu_num_logits[: num_reqs + 1],
        )


@dataclass
class InputBatch:
    # batch_idx -> req_id
    req_ids: list[str]
    num_reqs: int
    num_reqs_after_padding: int

    # batch_idx -> req_state_idx
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    # Identical to idx_mapping except for spec decoding.
    expanded_idx_mapping: torch.Tensor
    # [total_num_logits] position within request for each logit
    expanded_local_pos: torch.Tensor

    # [num_reqs]
    # batch_idx -> num_scheduled_tokens
    num_scheduled_tokens: np.ndarray
    # sum(num_scheduled_tokens)
    num_tokens: int
    num_tokens_after_padding: int
    # Sum of draft tokens scheduled across requests.
    num_draft_tokens: int
    # [num_reqs] number of draft tokens scheduled for each request, if any.
    num_draft_tokens_per_req: np.ndarray | None

    # [num_reqs + 1]
    query_start_loc: torch.Tensor
    query_start_loc_np: np.ndarray
    # [num_reqs]
    seq_lens: torch.Tensor
    # [num_reqs] CPU upper bound on seq_lens (see CommonAttentionMetadata).
    seq_lens_cpu_upper_bound: torch.Tensor
    # [num_reqs]
    dcp_local_seq_lens: torch.Tensor | None
    # [num_reqs] CPU snapshots used by deferred PP postprocessing.
    num_computed_tokens_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    # [num_reqs] CPU bool array.
    is_prefilling_np: np.ndarray

    # [num_tokens_after_padding]
    input_ids: torch.Tensor
    # [num_tokens_after_padding]
    positions: torch.Tensor

    # [total_num_logits]
    logits_indices: torch.Tensor
    # [num_reqs + 1]
    cu_num_logits: torch.Tensor
    cu_num_logits_np: np.ndarray

    # Whether any requests in batch use structured output.
    has_structured_output_reqs: bool

    # [num_reqs_after_padding] per-request prompt length for prefix-anchored
    # sliding-window attention (optional).
    prefix_anchor_lens: torch.Tensor | None = None
    # CPU mask for requests whose scheduled chunk does not finish prefill.
    # Model-specific runners may use this to omit work whose outputs cannot be
    # consumed until a later chunk. None is equivalent to all False.
    is_incomplete_prefilling_np: np.ndarray | None = None
    # Dummy profiling and graph-capture inputs must never write KV slots.
    is_dummy_batch: bool = False
    # True when logits_indices == [0, 1, ..., num_tokens - 1] (zero-copy slice).
    logits_indices_is_identity: bool = False
    # Context bound a context-bucket graph is captured at; the attention
    # metadata is built for this length instead of the model's maximum.
    capture_context_len: int | None = None

    @classmethod
    def make_dummy(
        cls,
        num_reqs: int,
        num_tokens: int,
        input_buffers: InputBuffers,
        context_len: int | None = None,
    ) -> "InputBatch":
        """Dummy batch for profiling and graph capture.

        ``context_len`` (a context-bucket graph's bound) gives every request
        that sequence length; otherwise seq_len equals query_len.
        """
        assert 0 < num_reqs <= num_tokens
        device = input_buffers.device

        req_ids = [f"req_{i}_{random_uuid()}" for i in range(num_reqs)]
        idx_mapping_np = np.arange(num_reqs, dtype=np.int32)
        idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
        expanded_idx_mapping = idx_mapping
        expanded_local_pos = torch.zeros(num_reqs, dtype=torch.int32, device=device)

        num_scheduled_tokens = np.full(num_reqs, num_tokens // num_reqs, dtype=np.int32)
        num_scheduled_tokens[-1] += num_tokens % num_reqs
        assert int(num_scheduled_tokens.sum()) == num_tokens

        # seq_len equals to query_len
        input_buffers.seq_lens[:num_reqs] = num_tokens // num_reqs
        input_buffers.seq_lens[num_reqs - 1] += num_tokens % num_reqs
        # Pad for full CUDA graph mode.
        input_buffers.seq_lens[num_reqs:] = 0
        seq_lens = input_buffers.seq_lens[:num_reqs]

        query_start_loc_np = np.empty(num_reqs + 1, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens, out=query_start_loc_np[1:])
        input_buffers.invalidate_packed_meta_cache()
        input_buffers.query_start_loc[:1] = 0
        torch.cumsum(
            seq_lens, dim=0, out=input_buffers.query_start_loc[1 : num_reqs + 1]
        )
        # Pad for full CUDA graph mode.
        input_buffers.query_start_loc[num_reqs + 1 :] = num_tokens
        query_start_loc = input_buffers.query_start_loc[: num_reqs + 1]

        input_ids = input_buffers.input_ids[:num_tokens].zero_()
        positions = input_buffers.positions[:num_tokens].zero_()

        logits_indices = query_start_loc[1:] - 1
        cu_num_logits = torch.arange(num_reqs + 1, device=device, dtype=torch.int32)
        cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
        # Dummy: seq_len == query_len (fresh-prefill shape).
        seq_lens_cpu_upper_bound = torch.from_numpy(num_scheduled_tokens.copy())
        num_computed_tokens_np = np.zeros(num_reqs, dtype=np.int32)
        if context_len is not None:
            assert context_len >= int(num_scheduled_tokens.max())
            # query_start_loc above already holds the query offsets.
            input_buffers.seq_lens[:num_reqs] = context_len
            seq_lens_cpu_upper_bound = torch.full(
                (num_reqs,), context_len, dtype=torch.int32
            )
            num_computed_tokens_np = context_len - num_scheduled_tokens
        return cls(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens,
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
            num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
            is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),
            input_ids=input_ids,
            positions=positions,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=False,
            is_dummy_batch=True,
            capture_context_len=context_len,
        )


@triton.jit
def _prepare_prefill_inputs_kernel(
    input_ids_ptr,
    next_prefill_tokens_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prefill_lens_ptr,
    num_computed_tokens_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    prefill_len = tl.load(prefill_lens_ptr + req_state_idx)
    num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
    if num_computed >= prefill_len:
        # Not prefill.
        return

    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start

    request_ptr = all_token_ids_ptr + req_state_idx * all_token_ids_stride
    for i in range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        tokens = tl.load(request_ptr + num_computed + block, mask=mask)
        tl.store(input_ids_ptr + query_start + block, tokens, mask=mask)

    next_pos = num_computed + query_len
    if next_pos < prefill_len:
        next_token = tl.load(request_ptr + next_pos)
        tl.store(next_prefill_tokens_ptr + req_state_idx, next_token)


def prepare_prefill_inputs(
    input_ids: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    all_token_ids: torch.Tensor,
    prefill_len: torch.Tensor,
    num_computed_tokens: torch.Tensor,
) -> None:
    num_reqs = idx_mapping.shape[0]
    _prepare_prefill_inputs_kernel[(num_reqs,)](
        input_ids,
        next_prefill_tokens,
        idx_mapping,
        query_start_loc,
        all_token_ids,
        all_token_ids.stride(0),
        prefill_len,
        num_computed_tokens,
        BLOCK_SIZE=1024,
    )


@triton.jit
def _prepare_pos_seq_lens_kernel(
    pos_ptr,
    seq_lens_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    num_computed_tokens_ptr,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    req_id = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_id == num_reqs:
        # Pad unused seq_lens as 0 for full CUDA graphs.
        for i in tl.range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)

    start = tl.load(query_start_loc_ptr + req_id)
    end = tl.load(query_start_loc_ptr + req_id + 1)
    query_len = end - start

    seq_len = num_computed_tokens + query_len
    tl.store(seq_lens_ptr + req_id, seq_len)

    for i in tl.range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        pos = num_computed_tokens + block
        tl.store(pos_ptr + start + block, pos, mask=mask)


def prepare_pos_seq_lens(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    pos: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    num_reqs = idx_mapping.shape[0]
    # NOTE(woosuk): We do +1 because the last thread block is used
    # to pad unused seq_lens as 0 for full CUDA graphs.
    _prepare_pos_seq_lens_kernel[(num_reqs + 1,)](
        pos,
        seq_lens,
        idx_mapping,
        query_start_loc,
        num_computed_tokens,
        seq_lens.shape[0],
        BLOCK_SIZE=1024,
    )


@triton.jit
def _combine_sampled_and_draft_tokens_kernel(
    input_ids_ptr,
    idx_mapping_ptr,
    last_sampled_tokens_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    prefill_len_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    cu_num_logits_ptr,
    logits_indices_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)

    # Get the number of logits and draft tokens.
    cu_num_logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    cu_num_logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = cu_num_logits_end - cu_num_logits_start
    num_draft_tokens = num_logits - 1

    # Compute the logits indices.
    block = tl.arange(0, BLOCK_SIZE)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    logits_start = query_end - num_logits
    tl.store(
        logits_indices_ptr + cu_num_logits_start + block,
        logits_start + block,
        mask=block < num_logits,
    )

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    if seq_len <= prefill_len:
        # Handling prefill tokens. No sampled or draft tokens.
        return

    # Write the last sampled token ID to input_ids.
    last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
    tl.store(input_ids_ptr + query_end - num_logits, last_token_id)

    # Write the draft tokens (if any) to input_ids.
    if num_draft_tokens > 0:
        mask = block < num_draft_tokens
        draft_tokens = tl.load(
            draft_tokens_ptr + req_state_idx * draft_tokens_stride + block,
            mask=mask,
        )
        tl.store(
            input_ids_ptr + query_end - num_draft_tokens + block,
            draft_tokens,
            mask=mask,
        )


def combine_sampled_and_draft_tokens(
    input_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_logits: int,
) -> torch.Tensor:
    # use idx_mapping.shape[0] for actual request count
    num_reqs = idx_mapping.shape[0]
    num_speculative_steps = draft_tokens.shape[-1]

    logits_indices = torch.empty(
        num_logits,
        dtype=torch.int64,
        device=input_ids.device,
    )
    _combine_sampled_and_draft_tokens_kernel[(num_reqs,)](
        input_ids,
        idx_mapping,
        last_sampled_tokens,
        query_start_loc,
        seq_lens,
        prefill_len,
        draft_tokens,
        draft_tokens.stride(0),
        cu_num_logits,
        logits_indices,
        # NOTE(woosuk): Add 1 to ensure the block can cover the last sampled token
        # in addition to all draft tokens.
        BLOCK_SIZE=triton.next_power_of_2(num_speculative_steps + 1),
    )
    return logits_indices


@triton.jit
def _get_num_sampled_and_rejected_kernel(
    num_sampled_ptr,
    num_rejected_ptr,
    seq_lens_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    is_chunked_prefilling = seq_len < prefill_len

    num_sampled = tl.load(num_sampled_ptr + batch_idx)
    num_sampled = tl.where(is_chunked_prefilling, 0, num_sampled)
    tl.store(num_sampled_ptr + batch_idx, num_sampled)

    logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = logits_end - logits_start

    num_rejected = num_logits - num_sampled
    num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
    tl.store(num_rejected_ptr + batch_idx, num_rejected)


def get_num_sampled_and_rejected(
    num_sampled: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
    out_num_rejected: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = idx_mapping.shape[0]
    if (
        out_num_rejected is not None
        and out_num_rejected.shape[0] >= num_reqs
        and out_num_rejected.dtype == num_sampled.dtype
        and out_num_rejected.device == num_sampled.device
    ):
        num_rejected = out_num_rejected[:num_reqs]
    else:
        num_rejected = torch.empty_like(num_sampled)
    _get_num_sampled_and_rejected_kernel[(num_reqs,)](
        num_sampled,
        num_rejected,
        seq_lens,
        cu_num_logits,
        idx_mapping,
        prefill_len,
    )
    return num_sampled, num_rejected


@triton.jit
def _post_update_kernel(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    sampled_tokens_ptr,
    sampled_tokens_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    num_accepted_out_ptr,
    replay_accepted_out_ptr,
    cu_num_logits_ptr,
    COMPUTE_NUM_REJECTED: tl.constexpr = False,
):
    req_id = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    if req_state_idx < 0:
        return

    total_len = tl.load(total_len_ptr + req_state_idx)
    num_sampled = tl.load(num_sampled_ptr + req_id)
    if COMPUTE_NUM_REJECTED:
        logits_start = tl.load(cu_num_logits_ptr + req_id)
        logits_end = tl.load(cu_num_logits_ptr + req_id + 1)
        num_rejected = (logits_end - logits_start) - num_sampled
        tl.store(num_rejected_ptr + req_id, num_rejected)
    else:
        num_rejected = tl.load(num_rejected_ptr + req_id)

    if num_accepted_out_ptr is not None:
        accepted_val = tl.maximum(num_sampled, 1)
        tl.store(num_accepted_out_ptr + req_state_idx, accepted_val)
        if replay_accepted_out_ptr is not None:
            tl.store(replay_accepted_out_ptr + req_state_idx, accepted_val)

    if num_sampled > 0:
        token_id = tl.load(
            sampled_tokens_ptr + req_id * sampled_tokens_stride + num_sampled - 1
        )
        tl.store(last_sampled_tokens_ptr + req_state_idx, token_id)
        tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)

    for i in range(num_sampled):
        token_id = tl.load(sampled_tokens_ptr + req_id * sampled_tokens_stride + i)
        tl.store(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + total_len + i,
            token_id,
        )

        if output_bin_counts_ptr is not None:
            token_ptr = (
                output_bin_counts_ptr
                + req_state_idx * output_bin_counts_stride
                + token_id
            )
            count = tl.load(token_ptr)
            tl.store(token_ptr, count + 1)

    if query_start_loc_ptr is None:
        query_len = 0
    else:
        query_start = tl.load(query_start_loc_ptr + req_id)
        query_end = tl.load(query_start_loc_ptr + req_id + 1)
        query_len = query_end - query_start

    computed_delta = query_len - num_rejected
    if computed_delta != 0:
        num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
        tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta)


def post_update(
    # [num_reqs] batch_idx -> request-state index; negative means skip.
    idx_mapping: torch.Tensor,
    # [max_num_reqs]
    num_computed_tokens: torch.Tensor,
    # [max_num_reqs]
    last_sampled_tokens: torch.Tensor,
    # [max_num_reqs, vocab_size]
    output_bin_counts: torch.Tensor | None,
    # [num_reqs, num_speculative_steps + 1]
    sampled_tokens: torch.Tensor,
    # [num_reqs]
    num_sampled: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    # [num_reqs + 1]
    query_start_loc: torch.Tensor | None,
    # [max_num_reqs, max_model_len]
    all_token_ids: torch.Tensor,
    # [max_num_reqs]
    total_len: torch.Tensor,
    # Optional fused Mamba / GDN replay accepted-count outputs.
    num_accepted_out: torch.Tensor | None = None,
    replay_accepted_out: torch.Tensor | None = None,
    # Optional fused num_rejected computation for non-prefilling batches.
    cu_num_logits: torch.Tensor | None = None,
) -> None:
    num_reqs = idx_mapping.shape[0]
    compute_num_rejected = cu_num_logits is not None
    _post_update_kernel[(num_reqs,)](
        idx_mapping,
        num_computed_tokens,
        last_sampled_tokens,
        output_bin_counts,
        output_bin_counts.stride(0) if output_bin_counts is not None else 0,
        sampled_tokens,
        sampled_tokens.stride(0),
        num_sampled,
        num_rejected,
        query_start_loc,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        num_accepted_out,
        replay_accepted_out,
        cu_num_logits if compute_num_rejected else num_rejected,
        COMPUTE_NUM_REJECTED=compute_num_rejected,
        num_warps=1,
    )


@triton.jit
def _post_update_num_computed_tokens_kernel(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    query_start_loc_ptr,
):
    batch_id = tl.program_id(0)
    query_start = tl.load(query_start_loc_ptr + batch_id)
    query_end = tl.load(query_start_loc_ptr + batch_id + 1)
    query_len = query_end - query_start

    req_state_idx = tl.load(idx_mapping_ptr + batch_id)
    num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
    tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + query_len)


def post_update_num_computed_tokens(
    # [num_reqs]
    idx_mapping: torch.Tensor,
    # [max_num_reqs]
    num_computed_tokens: torch.Tensor,
    # [num_reqs + 1]
    query_start_loc: torch.Tensor,
) -> None:
    num_reqs = idx_mapping.shape[0]
    _post_update_num_computed_tokens_kernel[(num_reqs,)](
        idx_mapping,
        num_computed_tokens,
        query_start_loc,
    )


@triton.jit
def _expand_idx_mapping_kernel(
    idx_mapping_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    cu_num_logits_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_tokens = end_idx - start_idx

    block = tl.arange(0, BLOCK_SIZE)
    mask = block < num_tokens
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    tl.store(expanded_idx_mapping_ptr + start_idx + block, req_state_idx, mask=mask)
    tl.store(expanded_local_pos_ptr + start_idx + block, block, mask=mask)


def expand_idx_mapping(
    idx_mapping: torch.Tensor,
    total_num_logits: int,
    cu_num_logits: torch.Tensor,
    max_expand_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = idx_mapping.shape[0]
    expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)
    expanded_local_pos = torch.empty(
        total_num_logits, dtype=torch.int32, device=idx_mapping.device
    )
    _expand_idx_mapping_kernel[(num_reqs,)](
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        cu_num_logits,
        BLOCK_SIZE=triton.next_power_of_2(max_expand_len),
    )
    return expanded_idx_mapping, expanded_local_pos


@triton.jit
def _prepare_batch_inputs_fused_kernel(
    pos_ptr,
    seq_lens_ptr,
    input_ids_ptr,
    logits_indices_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    prefill_len_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    max_num_reqs,
    POS_BLOCK_SIZE: tl.constexpr,
    LOGITS_BLOCK_SIZE: tl.constexpr,
    EXPAND_MAPPING: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if batch_idx == num_reqs:
        for i in tl.range(num_reqs, max_num_reqs, POS_BLOCK_SIZE):
            block = i + tl.arange(0, POS_BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)

    start = tl.load(query_start_loc_ptr + batch_idx)
    end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = end - start

    seq_len = num_computed_tokens + query_len
    tl.store(seq_lens_ptr + batch_idx, seq_len)

    for i in tl.range(0, query_len, POS_BLOCK_SIZE):
        block = i + tl.arange(0, POS_BLOCK_SIZE)
        mask = block < query_len
        pos = (num_computed_tokens + block).to(tl.int64)
        tl.store(pos_ptr + start + block, pos, mask=mask)

    cu_start = tl.load(cu_num_logits_ptr + batch_idx)
    cu_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = cu_end - cu_start

    l_block = tl.arange(0, LOGITS_BLOCK_SIZE)
    l_mask = l_block < num_logits
    if EXPAND_MAPPING:
        tl.store(
            expanded_idx_mapping_ptr + cu_start + l_block,
            req_state_idx,
            mask=l_mask,
        )
        tl.store(
            expanded_local_pos_ptr + cu_start + l_block,
            l_block,
            mask=l_mask,
        )

    logits_start = end - num_logits
    tl.store(
        logits_indices_ptr + cu_start + l_block,
        (logits_start + l_block).to(tl.int64),
        mask=l_mask,
    )

    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    if seq_len <= prefill_len:
        return

    last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
    tl.store(input_ids_ptr + logits_start, last_token_id)

    num_draft_tokens = num_logits - 1
    if num_draft_tokens > 0:
        d_mask = l_block < num_draft_tokens
        draft_toks = tl.load(
            draft_tokens_ptr + req_state_idx * draft_tokens_stride + l_block,
            mask=d_mask,
        )
        tl.store(
            input_ids_ptr + end - num_draft_tokens + l_block,
            draft_toks,
            mask=d_mask,
        )


def prepare_batch_inputs_fused(
    input_buffers: InputBuffers,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_tokens: torch.Tensor,
    total_num_logits: int,
    max_query_len: int,
    has_draft_tokens: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_reqs = idx_mapping.shape[0]
    input_buffers.ensure_logits_capacity(total_num_logits)
    logits_indices = input_buffers.logits_indices[:total_num_logits]
    if has_draft_tokens:
        expanded_idx_mapping = input_buffers.expanded_idx_mapping[:total_num_logits]
        expanded_local_pos = input_buffers.expanded_local_pos[:total_num_logits]
    else:
        expanded_idx_mapping = idx_mapping
        expanded_local_pos = input_buffers.zero_local_pos[:num_reqs]

    num_speculative_steps = draft_tokens.shape[-1]
    logits_block_size = triton.next_power_of_2(max(num_speculative_steps + 1, 1))
    if max_query_len <= 128 and input_buffers.max_num_reqs <= 128:
        pos_block_size = triton.next_power_of_2(
            max(max_query_len, input_buffers.max_num_reqs, 32)
        )
        num_warps = 1
    else:
        pos_block_size = 1024
        num_warps = 4

    _prepare_batch_inputs_fused_kernel[(num_reqs + 1,)](
        input_buffers.positions,
        input_buffers.seq_lens,
        input_buffers.input_ids,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        idx_mapping,
        query_start_loc,
        cu_num_logits,
        num_computed_tokens,
        last_sampled_tokens,
        prefill_len,
        draft_tokens,
        draft_tokens.stride(0),
        input_buffers.seq_lens.shape[0],
        POS_BLOCK_SIZE=pos_block_size,
        LOGITS_BLOCK_SIZE=logits_block_size,
        EXPAND_MAPPING=has_draft_tokens,
        num_warps=num_warps,
    )
    return expanded_idx_mapping, expanded_local_pos, logits_indices

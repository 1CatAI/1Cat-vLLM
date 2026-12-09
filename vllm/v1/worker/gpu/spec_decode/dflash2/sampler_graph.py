# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-side compact/reference dispatch for uniform DFlash2 verifier batches."""

from copy import copy
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.distributed.parallel_state import graph_capture
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.sample.ops.topk_topp_triton import sort_topk_with_vocab_ties
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    dflash2_sparse_topk_rejection_sample,
    rejection_sample,
)

logger = init_logger(__name__)

ROWS_PER_REQUEST = 8
SUPPORTED_ROWS_PER_REQUEST = (8, 16)
# Up to 8 requests share one (prefix, reference, compact) CUDA graph memory
# pool triple (captured from max_reqs down to 1 so smaller batches reuse pools).
MAX_GRAPH_REQUESTS = 8
MAX_GRAPHS = 24
# Capture allocates outside the budget. Reserve ~1.5 GiB headroom so C=8 graph
# capture succeeds reliably on 32 GiB cards (both NVFP4 and FP8).
CAPTURE_HEADROOM_BYTES = 3 << 29
_REQ_PARAM_KEYS = ("temperature", "top_k", "top_p", "min_p", "seeds")
_PEN_PARAM_KEYS = ("repetition_penalty", "frequency_penalty", "presence_penalty")
_EXPECTED_CU_NP: dict[tuple[int, int], np.ndarray] = {
    (reqs, rows_per_req): np.arange(reqs + 1, dtype=np.int32) * rows_per_req
    for rows_per_req in SUPPORTED_ROWS_PER_REQUEST
    for reqs in range(1, MAX_GRAPH_REQUESTS + 1)
}
_DF2_MR_IPC_BYTES = 2 * 4 * 64 * 24 * 16  # 196,608 B (192 KiB)
_DF2_MR_IPC_CACHE: dict[int, tuple[list[int], torch.Tensor] | None] = {}

if hasattr(torch.ops._C, "sm70_dflash2_tp4_merge_and_reject_multi_out"):

    @torch.library.register_fake("_C::sm70_dflash2_tp4_merge_and_reject_multi_out")
    def _sm70_dflash2_tp4_merge_and_reject_multi_out_fake(
        out_sampled,
        out_num_sampled,
        any_ref,
        req_ref_i32,
        row_certified_i32,
        row_ref_bool,
        counters,
        local_vals,
        local_ids,
        draft_ids,
        draft_logits,
        draft_sampled,
        positions,
        idx_mapping,
        temperatures,
        top_ps,
        seeds,
        buffers,
        seq,
        rank,
        use_fp64,
    ):
        return None


def _get_dflash2_mr_ipc(
    device: torch.device, runtime: Any
) -> tuple[list[int], torch.Tensor] | None:
    dev_idx = -1 if device.index is None else int(device.index)
    if dev_idx in _DF2_MR_IPC_CACHE:
        return _DF2_MR_IPC_CACHE[dev_idx]
    if torch.cuda.is_current_stream_capturing():
        return None
    if not (
        hasattr(torch.ops._C, "sm70_dflash2_tp4_merge_and_reject_multi_out")
        and hasattr(torch.ops._C, "sm70_dflash2_init_ipc_buffer")
    ):
        _DF2_MR_IPC_CACHE[dev_idx] = None
        return None
    try:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        group = get_tp_group().cpu_group
        with torch.accelerator.device_index(dev_idx):
            ptrs = CustomAllreduce.create_shared_buffer(
                _DF2_MR_IPC_BYTES, group=group, peer_ranks={0, 1, 2, 3}
            )
            buffers = [int(p) if p else 0 for p in ptrs]
            if not all(buffers):
                _DF2_MR_IPC_CACHE[dev_idx] = None
                return None
            rk = int(runtime.logical_rank)
            torch.ops._C.sm70_dflash2_init_ipc_buffer(buffers[rk], 0, _DF2_MR_IPC_BYTES)
            seq = torch.zeros(MAX_GRAPH_REQUESTS, dtype=torch.int32, device=device)
            torch.accelerator.synchronize(device)
        dist.barrier(group=group)
        res = (buffers, seq)
        _DF2_MR_IPC_CACHE[dev_idx] = res
        return res
    except Exception:
        _DF2_MR_IPC_CACHE[dev_idx] = None
        return None


@triton.jit
def _prepare_hidden(
    hidden,
    fixed_hidden,
    dense,
    dense_pointer,
    hidden_size: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(
        fixed_hidden + offsets,
        tl.load(hidden + offsets, offsets < hidden_size, 0),
        offsets < hidden_size,
    )
    if tl.program_id(0) == 0:
        tl.store(dense_pointer, dense.to(tl.int64))


@triton.jit
def _prepare_request(
    inputs,
    fixed_inputs,
    positions,
    fixed_positions,
    source_mapping,
    mapping,
    expanded,
    ids,
    fixed_ids,
    values,
    fixed_values,
    src_temp,
    dst_temp,
    src_topk,
    dst_topk,
    src_topp,
    dst_topp,
    src_minp,
    dst_minp,
    src_seeds,
    dst_seeds,
    src_rep,
    dst_rep,
    src_freq,
    dst_freq,
    src_pres,
    dst_pres,
    sparse_size: tl.constexpr,
    source_sparse_stride: tl.constexpr,
    fixed_sparse_stride: tl.constexpr,
    rows: tl.constexpr,
    block: tl.constexpr,
    COPY_PARAMS: tl.constexpr,
    COPY_PENALTIES: tl.constexpr,
):
    index = tl.program_id(0)
    request = tl.load(source_mapping + index)
    offsets = tl.arange(0, block)
    first = index * rows
    tl.store(
        fixed_ids + request * fixed_sparse_stride + offsets,
        tl.load(
            ids + request * source_sparse_stride + offsets, offsets < sparse_size, 0
        ),
        offsets < sparse_size,
    )
    tl.store(
        fixed_values + request * fixed_sparse_stride + offsets,
        tl.load(
            values + request * source_sparse_stride + offsets, offsets < sparse_size, 0
        ),
        offsets < sparse_size,
    )
    tl.store(mapping + index, request)
    tl.store(expanded + first + offsets, request, offsets < rows)
    tl.store(
        fixed_inputs + first + offsets,
        tl.load(inputs + first + offsets, offsets < rows, 0),
        offsets < rows,
    )
    tl.store(
        fixed_positions + first + offsets,
        tl.load(positions + first + offsets, offsets < rows, 0),
        offsets < rows,
    )
    if COPY_PARAMS:
        tl.store(dst_temp + request, tl.load(src_temp + request))
        tl.store(dst_topk + request, tl.load(src_topk + request))
        tl.store(dst_topp + request, tl.load(src_topp + request))
        tl.store(dst_minp + request, tl.load(src_minp + request))
        tl.store(dst_seeds + request, tl.load(src_seeds + request))
        if COPY_PENALTIES:
            tl.store(dst_rep + request, tl.load(src_rep + request))
            tl.store(dst_freq + request, tl.load(src_freq + request))
            tl.store(dst_pres + request, tl.load(src_pres + request))


@triton.jit
def _copy_dense_slot(
    source_pointer,
    destination,
    mapping,
    guard_ptr,
    destination_stride: tl.constexpr,
    slot_size: tl.constexpr,
    block: tl.constexpr,
    HAS_GUARD: tl.constexpr = False,
):
    # The source address is refreshed with the current request's inputs.
    # Only the reference branch reads dense proposals; compact rounds incur
    # no full-vocabulary copy, and inactive request slots are never copied.
    if HAS_GUARD:  # noqa: SIM102
        if tl.load(guard_ptr) == 0:
            return
    source = tl.load(source_pointer).to(destination.dtype)
    request = tl.load(mapping + tl.program_id(0))
    offsets = tl.program_id(1) * block + tl.arange(0, block)
    values = tl.load(source + request * slot_size + offsets, offsets < slot_size, 0)
    tl.store(
        destination + request * destination_stride + offsets,
        values,
        offsets < slot_size,
    )


@triton.jit
def _prepare_predicated_ref_flags_kernel(
    flags_ptr,
    any_ref_ptr,
    req_ref_i32_ptr,
    row_certified_i32_ptr,
    row_ref_bool_ptr,
    counters_ptr,
    NUM_REQS: tl.constexpr,
    ROWS_PER_REQ: tl.constexpr,
):
    # Single-CTA reduction over <= 64 rows to populate predicated fallback
    # masks for the plain CUDA graph (no CUDA conditional-graph node).
    any_ref = tl.zeros((), dtype=tl.int32)
    r_offs = tl.arange(0, ROWS_PER_REQ)
    for req in tl.static_range(NUM_REQS):
        base = req * ROWS_PER_REQ
        row_flags = tl.load(flags_ptr + base + r_offs).to(tl.int32)
        req_ref = (tl.sum(row_flags, axis=0) > 0).to(tl.int32)
        tl.store(req_ref_i32_ptr + req, req_ref)
        tl.store(row_certified_i32_ptr + base + r_offs, 1 - req_ref)
        tl.store(row_ref_bool_ptr + base + r_offs, req_ref > 0)
        any_ref = any_ref | req_ref
    tl.store(any_ref_ptr, any_ref)
    cur = tl.load(counters_ptr + any_ref)
    tl.store(counters_ptr + any_ref, cur + 1)


@triton.jit
def _masked_temperature_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temp_ptr,
    row_ref_bool_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(row_ref_bool_ptr + row) == 0:
        return
    req = tl.load(expanded_idx_mapping_ptr + row)
    temp = tl.load(temp_ptr + req).to(tl.float32)
    if temp == 0.0 or temp == 1.0:
        return
    block_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < vocab_size
    logits = tl.load(logits_ptr + row * logits_stride + offsets, mask=mask)
    tl.store(logits_ptr + row * logits_stride + offsets, logits / temp, mask=mask)


def _volta_cuda128_conditional_graph_stall(device: torch.device) -> bool:
    """Return True on Volta SM70 + CUDA >= 12.8 where conditional graph nodes
    force an 8-kernel submission stall across concurrent graphs (~+2 ms/round)."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (7, 0):
        return False
    cuda_ver = getattr(torch.version, "cuda", None) or ""
    ver_parts = cuda_ver.split(".")
    try:
        return len(ver_parts) >= 2 and (
            int(ver_parts[0]),
            int(ver_parts[1]),
        ) >= (12, 8)
    except ValueError:
        return False


def _resolve_predicated_plain_backend(model: Any, hidden: torch.Tensor):
    """Return (lm_head_weight, valid_vocab, hcx_runtime, resolve_op) if supported."""
    if not (
        hasattr(torch.ops._C, "sm70_hcx_masked_allgather_f16_to_f32_out")
        and hasattr(torch.ops._C, "sm70_fp16_masked_head_out")
    ):
        return None
    try:
        from vllm.models.qwen4_exp.nvidia.sm70_hcx import current_hcx_runtime

        runtime = current_hcx_runtime()
    except Exception:
        runtime = None
    if runtime is None or not runtime.enabled or not runtime.full:
        return None
    lm_model = getattr(model, "language_model", model)
    lm_head = getattr(lm_model, "lm_head", None)
    if lm_head is None:
        return None
    base_head = getattr(lm_head, "head", lm_head)
    weight = getattr(base_head, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dtype != torch.float16
        or weight.ndim != 2
        or weight.shape[1] not in (2048, 2560, 5120)
        or weight.shape[0] % 32 != 0
        or weight.shape[1] != hidden.shape[-1]
    ):
        return None
    lp = getattr(lm_model, "logits_processor", None)
    if lp is not None and (
        getattr(lp, "scale", 1.0) != 1.0 or getattr(lp, "soft_cap", None) is not None
    ):
        return None
    try:
        import vllm._sm70_router_C  # noqa: F401

        resolve_op = getattr(
            getattr(torch.ops, "vllm_sm70_router", None),
            "resolve_reference_rows_out",
            None,
        )
    except Exception:
        resolve_op = None
    if resolve_op is None:
        return None
    valid_vocab = int(getattr(base_head, "org_vocab_size", weight.shape[0] * 4))
    return weight, valid_vocab, runtime, resolve_op


def _capture_headroom_bytes(requests: int, total_bytes: int, has_pools: bool) -> int:
    # Shared graph pools size once at the largest captured batch; smaller
    # batches (and C=1 on 16 GiB V100 with ~1.3 GiB free) need far less
    # driver headroom than the 1.5 GiB reserve tuned for C=8 on 32 GiB cards.
    if requests <= 1:
        return 256 << 20
    if has_pools and requests <= 4:
        return 256 << 20
    if requests <= 2:
        return 384 << 20
    if requests <= 4:
        return 512 << 20
    return CAPTURE_HEADROOM_BYTES if total_bytes >= (24 << 30) else (1024 << 20)


def _capture_headroom(
    device: torch.device, requests: int = MAX_GRAPH_REQUESTS, has_pools: bool = False
) -> bool:
    free, total = torch.cuda.mem_get_info(device)
    idle = torch.accelerator.memory_reserved(device) - (
        torch.accelerator.memory_allocated(device)
    )
    need = _capture_headroom_bytes(requests, total, has_pools)
    return free + idle >= need


def _all_ranks_support(status: int) -> bool:
    # Capability disagreement must select the existing sampler on every rank.
    # This is a capture-time CPU collective, never a per-round GPU fence.
    with torch.inference_mode(False):
        unsupported = torch.tensor(int(status != 0), dtype=torch.int32)
        dist.all_reduce(
            unsupported, op=dist.ReduceOp.MAX, group=get_tp_group().cpu_group
        )
    return unsupported.item() == 0


def _snapshot_sampling_inputs(
    sampler: Any,
) -> tuple[Any, dict[str, tuple[Any, torch.Tensor]]]:
    """Give this graph fixed addresses without changing eager sampling state."""
    view = copy(sampler)
    copies: dict[str, tuple[Any, torch.Tensor]] = {}
    for state_name, names in (
        ("sampling_states", ("temperature", "top_k", "top_p", "min_p", "seeds")),
        (
            "penalties_state",
            ("repetition_penalty", "frequency_penalty", "presence_penalty"),
        ),
    ):
        source_state = getattr(sampler, state_name)
        state = copy(source_state)
        for name in names:
            source = getattr(source_state, name, None)
            if source is None:
                continue
            tensor = source.gpu.clone()
            field = copy(source)
            field.gpu = tensor
            setattr(state, name, field)
            copies[name] = (source, tensor)
        setattr(view, state_name, state)
    return view, copies


class _RejectionGraph:
    def __init__(
        self,
        model,
        speculator,
        rejection,
        hidden,
        batch,
        sparse,
        penalties,
        has_top_p: bool = True,
        rows_per_request: int = ROWS_PER_REQUEST,
    ):
        self.requests = batch.num_reqs
        self.rows_per_request = rows_per_request
        # Penalties and top_p presence are trace constants.
        self.penalties = penalties
        self.has_top_p = has_top_p
        rows = self.requests * self.rows_per_request
        self.hidden = torch.empty_like(hidden)
        self.inputs = torch.empty_like(batch.input_ids[:rows])
        self.positions = torch.empty_like(batch.positions[:rows])
        # MRv2 allocates expanded metadata anew every round. Keep graph inputs
        # independent of those allocations and preserve the original slot ID.
        self.mapping = batch.idx_mapping[: self.requests].clone()
        self.expanded = batch.expanded_idx_mapping[:rows].clone()
        self.local = torch.arange(
            self.rows_per_request,
            dtype=batch.expanded_local_pos.dtype,
            device=hidden.device,
        ).repeat(self.requests)
        self.cu = batch.cu_num_logits[: self.requests + 1].clone()
        self.request_indices = batch.idx_mapping_np.copy()
        self.rejection = rejection
        self.sampler, self._parameter_copies = _snapshot_sampling_inputs(
            rejection.sampler
        )
        self.model = model
        self.speculator = speculator
        self.sparse = tuple(torch.empty_like(t) for t in sparse)
        dense = speculator.draft_logits
        if self.requests == 1:
            # Alias the one private proposal slot for every state index while
            # preserving the original request mapping. Dense kernels accept
            # stride(0)==0; no other request slot is read.
            self.draft_slot = dense.new_empty((1, *dense.shape[1:]))
            self.draft_logits = self.draft_slot.expand(dense.shape[0], -1, -1)
        else:
            # Every replay refills the slots it reads, so graphs can share this.
            shared = getattr(rejection, "_sm70_dflash2_graph_draft_logits", None)
            if shared is None or shared.shape != dense.shape:
                shared = dense.new_empty(dense.shape)
                rejection._sm70_dflash2_graph_draft_logits = shared
            self.draft_logits = shared
        self.dense_pointer = self.inputs.new_empty(1, dtype=torch.int64)
        self.output = self.inputs.new_empty(
            (self.requests, self.rows_per_request), dtype=torch.int64
        )
        self.count = self.inputs.new_empty(self.requests, dtype=torch.int32)
        self._out_ring = [torch.empty_like(self.output) for _ in range(4)]
        self._cnt_ring = [torch.empty_like(self.count) for _ in range(4)]
        self._ring_idx = 0
        self.counters = self.inputs.new_zeros(2, dtype=torch.int64)
        self.request_id: tuple[Any, ...] | None = None
        self._predicated_backend = _resolve_predicated_plain_backend(model, hidden)
        self.use_predicated_plain = self._predicated_backend is not None
        if self.use_predicated_plain:
            self.any_ref = self.inputs.new_zeros(1, dtype=torch.int32)
            self.req_ref_i32 = self.inputs.new_zeros(self.requests, dtype=torch.int32)
            self.row_certified_i32 = self.inputs.new_ones(rows, dtype=torch.int32)
            self.row_ref_bool = self.inputs.new_zeros(rows, dtype=torch.bool)
            self.expanded_topk = self.inputs.new_empty(rows, dtype=torch.int32)
            self.expanded_topp = self.inputs.new_empty(rows, dtype=torch.float32)
            weight, _, _, _ = self._predicated_backend
            local_vocab = int(weight.shape[0])
            full_vocab = local_vocab * 4
            scratch = getattr(rejection, "_sm70_dflash2_predicated_scratch", None)
            if (
                scratch is None
                or scratch[0].shape[0] < rows
                or scratch[0].shape[1] != local_vocab
            ):
                local_buf = torch.empty(
                    (rows, local_vocab), dtype=torch.float16, device=hidden.device
                )
                full_buf = torch.empty(
                    (rows, full_vocab), dtype=torch.float32, device=hidden.device
                )
                scratch = (local_buf, full_buf)
                rejection._sm70_dflash2_predicated_scratch = scratch
            self._local_logits_f16 = scratch[0][:rows]
            self._full_logits_f32 = scratch[1][:rows]
        else:
            self.any_ref = None
            self.req_ref_i32 = None
            self.row_certified_i32 = None
            self.row_ref_bool = None
            self.expanded_topk = None
            self.expanded_topp = None
            self._local_logits_f16 = None
            self._full_logits_f32 = None
        self._fused_lm_head = None
        self._mr_ipc: tuple[list[int], torch.Tensor] | None = None
        self._use_fused_tp4_merge_reject = False
        has_mr_op = (
            hasattr(torch.ops._C, "sm70_dflash2_tp4_merge_and_reject_out")
            if self.requests == 1
            else hasattr(torch.ops._C, "sm70_dflash2_tp4_merge_and_reject_multi_out")
        )
        if (
            self.use_predicated_plain
            and 1 <= self.requests <= MAX_GRAPH_REQUESTS
            and self.rows_per_request == 8
            and not self.penalties
            and has_mr_op
            and int(self.sampler.sampling_states.vocab_size) < (1 << 24)
            and self.sparse[0].ndim == 3
            and self.sparse[0].shape[1] == 7
            and 1 <= self.sparse[0].shape[2] <= 64
            and self.sparse[0].dtype == torch.int64
            and self.sparse[1].dtype == torch.float32
            and self.inputs.dtype == torch.int32
            and self.positions.dtype == torch.int64
            and self.mapping.dtype == torch.int32
        ):
            lm_model = getattr(model, "language_model", model)
            lm_head = getattr(lm_model, "lm_head", None)
            if (
                lm_head is not None
                and hasattr(lm_head, "maybe_get_sm70_dflash2_top20")
                and getattr(lm_head, "bias", None) is None
            ):
                if self.requests == 1:
                    self._fused_lm_head = lm_head
                else:
                    assert self._predicated_backend is not None
                    _, _, runtime, _ = self._predicated_backend
                    mr_ipc = _get_dflash2_mr_ipc(hidden.device, runtime)
                    if mr_ipc is not None:
                        self._mr_ipc = mr_ipc
                        self._fused_lm_head = lm_head
        # `reference` and `compact` are mutually exclusive conditional branches
        # attached to `prefix`, so they can safely share one branch pool.
        pools = getattr(rejection, "_sm70_dflash2_graph_pools", None)
        if pools is None:
            pools = tuple(torch.cuda.graph_pool_handle() for _ in range(2))
            rejection._sm70_dflash2_graph_pools = pools
        self.pools = pools
        self.ids: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.fallback: Any = None
        self.prefix = torch.cuda.CUDAGraph(keep_graph=not self.use_predicated_plain)
        self.reference = (
            None if self.use_predicated_plain else torch.cuda.CUDAGraph(keep_graph=True)
        )
        self.compact = (
            None if self.use_predicated_plain else torch.cuda.CUDAGraph(keep_graph=True)
        )
        self._has_cpp_prepare = hasattr(torch.ops._C, "sm70_sampler_graph_prepare_out")
        self._has_cpp_copy_out = hasattr(torch.ops._C, "sm70_sampler_graph_copy_out")
        self._logged = False
        self._last_req_ids: list[str] | None = None
        pc = self._parameter_copies
        self._fused_params = all(k in pc for k in _REQ_PARAM_KEYS) and (
            not self.penalties or all(k in pc for k in _PEN_PARAM_KEYS)
        )
        if self._fused_params:
            self._src_temp, self._dst_temp = pc["temperature"]
            self._src_topk, self._dst_topk = pc["top_k"]
            self._src_topp, self._dst_topp = pc["top_p"]
            self._src_minp, self._dst_minp = pc["min_p"]
            self._src_seeds, self._dst_seeds = pc["seeds"]
            if self.penalties:
                self._src_rep, self._dst_rep = pc["repetition_penalty"]
                self._src_freq, self._dst_freq = pc["frequency_penalty"]
                self._src_pres, self._dst_pres = pc["presence_penalty"]
            else:
                self._src_rep = self._src_freq = self._src_pres = None
                self._dst_rep = self._dst_freq = self._dst_pres = self.mapping
        else:
            self._src_temp = self._src_topk = self._src_topp = None
            self._src_minp = self._src_seeds = None
            self._src_rep = self._src_freq = self._src_pres = None
            self._dst_temp = self._dst_topk = self._dst_topp = self.mapping
            self._dst_minp = self._dst_seeds = self.mapping
            self._dst_rep = self._dst_freq = self._dst_pres = self.mapping
        self.sampler.sampling_states.capture_mode = True
        self.prepare(hidden, batch, sparse)

    def _clear_transient(self) -> None:
        self.ids = None
        self.values = None
        self.fallback = None

    def prepare(self, hidden, batch, sparse):
        # UVA pools rotate their GPU aliases. Refresh active request slots in
        # fixed graph-owned tensors inside _prepare_request (0 extra launches).
        fused_params = self._fused_params
        if not fused_params:
            for name, (source, tensor) in self._parameter_copies.items():
                if not self.penalties and name in _PEN_PARAM_KEYS:
                    continue
                tensor.copy_(source.gpu)
        ids, values = sparse
        fixed_ids, fixed_values = self.sparse
        dummy = self.mapping
        if fused_params:
            s_temp, d_temp = self._src_temp.gpu, self._dst_temp
            s_topk, d_topk = self._src_topk.gpu, self._dst_topk
            s_topp, d_topp = self._src_topp.gpu, self._dst_topp
            s_minp, d_minp = self._src_minp.gpu, self._dst_minp
            s_seeds, d_seeds = self._src_seeds.gpu, self._dst_seeds
            if self.penalties:
                s_rep, d_rep = self._src_rep.gpu, self._dst_rep
                s_freq, d_freq = self._src_freq.gpu, self._dst_freq
                s_pres, d_pres = self._src_pres.gpu, self._dst_pres
            else:
                s_rep = d_rep = s_freq = d_freq = s_pres = d_pres = dummy
        else:
            s_temp = d_temp = s_topk = d_topk = s_topp = d_topp = dummy
            s_minp = d_minp = s_seeds = d_seeds = dummy
            s_rep = d_rep = s_freq = d_freq = s_pres = d_pres = dummy

        if (
            self._has_cpp_prepare
            and batch.input_ids.dtype == torch.int32
            and batch.positions.dtype == torch.int64
            and ids.dtype == torch.int64
            and values.dtype == torch.float32
            and (hidden.numel() * hidden.element_size()) % 16 == 0
        ):
            torch.ops._C.sm70_sampler_graph_prepare_out(
                hidden,
                self.hidden,
                self.speculator.draft_logits,
                self.dense_pointer,
                batch.input_ids,
                self.inputs,
                batch.positions,
                self.positions,
                batch.idx_mapping,
                self.mapping,
                self.expanded,
                ids,
                fixed_ids,
                values,
                fixed_values,
                s_temp,
                d_temp,
                s_topk,
                d_topk,
                s_topp,
                d_topp,
                s_minp,
                d_minp,
                s_seeds,
                d_seeds,
                self.expanded_topk,
                self.expanded_topp,
                s_rep,
                d_rep,
                s_freq,
                d_freq,
                s_pres,
                d_pres,
                self.requests,
                self.rows_per_request,
                bool(fused_params),
                bool(fused_params and self.penalties),
            )
            if not fused_params and self.expanded_topk is not None:
                self.expanded_topk.copy_(
                    self.sampler.sampling_states.top_k.gpu[self.expanded]
                )
                self.expanded_topp.copy_(
                    self.sampler.sampling_states.top_p.gpu[self.expanded]
                )
        else:
            _prepare_hidden[(triton.cdiv(hidden.numel(), 1024),)](
                hidden,
                self.hidden,
                self.speculator.draft_logits,
                self.dense_pointer,
                hidden.numel(),
                1024,
                num_warps=4,
            )
            _prepare_request[(self.requests,)](
                batch.input_ids,
                self.inputs,
                batch.positions,
                self.positions,
                batch.idx_mapping,
                self.mapping,
                self.expanded,
                ids,
                fixed_ids,
                values,
                fixed_values,
                s_temp,
                d_temp,
                s_topk,
                d_topk,
                s_topp,
                d_topp,
                s_minp,
                d_minp,
                s_seeds,
                d_seeds,
                s_rep,
                d_rep,
                s_freq,
                d_freq,
                s_pres,
                d_pres,
                ids.shape[1] * ids.shape[2],
                ids.stride(0),
                fixed_ids.stride(0),
                self.rows_per_request,
                triton.next_power_of_2(ids.shape[1] * ids.shape[2]),
                fused_params,
                bool(fused_params and self.penalties),
                num_warps=1,
            )
            if self.expanded_topk is not None:
                self.expanded_topk.copy_(
                    self.sampler.sampling_states.top_k.gpu[self.expanded]
                )
                self.expanded_topp.copy_(
                    self.sampler.sampling_states.top_p.gpu[self.expanded]
                )
        # Dense proposals are accessed indirectly inside the graph body.
        # Record their consumer stream for replaced/eager tensor lifetimes.
        self.speculator.draft_logits.record_stream(torch.cuda.current_stream())

    def _probe(self):
        from .sparse_rejection import _compact_target_reference_flags, _penalize_probe

        probe = getattr(
            self.model,
            "get_compact_target_probe_with_fallback",
            self.model.get_topk_tokens_and_logits_with_fallback,
        )
        probe_k = 64 if self.penalties else (48 if self.requests >= 2 else 24)
        self.ids, self.values, self.fallback = probe(self.hidden, probe_k)
        if self.fallback is None:
            return False
        sampler = self.sampler
        states = sampler.sampling_states
        floors = None
        if self.penalties:
            floors = _penalize_probe(
                self.values,
                self.ids,
                sampler.penalties_state,
                self.expanded,
                self.inputs,
                self.local,
            )
            self.values, self.ids = sort_topk_with_vocab_ties(
                self.values, self.ids, vocab_size=states.vocab_size, descending=True
            )
        elif self.values.dtype != torch.float32:
            self.values, self.ids = sort_topk_with_vocab_ties(
                self.values, self.ids, vocab_size=states.vocab_size, descending=True
            )
        self.flags = _compact_target_reference_flags(
            self.values, states.temperature.gpu, states.top_p.gpu, self.expanded, floors
        )
        return True

    def _dense(self):
        slot_size = self.draft_logits.shape[1] * self.draft_logits.shape[2]
        _copy_dense_slot[(self.requests, triton.cdiv(slot_size, 4096))](
            self.dense_pointer,
            self.draft_logits,
            self.mapping,
            self.mapping,
            self.draft_logits.stride(0),
            slot_size,
            4096,
            HAS_GUARD=False,
            num_warps=4,
        )
        logits = self.fallback()
        if logits is None:
            raise RuntimeError("DFlash2 graph rejection requires replicated logits")
        sampler = self.sampler
        states = sampler.sampling_states
        processed = sampler.apply_sampling_params(
            logits,
            self.expanded,
            self.request_indices,
            self.positions,
            self.inputs,
            self.local,
        )
        rejection_sample(
            processed,
            self.draft_logits,
            self.inputs,
            self.cu,
            self.positions,
            self.mapping,
            self.expanded,
            self.local,
            states.temperature.gpu,
            states.seeds.gpu,
            self.rejection.num_speculative_steps,
            use_fp64=sampler.use_fp64_gumbel,
            out_sampled=self.output,
            out_num_sampled=self.count,
        )

    def _compact(self):
        sampler = self.sampler
        states = sampler.sampling_states
        ids, values = self.sparse
        dflash2_sparse_topk_rejection_sample(
            self.ids,
            self.values,
            ids,
            values,
            self.inputs,
            self.cu,
            self.positions,
            self.mapping,
            states.temperature.gpu,
            states.top_p.gpu,
            states.seeds.gpu,
            self.rejection.num_speculative_steps,
            use_fp64=sampler.use_fp64_gumbel,
            target_top_k=20,
            out_sampled=self.output,
            out_num_sampled=self.count,
        )

    def _probe_local_for_fused(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._fused_lm_head is None:
            return None
        rev_fn = getattr(torch.ops._C, "sm70_fp16_head_vocab_revision", None)
        can_defer = rev_fn is not None and int(rev_fn()) >= 4
        bounded_ref = getattr(self._fused_lm_head, "_sm70_bounded_head_ref", None)
        bounded = bounded_ref() if bounded_ref is not None else None
        if can_defer and bounded is not None:
            local_candidates = bounded.maybe_get_sm70_dflash2_top20(
                self.hidden, 24, None, defer_sentinel=True
            )
        else:
            local_candidates = self._fused_lm_head.maybe_get_sm70_dflash2_top20(
                self.hidden, 24, None
            )
        if local_candidates is None:
            return None
        local_vals, local_ids = local_candidates
        expected_shape = (self.requests * 8, 24)
        if (
            local_vals.shape != expected_shape
            or local_ids.shape != expected_shape
            or local_vals.dtype != torch.float32
            or local_ids.dtype != torch.int64
        ):
            return None
        return local_vals.contiguous(), local_ids.contiguous()

    def _run_fused_merge_and_reject(
        self, local_vals: torch.Tensor, local_ids: torch.Tensor
    ) -> None:
        assert self._predicated_backend is not None
        _, _, runtime, _ = self._predicated_backend
        sampler = self.sampler
        states = sampler.sampling_states
        draft_ids, draft_logits = self.sparse
        if self.requests == 1:
            torch.ops._C.sm70_dflash2_tp4_merge_and_reject_out(
                self.output,
                self.count,
                self.any_ref,
                self.req_ref_i32,
                self.row_certified_i32,
                self.row_ref_bool,
                self.counters,
                local_vals,
                local_ids,
                draft_ids,
                draft_logits,
                self.inputs,
                self.positions,
                self.mapping,
                states.temperature.gpu,
                states.top_p.gpu,
                states.seeds.gpu,
                runtime.col_ag_buffers,
                runtime.col_ag_seq,
                runtime.logical_rank,
                bool(sampler.use_fp64_gumbel),
            )
            return
        assert self._mr_ipc is not None
        mr_buffers, mr_seq = self._mr_ipc
        torch.ops._C.sm70_dflash2_tp4_merge_and_reject_multi_out(
            self.output,
            self.count,
            self.any_ref,
            self.req_ref_i32,
            self.row_certified_i32,
            self.row_ref_bool,
            self.counters,
            local_vals,
            local_ids,
            draft_ids,
            draft_logits,
            self.inputs,
            self.positions,
            self.mapping,
            states.temperature.gpu,
            states.top_p.gpu,
            states.seeds.gpu,
            mr_buffers,
            mr_seq,
            runtime.logical_rank,
            bool(sampler.use_fp64_gumbel),
        )

    def _prepare_predicated_flags(self):
        _prepare_predicated_ref_flags_kernel[(1,)](
            self.flags,
            self.any_ref,
            self.req_ref_i32,
            self.row_certified_i32,
            self.row_ref_bool,
            self.counters,
            NUM_REQS=self.requests,
            ROWS_PER_REQ=self.rows_per_request,
            num_warps=1,
        )

    def _dense_predicated(self):
        """Predicated exact full-vocabulary fallback inside a plain CUDA graph.

        Avoids CUDA 12.8 conditional graph nodes (which force an 8-kernel
        submission stall across Volta SM70 graphs while in flight). Every
        kernel exits on line 1 when no row needs reference fallback (~15 us).
        """
        assert self._predicated_backend is not None
        weight, valid_vocab, runtime, resolve_op = self._predicated_backend
        sampler = self.sampler
        states = sampler.sampling_states
        slot_size = self.draft_logits.shape[1] * self.draft_logits.shape[2]
        _copy_dense_slot[(self.requests, triton.cdiv(slot_size, 4096))](
            self.dense_pointer,
            self.draft_logits,
            self.mapping,
            self.any_ref,
            self.draft_logits.stride(0),
            slot_size,
            4096,
            HAS_GUARD=True,
            num_warps=4,
        )
        torch.ops._C.sm70_fp16_masked_head_out(
            self._local_logits_f16,
            self.hidden,
            weight,
            self.row_certified_i32,
            True,
        )
        torch.ops._C.sm70_hcx_masked_allgather_f16_to_f32_out(
            self._full_logits_f32,
            self._local_logits_f16,
            self.any_ref,
            runtime.col_ag_buffers,
            runtime.col_ag_seq,
            runtime.logical_rank,
            valid_vocab,
        )
        vocab_size = int(states.vocab_size)
        logits = (
            self._full_logits_f32
            if self._full_logits_f32.shape[1] == vocab_size
            else self._full_logits_f32[:, :vocab_size]
        )
        if self.penalties:
            from vllm.v1.worker.gpu.sample.penalties import apply_penalties

            pen = sampler.penalties_state
            apply_penalties(
                logits,
                self.expanded,
                self.inputs,
                self.local,
                pen.repetition_penalty.gpu,
                pen.frequency_penalty.gpu,
                pen.presence_penalty.gpu,
                pen.prompt_bin_mask,
                pen.output_bin_counts,
                row_guard=self.row_ref_bool,
            )
        _masked_temperature_kernel[(logits.shape[0], triton.cdiv(vocab_size, 8192))](
            logits,
            logits.stride(0),
            self.expanded,
            states.temperature.gpu,
            self.row_ref_bool,
            vocab_size,
            BLOCK_SIZE=8192,
        )
        resolve_op(
            logits,
            logits,
            self.row_ref_bool,
            self.expanded_topk,
            self.expanded_topp,
            float("-inf"),
            True,
            bool(self.has_top_p),
        )
        rejection_sample(
            logits,
            self.draft_logits,
            self.inputs,
            self.cu,
            self.positions,
            self.mapping,
            self.expanded,
            self.local,
            states.temperature.gpu,
            states.seeds.gpu,
            self.rejection.num_speculative_steps,
            use_fp64=sampler.use_fp64_gumbel,
            row_guard=self.row_ref_bool,
            req_guard=self.req_ref_i32,
            out_sampled=self.output,
            out_num_sampled=self.count,
        )

    def capture(self):
        # Sampling is stateless in seed/position. Warmup writes only the private
        # outputs and does not advance request state or proposal random streams.
        pool_prefix, pool_branch = self.pools
        if self.use_predicated_plain:
            with graph_capture(device=self.hidden.device):
                local_pair = self._probe_local_for_fused()
                use_fused = _all_ranks_support(0 if local_pair is not None else 801)
                if use_fused:
                    assert local_pair is not None
                    self._run_fused_merge_and_reject(*local_pair)
                else:
                    if not _all_ranks_support(0 if self._probe() else 801):
                        self._clear_transient()
                        return False
                    self._prepare_predicated_flags()
                    self._compact()
                self._use_fused_tp4_merge_reject = use_fused
                self._dense_predicated()
                self._clear_transient()
                torch.accelerator.synchronize(self.hidden.device)
                torch.accelerator.empty_cache()
                with torch.cuda.graph(self.prefix, pool=pool_prefix):
                    if use_fused:
                        local_pair = self._probe_local_for_fused()
                        assert local_pair is not None
                        self._run_fused_merge_and_reject(*local_pair)
                    else:
                        self._probe()
                        self._prepare_predicated_flags()
                        self._compact()
                    self._dense_predicated()
                self._clear_transient()
            self.counters.zero_()
            return True

        if _volta_cuda128_conditional_graph_stall(self.hidden.device):
            return False

        with graph_capture(device=self.hidden.device):
            if not _all_ranks_support(0 if self._probe() else 801):
                self._clear_transient()
                return False
            self._dense()
            self._compact()
            self._clear_transient()
            torch.accelerator.synchronize(self.hidden.device)
            torch.accelerator.empty_cache()
            with torch.cuda.graph(self.prefix, pool=pool_prefix):
                self._probe()
            with torch.cuda.graph(self.reference, pool=pool_branch):
                self._dense()
            with torch.cuda.graph(self.compact, pool=pool_branch):
                self._compact()
            self._clear_transient()
        assert (
            self.prefix is not None
            and self.reference is not None
            and self.compact is not None
        )
        status = torch.ops._C.sm70_sampler_graph_prepare_collective(
            self.flags, self.reference.raw_cuda_graph()
        )
        if not _all_ranks_support(status):
            logger.warning(
                "DFlash2 sampler graph prepare_collective failed (reqs=%d, status=%d)",
                self.requests,
                status,
            )
            return False
        status = torch.ops._C.sm70_sampler_graph_attach_branch(
            self.flags,
            self.prefix.raw_cuda_graph(),
            self.reference.raw_cuda_graph(),
            self.compact.raw_cuda_graph(),
            self.counters,
        )
        if not _all_ranks_support(status):
            logger.warning(
                "DFlash2 sampler graph attach_branch failed (reqs=%d, status=%d)",
                self.requests,
                status,
            )
            return False
        status = 0
        try:
            self.prefix.instantiate()
        except RuntimeError as error:
            logger.warning(
                "CUDA rejected a DFlash2 sampler graph (reqs=%d): %s",
                self.requests,
                error,
            )
            status = 801
        return _all_ranks_support(status)

    def replay(self, hidden, batch, sparse):
        req_ids = batch.req_ids
        if req_ids != self._last_req_ids:
            self.counters.zero_()
            self._last_req_ids = list(req_ids)
            self.request_id = tuple(req_ids)
        self.prepare(hidden, batch, sparse)
        self.prefix.replay()
        # AsyncOutput copies on another stream. Copy into a 4-slot pre-allocated
        # output ring in a single 1-CTA kernel (zero allocations, zero Memcpy gap).
        if self._has_cpp_copy_out:
            slot = self._ring_idx
            self._ring_idx = (slot + 1) & 3
            out_ids = self._out_ring[slot]
            out_cnt = self._cnt_ring[slot]
            torch.ops._C.sm70_sampler_graph_copy_out(
                out_ids, out_cnt, self.output, self.count
            )
            return SamplerOutput(
                sampled_token_ids=out_ids,
                num_sampled=out_cnt,
                logprobs_tensors=None,
                num_nans=None,
            )
        return SamplerOutput(
            sampled_token_ids=self.output.clone(),
            num_sampled=self.count.clone(),
            logprobs_tensors=None,
            num_nans=None,
        )


def try_graph_rejection(
    model: Any,
    speculator: Any,
    rejection: Any,
    hidden: torch.Tensor,
    batch: Any,
    sparse: tuple[torch.Tensor, torch.Tensor],
    *,
    pre_capture_only: bool = False,
) -> SamplerOutput | None:
    """Caller has checked the positive-temperature compact sampling contract."""
    rows_per_req = int(rejection.num_speculative_steps) + 1
    num_reqs = getattr(batch, "num_reqs", 0)
    rows = num_reqs * rows_per_req
    if (
        rows_per_req not in SUPPORTED_ROWS_PER_REQUEST
        or not 1 <= num_reqs <= MAX_GRAPH_REQUESTS
        or batch.num_tokens != rows
        or hidden.shape[0] != rows
    ):
        return None
    cu_np = batch.cu_num_logits_np
    if num_reqs == 1:
        if cu_np.shape[0] != 2 or int(cu_np[0]) != 0 or int(cu_np[1]) != rows_per_req:
            return None
    elif not np.array_equal(cu_np, _EXPECTED_CU_NP[(num_reqs, rows_per_req)]):
        return None
    if (
        get_tensor_model_parallel_world_size() != 4
        or not hasattr(model, "get_topk_tokens_and_logits_with_fallback")
        or not hasattr(torch.ops._C, "sm70_sampler_graph_prepare_collective")
        or rejection.sampler.sampling_states.vocab_size < 32768
        or not (
            hidden.is_contiguous()
            and speculator.draft_logits.is_contiguous()
            and sparse[0].is_contiguous()
            and sparse[1].is_contiguous()
        )
        or sparse[0].stride(0) != sparse[1].stride(0)
    ):
        return None
    states = rejection.sampler.sampling_states
    idx = batch.idx_mapping_np
    if num_reqs == 1:
        idx0 = int(idx[0])
        penalties = bool(rejection.sampler.penalties_state.use_penalty[idx0])
        has_top_p = float(states.top_p.np[idx0]) != 1.0
    else:
        penalties = bool(np.any(rejection.sampler.penalties_state.use_penalty[idx]))
        has_top_p = bool(np.any(states.top_p.np[idx] != 1.0))
    # CPU dispatch choices are trace constants; numeric parameters and request
    # slots remain live GPU inputs. Private input storage makes cache decisions
    # independent of the allocator and the target graph's output lifetime.
    input_ids_rows = batch.input_ids[:rows]
    positions_rows = batch.positions[:rows]
    draft_logits = speculator.draft_logits
    sp0, sp1 = sparse
    key = (
        id(model),
        id(speculator),
        hidden.dtype,
        has_top_p,
        rejection.sampler.use_fp64_gumbel,
        penalties,
        (
            (hidden.dtype, hidden.shape, hidden.stride()),
            (input_ids_rows.dtype, input_ids_rows.shape, input_ids_rows.stride()),
            (positions_rows.dtype, positions_rows.shape, positions_rows.stride()),
            (draft_logits.dtype, draft_logits.shape, draft_logits.stride()),
            (sp0.dtype, sp0.shape, sp0.stride()),
            (sp1.dtype, sp1.shape, sp1.stride()),
        ),
    )
    graphs = getattr(rejection, "_sm70_dflash2_rejection_graphs", None)
    if graphs is None:
        graphs = rejection._sm70_dflash2_rejection_graphs = {}
    graph = graphs.get(key, False)
    if graph is False:
        if len(graphs) >= MAX_GRAPHS:
            # Bound graph storage for unexpected shape/contract combinations.
            return None
        if _resolve_predicated_plain_backend(
            model, hidden
        ) is None and _volta_cuda128_conditional_graph_stall(hidden.device):
            graphs[key] = None
            return None
        has_pools = getattr(rejection, "_sm70_dflash2_graph_pools", None) is not None
        if not _all_ranks_support(
            0 if _capture_headroom(hidden.device, num_reqs, has_pools) else 801
        ):
            graphs[key] = None
            return None
        candidate = _RejectionGraph(
            model,
            speculator,
            rejection,
            hidden,
            batch,
            sparse,
            penalties,
            has_top_p=has_top_p,
            rows_per_request=rows_per_req,
        )
        graph = candidate if candidate.capture() else None
        graphs[key] = graph
    if graph is None or pre_capture_only:
        return None
    rejection.sm70_dflash2_reference_counts = graph.counters
    if not graph._logged:
        graph._logged = True
        if graph.use_predicated_plain:
            logger.info_once(
                "DFlash2 compact/reference rejection uses predicated plain CUDA graph "
                "(zero conditional nodes)."
            )
        else:
            logger.info_once(
                "DFlash2 compact/reference rejection uses device-side graph dispatch."
            )
    return graph.replay(hidden, batch, sparse)


@torch.inference_mode()
def pre_capture_dflash2_sampler_graphs(
    model: Any,
    speculator: Any,
    rejection: Any,
) -> None:
    """Pre-capture DFlash2 compact/reference sampler graphs during startup."""
    from types import SimpleNamespace

    sparse = speculator.get_sparse_draft_logits()
    rows_per_req = (
        int(rejection.num_speculative_steps) + 1 if rejection is not None else 0
    )
    if (
        rejection is None
        or sparse is None
        or speculator.draft_logits is None
        or speculator.device.type != "cuda"
        or torch.cuda.get_device_capability(speculator.device) != (7, 0)
        or rows_per_req not in SUPPORTED_ROWS_PER_REQUEST
        or get_tensor_model_parallel_world_size() != 4
        or not hasattr(model, "get_topk_tokens_and_logits_with_fallback")
        or not hasattr(torch.ops._C, "sm70_sampler_graph_prepare_collective")
    ):
        return

    device = speculator.device
    states = rejection.sampler.sampling_states
    penalties = rejection.sampler.penalties_state
    vocab_size = int(getattr(states, "vocab_size", 0))
    max_reqs = min(
        MAX_GRAPH_REQUESTS,
        int(getattr(speculator, "max_num_reqs", 0)),
        int(getattr(states, "max_num_reqs", 0)),
    )
    if max_reqs < 1 or vocab_size < 32768:
        return

    hidden_size = int(speculator.vllm_config.model_config.get_hidden_size())
    dtype = speculator.vllm_config.model_config.dtype
    input_buffers = getattr(speculator, "input_buffers", None)

    saved_temp = states.temperature.np[:max_reqs].copy()
    saved_top_k = states.top_k.np[:max_reqs].copy()
    saved_top_p = states.top_p.np[:max_reqs].copy()
    saved_min_p = states.min_p.np[:max_reqs].copy()
    saved_seeds = states.seeds.np[:max_reqs].copy()
    saved_pres = penalties.presence_penalty.np[:max_reqs].copy()
    saved_use_pen = penalties.use_penalty[:max_reqs].copy()
    try:
        # Pre-capture the 2 hot modes (top_p<1 no-penalty, top_p<1 with-penalty)
        # across power-of-2 batch sizes (8, 4, 2, 1) so shared graph pools size
        # once at high-water mark without exhausting driver VRAM on 16GB/32GB.
        _req_order = [r for r in (8, 4, 2, 1) if r <= max_reqs]
        for use_pen, temp, top_p, pres in (
            (False, 1.0, 0.95, 0.0),
            (True, 0.7, 0.80, 1.5),
        ):
            states.temperature.np[:max_reqs] = temp
            states.top_k.np[:max_reqs] = 20
            states.top_p.np[:max_reqs] = top_p
            states.min_p.np[:max_reqs] = 0.0
            states.seeds.np[:max_reqs] = 2026
            states.apply_staged_writes()
            penalties.presence_penalty.np[:max_reqs] = pres
            penalties.presence_penalty.copy_to_uva()
            penalties.use_penalty[:max_reqs] = use_pen

            for requests in _req_order:
                rows = requests * rows_per_req
                if (
                    input_buffers is not None
                    and input_buffers.input_ids.shape[0] >= rows
                    and input_buffers.positions.shape[0] >= rows
                ):
                    input_ids = input_buffers.input_ids[:rows]
                    positions = input_buffers.positions[:rows]
                else:
                    input_ids = torch.zeros(rows, dtype=torch.int32, device=device)
                    positions = torch.zeros(rows, dtype=torch.int64, device=device)
                mapping_np = np.arange(requests, dtype=np.int32)
                mapping = torch.arange(requests, dtype=torch.int32, device=device)
                cu_np = np.arange(requests + 1, dtype=np.int32) * rows_per_req
                dummy_batch = SimpleNamespace(
                    num_reqs=requests,
                    num_tokens=rows,
                    req_ids=[f"_sm70_dflash2_warmup_{r}" for r in range(requests)],
                    idx_mapping_np=mapping_np,
                    idx_mapping=mapping,
                    expanded_idx_mapping=mapping.repeat_interleave(rows_per_req),
                    expanded_local_pos=torch.arange(
                        rows_per_req, dtype=torch.int32, device=device
                    ).repeat(requests),
                    input_ids=input_ids,
                    positions=positions,
                    cu_num_logits_np=cu_np,
                    cu_num_logits=torch.tensor(cu_np, dtype=torch.int32, device=device),
                )
                dummy_hidden = torch.zeros(
                    (rows, hidden_size), dtype=dtype, device=device
                )
                try_graph_rejection(
                    model,
                    speculator,
                    rejection,
                    dummy_hidden,
                    dummy_batch,
                    sparse,
                    pre_capture_only=True,
                )
    finally:
        states.temperature.np[:max_reqs] = saved_temp
        states.top_k.np[:max_reqs] = saved_top_k
        states.top_p.np[:max_reqs] = saved_top_p
        states.min_p.np[:max_reqs] = saved_min_p
        states.seeds.np[:max_reqs] = saved_seeds
        states.apply_staged_writes()
        penalties.presence_penalty.np[:max_reqs] = saved_pres
        penalties.presence_penalty.copy_to_uva()
        penalties.use_penalty[:max_reqs] = saved_use_pen
        torch.accelerator.synchronize(device)
        torch.accelerator.empty_cache()
        graphs = getattr(rejection, "_sm70_dflash2_rejection_graphs", None) or {}
        captured = sum(1 for g in graphs.values() if g is not None)
        free_mib = torch.cuda.mem_get_info(device)[0] >> 20
        logger.info(
            "SM70 DFlash2 sampler graphs pre-captured: %d/%d (driver_free=%d MiB)",
            captured,
            len(graphs),
            free_mib,
        )

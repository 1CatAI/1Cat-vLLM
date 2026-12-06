# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strictly gated compact target rejection for DFlash2 on SM70."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config.sm70_dflash2 import (
    sm70_dflash2_enabled,
)
from vllm.diagnostics import write_payload
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.sample.ops.topk_topp_triton import sort_topk_with_vocab_ties
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    dflash2_sparse_topk_rejection_sample,
    rejection_sample,
)

# Preserve the public compatibility name while the outcome belongs to the protocol.
from vllm.v1.worker.gpu.spec_decode.target_sampling import (
    ComputedTargetLogits as DFlash2LogitsFallback,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

logger = init_logger(__name__)

_TARGET_TOP_K = 20
_TARGET_PROBE_K = 64


@triton.jit
def _penalize_probe_kernel(
    values,
    ids,
    floors,
    row_stride: tl.constexpr,
    expanded_idx_mapping,
    token_ids,
    expanded_local_pos,
    repetition_penalty,
    frequency_penalty,
    presence_penalty,
    prompt_bin_mask,
    prompt_bin_mask_stride,
    output_bin_counts,
    output_bin_counts_stride,
    width: tl.constexpr,
    block: tl.constexpr,
):
    # The same arithmetic as _penalties_kernel, on the probe's candidates only.
    row = tl.program_id(0)
    col = tl.arange(0, block)
    mask = col < width
    logits = tl.load(values + row * row_stride + col, mask, float("inf"))
    # Every token outside the probe ranks at or below its smallest logit before
    # penalties, and these penalties never raise a logit.
    tl.store(floors + row, tl.min(logits, 0))

    request = tl.load(expanded_idx_mapping + row)
    rep_penalty = tl.load(repetition_penalty + request)
    freq_penalty = tl.load(frequency_penalty + request)
    pres_penalty = tl.load(presence_penalty + request)
    use_rep_penalty = rep_penalty != 1.0
    if not (use_rep_penalty or freq_penalty != 0.0 or pres_penalty != 0.0):
        return

    tokens = tl.load(ids + row * row_stride + col, mask, 0)
    counts = tl.load(
        output_bin_counts + request * output_bin_counts_stride + tokens, mask, 0
    )
    # Earlier rows of this request verify draft tokens that count as output.
    pos = tl.load(expanded_local_pos + row)
    start = row - pos
    for prev_pos in tl.range(pos):
        prev_token = tl.load(token_ids + start + prev_pos + 1)
        counts = counts + (tokens == prev_token).to(tl.int32)
    output_mask = counts > 0

    if use_rep_penalty:
        packed = tl.load(
            prompt_bin_mask + request * prompt_bin_mask_stride + tokens // 32, mask, 0
        )
        in_prompt = ((packed >> (tokens % 32)) & 1).to(tl.int1)
        scale = tl.where(in_prompt | output_mask, rep_penalty, 1.0)
        logits *= tl.where(logits > 0, 1.0 / scale, scale)
    logits -= freq_penalty * counts
    logits -= pres_penalty * output_mask
    tl.store(values + row * row_stride + col, logits, mask)


def _penalize_probe(
    values: torch.Tensor,
    ids: torch.Tensor,
    penalties_state: Any,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
) -> torch.Tensor:
    """Penalize probe logits in place and return each row's pre-penalty floor.

    The caller re-sorts the probe and passes the floor to the cutoff guard.
    """
    rows, width = values.shape
    floors = torch.empty(rows, device=values.device, dtype=torch.float32)
    _penalize_probe_kernel[(rows,)](
        values,
        ids,
        floors,
        values.stride(0),
        expanded_idx_mapping,
        token_ids,
        expanded_local_pos,
        penalties_state.repetition_penalty.gpu,
        penalties_state.frequency_penalty.gpu,
        penalties_state.presence_penalty.gpu,
        penalties_state.prompt_bin_mask,
        penalties_state.prompt_bin_mask.stride(0),
        penalties_state.output_bin_counts,
        penalties_state.output_bin_counts.stride(0),
        width,
        triton.next_power_of_2(width),
        num_warps=1,
    )
    return floors


def _monotone_penalties(penalties_state: Any, idx: np.ndarray) -> bool:
    """Whether every request's penalties can only lower logits."""
    return bool(
        np.all(penalties_state.repetition_penalty.np[idx] >= 1.0)
        and np.all(penalties_state.frequency_penalty.np[idx] >= 0.0)
        and np.all(penalties_state.presence_penalty.np[idx] >= 0.0)
    )


@triton.jit
def _compact_target_reference_rows_kernel(
    probe,
    temperatures,
    top_ps,
    row_to_request,
    reference_rows,
    floors,
    row_stride: tl.constexpr,
    width: tl.constexpr,
    top_k: tl.constexpr,
    block: tl.constexpr,
    has_floor: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    request = tl.load(row_to_request + row)
    temperature = tl.load(temperatures + request)
    top_p = tl.load(top_ps + request)
    values = tl.load(probe + row * row_stride + col, col < width, -float("inf"))
    first = tl.load(probe + row * row_stride) / temperature
    cutoff = tl.load(probe + row * row_stride + top_k - 1) / temperature
    if has_floor:
        # Penalized probes: unprobed tokens may reach the pre-penalty floor.
        last = tl.load(floors + row) / temperature
    else:
        last = tl.load(probe + row * row_stride + width - 1) / temperature
    logits = values / temperature
    keep = (col < width) & (logits >= cutoff)
    logits = tl.where(keep, logits, -float("inf"))
    probabilities = tl.exp(logits - tl.max(logits, 0))
    probabilities /= tl.sum(probabilities, 0)
    before = tl.cumsum(probabilities, 0) - probabilities
    # Double the CPU reference guard's margin: different FP32 reductions
    # can add a conservative fallback near the guard, never justify relaxing it.
    margin: tl.constexpr = 16 * width * 1.1920928955078125e-7
    near_cutoff = (
        tl.sum(((tl.abs(before - top_p) <= margin) & (col < width)).to(tl.int32), 0) > 0
    )
    in_nucleus = keep & ((top_p >= 1.0) | (before < top_p))
    underflow = tl.sum(((probabilities == 0) & in_nucleus).to(tl.int32), 0) > 0
    has_nan = tl.sum(((values != values) & (col < width)).to(tl.int32), 0) > 0
    bad_first = (first != first) | (tl.abs(first) == float("inf"))
    reference = (
        (last >= cutoff)
        | bad_first
        | has_nan
        | underflow
        | (near_cutoff & (top_p < 1.0))
    )
    tl.store(reference_rows + row, reference)


def _compact_target_reference_flags(
    probe: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    row_to_request: torch.Tensor,
    floors: torch.Tensor | None = None,
    *,
    target_top_k: int = _TARGET_TOP_K,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute graph-capturable fallback flags with the request-slot map."""
    rows, width = probe.shape
    result = (
        torch.empty(rows, device=probe.device, dtype=torch.bool) if out is None else out
    )
    _compact_target_reference_rows_kernel[(rows,)](
        probe,
        temperatures,
        top_ps,
        row_to_request,
        result,
        probe if floors is None else floors,
        probe.stride(0),
        width,
        target_top_k,
        triton.next_power_of_2(width),
        floors is not None,
        num_warps=1,
    )
    return result


def _compact_target_reference_rows_gpu(
    probe: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    row_to_request: torch.Tensor,
    floors: torch.Tensor | None = None,
    *,
    target_top_k: int = _TARGET_TOP_K,
) -> np.ndarray:
    """Copy only fallback decisions, preserving the request-slot parameter map."""
    return (
        _compact_target_reference_flags(
            probe,
            temperatures,
            top_ps,
            row_to_request,
            floors,
            target_top_k=target_top_k,
        )
        .cpu()
        .numpy()
    )


def _compact_target_reference_rows(
    probe_logits: torch.Tensor,
    temperature: float | np.ndarray,
    top_p: float | np.ndarray,
    *,
    vocab_ordered: bool = False,
    target_top_k: int = _TARGET_TOP_K,
) -> np.ndarray:
    """Keep ambiguous cutoffs on the full-vocabulary sampling contract.

    The (k+1)-th candidate detects a tie crossing top-k. Ties wholly inside the
    retained nucleus are harmless; ties split by top-p need the reference's
    vocabulary tie order. The small CDF guard also covers FP32 scan rounding.
    Sampling parameters are scalar or per-logit-row arrays. This is called
    outside the model CUDA graphs, once per verification batch.
    """
    # The branch needs one host decision anyway. Copy the compact probe once
    # instead of launching a chain of GPU reductions followed by the same fence.
    probe = probe_logits.detach().cpu().float().numpy()
    temperature = np.asarray(temperature, dtype=np.float32).reshape(-1, 1)
    top_p = np.asarray(top_p, dtype=np.float32).reshape(-1, 1)
    if vocab_ordered:
        # The wider probe contains all cutoff ties unless its last value
        # reaches the top-k boundary. Descending vocabulary order also
        # reproduces a split top-p tie in the reference's retained suffix.
        logits = probe / temperature
        truncated = probe[:, -1] >= probe[:, target_top_k - 1]
        keep_k = logits >= logits[:, target_top_k - 1 : target_top_k]
        logits = np.where(keep_k, logits, -np.inf)
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
        before = probs.cumsum(axis=-1) - probs
        margin = 8 * probe.shape[1] * np.finfo(np.float32).eps
        near_cutoff = (np.abs(before - top_p) <= margin).any(axis=-1)
        in_nucleus = keep_k & ((top_p >= 1.0) | (before < top_p))
        underflow = ((probs == 0) & in_nucleus).any(axis=-1)
        return (
            truncated
            | ~np.isfinite(logits[:, 0])
            | np.isnan(probe).any(axis=-1)
            | underflow
            | (near_cutoff & (top_p[:, 0] < 1.0))
        )
    logits = probe[:, :target_top_k] / temperature
    exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
    before = probs.cumsum(axis=-1) - probs
    keep = before < top_p
    cutoff_tie = probe[:, -2] == probe[:, -1]
    nucleus_tie = (
        (logits[:, :-1] == logits[:, 1:]) & (keep[:, :-1] != keep[:, 1:])
    ).any(axis=-1)
    near_cutoff = np.abs(before - top_p).min(axis=-1) <= (16 * np.finfo(np.float32).eps)
    ambiguous = cutoff_tie | ((nucleus_tie | near_cutoff) & (top_p[:, 0] < 1.0))
    return ambiguous


def _compact_target_requires_reference(
    probe_logits: torch.Tensor,
    temperature: float | np.ndarray,
    top_p: float | np.ndarray,
) -> bool:
    return bool(_compact_target_reference_rows(probe_logits, temperature, top_p).any())


def _sample_reference_requests(
    logits: torch.Tensor,
    reference_reqs: np.ndarray,
    input_batch: InputBatch,
    rejection_sampler: RejectionSampler,
    draft_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the unchanged dense contract for whole ambiguous requests.

    Compact sampling admits no penalties, logprobs, grammar or synthetic
    rejection. Keep original request-slot IDs, positions and local draft-step
    indices here: packing a subset must never renumber its random streams.
    """
    cu = input_batch.cu_num_logits_np
    row_indices = np.concatenate([np.arange(cu[i], cu[i + 1]) for i in reference_reqs])
    sub_cu = np.zeros(len(reference_reqs) + 1, dtype=np.int32)
    np.cumsum(np.diff(cu)[reference_reqs], out=sub_cu[1:])
    # Pack row/request indices as int64 and keep cu_num_logits as contiguous int32
    # so the rejection kernels never recompile on int64/unaligned split views.
    packed = np.concatenate((row_indices, reference_reqs)).astype(np.int64)
    metadata = torch.from_numpy(packed).to(device=logits.device, non_blocking=True)
    rows, reqs = metadata.split([row_indices.size, reference_reqs.size])
    cu_num_logits = torch.from_numpy(sub_cu).to(device=logits.device, non_blocking=True)
    indices = input_batch.logits_indices[rows]
    draft_sampled = input_batch.input_ids[indices]
    pos = input_batch.positions[indices]
    expanded_idx_mapping = input_batch.expanded_idx_mapping[rows]
    expanded_local_pos = input_batch.expanded_local_pos[rows]
    sampler = rejection_sampler.sampler
    processed = sampler.apply_sampling_params(
        logits[rows],
        expanded_idx_mapping,
        input_batch.idx_mapping_np[reference_reqs],
        pos,
        draft_sampled,
        expanded_local_pos,
    )
    sampled, num_sampled = rejection_sample(
        processed,
        draft_logits,
        draft_sampled,
        cu_num_logits,
        pos,
        input_batch.idx_mapping[reqs],
        expanded_idx_mapping,
        expanded_local_pos,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        rejection_sampler.num_speculative_steps,
        use_fp64=sampler.use_fp64_gumbel,
    )
    return reqs, sampled, num_sampled


def _parse_alignment_steps(raw_steps: str | None) -> set[int] | None:
    from vllm.config.diagnostic_dump import parse_int_filter

    try:
        result = parse_int_filter(raw_steps, strict=True)
    except ValueError:
        return set()
    return None if result is None else set(result)


def _safe_dump_tag(raw_tag: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in raw_tag)


def _diagnostic_rank() -> int:
    # Multiprocess workers need not export RANK/LOCAL_RANK. Falling back to
    # zero there dumps every TP replica and overcounts independent samples.
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.getenv("RANK", os.getenv("LOCAL_RANK", "0")))


def _maybe_dump_selector_alignment(
    *,
    speculator: DFlash2Speculator,
    rejection_sampler: RejectionSampler,
    input_batch: InputBatch,
    target_topk_ids: torch.Tensor,
    target_topk_logits: torch.Tensor,
    draft_topk_ids: torch.Tensor,
    draft_topk_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    pos: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
) -> None:
    """Dump one exact B1 selector/target alignment record when requested."""
    if not speculator._trace.value("alignment"):
        return
    if _diagnostic_rank() != 0:
        return

    counts = speculator._diagnostics.counters
    step = counts.get("selector_alignment_steps", 0) + 1
    counts["selector_alignment_steps"] = step
    saved = counts.get("selector_alignment_dumps", 0)
    if saved >= speculator._trace.value("alignment_limit"):
        return
    selected_steps = speculator._trace.selected_steps
    if selected_steps is not None and step not in selected_steps:
        return

    shadow = speculator.get_selector_alignment_shadow()
    if shadow is None:
        return
    shadow_ids, unary_logits, lattice_scores = shadow
    req_state = int(input_batch.idx_mapping_np[0])
    packed_row = 0
    sampling_states = rejection_sampler.sampler.sampling_states

    with torch.no_grad():
        draft_sampled_cpu = draft_sampled.detach().cpu()
        if bool(torch.all(draft_sampled_cpu == 0).item()):
            return
        payload = {
            "format": "dflash2_selector_alignment_v1",
            "rank": _diagnostic_rank(),
            "step": step,
            "request_state": req_state,
            "selector_top_k": speculator.selector_top_k,
            "num_speculative_steps": speculator.num_speculative_steps,
            "target_topk_ids": target_topk_ids.detach().cpu(),
            "target_topk_logits": target_topk_logits.detach().float().cpu(),
            "draft_candidate_ids": draft_topk_ids[req_state].detach().cpu(),
            "draft_realized_logits": (
                draft_topk_logits[req_state].detach().float().cpu()
            ),
            "selector_candidate_ids": shadow_ids[packed_row].detach().cpu(),
            "selector_unary_logits": (unary_logits[packed_row].detach().float().cpu()),
            "selector_lattice_scores": (
                lattice_scores[packed_row].detach().float().cpu()
            ),
            "draft_sampled": draft_sampled_cpu,
            "positions": pos.detach().cpu(),
            "cu_num_logits": input_batch.cu_num_logits.detach().cpu(),
            "idx_mapping": input_batch.idx_mapping.detach().cpu(),
            "temperature": float(sampling_states.temperature.np[req_state]),
            "top_p": float(sampling_states.top_p.np[req_state]),
            "top_k": int(sampling_states.top_k.np[req_state]),
            "sampled_token_ids": sampled.detach().cpu(),
            "num_sampled": num_sampled.detach().cpu(),
        }
        saved += 1
        counts["selector_alignment_dumps"] = saved
        dump_dir = speculator._trace.alignment_directory
        tag = speculator._trace.safe_tag
        tag_part = f"{tag}_" if tag else ""
        dump_path = write_payload(
            dump_dir,
            f"spec_alignment_dflash2_selector_{tag_part}pid{os.getpid()}_"
            f"step{step:06d}_"
            f"{saved}.pt",
            payload,
            speculator._diagnostics.engine_tag,
        )
        logger.warning("Dumped DFlash2 selector alignment diagnostics to %s", dump_path)


def _supports_sparse_sampling_contract(
    rejection_sampler: RejectionSampler,
    input_batch: InputBatch,
    *,
    allow_penalties: bool = False,
    max_top_k: int | None = None,
) -> bool:
    """Whether compact logits preserve every requested sampling transform.

    With allow_penalties, the caller penalizes its wide probe and guards the
    cutoff with the pre-penalty floor, which needs that probe: at least two
    logit rows over a large vocabulary.
    """
    if rejection_sampler.rejection_sample_method != "standard":
        return False
    # Every request must be in the uniform decode verifier phase. The compact
    # kernel is request-indexed and preserves each request's sampling state.
    if input_batch.num_reqs < 1 or np.any(input_batch.is_prefilling_np):
        return False

    sampler = rejection_sampler.sampler
    idx = input_batch.idx_mapping_np
    states = sampler.sampling_states
    temperatures = states.temperature.np[idx]
    top_k = states.top_k.np[idx]
    top_p = states.top_p.np[idx]
    if np.any(temperatures <= 0.0):
        return False
    if max_top_k is None:
        if np.any(top_k != _TARGET_TOP_K):
            return False
    else:
        first_k = int(top_k[0])
        if not (1 <= first_k <= max_top_k) or np.any(top_k != first_k):
            return False
    if np.any((top_p <= 0.0) | (top_p > 1.0)):
        return False
    if np.any(states.min_p.np[idx] != 0.0):
        return False

    penalties = sampler.penalties_state
    if np.any(penalties.use_penalty[idx]) and not (
        allow_penalties
        and int(input_batch.cu_num_logits_np[-1]) >= 2
        and getattr(states, "vocab_size", 0) >= 32768
        and _monotone_penalties(penalties, idx)
    ):
        return False
    if np.any(sampler.logit_bias_state.use_logit_bias[idx]):
        return False
    if np.any(sampler.bad_words_state.num_bad_words.np[idx] != 0):
        return False
    if states.max_num_logprobs(idx) != NO_LOGPROBS:
        return False
    if sampler.logprob_token_ids_state.max_num_token_ids(idx) != 0:
        return False
    return not sampler.compute_nans


def try_dflash2_sparse_target_rejection(
    model: Any,
    speculator: Any,
    rejection_sampler: RejectionSampler,
    sample_hidden_states: torch.Tensor,
    input_batch: InputBatch,
    grammar_output: GrammarOutput | None,
    *,
    allow_graph: bool = True,
) -> SamplerOutput | DFlash2LogitsFallback | None:
    """Sample compact supports or retain computed logits for exact fallback."""
    if not sm70_dflash2_enabled(
        "sparse_target_rejection", getattr(speculator, "_sm70_dflash2_policy", None)
    ):
        return None
    if not isinstance(speculator, DFlash2Speculator):
        return None
    if grammar_output is not None or input_batch.has_structured_output_reqs:
        return None
    if sample_hidden_states.device.type != "cuda":
        return None
    if torch.cuda.get_device_capability(sample_hidden_states.device) != (7, 0):
        return None
    if not hasattr(model, "get_topk_tokens_and_logits"):
        return None
    if not _supports_sparse_sampling_contract(
        rejection_sampler,
        input_batch,
        allow_penalties=True,
        max_top_k=_TARGET_PROBE_K - 1,
    ):
        return None

    sparse_draft_logits = speculator.get_sparse_draft_logits()
    if sparse_draft_logits is None:
        return None
    idx = input_batch.idx_mapping_np
    states = rejection_sampler.sampler.sampling_states
    raw_top_k = int(states.top_k.np[idx[0]])
    req_top_k = raw_top_k if 1 <= raw_top_k < _TARGET_PROBE_K else _TARGET_TOP_K
    if (
        allow_graph
        and req_top_k == _TARGET_TOP_K
        and not speculator._trace.value("alignment")
    ):
        from .sampler_graph import try_graph_rejection

        result = try_graph_rejection(
            model,
            speculator,
            rejection_sampler,
            sample_hidden_states,
            input_batch,
            sparse_draft_logits,
        )
        if result is not None:
            return result
    draft_topk_ids, draft_topk_logits = sparse_draft_logits
    # The reference sampler dispatches on logit rows, not request count.
    # A single q8 verifier has eight rows and uses the same large-vocabulary
    # radix tie order as a batch. Retain every cutoff tie in that case too.
    retain_ties = (
        int(input_batch.cu_num_logits_np[-1]) >= 2
        and getattr(states, "vocab_size", 0) >= 32768
    )
    penalties = rejection_sampler.sampler.penalties_state
    has_penalties = bool(np.any(penalties.use_penalty[idx]))
    if retain_ties:
        # When penalties are absent and req_top_k <= 20, probing req_top_k + 4
        # (24) retains cutoff-tie slack while keeping MTPBoundedTargetHead's
        # 64-candidate FP8->FP16 certification margin wide (~40 ranks).
        _total_rows = int(input_batch.cu_num_logits_np[-1])
        probe_k = (
            min(_TARGET_PROBE_K, 32 if _total_rows >= 16 else req_top_k + 4)
            if (not has_penalties and req_top_k <= 20)
            else _TARGET_PROBE_K
        )
    else:
        probe_k = req_top_k + 1
    fallback = None
    if retain_ties and hasattr(model, "get_compact_target_probe_with_fallback"):
        target_topk_ids, target_topk_logits, fallback = (
            model.get_compact_target_probe_with_fallback(sample_hidden_states, probe_k)
        )
    elif hasattr(model, "get_topk_tokens_and_logits_with_fallback"):
        target_topk_ids, target_topk_logits, fallback = (
            model.get_topk_tokens_and_logits_with_fallback(
                sample_hidden_states, probe_k
            )
        )
    else:
        target_topk_ids, target_topk_logits = model.get_topk_tokens_and_logits(
            sample_hidden_states, probe_k
        )
    floors = None
    if has_penalties:
        # The contract admits penalties only on this wide, tie-retaining probe.
        floors = _penalize_probe(
            target_topk_logits,
            target_topk_ids,
            penalties,
            input_batch.expanded_idx_mapping,
            input_batch.input_ids[input_batch.logits_indices],
            input_batch.expanded_local_pos,
        )
    if retain_ties:
        target_topk_logits, target_topk_ids = sort_topk_with_vocab_ties(
            target_topk_logits,
            target_topk_ids,
            vocab_size=states.vocab_size,
            descending=True,
        )
    # Packed verifier rows need their own request's sampling parameters.
    # Reusing the first request misses ambiguous nuclei in heterogeneous batches.
    if retain_ties:
        reference_rows = _compact_target_reference_rows_gpu(
            target_topk_logits,
            states.temperature.gpu,
            states.top_p.gpu,
            input_batch.expanded_idx_mapping,
            floors,
            target_top_k=req_top_k,
        )
    else:
        num_logits = np.diff(input_batch.cu_num_logits_np)
        reference_rows = _compact_target_reference_rows(
            target_topk_logits,
            np.repeat(states.temperature.np[idx], num_logits),
            np.repeat(states.top_p.np[idx], num_logits),
            target_top_k=req_top_k,
        )
    reference_reqs = np.flatnonzero(
        np.logical_or.reduceat(reference_rows, input_batch.cu_num_logits_np[:-1])
    )
    reference_logits = None
    if reference_reqs.size:
        logger.info_once(
            "DFlash2 target cutoff requires full-vocabulary reference sampling."
        )
        if fallback is None:
            return None
        reference_logits = fallback()
        if reference_reqs.size == idx.size or reference_logits is None:
            return DFlash2LogitsFallback(reference_logits)
    if not retain_ties:
        target_topk_ids = target_topk_ids[:, :req_top_k]
        target_topk_logits = target_topk_logits[:, :req_top_k]
    num_rows = target_topk_ids.shape[0]
    if input_batch.num_tokens == num_rows:
        # Uniform decode logits_indices spans the entire real query.
        # Keep views instead of launching two identity gather kernels.
        draft_sampled = input_batch.input_ids[:num_rows]
        pos = input_batch.positions[:num_rows]
    else:
        draft_sampled = input_batch.input_ids[input_batch.logits_indices]
        pos = input_batch.positions[input_batch.logits_indices]
    sampled, num_sampled = dflash2_sparse_topk_rejection_sample(
        target_topk_ids,
        target_topk_logits,
        draft_topk_ids,
        draft_topk_logits,
        draft_sampled,
        input_batch.cu_num_logits,
        pos,
        input_batch.idx_mapping,
        rejection_sampler.sampler.sampling_states.temperature.gpu,
        rejection_sampler.sampler.sampling_states.top_p.gpu,
        rejection_sampler.sampler.sampling_states.seeds.gpu,
        rejection_sampler.num_speculative_steps,
        use_fp64=rejection_sampler.sampler.use_fp64_gumbel,
        target_top_k=req_top_k,
    )
    if reference_logits is not None:
        reqs, dense_sampled, dense_num_sampled = _sample_reference_requests(
            reference_logits,
            reference_reqs,
            input_batch,
            rejection_sampler,
            speculator.draft_logits,
        )
        sampled.index_copy_(0, reqs, dense_sampled)
        num_sampled.index_copy_(0, reqs, dense_num_sampled)
    if speculator._trace.value("alignment"):
        _maybe_dump_selector_alignment(
            speculator=speculator,
            rejection_sampler=rejection_sampler,
            input_batch=input_batch,
            target_topk_ids=target_topk_ids,
            target_topk_logits=target_topk_logits,
            draft_topk_ids=draft_topk_ids,
            draft_topk_logits=draft_topk_logits,
            draft_sampled=draft_sampled,
            pos=pos,
            sampled=sampled,
            num_sampled=num_sampled,
        )
    logger.info_once("Using SM70 DFlash2 compact target top-k rejection sampling.")
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
    )

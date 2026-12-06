# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.sm70_dflash2 import (
    Sm70DFlash2Config,
    capture_sm70_dflash2_config,
    sm70_dflash2_enabled,
)
from vllm.diagnostics import bind_diagnostics
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    DFlashSpeculator,
    prepare_dflash_inputs,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.lookup import (
    _point_mass_draft_logits_kernel,
    fuse_draft,
    suffix_lookup,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.ngram_assist import DFlash2NgramAssist

logger = init_logger(__name__)


def _requires_sm70_tail(device: torch.device, num_steps: int) -> bool:
    """Whether the final dependent selector slot needs its own kernel."""
    return (
        device.type == "cuda"
        and num_steps > 1
        and torch.cuda.get_device_capability(device) == (7, 0)
    )


@triton.jit
def _proposal_nucleus_logits(
    scores,
    mask,
    top_p: tl.constexpr,
):
    sorted_scores = tl.sort(tl.where(mask, scores, float("-inf")), descending=True)
    row_max = tl.max(sorted_scores, axis=0)
    unnormalized = tl.exp(sorted_scores - row_max)
    probs = unnormalized / tl.sum(unnormalized, axis=0)
    cumulative_before = tl.cumsum(probs, axis=0) - probs
    keep_sorted = cumulative_before < top_p
    cutoff = tl.min(tl.where(keep_sorted, sorted_scores, float("inf")), axis=0)
    return tl.where(mask & (scores >= cutoff), scores, float("-inf"))


@triton.jit
def _refresh_dflash_penalties_kernel(
    src_rep_ptr,
    src_freq_ptr,
    src_pres_ptr,
    dst_rep_ptr,
    dst_freq_ptr,
    dst_pres_ptr,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(
        dst_rep_ptr + offs, tl.load(src_rep_ptr + offs, mask=mask, other=1.0), mask=mask
    )
    tl.store(
        dst_freq_ptr + offs,
        tl.load(src_freq_ptr + offs, mask=mask, other=0.0),
        mask=mask,
    )
    tl.store(
        dst_pres_ptr + offs,
        tl.load(src_pres_ptr + offs, mask=mask, other=0.0),
        mask=mask,
    )


@triton.jit
def _apply_candidate_penalties(
    scores,
    candidates,
    mask,
    req_state,
    tokens_ptr,
    row,
    num_steps: tl.constexpr,
    step,
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
):
    rep_penalty = tl.load(repetition_penalty_ptr + req_state)
    freq_penalty = tl.load(frequency_penalty_ptr + req_state)
    pres_penalty = tl.load(presence_penalty_ptr + req_state)
    use_rep_penalty = (rep_penalty != 1.0) & (rep_penalty > 0.0)
    if use_rep_penalty or freq_penalty != 0.0 or pres_penalty != 0.0:
        in_vocab = mask & (candidates >= 0) & (candidates < vocab_size)
        safe_tokens = tl.where(in_vocab, candidates, 0)
        counts = tl.load(
            output_bin_counts_ptr + req_state * output_bin_counts_stride + safe_tokens,
            mask=in_vocab,
            other=0,
        ).to(tl.int32)
        for prev_step in tl.range(step):
            prev_token = tl.load(tokens_ptr + row * num_steps + prev_step)
            counts = counts + (in_vocab & (safe_tokens == prev_token)).to(tl.int32)
        output_mask = counts > 0
        if use_rep_penalty:
            packed = tl.load(
                prompt_bin_mask_ptr
                + req_state * prompt_bin_mask_stride
                + safe_tokens // 32,
                mask=in_vocab,
                other=0,
            )
            in_prompt = ((packed >> (safe_tokens % 32)) & 1).to(tl.int1)
            scale = tl.where(in_vocab & (in_prompt | output_mask), rep_penalty, 1.0)
            scores = scores * tl.where(scores > 0, 1.0 / scale, scale)
        scores = tl.where(
            in_vocab,
            scores - freq_penalty * counts - pres_penalty * output_mask,
            scores,
        )
    return scores


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    path_state_ptr,
    num_steps: tl.constexpr,
    walk_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    PROPOSAL_TEMPERATURE_SCALE: tl.constexpr,
    PROPOSAL_TOP_P: tl.constexpr,
    repetition_penalty_ptr=None,
    frequency_penalty_ptr=None,
    presence_penalty_ptr=None,
    prompt_bin_mask_ptr=None,
    prompt_bin_mask_stride=0,
    output_bin_counts_ptr=None,
    output_bin_counts_stride=0,
    vocab_size=0,
    HAS_PENALTIES: tl.constexpr = False,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = 0
    for step in range(walk_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )
        if SAMPLE_PROBABILISTIC and temperature != 0.0:
            if HAS_PENALTIES and valid:
                scores = _apply_candidate_penalties(
                    scores,
                    candidates,
                    mask,
                    req_state,
                    tokens_ptr,
                    row,
                    num_steps,
                    step,
                    repetition_penalty_ptr,
                    frequency_penalty_ptr,
                    presence_penalty_ptr,
                    prompt_bin_mask_ptr,
                    prompt_bin_mask_stride,
                    output_bin_counts_ptr,
                    output_bin_counts_stride,
                    vocab_size,
                )
            # Cache the exact temperature-applied proposal scores expected by
            # the shared rejection sampler. This keeps Eagle/MTP's established
            # contract unchanged while matching the DFlash2 selector draw.
            scores = scores / (temperature * PROPOSAL_TEMPERATURE_SCALE)
            if PROPOSAL_TOP_P < 1.0:
                scores = _proposal_nucleus_logits(scores, mask, PROPOSAL_TOP_P)
        scores = scores.to(tl.float64 if USE_FP64 else tl.float32)

        # Candidate token IDs key an independent draft-noise stream.
        position = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            seed,
            position,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
            APPLY_TEMPERATURE=False,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index

    if walk_steps < num_steps:
        tl.store(path_state_ptr + row, previous, mask=valid)


@triton.jit
def _selector_walk_tail_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    path_state_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    PROPOSAL_TEMPERATURE_SCALE: tl.constexpr,
    PROPOSAL_TOP_P: tl.constexpr,
    repetition_penalty_ptr=None,
    frequency_penalty_ptr=None,
    presence_penalty_ptr=None,
    prompt_bin_mask_ptr=None,
    prompt_bin_mask_stride=0,
    output_bin_counts_ptr=None,
    output_bin_counts_stride=0,
    vocab_size=0,
    HAS_PENALTIES: tl.constexpr = False,
):
    """Write the final dependent slot separately on SM70.

    Triton can drop the seventh store of a fully unrolled selector walk during
    CUDA Graph replay on Volta. The first six slots remain fused; this tiny tail
    consumes their persistent path state and guarantees the seventh write.
    """
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = tl.load(path_state_ptr + row, mask=valid, other=0)
    step: tl.constexpr = num_steps - 1
    flat = row * num_steps + step
    score_base = (flat * top_k + previous) * top_k
    scores = tl.load(
        scores_ptr + score_base + offsets,
        mask=mask & valid,
        other=float("-inf"),
    ).to(tl.float32)
    candidate_base = flat * top_k
    candidates = tl.load(
        candidate_ptr + candidate_base + offsets,
        mask=mask & valid,
        other=0,
    )
    if SAMPLE_PROBABILISTIC and temperature != 0.0:
        if HAS_PENALTIES and valid:
            scores = _apply_candidate_penalties(
                scores,
                candidates,
                mask,
                req_state,
                tokens_ptr,
                row,
                num_steps,
                step,
                repetition_penalty_ptr,
                frequency_penalty_ptr,
                presence_penalty_ptr,
                prompt_bin_mask_ptr,
                prompt_bin_mask_stride,
                output_bin_counts_ptr,
                output_bin_counts_stride,
                vocab_size,
            )
        scores = scores / (temperature * PROPOSAL_TEMPERATURE_SCALE)
        if PROPOSAL_TOP_P < 1.0:
            scores = _proposal_nucleus_logits(scores, mask, PROPOSAL_TOP_P)
    scores = scores.to(tl.float64 if USE_FP64 else tl.float32)
    # Candidate token IDs key an independent draft-noise stream.
    position = tl.load(sample_pos_ptr + flat) - 1
    _, index = gumbel_noised_argmax(
        scores,
        candidates,
        mask & valid,
        seed,
        position,
        temperature if SAMPLE_PROBABILISTIC else 0.0,
        IS_DRAFTING=True,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    tl.store(
        realized_scores_ptr + candidate_base + offsets,
        scores,
        mask=mask & valid,
    )
    token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
    tl.store(tokens_ptr + flat, token, mask=valid)


@triton.jit
def _cache_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    cached_score_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    cache_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CACHE_SCORES: tl.constexpr,
):
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    mask = (req_state >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    cache_base = (req_state * cache_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = (
        draft_logits_ptr
        + req_state * draft_logits_stride_0
        + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)
    if CACHE_SCORES:
        tl.store(cached_score_ptr + cache_base + offsets, scores, mask=mask)


@triton.jit
def _apply_ngram_draft_kernel(
    ngram_tokens_ptr,
    ngram_lengths_ptr,
    sample_req_state_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    cached_candidate_ptr,
    cached_score_ptr,
    cache_stride_0,
    cache_stride_1,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CACHE_DRAFT_LOGITS: tl.constexpr,
    CACHE_SCORES: tl.constexpr,
):
    flat = tl.program_id(0)
    batch_idx = flat // num_steps
    step = flat % num_steps
    req_state = tl.load(sample_req_state_ptr + flat)
    valid = (req_state >= 0) & (tl.load(ngram_lengths_ptr + batch_idx) == num_steps)
    token = tl.load(ngram_tokens_ptr + flat, mask=valid, other=0).to(tl.int64)
    tl.store(
        draft_tokens_ptr + batch_idx * draft_tokens_stride + step,
        token,
        mask=valid,
    )

    if CACHE_DRAFT_LOGITS:
        offsets = tl.arange(0, BLOCK_K)
        topk_mask = valid & (offsets < top_k)
        cache_base = (
            cached_candidate_ptr + req_state * cache_stride_0 + step * cache_stride_1
        )
        old_ids = tl.load(cache_base + offsets, mask=topk_mask, other=0)
        logits_base = (
            draft_logits_ptr
            + req_state * draft_logits_stride_0
            + step * draft_logits_stride_1
        )
        tl.store(logits_base + old_ids, -float("inf"), mask=topk_mask)

        is_proposal = offsets == 0
        new_ids = tl.where(is_proposal, token, 0)
        new_scores = tl.where(is_proposal, 0.0, -float("inf"))
        tl.store(cache_base + offsets, new_ids, mask=topk_mask)
        if CACHE_SCORES:
            score_base = (
                cached_score_ptr + req_state * cache_stride_0 + step * cache_stride_1
            )
            tl.store(score_base + offsets, new_scores, mask=topk_mask)
        tl.store(logits_base + token, 0.0, mask=valid)


@triton.jit
def _prepare_lookup_controller_flags_kernel(
    take_flags_ptr,
    emitted_ptr,
    out_ptr,
    full_emitted,
    num_reqs,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_reqs
    take = tl.load(take_flags_ptr + offsets, mask=mask, other=0) > 0
    emitted = tl.load(emitted_ptr + offsets, mask=mask, other=0)
    wants_long = take & (emitted >= full_emitted)
    tl.store(out_ptr + offsets, wants_long.to(tl.int32), mask=mask)


def _advance_lookup_controller(
    *,
    want: bool | None,
    num_reqs: int,
    entry_streak: int,
    sticky_steps: int,
    last_want: bool,
    want_streak: int,
    sticky_remaining: int,
    long_active: bool,
) -> tuple[bool, int, int, bool]:
    """Advance the host-only adaptive q8/q16 controller.

    ``want=None`` means the asynchronous flag copy has not landed. Preserve
    the prior decision in that case instead of synchronizing the decode
    stream merely to choose a verification width.
    """
    if want is None:
        return last_want, want_streak, sticky_remaining, long_active

    if want:
        want_streak = want_streak + 1 if last_want else 1
        if want_streak >= max(entry_streak, 1):
            long_active = True
            sticky_remaining = max(sticky_steps, 0) if num_reqs == 1 else 0
    else:
        want_streak = 0
        if num_reqs == 1 and long_active and sticky_remaining > 0:
            sticky_remaining -= 1
        else:
            long_active = False
            sticky_remaining = 0
    return want, want_streak, sticky_remaining, long_active


@triton.jit
def _scatter_draft_to_req_states_kernel(
    dst_ptr,
    dst_stride,
    sample_idx_mapping_ptr,
    sample_idx_stride,
    src_ptr,
    src_stride,
    num_steps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    req_state_idx = tl.load(sample_idx_mapping_ptr + row * sample_idx_stride)
    if req_state_idx < 0:
        return
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_steps
    vals = tl.load(src_ptr + row * src_stride + offs, mask=mask)
    tl.store(dst_ptr + req_state_idx * dst_stride + offs, vals, mask=mask)


class DFlash2Speculator(DFlashSpeculator):
    _speculator_name = "DFlash2"
    _cached_candidate_scores: torch.Tensor | None = None
    _sparse_target_fn: Any = None

    def try_sample_target(
        self,
        model,
        rejection_sampler,
        hidden_states,
        input_batch,
        grammar_output,
        *,
        allow_graph=True,
    ):
        # Fast O(1) bailout for greedy / grammar / non-probabilistic batches
        # before invoking the full sparse-rejection contract check.
        if (
            grammar_output is not None
            or input_batch.has_structured_output_reqs
            or self.draft_logits is None
            or self._cached_candidate_scores is None
            or input_batch.num_reqs < 1
        ):
            return None
        idx_np = input_batch.idx_mapping_np
        if (
            float(
                rejection_sampler.sampler.sampling_states.temperature.np[int(idx_np[0])]
            )
            <= 0.0
        ):
            return None
        fn = self._sparse_target_fn
        if fn is None:
            # Lazy feature import avoids a speculator/provider initialization cycle.
            from .sparse_rejection import try_dflash2_sparse_target_rejection

            fn = try_dflash2_sparse_target_rejection
            self._sparse_target_fn = fn

        return fn(
            model,
            self,
            rejection_sampler,
            hidden_states,
            input_batch,
            grammar_output,
            allow_graph=allow_graph,
        )

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self._sm70_dflash2_policy = (
            capture_sm70_dflash2_config(vllm_config) or Sm70DFlash2Config()
        )
        self._sm70_dflash2_policy.resolve(qualified=False)
        self._diagnostics = bind_diagnostics(vllm_config)
        self._trace = self._diagnostics.sampling
        self._sparse_target_fn = None
        self._context_kv_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._context_compute_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._context_compute_direct_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._context_store_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._context_store_and_meta_graphs: dict[
            tuple[int, int], torch.cuda.CUDAGraph
        ] = {}
        self._query_fullgraph_descs: dict[tuple[int, int], Any] = {}
        self._builders_with_active_parts: list[Any] = []
        self._flash_v100_routing: Any = None
        self._context_projected_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._context_target_positions: torch.Tensor | None = None
        self._context_aux_buf: torch.Tensor | None = None
        self._target_cg_positions: torch.Tensor | None = None
        self._target_cg_hidden_states: torch.Tensor | None = None
        self._target_cg_aux_hidden_states: list[torch.Tensor] | None = None
        self._target_cg_positions_ptr: int = 0
        self._target_cg_hidden_ptr: int = 0
        self._target_cg_aux_ptrs: tuple[int, ...] = ()
        self._mirrored_penalties_np: np.ndarray | None = None
        self._last_penalty_gpu_refs: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        self._direct_context_logged = False
        self._context_pipeline_logged = False
        self._generates_req_state_draft_tokens = False
        self._prepared_context_batch: InputBatch | None = None
        self._draft_metadata_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._last_active_parts: dict[int, int] = {}
        self._debug_token_dump_count = 0
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.selector_top_k = int(draft_config["selector_top_k"])
        assert self._sm70_dflash2_policy.proposal_temperature_scale is not None
        assert self._sm70_dflash2_policy.proposal_top_p is not None
        self.proposal_temperature_scale = (
            self._sm70_dflash2_policy.proposal_temperature_scale
        )
        self.proposal_top_p = self._sm70_dflash2_policy.proposal_top_p
        if self.proposal_temperature_scale <= 0.0:
            raise ValueError(
                "VLLM_SM70_DFLASH2_PROPOSAL_TEMPERATURE_SCALE must be positive"
            )
        if not 0.0 < self.proposal_top_p <= 1.0:
            raise ValueError("VLLM_SM70_DFLASH2_PROPOSAL_TOP_P must be in (0, 1]")
        if self.proposal_temperature_scale != 1.0 or self.proposal_top_p != 1.0:
            logger.info_once(
                "Using DFlash2 proposal calibration: temperature_scale=%.3f, "
                "top_p=%.3f. Cached q logits preserve exact rejection sampling.",
                self.proposal_temperature_scale,
                self.proposal_top_p,
            )
        self._anchor_indices = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )
        self._selector_tokens = torch.empty(
            self.max_num_reqs,
            self.draft_block,
            dtype=self.draft_tokens.dtype,
            device=device,
        )
        self._selector_scores = torch.empty(
            self.max_num_reqs,
            self.draft_block,
            self.selector_top_k,
            dtype=torch.float32,
            device=device,
        )
        self._cached_candidate_ids = torch.zeros(
            self.max_num_reqs,
            self.num_speculative_steps,
            self.selector_top_k,
            dtype=torch.int64,
            device=device,
        )
        self._cached_candidate_scores = None
        if self._draft_logits_init is not None and sm70_dflash2_enabled(
            "sparse_target_rejection", self._sm70_dflash2_policy
        ):
            self._cached_candidate_scores = torch.full(
                self._cached_candidate_ids.shape,
                -float("inf"),
                dtype=torch.float32,
                device=device,
            )
        self._selector_path_state = torch.empty(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self._debug_backbone_hidden_states: torch.Tensor | None = None
        self._debug_candidate_ids: torch.Tensor | None = None
        self._debug_unary_logits: torch.Tensor | None = None
        self._debug_lattice_scores: torch.Tensor | None = None
        if getattr(self, "_debug_tensor_dump_dir", ""):
            packed_shape = (
                self.max_num_reqs,
                self.draft_block,
                self.selector_top_k,
            )
            self._debug_backbone_hidden_states = torch.empty(
                self.max_num_reqs,
                self.draft_block,
                self.hidden_size,
                dtype=self.dtype,
                device=device,
            )
            self._debug_candidate_ids = torch.empty(
                packed_shape, dtype=torch.int64, device=device
            )
            self._debug_unary_logits = torch.empty(
                packed_shape, dtype=torch.float32, device=device
            )
            self._debug_lattice_scores = torch.empty(
                (*packed_shape, self.selector_top_k),
                dtype=torch.float32,
                device=device,
            )
        self._alignment_candidate_ids: torch.Tensor | None = None
        self._alignment_unary_logits: torch.Tensor | None = None
        self._alignment_lattice_scores: torch.Tensor | None = None
        if self._trace.value("alignment") and sm70_dflash2_enabled(
            "sparse_target_rejection", self._sm70_dflash2_policy
        ):
            packed_shape = (
                self.max_num_reqs,
                self.draft_block,
                self.selector_top_k,
            )
            self._alignment_candidate_ids = torch.empty(
                packed_shape, dtype=torch.int64, device=device
            )
            self._alignment_unary_logits = torch.empty(
                packed_shape, dtype=torch.float32, device=device
            )
            self._alignment_lattice_scores = torch.empty(
                (*packed_shape, self.selector_top_k),
                dtype=torch.float32,
                device=device,
            )
        self._use_sm70_tail = _requires_sm70_tail(device, self.draft_block)

        self._ngram_assist: DFlash2NgramAssist | None = None
        self._ngram_num_hits = 0
        self._ngram_rounds = 0
        self._ngram_skipped_rounds = 0
        speculative_config = getattr(self, "speculative_config", None)
        ngram_assist = bool(
            speculative_config is not None
            and getattr(speculative_config, "ngram_assist", False)
        )
        if (
            speculative_config is not None
            and ngram_assist
            and self.draft_block == self.num_speculative_steps
        ):
            min_ngram = speculative_config.prompt_lookup_min
            max_ngram = speculative_config.prompt_lookup_max
            assert min_ngram is not None and max_ngram is not None
            self._ngram_assist = DFlash2NgramAssist(
                min_ngram=min_ngram,
                max_ngram=max_ngram,
                num_draft_tokens=self.num_speculative_steps,
                max_model_len=self.max_model_len,
            )
            self._ngram_tokens_cpu_tensor = torch.zeros(
                self.max_num_reqs,
                self.num_speculative_steps,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            self._ngram_lengths_cpu_tensor = torch.zeros(
                self.max_num_reqs,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            self._ngram_tokens_cpu = self._ngram_tokens_cpu_tensor.numpy()
            self._ngram_lengths_cpu = self._ngram_lengths_cpu_tensor.numpy()
            self._ngram_tokens = torch.zeros(
                self.max_num_reqs,
                self.num_speculative_steps,
                dtype=torch.int64,
                device=device,
            )
            self._ngram_lengths = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
            logger.info(
                "Enabled DFlash2 ngram assist with prompt lookup [%d, %d] "
                "and draft width %d.",
                min_ngram,
                max_ngram,
                self.num_speculative_steps,
            )

        self._lookup_enabled = bool(
            ngram_assist and self.draft_block < self.num_speculative_steps
        )
        self._req_states = None
        self._penalties_state: Any | None = None
        # Graph-stable penalty mirrors: PenaltiesState stores parameters in
        # rotating UVA pools whose .gpu address changes on every
        # apply_staged_writes(). Captured FULL draft CUDA graphs must bind
        # these fixed-address device tensors and refresh them per step.
        self._repetition_penalty = torch.ones(
            self.max_num_reqs, dtype=torch.float32, device=device
        )
        self._frequency_penalty = torch.zeros(
            self.max_num_reqs, dtype=torch.float32, device=device
        )
        self._presence_penalty = torch.zeros(
            self.max_num_reqs, dtype=torch.float32, device=device
        )
        self._lookup_current_req_key: tuple[int, ...] = ()
        self._lookup_current_eligible = False
        self._lookup_last_emitted: torch.Tensor | None = None
        if self._lookup_enabled:
            if device.type != "cuda":
                raise ValueError("Lookup-augmented DFlash2 requires a CUDA device")
            assert speculative_config is not None
            assert speculative_config.prompt_lookup_min is not None
            assert speculative_config.prompt_lookup_max is not None
            self._lookup_nmin = int(speculative_config.prompt_lookup_min)
            self._lookup_nmax = int(speculative_config.prompt_lookup_max)
            self._sm70_dflash2_policy.lookup.resolve()
            assert self._sm70_dflash2_policy.lookup.nstrong is not None
            self._lookup_nstrong = self._sm70_dflash2_policy.lookup.nstrong
            assert self._sm70_dflash2_policy.lookup.agree is not None
            self._lookup_agree = self._sm70_dflash2_policy.lookup.agree
            assert self._sm70_dflash2_policy.lookup.nmin_tail is not None
            self._lookup_nmin_tail = self._sm70_dflash2_policy.lookup.nmin_tail
            assert self._sm70_dflash2_policy.lookup.long_min is not None
            self._lookup_long_min = self._sm70_dflash2_policy.lookup.long_min
            assert self._sm70_dflash2_policy.lookup.search is not None
            self._lookup_search = self._sm70_dflash2_policy.lookup.search
            self._lookup_adaptive = self._sm70_dflash2_policy.lookup.adaptive
            assert self._sm70_dflash2_policy.lookup.entry_streak is not None
            self._lookup_entry_streak = self._sm70_dflash2_policy.lookup.entry_streak
            assert self._sm70_dflash2_policy.lookup.sticky is not None
            self._lookup_sticky_steps = self._sm70_dflash2_policy.lookup.sticky
            assert self._sm70_dflash2_policy.lookup.cheap_context is not None
            self._lookup_cheap_context = self._sm70_dflash2_policy.lookup.cheap_context
            self._lookup_tokens = torch.zeros(
                self.max_num_reqs,
                self.num_speculative_steps,
                dtype=torch.int32,
                device=device,
            )
            self._lookup_match_len = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
            self._lookup_valid = torch.zeros_like(self._lookup_match_len)
            self._lookup_eligible = torch.zeros_like(self._lookup_match_len)
            self._lookup_use = torch.zeros(
                self.max_num_reqs,
                self.num_speculative_steps,
                dtype=torch.int32,
                device=device,
            )
            self._lookup_take_flags = torch.zeros_like(self._lookup_match_len)
            self._lookup_controller_flags = torch.zeros_like(self._lookup_match_len)
            self._lookup_hits = torch.zeros((), dtype=torch.int64, device=device)
            self._lookup_copy_stream = torch.cuda.Stream(device=device)
            self._lookup_copy_event = torch.cuda.Event()
            self._lookup_flags_cpu = torch.zeros(
                self.max_num_reqs,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            self._lookup_copy_pending = False
            self._lookup_pending_req_key: tuple[int, ...] = ()
            self._lookup_pending_num_reqs = 0
            self._lookup_last_want = False
            self._lookup_want_streak = 0
            self._lookup_sticky_remaining = 0
            self._lookup_long_active = False
            self._lookup_controller_req_key: tuple[int, ...] = ()
            self._lookup_last_verify_tokens = 0
            self._lookup_q8_rounds = 0
            self._lookup_q16_rounds = 0
            logger.info(
                "Enabled GPU lookup-augmented DFlash2: model drafts=%d, "
                "max target drafts=%d, ngram=[%d,%d], adaptive=%s.",
                self.draft_block,
                self.num_speculative_steps,
                self._lookup_nmin,
                self._lookup_nmax,
                self._lookup_adaptive,
            )

    @property
    def requires_host_token_state(self) -> bool:
        """Whether the runner must expose async samples and request history."""
        return self._ngram_assist is not None

    def set_req_states(self, req_states) -> None:
        """Expose the request token history used by the device lookup."""
        self._req_states = req_states

    def set_target_cudagraph_buffers(
        self,
        positions: torch.Tensor | None,
        hidden_states: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> None:
        """Bind target FULL CUDAGraph output buffers for zero-copy context graphs."""
        self._target_cg_positions = positions
        self._target_cg_hidden_states = hidden_states
        self._target_cg_aux_hidden_states = (
            list(aux_hidden_states) if aux_hidden_states else None
        )
        self._target_cg_positions_ptr = (
            int(positions.data_ptr()) if positions is not None else 0
        )
        self._target_cg_hidden_ptr = (
            int(hidden_states.data_ptr()) if hidden_states is not None else 0
        )
        self._target_cg_aux_ptrs = (
            tuple(int(h.data_ptr()) for h in aux_hidden_states)
            if aux_hidden_states
            else ()
        )

    def set_penalties_state(self, penalties_state) -> None:
        """Expose target sampling penalties so probabilistic proposals stay aligned."""
        self._penalties_state = penalties_state
        self._mirrored_penalties_np = None
        self._last_penalty_gpu_refs = None
        self._refresh_penalties()

    def _refresh_penalties(self) -> None:
        """Copy live rotating UVA penalty pools into graph-stable device buffers."""
        penalties = self._penalties_state
        if self.draft_logits is None or penalties is None:
            return
        rep_src = penalties.repetition_penalty
        freq_src = penalties.frequency_penalty
        pres_src = penalties.presence_penalty
        rep_gpu = rep_src.gpu
        freq_gpu = freq_src.gpu
        pres_gpu = pres_src.gpu
        rep_pool = getattr(rep_src, "pool", None)
        freq_pool = getattr(freq_src, "pool", None)
        pres_pool = getattr(pres_src, "pool", None)
        has_pools = (
            rep_pool is not None and freq_pool is not None and pres_pool is not None
        )
        # UvaBackedTensor.copy_to_uva() produces a new slice object on every
        # penalty write; holding strong refs guarantees identity cannot alias
        # until an actual penalty update occurs.
        last_refs = self._last_penalty_gpu_refs
        if (
            has_pools
            and last_refs is not None
            and rep_gpu is last_refs[0]
            and freq_gpu is last_refs[1]
            and pres_gpu is last_refs[2]
        ):
            return
        n = min(
            int(self._repetition_penalty.numel()),
            int(rep_gpu.numel()),
        )
        if n <= 0:
            return
        shadow = getattr(self, "_mirrored_penalties_np", None)
        live_arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if has_pools:
            assert (
                rep_pool is not None and freq_pool is not None and pres_pool is not None
            )
            rep_np = rep_pool._uva_bufs[rep_pool._curr].np[:n]
            freq_np = freq_pool._uva_bufs[freq_pool._curr].np[:n]
            pres_np = pres_pool._uva_bufs[pres_pool._curr].np[:n]
            if (
                shadow is not None
                and shadow.shape == (3, n)
                and np.array_equal(rep_np, shadow[0])
                and np.array_equal(freq_np, shadow[1])
                and np.array_equal(pres_np, shadow[2])
            ):
                self._last_penalty_gpu_refs = (rep_gpu, freq_gpu, pres_gpu)
                return
            live_arrays = (rep_np, freq_np, pres_np)

        if self.device.type == "cuda" and rep_gpu.is_cuda:
            block = triton.next_power_of_2(min(max(n, 32), 1024))
            _refresh_dflash_penalties_kernel[(triton.cdiv(n, block),)](
                rep_gpu,
                freq_gpu,
                pres_gpu,
                self._repetition_penalty,
                self._frequency_penalty,
                self._presence_penalty,
                n,
                BLOCK=block,
                num_warps=1 if block <= 128 else 4,
            )
        else:
            self._repetition_penalty[:n].copy_(rep_gpu[:n], non_blocking=True)
            self._frequency_penalty[:n].copy_(freq_gpu[:n], non_blocking=True)
            self._presence_penalty[:n].copy_(pres_gpu[:n], non_blocking=True)

        if live_arrays is not None:
            if shadow is None or shadow.shape != (3, n):
                shadow = np.empty((3, n), dtype=np.float32)
                self._mirrored_penalties_np = shadow
            shadow[0] = live_arrays[0]
            shadow[1] = live_arrays[1]
            shadow[2] = live_arrays[2]
            self._last_penalty_gpu_refs = (rep_gpu, freq_gpu, pres_gpu)

    def _reset_lookup_controller(self, req_key: tuple[int, ...]) -> None:
        self._lookup_controller_req_key = req_key
        self._lookup_last_want = False
        self._lookup_want_streak = 0
        self._lookup_sticky_remaining = 0
        self._lookup_long_active = False

    def _record_lookup_width(self, draft_tokens: int, reason: str) -> int:
        """Record the asynchronously selected target verification width."""
        verify_tokens = 1 + draft_tokens
        if draft_tokens == self.draft_block:
            self._lookup_q8_rounds += 1
        else:
            self._lookup_q16_rounds += 1
        if (
            self._diagnostics.trace.dflash.value("profile")
            and verify_tokens != self._lookup_last_verify_tokens
        ):
            logger.info(
                "DFlash2 lookup target verifier selected q%d (%s); "
                "q8_rounds=%d, q16_rounds=%d.",
                verify_tokens,
                reason,
                self._lookup_q8_rounds,
                self._lookup_q16_rounds,
            )
        self._lookup_last_verify_tokens = verify_tokens
        return draft_tokens

    def _prepare_proposal_runtime(
        self,
        input_batch,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
    ) -> None:
        """Refresh penalty mirrors, lookup eligibility and controller inputs."""
        del num_rejected
        self._refresh_penalties()
        if not self._lookup_enabled:
            return

        num_reqs = input_batch.num_reqs
        req_key = tuple(int(index) for index in input_batch.idx_mapping_np[:num_reqs])
        self._lookup_current_req_key = req_key
        self._lookup_last_emitted = num_sampled[:num_reqs]

        # Grammar validation keeps the checkpoint-native q8 scheduler
        # contract. Prefill rows have no stable generated suffix to extend.
        self._lookup_eligible.zero_()
        eligible = np.logical_not(input_batch.is_prefilling_np[:num_reqs])
        if input_batch.has_structured_output_reqs:
            eligible.fill(False)
        self._lookup_current_eligible = bool(num_reqs and eligible.all())
        eligible_cpu = torch.from_numpy(eligible.astype(np.int32, copy=False))
        self._lookup_eligible[:num_reqs].copy_(eligible_cpu, non_blocking=True)

        if req_key != self._lookup_controller_req_key:
            self._reset_lookup_controller(req_key)

    def _consume_lookup_flags(self) -> bool | None:
        """Return the last completed batch-wide lookup decision, if ready."""
        if not self._lookup_copy_pending or not self._lookup_copy_event.query():
            return None

        pending_key = self._lookup_pending_req_key
        pending_num_reqs = self._lookup_pending_num_reqs
        self._lookup_copy_pending = False
        if pending_key != self._lookup_current_req_key or pending_num_reqs <= 0:
            return False
        return bool(self._lookup_flags_cpu[:pending_num_reqs].numpy().all())

    def _queue_lookup_flags(self, num_reqs: int) -> None:
        """Asynchronously copy the current q16 signal into pinned host memory."""
        if self._lookup_copy_pending or self._lookup_last_emitted is None:
            return

        block = triton.next_power_of_2(max(num_reqs, 1))
        _prepare_lookup_controller_flags_kernel[(1,)](
            self._lookup_take_flags,
            self._lookup_last_emitted,
            self._lookup_controller_flags,
            1 + self.draft_block,
            num_reqs,
            BLOCK=block,
            num_warps=1,
        )
        current_stream = torch.cuda.current_stream(self.device)
        self._lookup_copy_stream.wait_stream(current_stream)
        with torch.cuda.stream(self._lookup_copy_stream):
            self._lookup_flags_cpu[:num_reqs].copy_(
                self._lookup_controller_flags[:num_reqs], non_blocking=True
            )
            self._lookup_copy_event.record(self._lookup_copy_stream)
        self._lookup_pending_req_key = self._lookup_current_req_key
        self._lookup_pending_num_reqs = num_reqs
        self._lookup_copy_pending = True

    def next_num_draft_tokens(self) -> int:
        """Choose q8 or q16 for the next target verification step."""
        if not self._lookup_enabled:
            return self.num_speculative_steps

        num_reqs = len(self._lookup_current_req_key)
        if num_reqs == 0 or not self._lookup_current_eligible:
            self._reset_lookup_controller(self._lookup_current_req_key)
            return self._record_lookup_width(self.draft_block, "ineligible")

        want = self._consume_lookup_flags()
        self._queue_lookup_flags(num_reqs)
        if not self._lookup_adaptive:
            return self._record_lookup_width(
                self.num_speculative_steps, "adaptive-disabled"
            )
        if (
            self._lookup_cheap_context > 0
            and self.draft_max_seq_len <= self._lookup_cheap_context
        ):
            return self._record_lookup_width(
                self.num_speculative_steps, "cheap-context"
            )

        (
            self._lookup_last_want,
            self._lookup_want_streak,
            self._lookup_sticky_remaining,
            self._lookup_long_active,
        ) = _advance_lookup_controller(
            want=want,
            num_reqs=num_reqs,
            entry_streak=self._lookup_entry_streak,
            sticky_steps=self._lookup_sticky_steps,
            last_want=self._lookup_last_want,
            want_streak=self._lookup_want_streak,
            sticky_remaining=self._lookup_sticky_remaining,
            long_active=self._lookup_long_active,
        )
        width = (
            self.num_speculative_steps if self._lookup_long_active else self.draft_block
        )
        reason = "strong-copy" if self._lookup_long_active else "adaptive-default"
        return self._record_lookup_width(width, reason)

    def capture_target_sampler(self, model: torch.nn.Module, rejection_sampler) -> None:
        if rejection_sampler is not None:
            from .sampler_graph import pre_capture_dflash2_sampler_graphs

            pre_capture_dflash2_sampler_graphs(model, self, rejection_sampler)

    def capture(self) -> None:
        super().capture()
        if (
            not (
                sm70_dflash2_enabled("context_kv_graph", self._sm70_dflash2_policy)
                or sm70_dflash2_enabled("context_pipeline", self._sm70_dflash2_policy)
            )
            or self.device.type != "cuda"
            or torch.cuda.get_device_capability(self.device) != (7, 0)
            or self.num_query_per_req != 8
            or self.query_cudagraph_manager is None
            or not self.query_cudagraph_manager.graphs
        ):
            return
        # Match the existing FULL query graphs, rather than a model name or a
        # concurrency whitelist. Context graphs use exact real token counts;
        # padding target context would otherwise write stale rejected rows.
        shapes = sorted(
            {
                (desc.num_reqs, desc.num_tokens)
                for desc in self.query_cudagraph_manager.graphs
                if desc.cg_mode == CUDAGraphMode.FULL
                and desc.num_reqs is not None
                and desc.num_tokens == desc.num_reqs * self.num_query_per_req
                and desc.num_tokens <= self.hidden_states.shape[0]
            }
        )
        if not shapes:
            return
        # Capturing a write graph must not race multiple dummy rows into the
        # null KV block. Real accepted slots are refreshed before each replay.
        self._context_slot_mappings.fill_(PAD_SLOT_ID)
        pipeline = sm70_dflash2_enabled("context_pipeline", self._sm70_dflash2_policy)
        if pipeline:
            max_graph_tokens = max(tokens for _, tokens in shapes)
            self._context_target_positions = torch.zeros_like(
                self.context_positions[:max_graph_tokens]
            )
            if getattr(self.model.model, "use_aux_hidden_state", False):
                proj_dtype = (
                    self.model.get_aux_hidden_state_dtype() or self.hidden_states.dtype
                )
                self._context_aux_buf = torch.zeros(
                    (max_graph_tokens, self.model.model.fc.input_size),
                    dtype=proj_dtype,
                    device=self.device,
                )
                # Warm up fc + all_gather outside CUDA graph capture.
                _ = self.model.combine_hidden_states(
                    self._context_aux_buf[:max_graph_tokens]
                )
        # Share one private CUDA graph pool across all context/metadata graphs
        # (which execute serially on the model stream and never overlap with
        # query graphs) and capture largest-first so smaller shapes reuse the
        # high-water mark segments instead of creating 24 separate pools.
        context_pool = torch.cuda.graph_pool_handle()
        self._context_graph_pool = context_pool
        for _, num_tokens in reversed(shapes):
            slots = (
                [
                    self._context_slot_mappings[i][:num_tokens]
                    for i in self._layer_group_idx
                ]
                if self._layer_group_idx is not None
                else self._context_slot_mappings[0][:num_tokens]
            )
            graph = torch.cuda.CUDAGraph()
            # All inputs are persistent draft buffers refreshed by propose().
            with torch.cuda.graph(graph, pool=context_pool):
                super()._precompute_context_kv(
                    self.hidden_states[:num_tokens],
                    self.context_positions[:num_tokens],
                    slots,
                )
            self._context_kv_graphs[num_tokens] = graph
            if not pipeline:
                continue
            assert self._context_target_positions is not None
            compute = torch.cuda.CUDAGraph()
            with torch.cuda.graph(compute, pool=context_pool):
                if self._context_aux_buf is not None:
                    combined = self.model.combine_hidden_states(
                        self._context_aux_buf[:num_tokens]
                    )
                    self.hidden_states[:num_tokens].copy_(combined)
                all_k, all_v = self.model.model.compute_context_kv(
                    self.hidden_states[:num_tokens],
                    self._context_target_positions[:num_tokens],
                )
            write = torch.cuda.CUDAGraph()
            with torch.cuda.graph(write, pool=context_pool):
                self.model.model.store_context_kv(all_k, all_v, slots)
            self._context_compute_graphs[num_tokens] = compute
            self._context_store_graphs[num_tokens] = write
            self._context_projected_kv[num_tokens] = (all_k, all_v)
            cg_pos = self._target_cg_positions
            cg_aux = self._target_cg_aux_hidden_states
            cg_hid = self._target_cg_hidden_states
            can_capture_direct = (
                cg_pos is not None
                and cg_pos.shape[0] >= num_tokens
                and (
                    (
                        self._context_aux_buf is not None
                        and cg_aux is not None
                        and len(cg_aux) > 0
                        and all(h.shape[0] >= num_tokens for h in cg_aux)
                    )
                    or (
                        self._context_aux_buf is None
                        and cg_hid is not None
                        and cg_hid.shape[0] >= num_tokens
                    )
                )
            )
            if can_capture_direct:
                assert cg_pos is not None
                compute_direct = torch.cuda.CUDAGraph()
                with torch.cuda.graph(compute_direct, pool=context_pool):
                    if self._context_aux_buf is not None:
                        assert cg_aux is not None
                        torch.cat(
                            [h[:num_tokens] for h in cg_aux],
                            dim=-1,
                            out=self._context_aux_buf[:num_tokens],
                        )
                        combined = self.model.combine_hidden_states(
                            self._context_aux_buf[:num_tokens]
                        )
                        self.hidden_states[:num_tokens].copy_(combined)
                    else:
                        assert cg_hid is not None
                        self.hidden_states[:num_tokens].copy_(cg_hid[:num_tokens])
                    compute_fn = self.model.model.compute_context_kv
                    if "out_k" in compute_fn.__code__.co_varnames:
                        compute_fn(
                            self.hidden_states[:num_tokens],
                            cg_pos[:num_tokens],
                            out_k=all_k,
                            out_v=all_v,
                        )
                    else:
                        d_k, d_v = compute_fn(
                            self.hidden_states[:num_tokens],
                            cg_pos[:num_tokens],
                        )
                        all_k.copy_(d_k)
                        all_v.copy_(d_v)
                self._context_compute_direct_graphs[num_tokens] = compute_direct
        logger.info(
            "SM70 DFlash2 context KV CUDA graphs captured for token counts %s; "
            "pre-sampling projection=%s.",
            sorted(self._context_kv_graphs),
            pipeline,
        )
        self._capture_draft_metadata_graph(shapes, pool=context_pool)

    def _capture_draft_metadata_graph(
        self, shapes: list[tuple[int, int]], pool=None
    ) -> None:
        from vllm.v1.attention.backends.flash_v100 import (
            FlashAttnV100Impl,
            FlashAttnV100MetadataBuilder,
        )
        from vllm.v1.attention.backends.flash_v100.spec.smallq_metadata import (
            sm70_prepare_smallq_decode_metadata,
        )

        has_causal = (
            any(self._group_causal.values())
            if isinstance(self._group_causal, dict)
            else self._group_causal
        )
        if self.block_tables.cp_size != 1 and any(
            self.block_tables._dcp_sharded[gid] for gid in self.draft_kv_cache_group_ids
        ):
            return
        if any(
            not isinstance(a.impl, FlashAttnV100Impl)
            or a.impl.use_triton_prefill
            or not a.impl.use_flash_v100_prefill_paged
            or a.impl.prefix_anchored_decode_window is not None
            for a in self.model.model._attn_layers
        ):
            return
        builders = []
        for gid, groups in enumerate(self.attn_groups):
            for group in groups:
                builder = group.get_metadata_builder(0)
                if (
                    not isinstance(builder, FlashAttnV100MetadataBuilder)
                    or not builder._is_dflash_draft_model
                    or builder.metadata_workspace.draft.shape is None
                ):
                    return
                builders.append((gid, builder))
        if not builders:
            return
        self._draft_metadata_builders = builders
        self._builders_with_active_parts = [
            builder
            for _gid, builder in builders
            if getattr(builder, "_decode_active_num_partitions", None) is not None
        ]
        if self._builders_with_active_parts:
            from vllm.v1.attention.backends.flash_v100 import routing as _routing

            self._flash_v100_routing = _routing
        self._query_fullgraph_descs.clear()
        if self.query_cudagraph_manager is not None:
            for desc in self.query_cudagraph_manager.graphs:
                if (
                    desc.cg_mode == CUDAGraphMode.FULL
                    and desc.num_reqs is not None
                    and desc.uniform_token_count == self.num_query_per_req
                    and desc.num_tokens == desc.num_reqs * self.num_query_per_req
                    and desc.attention_context_bucket is None
                ):
                    self._query_fullgraph_descs[desc.num_reqs, desc.num_tokens] = desc
        for num_reqs, num_tokens in reversed(shapes):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                for gid, builder in builders:
                    bt = self.block_tables.input_block_tables[gid][:num_reqs]
                    sl = self.input_buffers.seq_lens[:num_reqs]
                    qsl = self.input_buffers.query_start_loc[: num_reqs + 1]
                    builder.copy_dflash_graph_metadata(bt, sl, qsl)
                    if (
                        has_causal
                        and builder.metadata_workspace.smallq.block_table is not None
                        and builder.metadata_workspace.smallq.seq_lens is not None
                        and builder.metadata_workspace.smallq.query_start_loc
                        is not None
                    ):
                        sm70_prepare_smallq_decode_metadata(
                            builder.metadata_workspace.smallq.block_table,
                            builder.metadata_workspace.smallq.seq_lens,
                            builder.metadata_workspace.smallq.query_start_loc,
                            bt,
                            sl,
                            qsl,
                            num_reqs=num_reqs,
                            num_query_tokens=num_tokens,
                            real_num_query_tokens=num_tokens,
                        )
            self._draft_metadata_graphs[num_reqs, num_tokens] = graph
            projected = self._context_projected_kv.get(num_tokens)
            if projected is not None:
                all_k, all_v = projected
                slots = (
                    [
                        self._context_slot_mappings[i][:num_tokens]
                        for i in self._layer_group_idx
                    ]
                    if self._layer_group_idx is not None
                    else self._context_slot_mappings[0][:num_tokens]
                )
                combined = torch.cuda.CUDAGraph()
                with torch.cuda.graph(combined, pool=pool):
                    self.model.model.store_context_kv(all_k, all_v, slots)
                    for gid, builder in builders:
                        bt = self.block_tables.input_block_tables[gid][:num_reqs]
                        sl = self.input_buffers.seq_lens[:num_reqs]
                        qsl = self.input_buffers.query_start_loc[: num_reqs + 1]
                        builder.copy_dflash_graph_metadata(bt, sl, qsl)
                        if (
                            has_causal
                            and builder.metadata_workspace.smallq.block_table
                            is not None
                            and builder.metadata_workspace.smallq.seq_lens is not None
                            and builder.metadata_workspace.smallq.query_start_loc
                            is not None
                        ):
                            sm70_prepare_smallq_decode_metadata(
                                builder.metadata_workspace.smallq.block_table,
                                builder.metadata_workspace.smallq.seq_lens,
                                builder.metadata_workspace.smallq.query_start_loc,
                                bt,
                                sl,
                                qsl,
                                num_reqs=num_reqs,
                                num_query_tokens=num_tokens,
                                real_num_query_tokens=num_tokens,
                            )
                self._context_store_and_meta_graphs[num_reqs, num_tokens] = combined
        logger.info(
            "SM70 DFlash2 paged graph metadata refresh captured "
            "(causal=%s, fused=%d): %s.",
            has_causal,
            len(self._context_store_and_meta_graphs),
            shapes,
        )

    def _sync_draft_active_partitions(self) -> None:
        builders = self._builders_with_active_parts
        if not builders:
            return
        routing = self._flash_v100_routing
        if routing is None:
            from vllm.v1.attention.backends.flash_v100 import routing as _routing

            routing = _routing
            self._flash_v100_routing = routing
        hint = max(1, int(getattr(self, "draft_max_seq_len", 1) or 1))
        for builder in builders:
            active_parts = builder._decode_active_num_partitions
            ps = routing.decode_partition_size_for_metadata(
                hint, policy=builder._graph_policy
            )
            parts = max(1, (hint + ps - 1) // ps)
            key = id(active_parts)
            if self._last_active_parts.get(key) != parts:
                active_parts.fill_(parts)
                self._last_active_parts[key] = parts

    def _refresh_draft_graph_metadata(self, num_reqs: int, num_tokens: int) -> bool:
        graph = self._draft_metadata_graphs.get((num_reqs, num_tokens))
        if graph is None:
            return False
        # Keep dynamic partition count synchronized with current max_seq_len if used.
        self._sync_draft_active_partitions()
        # prepare_dflash_inputs refreshes real rows and zeroes padded seq_lens.
        # Copy the entire captured batch so shrinking batches cannot retain
        # another request's metadata from a previous replay.
        graph.replay()
        return True

    def prepare_target_context(
        self,
        input_batch: InputBatch,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> None:
        self._prepared_context_batch = None
        num_tokens = input_batch.num_tokens
        graph = self._context_compute_graphs.get(num_tokens)
        num_reqs = input_batch.num_reqs
        nq = self.num_query_per_req
        if (
            graph is None
            or num_reqs * nq != num_tokens
            or input_batch.num_draft_tokens != num_reqs * (nq - 1)
        ):
            return
        if num_reqs == 1:
            if (
                input_batch.is_prefilling_np[0]
                or int(input_batch.num_scheduled_tokens[0]) != nq
            ):
                return
        elif np.any(input_batch.is_prefilling_np) or np.any(
            input_batch.num_scheduled_tokens != nq
        ):
            return
        direct_graph = self._context_compute_direct_graphs.get(num_tokens)
        if (
            direct_graph is not None
            and int(input_batch.positions.data_ptr()) == self._target_cg_positions_ptr
        ):
            if self._context_aux_buf is not None:
                if (
                    aux_hidden_states
                    and len(aux_hidden_states) == len(self._target_cg_aux_ptrs)
                    and all(
                        int(h.data_ptr()) == ptr
                        for h, ptr in zip(aux_hidden_states, self._target_cg_aux_ptrs)
                    )
                ):
                    direct_graph.replay()
                    self._prepared_context_batch = input_batch
                    if not self._direct_context_logged:
                        self._direct_context_logged = True
                        logger.info_once(
                            "Using SM70 DFlash2 direct context pipeline "
                            "before target sampling."
                        )
                    return
            elif not aux_hidden_states and (
                int(hidden_states.data_ptr()) == self._target_cg_hidden_ptr
            ):
                direct_graph.replay()
                self._prepared_context_batch = input_batch
                if not self._direct_context_logged:
                    self._direct_context_logged = True
                    logger.info_once(
                        "Using SM70 DFlash2 direct context pipeline "
                        "before target sampling."
                    )
                return

        if self._context_aux_buf is not None:
            if not aux_hidden_states:
                return
            torch.cat(
                [h[:num_tokens] for h in aux_hidden_states],
                dim=-1,
                out=self._context_aux_buf[:num_tokens],
            )
        else:
            if aux_hidden_states:
                hidden_states = self._combine_aux_hidden_states(aux_hidden_states)
            self.hidden_states[:num_tokens].copy_(hidden_states[:num_tokens])
        assert self._context_target_positions is not None
        self._context_target_positions[:num_tokens].copy_(
            input_batch.positions[:num_tokens]
        )
        # Each request's accepted rows retain their original positions. Only
        # after sampling does prepare_dflash_inputs mark rejected KV slots PAD.
        graph.replay()
        self._prepared_context_batch = input_batch
        if not self._context_pipeline_logged:
            self._context_pipeline_logged = True
            logger.info_once(
                "Using SM70 DFlash2 context pipeline before target sampling."
            )

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        num_tokens_across_dp: torch.Tensor | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        output_copy_event: torch.cuda.Event | None = None,
        sampled_token_ids_cpu: np.ndarray | None = None,
        num_sampled_tokens_cpu: np.ndarray | None = None,
        all_token_ids_cpu: np.ndarray | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        num_query_tokens = num_reqs * self.num_query_per_req
        key = (num_reqs, num_query_tokens)
        combined_graph = (
            self._context_store_and_meta_graphs.get(key)
            if self._prepared_context_batch is input_batch
            and not dummy_run
            and not is_profile
            and self.dp_size == 1
            and self._ngram_assist is None
            and not self._lookup_enabled
            and not getattr(self, "_debug_proposal_stages", False)
            and not getattr(self, "_debug_tensor_dump_dir", "")
            and not self._trace.value("alignment")
            else None
        )
        query_desc = (
            self._query_fullgraph_descs.get(key) if combined_graph is not None else None
        )
        if combined_graph is not None and query_desc is not None:
            self._wrote_req_state_draft_tokens = False
            self._prepared_context_batch = None
            self._debug_real_proposal = True
            ub = input_batch.seq_lens_cpu_upper_bound
            if num_reqs == 1:
                max_seq_len = int(ub[0].item())
            else:
                max_seq_len = int(max(ub[:num_reqs].tolist()))
            self.draft_max_seq_len = min(
                max_seq_len + self.num_query_per_req, self.max_model_len
            )
            self._refresh_penalties()
            query_slot_mappings = self._require_query_slot_mappings()
            bt = self.block_tables
            for i, gid in enumerate(self.draft_kv_cache_group_ids):
                group_dcp = bt._dcp_sharded[gid]
                group_cp_size = bt.cp_size if group_dcp else 1
                group_cp_rank = bt.cp_rank if group_dcp else 0
                prepare_dflash_inputs(
                    self.input_buffers,
                    query_slot_mappings[gid],
                    self.context_positions,
                    self._context_slot_mappings[i],
                    self.sample_indices,
                    self.sample_pos,
                    self.sample_idx_mapping,
                    self.temperature,
                    self.seeds,
                    input_batch,
                    num_sampled,
                    num_rejected,
                    last_sampled,
                    next_prefill_tokens,
                    temperature,
                    seeds,
                    bt.input_block_tables[gid],
                    bt.kernel_block_sizes[gid],
                    group_cp_rank,
                    group_cp_size,
                    bt.cp_interleave,
                    self.parallel_drafting_token_id,
                    self.num_query_per_req,
                    self.draft_block,
                    self.max_num_reqs,
                    self.max_num_tokens,
                    self.max_model_len,
                    self.sample_from_anchor,
                )
            self._sync_draft_active_partitions()
            combined_graph.replay()
            assert self.query_cudagraph_manager is not None
            self.query_cudagraph_manager.run_fullgraph(query_desc)
            if self._generates_req_state_draft_tokens:
                self._wrote_req_state_draft_tokens = True
            return self.draft_tokens[:num_reqs]

        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            num_tokens_across_dp=num_tokens_across_dp,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            output_copy_event=output_copy_event,
            sampled_token_ids_cpu=sampled_token_ids_cpu,
            num_sampled_tokens_cpu=num_sampled_tokens_cpu,
            all_token_ids_cpu=all_token_ids_cpu,
        )

    def _get_prepared_context_hidden(
        self, input_batch: InputBatch
    ) -> torch.Tensor | None:
        if self._prepared_context_batch is input_batch:
            return self.hidden_states[: input_batch.num_tokens]
        return None

    def _precompute_context_kv(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor | list[torch.Tensor | None] | None,
    ) -> None:
        num_tokens = hidden_states.shape[0]
        prepared = self._prepared_context_batch
        self._prepared_context_batch = None
        if (
            prepared is not None
            and prepared.num_tokens == num_tokens
            and slots is not None
        ):
            self._context_store_graphs[num_tokens].replay()
            return
        graph = self._context_kv_graphs.get(num_tokens)
        if graph is not None and slots is not None:
            graph.replay()
            return
        super()._precompute_context_kv(hidden_states, positions, slots)

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # The selector walk and rejection sampler must consume identical scores.
        # BF16 rounding measurably changes candidate order, so keep this FP32.
        return torch.float32, -float("inf")

    def _sample_path(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
    ) -> None:
        # The SM70 tail must consume the exact same packed lattice as the
        # prefix walk. Keep one persistent view instead of creating temporary
        # contiguous inputs only for the first launch.
        scores = scores.contiguous()
        candidate_ids = candidate_ids.contiguous()
        block_k = triton.next_power_of_2(self.selector_top_k)
        walk_steps = self.draft_block - 1 if self._use_sm70_tail else self.draft_block
        penalties = self._penalties_state
        if self.draft_logits is not None and penalties is not None:
            has_penalties = True
            rep_ptr = self._repetition_penalty
            freq_ptr = self._frequency_penalty
            pres_ptr = self._presence_penalty
            prompt_mask_ptr = penalties.prompt_bin_mask
            prompt_mask_stride = penalties.prompt_bin_mask.stride(0)
            out_counts_ptr = penalties.output_bin_counts
            out_counts_stride = penalties.output_bin_counts.stride(0)
            vocab_size = int(penalties.vocab_size)
        else:
            has_penalties = False
            rep_ptr = self.temperature
            freq_ptr = self.temperature
            pres_ptr = self.temperature
            prompt_mask_ptr = self._selector_path_state
            prompt_mask_stride = 0
            out_counts_ptr = self._selector_path_state
            out_counts_stride = 0
            vocab_size = 0
        tokens_out = (
            self.draft_tokens
            if (
                self.draft_tokens.shape[1] == self.draft_block
                and self.draft_tokens.is_contiguous()
            )
            else self._selector_tokens
        )
        _selector_walk_kernel[(num_reqs,)](
            scores,
            candidate_ids,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            tokens_out,
            self._selector_scores,
            self._selector_path_state,
            num_steps=self.draft_block,
            walk_steps=walk_steps,
            top_k=self.selector_top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=self.draft_logits is not None,
            USE_FP64=self.use_fp64_gumbel,
            PROPOSAL_TEMPERATURE_SCALE=self.proposal_temperature_scale,
            PROPOSAL_TOP_P=self.proposal_top_p,
            repetition_penalty_ptr=rep_ptr,
            frequency_penalty_ptr=freq_ptr,
            presence_penalty_ptr=pres_ptr,
            prompt_bin_mask_ptr=prompt_mask_ptr,
            prompt_bin_mask_stride=prompt_mask_stride,
            output_bin_counts_ptr=out_counts_ptr,
            output_bin_counts_stride=out_counts_stride,
            vocab_size=vocab_size,
            HAS_PENALTIES=has_penalties,
            num_warps=1,
        )
        if self._use_sm70_tail:
            _selector_walk_tail_kernel[(num_reqs,)](
                scores,
                candidate_ids,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                tokens_out,
                self._selector_scores,
                self._selector_path_state,
                num_steps=self.draft_block,
                top_k=self.selector_top_k,
                BLOCK_K=block_k,
                SAMPLE_PROBABILISTIC=self.draft_logits is not None,
                USE_FP64=self.use_fp64_gumbel,
                PROPOSAL_TEMPERATURE_SCALE=self.proposal_temperature_scale,
                PROPOSAL_TOP_P=self.proposal_top_p,
                repetition_penalty_ptr=rep_ptr,
                frequency_penalty_ptr=freq_ptr,
                presence_penalty_ptr=pres_ptr,
                prompt_bin_mask_ptr=prompt_mask_ptr,
                prompt_bin_mask_stride=prompt_mask_stride,
                output_bin_counts_ptr=out_counts_ptr,
                output_bin_counts_stride=out_counts_stride,
                vocab_size=vocab_size,
                HAS_PENALTIES=has_penalties,
                num_warps=1,
            )

    def _cache_draft_logits(self, candidate_ids: torch.Tensor, num_sample: int) -> None:
        draft_logits = self.draft_logits
        assert draft_logits is not None
        cached_scores = self._cached_candidate_scores
        block_k = triton.next_power_of_2(self.selector_top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits,
            self._cached_candidate_ids,
            self._selector_scores if cached_scores is None else cached_scores,
            candidate_ids,
            self._selector_scores,
            self.sample_idx_mapping,
            draft_logits.stride(0),
            draft_logits.stride(1),
            num_steps=self.draft_block,
            cache_steps=self.num_speculative_steps,
            top_k=self.selector_top_k,
            BLOCK_K=block_k,
            CACHE_SCORES=cached_scores is not None,
            num_warps=1,
        )

    def get_sparse_draft_logits(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return request-slot proposal candidates for sparse rejection."""
        if self.draft_logits is None or self._cached_candidate_scores is None:
            return None
        return self._cached_candidate_ids, self._cached_candidate_scores

    def get_selector_alignment_shadow(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return packed selector tensors for an explicitly enabled diagnostic."""
        if self._alignment_candidate_ids is None:
            return None
        assert self._alignment_unary_logits is not None
        assert self._alignment_lattice_scores is not None
        return (
            self._alignment_candidate_ids,
            self._alignment_unary_logits,
            self._alignment_lattice_scores,
        )

    def _prepare_ngram_assist(
        self,
        input_batch,
        output_copy_event: torch.cuda.Event | None,
        sampled_token_ids_cpu: np.ndarray | None,
        num_sampled_tokens_cpu: np.ndarray | None,
        all_token_ids_cpu: np.ndarray | None,
    ) -> bool:
        assist = self._ngram_assist
        self._ngram_num_hits = 0
        if (
            assist is None
            or input_batch.has_structured_output_reqs
            or self.vllm_config.scheduler_config.async_scheduling
            or output_copy_event is None
            or sampled_token_ids_cpu is None
            or num_sampled_tokens_cpu is None
            or all_token_ids_cpu is None
        ):
            # Host ngram_assist requires exact committed lengths and cannot
            # safely race async-scheduled UVA token writes across TP ranks (#1173).
            return False

        # Ensure both output copy and main-stream UVA token writes are visible
        # on CPU before inspecting all_token_ids_cpu (#1173).
        output_copy_event.synchronize()
        torch.cuda.current_stream().synchronize()
        num_reqs = input_batch.num_reqs
        num_draft_tokens = input_batch.num_draft_tokens_per_req
        if num_draft_tokens is None:
            num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
        prior_lengths = (
            input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy() - num_draft_tokens
        )
        eligible = (~input_batch.is_prefilling_np[:num_reqs]) & (
            num_sampled_tokens_cpu[:num_reqs] > 0
        )
        full_hits = assist.propose(
            all_token_ids_cpu,
            input_batch.idx_mapping_np,
            prior_lengths,
            sampled_token_ids_cpu,
            num_sampled_tokens_cpu,
            eligible,
            self._ngram_tokens_cpu,
            self._ngram_lengths_cpu,
        )
        self._ngram_rounds += 1
        skip_query = num_reqs > 0 and full_hits == num_reqs
        if self.vllm_config.parallel_config.tensor_parallel_size > 1:
            # All TP ranks must agree on skip_query before skipping the draft
            # forward / TP all-reduces, otherwise peer ranks deadlock (#1173).
            from torch import distributed as dist

            from vllm.distributed.parallel_state import get_tp_group

            agree = torch.tensor(int(skip_query), dtype=torch.int32)
            dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
            skip_query = bool(agree.item())
        self._ngram_num_hits = full_hits if skip_query else 0
        if skip_query:
            self._ngram_tokens[:num_reqs].copy_(
                self._ngram_tokens_cpu_tensor[:num_reqs], non_blocking=True
            )
            self._ngram_lengths[:num_reqs].copy_(
                self._ngram_lengths_cpu_tensor[:num_reqs], non_blocking=True
            )

        self._ngram_skipped_rounds += int(skip_query)
        if (
            self._diagnostics.trace.dflash.value("profile")
            and self._ngram_rounds % self._diagnostics.trace.dflash.value("interval")
            == 0
        ):
            eligible_count = max(assist.num_eligible, 1)
            logger.info(
                "DFLASH2_NGRAM_PROFILE rounds=%d eligible=%d full_hits=%d "
                "hit_rate=%.4f skipped_query_rounds=%d lookup_avg_ms=%.4f",
                self._ngram_rounds,
                assist.num_eligible,
                assist.num_full_hits,
                assist.num_full_hits / eligible_count,
                self._ngram_skipped_rounds,
                assist.lookup_seconds * 1000.0 / self._ngram_rounds,
            )
        return skip_query

    def _apply_ngram_assist(self, num_reqs: int) -> None:
        if self._ngram_assist is None or self._ngram_num_hits == 0:
            return
        draft_logits = self.draft_logits
        cached_scores = self._cached_candidate_scores
        block_k = triton.next_power_of_2(self.selector_top_k)
        _apply_ngram_draft_kernel[(num_reqs * self.num_speculative_steps,)](
            self._ngram_tokens,
            self._ngram_lengths,
            self.sample_idx_mapping,
            self.draft_tokens,
            self.draft_tokens.stride(0),
            self._cached_candidate_ids,
            self._selector_scores if cached_scores is None else cached_scores,
            self._cached_candidate_ids.stride(0),
            self._cached_candidate_ids.stride(1),
            self._selector_scores if draft_logits is None else draft_logits,
            0 if draft_logits is None else draft_logits.stride(0),
            0 if draft_logits is None else draft_logits.stride(1),
            num_steps=self.num_speculative_steps,
            top_k=self.selector_top_k,
            BLOCK_K=block_k,
            CACHE_DRAFT_LOGITS=draft_logits is not None,
            CACHE_SCORES=cached_scores is not None,
            num_warps=1,
        )

    def _apply_lookup(self, num_reqs: int) -> None:
        """Fuse a history continuation into the DFlash2 proposal exactly."""
        if not self._lookup_enabled or self._req_states is None:
            return

        tokens, match_len, valid = suffix_lookup(
            self._req_states.all_token_ids.gpu,
            self._req_states.total_len.gpu,
            self.sample_idx_mapping,
            self._lookup_eligible,
            num_reqs,
            self.num_speculative_steps,
            idx_mapping_stride=self.draft_block,
            nmax=self._lookup_nmax,
            nmin=self._lookup_nmin,
            search_max=self._lookup_search,
            out_tokens=self._lookup_tokens,
            out_len=self._lookup_match_len,
            out_valid=self._lookup_valid,
        )
        fuse_draft(
            self.draft_tokens,
            tokens,
            match_len,
            valid,
            self._lookup_use,
            self.sample_idx_mapping,
            self._lookup_hits,
            num_reqs,
            self.num_speculative_steps,
            draft_block=self.draft_block,
            idx_mapping_stride=self.draft_block,
            nmin=self._lookup_nmin,
            nstrong=self._lookup_nstrong,
            agree_min=self._lookup_agree,
            nmin_tail=self._lookup_nmin_tail,
            long_min=self._lookup_long_min,
            take_flags=self._lookup_take_flags,
            probabilistic=self.draft_logits is not None,
        )

        draft_logits = self.draft_logits
        if draft_logits is None:
            return
        cached_scores = self._cached_candidate_scores
        block_k = triton.next_power_of_2(self.selector_top_k)
        _point_mass_draft_logits_kernel[(num_reqs * self.num_speculative_steps,)](
            draft_logits,
            self._cached_candidate_ids,
            self._selector_scores if cached_scores is None else cached_scores,
            self.draft_tokens,
            self.draft_tokens.stride(0),
            self._lookup_use,
            self.sample_idx_mapping,
            self.draft_block,
            self._cached_candidate_ids.stride(0),
            self._cached_candidate_ids.stride(1),
            draft_logits.stride(0),
            draft_logits.stride(1),
            num_steps=self.num_speculative_steps,
            top_k=self.selector_top_k,
            BLOCK_K=block_k,
            CACHE_SCORES=cached_scores is not None,
            num_warps=1,
        )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_sample = num_reqs * self.draft_block
        hidden_states = last_hidden_states[self.sample_indices[:num_sample]].view(
            num_reqs, self.draft_block, -1
        )
        candidate_ids, unary_logits = self.model.compute_candidates(
            hidden_states.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(
            num_reqs, self.draft_block, self.selector_top_k
        )
        unary_logits = unary_logits.view_as(candidate_ids)
        anchor_token_ids = self.input_buffers.input_ids[self._anchor_indices[:num_reqs]]
        scores = self.model.model.candidate_selector(
            candidate_ids,
            unary_logits,
            hidden_states,
            anchor_token_ids,
        )
        if self._debug_candidate_ids is not None:
            assert self._debug_backbone_hidden_states is not None
            assert self._debug_unary_logits is not None
            assert self._debug_lattice_scores is not None
            self._debug_backbone_hidden_states[:num_reqs].copy_(hidden_states)
            self._debug_candidate_ids[:num_reqs].copy_(candidate_ids)
            self._debug_unary_logits[:num_reqs].copy_(unary_logits)
            self._debug_lattice_scores[:num_reqs].copy_(scores)
        if self._alignment_candidate_ids is not None:
            assert self._alignment_unary_logits is not None
            assert self._alignment_lattice_scores is not None
            self._alignment_candidate_ids[:num_reqs].copy_(candidate_ids)
            self._alignment_unary_logits[:num_reqs].copy_(unary_logits)
            self._alignment_lattice_scores[:num_reqs].copy_(scores)
        self._sample_path(candidate_ids, scores, num_reqs)
        if (
            self.draft_tokens.shape[1] != self.draft_block
            or not self.draft_tokens.is_contiguous()
        ):
            self.draft_tokens[:num_reqs, : self.draft_block].copy_(
                self._selector_tokens[:num_reqs]
            )
        if (
            getattr(self, "_debug_proposal_stages", False)
            and getattr(self, "_debug_real_proposal", False)
            and self._debug_token_dump_count < 2
        ):
            first_scores = scores[0, 0, 0]
            first_unary = unary_logits[0, 0]
            first_bilinear = first_scores - first_unary
            greedy_path = []
            predecessor = 0
            for step in range(self.draft_block):
                score_row = scores[0, step, predecessor]
                successor = int(score_row.argmax().item())
                greedy_path.append(
                    (
                        successor,
                        int(candidate_ids[0, step, successor].item()),
                        float(score_row[successor].item()),
                    )
                )
                predecessor = successor
            logger.info(
                "DFlash2 token diagnostic: finite_hidden=%s max_abs_hidden=%s "
                "query_input_ids=%s anchor_token_id=%s candidate_ids=%s "
                "unary_logits=%s first_bilinear=%s first_total=%s "
                "greedy_path=%s draft_tokens=%s",
                bool(torch.isfinite(hidden_states).all().item()),
                float(hidden_states.abs().max().item()),
                self.input_buffers.input_ids[: self.num_query_per_req].tolist(),
                int(anchor_token_ids[0].item()),
                candidate_ids[0].tolist(),
                unary_logits[0].tolist(),
                first_bilinear.tolist(),
                first_scores.tolist(),
                greedy_path,
                self.draft_tokens[0, : self.draft_block].tolist(),
            )
            self._debug_token_dump_count += 1
        if self.draft_block < self.num_speculative_steps:
            self.draft_tokens[:num_reqs, self.draft_block :].zero_()
        if self.draft_logits is not None:
            self._cache_draft_logits(candidate_ids, num_sample)
        self._apply_lookup(num_reqs)
        req_states = getattr(self, "_req_states", None)
        req_draft_tokens = (
            getattr(req_states, "draft_tokens", None)
            if req_states is not None
            else None
        )
        if (
            req_draft_tokens is not None
            and req_draft_tokens.is_cuda
            and req_draft_tokens.shape[1] >= self.num_speculative_steps
            and self.num_speculative_steps > 0
        ):
            _scatter_draft_to_req_states_kernel[(num_reqs,)](
                req_draft_tokens,
                req_draft_tokens.stride(0),
                self.sample_idx_mapping,
                self.draft_block,
                self.draft_tokens,
                self.draft_tokens.stride(0),
                self.num_speculative_steps,
                BLOCK_SIZE=triton.next_power_of_2(max(self.num_speculative_steps, 1)),
                num_warps=1,
            )
            self._generates_req_state_draft_tokens = True

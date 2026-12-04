# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native GPU Suffix Decoding speculator for Model Runner V2 (vllm#60339).

Zero external dependencies (no ``arctic_inference`` required), zero host sync,
and 100% TP-deterministic:
- Tier 1: Per-request longest-suffix scan over ``req_states.all_token_ids.gpu``.
- Tier 2: Cross-request HBM2 ring buffer + 4-gram / 2-gram open-addressed hash
  tables updated deterministically on GPU.
- Safe in-vocab padding (never writes ``-1``) with ``draft_logits = None`` so
  MRV2 rejection sampling stays 100% lossless for greedy and stochastic decode.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

logger = init_logger(__name__)

_SCORE_STRIDE = tl.constexpr(1 << 32) if HAS_TRITON else 1 << 32
_CORPUS_SIZE = 1 << 20  # 1M int32 tokens = 4 MiB HBM2
_CORPUS_MASK = _CORPUS_SIZE - 1
_HASH4_SIZE = 1 << 20  # 1M int32 entries = 4 MiB HBM2
_HASH4_MASK = _HASH4_SIZE - 1
_HASH2_SIZE = 1 << 19  # 512K int32 entries = 2 MiB HBM2
_HASH2_MASK = _HASH2_SIZE - 1
_MAX_INGEST_PER_REQ = 512
_LOCAL_SEARCH_WINDOW = 4096


@triton.jit
def _hash2(t0, t1):
    # Deterministic integer mixing (matches across all TP ranks).
    h = t0.to(tl.uint64) * 0x9E3779B97F4A7C15 + t1.to(tl.uint64) * 0xBF58476D1CE4E5B9
    h ^= h >> 30
    h *= 0x94D049BB133111EB
    h ^= h >> 31
    return h


@triton.jit
def _hash4(t0, t1, t2, t3):
    h = _hash2(t0, t1)
    h = h * 0x9E3779B97F4A7C15 + _hash2(t2, t3)
    h ^= h >> 27
    h *= 0x94D049BB133111EB
    h ^= h >> 31
    return h


@triton.jit
def _suffix_ingest_kernel(
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    idx_mapping_ptr,
    ingested_len_ptr,
    corpus_ptr,
    corpus_pos_ptr,
    last_req_ptr,
    last_span_len_ptr,
    hash4_pos_ptr,
    hash2_pos_ptr,
    num_reqs,
    CORPUS_MASK: tl.constexpr,
    HASH4_MASK: tl.constexpr,
    HASH2_MASK: tl.constexpr,
    MAX_INGEST: tl.constexpr,
):
    """Single-CTA deterministic corpus update: zero host sync, TP-identical."""
    write_pos = tl.load(corpus_pos_ptr)
    last_req = tl.load(last_req_ptr)
    span_len = tl.load(last_span_len_ptr)
    for r in range(num_reqs):
        req_state = tl.load(idx_mapping_ptr + r)
        if req_state >= 0:
            total_len = tl.load(total_len_ptr + req_state)
            ingested = tl.load(ingested_len_ptr + req_state)
            # Handle slot reuse or rollback where total_len shrank.
            if ingested > total_len:
                ingested = 0
            if total_len > ingested:
                start = tl.maximum(ingested, total_len - MAX_INGEST)
                base = all_token_ids_ptr + req_state.to(tl.int64) * all_token_ids_stride
                # Insert a sentinel (-1) boundary whenever the span starts fresh,
                # skipped tokens (prompt > MAX_INGEST), or switched request slot
                # during concurrent decode so cross-request tokens never stitch.
                if start == 0 or start > ingested or req_state != last_req:
                    tl.store(corpus_ptr + (write_pos & CORPUS_MASK), -1)
                    write_pos += 1
                    span_len = 0
                n_new = total_len - start
                for off in range(n_new):
                    pos_in_req = start + off
                    tok = tl.load(base + pos_in_req)
                    c_idx = write_pos & CORPUS_MASK
                    tl.store(corpus_ptr + c_idx, tok)
                    # Register 2-gram and 4-gram ending at `write_pos - 1` ONLY
                    # when `span_len >= 2/4` guarantees those preceding tokens
                    # actually live contiguously in this same corpus span.
                    if span_len >= 2 and pos_in_req >= 2:
                        prev2 = tl.load(base + pos_in_req - 2)
                        prev1 = tl.load(base + pos_in_req - 1)
                        h2 = (_hash2(prev2, prev1) & HASH2_MASK).to(tl.int32)
                        tl.store(hash2_pos_ptr + h2, write_pos - 1)
                    if span_len >= 4 and pos_in_req >= 4:
                        prev4 = tl.load(base + pos_in_req - 4)
                        prev3 = tl.load(base + pos_in_req - 3)
                        prev2 = tl.load(base + pos_in_req - 2)
                        prev1 = tl.load(base + pos_in_req - 1)
                        h4 = (_hash4(prev4, prev3, prev2, prev1) & HASH4_MASK).to(
                            tl.int32
                        )
                        tl.store(hash4_pos_ptr + h4, write_pos - 1)
                    write_pos += 1
                    span_len += 1
                last_req = req_state
                tl.store(ingested_len_ptr + req_state, total_len)
    tl.store(corpus_pos_ptr, write_pos)
    tl.store(last_req_ptr, last_req)
    tl.store(last_span_len_ptr, span_len)


@triton.jit
def _suffix_propose_kernel(
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    corpus_ptr,
    corpus_pos_ptr,
    hash4_pos_ptr,
    hash2_pos_ptr,
    out_draft_ptr,
    out_draft_stride,
    search_window,
    CORPUS_SIZE: tl.constexpr,
    CORPUS_MASK: tl.constexpr,
    HASH4_MASK: tl.constexpr,
    HASH2_MASK: tl.constexpr,
    K: tl.constexpr,
    NMIN: tl.constexpr,
    NMAX: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Two-tier GPU suffix lookup (per-request history + cross-request corpus)."""
    req = tl.program_id(0)
    req_state = tl.load(idx_mapping_ptr + req)
    offsets_k = tl.arange(0, BLOCK_K)
    mask_k = offsets_k < K

    fallback = tl.full([], 0, tl.int32)
    if req_state >= 0:
        ls = tl.load(last_sampled_ptr + req_state).to(tl.int32)
        fallback = tl.where(ls >= 0, ls, 0)

    if req_state < 0:
        tl.store(
            out_draft_ptr + req * out_draft_stride + offsets_k,
            fallback.to(tl.int64),
            mask=mask_k,
        )
        return

    total_len = tl.load(total_len_ptr + req_state)
    if total_len < NMIN:
        tl.store(
            out_draft_ptr + req * out_draft_stride + offsets_k,
            fallback.to(tl.int64),
            mask=mask_k,
        )
        return

    base = all_token_ids_ptr + req_state.to(tl.int64) * all_token_ids_stride
    suffix_end = total_len - 1
    # Update fallback to the latest committed token in all_token_ids when valid.
    last_tok = tl.load(base + suffix_end)
    fallback = tl.where(last_tok >= 0, last_tok, fallback)

    # ------------------------------------------------------------------
    # Tier 1: Longest suffix match inside this request's own history.
    # ------------------------------------------------------------------
    best_local_len = tl.full([], 0, tl.int32)
    best_local_end = tl.full([], -1, tl.int32)
    if total_len >= NMIN + 2:
        search_end = suffix_end
        search_start = tl.maximum(NMIN - 1, total_len - search_window)
        best_score = tl.full([], -1, tl.int64)
        for start in range(search_start, search_end, BLOCK):
            cand_end = start + tl.arange(0, BLOCK)
            alive = (cand_end >= search_start) & (cand_end < search_end)
            for offset in range(NMIN):
                s_tok = tl.load(base + suffix_end - offset)
                c_tok = tl.load(
                    base + cand_end - offset,
                    mask=alive & ((cand_end - offset) >= 0),
                    other=-1,
                )
                alive &= c_tok == s_tok

            if tl.max(alive.to(tl.int32)) > 0:
                match_len = tl.where(alive, NMIN, 0)
                longer = alive
                for offset in range(NMIN, NMAX):
                    s_tok = tl.load(
                        base + suffix_end - offset,
                        mask=(suffix_end - offset) >= 0,
                        other=-2,
                    )
                    c_tok = tl.load(
                        base + cand_end - offset,
                        mask=longer & ((cand_end - offset) >= 0),
                        other=-1,
                    )
                    longer &= c_tok == s_tok
                    match_len = tl.where(longer, match_len + 1, match_len)
                score = tl.where(
                    alive,
                    match_len.to(tl.int64) * _SCORE_STRIDE + cand_end.to(tl.int64),
                    -1,
                )
                best_score = tl.maximum(best_score, tl.max(score, axis=0))

        if best_score >= 0:
            best_local_len = (best_score // _SCORE_STRIDE).to(tl.int32)
            best_local_end = (best_score % _SCORE_STRIDE).to(tl.int32)

    # ------------------------------------------------------------------
    # Tier 2: Cross-request HBM2 corpus lookup via 4-gram / 2-gram hash.
    # ------------------------------------------------------------------
    write_pos = tl.load(corpus_pos_ptr)
    best_corpus_len = tl.full([], 0, tl.int32)
    best_corpus_pos = tl.full([], -1, tl.int64)

    # Probe 4-gram first when available, then 2-gram fallback.
    t0 = tl.load(base + suffix_end)
    t1 = tl.load(base + suffix_end - 1)
    for probe_kind in range(2):
        cand_pos = tl.full([], -1, tl.int64)
        min_req_len = 4 if probe_kind == 0 else 2
        if probe_kind == 0 and total_len >= 4:
            t2 = tl.load(base + suffix_end - 2)
            t3 = tl.load(base + suffix_end - 3)
            h4 = (_hash4(t3, t2, t1, t0) & HASH4_MASK).to(tl.int32)
            cand_pos = tl.load(hash4_pos_ptr + h4).to(tl.int64)
        elif probe_kind == 1 and best_corpus_len < 4:
            h2 = (_hash2(t1, t0) & HASH2_MASK).to(tl.int32)
            cand_pos = tl.load(hash2_pos_ptr + h2).to(tl.int64)

        # Candidate must still reside inside the live ring buffer and have >=1
        # continuation token strictly before write_pos (avoiding self-tail).
        if (
            cand_pos >= 0
            and cand_pos + 1 < write_pos
            and (write_pos - cand_pos) < CORPUS_SIZE
        ):
            # Verify continuation does not immediately hit a request sentinel.
            next_tok = tl.load(corpus_ptr + ((cand_pos + 1) & CORPUS_MASK))
            if next_tok >= 0:
                matched = tl.full([], 0, tl.int32)
                still_ok = tl.full([], True, tl.int1)
                for offset in range(NMAX):
                    can_cmp = (
                        still_ok
                        & ((suffix_end - offset) >= 0)
                        & ((cand_pos - offset) >= 0)
                        & ((write_pos - (cand_pos - offset)) <= CORPUS_SIZE)
                    )
                    s_tok = tl.load(base + suffix_end - offset, mask=can_cmp, other=-2)
                    c_tok = tl.load(
                        corpus_ptr + ((cand_pos - offset) & CORPUS_MASK),
                        mask=can_cmp,
                        other=-3,
                    )
                    eq = can_cmp & (c_tok >= 0) & (s_tok == c_tok)
                    matched = tl.where(eq, matched + 1, matched)
                    still_ok = eq
                if matched >= min_req_len and matched > best_corpus_len:
                    best_corpus_len = matched
                    best_corpus_pos = cand_pos

    # ------------------------------------------------------------------
    # Emit K valid draft tokens (longest match wins; ties prefer Tier 1).
    # ------------------------------------------------------------------
    if best_local_len >= best_corpus_len and best_local_len >= NMIN:
        valid = tl.minimum(K, suffix_end - best_local_end)
        tokens = tl.load(
            base + best_local_end + 1 + offsets_k,
            mask=offsets_k < valid,
            other=fallback,
        )
        tokens = tl.where((offsets_k < valid) & (tokens >= 0), tokens, fallback)
        tl.store(
            out_draft_ptr + req * out_draft_stride + offsets_k,
            tokens.to(tl.int64),
            mask=mask_k,
        )
    elif best_corpus_len >= NMIN:
        avail = tl.minimum(K, (write_pos - 1 - best_corpus_pos).to(tl.int32))
        tokens = tl.load(
            corpus_ptr + ((best_corpus_pos + 1 + offsets_k) & CORPUS_MASK),
            mask=offsets_k < avail,
            other=-1,
        )
        # Stop at the first request-boundary sentinel (-1) inside the window.
        is_sentinel = (offsets_k < avail) & (tokens < 0)
        first_sentinel = tl.min(tl.where(is_sentinel, offsets_k, K), axis=0)
        valid = tl.minimum(avail, first_sentinel)
        tokens = tl.where((offsets_k < valid) & (tokens >= 0), tokens, fallback)
        tl.store(
            out_draft_ptr + req * out_draft_stride + offsets_k,
            tokens.to(tl.int64),
            mask=mask_k,
        )
    else:
        tl.store(
            out_draft_ptr + req * out_draft_stride + offsets_k,
            fallback.to(tl.int64),
            mask=mask_k,
        )


class SuffixDecodingSpeculator(BaseSpeculator):
    """Native GPU Suffix Decoding speculator for MRV2 (zero external deps)."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.device = device
        assert vllm_config.speculative_config is not None
        self.speculative_config = vllm_config.speculative_config
        self.num_speculative_steps = int(self.speculative_config.num_speculative_tokens)
        self.max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.max_tree_depth = int(
            self.speculative_config.suffix_decoding_max_tree_depth
        )
        self.max_match_len = max(2, min(16, self.max_tree_depth))
        self.search_window = _LOCAL_SEARCH_WINDOW

        # Contract attributes expected by MRV2 GPUModelRunner.
        self.model = None
        self.supports_mm_inputs = False
        self.draft_logits = None
        self._req_states: Any = None

        # Pre-allocated HBM2 suffix corpus + int64 hash tables (~16 MiB total).
        self._corpus_tokens = torch.full(
            (_CORPUS_SIZE,), -1, dtype=torch.int32, device=device
        )
        self._corpus_write_pos = torch.zeros((1,), dtype=torch.int64, device=device)
        self._last_ingested_req_state = torch.full(
            (1,), -1, dtype=torch.int32, device=device
        )
        self._last_span_len = torch.zeros((1,), dtype=torch.int32, device=device)
        self._hash4_pos = torch.full(
            (_HASH4_SIZE,), -1, dtype=torch.int64, device=device
        )
        self._hash2_pos = torch.full(
            (_HASH2_SIZE,), -1, dtype=torch.int64, device=device
        )
        self._ingested_len = torch.zeros(
            (self.max_num_reqs,), dtype=torch.int32, device=device
        )
        self._draft_tokens_buf = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=device,
        )
        logger.info(
            "Initialized native MRV2 GPU SuffixDecodingSpeculator "
            "(K=%d, max_match_len=%d, corpus_tokens=%d, HBM=%.1f MiB).",
            self.num_speculative_steps,
            self.max_match_len,
            _CORPUS_SIZE,
            (_CORPUS_SIZE + _HASH4_SIZE + _HASH2_SIZE) * 4 / (1 << 20),
        )

    def set_req_states(self, req_states: Any) -> None:
        self._req_states = req_states

    def load_model(self, target_model: Any) -> None:
        return None

    def init_cudagraph_manager(
        self, cudagraph_mode: CUDAGraphMode, capture_context: Any = None
    ) -> None:
        return None

    def set_attn(self, *args: Any, **kwargs: Any) -> None:
        return None

    def capture(self, *args: Any, **kwargs: Any) -> None:
        return None

    def remove_request(self, req_idx: int) -> None:
        if 0 <= req_idx < self.max_num_reqs:
            self._ingested_len[req_idx] = 0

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
        num_reqs = int(input_batch.num_reqs)
        out = self._draft_tokens_buf[:num_reqs]
        if num_reqs == 0 or dummy_run or is_profile or self._req_states is None:
            out.zero_()
            return out

        all_token_ids = self._req_states.all_token_ids.gpu
        total_len = self._req_states.total_len.gpu
        idx_mapping = input_batch.idx_mapping[:num_reqs]
        k = self.num_speculative_steps
        block_k = triton.next_power_of_2(max(1, k))

        # 1. Deterministic single-CTA corpus ingestion (zero host sync).
        _suffix_ingest_kernel[(1,)](
            all_token_ids,
            all_token_ids.stride(0),
            total_len,
            idx_mapping,
            self._ingested_len,
            self._corpus_tokens,
            self._corpus_write_pos,
            self._last_ingested_req_state,
            self._last_span_len,
            self._hash4_pos,
            self._hash2_pos,
            num_reqs,
            CORPUS_MASK=_CORPUS_MASK,
            HASH4_MASK=_HASH4_MASK,
            HASH2_MASK=_HASH2_MASK,
            MAX_INGEST=_MAX_INGEST_PER_REQ,
            num_warps=1,
        )

        # 2. Parallel per-request suffix lookup (local history + HBM2 corpus).
        _suffix_propose_kernel[(num_reqs,)](
            all_token_ids,
            all_token_ids.stride(0),
            total_len,
            idx_mapping,
            last_sampled,
            self._corpus_tokens,
            self._corpus_write_pos,
            self._hash4_pos,
            self._hash2_pos,
            out,
            out.stride(0),
            self.search_window,
            CORPUS_SIZE=_CORPUS_SIZE,
            CORPUS_MASK=_CORPUS_MASK,
            HASH4_MASK=_HASH4_MASK,
            HASH2_MASK=_HASH2_MASK,
            K=k,
            NMIN=2,
            NMAX=self.max_match_len,
            BLOCK=256,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

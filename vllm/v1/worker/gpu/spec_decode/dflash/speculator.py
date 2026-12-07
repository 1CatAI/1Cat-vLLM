# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import os
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.config.speculative import (
    get_dflash_model_draft_tokens,
    get_dflash_sample_from_anchor,
)
from vllm.diagnostics import diagnostic_channel, diagnostics_for
from vllm.distributed import get_pp_group, get_tensor_model_parallel_rank
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.runtime_resources import share_runtime_resources
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cp_utils import cp_local_slot, prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
    clone_draft_compilation_config,
    load_dflash_model,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


def _is_context_only_prefill(input_batch: InputBatch) -> bool:
    incomplete_prefill = input_batch.is_incomplete_prefilling_np
    return bool(
        incomplete_prefill is not None
        and incomplete_prefill.size == input_batch.num_reqs
        and np.all(incomplete_prefill)
    )


class DFlashSpeculator(DraftModelSpeculator):
    _speculator_name = "DFlash"  # For logging, so we can share methods with subclasses
    uses_independent_draft_attn_groups = True

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # Multimodal inputs not currently supported.
        self.supports_mm_inputs = False
        self._wrote_req_state_draft_tokens = False

        # A lookup-augmented DFlash2 proposal may be wider than the checkpoint
        # block. The model still emits only its trained block; lookup fills the
        # remaining target-verification positions.
        # Fill-in layout: bonus + K mask queries (1 + K).
        # Anchor-first layout (`sample_from_anchor=True`): K queries where the
        # anchor query itself predicts the first draft token (upstream vllm#68827).
        self.draft_block = get_dflash_model_draft_tokens(self.speculative_config)
        self.sample_from_anchor = get_dflash_sample_from_anchor(self.speculative_config)
        self.num_query_per_req = (
            self.draft_block if self.sample_from_anchor else 1 + self.draft_block
        )
        draft_query_capacity = self.max_num_reqs * self.num_query_per_req
        if draft_query_capacity > self.max_num_tokens:
            # The target's token budget and the draft query batch are disjoint.
            # Size only the draft-owned buffers up for K+1 queries per request
            # instead of reducing the target prefill budget.
            self.max_num_tokens = draft_query_capacity
            self.input_buffers = InputBuffers(
                max_num_reqs=self.max_num_reqs,
                max_num_tokens=self.max_num_tokens,
                device=device,
            )
        self.hidden_states = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=device
        )
        # Keep embedding outside the compiled forward, with a graph-stable
        # buffer sized after the draft query capacity has been expanded.
        self.inputs_embeds = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=device
        )
        if self.draft_block < self.num_speculative_steps:
            logger.info(
                "%s emits %d model drafts and lookup may fill %d additional "
                "target-verification positions.",
                self._speculator_name,
                self.draft_block,
                self.num_speculative_steps - self.draft_block,
            )

        self.parallel_drafting_token_id = get_parallel_drafting_token_id(
            self.draft_model_config.hf_config
        )

        from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal

        self.requires_non_causal = dflash_has_any_non_causal(
            self.draft_model_config.hf_config
        )

        # Context positions for the K/V precompute. Populated by
        # prepare_dflash_inputs, and processed by the model's
        # precompute_and_store_context_kv method. NOT captured by CUDA graphs.
        self.context_positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )

        # Per-mask-token sampling buffers. Flattened from (num_reqs, num_spec_tokens).
        max_num_sampled_tokens = self.max_num_reqs * self.draft_block
        self.sample_indices = torch.zeros(
            max_num_sampled_tokens, dtype=torch.int64, device=device
        )
        self.sample_pos = torch.zeros(
            max_num_sampled_tokens, dtype=torch.int64, device=device
        )
        # -1 marks an inert sampling row. CUDA graph capture can execute the
        # full buffer before a real batch has populated it, so zero would make
        # every padding row scatter into request slot 0.
        self.sample_idx_mapping = torch.full(
            (max_num_sampled_tokens,), -1, dtype=torch.int32, device=device
        )
        # [0, 1, ..., N-1, 0, 1, ..., N-1, ...] -> the per-token column index into
        # draft_logits[req, step, :].
        self.sample_col = torch.arange(
            self.draft_block, dtype=torch.int32, device=device
        ).repeat(self.max_num_reqs)

        self.query_cudagraph_manager: DFlashCudaGraphManager | None = None
        self.draft_kv_cache_group_id: int = -1
        self._context_only_prefill_logged = False
        self._query_slot_mappings: torch.Tensor | None = None
        self._debug_proposal_stages = bool(
            vllm_config.observability_config.runtime_trace.dflash.value(
                "proposal_stages"
            )
        )
        self._debug_real_proposal = False
        self._debug_input_dump_count = 0
        self._tensor_dump = diagnostic_channel(
            "dflash_tensor", owner=diagnostics_for(vllm_config)
        )
        self._debug_tensor_dump_limit = max(
            0, self._tensor_dump.policy.value("max_dumps")
        )

    def trace_target_output(
        self, input_batch, output, num_sampled, num_rejected, hidden_states, logger
    ) -> None:
        if getattr(self, "_debug_proposal_stages", False):
            logger.info(
                "DFlash target verification diagnostic: draft_input=%s "
                "sampled=%s num_sampled=%s num_rejected=%s "
                "finite_hidden=%s",
                input_batch.input_ids[input_batch.logits_indices].tolist(),
                output.sampled_token_ids.tolist(),
                num_sampled.tolist(),
                num_rejected.tolist(),
                bool(torch.isfinite(hidden_states).all().item()),
            )

    def _debug_proposal_stage(self, stage: str) -> None:
        if getattr(self, "_debug_proposal_stages", False):
            logger.info("DFlash proposal stage: %s", stage)

    def _debug_dump_real_proposal(
        self,
        input_batch: InputBatch,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        projected_hidden_states: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        num_target_tokens: int,
        num_query_tokens: int,
    ) -> None:
        """Save one complete real-request DFlash boundary for offline A/B."""
        if (
            not self._tensor_dump.policy.directory
            or not self._debug_real_proposal
            or self._tensor_dump.reports >= self._debug_tensor_dump_limit
            or get_tensor_model_parallel_rank() != 0
        ):
            return

        def cpu(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.detach().cpu().clone()

        num_reqs = input_batch.num_reqs
        num_samples = num_reqs * self.draft_block
        context_slot_mappings = [
            cpu(mapping[:num_target_tokens]) for mapping in self._context_slot_mappings
        ]
        query_slot_mappings = {
            int(gid): cpu(self._require_query_slot_mappings()[gid, :num_query_tokens])
            for gid in self.draft_kv_cache_group_ids
        }
        payload = {
            "request_ids": list(input_batch.req_ids[:num_reqs]),
            "tp_rank": get_tensor_model_parallel_rank(),
            "pp_rank": get_pp_group().rank_in_group,
            "num_reqs": num_reqs,
            "num_target_tokens": num_target_tokens,
            "num_query_tokens": num_query_tokens,
            "draft_block": self.draft_block,
            "target_input_ids": cpu(input_batch.input_ids[:num_target_tokens]),
            "target_positions": cpu(input_batch.positions[:num_target_tokens]),
            "target_query_start_loc": cpu(input_batch.query_start_loc[: num_reqs + 1]),
            "target_seq_lens": cpu(input_batch.seq_lens[:num_reqs]),
            "target_idx_mapping": cpu(input_batch.idx_mapping[:num_reqs]),
            "last_hidden_states": cpu(last_hidden_states[:num_target_tokens]),
            "aux_hidden_states": (
                [cpu(hidden[:num_target_tokens]) for hidden in aux_hidden_states]
                if aux_hidden_states
                else None
            ),
            "projected_hidden_states": cpu(projected_hidden_states[:num_target_tokens]),
            "num_sampled": cpu(num_sampled[:num_reqs]),
            "num_rejected": cpu(num_rejected[:num_reqs]),
            "last_sampled": cpu(last_sampled),
            "next_prefill_tokens": cpu(next_prefill_tokens),
            "draft_input_ids": cpu(self.input_buffers.input_ids[:num_query_tokens]),
            "draft_input_embeds": cpu(self.inputs_embeds[:num_query_tokens]),
            "draft_positions": cpu(self.input_buffers.positions[:num_query_tokens]),
            "draft_query_start_loc": cpu(
                self.input_buffers.query_start_loc[: num_reqs + 1]
            ),
            "draft_seq_lens": cpu(self.input_buffers.seq_lens[:num_reqs]),
            "context_positions": cpu(self.context_positions[:num_target_tokens]),
            "context_slot_mappings": context_slot_mappings,
            "query_slot_mappings": query_slot_mappings,
            "sample_indices": cpu(self.sample_indices[:num_samples]),
            "sample_pos": cpu(self.sample_pos[:num_samples]),
            "sample_idx_mapping": cpu(self.sample_idx_mapping[:num_samples]),
            "draft_tokens": cpu(self.draft_tokens[:num_reqs]),
        }
        debug_tensor_names = (
            "_debug_backbone_hidden_states",
            "_debug_candidate_ids",
            "_debug_unary_logits",
            "_debug_lattice_scores",
        )
        payload["dflash2"] = {
            name.removeprefix("_debug_"): cpu(tensor[:num_reqs])
            for name in debug_tensor_names
            if (tensor := getattr(self, name, None)) is not None
        }
        dump_index = self._tensor_dump.reports
        dump_path = self._tensor_dump.write(
            f"proposal_{dump_index:02d}_pp{get_pp_group().rank_in_group}_"
            f"tp{get_tensor_model_parallel_rank()}_pid{os.getpid()}.pt",
            payload,
        )
        self._tensor_dump.reports += 1
        logger.warning("Saved DFlash real-request tensor boundary to %s", dump_path)

    @property
    def attn_vllm_config(self) -> VllmConfig:
        # The draft's attention differs from the target's in causality.
        # Isolate mutable policy sub-configs so draft __post_init__ does not
        # clobber the target model's offload_config.ple.active or kernel hash
        # fields (which causes AOT compile-cache hash collisions).
        derived = replace(
            self.vllm_config,
            is_speculative_draft=True,
            model_config=self.draft_model_config,
            parallel_config=self.speculative_config.draft_parallel_config,
            offload_config=copy.deepcopy(self.vllm_config.offload_config),
            kernel_config=copy.deepcopy(self.vllm_config.kernel_config),
            compilation_config=clone_draft_compilation_config(
                self.vllm_config.compilation_config
            ),
            attention_config=replace(
                self.vllm_config.attention_config,
                use_non_causal=self.requires_non_causal,
            ),
        )
        return share_runtime_resources(derived, self.vllm_config)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        wants_full = cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        supports_full = (
            self.attn_cg_support.min_cg_support.value
            >= AttentionCGSupport.UNIFORM_BATCH.value
        )
        if wants_full and not supports_full:
            logger.warning(
                "%s draft attention (%s) does not support full CUDA graphs; "
                "running the draft eagerly.",
                self._speculator_name,
                self.attn_cg_support.min_cg_attn_backend,
            )
        # PIECEWISE cudagraphs are not supported for dflash.
        if wants_full and supports_full:
            cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        else:
            cudagraph_mode = CUDAGraphMode.NONE

        self.query_cudagraph_manager = DFlashCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=self.num_query_per_req,
        )

    def capture(self) -> None:
        logger.info("Capturing model for %s speculator...", self._speculator_name)
        # Padded sample rows must not scatter into a live request during capture.
        self.sample_indices.zero_()
        self.sample_pos.zero_()
        self.sample_idx_mapping.fill_(-1)
        assert self.query_cudagraph_manager is not None
        self.query_cudagraph_manager.capture(
            self._generate_draft,
            self.input_buffers,
            self.block_tables,
            self._require_query_slot_mappings(),
            self.attn_groups,
            self.kv_cache_config,
            self.max_model_len,
            causal=self._group_causal,
            progress_bar_desc=f"Capturing {self._speculator_name.lower()} CUDA graphs",
        )

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        return load_dflash_model(target_model, self.vllm_config)

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )

        # FlashAttention's AOT split schedule is wrong for a windowed drafter,
        # and the global window scan can leave it enabled depending on the
        # target backend. Resolve the drafter's own builders explicitly.
        draft_windows: list[int | None] = []
        draft_block_sizes: list[int] = []
        for groups in self.attn_groups:
            for group in groups:
                builder = group.get_metadata_builder()
                sw = getattr(builder.kv_cache_spec, "sliding_window", None)
                bs = int(getattr(builder.kv_cache_spec, "block_size", 0) or 0)
                draft_windows.append(int(sw) if sw else None)
                if bs > 0:
                    draft_block_sizes.append(bs)
                if getattr(builder, "aot_schedule", False) and sw:
                    cast(Any, builder).aot_schedule = False
        self._draft_context_keep_tail: int | None = (
            max(w for w in draft_windows if w is not None)
            + (max(draft_block_sizes) if draft_block_sizes else 0)
            if draft_windows and all(w is not None for w in draft_windows)
            else None
        )

        self.draft_kv_cache_group_ids = [
            gid for gid, g in enumerate(self.attn_groups) if g
        ]
        assert self.draft_kv_cache_group_ids, "No draft attention groups found."
        self.draft_kv_cache_group_id = self.draft_kv_cache_group_ids[0]
        self._query_slot_mappings = torch.full(
            (len(kv_cache_config.kv_cache_groups), self.max_num_tokens),
            PAD_SLOT_ID,
            dtype=torch.int64,
            device=self.device,
        )

        # Per-group context slot buffers for the precompute (one row per group).
        self._context_slot_mappings = torch.zeros(
            len(self.draft_kv_cache_group_ids),
            self.max_num_tokens,
            dtype=torch.int64,
            device=self.device,
        )

        # Map each draft decoder layer to the index (within draft_kv_cache_group_ids)
        # of the kv-cache group its cache belongs to. Models that share a single group
        # leave this as None and share one context slot mapping.
        self._layer_group_idx: list[int] | None = None
        # Per-KV-group causal, falling back to whether the drafter is all-causal.
        self._group_causal: dict[int, bool] | bool = not self.requires_non_causal
        if hasattr(self.model, "get_draft_kv_cache_layer_names"):
            layer_names = self.model.get_draft_kv_cache_layer_names()
            name_to_gid = {
                ln: gid
                for gid, group in enumerate(kv_cache_config.kv_cache_groups)
                for ln in group.layer_names
            }
            gid_to_idx = {gid: i for i, gid in enumerate(self.draft_kv_cache_group_ids)}
            self._layer_group_idx = [
                gid_to_idx[name_to_gid[name]] for name in layer_names
            ]
            if hasattr(self.model, "get_draft_attn_causal"):
                self._group_causal = {
                    name_to_gid[name]: layer_causal
                    for name, layer_causal in zip(
                        layer_names, self.model.get_draft_attn_causal()
                    )
                }

    def _require_query_slot_mappings(self) -> torch.Tensor:
        if self._query_slot_mappings is None:
            raise RuntimeError("DFlash attention buffers have not been initialized.")
        return self._query_slot_mappings

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> torch.Tensor:
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
        ):
            self.inputs_embeds[:num_tokens] = self.model.embed_input_ids(
                self.input_buffers.input_ids[:num_tokens]
            )
            last_hidden_states = self.model(
                input_ids=None,
                positions=self.input_buffers.positions[:num_tokens],
                inputs_embeds=self.inputs_embeds[:num_tokens],
            )
        return last_hidden_states

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        self._debug_proposal_stage("draft forward begin")
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        self._debug_proposal_stage("draft forward end")
        num_sample = num_reqs * self.draft_block
        sample_hidden_states = last_hidden_states[self.sample_indices[:num_sample]]
        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        self._debug_proposal_stage("draft sampling begin")
        draft_tokens = self.sample_draft(
            sample_hidden_states,
            self.sample_pos[:num_sample] - 1,
            self.sample_idx_mapping[:num_sample],
            self.temperature,
            self.seeds,
            self.sample_col[:num_sample],
            self.draft_logits,
        )
        self._debug_proposal_stage("draft sampling end")
        self.draft_tokens[:num_reqs, : self.draft_block] = draft_tokens.view(
            num_reqs, self.draft_block
        )

    def _build_draft_attn_metadata(
        self,
        num_reqs: int,
        num_reqs_padded: int,
        num_tokens_padded: int,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        num_query_per_req: int | None = None,
        causal: bool | Mapping[int, bool] = False,
        query_start_loc_np: np.ndarray | None = None,
        dcp_local_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        if not self.draft_attn_layer_names:
            return None
        assert num_query_per_req is None  # Omitted for DFlash, read from self instead
        draft_dcp_sharded = any(
            self.block_tables._dcp_sharded[gid] for gid in self.draft_kv_cache_group_ids
        )
        if (
            dcp_local_seq_lens is None
            and self.block_tables.cp_size > 1
            and draft_dcp_sharded
        ):
            prepare_dcp_local_seq_lens(
                self.input_buffers.dcp_local_seq_lens,
                self.input_buffers.seq_lens,
                num_reqs,
                self.block_tables.cp_size,
                self.block_tables.cp_rank,
                self.block_tables.cp_interleave,
            )
            dcp_local_seq_lens = self.input_buffers.dcp_local_seq_lens
        return super()._build_draft_attn_metadata(
            num_reqs,
            num_reqs_padded,
            num_tokens_padded,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            step=step,
            num_query_per_req=self.num_query_per_req,
            causal=causal,
            query_start_loc_np=query_start_loc_np,
            dcp_local_seq_lens=dcp_local_seq_lens,
        )

    def _prepare_ngram_assist(
        self,
        input_batch: InputBatch,
        output_copy_event: torch.cuda.Event | None,
        sampled_token_ids_cpu: np.ndarray | None,
        num_sampled_tokens_cpu: np.ndarray | None,
        all_token_ids_cpu: np.ndarray | None,
    ) -> bool:
        """Prepare an optional draftless proposal; return whether it is complete."""
        return False

    def _prepare_proposal_runtime(
        self,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
    ) -> None:
        """Refresh optional proposal-controller state before graph replay."""

    def _apply_ngram_assist(self, num_reqs: int) -> None:
        """Override model proposals for ngram-hit rows, if configured."""

    def _combine_aux_hidden_states(
        self,
        aux_hidden_states: list[torch.Tensor],
        out: torch.Tensor | None = None,
    ):
        combine_aux = getattr(self.model, "combine_aux_hidden_states", None)
        if combine_aux is not None:
            if out is not None:
                code = getattr(combine_aux, "__code__", None)
                if code is not None and "out" in code.co_varnames:
                    return combine_aux(aux_hidden_states, out=out)
            return combine_aux(aux_hidden_states)
        combined = torch.cat(aux_hidden_states, dim=-1)
        combine_hidden = self.model.combine_hidden_states
        if out is not None:
            code = getattr(combine_hidden, "__code__", None)
            if code is not None and "out" in code.co_varnames:
                return combine_hidden(combined, out=out)
        return combine_hidden(combined)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        # [num_tokens, hidden_size]
        last_hidden_states: torch.Tensor,
        # num_layers x [num_tokens, hidden_size]
        aux_hidden_states: list[torch.Tensor] | None,
        # [num_reqs]
        num_sampled: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
        # [max_num_reqs]
        last_sampled: torch.Tensor,
        # [max_num_reqs]
        next_prefill_tokens: torch.Tensor,
        # [max_num_reqs]
        temperature: torch.Tensor,
        # [max_num_reqs]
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
        self._wrote_req_state_draft_tokens = False
        num_target_tokens = input_batch.num_tokens
        num_query_tokens = num_reqs * self.num_query_per_req
        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        self.draft_max_seq_len = min(
            max_seq_len + self.num_query_per_req, self.max_model_len
        )
        self._prepare_proposal_runtime(input_batch, num_sampled, num_rejected)
        self._debug_real_proposal = not dummy_run and not is_profile
        keep_tail = getattr(self, "_draft_context_keep_tail", None)
        if (
            not dummy_run
            and not is_profile
            and keep_tail is not None
            and not self.vllm_config.cache_config.enable_prefix_caching
            and _is_context_only_prefill(input_batch)
        ):
            chunk_end = (
                input_batch.num_computed_prefill_tokens_np[:num_reqs]
                + input_batch.num_scheduled_tokens[:num_reqs]
            )
            if bool(
                np.all(chunk_end <= input_batch.prefill_len_np[:num_reqs] - keep_tail)
            ):
                self.draft_tokens[:num_reqs].fill_(-1)
                return self.draft_tokens[:num_reqs]

        # NOTE: To avoid CPU-GPU synchronization without CPU knowing the
        # number of rejected tokens, we maintain the size of input_ids and
        # hidden_states the same as the target model's. This means, we pad each
        # request's query length to include any rejected positions.
        prepared_hidden = self._get_prepared_context_hidden(input_batch)
        if prepared_hidden is not None:
            hidden_states = prepared_hidden
        elif aux_hidden_states:
            if (
                getattr(self, "_debug_proposal_stages", False)
                and getattr(self, "_debug_real_proposal", False)
                and getattr(self, "_debug_input_dump_count", 0) < 2
            ):
                aux_stats = []
                for layer_idx, aux_hidden in enumerate(aux_hidden_states):
                    row = aux_hidden[num_target_tokens - 1].detach().float().reshape(-1)
                    aux_stats.append(
                        {
                            "layer": layer_idx,
                            "shape": tuple(aux_hidden.shape),
                            "sum": float(row.sum().item()),
                            "sqsum": float((row * row).sum().item()),
                            "absmax": float(row.abs().max().item()),
                            "sample": row[:8].cpu().tolist(),
                        }
                    )
                logger.info(
                    "DFlash real target-hidden diagnostic: positions=%s "
                    "input_ids=%s aux=%s",
                    input_batch.positions[:num_target_tokens].tolist(),
                    input_batch.input_ids[:num_target_tokens].tolist(),
                    aux_stats,
                )
            with record_function_or_nullcontext("dflash: project target hidden"):
                if num_target_tokens > 2048:
                    aux_inputs = (
                        aux_hidden_states
                        if aux_hidden_states[0].shape[0] == num_target_tokens
                        else [h[:num_target_tokens] for h in aux_hidden_states]
                    )
                    hidden_states = self._combine_aux_hidden_states(
                        aux_inputs, out=self.hidden_states[:num_target_tokens]
                    )
                else:
                    hidden_states = self._combine_aux_hidden_states(aux_hidden_states)
        else:
            hidden_states = last_hidden_states
        if hidden_states.data_ptr() != self.hidden_states.data_ptr():
            with record_function_or_nullcontext("dflash: stage target hidden"):
                self.hidden_states[:num_target_tokens].copy_(
                    hidden_states[:num_target_tokens]
                )
        if (
            getattr(self, "_debug_proposal_stages", False)
            and getattr(self, "_debug_real_proposal", False)
            and getattr(self, "_debug_input_dump_count", 0) < 2
        ):
            row = hidden_states[num_target_tokens - 1].detach().float().reshape(-1)
            logger.info(
                "DFlash real projected-hidden diagnostic: shape=%s sum=%.9g "
                "sqsum=%.9g absmax=%.9g sample=%s",
                tuple(hidden_states.shape),
                float(row.sum().item()),
                float((row * row).sum().item()),
                float(row.abs().max().item()),
                row[:8].cpu().tolist(),
            )
            self._debug_input_dump_count = (
                getattr(self, "_debug_input_dump_count", 0) + 1
            )

        if dummy_run and skip_attn_for_dummy_run:
            # Memory profiling path: block_tables / kv_cache_config are not initialized.
            # Since DFlash needs to build its own attention metadata, we must skip the
            # preparation in this path and run a minimal forward pass.
            self.model.precompute_and_store_context_kv(
                self.hidden_states[:num_target_tokens],
                self.context_positions[:num_target_tokens],
            )
            self._generate_draft(
                num_reqs,
                num_query_tokens,
                attn_metadata=None,
                slot_mappings=None,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )
            return self.draft_tokens[:num_reqs]

        # Query slots live in a DFlash-owned persistent buffer. Its address is
        # captured by the draft CUDA graph and its capacity is independent of
        # the target runner's max_num_batched_tokens allocation.
        assert self.draft_kv_cache_group_id >= 0
        query_slot_mappings = self._require_query_slot_mappings()
        # Support multiple draft KV cache groups by preparing inputs once for each
        with record_function_or_nullcontext("dflash: prepare inputs"):
            for i, gid in enumerate(self.draft_kv_cache_group_ids):
                group_dcp = self.block_tables._dcp_sharded[gid]
                group_cp_size = self.block_tables.cp_size if group_dcp else 1
                group_cp_rank = self.block_tables.cp_rank if group_dcp else 0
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
                    self.block_tables.input_block_tables[gid],
                    self.block_tables.kernel_block_sizes[gid],
                    group_cp_rank,
                    group_cp_size,
                    self.block_tables.cp_interleave,
                    self.parallel_drafting_token_id,
                    self.num_query_per_req,
                    self.draft_block,
                    self.max_num_reqs,
                    self.max_num_tokens,
                    self.max_model_len,
                    self.sample_from_anchor,
                )

        # Pre-insert context K/V into the cache. Runs eagerly outside the captured graph
        # because the context shape varies per step. During dummy runs the block tables
        # are placeholders, so we skip the cache write to avoid clobbering real entries.
        # Each layer uses the context slots of its own kv-cache group.
        if dummy_run:
            context_slots: torch.Tensor | list[torch.Tensor | None] | None = None
        elif self._layer_group_idx is not None:
            context_slots = [
                self._context_slot_mappings[gidx][:num_target_tokens]
                for gidx in self._layer_group_idx
            ]
        else:
            context_slots = self._context_slot_mappings[0][:num_target_tokens]
        self._debug_proposal_stage("context kv begin")
        with record_function_or_nullcontext("dflash: materialize context kv"):
            self._precompute_context_kv(
                self.hidden_states[:num_target_tokens],
                self.context_positions[:num_target_tokens],
                context_slots,
            )
        self._debug_proposal_stage("context kv end")

        if not dummy_run and _is_context_only_prefill(input_batch):
            # Intermediate chunked-prefill steps only need to materialize the
            # target hidden states into draft KV. Their proposed tokens cannot
            # be consumed before the final prompt chunk, which will run the
            # normal query graph and replace this sentinel output.
            self.draft_tokens[:num_reqs].fill_(-1)
            if not self._context_only_prefill_logged:
                logger.info(
                    "%s context-only path is skipping unused draft queries "
                    "for intermediate prefill chunks.",
                    self._speculator_name,
                )
                self._context_only_prefill_logged = True
            return self.draft_tokens[:num_reqs]

        if self._prepare_ngram_assist(
            input_batch,
            output_copy_event,
            sampled_token_ids_cpu,
            num_sampled_tokens_cpu,
            all_token_ids_cpu,
        ):
            self._apply_ngram_assist(num_reqs)
            return self.draft_tokens[:num_reqs]

        self._debug_proposal_stage("query preparation begin")
        with record_function_or_nullcontext("dflash: query and selector"):
            # Every DFlash step has exactly num_query_per_req tokens, so we can
            # use FULL CUDA graphs.
            batch_desc, num_tokens_across_dp = dispatch_cg_and_sync_dp(
                self.query_cudagraph_manager,
                num_reqs,
                num_query_tokens,
                uniform_token_count=self.num_query_per_req,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
                need_eager=is_profile,
            )

            num_reqs_padded = batch_desc.num_reqs or num_reqs
            num_tokens_padded = batch_desc.num_tokens

            # Refresh persistent metadata before FULL replay. The supported
            # DFlash2 path copies its captured inputs; other routes rebuild.
            if batch_desc.cg_mode == CUDAGraphMode.FULL and (
                self._refresh_draft_graph_metadata(num_reqs_padded, num_tokens_padded)
            ):
                draft_attn_metadata = None
                draft_slot_mappings_by_layer = None
            else:
                draft_attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    num_tokens_padded=num_tokens_padded,
                    seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                    step=self.num_query_per_req,
                    causal=self._group_causal,
                )
                draft_slot_mappings_by_layer = build_slot_mappings_by_layer(
                    query_slot_mappings[:, :num_tokens_padded],
                    self.kv_cache_config,
                )

            self._debug_proposal_stage("query preparation end")
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                assert self.query_cudagraph_manager is not None
                self.query_cudagraph_manager.run_fullgraph(batch_desc)
            else:
                self._generate_draft(
                    num_reqs,
                    num_tokens_padded,
                    draft_attn_metadata,
                    draft_slot_mappings_by_layer,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=batch_desc.cg_mode,
                )

        self._debug_proposal_stage("query and selector end")
        self._apply_ngram_assist(num_reqs)
        if (
            not dummy_run
            and getattr(self, "_generates_req_state_draft_tokens", False)
            and getattr(self, "_ngram_num_hits", 0) == 0
        ):
            self._wrote_req_state_draft_tokens = True
        self._debug_dump_real_proposal(
            input_batch,
            last_hidden_states,
            aux_hidden_states,
            hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            num_target_tokens,
            num_query_tokens,
        )

        return self.draft_tokens[:num_reqs]

    def _precompute_context_kv(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor | list[torch.Tensor | None] | None,
    ) -> None:
        self.model.precompute_and_store_context_kv(hidden_states, positions, slots)

    def _get_prepared_context_hidden(
        self, input_batch: InputBatch
    ) -> torch.Tensor | None:
        return None

    def _refresh_draft_graph_metadata(self, num_reqs: int, num_tokens: int) -> bool:
        return False


@triton.jit
def _prepare_dflash_inputs_kernel(
    # Outputs
    out_input_ids_ptr,
    out_query_positions_ptr,
    out_query_start_loc_ptr,
    out_seq_lens_ptr,
    out_query_slot_mapping_ptr,
    out_context_positions_ptr,
    out_context_slot_mapping_ptr,
    out_sample_indices_ptr,
    out_sample_pos_ptr,
    out_sample_idx_mapping_ptr,
    out_temperature_ptr,
    out_seeds_ptr,
    # Inputs from target batch
    target_positions_ptr,
    target_query_start_loc_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    # Sampling params
    temperature_ptr,
    seeds_ptr,
    # Block table for slot mapping lookup.
    block_table_ptr,
    block_table_stride,
    # Scalars
    parallel_drafting_token_id,
    block_size,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    SAMPLE_FROM_ANCHOR: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    num_reqs = tl.num_programs(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)

    ctx_start = tl.load(target_query_start_loc_ptr + req_idx)
    ctx_end = tl.load(target_query_start_loc_ptr + req_idx + 1)
    num_ctx = ctx_end - ctx_start

    num_rejected = tl.load(num_rejected_ptr + req_idx)
    valid_ctx_end = ctx_end - num_rejected
    num_valid_ctx = valid_ctx_end - ctx_start

    num_sampled = tl.load(num_sampled_ptr + req_idx)
    if num_sampled > 0:
        bonus_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
    else:
        # Chunked prefilling: splice in the next prefill token.
        bonus_token = tl.load(next_prefill_tokens_ptr + req_state_idx).to(tl.int32)

    last_valid_pos = tl.load(target_positions_ptr + valid_ctx_end - 1)
    query_base = req_idx * num_query_per_req

    j = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    is_ctx = j < num_ctx
    is_valid_ctx = j < num_valid_ctx
    is_query = (j >= num_valid_ctx) & (j < num_valid_ctx + num_query_per_req)
    query_off = j - num_valid_ctx

    # --- Context positions / slots ---
    ctx_pos_idx = ctx_start + tl.where(is_ctx, j, 0)
    ctx_pos = tl.load(target_positions_ptr + ctx_pos_idx, mask=is_valid_ctx, other=0)
    ctx_block_num = ctx_pos // (block_size * CP_SIZE)
    ctx_block_num = tl.minimum(ctx_block_num, block_table_stride - 1)
    ctx_block_id = tl.load(
        block_table_ptr + req_idx * block_table_stride + ctx_block_num,
        mask=is_valid_ctx,
        other=0,
    ).to(tl.int64)
    # Block 0 is the null block. Old sliding-window context positions can map
    # to it after eviction; rejected suffix rows are invalid context as well.
    # Neither kind of row may write draft KV into physical block 0.
    ctx_resident = is_valid_ctx & (ctx_block_id != 0)
    local_ctx_slot = cp_local_slot(
        ctx_pos, ctx_block_id, block_size, cp_rank, CP_SIZE, CP_INTERLEAVE, PAD_SLOT_ID
    )
    ctx_slot = tl.where(
        ctx_resident,
        local_ctx_slot,
        PAD_SLOT_ID,
    )
    # Stored over the full [0, num_ctx) span while the loads above are masked to
    # [0, num_valid_ctx): the rejected suffix rows in between get position 0 and
    # PAD_SLOT_ID. That is intentional — those rows write no KV and their
    # positions are never consumed, but the span must stay fully initialized so
    # a replayed graph cannot observe a stale value from an earlier batch.
    tl.store(out_context_positions_ptr + ctx_start + j, ctx_pos, mask=is_ctx)
    tl.store(out_context_slot_mapping_ptr + ctx_start + j, ctx_slot, mask=is_ctx)

    # --- Query positions / input_ids / slots ---
    query_pos = last_valid_pos + 1 + query_off
    query_idx = query_base + query_off
    is_bonus = is_query & (query_off == 0)
    input_id = tl.where(is_bonus, bonus_token, parallel_drafting_token_id)

    q_block_num = query_pos // (block_size * CP_SIZE)
    q_block_num = tl.minimum(q_block_num, block_table_stride - 1)
    q_block_id = tl.load(
        block_table_ptr + req_idx * block_table_stride + q_block_num,
        mask=is_query,
        other=0,
    ).to(tl.int64)
    # A null block is never a writable cache slot. This can occur when a
    # sliding-window block table contains evicted/global padding entries.
    q_resident = is_query & (q_block_id != 0)
    local_q_slot = cp_local_slot(
        query_pos,
        q_block_id,
        block_size,
        cp_rank,
        CP_SIZE,
        CP_INTERLEAVE,
        PAD_SLOT_ID,
    )
    q_slot = tl.where(
        q_resident,
        local_q_slot,
        PAD_SLOT_ID,
    )

    tl.store(out_input_ids_ptr + query_idx, input_id, mask=is_query)
    clamped_query_pos = tl.minimum(query_pos, max_model_len - 1)
    tl.store(out_query_positions_ptr + query_idx, clamped_query_pos, mask=is_query)
    tl.store(out_query_slot_mapping_ptr + query_idx, q_slot, mask=is_query)

    # --- Sample indices / positions / idx_mapping ---
    # When SAMPLE_FROM_ANCHOR (DSpark), so we sample at EVERY query position
    # and each position k predicts the NEXT token (sampled position = query_pos + 1).
    # Otherwise (DFlash default) the anchor is the bonus token and only the mask tokens
    # at offsets > 0 are sampled from, each AT its own position.
    sample_off = 0 if SAMPLE_FROM_ANCHOR else 1
    is_sample = is_query & (query_off >= sample_off)
    sample_idx = req_idx * num_speculative_steps + (query_off - sample_off)
    sample_pos = query_pos + 1 if SAMPLE_FROM_ANCHOR else query_pos
    tl.store(out_sample_indices_ptr + sample_idx, query_idx, mask=is_sample)
    tl.store(out_sample_pos_ptr + sample_idx, sample_pos, mask=is_sample)
    tl.store(out_sample_idx_mapping_ptr + sample_idx, req_state_idx, mask=is_sample)

    if block_idx == 0:
        tl.store(out_query_start_loc_ptr + req_idx, query_base)
        # seq_lens is the absolute sequence length the draft attention
        # reads up to (context + query), not just the count of accepted
        # tokens this step.
        tl.store(
            out_seq_lens_ptr + req_idx,
            tl.minimum(last_valid_pos + 1 + num_query_per_req, max_model_len),
        )
        # Copy sampling state.
        tl.store(
            out_temperature_ptr + req_state_idx,
            tl.load(temperature_ptr + req_state_idx),
        )
        tl.store(out_seeds_ptr + req_state_idx, tl.load(seeds_ptr + req_state_idx))
        if req_idx == num_reqs - 1:
            # Pad per-request buffers to max_num_reqs for CUDA graph safety.
            last_query_end = num_reqs * num_query_per_req
            for i in range(num_reqs, max_num_reqs + 1, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs + 1
                tl.store(out_query_start_loc_ptr + block, last_query_end, mask=mask)
            for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs
                tl.store(out_seq_lens_ptr + block, 0, mask=mask)
            # Padded sample slots point at query index 0 (a valid row in
            # last_hidden_states) so CG replay never reads OOB. Padded
            # sample idx mappings point to -1, which is ignored during
            # sampling to prevent writing stale values to draft logits.
            pad_start = num_reqs * num_speculative_steps
            pad_end = max_num_reqs * num_speculative_steps
            for i in range(pad_start, pad_end, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < pad_end
                tl.store(out_sample_indices_ptr + block, 0, mask=mask)
                tl.store(out_sample_pos_ptr + block, 0, mask=mask)
                tl.store(out_sample_idx_mapping_ptr + block, -1, mask=mask)
            # Pad query slot mappings past num_query_tokens with PAD so the
            # captured CG sees PAD slots (no K/V write) for replay sizes
            # larger than the current request count.
            q_pad_start = num_reqs * num_query_per_req
            for i in range(q_pad_start, max_num_tokens, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_tokens
                tl.store(out_query_slot_mapping_ptr + block, PAD_SLOT_ID, mask=mask)


def prepare_dflash_inputs(
    input_buffers: InputBuffers,
    query_slot_mapping: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor,
    sample_indices: torch.Tensor,
    sample_pos: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    input_batch: InputBatch,
    # [num_reqs]
    num_sampled: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    # [max_num_reqs]
    last_sampled: torch.Tensor,
    # [max_num_reqs]
    next_prefill_tokens: torch.Tensor,
    # [max_num_reqs]
    input_temperature: torch.Tensor,
    # [max_num_reqs]
    input_seeds: torch.Tensor,
    # [max_num_reqs, max_num_blocks]
    block_table: torch.Tensor,
    block_size: int,
    cp_rank: int,
    cp_size: int,
    cp_interleave: int,
    parallel_drafting_token_id: int,
    num_query_per_req: int,
    num_speculative_steps: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    sample_from_anchor: bool = False,
) -> None:
    num_reqs = input_batch.num_reqs
    assert num_reqs > 0
    # Cover the longest possible per-request span (ctx + query). Use the max
    # per-request query length, not the total token count across the batch.
    max_target_query_len = int(input_batch.num_scheduled_tokens.max())
    max_tokens_per_req = max_target_query_len + num_query_per_req
    BLOCK_SIZE = 256
    num_blocks = triton.cdiv(max_tokens_per_req, BLOCK_SIZE)
    _prepare_dflash_inputs_kernel[(num_reqs, num_blocks)](
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch.positions,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_temperature,
        input_seeds,
        block_table,
        block_table.stride(0),
        parallel_drafting_token_id,
        block_size,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        SAMPLE_FROM_ANCHOR=sample_from_anchor,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=cp_size,
        CP_INTERLEAVE=cp_interleave,
        BLOCK_SIZE=BLOCK_SIZE,
    )

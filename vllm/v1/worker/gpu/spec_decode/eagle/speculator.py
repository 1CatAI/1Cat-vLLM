# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import SpeculativeConfig, VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.config.kernel import adaptive_mtp_min_k, is_adaptive_mtp_enabled
from vllm.config.sm70_moe import unquantized_moe_policy
from vllm.distributed.parallel_state import GraphCaptureContext
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
    init_attn_backend,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CapturedAttentionState,
    get_uniform_decode_token_count,
)
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode import sm70_sparse_target as _sparse_target
from vllm.v1.worker.gpu.spec_decode.draft_vocab import DraftVocab, make_draft_vocab
from vllm.v1.worker.gpu.spec_decode.eagle.cudagraph import (
    DecodeEagleCudaGraphManager,
    PrefillEagleCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,
    load_eagle_model,
)
from vllm.v1.worker.gpu.spec_decode.speculator import TargetSamplingHooks

logger = init_logger(__name__)


def _mtp_decode_warmup_request_sizes(
    capture_sizes: list[int] | None,
    decode_query_len: int,
    max_num_reqs: int,
) -> tuple[int, ...]:
    """Return production request counts represented by verifier graph shapes."""
    if decode_query_len <= 0 or max_num_reqs <= 0:
        return ()

    # A single-request decode is always a valid eager fallback even when the
    # user disables graphs or supplies only prefill-oriented capture sizes.
    request_sizes = {1}
    for num_tokens in capture_sizes or ():
        if num_tokens <= 0 or num_tokens % decode_query_len:
            continue
        num_reqs = num_tokens // decode_query_len
        if 1 <= num_reqs <= max_num_reqs:
            request_sizes.add(num_reqs)
    return tuple(sorted(request_sizes))


class EagleSpeculator(TargetSamplingHooks):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.device = device

        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.speculative_config: SpeculativeConfig = speculative_config
        self.method = self.speculative_config.method
        self.num_speculative_steps = self.speculative_config.num_speculative_tokens
        self.draft_model_config = self.speculative_config.draft_model_config

        self.scheduler_config = vllm_config.scheduler_config
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        # We need to get the hidden size from the draft model config because
        # the draft model's hidden size can be different from the target model's
        # hidden size (e.g., Llama 3.3 70B).
        self.hidden_size = self.draft_model_config.get_hidden_size()
        # Widen for HC-multiplexed residuals (e.g. DeepSeek V4 feeds the MTP
        # draft the target's pre-hc_head (T, hc_mult * hidden_size) residual).
        # Non-HC models default to hc_mult=1 and are unaffected.
        hc_mult = getattr(self.draft_model_config.hf_config, "hc_mult", 1)
        self.hidden_size = self.hidden_size * hc_mult
        self.vocab_size = self.draft_model_config.get_vocab_size()
        self.dtype = vllm_config.model_config.dtype
        self.use_fp64_gumbel = vllm_config.model_config.use_fp64_gumbel
        self.use_local_argmax_reduction = (
            self.speculative_config.use_local_argmax_reduction
        )
        self.share_mtp_topk_indices = False

        # DP configuration
        self.dp_size = vllm_config.parallel_config.data_parallel_size
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank

        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=device,
        )
        self.hidden_states = torch.zeros(
            self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=device
        )
        self.idx_mapping = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.temperature = torch.zeros(
            self.max_num_reqs, dtype=torch.float32, device=device
        )
        self.seeds = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.draft_tokens = torch.zeros(
            self.max_num_reqs,
            self.num_speculative_steps,
            dtype=torch.int64,
            device=device,
        )
        self.current_draft_step = torch.tensor(0, dtype=torch.int64, device=device)
        # Optional observer of each step's drafts (e.g. PLE row prefetch). It
        # must only enqueue stream-ordered, graph-capturable device work.
        self.draft_step_listener: (
            Callable[[torch.Tensor, torch.Tensor], None] | None
        ) = None
        self.last_token_indices = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.arange = torch.arange(
            self.max_num_reqs + 1, dtype=torch.int32, device="cpu"
        )
        self._draft_seq_lens_max_cpu = torch.full(
            (self.max_num_reqs,), self.max_model_len, dtype=torch.int32
        )
        self._draft_seq_lens_cpu_upper_bound: torch.Tensor | None = None

        self.supports_mm_inputs = MULTIMODAL_REGISTRY.supports_multimodal_inputs(
            self.draft_model_config
        )
        if self.supports_mm_inputs:
            self.inputs_embeds = torch.zeros(
                self.max_num_tokens, self.hidden_size, dtype=self.dtype, device=device
            )

        self.draft_logits: torch.Tensor | None = None
        if self.speculative_config.draft_sample_method == "probabilistic":
            self.draft_logits = torch.zeros(
                self.max_num_reqs,
                self.num_speculative_steps,
                self.vocab_size,
                dtype=torch.float32,
                device=device,
            )

        self.prefill_cudagraph_manager: PrefillEagleCudaGraphManager | None = None
        self.decode_cudagraph_manager: DecodeEagleCudaGraphManager | None = None

    def init_cudagraph_manager(
        self,
        cudagraph_mode: CUDAGraphMode,
        *,
        capture_context: GraphCaptureContext | None = None,
    ) -> None:
        cudagraph_mode = self.vllm_config.compilation_config.cudagraph_mode
        # Initialize cudagraph manager for draft prefill (draft position 0).
        self.prefill_cudagraph_manager = PrefillEagleCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            self.num_speculative_steps + 1,
        )

        # PIECEWISE cudagraphs are not supported for eagle draft decodes.
        # PIECEWISE pads num_tokens to the next capture size without padding
        # num_reqs, which can cause attention backends to read past the
        # valid per-request metadata (e.g. FlashInfer's kv_indptr buffer).
        if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
            cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        else:
            cudagraph_mode = CUDAGraphMode.NONE

        # Initialize cudagraph manager for draft decodes (draft positions > 0).
        self.decode_cudagraph_manager = DecodeEagleCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=1,
        )
        # Share a single pool between prefill and decode since they never
        # execute concurrently.
        self.decode_cudagraph_manager.pool = self.prefill_cudagraph_manager.pool
        # Optionally record every draft decode step in one graph, so the
        # per-step host work (slot mappings, metadata) leaves the critical path.
        self.multistep_cudagraph_manager: DecodeEagleCudaGraphManager | None = None
        self.adaptive_multistep_managers: dict[int, DecodeEagleCudaGraphManager] = {}
        if (
            cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and self.num_speculative_steps > 2
            and self.vllm_config.kernel_config.capture_all_draft_steps
        ):
            self.multistep_cudagraph_manager = DecodeEagleCudaGraphManager(
                self.vllm_config,
                self.device,
                cudagraph_mode,
                decode_query_len=1,
            )
            self.multistep_cudagraph_manager.pool = self.prefill_cudagraph_manager.pool
            if is_adaptive_mtp_enabled(
                self.speculative_config, self.num_speculative_steps
            ):
                k_min = adaptive_mtp_min_k(
                    self.num_speculative_steps, self.speculative_config
                )
                for k in range(max(2, k_min), self.num_speculative_steps):
                    mgr = DecodeEagleCudaGraphManager(
                        self.vllm_config,
                        self.device,
                        cudagraph_mode,
                        decode_query_len=1,
                    )
                    single_descs = [
                        d
                        for d in mgr._capture_descs.get(CUDAGraphMode.FULL, [])
                        if d.num_tokens == 1 and d.num_reqs == 1
                    ]
                    if single_descs:
                        mgr._capture_descs = {CUDAGraphMode.FULL: single_descs}
                        mgr.pool = self.prefill_cudagraph_manager.pool
                        self.adaptive_multistep_managers[k] = mgr

        # These routines execute serially in the runner. Share the capture
        # stream's library workspaces while keeping target/draft graph pools
        # separate so their live outputs cannot alias.
        if self.prefill_cudagraph_manager.cudagraph_mode:
            capture_context = (
                capture_context or self.prefill_cudagraph_manager.get_capture_context()
            )
            for manager in (
                self.prefill_cudagraph_manager,
                self.decode_cudagraph_manager,
                self.multistep_cudagraph_manager,
                *self.adaptive_multistep_managers.values(),
            ):
                if manager is not None:
                    manager.capture_context = capture_context

    def load_model(self, target_model: nn.Module) -> None:
        target_attn_layer_names = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        ).keys()

        self.model = load_eagle_model(target_model, self.vllm_config)
        self.draft_vocab = self._maybe_make_draft_vocab(target_model)
        self._validate_local_argmax_reduction()
        # A target that keeps the drafter's input hidden state in a persistent
        # buffer of the same shape (e.g. HC multi-stream MTP input) is read in
        # place instead of being copied into a second max-token buffer.
        get_target_hidden = getattr(target_model, "get_mtp_target_hidden_states", None)
        target_hidden = get_target_hidden() if get_target_hidden else None
        if (
            isinstance(target_hidden, torch.Tensor)
            and target_hidden.shape == self.hidden_states.shape
            and target_hidden.dtype == self.hidden_states.dtype
            and target_hidden.device == self.hidden_states.device
        ):
            self.hidden_states = target_hidden
        adopt = getattr(self.model, "adopt_target_buffers", None)
        if adopt is not None:
            adopt(target_model)

        draft_hf_config = self.draft_model_config.hf_config
        self.share_mtp_topk_indices = (
            self.method == "mtp"
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(self.model.model, "set_skip_topk")
            and hasattr(self.model.model, "compact_topk_indices")
        )
        if self.share_mtp_topk_indices:
            logger.info("Reusing target-aligned step-0 QSA indices for MTP steps 1+.")

        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        ).keys()
        self.draft_attn_layer_names = set(all_attn_layers) - set(
            target_attn_layer_names
        )
        _sparse_target.maybe_warmup_sparse_target(self)

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
    ) -> None:
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.attn_groups, _, _ = init_attn_backend(
            kv_cache_config,
            self.vllm_config,
            self.device,
            active_layer_names=self.draft_attn_layer_names,
        )
        self.block_tables = block_tables

    def warmup_sm70_mtp_moe_kernels(
        self, dummy_run: Callable[..., Any]
    ) -> tuple[str, ...]:
        """Warm the finite Qwen3.8 MTP-MoE prefill and decode signatures."""
        if (
            self.method != "mtp"
            or self.device.type != "cuda"
            or not current_platform.is_device_capability(70)
            or not unquantized_moe_policy(self.vllm_config).value("mtp_tuned")
        ):
            return ()
        if getattr(self, "_sm70_mtp_moe_warmed", False):
            return ()

        text_config = self.draft_model_config.hf_text_config
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        if not (
            self.draft_model_config.get_num_experts() == 512
            and int(getattr(text_config, "num_experts_per_tok", 0)) == 10
            and self.draft_model_config.get_hidden_size() == 2560
            and int(getattr(text_config, "moe_intermediate_size", 0)) == 640
            and tp_size in (1, 2, 4)
        ):
            return ()
        self._sm70_mtp_moe_warmed = True

        warmed: list[str] = []
        try:
            if self.max_num_tokens >= 16:
                # M16 is the smallest sorted-assignment shape with
                # M * topk divisible by 16. It covers the Triton
                # specialization used by longer aligned prompt prefills such
                # as the 152-token HumanEval request; M18 graph capture covers
                # only the non-divisible specialization.
                dummy_run(16)
                warmed.append("mtp_draft_moe_prefill_m16")

            decode_query_len = 1 + self.num_speculative_steps
            request_sizes = _mtp_decode_warmup_request_sizes(
                self.vllm_config.compilation_config.cudagraph_capture_sizes,
                decode_query_len,
                self.max_num_reqs,
            )
            executed_request_sizes = []
            for num_reqs in request_sizes:
                num_tokens = decode_query_len * num_reqs
                if num_tokens > self.max_num_tokens:
                    continue
                # Exercise the same verifier/draft row counts that production
                # graphs advertise. This avoids a first-request JIT without
                # tying the tuned MoE path to a fixed concurrency.
                dummy_run(num_tokens, uniform_decode=True)
                executed_request_sizes.append(num_reqs)
            torch.accelerator.synchronize()
            if executed_request_sizes:
                warmed.append(
                    "mtp_draft_moe_decode_reqs_"
                    + "_".join(str(size) for size in executed_request_sizes)
                )
        except Exception as err:  # pragma: no cover - best-effort warmup
            logger.warning_once("SM70 V2 MTP MoE warmup skipped: %s", err)
            return ()
        return tuple(warmed)

    @torch.inference_mode()
    def run_kv_only_prefill(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
    ) -> bool:
        fn = getattr(self.model, "forward_kv_only", None)
        if fn is None:
            return False
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
        ):
            draft_ctx = getattr(self.model, "draft_forward_context", None)
            hc_ctx: AbstractContextManager[Any] = (
                draft_ctx() if draft_ctx is not None else nullcontext()
            )
            with hc_ctx:
                return bool(
                    fn(
                        input_ids=self.input_buffers.input_ids[:num_tokens],
                        positions=self.input_buffers.positions[:num_tokens],
                        hidden_states=self.hidden_states[:num_tokens],
                    )
                )

    @torch.inference_mode()
    def run_last_rows_prefill(
        self,
        num_tokens: int,
        row_indices: torch.Tensor,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        fn = getattr(self.model, "forward_last_rows", None)
        if fn is None:
            return None
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
        ):
            draft_ctx = getattr(self.model, "draft_forward_context", None)
            hc_ctx: AbstractContextManager[Any] = (
                draft_ctx() if draft_ctx is not None else nullcontext()
            )
            with hc_ctx:
                return fn(
                    input_ids=self.input_buffers.input_ids[:num_tokens],
                    positions=self.input_buffers.positions[:num_tokens],
                    hidden_states=self.hidden_states[:num_tokens],
                    row_indices=row_indices,
                )

    @torch.inference_mode()
    def run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
            inputs_embeds = None
            if self.supports_mm_inputs:
                # Merge multimodal embeddings with input ids.
                mm_embeds, is_mm_embed = mm_inputs or (None, None)
                num_input_tokens = (
                    is_mm_embed.shape[0] if is_mm_embed is not None else num_tokens
                )
                self.inputs_embeds[:num_input_tokens] = self.model.embed_input_ids(
                    self.input_buffers.input_ids[:num_input_tokens],
                    multimodal_embeddings=mm_embeds,
                    is_multimodal=is_mm_embed,
                )
                inputs_embeds = self.inputs_embeds[:num_tokens]

            # Models whose compiled draft forward must not enter a Python
            # context (e.g. ContextVar.set under Dynamo) expose the context for
            # this uncompiled caller instead.
            draft_ctx = getattr(self.model, "draft_forward_context", None)
            hc_ctx: AbstractContextManager[Any] = (
                draft_ctx() if draft_ctx is not None else nullcontext()
            )
            with hc_ctx:
                ret_hidden_states = self.model(
                    input_ids=self.input_buffers.input_ids[:num_tokens],
                    positions=self.input_buffers.positions[:num_tokens],
                    hidden_states=self.hidden_states[:num_tokens],
                    inputs_embeds=inputs_embeds,
                )
        # Some MTP models declare a single-tensor contract but return
        # (logits_hidden, feedback_hidden) for final-norm correctness.
        if isinstance(ret_hidden_states, tuple):
            last_hidden_states, hidden_states = ret_hidden_states
        else:
            last_hidden_states = ret_hidden_states
            hidden_states = ret_hidden_states
        return last_hidden_states, hidden_states

    def capture_target_sampler(self, model: nn.Module, rejection_sampler) -> None:
        if rejection_sampler is not None:
            _sparse_target.maybe_capture_sparse_target_graphs(
                self, model, rejection_sampler
            )

    def try_sample_target(
        self,
        model,
        rejection_sampler,
        hidden_states,
        input_batch,
        grammar_output,
        *,
        allow_graph: bool = True,
    ):
        """Compact top-k target sampling for argmax drafts."""
        return _sparse_target.maybe_sample_sparse_target(
            self,
            model,
            rejection_sampler,
            hidden_states,
            input_batch,
            grammar_output,
            allow_graph=allow_graph,
        )

    def _validate_local_argmax_reduction(self) -> None:
        if not self.use_local_argmax_reduction:
            return
        if self.speculative_config.draft_sample_method == "probabilistic":
            raise ValueError(
                "use_local_argmax_reduction is not compatible with "
                "draft_sample_method='probabilistic'."
            )
        if not hasattr(self.model, "get_top_tokens"):
            raise ValueError(
                "use_local_argmax_reduction is enabled but draft model "
                f"{self.model.__class__.__name__} does not implement "
                "get_top_tokens()."
            )
        logger.info(
            "Using local argmax reduction for draft token generation "
            "(communication: O(2*tp_size) vs O(vocab_size))."
        )

    def _maybe_make_draft_vocab(self, target_model: nn.Module) -> DraftVocab | None:
        token_map = self.speculative_config.draft_token_map
        if token_map is None:
            return None
        target_language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        target_lm_head = get_target_lm_head(target_model, target_language_model)
        if target_lm_head is None:
            raise ValueError("draft_token_map requires the target lm_head.")
        return make_draft_vocab(
            token_map,
            self.vllm_config.model_config,
            self.model,
            target_lm_head,
            self.speculative_config.draft_token_map_sha256,
        )

    def _sample_draft(
        self,
        hidden_states: torch.Tensor,
        idx_mapping: torch.Tensor,
        pos: torch.Tensor,
        draft_step: torch.Tensor,
        draft_logits: torch.Tensor | None,
    ) -> torch.Tensor:
        draft_vocab = self.draft_vocab
        if draft_logits is not None:
            logits = self.model.compute_logits(hidden_states)
            if draft_vocab is not None:
                # Rejection sampling reads the proposal over the full vocab.
                logits = draft_vocab.scatter(
                    draft_vocab.restrict(logits), self.vocab_size
                )
            # This drafter's position contract keys the proposed token at pos + 1.
            return gumbel_sample(
                logits,
                idx_mapping,
                self.temperature,
                self.seeds,
                pos + 1,
                apply_temperature=True,
                is_drafting=True,
                output_processed_logits=draft_logits,
                output_processed_logits_col=draft_step,
                use_fp64=self.use_fp64_gumbel,
            )
        if self.use_local_argmax_reduction:
            top = self.model.get_top_tokens(hidden_states)
            return top if draft_vocab is None else draft_vocab.col_to_target[top]
        logits = self.model.compute_logits(hidden_states)
        if draft_vocab is None:
            return logits.argmax(dim=-1)
        return draft_vocab.target_ids[draft_vocab.restrict(logits).argmax(dim=-1)]

    def _mtp_prefill_begin(self) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def _mtp_prefill_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def _mtp_decode_begin(self) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def _mtp_decode_end(self) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        last_token_indices = self.last_token_indices[:num_reqs]
        pos = self.input_buffers.positions[last_token_indices]
        idx_mapping = self.idx_mapping[:num_reqs]

        # Profile the full draft so its first compilation sees multiple rows.
        # Skip the shortcut while compiling/warming FULL CUDA graphs so the
        # pre-capture warmup executes and AOT-compiles self.run_model before
        # entering torch.cuda.graph(...) capture.
        from vllm.compilation.sm70_decode_graph import is_sm70_decode_graph_compiling

        if (
            cudagraph_runtime_mode == CUDAGraphMode.NONE
            and (mm_inputs is None or not mm_inputs[0])
            and attn_metadata is not None
            and num_tokens > 64
            and 0 < num_reqs <= 64
            and not torch.cuda.is_current_stream_capturing()
            and not is_sm70_decode_graph_compiling()
        ):
            shortcut = self.run_last_rows_prefill(
                num_tokens,
                last_token_indices,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
            )
            if shortcut is not None:
                sample_hidden_states, multi_hidden_sel = shortcut
                self.draft_tokens[:num_reqs, 0] = self._sample_draft(
                    sample_hidden_states,
                    idx_mapping,
                    pos,
                    self.current_draft_step,
                    self.draft_logits,
                )
                self.hidden_states[:num_reqs] = multi_hidden_sel
                self.input_buffers.positions[:num_reqs] = pos
                if self.draft_step_listener is not None:
                    self.draft_step_listener(self.draft_tokens, self.current_draft_step)
                return

        last_hidden_states, hidden_states = self.run_model(
            num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            mm_inputs=mm_inputs,
        )
        sample_hidden_states = last_hidden_states[last_token_indices]

        self.draft_tokens[:num_reqs, 0] = self._sample_draft(
            sample_hidden_states,
            idx_mapping,
            pos,
            self.current_draft_step,
            self.draft_logits,
        )
        self.hidden_states[:num_reqs] = hidden_states[last_token_indices]
        self.input_buffers.positions[:num_reqs] = pos
        if self.draft_step_listener is not None:
            self.draft_step_listener(self.draft_tokens, self.current_draft_step)

    def multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        active_spec_steps: int | None = None,
    ) -> None:
        steps = (
            self.num_speculative_steps
            if active_spec_steps is None
            else max(1, min(int(active_spec_steps), self.num_speculative_steps))
        )
        if steps <= 1:
            return
        multistep = (
            getattr(self, "multistep_cudagraph_manager", None)
            if steps == self.num_speculative_steps
            else getattr(self, "adaptive_multistep_managers", {}).get(steps)
        )
        if (
            multistep is not None
            and self.vllm_config.kernel_config.capture_all_draft_steps
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and batch_desc in multistep.graphs
        ):
            multistep.run_fullgraph(batch_desc)
            return

        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        idx_mapping = self.idx_mapping[:num_reqs]

        for step in range(1, steps):
            attn_metadata = None
            slot_mappings_by_layer = None
            if not skip_attn:
                # Build attention metadata and slot mappings for each draft
                # decode step. It is necessary to rebuild the attention
                # metadata even when replaying the FULL graph so that any
                # attention metadata builder state is updated.
                slot_mappings = self.block_tables.compute_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    batch_desc.num_tokens,
                )
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, self.kv_cache_config
                )
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=num_reqs,
                    num_reqs_padded=batch_desc.num_reqs or num_reqs,
                    num_tokens_padded=batch_desc.num_tokens,
                )

            # Update the current draft step.
            self.current_draft_step.fill_(step)

            # Generate draft tokens for the current step.
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                assert self.decode_cudagraph_manager is not None
                self.decode_cudagraph_manager.run_fullgraph(batch_desc)
            else:
                self.generate_draft(
                    num_reqs,
                    batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings_by_layer,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=batch_desc.cg_mode,
                )

    def _generate_all_draft_steps(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        *,
        steps: int | None = None,
    ) -> None:
        """Every draft decode step with its own slot mappings and metadata."""
        del attn_metadata, slot_mappings
        num_steps = self.num_speculative_steps if steps is None else steps
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        idx_mapping = self.idx_mapping[:num_reqs]
        for step in range(1, num_steps):
            step_slot_mappings = self.block_tables.compute_slot_mappings(
                idx_mapping,
                query_start_loc,
                positions,
                num_tokens_padded,
            )
            step_slot_mappings_by_layer = build_slot_mappings_by_layer(
                step_slot_mappings, self.kv_cache_config
            )
            step_attn_metadata = self._build_draft_attn_metadata(
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs,
                num_tokens_padded=num_tokens_padded,
            )
            self.current_draft_step.fill_(step)
            self.generate_draft(
                num_reqs,
                num_tokens_padded,
                step_attn_metadata,
                step_slot_mappings_by_layer,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )

    def generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        idx_mapping = self.idx_mapping[:num_reqs]
        positions = self.input_buffers.positions[:num_reqs]
        # Run the eagle model forward pass.
        last_hidden_states, hidden_states = self.run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        last_hidden_states = last_hidden_states[:num_reqs]

        # Sample the draft tokens.
        draft_tokens = self._sample_draft(
            last_hidden_states,
            idx_mapping,
            positions,
            self.current_draft_step,
            self.draft_logits,
        )

        # Update the inputs for the next step.
        update_eagle_draft_inputs(
            draft_tokens,
            self.current_draft_step,
            hidden_states,
            self.draft_tokens,
            self.hidden_states,
            self.input_buffers,
            num_reqs,
            self.max_model_len,
            self.num_speculative_steps,
        )
        if self.draft_step_listener is not None:
            self.draft_step_listener(self.draft_tokens, self.current_draft_step)

    def _build_draft_attn_metadata(
        self,
        num_reqs: int,
        num_reqs_padded: int,
        num_tokens_padded: int,
    ) -> dict[str, Any] | None:
        if not self.draft_attn_layer_names:
            return None

        query_start_loc_cpu = torch.clamp(
            self.arange[: num_reqs_padded + 1], max=num_reqs
        )
        upper = getattr(self, "_draft_seq_lens_cpu_upper_bound", None)
        if upper is None or upper.numel() < num_reqs:
            # Capture and dummy runs: the longest sequence any request can reach.
            upper = self._draft_seq_lens_max_cpu[:num_reqs_padded]
        elif upper.numel() < num_reqs_padded:
            upper = torch.cat(
                [
                    upper[:num_reqs],
                    self._draft_seq_lens_max_cpu[num_reqs:num_reqs_padded],
                ]
            )
        else:
            upper = upper[:num_reqs_padded]
        block_tables = [
            x[:num_reqs_padded] for x in self.block_tables.input_block_tables
        ]
        slot_mappings = self.block_tables.slot_mappings[:, :num_tokens_padded]
        attn_metadata = build_attn_metadata(
            attn_groups=self.attn_groups,
            num_reqs=num_reqs_padded,
            num_tokens=num_tokens_padded,
            query_start_loc_gpu=self.input_buffers.query_start_loc[
                : num_reqs_padded + 1
            ],
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=1,
            seq_lens=self.input_buffers.seq_lens[:num_reqs_padded],
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=self.kv_cache_config,
            seq_lens_cpu_upper_bound=upper,
        )
        return attn_metadata

    def capture(
        self,
        attn_states: dict[BatchExecutionDescriptor, CapturedAttentionState],
    ) -> None:
        logger.info("Capturing model for Eagle speculator...")
        prepare_decode = getattr(self.model, "prepare_sm70_decode_graph_model", None)
        if prepare_decode is not None:
            prepare_decode()
        # Reset indices to zeros to prevent stale values from prior
        # dummy runs to cause out-of-bounds indexing during capture.
        self.last_token_indices.zero_()
        self._draft_seq_lens_cpu_upper_bound = None

        # Capture the prefill routine (model forward + compute_logits +
        # sample).
        # For FULL graphs, the entire routine is recorded as one graph.
        # For PIECEWISE, only the model's compiled regions are captured
        # and the rest (compute_logits, gumbel_sample) runs eagerly.
        assert self.prefill_cudagraph_manager is not None
        self._mtp_prefill_begin()
        self.prefill_cudagraph_manager.capture(
            self.prefill,
            attn_states,
            progress_bar_desc="Capturing eagle prefill CUDA graphs",
        )
        self._mtp_prefill_end(self.max_num_reqs)

        if self.num_speculative_steps == 1:
            return

        # Capture the decode draft generation routine (model forward +
        # compute_logits + sample + update_eagle_inputs) for a single
        # step.
        assert self.decode_cudagraph_manager is not None
        self._mtp_decode_begin()
        try:
            self.decode_cudagraph_manager.capture(
                self.generate_draft,
                self.model_state,
                self.input_buffers,
                self.block_tables,
                self.attn_groups,
                self.kv_cache_config,
                progress_bar_desc="Capturing eagle decode CUDA graphs",
            )
        finally:
            self._mtp_decode_end()

        multistep = getattr(self, "multistep_cudagraph_manager", None)
        if multistep is not None:
            self._mtp_decode_begin()
            try:
                multistep.capture(
                    self._generate_all_draft_steps,
                    self.model_state,
                    self.input_buffers,
                    self.block_tables,
                    self.attn_groups,
                    self.kv_cache_config,
                    progress_bar_desc="Capturing single-graph MTP draft decode",
                )
                logger.info(
                    "Captured %d single-graph MTP draft decode shapes.",
                    len(multistep.graphs),
                )
            finally:
                self._mtp_decode_end()

        adaptive_multistep = getattr(self, "adaptive_multistep_managers", {})
        if adaptive_multistep:
            self._mtp_decode_begin()
            try:
                for k, mgr in sorted(adaptive_multistep.items()):
                    mgr.capture(
                        partial(self._generate_all_draft_steps, steps=k),
                        self.model_state,
                        self.input_buffers,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        progress_bar_desc=(
                            f"Capturing single-graph adaptive MTP draft (k={k})"
                        ),
                    )
                logger.info(
                    "Captured single-graph adaptive MTP draft decode shapes for k=%s.",
                    sorted(adaptive_multistep),
                )
            finally:
                self._mtp_decode_end()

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
        active_spec_steps: int | None = None,
    ) -> torch.Tensor:
        num_tokens = input_batch.num_tokens_after_padding
        num_reqs = input_batch.num_reqs
        max_query_len = input_batch.num_scheduled_tokens.max()
        # Draft steps advance each request by at most num_speculative_steps
        # positions past the target step. A CPU upper bound lets the attention
        # builders pick their routes without a device-to-host seq_lens sync,
        # which stalled every draft step and broke single-graph capture.
        upper = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
        self._draft_seq_lens_cpu_upper_bound = (
            torch.clamp(upper + self.num_speculative_steps, max=self.max_model_len)
            if isinstance(upper, torch.Tensor)
            else None
        )

        # NOTE(woosuk): To avoid CPU-GPU synchronization without CPU knowing the
        # number of rejected tokens, we maintain the size of eagle's input_ids and
        # hidden_states the same as the target model's. This means, we pad each
        # request's query length to include any rejected positions. By doing so,
        # we can also reuse the attention metadata (e.g., query_start_loc,
        # seq_lens) of the target model.
        if aux_hidden_states:
            assert self.method == "eagle3"
            hidden_states = self.model.combine_hidden_states(
                torch.cat(aux_hidden_states, dim=-1)
            )
        else:
            hidden_states = last_hidden_states
        if hidden_states.data_ptr() != self.hidden_states.data_ptr():
            self.hidden_states[:num_tokens].copy_(hidden_states)

        # Copy temperature, seeds, and idx mapping to the pre-allocated buffers.
        # NOTE(woosuk): For draft sampling, we only consider the temperature
        # and ignore the other sampling parameters such as top_k and top_p,
        # for simplicity and performance.
        # While this may slightly degrade the acceptance rate, it does not
        # affect the output distribution after rejection sampling.
        self.temperature.copy_(temperature)
        self.seeds.copy_(seeds)
        self.idx_mapping[:num_reqs].copy_(input_batch.idx_mapping)
        if num_reqs < self.max_num_reqs:
            self.idx_mapping[num_reqs:].fill_(-1)

        # Get the input ids and last token indices for the speculator.
        prepare_eagle_inputs(
            self.last_token_indices,
            self.current_draft_step,
            self.input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            self.max_num_reqs,
        )

        # When all requests are decoding (no true prefills), each has
        # num_speculative_steps + 1 tokens, enabling FULL graph replay.
        uniform_token_count = get_uniform_decode_token_count(
            num_reqs,
            # Use the actual number of tokens without padding added by
            # the target model during FULL cudagraph.
            input_batch.num_tokens,
            max_query_len,
            has_prefill=bool(input_batch.is_prefilling_np.any()),
        )
        prefill_batch_desc, num_tokens_across_dp = dispatch_cg_and_sync_dp(
            self.prefill_cudagraph_manager,
            num_reqs,
            num_tokens,
            uniform_token_count,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile,
        )

        incomplete_prefill = input_batch.is_incomplete_prefilling_np
        is_incomplete_only = bool(
            not dummy_run
            and not is_profile
            and not input_batch.is_dummy_batch
            and input_batch.num_draft_tokens == 0
            and mm_inputs is None
            and prefill_batch_desc.cg_mode == CUDAGraphMode.NONE
            and incomplete_prefill is not None
            and incomplete_prefill.size == num_reqs
            and np.all(incomplete_prefill)
        )
        if is_incomplete_only:
            self._mtp_prefill_begin()
            if self.run_kv_only_prefill(
                prefill_batch_desc.num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
            ):
                return self.draft_tokens[:num_reqs]

        self._mtp_prefill_begin()
        if prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Replay the full graph for draft prefill.
            assert self.prefill_cudagraph_manager is not None
            self.prefill_cudagraph_manager.run_fullgraph(prefill_batch_desc)
        else:
            # The target model's attention metadata and slot mappings
            # can directly be used for draft prefill, because of the
            # identical batch shape and KV cache layout.
            self.prefill(
                num_reqs,
                prefill_batch_desc.num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=prefill_batch_desc.cg_mode,
                mm_inputs=mm_inputs,
            )
        self._mtp_prefill_end(num_reqs)

        if is_incomplete_only:
            return self.draft_tokens[:num_reqs]

        if self.num_speculative_steps == 1:
            # Early exit.
            return self.draft_tokens[:num_reqs, :1]

        # Prepare the inputs for the decode steps.
        prepare_eagle_decode(
            self.draft_tokens[:num_reqs, 0],
            input_batch.seq_lens,
            num_rejected,
            self.input_buffers,
            self.max_model_len,
            self.max_num_reqs,
        )

        # Each request produces exactly 1 token per draft generation step,
        # enabling FULL graph replay.
        decode_batch_desc, num_tokens_across_dp = dispatch_cg_and_sync_dp(
            self.decode_cudagraph_manager,
            num_reqs,
            num_reqs,
            uniform_token_count=1,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile,
        )

        # Generate the remaining draft tokens (trimmed by active_spec_steps if set).
        self._mtp_decode_begin()
        try:
            self.multi_step_decode(
                num_reqs,
                dummy_run and skip_attn_for_dummy_run,
                decode_batch_desc,
                num_tokens_across_dp,
                active_spec_steps=active_spec_steps,
            )
        finally:
            self._mtp_decode_end()

        return self.draft_tokens[:num_reqs]


@triton.jit
def _prepare_eagle_inputs_kernel(
    last_token_indices_ptr,
    eagle_current_draft_step_ptr,
    eagle_input_ids_ptr,
    eagle_positions_ptr,
    eagle_query_start_loc_ptr,
    eagle_seq_lens_ptr,
    target_input_ids_ptr,
    target_positions_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + req_idx)

    # Get the true query length and next token after accounting for rejected tokens.
    num_rejected = tl.load(num_rejected_ptr + req_idx)
    query_len -= num_rejected

    num_sampled = tl.load(num_sampled_ptr + req_idx)
    if num_sampled > 0:
        next_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
    else:
        # Chunked prefilling.
        # Get the next prefill token.
        next_token = tl.load(next_prefill_tokens_ptr + req_state_idx)

    # Shift target_input_ids by one.
    for i in range(1, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        input_ids = tl.load(target_input_ids_ptr + query_start + block, mask=mask)
        tl.store(eagle_input_ids_ptr + query_start + block - 1, input_ids, mask=mask)

    last_token_index = query_start + query_len - 1
    tl.store(last_token_indices_ptr + req_idx, last_token_index)
    tl.store(eagle_input_ids_ptr + last_token_index, next_token)

    # Copy positions.
    for i in range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        target_pos = tl.load(target_positions_ptr + query_start + block, mask=mask)
        tl.store(eagle_positions_ptr + query_start + block, target_pos, mask=mask)

    # Copy query start locations.
    tl.store(eagle_query_start_loc_ptr + req_idx, query_start)
    # Copy sequence lengths.
    tl.store(eagle_seq_lens_ptr + req_idx, seq_len)
    if req_idx == (num_reqs - 1):
        # Reset the current draft step to 0.
        tl.store(eagle_current_draft_step_ptr, 0)
        # Pad query_start_loc for CUDA graphs.
        for i in range(num_reqs, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs + 1
            tl.store(eagle_query_start_loc_ptr + block, query_end, mask=mask)
        # Pad seq_lens for CUDA graphs.
        for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(eagle_seq_lens_ptr + block, 0, mask=mask)
        # Pad last_token_indices for CUDA graphs.
        for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(last_token_indices_ptr + block, 0, mask=mask)


def prepare_eagle_inputs(
    # [num_reqs]
    last_token_indices: torch.Tensor,
    current_draft_step: torch.Tensor,
    input_buffers: InputBuffers,
    input_batch: InputBatch,
    # [num_reqs]
    num_sampled: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    # [max_num_reqs]
    last_sampled: torch.Tensor,
    # [max_num_reqs]
    next_prefill_tokens: torch.Tensor,
    max_num_reqs,
) -> torch.Tensor:
    num_reqs = input_batch.num_reqs
    _prepare_eagle_inputs_kernel[(num_reqs,)](
        last_token_indices,
        current_draft_step,
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        input_batch.input_ids,
        input_batch.positions,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_batch.query_start_loc,
        input_batch.seq_lens,
        max_num_reqs,
        BLOCK_SIZE=1024,
    )
    return last_token_indices


@triton.jit
def _prepare_eagle_decode_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    target_seq_lens_ptr,
    num_rejected_ptr,
    input_ids_ptr,
    positions_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_model_len,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_idx == num_reqs:
        # Compute query_start_loc. Pad it with the last query_start_loc
        # for CUDA graphs.
        for i in range(0, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            q = tl.where(block < num_reqs, block, num_reqs)
            mask = block < max_num_reqs + 1
            tl.store(query_start_loc_ptr + block, q, mask=mask)
        # Pad seq_lens for CUDA graphs.
        for i in range(req_idx, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    # draft token -> input id.
    draft_token = tl.load(draft_tokens_ptr + req_idx * draft_tokens_stride)
    tl.store(input_ids_ptr + req_idx, draft_token)

    # Compute position and seq_lens.
    # NOTE(woosuk): To prevent out-of-range access, we clamp these values
    # if they reach the max model length.
    position = tl.load(positions_ptr + req_idx)
    position = tl.minimum(position + 1, max_model_len - 1)
    tl.store(positions_ptr + req_idx, position)

    target_seq_len = tl.load(target_seq_lens_ptr + req_idx)
    num_rejected = tl.load(num_rejected_ptr + req_idx)
    seq_len = target_seq_len - num_rejected
    seq_len = tl.minimum(seq_len + 1, max_model_len)
    tl.store(seq_lens_ptr + req_idx, seq_len)


def prepare_eagle_decode(
    draft_tokens: torch.Tensor,
    target_seq_lens: torch.Tensor,
    num_rejected: torch.Tensor,
    input_buffers: InputBuffers,
    max_model_len: int,
    max_num_reqs: int,
):
    num_reqs = draft_tokens.shape[0]
    _prepare_eagle_decode_kernel[(num_reqs + 1,)](
        draft_tokens,
        draft_tokens.stride(0),
        target_seq_lens,
        num_rejected,
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        max_model_len,
        max_num_reqs,
        BLOCK_SIZE=1024,
    )


@triton.jit
def _update_eagle_draft_inputs_kernel(
    output_draft_tokens_ptr,
    output_draft_tokens_stride,
    next_input_hidden_states_ptr,
    next_input_hidden_states_stride,
    input_ids_ptr,
    positions_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    current_draft_step_ptr,
    hidden_states_ptr,
    hidden_states_stride,
    hidden_size,
    max_model_len,
    num_speculative_steps,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)

    # Write the sampled draft token into self.draft_tokens[req_idx, step].
    draft_token = tl.load(draft_tokens_ptr + req_idx)
    step = tl.load(current_draft_step_ptr)
    tl.store(
        output_draft_tokens_ptr + req_idx * output_draft_tokens_stride + step,
        draft_token,
    )

    if step >= num_speculative_steps - 1:
        # This is the final step. Skip updating draft forward inputs.
        return

    # Write the sampled draft token into the input ids tensor for the next
    # forward pass.
    tl.store(input_ids_ptr + req_idx, draft_token)

    # Copy hidden states into the input hidden states tensor for the next
    # forward pass.
    for i in range(0, hidden_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < hidden_size
        hidden_states = tl.load(
            hidden_states_ptr + req_idx * hidden_states_stride + block,
            mask=mask,
        )
        tl.store(
            next_input_hidden_states_ptr
            + req_idx * next_input_hidden_states_stride
            + block,
            hidden_states,
            mask=mask,
        )

    # Increment position and seq_lens.
    # NOTE(woosuk): To prevent out-of-range access, we clamp these values
    # if they reach the max model length.
    position = tl.load(positions_ptr + req_idx)
    position = tl.minimum(position + 1, max_model_len - 1)
    tl.store(positions_ptr + req_idx, position)

    seq_len = tl.load(seq_lens_ptr + req_idx)
    seq_len = tl.where(seq_len > 0, tl.minimum(seq_len + 1, max_model_len), seq_len)
    tl.store(seq_lens_ptr + req_idx, seq_len)


def update_eagle_draft_inputs(
    draft_tokens: torch.Tensor,
    current_draft_step: torch.Tensor,
    hidden_states: torch.Tensor,
    output_draft_tokens: torch.Tensor,
    next_input_hidden_states: torch.Tensor,
    input_buffers: InputBuffers,
    num_reqs: int,
    max_model_len: int,
    num_speculative_steps: int,
):
    _, hidden_size = hidden_states.shape
    _update_eagle_draft_inputs_kernel[(num_reqs,)](
        output_draft_tokens,
        output_draft_tokens.stride(0),
        next_input_hidden_states,
        next_input_hidden_states.stride(0),
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.seq_lens,
        draft_tokens,
        current_draft_step,
        hidden_states,
        hidden_states.stride(0),
        hidden_size,
        max_model_len,
        num_speculative_steps,
        BLOCK_SIZE=1024,
    )


# Prompt-lookup drafts beside MTP (opt-in: VLLM_SM70_MTP_PROMPT_LOOKUP=1).
from vllm.v1.worker.gpu.spec_decode import (  # noqa: E402
    mtp_prompt_lookup as _mtp_prompt_lookup,
)

_mtp_prompt_lookup.install(EagleSpeculator)

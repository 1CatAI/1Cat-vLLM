# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
NOTE: Coding style guide for this file:
This model runner is shared by all models: text and multimodal, generative
and embedding, public and private. As a result, this file must only contain
code that is common to every model. Model-specific behavior belongs in the
appropriate model-specific files.

In other words:
* Be paranoid about changing this file. It should remain stable.
* Be even more paranoid about adding new lines. It should remain minimal.

Even for shared features (for example, different parallelism modes), keep the
complexity out of this path. The less common the feature, the more it should be
hidden. Prefer utility functions defined elsewhere and call them from here,
instead of embedding feature-specific logic directly.
"""

import contextlib
import functools
import gc
import time
from collections.abc import Iterator
from copy import deepcopy
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from vllm.compilation.counter import compilation_counter
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pp_group,
    get_tp_group,
    graph_capture,
    prepare_communication_buffer_for_model,
)
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.lora.layers import LoRAMapping
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.offloader import (
    create_offloader,
    get_offloader,
    set_offloader,
)
from vllm.model_executor.warmup.plan import run_warmup_tasks, warmup_boolean
from vllm.model_executor.warmup.sm70_runtime import (
    auxiliary_warmup_enabled,
    speculator_warmup_tasks,
    warmup_v2_convolution,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import (
    MultiModalBudget,
    get_dummy_encoder_profile_inputs,
)
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_utils import (
    DeviceMemoryProfiler,
    format_gib,
    loaded_cuda_model_storage,
    reclaim_cpu_allocator_pages,
)
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.spec_decode.profiling import create_step_profiler
from vllm.v1.worker.cp_utils import check_attention_cp_compatibility
from vllm.v1.worker.gpu.async_utils import AsyncOutput, AsyncPoolingOutput
from vllm.v1.worker.gpu.attn_utils import (
    VmmKVCacheState,
    build_slot_mappings_by_layer,
    expand_kv_cache_vmm,
    get_kv_cache_spec,
    init_attn_backend,
    init_kv_cache,
    rollback_kv_cache_vmm,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import (
    async_copy_to_gpu,
    set_default_max_concurrency,
)
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    get_explicit_cudagraph_memory_reserve,
    get_uniform_decode_token_count,
)
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    get_num_sampled_and_rejected,
    post_update,
    post_update_num_computed_tokens,
    prepare_batch_inputs_fused,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
)
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)
from vllm.v1.worker.gpu.lora_utils import LoraState
from vllm.v1.worker.gpu.mamba_align import run_mamba_align_precopy
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner
from vllm.v1.worker.gpu.pp_utils import PPHandler, scatter_draft_tokens
from vllm.v1.worker.gpu.prefill_overlap import (
    HALF_BUILDER_IDS,
    NUM_METADATA_BUILDERS,
    PrefillOverlap,
    token_range_batch,
    token_range_model_inputs,
    token_range_requests,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.shutdown import free_before_shutdown
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    set_eagle3_aux_hidden_state_layers,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.sm70_greedy_verify import (
    greedy_capability,
    greedy_verify,
    maybe_sample_greedy,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.target_sampling import ComputedTargetLogits
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.utils import KVBlockZeroer, clear_layer_kv_caches

logger = init_logger(__name__)


def _detach_model_runtime_state(model: nn.Module) -> None:
    """Drop layer KV views and compilation hooks that can pin a model."""
    clear_layer_kv_caches(model.modules())

    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    for module in model.modules():
        if isinstance(module, TorchCompileWithNoGuardsWrapper):
            module.cleanup()


_MAX_EXEC_META_GRAPHS = 32


class _Sm70GreedyVerifyGraphEntry:
    __slots__ = (
        "graph",
        "out_sampled",
        "out_num_sampled",
        "ring_sampled",
        "ring_num_sampled",
        "ring_idx",
        "hidden_ptr",
        "input_ids_ptr",
        "cu_ptr",
        "rows_per_req",
        "has_cpp_copy_out",
    )

    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        out_sampled: torch.Tensor,
        out_num_sampled: torch.Tensor,
        hidden_ptr: int,
        input_ids_ptr: int,
        cu_ptr: int,
        rows_per_req: int,
    ) -> None:
        self.graph = graph
        self.out_sampled = out_sampled
        self.out_num_sampled = out_num_sampled
        self.ring_sampled = [torch.empty_like(out_sampled) for _ in range(4)]
        self.ring_num_sampled = [torch.empty_like(out_num_sampled) for _ in range(4)]
        self.ring_idx = 0
        self.hidden_ptr = hidden_ptr
        self.input_ids_ptr = input_ids_ptr
        self.cu_ptr = cu_ptr
        self.rows_per_req = rows_per_req
        self.has_cpp_copy_out = hasattr(torch.ops._C, "sm70_sampler_graph_copy_out")


def _would_align_skip_precopy(
    model_state: Any,
    input_batch: InputBatch,
    mamba_block_size: int,
) -> bool:
    """Read-only check matching MambaHybridModelState._compute_align_skip_flags."""
    if model_state._pp_size != 1 or input_batch.is_dummy_batch or mamba_block_size <= 0:
        return False
    num_reqs = input_batch.num_reqs
    idx_np = input_batch.idx_mapping_np
    if not bool(model_state._mamba_bounds_valid[idx_np[:num_reqs]].all()):
        return False
    use_async = model_state._use_async_scheduling
    for b in range(num_reqs):
        r = int(idx_np[b])
        qlen = int(input_batch.num_scheduled_tokens[b])
        np_comp = int(input_batch.num_computed_tokens_np[b])
        lag = int(model_state._last_scheduled_draft[r]) if use_async else 0
        low_before = max(int(model_state._mamba_min_computed[r]), np_comp - lag)
        high_before = min(int(model_state._mamba_max_computed[r]), np_comp)
        if low_before < 0 or low_before > high_before:
            return False
        if model_state._mamba_needs_seed_np[r]:
            src_min = (low_before + mamba_block_size - 1) // mamba_block_size - 1
            src_max = (high_before + mamba_block_size - 1) // mamba_block_size - 1
        else:
            src_min = int(model_state._mamba_col_min[r])
            src_max = int(model_state._mamba_col_max[r])
        dst_min = (low_before + qlen + mamba_block_size - 1) // mamba_block_size - 1
        dst_max = (high_before + qlen + mamba_block_size - 1) // mamba_block_size - 1
        row_skip_precopy = src_max < 0 or (
            src_min == src_max == dst_min == dst_max
            and not (qlen == 1 and model_state._mamba_could_have_multi_accepted[r])
        )
        if not row_skip_precopy:
            return False
    return True


class GPUModelRunner(LoRAModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config
        set_default_max_concurrency(vllm_config.max_concurrent_batches)

        self.device = device
        self._sm70_greedy_capability = greedy_capability(
            device, self.lora_config is not None
        )
        self._auxiliary_warmup_enabled = auxiliary_warmup_enabled(vllm_config)
        from vllm.v1.worker.mixed_prefill import MixedPrefillTimer

        self.mixed_prefill_timer = MixedPrefillTimer()
        self.dtype = self.model_config.dtype
        self.kv_cache_dtype = self.dtype
        if self.cache_config.cache_dtype != "auto":
            # Quantized KV cache.
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        self.vocab_size = self.model_config.get_vocab_size()
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.is_encoder_decoder = self.model_config.is_encoder_decoder

        self.use_async_scheduling = self.scheduler_config.async_scheduling
        self.output_copy_stream = torch.cuda.Stream(self.device)

        # Pipeline parallelism.
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank
        self._step_profiler = create_step_profiler(
            vllm_config,
            device,
            role="runner_v2",
            logger=logger,
            is_last_pp_rank=self.is_last_pp_rank,
        )
        self.pp_handler: PPHandler | None = None

        # Persistent buffer for intermediate tensors (non-first PP ranks).
        self.intermediate_tensors: IntermediateTensors | None = None

        # Data parallelism.
        self.dp_size = self.parallel_config.data_parallel_size
        self.dp_rank = self.parallel_config.data_parallel_rank

        # Decode context parallelism.
        self.dcp_size = self.parallel_config.decode_context_parallel_size
        self.use_dcp = self.dcp_size > 1
        self.dcp_rank = get_dcp_group().rank_in_group if self.use_dcp else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size

        # Multimodal
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.mm_registry.supports_multimodal_inputs(
            self.model_config
        )
        self.encoder_cache = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            self.encoder_cache = EncoderCache()

        # Speculative decoding.
        self.speculator = None
        self.num_speculative_steps = 0
        self.use_aux_hidden_state_outputs = False
        if self.speculative_config is not None:
            self.num_speculative_steps = self.speculative_config.num_speculative_tokens

            if self.is_last_pp_rank:
                self.speculator = init_speculator(self.vllm_config, self.device)

            if self.speculative_config.method in ("eagle3", "dflash", "dspark"):
                # EAGLE3 and DFlash may require auxiliary target hidden states.
                self.use_aux_hidden_state_outputs = True
                if self.use_pp and self.speculative_config.method == "eagle3":
                    raise ValueError(
                        f"{self.speculative_config.method} with pipeline parallel "
                        "is not supported."
                    )

        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(self.device)
        self.uniform_decode_query_len = 1 + self.num_speculative_steps

        # Pooling models.
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.pooling_runner: PoolingRunner | None = None

        # General request states.
        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            num_speculative_steps=self.num_speculative_steps,
            vocab_size=self.vocab_size,
            device=self.device,
        )
        if self.speculator is not None and hasattr(self.speculator, "set_req_states"):
            self.speculator.set_req_states(self.req_states)
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=self.device,
        )
        if self.use_pp:
            self.pp_handler = PPHandler(
                max_num_reqs=self.max_num_reqs,
                num_speculative_steps=self.num_speculative_steps,
                device=self.device,
            )
        # Prefix-anchored SWA: persistent GPU buffer for per-request prompt
        # lengths (stable device address across steps).
        self.prefix_anchor_lens_buffer: torch.Tensor | None = None
        if (
            getattr(
                self.vllm_config.attention_config,
                "prefix_anchored_decode_window",
                None,
            )
            is not None
        ):
            self.prefix_anchor_lens_buffer = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )

        self.sampler: Sampler | None = None
        self.rejection_sampler: RejectionSampler | None = None
        self.prompt_logprobs_worker: PromptLogprobsWorker | None = None
        self.structured_outputs_worker: StructuredOutputsWorker | None = None
        if self.is_last_pp_rank and not self.is_pooling_model:
            # Initialize sampling-related workers.
            # These components are only set up on the last PP rank and
            # for generative (non-pooling) models.
            self.sampler = Sampler(
                max_num_reqs=self.max_num_reqs,
                vocab_size=self.vocab_size,
                device=self.device,
                req_states=self.req_states,
                logprobs_mode=self.model_config.logprobs_mode,
                num_speculative_tokens=self.num_speculative_steps + 1,
                use_fp64_gumbel=self.model_config.use_fp64_gumbel,
            )
            if self.speculator is not None and hasattr(
                self.speculator, "set_penalties_state"
            ):
                self.speculator.set_penalties_state(self.sampler.penalties_state)
            if self.speculative_config is not None:
                self.rejection_sampler = RejectionSampler(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                )
            self.prompt_logprobs_worker = PromptLogprobsWorker(self.max_num_reqs)
            self.structured_outputs_worker = StructuredOutputsWorker(
                max_num_logits=self.max_num_reqs * (self.num_speculative_steps + 1),
                vocab_size=self.vocab_size,
                device=self.device,
            )

        # For CUDA graphs, and will init cudagraph_manager after init_attn_backend.
        self.decode_query_len = self.num_speculative_steps + 1
        self.cudagraph_manager: ModelCudaGraphManager | None = None
        # LoRA-related workers.
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None
        self._ple_offload_connector: Any | None = None
        self._ple_draft_ring: Any | None = None
        self._sm70_v2_mtp_profile_pending: dict[str, Any] | None = None
        self._block_tables_dirty: bool = True
        self._active_prompt_logprobs_req_ids: set[str] = set()
        self._active_penalty_req_ids: set[str] = set()
        self._req_greedy_fastpath_ok = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._non_greedy_fastpath_req_ids: set[str] = set()
        self._uniform_input_meta_cache: dict[
            tuple[int, int, int, bool],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray],
        ] = {}
        self._exec_meta_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph | None] = {}
        self._exec_meta_graph_warmed: set[tuple[Any, ...]] = set()
        self._exec_meta_graph_pool: Any = None
        self._exec_meta_has_smallq: bool | None = None
        # Fixed-address device mirrors for rotating UvaBackedTensor inputs read
        # by _exec_meta_graphs so block allocations and new requests never
        # invalidate graph pointers or trigger on-the-fly recaptures.
        self._exec_meta_prefill_len_gpu: torch.Tensor | None = (
            torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device)
            if self.device.type == "cuda"
            else None
        )
        self._exec_meta_num_blocks_gpu: torch.Tensor | None = None
        self._exec_meta_rope_delta_gpu: torch.Tensor | None = None
        self._sm70_greedy_verify_graphs: dict[int, _Sm70GreedyVerifyGraphEntry] = {}
        self._sm70_greedy_verify_pool: Any = None
        self._gc_frozen: bool = False

        # Expert parallelism load balancer.
        self.eplb = EPLBController(self.parallel_config, self.device)
        self.prefill_overlap = (
            PrefillOverlap(self.vllm_config, self.device)
            if self.vllm_config.kernel_config.tp_prefill_overlap_min_tokens > 0
            else None
        )

        set_offloader(create_offloader(self.vllm_config.offload_config))

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        self.req_states.max_model_len = max_model_len

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            # Do not rely on pooling_runner here, since this information is needed
            # on the first PP rank, while pooling_runner is only initialized
            # on the last PP rank.
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def _setup_ple_offload(self, ipc_addr: str) -> None:
        """Attach the shared CPU PLE worker to address-stable MRV2 inputs."""
        from vllm.model_executor.layers.ple_offload_layer import PleOffloadLayer
        from vllm.v1.ple_offload.connector import PleOffloadConnector

        if not any(
            isinstance(module, PleOffloadLayer) for module in self.model.modules()
        ):
            # PLE layers sit on the first pipeline stage. Later stages have
            # nothing to connect and must not register: the worker expects
            # exactly one registration per stage-0 rank.
            logger.info("PleOffload: no PleOffloadLayer on this rank, no connector")
            return

        query_start_loc_source = getattr(self.model_state, "ple_query_start_loc", None)
        ngram_context_source = getattr(self.model_state, "ngram_context", None)
        if not isinstance(query_start_loc_source, torch.Tensor):
            raise RuntimeError("PLE offload requires a query_start_loc source")
        if not isinstance(ngram_context_source, torch.Tensor):
            raise RuntimeError("PLE offload requires an ngram_context source")
        if self.prefill_overlap is not None:
            raise ValueError(
                "kernel_config.tp_prefill_overlap_min_tokens cannot split the "
                "PLE offload connector's per-batch rows."
            )
        self._ple_offload_connector = PleOffloadConnector(
            self.vllm_config,
            self.model,
            self.device,
            ipc_addr,
            input_ids_source=self.input_buffers.input_ids,
            query_start_loc_source=query_start_loc_source,
            ngram_context_source=ngram_context_source,
        )
        if (
            self._ple_offload_connector.early_prefill
            and type(self.model_state).ple_cpu_inputs is ModelState.ple_cpu_inputs
        ):
            raise RuntimeError(
                "kernel_config.ple_prefill_early_request needs a model state "
                "that builds host PLE inputs (ple_cpu_inputs)"
            )
        ring = self._ple_offload_connector.draft_ring
        speculator = self.speculator
        if (
            ring is not None
            and speculator is not None
            and hasattr(speculator, "draft_step_listener")
        ):
            # Set before graph capture so every draft graph publishes.
            speculator.draft_step_listener = ring.publish_draft_step
            self._ple_draft_ring = ring

    def load_model(self, load_dummy_weights: bool = False, *args, **kwargs) -> None:
        time_before_load = time.perf_counter()
        if load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info("Loading model from scratch...")

            self.model = model_loader.load_model(
                vllm_config=self.vllm_config, model_config=self.vllm_config.model_config
            )
            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model, self.vllm_config, self.device
                )
            if self.prefill_overlap is not None:
                self.prefill_overlap.check_model(self.model)

            if self.use_aux_hidden_state_outputs:
                assert self.speculative_config is not None
                set_eagle3_aux_hidden_state_layers(self.model, self.speculative_config)
            if self.speculator is not None:
                # Checkpoint conversion can leave cycles holding replaced tensor
                # banks. Reclaim them before allocating the independent draft.
                allocated_before = torch.accelerator.memory_allocated()
                gc.collect()
                torch.accelerator.empty_cache()
                if self.vllm_config.kernel_config.qsa_host_kv_active:
                    before, after = reclaim_cpu_allocator_pages()
                    logger.info(
                        "Checkpoint CPU allocator RSS: %d -> %d bytes", before, after
                    )
                logger.info(
                    "Target loading cleanup: allocated %d -> %d bytes, "
                    "reserved %d bytes",
                    allocated_before,
                    torch.accelerator.memory_allocated(),
                    torch.accelerator.memory_reserved(),
                )
                logger.debug(
                    "Target CUDA storage before speculative loading: %s",
                    loaded_cuda_model_storage({"target": self.model}),
                )
                self.speculator.load_model(self.model)
                if self.vllm_config.kernel_config.qsa_host_kv_active:
                    before, after = reclaim_cpu_allocator_pages()
                    logger.info(
                        "Draft checkpoint CPU allocator RSS: %d -> %d bytes",
                        before,
                        after,
                    )
                eplb_models_added = self.eplb.maybe_register_speculator(
                    self.speculator, self.speculative_config, load_dummy_weights
                )
        time_after_load = time.perf_counter()
        # Pinned expert staging is only needed while converting checkpoints.
        from vllm.model_executor.layers.quantization.gguf_turbomind_moe import (
            release_staging_pool,
        )

        released = release_staging_pool()
        if released:
            logger.info("Released %.2f GiB of pinned loading staging", released / 2**30)

        self.model_memory_usage = m.consumed_memory
        logger.info(
            "Model loading took %s GiB and %.6f seconds",
            format_gib(m.consumed_memory),
            time_after_load - time_before_load,
        )

        if not load_dummy_weights:
            prepare_communication_buffer_for_model(self.model)
            if (
                self.speculator is not None
                and getattr(self.speculator, "model", None) is not None
            ):
                prepare_communication_buffer_for_model(self.speculator.model)

        # Initialize the components that require the model.
        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )
        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model)
        eplb_models_added |= self.eplb.maybe_register_model(
            self.model,
            self.model_config,
            load_dummy_weights,
        )
        self.eplb.maybe_start_async_loop(eplb_models_added)

        if not self.is_first_pp_rank:
            # For non-first PP ranks, create intermediate tensors sized
            # for the max capture size so they can be sliced per batch.
            # Save as persistent member so runtime can copy received data
            # into the same addresses that the CUDA graphs captured.
            self.intermediate_tensors = self.model.make_empty_intermediate_tensors(
                batch_size=self.max_num_tokens,
                dtype=self.model_config.dtype,
                device=self.device,
            )

        get_offloader().post_init()

    def get_model(self) -> nn.Module:
        return self.model

    def reload_weights(self, *args, **kwargs) -> None:
        # TODO(Wentao): Use full version instead of import when fully migrated to v2
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as GPUModelRunnerV1

        GPUModelRunnerV1.reload_weights(self, *args, **kwargs)  # type: ignore[arg-type]
        self.reset_encoder_cache()
        self.reset_mm_cache()

    def update_config(self, *args, **kwargs) -> None:
        # TODO(Wentao): Use full version instead of import when fully migrated to v2
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as GPUModelRunnerV1

        GPUModelRunnerV1.update_config(self, *args, **kwargs)  # type: ignore[arg-type]

        # v2 reads config via self.vllm_config (e.g. in load_model), so keep it
        # in sync with the attributes the v1 helper just replaced.
        self.vllm_config.model_config = self.model_config
        self.vllm_config.load_config = self.load_config

    @functools.cached_property
    def main_stream(self) -> torch.cuda.Stream:
        # Cache the default CUDA stream to avoid lookup overhead.
        return torch.cuda.current_stream(self.device)

    def get_kv_cache_spec(self):
        return get_kv_cache_spec(self.vllm_config)

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config

        block_table_max_model_len = self.max_model_len
        if self.is_encoder_decoder:
            # Cross-attention block tables need to index encoder tokens
            # (e.g., Whisper ~1500), which can exceed decoder max_model_len.
            block_table_max_model_len = max(
                block_table_max_model_len,
                getattr(self.model_config.hf_config, "max_source_positions", 0),
            )

        block_sizes = []
        max_num_blocks_per_group = []
        slot_mapping_enabled = []
        dcp_sharded = []
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            group_spec = kv_cache_group.kv_cache_spec
            spec = group_spec
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                specs = tuple(group_spec.kv_cache_specs.values())
                assert specs
                is_circular = all(
                    isinstance(member, CircularBufferSpec) for member in specs
                )
                spec = specs[0]
            else:
                is_circular = isinstance(spec, CircularBufferSpec)
            block_sizes.append(group_spec.block_size)
            slot_mapping_enabled.append(not is_circular)
            dcp_sharded.append(group_spec.dcp_sharded)
            # Only sharded groups span multiple ranks. Replicated Mamba,
            # selector, and draft owners need the full global table width.
            max_num_blocks = (
                1
                if is_circular
                else cdiv(
                    block_table_max_model_len,
                    group_spec.global_block_size(self.dcp_size),
                )
            )
            # Align to a multiple of (128 / block_size) as required by some attention
            # backends such as TRTLLM (#39324)
            if not is_circular and group_spec.block_size <= 128:
                alignment = 128 // group_spec.block_size
                max_num_blocks = cdiv(max_num_blocks, alignment) * alignment
            # For Mamba/Hybrid Model, KVCaches need extra blocks for speculative tokens
            if isinstance(spec, MambaSpec):
                max_num_blocks = (
                    max_num_blocks if self.cache_config.enable_prefix_caching else 1
                ) + spec.num_speculative_blocks
            max_num_blocks_per_group.append(max_num_blocks)

        self.attn_groups, attn_cg_support, kernel_block_sizes = init_attn_backend(
            self.kv_cache_config,
            self.vllm_config,
            self.device,
            num_metadata_builders=(
                NUM_METADATA_BUILDERS if self.prefill_overlap is not None else 1
            ),
        )
        self._kernel_block_sizes = kernel_block_sizes
        self.block_tables = BlockTables(
            block_sizes=block_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            kernel_block_sizes=kernel_block_sizes,
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
            slot_mapping_enabled=slot_mapping_enabled,
            dcp_sharded=dcp_sharded,
        )
        if self.device.type == "cuda":
            self._exec_meta_num_blocks_gpu = torch.zeros(
                (self.block_tables.num_kv_cache_groups, self.max_num_reqs),
                dtype=torch.int32,
                device=self.device,
            )
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config, self.kv_cache_config
        )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            attn_cg_support.min_cg_support,
            attn_cg_support.min_cg_attn_backend,
            self.uniform_decode_query_len,
            self.parallel_config.tensor_parallel_size,
            self.kv_cache_config,
            self.max_num_reqs,
        )
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=self.decode_query_len,
            requires_exact_prefill_rows=self.model_state.requires_exact_prefill_rows,
        )
        check_attention_cp_compatibility(self.vllm_config)
        if isinstance(self.speculator, DraftModelSpeculator):
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
            )
            # DFlash sizes its graph mode from the selected draft attention
            # backend, which is available only after set_attn().
            self.speculator.init_cudagraph_manager(cudagraph_mode)
        elif self.speculator is not None:
            # Preserve the existing Eagle initialization order.
            self.speculator.init_cudagraph_manager(
                cudagraph_mode,
                capture_context=(
                    self.cudagraph_manager.get_capture_context()
                    if cudagraph_mode
                    else None
                ),
            )
            # HACK(woosuk)
            self.speculator.set_attn(
                self.model_state, self.kv_cache_config, self.block_tables
            )

        self.kv_caches: list[torch.Tensor] = []
        vmm_state_out: list[VmmKVCacheState] = []
        kv_caches_dict = init_kv_cache(
            self.kv_caches,
            self.compilation_config.static_forward_context,
            self.kv_cache_config,
            self.attn_groups,
            self.device,
            self.cache_config.cache_dtype,
            kernel_block_sizes,
            self.vllm_config,
            vmm_state_out=vmm_state_out,
        )
        self._vmm_kv_state: VmmKVCacheState | None = (
            vmm_state_out[0] if vmm_state_out else None
        )
        # Only QSA/host-backed KV backends consume _block_tables_cpu; skipping
        # the per-step CPU gather + full-row zeroing avoids megabytes of wasted
        # host memset on every decode step for all other models.
        self._has_host_backed_kv = any(
            t.host_backed for t in self.kv_cache_config.kv_cache_tensors
        )
        self._needs_cpu_block_tables = self._has_host_backed_kv or any(
            "QSA" in str(g.backend.get_name()).upper()
            for groups in self.attn_groups
            for g in groups
        )
        # Speculators with independent draft attention groups (DFlash/DFlash2)
        # own and build metadata for their draft KV layers inside propose();
        # exclude those duplicate draft-only groups from target prepare_attn.
        draft_only_layers = (
            set(getattr(self.speculator, "draft_attn_layer_names", ()) or ())
            if self.speculator is not None
            and getattr(self.speculator, "uses_independent_draft_attn_groups", False)
            else set()
        )
        if draft_only_layers:
            self._target_attn_groups = [
                [
                    g
                    for g in groups
                    if not (g.layer_names and set(g.layer_names) <= draft_only_layers)
                ]
                for groups in self.attn_groups
            ]
        else:
            self._target_attn_groups = self.attn_groups
        self._speculator_uses_target_attn_meta = bool(
            self.speculator is not None
            and not getattr(
                self.speculator, "uses_independent_draft_attn_groups", False
            )
        )
        self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)

    def max_extensible_kv_cache_extra_blocks(self, reclaimable_bytes: int) -> int:
        """Compute max extra KV blocks fitting within ``reclaimable_bytes``."""
        vmm_state = getattr(self, "_vmm_kv_state", None)
        if vmm_state is None or reclaimable_bytes <= 0:
            return 0
        total_bpb = sum(vmm_state.bytes_per_block)
        if total_bpb <= 0:
            return 0
        hi = reclaimable_bytes // total_bpb
        if hi <= 0:
            return 0

        def _fits(extra: int) -> bool:
            needed = 0
            for (idx, buf), bpb in zip(vmm_state.buffers, vmm_state.bytes_per_block):
                new_bytes = vmm_state.kv_cache_config.kv_cache_tensors[idx].size + (
                    extra * bpb
                )
                if not buf.can_fit(new_bytes):
                    return False
                needed += buf.extra_physical_bytes_for(new_bytes)
                if needed > reclaimable_bytes:
                    return False
            return True

        lo = 0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _fits(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def expand_extensible_kv_cache(self, extra_blocks: int) -> bool:
        """Expand VMM-backed KV caches in place (zero CUDA graph recapture)."""
        vmm_state = getattr(self, "_vmm_kv_state", None)
        if vmm_state is None or extra_blocks <= 0:
            return False
        try:
            expand_kv_cache_vmm(
                vmm_state=vmm_state,
                extra_blocks=extra_blocks,
                runner_kv_caches=self.kv_caches,
                forward_context=self.compilation_config.static_forward_context,
                attn_groups=self.attn_groups,
                cache_dtype=self.cache_config.cache_dtype,
                kernel_block_sizes=self._kernel_block_sizes,
            )
            self.cache_config.num_gpu_blocks = vmm_state.kv_cache_config.num_blocks
            if hasattr(self, "_kv_block_zeroer"):
                self._init_kv_zero_meta()
            return True
        except Exception as exc:
            logger.warning(
                "VMM KV cache expansion by +%d blocks failed; keeping initial "
                "allocation: %s",
                extra_blocks,
                exc,
            )
            return False

    def rollback_extensible_kv_cache(self) -> None:
        vmm_state = getattr(self, "_vmm_kv_state", None)
        if vmm_state is None:
            return
        rollback_kv_cache_vmm(
            vmm_state=vmm_state,
            runner_kv_caches=self.kv_caches,
            forward_context=self.compilation_config.static_forward_context,
            attn_groups=self.attn_groups,
            cache_dtype=self.cache_config.cache_dtype,
            kernel_block_sizes=self._kernel_block_sizes,
        )
        self.cache_config.num_gpu_blocks = vmm_state.kv_cache_config.num_blocks
        if hasattr(self, "_kv_block_zeroer"):
            self._init_kv_zero_meta()

    def _init_kv_zero_meta(self) -> None:
        """Precompute metadata used to clear newly allocated cache blocks."""
        self._kv_block_zeroer = KVBlockZeroer(
            self.device, pin_memory=is_pin_memory_available()
        )
        self._kv_block_zeroer.init_meta(
            attn_groups_iter=(group for groups in self.attn_groups for group in groups),
            kernel_block_sizes=self._kernel_block_sizes,
            cache_dtype=self.cache_config.cache_dtype,
            runner_only_attn_layers=set(),
            static_forward_context=self.compilation_config.static_forward_context,
            host_backed_layers={
                name
                for tensor in self.kv_cache_config.kv_cache_tensors
                if tensor.host_backed
                for name in tensor.shared_by
            },
        )

    def _zero_block_ids(self, block_ids: list[int]) -> None:
        """Clear cache blocks before their first use after allocation."""
        if hasattr(self, "_kv_block_zeroer"):
            self._kv_block_zeroer.zero_block_ids(block_ids)

    def _warmup_sm70_aux_kernels(self) -> None:
        """Compatibility hook preserving the independent convolution warmup."""
        warmup_v2_convolution(
            self.compilation_config.static_forward_context,
            logger,
            enabled=self._auxiliary_warmup_enabled,
        )
        if not self._auxiliary_warmup_enabled:
            return
        tasks = []
        if hasattr(self, "_kv_block_zeroer"):
            tasks.append(
                warmup_boolean("zero_kv_blocks", self._kv_block_zeroer.warmup_kernel)
            )
        tasks.extend(speculator_warmup_tasks(self.speculator, self._dummy_run))
        warmed = run_warmup_tasks(tasks)
        if warmed:
            logger.info_once("SM70 V2 auxiliary kernel warmup finished: %s", warmed)

    @torch.inference_mode()
    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        skip_eplb: bool = False,
        is_profile: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if skip_attn and not is_profile:
            raise ValueError(
                "skip_attn must only be True for initial memory profiling."
            )

        # Create a dummy scheduler output.
        num_reqs = min(num_tokens, self.max_num_reqs)
        if uniform_decode:
            # HACK(lucas): for now since the worker is shared between MRV1 and MRV2,
            # and for spec-decode with MTP we want to make sure the dummy runs use
            # 1+num_speculative_tokens we use max here, this will likely be eventually
            # changed in the worker: https://github.com/vllm-project/vllm/pull/35243
            num_tokens = max(num_tokens, self.decode_query_len)
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
        num_tokens_per_request = [num_tokens // num_reqs] * num_reqs
        num_tokens_per_request[-1] += num_tokens % num_reqs

        assert sum(num_tokens_per_request) == num_tokens
        num_scheduled_tokens = {
            f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
        }
        dummy_scheduler_output = SchedulerOutput.make_empty()
        dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
        dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens

        # Disable any use of KVConnector for dummy runs.
        self.kv_connector.set_disabled(True)

        # Get the intermediate tensors for the dummy run.
        intermediate_tensors = None
        if not self.is_first_pp_rank:
            assert self.intermediate_tensors is not None
            intermediate_tensors = self.intermediate_tensors[:num_tokens]

        # Execute the model.
        try:
            self.execute_model(
                dummy_scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                is_profile=is_profile,
            )
        finally:
            self.kv_connector.set_disabled(False)

        # Non-last PP ranks don't produce output for sampling.
        if not self.is_last_pp_rank:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        self.execute_model_state = None

        # dummy run the eagle speculator's propose to ensure DP/EP sync.
        if self.speculator is not None:
            assert self.sampler is not None
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
            if self.speculator.supports_mm_inputs:
                mm_inputs = (
                    [],
                    torch.zeros(
                        input_batch.num_tokens,
                        dtype=torch.bool,
                        device=self.device,
                    ),
                )

            # Let the target override the hidden state fed to the drafter
            # (e.g. DeepSeek V4 MTP needs the pre-hc_head residual). The
            # target returns a persistent buffer sized at max_num_batched_tokens;
            # slice to the active token count that propose() expects.
            spec_hidden_states = hidden_states
            if hasattr(self.model, "get_mtp_target_hidden_states"):
                pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()
                if pre_hc_hidden_states is not None:
                    spec_hidden_states = pre_hc_hidden_states[: hidden_states.shape[0]]  # type: ignore[union-attr]
            self.speculator.propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings_by_layer,
                last_hidden_states=spec_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=torch.ones(
                    input_batch.num_reqs, dtype=torch.int32, device=self.device
                ),
                num_rejected=torch.zeros(
                    input_batch.num_reqs, dtype=torch.int32, device=self.device
                ),
                last_sampled=self.req_states.last_sampled_tokens,
                next_prefill_tokens=self.req_states.next_prefill_tokens,
                temperature=self.sampler.sampling_states.temperature.gpu,
                seeds=self.sampler.sampling_states.seeds.gpu,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
            )

        assert hidden_states is not None  # Last PP rank always has hidden_states
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        return hidden_states, sample_hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        dummy_input_batch = InputBatch.make_dummy(
            num_reqs, num_reqs, self.input_buffers
        )

        # NOTE(woosuk): During the initial memory profiling, the sampler may skip
        # top_k, top_p, and logprobs, using less GPU memory than what is possible
        # during actual execution.
        assert self.sampler is not None
        self.sampler(logits, dummy_input_batch)

    @torch.inference_mode()
    def _dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.pooling_runner is not None
        self.pooling_runner.dummy_pooler_run(hidden_states)

    @torch.inference_mode()
    def profile_run(self) -> None:
        self.profile_torch_peak = 0
        self.language_profile_peak_increase = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            mm_config = self.model_config.multimodal_config
            if mm_config is not None and not mm_config.skip_mm_profiling:
                mm_budget = MultiModalBudget(
                    self.vllm_config,
                    self.mm_registry,
                    enable_cache=False,
                )
                dummy_mm_inputs = get_dummy_encoder_profile_inputs(
                    self.mm_registry,
                    mm_budget,
                )
                self.model_state.encoder_runner.profile_encoder_cache(
                    dummy_mm_inputs, mm_budget
                )

        pre_lm_stats = torch.accelerator.memory_stats(self.device)
        pre_lm_peak = pre_lm_stats.get("allocated_bytes.all.peak", 0)
        pre_lm_alloc = pre_lm_stats.get("allocated_bytes.all.current", 0)
        torch.accelerator.reset_peak_memory_stats(self.device)

        hidden_states, sample_hidden_states = self._dummy_run(
            self.max_num_tokens, skip_attn=True, is_profile=True
        )

        # Only run sampler/pooler on last PP rank (non-last ranks return None).
        if self.is_last_pp_rank:
            assert sample_hidden_states is not None
            if self.pooling_runner is None:
                self._dummy_sampler_run(sample_hidden_states)
            else:
                self._dummy_pooler_run(hidden_states)

        torch.accelerator.synchronize()
        lm_peak = torch.accelerator.memory_stats(self.device).get(
            "allocated_bytes.all.peak", 0
        )
        self.language_profile_peak_increase = max(0, lm_peak - pre_lm_alloc)
        self.profile_torch_peak = max(pre_lm_peak, lm_peak)
        del hidden_states, sample_hidden_states
        self.reset_encoder_cache()
        gc.collect()

    def post_kv_cache_wake_up(self) -> None:
        self.block_tables.init_block_table_layout_tensors()
        self._block_tables_dirty = True
        self._exec_meta_graphs.clear()
        self._exec_meta_graph_warmed.clear()

    def reset_mm_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()

    def _get_num_input_tokens(self, num_scheduled_tokens: int) -> int:
        # SP is not supported yet.
        return num_scheduled_tokens

    def profile_cudagraph_memory(self) -> int:
        # NOTE(woosuk): It is TBD whether we keep this API or not.
        return get_explicit_cudagraph_memory_reserve(
            self.compilation_config.cudagraph_mode
        )

    def _check_graph_capture_headroom(self, free_bytes: int) -> None:
        """Fail before compiling capture graphs when the reserve is not free.

        Capture-time compilation, autotuning and graph pools run after the KV
        cache is allocated. With an explicit VLLM_V2_CUDAGRAPH_MEM_MIB reserve,
        report the ledger and stop here instead of at a late out-of-memory.
        """
        reserve = get_explicit_cudagraph_memory_reserve(
            self.compilation_config.cudagraph_mode
        )
        allocated = torch.accelerator.memory_allocated()
        reserved = torch.accelerator.memory_reserved()
        logger.info(
            "Graph capture headroom: driver_free=%.0f MiB reserve=%.0f MiB "
            "allocated=%.0f MiB reserved=%.0f MiB",
            free_bytes / 2**20,
            reserve / 2**20,
            allocated / 2**20,
            reserved / 2**20,
        )
        if reserve and free_bytes < reserve:
            raise RuntimeError(
                f"CUDA graph capture needs {reserve / 2**20:.0f} MiB "
                f"(VLLM_V2_CUDAGRAPH_MEM_MIB) but only {free_bytes / 2**20:.0f} "
                "MiB is free after KV allocation; reduce KV/state pools or "
                "weights before capture."
            )

    @torch.inference_mode()
    def capture_model(self) -> int:
        assert self.cudagraph_manager is not None
        if not self.cudagraph_manager.needs_capture():
            logger.warning(
                "Skipping CUDA graph capture. To turn on CUDA graph capture, "
                "ensure `cudagraph_mode` was not manually set to `NONE`"
            )
            return 0

        compilation_counter.num_gpu_runner_capture_triggers += 1

        start_time = time.perf_counter()
        gc.collect()
        torch.accelerator.empty_cache()
        start_free_gpu_memory = torch.cuda.mem_get_info()[0]
        self._check_graph_capture_headroom(start_free_gpu_memory)

        if self._ple_offload_connector is not None:
            self._ple_offload_connector.signal_dummy_outputs(self.max_num_tokens)
        prepare_decode_graph_model = getattr(
            self.model, "prepare_sm70_decode_graph_model", None
        )
        if prepare_decode_graph_model is not None:
            prepare_decode_graph_model()
        with self.maybe_setup_dummy_loras(self.lora_config):
            captured_attn_states = self.cudagraph_manager.capture(
                self.model,
                self.model_state,
                self.input_buffers,
                self.intermediate_tensors,
                self.block_tables,
                getattr(self, "_target_attn_groups", self.attn_groups),
                self.kv_cache_config,
                has_lora=self.lora_config is not None,
                use_aux_hidden_state_outputs=self.use_aux_hidden_state_outputs,
            )
            if self.speculator is not None:
                # Target warmup leaves eager allocator blocks outside its graph
                # pool. Release them before allocating the draft's separate
                # pool; captured tensors and live workspaces remain owned.
                torch.accelerator.synchronize()
                gc.collect()
                free_before = torch.cuda.mem_get_info()[0]
                torch.accelerator.empty_cache()
                logger.info(
                    "Draft graph capture allocator cleanup: freed=%d "
                    "driver_free=%d allocated=%d reserved=%d bytes",
                    torch.cuda.mem_get_info()[0] - free_before,
                    torch.cuda.mem_get_info()[0],
                    torch.accelerator.memory_allocated(),
                    torch.accelerator.memory_reserved(),
                )
                bind_target_cg = getattr(
                    self.speculator, "set_target_cudagraph_buffers", None
                )
                if bind_target_cg is not None:
                    bind_target_cg(
                        self.input_buffers.positions,
                        self.cudagraph_manager.hidden_states,
                        self.cudagraph_manager.aux_hidden_states,
                    )
                if isinstance(self.speculator, DraftModelSpeculator):
                    self.speculator.capture()
                else:
                    self.speculator.capture(captured_attn_states)
                capture_target_sampler = getattr(
                    self.speculator, "capture_target_sampler", None
                )
                if capture_target_sampler is not None and self.lora_config is None:
                    capture_target_sampler(self.model, self.rejection_sampler)
        if self._ple_offload_connector is not None:
            self._ple_offload_connector.release_outputs()
        self._capture_sm70_greedy_verify_graphs()
        self._capture_exec_meta_graphs()
        torch.accelerator.empty_cache()
        # Freeze long-lived startup objects (weights, modules, CUDA graphs,
        # Triton caches) so Python cyclic GC never scans them during decode.
        gc.collect()
        if hasattr(gc, "freeze"):
            gc.freeze()
            self._gc_frozen = True

        end_time = time.perf_counter()
        end_free_gpu_memory = torch.cuda.mem_get_info()[0]
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        # This usually takes 5~20 seconds.
        logger.info(
            "Graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    def _capture_sm70_greedy_verify_graphs(self) -> None:
        """Pre-capture SM70 T=0 greedy speculative verification CUDA graphs."""
        if (
            self.device.type != "cuda"
            or not self._sm70_greedy_capability
            or not self.is_last_pp_rank
            or self.is_pooling_model
            or self.num_speculative_steps <= 0
            or self.dp_size != 1
        ):
            return
        skip_reason: str | None = None
        if not self.vllm_config.kernel_config.sm70_greedy_verify:
            skip_reason = "sm70_greedy_verify disabled"
        elif self.rejection_sampler is None:
            skip_reason = "rejection_sampler is None"
        elif self.rejection_sampler.synthetic_conditional_rates is not None:
            skip_reason = "synthetic_conditional_rates enabled"
        elif not self.rejection_sampler.sampler.greedy_token_fastpath:
            skip_reason = "greedy_token_fastpath disabled"
        elif self.rejection_sampler.sampler.compute_nans:
            skip_reason = "compute_nans enabled"
        elif not hasattr(self.model, "get_top_tokens"):
            skip_reason = "model lacks get_top_tokens"
        elif (
            self.cudagraph_manager is None
            or self.cudagraph_manager.hidden_states is None
        ):
            skip_reason = "cudagraph_manager hidden_states unavailable"
        if skip_reason is not None:
            logger.info(
                "SM70 greedy verify CUDA graph capture skipped: %s.",
                skip_reason,
            )
            return
        lp = getattr(self.model, "logits_processor", None)
        if lp is not None:
            from vllm.diagnostics import diagnostic_channel

            diag_owner = getattr(lp, "_diagnostics", None)
            if diagnostic_channel(
                "top_token_margin", owner=diag_owner
            ).policy.can_save() or bool(
                diagnostic_channel("top1_sync", owner=diag_owner).policy.steps
            ):
                logger.info(
                    "SM70 greedy verify CUDA graph capture skipped: "
                    "diagnostics channel active."
                )
                return
        rows_per_req = self.num_speculative_steps + 1
        cg_mgr = self.cudagraph_manager
        if cg_mgr is None or cg_mgr.hidden_states is None:
            return
        max_hidden_rows = int(cg_mgr.hidden_states.shape[0])
        matching_reqs = [
            desc.num_reqs
            for desc in cg_mgr.graphs
            if desc.cg_mode == CUDAGraphMode.FULL
            and desc.num_reqs is not None
            and 1 <= desc.num_reqs <= 8
            and desc.uniform_token_count == rows_per_req
            and desc.num_tokens == desc.num_reqs * rows_per_req
            and desc.num_tokens <= min(max_hidden_rows, 64)
        ]
        if not matching_reqs:
            return
        # Cover every contiguous req count 1..max_req (including padded shapes
        # like C=5, C=7 that map onto larger target FULL graphs).
        max_req_cap = min(max(matching_reqs), self.max_num_reqs)
        req_counts = [
            r
            for r in range(max_req_cap, 0, -1)
            if r * rows_per_req <= min(max_hidden_rows, 64)
        ]
        if not req_counts:
            return

        tp_group = get_tp_group()
        tp_size = tp_group.world_size

        def _all_ranks_ok(ok: bool) -> bool:
            if tp_size <= 1:
                return ok
            with torch.inference_mode(False):
                flag = torch.tensor(int(ok), dtype=torch.int32)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
            return bool(flag.item())

        free_b, _ = torch.cuda.mem_get_info(self.device)
        idle_b = torch.accelerator.memory_reserved(
            self.device
        ) - torch.accelerator.memory_allocated(self.device)
        if not _all_ranks_ok(free_b + idle_b >= (64 << 20)):
            logger.info(
                "SM70 greedy verify CUDA graph capture skipped: low VRAM "
                "(free=%.0f MiB, idle=%.0f MiB).",
                free_b / (1 << 20),
                idle_b / (1 << 20),
            )
            return

        hidden_base = cg_mgr.hidden_states
        assert hidden_base is not None
        input_ids_base = self.input_buffers.input_ids
        cu_base = self.input_buffers.cu_num_logits
        # Warm up outside graph_capture so Triton kernels compile and any
        # unsupported path fails cleanly before collective buffer registration.
        warmup_ok = True
        try:
            for num_reqs in req_counts:
                rows = num_reqs * rows_per_req
                cu_vals = torch.arange(
                    0,
                    rows + 1,
                    rows_per_req,
                    dtype=cu_base.dtype,
                    device=self.device,
                )
                cu_base[: num_reqs + 1].copy_(cu_vals)
                target_ids = self.model.get_top_tokens(hidden_base[:rows]).view(-1)
                greedy_verify(
                    target_ids,
                    input_ids_base[:rows],
                    cu_base[: num_reqs + 1],
                    self.num_speculative_steps,
                )
            torch.accelerator.synchronize(self.device)
        except Exception as exc:
            logger.warning("SM70 greedy verify graph warmup skipped: %s", exc)
            warmup_ok = False
        finally:
            self.input_buffers.invalidate_packed_meta_cache()

        if not _all_ranks_ok(warmup_ok):
            return

        captured_entries: dict[int, _Sm70GreedyVerifyGraphEntry] = {}
        try:
            max_reqs_cap = req_counts[0]
            cu_vals = torch.arange(
                0,
                max_reqs_cap * rows_per_req + 1,
                rows_per_req,
                dtype=cu_base.dtype,
                device=self.device,
            )
            cu_base[: max_reqs_cap + 1].copy_(cu_vals)
            torch.accelerator.synchronize(self.device)
            with graph_capture(device=self.device) as gc_ctx:
                greedy_pool = torch.cuda.graph_pool_handle()
                self._sm70_greedy_verify_pool = greedy_pool
                for num_reqs in req_counts:
                    rows = num_reqs * rows_per_req
                    hidden_buf = hidden_base[:rows]
                    input_ids_buf = input_ids_base[:rows]
                    cu_buf = cu_base[: num_reqs + 1]
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=greedy_pool, stream=gc_ctx.stream):
                        target_ids = self.model.get_top_tokens(hidden_buf).view(-1)
                        g_sampled, g_num_sampled = greedy_verify(
                            target_ids,
                            input_ids_buf,
                            cu_buf,
                            self.num_speculative_steps,
                        )
                    captured_entries[num_reqs] = _Sm70GreedyVerifyGraphEntry(
                        graph=g,
                        out_sampled=g_sampled,
                        out_num_sampled=g_num_sampled,
                        hidden_ptr=int(hidden_buf.data_ptr()),
                        input_ids_ptr=int(input_ids_buf.data_ptr()),
                        cu_ptr=int(cu_buf.data_ptr()),
                        rows_per_req=rows_per_req,
                    )
            self._sm70_greedy_verify_graphs = captured_entries
            logger.info(
                "SM70 greedy verify CUDA graphs pre-captured for req counts %s.",
                sorted(captured_entries),
            )
        except Exception as exc:
            logger.warning("SM70 greedy verify graph capture skipped: %s", exc)
            self._sm70_greedy_verify_graphs.clear()
            self._sm70_greedy_verify_pool = None
        finally:
            self.input_buffers.invalidate_packed_meta_cache()

    def _exec_meta_ple_supported(self) -> bool:
        conn = self._ple_offload_connector
        if conn is None:
            return True
        policy = getattr(conn, "_ple_policy", None)
        return bool(
            getattr(policy, "hybrid", False)
            or getattr(conn, "_all_pinned_decode", False)
        )

    def _sync_exec_meta_prefill_len_and_rope(self) -> None:
        if self._exec_meta_prefill_len_gpu is not None:
            self._exec_meta_prefill_len_gpu.copy_(
                self.req_states.prefill_len.gpu, non_blocking=True
            )
        rope_state = getattr(self.model_state, "rope_state", None)
        if (
            rope_state is not None
            and rope_state.has_delta
            and self.device.type == "cuda"
        ):
            if self._exec_meta_rope_delta_gpu is None:
                self._exec_meta_rope_delta_gpu = torch.zeros(
                    rope_state.prefill_delta.gpu.shape,
                    dtype=rope_state.prefill_delta.gpu.dtype,
                    device=self.device,
                )
            self._exec_meta_rope_delta_gpu.copy_(
                rope_state.prefill_delta.gpu, non_blocking=True
            )

    def _sync_exec_meta_num_blocks(self) -> None:
        if self._exec_meta_num_blocks_gpu is not None:
            self._exec_meta_num_blocks_gpu.copy_(
                self.block_tables.num_blocks.gpu, non_blocking=True
            )

    @contextlib.contextmanager
    def _exec_meta_stable_inputs(self) -> Iterator[None]:
        """Temporarily bind fixed-address device mirrors for rotating UVA tensors."""
        orig_prefill_len = self.req_states.prefill_len.gpu
        orig_num_blocks = self.block_tables.num_blocks.gpu
        rope_state = getattr(self.model_state, "rope_state", None)
        swap_rope = (
            rope_state is not None
            and rope_state.has_delta
            and self._exec_meta_rope_delta_gpu is not None
        )
        orig_rope_delta = (
            rope_state.prefill_delta.gpu
            if (swap_rope and rope_state is not None)
            else None
        )
        try:
            if self._exec_meta_prefill_len_gpu is not None:
                self.req_states.prefill_len.gpu = self._exec_meta_prefill_len_gpu
            if self._exec_meta_num_blocks_gpu is not None:
                self.block_tables.num_blocks.gpu = self._exec_meta_num_blocks_gpu
            if swap_rope and rope_state is not None:
                assert self._exec_meta_rope_delta_gpu is not None
                rope_state.prefill_delta.gpu = self._exec_meta_rope_delta_gpu
            yield
        finally:
            self.req_states.prefill_len.gpu = orig_prefill_len
            self.block_tables.num_blocks.gpu = orig_num_blocks
            if swap_rope and rope_state is not None and orig_rope_delta is not None:
                rope_state.prefill_delta.gpu = orig_rope_delta

    def _exec_meta_supported_static(self) -> bool:
        if (
            self.use_pp
            or self.device.type != "cuda"
            or bool(self.lora_config)
            or self.supports_mm_inputs
            or not self._exec_meta_ple_supported()
            or self.prefix_anchor_lens_buffer is not None
            or getattr(self, "_speculator_uses_target_attn_meta", True)
            or getattr(self, "_has_host_backed_kv", False)
            or self.num_speculative_steps <= 0
            or not hasattr(self.model_state, "_align_mode")
            or getattr(self.model_state, "_spec_replay", None) is None
            or getattr(
                getattr(self.model_state, "gdn_state_trace", None),
                "sync_assert",
                False,
            )
            or self._exec_meta_prefill_len_gpu is None
            or self._exec_meta_num_blocks_gpu is None
        ):
            return False
        if self._exec_meta_has_smallq is None:
            target_groups = getattr(self, "_target_attn_groups", self.attn_groups)
            has_smallq_fn = getattr(
                self.model_state, "_get_dflash2_smallq_builders", None
            )
            has_smallq = bool(has_smallq_fn(target_groups)) if has_smallq_fn else False
            has_unsupported_builder = any(
                bool(getattr(g.get_metadata_builder(0), "aot_schedule", False))
                or bool(getattr(g.get_metadata_builder(0), "replicated_draft", False))
                or (
                    self.use_dcp
                    and bool(
                        getattr(
                            g.get_metadata_builder(0),
                            "builds_dcp_context_lens",
                            False,
                        )
                    )
                )
                for gs in target_groups
                for g in gs
            )
            self._exec_meta_has_smallq = has_smallq or has_unsupported_builder
        if self._exec_meta_has_smallq:
            return False
        if self.model_state._align_mode:
            _, mamba_spec = self.model_state._get_mamba_group_info(self.kv_cache_config)
            if mamba_spec.block_size <= 8:
                return False
        return True

    def _make_exec_meta_key(
        self,
        input_batch: InputBatch,
        uniform_tok_count: int | None,
    ) -> tuple[int, ...] | None:
        gdn_desc = getattr(self.model_state, "_dflash2_gdn_group_descriptor", None)
        if gdn_desc is None:
            return None
        rope_state = getattr(self.model_state, "rope_state", None)
        if rope_state is not None and rope_state.has_delta:
            rope_delta_buf = (
                self._exec_meta_rope_delta_gpu
                if self._exec_meta_rope_delta_gpu is not None
                else rope_state.prefill_delta.gpu
            )
            rope_delta_ptr = int(rope_delta_buf.data_ptr())
        else:
            rope_delta_ptr = 0
        prefill_len_buf = (
            self._exec_meta_prefill_len_gpu
            if self._exec_meta_prefill_len_gpu is not None
            else self.req_states.prefill_len.gpu
        )
        num_blocks_buf = (
            self._exec_meta_num_blocks_gpu
            if self._exec_meta_num_blocks_gpu is not None
            else self.block_tables.num_blocks.gpu
        )
        decode_ckpt_gpu = getattr(self.model_state, "_decode_ckpt_slots_gpu", None)
        arange_gpu = getattr(self.model_state, "_arange_int32_gpu", None)
        return (
            input_batch.num_reqs,
            input_batch.num_reqs_after_padding,
            input_batch.num_tokens,
            input_batch.num_tokens_after_padding,
            int(uniform_tok_count or 0),
            input_batch.num_reqs + input_batch.num_draft_tokens,
            int(prefill_len_buf.data_ptr()),
            int(num_blocks_buf.data_ptr()),
            int(self.block_tables.block_table_ptrs.data_ptr()),
            int(input_batch.logits_indices.data_ptr()),
            int(input_batch.expanded_idx_mapping.data_ptr()),
            int(decode_ckpt_gpu.data_ptr()) if decode_ckpt_gpu is not None else 0,
            rope_delta_ptr,
            int(arange_gpu.data_ptr()) if arange_gpu is not None else 0,
            id(gdn_desc),
        )

    def _capture_exec_meta_graphs(self) -> None:
        """Pre-capture FULL uniform spec-decode pre-graph metadata CUDA graphs."""
        if self.cudagraph_manager is None or not self._exec_meta_supported_static():
            return
        uniform_tok_count = self.num_speculative_steps + 1
        full_descs = sorted(
            [
                desc
                for desc in self.cudagraph_manager.graphs
                if desc.cg_mode == CUDAGraphMode.FULL
                and desc.num_reqs is not None
                and desc.num_reqs >= 1
                and desc.uniform_token_count == uniform_tok_count
                and desc.num_tokens == desc.num_reqs * uniform_tok_count
            ],
            key=lambda d: (d.num_reqs or 0, d.num_tokens),
        )
        if not full_descs:
            return
        max_cap_reqs = min(
            full_descs[-1].num_reqs or 0,
            self.max_num_reqs,
            16,
            _MAX_EXEC_META_GRAPHS,
        )
        if max_cap_reqs < 1:
            return

        shapes: list[tuple[int, int, int, int]] = []
        for num_reqs in range(max_cap_reqs, 0, -1):
            num_tokens = num_reqs * uniform_tok_count
            matched = next(
                (
                    d
                    for d in full_descs
                    if (d.num_reqs or 0) >= num_reqs and d.num_tokens >= num_tokens
                ),
                None,
            )
            if matched is not None and matched.num_reqs is not None:
                shapes.append(
                    (num_reqs, matched.num_reqs, num_tokens, matched.num_tokens)
                )
        if not shapes:
            return

        model_state = self.model_state
        target_attn_groups = getattr(self, "_target_attn_groups", self.attn_groups)
        req_block_tables = tuple(bt.gpu for bt in self.block_tables.block_tables)
        self._sync_exec_meta_prefill_len_and_rope()
        self._sync_exec_meta_num_blocks()
        self.req_states.num_computed_tokens.gpu.zero_()
        self.input_buffers.ensure_logits_capacity(max_cap_reqs * uniform_tok_count)

        def _make_dummy_input_batch(
            num_reqs: int,
            num_reqs_padded: int,
            num_tokens: int,
            num_tokens_padded: int,
        ) -> InputBatch:
            (
                num_scheduled_tokens,
                query_start_loc_full_np,
                cu_num_logits_np,
                num_draft_tokens_per_req,
                zeros_bool,
            ) = self._get_uniform_input_meta(
                num_reqs, uniform_tok_count, num_reqs_padded, True
            )
            idx_mapping_np = np.arange(num_reqs, dtype=np.int32)
            query_start_loc, idx_mapping, cu_num_logits = (
                self.input_buffers.copy_packed_metadata_to_gpu(
                    query_start_loc_full_np,
                    idx_mapping_np,
                    cu_num_logits_np,
                    num_reqs_padded,
                    immutable_meta=True,
                )
            )
            zeros_int32 = np.zeros(num_reqs, dtype=np.int32)
            seq_lens_cpu_ub = torch.full(
                (num_reqs_padded,), uniform_tok_count, dtype=torch.int32
            )
            if num_reqs_padded > num_reqs:
                seq_lens_cpu_ub[num_reqs:] = 0
            return InputBatch(
                req_ids=[f"_exec_meta_cap_{i}" for i in range(num_reqs)],
                num_reqs=num_reqs,
                num_reqs_after_padding=num_reqs_padded,
                idx_mapping=idx_mapping,
                idx_mapping_np=idx_mapping_np,
                expanded_idx_mapping=self.input_buffers.expanded_idx_mapping[
                    :num_tokens
                ],
                expanded_local_pos=self.input_buffers.expanded_local_pos[:num_tokens],
                num_scheduled_tokens=num_scheduled_tokens,
                num_tokens=num_tokens,
                num_tokens_after_padding=num_tokens_padded,
                num_draft_tokens=num_reqs * (uniform_tok_count - 1),
                num_draft_tokens_per_req=num_draft_tokens_per_req,
                query_start_loc=query_start_loc,
                query_start_loc_np=query_start_loc_full_np[: num_reqs_padded + 1],
                seq_lens=self.input_buffers.seq_lens[:num_reqs_padded],
                seq_lens_cpu_upper_bound=seq_lens_cpu_ub,
                dcp_local_seq_lens=(
                    self.input_buffers.dcp_local_seq_lens[:num_reqs_padded]
                    if self.use_dcp
                    else None
                ),
                num_computed_tokens_np=zeros_int32,
                prefill_len_np=zeros_int32,
                num_computed_prefill_tokens_np=zeros_int32,
                is_prefilling_np=zeros_bool,
                input_ids=self.input_buffers.input_ids[:num_tokens_padded],
                positions=self.input_buffers.positions[:num_tokens_padded],
                logits_indices=self.input_buffers.logits_indices[:num_tokens],
                cu_num_logits=cu_num_logits,
                cu_num_logits_np=cu_num_logits_np,
                has_structured_output_reqs=False,
                prefix_anchor_lens=None,
                is_incomplete_prefilling_np=zeros_bool,
                logits_indices_is_identity=True,
            )

        def _seed_align_skip_state(num_reqs: int) -> None:
            if not model_state._align_mode:
                return
            model_state._mamba_state_idx_gpu[:num_reqs].fill_(-2)
            model_state._mamba_bounds_valid[:num_reqs] = True
            model_state._mamba_needs_seed_np[:num_reqs] = True
            model_state._mamba_min_computed[:num_reqs] = 0
            model_state._mamba_max_computed[:num_reqs] = 0
            model_state._mamba_col_min[:num_reqs] = -2
            model_state._mamba_col_max[:num_reqs] = -2
            model_state._mamba_could_have_multi_accepted[:num_reqs] = False
            model_state._last_scheduled_draft[:num_reqs] = 0
            model_state._req_has_decode_ckpt[:num_reqs] = False

        captured_reqs: list[int] = []
        try:
            if self._exec_meta_graph_pool is None:
                self._exec_meta_graph_pool = torch.cuda.graph_pool_handle()
            with self._exec_meta_stable_inputs():
                for (
                    num_reqs,
                    num_reqs_padded,
                    num_tokens,
                    num_tokens_padded,
                ) in shapes:
                    input_batch = _make_dummy_input_batch(
                        num_reqs, num_reqs_padded, num_tokens, num_tokens_padded
                    )
                    # Warm up outside capture to compile Triton kernels and
                    # populate lazy descriptors (_mamba_ctx, gdn_desc, etc.).
                    _seed_align_skip_state(num_reqs)
                    self._run_prepare_inputs_gpu(
                        input_batch, num_tokens, uniform_tok_count, True
                    )
                    self.prepare_model_inputs_early(input_batch, CUDAGraphMode.FULL)
                    cap_bt, cap_sm = self.prepare_attn(input_batch, CUDAGraphMode.FULL)
                    model_state.preprocess_state(
                        input_batch,
                        req_block_tables,
                        self.kv_cache_config,
                        self.req_states.num_computed_tokens.gpu,
                    )
                    model_state.prepare_attn(
                        input_batch,
                        CUDAGraphMode.FULL,
                        cap_bt,
                        cap_sm,
                        target_attn_groups,
                        self.kv_cache_config,
                    )
                    torch.accelerator.synchronize(self.device)

                    meta_key = self._make_exec_meta_key(input_batch, uniform_tok_count)
                    if meta_key is None or meta_key in self._exec_meta_graphs:
                        continue
                    _seed_align_skip_state(num_reqs)
                    if model_state._align_mode:
                        _, mamba_spec = model_state._get_mamba_group_info(
                            self.kv_cache_config
                        )
                        if not _would_align_skip_precopy(
                            model_state, input_batch, mamba_spec.block_size
                        ):
                            continue
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._exec_meta_graph_pool):
                        self._run_prepare_inputs_gpu(
                            input_batch, num_tokens, uniform_tok_count, True
                        )
                        self.prepare_model_inputs_early(input_batch, CUDAGraphMode.FULL)
                        cap_bt, cap_sm = self.prepare_attn(
                            input_batch, CUDAGraphMode.FULL
                        )
                        model_state.preprocess_state(
                            input_batch,
                            req_block_tables,
                            self.kv_cache_config,
                            self.req_states.num_computed_tokens.gpu,
                        )
                        model_state.prepare_attn(
                            input_batch,
                            CUDAGraphMode.FULL,
                            cap_bt,
                            cap_sm,
                            target_attn_groups,
                            self.kv_cache_config,
                        )
                    self._exec_meta_graphs[meta_key] = g
                    captured_reqs.append(num_reqs)
            if captured_reqs:
                logger.info(
                    "Target pre-graph metadata CUDA graphs pre-captured for "
                    "req counts %s.",
                    sorted(captured_reqs),
                )
        except Exception as exc:
            logger.warning(
                "Target pre-graph metadata CUDA graph pre-capture skipped: %s", exc
            )
            self._exec_meta_graphs.clear()
            self._exec_meta_graph_warmed.clear()
            self._exec_meta_graph_pool = None
        finally:
            self.req_states.num_computed_tokens.gpu.zero_()
            self.input_buffers.invalidate_packed_meta_cache()
            model_state._batch_num_accepted_ready_key = None
            model_state.num_accepted_tokens_gpu.fill_(1)
            if model_state._spec_replay is not None:
                for r in range(max_cap_reqs):
                    model_state._spec_replay.reset_request(r)
            if model_state._align_mode:
                model_state._mamba_state_idx_gpu.fill_(-2)
                model_state._mamba_bounds_valid[:] = False
                model_state._mamba_needs_seed_np[:] = True
                model_state._mamba_min_computed[:] = 0
                model_state._mamba_max_computed[:] = 0
                model_state._mamba_col_min[:] = -2
                model_state._mamba_col_max[:] = -2
                model_state._mamba_could_have_multi_accepted[:] = False
                model_state._last_scheduled_draft[:] = 0
                model_state._req_has_decode_ckpt[:] = False
                model_state._pending_postprocess_can_skip = False
                model_state._pending_postprocess_skip_key = None

    def _remove_request(self, req_id: str) -> bool:
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        self._active_prompt_logprobs_req_ids.discard(req_id)
        self._active_penalty_req_ids.discard(req_id)
        self._non_greedy_fastpath_req_ids.discard(req_id)
        self._req_greedy_fastpath_ok[req_idx] = False
        self.model_state.remove_request(req_idx)
        if self.speculator is not None and hasattr(self.speculator, "remove_request"):
            self.speculator.remove_request(req_idx)
        if self.pp_handler is not None:
            self.pp_handler.on_req_idx_freed(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.draft_tokens_handler.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        preempted_req_ids = scheduler_output.preempted_req_ids
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        for req_id in finished_req_ids:
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def update_pp_decode_requests(
        self, scheduler_output: SchedulerOutput | None = None
    ) -> None:
        pp_handler = getattr(self, "pp_handler", None)
        if pp_handler is None:
            return
        scheduled_req_indices: set[int] | None = None
        if scheduler_output is not None and scheduler_output.num_scheduled_tokens:
            req_id_to_index = self.req_states.req_id_to_index
            scheduled_req_indices = {
                req_id_to_index[rid]
                for rid in scheduler_output.num_scheduled_tokens
                if rid in req_id_to_index
            }
        if hasattr(pp_handler, "drain_ready_sampled_outputs"):
            outputs_list = pp_handler.drain_ready_sampled_outputs(scheduled_req_indices)
        else:
            single = pp_handler.get_prev_sampled_outputs()
            outputs_list = [single] if single is not None else []
        for outputs in outputs_list:
            idx_mapping = outputs["idx_mapping"]
            sampled_tokens = outputs["sampled_tokens"]
            num_sampled = outputs["num_sampled"]
            num_rejected = outputs["num_rejected"]
            assert idx_mapping is not None
            assert sampled_tokens is not None
            assert num_sampled is not None
            assert num_rejected is not None
            self.postprocess_sampled(
                idx_mapping,
                sampled_tokens,
                num_sampled,
                num_rejected,
            )
            scatter_draft_tokens(
                self.req_states.draft_tokens,
                idx_mapping,
                outputs["draft_tokens"],
            )

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req_data in scheduler_output.scheduled_new_reqs:
            assert new_req_data.prompt_token_ids is not None
            assert new_req_data.prefill_token_ids is not None
            req_id = new_req_data.req_id

            # Streaming input update: request already exists from a prior
            # chunk. Remove old state so it can be cleanly re-added below
            # with the updated prompt_token_ids and mm_features.
            self._remove_request(req_id)

            prompt_len = len(new_req_data.prompt_token_ids)
            sampling_params = new_req_data.sampling_params
            max_tokens = 1 if sampling_params is None else sampling_params.max_tokens
            assert max_tokens is not None
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=max_tokens,
            )
            req_index = self.req_states.req_id_to_index[req_id]

            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)

            self.model_state.add_request(req_index, new_req_data)
            self.block_tables.append_block_ids(
                req_index, new_req_data.block_ids, overwrite=True
            )
            self._block_tables_dirty = True
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)

            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(
                    req_index, prompt_len, new_req_data.sampling_params
                )
                if bool(self.sampler.penalties_state.use_penalty[req_index]):
                    self._active_penalty_req_ids.add(req_id)
                greedy_ok = (
                    float(self.sampler.sampling_states.temperature.np[req_index]) == 0.0
                    and int(self.sampler.sampling_states.num_logprobs[req_index])
                    == NO_LOGPROBS
                    and int(
                        self.sampler.logprob_token_ids_state.num_token_ids.np[req_index]
                    )
                    == 0
                    and not bool(
                        self.sampler.logit_bias_state.use_logit_bias[req_index]
                    )
                    and not bool(self.sampler.penalties_state.use_penalty[req_index])
                    and not bool(
                        self.sampler.bad_words_state.num_bad_words.np[req_index]
                    )
                )
                self._req_greedy_fastpath_ok[req_index] = greedy_ok
                if not greedy_ok:
                    self._non_greedy_fastpath_req_ids.add(req_id)
                assert self.prompt_logprobs_worker is not None
                self.prompt_logprobs_worker.add_request(
                    req_id, req_index, new_req_data.sampling_params
                )
                if new_req_data.sampling_params.prompt_logprobs is not None:
                    self._active_prompt_logprobs_req_ids.add(req_id)
            else:
                self._req_greedy_fastpath_ok[req_index] = False
                self._non_greedy_fastpath_req_ids.add(req_id)

        if scheduler_output.scheduled_new_reqs:
            self.req_states.apply_staged_writes()
            self.model_state.apply_staged_writes()
            self._sync_exec_meta_prefill_len_and_rope()
            if self.sampler is not None:
                self.sampler.apply_staged_writes()

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Add new blocks and update num_computed_tokens for the existing requests.
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        req_id_to_index = self.req_states.req_id_to_index
        prefill_len_np = self.req_states.prefill_len.np
        comp_prefill_np = self.req_states.num_computed_prefill_tokens
        for req_id, num_computed_tokens, req_new_block_ids in zip(
            reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
        ):
            req_index = req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            pf_len = int(prefill_len_np[req_index])
            comp_prefill_np[req_index] = (
                num_computed_tokens if num_computed_tokens < pf_len else pf_len
            )
            if req_new_block_ids is not None:
                self.block_tables.append_block_ids(
                    req_index, req_new_block_ids, overwrite=False
                )
                self._block_tables_dirty = True

        if scheduler_output.scheduled_new_reqs:
            # Update num_computed_prefill_tokens for any newly added requests.
            np.minimum(
                num_computed_tokens_np,
                prefill_len_np,
                out=comp_prefill_np,
            )

    def _get_uniform_input_meta(
        self,
        num_reqs: int,
        uniform_tok_count: int,
        num_reqs_padded: int,
        has_uniform_drafts: bool,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
    ]:
        key = (num_reqs, uniform_tok_count, num_reqs_padded, has_uniform_drafts)
        cached = self._uniform_input_meta_cache.get(key)
        if cached is not None:
            return cached
        num_scheduled_tokens = np.full(num_reqs, uniform_tok_count, dtype=np.int32)

        num_tokens = num_reqs * uniform_tok_count
        query_start_loc_full_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
        query_start_loc_full_np[: num_reqs + 1] = np.arange(
            0, num_tokens + 1, uniform_tok_count, dtype=np.int32
        )
        query_start_loc_full_np[num_reqs + 1 :] = num_tokens

        if has_uniform_drafts:
            num_draft_tokens_per_req: np.ndarray | None = np.full(
                num_reqs, uniform_tok_count - 1, dtype=np.int32
            )
            cu_num_logits_np = query_start_loc_full_np[: num_reqs + 1]
        else:
            num_draft_tokens_per_req = None
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)

        zeros_bool = np.zeros(num_reqs, dtype=bool)

        cached = (
            num_scheduled_tokens,
            query_start_loc_full_np,
            cu_num_logits_np,
            num_draft_tokens_per_req,
            zeros_bool,
        )
        self._uniform_input_meta_cache[key] = cached
        return cached

    def _run_prepare_inputs_gpu(
        self,
        input_batch: InputBatch,
        total_num_logits: int,
        max_query_len: int,
        has_draft_tokens: bool,
    ) -> None:
        prepare_batch_inputs_fused(
            self.input_buffers,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens,
            self.req_states.prefill_len.gpu,
            self.req_states.draft_tokens,
            total_num_logits,
            max_query_len,
            has_draft_tokens,
        )
        if self.use_dcp:
            prepare_dcp_local_seq_lens(
                self.input_buffers.dcp_local_seq_lens,
                self.input_buffers.seq_lens,
                input_batch.num_reqs,
                self.dcp_size,
                self.dcp_rank,
                self.cp_interleave,
            )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_desc: BatchExecutionDescriptor,
        *,
        uniform_tok_count: int | None = None,
        skip_gpu_kernels: bool = False,
    ) -> InputBatch:
        num_tokens = scheduler_output.total_num_scheduled_tokens
        num_tokens_after_padding = batch_desc.num_tokens
        assert num_tokens > 0
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        has_draft_tokens = bool(draft_tokens)

        use_uniform_meta = False
        if uniform_tok_count is not None:
            req_ids = list(num_tokens_per_req)
            if not has_draft_tokens:
                use_uniform_meta = True
                total_num_draft_tokens = 0
                total_num_logits = num_reqs
            elif uniform_tok_count > 1:
                expected_draft = uniform_tok_count - 1
                if (
                    len(draft_tokens.get(req_ids[0], ())) == expected_draft
                    if num_reqs == 1
                    else all(
                        len(draft_tokens.get(rid, ())) == expected_draft
                        for rid in req_ids
                    )
                ):
                    use_uniform_meta = True
                    total_num_draft_tokens = num_reqs * expected_draft
                    total_num_logits = num_tokens

        req_id_to_index = self.req_states.req_id_to_index
        if use_uniform_meta:
            assert uniform_tok_count is not None
            (
                num_scheduled_tokens,
                query_start_loc_full_np,
                cu_num_logits_np,
                num_draft_tokens_per_req,
                zeros_bool,
            ) = self._get_uniform_input_meta(
                num_reqs, uniform_tok_count, num_reqs_padded, has_draft_tokens
            )
            if num_reqs == 1:
                idx_mapping_np = np.array(
                    (req_id_to_index[req_ids[0]],), dtype=np.int32
                )
            else:
                idx_mapping_np = np.fromiter(
                    map(req_id_to_index.get, req_ids),
                    dtype=np.int32,
                    count=num_reqs,
                )
            query_start_loc_np = query_start_loc_full_np[: num_reqs_padded + 1]
            max_query_len = uniform_tok_count
            logits_indices_is_identity = has_draft_tokens or uniform_tok_count == 1
        else:
            # Decode first, then prefill.
            # batch_idx -> req_id
            req_ids = sorted(num_tokens_per_req, key=num_tokens_per_req.get)  # type: ignore[arg-type]
            numtoks_iter = map(num_tokens_per_req.get, req_ids)
            num_scheduled_tokens = np.fromiter(
                numtoks_iter, dtype=np.int32, count=num_reqs
            )

            idx_mapping_iter = map(req_id_to_index.get, req_ids)
            idx_mapping_np = np.fromiter(
                idx_mapping_iter, dtype=np.int32, count=num_reqs
            )

            # Get the number of draft tokens for each request.
            num_draft_tokens_per_req = None
            if not has_draft_tokens:
                # No draft token scheduled (common case).
                total_num_draft_tokens = 0
                total_num_logits = num_reqs
                cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
            else:
                num_draft_tokens_per_req = np.fromiter(
                    (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
                    dtype=np.int32,
                    count=num_reqs,
                )
                total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
                total_num_logits = num_reqs + total_num_draft_tokens

                num_logits = num_draft_tokens_per_req + 1
                cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
                cu_num_logits_np[0] = 0
                np.cumsum(num_logits, out=cu_num_logits_np[1:])

            # Get query_start_loc.
            # num_reqs_padded is None for PIECEWISE graphs (no request padding needed)
            query_start_loc_full_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
            query_start_loc_full_np[0] = 0
            np.cumsum(
                num_scheduled_tokens, out=query_start_loc_full_np[1 : num_reqs + 1]
            )
            # Pad for full CUDA graph mode.
            # Backends like FA3 require query_start_loc to be non-decreasing.
            query_start_loc_full_np[num_reqs + 1 :] = num_tokens
            query_start_loc_np = query_start_loc_full_np[: num_reqs_padded + 1]
            max_query_len = int(num_scheduled_tokens[-1])
            logits_indices_is_identity = bool(
                total_num_logits == num_tokens
                and np.array_equal(cu_num_logits_np, query_start_loc_np[: num_reqs + 1])
            )
            zeros_bool = None

        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        if (
            use_uniform_meta
            and zeros_bool is not None
            and num_reqs == 1
            and int(num_computed_prefill_tokens_np[0]) >= int(prefill_len_np[0])
        ):
            is_prefilling_np = zeros_bool
            is_incomplete_prefilling_np = zeros_bool
            any_prefilling = False
        else:
            is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
            any_prefilling = bool(np.any(is_prefilling_np))
            if not any_prefilling and zeros_bool is not None:
                is_prefilling_np = zeros_bool
                is_incomplete_prefilling_np = zeros_bool
            elif not any_prefilling:
                is_incomplete_prefilling_np = is_prefilling_np
            else:
                is_incomplete_prefilling_np = is_prefilling_np & (
                    num_computed_prefill_tokens_np + num_scheduled_tokens
                    < prefill_len_np
                )

        if not self.use_pp and self.device.type == "cuda":
            query_start_loc, idx_mapping, cu_num_logits = (
                self.input_buffers.copy_packed_metadata_to_gpu(
                    query_start_loc_full_np,
                    idx_mapping_np,
                    cu_num_logits_np,
                    num_reqs_padded,
                    immutable_meta=use_uniform_meta,
                )
            )
            if skip_gpu_kernels and not any_prefilling:
                self.input_buffers.ensure_logits_capacity(total_num_logits)
                logits_indices = self.input_buffers.logits_indices[:total_num_logits]
                if has_draft_tokens:
                    expanded_idx_mapping = self.input_buffers.expanded_idx_mapping[
                        :total_num_logits
                    ]
                    expanded_local_pos = self.input_buffers.expanded_local_pos[
                        :total_num_logits
                    ]
                else:
                    expanded_idx_mapping = idx_mapping
                    expanded_local_pos = self.input_buffers.zero_local_pos[:num_reqs]
                seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]
                dcp_local_seq_lens = (
                    self.input_buffers.dcp_local_seq_lens[:num_reqs_padded]
                    if self.use_dcp
                    else None
                )
            else:
                if any_prefilling:
                    prepare_prefill_inputs(
                        self.input_buffers.input_ids,
                        self.req_states.next_prefill_tokens,
                        idx_mapping,
                        query_start_loc,
                        self.req_states.all_token_ids.gpu,
                        self.req_states.prefill_len.gpu,
                        self.req_states.num_computed_tokens.gpu,
                    )
                expanded_idx_mapping, expanded_local_pos, logits_indices = (
                    prepare_batch_inputs_fused(
                        self.input_buffers,
                        idx_mapping,
                        query_start_loc,
                        cu_num_logits,
                        self.req_states.num_computed_tokens.gpu,
                        self.req_states.last_sampled_tokens,
                        self.req_states.prefill_len.gpu,
                        self.req_states.draft_tokens,
                        total_num_logits,
                        max_query_len,
                        has_draft_tokens,
                    )
                )
                seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]
                dcp_local_seq_lens = None
                if self.use_dcp:
                    prepare_dcp_local_seq_lens(
                        self.input_buffers.dcp_local_seq_lens,
                        self.input_buffers.seq_lens,
                        num_reqs,
                        self.dcp_size,
                        self.dcp_rank,
                        self.cp_interleave,
                    )
                    dcp_local_seq_lens = self.input_buffers.dcp_local_seq_lens[
                        :num_reqs_padded
                    ]
        else:
            self.input_buffers.invalidate_packed_meta_cache()
            idx_mapping = async_copy_to_gpu(idx_mapping_np, device=self.device)
            if not has_draft_tokens:
                cu_num_logits = torch.arange(
                    num_reqs + 1, device=self.device, dtype=torch.int32
                )
                expanded_idx_mapping = idx_mapping
                expanded_local_pos = torch.zeros(
                    num_reqs, dtype=torch.int32, device=self.device
                )
            else:
                cu_num_logits = async_copy_to_gpu(cu_num_logits_np, device=self.device)
                max_expand_len = self.num_speculative_steps + 1
                expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                    idx_mapping, total_num_logits, cu_num_logits, max_expand_len
                )
            async_copy_to_gpu(
                query_start_loc_full_np, out=self.input_buffers.query_start_loc
            )
            query_start_loc = self.input_buffers.query_start_loc[: num_reqs_padded + 1]

            if any_prefilling:
                prepare_prefill_inputs(
                    self.input_buffers.input_ids,
                    self.req_states.next_prefill_tokens,
                    idx_mapping,
                    query_start_loc,
                    self.req_states.all_token_ids.gpu,
                    self.req_states.prefill_len.gpu,
                    self.req_states.num_computed_tokens.gpu,
                )

            prepare_pos_seq_lens(
                idx_mapping,
                query_start_loc,
                self.req_states.num_computed_tokens.gpu,
                self.input_buffers.positions,
                self.input_buffers.seq_lens,
            )
            seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

            dcp_local_seq_lens = None
            if self.use_dcp:
                prepare_dcp_local_seq_lens(
                    self.input_buffers.dcp_local_seq_lens,
                    self.input_buffers.seq_lens,
                    num_reqs,
                    self.dcp_size,
                    self.dcp_rank,
                    self.cp_interleave,
                )
                dcp_local_seq_lens = self.input_buffers.dcp_local_seq_lens[
                    :num_reqs_padded
                ]

            logits_indices = combine_sampled_and_draft_tokens(
                self.input_buffers.input_ids,
                idx_mapping,
                self.req_states.last_sampled_tokens,
                query_start_loc,
                seq_lens,
                self.req_states.prefill_len.gpu,
                self.req_states.draft_tokens,
                cu_num_logits,
                total_num_logits,
            )

        # CPU upper bound on seq_lens; padded entries left at zero.
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
        if num_reqs == 1:
            seq_lens_cpu_upper_bound_np[0] = int(num_computed_tokens_np[0]) + int(
                num_scheduled_tokens[0]
            )
        else:
            np.add(
                num_computed_tokens_np,
                num_scheduled_tokens,
                out=seq_lens_cpu_upper_bound_np[:num_reqs],
            )
        seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)

        prefix_anchor_lens = None
        if self.prefix_anchor_lens_buffer is not None:
            prefix_anchor_lens = self.prefix_anchor_lens_buffer[:num_reqs_padded]
            prefix_anchor_lens[:num_reqs] = self.req_states.prompt_len.gpu[
                idx_mapping[:num_reqs]
            ]
            if num_reqs_padded > num_reqs:
                prefix_anchor_lens[num_reqs:].zero_()

        return InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=dcp_local_seq_lens,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prefix_anchor_lens=prefix_anchor_lens,
            is_incomplete_prefilling_np=is_incomplete_prefilling_np,
            logits_indices_is_identity=logits_indices_is_identity,
        )

    def prepare_model_inputs_early(
        self, input_batch: InputBatch, mode: CUDAGraphMode
    ) -> tuple[dict[str, Any] | None, bool]:
        if (
            mode == CUDAGraphMode.FULL
            and self.model_state.supports_early_input_preparation
        ):
            # Ready request/token buffers and the current stream preserve
            # ordering with the previous iteration. Hide host launch work
            # behind any subsequent attention-metadata GPU waits.
            return self.model_state.prepare_inputs(input_batch, self.req_states), False
        if self._ple_offload_connector is not None and mode != CUDAGraphMode.FULL:
            inputs = self.model_state.prepare_inputs(input_batch, self.req_states)
            connector = self._ple_offload_connector
            connector.prepare_forward(
                input_batch.num_reqs,
                input_batch.num_tokens_after_padding,
                dummy_run=False,
                cpu_inputs=(
                    self.model_state.ple_cpu_inputs(input_batch)
                    if connector.early_prefill
                    else None
                ),
                eager_forward=mode == CUDAGraphMode.NONE,
            )
            return inputs, True
        return None, False

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
        )
        # QSA without host-backed KV tensors only inspects _block_tables_cpu on
        # eager all-prefill steps, never during FULL CUDA graph replay.
        if getattr(self, "_needs_cpu_block_tables", False) and (
            cg_mode != CUDAGraphMode.FULL or getattr(self, "_has_host_backed_kv", False)
        ):
            input_batch._block_tables_cpu = self.block_tables.gather_block_tables_cpu(  # type: ignore[attr-defined]
                input_batch.idx_mapping_np,
                num_reqs_padded=input_batch.num_reqs_after_padding,
            )
        else:
            input_batch._block_tables_cpu = None  # type: ignore[attr-defined]
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def prepare_dummy_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        block_tables = self.block_tables.get_dummy_block_tables(input_batch.num_reqs)
        slot_mappings = self.block_tables.get_dummy_slot_mappings(
            input_batch.num_tokens
        )
        return block_tables, slot_mappings

    def _can_use_sm70_greedy_fastpath(self, input_batch: InputBatch) -> bool:
        sampler = (
            self.rejection_sampler.sampler
            if self.rejection_sampler is not None
            else self.sampler
        )
        if sampler is None or not sampler.greedy_token_fastpath or sampler.compute_nans:
            return False
        if not self.req_states.req_id_to_index:
            return sampler.can_use_sm70_greedy_token_fastpath(input_batch)
        if not self._non_greedy_fastpath_req_ids:
            return True
        return bool(self._req_greedy_fastpath_ok[input_batch.idx_mapping_np].all())

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
        *,
        defer_num_rejected: bool = False,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        if input_batch.logits_indices_is_identity:
            sample_hidden_states = hidden_states[: input_batch.num_tokens]
        else:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
        sampler_output = None
        cached_logits = None
        # The sparse target path projects with the base lm_head, so batches
        # with an active LoRA request use dense LoRA-aware logits instead.
        if input_batch.num_draft_tokens > 0 and not (
            self.lora_config is not None
            and self.lora_state.lora_ids[input_batch.idx_mapping_np].any()
        ):
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sparse_result = self.speculator.try_sample_target(
                self.model,
                self.rejection_sampler,
                sample_hidden_states,
                input_batch,
                grammar_output,
                allow_graph=self.lora_config is None,
            )
            if isinstance(sparse_result, ComputedTargetLogits):
                cached_logits = sparse_result
            else:
                sampler_output = sparse_result
        elif (
            self.speculator is not None
            and getattr(self.speculator, "samples_plain_steps", False)
            and self.lora_config is None
            and self.rejection_sampler is not None
        ):
            # Inkling2 DSpark: steps without drafts (width 0) may take the
            # speculator's shard-local greedy path too. None = usual path.
            sampler_output = self.speculator.try_sample_target(
                self.model,
                self.rejection_sampler,
                sample_hidden_states,
                input_batch,
                grammar_output,
            )
        if (
            sampler_output is None
            and cached_logits is None
            and input_batch.num_draft_tokens > 0
            and grammar_output is None
            and input_batch.logits_indices_is_identity
            and self._sm70_greedy_verify_graphs
            and self.rejection_sampler is not None
        ):
            entry = self._sm70_greedy_verify_graphs.get(input_batch.num_reqs)
            if (
                entry is not None
                and sample_hidden_states.shape[0]
                == input_batch.num_reqs * entry.rows_per_req
                and input_batch.num_tokens == input_batch.num_reqs * entry.rows_per_req
                and input_batch.cu_num_logits.shape[0] == input_batch.num_reqs + 1
                and int(sample_hidden_states.data_ptr()) == entry.hidden_ptr
                and int(input_batch.input_ids.data_ptr()) == entry.input_ids_ptr
                and int(input_batch.cu_num_logits.data_ptr()) == entry.cu_ptr
                and sample_hidden_states.is_contiguous()
                and self._can_use_sm70_greedy_fastpath(input_batch)
            ):
                entry.graph.replay()
                slot = entry.ring_idx
                entry.ring_idx = (slot + 1) & 3
                out_ids = entry.ring_sampled[slot]
                out_cnt = entry.ring_num_sampled[slot]
                if entry.has_cpp_copy_out:
                    torch.ops._C.sm70_sampler_graph_copy_out(
                        out_ids, out_cnt, entry.out_sampled, entry.out_num_sampled
                    )
                else:
                    out_ids.copy_(entry.out_sampled)
                    out_cnt.copy_(entry.out_num_sampled)
                sampler_output = SamplerOutput(
                    sampled_token_ids=out_ids,
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=out_cnt,
                )
        if sampler_output is None:
            sampler_output = maybe_sample_greedy(
                self.model,
                self.sampler,
                self.rejection_sampler,
                self._sm70_greedy_capability,
                self.vllm_config.kernel_config.sm70_greedy_verify,
                sample_hidden_states,
                input_batch,
                grammar_output,
                sampler_output,
                cached_logits,
            )
        if sampler_output is None:
            logits = (
                cached_logits.logits
                if cached_logits is not None
                else self.model.compute_logits(sample_hidden_states)
            )
            if input_batch.num_draft_tokens > 0:
                assert self.speculator is not None
                self.speculator.trace_target_logits(logits, input_batch, logger)
            if grammar_output is not None:
                # Apply grammar bitmask to the logits in-place.
                assert self.structured_outputs_worker is not None
                self.structured_outputs_worker.apply_grammar_bitmask(
                    logits,
                    input_batch,
                    grammar_output.structured_output_request_ids,
                    grammar_output.grammar_bitmask,
                )

            if input_batch.num_draft_tokens == 0:
                # No draft tokens (common case).
                assert self.sampler is not None
                sampler_output = self.sampler(logits, input_batch)
            else:
                # Rejection sampling for spec decoding.
                assert self.rejection_sampler is not None
                assert self.speculator is not None
                sampler_output = self.rejection_sampler(
                    logits,
                    input_batch,
                    # Draft logits are needed for probabilistic rejection sampling.
                    self.speculator.draft_logits,
                )

        # Get the number of sampled and rejected tokens.
        # For chunked prefills, num_sampled and num_rejected are both 0.
        if defer_num_rejected:
            num_sampled = sampler_output.num_sampled
            num_rejected = self.input_buffers.num_rejected[: input_batch.num_reqs]
        else:
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                sampler_output.num_sampled,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.req_states.prefill_len.gpu,
                out_num_rejected=self.input_buffers.num_rejected,
            )
        if input_batch.num_draft_tokens > 0:
            assert self.speculator is not None
            self.speculator.trace_target_output(
                input_batch,
                sampler_output,
                num_sampled,
                num_rejected,
                sample_hidden_states,
                logger,
            )
        return sampler_output, num_sampled, num_rejected

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        cu_num_logits: torch.Tensor | None = None,
    ) -> None:
        # Update the number of computed tokens.
        if self.is_last_pp_rank:
            assert self.sampler is not None
            if self._active_penalty_req_ids:
                penalties_state = self.sampler.penalties_state
                output_bin_counts = (
                    penalties_state.output_bin_counts
                    if bool(penalties_state.use_penalty.any())
                    else None
                )
            else:
                output_bin_counts = None
        else:
            output_bin_counts = None
        get_targets = getattr(self.model_state, "get_fused_accepted_targets", None)
        if get_targets is not None:
            num_accepted_out, replay_accepted_out = get_targets()
        else:
            num_accepted_out, replay_accepted_out = None, None
        post_update(
            idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            num_accepted_out=num_accepted_out,
            replay_accepted_out=replay_accepted_out,
            cu_num_logits=cu_num_logits,
        )

        if num_accepted_out is not None:
            self.model_state.postprocess_state(
                idx_mapping,
                num_sampled,
                self.req_states.num_computed_tokens.gpu,
                already_recorded_accepted=True,
            )
        else:
            self.model_state.postprocess_state(
                idx_mapping,
                num_sampled,
                self.req_states.num_computed_tokens.gpu,
            )

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        post_update_num_computed_tokens(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            input_batch.query_start_loc,
        )

    def _get_uniform_decode_token_count(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> int | None:
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_tokens = scheduler_output.total_num_scheduled_tokens
        max_query_len = (
            num_tokens if num_reqs == 1 else max(num_tokens_per_req.values())
        )
        uniform_count = get_uniform_decode_token_count(
            num_reqs, num_tokens, max_query_len, has_prefill=False
        )
        if dummy_run or uniform_count is None:
            # Capture/profile batches have no live request state. Non-uniform
            # batches already miss the FULL decode graphs without a state scan.
            return uniform_count
        req_id_to_index = self.req_states.req_id_to_index
        comp_prefill_np = self.req_states.num_computed_prefill_tokens
        prefill_len_np = self.req_states.prefill_len.np
        for req_id in num_tokens_per_req:
            req_index = req_id_to_index[req_id]
            if comp_prefill_np[req_index] < prefill_len_np[req_index]:
                # K+1 prompt tokens can have the shape of speculative decode,
                # but must initialize/update state using prefill semantics.
                return None
        return uniform_count

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if not dummy_run:
            if self.device.type == "cuda":
                self.mixed_prefill_timer.begin(scheduler_output)
            # Update the request states.
            self.update_pp_decode_requests(scheduler_output)
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            if scheduler_output.decode_ckpt_mounts:
                for req_id, even_ids, odd_ids in scheduler_output.decode_ckpt_mounts:
                    req_idx = self.req_states.req_id_to_index.get(req_id)
                    if req_idx is not None:
                        self.model_state.mount_decode_ckpt_blocks(
                            req_idx, even_ids, odd_ids
                        )
            self.model_state.flush_decode_ckpt_blocks()
            if self._block_tables_dirty:
                self.block_tables.apply_staged_writes()
                self._sync_exec_meta_num_blocks()
                self._block_tables_dirty = False
            # Finish offload stores whose source blocks this step reuses before
            # zeroing them below; see ActiveKVConnector.handle_preemptions.
            self.kv_connector.handle_preemptions(scheduler_output)
            if scheduler_output.new_block_ids_to_zero:
                self._zero_block_ids(scheduler_output.new_block_ids_to_zero)
            if scheduler_output.kv_block_copies:
                self._kv_block_zeroer.copy_block_ids(
                    scheduler_output.kv_block_copies,
                    scheduler_output.kv_block_copy_groups,
                )
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return empty_output

        # Get batch descriptor and sync across DP ranks.
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        uniform_tok_count = self._get_uniform_decode_token_count(
            scheduler_output, dummy_run
        )

        skip_compiled = False
        if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
            # Encoder-decoder models such as Whisper should run eager/non-compiled
            # when encoder inputs are scheduled, because this step updates
            # cross-attention cache with dynamic encoder outputs.
            skip_compiled = True

        batch_desc, num_tokens_across_dp = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            need_eager=is_profile
            or skip_compiled
            or (
                not dummy_run
                and uniform_tok_count is None
                and self.model_state.requires_uncaptured_prefill_continuation
                and self.req_states.has_prefill_continuation(
                    scheduler_output.num_scheduled_tokens
                )
            ),
        )
        if not dummy_run and batch_desc.cg_mode != CUDAGraphMode.NONE:
            self.mixed_prefill_timer.mark_cuda_graph()

        if batch_desc.num_tokens == 0:
            # All DP ranks have zero tokens to run.
            empty_output = self.kv_connector.no_forward(scheduler_output)
            return empty_output

        early_model_inputs: dict[str, Any] | None = None
        ple_prepared = False
        exec_meta_replayed = False
        attn_metadata = None
        slot_mappings_by_layer = None
        if not dummy_run:
            can_use_exec_meta_graph = (
                batch_desc.cg_mode == CUDAGraphMode.FULL
                and uniform_tok_count is not None
                and uniform_tok_count > 1
                and bool(scheduler_output.scheduled_spec_decode_tokens)
                and self._exec_meta_supported_static()
            )

            # Common case.
            # Prepare all the inputs and copy to the input buffers.
            input_batch = self.prepare_inputs(
                scheduler_output,
                batch_desc,
                uniform_tok_count=uniform_tok_count,
                skip_gpu_kernels=can_use_exec_meta_graph,
            )
            gpu_kernels_skipped = can_use_exec_meta_graph and not bool(
                np.any(input_batch.is_prefilling_np)
            )
            if can_use_exec_meta_graph and not (
                gpu_kernels_skipped
                and uniform_tok_count is not None
                and input_batch.num_draft_tokens_per_req is not None
                and input_batch.num_draft_tokens
                == input_batch.num_reqs * (uniform_tok_count - 1)
                and input_batch.logits_indices_is_identity
            ):
                can_use_exec_meta_graph = False

            if can_use_exec_meta_graph:
                model_state = self.model_state
                meta_key = self._make_exec_meta_key(input_batch, uniform_tok_count)
                meta_graph = (
                    self._exec_meta_graphs.get(meta_key)
                    if meta_key is not None
                    else None
                )
                if meta_graph is not None:
                    model_state._batch_num_accepted_ready_key = None
                    if model_state._align_mode:
                        mamba_group_ids, mamba_spec = model_state._get_mamba_group_info(
                            self.kv_cache_config
                        )
                        req_block_tables = tuple(
                            bt.gpu for bt in self.block_tables.block_tables
                        )
                        ctx = model_state._ensure_align_ctx(
                            self.kv_cache_config, mamba_group_ids, req_block_tables
                        )
                        skip_precopy, skip_post = model_state._compute_align_skip_flags(
                            input_batch, mamba_spec.block_size
                        )
                        if skip_post:
                            model_state._pending_postprocess_can_skip = True
                            model_state._pending_postprocess_skip_key = (
                                input_batch.idx_mapping.data_ptr(),
                                input_batch.num_reqs,
                            )
                        else:
                            model_state._pending_postprocess_can_skip = False
                            model_state._pending_postprocess_skip_key = None
                    else:
                        skip_precopy = True
                        ctx = None
                    meta_graph.replay()
                    if not skip_precopy and ctx is not None:
                        run_mamba_align_precopy(
                            ctx,
                            input_batch.num_reqs,
                            model_state._mamba_state_idx_gpu,
                            model_state._mamba_src_col_gpu,
                            model_state._mamba_token_bias_gpu,
                            input_batch.idx_mapping,
                            input_batch.query_start_loc,
                        )
                    exec_meta_replayed = True
                    block_tables = None
                    slot_mappings = None
                elif (
                    meta_key is not None
                    and meta_key not in self._exec_meta_graphs
                    and meta_key in self._exec_meta_graph_warmed
                    and len(self._exec_meta_graphs) < _MAX_EXEC_META_GRAPHS
                ):
                    can_capture_now = True
                    if model_state._align_mode:
                        _, mamba_spec = model_state._get_mamba_group_info(
                            self.kv_cache_config
                        )
                        can_capture_now = _would_align_skip_precopy(
                            model_state, input_batch, mamba_spec.block_size
                        )
                    if can_capture_now:
                        if self._exec_meta_graph_pool is None:
                            self._exec_meta_graph_pool = torch.cuda.graph_pool_handle()
                        target_attn_groups = getattr(
                            self, "_target_attn_groups", self.attn_groups
                        )
                        req_block_tables = tuple(
                            bt.gpu for bt in self.block_tables.block_tables
                        )
                        assert uniform_tok_count is not None
                        try:
                            with self._exec_meta_stable_inputs():
                                g = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(
                                    g, pool=self._exec_meta_graph_pool
                                ):
                                    self._run_prepare_inputs_gpu(
                                        input_batch,
                                        input_batch.num_reqs
                                        + input_batch.num_draft_tokens,
                                        uniform_tok_count,
                                        True,
                                    )
                                    self.prepare_model_inputs_early(
                                        input_batch, batch_desc.cg_mode
                                    )
                                    cap_block_tables, cap_slot_mappings = (
                                        self.prepare_attn(
                                            input_batch, batch_desc.cg_mode
                                        )
                                    )
                                    model_state.preprocess_state(
                                        input_batch,
                                        req_block_tables,
                                        self.kv_cache_config,
                                        self.req_states.num_computed_tokens.gpu,
                                    )
                                    model_state.prepare_attn(
                                        input_batch,
                                        batch_desc.cg_mode,
                                        cap_block_tables,
                                        cap_slot_mappings,
                                        target_attn_groups,
                                        self.kv_cache_config,
                                    )
                            self._exec_meta_graphs[meta_key] = g
                            g.replay()
                            exec_meta_replayed = True
                            block_tables = None
                            slot_mappings = None
                        except RuntimeError as exc:
                            logger.warning(
                                "Target pre-graph metadata CUDA graph capture "
                                "skipped: %s",
                                exc,
                            )
                            self._exec_meta_graphs[meta_key] = None
                            if model_state._align_mode:
                                model_state._mamba_bounds_valid[
                                    input_batch.idx_mapping_np
                                ] = False

            if not exec_meta_replayed:
                if gpu_kernels_skipped:
                    self._run_prepare_inputs_gpu(
                        input_batch,
                        input_batch.num_reqs + input_batch.num_draft_tokens,
                        int(input_batch.num_scheduled_tokens[-1]),
                        input_batch.num_draft_tokens > 0,
                    )
                early_model_inputs, ple_prepared = self.prepare_model_inputs_early(
                    input_batch, batch_desc.cg_mode
                )
                block_tables, slot_mappings = self.prepare_attn(
                    input_batch, batch_desc.cg_mode
                )
                # Hybrid Mamba align-mode prefix caching migrates recurrent state
                # across block boundaries before attention metadata consumes it.
                # Pass request-indexed block tables so PP-pipelined postprocess_state
                # always resolves each req_idx against its own row even after a
                # later step overwrites input_block_tables.
                req_block_tables = tuple(
                    bt.gpu for bt in self.block_tables.block_tables
                )
                self.model_state.preprocess_state(
                    input_batch,
                    req_block_tables,
                    self.kv_cache_config,
                    self.req_states.num_computed_tokens.gpu,
                )

                if self.lora_config:
                    # Activate LoRA adapters.
                    lora_inputs = self.lora_state.make_lora_inputs(
                        input_batch.req_ids,
                        input_batch.idx_mapping_np,
                        input_batch.num_scheduled_tokens,
                        num_logits=(
                            np.diff(input_batch.cu_num_logits_np)
                            if input_batch.num_draft_tokens > 0
                            else None
                        ),
                    )
                    self._set_active_loras(*lora_inputs)
        else:
            can_use_exec_meta_graph = False
            # No actual tokens to run. A dummy run for DP or memory profiling.
            input_batch = InputBatch.make_dummy(
                batch_desc.num_reqs or num_reqs,
                batch_desc.num_tokens,
                self.input_buffers,
            )
            if not skip_attn_for_dummy_run:
                block_tables, slot_mappings = self.prepare_dummy_attn(input_batch)
            else:
                assert batch_desc.cg_mode != CUDAGraphMode.FULL, (
                    "Attention metadata must be prepared for dummy runs when using "
                    "FULL cudagraph mode."
                )
                block_tables = None
                slot_mappings = None
            if self.lora_config:
                # program a no-LoRA mapping here so kernels early-exit instead of
                # reading uninitialized metadata during dummy runs.
                # FIXME: Replace this with LoRA warmup:
                # https://github.com/vllm-project/vllm/pull/35536
                assert hasattr(self, "lora_manager")
                adapter_manager = self.lora_manager._adapter_manager
                adapter_manager.set_adapter_mapping(
                    LoRAMapping(
                        index_mapping=(0,) * input_batch.num_tokens_after_padding,
                        prompt_mapping=(0,) * input_batch.num_reqs,
                        is_prefill=True,
                    )
                )
                seen_wrappers: set[int] = set()
                for punica_wrapper in adapter_manager.punica_wrapper_mapping.values():
                    if id(punica_wrapper) in seen_wrappers:
                        continue
                    seen_wrappers.add(id(punica_wrapper))
                    for kernel_meta in (
                        punica_wrapper.token_mapping_meta,  # type: ignore[attr-defined]
                        punica_wrapper.prompt_mapping_meta,  # type: ignore[attr-defined]
                    ):
                        kernel_meta.no_lora_flag_cpu[0] = False
                        kernel_meta.num_active_loras_cpu[0] = 1

        if not exec_meta_replayed and not (dummy_run and skip_attn_for_dummy_run):
            assert slot_mappings is not None
            if batch_desc.cg_mode != CUDAGraphMode.FULL or getattr(
                self, "_speculator_uses_target_attn_meta", True
            ):
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, self.kv_cache_config
                )
            assert block_tables is not None
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                getattr(self, "_target_attn_groups", self.attn_groups),
                self.kv_cache_config,
            )
            if can_use_exec_meta_graph:
                post_key = self._make_exec_meta_key(input_batch, uniform_tok_count)
                if (
                    post_key is not None
                    and post_key not in self._exec_meta_graphs
                    and len(self._exec_meta_graph_warmed) < _MAX_EXEC_META_GRAPHS * 2
                ):
                    self._exec_meta_graph_warmed.add(post_key)

        inputs_embeds = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            # Run MM encoder (if needed) and get multimodal embeddings.
            # Only first PP rank prepares multimodal embeddings.
            # NOTE(woosuk): We must call get_mm_embeddings even during dummy runs
            # to obtain inputs_embeds, because the compiled model expects this input.
            inputs_embeds = self.model_state.get_mm_embeddings(
                scheduler_output.scheduled_encoder_inputs,
                input_batch,
                self.req_states,
            )

        if batch_desc.cg_mode == CUDAGraphMode.FULL and self.is_first_pp_rank:
            if early_model_inputs is None and not exec_meta_replayed:
                self.model_state.prepare_inputs(input_batch, self.req_states)
            model_inputs: dict[str, Any] = {}
        else:
            model_inputs = {
                "input_ids": input_batch.input_ids,
                "positions": input_batch.positions,
                "inputs_embeds": inputs_embeds,
                # NOTE: Values returned by `prepare_inputs` will override the default
                # values above.
                **(
                    early_model_inputs
                    if early_model_inputs is not None
                    else self.model_state.prepare_inputs(input_batch, self.req_states)
                ),
            }
        if self._ple_offload_connector is not None and not ple_prepared:
            self._ple_offload_connector.prepare_forward(
                input_batch.num_reqs,
                input_batch.num_tokens_after_padding,
                dummy_run,
                use_local_model=batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
        if not self.is_first_pp_rank:
            # Update for non-first PP ranks.
            model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None

            # Prepare the intermediate tensors.
            assert intermediate_tensors is not None
            assert self.intermediate_tensors is not None
            n = input_batch.num_tokens_after_padding
            model_inputs["intermediate_tensors"] = IntermediateTensors(
                {
                    k: v[:n].copy_(intermediate_tensors.tensors[k][:n])
                    for k, v in self.intermediate_tensors.tensors.items()
                }
            )
            del intermediate_tensors

        # Profile only real MTP verification steps. Prefill, non-spec decode,
        # warmup, and ordinary production runs keep the event path disabled.
        mtp_profile_ctx: dict[str, Any] | None = None
        if (
            not dummy_run
            and input_batch.num_draft_tokens > 0
            and self._step_profiler.enabled
        ):
            mtp_profile_ctx = {
                "events": [],
                "num_tokens": input_batch.num_tokens,
                "num_draft_tokens": input_batch.num_draft_tokens,
                "target_wall_start": time.perf_counter(),
                "total_wall_start": time.perf_counter(),
            }
            mtp_profile_ctx["total_gpu_start"] = self._step_profiler.start_context(
                mtp_profile_ctx
            )
        mtp_target_start = self._step_profiler.start_context(mtp_profile_ctx)

        overlap_split = None
        if self.prefill_overlap is not None and not dummy_run:
            overlap_split = self.prefill_overlap.split_token(
                input_batch, batch_desc.cg_mode, self.model_state
            )

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            batch_desc = self.cudagraph_manager.select_attention_graph(
                batch_desc, input_batch.seq_lens_cpu_upper_bound
            )
            self.kv_connector.pre_forward(scheduler_output)
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        elif overlap_split is not None:
            assert block_tables is not None and slot_mappings is not None
            self.kv_connector.pre_forward(scheduler_output)
            model_output = self._run_prefill_halves(
                input_batch,
                model_inputs,
                overlap_split,
                block_tables,
                slot_mappings,
                skip_compiled,
            )
        else:
            # For piecewise and eager mode, just call model().
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                has_lora=self.lora_config is not None,
            )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=batch_descriptor,
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
            ):
                self.kv_connector.pre_forward(scheduler_output)
                model_output = self.model(**model_inputs)

        if self._ple_offload_connector is not None:
            self._ple_offload_connector.release_outputs()
        self._step_profiler.finish_context(
            mtp_profile_ctx, "target_forward", mtp_target_start
        )

        if self.is_last_pp_rank:
            if self.use_aux_hidden_state_outputs:
                assert isinstance(model_output, tuple)
                hidden_states, aux_hidden_states = model_output
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            aux_hidden_states = None
            output_intermediate_tensors = model_output

        finished_req_ids = scheduler_output.finished_req_ids
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            finished_req_ids=finished_req_ids,
        )
        self._sm70_v2_mtp_profile_pending = mtp_profile_ctx
        self._next_spec_steps = getattr(scheduler_output, "next_spec_steps", None)

        if not self.is_last_pp_rank:
            # Non-last PP rank: return IntermediateTensors for sending.
            return output_intermediate_tensors
        return None

    def _run_prefill_halves(
        self,
        input_batch: InputBatch,
        model_inputs: dict[str, Any],
        split_token: int,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        skip_compiled: bool,
    ) -> Any:
        assert self.prefill_overlap is not None
        half_inputs = []
        forward_contexts = []
        bounds = ((0, split_token), (split_token, input_batch.num_tokens))
        for ubatch_id, (start, end) in zip(HALF_BUILDER_IDS, bounds):
            reqs = token_range_requests(input_batch.query_start_loc_np, start, end)
            half_slot_mappings = slot_mappings[:, start:end]
            attn_metadata = self.model_state.prepare_attn(
                token_range_batch(input_batch, start, end),
                CUDAGraphMode.NONE,
                tuple(block_table[reqs] for block_table in block_tables),
                half_slot_mappings,
                getattr(self, "_target_attn_groups", self.attn_groups),
                self.kv_cache_config,
                ubatch_id=ubatch_id,
            )
            forward_contexts.append(
                self.prefill_overlap.forward_context(
                    attn_metadata,
                    build_slot_mappings_by_layer(
                        half_slot_mappings, self.kv_cache_config
                    ),
                    end - start,
                    skip_compiled,
                )
            )
            half_inputs.append(token_range_model_inputs(model_inputs, start, end))
        return self.prefill_overlap.run(self.model, half_inputs, forward_contexts)

    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        self.execute_model_state = None
        mtp_profile_ctx = self._sm70_v2_mtp_profile_pending
        self._sm70_v2_mtp_profile_pending = None
        next_spec_steps = getattr(self, "_next_spec_steps", None)
        self._next_spec_steps = None

        if not self.is_last_pp_rank:
            assert self.pp_handler is not None
            all_decode_next = self.pp_handler.receive(input_batch)
            # Advance query positions immediately; sampled/rejected tokens and
            # next-step drafts are applied from the PP-depth slot ring.
            self.postprocess_num_computed_tokens(input_batch)
            if not all_decode_next:
                # In a mixed prefill + spec-decode batch on a non-last PP rank,
                # only prefill requests lack a sampled count from the last rank;
                # decode requests will receive their actual accepted count from
                # the PP ring and must not be prematurely overwritten with 1.
                if (
                    input_batch.is_prefilling_np is not None
                    and not input_batch.is_prefilling_np.all()
                ):
                    prefill_mask = async_copy_to_gpu(
                        input_batch.is_prefilling_np,
                        device=input_batch.idx_mapping.device,
                    ).to(torch.bool)
                    pp_idx_mapping = torch.where(
                        prefill_mask, input_batch.idx_mapping, -1
                    )
                else:
                    pp_idx_mapping = input_batch.idx_mapping
                self.model_state.postprocess_state(
                    pp_idx_mapping,
                    0,
                    self.req_states.num_computed_tokens.gpu,
                )

            # Post-step KV connector related operations.
            kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
            return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

        # Last rank: sample tokens
        if self.speculator is not None:
            self.speculator.prepare_target_context(
                input_batch, hidden_states, aux_hidden_states
            )
        can_defer_num_rejected = (
            not self.use_pp
            and self.device.type == "cuda"
            and input_batch.num_reqs <= self.input_buffers.num_rejected.shape[0]
            and not bool(np.any(input_batch.is_prefilling_np))
            and not (
                input_batch.num_draft_tokens > 0
                and self.speculator is not None
                and getattr(self.speculator, "_debug_proposal_stages", False)
            )
        )
        mtp_sample_start = self._step_profiler.start_context(mtp_profile_ctx)
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states,
            input_batch,
            grammar_output,
            defer_num_rejected=can_defer_num_rejected,
        )
        self._step_profiler.finish_context(
            mtp_profile_ctx, "target_sample", mtp_sample_start
        )

        assert self.prompt_logprobs_worker is not None
        if self._active_prompt_logprobs_req_ids:
            prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
                self.model.compute_logits,
                hidden_states,
                input_batch,
                self.req_states.all_token_ids.gpu,
                self.req_states.num_computed_tokens.gpu,
                self.req_states.prompt_len.np,
                self.req_states.prefill_len.np,
                self.req_states.num_computed_prefill_tokens,
                self.req_states.prompt_len.gpu,
            )
        else:
            prompt_logprobs_dict = {}

        # Prepare the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            # NOTE(woosuk): req_id_to_index is unused in this model runner.
            # Only for compatibility with the existing model runner and scheduler.
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            sampled_token_ids=None,  # type: ignore
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
        )
        # Start async output copy here so that it can overlap with speculator proposal.
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        if self.speculator is not None and self.speculator.supports_mm_inputs:
            # Get cached multimodal embeddings for draft forward.
            # NOTE: This is done here because postprocess updates
            # num_computed_prefill_tokens.
            prefill_lens = self.req_states.prefill_len.np[input_batch.idx_mapping_np]
            computed_prefill_lens = self.req_states.num_computed_prefill_tokens[
                input_batch.idx_mapping_np
            ]
            mm_inputs = self.model_state.encoder_runner.gather_mm_embeddings(
                input_batch.req_ids,
                input_batch.num_tokens,
                input_batch.num_scheduled_tokens,
                input_batch.query_start_loc_np,
                prefill_lens,
                computed_prefill_lens + 1,  # +1 to consider the skew in eagle
            )

        # Postprocess results and update request states.
        # NOTE: This is intentionally done after creating the AsyncOutput,
        # ensuring that `copy_event` is recorded before calling postprocess.
        # This sequencing may slightly reduce latency as async D2H copy does not
        # need to wait for the postprocess to finish.
        mtp_state_update_start = self._step_profiler.start_context(mtp_profile_ctx)
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
            cu_num_logits=(
                input_batch.cu_num_logits if can_defer_num_rejected else None
            ),
        )
        self._step_profiler.finish_context(
            mtp_profile_ctx, "target_state_update", mtp_state_update_start
        )
        if mtp_profile_ctx is not None:
            # Profiling is explicit and diagnostic-only. This fence turns the
            # target phase into a directly comparable wall measurement while
            # ordinary inference remains fence-free.
            mtp_profile_ctx["events"][-1][2].synchronize()
            mtp_profile_ctx["target_verifier_wall_cpu"] = (
                time.perf_counter() - mtp_profile_ctx["target_wall_start"]
            ) * 1000.0

        if self.speculator is not None:
            assert self.sampler is not None
            requires_host_token_state = bool(
                getattr(self.speculator, "requires_host_token_state", False)
            )
            # Let the target override the hidden state fed to the drafter
            # (e.g. DeepSeek V4 MTP needs the pre-hc_head residual). The
            # target returns a persistent buffer sized at max_num_batched_tokens;
            # slice to the active token count that propose() expects.
            spec_hidden_states = hidden_states
            if hasattr(self.model, "get_mtp_target_hidden_states"):
                pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()
                if pre_hc_hidden_states is not None:
                    spec_hidden_states = pre_hc_hidden_states[: hidden_states.shape[0]]  # type: ignore[union-attr]
            mtp_draft_start = self._step_profiler.start_context(mtp_profile_ctx)
            if self._ple_draft_ring is not None:
                # The committed state now ends at each request's bonus token.
                self._ple_draft_ring.publish_round(
                    input_batch.idx_mapping,
                    input_batch.num_reqs,
                    self.req_states.all_token_ids.gpu,
                    self.req_states.num_computed_tokens.gpu,
                    self.model_state.ngram_eos_token_id,
                )
            propose_extra_kwargs: dict[str, Any] = {}
            if next_spec_steps is not None and hasattr(
                self.speculator, "multi_step_decode"
            ):
                propose_extra_kwargs["active_spec_steps"] = next_spec_steps
            draft_tokens = self.speculator.propose(
                input_batch,
                attn_metadata,
                slot_mappings_by_layer,
                spec_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                self.req_states.last_sampled_tokens,
                self.req_states.next_prefill_tokens,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                mm_inputs=mm_inputs,
                output_copy_event=(
                    async_output.copy_event if requires_host_token_state else None
                ),
                sampled_token_ids_cpu=(
                    async_output.sampled_token_ids
                    if requires_host_token_state
                    else None
                ),
                num_sampled_tokens_cpu=(
                    async_output.num_sampled_tokens_np
                    if requires_host_token_state
                    else None
                ),
                all_token_ids_cpu=(
                    self.req_states.all_token_ids.get_cpu_view().numpy()
                    if requires_host_token_state
                    else None
                ),
                **propose_extra_kwargs,
            )
            self._step_profiler.finish_context(
                mtp_profile_ctx, "draft_total", mtp_draft_start
            )
            num_draft_tokens = None
            if hasattr(self.speculator, "next_num_draft_tokens"):
                num_draft_tokens = self.speculator.next_num_draft_tokens()
            if (
                num_draft_tokens != 0
                or not getattr(self.speculator, "skips_unused_draft_copy", False)
            ) and not getattr(self.speculator, "_wrote_req_state_draft_tokens", False):
                # (Inkling2 DSpark at width 0 hands no drafts on.)
                scatter_draft_tokens(
                    self.req_states.draft_tokens,
                    input_batch.idx_mapping,
                    draft_tokens,
                )
            self.draft_tokens_handler.set_draft_tokens(
                input_batch,
                draft_tokens,
                num_draft_tokens=num_draft_tokens,
            )

        if self.pp_handler is not None:
            # The drafter only runs on the last PP rank. Send its device-side
            # proposals with the sampled outputs so the first rank embeds the
            # actual drafts during the next target verification pass.
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
                draft_token_ids=(
                    self.req_states.draft_tokens[input_batch.idx_mapping]
                    if self.num_speculative_steps
                    else None
                ),
            )

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
        model_runner_output.kv_connector_output = kv_connector_output
        model_runner_output.mixed_prefill_timing = self.mixed_prefill_timer.finish()

        self._step_profiler.finish_context(
            mtp_profile_ctx,
            "total_gpu",
            None if mtp_profile_ctx is None else mtp_profile_ctx["total_gpu_start"],
        )
        self._step_profiler.report(mtp_profile_ctx)

        if self.use_async_scheduling:
            return async_output
        if self.use_pp and self.num_speculative_steps:
            model_runner_output.set_draft_token_ids(self.take_draft_token_ids())
        return async_output.get_output()

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.draft_tokens_handler.get_draft_tokens()

    @torch.inference_mode()
    @step_eplb_after()
    def pool(self) -> AsyncPoolingOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        self.execute_model_state = None

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)

        if not self.is_last_pp_rank:
            self.postprocess_num_computed_tokens(input_batch)
            return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

        assert self.pooling_runner is not None
        pooler_output, is_valid = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )

        # Build the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            kv_connector_output=kv_connector_output,
        )
        async_output = AsyncPoolingOutput(
            model_runner_output=model_runner_output,
            pooler_output=pooler_output,
            is_valid=is_valid,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        self.postprocess_num_computed_tokens(input_batch)
        if self.use_async_scheduling:
            return async_output
        return async_output.get_output()

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        torch.accelerator.synchronize()
        # CUDA graph managers own graph pools, captured outputs, and persistent
        # attention metadata. Drop both target and draft managers first.
        self.cudagraph_manager = None
        if hasattr(self, "_exec_meta_graphs"):
            self._exec_meta_graphs.clear()
        if hasattr(self, "_exec_meta_graph_warmed"):
            self._exec_meta_graph_warmed.clear()
        self._exec_meta_graph_pool = None
        self._exec_meta_prefill_len_gpu = None
        self._exec_meta_num_blocks_gpu = None
        self._exec_meta_rope_delta_gpu = None
        if hasattr(self, "_sm70_greedy_verify_graphs"):
            self._sm70_greedy_verify_graphs.clear()
        self._sm70_greedy_verify_pool = None
        if self._ple_offload_connector is not None:
            self._ple_offload_connector.close()
            self._ple_offload_connector = None
        self._ple_draft_ring = None
        speculator = getattr(self, "speculator", None)
        if speculator is not None and getattr(speculator, "draft_step_listener", None):
            speculator.draft_step_listener = None

        target_model = getattr(self, "model", None)
        speculator = getattr(self, "speculator", None)
        if speculator is not None:
            if hasattr(speculator, "query_cudagraph_manager"):
                speculator.query_cudagraph_manager = None
            draft_model = getattr(speculator, "model", None)
            if isinstance(draft_model, nn.Module):
                _detach_model_runtime_state(draft_model)
        if isinstance(target_model, nn.Module):
            _detach_model_runtime_state(target_model)

        if hasattr(self, "kv_caches"):
            self.kv_caches.clear()
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            del self.kv_cache_config
        free_before_shutdown(self.vllm_config)
        if hasattr(self, "model_state"):
            del self.model_state
        if speculator is not None:
            self.speculator = None
        if hasattr(self, "model"):
            del self.model

        if getattr(self, "_gc_frozen", False) and hasattr(gc, "unfreeze"):
            gc.unfreeze()
            self._gc_frozen = False
        gc.collect()
        vmm_state = getattr(self, "_vmm_kv_state", None)
        if vmm_state is not None:
            torch.accelerator.synchronize()
            for _, buf in vmm_state.buffers:
                buf.close()
            self._vmm_kv_state = None
        torch.accelerator.empty_cache()
        logger.debug("Cleaned up model weights, KV caches, and workspace")

    ########### EPLB methods start ###########
    @property
    def eplb_state(self):
        return self.eplb.state

    @eplb_state.setter
    def eplb_state(self, state) -> None:
        self.eplb.state = state

    @property
    def eep_eplb_suppressed(self) -> bool:
        return self.eplb.suppressed

    @eep_eplb_suppressed.setter
    def eep_eplb_suppressed(self, suppressed: bool) -> None:
        self.eplb.suppressed = suppressed

    def setup_eplb_from_mapping(
        self,
        expanded_physical_to_logical: torch.Tensor,
        old_num_physical_experts: int,
    ) -> None:
        self.eplb.setup_from_mapping(
            self.model,
            self.model_config,
            expanded_physical_to_logical,
            old_num_physical_experts,
        )

    ########### EPLB methods end ###########


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None
    aux_hidden_states: list[torch.Tensor] | None
    finished_req_ids: set[str]

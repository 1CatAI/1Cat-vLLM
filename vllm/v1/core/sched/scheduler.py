# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import os
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import vllm.envs as envs
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsManager,
)
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.cache import has_cache_references
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1 import v41_live
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import (
    KVCacheBlocks,
    KVCacheManager,
    KVPartialHitDriftError,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import is_lookahead_block_hashing_enabled
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.mixed_prefill import MixedPrefillBudget
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
    TokenTail,
)
from vllm.v1.core.sched.phase_separation import (
    Phase,
    PhaseConfig,
    PhaseCreditAllocator,
)
from vllm.v1.core.sched.pp_keep_batch import pp_keep_batch_decision
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.ddtree_payload import DDTreeDraftPayload
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.utils import record_function_or_nullcontext

# VLLM_V41_PREFILL_PIPELINE=1 (default off, with VLLM_V41_PP_AHEAD): a prefilling
# request may have one chunk per PP stage in flight instead of two.
_V41_PREFILL_PIPELINE = envs.VLLM_V41_PREFILL_PIPELINE == "1"
# VLLM_V41_FAST_READD=1 (default off): a running request that skipped the
# previous step gets the last _READD_TAIL tokens (TokenTail), not its history.
_V41_FAST_READD = envs.VLLM_V41_FAST_READD == "1"
_READD_TAIL = 512

logger = init_logger(__name__)


def _ddtree_debug_enabled() -> bool:
    return os.getenv("VLLM_DFLASH_DDTREE_DEBUG", "0") == "1"


def _ddtree_debug_log(message: str, *args: object) -> None:
    if _ddtree_debug_enabled():
        logger.info("DFlash DDTree debug: %s", message % args if args else message)


class Scheduler(SchedulerInterface):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self.observability_config = vllm_config.observability_config
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )
        self.prev_step_scheduled_req_ids: set[str] = set()

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens
            else self.scheduler_config.max_num_batched_tokens
        )
        self.adaptive_long_prefill_threshold = (
            self.scheduler_config.long_prefill_token_threshold_adaptive
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.mixed_prefill_budget = MixedPrefillBudget(
            self.max_num_scheduled_tokens,
            self.scheduler_config.mixed_prefill_step_latency_ms,
            self.scheduler_config.mixed_prefill_min_tokens,
        )
        self.mixed_prefill_enabled = current_platform.device_type == "cuda"
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        if self.vllm_config.kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.log_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = (
                self.vllm_config.kv_transfer_config.kv_load_failure_policy
            )
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        speculative_config = vllm_config.speculative_config
        # req_id -> latest DDTree payload returned by a dflash_ddtree drafter.
        self.ddtree_payloads_by_req_id: dict[str, DDTreeDraftPayload] = {}
        self.dflash_ddtree_tree_verify = (
            speculative_config is not None
            and speculative_config.use_dflash_ddtree()
            and not speculative_config.ddtree_disable_tree_verify
        )
        # A branched DDTree accept path is not necessarily a prefix of the
        # scheduled tree-token order. Attention-only models compact accepted
        # DDTree KV rows in the worker. Hybrid models still need equivalent
        # GDN/Mamba state compaction, so keep them on flat-chain-equivalent
        # payloads for now.
        self.dflash_ddtree_enable_hybrid_tree_state = (
            os.getenv("VLLM_DFLASH_DDTREE_ENABLE_HYBRID_TREE_STATE", "0") == "1"
        )
        self.dflash_ddtree_allow_branched_tree = self.dflash_ddtree_tree_verify and (
            not vllm_config.model_config.is_hybrid
            or self.dflash_ddtree_enable_hybrid_tree_state
        )
        _ddtree_debug_log(
            "init tree_verify=%s allow_branched=%s hybrid=%s hybrid_tree_state=%s",
            self.dflash_ddtree_tree_verify,
            self.dflash_ddtree_allow_branched_tree,
            vllm_config.model_config.is_hybrid,
            self.dflash_ddtree_enable_hybrid_tree_state,
        )
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        # requests skipped in waiting flow due async deps or constraints.
        self.skipped_waiting = create_request_queue(self.policy)
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # Finished requests that carry shm processor-cache references, per
        # client: request id -> whether the workers received the request. A
        # reference is balanced only by the workers' reads, so the frontend
        # gives back those of requests the workers never received. Sent with
        # the next outputs, see EngineCoreOutputs.finished_mm_requests.
        self.finished_mm_requests: dict[int, dict[str, bool]] = defaultdict(dict)

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Encoder-related.
        # Calculate encoder cache size if applicable
        supports_mm_inputs = mm_registry.supports_multimodal_inputs(
            vllm_config.model_config
        )
        mm_budget = (
            MultiModalBudget(vllm_config, mm_registry) if supports_mm_inputs else None
        )

        # NOTE: Text-only encoder-decoder models are implemented as
        # multi-modal models for convenience
        # Example: https://github.com/vllm-project/bart-plugin
        if self.is_encoder_decoder:
            assert mm_budget and len(mm_budget.mm_max_toks_per_item) <= 1, (
                "Encoder-decoder models are expected to implement the "
                "multimodal interface with at most one modality."
            )

        self.max_num_encoder_input_tokens = (
            mm_budget.encoder_compute_budget if mm_budget else 0
        )
        encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
        self.encoder_cache_manager = (
            EncoderDecoderCacheManager(cache_size=encoder_cache_size)
            if self.is_encoder_decoder
            else EncoderCacheManager(cache_size=encoder_cache_size)
        )

        self.use_eagle = False
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
        if speculative_config and speculative_config.use_eagle_kv_cache():
            self.use_eagle = True
        self.use_lookahead_block_hashes = is_lookahead_block_hashing_enabled(
            vllm_config
        )
        # Lookahead hashes prove the boundary token, so EAGLE needs no drop.
        self.use_eagle_block_drop = (
            self.use_eagle and not self.use_lookahead_block_hashes
        )

        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        self.hash_block_size = hash_block_size
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=self.use_eagle_block_drop,
            use_lookahead_block_hashes=self.use_lookahead_block_hashes,
            log_stats=self.log_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
            prefix_cache_retention_interval=self.cache_config.prefix_cache_retention_interval,
            partial_prefix_cache=self.cache_config.partial_prefix_cache,
            num_speculative_tokens=self.num_spec_tokens,
            retention_policy=self.cache_config.retention,
            enable_decode_ckpt=vllm_config.use_v2_model_runner,
        )
        # Bind GPU block pool to the KV connector. This must happen after
        # kv_cache_manager is constructed so block_pool is available.
        if self.connector is not None:
            self.connector.bind_gpu_block_pool(self.kv_cache_manager.block_pool)

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.pp_size = self.parallel_config.pipeline_parallel_size
        # VLLM_V41_PP_MICRO: PP micro-batches. With two or more decoding
        # requests, a request is never scheduled while one of its steps is in
        # flight and a step takes at most ceil(decoders / pp_size) of them, so
        # the decoders rotate through pp_size groups that fill the pipeline.
        self.v41_micro = self.use_pp and envs.VLLM_V41_PP_MICRO == "1"
        # VLLM_V41_PP_AHEAD (with PP_MICRO): a request with one step in flight
        # may be scheduled again (any earlier step, not only the previous one),
        # so each micro-batch's next step is queued before its round returns.
        self.v41_ahead = self.v41_micro and envs.VLLM_V41_PP_AHEAD == "1"
        self.v41_decode_protect = self.v41_micro and envs.VLLM_V41_DECODE_PROTECT == "1"
        self._v41_interleave_turn = 0
        self._v41_force_decode_once = False
        self._v41_inflight: dict[str, int] = {}
        self._v41_last_step: dict[str, int] = {}  # step id of the latest launch
        self._v41_step = 0
        self.use_v2_model_runner = vllm_config.use_v2_model_runner
        # VLLM_PP_KEEP_BATCH: keep the previous-step record across a fully
        # empty pipeline step, so a running request's history is not resent.
        # The runner takes the same decision (pp_keep_batch.py).
        self.pp_keep_batch = pp_keep_batch_decision(vllm_config)
        self._pp_keep_batch_kept_logged = False
        if self.pp_keep_batch:
            logger.info("VLLM_PP_KEEP_BATCH active: V1 synchronous PP retention")
        self.current_step = 0
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.mamba_cache_mode == "align"
        )
        self.balanced_prefill_chunks = envs.VLLM_BALANCED_PREFILL_CHUNKS
        # A Mamba state is materialized only when a scheduler chunk ends on
        # the Mamba group's own block grid. The global cache block size can be
        # much smaller in heterogeneous layouts (Qwen3.8 uses 16-token hashes
        # with an 816-token recurrent-state block), so it is not a valid grid.
        mamba_specs = [
            group.kv_cache_spec
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.kv_cache_spec, MambaSpec)
        ]
        mamba_state_block_sizes = {spec.block_size for spec in mamba_specs}
        assert len(mamba_state_block_sizes) <= 1, (
            "mamba align scheduling requires a single state block size, "
            f"got {sorted(mamba_state_block_sizes)}"
        )
        self.mamba_state_block_size = (
            next(iter(mamba_state_block_sizes)) if mamba_state_block_sizes else None
        )
        if self.need_mamba_block_aligned_split:
            self.mixed_prefill_budget.block_size = self.mamba_state_block_size
        # Sparse admission only retains replay/shared-prefix and periodic
        # boundaries. Materializing discarded states must not split the whole
        # model's prefill into one-state-block forwards. A joint cache boundary
        # can hold a recurrent state when it aligns with that state's grid.
        coordinator = self.kv_cache_manager.coordinator
        self.mamba_state_retention_interval = (
            self.cache_config.prefix_cache_retention_interval
            if self.need_mamba_block_aligned_split
            and self.mamba_state_block_size is not None
            and all(spec.mamba_cache_mode == "align" for spec in mamba_specs)
            and (
                (
                    getattr(coordinator, "lcm_block_size", self.mamba_state_block_size)
                    or self.mamba_state_block_size
                )
                % self.mamba_state_block_size
                == 0
            )
            else None
        )
        # Full-chunk recurrent states need dense boundaries under contention
        # to preserve concurrent decode throughput. A lone request still uses
        # sparse replay boundaries: forcing dense admission there changes its
        # prefix reuse and regresses speculative acceptance on warm repeats.
        self.mamba_dense_boundaries_on_contention = (
            self.mamba_state_retention_interval is not None
            and self.mamba_state_block_size is not None
            and self.mamba_state_block_size >= self.max_num_scheduled_tokens
        )
        # Phase scheduling changes admission/order only and is explicitly opt-in.
        self.phase_separation: PhaseCreditAllocator | None = None
        if self.scheduler_config.phase_separation:
            actual_block_size = (
                self.mamba_state_block_size or self.cache_config.block_size
            )
            if (
                self.scheduler_config.async_scheduling
                or self.parallel_config.pipeline_parallel_size != 1
                or self.is_encoder_decoder
                or vllm_config.model_config.is_multimodal_model
                or vllm_config.model_config.runner_type != "generate"
                or not self.scheduler_config.enable_chunked_prefill
                or self.max_num_scheduled_tokens
                < max(actual_block_size, self.max_num_running_reqs)
            ):
                raise ValueError(
                    "phase_separation requires synchronous PP1 chunked text generation "
                    "and a token budget covering all resident slots and one cache block"
                )
            assert self.scheduler_config.phase_decode_share is not None
            assert self.scheduler_config.phase_max_wait_ms is not None
            assert self.scheduler_config.phase_log_interval is not None
            self.phase_separation = PhaseCreditAllocator(
                PhaseConfig(
                    block_size=actual_block_size,
                    min_prefill_tokens=min(1024, self.max_num_scheduled_tokens),
                    max_prefill_tokens=self.max_num_scheduled_tokens,
                    decode_time_share=self.scheduler_config.phase_decode_share,
                    max_decode_wait_ms=self.scheduler_config.phase_max_wait_ms,
                    log_interval_steps=self.scheduler_config.phase_log_interval,
                )
            )
            logger.info(
                "Phase separation enabled (decode_share=%.4f, max_wait=%.0fms, "
                "block_size=%d)",
                self.phase_separation.config.decode_time_share,
                self.phase_separation.config.max_decode_wait_ms,
                self.phase_separation.config.block_size,
            )
        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        _cfg_split_mtp = self.scheduler_config.split_mtp_phase_pure
        _can_split_phase_pure = (
            self.phase_separation is None
            and not self.v41_ahead
            and not self.v41_micro
            and self.parallel_config.pipeline_parallel_size == 1
            and not self.is_encoder_decoder
            and vllm_config.model_config.runner_type == "generate"
            and self.scheduler_config.enable_chunked_prefill
        )
        self._split_mtp_phase_pure = _can_split_phase_pure and (
            _cfg_split_mtp is True
            or (
                _cfg_split_mtp is None
                and (
                    vllm_config.model_config.is_hybrid
                    or self.scheduler_config.mixed_prefill_step_latency_ms == 0
                )
            )
        )
        self._split_mtp_decode_steps_due = 0
        self._split_mtp_prefill_burst_tokens = 0
        self._split_mtp_skip_kv_step_advance = False
        self._split_mtp_force_decode_once = False
        self._split_mtp_concurrent_prefill_cap = min(
            self.scheduler_config.split_mtp_prefill_cap,
            self.max_num_scheduled_tokens,
        )
        # Preserve full-block (2048-tok) concurrent prefill alignment for
        # Flash-Next (QSA host-KV / HCX MoE where 2048 tok takes ~250 ms) and
        # non-hybrid models, while allowing dense hybrid models (e.g. Qwen3.8-27B
        # where 2048 tok at 64K stalls decode for >700 ms) to step down to
        # 1024/512 sub-block chunks under mamba_cache_mode="align".
        _kc = vllm_config.kernel_config
        self._split_mtp_preserve_block_floor = (
            not vllm_config.model_config.is_hybrid
            or bool(getattr(_kc, "qsa_host_kv", False))
            or bool(getattr(_kc, "sm70_hcx", False))
        )

        self.enable_return_routed_experts = (
            vllm_config.model_config.enable_return_routed_experts
        )

        if self.enable_return_routed_experts:
            assert self.dcp_world_size == 1 and self.pcp_world_size == 1, (
                "enable_return_routed_experts does not support context parallelism "
                "(dcp_world_size > 1 or pcp_world_size > 1)"
            )

            self.routed_experts_mgr = RoutedExpertsManager(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
            )
            # Block-ID snapshot taken at schedule time (before forward),
            # so update_from_output can read slot data even if a later
            # schedule() frees the blocks (async scheduling race).
            self._re_block_ids: dict[str, list[int]] = {}

        self._pause_state: PauseState = PauseState.UNPAUSED

    @staticmethod
    def _ddtree_payload_is_flat_chain(payload: object) -> bool:
        is_flat_chain = getattr(payload, "is_flat_chain", None)
        if callable(is_flat_chain):
            return bool(is_flat_chain())
        flat = getattr(payload, "flat_draft_token_ids", ())
        tree = getattr(payload, "tree_token_ids", ())
        parents = tuple(getattr(payload, "parent_indices", ()))
        depths = tuple(getattr(payload, "node_depths", ()))
        num_nodes = len(tree)
        expected_parents = () if num_nodes == 0 else (-1,) + tuple(range(num_nodes - 1))
        expected_depths = tuple(range(1, num_nodes + 1))
        return (
            tuple(tree) == tuple(flat)
            and parents == expected_parents
            and depths == expected_depths
        )

    def _ddtree_payload_for_tree_schedule(
        self,
        request: Request,
    ) -> DDTreeDraftPayload | None:
        if not self.dflash_ddtree_tree_verify or not request.spec_token_ids:
            _ddtree_debug_log(
                "payload unavailable req=%s tree_verify=%s spec_len=%d",
                request.request_id,
                self.dflash_ddtree_tree_verify,
                len(request.spec_token_ids),
            )
            return None
        payload = self.ddtree_payloads_by_req_id.get(request.request_id)
        if payload is None:
            _ddtree_debug_log(
                "payload missing req=%s spec_len=%d",
                request.request_id,
                len(request.spec_token_ids),
            )
            return None
        if tuple(request.spec_token_ids) != getattr(
            payload, "flat_draft_token_ids", ()
        ):
            _ddtree_debug_log(
                "payload flat mismatch req=%s spec_len=%d flat_len=%d",
                request.request_id,
                len(request.spec_token_ids),
                len(getattr(payload, "flat_draft_token_ids", ())),
            )
            return None
        if (
            not self.dflash_ddtree_allow_branched_tree
            and not self._ddtree_payload_is_flat_chain(payload)
        ):
            _ddtree_debug_log(
                "payload rejected branched req=%s tree_len=%d flat_len=%d",
                request.request_id,
                len(getattr(payload, "tree_token_ids", ())),
                len(getattr(payload, "flat_draft_token_ids", ())),
            )
            return None
        _ddtree_debug_log(
            "payload ready req=%s tree_len=%d flat_len=%d is_flat=%s",
            request.request_id,
            len(getattr(payload, "tree_token_ids", ())),
            len(getattr(payload, "flat_draft_token_ids", ())),
            self._ddtree_payload_is_flat_chain(payload),
        )
        return payload

    @staticmethod
    def _ddtree_payload_max_output_tokens(payload: object) -> int:
        node_depths = tuple(getattr(payload, "node_depths", ()))
        if not node_depths:
            return 1
        return max(int(depth) for depth in node_depths) + 1

    @staticmethod
    def _remaining_output_tokens(request: Request) -> int:
        return max(
            0,
            request.max_tokens
            - request.num_output_tokens
            - request.num_output_placeholders,
        )

    def _short_prompt_chunk_cap(self, num_uncached_tokens: int) -> int:
        """Chunk cap for a request taken from the waiting queue.

        Its uncached prompt part decides: below short_prompt_threshold the
        prefill runs in short_prompt_chunk_tokens chunks, which shorten the
        pipeline fill and drain; longer prefills keep the whole budget.
        """
        if 0 < num_uncached_tokens < self.scheduler_config.short_prompt_threshold:
            return self.scheduler_config.short_prompt_chunk_tokens
        return 0

    def _balanced_prefill_chunk(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        """Cap a prefill chunk so the prompt's remaining chunks are equal.

        With VLLM_BALANCED_PREFILL_CHUNKS=1, a prompt needing n chunks of at
        most `num_new_tokens` is split into n near-equal chunks instead of
        n - 1 full ones and a short tail. On models whose prefill step has a
        fixed floor (e.g. streaming host-resident experts over PCIe every
        step), the short tail step otherwise costs a full step.
        """
        if not self.balanced_prefill_chunks or num_new_tokens <= 0:
            return num_new_tokens
        remaining = (
            max(request.num_prompt_tokens, request.num_tokens - 1) - num_computed_tokens
        )
        if remaining <= num_new_tokens:
            return num_new_tokens
        unit = (
            self.mamba_state_block_size or self.cache_config.block_size
            if self.need_mamba_block_aligned_split
            else self.cache_config.block_size
        )
        chunks = cdiv(remaining, num_new_tokens)
        balanced = cdiv(cdiv(remaining, chunks), unit) * unit
        return min(num_new_tokens, balanced)

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # `request.num_tokens - 1` extends prefill handling to resumed requests
        # replaying output tokens while leaving ordinary decode untouched.
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if start >= prefill_end:
            return num_new_tokens

        block_size = (
            self.mamba_state_block_size
            if self.mamba_state_block_size is not None
            else self.cache_config.block_size
        )
        # Prefix lookup is capped at n - 1. Flooring from n would register an
        # unreachable state whenever the request length is block aligned.
        last_token = request.num_tokens - 1
        last_cache_position = last_token - last_token % block_size
        if self.use_eagle_block_drop:
            last_cache_position = max(last_cache_position - block_size, 0)

        end = start + num_new_tokens
        # The rest of the prompt fits this step and no tail checkpoint is
        # wanted: do not split it at the last cacheable (replay) boundary.
        # However, if `start` is mid-block (e.g. partial prefix cache hit) and
        # `end` crosses the block boundary, we must still stop at that boundary
        # so the stale mid-block Mamba state is not cached under a full-block
        # hash.
        next_block_boundary = (start // block_size + 1) * block_size
        crosses_partial_block = (start % block_size != 0) and (
            end > next_block_boundary
        )
        skip_tail = (
            end >= prefill_end
            and not crosses_partial_block
            and not getattr(self.cache_config, "mamba_tail_checkpoint", True)
        )
        if skip_tail:
            last_cache_position = 0
        if end < prefill_end:
            aligned_end = end // block_size * block_size
            # Only take the aligned end when it advances past `start`. Otherwise
            # this returns 0, the caller treats that as "cannot schedule", and
            # the request is skipped on every step while it holds its KV blocks
            # and encoder-cache entries. The condition recurs whenever the chunk
            # available this step is shorter than one state block -- e.g. when
            # the encoder-cache gate caps it just before an image placeholder --
            # so the request starves indefinitely. Scheduling the shorter,
            # unaligned chunk only skips this block's Mamba state checkpoint, and
            # it cannot straddle two state blocks because `aligned_end <= start`
            # implies `end < next_block_boundary`.
            if aligned_end > start:
                end = aligned_end

        # The align allocator only materializes the state at the chunk end.
        # Stop at every *retained* boundary so none is admitted with a null
        # state, while batching across the discarded interior states.
        retention_interval = getattr(self, "mamba_state_retention_interval", None)
        if getattr(self, "mamba_dense_boundaries_on_contention", False) and (
            len(self.running) + len(self.waiting) > 1
        ):
            retention_interval = None
        if retention_interval is None:
            retained_boundaries = [(start // block_size + 1) * block_size]
        else:
            coordinator = self.kv_cache_manager.coordinator
            replay_alignment = getattr(coordinator, "lcm_block_size", block_size)
            retained_boundaries = (
                []
                if skip_tail
                else list(coordinator.get_replay_boundaries(request, replay_alignment))
            )
            if retention_interval:
                retained_boundaries.append(
                    (start // retention_interval + 1) * retention_interval
                )
            if req_boundaries := getattr(request, "prefix_cache_boundaries", None):
                for b in req_boundaries:
                    if b > 0 and b % block_size == 0:
                        retained_boundaries.append(b)
        end = min(
            (
                stop
                for stop in (
                    *retained_boundaries,
                    last_cache_position,
                    getattr(request, "shared_prefix_boundary", 0)
                    // block_size
                    * block_size,
                    *(
                        self.kv_cache_manager.partial_prefix_stops(request, start, end)
                        if getattr(self.kv_cache_manager, "partial_cache", None)
                        else ()
                    ),
                )
                if start < stop < end
            ),
            default=end,
        )
        return max(end - start, 0)

    def schedule(self) -> SchedulerOutput:
        self.current_step += 1
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Preserve decode capacity even if a running partial prefill precedes a
        # resident in FCFS order. Replay after preemption counts as prefill too.
        prefill_remaining = {
            r.request_id: max(
                0, max(r.num_prompt_tokens, r.num_tokens - 1) - r.num_computed_tokens
            )
            for r in self.running
        }
        resident_tokens = {
            r.request_id: max(
                0,
                r.num_tokens_with_spec
                + r.num_output_placeholders
                - r.num_computed_tokens,
            )
            for r in self.running
            if prefill_remaining[r.request_id] == 0
            and r.num_output_tokens > 0
            and self.current_step >= r.next_decode_eligible_step
        }
        resident_tokens = {rid: n for rid, n in resident_tokens.items() if n > 0}
        # Phase decision.
        #
        # charge_elapsed must run **before** next_phase: in the other order the
        # credit lags by a step, so credit earned by a prefill step only shows up
        # two steps later, and after crossing zero it takes two consecutive
        # prefill steps to recover -- one prefill step is wasted (measured share
        # 33% -> 23%).
        phase: Phase | None = None
        if self.phase_separation is not None:
            _now = time.monotonic()
            self.phase_separation.charge_elapsed(_now)
            # A request that just finished prefill and has not produced its
            # first token is the one most in need of service: the client has
            # already waited through the whole prompt, and holding it back any
            # longer reads as "stuck".
            eligible_running = [
                r
                for r in self.running
                if self.current_step >= r.next_decode_eligible_step
                and r.num_tokens_with_spec + r.num_output_placeholders
                > r.num_computed_tokens
            ]
            _fresh = any(
                prefill_remaining[r.request_id] == 0 and r.num_output_tokens == 0
                for r in eligible_running
            )
            phase = self.phase_separation.next_phase(
                has_decode=any(
                    prefill_remaining[r.request_id] == 0 for r in eligible_running
                ),
                has_prefill=any(
                    prefill_remaining[r.request_id] > 0 for r in eligible_running
                ),
                now=_now,
                fresh_decode=_fresh,
                has_waiting=bool(self.waiting or self.skipped_waiting)
                and len(self.running) < self.max_num_running_reqs,
            )
            if phase is not None:
                self.phase_separation.begin_phase(phase, _now)
        _split_mtp_both_active = False
        _concurrent_prefill_burst_target = 1024
        reserved_tail_tokens = 0
        if self._split_mtp_phase_pure and self.phase_separation is None:
            _force_decode = self._split_mtp_force_decode_once
            self._split_mtp_force_decode_once = False
            _schedulable_running = [
                r
                for r in self.running
                if self.current_step >= r.next_decode_eligible_step
                and not (
                    r.num_output_placeholders > 0
                    and r.num_computed_tokens + 2 - r.num_output_placeholders
                    >= r.num_prompt_tokens + r.max_tokens
                )
                and (
                    r.num_tokens_with_spec
                    + r.num_output_placeholders
                    - r.num_computed_tokens
                    > 0
                )
                and self.max_model_len - 1 - r.num_computed_tokens > 0
            ]
            _has_decode = any(
                prefill_remaining[r.request_id] == 0 for r in _schedulable_running
            )
            _has_running_prefill = any(
                prefill_remaining[r.request_id] > 0 for r in _schedulable_running
            )
            _has_waiting = (
                bool(self.waiting or self.skipped_waiting)
                and len(self.running) < self.max_num_running_reqs
            )
            _has_prefill = _has_running_prefill or _has_waiting
            if _has_decode and _has_prefill:
                _split_mtp_both_active = True
                if _force_decode or self._split_mtp_decode_steps_due > 0:
                    phase = Phase.DECODE
                else:
                    phase = Phase.PREFILL
                    _short_tail_cap = min(
                        512, self._split_mtp_concurrent_prefill_cap // 4
                    )
                    pending_tail_tokens = {
                        r.request_id: remaining
                        for r in _schedulable_running
                        if 0
                        < (remaining := prefill_remaining[r.request_id])
                        <= _short_tail_cap
                    }
                    reserved_tail_tokens = sum(pending_tail_tokens.values())
                    _max_prefill_computed = max(
                        (
                            r.num_computed_tokens
                            for r in _schedulable_running
                            if prefill_remaining[r.request_id] > 0
                        ),
                        default=0,
                    )
                    # Preserve full-block chunk alignment on Flash-Next / large-block
                    # non-hybrid pools, while letting dense hybrid models (e.g. 27B)
                    # step down to 1024/512 chunks at long context to bound stalls.
                    _block_aligned_floor = (
                        max(
                            self.cache_config.block_size,
                            self.mamba_state_block_size or 0,
                        )
                        if self._split_mtp_preserve_block_floor
                        else 0
                    )
                    if _max_prefill_computed >= 49152:
                        _concurrent_cap = min(
                            self._split_mtp_concurrent_prefill_cap,
                            max(512, _block_aligned_floor),
                        )
                    elif _max_prefill_computed >= 16384:
                        _concurrent_cap = min(
                            self._split_mtp_concurrent_prefill_cap,
                            max(1024, _block_aligned_floor),
                        )
                    else:
                        _concurrent_cap = self._split_mtp_concurrent_prefill_cap
                    _concurrent_prefill_burst_target = min(1024, _concurrent_cap)
                    token_budget = min(token_budget, _concurrent_cap)
            else:
                self._split_mtp_decode_steps_due = 0
                self._split_mtp_prefill_burst_tokens = 0
        # A prefill step must complete within one phase, or the wait the guard
        # promises (`max_decode_wait_ms + one prefill step`) does not hold.
        # `prefill_chunk_cap` is derived from measured ms/token, so it narrows
        # automatically at long context.
        if self.phase_separation is not None and phase is Phase.PREFILL:
            _chunk_cap = self.phase_separation.prefill_chunk_cap()
            if _chunk_cap < token_budget:
                token_budget = _chunk_cap
        control_mixed_prefill = (
            self.phase_separation is None
            and not self._split_mtp_phase_pure
            and self.mixed_prefill_enabled
            and bool(resident_tokens)
            and self.scheduler_config.mixed_prefill_step_latency_ms > 0
            and self.scheduler_config.enable_chunked_prefill
            and not self.scheduler_config.disable_chunked_mm_input
            and self.parallel_config.pipeline_parallel_size == 1
            and not self.is_encoder_decoder
        )

        def limit_prefill(req_id: str, tokens: int) -> int:
            if not control_mixed_prefill or prefill_remaining.get(req_id, 0) <= 0:
                return tokens
            used = sum(
                min(n, prefill_remaining.get(rid, 0))
                for rid, n in num_scheduled_tokens.items()
            )
            reserve = sum(
                n
                for rid, n in resident_tokens.items()
                if rid not in num_scheduled_tokens
            )
            return max(
                0,
                min(
                    tokens,
                    self.mixed_prefill_budget.budget - used,
                    token_budget - reserve,
                ),
            )

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        scheduled_ddtree_payloads: dict[str, DDTreeDraftPayload] = {}

        # For logging.
        scheduled_timestamp = time.monotonic()

        if self._split_mtp_skip_kv_step_advance:
            self._split_mtp_skip_kv_step_advance = False
        else:
            self.kv_cache_manager.new_step_starts()

        # `long_prefill_token_threshold` exists to stop a long prefill from
        # starving other requests of the token budget. When it is the only
        # request there is nobody to starve, so let it use the whole budget.
        num_eligible_reqs = (
            len(self.running) + len(self.waiting) + len(self.skipped_waiting)
        )
        long_prefill_token_threshold = (
            self.scheduler_config.long_prefill_token_threshold
            if num_eligible_reqs > 1
            else 0
        )
        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
            # Floor the cap at a fair share of the token budget so it never
            # cuts a request below max_num_scheduled_tokens / num requests.
            long_prefill_token_threshold = max(
                long_prefill_token_threshold,
                self.max_num_scheduled_tokens // num_eligible_reqs,
            )

        # Keep resident phases pure. Waiting/resumed recovery is allowed to
        # follow the existing cache protocol and is classified after admission.
        _phase_filter = phase is not None and (
            self.phase_separation is not None or self._split_mtp_phase_pure
        )

        # Even share of the budget on sweep steps.
        #
        # The scheduler walks `self.running` in arrival order and spends the
        # token budget as it goes. A request that just finished prefill sits at
        # the back, while long-output requests at the front consume the whole
        # budget, so the new request is never scheduled and the client sees its
        # prompt complete with no output.
        #
        # Fix: a sweep step splits the output budget **evenly** across every
        # pending decode request. `self.running` order is left alone (preemption
        # pops from the tail), and the split is done with a per-request quota.
        _sweep_quota = 0
        if (
            self.phase_separation is not None
            and phase is Phase.DECODE
            and self.phase_separation.due_for_sweep()
        ):
            _pending = [
                r.request_id
                for r in self.running
                if prefill_remaining.get(r.request_id, 0) == 0
                and self.current_step >= r.next_decode_eligible_step
                and r.num_tokens_with_spec + r.num_output_placeholders
                > r.num_computed_tokens
            ]
            # Quota is the step budget divided evenly, capped by the
            # per-request ceiling scheduler_config reserves for multi-request
            # steps -- otherwise a single request could get a wider slot
            # than usual.
            _sweep_quota = self.phase_separation.sweep_share(_pending, token_budget)
            if _sweep_quota:
                _est = self.scheduler_config.max_num_batched_tokens // max(
                    1, len(self.running)
                )
                _sweep_quota = min(_sweep_quota, _est)
            self.phase_separation.clear_sweep()

        micro_cap = 0
        micro_decodes = 0
        v41_ahead_ids: set[str] = set()
        idle_decoders = self.v41_ahead and any(
            prefill_remaining[r.request_id] == 0
            and r.num_output_tokens > 0
            and not self._v41_inflight.get(r.request_id)
            for r in self.running
        )
        if self.v41_micro:
            decoders = sum(
                1
                for r in self.running
                if prefill_remaining[r.request_id] == 0 and r.num_output_tokens > 0
            )
            if decoders >= 2:
                pp_size = self.parallel_config.pipeline_parallel_size
                micro_cap = -(-decoders // pp_size)

        # Requests scheduled ahead run on every stage in launch order and each
        # waits for its own round on the GPU: pick them in the order their
        # rounds come back (oldest in-flight step first), else a request whose
        # round is back waits behind one whose round is not (head-of-line).
        ahead_allowed: set[str] | None = None
        # Steps in flight per decoding request under VLLM_V41_PP_AHEAD: two
        # only while the decoders do not fill the stages (a second step of a
        # full pipeline only waits for its round: 8 x 1K 41 vs 34 ms/round).
        # VLLM_V41_LIVE_FILE "dec_ahead" (diagnostic): 2 always two, 0 one.
        dec_mode = v41_live.get("dec_ahead", 1) if self.v41_ahead else 2
        dec_ahead_max = v41_live.get(
            "dec_ahead_max", 2 * self.parallel_config.pipeline_parallel_size
        )
        decoder_limit = 2
        if dec_mode == 0 or (dec_mode == 1 and micro_cap and decoders > dec_ahead_max):
            decoder_limit = 1
        active_decoders = sum(
            1 for r in self.running if prefill_remaining[r.request_id] == 0
        )
        _v41_both_active = False
        if (
            self.v41_decode_protect
            and phase is None
            and self._pause_state == PauseState.UNPAUSED
        ):
            _force_dec = self._v41_force_decode_once
            self._v41_force_decode_once = False
            pp_size = self.parallel_config.pipeline_parallel_size
            pf_limit = pp_size if _V41_PREFILL_PIPELINE else decoder_limit
            has_elig_prefill_running = any(
                prefill_remaining[r.request_id] > 0
                and self.current_step >= r.next_decode_eligible_step
                and (
                    not self.v41_ahead
                    or self._v41_inflight.get(r.request_id, 0) < pf_limit
                )
                for r in self.running
            )
            has_elig_waiting = (
                bool(self.waiting or self.skipped_waiting)
                and len(self.running) < self.max_num_running_reqs
            )
            has_prefill = has_elig_prefill_running or has_elig_waiting
            _v41_both_active = active_decoders > 0 and has_prefill
            if _force_dec or not has_prefill:
                phase = Phase.DECODE
                _phase_filter = True
            else:
                # Strict Prefill-First Pure Phase: complete all prefills at full
                # 4-stage pipeline budget without mixing decode, then run pure
                # FULL-graph decode at peak throughput.
                phase = Phase.PREFILL
                _phase_filter = True

        if self.v41_ahead and micro_cap:
            # Strict round robin over the decoders: each step takes the
            # micro_cap decoders whose latest launch is oldest (fewer than
            # two steps in flight). Requests in-flight order == launch order
            # == round-return order, and no request is passed over.
            waiting = sorted(
                (self._v41_last_step.get(r.request_id, 0), r.request_id)
                for r in self.running
                if prefill_remaining[r.request_id] == 0
                and r.num_output_tokens > 0
                and self._v41_inflight.get(r.request_id, 0) < decoder_limit
            )
            ahead_allowed = {rid for _, rid in waiting[:micro_cap]}

        self._v41_prepare_dspark_widths(ahead_allowed, prefill_remaining, phase)

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]

            remaining_prefill = prefill_remaining.get(request.request_id, 0)
            if _phase_filter and (
                (phase is Phase.DECODE and remaining_prefill > 0)
                or (phase is Phase.PREFILL and remaining_prefill == 0)
            ):
                req_index += 1
                continue

            if self.current_step < request.next_decode_eligible_step:
                req_index += 1
                continue

            micro_decode = False
            if self.v41_ahead:
                # At most two steps in flight per request, and a request is
                # scheduled ahead only when no decoder is idle (so the
                # micro-batches rotate instead of one running twice).
                inflight = self._v41_inflight.get(request.request_id, 0)
                decoder = (
                    prefill_remaining[request.request_id] == 0
                    and request.num_output_tokens > 0
                )
                # Prefill chunks do not wait for a round (their tokens are the
                # prompt's): up to one chunk per stage in flight, so a long
                # prompt keeps the whole pipeline busy.
                limit = (
                    self.parallel_config.pipeline_parallel_size
                    if prefill_remaining[request.request_id] > 0
                    and _V41_PREFILL_PIPELINE
                    else decoder_limit
                )
                if (
                    inflight >= limit
                    or (
                        decoder
                        and ahead_allowed is None
                        and inflight == 1
                        and idle_decoders
                    )
                    or (
                        ahead_allowed is not None
                        and decoder
                        and request.request_id not in ahead_allowed
                    )
                ):
                    req_index += 1
                    continue
            elif (
                self.v41_micro
                and request.num_output_placeholders > 0
                and (
                    micro_cap
                    or request.request_id not in self.prev_step_scheduled_req_ids
                )
            ):
                # A step of this request is in flight. Scheduling ahead of it is
                # only safe when that step was the previous one (the worker
                # corrects the optimistic positions from the previous step's
                # accepted counts); otherwise wait for its output.
                req_index += 1
                continue
            if micro_cap:
                micro_decode = prefill_remaining[request.request_id] == 0
                if micro_decode and micro_decodes >= micro_cap:
                    req_index += 1
                    continue

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if (
                num_new_tokens < 0
                and self.use_pp
                and not self.scheduler_config.async_scheduling
            ):
                # PP>1 without async scheduling: a verify step of this request
                # is still in flight. Scheduling counted its draft rows as
                # computed, but its sampled tokens are not appended yet, so the
                # count goes negative. Same case as 1.(1) below: wait for it.
                req_index += 1
                continue
            ddtree_payload_for_tree_schedule = self._ddtree_payload_for_tree_schedule(
                request
            )
            ddtree_payload_fits_output_budget = True
            if ddtree_payload_for_tree_schedule is not None:
                flat_len = len(request.spec_token_ids)
                tree_len = len(
                    getattr(ddtree_payload_for_tree_schedule, "tree_token_ids", ())
                )
                tree_num_new_tokens = num_new_tokens + max(0, tree_len - flat_len)
                tree_max_output_tokens = self._ddtree_payload_max_output_tokens(
                    ddtree_payload_for_tree_schedule
                )
                remaining_output_tokens = self._remaining_output_tokens(request)
                threshold = long_prefill_token_threshold
                max_len_tokens = self.max_model_len - 1 - request.num_computed_tokens
                _ddtree_debug_log(
                    "schedule candidate req=%s base_new=%d tree_new=%d "
                    "flat_len=%d tree_len=%d token_budget=%d threshold=%d "
                    "max_len_tokens=%d remaining_output=%d tree_max_output=%d",
                    request.request_id,
                    num_new_tokens,
                    tree_num_new_tokens,
                    flat_len,
                    tree_len,
                    token_budget,
                    threshold,
                    max_len_tokens,
                    remaining_output_tokens,
                    tree_max_output_tokens,
                )
                ddtree_payload_fits_output_budget = (
                    tree_max_output_tokens <= remaining_output_tokens
                )
                if (
                    tree_len > flat_len
                    and ddtree_payload_fits_output_budget
                    and (threshold <= 0 or tree_num_new_tokens <= threshold)
                    and tree_num_new_tokens <= token_budget
                    and tree_num_new_tokens <= max_len_tokens
                ):
                    num_new_tokens = tree_num_new_tokens
                    _ddtree_debug_log(
                        "schedule expanded req=%s num_new=%d",
                        request.request_id,
                        num_new_tokens,
                    )
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            if 0 < request.prefill_chunk_cap < num_new_tokens:
                num_new_tokens = request.prefill_chunk_cap
            # Sweep step: every pending decode request gets a channel of the
            # **same width**, so none can take more than its share. Long-output
            # requests come first but are capped at the even share too, leaving
            # the remainder for the new requests behind them.
            if _sweep_quota > 0 and prefill_remaining.get(request.request_id, 0) == 0:
                num_new_tokens = min(num_new_tokens, _sweep_quota)
            # Finish admitted short tails in the prefill step they earned.
            # A long request earlier in FCFS order may otherwise consume the
            # whole cap repeatedly while those tails keep decoders waiting.
            step_budget = token_budget
            if reserved_tail_tokens:
                tail = pending_tail_tokens.pop(request.request_id, 0)
                reserved_tail_tokens -= tail
                if not tail:
                    step_budget = max(0, step_budget - reserved_tail_tokens)
            num_new_tokens = min(num_new_tokens, step_budget)
            num_new_tokens = self._balanced_prefill_chunk(
                request, request.num_computed_tokens, num_new_tokens
            )

            num_new_tokens = limit_prefill(request.request_id, num_new_tokens)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
            )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=1 if self.use_eagle else 0,
                )

            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )
            if ddtree_payload_for_tree_schedule is not None:
                flat_len = len(request.spec_token_ids)
                tree_len = len(
                    getattr(ddtree_payload_for_tree_schedule, "tree_token_ids", ())
                )
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if flat_len < num_scheduled_spec_tokens < tree_len:
                    _ddtree_debug_log(
                        "schedule restoring flat req=%s scheduled_spec=%d "
                        "flat_len=%d tree_len=%d num_new_before=%d",
                        request.request_id,
                        num_scheduled_spec_tokens,
                        flat_len,
                        tree_len,
                        num_new_tokens,
                    )
                    num_new_tokens -= num_scheduled_spec_tokens - flat_len

            if num_new_tokens <= 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                        self.running.remove(preempted_req)
                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            token_budget += num_scheduled_tokens.pop(preempted_req_id)
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            scheduled_ddtree_payloads.pop(preempted_req_id, None)
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                            req_index -= 1
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1
            micro_decodes += micro_decode
            if self.v41_ahead and request.num_output_placeholders > 0:
                v41_ahead_ids.add(request_id)

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    ddtree_payload = self._ddtree_payload_for_tree_schedule(request)
                    ddtree_tree_token_ids = (
                        getattr(ddtree_payload, "tree_token_ids", ())
                        if ddtree_payload is not None
                        else ()
                    )
                    if (
                        ddtree_payload is not None
                        and ddtree_payload_fits_output_budget
                        and num_scheduled_spec_tokens == len(ddtree_tree_token_ids)
                    ):
                        spec_token_ids = list(ddtree_tree_token_ids)
                        scheduled_ddtree_payloads[request_id] = ddtree_payload
                        _ddtree_debug_log(
                            "scheduled tree req=%s spec_len=%d",
                            request_id,
                            len(spec_token_ids),
                        )
                    else:
                        spec_token_ids = list(
                            request.spec_token_ids[:num_scheduled_spec_tokens]
                        )
                        _ddtree_debug_log(
                            "scheduled flat req=%s spec_len=%d tree_len=%d",
                            request_id,
                            len(spec_token_ids),
                            len(ddtree_tree_token_ids),
                        )
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
                    if (
                        ddtree_payload is not None
                        and ddtree_payload_fits_output_budget
                        and tuple(spec_token_ids)
                        == getattr(ddtree_payload, "flat_draft_token_ids", ())
                    ):
                        scheduled_ddtree_payloads[request_id] = ddtree_payload

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []
                self.ddtree_payloads_by_req_id.pop(request_id, None)

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                # Allocate the encoder cache.
                for i in encoder_inputs_to_schedule:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)
                encoder_compute_budget = new_encoder_compute_budget
            if external_load_encoder_input:
                for i in external_load_encoder_input:
                    self.encoder_cache_manager.allocate(request, i)
                    if self.ec_connector is not None:
                        self.ec_connector.update_state_after_alloc(request, i)

        # Record the LoRAs in scheduled_running_reqs
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Work-conserving safety net: if a pure DECODE interleaved slot found
        # no runnable decoder (e.g. KV block pressure), allow waiting/prefill.
        if (
            self.v41_decode_protect
            and phase is Phase.DECODE
            and not num_scheduled_tokens
            and active_decoders == 0
        ):
            phase = Phase.PREFILL

        # Next, schedule the WAITING requests.
        # A pure DECODE phase admits **no** new requests: letting one in turns
        # the step back into a mixed batch and loses the FULL graph.
        if (
            not preempted_reqs
            and self._pause_state == PauseState.UNPAUSED
            and (phase is None or phase is Phase.PREFILL)
        ):
            step_skipped_waiting = create_request_queue(self.policy)

            while (self.waiting or self.skipped_waiting) and token_budget > 0:
                if len(self.running) == self.max_num_running_reqs:
                    break

                request_queue = self._select_waiting_queue_for_scheduling()
                assert request_queue is not None

                request = request_queue.peek_request()
                request_id = request.request_id

                # try to promote blocked statuses while traversing skipped queue.
                if self._is_blocked_waiting_status(
                    request.status
                ) and not self._try_promote_blocked_waiting_request(request):
                    if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                        logger.debug(
                            "%s is still in WAITING_FOR_REMOTE_KVS state.",
                            request_id,
                        )
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                # Under async scheduling with multiple steps in flight, do not
                # resume a preempted request until its stale in-flight steps
                # have drained; otherwise the returning stale output collides
                # with the resumed run.
                if (
                    self.scheduler_config.async_scheduling
                    and request.status == RequestStatus.PREEMPTED
                    and request.num_in_flight_steps > 0
                ):
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                # Check that adding the request still respects the max_loras
                # constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    _wait_snap = getattr(
                        self.kv_cache_manager,
                        "should_wait_for_inflight_snapshot",
                        None,
                    )
                    if num_scheduled_tokens and _wait_snap is not None:
                        _leaders = [
                            (
                                r,
                                r.num_computed_tokens,
                                r.num_computed_tokens
                                + num_scheduled_tokens[r.request_id],
                            )
                            for r in self.running
                            if r.request_id in num_scheduled_tokens
                            and r.num_computed_tokens < r.num_prompt_tokens
                        ]
                        if _wait_snap(request, _leaders):
                            request_queue.pop_request()
                            step_skipped_waiting.prepend_request(request)
                            continue
                    # Get locally-cached tokens.
                    new_computed_blocks, num_new_local_computed_tokens = (
                        self.kv_cache_manager.get_computed_blocks(request)
                    )

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, num_new_local_computed_tokens
                            )
                        )
                        if request.skip_reading_prefix_cache:
                            ext_tokens, load_kv_async = 0, False

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            request_queue.pop_request()
                            step_skipped_waiting.prepend_request(request)
                            continue

                        num_external_computed_tokens = ext_tokens

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats is not None:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                new_encoder_compute_budget = encoder_compute_budget

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                else:
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    request.prefill_chunk_cap = self._short_prompt_chunk_cap(
                        num_new_tokens
                    )
                    if 0 < long_prefill_token_threshold < num_new_tokens:
                        num_new_tokens = long_prefill_token_threshold
                    if 0 < request.prefill_chunk_cap < num_new_tokens:
                        num_new_tokens = request.prefill_chunk_cap

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, token_budget)
                    assert num_new_tokens > 0
                    num_new_tokens = self._balanced_prefill_chunk(
                        request, num_computed_tokens, num_new_tokens
                    )
                    prefill_remaining[request.request_id] = max(
                        0,
                        max(request.num_prompt_tokens, request.num_tokens - 1)
                        - num_computed_tokens,
                    )
                    num_new_tokens = limit_prefill(request.request_id, num_new_tokens)
                    if num_new_tokens == 0:
                        break

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=1 if self.use_eagle else 0,
                        )
                        if num_new_tokens == 0:
                            # The request cannot be scheduled.
                            break

                # Skip block alignment when setting up async receive (no local work).
                if self.need_mamba_block_aligned_split and not load_kv_async:
                    num_new_tokens = self._mamba_block_aligned_split(
                        request,
                        num_new_tokens,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                    )
                    if num_new_tokens == 0:
                        break

                # Handles an edge case when P/D Disaggregation
                # is used with Spec Decoding where an
                # extra block gets allocated which
                # creates a mismatch between the number
                # of local and remote blocks.
                limit_lookahead_tokens = load_kv_async and self.use_eagle
                effective_lookahead_tokens = (
                    0 if limit_lookahead_tokens else self.num_lookahead_tokens
                )

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                # A stale partial-prefix hit surfaces here, from the redirect.
                # Drop it and requeue: the request recomputes from scratch
                # instead of failing, and popping before the requeue keeps the
                # loop from spinning on the same request.
                try:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_new_computed_tokens=num_new_local_computed_tokens,
                        new_computed_blocks=new_computed_blocks,
                        num_lookahead_tokens=effective_lookahead_tokens,
                        num_external_computed_tokens=num_external_computed_tokens,
                        delay_cache_blocks=load_kv_async,
                        num_encoder_tokens=num_encoder_tokens,
                        full_sequence_must_fit=self.scheduler_reserve_full_isl,
                    )
                except KVPartialHitDriftError as e:
                    self._recover_partial_hit_drift(e.request, e.entry)
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                if new_blocks is None:
                    # The request cannot be scheduled.

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request_id),
                        num_external_computed_tokens,
                    )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                    ):
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=request.num_preemptions > 0,
                        )

                request = request_queue.pop_request()
                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    step_skipped_waiting.prepend_request(request)
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    prefill_remaining[request.request_id] = max(
                        0,
                        max(request.num_prompt_tokens, request.num_tokens - 1)
                        - num_computed_tokens,
                    )
                    continue

                self.running.append(request)
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                prefill_remaining[request.request_id] = max(
                    0,
                    max(request.num_prompt_tokens, request.num_tokens - 1)
                    - num_computed_tokens,
                )
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    # Allocate the encoder cache.
                    for i in encoder_inputs_to_schedule:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)
                    encoder_compute_budget = new_encoder_compute_budget
                # Allocate for external load encoder cache
                if external_load_encoder_input:
                    for i in external_load_encoder_input:
                        self.encoder_cache_manager.allocate(request, i)
                        if self.ec_connector is not None:
                            self.ec_connector.update_state_after_alloc(request, i)

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_waiting:
                self.skipped_waiting.prepend_requests(step_skipped_waiting)

        # Deadlock-breaker (#1285): when nothing is running and nothing could
        # be scheduled this step, deferred/waiting requests holding pre-allocated
        # GPU KV blocks (not actively in WAITING_FOR_REMOTE_KVS) can starve the
        # head waiting request indefinitely. Evict the lowest-priority
        # block-holding waiting request so forward progress is guaranteed.
        if (
            not self.running
            and not num_scheduled_tokens
            and not preempted_reqs
            and (self.waiting or self.skipped_waiting)
        ):
            victim: Request | None = None
            for queue in (self.skipped_waiting, self.waiting):
                for req in reversed(list(queue)):
                    if req.status != RequestStatus.WAITING_FOR_REMOTE_KVS and any(
                        bid != 0
                        for grp in self.kv_cache_manager.get_block_ids(req.request_id)
                        for bid in grp
                    ):
                        victim = req
                        break
                if victim is not None:
                    break
            if victim is not None:
                logger.warning_once(
                    "Breaking waiting-queue KV deadlock (#1285): releasing "
                    "pre-allocated blocks from deferred request %s so waiting "
                    "requests can make progress.",
                    victim.request_id,
                )
                self.kv_cache_manager.free(victim)
                victim.num_computed_tokens = 0
                victim.status = RequestStatus.WAITING

        if (
            self.v41_decode_protect
            and _v41_both_active
            and phase is Phase.PREFILL
            and not num_scheduled_tokens
            and not preempted_reqs
        ):
            self._split_mtp_skip_kv_step_advance = True
            self._v41_force_decode_once = True
            return self.schedule()

        if (
            _split_mtp_both_active
            and phase is Phase.PREFILL
            and not num_scheduled_tokens
            and not preempted_reqs
        ):
            # Waiting/running prefill could not allocate slots right now; run a
            # pure decode step immediately instead of emitting an empty step.
            self._split_mtp_decode_steps_due = 8
            self._split_mtp_skip_kv_step_advance = True
            self._split_mtp_force_decode_once = True
            return self.schedule()

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        if _split_mtp_both_active and total_num_scheduled_tokens > 0:
            if phase is Phase.DECODE:
                self._split_mtp_decode_steps_due = max(
                    0, self._split_mtp_decode_steps_due - 1
                )
                if self._split_mtp_decode_steps_due == 0:
                    self._split_mtp_prefill_burst_tokens = 0
            elif phase is Phase.PREFILL:
                self._split_mtp_prefill_burst_tokens += total_num_scheduled_tokens
                _short_tail_cap = min(512, self._split_mtp_concurrent_prefill_cap // 4)
                _unfinished_rems = [
                    rem
                    for rid, n in num_scheduled_tokens.items()
                    if (rem := prefill_remaining.get(rid, 0) - n) > 0
                ]
                _next_has_short_tail = any(
                    rem <= _short_tail_cap for rem in _unfinished_rems
                )
                if _next_has_short_tail:
                    self._split_mtp_decode_steps_due = 0
                elif (
                    self._split_mtp_prefill_burst_tokens
                    >= _concurrent_prefill_burst_target
                ):
                    if not _unfinished_rems:
                        self._split_mtp_decode_steps_due = 3
                    elif (
                        min(_unfinished_rems) <= self._split_mtp_concurrent_prefill_cap
                    ):
                        self._split_mtp_decode_steps_due = 2
                    else:
                        _block_aligned_floor = max(
                            self.cache_config.block_size,
                            self.mamba_state_block_size or 0,
                        )
                        self._split_mtp_decode_steps_due = (
                            4 if _block_aligned_floor >= 2048 else 8
                        )
                    self._split_mtp_prefill_burst_tokens = 0
                else:
                    self._split_mtp_decode_steps_due = 2
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Get the longest common prefix among all requests in the running queue.
        # This can be potentially used for cascade attention.
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        with record_function_or_nullcontext("schedule: get_num_common_prefix_blocks"):
            if self.running:
                any_request_id = self.running[0].request_id
                num_common_prefix_blocks = (
                    self.kv_cache_manager.get_num_common_prefix_blocks(any_request_id)
                )

        # Construct the scheduler output.
        if self.use_v2_model_runner:
            scheduled_new_reqs = scheduled_new_reqs + scheduled_resumed_reqs
            scheduled_resumed_reqs = []
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req._all_token_ids,
                )
                for req in scheduled_new_reqs
            ]
        else:
            new_reqs_data = [
                NewRequestData.from_request(
                    req, req_to_new_blocks[req.request_id].get_block_ids()
                )
                for req in scheduled_new_reqs
            ]
        # The workers fetch the shm processor-cache items of every new request
        # in this output, which balances their references. Set here rather
        # than when the request was taken from the waiting queue: schedule()
        # can still raise before this output exists.
        for req in scheduled_new_reqs:
            req.sent_to_workers = True

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                scheduled_resumed_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Record the request ids that were scheduled in this step.
        if self.pp_keep_batch and not num_scheduled_tokens:
            self._keep_prev_step_record_on_empty_step()
        else:
            self.prev_step_scheduled_req_ids.clear()
            self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())

        # Drain new attention block ids every step so the manager-side list
        # does not grow unbounded; only kv-cache zeroing consumes them.
        new_attn_block_ids = self.kv_cache_manager.take_new_block_ids()
        new_block_ids_to_zero = (
            (new_attn_block_ids or None) if self.needs_kv_cache_zeroing else None
        )
        # A Mamba ``align`` table is not append-only. Drain exact committed
        # boundary-state block IDs before the connector builds store jobs.
        boundary_state_offloads = self.kv_cache_manager.take_boundary_state_offloads()
        kv_block_copies, kv_block_copy_groups = (
            self.kv_cache_manager.take_block_copies_with_groups()
        )
        _take_mounts = getattr(self.kv_cache_manager, "take_decode_ckpt_mounts", None)
        decode_ckpt_mounts = _take_mounts() if _take_mounts is not None else []

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            mixed_prefill_tokens=(
                sum(
                    min(n, prefill_remaining.get(rid, 0))
                    for rid, n in num_scheduled_tokens.items()
                )
                if control_mixed_prefill
                else 0
            ),
            mixed_decode_tokens=(
                sum(
                    n
                    for rid, n in num_scheduled_tokens.items()
                    if rid in resident_tokens
                )
                if control_mixed_prefill
                else 0
            ),
            mixed_prefill_budget=(
                self.mixed_prefill_budget.budget if control_mixed_prefill else 0
            ),
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_ddtree_payloads=scheduled_ddtree_payloads or None,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            num_common_prefix_blocks=num_common_prefix_blocks,
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            new_block_ids_to_zero=new_block_ids_to_zero,
            kv_block_copies=kv_block_copies or None,
            kv_block_copy_groups=kv_block_copy_groups if kv_block_copies else None,
            decode_ckpt_mounts=decode_ckpt_mounts or None,
            boundary_state_offloads=(
                boundary_state_offloads if self.connector is not None else None
            ),
        )
        if self.v41_ahead:
            scheduler_output.v41_ahead_req_ids = v41_ahead_ids
            self._v41_step += 1
            for rid in num_scheduled_tokens:
                self._v41_inflight[rid] = self._v41_inflight.get(rid, 0) + 1
                self._v41_last_step[rid] = self._v41_step

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        # Exact source IDs are scheduler-side connector inputs only.
        scheduler_output.boundary_state_offloads = None

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        # End-of-step accounting.
        if self.phase_separation is not None:
            # Count actual work, including first admission and cache recovery.
            # Mixed recovery batches must not train either phase's cost model.
            _prefill_tok = sum(
                min(n, prefill_remaining.get(rid, 0))
                for rid, n in num_scheduled_tokens.items()
            )
            self.phase_separation.observe_step_work(
                scheduled_tokens=total_num_scheduled_tokens,
                prefill_tokens=_prefill_tok,
            )
            # Record who should have produced a token but was not scheduled. In
            # a PREFILL phase decoders are not scheduled by design, so they only
            # count as owed when the phase let them through -- otherwise the
            # heuristic mistakes the design for starvation.
            if phase is Phase.DECODE:
                _pending_dec = [
                    r.request_id
                    for r in self.running
                    if prefill_remaining.get(r.request_id, 0) == 0
                    and self.current_step >= r.next_decode_eligible_step
                    and r.num_tokens_with_spec + r.num_output_placeholders
                    > r.num_computed_tokens
                ]
                self.phase_separation.mark_pending_decoders(
                    _pending_dec, set(num_scheduled_tokens)
                )
            # The right phase was chosen yet no token was scheduled (for
            # instance every decode request was unavailable this step), so
            # switch phase next step; otherwise it spins forever, since an empty
            # step advances no credit.
            if phase is not None and total_num_scheduled_tokens == 0:
                self.phase_separation.note_empty_phase_step(phase)
            # Periodically log the realised pattern (off by default:
            # scheduler_config.phase_log_interval=0). The knob is a time share, but
            # people reason in "how many decode steps per round", and this line
            # converts between the two views -- turn it on when tuning.
            # Do not measure this with the step profiler: it samples every 40
            # steps, and sampling every step would force a device synchronise
            # and perturb the very rhythm being measured.
            elif (
                phase is not None
                and self.phase_separation.config.log_interval_steps > 0
                and self.current_step % self.phase_separation.config.log_interval_steps
                == 0
            ):
                logger.info("[phase-separation] %s", self.phase_separation.stats())
        return scheduler_output

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return connector.build_connector_meta(scheduler_output)

    def _recover_partial_hit_drift(self, request: Request, entry) -> None:
        """Drop a stale partial-prefix hit and let the request recompute.

        The drifter is on the waiting path, not RUNNING, so `_preempt_request`
        does not apply (it asserts RUNNING). No private blocks were allocated
        yet -- the lookup only attached the entry and appended its computed
        blocks -- so freeing is safe and idempotent. Removing the entry keeps
        the same hit from being taken twice, which bounds the loop: the next
        `get_computed_blocks` misses.
        """
        cache = self.kv_cache_manager.partial_cache
        if cache is not None:
            cache.remove(entry.key)
        self.kv_cache_manager.free(request)
        request.partial_prefix_entry = None
        request.num_computed_tokens = 0
        logger.warning(
            "partial hit drift recovered (recompute): req=%s key=%s",
            request.request_id,
            entry.key,
        )

    def _preempt_request(self, request: Request, timestamp: float) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        self.kv_cache_manager.free(request)
        self.encoder_cache_manager.free(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        request.num_preemptions += 1
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
            request.num_in_flight_steps += 1
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            if self.use_v2_model_runner and not request.is_prefill_chunk:
                # Model Runner V2 under pipeline parallelism: the stages before
                # the last get this step's sampled tokens, accepted count and
                # next drafts through PPHandler's slot ring (pp_utils.py) at the
                # start of the pp_size-th execute_model call after this one (one
                # call per scheduling step, empty steps included). The request
                # must not run again before that, or its first stage embeds what
                # its request-state row held before. The batch queue alone spaces
                # a lone request's first decode step only two calls after its
                # prompt's step (R E R E E R ...): on time for two stages, one
                # call early for three. AsyncScheduler sets the same bound.
                request.next_decode_eligible_step = self.current_step + self.pp_size
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk
            )

        # Snapshot block IDs for routed experts before forward starts.
        # A concurrent schedule() may preempt requests and free blocks
        # before update_from_output runs; the snapshot survives that.
        # Use update() to preserve entries from the previous step that
        # have not yet been consumed by update_from_output (async
        # scheduling may call _update_after_schedule again before the
        # prior update_from_output runs).
        if self.enable_return_routed_experts:
            gid = self.routed_experts_mgr.attn_gid
            self._re_block_ids.update(
                {
                    rid: self.kv_cache_manager.get_blocks(rid).get_block_ids()[gid]
                    for rid in num_scheduled_tokens
                }
            )

        # Clear the finished request IDs.
        # NOTE: We shouldn't do self.finished_req_ids.clear() here because
        # it will also affect the scheduler output.
        self.finished_req_ids = set()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> None:
        """
        Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        """

        # Current streaming input behaviour: Keep only computed output tokens
        # (discard final sampled output token).
        num_computed_tokens = session.num_computed_tokens
        kept_output_tokens = session._all_token_ids[
            session.num_prompt_tokens : num_computed_tokens
        ]
        del session._all_token_ids[num_computed_tokens:]
        # A block hash covering a discarded token is stale; a lookahead hash
        # also covers the token after its block.
        num_hashed_tokens = num_computed_tokens - int(self.use_lookahead_block_hashes)
        del session.block_hashes[max(num_hashed_tokens, 0) // self.hash_block_size :]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        session.prompt_token_ids.extend(kept_output_tokens)

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens.
        session.update_block_hashes()
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
        session.status = RequestStatus.WAITING

        if self.log_stats:
            session.record_event(EngineCoreEventType.QUEUED)

    def _keep_prev_step_record_on_empty_step(self) -> None:
        """VLLM_PP_KEEP_BATCH: this step scheduled no request at all.

        The runner keeps its persistent batch across such a step, so a request
        that ran in the step before it is still held there and needs no
        resend of its history. Keep the record for the requests that are still
        running: a request preempted or finished meanwhile leaves the record,
        so a resumed request is never treated as held.
        """
        if self.prev_step_scheduled_req_ids:
            running_ids = {request.request_id for request in self.running}
            kept = self.prev_step_scheduled_req_ids
            kept.intersection_update(running_ids)
            if kept and not self._pp_keep_batch_kept_logged:
                self._pp_keep_batch_kept_logged = True
                logger.info(
                    "VLLM_PP_KEEP_BATCH: first empty pipeline step kept the "
                    "previous-step record of %d running request(s).",
                    len(kept),
                )

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        resumed_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        all_token_ids: dict[str, list[int] | TokenTail] = {}
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        resumed_req_ids = set()

        num_running_reqs = len(running_reqs)
        for idx, req in enumerate(itertools.chain(running_reqs, resumed_reqs)):
            req_id = req.request_id
            req_ids.append(req_id)
            # NOTE: In PP+async scheduling, we consume token ids via a direct GPU
            # broadcast path (`input_batch.prev_sampled_token_ids`), so we can
            # omit this payload.
            if self.use_pp and not self.scheduler_config.async_scheduling:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            scheduled_in_prev_step = req_id in self.prev_step_scheduled_req_ids
            if idx >= num_running_reqs:
                assert not scheduled_in_prev_step
                resumed_req_ids.add(req_id)
            # Only the V1 runner reads this history: it drops a request that skipped a
            # step from its persistent batch and rebuilds the outputs from it. The V2
            # runner keeps every request's tokens on the GPU and gets a resumed
            # request as a new one, so under PP (a request is scheduled every
            # pp_size-th step) the copy and its serialization would cost the whole
            # context length per decode step: about 4 ms at 287k tokens.
            need_readd_history = not scheduled_in_prev_step or (
                self.v41_ahead
                and self.scheduler_config.async_scheduling
                and req.num_output_placeholders == 0
                and req.num_output_tokens > 0
            )
            if need_readd_history and not self.use_v2_model_runner:
                if _V41_FAST_READD:
                    # The runner reads the tokens since its last update of
                    # this request (a few PP rounds back) and, on resume, the
                    # last num_output_tokens (outputs + placeholders) tokens.
                    n_out = req.num_output_tokens + req.num_output_placeholders
                    offset = max(0, req.num_tokens - max(_READD_TAIL, n_out))
                    all_token_ids[req_id] = TokenTail(
                        offset, list(req.all_token_ids[offset:])
                    )
                else:
                    all_token_ids[req_id] = req.all_token_ids.copy()
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )

        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=resumed_req_ids,
            new_token_ids=new_token_ids,
            all_token_ids=all_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int]]:
        """
        Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            return [], num_new_tokens, encoder_compute_budget, []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule = set()
        num_embeds_to_schedule = 0
        for i, mm_feature in enumerate(mm_features):
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
            item_identifier = mm_feature.identifier

            # The encoder output is needed if the two ranges overlap:
            # [num_computed_tokens, num_computed_tokens + num_new_tokens) and
            # [start_pos, start_pos + num_encoder_tokens)
            if (
                start_pos
                >= num_computed_tokens + num_new_tokens + shift_computed_tokens
            ):
                # The encoder input is not needed in this step.
                break

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                continue
            elif start_pos + num_encoder_tokens <= num_computed_tokens:
                # The encoder input is already computed and stored
                # in the decoder's KV cache.
                continue

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    # The same encoder input has already been scheduled in the
                    # current step.
                    continue

                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    # The encoder input is already computed and cached from a
                    # previous step.
                    continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and num_computed_tokens < start_pos
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                # Account for EAGLE shift when rolling back to avoid
                # encoder cache miss. This ensures the scheduled range
                # stops before start_pos even with the shift.
                num_new_tokens = max(
                    0, start_pos - (num_computed_tokens + shift_computed_tokens)
                )
                break
            if not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens + shift_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input.
                    num_new_tokens = start_pos - (
                        num_computed_tokens + shift_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break

            # Calculate the number of embeddings to schedule in the current range
            # of scheduled encoder placeholder tokens.
            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(
                num_encoder_tokens, num_computed_tokens + num_new_tokens - start_pos
            )
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            # There's no embeddings in the current range of encoder placeholder tokens
            # so we can skip the encoder input.
            if curr_embeds_end - curr_embeds_start == 0:
                continue

            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                item_identifier
            ):
                mm_hashes_to_schedule.add(item_identifier)
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule.add(item_identifier)
            encoder_inputs_to_schedule.append(i)

        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
        )

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        self.mixed_prefill_budget.update(model_runner_output.mixed_prefill_timing)
        if self.v41_ahead:
            for rid in scheduler_output.num_scheduled_tokens:
                left = self._v41_inflight.get(rid, 0) - 1
                if left > 0:
                    self._v41_inflight[rid] = left
                else:
                    self._v41_inflight.pop(rid, None)
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        spec_decoding_stats: SpecDecodingStats | None = None
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if kv_connector_stats and self.connector:
            kv_stats = self.connector.get_kv_connector_stats()
            if kv_stats:
                kv_connector_stats = kv_connector_stats.aggregate(kv_stats)

        failed_kv_load_req_ids = None
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids = self._handle_invalid_blocks(
                kv_connector_output.invalid_block_ids,
                num_scheduled_tokens,
            )

        # Persist per-step routed experts into the scheduler-side slot
        # buffer (CPU->CPU fancy-index assign; ~few MB per step).
        # MUST precede the per-request routing reads below: stopped
        # requests may terminate on tokens generated in this very step,
        # whose routing was just D2H'd into model_runner_output.
        routing_data = None
        routing_offsets: dict[str, int] = {}
        if model_runner_output.routed_experts is not None:
            re = model_runner_output.routed_experts
            self.routed_experts_mgr.store_batch(re.routing_data, re.slot_mapping)
            routing_data = re.routing_data.astype(
                self.routed_experts_mgr.routed_experts_by_slot.dtype,
                copy=False,
            )
            # Build offset map using model runner's request order
            # (input_batch ordering), NOT scheduler dict order.
            offset = 0
            for rid in model_runner_output.req_ids:
                routing_offsets[rid] = offset
                offset += num_scheduled_tokens[rid]

        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            request = self.requests.get(req_id)
            if request is not None:
                request.num_in_flight_tokens -= num_tokens_scheduled
                request.num_in_flight_steps -= 1
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or in async scheduling).
                # NOTE(Kuntai): When delay_free_blocks=True (for async KV
                # cache transfer in KV connector), the aborted request will not
                # be set to None (in order to finish async KV transfer).
                # In this case, we use is_finished() to check.
                continue

            if request.num_kv_load_outputs_to_discard > 0:
                # Recovery can overlap already dispatched decode steps. Drop
                # their entire output before applying speculative rejection or
                # changing the new replay's placeholder/computed-token state.
                request.num_kv_load_outputs_to_discard -= 1
                continue

            if request.async_tokens_to_discard > 0:
                # The request was force-preempted in reset_prefix_cache; drop
                # one stale in-flight async output frame before applying any
                # speculative rejection rollback to the resumed request.
                request.async_tokens_to_discard -= 1
                continue

            req_index = model_runner_output.req_id_to_index[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if scheduled_spec_token_ids and generated_token_ids:
                num_draft_tokens = len(scheduled_spec_token_ids)
                num_accepted = len(generated_token_ids) - 1
                num_rejected = num_draft_tokens - num_accepted
                # num_computed_tokens represents the number of tokens
                # processed in the current step, considering scheduled
                # tokens and rejections. If some tokens are rejected,
                # num_computed_tokens is decreased by the number of rejected
                # tokens.
                if request.num_computed_tokens > 0:
                    request.num_computed_tokens -= num_rejected
                # If async scheduling, num_output_placeholders also includes
                # the scheduled spec tokens count and so is similarly adjusted.
                if request.num_output_placeholders > 0:
                    request.num_output_placeholders -= num_rejected
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_invalid_spec_tokens=scheduler_output.num_invalid_spec_tokens,
                    request_id=req_id,
                )
                self._on_spec_decode_feedback(req_id, num_draft_tokens, num_accepted)

            # Free encoder inputs only after the step has actually executed.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = False
            new_logprobs = None
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            status_before_stop = request.status
            num_output_tokens_before = len(request._output_token_ids)

            # Check for stop and update request status.
            if new_token_ids:
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids
                )
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            if (
                self.use_lookahead_block_hashes
                and stopped
                and status_before_stop == RequestStatus.RUNNING
            ):
                # The last sampled token is the lookahead token of the block
                # before it, which no later allocation will publish.
                self.kv_cache_manager.cache_blocks(
                    request,
                    request.num_computed_tokens - request.num_in_flight_tokens,
                )

            if new_token_ids and self.structured_output_manager.should_advance(
                request, new_token_ids=new_token_ids
            ):
                struct_output_request = request.structured_output_request
                assert struct_output_request is not None
                grammar = struct_output_request.grammar
                assert grammar is not None
                advance_token_ids = (
                    self.structured_output_manager.trim_reasoning_for_advance(
                        request, new_token_ids
                    )
                )
                if advance_token_ids and not grammar.accept_tokens(
                    req_id, advance_token_ids
                ):
                    logger.error(
                        "Unexpected: grammar rejected tokens %s for request %s. "
                        "Terminating request.",
                        advance_token_ids,
                        req_id,
                    )
                    request.status = RequestStatus.FINISHED_ERROR
                    request.resumable = False
                    stopped = True

            routed_experts = None
            if (
                self.enable_return_routed_experts
                and routing_data is not None
                and new_token_ids
            ):
                req_offset = routing_offsets[req_id]
                end = req_offset + num_tokens_scheduled
                block_ids = self._re_block_ids.pop(req_id, [])
                if num_output_tokens_before == 0:
                    # Prefill completed: read full prompt routing from
                    # slot buffer using the block-ID snapshot taken at
                    # schedule time (immune to async preemption).
                    if (
                        request.sampling_params is not None
                        and request.sampling_params.routed_experts_prompt_start
                        is not None
                    ):
                        prompt_start = (
                            request.sampling_params.routed_experts_prompt_start
                        )
                        assert prompt_start < request.num_prompt_tokens
                    else:
                        prompt_start = 0
                    routed_experts = self.routed_experts_mgr.get(
                        block_ids,
                        request.num_prompt_tokens,
                        token_start=prompt_start,
                    )
                else:
                    if scheduled_spec_token_ids:
                        # Spec decode: accepted tokens at the START of
                        # the scheduled range, rejected at the end.
                        routed_experts = routing_data[
                            req_offset : req_offset + len(new_token_ids)
                        ]
                    else:
                        # Normal decode / re-prefill: token(s) at the END.
                        routed_experts = routing_data[end - len(new_token_ids) : end]

            finish_reason = None
            if stopped:
                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params = self._free_request(request)

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            # Extract sample logprobs if needed.
            if (
                request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
                and logprobs
            ):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            if (
                new_token_ids
                or pooler_output is not None
                or kv_transfer_params
                or stopped
            ):
                # Add EngineCoreOutput for this Request.
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_logprobs=new_logprobs,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        prefill_stats=request.take_prefill_stats(),
                        kv_transfer_params=kv_transfer_params,
                        trace_headers=request.trace_headers,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors

        # Remove the stopped requests from the running and waiting queues.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            # This is a rare case and unlikely to impact performance.
            self.waiting.remove_requests(stopped_preempted_reqs)

        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            requests = [self.requests[req_id] for req_id in failed_kv_load_req_ids]
            self.finish_requests(failed_kv_load_req_ids, RequestStatus.FINISHED_ERROR)
            for request in requests:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                    )
                )

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()

        # Requests aborted between steps have no output of their own, so this
        # is the only way their processor-cache references get back.
        if self.finished_mm_requests:
            for client_index, finished_mm in self.finished_mm_requests.items():
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_mm_requests = finished_mm
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_mm_requests=finished_mm
                    )
            self.finished_mm_requests.clear()

        if (
            stats := self.make_stats(
                spec_decoding_stats, kv_connector_stats, cudagraph_stats, perf_stats
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats

        return engine_core_outputs

    @staticmethod
    def _is_blocked_waiting_status(status: RequestStatus) -> bool:
        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
        )

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.skipped_waiting.add_request(request)
        else:
            self.waiting.add_request(request)

    def _select_waiting_queue_for_scheduling(self) -> RequestQueue | None:
        if self.policy == SchedulingPolicy.FCFS:
            return self.skipped_waiting or self.waiting or None

        # PRIORITY mode: compare queue heads when both queues are non-empty.
        if self.waiting and self.skipped_waiting:
            waiting_req = self.waiting.peek_request()
            skipped_req = self.skipped_waiting.peek_request()
            return self.waiting if waiting_req < skipped_req else self.skipped_waiting

        return self.waiting or self.skipped_waiting or None

    def _handle_stopped_request(self, request: Request) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        if request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.
                return True
            self._update_request_as_session(request, update)
        else:
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self.num_waiting_for_streaming_input += 1

        self._enqueue_waiting_request(request)
        return False

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int]
    ) -> tuple[list[int], bool]:
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break
        return new_token_ids, stopped

    def _free_encoder_inputs(self, request: Request) -> None:
        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Steps scheduled ahead (async scheduling) may still be rejected and roll
        # num_computed_tokens back, and their drafts re-gather embeddings from
        # the confirmed position. Only confirmed tokens may release an input,
        # or another request's admission evicts it first (#1485).
        num_confirmed_tokens = (
            request.num_computed_tokens - request.num_in_flight_tokens
        )
        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self.encoder_cache_manager.free_encoder_input(request, input_id)
            elif start_pos + num_tokens <= num_confirmed_tokens:
                # The encoder output is already processed and stored
                # in the decoder's KV cache.
                self.encoder_cache_manager.free_encoder_input(request, input_id)

    def _prefill_chunk_req_ids(self, scheduler_output: SchedulerOutput) -> set[str]:
        """Requests whose prompt was still unfinished after this step.

        With pipeline parallelism the next step of a request (its final prompt
        chunk) can be scheduled before this step's output is applied, and
        scheduling sets ``request.is_prefill_chunk`` for that later step. Only
        the step that produced the drafts can say whether they were proposed
        from an intermediate chunk, whose sampled token is discarded.
        """
        computed = {
            new_req.req_id: new_req.num_computed_tokens
            for new_req in scheduler_output.scheduled_new_reqs
        }
        cached = scheduler_output.scheduled_cached_reqs
        computed.update(zip(cached.req_ids, cached.num_computed_tokens))
        chunks: set[str] = set()
        for req_id, num_computed in computed.items():
            request = self.requests.get(req_id)
            if request is None:
                continue
            reached = num_computed + scheduler_output.num_scheduled_tokens.get(
                req_id, 0
            )
            if reached < request.num_prompt_tokens:
                chunks.add(req_id)
        return chunks

    def update_draft_token_ids(
        self,
        draft_token_ids: DraftTokenIds,
        scheduler_output: SchedulerOutput | None = None,
    ) -> None:
        # scheduler_output: the step that produced these drafts. Pipeline
        # parallelism passes it, because a later step of the same request may
        # already be scheduled (see _prefill_chunk_req_ids).
        chunk_req_ids = (
            self._prefill_chunk_req_ids(scheduler_output)
            if scheduler_output is not None
            else set()
        )
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            self.ddtree_payloads_by_req_id.pop(req_id, None)
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            if request.is_prefill_chunk or req_id in chunk_req_ids:
                # Ignore draft tokens for prefill chunks.
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            # Add newly generated spec token ids to the request.
            if self.structured_output_manager.should_advance(request):
                metadata = request.structured_output_request
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)  # type: ignore[union-attr]
            request.spec_token_ids = list(spec_token_ids)

        if draft_token_ids.ddtree_payloads is None:
            return

        for req_id, ddtree_payload in zip(
            draft_token_ids.req_ids,
            draft_token_ids.ddtree_payloads,
            strict=True,
        ):
            if ddtree_payload is None:
                continue
            request = self.requests.get(req_id)
            if (
                request is None
                or request.is_finished()
                or request.is_prefill_chunk
                or not request.spec_token_ids
            ):
                _ddtree_debug_log(
                    "payload store skipped req=%s request=%s finished=%s "
                    "prefill_chunk=%s spec_len=%d",
                    req_id,
                    request is not None,
                    request.is_finished() if request is not None else None,
                    request.is_prefill_chunk if request is not None else None,
                    len(request.spec_token_ids) if request is not None else 0,
                )
                continue
            if tuple(request.spec_token_ids) == ddtree_payload.flat_draft_token_ids:
                self.ddtree_payloads_by_req_id[req_id] = ddtree_payload
                _ddtree_debug_log(
                    "payload stored req=%s tree_len=%d flat_len=%d is_flat=%s",
                    req_id,
                    len(getattr(ddtree_payload, "tree_token_ids", ())),
                    len(getattr(ddtree_payload, "flat_draft_token_ids", ())),
                    self._ddtree_payload_is_flat_chain(ddtree_payload),
                )
            else:
                _ddtree_debug_log(
                    "payload store flat mismatch req=%s spec_len=%d flat_len=%d",
                    req_id,
                    len(request.spec_token_ids),
                    len(getattr(ddtree_payload, "flat_draft_token_ids", ())),
                )

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        num_invalid_spec_tokens: dict[str, int] = {}

        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        sched_ddtree_payloads = scheduler_output.scheduled_ddtree_payloads
        for idx, (req_id, spec_token_ids) in enumerate(
            zip(
                draft_token_ids.req_ids,
                draft_token_ids.draft_token_ids,
                strict=True,
            )
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            scheduled_ddtree_payload = (
                sched_ddtree_payloads.get(req_id)
                if sched_ddtree_payloads is not None
                else None
            )
            if scheduled_ddtree_payload is not None and tuple(
                placeholder_spec_tokens
            ) == getattr(scheduled_ddtree_payload, "tree_token_ids", ()):
                # A branched DDTree verifier schedules more tree tokens than
                # the flat DFlash draft row returned by the proposer. Keep the
                # scheduled tree placeholders intact; replacing them with the
                # flat row plus -1 padding would silently disable tree verify.
                _ddtree_debug_log(
                    "output update preserved tree req=%s spec_len=%d",
                    req_id,
                    len(placeholder_spec_tokens),
                )
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example). Make a snapshot
            # instead of mutating the worker-returned row in-place; the same
            # row can still be used for diagnostics or async state repair.
            spec_token_ids = list(spec_token_ids[:orig_num_spec_tokens])
            # Filter out spec tokens which do not adhere to the grammar.
            if self.structured_output_manager.should_advance(request):
                metadata = request.structured_output_request
                assert metadata is not None and metadata.grammar is not None
                spec_token_ids = metadata.grammar.validate_tokens(spec_token_ids)
            # Pad to original number of spec tokens.
            num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
            if num_invalid_tokens:
                spec_token_ids.extend([-1] * num_invalid_tokens)
                num_invalid_spec_tokens[req_id] = num_invalid_tokens

            sched_spec_tokens[req_id] = spec_token_ids
            if sched_ddtree_payloads is None:
                continue

            ddtree_payload = None
            if draft_token_ids.ddtree_payloads is not None:
                ddtree_payload = draft_token_ids.ddtree_payloads[idx]
            if (
                ddtree_payload is not None
                and tuple(spec_token_ids) == ddtree_payload.flat_draft_token_ids
            ):
                sched_ddtree_payloads[req_id] = ddtree_payload
                _ddtree_debug_log(
                    "output update attached flat payload req=%s spec_len=%d",
                    req_id,
                    len(spec_token_ids),
                )
            else:
                sched_ddtree_payloads.pop(req_id, None)
                _ddtree_debug_log(
                    "output update removed payload req=%s spec_len=%d has_payload=%s",
                    req_id,
                    len(spec_token_ids),
                    ddtree_payload is not None,
                )

        scheduler_output.num_invalid_spec_tokens = num_invalid_spec_tokens

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), len(self.waiting) + len(self.skipped_waiting)

    def add_request(self, request: Request) -> None:
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            # Decided now: with the in-process executor the workers replace the
            # address items in these very features with the fetched data.
            request.carries_mm_cache_references = has_cache_references(
                request.mm_features
            )
            self._enqueue_waiting_request(request)
            self.requests[request.request_id] = request
            if self.connector is not None:
                self.connector.on_new_request(request)
            if self.log_stats:
                request.record_event(EngineCoreEventType.QUEUED)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[tuple[str, int]]:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.

        If request_ids is None, all requests will be finished.

        Returns:
            Tuple of (req_id, client_index) for requests that were aborted. Will not
            include any that were already finished.
        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        elif request_ids is not None:
            request_ids = set(request_ids)
        else:
            request_ids = self.requests.keys()

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)
            self.skipped_waiting.remove_requests(waiting_requests_to_remove)

        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                delay_free_blocks = (
                    request.request_id not in self.finished_recving_kv_req_ids
                )
                self.finished_recving_kv_req_ids.discard(request.request_id)
                self.failed_recving_kv_req_ids.discard(request.request_id)

            request.status = finished_status
            self._free_request(request, delay_free_blocks=delay_free_blocks)

        return [(r.request_id, r.client_index) for r in valid_requests]

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> dict[str, Any] | None:
        assert request.is_finished()

        connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)
        self.encoder_cache_manager.free(request)
        request_id = request.request_id
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)
        if request.carries_mm_cache_references:
            self.finished_mm_requests[request.client_index][request_id] = (
                request.sent_to_workers
            )

        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self.kv_cache_manager.free(request)
        self.ddtree_payloads_by_req_id.pop(request.request_id, None)
        del self.requests[request.request_id]

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        self._pause_state = pause_state

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0
        if self._pause_state == PauseState.PAUSED_NEW:
            return len(self.running)
        num_waiting = (
            len(self.waiting)
            + len(self.skipped_waiting)
            - self.num_waiting_for_streaming_input
        )
        return num_waiting + len(self.running)

    def has_finished_requests(self) -> bool:
        if self.finished_req_ids:
            return True
        if self.connector is None:
            return False
        # Finished requests waiting on delayed connector cleanup remain in
        # self.requests after they have been removed from scheduling queues.
        num_in_queues = (
            len(self.waiting) + len(self.skipped_waiting) + len(self.running)
        )
        return len(self.requests) > num_in_queues

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp)
                # For async scheduling, any output frames already in flight at
                # preemption time are now stale and must be discarded when they
                # return. num_in_flight_steps counts exact in-flight frames
                # (1 per async step, NOT 1 + num_spec_tokens placeholders).
                request.async_tokens_to_discard = request.num_in_flight_steps
                request.num_output_placeholders = 0

            # Clear scheduled request ids cache. Since we are forcing preemption
            # + resumption in the same step, we must act as if these requests were
            # not scheduled in the prior step. They will be flushed from the
            # persistent batch in the model runner.
            self.prev_step_scheduled_req_ids.clear()

        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        if reset_running_requests and not reset_successful:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        if reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            # No connector attached -> nothing to reset, treat as success so
            # callers that unconditionally request a connector reset (e.g. as
            # part of a cache-clearing cascade after a weight update) don't
            # see reset_prefix_cache() flip to False purely because they
            # didn't configure a connector.
            logger.debug(
                "reset_connector requested but no KV connector is configured; "
                "treating as no-op success."
            )
            return True

        if self.connector.reset_cache() is False:
            return False

        if self.log_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.data if kv_connector_stats else None
        )
        return SchedulerStats(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            num_skipped_waiting_reqs=len(self.skipped_waiting),
            kv_cache_usage=self.kv_cache_manager.usage,
            # Warm blocks are reclaimable and excluded from allocated
            # usage; reporting them
            # separately is what makes that usage explainable.
            warm_blocks=self.kv_cache_manager.block_pool.warm_block_count,
            warm_block_cap=self.kv_cache_manager.block_pool.warm_block_cap,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
        )

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_invalid_spec_tokens: dict[str, int] | None,
        request_id: str,
    ) -> SpecDecodingStats | None:
        if not self.log_stats or not num_draft_tokens:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        if num_invalid_spec_tokens:
            num_draft_tokens -= num_invalid_spec_tokens.get(request_id, 0)
        spec_decoding_stats.observe_draft(
            num_draft_tokens=num_draft_tokens, num_accepted_tokens=num_accepted_tokens
        )
        return spec_decoding_stats

    def _v41_prepare_dspark_widths(
        self,
        ahead_allowed: set[str] | None,
        prefill_remaining: dict[str, int],
        phase,
    ) -> None:
        """Hook for AsyncScheduler V4.1 dynamic DSpark width trimming."""
        return None

    def _on_spec_decode_feedback(
        self,
        req_id: str,
        num_draft_tokens: int,
        num_accepted_tokens: int,
    ) -> None:
        """Hook for subclasses (e.g. AsyncScheduler adaptive MTP depth)."""
        return None

    def shutdown(self) -> None:
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.connector is not None:
            self.connector.shutdown()
        if self.ec_connector is not None:
            self.ec_connector.shutdown()

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector, on the processed-token basis (see `allocate_slots`).
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            processed_computed_tokens=max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            ),
            num_prompt_tokens=request.num_prompt_tokens,
        )

        block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
            request_id=request.request_id,
            num_computed_tokens=request.num_computed_tokens,
        )

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            return self.connector.request_finished(request, block_ids[0])

        return self.connector.request_finished_all_groups(request, block_ids)

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        """
        KV Connector: update request state after async recv is finished.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None

        if request.request_id in self.failed_recving_kv_req_ids:
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                self.kv_cache_manager.free(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)

            # on a full prompt hit, we need to re-compute the last token
            # in order to be able to sample the next token
            if request.num_computed_tokens == request.num_tokens:
                request.num_computed_tokens = request.num_tokens - 1

        self.finished_recving_kv_req_ids.remove(request.request_id)

    def _try_promote_blocked_waiting_request(self, request: Request) -> bool:
        """
        Try to promote a blocked waiting request back to schedulable states.
        """
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # finished_recving_kv_req_ids is populated during
            # update_from_output(), based on worker-side connector signals
            # in KVConnectorOutput.finished_recving
            if request.request_id not in self.finished_recving_kv_req_ids:
                return False
            self._update_waiting_for_remote_kv(request)
            if request.num_preemptions:
                request.status = RequestStatus.PREEMPTED
            else:
                request.status = RequestStatus.WAITING
            return True

        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            structured_output_req = request.structured_output_request
            if not (structured_output_req and structured_output_req.grammar):
                return False
            request.status = RequestStatus.WAITING
            return True

        if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            assert not request.streaming_queue
            return False

        raise AssertionError(
            "Unexpected blocked waiting status in promotion: "
            f"{request.status.name} for request {request.request_id}"
        )

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """
        KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """

        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        # KV Connector:: update recv and send status from last step (#1238).
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            req = self.requests.get(req_id)
            if req is None:
                logger.debug(
                    "Ignoring late finished_recving for unknown/completed request %s",
                    req_id,
                )
                continue
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
            elif RequestStatus.is_finished(req.status):
                self._free_blocks(req)
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            req = self.requests.get(req_id)
            if req is None:
                logger.debug(
                    "Ignoring late finished_sending for unknown/completed request %s",
                    req_id,
                )
                continue
            self._free_blocks(req)

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        num_scheduled_tokens: dict[str, int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """
        Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            num_scheduled_tokens: req_id -> number of scheduled tokens.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.
        """
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            block_id_groups = self.kv_cache_manager.get_block_ids(req_id)
            if len(block_id_groups) != 1:
                # Hybrid / multi-KV-group models (#1238): if any group contains
                # an invalid block, reset computed tokens and evict non-null
                # blocks across all groups rather than crashing on tuple unpack.
                if any(
                    bid in invalid_block_ids
                    for group_ids in block_id_groups
                    for bid in group_ids
                ):
                    req_num_computed_tokens = (
                        request.num_computed_tokens
                        - num_scheduled_tokens.get(req_id, 0)
                    )
                    total_affected_tokens += max(req_num_computed_tokens, 0)
                    request.num_computed_tokens = 0
                    if evict_blocks:
                        for group_ids in block_id_groups:
                            blocks_to_evict.update(bid for bid in group_ids if bid != 0)
                    affected_req_ids.add(req_id)
                continue
            (req_block_ids,) = block_id_groups
            # We iterate only over blocks that may contain externally computed
            # tokens
            req_num_computed_tokens = (
                request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
            )

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens

                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - req_num_computed_tokens
                    )
                    request.num_computed_tokens = req_num_computed_tokens

                affected_req_ids.add(request.request_id)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_invalid_blocks(
        self, invalid_block_ids: set[int], num_scheduled_tokens: dict[str, int]
    ) -> set[str]:
        """
        Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.
        """
        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.skipped_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs,
                invalid_block_ids,
                num_scheduled_tokens,
                evict_blocks=False,
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        if self.scheduler_config.async_scheduling:
            for req_id in sync_failed_req_ids:
                request = self.requests[req_id]
                # This failed output is skipped by update_from_output. Other
                # dispatched frames still return, but all depend on the failed
                # prefix. Count frames rather than speculative token slots.
                request.num_kv_load_outputs_to_discard = max(
                    0,
                    request.num_in_flight_steps - int(req_id in num_scheduled_tokens),
                )
                # The failed prefix invalidates every older frame, including
                # frames already marked by a forced prefix-cache reset.
                request.async_tokens_to_discard = 0
                request.num_output_placeholders = 0
                request.spec_token_ids = []
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids

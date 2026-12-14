# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.gdn import resolve_gdn_config
from vllm.config.gdn_state import resolve_state_trace
from vllm.config.sm70_dflash2 import (
    capture_sm70_dflash2_config,
    sm70_dflash2_enabled,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import (
    get_conv_copy_spec,
    is_conv_state_dim_first,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.attention.backends.flash_v100 import (
    DFlash2SmallQGroupDescriptor,
    DFlash2SmallQPreparedMetadata,
    FlashAttnV100MetadataBuilder,
    prepare_dflash2_smallq_group_metadata,
)
from vllm.v1.attention.backends.gdn_attn import (
    DFlash2GDNGroupDescriptor,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
    prepare_dflash2_gdn_group_metadata,
)
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadata,
    PleShortConvAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.attention.ops.gdn_state import (
    CommonGDNSpecMetadata,
    compute_common_gdn_attn_metadata,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mamba_align import (
    preprocess_mamba_align_fused_kernel,
    run_mamba_align_postprocess,
    run_mamba_align_precopy,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.spec_decode import uses_dflash_selector_engine
from vllm.v1.worker.mamba_utils import (
    MambaSpecDecodeGPUContext,
    get_mamba_groups,
    get_mamba_types,
)
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


@dataclass
class MambaHybridAttnMetadata(ModelSpecificAttnMetadata):
    is_prefilling: torch.Tensor
    num_accepted_tokens: torch.Tensor | None = None
    num_decode_draft_tokens_cpu: torch.Tensor | None = None
    common_gdn_metadata: CommonGDNSpecMetadata | None = None
    prepared_dflash2_gdn_metadata: dict[int, GDNAttentionMetadata] | None = None
    prepared_dflash2_smallq_metadata: (
        dict[int, DFlash2SmallQPreparedMetadata] | None
    ) = None

    def get_extra_common_attn_kwargs(
        self,
        kv_cache_group_id: int,
        num_reqs: int,
    ) -> dict[str, Any]:
        return {"is_prefilling": self.is_prefilling[:num_reqs]}

    def get_extra_attn_kwargs(
        self,
        attn_metadata_builder: Any,
        num_reqs: int,
    ) -> dict[str, Any]:
        return attn_metadata_builder.get_model_state_kwargs(self, num_reqs)


class MambaHybridModelState(DefaultModelState):
    """Model state for hybrid attention + Mamba / linear-attention models."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.cache_config = vllm_config.cache_config
        self.gdn_state_policy = resolve_gdn_config(vllm_config).state
        self.gdn_state_trace = resolve_state_trace(vllm_config)
        self.num_accepted_tokens_gpu = torch.ones(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._use_dflash2_common_gdn_metadata = bool(
            sm70_dflash2_enabled(
                "verify_fastpath", capture_sm70_dflash2_config(vllm_config)
            )
            and uses_dflash_selector_engine(vllm_config)
        )
        if self._use_dflash2_common_gdn_metadata:
            logger.info_once("DFlash2 shared GDN batch metadata fast path enabled.")
        speculative_config = vllm_config.speculative_config
        self.num_spec = (
            speculative_config.num_speculative_tokens
            if speculative_config is not None
            and speculative_config.num_speculative_tokens is not None
            else 0
        )
        # The shared request metadata and the fused state rows depend on the
        # draft depth only through num_spec_state_tokens, so every native MTP
        # depth qualifies. The MTP4 prefix on these names is historical.
        self._use_mtp4_common_gdn_metadata = bool(
            self.gdn_state_policy.shared_mtp_metadata
            and speculative_config is not None
            and speculative_config.method == "mtp"
            and device.type == "cuda"
            and current_platform.is_device_capability_family(70)
        )
        if self._use_mtp4_common_gdn_metadata:
            logger.info_once("SM70 MTP shared GDN batch metadata fast path enabled.")
        self._use_common_gdn_metadata = (
            self._use_dflash2_common_gdn_metadata or self._use_mtp4_common_gdn_metadata
        )
        self._use_dflash2_fused_gdn_metadata = bool(
            self._use_dflash2_common_gdn_metadata
            and sm70_dflash2_enabled(
                "fused_gdn_metadata", capture_sm70_dflash2_config(vllm_config)
            )
            and self.cache_config.mamba_cache_mode in ("none", "align")
            and device.type == "cuda"
            # One Triton launch for all groups; Turing stages (the first stage of a
            # mixed Volta/Turing pipeline starts every round) need it as much as Volta.
            and current_platform.is_device_capability_family(70)
        )
        self._use_mtp4_fused_gdn_metadata = bool(
            self._use_mtp4_common_gdn_metadata
            and self.gdn_state_policy.fused_mtp_metadata
            and self.cache_config.mamba_cache_mode in ("none", "align")
        )
        self._dflash2_gdn_builders: (
            list[tuple[int, GDNAttentionMetadataBuilder]] | None
        ) = None
        self._dflash2_gdn_group_descriptor: DFlash2GDNGroupDescriptor | None = None
        self._dflash2_fused_gdn_metadata_logged = False
        self._use_dflash2_grouped_smallq_metadata = bool(
            self._use_common_gdn_metadata
            and sm70_dflash2_enabled(
                "fused_smallq_metadata", capture_sm70_dflash2_config(vllm_config)
            )
            and sm70_dflash2_enabled(
                "grouped_smallq_metadata", capture_sm70_dflash2_config(vllm_config)
            )
            and device.type == "cuda"
            and current_platform.is_device_capability(70)
        )
        self._dflash2_smallq_builders: (
            list[tuple[int, FlashAttnV100MetadataBuilder]] | None
        ) = None
        self._dflash2_smallq_group_descriptor: DFlash2SmallQGroupDescriptor | None = (
            None
        )
        self._dflash2_grouped_smallq_metadata_logged = False
        self._ple_short_conv_builders: (
            list[tuple[int, AttentionGroup, PleShortConvAttentionMetadataBuilder]]
            | None
        ) = None
        self._cached_filtered_attn_groups: dict[
            tuple[int, tuple[int, ...]], list[list[AttentionGroup]]
        ] = {}
        self._batch_num_accepted_gpu = torch.ones(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._batch_num_accepted_ready_key: tuple[int, int, int] | None = None
        max_spec_tokens = max(
            self.max_num_tokens,
            self.max_num_reqs * max(self.num_spec + 1, 1),
        )
        self._arange_int32_gpu = torch.arange(
            max_spec_tokens, dtype=torch.int32, device=self.device
        )
        self._empty_int32_gpu = torch.empty(0, dtype=torch.int32, device=self.device)
        mask_cpu = torch.zeros(
            (self.max_num_reqs + 1, self.max_num_reqs),
            dtype=torch.bool,
            device="cpu",
        )
        for k in range(1, self.max_num_reqs + 1):
            mask_cpu[k, :k] = True
        self._spec_mask_table_cpu = mask_cpu
        self._spec_mask_table_gpu = mask_cpu.to(device=self.device)
        self._pp_size = int(
            getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1)
        )
        self._use_async_scheduling = bool(
            getattr(vllm_config.scheduler_config, "async_scheduling", False)
        )
        self._align_mode = self.cache_config.mamba_cache_mode == "align"
        self._tp_prefill_overlap = (
            vllm_config.kernel_config.tp_prefill_overlap_min_tokens > 0
        )
        if self._tp_prefill_overlap and self.cache_config.mamba_cache_mode == "all":
            # Per-block states would land in different blocks for the halves.
            raise ValueError(
                "kernel_config.tp_prefill_overlap_min_tokens supports the "
                "'none' and 'align' mamba cache modes."
            )
        from vllm.model_executor.layers.mamba.gdn.spec_replay import (
            SpecReplayState,
            set_spec_replay_state,
            spec_replay_enabled,
        )

        self._spec_replay: SpecReplayState | None = None
        if spec_replay_enabled(vllm_config):
            if self.cache_config.mamba_cache_mode not in ("align", "none"):
                raise ValueError(
                    "GDN speculative replay requires mamba_cache_mode "
                    "in ('align', 'none')."
                )
            # Up to 8 Mamba KV groups; the layers' group map is bound once the
            # KV cache layout is known.
            self._spec_replay = SpecReplayState(
                self.max_num_reqs, self.max_num_reqs, 8, self.device
            )
            set_spec_replay_state(self._spec_replay)
            logger.info_once(
                "GDN speculative states are committed by replay "
                "(no speculative state blocks)."
            )
        self._needs_non_align_spec_tail = (
            self.cache_config.mamba_cache_mode == "none" and self.num_spec > 0
        )
        if self._align_mode or self._needs_non_align_spec_tail:
            self._mamba_state_idx_gpu = torch.full(
                (self.max_num_reqs,), -2, dtype=torch.int32, device=self.device
            )
            self._mamba_src_col_gpu = torch.full(
                (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
            )
            self._mamba_token_bias_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
            self._mamba_ctx: MambaSpecDecodeGPUContext | None = None
            self._mamba_group_ids: list[int] = []
            self._mamba_spec: MambaSpec | None = None
        if self._align_mode:
            self._decode_ckpt_slots_gpu = torch.full(
                (8, self.max_num_reqs, 2), -1, dtype=torch.int32, device=self.device
            )
            self._decode_ckpt_cpu = torch.full(
                (8, self.max_num_reqs, 2), -1, dtype=torch.int32
            )
            use_pin = is_pin_memory_available() and self.device.type == "cuda"
            self._decode_ckpt_stage_ring = [
                torch.empty(
                    (8, self.max_num_reqs, 2), dtype=torch.int32, pin_memory=use_pin
                )
                for _ in range(4)
            ]
            self._decode_ckpt_ring_idx = 0
            self._decode_ckpt_dirty = False
            self._mamba_bounds_valid = np.zeros(self.max_num_reqs, dtype=np.bool_)
            self._mamba_needs_seed_np = np.ones(self.max_num_reqs, dtype=np.bool_)
            self._mamba_min_computed = np.zeros(self.max_num_reqs, dtype=np.int64)
            self._mamba_max_computed = np.zeros(self.max_num_reqs, dtype=np.int64)
            self._mamba_col_min = np.full(self.max_num_reqs, -2, dtype=np.int64)
            self._mamba_col_max = np.full(self.max_num_reqs, -2, dtype=np.int64)
            self._mamba_could_have_multi_accepted = np.zeros(
                self.max_num_reqs, dtype=np.bool_
            )
            self._last_scheduled_draft = np.zeros(self.max_num_reqs, dtype=np.int64)
            self._req_has_decode_ckpt = np.zeros(self.max_num_reqs, dtype=np.bool_)
            self._pending_postprocess_can_skip = False
            self._pending_postprocess_skip_key: tuple[int, int] | None = None

    def get_fused_accepted_targets(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return (
            self.num_accepted_tokens_gpu,
            self._spec_replay.accepted if self._spec_replay is not None else None,
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        # A recycled request slot may contain the previous request's accepted
        # count. The neutral value is required in both align and non-align mode.
        self.num_accepted_tokens_gpu[req_index].fill_(1)
        if self._spec_replay is not None:
            self._spec_replay.reset_request(req_index)
        if self._align_mode:
            # Delay state-column seeding until preprocess_state has the
            # resolved MambaSpec block size. -2 is distinct from -1 (fresh
            # request with no computed state).
            self._mamba_state_idx_gpu[req_index].fill_(-2)
            self._decode_ckpt_cpu[:, req_index, :] = -1
            self._decode_ckpt_dirty = True
            c0 = int(new_req_data.num_computed_tokens)
            self._mamba_bounds_valid[req_index] = True
            self._mamba_needs_seed_np[req_index] = True
            self._mamba_min_computed[req_index] = c0
            self._mamba_max_computed[req_index] = c0
            self._mamba_col_min[req_index] = -2
            self._mamba_col_max[req_index] = -2
            self._mamba_could_have_multi_accepted[req_index] = False
            self._last_scheduled_draft[req_index] = 0
            self._req_has_decode_ckpt[req_index] = False

    def remove_request(self, req_index: int) -> None:
        super().remove_request(req_index)
        spec_replay = getattr(self, "_spec_replay", None)
        if spec_replay is not None:
            spec_replay.reset_request(req_index)
        if self._align_mode:
            self._decode_ckpt_cpu[:, req_index, :] = -1
            self._decode_ckpt_dirty = True
            bounds_valid = getattr(self, "_mamba_bounds_valid", None)
            if bounds_valid is not None:
                bounds_valid[req_index] = False
            req_ckpt = getattr(self, "_req_has_decode_ckpt", None)
            if req_ckpt is not None:
                req_ckpt[req_index] = False

    def mount_decode_ckpt_blocks(
        self,
        req_index: int,
        even_ids: list[int],
        odd_ids: list[int],
    ) -> None:
        if not self._align_mode:
            return
        n = min(len(even_ids), len(odd_ids), self._decode_ckpt_slots_gpu.shape[0])
        if n <= 0:
            return
        cpu_np = self._decode_ckpt_cpu.numpy()
        cpu_np[:n, req_index, 0] = even_ids[:n]
        cpu_np[:n, req_index, 1] = odd_ids[:n]
        self._decode_ckpt_dirty = True
        req_ckpt = getattr(self, "_req_has_decode_ckpt", None)
        if req_ckpt is not None:
            req_ckpt[req_index] = True

    def flush_decode_ckpt_blocks(self) -> None:
        if not self._align_mode or not self._decode_ckpt_dirty:
            return
        stage = self._decode_ckpt_stage_ring[self._decode_ckpt_ring_idx & 3]
        self._decode_ckpt_ring_idx += 1
        stage.copy_(self._decode_ckpt_cpu)
        self._decode_ckpt_slots_gpu.copy_(stage, non_blocking=True)
        self._decode_ckpt_dirty = False

    def _get_mamba_group_info(
        self, kv_cache_config: KVCacheConfig
    ) -> tuple[list[int], MambaSpec]:
        if self._mamba_spec is None:
            self._mamba_group_ids, self._mamba_spec = get_mamba_groups(kv_cache_config)
        return self._mamba_group_ids, self._mamba_spec

    def _ensure_align_ctx(
        self,
        kv_cache_config: KVCacheConfig,
        mamba_group_ids: list[int],
        block_tables: tuple[torch.Tensor, ...],
    ) -> MambaSpecDecodeGPUContext:
        copy_funcs = None
        if self._mamba_ctx is None:
            copy_funcs = self.model.get_mamba_state_copy_funcs(
                get_mamba_types(kv_cache_config)
            )
            # This V100 closure intentionally retains the tree's default SD
            # layout. The official DS-row extension is unrelated to Qwen3.8's
            # configured path and would expand the DDTree-sensitive closure.
            if (
                any(get_conv_copy_spec in funcs for funcs in copy_funcs.values())
                and is_conv_state_dim_first()
            ):
                raise ValueError(
                    "MRV2 align prefix caching with speculative decoding requires "
                    "the default SD Mamba conv-state layout on this V100 path."
                )
            self._mamba_ctx = MambaSpecDecodeGPUContext.create(
                max_num_reqs=self.max_num_reqs,
                kv_cache_config=kv_cache_config,
                mamba_state_copy_funcs=copy_funcs,
                device=self.device,
                make_buffer=lambda n, dtype: CpuGpuBuffer(
                    n,
                    dtype=dtype,
                    device=self.device,
                    pin_memory=is_pin_memory_available(),
                ),
            )
        ctx = self._mamba_ctx
        ctx.temporal_replay = self._spec_replay is not None
        if not ctx.is_initialized:
            if copy_funcs is None:
                copy_funcs = self.model.get_mamba_state_copy_funcs(
                    get_mamba_types(kv_cache_config)
                )
            forward_context = self.vllm_config.compilation_config.static_forward_context
            ctx.initialize_from_forward_context(
                kv_cache_config,
                forward_context,
                copy_funcs,
                [block_tables[group_id] for group_id in mamba_group_ids],
            )
        return ctx

    def _compute_align_skip_flags(
        self,
        input_batch: InputBatch,
        mamba_block_size: int,
    ) -> tuple[bool, bool]:
        if self._pp_size != 1 or input_batch.is_dummy_batch or mamba_block_size <= 0:
            return False, False
        num_reqs = input_batch.num_reqs
        idx_np = input_batch.idx_mapping_np
        if not bool(self._mamba_bounds_valid[idx_np[:num_reqs]].all()):
            return False, False

        drafts = input_batch.num_draft_tokens_per_req
        use_async = self._use_async_scheduling
        skip_precopy = True
        skip_post = True
        for b in range(num_reqs):
            r = int(idx_np[b])
            qlen = int(input_batch.num_scheduled_tokens[b])
            draft_b = int(drafts[b]) if drafts is not None else 0
            np_comp = int(input_batch.num_computed_tokens_np[b])
            lag = int(self._last_scheduled_draft[r]) if use_async else 0
            low_before = max(int(self._mamba_min_computed[r]), np_comp - lag)
            high_before = min(int(self._mamba_max_computed[r]), np_comp)
            if low_before < 0 or low_before > high_before:
                self._mamba_bounds_valid[r] = False
                return False, False

            if self._mamba_needs_seed_np[r]:
                src_min = (low_before + mamba_block_size - 1) // mamba_block_size - 1
                src_max = (high_before + mamba_block_size - 1) // mamba_block_size - 1
            else:
                src_min = int(self._mamba_col_min[r])
                src_max = int(self._mamba_col_max[r])
            dst_min = (low_before + qlen + mamba_block_size - 1) // mamba_block_size - 1
            dst_max = (
                high_before + qlen + mamba_block_size - 1
            ) // mamba_block_size - 1

            row_skip_precopy = src_max < 0 or (
                src_min == src_max == dst_min == dst_max
                and not (qlen == 1 and self._mamba_could_have_multi_accepted[r])
            )
            if not row_skip_precopy:
                skip_precopy = False

            after_max = high_before + qlen
            no_block = (low_before // mamba_block_size) == (
                after_max // mamba_block_size
            )
            no_ckpt64 = (
                not self._req_has_decode_ckpt[r]
                or mamba_block_size < 128
                or ((low_before // 64) == (after_max // 64))
            )
            if not (no_block and no_ckpt64):
                skip_post = False

            self._mamba_needs_seed_np[r] = False
            self._mamba_col_min[r] = dst_min
            self._mamba_col_max[r] = dst_max
            self._mamba_min_computed[r] = low_before + max(qlen - draft_b, 0)
            self._mamba_max_computed[r] = after_max
            self._last_scheduled_draft[r] = draft_b
            if draft_b > 0:
                self._mamba_could_have_multi_accepted[r] = True
            elif qlen == 1:
                self._mamba_could_have_multi_accepted[r] = False

        return skip_precopy, skip_post

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Move align-mode or non-align spec-tail recurrent state before forward."""
        self._batch_num_accepted_ready_key = None
        if self._align_mode:
            self._pending_postprocess_can_skip = False
            self._pending_postprocess_skip_key = None
        if input_batch.num_reqs == 0:
            return
        pure_spec_decode = bool(
            input_batch.num_draft_tokens_per_req is not None
            and not np.any(input_batch.is_prefilling_np)
            and np.all(input_batch.num_draft_tokens_per_req > 0)
        )
        if not self._align_mode:
            if not self._needs_non_align_spec_tail:
                return
            mamba_group_ids, _ = self._get_mamba_group_info(kv_cache_config)
            ctx = self._ensure_align_ctx(kv_cache_config, mamba_group_ids, block_tables)
            pure_spec_replay = bool(self._spec_replay is not None and pure_spec_decode)
            if self._spec_replay is not None:
                if pure_spec_replay and self.device.type == "cuda":
                    sr = self._spec_replay
                    num_padded = input_batch.num_reqs_after_padding
                    block_sr = triton.next_power_of_2(max(sr.max_rows, num_padded, 16))
                    _prepare_pure_spec_replay_and_accepted_kernel[(1,)](
                        input_batch.idx_mapping,
                        input_batch.query_start_loc,
                        num_computed_tokens,
                        self.num_accepted_tokens_gpu,
                        self._batch_num_accepted_gpu,
                        sr.accepted,
                        sr.verified,
                        sr.side,
                        sr.spec_replay,
                        sr.spec_map,
                        sr.spec_ckpt_token,
                        sr.spec_ckpt_slot,
                        sr.plain_replay,
                        sr.plain_map,
                        sr.plain_ckpt_slot,
                        ctx.block_table_ptrs,
                        ctx.block_table_stride_req,
                        sr.spec_ckpt_slot,
                        input_batch.num_reqs,
                        num_padded,
                        MAX_ROWS=sr.max_rows,
                        NUM_GROUPS=ctx.block_table_ptrs.numel(),
                        MAMBA_BLOCK_SIZE=0,
                        BLOCK=block_sr,
                        HAS_DECODE_CKPT=False,
                        DECODE_CKPT_MAX_REQS=0,
                        num_warps=1,
                    )
                    self._batch_num_accepted_ready_key = (
                        input_batch.idx_mapping.data_ptr(),
                        input_batch.num_reqs,
                        num_padded,
                    )
                else:
                    self._spec_replay.prepare(
                        input_batch.idx_mapping,
                        input_batch.query_start_loc,
                        num_computed_tokens,
                        input_batch.num_draft_tokens_per_req,
                        input_batch.is_prefilling_np,
                        input_batch.num_reqs,
                        ctx.block_table_ptrs,
                        ctx.block_table_stride_req,
                        0,
                        decode_ckpt_slots=None,
                    )
            if pure_spec_replay:
                return
            block = 256
            _preprocess_mamba_non_align_tail_kernel[
                (triton.cdiv(input_batch.num_reqs, block),)
            ](
                input_batch.idx_mapping,
                self._mamba_state_idx_gpu,
                input_batch.query_start_loc,
                self.num_accepted_tokens_gpu,
                self._mamba_src_col_gpu,
                self._mamba_token_bias_gpu,
                input_batch.num_reqs,
                BLOCK_SIZE=block,
            )
            run_mamba_align_precopy(
                ctx,
                input_batch.num_reqs,
                self._mamba_state_idx_gpu,
                self._mamba_src_col_gpu,
                self._mamba_token_bias_gpu,
                input_batch.idx_mapping,
                input_batch.query_start_loc,
            )
            return
        mamba_group_ids, mamba_spec = self._get_mamba_group_info(kv_cache_config)
        ctx = self._ensure_align_ctx(kv_cache_config, mamba_group_ids, block_tables)
        skip_precopy, skip_post = self._compute_align_skip_flags(
            input_batch, mamba_spec.block_size
        )
        if skip_post:
            self._pending_postprocess_can_skip = True
            self._pending_postprocess_skip_key = (
                input_batch.idx_mapping.data_ptr(),
                input_batch.num_reqs,
            )

        num_padded = input_batch.num_reqs_after_padding
        if (
            self._spec_replay is not None
            and pure_spec_decode
            and self.device.type == "cuda"
            and mamba_spec.block_size > 8
        ):
            sr = self._spec_replay
            has_decode_ckpt = (
                self._decode_ckpt_slots_gpu is not None and mamba_spec.block_size >= 128
            )
            block_sr = triton.next_power_of_2(
                max(sr.max_rows, num_padded, input_batch.num_reqs, 16)
            )
            _preprocess_mamba_align_and_spec_replay_kernel[(1,)](
                input_batch.idx_mapping,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                input_batch.query_start_loc,
                self.num_accepted_tokens_gpu,
                self._mamba_src_col_gpu,
                self._mamba_token_bias_gpu,
                self._batch_num_accepted_gpu,
                sr.accepted,
                sr.verified,
                sr.side,
                sr.spec_replay,
                sr.spec_map,
                sr.spec_ckpt_token,
                sr.spec_ckpt_slot,
                sr.plain_replay,
                sr.plain_map,
                sr.plain_ckpt_slot,
                ctx.block_table_ptrs,
                ctx.block_table_stride_req,
                self._decode_ckpt_slots_gpu if has_decode_ckpt else sr.spec_ckpt_slot,
                input_batch.num_reqs,
                num_padded,
                MAX_ROWS=sr.max_rows,
                NUM_GROUPS=ctx.block_table_ptrs.numel(),
                MAMBA_BLOCK_SIZE=mamba_spec.block_size,
                BLOCK=block_sr,
                HAS_DECODE_CKPT=has_decode_ckpt,
                DECODE_CKPT_MAX_REQS=(
                    self._decode_ckpt_slots_gpu.shape[1] if has_decode_ckpt else 0
                ),
                num_warps=1 if block_sr <= 64 else 4,
            )
            self._batch_num_accepted_ready_key = (
                input_batch.idx_mapping.data_ptr(),
                input_batch.num_reqs,
                num_padded,
            )
        else:
            block = 256
            write_padded = (
                num_padded if num_padded <= self._batch_num_accepted_gpu.shape[0] else 0
            )
            preprocess_mamba_align_fused_kernel[
                (triton.cdiv(max(input_batch.num_reqs, write_padded), block),)
            ](
                input_batch.idx_mapping,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                input_batch.query_start_loc,
                self.num_accepted_tokens_gpu,
                self._mamba_src_col_gpu,
                self._mamba_token_bias_gpu,
                input_batch.num_reqs,
                BLOCK_SIZE=block,
                MAMBA_BLOCK_SIZE=mamba_spec.block_size,
                batch_num_accepted_out_ptr=(
                    self._batch_num_accepted_gpu if write_padded > 0 else None
                ),
                num_reqs_padded=write_padded,
            )
            if write_padded > 0:
                self._batch_num_accepted_ready_key = (
                    input_batch.idx_mapping.data_ptr(),
                    input_batch.num_reqs,
                    write_padded,
                )
            if self._spec_replay is not None:
                self._spec_replay.prepare(
                    input_batch.idx_mapping,
                    input_batch.query_start_loc,
                    num_computed_tokens,
                    input_batch.num_draft_tokens_per_req,
                    input_batch.is_prefilling_np,
                    input_batch.num_reqs,
                    ctx.block_table_ptrs,
                    ctx.block_table_stride_req,
                    mamba_spec.block_size,
                    decode_ckpt_slots=self._decode_ckpt_slots_gpu,
                )
        if not skip_precopy:
            run_mamba_align_precopy(
                ctx,
                input_batch.num_reqs,
                self._mamba_state_idx_gpu,
                self._mamba_src_col_gpu,
                self._mamba_token_bias_gpu,
                input_batch.idx_mapping,
                input_batch.query_start_loc,
            )

    def align_ubatch_split(self, input_batch: InputBatch, split_token: int) -> int:
        if not self._align_mode:
            return split_token
        # Align mode keeps one recurrent state slot per request and step: the
        # state block holding the chunk end. A request split between the two
        # micro-batches reads and writes that slot from both halves only if
        # the first half also ends inside that block.
        assert self._mamba_spec is not None, "preprocess_state resolves the spec"
        query_start_loc = input_batch.query_start_loc_np
        req = int(np.searchsorted(query_start_loc, split_token, side="right")) - 1
        if query_start_loc[req] == split_token:
            return split_token
        num_computed = int(input_batch.num_computed_tokens_np[req])
        seq_end = num_computed + int(input_batch.num_scheduled_tokens[req])
        block_size = self._mamba_spec.block_size
        last_block_start = (seq_end - 1) // block_size * block_size
        first_half_end = num_computed + split_token - int(query_start_loc[req])
        return split_token + max(0, last_block_start + 1 - first_half_end)

    def _get_dflash2_gdn_builders(
        self,
        attn_groups: list[list[AttentionGroup]],
    ) -> list[tuple[int, GDNAttentionMetadataBuilder]]:
        if self._dflash2_gdn_builders is None:
            builders: list[tuple[int, GDNAttentionMetadataBuilder]] = []
            for kv_cache_group_id, groups in enumerate(attn_groups):
                for group in groups:
                    builder = group.get_metadata_builder(0)
                    if isinstance(builder, GDNAttentionMetadataBuilder):
                        builders.append((kv_cache_group_id, builder))
            self._dflash2_gdn_builders = builders
        return self._dflash2_gdn_builders

    def _get_dflash2_smallq_builders(
        self,
        attn_groups: list[list[AttentionGroup]],
    ) -> list[tuple[int, FlashAttnV100MetadataBuilder]]:
        if self._dflash2_smallq_builders is None:
            builders: list[tuple[int, FlashAttnV100MetadataBuilder]] = []
            for kv_cache_group_id, groups in enumerate(attn_groups):
                for group in groups:
                    builder = group.get_metadata_builder(0)
                    if isinstance(builder, FlashAttnV100MetadataBuilder):
                        builders.append((kv_cache_group_id, builder))
            self._dflash2_smallq_builders = builders
        return self._dflash2_smallq_builders

    def _get_ple_short_conv_builders(
        self,
        attn_groups: list[list[AttentionGroup]],
    ) -> list[tuple[int, AttentionGroup, PleShortConvAttentionMetadataBuilder]]:
        if self._ple_short_conv_builders is None:
            builders: list[
                tuple[int, AttentionGroup, PleShortConvAttentionMetadataBuilder]
            ] = []
            for kv_cache_group_id, groups in enumerate(attn_groups):
                for group in groups:
                    builder = group.get_metadata_builder(0)
                    if isinstance(builder, PleShortConvAttentionMetadataBuilder):
                        builders.append((kv_cache_group_id, group, builder))
            self._ple_short_conv_builders = builders
        return self._ple_short_conv_builders

    def _get_attn_groups_without(
        self,
        attn_groups: list[list[AttentionGroup]],
        skip_group_ids: tuple[int, ...],
    ) -> list[list[AttentionGroup]]:
        key = (id(attn_groups), skip_group_ids)
        cached = self._cached_filtered_attn_groups.get(key)
        if cached is None:
            skip_set = set(skip_group_ids)
            cached = [
                [] if gid in skip_set else groups
                for gid, groups in enumerate(attn_groups)
            ]
            self._cached_filtered_attn_groups[key] = cached
        return cached

    def _ensure_arange_capacity(self, needed: int) -> torch.Tensor:
        if needed > self._arange_int32_gpu.shape[0]:
            cap = max(needed, self._arange_int32_gpu.shape[0] * 2)
            self._arange_int32_gpu = torch.arange(
                cap, dtype=torch.int32, device=self.device
            )
        return self._arange_int32_gpu[:needed]

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_id: int = 0,
    ) -> dict[str, Any]:
        if self._spec_replay is not None and not self._spec_replay.group_of:
            mamba_group_ids, _ = self._get_mamba_group_info(kv_cache_config)
            if len(mamba_group_ids) > self._spec_replay.num_groups:
                raise ValueError("GDN speculative replay supports 8 Mamba groups")
            for group, group_id in enumerate(mamba_group_ids):
                for name in kv_cache_config.kv_cache_groups[group_id].layer_names:
                    self._spec_replay.group_of[name] = group
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        qsl_np = input_batch.query_start_loc_np
        if not qsl_np.flags.writeable:
            qsl_np = qsl_np.copy()
        query_start_loc_cpu = torch.from_numpy(qsl_np)
        max_query_len = int(input_batch.num_scheduled_tokens.max())

        any_prefilling = bool(np.any(input_batch.is_prefilling_np))
        if not any_prefilling and num_reqs <= self._spec_mask_table_cpu.shape[1]:
            is_prefilling = self._spec_mask_table_cpu[0, :num_reqs]
        else:
            is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
            isp_np = input_batch.is_prefilling_np
            if not isp_np.flags.writeable:
                isp_np = isp_np.copy()
            is_prefilling[: input_batch.num_reqs] = torch.from_numpy(isp_np)
        # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens
        # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only
        # compute them during actual (non-capture) forward execution.
        num_accepted_tokens = None
        num_decode_draft_tokens_cpu = None
        common_gdn_metadata = None
        prepared_dflash2_gdn_metadata = None
        prepared_dflash2_smallq_metadata = None
        prebuilt_ple_metadata: list[
            tuple[list[str], PleShortConvAttentionMetadata]
        ] = []
        ple_skip_group_ids: list[int] = []
        ready_key = self._batch_num_accepted_ready_key
        self._batch_num_accepted_ready_key = None
        if not for_capture:
            expected_key = (
                input_batch.idx_mapping.data_ptr(),
                input_batch.num_reqs,
                num_reqs,
            )
            if ready_key == expected_key:
                num_accepted_tokens = self._batch_num_accepted_gpu[:num_reqs]
            elif (
                self.device.type == "cuda"
                # With the TP prefill overlap on, boots that used this Triton
                # launch and a populated Triton cache prefilled 8482 tokens
                # (TP2 on two RTX 8000) in 7.06-7.07 s in 3 of 3 boots; boots
                # with the torch path took 5.64-5.84 s in 7 of 9 boots.
                and not self._tp_prefill_overlap
                and num_reqs <= self._batch_num_accepted_gpu.shape[0]
            ):
                block_acc = triton.next_power_of_2(max(num_reqs, 16))
                _gather_batch_num_accepted_kernel[(1,)](
                    input_batch.idx_mapping,
                    self.num_accepted_tokens_gpu,
                    self._batch_num_accepted_gpu,
                    input_batch.num_reqs,
                    num_reqs,
                    BLOCK=block_acc,
                    num_warps=1,
                )
                num_accepted_tokens = self._batch_num_accepted_gpu[:num_reqs]
            else:
                num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
                num_accepted_tokens[: input_batch.num_reqs] = (
                    self.num_accepted_tokens_gpu[input_batch.idx_mapping]
                )

            pure_spec_decode = bool(
                not any_prefilling
                and input_batch.num_reqs > 0
                and input_batch.num_draft_tokens_per_req is not None
                and np.all(input_batch.num_draft_tokens_per_req > 0)
            )
            # GDN uses >= 0 to select spec-decode rows, so non-decode rows
            # need the -1 sentinel rather than a raw zero draft count.
            num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
            if pure_spec_decode:
                num_decode_draft_tokens_np[: input_batch.num_reqs] = (
                    input_batch.num_draft_tokens_per_req
                )
            elif input_batch.num_draft_tokens_per_req is not None:
                spec_decode_mask = (
                    input_batch.num_draft_tokens_per_req > 0
                ) & ~input_batch.is_prefilling_np
                num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                    spec_decode_mask,
                    input_batch.num_draft_tokens_per_req,
                    -1,
                )
            num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)
            if self._use_common_gdn_metadata:
                speculative_config = self.vllm_config.speculative_config
                assert speculative_config is not None
                num_spec_state_tokens = (
                    speculative_config.num_speculative_state_tokens()
                )
                if (
                    pure_spec_decode
                    and num_spec_state_tokens > 0
                    and input_batch.num_reqs <= self._spec_mask_table_cpu.shape[0] - 1
                    and num_reqs <= self._spec_mask_table_cpu.shape[1]
                ):
                    n_spec = input_batch.num_reqs
                    n_spec_toks = input_batch.num_tokens
                    spec_token_size = min(
                        n_spec * (num_spec_state_tokens + 1),
                        n_spec_toks,
                    )
                    common_gdn_metadata = CommonGDNSpecMetadata(
                        num_prefills=0,
                        num_prefill_tokens=0,
                        num_decodes=0,
                        num_decode_tokens=0,
                        num_spec_decodes=n_spec,
                        num_spec_decode_tokens=n_spec_toks,
                        spec_query_start_loc=input_batch.query_start_loc[: n_spec + 1],
                        non_spec_query_start_loc=None,
                        non_spec_query_start_loc_cpu=None,
                        spec_sequence_masks_cpu=self._spec_mask_table_cpu[
                            n_spec, :num_reqs
                        ],
                        spec_sequence_masks=self._spec_mask_table_gpu[
                            n_spec, :num_reqs
                        ],
                        spec_token_indx=self._ensure_arange_capacity(spec_token_size),
                        non_spec_token_indx=self._empty_int32_gpu,
                    )
                else:
                    common_gdn_metadata = compute_common_gdn_attn_metadata(
                        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
                        query_start_loc=input_batch.query_start_loc,
                        query_start_loc_cpu=query_start_loc_cpu,
                        num_spec_state_tokens=num_spec_state_tokens,
                        legacy_mixed_decode_routing=(
                            bool(self.gdn_state_policy.legacy_mixed_decode_routing)
                        ),
                    )

            if (
                (
                    self._use_dflash2_fused_gdn_metadata
                    or self._use_mtp4_fused_gdn_metadata
                )
                and cudagraph_mode == CUDAGraphMode.FULL
                and common_gdn_metadata is not None
            ):
                prepared_result = prepare_dflash2_gdn_group_metadata(
                    builders_by_group=self._get_dflash2_gdn_builders(attn_groups),
                    block_tables=block_tables,
                    common_gdn_metadata=common_gdn_metadata,
                    num_accepted_tokens=num_accepted_tokens,
                    num_actual_tokens=num_tokens,
                    descriptor=self._dflash2_gdn_group_descriptor,
                    state_start_indices=(
                        self._mamba_state_idx_gpu
                        if self._use_dflash2_fused_gdn_metadata and self._align_mode
                        else None
                    ),
                    req_index_mapping=(
                        input_batch.idx_mapping
                        if self._use_dflash2_fused_gdn_metadata and self._align_mode
                        else None
                    ),
                    seq_lens=(
                        input_batch.seq_lens
                        if self._use_mtp4_fused_gdn_metadata and self._align_mode
                        else None
                    ),
                    enable_mtp4=self._use_mtp4_fused_gdn_metadata,
                )
                if prepared_result is not None:
                    (
                        prepared_dflash2_gdn_metadata,
                        self._dflash2_gdn_group_descriptor,
                    ) = prepared_result
                    if not self._dflash2_fused_gdn_metadata_logged:
                        logger.info(
                            "Fused speculative GDN metadata active for %d cache "
                            "groups (%s).",
                            len(prepared_dflash2_gdn_metadata),
                            "MTP" if self._use_mtp4_fused_gdn_metadata else "DFlash2",
                        )
                        self._dflash2_fused_gdn_metadata_logged = True

            if (
                self._use_dflash2_grouped_smallq_metadata
                and cudagraph_mode == CUDAGraphMode.FULL
                and common_gdn_metadata is not None
            ):
                smallq_builders = self._get_dflash2_smallq_builders(attn_groups)
                if smallq_builders:
                    seq_lens_cpu = input_batch.seq_lens_cpu_upper_bound[:num_reqs]
                    max_seq_len_hint = int(seq_lens_cpu.max().item())
                    prepared_smallq_result = prepare_dflash2_smallq_group_metadata(
                        builders_by_group=smallq_builders,
                        block_tables=block_tables,
                        seq_lens=input_batch.seq_lens,
                        query_start_loc=input_batch.query_start_loc,
                        query_start_loc_cpu=query_start_loc_cpu,
                        num_reqs=num_reqs,
                        num_query_tokens=num_tokens,
                        max_seq_len_hint=max_seq_len_hint,
                        workspace_seq_capacity_cap=self.max_model_len,
                        descriptor=self._dflash2_smallq_group_descriptor,
                    )
                    if prepared_smallq_result is not None:
                        (
                            prepared_dflash2_smallq_metadata,
                            self._dflash2_smallq_group_descriptor,
                        ) = prepared_smallq_result
                        if not self._dflash2_grouped_smallq_metadata_logged:
                            logger.info(
                                "DFlash2 grouped small-query metadata active for %d "
                                "full-attention cache groups.",
                                len(prepared_dflash2_smallq_metadata),
                            )
                            self._dflash2_grouped_smallq_metadata_logged = True

            if (
                pure_spec_decode
                and cudagraph_mode == CUDAGraphMode.FULL
                and not input_batch.is_dummy_batch
                and self.device.type == "cuda"
            ):
                ple_builders = self._get_ple_short_conv_builders(attn_groups)
                if ple_builders:
                    n_spec = input_batch.num_reqs
                    n_spec_toks = input_batch.num_tokens
                    use_align_bt = self.cache_config.mamba_cache_mode not in (
                        "all",
                        "none",
                    )
                    block_ple = triton.next_power_of_2(max(num_reqs + 1, 16))
                    for gid, ple_group, builder in ple_builders:
                        if (
                            not builder.use_spec_decode
                            or not builder.use_full_cuda_graph
                            or n_spec > builder.decode_cudagraph_max_bs
                            or n_spec_toks > builder.decode_cudagraph_max_tokens
                            or not isinstance(builder.kv_cache_spec, MambaSpec)
                            or len(attn_groups[gid]) != 1
                        ):
                            prebuilt_ple_metadata.clear()
                            ple_skip_group_ids.clear()
                            break
                        bt_gid = block_tables[gid]
                        _prepare_ple_short_conv_spec_metadata_kernel[(1,)](
                            bt_gid,
                            bt_gid.stride(0),
                            input_batch.seq_lens,
                            input_batch.query_start_loc,
                            num_accepted_tokens,
                            builder.spec_state_indices_tensor,
                            builder.spec_sequence_masks,
                            builder.spec_query_start_loc,
                            builder.num_accepted_tokens,
                            n_spec,
                            num_reqs,
                            MAMBA_BLOCK_SIZE=builder.kv_cache_spec.block_size,
                            NULL_BLOCK=NULL_BLOCK_ID,
                            USE_ALIGN_COL=use_align_bt,
                            BLOCK=block_ple,
                            num_warps=1,
                        )
                        ple_meta = PleShortConvAttentionMetadata(
                            num_prefills=0,
                            num_prefill_tokens=0,
                            num_decodes=0,
                            num_decode_tokens=0,
                            num_reqs=num_reqs,
                            num_spec_decodes=n_spec,
                            num_spec_decode_tokens=n_spec_toks,
                            num_actual_tokens=num_tokens,
                            spec_query_len=builder.num_spec + 1,
                            max_prefill_query_len=0,
                            query_start_loc=input_batch.query_start_loc[: num_reqs + 1],
                            state_indices_tensor=bt_gid[:0, 0],
                            has_initial_states_p=None,
                            has_initial_states_d=None,
                            non_spec_query_start_loc=None,
                            spec_query_start_loc=builder.spec_query_start_loc[
                                : num_reqs + 1
                            ],
                            spec_state_indices_tensor=(
                                builder.spec_state_indices_tensor[:num_reqs]
                            ),
                            spec_sequence_masks=builder.spec_sequence_masks[:num_reqs],
                            spec_token_indx=self._ensure_arange_capacity(n_spec_toks),
                            non_spec_token_indx=self._empty_int32_gpu,
                            num_accepted_tokens=builder.num_accepted_tokens[:num_reqs],
                            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu[
                                :num_reqs
                            ],
                            nums_dict=None,
                            batch_ptr=None,
                            token_chunk_offset_ptr=None,
                            query_start_loc_p=None,
                            query_start_loc_d=None,
                            state_indices_tensor_p=None,
                            state_indices_tensor_d=None,
                            num_computed_tokens_p=None,
                            block_idx_last_scheduled_token=None,
                            block_idx_first_scheduled_token_p=None,
                            block_idx_last_computed_token=None,
                            block_idx_last_scheduled_token_prev_step=None,
                            seq_lens=input_batch.seq_lens[:num_reqs],
                        )
                        prebuilt_ple_metadata.append((ple_group.layer_names, ple_meta))
                        ple_skip_group_ids.append(gid)

        mamba_attn_metadata = MambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            common_gdn_metadata=common_gdn_metadata,
            prepared_dflash2_gdn_metadata=prepared_dflash2_gdn_metadata,
            prepared_dflash2_smallq_metadata=prepared_dflash2_smallq_metadata,
        )
        if (
            for_capture
            or input_batch.is_dummy_batch
            or cudagraph_mode == CUDAGraphMode.FULL
            or num_reqs <= 0
        ):
            bound_max_seq_len = self.max_model_len
        else:
            bound_max_seq_len = int(
                input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
            )
        effective_attn_groups = (
            self._get_attn_groups_without(attn_groups, tuple(ple_skip_group_ids))
            if ple_skip_group_ids
            else attn_groups
        )
        attn_metadata = build_attn_metadata(
            attn_groups=effective_attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=bound_max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            model_specific_attn_metadata=mamba_attn_metadata,
            for_cudagraph_capture=for_capture,
            is_dummy_batch=input_batch.is_dummy_batch or for_capture,
            prefix_anchor_lens=input_batch.prefix_anchor_lens,
            ubatch_id=ubatch_id,
            block_tables_cpu=getattr(input_batch, "_block_tables_cpu", None),
            is_all_prefilling=(
                not for_capture
                and not input_batch.is_dummy_batch
                and input_batch.num_reqs > 0
                and input_batch.num_draft_tokens == 0
                and any_prefilling
                and bool(input_batch.is_prefilling_np[: input_batch.num_reqs].all())
            ),
        )
        for layer_names, ple_meta in prebuilt_ple_metadata:
            for layer_name in layer_names:
                attn_metadata[layer_name] = ple_meta
        if common_gdn_metadata is not None:
            assert common_gdn_metadata.spec_query_start_loc.numel() == (
                common_gdn_metadata.num_spec_decodes + 1
            )
            # Metadata kernels/copies and FULL CUDA Graph replay are enqueued on
            # the same current stream, which already supplies the required
            # device ordering. Retain the old value check as an opt-in debug
            # fence while the no-sync route is quality- and trace-gated.
            if self.gdn_state_trace.sync_assert:
                assert (
                    common_gdn_metadata.spec_query_start_loc[-1].item()
                    == common_gdn_metadata.num_spec_decode_tokens
                )
        return attn_metadata

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
        *,
        already_recorded_accepted: bool = False,
    ) -> None:
        can_skip_align_post = False
        if self._align_mode:
            skip_key = self._pending_postprocess_skip_key
            can_skip_align_post = (
                self._pending_postprocess_can_skip
                and not isinstance(num_sampled, int)
                and skip_key == (idx_mapping.data_ptr(), idx_mapping.shape[0])
            )
            self._pending_postprocess_can_skip = False
            self._pending_postprocess_skip_key = None

        if not already_recorded_accepted:
            # Chunked prefill does not sample a token, so num_sampled can be 0.
            # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.
            if isinstance(num_sampled, int):
                num_reqs = idx_mapping.shape[0]
                if num_reqs:
                    _fill_num_accepted_kernel[(num_reqs,)](
                        idx_mapping,
                        self.num_accepted_tokens_gpu,
                        VALUE=max(num_sampled, 1),
                    )
            else:
                num_reqs = idx_mapping.shape[0]
                if num_reqs:
                    _scatter_num_accepted_kernel[(num_reqs,)](
                        idx_mapping, num_sampled, self.num_accepted_tokens_gpu
                    )
            if self._spec_replay is not None:
                self._spec_replay.record_accepted(
                    idx_mapping, self.num_accepted_tokens_gpu
                )
        if (
            self._align_mode
            and not can_skip_align_post
            and num_computed_tokens is not None
            and self._mamba_ctx is not None
            and idx_mapping.shape[0] > 0
        ):
            run_mamba_align_postprocess(
                self._mamba_ctx,
                idx_mapping.shape[0],
                self.num_accepted_tokens_gpu,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                idx_mapping,
                decode_ckpt_slots=self._decode_ckpt_slots_gpu,
                spec_verified=(
                    self._spec_replay.verified
                    if self._spec_replay is not None
                    else None
                ),
            )


@triton.jit
def _gather_batch_num_accepted_kernel(
    idx_mapping_ptr,
    num_accepted_ptr,
    out_ptr,
    num_reqs,
    num_reqs_padded,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    real_mask = offs < num_reqs
    out_mask = offs < num_reqs_padded
    req = tl.load(idx_mapping_ptr + offs, mask=real_mask, other=-1)
    valid = real_mask & (req >= 0)
    safe_req = tl.where(valid, req, 0)
    acc = tl.load(num_accepted_ptr + safe_req, mask=valid, other=1)
    tl.store(out_ptr + offs, tl.where(valid, acc, 1), mask=out_mask)


@triton.jit
def _prepare_ple_short_conv_spec_metadata_kernel(
    block_table_ptr,
    block_table_stride,
    seq_lens_ptr,
    query_start_loc_ptr,
    num_accepted_ptr,
    spec_state_indices_ptr,
    spec_sequence_masks_ptr,
    spec_query_start_loc_ptr,
    out_num_accepted_ptr,
    num_spec_decodes,
    batch_size,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    NULL_BLOCK: tl.constexpr,
    USE_ALIGN_COL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    real_mask = offs < num_spec_decodes
    req_mask = offs < batch_size
    qsl_mask = offs <= batch_size

    if USE_ALIGN_COL:
        seq_len = tl.load(seq_lens_ptr + offs, mask=real_mask, other=0)
        col = tl.maximum((seq_len - 1) // MAMBA_BLOCK_SIZE, 0)
    else:
        col = 0
    state_idx = tl.load(
        block_table_ptr + offs * block_table_stride + col,
        mask=real_mask,
        other=NULL_BLOCK,
    )
    tl.store(
        spec_state_indices_ptr + offs,
        tl.where(real_mask, state_idx, NULL_BLOCK),
        mask=req_mask,
    )
    tl.store(spec_sequence_masks_ptr + offs, real_mask, mask=req_mask)

    qsl_idx = tl.minimum(offs, num_spec_decodes)
    qsl_val = tl.load(query_start_loc_ptr + qsl_idx, mask=qsl_mask, other=0)
    tl.store(spec_query_start_loc_ptr + offs, qsl_val, mask=qsl_mask)

    acc_val = tl.load(num_accepted_ptr + offs, mask=real_mask, other=1)
    tl.store(
        out_num_accepted_ptr + offs,
        tl.where(real_mask, acc_val, 1),
        mask=req_mask,
    )


@triton.jit
def _prepare_pure_spec_replay_and_accepted_kernel(
    idx_mapping_ptr,
    query_start_loc_ptr,
    num_computed_ptr,
    num_accepted_tokens_ptr,
    batch_num_accepted_out_ptr,
    replay_accepted_ptr,
    verified_ptr,
    side_ptr,
    spec_replay_ptr,
    spec_map_ptr,
    spec_ckpt_token_ptr,
    spec_ckpt_slot_ptr,
    plain_replay_ptr,
    plain_map_ptr,
    plain_ckpt_slot_ptr,
    block_table_ptrs_ptr,
    block_table_stride,
    decode_ckpt_slots_ptr,
    num_reqs,
    num_reqs_padded,
    MAX_ROWS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DECODE_CKPT: tl.constexpr = False,
    DECODE_CKPT_MAX_REQS: tl.constexpr = 0,
):
    offs = tl.arange(0, BLOCK)
    live = offs < num_reqs
    in_table = offs < MAX_ROWS
    req = tl.load(idx_mapping_ptr + offs, mask=live, other=-1)
    valid = live & (req >= 0)
    safe_req = tl.where(valid, req, 0)

    out_mask = offs < num_reqs_padded
    cur_acc = tl.load(num_accepted_tokens_ptr + safe_req, mask=valid, other=1)
    tl.store(
        batch_num_accepted_out_ptr + offs,
        tl.where(valid, cur_acc, 1),
        mask=out_mask,
    )

    verified = tl.load(verified_ptr + safe_req, mask=valid, other=0)
    accepted = tl.load(replay_accepted_ptr + safe_req, mask=valid, other=0)
    replay = tl.where(valid & (verified != 0), accepted, 0)
    side = tl.load(side_ptr + safe_req, mask=valid, other=0) ^ 1
    tl.store(side_ptr + safe_req, side, mask=valid)
    tl.store(verified_ptr + safe_req, 1, mask=valid)
    tl.store(spec_replay_ptr + offs, replay, mask=in_table)
    tl.store(
        spec_map_ptr + offs,
        tl.where(valid, 2 * safe_req + side, 0),
        mask=in_table,
    )
    tl.store(spec_ckpt_token_ptr + offs, -1, mask=in_table)
    tl.store(plain_replay_ptr + offs, 0, mask=in_table)
    tl.store(plain_map_ptr + offs, 0, mask=in_table)
    for group in tl.static_range(NUM_GROUPS):
        tl.store(
            spec_ckpt_slot_ptr + group * MAX_ROWS + offs,
            -1,
            mask=in_table,
        )
        tl.store(
            plain_ckpt_slot_ptr + group * MAX_ROWS + offs,
            -1,
            mask=in_table,
        )


@triton.jit
def _preprocess_mamba_align_and_spec_replay_kernel(
    idx_mapping_ptr,
    state_idx_ptr,
    num_computed_tokens_ptr,
    query_start_loc_ptr,
    num_accepted_tokens_ptr,
    src_col_ptr,
    token_bias_ptr,
    batch_num_accepted_out_ptr,
    replay_accepted_ptr,
    verified_ptr,
    side_ptr,
    spec_replay_ptr,
    spec_map_ptr,
    spec_ckpt_token_ptr,
    spec_ckpt_slot_ptr,
    plain_replay_ptr,
    plain_map_ptr,
    plain_ckpt_slot_ptr,
    block_table_ptrs_ptr,
    block_table_stride,
    decode_ckpt_slots_ptr,
    num_reqs,
    num_reqs_padded,
    MAX_ROWS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DECODE_CKPT: tl.constexpr = False,
    DECODE_CKPT_MAX_REQS: tl.constexpr = 0,
):
    offs = tl.arange(0, BLOCK)
    live = offs < num_reqs
    in_table = offs < MAX_ROWS
    req = tl.load(idx_mapping_ptr + offs, mask=live, other=-1)
    valid = live & (req >= 0)
    safe_req = tl.where(valid, req, 0)

    state_idx = tl.load(state_idx_ptr + safe_req, mask=live, other=-1)
    num_computed = tl.load(num_computed_tokens_ptr + safe_req, mask=live, other=0)
    seeded_state_idx = (num_computed + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1
    state_idx = tl.where(state_idx == -2, seeded_state_idx, state_idx)
    num_accepted = tl.load(num_accepted_tokens_ptr + safe_req, mask=live, other=1)
    token_bias = tl.maximum(num_accepted - 1, 0)
    tl.store(src_col_ptr + safe_req, state_idx, mask=live)
    tl.store(token_bias_ptr + safe_req, token_bias, mask=live)

    query_start = tl.load(query_start_loc_ptr + offs, mask=live, other=0)
    query_end = tl.load(query_start_loc_ptr + offs + 1, mask=live, other=0)
    query_len = query_end - query_start
    computed_after = num_computed + query_len
    new_state_idx = (computed_after + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1
    tl.store(state_idx_ptr + safe_req, new_state_idx, mask=live)
    crossed_boundary = (state_idx >= 0) & (state_idx != new_state_idx)
    single_token_tail = (query_len == 1) & (token_bias > 0)
    reset_accepted = crossed_boundary | single_token_tail
    tl.store(
        num_accepted_tokens_ptr + safe_req,
        1,
        mask=live & reset_accepted,
    )
    out_mask = offs < num_reqs_padded
    post_accepted = tl.where(live & ~reset_accepted, num_accepted, 1)
    tl.store(batch_num_accepted_out_ptr + offs, post_accepted, mask=out_mask)

    verified = tl.load(verified_ptr + safe_req, mask=valid, other=0)
    rep_accepted = tl.load(replay_accepted_ptr + safe_req, mask=valid, other=0)
    replay = tl.where(valid & (verified != 0), rep_accepted, 0)
    side = tl.load(side_ptr + safe_req, mask=valid, other=0) ^ 1
    tl.store(side_ptr + safe_req, side, mask=valid)
    tl.store(verified_ptr + safe_req, 1, mask=valid)
    tl.store(spec_replay_ptr + offs, replay, mask=in_table)
    tl.store(
        spec_map_ptr + offs,
        tl.where(valid, 2 * safe_req + side, 0),
        mask=in_table,
    )

    computed = tl.where(valid, num_computed, 0)
    after = tl.where(valid, computed_after, 0)
    boundary = (after // MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE
    ends_on_boundary = (after % MAMBA_BLOCK_SIZE) == 0
    has_full_ckpt = valid & (boundary > computed) & (ends_on_boundary == 0)
    at_start = (
        valid & (replay > 0) & (computed > 0) & ((computed % MAMBA_BLOCK_SIZE) == 0)
    )
    full_column = has_full_ckpt | at_start
    if HAS_DECODE_CKPT:
        boundary64 = (after // 64) * 64
        has_dec_ckpt = (
            valid & (boundary64 > computed) & (boundary64 % MAMBA_BLOCK_SIZE != 0)
        )
        parity = (boundary64 // 64) & 1
        slot0 = tl.load(
            decode_ckpt_slots_ptr + safe_req * 2 + parity,
            mask=has_dec_ckpt,
            other=-1,
        )
        has_dec_ckpt = has_dec_ckpt & (slot0 >= 0)
        in_round = has_full_ckpt | has_dec_ckpt
        has_ckpt = in_round | at_start
        active_boundary = tl.where(has_full_ckpt, boundary, boundary64)
        ckpt_token = tl.where(in_round, active_boundary - 1 - computed, -1)
    else:
        has_ckpt = has_full_ckpt | at_start
        ckpt_token = tl.where(has_full_ckpt, boundary - 1 - computed, -1)
    tl.store(spec_ckpt_token_ptr + offs, ckpt_token, mask=in_table)
    column = tl.where(
        has_full_ckpt,
        boundary // MAMBA_BLOCK_SIZE - 1,
        computed // MAMBA_BLOCK_SIZE - 1,
    )
    tl.store(plain_replay_ptr + offs, 0, mask=in_table)
    tl.store(plain_map_ptr + offs, 0, mask=in_table)
    for group in tl.static_range(NUM_GROUPS):
        table = tl.load(block_table_ptrs_ptr + group).to(tl.pointer_type(tl.int32))
        full_slot = tl.load(
            table + req * block_table_stride + column,
            mask=full_column & (req >= 0),
            other=-1,
        )
        if HAS_DECODE_CKPT:
            dec_slot = tl.load(
                decode_ckpt_slots_ptr
                + (group * DECODE_CKPT_MAX_REQS + req) * 2
                + parity,
                mask=has_dec_ckpt,
                other=-1,
            )
            slot = tl.where(full_column, full_slot, dec_slot)
        else:
            slot = full_slot
        tl.store(
            spec_ckpt_slot_ptr + group * MAX_ROWS + offs,
            tl.where(has_ckpt, slot, -1),
            mask=in_table,
        )
        tl.store(
            plain_ckpt_slot_ptr + group * MAX_ROWS + offs,
            -1,
            mask=in_table,
        )


@triton.jit
def _preprocess_mamba_non_align_tail_kernel(
    idx_mapping_ptr,
    state_idx_ptr,
    query_start_loc_ptr,
    num_accepted_tokens_ptr,
    src_col_ptr,
    token_bias_ptr,
    num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    """Materialize accepted spec slot into slot 0 before 1-token non-spec decode."""
    rows = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = rows < num_reqs
    req_indices = tl.load(idx_mapping_ptr + rows, mask=mask, other=0)
    num_accepted = tl.load(num_accepted_tokens_ptr + req_indices, mask=mask, other=1)
    token_bias = tl.maximum(num_accepted - 1, 0)
    tl.store(src_col_ptr + req_indices, 0, mask=mask)
    tl.store(state_idx_ptr + req_indices, 0, mask=mask)
    tl.store(token_bias_ptr + req_indices, token_bias, mask=mask)
    query_start = tl.load(query_start_loc_ptr + rows, mask=mask, other=0)
    query_end = tl.load(query_start_loc_ptr + rows + 1, mask=mask, other=0)
    single_token_tail = (query_end - query_start == 1) & (token_bias > 0)
    tl.store(
        num_accepted_tokens_ptr + req_indices,
        1,
        mask=mask & single_token_tail,
    )


@triton.jit
def _fill_num_accepted_kernel(
    idx_mapping_ptr,
    num_accepted_ptr,
    VALUE: tl.constexpr,
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx >= 0:
        tl.store(num_accepted_ptr + req_state_idx, VALUE)


@triton.jit
def _scatter_num_accepted_kernel(
    idx_mapping_ptr,
    num_sampled_ptr,
    num_accepted_ptr,
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    num_sampled = tl.load(num_sampled_ptr + row)
    tl.store(num_accepted_ptr + req_state_idx, tl.maximum(num_sampled, 1))

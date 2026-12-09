# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that compute logits from hidden_stats."""

import os
import time
from collections.abc import Callable

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.config.diagnostic_dump import (
    parse_margin_steps as _parse_step_filter,  # noqa: F401 - legacy import
)
from vllm.config.diagnostic_dump import (
    parse_token_probe as _parse_token_probe,  # noqa: F401 - legacy import
)
from vllm.config.execution_policy import communication_policy
from vllm.diagnostics import diagnostic_channel, diagnostics_for
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.sm70_topk_gather import gather_topk_pairs
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _ddtree_worker_profile_enabled() -> bool:
    return os.getenv("VLLM_DFLASH_DDTREE_WORKER_PROFILE", "0") == "1"


def _cuda_profile_enabled(tensor: torch.Tensor) -> bool:
    return (
        _ddtree_worker_profile_enabled()
        and torch.cuda.is_available()
        and tensor.is_cuda
    )


def _cuda_sync_breakdown_ms(tensor: torch.Tensor) -> tuple[float, float]:
    t0 = time.perf_counter()
    torch.cuda.current_stream(tensor.device).synchronize()
    current_stream_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    torch.accelerator.synchronize(tensor.device)
    device_extra_ms = (time.perf_counter() - t0) * 1000.0
    return current_stream_ms, device_extra_ms


def _cuda_stage_start(enabled: bool) -> torch.cuda.Event | None:
    if not enabled:
        return None
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _cuda_stage_ms(
    enabled: bool,
    start_event: torch.cuda.Event | None,
) -> float:
    if not enabled or start_event is None:
        return 0.0
    end_event = torch.cuda.Event(enable_timing=True)
    end_event.record()
    end_event.synchronize()
    return start_event.elapsed_time(end_event)


def _logits_channel(module, name):
    return diagnostic_channel(name, owner=getattr(module, "_diagnostics", None))


def _top_token_margin_dump_step(module: torch.nn.Module) -> int | None:
    channel = _logits_channel(module, "top_token_margin")
    policy = channel.policy
    if not policy.can_save():
        return None
    key = str(id(module))
    step = channel.advance(key)
    if not policy.allows("steps", step):
        return None
    if not channel.take(key, policy.value("max_dumps"), unlimited=True):
        return None
    return step


def _write_top_token_margin_record(record: dict[str, object], *, channel=None) -> None:
    if channel is None:
        channel = diagnostic_channel("top_token_margin")
    if not channel.policy.directory:
        return
    device = (
        torch.accelerator.current_device_index() if torch.cuda.is_available() else "cpu"
    )
    channel.append_json(f"top_token_margin_pid{os.getpid()}_cuda{device}.jsonl", record)


def _cuda_graph_capture_active() -> bool:
    if not torch.cuda.is_available():
        return False
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    try:
        return bool(is_capturing())
    except RuntimeError:
        return False


def _maybe_sync_top1_all_gather(
    module: torch.nn.Module, local_pair: torch.Tensor
) -> None:
    channel = _logits_channel(module, "top1_sync")
    policy = channel.policy
    raw_steps = policy.steps
    if not raw_steps or not local_pair.is_cuda:
        return
    if torch.compiler.is_compiling() or _cuda_graph_capture_active():
        return

    step = channel.advance(str(id(module)), start=1)
    if not policy.allows("steps", step):
        return

    mode = policy.mode.strip().lower()
    if mode == "d2h":
        _ = local_pair.detach().cpu()
    elif mode == "device":
        torch.accelerator.synchronize(local_pair.device)
    else:
        torch.cuda.current_stream(local_pair.device).synchronize()


# --8<-- [start:logits_processor]
@PluggableLayer.register("logits_processor")
class LogitsProcessor(PluggableLayer):
    """Process logits and apply logits processors from sampling metadata.

    This layer does the following:
    1. Gather logits from model hidden_states.
    2. Scale logits if needed.
    3. Apply logits processors (if any).
    """

    # --8<-- [end:logits_processor]

    def __init__(
        self,
        vocab_size: int,
        org_vocab_size: int | None = None,
        scale: float = 1.0,
        logits_as_input: bool = False,
        soft_cap: float | None = None,
    ) -> None:
        """
        Args:
            scale: A scaling factor to apply to the logits.
        """
        super().__init__()
        self._communication_policy = communication_policy()
        self.scale = scale
        self.vocab_size = vocab_size
        # Whether the input is logits (default is hidden states).
        self.logits_as_input = logits_as_input
        # original vocabulary size (without LoRA).
        self.org_vocab_size = org_vocab_size or vocab_size
        # Soft cap the logits. Used in Gemma 2.
        self.soft_cap = soft_cap
        # Whether to use gather or all-gather to gather the logits.
        self.use_all_gather = current_platform.use_all_gather()
        cfg = get_current_vllm_config_or_none()
        self._diagnostics = diagnostics_for(cfg)
        self._top1_exchange = (
            cfg.kernel_config.top1_exchange_callback() if cfg else None
        )
        self._packed_topk_enabled = (
            cfg is not None and cfg.kernel_config.sm70_packed_topk_gather
        )
        self._packed_topk_selections = (
            cfg.kernel_config.collective_kernel_selections if cfg is not None else None
        )

    def forward(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.logits_as_input:
            logits = hidden_states
        else:
            # Get the logits for the next tokens.
            logits = self._get_logits(hidden_states, lm_head, embedding_bias)
        return self._apply_logits_transforms(logits)

    def _apply_logits_transforms(
        self, logits: torch.Tensor | None
    ) -> torch.Tensor | None:
        if logits is not None:
            if self.soft_cap is not None:
                logits = logits / self.soft_cap
                logits = torch.tanh(logits)
                logits = logits * self.soft_cap

            if self.scale != 1.0:
                logits *= self.scale
        return logits

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """gather/all-gather the logits tensor across model parallel group."""
        if self.use_all_gather:
            # Gather is not supported for some devices such as TPUs.
            # Use all-gather instead.
            # NOTE(woosuk): Here, the outputs of every device should not be None
            # because XLA requires strict SPMD among all devices. Every device
            # should execute the same operations after gathering the logits.
            logits = tensor_model_parallel_all_gather(logits)
        else:
            # None may be returned for rank > 0
            logits = tensor_model_parallel_gather(logits)
        return logits

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        profile_enabled = _cuda_profile_enabled(hidden_states)
        pre_stream_sync_ms = 0.0
        pre_device_extra_sync_ms = 0.0
        if profile_enabled:
            pre_stream_sync_ms, pre_device_extra_sync_ms = _cuda_sync_breakdown_ms(
                hidden_states
            )
        pre_sync_ms = pre_stream_sync_ms + pre_device_extra_sync_ms

        # Get the logits for the next tokens.
        stage_start = _cuda_stage_start(profile_enabled)
        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
        local_lm_head_ms = _cuda_stage_ms(profile_enabled, stage_start)

        # Gather logits for TP
        stage_start = _cuda_stage_start(profile_enabled)
        logits = self._gather_logits(logits)
        gather_logits_ms = _cuda_stage_ms(profile_enabled, stage_start)

        # Remove paddings in vocab (if any).
        stage_start = _cuda_stage_start(profile_enabled)
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        trim_vocab_ms = _cuda_stage_ms(profile_enabled, stage_start)
        if profile_enabled:
            logger.info(
                "DFLASH_DDTREE_WORKER_PROFILE full_logits_split "
                "pre_sync_ms=%.3f local_lm_head_ms=%.3f "
                "gather_logits_ms=%.3f trim_vocab_ms=%.3f rows=%d "
                "local_vocab=%d output_vocab=%d use_all_gather=%s "
                "pre_stream_sync_ms=%.3f pre_device_extra_sync_ms=%.3f",
                pre_sync_ms,
                local_lm_head_ms,
                gather_logits_ms,
                trim_vocab_ms,
                int(hidden_states.shape[0]),
                int(lm_head.num_embeddings_per_partition),
                int(logits.shape[-1]) if logits is not None else -1,
                self.use_all_gather,
                pre_stream_sync_ms,
                pre_device_extra_sync_ms,
            )
        return logits

    def get_top_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vocab-parallel argmax without all-gathering full logits.

        Each TP rank computes local argmax, then only the (value, index) pairs
        are gathered and reduced. Communication: O(batch * 2 * tp_size) vs
        O(batch * vocab_size).
        """
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local argmax reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        tp_size = get_tensor_model_parallel_world_size()

        local_pair = None
        pair_getter = getattr(lm_head, "maybe_get_sm70_lm_head_top1_pair", None)
        if pair_getter is not None and self.soft_cap is None and self.scale == 1.0:
            local_pair = pair_getter(hidden_states, embedding_bias)
        if local_pair is not None and tp_size == 1:
            top_tokens = local_pair[:, 1].to(torch.int64)
            self._maybe_dump_top_token_margin(
                lm_head, hidden_states, embedding_bias, top_tokens
            )
            return top_tokens
        if local_pair is None:
            top1_getter = getattr(lm_head, "maybe_get_sm70_lm_head_top1", None)
            local_top1 = (
                None
                if top1_getter is None or self.soft_cap is not None or self.scale != 1.0
                else top1_getter(hidden_states, embedding_bias)
            )
            if local_top1 is None:
                logits = lm_head.quant_method.apply(
                    lm_head, hidden_states, bias=embedding_bias
                )
                if self.soft_cap is not None:
                    logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
                if self.scale != 1.0:
                    logits = logits * self.scale

                # Mask out padding entries beyond org_vocab_size on this shard.
                num_pad = lm_head.shard_indices.num_org_vocab_padding
                if num_pad > 0:
                    logits[..., -num_pad:] = -float("inf")

                local_max_vals, local_max_indices = logits.max(dim=-1)

                # Convert shard-local indices to global vocab indices.
                vocab_start = lm_head.shard_indices.org_vocab_start_index
                global_indices = local_max_indices + vocab_start
            else:
                local_max_vals, global_indices = local_top1

            if tp_size == 1:
                self._maybe_dump_top_token_margin(
                    lm_head, hidden_states, embedding_bias, global_indices
                )
                return global_indices

            # All-gather (value, index) pairs, then reduce to global argmax.
            # Use float32 to avoid bf16 precision loss on large vocab indices.
            local_pair = torch.stack(
                [local_max_vals.float(), global_indices.float()], dim=-1
            )
        _maybe_sync_top1_all_gather(self, local_pair)
        if self._top1_exchange is not None:
            exchanged_tokens = self._top1_exchange(local_pair)
            if exchanged_tokens is not None:
                return exchanged_tokens
        custom_top_tokens = self._maybe_custom_top1_argmax(local_pair)
        if custom_top_tokens is not None:
            self._maybe_dump_top_token_margin(
                lm_head, hidden_states, embedding_bias, custom_top_tokens
            )
            return custom_top_tokens

        # [batch, 2] -> [batch, 2 * tp_size]
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        # [batch, tp_size, 2] where [:, :, 0]=values, [:, :, 1]=indices
        gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        top_tokens = top_tokens.squeeze(-1).to(torch.int64)
        self._maybe_dump_top_token_margin(
            lm_head, hidden_states, embedding_bias, top_tokens
        )
        return top_tokens

    def get_topk_tokens_and_logprobs(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
        embedding_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vocab-parallel top-k with exact global logprobs.

        This keeps DDTree candidate extraction on the compact TP path: each
        rank computes local top-k and a local logsumexp, then gathers only
        ``top_k`` pairs plus one normalizer scalar per row.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local top-k reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )

        profile_enabled = _cuda_profile_enabled(hidden_states)
        pre_stream_sync_ms = 0.0
        pre_device_extra_sync_ms = 0.0
        if profile_enabled:
            pre_stream_sync_ms, pre_device_extra_sync_ms = _cuda_sync_breakdown_ms(
                hidden_states
            )
        pre_sync_ms = pre_stream_sync_ms + pre_device_extra_sync_ms
        stage_start = _cuda_stage_start(profile_enabled)
        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
        local_lm_head_ms = _cuda_stage_ms(profile_enabled, stage_start)

        stage_start = _cuda_stage_start(profile_enabled)
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits = logits * self.scale

        # Mask out padding entries beyond org_vocab_size on this shard.
        num_pad = lm_head.shard_indices.num_org_vocab_padding
        if num_pad > 0:
            logits[..., -num_pad:] = -float("inf")

        logits_float = logits.float()
        postprocess_ms = _cuda_stage_ms(profile_enabled, stage_start)
        local_k = min(top_k, logits_float.shape[-1])
        stage_start = _cuda_stage_start(profile_enabled)
        local_vals, local_indices = torch.topk(
            logits_float,
            k=local_k,
            dim=-1,
        )
        local_topk_ms = _cuda_stage_ms(profile_enabled, stage_start)
        stage_start = _cuda_stage_start(profile_enabled)
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        local_global_indices = local_indices + vocab_start
        local_indices_ms = _cuda_stage_ms(profile_enabled, stage_start)
        stage_start = _cuda_stage_start(profile_enabled)
        local_log_z = torch.logsumexp(logits_float, dim=-1, keepdim=True)
        local_logsumexp_ms = _cuda_stage_ms(profile_enabled, stage_start)

        tp_size = get_tensor_model_parallel_world_size()
        gather_vals_ms = 0.0
        gather_indices_ms = 0.0
        gather_logz_ms = 0.0
        global_logz_ms = 0.0
        merge_topk_ms = 0.0
        if tp_size > 1:
            stage_start = _cuda_stage_start(profile_enabled)
            gathered_vals = tensor_model_parallel_all_gather(local_vals, dim=-1)
            gather_vals_ms = _cuda_stage_ms(profile_enabled, stage_start)
            stage_start = _cuda_stage_start(profile_enabled)
            gathered_indices = tensor_model_parallel_all_gather(
                local_global_indices, dim=-1
            )
            gather_indices_ms = _cuda_stage_ms(profile_enabled, stage_start)
            stage_start = _cuda_stage_start(profile_enabled)
            gathered_log_z = tensor_model_parallel_all_gather(local_log_z, dim=-1)
            gather_logz_ms = _cuda_stage_ms(profile_enabled, stage_start)
            stage_start = _cuda_stage_start(profile_enabled)
            global_log_z = torch.logsumexp(
                gathered_log_z.float(),
                dim=-1,
                keepdim=True,
            )
            global_logz_ms = _cuda_stage_ms(profile_enabled, stage_start)
            effective_k = min(top_k, gathered_vals.shape[-1])
            stage_start = _cuda_stage_start(profile_enabled)
            top_vals, top_positions = torch.topk(
                gathered_vals.float(),
                k=effective_k,
                dim=-1,
            )
            top_indices = gathered_indices.gather(-1, top_positions)
            merge_topk_ms = _cuda_stage_ms(profile_enabled, stage_start)
        else:
            global_log_z = local_log_z
            top_vals = local_vals
            top_indices = local_global_indices

        stage_start = _cuda_stage_start(profile_enabled)
        top_logprobs = top_vals.float() - global_log_z
        logprob_ms = _cuda_stage_ms(profile_enabled, stage_start)
        if profile_enabled:
            logger.info(
                "DFLASH_DDTREE_WORKER_PROFILE compact_topk_split "
                "pre_sync_ms=%.3f local_lm_head_ms=%.3f "
                "postprocess_ms=%.3f local_topk_ms=%.3f "
                "local_indices_ms=%.3f local_logsumexp_ms=%.3f "
                "gather_vals_ms=%.3f gather_indices_ms=%.3f "
                "gather_logz_ms=%.3f global_logz_ms=%.3f "
                "merge_topk_ms=%.3f logprob_ms=%.3f rows=%d "
                "local_vocab=%d top_k=%d local_k=%d tp_size=%d "
                "pre_stream_sync_ms=%.3f pre_device_extra_sync_ms=%.3f",
                pre_sync_ms,
                local_lm_head_ms,
                postprocess_ms,
                local_topk_ms,
                local_indices_ms,
                local_logsumexp_ms,
                gather_vals_ms,
                gather_indices_ms,
                gather_logz_ms,
                global_logz_ms,
                merge_topk_ms,
                logprob_ms,
                int(hidden_states.shape[0]),
                int(logits_float.shape[-1]),
                top_k,
                local_k,
                tp_size,
                pre_stream_sync_ms,
                pre_device_extra_sync_ms,
            )
        return top_indices.to(torch.int64), top_logprobs

    def get_topk_tokens_and_logits(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
        embedding_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids, values, _ = self._get_topk_tokens_and_logits(
            lm_head, hidden_states, top_k, embedding_bias, retain_local_logits=False
        )
        return ids, values

    def get_topk_tokens_and_logits_with_fallback(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
        embedding_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        """Retain an existing dense projection for a possible sampling fallback.

        The callback gathers and transforms the original local logits only if
        needed. Fused candidate kernels that never materialize dense logits
        return no callback and retain their established fallback.
        """
        return self._get_topk_tokens_and_logits(
            lm_head, hidden_states, top_k, embedding_bias, retain_local_logits=True
        )

    def _gather_cached_logits(self, local_logits: torch.Tensor) -> torch.Tensor | None:
        logits = self._gather_logits(local_logits)
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        return self._apply_logits_transforms(logits)

    def get_compact_target_probe_with_fallback(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        """Select a target probe whose caller restores ties and guards cutoffs."""
        return self._get_topk_tokens_and_logits(
            lm_head,
            hidden_states,
            top_k,
            None,
            retain_local_logits=True,
            compact_target_probe=True,
        )

    def _get_topk_tokens_and_logits(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        top_k: int,
        embedding_bias: torch.Tensor | None,
        *,
        retain_local_logits: bool,
        compact_target_probe: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Callable[[], torch.Tensor | None] | None]:
        """Vocab-parallel global top-k logits without gathering full vocab."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local top-k reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )

        profile_enabled = _cuda_profile_enabled(hidden_states)
        pre_stream_sync_ms = 0.0
        pre_device_extra_sync_ms = 0.0
        if profile_enabled:
            pre_stream_sync_ms, pre_device_extra_sync_ms = _cuda_sync_breakdown_ms(
                hidden_states
            )
        pre_sync_ms = pre_stream_sync_ms + pre_device_extra_sync_ms

        stage_start = _cuda_stage_start(profile_enabled)
        local_logits = None
        # Wide compact target probes (k > 24, or hidden_dim >= 5120 where the
        # Cauchy-Schwarz residual grows with sqrt(K)) fail local QPN8
        # certification at high entropy and fall back to a slow masked FP16
        # head; dense FP16 GEMM + compact_half_topk is both faster and retains
        # local_logits for free cutoff-guard fallback.
        local_candidates = (
            None
            if (
                compact_target_probe
                and (top_k > 24 or int(hidden_states.shape[-1]) >= 5120)
            )
            else lm_head.maybe_get_sm70_dflash2_top20(
                hidden_states,
                top_k,
                embedding_bias,
            )
        )
        if local_candidates is None:
            logits = lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )
            if retain_local_logits:
                local_logits = logits
            local_lm_head_ms = _cuda_stage_ms(profile_enabled, stage_start)

            stage_start = _cuda_stage_start(profile_enabled)
            if self.soft_cap is not None:
                logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                logits = logits * self.scale

            num_pad = lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                if logits is local_logits:
                    logits = logits.clone()
                logits[..., -num_pad:] = -float("inf")

            logits_float = logits.float() if not compact_target_probe else None
            postprocess_ms = _cuda_stage_ms(profile_enabled, stage_start)

            local_k = min(top_k, logits.shape[-1])
            stage_start = _cuda_stage_start(profile_enabled)
            selected = None
            if compact_target_probe and 1 <= local_k <= 64:
                from vllm.model_executor.layers.sm70_compact_topk import (
                    compact_half_topk,
                )

                selected = compact_half_topk(logits)
                if selected is not None:
                    if local_k < 64:
                        selected = (
                            selected[0][..., :local_k].float().contiguous(),
                            selected[1][..., :local_k].contiguous(),
                        )
                    else:
                        selected = (
                            selected[0].float().contiguous(),
                            selected[1].contiguous(),
                        )
            if selected is None:
                local_vals, local_indices = torch.topk(
                    logits.float() if logits_float is None else logits_float,
                    k=local_k,
                    dim=-1,
                )
            else:
                local_vals, local_indices = selected
            local_topk_ms = _cuda_stage_ms(profile_enabled, stage_start)

            stage_start = _cuda_stage_start(profile_enabled)
            vocab_start = lm_head.shard_indices.org_vocab_start_index
            local_global_indices = local_indices + vocab_start
            local_indices_ms = _cuda_stage_ms(profile_enabled, stage_start)
            local_vocab_size = int(logits.shape[-1])
        else:
            local_vals, local_global_indices = local_candidates
            local_lm_head_ms = _cuda_stage_ms(profile_enabled, stage_start)
            stage_start = _cuda_stage_start(profile_enabled)
            # Positive scale and tanh soft-capping are monotonic, so applying
            # them after the exact local top-k preserves the dense ordering.
            if self.soft_cap is not None:
                local_vals = torch.tanh(local_vals / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                local_vals = local_vals * self.scale
            local_vals = local_vals.float()
            postprocess_ms = _cuda_stage_ms(profile_enabled, stage_start)
            local_k = int(local_vals.shape[-1])
            local_topk_ms = 0.0
            local_indices_ms = 0.0
            local_vocab_size = int(lm_head.weight.shape[0])

        tp_size = get_tensor_model_parallel_world_size()
        gather_vals_ms = 0.0
        gather_indices_ms = 0.0
        merge_topk_ms = 0.0
        if tp_size > 1:
            stage_start = _cuda_stage_start(profile_enabled)
            packed = gather_topk_pairs(
                local_vals,
                local_global_indices,
                vocab_size=lm_head.num_embeddings_padded,
                enabled=self._packed_topk_enabled,
                selections=self._packed_topk_selections,
            )
            if packed is None:
                gathered_vals = tensor_model_parallel_all_gather(local_vals, dim=-1)
                gather_vals_ms = _cuda_stage_ms(profile_enabled, stage_start)
                stage_start = _cuda_stage_start(profile_enabled)
                gathered_indices = tensor_model_parallel_all_gather(
                    local_global_indices, dim=-1
                )
                gather_indices_ms = _cuda_stage_ms(profile_enabled, stage_start)
            else:
                gathered_vals, gathered_indices = packed
                gather_vals_ms = _cuda_stage_ms(profile_enabled, stage_start)

            effective_k = min(top_k, gathered_vals.shape[-1])
            stage_start = _cuda_stage_start(profile_enabled)
            if (
                compact_target_probe
                and gathered_vals.dtype == torch.float32
                and 0 < gathered_vals.shape[-1] <= 256
                and lm_head.num_embeddings_padded < (1 << 24)
            ):
                from vllm.v1.sample.ops.topk_topp_triton import (
                    sort_topk_with_vocab_ties,
                )

                top_vals, top_indices = sort_topk_with_vocab_ties(
                    gathered_vals,
                    gathered_indices,
                    vocab_size=lm_head.num_embeddings_padded,
                    descending=True,
                    top_k=effective_k,
                )
            else:
                top_vals, top_positions = torch.topk(
                    gathered_vals.float(),
                    k=effective_k,
                    dim=-1,
                )
                top_indices = gathered_indices.gather(-1, top_positions)
            merge_topk_ms = _cuda_stage_ms(profile_enabled, stage_start)
        else:
            top_vals = local_vals
            top_indices = local_global_indices

        if profile_enabled:
            logger.info(
                "DFLASH_DDTREE_WORKER_PROFILE compact_topk_logits_split "
                "pre_sync_ms=%.3f local_lm_head_ms=%.3f "
                "postprocess_ms=%.3f local_topk_ms=%.3f "
                "local_indices_ms=%.3f gather_vals_ms=%.3f "
                "gather_indices_ms=%.3f merge_topk_ms=%.3f rows=%d "
                "local_vocab=%d top_k=%d local_k=%d tp_size=%d "
                "pre_stream_sync_ms=%.3f pre_device_extra_sync_ms=%.3f",
                pre_sync_ms,
                local_lm_head_ms,
                postprocess_ms,
                local_topk_ms,
                local_indices_ms,
                gather_vals_ms,
                gather_indices_ms,
                merge_topk_ms,
                int(hidden_states.shape[0]),
                local_vocab_size,
                top_k,
                local_k,
                tp_size,
                pre_stream_sync_ms,
                pre_device_extra_sync_ms,
            )
        fallback = None
        if local_logits is not None:
            fallback = lambda: self._gather_cached_logits(local_logits)
        elif retain_local_logits:
            fallback = lambda: self._apply_logits_transforms(
                self._get_logits(hidden_states, lm_head, embedding_bias)
            )
        return top_indices.to(torch.int64), top_vals.float(), fallback

    def _maybe_dump_top_token_margin(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
        selected_tokens: torch.Tensor,
    ) -> None:
        if torch.compiler.is_compiling():
            return
        step = _top_token_margin_dump_step(self)
        if step is None:
            return
        with torch.no_grad():
            logits = lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )
            if self.soft_cap is not None:
                logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                logits = logits * self.scale
            num_pad = lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")
            logits = self._gather_logits(logits)
            if logits is None:
                return
            logits = logits[..., : self.org_vocab_size]
            top_k = min(8, logits.shape[-1])
            top_vals, top_indices = torch.topk(logits, k=top_k, dim=-1)
            selected_tokens = selected_tokens.to(logits.device).view(-1, 1)
            selected_vals = logits.gather(dim=-1, index=selected_tokens).squeeze(-1)
            margins = top_vals[:, 0] - top_vals[:, 1] if top_k > 1 else top_vals[:, 0]
            probe_token_ids = _logits_channel(self, "top_token_margin").policy.parsed(
                "probes"
            )
            if probe_token_ids:
                valid_probe_token_ids = [
                    token_id
                    for token_id in probe_token_ids
                    if token_id < logits.shape[-1]
                ]
                probe_index = torch.tensor(
                    valid_probe_token_ids,
                    dtype=torch.long,
                    device=logits.device,
                )
                probe_values = (
                    logits.index_select(dim=-1, index=probe_index)
                    .detach()
                    .float()
                    .cpu()
                    .tolist()
                )
            else:
                valid_probe_token_ids = []
                probe_values = []

        top_ids_list = top_indices.detach().cpu().tolist()
        top_vals_list = top_vals.detach().float().cpu().tolist()
        selected_list = selected_tokens.squeeze(-1).detach().cpu().tolist()
        selected_ranks = []
        for selected, top_ids in zip(selected_list, top_ids_list, strict=False):
            selected_ranks.append(
                top_ids.index(selected) if selected in top_ids else None
            )
        _write_top_token_margin_record(
            {
                "device": int(torch.accelerator.current_device_index())
                if torch.cuda.is_available()
                else None,
                "decode_step": step,
                "num_tokens": int(hidden_states.shape[0]),
                "pid": int(os.getpid()),
                "selected_tokens": selected_list,
                "selected_top_ranks": selected_ranks,
                "selected_values": selected_vals.detach().float().cpu().tolist(),
                "top_ids": top_ids_list,
                "top_values": top_vals_list,
                "top1_top2_margins": margins.detach().float().cpu().tolist(),
                "probe_token_ids": valid_probe_token_ids,
                "probe_values": probe_values,
            },
            channel=_logits_channel(self, "top_token_margin"),
        )

    def _maybe_custom_top1_argmax(
        self,
        local_pair: torch.Tensor,
    ) -> torch.Tensor | None:
        if (
            not self._communication_policy.top1_custom_ar
            or not current_platform.is_device_capability(70)
        ):
            return None
        if (
            local_pair.dtype != torch.float32
            or not 2 <= local_pair.numel() <= 256
            or local_pair.numel() % 2 != 0
        ):
            return None
        try:
            communicator = get_tp_group().device_communicator
            ca_comm = getattr(communicator, "ca_comm", None)
            if ca_comm is None:
                return None
            top_tokens = ca_comm.custom_top1_argmax(local_pair.reshape(-1))
        except Exception as exc:
            logger.warning_once(
                "SM70 custom top1 argmax failed; falling back to all_gather: %s",
                exc,
            )
            return None
        if top_tokens is None:
            return None
        logger.info_once("SM70 custom top1 argmax path enabled.")
        return top_tokens

    def extra_repr(self) -> str:
        s = f"vocab_size={self.vocab_size}"
        s += f", org_vocab_size={self.org_vocab_size}"
        s += f", scale={self.scale}, logits_as_input={self.logits_as_input}"
        return s

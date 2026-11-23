# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config.kernel import ADAPTIVE_MTP_FLOOR_K, resolve_adaptive_verify
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


class AsyncScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Template for speculative decoding placeholders. Each request must get
        # its own list instance because scheduler outputs and worker feedback
        # mutate spec-token rows in later phases.
        self._spec_token_placeholders: tuple[int, ...] = (-1,) * self.num_spec_tokens
        self.pp_size = self.parallel_config.pipeline_parallel_size
        speculative_config = self.vllm_config.speculative_config
        draft_model_config = (
            speculative_config.draft_model_config
            if speculative_config is not None
            else None
        )
        self._drafter_max_model_len = (
            draft_model_config.max_model_len
            if draft_model_config is not None
            and draft_model_config.max_model_len is not None
            else self.max_model_len
        )
        plan = resolve_adaptive_verify(
            speculative_config, self.vllm_config.kernel_config, self.num_spec_tokens
        )
        is_mtp_plan = plan is not None and plan.rule == "mtp_bands"
        self._adaptive_mtp = self.use_v2_model_runner and is_mtp_plan
        self._adaptive_mtp_min_k = (
            plan.min_tokens if plan is not None else ADAPTIVE_MTP_FLOOR_K
        )
        # req_id -> [ema_successes, ema_trials, cur_k]
        self._adaptive_mtp_state: dict[str, list[float]] = {}
        # DeepSeek-V4.1 (V1 runner) PP4 dynamic DSpark width controller.
        self._v41_dspark = None
        if (
            not self.use_v2_model_runner
            and speculative_config is not None
            and speculative_config.method == "dspark"
            and self.num_spec_tokens > 0
        ):
            from vllm.v1.core.sched.v41_dspark_widths import V41DSparkController

            self._v41_dspark = V41DSparkController(self.num_spec_tokens)
            logger.info(
                "V4.1 DSpark dynamic width controller initialized "
                "(max_k=%d, widths=%r, adapt=%s).",
                self.num_spec_tokens,
                self._v41_dspark._env_widths_spec,
                self._v41_dspark._env_adapt,
            )

        # Inkling2 DSpark: draft width (verified tokens) by decode batch size.
        self._dspark_widths = None
        if (
            self.use_v2_model_runner
            and speculative_config is not None
            and speculative_config.method == "dspark"
            and getattr(draft_model_config.hf_config, "model_type", None)
            == "inkling2_dspark"
        ):
            from vllm.v1.worker.gpu.spec_decode.dspark.widths import (
                DSparkAdaptive,
                DSparkWidths,
            )

            self._dspark_widths = DSparkWidths(self.num_spec_tokens)
            # A lone decode request gets its width from its own acceptance.
            self._dspark_adaptive = DSparkAdaptive(self.num_spec_tokens)
            self._dspark_adaptive.widths = self._dspark_widths
            self._dspark_widths.adaptive_obj = self._dspark_adaptive
            logger.info(
                "Inkling2 DSpark batch-aware draft widths (B=1,2,...): %s",
                self._dspark_widths.table,
            )
        if self._adaptive_mtp:
            logger.info(
                "Adaptive MTP (EntMTP-Async) enabled: k in [%d, %d].",
                self._adaptive_mtp_min_k,
                self.num_spec_tokens,
            )

    def _on_spec_decode_feedback(
        self,
        req_id: str,
        num_draft_tokens: int,
        num_accepted_tokens: int,
    ) -> None:
        if self._v41_dspark is not None:
            self._v41_dspark.feedback(req_id, num_draft_tokens, num_accepted_tokens)
            return
        if self._dspark_widths is not None:
            self._dspark_adaptive.feedback(
                req_id, num_draft_tokens, num_accepted_tokens
            )
            return
        if not self._adaptive_mtp or num_draft_tokens <= 0:
            return
        k_min = self._adaptive_mtp_min_k
        k_max = self.num_spec_tokens
        state = self._adaptive_mtp_state.get(req_id)
        if state is None:
            # Neutral-optimistic prior: p_hat = 0.80 -> starts at k_max.
            state = [4.0, 5.0, float(k_max)]
            self._adaptive_mtp_state[req_id] = state
        # Geometric-MLE EMA: p_hat = E[accepted] / E[min(accepted + 1, k)].
        # Invariant to current depth k, so low k never traps the estimate.
        alpha = 0.28
        trials = min(num_accepted_tokens + 1, num_draft_tokens)
        s = (1.0 - alpha) * state[0] + alpha * float(num_accepted_tokens)
        n = (1.0 - alpha) * state[1] + alpha * float(trials)
        p_hat = s / max(n, 1e-6)
        cur_k = int(state[2])

        # Instant ramp-up when the current depth saturates (100% accepted).
        if num_accepted_tokens >= num_draft_tokens and cur_k < k_max:
            new_k = min(k_max, cur_k + 1)
        else:
            # Measured throughput-optimal k*(p) with hysteresis (+/-0.025).
            # Boundaries: k=2 (<0.62), k=3 (0.62..0.74), k=4 (0.74..0.82),
            #             k=5 (0.82..0.89), k=6 (>=0.89).
            if p_hat < 0.62:
                target_k = 2
            elif p_hat < 0.74:
                target_k = 3
            elif p_hat < 0.82:
                target_k = 4
            elif p_hat < 0.89:
                target_k = 5
            else:
                target_k = 6
            target_k = max(k_min, min(k_max, target_k))
            # Apply 0.025 downward hysteresis to prevent step-to-step chatter.
            down_thresh = {3: 0.595, 4: 0.715, 5: 0.795, 6: 0.865}
            if target_k < cur_k:
                if p_hat < down_thresh.get(cur_k, 0.0):
                    new_k = max(k_min, cur_k - 1)
                else:
                    new_k = cur_k
            elif target_k > cur_k:
                new_k = min(k_max, cur_k + 1)
            else:
                new_k = cur_k

        state[0] = s
        state[1] = n
        state[2] = float(new_k)

    def _v41_prepare_dspark_widths(
        self,
        ahead_allowed: set[str] | None,
        prefill_remaining: dict[str, int],
        phase,
    ) -> None:
        ctrl = self._v41_dspark
        if ctrl is None or not ctrl.is_active:
            return
        if ahead_allowed is not None:
            elig = [
                r
                for r in self.running
                if r.request_id in ahead_allowed
                and not r.use_structured_output
                and prefill_remaining.get(r.request_id, 0) == 0
            ]
        else:
            elig = [
                r
                for r in self.running
                if not r.use_structured_output
                and prefill_remaining.get(r.request_id, 0) == 0
                and r.num_output_tokens > 0
                and not r.is_prefill_chunk
            ]
        if not elig:
            return
        target_k = ctrl.select_k([r.request_id for r in elig], len(elig))
        # Uniform width across the micro-batch so target always replays a
        # pre-captured FULL CUDA graph (size = B_micro * (1 + uniform_k)).
        uniform_k = min(target_k, min(len(r.spec_token_ids) for r in elig))
        for r in elig:
            if len(r.spec_token_ids) > uniform_k:
                r.spec_token_ids = r.spec_token_ids[:uniform_k]

    def _select_adaptive_batch_k(self, decode_req_ids: list[str]) -> int:
        if self._v41_dspark is not None and decode_req_ids:
            if not self._v41_dspark.is_active:
                return self.num_spec_tokens
            # Estimate upcoming micro-batch size for these requests' next step.
            b_est = len(decode_req_ids)
            if self.v41_micro:
                decoders = sum(
                    1
                    for r in self.running
                    if r.num_computed_tokens >= r.num_prompt_tokens
                )
                if decoders >= 2:
                    b_est = max(1, -(-decoders // self.pp_size))
            return self._v41_dspark.select_k(decode_req_ids, b_est)
        if self._dspark_widths is not None and decode_req_ids:
            width = self._dspark_widths.width(len(decode_req_ids))
            if len(decode_req_ids) == 1 and width > 0:
                width = self._dspark_adaptive.width(decode_req_ids[0], width)
            return width
        if not self._adaptive_mtp or not decode_req_ids:
            return self.num_spec_tokens
        if len(decode_req_ids) > 1:
            # Concurrent batches (c >= 2) have tiny marginal verify cost per
            # token (~2-4%) and require uniform qlen for pre-captured graphs.
            return self.num_spec_tokens
        state = self._adaptive_mtp_state.get(decode_req_ids[0])
        if state is None:
            return self.num_spec_tokens
        return max(self._adaptive_mtp_min_k, min(self.num_spec_tokens, int(state[2])))

    def schedule(self) -> SchedulerOutput:
        if self._dspark_widths is not None:
            self._uniform_dspark_drafts()
        return super().schedule()

    def _uniform_dspark_drafts(self) -> None:
        """Trim the draft tokens of the running decode requests to one common
        length: at most the width of this batch size, and no more than the
        shortest request holds. A batch of equal query lengths replays a
        captured target graph; mixed lengths (a request that drafted when the
        batch was smaller) would run eagerly."""
        decodes = [
            r for r in self.running if r.spec_token_ids and not r.is_prefill_chunk
        ]
        if not decodes:
            return
        if len(decodes) < 2 and self._dspark_adaptive.enabled:
            # A lone request keeps the width it was proposed with (adaptive).
            return
        width = min(
            self._dspark_widths.width(len(decodes)),
            min(len(r.spec_token_ids) for r in decodes),
        )
        for request in decodes:
            if len(request.spec_token_ids) > width:
                request.spec_token_ids = request.spec_token_ids[:width]

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        if self._adaptive_mtp:
            if scheduler_output.finished_req_ids:
                for finished_id in scheduler_output.finished_req_ids:
                    self._adaptive_mtp_state.pop(finished_id, None)
            if len(self._adaptive_mtp_state) > len(self.requests):
                for stale_id in list(self._adaptive_mtp_state):
                    if stale_id not in self.requests:
                        del self._adaptive_mtp_state[stale_id]
        decode_req_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if not self.requests[req_id].is_prefill_chunk
        ]
        if self._v41_dspark is not None:
            self._v41_dspark.forget(self.requests)
        if self._dspark_widths is not None:
            self._dspark_adaptive.forget(self.requests)
        next_k = self._select_adaptive_batch_k(decode_req_ids)
        if (
            self._adaptive_mtp
            or self._dspark_widths is not None
            or (self._v41_dspark is not None and self._v41_dspark.is_active)
        ) and decode_req_ids:
            scheduler_output.next_spec_steps = next_k
        placeholders = (
            self._spec_token_placeholders
            if next_k == self.num_spec_tokens
            else (-1,) * next_k
        )
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue

            scheduler_output.pending_structured_output_tokens |= (
                request.use_structured_output and request.num_output_placeholders > 0
            )
            # The request will generate a new token plus num_spec_tokens
            # in this scheduling step.
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            request.num_output_placeholders += 1 + cur_num_spec_tokens
            # Add placeholders for the new draft/spec tokens.
            # We will update the actual spec token ids in the worker process.
            if request.num_computed_tokens + next_k <= self._drafter_max_model_len:
                request.spec_token_ids = list(placeholders)
            else:
                request.spec_token_ids = []

            if self.use_v2_model_runner:
                request.next_decode_eligible_step = self.current_step + self.pp_size

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int]
    ) -> tuple[list[int], bool]:
        if request.async_tokens_to_discard > 0:
            # The request was force-preempted in reset_prefix_cache; drop one
            # stale in-flight async output frame per call until the counter
            # is drained.
            request.async_tokens_to_discard -= 1
            return [], False

        status_before_update = request.status
        new_token_ids, stopped = super()._update_request_with_output(
            request, new_token_ids
        )

        # Update the number of output placeholders.
        request.num_output_placeholders -= len(new_token_ids)
        assert request.num_output_placeholders >= 0

        # Cache the new tokens. Preempted requests should be skipped.
        if status_before_update == RequestStatus.RUNNING:
            self.kv_cache_manager.cache_blocks(
                request, request.num_computed_tokens - request.num_output_placeholders
            )
        return new_token_ids, stopped

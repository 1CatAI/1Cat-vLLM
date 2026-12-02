# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vllm import PoolingParams, SamplingParams
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    CrossAttentionSpec,
    KpoolTailSpec,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.request import Request
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _kernel_prefill_warmup_token_counts(
    model_runner: GPUModelRunner,
    default_prompt_len: int,
) -> tuple[int, ...]:
    """Collect per-request prefill sizes advertised by active kernel owners."""
    max_tokens = min(
        model_runner.scheduler_config.max_num_batched_tokens,
        model_runner.max_model_len,
    )
    token_counts = {default_prompt_len}
    static_context = model_runner.compilation_config.static_forward_context
    for layer in static_context.values():
        for token_count in getattr(layer, "kernel_warmup_prefill_token_counts", ()):
            if (
                isinstance(token_count, int)
                and not isinstance(token_count, bool)
                and default_prompt_len < token_count <= max_tokens
            ):
                token_counts.add(token_count)
    return tuple(sorted(token_counts))


def _reserved_block_count(
    num_tokens: int,
    kv_cache_spec: KVCacheSpec,
    *,
    num_lookahead_tokens: int,
    max_model_len: int,
    max_encoder_len: int,
    dcp_size: int = 1,
) -> int:
    """Match the scheduler's block reservation in hand-built warmup batches."""
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        specs = tuple(kv_cache_spec.kv_cache_specs.values())
        assert specs
        kv_cache_spec = specs[0]
    # The scheduler keeps one block per request for both ring buffers
    # (KpoolTailManager for the kpool tail). Sized by tokens, a small kpool
    # tail ring (8 slots for GLM-5.3 at num_speculative_tokens <= 4) took 129
    # blocks of a 130-block pool and pushed later groups past its end.
    if isinstance(kv_cache_spec, (CircularBufferSpec, KpoolTailSpec)):
        return 1
    block_size = kv_cache_spec.global_block_size(dcp_size)
    if isinstance(kv_cache_spec, CrossAttentionSpec):
        return cdiv(max_encoder_len, block_size)
    num_speculative_blocks = 0
    if isinstance(kv_cache_spec, MambaSpec):
        num_speculative_blocks = kv_cache_spec.num_speculative_blocks
        if kv_cache_spec.mamba_cache_mode == "align":
            return cdiv(num_tokens, block_size) + num_speculative_blocks
    num_tokens = min(num_tokens + num_lookahead_tokens, max_model_len)
    return cdiv(num_tokens, block_size) + num_speculative_blocks


def _warmup_block_counter(
    model_runner: GPUModelRunner,
) -> Callable[[int, KVCacheSpec], int]:
    dcp_size = getattr(model_runner, "dcp_size", 1)

    def block_count(num_tokens: int, kv_cache_spec: KVCacheSpec) -> int:
        return _reserved_block_count(
            num_tokens,
            kv_cache_spec,
            num_lookahead_tokens=model_runner.vllm_config.num_lookahead_tokens,
            max_model_len=model_runner.max_model_len,
            max_encoder_len=getattr(model_runner.model_state, "max_encoder_len", 0),
            dcp_size=dcp_size,
        )

    return block_count


def _warmup_cycle(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    tag: str,
    num_reqs: int,
    prompt_len: int,
    sampling_params: SamplingParams | None,
    pooling_params: PoolingParams | None,
    block_count: Callable[[int, KVCacheSpec], int],
    kv_cache_specs: list[KVCacheSpec],
    *,
    with_grammar: bool,
    admit_prefill: bool = False,
) -> None:
    """Prefill ``num_reqs`` requests, run one decode step, then finish them.

    With ``admit_prefill`` the decode step also prefills one new request, the
    mixed step a request arriving beside running ones produces.
    """
    num_spec_steps = model_runner.num_speculative_steps
    num_kv_cache_groups = len(kv_cache_specs)
    prompt_token_ids = list(range(prompt_len))
    decode_len = prompt_len + 1 + num_spec_steps
    prefill_block_counts = [block_count(prompt_len, spec) for spec in kv_cache_specs]
    decode_block_counts = [block_count(decode_len, spec) for spec in kv_cache_specs]
    decode_block_deltas = [
        d - p for d, p in zip(decode_block_counts, prefill_block_counts)
    ]
    req_ids = [f"_warmup_{tag}_{i}_" for i in range(num_reqs)]
    # A bounded state pool backs state groups with only IDs below
    # ``device_state_blocks``; history groups use the IDs above it (#1490).
    kv_cache_config = model_runner.kv_cache_config
    state_blocks = getattr(kv_cache_config, "device_state_blocks", 0) or 0
    state_group_ids = frozenset(
        getattr(kv_cache_config, "device_state_group_ids", ()) or ()
    )
    next_block_id = max(1, state_blocks)
    next_state_id = 0

    def _alloc_blocks(num_blocks: int, group_id: int) -> list[int]:
        nonlocal next_block_id, next_state_id
        if state_blocks and group_id in state_group_ids:
            # Warmup contents are discarded, so state IDs may repeat once the
            # range is used up; they must only stay inside the state tensors.
            ids = [
                1 + (next_state_id + i) % (state_blocks - 1) for i in range(num_blocks)
            ]
            next_state_id += num_blocks
            return ids
        ids = list(range(next_block_id, next_block_id := next_block_id + num_blocks))
        # Out-of-pool IDs index past the end of the KV tensors and surface as
        # an illegal memory access on some pipeline stage, not as an error.
        assert next_block_id <= kv_cache_config.num_blocks, (
            f"warmup needs block id {next_block_id - 1}, the KV pool has "
            f"{kv_cache_config.num_blocks} blocks"
        )
        return ids

    def _new_requests(ids: list[str]) -> list[NewRequestData]:
        return [
            NewRequestData.from_request(
                Request(req_id, prompt_token_ids, sampling_params, pooling_params),
                block_ids=tuple(
                    _alloc_blocks(n, g) for g, n in enumerate(prefill_block_counts)
                ),
                prefill_token_ids=prompt_token_ids,
            )
            for req_id in ids
        ]

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.scheduled_new_reqs = _new_requests(req_ids)
    prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs
    prefill_output.num_common_prefix_blocks = [0] * num_kv_cache_groups
    worker_execute_model(prefill_output)

    finished = set(req_ids)
    if not model_runner.is_pooling_model:
        grammar_output = None
        if with_grammar and model_runner.is_last_pp_rank:
            # Exercise the structured-output bitmask once; extra
            # operator profiles only need the model path.
            vocab_size = model_runner.model_config.get_vocab_size()
            bitmask_width = (vocab_size + 31) // 32
            grammar_bitmask = np.full(
                (len(req_ids), bitmask_width),
                fill_value=-1,
                dtype=np.int32,
            )
            grammar_output = GrammarOutput(
                structured_output_request_ids=req_ids,
                grammar_bitmask=grammar_bitmask,
            )
        worker_sample_tokens(grammar_output)

        cached_req_data = CachedRequestData.make_empty()
        cached_req_data.req_ids = list(req_ids)
        cached_req_data.num_computed_tokens = [prompt_len] * num_reqs
        cached_req_data.num_output_tokens = [1] * num_reqs
        new_block = any(decode_block_deltas)
        cached_req_data.new_block_ids = [
            (
                tuple(_alloc_blocks(n, g) for g, n in enumerate(decode_block_deltas))
                if new_block
                else None
            )
            for _ in range(num_reqs)
        ]

        decode_output = SchedulerOutput.make_empty()
        decode_output.scheduled_cached_reqs = cached_req_data
        decode_output.num_scheduled_tokens = {
            req_id: 1 + num_spec_steps for req_id in req_ids
        }
        if num_spec_steps > 0:
            decode_output.scheduled_spec_decode_tokens = {
                req_id: [0] * num_spec_steps for req_id in req_ids
            }
        if admit_prefill:
            arriving = f"_warmup_{tag}_new_"
            decode_output.scheduled_new_reqs = _new_requests([arriving])
            decode_output.num_scheduled_tokens[arriving] = prompt_len
            finished.add(arriving)
        decode_output.total_num_scheduled_tokens = sum(
            decode_output.num_scheduled_tokens.values()
        )
        decode_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

        worker_execute_model(decode_output)
        worker_sample_tokens(None)

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = finished
    if getattr(kv_cache_config, "needs_kv_cache_zeroing", False):
        touched_end = min(next_block_id, kv_cache_config.num_blocks)
        state_end = min(state_blocks, 1 + next_state_id) if next_state_id > 0 else 1
        dirty_ids = list(range(1, state_end)) + list(
            range(max(1, state_blocks), touched_end)
        )
        if dirty_ids:
            cleanup_output.new_block_ids_to_zero = dirty_ids
    worker_execute_model(cleanup_output)


@torch.inference_mode()
def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run two execute_model + sample_tokens iterations to JIT compile
    triton kernels. We must call the provided worker's execute_model for
    pipeline parallel coordination.

    The first iteration simulates a prefill with requests of
    2 + num_spec_steps prompt tokens each. The second iteration simulates
    a decode step with all requests generating 1 + num_spec_steps tokens.
    """
    num_spec_steps = model_runner.num_speculative_steps
    # Use 1 + num_spec_steps + 1 tokens so the prefill batch's per-request
    # query length exceeds decode_query_len (= 1 + num_spec_steps), preventing
    # it from being misclassified as a uniform decode batch.
    default_prompt_len = 2 + num_spec_steps
    prompt_lengths = _kernel_prefill_warmup_token_counts(
        model_runner, default_prompt_len
    )
    if not model_runner.is_pooling_model:
        # A full prefill chunk: long-row kernel variants and Triton's
        # divisible-by-16 specializations that the short prompts never reach.
        full_chunk = min(
            model_runner.scheduler_config.max_num_batched_tokens,
            model_runner.max_model_len - 1 - num_spec_steps,
        )
        extra_lengths = [full_chunk]
        if (
            num_spec_steps > 0
            and default_prompt_len < 16
            and model_runner.max_model_len - 1 - num_spec_steps >= 16
        ):
            extra_lengths.append(16)
        prompt_lengths = tuple(
            sorted(
                {
                    *prompt_lengths,
                    *(n for n in extra_lengths if n > default_prompt_len),
                }
            )
        )

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    kv_cache_specs = [group.kv_cache_spec for group in kv_cache_groups]

    # SamplingParams exercising all sampling features.
    if model_runner.is_pooling_model:
        sampling_params = profile_sampling_params = None
        pooling_params = PoolingParams()
    else:
        sampling_params = SamplingParams.for_sampler_warmup()
        # The larger prefill profiles (kernel-advertised sizes, a full chunk)
        # warm the model's kernels; the default batch already exercises prompt
        # logprobs. There they would build FP32 logits for every prompt token
        # (605 MiB for a 1024-token chunk of a 154,880-token vocabulary), which
        # the allocator keeps reserved on the last pipeline rank.
        profile_sampling_params = SamplingParams.for_sampler_warmup(
            prompt_logprobs=None
        )
        pooling_params = None

    # Disable KV connector for all warmup runs. Kernel-advertised profiles run
    # with one request so adding an operator does not silently multiply startup
    # work by max_num_seqs.
    model_runner.kv_connector.set_disabled(True)
    kv_cache_config = model_runner.kv_cache_config
    state_blocks = getattr(kv_cache_config, "device_state_blocks", 0) or 0
    state_group_ids = frozenset(
        getattr(kv_cache_config, "device_state_group_ids", ()) or ()
    )
    avail_history_blocks = max(1, kv_cache_config.num_blocks - max(1, state_blocks))
    try:
        num_reqs = 0
        default_history_blocks_per_req = 1
        for profile_idx, prompt_len in enumerate(prompt_lengths):
            history_blocks_per_req = sum(
                block_count(prompt_len + 1 + num_spec_steps, spec)
                for gid, spec in enumerate(kv_cache_specs)
                if not (state_blocks and gid in state_group_ids)
            )
            max_blocks_per_req = max(1, history_blocks_per_req)
            profile_reqs = min(
                model_runner.scheduler_config.max_num_seqs,
                model_runner.scheduler_config.max_num_batched_tokens
                // max(prompt_len, 1 + num_spec_steps),
                # Reserve block 0 / device state pool and ensure enough history blocks.
                max(
                    1,
                    avail_history_blocks // max_blocks_per_req,
                ),
            )
            if profile_idx:
                profile_reqs = min(profile_reqs, 1)
            else:
                num_reqs = profile_reqs
                default_history_blocks_per_req = max_blocks_per_req
            if profile_reqs <= 0:
                continue
            _warmup_cycle(
                model_runner,
                worker_execute_model,
                worker_sample_tokens,
                f"{profile_idx}",
                profile_reqs,
                prompt_len,
                profile_sampling_params if profile_idx else sampling_params,
                pooling_params,
                block_count,
                kv_cache_specs,
                with_grammar=profile_idx == 0,
            )
        if not model_runner.is_pooling_model:
            # Several kernels specialize on the request count, and a step that
            # admits a prefill beside decoding requests takes its own route.
            # Without this, the first batch at each concurrency compiles them
            # while serving it (about 1 s of TTFT per new shape).
            for count in range(num_reqs - 1, 0, -1):
                for mixed in (False, True):
                    if (
                        mixed
                        and (count + 1) * default_history_blocks_per_req
                        > avail_history_blocks
                    ):
                        continue
                    _warmup_cycle(
                        model_runner,
                        worker_execute_model,
                        worker_sample_tokens,
                        f"c{count}{'m' if mixed else 'd'}",
                        count,
                        default_prompt_len,
                        profile_sampling_params,
                        pooling_params,
                        block_count,
                        kv_cache_specs,
                        with_grammar=False,
                        admit_prefill=mixed,
                    )
            # Pre-compile greedy verification/argmax and top-p-only sampling
            # (top_k=0, top_p<1) Triton specializations so the first real user
            # request never incurs a multi-second JIT latency spike.
            extra_sampler_profiles: list[tuple[str, int, SamplingParams]] = [
                ("greedy1", 1, SamplingParams(temperature=0.0)),
                ("topp1", 1, SamplingParams(temperature=0.6, top_p=0.95, top_k=0)),
            ]
            if num_reqs >= 2:
                extra_sampler_profiles.append(
                    (
                        "topp2",
                        2,
                        SamplingParams(temperature=0.6, top_p=0.95, top_k=0),
                    )
                )
            for tag, count, sp in extra_sampler_profiles:
                if count * default_history_blocks_per_req > avail_history_blocks:
                    continue
                _warmup_cycle(
                    model_runner,
                    worker_execute_model,
                    worker_sample_tokens,
                    tag,
                    count,
                    default_prompt_len,
                    sp,
                    pooling_params,
                    block_count,
                    kv_cache_specs,
                    with_grammar=False,
                    admit_prefill=False,
                )
    finally:
        model_runner.kv_connector.set_disabled(False)
    torch.accelerator.synchronize()
    if torch.accelerator.is_available():
        torch.accelerator.empty_cache()

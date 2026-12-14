# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import SchedulerConfig
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.core.sched.phase_separation import Phase, PhaseConfig, PhaseCreditAllocator
from vllm.v1.outputs import ModelRunnerOutput


def test_credit_feedback_achieves_wall_time_share_without_a_stale_decision():
    control = PhaseCreditAllocator(PhaseConfig(max_decode_wait_ms=10000))
    now = decode_ms = elapsed_ms = 0.0
    for _ in range(1000):
        control.charge_elapsed(now)
        phase = control.next_phase(has_decode=True, has_prefill=True, now=now)
        control.begin_phase(phase, now)
        prefill = phase is Phase.PREFILL
        cost = 200 if prefill else 50
        control.observe_step_work(
            scheduled_tokens=1024 if prefill else 1,
            prefill_tokens=1024 if prefill else 0,
        )
        now += cost / 1000
        elapsed_ms += cost
        decode_ms += 0 if prefill else cost
    assert decode_ms / elapsed_ms == pytest.approx(1 / 3, abs=0.005)


def test_wait_guard_overrides_credit_at_a_step_boundary():
    control = PhaseCreditAllocator(
        PhaseConfig(decode_time_share=0, max_decode_wait_ms=100)
    )
    control.credit_ms = -1000
    control.begin_phase(Phase.PREFILL, 0)
    assert (
        control.next_phase(has_decode=True, has_prefill=True, now=0.099)
        is Phase.PREFILL
    )
    assert (
        control.next_phase(has_decode=True, has_prefill=True, now=0.100) is Phase.DECODE
    )


def test_empty_decode_attempt_overrides_fresh_decode_and_idle_clears_the_flip():
    control = PhaseCreditAllocator()
    control.note_empty_phase_step(Phase.DECODE)
    assert (
        control.next_phase(has_decode=True, has_prefill=True, fresh_decode=True, now=0)
        is Phase.PREFILL
    )
    control.note_empty_phase_step(Phase.DECODE)
    assert (
        control.next_phase(
            has_decode=False, has_prefill=False, has_waiting=False, now=1
        )
        is None
    )
    assert (
        control.next_phase(has_decode=True, has_prefill=True, fresh_decode=True, now=2)
        is Phase.DECODE
    )
    assert (
        control.next_phase(has_decode=False, has_prefill=False, has_waiting=True, now=3)
        is Phase.PREFILL
    )


@pytest.mark.parametrize(
    "tokens,prefill,expected", [(16, 4, 0), (1, 0, -100), (256, 256, 50)]
)
def test_feedback_uses_actual_recovery_work(tokens, prefill, expected):
    control = PhaseCreditAllocator()
    control.begin_phase(Phase.PREFILL, 0)
    control.observe_step_work(scheduled_tokens=tokens, prefill_tokens=prefill)
    control.charge_elapsed(0.1)
    assert control.credit_ms == pytest.approx(expected)
    if 0 < prefill < tokens:
        assert control.prefill_ms_per_token is control.decode_step_ms is None
        assert control.mixed_steps == 1


def test_idle_intervals_do_not_poison_cost_estimates():
    control = PhaseCreditAllocator()
    control.begin_phase(Phase.PREFILL, 0)
    control.observe_step_work(scheduled_tokens=1024, prefill_tokens=1024)
    control.charge_elapsed(60)
    assert control.credit_ms == 0 and control.prefill_ms_per_token is None


def test_chunk_bounds_remain_aligned_under_extreme_cost_estimates():
    control = PhaseCreditAllocator(
        PhaseConfig(block_size=2048, max_prefill_tokens=8193)
    )
    for cost in [None, 0.0001, 0.1, 0.2, 0.4, 10.0]:
        control.prefill_ms_per_token = cost
        cap = control.prefill_chunk_cap()
        assert 2048 <= cap <= 8192 and cap % 2048 == 0


@pytest.mark.parametrize(
    "values",
    [
        dict(decode_time_share=1),
        dict(decode_time_share=-1),
        dict(decode_time_share=float("nan")),
        dict(max_decode_wait_ms=0),
        dict(max_feedback_ms=float("inf")),
        dict(ema_alpha=0),
        dict(block_size=0),
        dict(block_size=2048, max_prefill_tokens=1024),
        dict(min_prefill_tokens=130, max_prefill_tokens=140, block_size=128),
        dict(decode_sweep_interval_steps=-1),
    ],
)
def test_invalid_phase_geometry_or_feedback_policy_is_rejected(values):
    with pytest.raises(ValueError):
        PhaseConfig(**values)


def test_sweep_equalizes_resident_budget_and_forgets_finished_requests():
    control = PhaseCreditAllocator(PhaseConfig(decode_sweep_interval_steps=2))
    control.mark_pending_decoders(["old", "new"], {"old"})
    assert not control.due_for_sweep()
    control.mark_pending_decoders(["old", "new"], {"old"})
    assert control.due_for_sweep()
    assert control.sweep_share(["old", "new"], 64) == 32
    control.mark_pending_decoders(["old"], {"old"})
    assert not control.due_for_sweep()


def test_typed_phase_policy_is_captured_and_unused_invalid_alias_is_deferred(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_SM70_PHASE_SEPARATION", "0")
    monkeypatch.setenv("VLLM_SM70_PHASE_DECODE_SHARE", "invalid")
    disabled = SchedulerConfig(
        max_model_len=2048,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        is_encoder_decoder=False,
    )
    assert not disabled.phase_separation and disabled.phase_decode_share is None
    captured = SchedulerConfig(
        max_model_len=2048,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        phase_separation=True,
        phase_decode_share=0.4,
        phase_max_wait_ms=100,
        phase_log_interval=0,
        is_encoder_decoder=False,
    )
    monkeypatch.setenv("VLLM_SM70_PHASE_DECODE_SHARE", "0.9")
    assert captured.phase_decode_share == 0.4
    assert captured.compute_hash() == disabled.compute_hash()


@pytest.fixture
def local_model_config(tmp_path):
    # Configuration only: exercise the real scheduler without weights/network.
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
                vocab_size=128,
                max_position_embeddings=8192,
                torch_dtype="float16",
            )
        )
    )
    return str(tmp_path)


def _scheduler(monkeypatch, model, **kwargs):
    monkeypatch.setenv("VLLM_SM70_PHASE_SEPARATION", "1")
    monkeypatch.setenv("VLLM_SM70_PHASE_DECODE_SHARE", "0.4")
    instance = create_scheduler(
        model=model,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        max_model_len=kwargs.pop("max_model_len", 2048),
        skip_tokenizer_init=True,
        **kwargs,
    )
    clock = [100.0]
    monkeypatch.setattr(
        scheduler_module, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    return instance, clock


def _finish_step(scheduler, step):
    ids = list(step.num_scheduled_tokens)
    samples = [[] if scheduler.requests[rid].is_prefill_chunk else [7] for rid in ids]
    scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={rid: i for i, rid in enumerate(ids)},
            sampled_token_ids=samples,
        ),
    )


def _decoder(scheduler):
    request = create_requests(1, num_tokens=16, max_tokens=64, req_ids=["decode"])[0]
    scheduler.add_request(request)
    step = scheduler.schedule()
    _finish_step(scheduler, step)
    assert request.num_output_tokens == 1
    return request


def test_real_scheduler_keeps_both_resident_phases_separate(
    monkeypatch, local_model_config
):
    scheduler, clock = _scheduler(monkeypatch, local_model_config)
    _decoder(scheduler)
    prefill = create_requests(1, num_tokens=128, max_tokens=64, req_ids=["prefill"])[0]
    scheduler.add_request(prefill)
    scheduler.phase_separation.credit_ms = -1000
    clock[0] += 0.01
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"prefill": 64}
    _finish_step(scheduler, step)
    scheduler.phase_separation.credit_ms = 1000
    clock[0] += 0.01
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    _finish_step(scheduler, step)


def test_first_waiting_prefill_trains_feedback_and_ineligible_decode_does_not_block(
    monkeypatch, local_model_config
):
    scheduler, clock = _scheduler(monkeypatch, local_model_config)
    scheduler.phase_separation.config = replace(
        scheduler.phase_separation.config, min_prefill_tokens_for_ema=1
    )
    decoder = _decoder(scheduler)
    decoder.next_decode_eligible_step = scheduler.current_step + 1000
    request = create_requests(1, num_tokens=128, req_ids=["prefill"])[0]
    scheduler.add_request(request)
    clock[0] += 0.016
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"prefill": 64}
    assert scheduler.phase_separation.prefill_ms_per_token == pytest.approx(1)
    _finish_step(scheduler, step)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("shared_prefix", [False, True])
def test_cached_preempted_decode_keeps_recovery_and_skips_mixed_feedback(
    monkeypatch, local_model_config, warm, shared_prefix
):
    monkeypatch.setenv("VLLM_KV_RETENTION_ENABLED", str(int(warm)))
    scheduler, clock = _scheduler(
        monkeypatch, local_model_config, enable_prefix_caching=True
    )
    decoder = _decoder(scheduler)
    prefill = create_requests(
        1 if shared_prefix else 2,
        num_tokens=96,
        req_ids=["prefill"] if shared_prefix else ["unused", "prefill"],
    )[-1]
    scheduler.add_request(prefill)
    scheduler.phase_separation.credit_ms = -1000
    clock[0] += 0.01
    prefill_step = scheduler.schedule()
    assert prefill_step.num_scheduled_tokens == {"prefill": 64}
    _finish_step(scheduler, prefill_step)
    remaining = 16 if shared_prefix else 32
    assert prefill.num_tokens - prefill.num_computed_tokens == remaining
    scheduler.running.remove(decoder)
    scheduler._preempt_request(decoder, clock[0])
    clock[0] += 0.01
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"prefill": remaining, "decode": 1}
    assert scheduler.phase_separation.mixed_steps == 1
    _finish_step(scheduler, step)
    credit = scheduler.phase_separation.credit_ms
    scheduler.phase_separation.charge_elapsed(clock[0] + 0.1)
    assert scheduler.phase_separation.credit_ms == credit


@pytest.mark.parametrize(
    "options",
    [dict(async_scheduling=True), dict(enable_chunked_prefill=False, max_model_len=64)],
)
def test_explicit_phase_admission_rejects_unsupported_modes(
    monkeypatch, local_model_config, options
):
    with pytest.raises(ValueError, match="phase_separation requires"):
        _scheduler(monkeypatch, local_model_config, **options)


def test_split_mtp_phase_pure_eliminates_mixed_steps_and_falls_back_on_full_kv(
    monkeypatch, local_model_config
):
    monkeypatch.setenv("VLLM_SM70_PHASE_SEPARATION", "0")
    scheduler = create_scheduler(
        model=local_model_config,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        max_model_len=2048,
        num_blocks=16,
        block_size=16,
        async_scheduling=True,
        skip_tokenizer_init=True,
        split_mtp_phase_pure=True,
        split_mtp_prefill_cap=32,
    )
    assert scheduler._split_mtp_phase_pure is True

    # Start a resident decode request.
    dec = _decoder(scheduler)
    assert dec.num_output_tokens == 1

    # Add a 64-token prefill request while decode is resident:
    # Step 1 must run PURE prefill (capped to 32 tokens, NOT mixed with decode!).
    prefill = create_requests(1, num_tokens=64, max_tokens=16, req_ids=["prefill"])[0]
    scheduler.add_request(prefill)
    step1 = scheduler.schedule()
    assert step1.num_scheduled_tokens == {"prefill": 32}
    _finish_step(scheduler, step1)

    # Next 2 steps run PURE decode before continuing the remaining 32-token prefill.
    step2 = scheduler.schedule()
    assert step2.num_scheduled_tokens == {"decode": 1}
    _finish_step(scheduler, step2)
    step3 = scheduler.schedule()
    assert step3.num_scheduled_tokens == {"decode": 1}
    _finish_step(scheduler, step3)

    # Step 4 finishes the remaining 32-token prefill as a PURE prefill step.
    step4 = scheduler.schedule()
    assert step4.num_scheduled_tokens == {"prefill": 32}
    _finish_step(scheduler, step4)

    # Now both requests decode together in a pure decode batch.
    step5 = scheduler.schedule()
    assert step5.num_scheduled_tokens == {"decode": 1, "prefill": 1}
    _finish_step(scheduler, step5)

    # Exhaust remaining free blocks with a waiting giant request that cannot fit:
    # schedule() must fall back in the SAME step to pure decode, never empty!
    scheduler._split_mtp_decode_steps_due = 0
    huge = create_requests(1, num_tokens=240, max_tokens=8, req_ids=["huge"])[0]
    scheduler.add_request(huge)
    step6 = scheduler.schedule()
    assert step6.num_scheduled_tokens == {"decode": 1, "prefill": 1}
    _finish_step(scheduler, step6)


def test_phase_pure_short_tail_behind_long_prefill_serves_streams(
    monkeypatch, local_model_config
):
    monkeypatch.setenv("VLLM_SM70_PHASE_SEPARATION", "0")
    scheduler = create_scheduler(
        model=local_model_config,
        max_num_seqs=4,
        max_num_batched_tokens=1104,
        max_model_len=8192,
        long_prefill_token_threshold=1024,
        num_blocks=32,
        block_size=1024,
        async_scheduling=True,
        skip_tokenizer_init=True,
        split_mtp_phase_pure=True,
        split_mtp_prefill_cap=1024,
    )
    for name, length in (("stream", 16), ("long", 7603), ("short", 106)):
        req = create_requests(1, num_tokens=length, max_tokens=32, req_ids=[name])[0]
        scheduler.add_request(req)
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"stream": 16, "long": 1024, "short": 64}
    _finish_step(scheduler, first)

    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens == {"long": 982, "short": 42}
    _finish_step(scheduler, prefill)
    decode = scheduler.schedule()
    assert decode.num_scheduled_tokens == {"stream": 1, "short": 1}


def test_phase_pure_auto_enabled_for_zero_mixed_latency_and_short_warm_turns(
    monkeypatch, local_model_config
):
    monkeypatch.setenv("VLLM_SM70_PHASE_SEPARATION", "0")
    scheduler = create_scheduler(
        model=local_model_config,
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        max_model_len=4096,
        num_blocks=160,
        block_size=16,
        async_scheduling=True,
        skip_tokenizer_init=True,
        split_mtp_phase_pure=None,
    )
    # Simulate EngineArgs / 27B profile default mixed_prefill_step_latency_ms=0.
    scheduler.scheduler_config.mixed_prefill_step_latency_ms = 0
    scheduler._split_mtp_phase_pure = True

    dec = _decoder(scheduler)
    assert dec.num_output_tokens == 1

    # Two warm agent turns (600 tokens each -> 1200 >= 1024 total) that BOTH
    # complete in a single Phase.PREFILL step must batch together without decode
    # and resume after 3 decode steps (not 8!), resetting burst_tokens to 0.
    w1, w2 = create_requests(2, num_tokens=600, max_tokens=16, req_ids=["w1", "w2"])
    scheduler.add_request(w1)
    scheduler.add_request(w2)
    p_step = scheduler.schedule()
    assert p_step.num_scheduled_tokens == {"w1": 600, "w2": 600}
    assert scheduler._split_mtp_decode_steps_due == 3
    _finish_step(scheduler, p_step)

    # Arrival of w3 sees 3 pure decode steps, then immediate pure prefill for w3.
    w3 = create_requests(1, num_tokens=300, max_tokens=16, req_ids=["w3"])[0]
    scheduler.add_request(w3)
    for _ in range(3):
        d_step = scheduler.schedule()
        assert d_step.num_scheduled_tokens == {"decode": 1, "w1": 1, "w2": 1}
        _finish_step(scheduler, d_step)
    assert scheduler._split_mtp_prefill_burst_tokens == 0
    p_w3 = scheduler.schedule()
    assert p_w3.num_scheduled_tokens == {"w3": 300}


def test_split_mtp_phase_pure_preserves_large_block_alignment_at_long_context(
    monkeypatch, tmp_path
):
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
                vocab_size=128,
                max_position_embeddings=65536,
                torch_dtype="float16",
            )
        )
    )
    monkeypatch.setenv("VLLM_SM70_PHASE_SEPARATION", "0")
    scheduler = create_scheduler(
        model=str(tmp_path),
        max_num_seqs=4,
        max_num_batched_tokens=16384,
        max_model_len=65536,
        num_blocks=64,
        block_size=2048,
        async_scheduling=True,
        skip_tokenizer_init=True,
        split_mtp_phase_pure=True,
        split_mtp_prefill_cap=2048,
    )
    dec = create_requests(1, num_tokens=16, max_tokens=512, req_ids=["decode"])[0]
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())
    assert dec.num_output_tokens == 1

    long_req = create_requests(
        1, num_tokens=55296, max_tokens=16, req_ids=["long_64k"]
    )[0]
    scheduler.add_request(long_req)
    # On block_size=2048, concurrent prefill preserves full 2048-token block
    # alignment across early and >=49K context with 4 interleaved decode steps.
    scheduler._split_mtp_decode_steps_due = 0
    p_early = scheduler.schedule()
    assert p_early.num_scheduled_tokens == {"long_64k": 2048}
    assert scheduler._split_mtp_decode_steps_due == 4
    _finish_step(scheduler, p_early)

    while long_req.num_computed_tokens < 49152:
        out = scheduler.schedule()
        _finish_step(scheduler, out)

    scheduler._split_mtp_decode_steps_due = 0
    p_long = scheduler.schedule()
    assert p_long.num_scheduled_tokens == {"long_64k": 2048}
    assert scheduler._split_mtp_decode_steps_due == 4

    # Dense hybrid models (e.g. 27B without QSA host-KV / HCX) step down to
    # 1024/512 sub-block chunks at >=16K / >=49K so 64K prefill does not stall
    # resident decoders for >700 ms.
    scheduler._split_mtp_preserve_block_floor = False
    scheduler._split_mtp_decode_steps_due = 0
    p_dense_long = scheduler.schedule()
    assert p_dense_long.num_scheduled_tokens == {"long_64k": 512}


def _block_1024_scheduler(monkeypatch, tmp_path, flat_cap, prompt_tokens=61440):
    """One resident decoder and a waiting prompt on 1024-token blocks."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
                vocab_size=128,
                max_position_embeddings=65536,
                torch_dtype="float16",
            )
        )
    )
    monkeypatch.setenv("VLLM_SM70_PHASE_SEPARATION", "0")
    scheduler = create_scheduler(
        model=str(tmp_path),
        max_num_seqs=4,
        max_num_batched_tokens=8192,
        max_model_len=65536,
        num_blocks=128,
        block_size=1024,
        async_scheduling=True,
        skip_tokenizer_init=True,
        split_mtp_phase_pure=True,
        split_mtp_prefill_cap=2048,
        split_mtp_flat_prefill_cap=flat_cap,
    )
    dec = create_requests(1, num_tokens=16, max_tokens=512, req_ids=["decode"])[0]
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())
    assert dec.num_output_tokens == 1
    long_req = create_requests(
        1, num_tokens=prompt_tokens, max_tokens=16, req_ids=["long"]
    )[0]
    scheduler.add_request(long_req)
    return scheduler, long_req


@pytest.mark.parametrize(
    "flat_cap,chunks",
    [
        # The stepped cap: split_mtp_prefill_cap, then 1024 from 16K context.
        (0, (2048, 1024, 1024)),
        # A flat cap is the chunk at every context length.
        (3072, (3072, 3072, 3072)),
    ],
)
def test_split_mtp_flat_prefill_cap_holds_at_every_context_length(
    monkeypatch, tmp_path, flat_cap, chunks
):
    scheduler, long_req = _block_1024_scheduler(monkeypatch, tmp_path, flat_cap)
    for context, chunk in zip((0, 16384, 49152), chunks):
        while long_req.num_computed_tokens < context:
            _finish_step(scheduler, scheduler.schedule())
        scheduler._split_mtp_decode_steps_due = 0
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"long": chunk}
        # The decode rounds that follow a full chunk do not depend on its size.
        assert scheduler._split_mtp_decode_steps_due == 8
        _finish_step(scheduler, step)


def test_split_mtp_flat_prefill_cap_is_bounded_by_the_step_budget(
    monkeypatch, tmp_path
):
    scheduler, _ = _block_1024_scheduler(monkeypatch, tmp_path, 16384)
    scheduler._split_mtp_decode_steps_due = 0
    assert scheduler.schedule().num_scheduled_tokens == {"long": 8192}


def test_split_mtp_flat_prefill_cap_is_applied_before_the_state_block_split(
    monkeypatch, tmp_path
):
    # The recurrent-state split ends a chunk at every retained boundary inside
    # the budget it is given. A cap applied after it could step over one and
    # lose that checkpoint, so the split must see the capped budget and its
    # (shorter) answer must be what is scheduled.
    scheduler, long_req = _block_1024_scheduler(monkeypatch, tmp_path, 3072)
    budgets = []

    def split(request, num_new_tokens, *args):
        budgets.append(num_new_tokens)
        return min(num_new_tokens, 2048)  # a retained boundary at 2048

    scheduler.need_mamba_block_aligned_split = True
    monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", split)
    scheduler._split_mtp_decode_steps_due = 0
    step = scheduler.schedule()
    assert budgets == [3072]
    assert step.num_scheduled_tokens == {"long": 2048}


@pytest.mark.parametrize(
    "flat_cap,prompt_tokens,decode_rounds",
    [
        # Two decode rounds when the next chunk ends the prompt, eight when it
        # does not: "the next chunk" is the stepped cap, or the flat one.
        (0, 4096, 2),
        (0, 4097, 8),
        (3072, 6144, 2),
        (3072, 6145, 8),
    ],
)
def test_split_mtp_flat_prefill_cap_is_the_chunk_that_ends_a_prompt(
    monkeypatch, tmp_path, flat_cap, prompt_tokens, decode_rounds
):
    scheduler, _ = _block_1024_scheduler(monkeypatch, tmp_path, flat_cap, prompt_tokens)
    scheduler._split_mtp_decode_steps_due = 0
    scheduler.schedule()
    assert scheduler._split_mtp_decode_steps_due == decode_rounds


def test_split_mtp_flat_prefill_cap_is_off_by_default(monkeypatch, tmp_path):
    config = SchedulerConfig(
        max_model_len=2048,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        is_encoder_decoder=False,
    )
    assert config.split_mtp_flat_prefill_cap == 0
    scheduler, _ = _block_1024_scheduler(monkeypatch, tmp_path, 0)
    assert scheduler._split_mtp_prefill_cap_is_flat is False
    assert scheduler._split_mtp_concurrent_prefill_cap == 2048


# Arrivals beside one resident decoder and a 60-block prompt ("long"), by the
# scheduler step they come in at: (request, prompt tokens).
_ARRIVALS = {3: [("short", 300)], 150: [("mid", 5000)]}
_REPLAY_STEPS = 480
# What 16d9cbf1c, the commit before the flat cap, schedules for them: recorded
# there, step by step. "short" and "mid" wait for "long"; the order requests
# are admitted in is not what a flat cap changes.
_STEPPED_SCHEDULE = (
    ["long=2048", *["decode=1"] * 8] * 8
    + ["long=1024", *["decode=1"] * 8] * 41
    + ["long=1024", *["decode=1"] * 2] * 2
    + ["long=1024", *["decode=1+long=1"] * 3]
    + ["short=300+mid=1748", *["decode=1+long=1+short=1"] * 7, "decode=1+long=1"]
    + ["mid=2048", *["decode=1+long=1"] * 2]
    + ["mid=1204", *["decode=1+long=1+mid=1"] * 2]
    + ["decode=1+mid=1"] * 5
    + ["decode=1"] * 9
)
# The same arrivals with a flat cap of three blocks: 20 prefill steps for
# "long" where the stepped cap takes 52, by the same rules otherwise.
_FLAT_SCHEDULE = (
    ["long=3072", *["decode=1"] * 8] * 18
    + ["long=3072", *["decode=1"] * 2]
    + ["long=3072", *["decode=1+long=1"] * 3]
    + ["short=300+mid=2772", *["decode=1+long=1+short=1"] * 2]
    + ["mid=2228", *["decode=1+long=1+short=1+mid=1"] * 5]
    + ["decode=1+long=1+mid=1"] * 2
    + ["decode=1+long=1"] * 3
    + ["decode=1"] * 297
)


def _replay(scheduler, arrivals, num_steps):
    """What every step of an arrival script schedules, as `request=tokens`."""
    steps = []
    for index in range(num_steps):
        for req_id, num_tokens in arrivals.get(index, ()):
            scheduler.add_request(
                create_requests(
                    1, num_tokens=num_tokens, max_tokens=8, req_ids=[req_id]
                )[0]
            )
        step = scheduler.schedule()
        steps.append(
            "+".join(f"{rid}={n}" for rid, n in step.num_scheduled_tokens.items())
        )
        _finish_step(scheduler, step)
    return steps


@pytest.mark.parametrize(
    "flat_cap,schedule",
    [(0, _STEPPED_SCHEDULE), (3072, _FLAT_SCHEDULE)],
    ids=["stepped-as-16d9cbf1c", "flat-3072"],
)
def test_split_mtp_flat_prefill_cap_replays_the_recorded_schedule(
    monkeypatch, tmp_path, flat_cap, schedule
):
    scheduler, _ = _block_1024_scheduler(monkeypatch, tmp_path, flat_cap)
    assert _replay(scheduler, _ARRIVALS, _REPLAY_STEPS) == schedule


# Prompt tokens of the twelve prompts of
# benchmarks/check_qwen4_prefill_output.py (thinking off) under
# Qwen4-35B-A3B's chat template, and of the generation prompt each ends with.
_EXTRACTION_PROMPTS = tuple(352 + 7 * index for index in range(12))
_GENERATION_PROMPT = 5


def _short_prompt_schedule(
    monkeypatch, model, flat_cap, prompts, in_flight, message_boundary
):
    """What every step schedules for cold short prompts beside three decoders.

    The prompts are sent `in_flight` at a time and one that ends is replaced
    in the next step, as a pool of clients does. With `message_boundary` a
    prompt's first chunk ends where its generation prompt begins, rounded down
    to 64 tokens: the boundary a chat request stores, at which the
    recurrent-state split stops for the partial prefix cache.
    """
    monkeypatch.setenv("VLLM_SM70_PHASE_SEPARATION", "0")
    scheduler = create_scheduler(
        model=model,
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        max_model_len=8192,
        num_blocks=64,
        block_size=1024,
        async_scheduling=True,
        skip_tokenizer_init=True,
        split_mtp_phase_pure=True,
        split_mtp_prefill_cap=2048,
        split_mtp_flat_prefill_cap=flat_cap,
    )
    if message_boundary:

        def split(request, num_new_tokens, *computed):
            start = request.num_computed_tokens + sum(computed)
            boundary = (request.num_prompt_tokens - _GENERATION_PROMPT) // 64 * 64
            if start < boundary:
                return min(num_new_tokens, boundary - start)
            return num_new_tokens

        scheduler.need_mamba_block_aligned_split = True
        monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", split)
    residents = create_requests(
        3, num_tokens=16, max_tokens=4096, req_ids=["res1", "res2", "res3"]
    )
    for resident in residents:
        scheduler.add_request(resident)
    _finish_step(scheduler, scheduler.schedule())
    assert all(resident.num_output_tokens == 1 for resident in residents)
    queue = [
        create_requests(1, num_tokens=tokens, max_tokens=8, req_ids=[f"p{index}"])[0]
        for index, tokens in enumerate(prompts)
    ]
    running: list = []
    steps: list[str] = []
    while queue or running:
        while queue and len(running) < in_flight:
            running.append(queue.pop(0))
            scheduler.add_request(running[-1])
        step = scheduler.schedule()
        steps.append(
            "+".join(f"{rid}={n}" for rid, n in step.num_scheduled_tokens.items())
        )
        _finish_step(scheduler, step)
        running = [request for request in running if not request.is_finished()]
    return steps


@pytest.mark.parametrize(
    "in_flight,message_boundary,first_steps",
    [
        (1, True, ["p0=320", "p0=32"]),
        (4, True, ["p0=320+p1=320+p2=320+p3=320", "p0=32+p1=39+p2=46+p3=53"]),
        (1, False, ["p0=352"]),
        (4, False, ["p0=352+p1=359+p2=366+p3=373"]),
    ],
)
def test_split_mtp_flat_prefill_cap_leaves_short_prompts_beside_decoders_alone(
    monkeypatch, local_model_config, in_flight, message_boundary, first_steps
):
    # Up to four prompts of 352 to 429 tokens ask for at most 1716 tokens in a
    # step, below the stepped cap and the flat one. What a step leaves of one
    # is a short tail under both (512 tokens at 2048 as at 3072), the burst
    # target is 1024 under both, and such a prompt never reaches the context
    # where the stepped cap steps down. A flat cap of three blocks therefore
    # changes no step of theirs: not what a request gets, not which requests
    # share a prefill step, not the decode steps between.
    prompts = _EXTRACTION_PROMPTS * 3
    stepped, flat = (
        _short_prompt_schedule(
            monkeypatch,
            local_model_config,
            flat_cap,
            prompts,
            in_flight,
            message_boundary,
        )
        for flat_cap in (0, 3072)
    )
    assert stepped[: len(first_steps)] == first_steps
    # Every prompt was prefilled whole and decoded to its eight answer tokens.
    assert sum(
        int(row.split("=")[1])
        for step in stepped
        for row in step.split("+")
        if row.startswith("p")
    ) == sum(prompts) + 7 * len(prompts)
    assert flat == stepped


def test_split_mtp_flat_prefill_cap_parts_from_the_stepped_cap_above_2048_tokens(
    monkeypatch, local_model_config
):
    # Where the two do part: five 429-token prompts in one step ask for 2145
    # tokens. The stepped cap cuts the fifth at 332, three blocks hold all.
    stepped, flat = (
        _short_prompt_schedule(
            monkeypatch, local_model_config, flat_cap, (429,) * 5, 5, False
        )
        for flat_cap in (0, 3072)
    )
    assert stepped[:2] == ["p0=429+p1=429+p2=429+p3=429+p4=332", "p4=97"]
    assert flat[0] == "p0=429+p1=429+p2=429+p3=429+p4=429"

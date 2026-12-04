# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for PP + async scheduling + spec decode + structured output."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


class _FakeEvent:
    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.record_count = 0
        self.sync_count = 0

    def record(self) -> None:
        self.record_count += 1

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.sync_count += 1


class _FakeStream:
    def wait_stream(self, _other) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _FakeTracer:
    def synchronize(self, event, _label: str) -> None:
        event.synchronize()


def _make_async_runner(num_spec_tokens: int = 5) -> GPUModelRunner:
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.use_async_scheduling = True
    runner.num_spec_tokens = num_spec_tokens
    runner.pin_memory = False
    runner.dspark_confidence_scheduling = False
    runner._dspark_verification_lengths = None
    runner._dspark_verification_lengths_cpu = None
    runner._dflash_ddtree_payloads = None
    runner._draft_token_ids = None
    runner._draft_token_req_ids = None
    runner.draft_token_ids_event = _FakeEvent(ready=False)
    runner.draft_token_ids_copy_stream = _FakeStream()
    runner.draft_token_ids_cpu = torch.empty((8, num_spec_tokens), dtype=torch.int64)
    runner._event_tracer = _FakeTracer()
    runner.input_batch = SimpleNamespace(
        req_ids=[],
        sampling_metadata=SimpleNamespace(output_token_ids=None, spec_token_ids=None),
    )
    runner._ensure_async_draft_cache()
    return runner


def _sched_out(
    req_ids: list[str],
    *,
    structured: bool = False,
    pending_structured: bool = False,
    spec: dict[str, list[int]] | None = None,
) -> SchedulerOutput:
    spec_map = spec or {}
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={r: 1 + len(spec_map.get(r, ())) for r in req_ids},
        total_num_scheduled_tokens=sum(1 + len(spec_map.get(r, ())) for r in req_ids),
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens=spec_map,
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        has_structured_output_requests=structured,
        pending_structured_output_tokens=pending_structured,
    )


def _patch_cuda_stream(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)


def test_runner_preserves_structured_drafts_across_interleaved_non_structured_step(
    monkeypatch,
):
    """Exact production crash: S1(A, structured) -> S2(B, non-structured) -> take()."""
    _patch_cuda_stream(monkeypatch)
    runner = _make_async_runner(num_spec_tokens=5)

    # Step 1: structured request A proposes drafts
    runner.input_batch.req_ids = ["A"]
    runner._draft_token_ids = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int32)
    runner._copy_draft_token_ids_to_cpu(_sched_out(["A"], structured=True))

    # Step 2: interleaved non-structured request B wipes _draft_token_req_ids
    runner._draft_token_ids = None
    runner._draft_token_req_ids = None
    runner.input_batch.req_ids = ["B"]
    runner._draft_token_ids = torch.tensor([[90, 91, 92, 93, 94]], dtype=torch.int32)
    runner._copy_draft_token_ids_to_cpu(_sched_out(["B"], structured=False))

    # EngineCore calls take_draft_token_ids() for A's deferred step
    taken = runner.take_draft_token_ids()
    assert taken is not None
    assert taken.req_ids == ["A"]
    assert taken.draft_token_ids == [[10, 11, 12, 13, 14]]


def test_runner_merges_two_interleaved_structured_batches_without_overwrite(
    monkeypatch,
):
    """S1(A, structured) -> S2(C, structured) -> take() must contain BOTH A and C."""
    _patch_cuda_stream(monkeypatch)
    runner = _make_async_runner(num_spec_tokens=3)

    runner.input_batch.req_ids = ["A"]
    buf_a = torch.tensor([[10, 11, 12]], dtype=torch.int32)
    runner._draft_token_ids = buf_a
    runner._copy_draft_token_ids_to_cpu(_sched_out(["A"], structured=True))

    # Simulate VLLM_V41_PROPOSE_GRAPH reusing static output buffer immediately
    buf_a.fill_(999)

    runner.input_batch.req_ids = ["C"]
    runner._draft_token_ids = torch.tensor([[20, 21, 22]], dtype=torch.int32)
    runner._copy_draft_token_ids_to_cpu(_sched_out(["C"], structured=True))

    taken = runner.take_draft_token_ids()
    assert taken is not None
    by_req = dict(zip(taken.req_ids, taken.draft_token_ids, strict=True))
    assert by_req == {"A": [10, 11, 12], "C": [20, 21, 22]}


def test_runner_retires_finished_request_and_accepts_reused_id(monkeypatch):
    _patch_cuda_stream(monkeypatch)
    runner = _make_async_runner(num_spec_tokens=3)

    runner.input_batch.req_ids = ["A"]
    runner._draft_token_ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    runner._copy_draft_token_ids_to_cpu(_sched_out(["A"], structured=True))

    runner._retire_async_draft_req_ids({"A"})
    assert runner.take_draft_token_ids() is None

    # Resubmitted with same ID A
    runner.input_batch.req_ids = ["A"]
    runner._draft_token_ids = torch.tensor([[4, 5, 6]], dtype=torch.int32)
    runner._copy_draft_token_ids_to_cpu(_sched_out(["A"], structured=True))
    taken = runner.take_draft_token_ids()
    assert taken is not None
    assert taken.req_ids == ["A"]
    assert taken.draft_token_ids == [[4, 5, 6]]


def _make_engine_core(
    *,
    async_scheduling: bool = True,
    v41_micro: bool = True,
    requests: dict | None = None,
) -> EngineCore:
    core = EngineCore.__new__(EngineCore)
    core.use_spec_decode = True
    core.async_scheduling = async_scheduling
    core._v41_micro = v41_micro
    core._v41_depth = 4
    core._v41_skip = 1
    core.batch_queue_size = 8
    core.batch_queue = deque(maxlen=8)
    core._deferred_batch = None
    core._sm70_async_cpu_trace_step = 0
    core.is_ec_consumer = True
    core.is_pooling_model = False
    core.engines_running = False
    core.vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(
            runtime_trace=SimpleNamespace(async_cpu=False, async_every=1)
        )
    )
    core.log_error_detail = lambda _so: nullcontext()
    core.log_iteration_details = lambda _so: nullcontext()
    core._process_aborts_queue = MagicMock()
    core.scheduler = MagicMock()
    core.scheduler.requests = requests if requests is not None else {}
    core.scheduler.has_requests.return_value = True
    core.model_executor = MagicMock()
    return core


def _done_future(val) -> Future:
    f: Future = Future()
    f.set_result(val)
    return f


def test_engine_core_drains_batch_queue_before_deferred_structured_sample():
    """PP batch_queue=[S2(A), S1(B)], S3(A, pending=True) pops S1, S2 first."""
    req_a = SimpleNamespace(use_structured_output=True, is_finished=lambda: False)
    req_b = SimpleNamespace(use_structured_output=False, is_finished=lambda: False)
    core = _make_engine_core(requests={"A": req_a, "B": req_b})

    s1 = _sched_out(["B"], structured=False)
    s2 = _sched_out(["A"], structured=True)
    s3 = _sched_out(
        ["A"], structured=True, pending_structured=True, spec={"A": [-1, -1, -1]}
    )

    m1 = ModelRunnerOutput.with_kv_conn_output_only(None)
    m2 = ModelRunnerOutput.with_kv_conn_output_only(None)
    core.batch_queue.appendleft((_done_future(m1), s1, _done_future(None)))
    core.batch_queue.appendleft((_done_future(m2), s2, _done_future(None)))

    core.scheduler.schedule.return_value = s3
    core.scheduler.update_from_output.side_effect = [{0: "out_s1"}, {0: "out_s2"}]
    core.scheduler.get_grammar_bitmask.return_value = "grammar_s3"
    exec_f3 = _done_future(None)
    sample_f3 = _done_future(m2)
    core.model_executor.execute_model.return_value = exec_f3
    core.model_executor.sample_tokens.return_value = sample_f3
    drafts_a = DraftTokenIds(["A"], [[7, 8, 9]], None)
    core.model_executor.take_draft_token_ids.return_value = drafts_a

    # Turn 1: schedules S3, pops S1(B), sees S2(A) in queue -> holds deferred
    out1, executed1 = core.step_with_batch_queue()
    assert out1 == {0: "out_s1"}
    assert executed1 is True
    assert core._deferred_batch == (s3, exec_f3)
    assert EngineCoreProc.has_work(core) is True
    core.model_executor.execute_model.assert_called_once_with(s3, non_block=True)
    core.model_executor.take_draft_token_ids.assert_not_called()
    core.scheduler.get_grammar_bitmask.assert_not_called()
    core.model_executor.sample_tokens.assert_not_called()

    # Turn 2: skips schedule/execute, pops S2(A), advances FSM, samples S3
    out2, executed2 = core.step_with_batch_queue()
    assert out2 == {0: "out_s2"}
    assert executed2 is False
    assert core._deferred_batch is None
    assert core.scheduler.schedule.call_count == 1
    assert core.model_executor.execute_model.call_count == 1
    core.model_executor.take_draft_token_ids.assert_called_once()
    core.scheduler.update_draft_token_ids_in_output.assert_called_once_with(
        drafts_a, s3
    )
    core.scheduler.get_grammar_bitmask.assert_called_once_with(s3)
    core.model_executor.sample_tokens.assert_called_once_with(
        "grammar_s3", non_block=True
    )
    assert len(core.batch_queue) == 1
    assert core.batch_queue[0][1] is s3


def test_engine_core_async_deferred_missing_drafts_does_not_crash():
    """Do not crash if async deferred batch has no drafts (e.g., finished)."""
    req_a = SimpleNamespace(use_structured_output=True, is_finished=lambda: True)
    core = _make_engine_core(
        async_scheduling=True, v41_micro=True, requests={"A": req_a}
    )

    s1 = _sched_out(["A"], structured=True)
    s2 = _sched_out(["A"], structured=True, pending_structured=True, spec={"A": []})
    m1 = ModelRunnerOutput.with_kv_conn_output_only(None)
    core.batch_queue.appendleft((_done_future(m1), s1, _done_future(None)))

    core.scheduler.schedule.return_value = s2
    core.scheduler.update_from_output.return_value = {0: "out_s1"}
    core.scheduler.get_grammar_bitmask.return_value = None
    core.model_executor.execute_model.return_value = _done_future(None)
    core.model_executor.take_draft_token_ids.return_value = None
    core.model_executor.sample_tokens.return_value = _done_future(m1)

    out, executed = core.step_with_batch_queue()
    assert out == {0: "out_s1"}
    assert executed is True
    core.scheduler.update_draft_token_ids_in_output.assert_not_called()
    core.model_executor.sample_tokens.assert_called_once_with(None, non_block=True)


def test_engine_core_sync_non_micro_missing_deferred_drafts_still_raises():
    """Preserve loud refusal for sync non-micro PP with missing drafts."""
    req_a = SimpleNamespace(use_structured_output=True, is_finished=lambda: False)
    core = _make_engine_core(
        async_scheduling=False, v41_micro=False, requests={"A": req_a}
    )

    s1 = _sched_out(["A"], structured=True)
    s2 = _sched_out(["A"], structured=True, pending_structured=True, spec={"A": [-1]})
    m1 = ModelRunnerOutput.with_kv_conn_output_only(None)
    m1.draft_token_ids = None
    core.batch_queue.appendleft((_done_future(m1), s1, _done_future(None)))
    # Skip the earlier sync step draft check by giving s1 total_num_scheduled_tokens=0
    s1.total_num_scheduled_tokens = 0

    core.scheduler.schedule.return_value = s2
    core.scheduler.update_from_output.return_value = {0: "out_s1"}
    core.model_executor.execute_model.return_value = _done_future(None)

    with pytest.raises(RuntimeError, match="missing deferred drafts"):
        core.step_with_batch_queue()

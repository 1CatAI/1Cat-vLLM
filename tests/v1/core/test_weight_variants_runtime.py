# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for generic weight-variant runtime (tagging, cache salt, gate)."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from vllm.v1.weight_variants import (
    WEIGHT_VARIANT_ARG,
    WeightVariantGate,
    request_variant,
    tag_request_params,
    weight_variant_cache_salt,
)


def _model_cfg(variants: dict[str, str] | None, turn_steps: int = 32):
    return SimpleNamespace(
        weight_variants=variants,
        weight_variant_turn_steps=turn_steps,
    )


def test_tag_request_params_and_client_strip() -> None:
    cfg = _model_cfg({"humanreply": "/tmp/hr", "other": "/tmp/other"})

    # Variant model selects its 1-based id.
    p = SimpleNamespace(extra_args={"foo": 1})
    tag_request_params(p, cfg, "humanreply")
    assert p.extra_args == {"foo": 1, WEIGHT_VARIANT_ARG: 1}

    p2 = SimpleNamespace(extra_args=None)
    tag_request_params(p2, cfg, "other")
    assert p2.extra_args == {WEIGHT_VARIANT_ARG: 2}

    # Base model strips any client-supplied weight_variant override.
    p_spoof = SimpleNamespace(extra_args={WEIGHT_VARIANT_ARG: 1, "keep": True})
    tag_request_params(p_spoof, cfg, "base-model")
    assert p_spoof.extra_args == {"keep": True}

    # Beam search (no extra_args attribute) is rejected for variants, allowed for base.
    beam = SimpleNamespace(beam_width=4)
    tag_request_params(beam, cfg, "base-model")
    with pytest.raises(ValueError, match="beam search"):
        tag_request_params(beam, cfg, "humanreply")

    # Disabled config leaves params untouched.
    disabled = _model_cfg(None)
    p_off = SimpleNamespace(extra_args={"x": 1})
    tag_request_params(p_off, disabled, "humanreply")
    assert p_off.extra_args == {"x": 1}


def test_request_variant_and_cache_salt() -> None:
    cfg = _model_cfg({"humanreply": "/tmp/hr", "v2": "/tmp/v2"})

    assert request_variant(SimpleNamespace(extra_args=None), 2) == 0
    assert (
        request_variant(SimpleNamespace(extra_args={WEIGHT_VARIANT_ARG: True}), 2) == 0
    )
    assert request_variant(SimpleNamespace(extra_args={WEIGHT_VARIANT_ARG: 0}), 2) == 0
    assert request_variant(SimpleNamespace(extra_args={WEIGHT_VARIANT_ARG: 3}), 2) == 0
    assert (
        request_variant(SimpleNamespace(extra_args={WEIGHT_VARIANT_ARG: "2"}), 2) == 2
    )

    sp_base = SimpleNamespace(extra_args=None)
    sp_v1 = SimpleNamespace(extra_args={WEIGHT_VARIANT_ARG: 1})
    sp_v2 = SimpleNamespace(extra_args={WEIGHT_VARIANT_ARG: 2})

    assert weight_variant_cache_salt(sp_base, None, cfg) is None
    assert weight_variant_cache_salt(sp_base, "user", cfg) == "user"
    assert weight_variant_cache_salt(sp_v1, None, cfg) == "wv:humanreply:"
    assert weight_variant_cache_salt(sp_v1, "user", cfg) == "wv:humanreply:user"
    assert weight_variant_cache_salt(sp_v2, "user", cfg) == "wv:v2:user"
    assert weight_variant_cache_salt(sp_v1, "user", _model_cfg(None)) == "user"


class _FakeQueue:
    def __init__(self, items=()):
        self._q = deque(items)

    def __iter__(self):
        return iter(self._q)

    def __len__(self):
        return len(self._q)

    def append(self, req):
        self._q.append(req)

    def popleft(self):
        return self._q.popleft()

    def remove_requests(self, drop):
        drop_ids = {id(r) for r in drop}
        self._q = deque(r for r in self._q if id(r) not in drop_ids)

    def prepend_request(self, req):
        self._q.appendleft(req)


class _FakeScheduler:
    """Minimal scheduler exercising WeightVariantGate turn-taking and isolation."""

    def __init__(self, *, max_running: int = 4, stall_variant: int | None = None):
        self.running: list[SimpleNamespace] = []
        self.waiting = _FakeQueue()
        self.skipped_waiting = _FakeQueue()
        self.step_count = 0
        self.max_running = max_running
        self.stall_variant = stall_variant
        self.history: list[tuple[int | None, list[tuple[str, int]]]] = []

    def schedule(self):
        self.step_count += 1
        scheduled: list[SimpleNamespace] = []
        # Decode eligible running requests.
        still_running = []
        for req in self.running:
            if req.next_decode_eligible_step <= self.step_count:
                if req.variant == self.stall_variant:
                    still_running.append(req)
                    continue
                req.remaining -= 1
                scheduled.append(req)
                if req.remaining > 0:
                    still_running.append(req)
            else:
                still_running.append(req)
        self.running = still_running

        # Admit waiting requests while under capacity.
        while len(self.waiting) > 0 and len(self.running) < self.max_running:
            req = self.waiting.popleft()
            if req.variant == self.stall_variant:
                self.waiting.prepend_request(req)
                break
            req.remaining -= 1
            scheduled.append(req)
            if req.remaining > 0:
                self.running.append(req)

        out = SimpleNamespace(
            total_num_scheduled_tokens=len(scheduled),
            weight_variant=None,
            scheduled=[(r.req_id, r.variant) for r in scheduled],
        )
        return out


def _req(req_id: str, variant: int, remaining: int) -> SimpleNamespace:
    extra = {WEIGHT_VARIANT_ARG: variant} if variant else None
    return SimpleNamespace(
        req_id=req_id,
        variant=variant,
        remaining=remaining,
        next_decode_eligible_step=0,
        sampling_params=SimpleNamespace(extra_args=extra),
    )


def test_scheduler_gate_never_mixes_variants_and_rotates_turns() -> None:
    sched = _FakeScheduler(max_running=6)
    cfg = _model_cfg({"hr": "/tmp/hr", "v2": "/tmp/v2"}, turn_steps=3)
    WeightVariantGate.install(sched, cfg)

    sched.waiting.append(_req("b1", 0, 5))
    sched.waiting.append(_req("h1", 1, 5))
    sched.waiting.append(_req("v2_1", 2, 4))
    sched.waiting.append(_req("b2", 0, 4))
    sched.waiting.append(_req("h2", 1, 4))

    turns: list[int] = []
    for _ in range(40):
        if not sched.running and len(sched.waiting) == 0:
            break
        out = sched.schedule()
        if out.scheduled:
            variants_in_step = {v for _, v in out.scheduled}
            assert len(variants_in_step) == 1
            assert variants_in_step == {out.weight_variant}
            turns.append(out.weight_variant)

    # Every request completed.
    assert not sched.running and len(sched.waiting) == 0
    # Turns rotated across all three variants (0 -> 1 -> 2 -> 0 ...), never exceeding
    # turn_steps consecutive steps while another variant was waiting.
    assert set(turns) == {0, 1, 2}
    assert turns[:9] == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_scheduler_gate_does_not_deadlock_when_running_full() -> None:
    sched = _FakeScheduler(max_running=2)
    cfg = _model_cfg({"hr": "/tmp/hr", "v2": "/tmp/v2"}, turn_steps=3)
    WeightVariantGate.install(sched, cfg)

    sched.waiting.append(_req("b1", 0, 4))
    sched.waiting.append(_req("b2", 0, 4))
    sched.waiting.append(_req("h1", 1, 3))
    sched.waiting.append(_req("v2_1", 2, 3))

    for _ in range(40):
        if not sched.running and len(sched.waiting) == 0:
            break
        out = sched.schedule()
        if out.scheduled:
            assert {v for _, v in out.scheduled} == {out.weight_variant}

    assert not sched.running and len(sched.waiting) == 0


def test_scheduler_gate_hands_over_on_zero_token_step() -> None:
    sched = _FakeScheduler(max_running=2, stall_variant=0)
    cfg = _model_cfg({"hr": "/tmp/hr"}, turn_steps=8)
    WeightVariantGate.install(sched, cfg)

    sched.waiting.append(_req("b1", 0, 2))
    sched.waiting.append(_req("h1", 1, 2))

    # Step 1 tries resident variant 0, schedules 0 tokens, and hands over immediately.
    out1 = sched.schedule()
    assert out1.weight_variant == 0
    assert out1.total_num_scheduled_tokens == 0

    # Step 2 switches straight to variant 1 instead of burning 8 empty steps.
    out2 = sched.schedule()
    assert out2.weight_variant == 1
    assert out2.scheduled == [("h1", 1)]
    # Held waiting request b1 was restored to the waiting queue intact.
    assert [r.req_id for r in sched.waiting] == ["b1"]

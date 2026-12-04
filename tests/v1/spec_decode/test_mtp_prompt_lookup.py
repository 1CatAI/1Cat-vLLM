# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt-lookup drafts beside MTP: host history, cursor and device-side check."""

import random
import types

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode import mtp_prompt_lookup as lookup

K = 4
SLOT = 5


class _Event:
    def synchronize(self) -> None:
        pass


def _copy_run(mode: str, first_draft_right: float, monkeypatch):
    """A request that writes out a span of its prompt, verified greedily."""
    monkeypatch.setattr(lookup, "_MODE", mode)
    lookup._SLOTS.clear()
    rng = random.Random(1)
    prompt = [rng.randrange(1000, 200000) for _ in range(3000)]
    target = prompt[500:2500]
    spec = types.SimpleNamespace(
        num_speculative_steps=K,
        draft_tokens=torch.zeros(8, K, dtype=torch.int64),
    )
    state = lookup._State(spec)
    lookup._SLOTS[SLOT] = lookup._Hist(1, prompt)
    batch = types.SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([SLOT], dtype=np.int32),
        idx_mapping=torch.tensor([SLOT], dtype=torch.int32),
        has_structured_output_reqs=False,
    )
    last_sampled = torch.zeros(8, 1, dtype=torch.int64)
    out: list[int] = []
    drafts: list[int] | None = None
    rounds = 0
    while len(out) < len(target) - 10:
        new: list[int] = []
        for token in drafts or []:
            if token != target[len(out) + len(new)]:
                break
            new.append(token)
        new.append(target[len(out) + len(new)])
        out += new
        rounds += 1
        last_sampled[SLOT, 0] = new[-1]
        sampled = np.zeros((1, K + 1), dtype=np.int64)
        sampled[0, : len(new)] = new
        first = target[len(out)] if rng.random() < first_draft_right else 7
        mtp = torch.tensor([[first, 8, 9, 10]], dtype=torch.int64)
        drafts = state.step(
            batch,
            torch.tensor([len(new)], dtype=torch.int32),
            last_sampled,
            dict(
                output_copy_event=_Event(),
                sampled_token_ids_cpu=sampled,
                num_sampled_tokens_cpu=np.array([len(new)], dtype=np.int32),
            ),
            mtp,
        )[0].tolist()
    assert out == target[: len(out)]
    return len(out) / rounds, int(state.hits)


def test_copy_is_drafted_from_the_prompt(monkeypatch):
    per_round, hits = _copy_run("always", 0.7, monkeypatch)
    assert hits > 300
    assert per_round > 4.8


def test_agree_never_replaces_a_different_first_draft(monkeypatch):
    per_round, hits = _copy_run("agree", 0.0, monkeypatch)
    assert hits == 0
    assert per_round == pytest.approx(1.0)


def test_host_mode_leaves_drafts_alone(monkeypatch):
    _, hits = _copy_run("host", 1.0, monkeypatch)
    assert hits == 0


def test_history_follows_and_drops_a_cursor():
    hist = lookup._Hist(1, [1, 2, 3, 4, 5, 6, 7, 8, 9])
    hist.append(np.array([2, 3, 4], dtype=np.int64))
    assert hist.cur == 4  # after the earlier "2 3 4"
    hist.append(np.array([5, 6], dtype=np.int64))
    assert hist.cur == 6
    hist.append(np.array([99], dtype=np.int64))
    assert hist.cur == -1

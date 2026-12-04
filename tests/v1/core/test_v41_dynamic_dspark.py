#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for V4.1 Dynamic DSpark width controller & drafter step truncation."""

from __future__ import annotations

import os
import tempfile
import types

import torch


def test_v41_live_and_controller() -> None:
    with tempfile.NamedTemporaryFile("w", delete=False) as tf:
        live_path = tf.name
        tf.write("# comment line\ndspark_k 3\ndspark_widths 1:5,4:4,8:3,16:2\n")
    try:
        os.environ["VLLM_V41_LIVE_FILE"] = live_path
        import vllm.v1.v41_live as v41_live

        v41_live._PATH = live_path
        v41_live._STATE.update(checked=0.0, mtime=None, values={}, strs={})

        assert v41_live.get("dspark_k", -1) == 3
        assert v41_live.get_str("dspark_widths", "") == "1:5,4:4,8:3,16:2"

        from vllm.v1.core.sched.v41_dspark_widths import (
            V41DSparkController,
            parse_widths_spec,
        )

        assert parse_widths_spec("1:5,4:4,8:3,16:2", 5) == [
            (1, 5),
            (4, 4),
            (8, 3),
            (16, 2),
        ]
        assert parse_widths_spec("5,5,4,3,2", 5) == [
            (1, 5),
            (2, 5),
            (3, 4),
            (4, 3),
            (5, 2),
        ]

        ctrl = V41DSparkController(max_width=5)
        # Fixed override dspark_k=3 takes precedence
        assert ctrl.is_active
        assert ctrl.select_k(["r1"], 1) == 3
        assert ctrl.select_k(["r1"] * 16, 16) == 3

        # Switch live file to dynamic table mode (dspark_k -1)
        with open(live_path, "w") as f:
            f.write(
                "dspark_k -1\ndspark_widths 1:5,2:5,4:4,8:3,16:2,32:1\ndspark_adapt 0\n"
            )
        v41_live._STATE["checked"] = 0.0
        v41_live._STATE["mtime"] = None
        assert ctrl.select_k(["r1"], 1) == 5
        assert ctrl.select_k(["r1", "r2"], 2) == 5
        assert ctrl.select_k(["r"] * 4, 4) == 4
        assert ctrl.select_k(["r"] * 8, 8) == 3
        assert ctrl.select_k(["r"] * 16, 16) == 2
        assert ctrl.select_k(["r"] * 32, 32) == 1

        # Enable adaptive mode with full cap 1:5 and test easy vs hard prompts
        with open(live_path, "w") as f:
            f.write("dspark_k -1\ndspark_widths 1:5\ndspark_adapt 1\ndspark_min_k 1\n")
        v41_live._STATE["checked"] = 0.0
        v41_live._STATE["mtime"] = None

        # Hard request at B=16: accepts 0 of 2 drafts repeatedly -> drops to k=1
        hard_ids = [f"hard-{i}" for i in range(16)]
        for _ in range(25):
            for rid in hard_ids:
                ctrl.feedback(rid, num_draft_tokens=2, num_accepted_tokens=0)
        k_hard = ctrl.select_k(hard_ids, 16)
        assert k_hard == 1, f"expected k_hard=1, got {k_hard}"

        # Easy code request at B=1: accepts 5/5 repeatedly -> stays at k=5
        for _ in range(20):
            ctrl.feedback("code-0", num_draft_tokens=5, num_accepted_tokens=5)
        k_easy_b1 = ctrl.select_k(["code-0"], 1)
        assert k_easy_b1 == 5, f"expected k_easy_b1=5, got {k_easy_b1}"

        # Easy code batch at B=8: accepts 5/5 -> selects higher k than hard
        easy_b8 = [f"ec-{i}" for i in range(8)]
        for _ in range(20):
            for rid in easy_b8:
                ctrl.feedback(rid, num_draft_tokens=5, num_accepted_tokens=5)
        k_easy_b8 = ctrl.select_k(easy_b8, 8)
        assert k_easy_b8 >= 4, f"expected k_easy_b8>=4, got {k_easy_b8}"

        # Forget cleans stale request state
        ctrl.forget({"code-0"})
        assert "code-0" in ctrl._req_state
        assert "hard-0" not in ctrl._req_state

        # Live cost table override
        with open(live_path, "w") as f:
            f.write("dspark_cost 1:10,11,12,13,14,15;16:40,50,60,70,80,90\n")
        v41_live._STATE["checked"] = 0.0
        v41_live._STATE["mtime"] = None
        assert ctrl.cost_vector(1) == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
        assert ctrl.cost_vector(16) == [40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
        print("  [PASS] test_v41_live_and_controller")
    finally:
        os.unlink(live_path)


def test_dspark_sample_step_truncation() -> None:
    """Verify DSparkProposer slices hidden states and pads output to K=5."""
    from vllm.v1.spec_decode.dspark import DSparkProposer

    captured_calls = []

    def fake_greedy(hidden, anchors, c_keys=None, c_pos=None, c_temps=None, steps=5):
        captured_calls.append((tuple(hidden.shape), tuple(anchors.shape), steps))
        r = anchors.numel()
        # Deterministic synthetic token IDs: (req_idx + 1) * 100 + step
        out = []
        for i in range(r):
            for s in range(steps):
                out.append((i + 1) * 100 + s)
        return torch.tensor(out, dtype=torch.int64, device=hidden.device)

    proposer = object.__new__(DSparkProposer)
    proposer.num_speculative_tokens = 5
    proposer.model = types.SimpleNamespace(greedy_draft_tokens=fake_greedy)
    proposer._enable_probabilistic_draft_probs = False
    proposer.collect_confidence_logits = False
    proposer._static_draft_vocab = None
    proposer.confidence_scheduling_enabled = False
    proposer._max_verification_tokens = 5
    proposer.input_ids = torch.arange(100, dtype=torch.int64)
    proposer._anchor_indices = torch.arange(32, dtype=torch.int64)
    proposer._coupled_inputs = lambda sm, bs: None
    sm = types.SimpleNamespace(all_greedy=True)

    # Case 1: batch_size=1, active_steps=2
    proposer._v41_active_steps = 2
    h1 = torch.randn(5, 16)
    tok1, probs1 = proposer._sample_draft_tokens(h1, sm)
    assert probs1 is None
    assert captured_calls[-1] == ((2, 16), (1,), 2)
    assert tok1.tolist() == [100, 101, 0, 0, 0], f"got {tok1.tolist()}"

    # Case 2: batch_size=3 (padded to 4), active_steps=3
    proposer._v41_active_steps = 3
    h3 = torch.randn(15, 16)
    tok3, _ = proposer._sample_draft_tokens(h3, sm)
    assert captured_calls[-1] == ((12, 16), (4,), 3)
    assert tok3.view(3, 5).tolist() == [
        [100, 101, 102, 0, 0],
        [200, 201, 202, 0, 0],
        [300, 301, 302, 0, 0],
    ], f"got {tok3.view(3, 5).tolist()}"

    # Case 3: batch_size=16, active_steps=5 (full)
    proposer._v41_active_steps = 5
    h16 = torch.randn(80, 16)
    tok16, _ = proposer._sample_draft_tokens(h16, sm)
    assert captured_calls[-1] == ((80, 16), (16,), 5)
    assert tok16.shape == (80,)

    print("  [PASS] test_dspark_sample_step_truncation")


if __name__ == "__main__":
    test_v41_live_and_controller()
    test_dspark_sample_step_truncation()
    print("ALL_UNIT_TESTS_PASSED")

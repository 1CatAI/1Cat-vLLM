# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the 1Cat-vLLM project
"""Unit tests for the structured-output token cuts in the sampler output.

Both cuts exist because the grammar bitmask is built in the scheduler *before*
sampling, while the facts that invalidate it (the reasoning boundary, a draft
the grammar rejects) are only known *after* sampling. The tokens sampled in
those blind spots are unconstrained, so they must never reach the FSM.
"""

import torch

from vllm.v1.worker.gpu_model_runner import (
    _mask_tokens_after_first_filtered_draft,
    _mask_tokens_after_reasoning_boundary,
)

END_TOKEN_ID = 128822


def _tensor(rows: list[list[int]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int64)


def test_boundary_cut_drops_everything_after_marker():
    out = _tensor([[10, END_TOKEN_ID, 20, 21], [1, 2, 3, 4]])
    _mask_tokens_after_reasoning_boundary(out, [0], END_TOKEN_ID)
    assert out.tolist() == [[10, END_TOKEN_ID, -1, -1], [1, 2, 3, 4]]


def test_boundary_cut_leaves_rows_without_marker_untouched():
    out = _tensor([[10, 20, 21, 22], [1, 2, 3, 4]])
    _mask_tokens_after_reasoning_boundary(out, [0], END_TOKEN_ID)
    assert out.tolist() == [[10, 20, 21, 22], [1, 2, 3, 4]]


def test_boundary_cut_cuts_at_first_marker_only():
    out = _tensor([[10, END_TOKEN_ID, END_TOKEN_ID, 20]])
    _mask_tokens_after_reasoning_boundary(out, [0], END_TOKEN_ID)
    assert out.tolist() == [[10, END_TOKEN_ID, -1, -1]]


def test_boundary_cut_noop_without_rows_or_marker_id():
    rows = [[10, END_TOKEN_ID, 20, 0]]
    out = _tensor(rows)
    _mask_tokens_after_reasoning_boundary(out, [], END_TOKEN_ID)
    assert out.tolist() == rows

    out = _tensor(rows)
    _mask_tokens_after_reasoning_boundary(out, [0], -1)
    assert out.tolist() == rows


def test_boundary_cut_noop_when_step_has_a_single_token():
    out = _tensor([[END_TOKEN_ID], [5]])
    _mask_tokens_after_reasoning_boundary(out, [0], END_TOKEN_ID)
    assert out.tolist() == [[END_TOKEN_ID], [5]]


def test_filtered_draft_cut_starts_after_the_filtered_row():
    # Draft row 1 was filtered, so the builder still constrained row 1 and
    # disabled the bitmask from row 2 on.
    out = _tensor([[10, 11, 12, 13], [1, 2, 3, 4]])
    _mask_tokens_after_first_filtered_draft(out, [(0, 2)])
    assert out.tolist() == [[10, 11, -1, -1], [1, 2, 3, 4]]


def test_filtered_draft_cut_is_noop_for_a_zero_cut():
    out = _tensor([[10, 11, 12, 13]])
    _mask_tokens_after_first_filtered_draft(out, [(0, 0)])
    assert out.tolist() == [[10, 11, 12, 13]]


def test_filtered_draft_cut_is_noop_past_the_last_row():
    out = _tensor([[10, 11, 12, 13]])
    _mask_tokens_after_first_filtered_draft(out, [(0, 4)])
    assert out.tolist() == [[10, 11, 12, 13]]


def test_cuts_leave_no_hole_in_the_accepted_prefix():
    """Either cut must leave a valid prefix followed by ``-1`` only.

    ``_count_contiguous_spec_tokens`` derives the Engram commit count from that
    shape; a hole in the middle would make the count disagree with the
    scheduler's position and trip the batch-debug check.
    """
    cuts = (
        lambda t: _mask_tokens_after_reasoning_boundary(t, [0], END_TOKEN_ID),
        lambda t: _mask_tokens_after_first_filtered_draft(t, [(0, 3)]),
    )
    for cut in cuts:
        out = _tensor([[10, 11, 20, 21, 22, 23]])
        cut(out)
        row = out.tolist()[0]
        num_valid = next((i for i, token in enumerate(row) if token == -1), len(row))
        assert all(token == -1 for token in row[num_valid:])
        assert -1 not in row[:num_valid]

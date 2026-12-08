# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the non-last PP pinned prefill-mask ring buffer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu import model_runner as mrv2

pytestmark = pytest.mark.cpu_test


def _make_stub_runner(max_num_reqs: int = 4) -> SimpleNamespace:
    return SimpleNamespace(max_num_reqs=max_num_reqs)


def test_pp_prefill_mask_ring_rotates_8_slots_without_aliasing(monkeypatch):
    monkeypatch.setattr(mrv2, "is_pin_memory_available", lambda: False)
    runner = _make_stub_runner(max_num_reqs=4)
    device = torch.device("cpu")

    masks = []
    ptrs = []
    for step in range(8):
        arr = np.array([step % 2 == 0, step % 3 == 0, step >= 4], dtype=np.bool_)
        mask = mrv2.GPUModelRunner._copy_pp_prefill_mask(runner, arr, device)
        assert mask.dtype == torch.bool
        assert mask.device == device
        assert mask.tolist() == arr.tolist()
        masks.append(mask)
        ptrs.append(mask.data_ptr())

    # All 8 in-flight slots occupy distinct storage offsets and remain intact.
    assert len(set(ptrs)) == 8
    for step, mask in enumerate(masks):
        expected = [step % 2 == 0, step % 3 == 0, step >= 4]
        assert mask.tolist() == expected

    # Step 8 wraps cleanly back to slot 0 without reallocating the ring.
    cpu_ring_before, gpu_ring_before, slot_after_8 = runner._pp_prefill_mask_ring
    assert slot_after_8 == 0
    arr8 = np.array([True, False, True], dtype=np.bool_)
    mask8 = mrv2.GPUModelRunner._copy_pp_prefill_mask(runner, arr8, device)
    assert runner._pp_prefill_mask_ring[0] is cpu_ring_before
    assert runner._pp_prefill_mask_ring[1] is gpu_ring_before
    assert runner._pp_prefill_mask_ring[2] == 1
    assert mask8.data_ptr() == ptrs[0]
    assert mask8.tolist() == [True, False, True]


def test_pp_prefill_mask_ring_grows_and_honors_pin_memory(monkeypatch):
    pin_calls: list[bool] = []
    real_empty = torch.empty

    def spy_empty(*args, **kwargs):
        if "pin_memory" in kwargs:
            pin_calls.append(bool(kwargs["pin_memory"]))
            # Avoid requiring CUDA driver in CPU-only test environments.
            kwargs = {**kwargs, "pin_memory": False}
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(mrv2, "is_pin_memory_available", lambda: True)
    monkeypatch.setattr(mrv2.torch, "empty", spy_empty)

    runner = _make_stub_runner(max_num_reqs=2)
    device = torch.device("cpu")

    small = np.array([True, False], dtype=np.bool_)
    m1 = mrv2.GPUModelRunner._copy_pp_prefill_mask(runner, small, device)
    assert m1.tolist() == [True, False]
    assert runner._pp_prefill_mask_ring[0].shape == (8, 2)
    assert pin_calls == [True]

    # Batch larger than max_num_reqs triggers reallocation with new capacity.
    large = np.array([False, True, False, True, True], dtype=np.bool_)
    m2 = mrv2.GPUModelRunner._copy_pp_prefill_mask(runner, large, device)
    assert m2.tolist() == large.tolist()
    assert runner._pp_prefill_mask_ring[0].shape == (8, 5)
    assert runner._pp_prefill_mask_ring[1].shape == (8, 5)
    assert runner._pp_prefill_mask_ring[2] == 1
    assert pin_calls == [True, True]


def test_pp_prefill_mask_masks_decode_requests_in_sample_tokens(monkeypatch):
    monkeypatch.setattr(mrv2, "is_pin_memory_available", lambda: False)
    seen_mappings: list[list[int]] = []

    idx_mapping = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    is_prefilling_np = np.array([False, True, False, True], dtype=np.bool_)

    runner = SimpleNamespace(
        max_num_reqs=4,
        is_last_pp_rank=False,
        _sm70_v2_mtp_profile_pending=None,
        _next_spec_steps=None,
        execute_model_state=SimpleNamespace(
            input_batch=SimpleNamespace(
                idx_mapping=idx_mapping,
                is_prefilling_np=is_prefilling_np,
            ),
            attn_metadata=None,
            slot_mappings_by_layer=None,
            hidden_states=None,
            aux_hidden_states=None,
            finished_req_ids=set(),
        ),
        pp_handler=SimpleNamespace(receive=lambda _batch: False),
        postprocess_num_computed_tokens=lambda _batch: None,
        model_state=SimpleNamespace(
            postprocess_state=lambda mapping, _offset, _nct: seen_mappings.append(
                mapping.tolist()
            )
        ),
        req_states=SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=None)),
        kv_connector=SimpleNamespace(post_forward=lambda _ids: None),
        eplb=SimpleNamespace(step=lambda **_kwargs: None),
    )

    output = mrv2.GPUModelRunner.sample_tokens(runner, None)
    assert output is not None
    assert seen_mappings == [[-1, 20, -1, 40]]
    assert hasattr(runner, "_pp_prefill_mask_ring")
    assert runner._pp_prefill_mask_ring[2] == 1

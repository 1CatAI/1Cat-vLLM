# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for splitting mixed prefill+decode batches in Host QSA KV."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
from vllm.models.qwen4_exp.nvidia.ops import device_kv_attention, host_kv_attention

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("qsl", "threshold", "expected"),
    [
        ([0, 6, 2048], 32, [(0, 6, None), (6, 2048, 1)]),
        ([0, 6, 12, 2048], 32, [(0, 12, None), (12, 2048, 2)]),
        ([0, 6, 1030, 1036], 32, [(0, 6, None), (6, 1030, 1), (1030, 1036, None)]),
        ([0, 1024, 2048], 32, [(0, 1024, 0), (1024, 2048, 1)]),
        ([0, 0, 6, 6, 1030], 32, [(0, 6, None), (6, 1030, 3)]),
        ([0, 6, 12], 32, [(0, 12, None)]),
        ([0, 32, 65], 32, [(0, 32, None), (32, 65, 1)]),
    ],
)
def test_host_kv_request_segments(qsl, threshold, expected):
    assert qsa_mod._host_kv_request_segments(qsl, threshold) == expected


class _FakeHostKV:
    def __init__(self, *, page_size=64, blocks=4096, resolve_rows=32, width=2048):
        self.page_size = page_size
        self.blocks = blocks
        self.resolve_rows = resolve_rows
        self.rows = 32
        self.width = width
        self.dim = 256
        self.history = torch.zeros((1,), dtype=torch.uint8)
        self.device_history_workspace = ("ws_a", "ws_b")
        self.device_history_hot = True
        self.sync_calls = 0
        self.stage_plan_calls: list[dict] = []
        self.window_plan_calls: list[dict] = []
        self.write_staged_calls: list[dict] = []
        self.warm_hot_calls: list[dict] = []
        self.write_calls: list[dict] = []
        self.persist_calls: int = 0
        self.cache_only_calls: int = 0
        self.clear_cache_calls: int = 0

    def sync_stage_inputs(self, table, lengths):
        self.sync_calls += 1
        return table.cpu().numpy(), [int(v) for v in lengths.tolist()]

    def stage_plan(
        self, table, lengths, capacity_tokens, query_lens=None, host_inputs=None
    ):
        self.stage_plan_calls.append(
            {
                "table_shape": tuple(table.shape),
                "lengths": [int(v) for v in lengths.tolist()],
                "host_lengths": list(host_inputs[1]) if host_inputs else None,
                "query_lens": list(query_lens) if query_lens is not None else None,
                "capacity_tokens": capacity_tokens,
            }
        )
        total = sum(int(v) for v in lengths.tolist())
        if total == 0 or total > capacity_tokens:
            return None
        return (
            "runs",
            total // self.page_size,
            table.clone(),
            None,
            lengths.tolist(),
            0 if query_lens is not None else None,
            1 if query_lens is not None else None,
        )

    def stage_window_plans(self, table, lengths, capacity_tokens, host_inputs=None):
        self.window_plan_calls.append(
            {
                "table_shape": tuple(table.shape),
                "lengths": [int(v) for v in lengths.tolist()],
                "host_lengths": list(host_inputs[1]) if host_inputs else None,
            }
        )
        total = sum(int(v) for v in lengths.tolist())
        if total == 0:
            return []
        num_windows = max(2, -(-total // capacity_tokens))
        return [("win", i, table.clone()) for i in range(num_windows)]

    def stage_history(
        self,
        table,
        lengths,
        capacity_tokens,
        plan,
        slot=0,
        staged_pages=0,
        upto=None,
        use_gpu_cache: bool = True,
    ):
        self.stage_history_cache_flags = getattr(self, "stage_history_cache_flags", [])
        self.stage_history_cache_flags.append(use_gpu_cache)
        return (
            torch.zeros((1,), dtype=torch.uint8),
            torch.zeros((1,), dtype=torch.float32),
            plan[2],
        )

    def write_staged(self, key, value, slots, plan, history, scales):
        self.write_staged_calls.append(
            {
                "rows": key.shape[0],
                "first_slot": int(slots[0]),
                "last_slot": int(slots[-1]),
            }
        )

    def write(self, key, value, slots):
        self.write_calls.append(
            {
                "rows": key.shape[0],
                "first_slot": int(slots[0]),
                "last_slot": int(slots[-1]),
            }
        )

    def cache_and_persist_staged_pages(
        self, plan, history, scales, persist_from, stream
    ):
        self.persist_calls += 1

    def cache_staged_pages_only(self, plan, history, scales, persist_from):
        self.cache_only_calls += 1

    def clear_gpu_page_cache(self):
        self.clear_cache_calls += 1

    def warm_hot_staged(self, table, staged_table, history, scales, lengths):
        self.warm_hot_calls.append(
            {
                "table_shape": tuple(table.shape),
                "lengths": [int(v) for v in lengths.tolist()],
            }
        )


def _make_layer(state: _FakeHostKV, *, stage_tokens=16384, dcp_sharded=False):
    layer = object.__new__(qsa_mod.Qwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.host_kv = state
    layer.host_kv_decode_rows = 12
    layer.host_kv_prefill_stage_tokens = stage_tokens
    layer.host_kv_prefill_stage_slots = 2
    layer.host_kv_is_draft = False
    layer.qsa_dcp_sharded = dcp_sharded
    layer._host_kv_new = None
    return layer


def _make_batch(qsl: list[int], seq_lens: list[int], *, with_lse=False):
    total = qsl[-1]
    num_reqs = len(seq_lens)
    q = torch.randn((total, 6, 256), dtype=torch.float16)
    indices = torch.zeros((total, 2048), dtype=torch.int32)
    table = torch.arange(num_reqs * 8, dtype=torch.int32).view(num_reqs, 8)
    requests = torch.cat(
        [
            torch.full((end - start,), r, dtype=torch.int32)
            for r, (start, end) in enumerate(zip(qsl, qsl[1:]))
        ]
    )
    positions = torch.arange(total, dtype=torch.int64)
    lengths = torch.tensor(seq_lens, dtype=torch.int32)
    output = torch.zeros_like(q)
    gate = torch.ones((total, 6 * 256), dtype=torch.float16)
    lse = torch.zeros((total, 6), dtype=torch.float32) if with_lse else None
    metadata = SimpleNamespace(
        _qsa_query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int32)
    )
    new_kv = (
        torch.zeros((total, 1, 256), dtype=torch.float16),
        torch.zeros((total, 1, 256), dtype=torch.float16),
        torch.arange(total, dtype=torch.int64),
    )
    return (
        q,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        lse,
        metadata,
        new_kv,
    )


def _patch_ops(monkeypatch):
    recorded: dict[str, list[dict[str, Any]]] = {
        "direct": [],
        "run_rows": [],
        "windowed": [],
    }

    def fake_direct(
        query, state, indices, table, requests, positions, lengths, out, gate=None, **kw
    ):
        recorded["direct"].append(
            {
                "rows": query.shape[0],
                "table_shape": tuple(table.shape),
                "requests": requests.tolist(),
                "lengths": lengths.tolist(),
                "has_lse": kw.get("lse") is not None,
            }
        )
        out.fill_(1.0)
        if kw.get("lse") is not None:
            kw["lse"].fill_(1.0)
        return out

    def fake_run_rows(
        query,
        history,
        scales,
        indices,
        staged_table,
        requests,
        positions,
        lengths,
        output,
        gate_rows,
        heads_x2,
        lse,
    ):
        recorded["run_rows"].append(
            {
                "rows": query.shape[0],
                "table_shape": tuple(staged_table.shape),
                "requests_all_zero": bool((requests == 0).all()),
                "lengths": lengths.tolist(),
                "has_lse": lse is not None,
            }
        )
        output.fill_(2.0)
        if lse is not None:
            lse.fill_(2.0)

    monkeypatch.setattr(host_kv_attention, "host_qsa_attention", fake_direct)
    monkeypatch.setattr(
        device_kv_attention, "prefill_history_workspace", lambda state: ("p_ws", "p_st")
    )
    monkeypatch.setattr(
        torch.ops,
        "vllm_sm70_qsa_device",
        SimpleNamespace(run_rows=fake_run_rows),
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(qsa_mod, "_TARGET_HOST_KV", [])
    return recorded


def test_mixed_decode_260k_and_short_prefill_uses_single_stage_without_decode_history(
    monkeypatch,
):
    recorded = _patch_ops(monkeypatch)
    state = _FakeHostKV()
    layer = _make_layer(state, stage_tokens=16384)
    (
        q,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        _,
        metadata,
        new_kv,
    ) = _make_batch([0, 6, 2048], [260096, 4096])
    layer._host_kv_new = new_kv

    layer._host_kv_forward_local(
        q, indices, table, requests, positions, lengths, output, gate, metadata=metadata
    )

    assert state.sync_calls == 1
    assert len(recorded["direct"]) == 1
    assert recorded["direct"][0]["rows"] == 6
    assert recorded["direct"][0]["requests"] == [0] * 6
    assert recorded["direct"][0]["table_shape"] == (2, 8)

    # Prefill request staged alone (4096 <= 16384 -> single-pass, no windows!)
    assert len(state.stage_plan_calls) == 1
    assert state.stage_plan_calls[0]["lengths"] == [4096]
    assert state.stage_plan_calls[0]["host_lengths"] == [4096]
    assert state.stage_plan_calls[0]["query_lens"] == [2042]
    assert state.window_plan_calls == []
    assert len(recorded["run_rows"]) == 1
    assert recorded["run_rows"][0] == {
        "rows": 2042,
        "table_shape": (1, 8),
        "requests_all_zero": True,
        "lengths": [4096],
        "has_lse": False,
    }
    assert state.write_staged_calls == [
        {"rows": 2042, "first_slot": 6, "last_slot": 2047}
    ]
    assert state.warm_hot_calls == [{"table_shape": (1, 8), "lengths": [4096]}]
    assert bool((output[:6] == 1.0).all())
    assert bool((output[6:] == 2.0).all())
    assert layer._host_kv_new is None

    # Second QSA layer in the same step reuses cached host_inputs and plan.
    layer._host_kv_new = new_kv
    layer._host_kv_forward_local(
        q, indices, table, requests, positions, lengths, output, gate, metadata=metadata
    )
    assert state.sync_calls == 1
    assert len(state.stage_plan_calls) == 1


def test_mixed_decode_260k_and_long_prefill_windows_only_prefill_history(monkeypatch):
    recorded = _patch_ops(monkeypatch)
    state = _FakeHostKV()
    layer = _make_layer(state, stage_tokens=16384)
    window_calls = []

    def fake_windowed(
        windows,
        query,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        workspace,
        lse=None,
    ):
        window_calls.append(
            {
                "num_windows": len(windows),
                "rows": query.shape[0],
                "table_shape": tuple(table.shape),
                "lengths": lengths.tolist(),
                "requests_all_zero": bool((requests == 0).all()),
            }
        )
        output.fill_(3.0)

    monkeypatch.setattr(layer, "_windowed_rows", fake_windowed)
    q, indices, table, requests, positions, lengths, output, gate, _, metadata, _ = (
        _make_batch([0, 6, 2048], [260096, 65536])
    )
    layer._host_kv_forward_local(
        q, indices, table, requests, positions, lengths, output, gate, metadata=metadata
    )

    assert len(recorded["direct"]) == 1
    assert recorded["direct"][0]["rows"] == 6
    assert state.window_plan_calls == [
        {"table_shape": (1, 8), "lengths": [65536], "host_lengths": [65536]}
    ]
    assert window_calls == [
        {
            "num_windows": 4,
            "rows": 2042,
            "table_shape": (1, 8),
            "lengths": [65536],
            "requests_all_zero": True,
        }
    ]
    assert bool((output[:6] == 1.0).all())
    assert bool((output[6:] == 3.0).all())


def test_pure_multi_prefill_stays_combined_for_shared_prefix_dedup(monkeypatch):
    recorded = _patch_ops(monkeypatch)
    state = _FakeHostKV()
    layer = _make_layer(state, stage_tokens=16384)
    q, indices, table, requests, positions, lengths, output, gate, _, metadata, _ = (
        _make_batch([0, 1024, 2048], [4096, 4096])
    )
    layer._host_kv_forward_local(
        q, indices, table, requests, positions, lengths, output, gate, metadata=metadata
    )

    assert recorded["direct"] == []
    assert len(state.stage_plan_calls) == 1
    assert state.stage_plan_calls[0]["table_shape"] == (2, 8)
    assert state.stage_plan_calls[0]["lengths"] == [4096, 4096]
    assert recorded["run_rows"][0]["rows"] == 2048
    assert bool((output == 2.0).all())


def test_mixed_batch_under_dcp2_splits_and_preserves_lse_without_write_staged(
    monkeypatch,
):
    recorded = _patch_ops(monkeypatch)
    state = _FakeHostKV()
    layer = _make_layer(state, stage_tokens=16384, dcp_sharded=True)
    (
        q,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        lse,
        metadata,
        new_kv,
    ) = _make_batch([0, 4, 1028], [130048, 2048], with_lse=True)
    layer._host_kv_new = new_kv

    layer._host_kv_forward_local(
        q,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        None,
        metadata=metadata,
        lse=lse,
    )

    assert recorded["direct"][0]["has_lse"] is True
    assert recorded["run_rows"][0]["has_lse"] is True
    assert state.stage_plan_calls[0]["query_lens"] is None
    assert state.write_staged_calls == []
    assert bool((output[:4] == 1.0).all())
    assert bool((output[4:] == 2.0).all())
    assert lse is not None
    assert bool((lse[:4] == 1.0).all())
    assert bool((lse[4:] == 2.0).all())


def test_mixed_batch_empty_long_request_falls_back_to_direct(monkeypatch):
    recorded = _patch_ops(monkeypatch)
    state = _FakeHostKV()
    layer = _make_layer(state, stage_tokens=16384)
    q, indices, table, requests, positions, lengths, output, gate, _, metadata, _ = (
        _make_batch([0, 6, 1030], [260096, 0])
    )
    layer._host_kv_forward_local(
        q, indices, table, requests, positions, lengths, output, gate, metadata=metadata
    )

    assert recorded["direct"][0]["rows"] == 6
    assert sum(d["rows"] for d in recorded["direct"][1:]) == 1024
    assert bool((output == 1.0).all())


def test_padded_qsl_skips_mixed_split(monkeypatch):
    recorded = _patch_ops(monkeypatch)
    state = _FakeHostKV()
    layer = _make_layer(state, stage_tokens=16384)
    q, indices, table, requests, positions, lengths, output, gate, _, metadata, _ = (
        _make_batch([0, 6, 1030], [4096, 4096])
    )
    metadata._qsa_query_start_loc_cpu = torch.tensor([0, 6, 1024], dtype=torch.int32)
    layer._host_kv_forward_local(
        q, indices, table, requests, positions, lengths, output, gate, metadata=metadata
    )

    assert recorded["direct"] == []
    assert state.stage_plan_calls[0]["table_shape"] == (2, 8)
    assert state.stage_plan_calls[0]["query_lens"] is None
    assert np.array_equal(output.numpy(), np.full_like(output.numpy(), 2.0))


def test_mixed_batch_deferred_write_flushes_short_and_windowed(monkeypatch):
    _patch_ops(monkeypatch)
    monkeypatch.setattr(
        qsa_mod,
        "_PREFETCH",
        {
            "stream": None,
            "free": [None, None],
            "pending": {},
            "d2h_stream": "fake_stream",
        },
    )
    # Case 1: short decode + single-pass prefill (<= 16K) -> short flushed via
    # write(), long persisted via write_staged() + cache_and_persist_staged_pages().
    state = _FakeHostKV()
    layer = _make_layer(state, stage_tokens=16384)
    (
        q,
        indices,
        table,
        requests,
        positions,
        lengths,
        output,
        gate,
        _,
        metadata,
        new_kv,
    ) = _make_batch([0, 6, 2048], [260096, 4096])
    layer._host_kv_new = new_kv
    layer._host_kv_write_deferred = True
    layer._host_kv_forward_local(
        q, indices, table, requests, positions, lengths, output, gate, metadata=metadata
    )
    assert state.write_calls == [{"rows": 6, "first_slot": 0, "last_slot": 5}]
    assert state.write_staged_calls == [
        {"rows": 2042, "first_slot": 6, "last_slot": 2047}
    ]
    assert state.persist_calls == 1
    assert state.clear_cache_calls == 0
    assert layer._host_kv_write_deferred is False

    # Case 2: short decode + windowed prefill (> 16K) -> both flushed via write(),
    # and clear_gpu_page_cache() called before windowed prefill (#1624 invariant).
    state2 = _FakeHostKV()
    layer2 = _make_layer(state2, stage_tokens=16384)
    monkeypatch.setattr(layer2, "_windowed_rows", lambda *a, **kw: None)
    (
        q2,
        idx2,
        tab2,
        req2,
        pos2,
        len2,
        out2,
        gate2,
        _,
        meta2,
        nkv2,
    ) = _make_batch([0, 6, 2048], [260096, 65536])
    layer2._host_kv_new = nkv2
    layer2._host_kv_write_deferred = True
    layer2._host_kv_forward_local(
        q2, idx2, tab2, req2, pos2, len2, out2, gate2, metadata=meta2
    )
    assert state2.write_calls == [
        {"rows": 6, "first_slot": 0, "last_slot": 5},
        {"rows": 2042, "first_slot": 6, "last_slot": 2047},
    ]
    assert state2.clear_cache_calls == 1
    assert layer2._host_kv_write_deferred is False

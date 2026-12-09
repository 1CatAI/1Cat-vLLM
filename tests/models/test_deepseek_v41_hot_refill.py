# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session-prefix hits past the packed-KV hot ring (1Cat #1341).

Readers take hot slot ``c % hot_rows`` as row ``c`` for every ``c`` in
``(newest - hot_rows, newest]``. The previous request wrote rows past the hit
(its answer and up to 4 rejected drafts); once the ring has wrapped, those sit
in the slots of rows about ``hot_rows`` back. After ``refill_hot(cached)``
every slot a reader can take as current must hold the host row it stands for.
"""

import ast
import types
from pathlib import Path

import pytest
import torch

from vllm.models.deepseek_v41.kv_store import C_ROW, V41PackedKV
from vllm.models.deepseek_v41.model import DeepseekV41Model
from vllm.v1.core import kv_cache_manager
from vllm.v1.core.kv_cache_manager import KVCacheManager

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "vllm" / "models" / "deepseek_v41" / "attention_ops.py"
# Ratio-4 and ratio-128 KV source layers, as in the V4.1-Flash config.
SOURCES = {2: 4, 8: 128, 14: 4, 20: 4}
DRAFTS = 4  # 5 draft tokens: rejected drafts reach processed + 4
WIDTH = 3


def _store(hot_positions, prompt, answer):
    """A store after a request of prompt + answer tokens plus rejected drafts."""
    st = types.SimpleNamespace(
        sources=SOURCES,
        hot_rows={s: max(1, hot_positions // r) for s, r in SOURCES.items()},
    )
    written = prompt + answer + DRAFTS
    st.host = {
        s: torch.zeros(written // r + 1, WIDTH, dtype=torch.int32)
        for s, r in SOURCES.items()
    }
    st.hot = {s: torch.zeros(st.hot_rows[s], WIDTH, dtype=torch.int32) for s in SOURCES}
    for s, r in SOURCES.items():
        for row in range(written // r):
            value = torch.tensor([row, 1, 7], dtype=torch.int32)
            st.hot[s][row % st.hot_rows[s]] = value
            st.host[s][row] = value
    return st


def _stale_slots(st, cached, prompt, answer):
    """Mark the rows past the hit, then count slots that disagree with host."""
    written = prompt + answer + DRAFTS
    for s, r in SOURCES.items():
        for row in range(cached // r, written // r):
            st.hot[s][row % st.hot_rows[s]][1] = 99


def _mismatched(st, cached):
    bad = 0
    for s, r in SOURCES.items():
        hi = cached // r - 1
        rows = st.hot_rows[s]
        for c in range(max(0, hi - rows + 1), hi + 1):
            bad += not torch.equal(st.hot[s][c % rows], st.host[s][c])
    return bad


@pytest.mark.parametrize(
    ("prompt", "answer", "hot_positions"),
    [
        (40000, 64, 32768),
        (39560, 64, 32768),  # the prompt length reported in #1341
        (250000, 64, 32768),
        (500000, 64, 32768),
        (37000, 1, 32768),
        (100, 64, 64),
        (2000, 300, 1024),
        (30000, 12000, 32768),  # long answer wraps even before the hit wraps
        (0, 8, 64),
    ],
)
def test_refill_restores_every_current_slot(prompt, answer, hot_positions):
    st = _store(hot_positions, prompt, answer)
    _stale_slots(st, prompt, prompt, answer)
    copied = V41PackedKV.refill_hot(st, prompt)
    assert _mismatched(st, prompt) == 0
    # Exactly the rows a reader can take as current are copied.
    want = sum(
        min(st.hot_rows[s], prompt // r) for s, r in SOURCES.items() if prompt // r > 0
    )
    assert copied == want


def test_without_refill_the_wrapped_ring_is_stale():
    # The check above can fail: past the ring, the old rows are read as current.
    st = _store(32768, 40000, 64)
    _stale_slots(st, 40000, 40000, 64)
    assert _mismatched(st, 40000) > 0


def test_below_the_ring_the_hot_slots_are_unchanged():
    # Before the ring wraps, the slots are already right; a refill may copy
    # (the ratio-128 ring is short) but must not change any slot.
    st = _store(32768, 20000, 64)
    _stale_slots(st, 20000, 20000, 64)
    before = {s: t.clone() for s, t in st.hot.items()}
    V41PackedKV.refill_hot(st, 20000)
    assert _mismatched(st, 20000) == 0
    for s in SOURCES:
        assert torch.equal(st.hot[s], before[s])


class _Store:
    def __init__(self):
        self.refills = []

    def refill_hot(self, cached):
        self.refills.append(cached)
        return 0


def _model(store):
    vocab = 16
    return types.SimpleNamespace(
        hash_state=types.SimpleNamespace(
            history=torch.zeros(4, dtype=torch.long),
            token_map=torch.arange(vocab, dtype=torch.int32),
            metadata=torch.zeros(3, dtype=torch.int32),
        ),
        layers=[],
        _v41_shared=types.SimpleNamespace(store=store),
        _v41_hot_refill_logged=False,
    )


def test_restore_prefix_refills_the_hot_ring():
    store = _Store()
    model = _model(store)
    DeepseekV41Model.restore_prefix(model, 6, [1, 2, 3, 4, 5, 6, 7])
    assert store.refills == [6]
    assert model.hash_state.history.tolist() == [4, 5, 6, 6]


def test_restore_prefix_without_packed_kv():
    model = _model(None)
    DeepseekV41Model.restore_prefix(model, 4, [1, 2, 3, 4, 5])
    assert model.hash_state.history.tolist() == [2, 3, 4, 4]


@pytest.mark.parametrize("drafts", [0, 1, 5, 8, 129, 256])
def test_session_rewind_reserves_the_configured_rejected_draft_span(drafts):
    manager = object.__new__(KVCacheManager)
    manager.num_speculative_tokens = drafts
    tokens = list(range(300))
    manager._v41_last = (tokens, 200)
    manager._v41_high = 200
    request = types.SimpleNamespace(all_token_ids=tokens)
    reach = max(0, 128 - max(0, drafts - 1))
    earliest = 200 - reach // 2 * 2
    assert manager._v41_session_hit(request, earliest)
    assert not manager._v41_session_hit(request, earliest - 2)
    assert not manager._v41_session_hit(request, earliest + 1)
    assert not manager._v41_session_hit(request, 202)
    request.all_token_ids = [-1, *tokens[1:]]
    assert not manager._v41_session_hit(request, earliest)


# Window ring rows (VLLM_V41_WINDOW_RING_ROWS): a ring holds the 128 window
# rows and, beyond them, the rows a session hit may resume behind. Slot
# p % rows holds position p, so a row is gone once position p + rows is written.


def _ring_rows(setting):
    """attention_ops' WINDOW_RING for a setting (the module needs Triton)."""
    body = ast.parse(OPS.read_text()).body
    at = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) == "WINDOW_RING"
    )
    namespace = {"envs": types.SimpleNamespace(VLLM_V41_WINDOW_RING_ROWS=setting)}
    exec(compile(ast.Module(body[at : at + 2], []), str(OPS), "exec"), namespace)
    return namespace["WINDOW_RING"]


@pytest.mark.parametrize("setting", ["256", "512", "4096"])
def test_ring_rows_follow_the_setting(setting):
    assert _ring_rows(setting) == int(setting)


@pytest.mark.parametrize("setting", ["0", "128", "255", "257", "384", "4095", "-256"])
def test_ring_rows_must_be_a_power_of_two_of_at_least_256(setting):
    with pytest.raises(ValueError, match="VLLM_V41_WINDOW_RING_ROWS=" + setting):
        _ring_rows(setting)


def test_ring_rows_setting_is_registered_and_sizes_rings_and_reach():
    envs = (ROOT / "vllm" / "envs.py").read_text()
    assert '    VLLM_V41_WINDOW_RING_ROWS: str = "256"\n' in envs
    assert 'lambda: os.getenv("VLLM_V41_WINDOW_RING_ROWS", "256")' in envs
    start = envs.index("ignored_factors: set[str] = {")
    ignored = envs[start : envs.index("}", start)]
    assert '        "VLLM_V41_WINDOW_RING_ROWS",\n' in ignored
    # The worker sizes the rings and the scheduler its reach from one setting.
    assert "WINDOW_RING = int(envs.VLLM_V41_WINDOW_RING_ROWS)\n" in OPS.read_text()
    scheduler = Path(kv_cache_manager.__file__).read_text()
    assert "_V41_RING_REACH = int(envs.VLLM_V41_WINDOW_RING_ROWS) - 128\n" in scheduler
    assert kv_cache_manager._V41_RING_REACH == 128  # 256 rows, as before


def _session(monkeypatch, drafts=0, rows=256):
    """A manager on the ring route with session hits on; no block pool."""
    monkeypatch.setattr(kv_cache_manager, "_V41_SESSION_PREFIX", True)
    monkeypatch.setattr(kv_cache_manager, "_V41_PAGED_PREFIX", False)
    monkeypatch.setattr(kv_cache_manager, "_V41_RING_REACH", rows - 128)
    manager = object.__new__(KVCacheManager)
    manager.num_speculative_tokens = drafts
    manager.enable_caching = True
    manager.log_stats = False
    manager.partial_cache = None
    manager._decode_ckpt_blocks = {}
    manager.empty_kv_cache_blocks = object()
    manager.coordinator = types.SimpleNamespace(
        shared_prefix_boundary=0,
        find_longest_cache_hit=lambda hashes, limit: (((),), hashes),
        single_type_managers=[types.SimpleNamespace(num_cached_block={})],
        free=lambda request_id: None,
    )
    return manager


def _request(name, tokens, hit):
    """A request whose block-hash lookup finds `hit` cached tokens."""
    return types.SimpleNamespace(
        request_id=name,
        all_token_ids=tokens,
        num_tokens=len(tokens),
        block_hashes=hit,  # _session's coordinator returns it as the hit
        skip_reading_prefix_cache=False,
        num_computed_tokens=0,
        num_in_flight_tokens=0,
        is_finished=lambda: True,
    )


def _run(manager, name, tokens, hit, end):
    """Look a request up and free it with `end` tokens computed.

    Returns the hit it was admitted with (0: it starts from position 0).
    """
    request = _request(name, tokens, hit)
    admitted = manager.get_computed_blocks(request)[1]
    request.num_computed_tokens = end
    manager.free(request)
    return admitted


@pytest.mark.parametrize("drafts", [0, 1, 5])
def test_session_rewind_reaches_further_with_larger_rings(monkeypatch, drafts):
    # 4096 rows: 3968 behind the committed token, less the rejected drafts.
    manager = _session(monkeypatch, drafts, rows=4096)
    tokens = list(range(9000))
    assert _run(manager, "a", tokens, 0, 8000) == 0
    request = types.SimpleNamespace(all_token_ids=tokens)
    reach = 3968 - max(0, drafts - 1)
    earliest = 8000 - reach // 2 * 2
    assert manager._v41_session_hit(request, earliest)
    assert not manager._v41_session_hit(request, earliest - 2)
    assert not manager._v41_session_hit(request, earliest + 1)
    assert not manager._v41_session_hit(request, 8002)
    assert _run(manager, "b", tokens, earliest, 8500) == earliest


def test_session_hit_stays_clear_of_rows_an_earlier_request_left(monkeypatch):
    # A ends at 1104. B resumes at 992 and ends at 1040: A's rows 1040..1103
    # stay in the rings, in the slots of rows 784..847. A hit at 912 is inside
    # B's own reach (1040 - 128), but its window rows 785..911 include them.
    manager = _session(monkeypatch)
    a = list(range(1200))
    b = a[:992] + [-1] * 208
    assert _run(manager, "a", a, 0, 1104) == 0
    assert _run(manager, "b", b, 992, 1040) == 992
    assert manager._v41_high == 1104
    c = types.SimpleNamespace(all_token_ids=b)
    assert not manager._v41_session_hit(c, 912)
    assert not manager._v41_session_hit(c, 974)
    assert manager._v41_session_hit(c, 976)  # 1104 - 128: rows 849..975
    assert not manager._v41_session_hit(c, 977)  # odd
    assert manager._v41_session_hit(c, 1040)
    # The refused hit is not handed out; a request that continues from B's
    # end is admitted and raises the mark.
    assert manager.get_computed_blocks(_request("c", b, 912))[1] == 0
    assert _run(manager, "d", b[:1040] + [-2] * 400, 1040, 1300) == 1040
    assert manager._v41_high == 1300
    assert not manager._v41_resumed


def test_a_request_from_position_zero_restarts_the_mark(monkeypatch):
    # It rewrites every row it later needs, so only its own end counts.
    manager = _session(monkeypatch)
    assert _run(manager, "a", list(range(1200)), 0, 1104) == 0
    d = [-1] * 1200
    assert _run(manager, "d", d, 992, 480) == 0  # another prompt: refused
    assert manager._v41_high == 480
    assert _run(manager, "e", d, 352, 600) == 352  # 480 - 128
    assert manager._v41_high == 600


def test_a_request_that_never_ran_does_not_lower_the_mark(monkeypatch):
    manager = _session(monkeypatch)
    a = list(range(1200))
    assert _run(manager, "a", a, 0, 1104) == 0
    assert _run(manager, "x", a, 1040, 0) == 1040  # admitted, aborted waiting
    assert manager._v41_high == 1104
    assert not manager._v41_resumed
    assert _run(manager, "y", [-1] * 64, 0, 0) == 0  # no hit, aborted waiting
    assert manager._v41_high == 1104


def test_the_last_lookup_of_a_request_decides_whether_it_resumed(monkeypatch):
    manager = _session(monkeypatch)
    a = list(range(1200))
    assert _run(manager, "a", a, 0, 1104) == 0
    late = _request("late", a, 1040)
    assert manager.get_computed_blocks(late)[1] == 1040  # admitted; it waits
    assert _run(manager, "w", [-1] * 300, 0, 200) == 0  # another one runs first
    assert manager.get_computed_blocks(late)[1] == 0  # now it starts from 0
    late.num_computed_tokens = 150
    manager.free(late)
    assert manager._v41_high == 150


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_reader_uses_restored_hot_bytes_and_unchanged_cold_bytes():
    generator = torch.Generator().manual_seed(1341)
    host = torch.randint(
        0, 256, (64, C_ROW), dtype=torch.uint8, generator=generator
    ).cuda()
    store = types.SimpleNamespace(
        sources={2: 4},
        hot_rows={2: 8},
        host={2: host},
        hot={2: torch.full((8, C_ROW), 99, dtype=torch.uint8, device="cuda")},
        selected=torch.empty((1, 512, C_ROW), dtype=torch.uint8, device="cuda"),
    )
    topk = torch.full((1, 512), -1, dtype=torch.int32, device="cuda")
    topk[0, :5] = torch.tensor([13, 15, 17, 0, 6], device="cuda")
    positions = torch.tensor([71], dtype=torch.int64, device="cuda")
    V41PackedKV.fill_selected(store, 2, topk, positions)
    assert not torch.equal(store.selected[0, 0], host[13])
    assert V41PackedKV.refill_hot(store, 72) == 8
    V41PackedKV.fill_selected(store, 2, topk, positions)
    torch.testing.assert_close(
        store.selected[0, :5], host[[13, 15, 17, 0, 6]], rtol=0, atol=0
    )
    assert torch.count_nonzero(store.selected[0, 5:]) == 0

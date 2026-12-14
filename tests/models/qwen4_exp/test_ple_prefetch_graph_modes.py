# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graph modes of the SM70 Layer-0/Layer-1 async PLE prefetch.

The start op forks a pinned-host gather onto an auxiliary stream and the
finish op, behind Layer 0, joins it. Layer 0's attention is a graph-splitting
op, so a PIECEWISE forward captures the two ops in different CUDA graphs: the
first capture would end with unjoined work (cudaErrorStreamCaptureUnjoined).
The prefetch is therefore declined in a PIECEWISE forward and kept in eager
forwards and in FULL graphs, which are captured around the whole forward with
NONE (V2 runner) or FULL in the forward context.

A declined prefetch takes the synchronous lookup. Its n-gram IDs depend on
the request layout, which a PIECEWISE graph is not keyed by, so they are
computed by the splitting op qwen4_exp_compute_ple_ngram_ids and only handed
to the finish op. That op skips its work while the prefetch of the same
forward is pending, and only then.

Coverage on CPU: the mode decision, the start op's decline, which forward may
consume a prefetch (including flags left by an earlier forward), the ID op,
the finish op's two paths and the layer forward's wiring. On CUDA: the three
ops captured as a PIECEWISE forward (two graphs around an eager ID op) and as
one graph, replayed with changed IDs. Not covered here: the compiled backbone
of the served model and its real graph partition.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.models.qwen4_exp.nvidia import ple_layer as ple

LAYER = "layers.1.ple"
ROWS, DIM, HEADS = 4096, 160, 16
ONE_GRAPH_MODES = [CUDAGraphMode.NONE, CUDAGraphMode.FULL]
ALL_MODES = [*ONE_GRAPH_MODES, CUDAGraphMode.PIECEWISE]


class _Reached(Exception):
    """A step behind the decision under test ran."""


def _unexpected(*_args, **_kwargs):
    raise AssertionError("must not be reached")


def _forward(monkeypatch, layer, mode):
    """Install the forward context the ops see and return it."""
    context = SimpleNamespace(
        no_compile_layers={LAYER: layer}, cudagraph_runtime_mode=mode
    )
    monkeypatch.setattr(ple, "get_forward_context", lambda: context)
    return context


class _Lookup:
    """The layer's n-gram embedding: records the synchronous lookups."""

    def __init__(self, tp_size: int = 1):
        self.ngram_embedding = SimpleNamespace(tp_size=tp_size)
        self.id_requests: list[tuple] = []
        self.lookups: list[tuple] = []
        self.ids = torch.arange(3 * HEADS).reshape(3, HEADS)
        self.rows = torch.full((3, 4), 7.0)

    def compute_ngram_ids(self, *args):
        self.id_requests.append(args)
        return self.ids

    def __call__(self, *args, **kwargs):
        self.lookups.append((args, kwargs))
        return self.rows


class _Stream:
    def __init__(self):
        self.waited: list[object] = []

    def wait_event(self, event):
        self.waited.append(event)


def _layer(lookup=None) -> SimpleNamespace:
    return SimpleNamespace(
        _sm70_hcx_diagnostics=False, ple_embedding=lookup or _Lookup()
    )


def _prefetched(layer, owner) -> dict:
    """Mark a prefetch as started by the forward ``owner``."""
    state = {
        "active": True,
        "owner": owner,
        "ev_done": object(),
        "buf": torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4),
    }
    layer._sm70_ple_prefetch_state = state
    return state


@pytest.mark.parametrize(
    ("mode", "splits"),
    [
        (CUDAGraphMode.NONE, False),
        (CUDAGraphMode.FULL, False),
        (CUDAGraphMode.PIECEWISE, True),
    ],
)
def test_only_a_piecewise_forward_splits_the_prefetch_across_graphs(mode, splits):
    context = SimpleNamespace(cudagraph_runtime_mode=mode)
    assert ple._ple_prefetch_splits_across_graphs(context) is splits


def test_splitting_ops_keep_the_ids_eager_and_capture_the_prefetch_ops():
    # The decision above rests on this: the ID op runs between the graphs of
    # a PIECEWISE forward, the start and finish ops are captured in them.
    splitting_ops = CompilationConfig._attention_ops
    assert "vllm::qwen4_exp_compute_ple_ngram_ids" in splitting_ops
    assert "vllm::qwen4_exp_ple_prefetch_start" not in splitting_ops
    assert "vllm::qwen4_exp_ple_prefetch_finish" not in splitting_ops


class _DeviceIds:
    """Token ids as the start op reads them before it touches the device."""

    is_cuda = True

    def __init__(self, tokens: int):
        self.shape = (tokens,)

    def reshape(self, *_shape):
        return self

    def new_empty(self, shape, dtype):
        return torch.empty(shape, dtype=dtype)


def test_start_declines_in_a_piecewise_forward(monkeypatch):
    # Everything behind the mode decision would raise.
    monkeypatch.setattr(ple, "is_offload_process", _unexpected)
    monkeypatch.setattr(ple, "_ensure_ple_prefetch_state", _unexpected)
    layer = SimpleNamespace()
    earlier_forward = SimpleNamespace()
    state = _prefetched(layer, earlier_forward)
    _forward(monkeypatch, layer, CUDAGraphMode.PIECEWISE)

    for tokens in (1, 5, 25, ple._PLE_PREFETCH_MAX_TOKENS):
        state["active"] = True
        token = ple.qwen4_exp_ple_prefetch_start(_DeviceIds(tokens), None, None, LAYER)
        assert token.shape == (1,) and token.dtype == torch.uint8
        # Nothing was forked, and the earlier flag is gone.
        assert state["active"] is False and state["owner"] is None


@pytest.mark.parametrize("mode", ONE_GRAPH_MODES)
def test_start_goes_on_to_its_admission_outside_piecewise(monkeypatch, mode):
    def reached():
        raise _Reached

    monkeypatch.setattr(ple, "is_offload_process", reached)
    layer = SimpleNamespace()
    state = _prefetched(layer, SimpleNamespace())
    _forward(monkeypatch, layer, mode)

    with pytest.raises(_Reached):
        ple.qwen4_exp_ple_prefetch_start(_DeviceIds(5), None, None, LAYER)
    # The flag of the earlier forward is cleared before anything else.
    assert state["active"] is False and state["owner"] is None


@pytest.mark.parametrize("mode", ONE_GRAPH_MODES)
def test_pending_is_the_prefetch_of_the_current_forward(monkeypatch, mode):
    layer = SimpleNamespace()
    assert ple._ple_prefetch_pending(layer) is None
    context = _forward(monkeypatch, layer, mode)
    state = _prefetched(layer, context)

    assert ple._ple_prefetch_pending(layer) is state
    # Asking does not consume it.
    assert ple._ple_prefetch_pending(layer) is state
    assert state["active"] is True

    state["active"] = False
    assert ple._ple_prefetch_pending(layer) is None


def _stale_states(layer) -> dict[str, dict]:
    """Prefetch flags that do not belong to the current forward."""
    return {
        "another forward": _prefetched(layer, SimpleNamespace()),
        "no owner": _prefetched(layer, None),
    }


@pytest.mark.parametrize("mode", ALL_MODES)
def test_a_flag_left_by_another_forward_is_dropped(monkeypatch, mode):
    layer = SimpleNamespace()
    _forward(monkeypatch, layer, mode)
    for name, state in _stale_states(layer).items():
        layer._sm70_ple_prefetch_state = state
        assert ple._ple_prefetch_pending(layer) is None, name
        assert state["active"] is False and state["owner"] is None, name


def test_a_piecewise_forward_has_no_pending_prefetch(monkeypatch):
    # The start op never sets the flag there; if one shows up it is not used.
    layer = SimpleNamespace()
    context = _forward(monkeypatch, layer, CUDAGraphMode.PIECEWISE)
    state = _prefetched(layer, context)
    assert ple._ple_prefetch_pending(layer) is None
    assert state["active"] is False and state["owner"] is None


def _run_id_op() -> torch.Tensor:
    output = torch.full((3, HEADS), -1, dtype=torch.long)
    ple.qwen4_exp_compute_ple_ngram_ids(
        torch.zeros(3, dtype=torch.long),
        torch.tensor([0, 3]),
        torch.zeros((1, 2), dtype=torch.long),
        output,
        LAYER,
    )
    return output


@pytest.mark.parametrize("mode", ONE_GRAPH_MODES)
def test_id_op_does_nothing_while_this_forwards_prefetch_is_pending(monkeypatch, mode):
    lookup = _Lookup()
    layer = _layer(lookup)
    context = _forward(monkeypatch, layer, mode)
    state = _prefetched(layer, context)

    output = _run_id_op()

    assert lookup.id_requests == []
    assert torch.equal(output, torch.full_like(output, -1))
    # The finish op still finds the prefetch.
    assert ple._ple_prefetch_pending(layer) is state


@pytest.mark.parametrize("mode", ALL_MODES)
def test_id_op_computes_without_a_pending_prefetch(monkeypatch, mode):
    lookup = _Lookup()
    layer = _layer(lookup)
    context = _forward(monkeypatch, layer, mode)

    # No prefetch state at all, as for every layer but Layer 1.
    assert torch.equal(_run_id_op(), lookup.ids)
    stale = _stale_states(layer)
    if mode == CUDAGraphMode.PIECEWISE:
        # On a PIECEWISE replay the start op's body does not run to clear it.
        stale["this forward, piecewise"] = _prefetched(layer, context)
    for name, state in stale.items():
        layer._sm70_ple_prefetch_state = state
        assert torch.equal(_run_id_op(), lookup.ids), name
        assert state["active"] is False, name
    assert len(lookup.id_requests) == 1 + len(stale)


def _run_finish(layer, ngram_ids):
    hidden = torch.zeros(3, 8)
    input_ids = torch.zeros(3, dtype=torch.long)
    query_start_loc = torch.tensor([0, 3])
    ngram_context = torch.zeros((1, 2), dtype=torch.long)
    result = ple.qwen4_exp_ple_prefetch_finish(
        torch.empty(1, dtype=torch.uint8),
        hidden,
        input_ids,
        query_start_loc,
        ngram_context,
        ngram_ids,
        LAYER,
        4,
    )
    return result, (hidden, input_ids, query_start_loc, ngram_context)


@pytest.mark.parametrize("mode", ONE_GRAPH_MODES)
@pytest.mark.parametrize("tp_size", [1, 2])
def test_finish_joins_the_prefetch_of_its_own_forward(monkeypatch, mode, tp_size):
    lookup = _Lookup(tp_size)
    layer = _layer(lookup)
    context = _forward(monkeypatch, layer, mode)
    state = _prefetched(layer, context)
    stream = _Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: stream)
    reduced = []

    def all_reduce(rows):
        reduced.append(rows)
        return rows + 100

    monkeypatch.setattr(ple, "tensor_model_parallel_all_reduce", all_reduce)

    result, _ = _run_finish(layer, torch.full((3, HEADS), -1, dtype=torch.long))

    assert stream.waited == [state["ev_done"]]
    assert lookup.lookups == []
    expected = state["buf"][:3]
    if tp_size > 1:
        assert len(reduced) == 1 and torch.equal(reduced[0], expected)
        expected = expected + 100
    assert torch.equal(result, expected)
    # Consumed once: a second finish would take the synchronous lookup.
    assert state["active"] is False and state["owner"] is None
    assert ple._ple_prefetch_pending(layer) is None


@pytest.mark.parametrize("mode", ALL_MODES)
def test_finish_looks_up_the_given_ids_without_a_pending_prefetch(monkeypatch, mode):
    lookup = _Lookup()
    layer = _layer(lookup)
    context = _forward(monkeypatch, layer, mode)
    # A stale flag must not make the op touch a stream or the prefetch buffer.
    monkeypatch.setattr(torch.cuda, "current_stream", _unexpected)
    monkeypatch.setattr(ple, "tensor_model_parallel_all_reduce", _unexpected)
    ngram_ids = torch.arange(3 * HEADS).reshape(3, HEADS)

    stale = {"no state": None, **_stale_states(layer)}
    if mode == CUDAGraphMode.PIECEWISE:
        stale["this forward, piecewise"] = _prefetched(layer, context)
    for name, state in stale.items():
        if state is None:
            del layer._sm70_ple_prefetch_state
        else:
            state["buf"] = None
            layer._sm70_ple_prefetch_state = state
        lookup.lookups.clear()

        result, inputs = _run_finish(layer, ngram_ids)

        assert result is lookup.rows, name
        ((args, kwargs),) = lookup.lookups
        assert len(args) == 4 and all(a is b for a, b in zip(args, inputs)), name
        # The IDs come from the splitting op, not from a second computation.
        assert list(kwargs) == ["ngram_ids"] and kwargs["ngram_ids"] is ngram_ids
        assert lookup.id_requests == [], name
        if state is not None:
            assert state["active"] is False, name


def test_finish_fake_takes_the_arguments_of_the_op():
    real = inspect.signature(ple.qwen4_exp_ple_prefetch_finish)
    fake = inspect.signature(ple.qwen4_exp_ple_prefetch_finish_fake)
    assert list(real.parameters) == list(fake.parameters)
    names = list(real.parameters)
    assert names.index("ngram_ids") == names.index("ngram_context") + 1


def test_lookup_gathers_the_ids_it_is_given(monkeypatch):
    module = ple.Qwen4ExpNGramEmbedding.__new__(ple.Qwen4ExpNGramEmbedding)
    nn.Module.__init__(module)
    module.layer_name = LAYER
    module.ngram_heads = HEADS
    module.ngram_embedding = nn.Embedding(64, 4)
    # Neither ID path may run: not the offload worker's, not the splitting op.
    monkeypatch.setattr(ple, "is_offload_process", _unexpected)
    module.compute_ngram_ids = _unexpected
    monkeypatch.setattr(
        ple, "get_forward_context", lambda: SimpleNamespace(no_compile_layers={})
    )
    ngram_ids = torch.randint(0, 64, (3, HEADS))

    with torch.no_grad():
        rows = module(
            torch.zeros(3, 8),
            torch.zeros(3, dtype=torch.long),
            torch.tensor([0, 3]),
            torch.zeros((1, 2), dtype=torch.long),
            ngram_ids=ngram_ids,
        )
        expected = module.ngram_embedding(ngram_ids).flatten(-2)

    assert rows.shape == (3, HEADS * 4)
    assert torch.equal(rows, expected)


def test_layer_forward_hands_the_splitting_ops_ids_to_finish(monkeypatch):
    calls = []

    def id_op(*args):
        calls.append(("ids", args))

    def finish(*args):
        calls.append(("finish", args))
        return torch.zeros(3, HEADS * DIM)

    def after_the_lookup(*_args):
        raise _Reached

    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_compute_ple_ngram_ids", id_op)
    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_ple_prefetch_finish", finish)
    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_ple_kv_gate_norm", after_the_lookup)
    layer = SimpleNamespace(
        _sm70_hcx_diagnostics=False,
        prefix=LAYER,
        ple_embedding=SimpleNamespace(embedding_dim=HEADS * DIM, ngram_heads=HEADS),
    )
    hidden = torch.zeros(3, 8)
    input_ids = torch.zeros(3, dtype=torch.long)
    query_start_loc = torch.tensor([0, 3])
    ngram_context = torch.zeros((1, 2), dtype=torch.long)
    token = torch.empty(1, dtype=torch.uint8)

    with pytest.raises(_Reached):
        ple.Qwen4ExpPLELayer.forward(
            layer,  # type: ignore[arg-type]
            hidden,
            input_ids,
            query_start_loc,
            ngram_context,
            prefetch_token=token,
        )

    (id_name, id_args), (finish_name, finish_args) = calls
    assert (id_name, finish_name) == ("ids", "finish")
    ids, id_qsl, id_context, ngram_ids, id_layer = id_args
    assert torch.equal(ids, input_ids)
    assert id_qsl is query_start_loc and id_context is ngram_context
    assert id_layer == LAYER
    assert ngram_ids.shape == (3, HEADS) and ngram_ids.dtype == torch.long
    assert finish_args[0] is token and finish_args[1] is hidden
    assert finish_args[3] is query_start_loc and finish_args[4] is ngram_context
    # The tensor the splitting op filled is the one the finish op gathers.
    assert finish_args[5] is ngram_ids
    assert finish_args[6:] == (LAYER, HEADS * DIM)


class _DeviceLookup:
    """The layer's n-gram embedding on CUDA: IDs from a tensor the test
    rewrites, rows through the table's own synchronous raw gather."""

    _is_cpu_offloaded = False
    ngram_heads = HEADS
    embedding_dim = HEADS * DIM

    def __init__(self, table, request_ids: torch.Tensor):
        self.ngram_embedding = table
        self.request_ids = request_ids
        self.id_requests = 0
        self.lookups = 0

    def compute_ngram_ids(self, *_args):
        self.id_requests += 1
        return self.request_ids

    def __call__(self, *_args, ngram_ids: torch.Tensor):
        self.lookups += 1
        rows = torch.empty(
            (ngram_ids.numel(), DIM), dtype=torch.float16, device=ngram_ids.device
        )
        ple.qwen4_exp_ple_pinned_gather_raw(
            ngram_ids.reshape(-1), rows, self.ngram_embedding.layer_name, True, DIM
        )
        return rows.view(ngram_ids.shape[0], HEADS * DIM)


def _device_forward(monkeypatch, mode, tokens: int):
    """A raw FP16 table in pinned host memory behind a Layer-1 PLE stand-in."""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    torch.manual_seed(0)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    host = torch.randn(ROWS, DIM, dtype=torch.float32).to(torch.float16).pin_memory()
    view = get_accelerator_view_from_cpu_tensor(host)
    table = ple.Qwen4ExpPinnedHostEmbedding.__new__(ple.Qwen4ExpPinnedHostEmbedding)
    nn.Module.__init__(table)
    table._is_fp8_storage = False
    table.weight_scale = None
    table._meta_weight_dtype = table._output_dtype = torch.float16
    table.embedding_dim = DIM
    table.layer_name = LAYER + ".ple_embedding.ngram_embedding"
    table.tp_size = 1
    table._device_rows, table._host_rows, table._disk_rows = 0, ROWS, 0
    table._accelerator_weight_ptrs = {device.index: view.data_ptr()}

    request_ids = torch.randint(0, ROWS, (tokens, HEADS), device=device)
    lookup = _DeviceLookup(table, request_ids)
    layer = _layer(lookup)
    context = _forward(monkeypatch, layer, mode)
    context.no_compile_layers[table.layer_name] = table
    # The admission is SM70 only; the Triton gather runs on any CUDA device.
    monkeypatch.setattr(
        ple.current_platform, "is_device_capability", lambda *_a, **_k: True
    )
    inputs = (
        torch.zeros(tokens, dtype=torch.int64, device=device),
        torch.tensor([0, tokens], dtype=torch.int32, device=device),
        torch.zeros((1, 2), dtype=torch.int64, device=device),
    )
    hidden = torch.zeros((tokens, 8), dtype=torch.float16, device=device)
    # Build the gather kernel outside any capture.
    lookup(ngram_ids=request_ids)
    torch.accelerator.synchronize()
    lookup.lookups = 0

    def stored(ids: torch.Tensor) -> torch.Tensor:
        rows = host.to(device).index_select(0, ids.reshape(-1))
        return rows.view(tokens, HEADS * DIM)

    # ``view`` keeps the pinned table mapped for the caller.
    return layer, lookup, inputs, hidden, stored, view


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [5, 25])
def test_piecewise_graphs_end_joined_and_follow_the_request_ids(monkeypatch, tokens):
    layer, lookup, inputs, hidden, stored, _view = _device_forward(
        monkeypatch, CUDAGraphMode.PIECEWISE, tokens
    )
    ngram_ids = torch.empty((tokens, HEADS), dtype=torch.long, device=hidden.device)

    # The graph in front of Layer 0. Its capture ends before the finish op
    # runs, so it must not hold forked work.
    before_layer0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(before_layer0):
        token = ple.qwen4_exp_ple_prefetch_start(*inputs, LAYER)
        carried = hidden + 1
    state = getattr(layer, "_sm70_ple_prefetch_state", None)
    assert state is None or state["active"] is False

    def run_id_op():
        ple.qwen4_exp_compute_ple_ngram_ids(*inputs, ngram_ids, LAYER)

    # The splitting op runs eagerly, then the graph holding the finish op.
    run_id_op()
    behind_layer0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(behind_layer0):
        rows = ple.qwen4_exp_ple_prefetch_finish(
            token, carried, *inputs, ngram_ids, LAYER, HEADS * DIM
        )
    assert lookup.lookups == 1

    def replay():
        before_layer0.replay()
        run_id_op()
        behind_layer0.replay()
        torch.accelerator.synchronize()

    replay()
    assert torch.equal(rows, stored(lookup.request_ids))
    # Another request layout under the same token count: the captured graph
    # gathers what the eager ID op wrote for it.
    lookup.request_ids.copy_(torch.randint_like(lookup.request_ids, ROWS))
    replay()
    assert torch.equal(rows, stored(lookup.request_ids))
    assert lookup.lookups == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ONE_GRAPH_MODES)
@pytest.mark.parametrize("tokens", [5, 25])
def test_one_graph_around_the_forward_keeps_the_prefetch(monkeypatch, mode, tokens):
    layer, lookup, inputs, hidden, stored, _view = _device_forward(
        monkeypatch, mode, tokens
    )
    ngram_ids = torch.empty((tokens, HEADS), dtype=torch.long, device=hidden.device)

    def forward() -> torch.Tensor:
        lookup.id_requests = lookup.lookups = 0
        token = ple.qwen4_exp_ple_prefetch_start(*inputs, LAYER)
        assert layer._sm70_ple_prefetch_state["active"], "the prefetch declined"
        carried = hidden + 1
        ple.qwen4_exp_compute_ple_ngram_ids(*inputs, ngram_ids, LAYER)
        rows = ple.qwen4_exp_ple_prefetch_finish(
            token, carried, *inputs, ngram_ids, LAYER, HEADS * DIM
        )
        # The rows came from the auxiliary stream: one ID computation, by
        # the start op, and no synchronous lookup.
        assert (lookup.id_requests, lookup.lookups) == (1, 0)
        assert layer._sm70_ple_prefetch_state["active"] is False
        return rows

    # Eager first, as the runner warms up before it captures.
    eager_rows = forward()
    torch.accelerator.synchronize()
    assert torch.equal(eager_rows, stored(lookup.request_ids))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows = forward()

    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(rows, stored(lookup.request_ids))
    lookup.request_ids.copy_(torch.randint_like(lookup.request_ids, ROWS))
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(rows, stored(lookup.request_ids))

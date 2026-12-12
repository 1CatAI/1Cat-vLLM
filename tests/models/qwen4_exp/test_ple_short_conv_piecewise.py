# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The PLE short-conv op of a step that runs in PIECEWISE CUDA graphs.

A PIECEWISE graph is captured from a forward without attention metadata and
replays the kernels that forward launched. Only splitting ops run their Python
on every step, with the step's metadata. The PLE convolution reads and commits
per-request state, so the op the layer's default path calls has to be one.
"""

import dataclasses
import inspect
import operator
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.fx as fx
from torch import nn

import vllm.models.qwen4_exp.nvidia.ple_layer as ple_module
from vllm.compilation.backends import SplitItem, split_graph
from vllm.config.compilation import CompilationConfig, CompilationMode, PassConfig
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata

PREFIX = "model.layers.1.ple"
CONV_OP = "qwen4_exp_ple_short_conv_add_inplace"
HIDDEN = 16
KERNEL = 4
DILATION = 3
STATE_LEN = (KERNEL - 1) * DILATION
NUM_SPEC = 4
SLOTS = 6

# lengths: prompt rows of each request in the step. padded: the capture size
# the step replays. slots: each request's state block (0 is the null block).
# captured_wrong_row: the first prefill row that is already wrong when the op
# is inside a captured segment; None where only the state commit is lost.
CASES: dict[str, dict[str, Any]] = {
    "fresh_exact_size": dict(
        lengths=[10],
        padded=10,
        slots=[2],
        has_initial=[False],
        captured_wrong_row=None,
    ),
    "fresh_padded": dict(
        lengths=[6],
        padded=10,
        slots=[2],
        has_initial=[False],
        captured_wrong_row=None,
    ),
    # The second request's first row would read the first request's last rows.
    "three_fresh_requests": dict(
        lengths=[6, 7, 8],
        padded=25,
        slots=[4, 1, 3],
        has_initial=[False, False, False],
        captured_wrong_row=6,
    ),
    # A tail after a prefix-cache hit or an earlier chunk starts from the
    # committed history, not from zeros.
    "tail_with_state": dict(
        lengths=[8],
        padded=10,
        slots=[5],
        has_initial=[True],
        captured_wrong_row=0,
    ),
    "tail_next_to_fresh": dict(
        lengths=[4, 11],
        padded=15,
        slots=[1, 3],
        has_initial=[True, False],
        captured_wrong_row=0,
    ),
}


def _compilation_config(splitting_ops: list[str] | None = None) -> CompilationConfig:
    config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        splitting_ops=splitting_ops,
        use_inductor_graph_partition=True,
        pass_config=PassConfig(fuse_attn_quant=False),
    )
    config.set_splitting_ops_for_v1("naive")
    return config


def _default_splitting_ops() -> list[str]:
    splitting_ops = _compilation_config().splitting_ops
    assert splitting_ops is not None
    return splitting_ops


def _splitting_ops_without_the_conv_op() -> list[str]:
    return [op for op in _default_splitting_ops() if op != f"vllm::{CONV_OP}"]


def _partition(splitting_ops: list[str]) -> dict[str, SplitItem]:
    """Split the op sequence of the layer's default path as VllmBackend does."""
    gate_norm_op = torch.ops.vllm.qwen4_exp_ple_kv_gate_norm
    conv_op = getattr(torch.ops.vllm, CONV_OP)
    graph = fx.Graph()
    embeddings = graph.placeholder("embeddings")
    hidden_states = graph.placeholder("hidden_states")
    gate_norm = graph.call_function(
        gate_norm_op, (embeddings, hidden_states, PREFIX, False)
    )
    gated_value = graph.call_function(operator.getitem, (gate_norm, 0))
    normalized = graph.call_function(operator.getitem, (gate_norm, 1))
    graph.call_function(conv_op, (normalized, gated_value, PREFIX))
    graph.output(graph.call_function(operator.add, (hidden_states, gated_value)))
    _, items = split_graph(fx.GraphModule(nn.Module(), graph), splitting_ops)

    def item_of(target) -> SplitItem:
        (item,) = (
            item
            for item in items
            if any(node.target == target for node in item.graph.graph.nodes)
        )
        return item

    return {
        "gate_norm": item_of(gate_norm_op),
        "conv": item_of(conv_op),
        "residual": item_of(operator.add),
    }


def _layer(device: str, dtype: torch.dtype) -> Qwen4ExpPLELayer:
    generator = torch.Generator().manual_seed(0)
    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(layer)
    layer.prefix = PREFIX
    layer.conv_state_len = STATE_LEN
    layer.short_conv_dilation = DILATION
    layer.num_spec_tokens = NUM_SPEC
    layer.conv1d = nn.Conv1d(
        HIDDEN,
        HIDDEN,
        KERNEL,
        groups=HIDDEN,
        padding=STATE_LEN,
        dilation=DILATION,
        bias=False,
    )
    layer.conv1d.weight.data.copy_(torch.randn(HIDDEN, 1, KERNEL, generator=generator))
    layer.conv1d.requires_grad_(False).to(device=device, dtype=dtype)
    # One state block per slot: the base history, then the speculative columns.
    # Random contents, so a request without an initial state must ignore them.
    state = torch.randn(SLOTS, HIDDEN, STATE_LEN + NUM_SPEC, generator=generator)
    if not is_conv_state_dim_first():
        state = state.transpose(-1, -2)
    layer.kv_cache = (state.contiguous().to(device=device, dtype=dtype),)
    return layer


def _install(monkeypatch, device: str, dtype: torch.dtype):
    layer = _layer(device, dtype)
    context = SimpleNamespace(no_compile_layers={PREFIX: layer}, attn_metadata=None)
    monkeypatch.setattr(ple_module, "get_forward_context", lambda: context)
    return layer, context


def _metadata(**given) -> PleShortConvAttentionMetadata:
    required = {
        field.name: None
        for field in dataclasses.fields(PleShortConvAttentionMetadata)
        if field.default is dataclasses.MISSING
        and field.default_factory is dataclasses.MISSING
    }
    return PleShortConvAttentionMetadata(**{**required, **given})


def _prefill_metadata(case: dict, device: str) -> PleShortConvAttentionMetadata:
    lengths = case["lengths"]
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0).int().to(device)
    return _metadata(
        num_prefills=len(lengths),
        num_prefill_tokens=sum(lengths),
        num_decodes=0,
        num_decode_tokens=0,
        num_reqs=len(lengths),
        # A PIECEWISE step keeps the unpadded counts and request layout.
        num_actual_tokens=sum(lengths),
        max_prefill_query_len=max(lengths),
        query_start_loc=starts,
        non_spec_query_start_loc=starts,
        state_indices_tensor=torch.tensor(
            case["slots"], dtype=torch.int32, device=device
        ),
        has_initial_states_p=torch.tensor(case["has_initial"], device=device),
    )


def _decode_metadata(slots: list[int], device: str) -> PleShortConvAttentionMetadata:
    starts = torch.arange(len(slots) + 1, dtype=torch.int32, device=device)
    return _metadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=len(slots),
        num_decode_tokens=len(slots),
        num_reqs=len(slots),
        num_actual_tokens=len(slots),
        query_start_loc=starts,
        non_spec_query_start_loc=starts,
        state_indices_tensor=torch.tensor(slots, dtype=torch.int32, device=device),
        has_initial_states_d=torch.ones(len(slots), dtype=torch.bool, device=device),
    )


def _rows(rows: int, seed: int, device: str, dtype: torch.dtype):
    generator = torch.Generator().manual_seed(seed)
    normalized = torch.randn(rows, HIDDEN, generator=generator)
    residual = torch.randn(rows, HIDDEN, generator=generator)
    return (
        normalized.to(device=device, dtype=dtype),
        residual.to(device=device, dtype=dtype),
    )


def _conv_add(context, metadata, normalized, residual) -> None:
    """Run the conv op; ``metadata`` None is the context of a capture."""
    context.attn_metadata = None if metadata is None else {PREFIX: metadata}
    if normalized.is_cuda:
        getattr(torch.ops.vllm, CONV_OP)(normalized, residual, PREFIX)
    else:
        # The op is registered under the platform's dispatch key (CUDA on a
        # GPU host), so CPU tensors go to its implementation directly.
        getattr(ple_module, CONV_OP)(normalized, residual, PREFIX)


def _eager_step(layer, context, metadata, normalized, residual):
    """The step without graphs: the real rows only, with the real metadata."""
    rows = metadata.num_actual_tokens
    output = residual[:rows].clone()
    _conv_add(context, metadata, normalized[:rows].clone(), output)
    return output, layer.kv_cache[0].clone()


def _piecewise_step(context, metadata, normalized, residual, splitting_ops) -> None:
    """The same step in PIECEWISE graphs, modelled without CUDA.

    A captured segment replays what its Python launched during capture, when
    the forward context held no metadata; running that Python again without
    metadata on the step's padded rows launches the same kernels. A splitting
    item runs its Python on every step, with the step's metadata.
    """
    outside_graphs = _partition(splitting_ops)["conv"].is_splitting_graph
    _conv_add(context, metadata if outside_graphs else None, normalized, residual)


def _changed_slots(state: torch.Tensor, initial: torch.Tensor) -> list[int]:
    return [
        slot for slot in range(SLOTS) if not torch.equal(state[slot], initial[slot])
    ]


def test_default_split_keeps_the_conv_op_out_of_captured_segments() -> None:
    items = _partition(_default_splitting_ops())
    conv_calls = [
        node for node in items["conv"].graph.graph.nodes if node.op == "call_function"
    ]

    assert items["conv"].is_splitting_graph
    assert len(conv_calls) == 1
    # The gather/gate/norm before it and the residual add after it are
    # compiled and captured as two segments around the op.
    assert not items["gate_norm"].is_splitting_graph
    assert not items["residual"].is_splitting_graph
    assert (
        items["gate_norm"].graph_id
        < items["conv"].graph_id
        < items["residual"].graph_id
    )

    # Without the entry all three are one captured segment.
    captured = _partition(_splitting_ops_without_the_conv_op())
    assert not captured["conv"].is_splitting_graph
    assert captured["gate_norm"] is captured["conv"] is captured["residual"]


def test_conv_op_split_is_default_and_part_of_the_compile_hash() -> None:
    op = f"vllm::{CONV_OP}"
    config = _compilation_config()
    without = [name for name in CompilationConfig._attention_ops if name != op]
    with patch.object(CompilationConfig, "_attention_ops", without):
        before = _compilation_config()

    assert config.splitting_ops is not None and before.splitting_ops is not None
    assert op in config.splitting_ops
    assert op not in before.splitting_ops
    # A changed partition must not reuse compiled artifacts of the old one.
    assert config.compute_hash() != before.compute_hash()
    assert config.splitting_ops_contain_attention()
    # A hand-written list without the op no longer counts as a piecewise
    # split of the attention ops.
    explicit = _compilation_config(_splitting_ops_without_the_conv_op())
    assert not explicit.splitting_ops_contain_attention()


def test_ops_that_reach_the_conv_state_are_accounted_for() -> None:
    reaching = {
        name
        for name, function in vars(ple_module).items()
        if inspect.isfunction(function)
        and function.__module__ == ple_module.__name__
        and name.startswith("qwen4_exp_")
        and "layer._short_conv(" in inspect.getsource(function)
    }
    splitting = {
        name for name in reaching if f"vllm::{name}" in CompilationConfig._attention_ops
    }

    assert f"torch.ops.vllm.{CONV_OP}(" in inspect.getsource(Qwen4ExpPLELayer.forward)
    assert splitting == {"qwen4_exp_ple_short_conv", CONV_OP}
    # Not splitting ops, and no PIECEWISE segment captures them: the first has
    # no caller, the second belongs to the sequence-parallel view, which is
    # only selected with cudagraph_runtime_mode NONE on 320 rows and more.
    # _short_conv refuses a capture without metadata, see the CUDA test below.
    assert reaching - splitting == {
        "qwen4_exp_ple_short_conv_result",
        "qwen4_exp_ple_short_conv_rows",
    }


@pytest.mark.parametrize("name", sorted(CASES))
def test_piecewise_prefill_leaves_the_eager_state(name, monkeypatch) -> None:
    case = CASES[name]
    layer, context = _install(monkeypatch, "cpu", torch.float32)
    metadata = _prefill_metadata(case, "cpu")
    normalized, residual = _rows(case["padded"], 1, "cpu", torch.float32)
    rows = sum(case["lengths"])
    initial = layer.kv_cache[0].clone()
    padding = residual[rows:].clone()

    expected, expected_state = _eager_step(
        layer, context, metadata, normalized, residual
    )
    layer.kv_cache[0].copy_(initial)
    # Capture: the dummy forwards carry no metadata and touch no state.
    _conv_add(context, None, normalized.clone(), residual.clone())
    assert torch.equal(layer.kv_cache[0], initial)

    _piecewise_step(context, metadata, normalized, residual, _default_splitting_ops())

    assert torch.equal(residual[:rows], expected)
    assert torch.equal(residual[rows:], padding)
    assert torch.equal(layer.kv_cache[0], expected_state)
    # Each request's own block was committed, and nothing else.
    assert _changed_slots(layer.kv_cache[0], initial) == sorted(case["slots"])


@pytest.mark.parametrize("name", sorted(CASES))
def test_decode_after_piecewise_prefill_matches_eager(name, monkeypatch) -> None:
    """The step after the prefill is the first one to read what it committed."""
    case = CASES[name]
    layer, context = _install(monkeypatch, "cpu", torch.float32)
    prefill = _prefill_metadata(case, "cpu")
    decode = _decode_metadata(case["slots"], "cpu")
    normalized, residual = _rows(case["padded"], 1, "cpu", torch.float32)
    next_rows, next_residual = _rows(len(case["slots"]), 2, "cpu", torch.float32)
    initial = layer.kv_cache[0].clone()

    _eager_step(layer, context, prefill, normalized, residual)
    expected, expected_state = _eager_step(
        layer, context, decode, next_rows, next_residual
    )
    layer.kv_cache[0].copy_(initial)

    _piecewise_step(context, prefill, normalized, residual, _default_splitting_ops())
    actual, state = _eager_step(layer, context, decode, next_rows, next_residual)

    assert torch.equal(actual, expected)
    assert torch.equal(state, expected_state)


@pytest.mark.parametrize("name", sorted(CASES))
def test_captured_conv_op_loses_the_state(name, monkeypatch) -> None:
    """What the split prevents: the no-metadata fallback replayed every step."""
    case = CASES[name]
    layer, context = _install(monkeypatch, "cpu", torch.float32)
    metadata = _prefill_metadata(case, "cpu")
    normalized, residual = _rows(case["padded"], 1, "cpu", torch.float32)
    rows = sum(case["lengths"])
    initial = layer.kv_cache[0].clone()

    expected, expected_state = _eager_step(
        layer, context, metadata, normalized, residual
    )
    layer.kv_cache[0].copy_(initial)

    _piecewise_step(
        context, metadata, normalized, residual, _splitting_ops_without_the_conv_op()
    )

    # Nothing is committed for the next step to read.
    assert torch.equal(layer.kv_cache[0], initial)
    assert not torch.equal(initial, expected_state)
    wrong_row = case["captured_wrong_row"]
    if wrong_row is None:
        # A lone fresh prompt convolves from zero history either way, so its
        # prefill rows, and with them the first generated token, still agree.
        torch.testing.assert_close(residual[:rows], expected, rtol=1e-4, atol=1e-5)
    else:
        # Rows of another request, or zeros instead of the committed history.
        assert not torch.allclose(
            residual[wrong_row], expected[wrong_row], rtol=1e-2, atol=1e-2
        )


def test_fallback_without_metadata_still_serves_profiling(monkeypatch) -> None:
    layer, context = _install(monkeypatch, "cpu", torch.float32)
    normalized, residual = _rows(10, 3, "cpu", torch.float32)
    expected = residual + layer._short_conv_fallback(normalized)
    initial = layer.kv_cache[0].clone()

    _conv_add(context, None, normalized, residual)

    assert torch.equal(residual, expected)
    assert torch.equal(layer.kv_cache[0], initial)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("name", sorted(CASES))
def test_conv_op_between_cuda_graphs_matches_eager(name, monkeypatch) -> None:
    case = CASES[name]
    layer, context = _install(monkeypatch, "cuda", torch.float16)
    metadata = _prefill_metadata(case, "cuda")
    rows = sum(case["lengths"])
    initial = layer.kv_cache[0].clone()
    # The step's persistent buffers; their contents change between replays.
    normalized_in, residual_in = _rows(case["padded"], 1, "cuda", torch.float16)
    hidden_in = torch.zeros_like(residual_in)

    # Capture the two segments around the op. The op runs between them, and
    # like every capture forward it has no metadata.
    before, after = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(before):
        normalized = normalized_in.clone()
        residual = residual_in.clone()
    _conv_add(context, None, normalized, residual)
    with torch.cuda.graph(after):
        output = hidden_in + residual
    assert torch.equal(layer.kv_cache[0], initial)

    for seed in (2, 3):
        step_normalized, step_residual = _rows(
            case["padded"], seed, "cuda", torch.float16
        )
        normalized_in.copy_(step_normalized)
        residual_in.copy_(step_residual)
        hidden_in.copy_(step_normalized.flip(0))
        layer.kv_cache[0].copy_(initial)
        expected, expected_state = _eager_step(
            layer, context, metadata, normalized_in, residual_in
        )
        layer.kv_cache[0].copy_(initial)

        before.replay()
        _conv_add(context, metadata, normalized, residual)
        after.replay()
        torch.accelerator.synchronize()

        assert torch.equal(output[:rows], hidden_in[:rows] + expected)
        assert torch.equal(output[rows:], hidden_in[rows:] + residual_in[rows:])
        assert torch.equal(layer.kv_cache[0], expected_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_capturing_the_conv_op_without_metadata_is_refused(monkeypatch) -> None:
    layer, context = _install(monkeypatch, "cuda", torch.float16)
    normalized_in, residual = _rows(10, 1, "cuda", torch.float16)
    initial = layer.kv_cache[0].clone()

    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="splitting_ops"), torch.cuda.graph(graph):
        normalized = normalized_in.clone()
        _conv_add(context, None, normalized, residual)

    assert torch.equal(layer.kv_cache[0], initial)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_capturing_the_conv_op_with_metadata_is_unchanged(monkeypatch) -> None:
    """A FULL graph carries metadata: the stateful path is captured as before."""
    layer, context = _install(monkeypatch, "cuda", torch.float16)
    metadata = _decode_metadata([2, 5], "cuda")
    normalized, residual_in = _rows(2, 1, "cuda", torch.float16)
    initial = layer.kv_cache[0].clone()
    expected, expected_state = _eager_step(
        layer, context, metadata, normalized, residual_in
    )
    layer.kv_cache[0].copy_(initial)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        residual = residual_in.clone()
        _conv_add(context, metadata, normalized, residual)
    layer.kv_cache[0].copy_(initial)
    graph.replay()
    torch.accelerator.synchronize()

    assert torch.equal(residual, expected)
    assert torch.equal(layer.kv_cache[0], expected_state)

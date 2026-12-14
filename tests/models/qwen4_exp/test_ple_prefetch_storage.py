# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Storage admission of the SM70 Layer-0/Layer-1 async PLE prefetch.

The prefetch gathers pinned-host rows on an auxiliary stream. It reads two
storages: E4M3 bytes with the global scale, and unquantized FP16 rows through
the synchronous lookup's own raw gather. Every other table declines, so the
synchronous lookup runs instead of a gather that would misread the rows.

Coverage on CPU: the storage classification, the layer gate, the placement
admission and the gather dispatch (kernels replaced by recorders). On CUDA:
the prefetched rows against the synchronous gather on a synthetic table, with
and without tensor-parallel masking. The CUDA graph modes of the prefetch
(declined in PIECEWISE graphs, captured in one graph) are in
test_ple_prefetch_graph_modes.py. Not covered here: the capture of the
auxiliary-stream gather into a decode CUDA graph of the served model.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.vocab_parallel_embedding import (
    get_masked_input_and_mask,
)
from vllm.models.qwen4_exp.nvidia import ple_layer as ple
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPinnedHostEmbedding

ROWS, DIM, HEADS = 4096, 160, 16


class _PackedLikeEmbedding(Qwen4ExpPinnedHostEmbedding):
    """A subclass that skips the parent constructor, as the packed GGUF table
    does: it carries neither the storage flag nor a scale attribute."""


def _table(
    storage: str, *, cls=Qwen4ExpPinnedHostEmbedding, **placement
) -> Qwen4ExpPinnedHostEmbedding:
    table = cls.__new__(cls)
    nn.Module.__init__(table)
    if storage == "fp8":
        table._is_fp8_storage = True
        table.weight_scale = nn.Parameter(
            torch.full((1,), 0.5, dtype=torch.float16), requires_grad=False
        )
        table._meta_weight_dtype = torch.float8_e4m3fn
        table._output_dtype = torch.float16
    elif storage == "packed":
        table._meta_weight_dtype = torch.uint8
        table._output_dtype = torch.float16
    else:
        dtype = getattr(torch, storage)
        table._is_fp8_storage = False
        table.weight_scale = None
        table._meta_weight_dtype = dtype
        table._output_dtype = dtype
    table.embedding_dim = DIM
    table.layer_name = "layers.1.ple.ple_embedding.ngram_embedding"
    table.tp_size = 1
    table._device_rows = placement.get("device_rows", 0)
    table._host_rows = placement.get("host_rows", ROWS)
    table._disk_rows = placement.get("disk_rows", 0)
    return table


def _layer(table) -> SimpleNamespace:
    ple_embedding = SimpleNamespace(
        ngram_embedding=table,
        embedding_dim=HEADS * DIM,
        ngram_heads=HEADS,
        _is_cpu_offloaded=False,
    )
    return SimpleNamespace(_sm70_hcx_diagnostics=False, ple_embedding=ple_embedding)


def _supports(table) -> bool:
    supports = ple.Qwen4ExpPLELayer._supports_sm70_ple_prefetch
    return supports(_layer(table))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("storage", "expected"),
    [
        ("float16", "raw"),
        ("fp8", "fp8"),
        # The prefetch buffer and its consumers are FP16.
        ("bfloat16", None),
        ("float32", None),
    ],
)
def test_prefetch_storage_names_the_gather_or_declines(storage, expected):
    table = _table(storage)
    assert ple._ple_prefetch_storage(table) == expected
    assert _supports(table) is (expected is not None)


def test_prefetch_declines_a_table_that_does_not_state_its_storage():
    # A missing scale must not be read as "unquantized": the packed table has
    # no scale either, and its rows are codebook bytes.
    packed = _table("packed", cls=_PackedLikeEmbedding)
    assert not hasattr(packed, "_is_fp8_storage")
    assert ple._ple_prefetch_storage(packed) is None
    assert ple._ple_prefetch_admission(packed) is None
    assert _supports(packed) is False
    assert ple._ple_prefetch_storage(SimpleNamespace(_is_fp8_storage=False)) is None
    assert ple._ple_prefetch_storage(None) is None


def test_prefetch_declines_contradictory_storage():
    scaled_raw = _table("float16")
    scaled_raw.weight_scale = nn.Parameter(torch.ones(1), requires_grad=False)
    assert ple._ple_prefetch_storage(scaled_raw) is None
    unscaled_fp8 = _table("fp8")
    unscaled_fp8.weight_scale = None
    assert ple._ple_prefetch_storage(unscaled_fp8) is None
    fp8_flag_on_fp16_rows = _table("fp8")
    fp8_flag_on_fp16_rows._meta_weight_dtype = torch.float16
    assert ple._ple_prefetch_storage(fp8_flag_on_fp16_rows) is None
    assert _supports(fp8_flag_on_fp16_rows) is False


@pytest.mark.parametrize("storage", ["float16", "fp8"])
def test_prefetch_admits_only_a_wholly_pinned_host_table(storage):
    assert ple._ple_prefetch_admission(_table(storage)) == (
        "raw" if storage == "float16" else "fp8"
    )
    for placement in (
        {"device_rows": 1},
        {"disk_rows": 1},
        {"device_rows": ROWS, "host_rows": 0},
        {"host_rows": 0},
    ):
        table = _table(storage, **placement)
        # The layer gate is static; the rows are checked when the op runs.
        assert _supports(table) is True
        assert ple._ple_prefetch_admission(table) is None, placement


def test_prefetch_admission_requires_fp16_output():
    table = _table("fp8")
    table._output_dtype = torch.float32
    assert ple._ple_prefetch_storage(table) == "fp8"
    assert ple._ple_prefetch_admission(table) is None


class _Kernel:
    """Stands in for a Triton kernel and records ``kernel[grid](...)``."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def test_prefetch_gathers_raw_rows_with_the_synchronous_raw_gather(monkeypatch):
    fp8_kernel = _Kernel()
    raw_calls = []
    monkeypatch.setattr(ple, "_gather_ple_fp8_from_pinned_kernel", fp8_kernel)
    monkeypatch.setattr(
        ple, "qwen4_exp_ple_pinned_gather_raw", lambda *args: raw_calls.append(args)
    )
    table = _table("float16")
    ids = torch.arange(2 * HEADS, dtype=torch.int64)
    out = torch.empty((ids.numel(), DIM), dtype=torch.float16)
    mask = torch.zeros(ids.numel(), dtype=torch.bool)

    masked = ple._ple_prefetch_gather_rows("raw", table, 4096, ids, mask, out)

    # The caller still has to zero the rows of other ranks.
    assert masked is False
    assert fp8_kernel.calls == []
    assert len(raw_calls) == 1
    got_ids, got_out, *rest = raw_calls[0]
    assert got_ids is ids and got_out is out
    assert rest == [table.layer_name, True, DIM]


def test_prefetch_gathers_fp8_rows_with_the_scale(monkeypatch):
    fp8_kernel = _Kernel()
    monkeypatch.setattr(ple, "_gather_ple_fp8_from_pinned_kernel", fp8_kernel)
    monkeypatch.setattr(ple, "triton", SimpleNamespace(next_power_of_2=lambda _n: 256))

    def unexpected(*_args):
        raise AssertionError("FP8 rows must not go through the raw gather")

    monkeypatch.setattr(ple, "qwen4_exp_ple_pinned_gather_raw", unexpected)
    # 160-wide rows are outside the native gather's widths on every build.
    table = _table("fp8")
    ids = torch.arange(HEADS, dtype=torch.int64)
    out = torch.empty((ids.numel(), DIM), dtype=torch.float16)

    masked = ple._ple_prefetch_gather_rows("fp8", table, 4096, ids, None, out)

    assert masked is False
    ((grid, args, kwargs),) = fp8_kernel.calls
    assert grid == (ids.numel(),)
    assert args[0] == 4096 and args[1] is ids and args[3] is out
    assert args[2] is table.weight_scale
    assert kwargs == {"embedding_dim": DIM, "BLOCK_D": 256, "num_warps": 4}


def test_prefetch_gather_refuses_unknown_storage(monkeypatch):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("no gather may run for unknown storage")

    monkeypatch.setattr(ple, "qwen4_exp_ple_pinned_gather_raw", unexpected)
    monkeypatch.setattr(ple, "_gather_ple_fp8_from_pinned_kernel", _Kernel())
    ids = torch.zeros(HEADS, dtype=torch.int64)
    out = torch.empty((HEADS, DIM), dtype=torch.float16)
    with pytest.raises(NotImplementedError, match="packed"):
        ple._ple_prefetch_gather_rows("packed", _table("float16"), 0, ids, None, out)
    assert ple._gather_ple_fp8_from_pinned_kernel.calls == []


def _fp8_bytes(rows: int, dim: int) -> torch.Tensor:
    # Every E4M3 byte except the two NaN encodings (0x7F, 0xFF).
    magnitude = torch.randint(0, 0x7F, (rows, dim), dtype=torch.uint8)
    sign = torch.randint(0, 2, (rows, dim), dtype=torch.uint8) << 7
    return magnitude | sign


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("storage", ["float16", "fp8"])
@pytest.mark.parametrize("tokens", [1, 5, ple._PLE_PREFETCH_MAX_TOKENS])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_prefetched_rows_equal_the_synchronous_gather(
    monkeypatch, storage, tokens, tp_size
):
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    torch.manual_seed(0)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    if storage == "fp8":
        host = _fp8_bytes(ROWS, DIM).pin_memory()
    else:
        host = torch.randn(ROWS, DIM, dtype=torch.float32).to(torch.float16)
        host = host.pin_memory()
    view = get_accelerator_view_from_cpu_tensor(host)

    table = _table(storage)
    if storage == "fp8":
        table.weight_scale = nn.Parameter(
            torch.full((1,), 0.5, dtype=torch.float16, device=device),
            requires_grad=False,
        )
    table._accelerator_weight_ptrs = {device.index: view.data_ptr()}
    table.tp_size = tp_size
    # With two ranks this one owns the first half of the id space; the ids of
    # the other rank read row 0 and are zeroed before the reduce.
    table.shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=ROWS,
        num_org_vocab_padding=0,
        added_vocab_start_index=tp_size * ROWS,
        added_vocab_end_index=tp_size * ROWS,
    )
    ngram_ids = torch.randint(0, tp_size * ROWS, (tokens, HEADS), device=device)
    layer = _layer(table)
    layer.ple_embedding.compute_ngram_ids = lambda *_args: ngram_ids
    # An eager forward: the prefetch is declined in PIECEWISE graphs only.
    context = SimpleNamespace(
        no_compile_layers={"layers.1.ple": layer, table.layer_name: table},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    monkeypatch.setattr(ple, "get_forward_context", lambda: context)
    # The admission is SM70 only; the Triton gathers run on any CUDA device.
    monkeypatch.setattr(
        ple.current_platform, "is_device_capability", lambda *_a, **_k: True
    )
    # One process stands in for the group: each row has exactly one owner, so
    # the reduce adds zeros to it.
    monkeypatch.setattr(ple, "tensor_model_parallel_all_reduce", lambda t: t.clone())

    input_ids = torch.zeros(tokens, dtype=torch.int64, device=device)
    query_start_loc = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    ngram_context = torch.zeros((1, 2), dtype=torch.int64, device=device)
    hidden = torch.empty((tokens, 8), dtype=torch.float16, device=device)

    token = ple.qwen4_exp_ple_prefetch_start(
        input_ids, query_start_loc, ngram_context, "layers.1.ple"
    )
    state = getattr(layer, "_sm70_ple_prefetch_state", None)
    assert state is not None and state["active"], "the prefetch declined"
    # The finish op joins the prefetch; the IDs of the synchronous lookup,
    # which the splitting op leaves unwritten then, are not read.
    unwritten_ids = torch.empty((tokens, HEADS), dtype=torch.int64, device=device)
    actual = ple.qwen4_exp_ple_prefetch_finish(
        token,
        hidden,
        input_ids,
        query_start_loc,
        ngram_context,
        unwritten_ids,
        "layers.1.ple",
        HEADS * DIM,
    )
    assert state["active"] is False

    # The synchronous lookup: mask, gather with the table's own op, zero.
    local_ids, other_rank = ngram_ids, None
    if tp_size > 1:
        local_ids, other_rank = get_masked_input_and_mask(
            ngram_ids, 0, ROWS, 0, tp_size * ROWS, tp_size * ROWS
        )
    flat_ids = local_ids.long().reshape(-1)
    expected = torch.empty((flat_ids.numel(), DIM), dtype=torch.float16, device=device)
    if storage == "fp8":
        ple.qwen4_exp_ple_pinned_gather(
            flat_ids, expected, table.weight_scale, table.layer_name, True, DIM
        )
    else:
        ple.qwen4_exp_ple_pinned_gather_raw(
            flat_ids, expected, table.layer_name, True, DIM
        )
    expected = expected.view(tokens, HEADS, DIM)
    if other_rank is not None:
        expected.masked_fill_(other_rank.unsqueeze(-1), 0)
    torch.accelerator.synchronize()

    assert actual.shape == (tokens, HEADS * DIM)
    assert actual.dtype == torch.float16
    assert torch.equal(actual, expected.reshape(tokens, HEADS * DIM))
    if storage == "float16":
        # And those are the stored rows themselves.
        stored = host.to(device).index_select(0, flat_ids).view(tokens, HEADS, DIM)
        if other_rank is not None:
            stored.masked_fill_(other_rank.unsqueeze(-1), 0)
        assert torch.equal(actual, stored.reshape(tokens, HEADS * DIM))

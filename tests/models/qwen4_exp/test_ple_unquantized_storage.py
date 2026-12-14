# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unquantized (BF16/FP16) PLE tables on the device and pinned-host tiers.

Coverage on CPU: which checkpoints get an unquantized table and at which
dtype, placement in bytes of that dtype, loading and looking up rows across
the device/host split (gathers replaced by indexing), shards that contradict
the metadata, the refusals of the FP8-only disk tier, and how a checkpoint is
recognised as unquantized at configuration time. On CUDA: the raw gather
kernel, and the whole table (load, lookup, CUDA graph replay) against the
stored rows. The async prefetch of such a table is covered in
test_ple_prefetch_storage.py, the resolved offload modes in
test_ple_offload_modes_unquantized.py.
"""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.vocab_parallel_embedding as embedding_module
import vllm.model_executor.models.runtime_defaults as model_defaults
import vllm.model_executor.parameter as parameter_module
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
)
from vllm.models.qwen4_exp.nvidia import ple_layer as ple

RAW_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
ROWS, DIM = 100, 4
# PLE id 2 is the PLE module of decoder layer 1.
TABLE = "layers.1.ple.ple_embedding.ngram_embedding"
# Checkpoint names of the decoder: multimodal and text-only.
DECODER_NAMES = ["model.language_model", "model"]


def _raw_table(element_size: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        _meta_weight_shape=(ROWS, DIM),
        _meta_weight_dtype=torch.float16,
        embedding_dim=DIM,
        _row_bytes=DIM * element_size,
        _is_fp8_storage=False,
    )


def test_unquantized_placement_counts_storage_bytes(monkeypatch):
    # An FP16 row is twice the bytes of an FP8 one; counting one byte per
    # element would put twice the requested budget into pinned host memory.
    monkeypatch.setattr(ple, "ple_host_budget_bytes", lambda: 200)
    monkeypatch.setattr(ple, "ple_cascade_configured", lambda: False)
    monkeypatch.setattr(ple, "get_current_vllm_config_or_none", lambda: None)
    placement = ple.Qwen4ExpPinnedHostEmbedding._plan_placement(
        _raw_table(), torch.device("cuda:0")
    )
    assert placement.host_rows == 200 // (DIM * 2)
    assert placement.disk_rows == 0


def test_unquantized_storage_rejects_the_disk_cascade(monkeypatch):
    monkeypatch.setattr(ple, "ple_cascade_configured", lambda: True)
    monkeypatch.setattr(ple, "get_current_vllm_config_or_none", lambda: None)
    with pytest.raises(NotImplementedError, match="device and pinned-host"):
        ple.Qwen4ExpPinnedHostEmbedding._plan_placement(
            _raw_table(), torch.device("cuda:0")
        )


def test_unquantized_storage_rejects_disk_only_placement(monkeypatch):
    monkeypatch.setattr(ple, "ple_cascade_configured", lambda: False)
    monkeypatch.setattr(
        ple,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(kernel_config=SimpleNamespace(ple_disk_only=True)),
    )
    with pytest.raises(NotImplementedError, match="ple_disk_only"):
        ple.Qwen4ExpPinnedHostEmbedding._plan_placement(
            _raw_table(), torch.device("cuda:0")
        )


def _single_rank(monkeypatch) -> None:
    monkeypatch.setattr(ple, "is_pin_memory_available", lambda: True)
    for module in (embedding_module, parameter_module):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)


def _ngram_layer(monkeypatch, declared, *, quant_config=None, dtype=torch.float16):
    """The n-gram layer as the model builds it on the pinned-host path."""
    _single_rank(monkeypatch)
    config = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=8,
        eos_token_id=2,
        vocab_size=64,
        split_ngram_parts=2,
        seed=None,
        ngram_vocab_size_base=11,
        make_ngram_vocab_size_divisible_by=8,
        ple_embedding_dtype=declared,
        ple_offload_embedding=True,
    )
    with set_current_vllm_config(VllmConfig()):
        return ple.Qwen4ExpNGramEmbedding(
            config,
            embedding_dim=64,
            ple_dense_layer_id=0,
            max_total_tokens=8,
            max_num_reqs=2,
            prefix="model.layers.1.ple.ple_embedding",
            layer_name="model.layers.1.ple",
            quant_config=quant_config,
            params_dtype=dtype,
        )


def _materialize_on_cpu(monkeypatch, table, host_rows: int) -> None:
    """Build the two halves of the table as CPU tensors."""

    def materialize() -> None:
        if table.ple_device_table is not None:
            return
        rows, dtype = table._meta_weight_shape[0], table._meta_weight_dtype
        table.ple_device_table = torch.empty(rows - host_rows, DIM, dtype=dtype)
        table.ple_host_storage = torch.empty(host_rows, DIM, dtype=dtype)
        table._device_rows, table._host_rows = rows - host_rows, host_rows

    monkeypatch.setattr(table, "materialize_tables", materialize)


def _shards(table, dtype: torch.dtype) -> tuple[torch.Tensor, list]:
    """Stored rows, and the two checkpoint tensors that hold them."""
    rows = torch.randn(table.org_vocab_size, DIM).to(dtype)
    first = (table.org_vocab_size + 1) // 2
    return rows, [
        ("ngram_embedding.shard_0.weight", rows[:first]),
        ("ngram_embedding.shard_1.weight", rows[first:]),
    ]


@pytest.mark.parametrize("dtype", RAW_DTYPES)
@pytest.mark.parametrize("declared", [None, "", "float16", "torch.bfloat16", "float32"])
def test_unquantized_table_is_held_at_the_model_dtype(monkeypatch, declared, dtype):
    table = _ngram_layer(monkeypatch, declared, dtype=dtype).ngram_embedding
    assert isinstance(table.quant_method, ple.Qwen4ExpPLERawEmbeddingMethod)
    assert table._meta_weight_dtype == table._output_dtype == dtype
    assert table.weight_scale is None
    assert table.embedding_dim == DIM
    # The host budget buys rows at the stored width, not one byte per element.
    monkeypatch.setattr(ple, "ple_host_budget_bytes", lambda: 5 * DIM * dtype.itemsize)
    monkeypatch.setattr(ple, "ple_cascade_configured", lambda: False)
    monkeypatch.setattr(ple, "get_current_vllm_config_or_none", lambda: None)
    assert table._plan_placement(torch.device("cuda:0")).host_rows == 5


@pytest.mark.parametrize("declared", ["int8", "float8_e5m2"])
def test_other_declared_ple_dtypes_are_refused(monkeypatch, declared):
    with pytest.raises(NotImplementedError, match=declared):
        _ngram_layer(monkeypatch, declared)


@pytest.mark.parametrize("host_rows", [0, 7, "all"])
@pytest.mark.parametrize("stored", RAW_DTYPES)
def test_unquantized_rows_load_and_look_up_as_stored(monkeypatch, stored, host_rows):
    layer = _ngram_layer(monkeypatch, "float16")
    table = layer.ngram_embedding
    if host_rows == "all":
        host_rows = table._meta_weight_shape[0]
    _materialize_on_cpu(monkeypatch, table, host_rows)
    rows, shards = _shards(table, stored)
    assert layer.load_weights(shards) == {"ngram_embedding.weight"}

    def gather_raw(ids, out, layer_name, use_host_table, embedding_dim):
        assert (layer_name, embedding_dim) == (table.layer_name, DIM)
        half = table.ple_host_storage if use_host_table else table.ple_device_table
        out.copy_(half[ids])

    def gather_fp8(*_args):
        raise AssertionError("unquantized rows must not go through the FP8 gather")

    ops = torch.ops.vllm
    monkeypatch.setattr(ops, "qwen4_exp_ple_pinned_gather_raw", gather_raw)
    monkeypatch.setattr(ops, "qwen4_exp_ple_pinned_gather", gather_fp8)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    table._accelerator_weight_ptrs = {0: 1}
    # Both ends of the table and both sides of the split at host_rows == 7.
    split = table._meta_weight_shape[0] - 7
    ids = torch.tensor([0, split - 1, split, 3, table.org_vocab_size - 1])
    ids = ids[ids < table.org_vocab_size]
    assert torch.equal(table.embedding_lookup(ids), rows[ids].to(torch.float16))
    # Rows from the offload worker are FP8 bytes and need the missing scale.
    with pytest.raises(RuntimeError, match="unquantized"):
        table.embedding_lookup(ids, remote_rows=torch.zeros(4, dtype=torch.uint8))


@pytest.mark.parametrize(
    ("fp8_metadata", "stored"),
    [
        (False, torch.float8_e4m3fn),
        (False, torch.float8_e5m2),
        (True, torch.float16),
    ],
)
def test_shards_that_contradict_the_metadata_are_refused(
    monkeypatch, fp8_metadata, stored
):
    # A copy would cast between the two storages without an error.
    quant_config = None
    if fp8_metadata:
        quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True, ignored_layers=["lm_head"]
        )
    layer = _ngram_layer(monkeypatch, "float16", quant_config=quant_config)
    table = layer.ngram_embedding
    assert table._is_fp8_storage is fp8_metadata
    _materialize_on_cpu(monkeypatch, table, 7)
    with pytest.raises(ValueError, match="its metadata selected a"):
        layer.load_weights(_shards(table, stored)[1])


def _cfg(ple_layer_ids, *, dtype=None, **text_config) -> SimpleNamespace:
    text = SimpleNamespace(ple_layer_ids=ple_layer_ids, **text_config)
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=dtype)
    )


def _modelopt_cfg(table_name: str) -> SimpleNamespace:
    # ModelOpt mixed precision declares the FP8 table by name instead of
    # setting ple_embedding_dtype.
    cfg = _cfg([2])
    cfg.quant_config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "ignore": ["lm_head"],
            "quantized_layers": {table_name: {"quant_algo": "FP8"}},
        }
    )
    return cfg


@pytest.mark.parametrize("decoder", DECODER_NAMES)
def test_modelopt_fp8_table_has_a_disk_tier(decoder):
    cfg = _modelopt_cfg(f"{decoder}.{TABLE}")
    assert model_defaults.unquantized_ple_storage(cfg) is None
    # A table declared for another layer does not cover this one.
    other = _modelopt_cfg(f"{decoder}.{TABLE.replace('layers.1', 'layers.2')}")
    assert model_defaults.unquantized_ple_storage(other) is not None


@pytest.mark.parametrize("decoder", DECODER_NAMES)
def test_fp8_checkpoint_may_leave_the_table_unquantized(decoder):
    cfg = _cfg([2])
    cfg.quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True, ignored_layers=["lm_head"]
    )
    assert model_defaults.unquantized_ple_storage(cfg) is None
    cfg.quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True, ignored_layers=[f"{decoder}.{TABLE}"]
    )
    assert model_defaults.unquantized_ple_storage(cfg) is not None


@pytest.mark.parametrize("declared", ["float16", "torch.bfloat16", "", None])
def test_unquantized_storage_is_described_by_declared_and_held_dtype(declared):
    cfg = _cfg([2], ple_embedding_dtype=declared, dtype=torch.float16)
    cfg.quant_config = None
    name = (declared or "").removeprefix("torch.")
    assert model_defaults.unquantized_ple_storage(cfg) == (
        f"ple_embedding_dtype={name!r}, held unquantized as float16"
    )
    cfg = _cfg([2], ple_embedding_dtype="float8_e4m3fn", dtype=torch.float16)
    cfg.quant_config = None
    assert model_defaults.unquantized_ple_storage(cfg) is None


@pytest.mark.parametrize("ple_layer_ids", [None, []])
def test_models_without_ple_layers_are_not_inspected(monkeypatch, ple_layer_ids):
    def unexpected(_cfg, **_kw):
        raise AssertionError("storage is only inspected for PLE models")

    monkeypatch.setattr(model_defaults, "ple_storage_format_rejection", unexpected)
    assert model_defaults.unquantized_ple_storage(_cfg(ple_layer_ids)) is None


def test_disk_cascade_admission_is_not_widened():
    # A ModelOpt table declared under the text-only name counts above, but not
    # for the cascade, which looks under one name as before.
    multimodal, text_only = (_modelopt_cfg(f"{d}.{TABLE}") for d in DECODER_NAMES)
    assert model_defaults.ple_storage_format_rejection(multimodal) is None
    assert "E4M3" in model_defaults.ple_storage_format_rejection(text_only)


@pytest.mark.parametrize("decoder", DECODER_NAMES)
def test_disk_cascade_rejects_a_table_an_fp8_checkpoint_leaves_out(decoder):
    # Admitted, the cascade would make the placement of the unquantized table
    # fail, whichever name the checkpoint gives the decoder.
    cfg = _cfg([2])
    cfg.quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True, ignored_layers=[f"{decoder}.{TABLE}"]
    )
    assert "E4M3" in model_defaults.ple_storage_format_rejection(cfg)


def test_ple_storage_rejection_keeps_the_partition_check_first(monkeypatch):
    # The offload modes read only the storage format; the cascade keeps the
    # pipeline-partition check ahead of it.
    import vllm.models.qwen4_exp.common.ple as common_ple

    cfg = _cfg([3, 7])
    cfg.parallel_config = SimpleNamespace(pipeline_parallel_size=2)
    monkeypatch.setattr(
        model_defaults, "ple_storage_format_rejection", lambda _c: "format"
    )

    def off_first_rank(_text, _pp):
        raise ValueError("PLE layers must sit on the first PP rank")

    monkeypatch.setattr(common_ple, "check_ple_layers_on_first_pp_rank", off_first_rank)
    assert model_defaults.ple_storage_rejection(cfg) == (
        "PLE layers must sit on the first PP rank"
    )
    monkeypatch.setattr(
        common_ple, "check_ple_layers_on_first_pp_rank", lambda _t, _p: None
    )
    assert model_defaults.ple_storage_rejection(cfg) == "format"


def test_layer_module_imports_without_triton():
    # Without Triton ``tl`` is a placeholder that has no element types, so the
    # module must not look them up while it is imported.
    script = (
        "import vllm.triton_utils as utils\n"
        "from vllm.triton_utils import importing\n"
        "utils.triton = importing.TritonPlaceholder()\n"
        "utils.tl = importing.TritonLanguagePlaceholder()\n"
        "import vllm.models.qwen4_exp.nvidia.ple_layer\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pinned_host", [False, True])
def test_raw_gather_kernel_returns_stored_rows(dtype, pinned_host):
    from vllm.triton_utils import tl
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    rows, dim = 4096, 160
    table = torch.randn(rows, dim, dtype=torch.float32).to(dtype)
    if pinned_host:
        table = table.pin_memory()
        source = get_accelerator_view_from_cpu_tensor(table)
    else:
        source = table.cuda()
    ids = torch.randint(0, rows, (513,), device="cuda", dtype=torch.int64)
    out = torch.empty((ids.numel(), dim), dtype=dtype, device="cuda")
    ple._gather_ple_raw_from_pinned_kernel[(ids.numel(),)](
        source.data_ptr(),
        ids,
        out,
        embedding_dim=dim,
        BLOCK_D=256,
        STORAGE_DTYPE=getattr(tl, ple._TRITON_STORAGE_DTYPES[dtype]),
        num_warps=4,
    )
    torch.accelerator.synchronize()
    expected = table.cuda().index_select(0, ids)
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("host_rows", [0, 4, 8])
@pytest.mark.parametrize("dtype", RAW_DTYPES)
def test_unquantized_table_serves_its_rows_across_the_split(
    monkeypatch, dtype, host_rows
):
    _single_rank(monkeypatch)
    rows, dim = 8, 24
    monkeypatch.setattr(
        ple, "ple_host_budget_bytes", lambda: host_rows * dim * dtype.itemsize
    )
    with set_current_vllm_config(VllmConfig()):
        table = ple.Qwen4ExpPinnedHostEmbedding(
            num_embeddings=rows,
            embedding_dim=dim,
            params_dtype=dtype,
            padding_size=8,
            prefix="model.layers.1.ple.ngram_embedding",
            quant_method=ple.Qwen4ExpPLERawEmbeddingMethod(),
        )
    context = SimpleNamespace(no_compile_layers={table.layer_name: table})
    monkeypatch.setattr(ple, "get_forward_context", lambda: context)

    def load(seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        stored = torch.randn(rows, dim, generator=generator).to(dtype)
        table.load_shard(stored, checkpoint_start=0, tp_start=0, tp_end=rows)
        table.prepare_accelerator_weight()
        return stored.cuda()

    stored = load(0)
    assert (table._device_rows, table._host_rows) == (rows - host_rows, host_rows)
    assert table.ple_host_storage.is_pinned() or host_rows == 0
    ids = torch.tensor([0, 3, 4, 7, 2], device="cuda")
    output = table.embedding_lookup(ids)
    assert output.dtype == dtype
    assert torch.equal(output, stored[ids])

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = table.embedding_lookup(ids)
    for seed in range(1, 4):
        # Reloaded rows land in the same memory, other ids in the same tensor.
        stored = load(seed)
        ids.copy_((ids + 1) % rows)
        graph.replay()
        assert torch.equal(captured, stored[ids])

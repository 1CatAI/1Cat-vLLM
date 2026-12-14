# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    _compressed_variant_buckets,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.dspark.block_drafter import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id


class _RecordingDraft:
    def __init__(self, layer_names):
        self._layer_names = layer_names
        self.slots = "unset"

    def get_draft_kv_cache_layer_names(self):
        return self._layer_names

    def precompute_and_store_context_kv(self, hidden, positions, slots):
        self.slots = slots

    def map_draft_to_target(self, ids):
        return ids + 100


def _speculator(model) -> DSparkSpeculator:
    speculator = object.__new__(DSparkSpeculator)
    speculator.model = model
    speculator.draft_logits = None
    return speculator


def test_context_slots_are_passed_per_cache_layer():
    model = _RecordingDraft(["layer.a", "layer.b"])
    speculator = _speculator(model)
    hidden, positions = torch.zeros(3, 4), torch.zeros(3, dtype=torch.int64)
    first, shared = torch.tensor([1, 2, 3]), torch.tensor([7, 8, 9])

    speculator._precompute_context_kv(hidden, positions, [first, None])
    assert model.slots == {"layer.a": first}

    speculator._precompute_context_kv(hidden, positions, shared)
    assert model.slots == {"layer.a": shared, "layer.b": shared}

    speculator._precompute_context_kv(hidden, positions, None)
    assert model.slots is None


def test_greedy_step_maps_the_draft_argmax_to_target_ids():
    speculator = _speculator(_RecordingDraft([]))
    logits = torch.tensor([[0.1, 0.9, 0.0], [0.7, 0.2, 0.1]])
    tokens = speculator._sample_step(
        logits, torch.zeros(2, dtype=torch.int32), torch.ones(2, dtype=torch.int64), 0
    )
    assert tokens.tolist() == [101, 100]


def test_dummy_batch_at_a_context_bound_keeps_query_offsets():
    buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu")
    )
    batch = InputBatch.make_dummy(2, 12, buffers, context_len=4096)
    assert batch.query_start_loc.tolist() == [0, 6, 12]
    assert batch.seq_lens.tolist() == [4096, 4096]
    assert batch.seq_lens_cpu_upper_bound.tolist() == [4096, 4096]
    assert batch.num_computed_tokens_np.tolist() == [4090, 4090]
    assert batch.capture_context_len == 4096

    plain = InputBatch.make_dummy(2, 12, buffers)
    assert plain.seq_lens.tolist() == [6, 6]
    assert plain.capture_context_len is None
    assert np.array_equal(plain.num_computed_tokens_np, np.zeros(2, dtype=np.int32))


def _manager_with_buckets(buckets):
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 6, 1, uniform_token_count=6)
    variants = tuple(
        BatchExecutionDescriptor(
            CUDAGraphMode.FULL, 6, 1, uniform_token_count=6, attention_context_bucket=b
        )
        for b in buckets
    )
    manager = object.__new__(ModelCudaGraphManager)
    manager._compressed_context_graphs = {desc: variants}
    manager._qsa_short_graphs = {}
    manager._long_attention_graphs = {}
    manager.graphs = {variant: SimpleNamespace() for variant in variants}
    return manager, desc, variants


def test_replay_selects_the_smallest_covering_context_bucket():
    manager, desc, (b2k, b4k, b16k) = _manager_with_buckets((2048, 4096, 16384))
    select = manager.select_attention_graph
    assert select(desc, torch.tensor([300], dtype=torch.int32)) == b2k
    assert select(desc, torch.tensor([2049], dtype=torch.int32)) == b4k
    assert select(desc, torch.tensor([16384], dtype=torch.int32)) == b16k
    # Beyond the largest bucket, or without a host bound: the full-length graph.
    assert select(desc, torch.tensor([16385], dtype=torch.int32)) == desc
    assert select(desc, torch.tensor([], dtype=torch.int32)) == desc


def test_replay_skips_buckets_that_were_not_captured():
    manager, desc, (b2k, b4k) = _manager_with_buckets((2048, 4096))
    del manager.graphs[b2k]
    assert manager.select_attention_graph(desc, torch.tensor([100])) == b4k


def _width_graph_manager(inkling2_drafter: bool):
    manager = object.__new__(ModelCudaGraphManager)
    manager.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark"),
        _is_inkling2_dspark=lambda: inkling2_drafter,
    )
    manager.decode_query_len = 4
    manager.decode_query_lens = (4,)
    manager.max_num_reqs = 1
    manager._capture_sizes = [1, 4]
    return manager


def test_narrower_width_graphs_only_for_the_drafter_that_narrows():
    # This speculator drafts at one width: no graphs for narrower verify shapes.
    fixed = _width_graph_manager(inkling2_drafter=False)
    fixed._add_dspark_width_graphs()
    assert fixed.decode_query_lens == (4,)
    assert fixed._capture_sizes == [1, 4]

    narrowing = _width_graph_manager(inkling2_drafter=True)
    narrowing._add_dspark_width_graphs()
    assert narrowing.decode_query_lens == (4, 1, 2, 3)
    assert narrowing._capture_sizes == [1, 2, 3, 4]


def _runner_with_override(override):
    runner = object.__new__(GPUModelRunner)
    runner.model = SimpleNamespace(get_mtp_target_hidden_states=lambda: override)
    return runner


def test_speculator_hidden_states_without_override_are_the_target_output():
    # A target that returns no buffer (DSpark drafters) must feed the plain
    # hidden states to the speculator, not fail on slicing None.
    hidden = torch.zeros(3, 4)
    assert _runner_with_override(None)._speculator_hidden_states(hidden) is hidden


def test_speculator_hidden_states_override_is_sliced_to_the_active_tokens():
    buffer = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    hidden = torch.zeros(3, 4)
    got = _runner_with_override(buffer)._speculator_hidden_states(hidden)
    assert torch.equal(got, buffer[:3])


def _variant_buckets(plan_buckets, max_model_len):
    from vllm.platforms.sm70 import graph_policy

    config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=max_model_len))
    original = graph_policy.resolve_graph_plan
    graph_policy.resolve_graph_plan = lambda cfg: SimpleNamespace(
        compressed_buckets=plan_buckets
    )
    try:
        return _compressed_variant_buckets(config)
    finally:
        graph_policy.resolve_graph_plan = original


def test_only_buckets_below_the_model_length_get_a_variant_graph():
    # The plan's last bucket is max_model_len itself: that graph is the plain
    # one. Explicit buckets above the length would only repeat it too.
    assert _variant_buckets((2048, 4096, 8192), 8192) == (2048, 4096)
    assert _variant_buckets((2048, 4096, 8192, 16384), 8192) == (2048, 4096)
    assert _variant_buckets((2048, 4096), 3000) == (2048,)
    assert _variant_buckets((8192,), 8192) == ()


def _v2_config(method, *, inkling2=False, parallel_drafting=False, pp=1):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=pp,
            enable_dbo=False,
        ),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.NONE,
            pass_config=SimpleNamespace(enable_sp=False),
        ),
        speculative_config=SimpleNamespace(
            method=method, parallel_drafting=parallel_drafting
        ),
        model_config=None,
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        ec_transfer_config=None,
        _is_inkling2_dspark=lambda: inkling2,
    )
    config._get_v2_model_runner_unsupported_features = lambda: (
        VllmConfig._get_v2_model_runner_unsupported_features(config)
    )
    config.reasoning_config = None
    return config


def _unsupported(method, **kwargs):
    return VllmConfig._get_v2_model_runner_unsupported_features(
        _v2_config(method, **kwargs)
    )


def test_model_runner_v2_admits_dspark_with_or_without_the_inkling_drafter():
    for inkling2 in (False, True):
        assert _unsupported("dspark", inkling2=inkling2, parallel_drafting=True) == []
    config = _v2_config("dspark", parallel_drafting=True)
    VllmConfig._validate_v2_model_runner(config)  # does not raise


def test_model_runner_v2_still_rejects_what_it_rejected_before():
    assert _unsupported("medusa") == ["speculative method 'medusa'"]
    assert _unsupported("eagle", parallel_drafting=True) == [
        "parallel drafting for speculative decoding"
    ]
    assert _unsupported("dflash", parallel_drafting=True) == []
    assert _unsupported("eagle3", pp=2) == ["EAGLE3 with pipeline parallelism"]
    assert _unsupported("ngram") == ["ngram/ngram_gpu speculative decoding"]
    with pytest.raises(ValueError, match="speculative method 'medusa'"):
        VllmConfig._validate_v2_model_runner(_v2_config("medusa"))


def test_init_speculator_picks_the_class_by_drafter(monkeypatch):
    import vllm.v1.worker.gpu.spec_decode.dspark as dspark

    class _Block:
        def __init__(self, config, device):
            self.kind = "block"

    class _Inkling:
        def __init__(self, config, device):
            self.kind = "inkling2"

    monkeypatch.setattr(dspark, "DSparkSpeculator", _Block)
    monkeypatch.setattr(dspark, "Inkling2DSparkSpeculator", _Inkling)
    for inkling2, kind in ((False, "block"), (True, "inkling2")):
        config = _v2_config("dspark", inkling2=inkling2)
        assert init_speculator(config, torch.device("cpu")).kind == kind


def test_dspark_target_layers_are_boundaries_after_the_zero_based_ids():
    hf_config = SimpleNamespace(dspark_target_layer_ids=[0, 5, 9])
    spec_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf_config)
    )
    assert get_eagle3_aux_layers_from_config(spec_config) == (1, 6, 10)


def test_dspark_noise_token_is_the_parallel_drafting_token():
    assert get_parallel_drafting_token_id(SimpleNamespace(dspark_noise_token_id=7)) == 7

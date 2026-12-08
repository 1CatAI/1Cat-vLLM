# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import AttentionConfig, CompilationConfig, CUDAGraphMode
from vllm.platforms.interface import DeviceCapability
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)


def test_exact_prefill_rows_preserve_decode_and_exact_graph_hits():
    manager = object.__new__(CudaGraphManager)
    manager._graphs_captured = True
    piecewise = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 48, None)
    decode = BatchExecutionDescriptor(CUDAGraphMode.FULL, 48, 6, 8)
    manager._candidates = [[decode, piecewise] for _ in range(49)]
    assert manager.dispatch(1, 36, None) is piecewise
    manager.requires_exact_prefill_rows = True
    for reqs, rows in ((1, 36), (3, 47)):
        assert manager.dispatch(reqs, rows, None) == BatchExecutionDescriptor(
            CUDAGraphMode.NONE, rows, reqs
        )
    assert manager.dispatch(3, 48, None) is piecewise
    assert manager.dispatch(5, 40, 8) is decode


def test_short_prefill_captures_preserve_decode_and_limit_mixed_padding():
    manager = object.__new__(CudaGraphManager)
    manager.requires_exact_prefill_rows = manager._compact_prefill_graphs = True
    manager._graphs_captured = True
    manager._capture_sizes = [8, 32, 48, 64, 128]
    manager._capture_descs = {}
    manager.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    manager.max_num_reqs = 8
    manager.decode_query_lens = (8,)
    manager.decode_query_len = 8
    manager._sm70_dflash2_tail_graphs = manager._adaptive_mtp_tail_graphs = False
    manager._init_candidates()
    for reqs, rows, expected in (
        (1, 36, 36),
        (1, 41, 41),
        (3, 40, 40),
        (3, 41, 48),
        (3, 123, 128),
    ):
        desc = manager.dispatch(reqs, rows, None)
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
        assert desc.num_tokens == expected
    assert manager.dispatch(1, 123, None).cg_mode == CUDAGraphMode.NONE
    assert manager.dispatch(3, 120, None).num_tokens == 120
    for rows, padded in ((77, 80), (84, 88), (86, 88)):
        desc = manager.dispatch(2, rows, None)
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE and desc.num_tokens == padded
        assert manager.dispatch(1, rows, None).cg_mode == CUDAGraphMode.NONE
    assert manager.dispatch(5, 40, 8).cg_mode == CUDAGraphMode.FULL
    assert len(set(manager._capture_descs[CUDAGraphMode.PIECEWISE])) == len(
        manager._capture_descs[CUDAGraphMode.PIECEWISE]
    )


def _make_config(max_num_seqs: int, verifier_sizes: list[int]):
    speculative_config = SimpleNamespace(
        method="mtp",
        num_speculative_state_tokens=lambda: 4,
    )
    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        cudagraph_capture_sizes=verifier_sizes.copy(),
        max_cudagraph_capture_size=max(verifier_sizes),
    )
    # The split switch is part of the engine's graph policy, not the environment.
    compilation_config.runtime.split_draft_graphs = True
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            data_parallel_size=1,
        ),
        compilation_config=compilation_config,
        attention_config=AttentionConfig(),
        speculative_config=speculative_config,
    )


@pytest.mark.parametrize("capability", [(7, 0), (7, 5)], ids=["volta", "turing"])
@pytest.mark.parametrize(
    ("max_num_seqs", "request_sizes", "verifier_sizes"),
    [
        (1, [1], [1, 2, 4, 5, 8, 9, 18]),
        (16, [1, 2, 4, 6, 8, 12, 16], [5, 10, 20, 30, 40, 60, 80]),
        (32, [1, 2, 4, 6, 8, 12, 16, 32], [5, 10, 20, 30, 40, 60, 80, 160]),
    ],
)
def test_split_managers_keep_exact_full_graph_shapes(
    monkeypatch,
    max_num_seqs: int,
    request_sizes: list[int],
    verifier_sizes: list[int],
    capability: tuple[int, int],
):
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.current_platform.is_cuda",
        lambda: True,
    )
    # The gate asks the worker's own device; answer for it only.
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.current_platform.get_device_capability",
        lambda device_id=0: DeviceCapability(*capability),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.torch.accelerator.current_device_index",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.current_platform.get_global_graph_pool",
        lambda: None,
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.get_pp_group",
        lambda: MagicMock(is_first_rank=True, is_last_rank=True),
    )

    config = _make_config(max_num_seqs, verifier_sizes)
    shared_sizes = config.compilation_config.cudagraph_capture_sizes.copy()
    shared_max_size = config.compilation_config.max_cudagraph_capture_size
    target = CudaGraphManager(
        config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_len=5,
    )
    draft = CudaGraphManager(
        config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_len=1,
    )

    assert target._capture_sizes == verifier_sizes
    assert draft._capture_sizes == request_sizes
    assert config.compilation_config.cudagraph_capture_sizes == shared_sizes
    assert config.compilation_config.max_cudagraph_capture_size == shared_max_size

    target._graphs_captured = True
    draft._graphs_captured = True
    for batch_size in request_sizes:
        target_desc = target.dispatch(batch_size, batch_size * 5, 5)
        draft_desc = draft.dispatch(batch_size, batch_size, 1)
        assert target_desc.cg_mode == CUDAGraphMode.FULL
        assert target_desc.num_tokens == batch_size * 5
        assert target_desc.num_reqs == batch_size
        assert draft_desc.cg_mode == CUDAGraphMode.FULL
        assert draft_desc.num_tokens == batch_size
        assert draft_desc.num_reqs == batch_size


def test_dflash_lookup_captures_b1_q8_and_q16(monkeypatch) -> None:
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.current_platform.get_global_graph_pool",
        lambda: None,
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.get_pp_group",
        lambda: MagicMock(is_first_rank=True, is_last_rank=True),
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            data_parallel_size=1,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[16],
            max_cudagraph_capture_size=16,
        ),
        attention_config=AttentionConfig(),
        speculative_config=SimpleNamespace(
            method="dflash",
            ngram_assist=True,
            num_speculative_tokens=15,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    dflash_config={"block_size": 8, "selector_top_k": 16}
                )
            ),
        ),
    )

    manager = CudaGraphManager(
        config,
        torch.device("cpu"),
        CUDAGraphMode.FULL_DECODE_ONLY,
        decode_query_len=16,
    )

    assert manager.decode_query_lens == (8, 16)
    assert manager._capture_sizes == [8, 16]
    manager._graphs_captured = True
    q8 = manager.dispatch(1, 8, 8)
    q16 = manager.dispatch(1, 16, 16)
    assert q8.cg_mode == CUDAGraphMode.FULL
    assert q8.uniform_token_count == 8
    assert q16.cg_mode == CUDAGraphMode.FULL
    assert q16.uniform_token_count == 16

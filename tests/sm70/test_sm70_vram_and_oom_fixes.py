# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for SM70 VRAM budgeting, workspace sharing, and OOM fixes."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dflash2_auto_profile_utilization_guard_fires_from_092():
    from vllm.config.cache import CacheConfig
    from vllm.sm70_profiles.auto_profile import resolve_sm70_auto_profile
    from vllm.sm70_profiles.hardware import (
        GpuDeviceSnapshot,
        HardwareSnapshot,
        HostMemorySnapshot,
    )

    hw_32 = HardwareSnapshot(
        is_sm70=True,
        gpu_count=4,
        gpus=[
            GpuDeviceSnapshot(
                index=i,
                name="Tesla V100-SXM2-32GB",
                compute_capability=(7, 0),
                total_mib=32768.0,
                free_mib=32000.0,
            )
            for i in range(4)
        ],
        min_gpu_vram_gib=32.0,
        min_gpu_free_vram_gib=31.25,
        vram_tier="32gb",
        interconnect="nvlink",
        has_nvlink=True,
        has_p2p=True,
        host_memory=HostMemorySnapshot(
            total_bytes=128 << 30,
            available_bytes=100 << 30,
            effective_total_bytes=128 << 30,
            effective_available_bytes=100 << 30,
            usable_bytes=90 << 30,
            swap_total_bytes=0,
        ),
    )
    model_cfg = SimpleNamespace(
        model="Qwen3.8-27B-NVFP4",
        architectures=["Qwen3_5ForConditionalGeneration"],
        hf_text_config=SimpleNamespace(
            hidden_size=5120,
            num_hidden_layers=64,
            layer_types=["linear_attention"] * 48 + ["full_attention"] * 16,
        ),
    )
    server_ctx = SimpleNamespace(name="OPENAI_API_SERVER")
    offline_ctx = SimpleNamespace(name="LLM_CLASS")
    args = SimpleNamespace(
        model="Qwen3.8-27B-NVFP4",
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        kv_cache_dtype="auto",
        enable_prefix_caching=None,
        mamba_cache_mode=CacheConfig.mamba_cache_mode,
        block_size=None,
        mamba_block_size=None,
        max_num_batched_tokens=None,
        max_num_seqs=None,
        reasoning_parser="",
        gpu_memory_utilization=CacheConfig.gpu_memory_utilization,
        speculative_config={"method": "dflash", "model": "/tmp/dflash"},
        mixed_prefill_step_latency_ms=0,
        split_mtp_phase_pure=None,
    )
    resolve_sm70_auto_profile(
        args, model_cfg, usage_context=server_ctx, hardware=hw_32, argv=[]
    )
    assert args.gpu_memory_utilization == pytest.approx(0.85)
    assert args.max_num_seqs == 8

    # Offline LLM should also be bounded (not left at 256).
    args_offline = SimpleNamespace(
        model="Qwen3.8-27B-NVFP4",
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        kv_cache_dtype="auto",
        enable_prefix_caching=None,
        mamba_cache_mode=CacheConfig.mamba_cache_mode,
        block_size=None,
        mamba_block_size=None,
        max_num_batched_tokens=None,
        max_num_seqs=None,
        gpu_memory_utilization=CacheConfig.gpu_memory_utilization,
        speculative_config={"method": "dflash2", "model": "/tmp/dflash"},
        mixed_prefill_step_latency_ms=0,
        split_mtp_phase_pure=None,
    )
    resolve_sm70_auto_profile(
        args_offline, model_cfg, usage_context=offline_ctx, hardware=hw_32, argv=[]
    )
    assert args_offline.gpu_memory_utilization == pytest.approx(0.85)
    assert args_offline.max_num_seqs == 16


def test_flash_next_auto_profile_bounds_draft_hot_tokens_and_unknown_ram():
    from vllm.config.cache import CacheConfig
    from vllm.config.kernel import KernelConfig
    from vllm.sm70_profiles.auto_profile import resolve_sm70_auto_profile
    from vllm.sm70_profiles.hardware import (
        GpuDeviceSnapshot,
        HardwareSnapshot,
        HostMemorySnapshot,
    )

    hw_unknown_ram = HardwareSnapshot(
        is_sm70=True,
        gpu_count=4,
        gpus=[
            GpuDeviceSnapshot(
                index=i,
                name="Tesla V100-SXM2-32GB",
                compute_capability=(7, 0),
                total_mib=32768.0,
                free_mib=32000.0,
            )
            for i in range(4)
        ],
        min_gpu_vram_gib=32.0,
        min_gpu_free_vram_gib=31.25,
        vram_tier="32gb",
        interconnect="nvlink",
        has_nvlink=True,
        has_p2p=True,
        host_memory=HostMemorySnapshot(
            total_bytes=0,
            available_bytes=0,
            effective_total_bytes=0,
            effective_available_bytes=0,
            usable_bytes=0,
            swap_total_bytes=0,
        ),
    )
    model_cfg = SimpleNamespace(
        model="Qwen3.8-Flash-Next-NVFP4",
        architectures=["Qwen4ExpForConditionalGeneration"],
        hf_text_config=SimpleNamespace(
            hidden_size=2560,
            num_hidden_layers=48,
            layer_types=["linear_attention"] * 36 + ["full_attention"] * 12,
        ),
    )
    args = SimpleNamespace(
        model="Qwen3.8-Flash-Next-NVFP4",
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        kv_cache_dtype="auto",
        mamba_ssm_cache_dtype="auto",
        enable_prefix_caching=None,
        mamba_cache_mode=CacheConfig.mamba_cache_mode,
        block_size=None,
        mamba_block_size=None,
        decode_context_parallel_size=1,
        max_num_batched_tokens=None,
        max_num_seqs=None,
        reasoning_parser="",
        kernel_config=KernelConfig(),
        mixed_prefill_step_latency_ms=0,
        split_mtp_phase_pure=None,
    )
    resolve_sm70_auto_profile(
        args,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw_unknown_ram,
        argv=[],
    )
    # Unknown RAM maps to medium tier (65536 hot, 384 history) rather than high.
    assert args.kernel_config.qsa_host_kv_hot_tokens == 65536
    assert args.kernel_config.qsa_host_kv_draft_hot_tokens == 16384
    assert args.kernel_config.qsa_host_kv_history_blocks == 384


def test_admission_dcp2_host_ram_doubles_without_replica_sharing():
    from vllm.config.kernel import KernelConfig
    from vllm.sm70_profiles.admission import _estimate_qsa_host_kv_bytes

    kc = KernelConfig(
        qsa_host_kv=True,
        qsa_host_kv_dtype="int8_per_token_head",
        qsa_host_kv_history_blocks=768,
        qsa_host_kv_share_replicas=True,
    )
    model_cfg = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            layer_types=["full_attention"] * 12,
            num_hidden_layers=48,
            head_dim=256,
            num_key_value_heads=2,
        )
    )
    args_dcp1 = SimpleNamespace(
        kernel_config=kc,
        block_size=2048,
        decode_context_parallel_size=1,
    )
    args_dcp2 = SimpleNamespace(
        kernel_config=kc,
        block_size=2048,
        decode_context_parallel_size=2,
    )
    bytes_dcp1 = _estimate_qsa_host_kv_bytes(args_dcp1, model_cfg, tp=4)
    bytes_dcp2 = _estimate_qsa_host_kv_bytes(args_dcp2, model_cfg, tp=4)
    assert bytes_dcp2 == 2 * bytes_dcp1


def test_compact_sm70_hybrid_compacts_fp16_full_attention_draft_spec():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.core.kv_cache_utils import (
        _compact_sm70_hybrid_sliding_window_pages,
        unify_kv_cache_spec_page_size,
    )
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode, MambaSpec

    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(backend=AttentionBackendEnum.FLASH_ATTN_V100),
        speculative_config=SimpleNamespace(
            attention_backend=AttentionBackendEnum.FLASH_ATTN_V100
        ),
        cache_config=SimpleNamespace(user_specified_mamba_block_size=False),
    )
    # Target INT8 FullAttention (260 B/tok -> 1.016 MiB @ 2048), Mamba (0.80 MiB),
    # Draft FP16 FullAttention (512 B/tok -> 2.00 MiB @ 2048).
    target_attn = FullAttentionSpec(
        block_size=2048,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.int8,
        kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
    )
    mamba = MambaSpec(
        shapes=((4, 128), (12, 128, 128)),
        dtypes=(torch.float16, torch.float32),
        block_size=2048,
        mamba_type="gdn",
        mamba_cache_mode="align",
    )
    draft_attn = FullAttentionSpec(
        block_size=2048,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.float16,
    )
    specs = {"target.0": target_attn, "gdn.0": mamba, "draft.0": draft_attn}
    compacted = _compact_sm70_hybrid_sliding_window_pages(specs, vllm_config)
    assert compacted["draft.0"].block_size == 1024
    assert compacted["target.0"].block_size == 2048
    unified = unify_kv_cache_spec_page_size(specs, vllm_config)
    # Target INT8 page must NOT be doubled to 2 MiB!
    assert unified["target.0"].page_size_bytes == target_attn.page_size_bytes
    assert unified["draft.0"].page_size_bytes == target_attn.page_size_bytes


def test_vit_sdpa_wrapper_bounds_sm70_memory_with_contiguous_and_q_chunking():
    src = (REPO_ROOT / "vllm/v1/attention/ops/vit_attn_wrappers.py").read_text()
    assert "if is_sm70_cuda:" in src
    assert "if seq_len > 4096:" in src
    assert "range(0, seq_len, 2048)" in src


def test_custom_all_reduce_cuh_tp4_push_precedes_graph_unreg_buffers():
    cuh = (REPO_ROOT / "csrc" / "custom_all_reduce.cuh").read_text()
    # Both allreduce() and allreduce_sum2() must check TP4 push BEFORE pushing
    # into graph_unreg_buffers_.
    ar_idx = cuh.index(
        "sm70_cross_device_reduce_1stage_push<kSm70Tp4PushAllreduceWorldSize>"
    )
    push_idx = cuh.index("graph_unreg_buffers_.push_back(input);")
    assert ar_idx < push_idx

    sum2_ar_idx = cuh.index("sm70_cross_device_reduce_sum2_1stage_push<")
    sum2_push_idx = cuh.index("graph_unreg_buffers_.push_back(input_a);")
    assert sum2_ar_idx < sum2_push_idx


def test_fla_chunk_fwd_releases_intermediates_in_inference():
    src = inspect.getsource(
        __import__(
            "vllm.model_executor.layers.fla.ops.chunk",
            fromlist=["chunk_gated_delta_rule_fwd"],
        ).chunk_gated_delta_rule_fwd
    )
    assert "del A" in src
    assert "del w, u" in src
    assert "del h, v_new" in src


def test_dflash2_speculator_and_sampler_graph_share_pools():
    spec_src = (
        REPO_ROOT / "vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py"
    ).read_text()
    assert "context_pool = torch.cuda.graph_pool_handle()" in spec_src
    assert "with torch.cuda.graph(graph, pool=context_pool):" in spec_src
    assert "with torch.cuda.graph(compute, pool=context_pool):" in spec_src
    assert "with torch.cuda.graph(write, pool=context_pool):" in spec_src

    sg_src = (
        REPO_ROOT / "vllm/v1/worker/gpu/spec_decode/dflash2/sampler_graph.py"
    ).read_text()
    assert "for _ in range(2)" in sg_src
    assert "pool_prefix, pool_branch = self.pools" in sg_src


def test_grouped_long_and_int8_grouped_drop_bucket_and_stream_from_key():
    for rel in (
        "vllm/v1/attention/ops/sm70_grouped_long.py",
        "vllm/v1/attention/ops/sm70_int8_grouped.py",
        "vllm/v1/attention/ops/sm70_fp16_grouped.py",
    ):
        src = (REPO_ROOT / rel).read_text()
        assert "bank.clear()" in src
        assert "cuda_stream)" not in src


def test_prefill_graph_reserve_never_returns_zero_when_graphs_enabled():
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu_worker import Worker

    dummy = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
                cudagraph_capture_sizes=[8, 16, 32],
            ),
            speculative_config=SimpleNamespace(num_speculative_tokens=5),
            scheduler_config=SimpleNamespace(
                max_num_seqs=8,
                max_num_batched_tokens=4096,
            ),
        )
    )
    reserve = Worker._prefill_graph_reserve(dummy, activation_peak=360 << 20)
    assert reserve >= (384 << 20)


def test_p2_unified_prefill_dense_workspace_reuses_largest_fp16_buffer():
    from vllm.model_executor.kernels.linear.qpn import fp8 as qpn_fp8
    from vllm.model_executor.layers.quantization import sm70_turbomind as tm

    orig_pool = dict(qpn_fp8._sm70_fp8_prefill_dense_workspaces)
    orig_fp8_min = qpn_fp8._SM70_FP8_PREFILL_DENSE_WORKSPACE_ELEMENTS
    orig_nvfp4_min = tm.NVFP4_QPN4_DENSE_WORKSPACE_ELEMENTS
    qpn_fp8._sm70_fp8_prefill_dense_workspaces.clear()
    try:
        qpn_fp8._SM70_FP8_PREFILL_DENSE_WORKSPACE_ELEMENTS = 1024
        tm.NVFP4_QPN4_DENSE_WORKSPACE_ELEMENTS = 1024
        w_big = torch.empty((2048,), dtype=torch.uint8, device="cpu")
        w_small = torch.empty((512,), dtype=torch.uint8, device="cpu")
        big = qpn_fp8._get_sm70_fp8_prefill_exact_dense_workspace(w_big)
        small = qpn_fp8._get_sm70_fp8_prefill_exact_dense_workspace(w_small)
        nvfp4 = tm.get_nvfp4_qpn4_dense_workspace(w_small)
        assert big is not None and small is not None and nvfp4 is not None
        assert small.data_ptr() == big.data_ptr()
        assert nvfp4.data_ptr() == big.data_ptr()
        assert len(qpn_fp8._sm70_fp8_prefill_dense_workspaces) == 1
    finally:
        qpn_fp8._SM70_FP8_PREFILL_DENSE_WORKSPACE_ELEMENTS = orig_fp8_min
        tm.NVFP4_QPN4_DENSE_WORKSPACE_ELEMENTS = orig_nvfp4_min
        qpn_fp8._sm70_fp8_prefill_dense_workspaces.clear()
        qpn_fp8._sm70_fp8_prefill_dense_workspaces.update(orig_pool)


def test_p2_27b_peer_runtime_and_ws_alt_tight_vram_controls(monkeypatch=None):
    import os

    from vllm import _custom_ops
    from vllm import _sm70_27b_prefill_ops as prefill_ops

    sig_try = inspect.signature(prefill_ops.Sm7027BPeerRuntime.try_create)
    sig_init = inspect.signature(prefill_ops.Sm7027BPeerRuntime.__init__)
    sig_op = inspect.signature(_custom_ops.try_create_peer_gemma_norm_runtime)
    assert sig_try.parameters["max_rows"].default == 1024
    assert sig_init.parameters["max_rows"].default == 1024
    assert sig_op.parameters["max_rows"].default == 1024

    src = (REPO_ROOT / "vllm/_sm70_27b_prefill_ops.py").read_text()
    assert "range(0, aligned, self.max_rows)" in src
    assert "range(0, m, _GATE_UP_TILE_ROWS)" in src

    cu_src = (REPO_ROOT / "csrc/sm70_turbomind/ops/sm70_27b_prefill.cu").read_text()
    assert "workspace_bytes = 8ULL * 1024ULL * 1024ULL;" in cu_src

    orig_tight = prefill_ops._is_tight_vram_budget
    orig_env = os.environ.pop("VLLM_SM70_27B_PREFETCH_DEQUANT", None)
    try:
        prefill_ops._is_tight_vram_budget = lambda _dev: True
        assert prefill_ops._prefetch_dequant_enabled(torch.device("cpu")) is False
        prefill_ops._is_tight_vram_budget = lambda _dev: False
        assert prefill_ops._prefetch_dequant_enabled(torch.device("cpu")) is True
    finally:
        prefill_ops._is_tight_vram_budget = orig_tight
        if orig_env is not None:
            os.environ["VLLM_SM70_27B_PREFETCH_DEQUANT"] = orig_env


def test_p2_tight_vram_graph_modes_hc_peer_and_auto_profile_block_size():
    from vllm.config.cache import CacheConfig
    from vllm.platforms.runtime_defaults import (
        _sm70_mtp_cudagraph_capture_sizes,
        _sm70_nomtp_cudagraph_capture_sizes,
        _sm70_speculative_cudagraph_capture_sizes,
    )
    from vllm.sm70_profiles.auto_profile import resolve_sm70_auto_profile
    from vllm.sm70_profiles.hardware import (
        GpuDeviceSnapshot,
        HardwareSnapshot,
        HostMemorySnapshot,
    )

    assert _sm70_nomtp_cudagraph_capture_sizes(256, max_reqs_cap=8) == [1, 2, 4, 8]
    assert _sm70_mtp_cudagraph_capture_sizes(256, 5, max_reqs_cap=8) == [
        5,
        10,
        15,
        20,
        30,
        40,
    ]
    compact_spec = _sm70_speculative_cudagraph_capture_sizes(
        256, 16, include_mixed=False, max_reqs_cap=8
    )
    assert 64 in compact_spec  # 16 * 4 verifier shape
    assert 256 not in compact_spec

    cg_src = (REPO_ROOT / "vllm/v1/worker/gpu/cudagraph_utils.py").read_text()
    assert "tight_vram = isinstance(vram_budget, int)" in cg_src
    assert "not tight_vram" in cg_src

    hc_src = (
        REPO_ROOT / "vllm/models/qwen4_exp/nvidia/sm70_hc_prefill_peer.py"
    ).read_text()
    assert "max_rows = min(16384, max(1024, sched_rows))" in hc_src

    hw16 = HardwareSnapshot(
        is_sm70=True,
        gpu_count=2,
        gpus=[
            GpuDeviceSnapshot(
                index=i,
                name="Tesla V100-SXM2-16GB",
                compute_capability=(7, 0),
                total_mib=16384.0,
                free_mib=16000.0,
            )
            for i in range(2)
        ],
        min_gpu_vram_gib=16.0,
        min_gpu_free_vram_gib=15.6,
        vram_tier="16gb",
        interconnect="nvlink",
        has_nvlink=True,
        has_p2p=True,
        host_memory=HostMemorySnapshot(
            total_bytes=64 << 30,
            available_bytes=56 << 30,
            effective_total_bytes=64 << 30,
            effective_available_bytes=56 << 30,
            usable_bytes=48 << 30,
            swap_total_bytes=0,
        ),
    )
    model_cfg = SimpleNamespace(
        model="Qwen3.8-27B-NVFP4",
        architectures=["Qwen3_5ForConditionalGeneration"],
        hf_text_config=SimpleNamespace(
            hidden_size=5120,
            num_hidden_layers=64,
            layer_types=["linear_attention"] * 48 + ["full_attention"] * 16,
        ),
    )
    args = SimpleNamespace(
        model="Qwen3.8-27B-NVFP4",
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        gpu_memory_utilization=CacheConfig.gpu_memory_utilization,
        kv_cache_dtype="auto",
        enable_prefix_caching=None,
        mamba_cache_mode=CacheConfig.mamba_cache_mode,
        block_size=None,
        mamba_block_size=None,
        max_num_batched_tokens=None,
        max_num_seqs=None,
        speculative_config=None,
        reasoning_parser="",
        mixed_prefill_step_latency_ms=0,
        split_mtp_phase_pure=None,
    )
    resolve_sm70_auto_profile(
        args,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw16,
        argv=[],
    )
    # On TP2 INT8 KV, GDN mamba page (1.60 MiB) > 1024-token attn page (1.04 MiB),
    # so align mode requires block_size >= 2048.
    assert args.block_size == 2048
    assert args.mamba_block_size == 2048
    assert args.max_num_batched_tokens == 2048
    assert args.max_num_seqs == 4

    rh_src = (
        REPO_ROOT / "vllm/model_executor/models/qwen3_5_mtp_refined_head.py"
    ).read_text()
    assert "sm70_mtp_refined_head_qpn8_fp8" in rh_src
    assert "self.qpn8_channel_fp8" in rh_src
    assert "_rerank_qpn8_fp8" in rh_src

    impl_src = (REPO_ROOT / "vllm/v1/attention/backends/flash_v100/impl.py").read_text()
    assert "min(requested // 32, 128 << 20)" not in impl_src
    assert "budget = requested // 32" in impl_src
    from vllm.v1.attention.backends.flash_v100.config import Fp8BridgeWorkspacePlan

    # Verify 16 GB V100 (gmu=0.80..0.90) keeps head_groups >= 1 at 128K & 256K
    # across TP4/TP2/TP1 so long-context prefill never collapses to Triton.
    for gmu in (0.80, 0.85, 0.90):
        budget_16g = int(16 * (1 << 30) * gmu) // 32
        for tp in (4, 2, 1):
            for mml in (131072, 262144):
                plan = Fp8BridgeWorkspacePlan.build(
                    budget_bytes=budget_16g,
                    max_model_len=mml,
                    max_query_tokens=2048,
                    block_size=2048,
                    num_kv_heads=4 // tp,
                    num_heads=24 // tp,
                    head_size=256,
                )
                assert plan.head_groups >= 1, (gmu, tp, mml, plan)


def test_p2_uva_embedding_offload_guards_and_cuda_parity():
    from vllm.model_executor.layers import sm70_uva_embedding as uva
    from vllm.runtime_resources import (
        get_device_tie_word_embeddings,
        set_device_runtime_limits,
    )

    set_device_runtime_limits(
        0, gpu_memory_budget_bytes=15 << 30, tie_word_embeddings=True
    )
    assert get_device_tie_word_embeddings(0) is True
    # Must refuse to offload when tie_word_embeddings is True or for ParallelLMHead.
    dummy_lm = type("ParallelLMHead", (), {"prefix": "lm_head"})()
    assert uva.maybe_offload_sm70_uva_embedding(dummy_lm) is False

    src = (
        REPO_ROOT / "vllm/model_executor/layers/vocab_parallel_embedding.py"
    ).read_text()
    assert "maybe_offload_sm70_uva_embedding(layer)" in src
    assert "torch.ops.vllm.sm70_uva_embedding(" in src

    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        if cap == (7, 0):
            import os

            set_device_runtime_limits(
                0, gpu_memory_budget_bytes=15 << 30, tie_word_embeddings=False
            )
            orig_env = os.environ.get("VLLM_SM70_UVA_EMBED_OFFLOAD")
            os.environ["VLLM_SM70_UVA_EMBED_OFFLOAD"] = "1"
            try:
                mod = torch.nn.Module()
                mod.prefix = "model.embed_tokens"
                ref_w = torch.randn((256, 512), dtype=torch.float16, device="cuda:0")
                mod.register_parameter(
                    "weight", torch.nn.Parameter(ref_w.clone(), requires_grad=False)
                )
                assert uva.maybe_offload_sm70_uva_embedding(mod) is True
                assert mod.weight.numel() == 0
                assert mod._sm70_uva_host_weight_ptr_gpu.is_cuda
                ids = torch.tensor(
                    [0, 7, 255, 300, -1], device="cuda:0", dtype=torch.int64
                )
                out = torch.ops.vllm.sm70_uva_embedding(
                    ids,
                    mod._sm70_uva_host_weight_ptr_gpu,
                    mod._sm70_uva_vocab_rows,
                    mod._sm70_uva_hidden_size,
                )
                assert torch.equal(out[0], ref_w[0])
                assert torch.equal(out[1], ref_w[7])
                assert torch.equal(out[2], ref_w[255])
                assert (out[3] == 0).all()
                assert (out[4] == 0).all()
            finally:
                if orig_env is None:
                    os.environ.pop("VLLM_SM70_UVA_EMBED_OFFLOAD", None)
                else:
                    os.environ["VLLM_SM70_UVA_EMBED_OFFLOAD"] = orig_env


def test_all_modified_python_files_parse_cleanly():
    rel_paths = [
        "vllm/sm70_profiles/auto_profile.py",
        "vllm/sm70_profiles/admission.py",
        "vllm/v1/core/kv_cache_utils.py",
        "vllm/v1/core/kv_cache_manager.py",
        "vllm/models/qwen4_exp/nvidia/ops/device_kv_attention.py",
        "vllm/models/qwen4_exp/nvidia/qsa.py",
        "vllm/models/qwen4_exp/nvidia/sm70_hc_prefill_peer.py",
        "vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py",
        "vllm/v1/worker/gpu/spec_decode/dflash2/sampler_graph.py",
        "vllm/model_executor/models/qwen3_5_mtp_bounded_head.py",
        "vllm/model_executor/models/qwen3_5_mtp_refined_head.py",
        "vllm/model_executor/models/shared_weights.py",
        "vllm/model_executor/layers/sm70_uva_embedding.py",
        "vllm/model_executor/layers/vocab_parallel_embedding.py",
        "vllm/runtime_resources.py",
        "vllm/model_executor/kernels/linear/qpn/fp8.py",
        "vllm/model_executor/layers/quantization/sm70_turbomind.py",
        "vllm/_custom_ops.py",
        "vllm/v1/worker/gpu_worker.py",
        "vllm/v1/worker/gpu/cudagraph_utils.py",
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/worker/gpu_model_runner.py",
        "vllm/platforms/runtime_defaults.py",
        "vllm/platforms/cuda.py",
        "vllm/distributed/device_communicators/custom_all_reduce.py",
        "vllm/v1/attention/ops/sm70_grouped_long.py",
        "vllm/v1/attention/ops/sm70_int8_grouped.py",
        "vllm/v1/attention/ops/sm70_fp16_grouped.py",
        "vllm/v1/attention/backends/flash_v100/dense_prefill.py",
        "vllm/_sm70_27b_prefill_ops.py",
        "vllm/model_executor/layers/quantization/utils/sm70_nvfp4_native.py",
        "vllm/model_executor/layers/fused_moe/sm70/workspace.py",
        "vllm/v1/sample/ops/topk_topp_triton.py",
        "vllm/device_allocator/cumem.py",
        "vllm/config/vllm.py",
        "vllm/model_executor/layers/fla/ops/chunk.py",
    ]
    for rel in rel_paths:
        ast.parse((REPO_ROOT / rel).read_text(), filename=rel)

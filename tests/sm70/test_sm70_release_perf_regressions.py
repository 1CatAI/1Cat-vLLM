# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression guards for SM70 pre-release performance and VRAM fixes.

Covers the five root-caused regressions verified on 4xTesla V100-SXM2-32GB:
1. Flash-Next KV pool collapse (396K -> 1.54M tokens) and +440 MiB static/page
   cache VRAM overhead (`kv_cache_utils.py`, `sm70_hc_prefill_peer.py`,
   `qsa.py`, `host_kv.py`).
2. `ple_prefill_early_request` defaulting to True and unintentionally disabling
   the native C++ PLE fast lane (`kernel.py`, `connector.py`).
3. `T=0.6, c=8` (+2.4 to +4.95 ms) caused by narrowing `probe_k` to 21 and
   routing wide `k=64` probes into `MTPBoundedTargetHead._bounded_local_topk`
   (`sm70_sparse_target.py`, `sparse_rejection.py`, `sampler_graph.py`,
   `vocab_parallel_embedding.py`, `qwen3_5_mtp_bounded_head.py`).
4. `sm70_cross_device_reduce_1stage_push` per-128-pack-tile epochs restoring
   256-thread blocks for large messages without epoch desync
   (`custom_all_reduce.cuh`).
5. Branchless FP32 HMMA scale clamping in `nvfp4_grouped_decode_sm70.cu`
   eliminating the `STACK:8` register spill in `w13_kernel`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ple_fast_lane_coexists_with_early_prefill():
    ksrc = (REPO_ROOT / "vllm/config/kernel.py").read_text()
    assert "self.ple_prefill_early_request = qwen4_sm70" in ksrc

    csrc = (REPO_ROOT / "vllm/v1/ple_offload/connector.py").read_text()
    assert "or self.early_prefill" not in csrc
    assert "use_fast_lane=True" in csrc

    fl_src = (REPO_ROOT / "vllm/v1/ple_offload/fast_lane.py").read_text()
    assert "def publish_cpu(" in fl_src

    cpp_src = (REPO_ROOT / "csrc/ple_fast_lane.cpp").read_text()
    assert (
        "__atomic_store_n(&config_.request[4], last_seq_, __ATOMIC_RELEASE)" in cpp_src
    )


def test_flashnext_static_weight_slots_and_page_cache_bounded():
    peer_src = (
        REPO_ROOT / "vllm/models/qwen4_exp/nvidia/sm70_hc_prefill_peer.py"
    ).read_text()
    assert (
        "self.num_static_w_slots = 100 if total_vram >= (28 << 30) else 0" in peer_src
    )

    qsa_src = (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/qsa.py").read_text()
    assert "16384 // pg_sz" in qsa_src

    host_kv_src = (
        REPO_ROOT / "vllm/models/qwen4_exp/nvidia/ops/host_kv.py"
    ).read_text()
    assert "16384 // max(1, page_size)" in host_kv_src


def test_outside_gmu_host_qsa_credit_protects_high_gmu_and_16gb(monkeypatch):
    from vllm.v1.core import kv_cache_utils

    # Simulate 32 GiB V100: gmu=0.89 -> 3.52 GiB outside GMU -> ~2.02 GiB credit
    monkeypatch.setattr(
        "vllm.platforms.current_platform.is_cuda", lambda: True, raising=False
    )
    monkeypatch.setattr(
        "vllm.platforms.current_platform.get_device_total_memory",
        lambda *a, **kw: 32 << 30,
        raising=False,
    )
    cfg_32_89 = SimpleNamespace(
        cache_config=SimpleNamespace(gpu_memory_utilization=0.89)
    )
    credit_89 = kv_cache_utils._outside_gmu_host_qsa_credit(cfg_32_89)
    assert credit_89 >= (2000 << 20)

    # High GMU (0.95) on 32 GiB leaves ~1.6 GiB -> preserves >= 1.5 GiB floor
    cfg_32_95 = SimpleNamespace(
        cache_config=SimpleNamespace(gpu_memory_utilization=0.95)
    )
    credit_95 = kv_cache_utils._outside_gmu_host_qsa_credit(cfg_32_95)
    assert credit_95 <= (128 << 20)

    # 16 GiB V100 at gmu=0.90 leaves 1.6 GiB -> preserves >= 1.5 GiB floor
    monkeypatch.setattr(
        "vllm.platforms.current_platform.get_device_total_memory",
        lambda *a, **kw: 16 << 30,
        raising=False,
    )
    cfg_16_90 = SimpleNamespace(
        cache_config=SimpleNamespace(gpu_memory_utilization=0.90)
    )
    credit_16 = kv_cache_utils._outside_gmu_host_qsa_credit(cfg_16_90)
    assert credit_16 <= (128 << 20)


def test_sparse_target_keeps_wide_probe_k_and_gates_bounded_delegation():
    st_src = (
        REPO_ROOT / "vllm/v1/worker/gpu/spec_decode/sm70_sparse_target.py"
    ).read_text()
    assert "probe_k = _TARGET_PROBE_K if retain_ties else batch_top_k + 1" in st_src
    assert "probe_k = _TARGET_PROBE_K\n" in st_src

    sr_src = (
        REPO_ROOT / "vllm/v1/worker/gpu/spec_decode/dflash2/sparse_rejection.py"
    ).read_text()
    assert "probe_k = _TARGET_PROBE_K if retain_ties else req_top_k + 1" in sr_src

    sg_src = (
        REPO_ROOT / "vllm/v1/worker/gpu/spec_decode/dflash2/sampler_graph.py"
    ).read_text()
    assert "probe_k = 64\n" in sg_src

    vpe_src = (
        REPO_ROOT / "vllm/model_executor/layers/vocab_parallel_embedding.py"
    ).read_text()
    assert "if bounded is not None and selector_k <= 24:" in vpe_src

    bh_src = (
        REPO_ROOT / "vllm/model_executor/models/qwen3_5_mtp_bounded_head.py"
    ).read_text()
    assert "or not 1 <= k_req <= 64" in bh_src


def test_push_allreduce_per_tile_epochs_and_branchless_nvfp4_clamp():
    cuh = (REPO_ROOT / "csrc/custom_all_reduce.cuh").read_text()
    assert "kSm70Tp4PushAllreduceMaxTiles" in cuh
    assert "const int tile = offset / kSm70Tp4PushAllreduceThreads;" in cuh
    assert "bytes > kSm70Tp4PushAllreduceM16Bytes" in cuh
    assert "first_offset < packed_size" in cuh

    cu = (
        REPO_ROOT / "csrc/sm70_turbomind/ops/nvfp4_grouped_decode_sm70.cu"
    ).read_text()
    assert "fminf(fmaxf(prod, -3.998046875f), 3.998046875f)" in cu


def test_v156_engine_opt_guards():
    gdn_src = (
        REPO_ROOT / "vllm/model_executor/layers/fla/ops/sm70/gdn_prefill.py"
    ).read_text()
    assert "h_v == 3 * h_k" in gdn_src
    assert "n_groups = h_k // 4" in gdn_src
    assert "active_state = state_arg.index_select(0, safe_idx)" in gdn_src

    sched_src = (REPO_ROOT / "vllm/v1/core/sched/scheduler.py").read_text()
    assert "self._split_mtp_preserve_block_floor" in sched_src

    ple_src = (REPO_ROOT / "vllm/v1/ple_offload/worker.py").read_text()
    assert "def _effective_host_mem()" in ple_src
    assert "Stopping PLE RAM prefault early" in ple_src

    utils_src = (REPO_ROOT / "vllm/v1/worker/utils.py").read_text()
    assert "unique_shards = kv_heads * dcp" in utils_src
    assert "dcp_slot = in_head % dcp" in utils_src

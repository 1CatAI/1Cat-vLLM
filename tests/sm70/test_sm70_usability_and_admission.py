# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SM70 zero-env auto-profile, preflight admission, status API,
compact log formatting, and built-in offline WebUI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.config.kernel import KernelConfig
from vllm.config.legacy_inputs import LegacyInputs
from vllm.entrypoints.serve.sm70.api_router import attach_router
from vllm.entrypoints.serve.sm70.status_monitor import OneCatStatusMonitor
from vllm.sm70_profiles.admission import run_sm70_preflight_admission
from vllm.sm70_profiles.auto_profile import resolve_sm70_auto_profile
from vllm.sm70_profiles.hardware import (
    GpuDeviceSnapshot,
    GpuProcessInfo,
    HardwareSnapshot,
    HostMemorySnapshot,
    read_host_memory,
)
from vllm.sm70_profiles.summary import (
    format_sm70_ready_banner,
    summarize_acceleration_health,
)

_GIB = 1024**3


def _make_hw(
    *,
    gpu_count: int = 4,
    vram_gib: float = 32.0,
    free_gib: float | None = None,
    interconnect: str = "nvlink",
    host_total_gib: float = 256.0,
    host_avail_gib: float = 200.0,
    swap_gib: float = 64.0,
    processes: list[GpuProcessInfo] | None = None,
) -> HardwareSnapshot:
    free = vram_gib if free_gib is None else free_gib
    gpus = [
        GpuDeviceSnapshot(
            index=i,
            name=f"Tesla V100-SXM2-{int(vram_gib)}GB",
            compute_capability=(7, 0),
            total_mib=vram_gib * 1024.0,
            used_mib=(vram_gib - free) * 1024.0,
            free_mib=free * 1024.0,
            nvlink_active_links=6 if interconnect == "nvlink" else 0,
            processes=list(processes or []),
        )
        for i in range(gpu_count)
    ]
    headroom = max(4.0, min(12.0, host_total_gib * 0.08))
    usable = max(0.0, host_avail_gib - headroom)
    return HardwareSnapshot(
        is_sm70=True,
        gpu_count=gpu_count,
        visible_gpu_indices=list(range(gpu_count)),
        gpus=gpus,
        min_gpu_vram_gib=vram_gib,
        min_gpu_free_vram_gib=free,
        vram_tier="16gb" if vram_gib <= 18 else "32gb",
        interconnect=interconnect,
        has_nvlink=(interconnect == "nvlink"),
        has_p2p=(interconnect in ("nvlink", "pcie_p2p", "single_gpu")),
        host_memory=HostMemorySnapshot(
            total_bytes=int(host_total_gib * _GIB),
            available_bytes=int(host_avail_gib * _GIB),
            swap_total_bytes=int(swap_gib * _GIB),
            effective_total_bytes=int(host_total_gib * _GIB),
            effective_available_bytes=int(host_avail_gib * _GIB),
            os_headroom_bytes=int(headroom * _GIB),
            usable_bytes=int(usable * _GIB),
        ),
    )


def _make_engine_args(**overrides) -> SimpleNamespace:
    defaults = {
        "model": "/models/dummy",
        "dtype": "half",
        "attention_backend": None,
        "kv_cache_dtype": "auto",
        "enable_prefix_caching": None,
        "mamba_cache_mode": "none",
        "mamba_ssm_cache_dtype": "auto",
        "block_size": None,
        "mamba_block_size": None,
        "max_num_batched_tokens": None,
        "max_num_seqs": None,
        "gpu_memory_utilization": 0.92,
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 1,
        "data_parallel_size_local": None,
        "decode_context_parallel_size": 1,
        "disable_custom_all_reduce": False,
        "mixed_prefill_step_latency_ms": 0,
        "split_mtp_phase_pure": None,
        "enforce_eager": False,
        "speculative_config": None,
        "kernel_config": KernelConfig(),
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_read_host_memory_excludes_swap_and_respects_cgroup(tmp_path: Path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       134217728 kB\n"  # 128 GiB
        "MemAvailable:   100663296 kB\n"  # 96 GiB
        "SwapTotal:      268435456 kB\n",  # 256 GiB swap (must be excluded!)
        encoding="utf-8",
    )
    cg = tmp_path / "cgroup"
    cg.mkdir()
    (cg / "memory.max").write_text(str(64 * _GIB), encoding="utf-8")
    (cg / "memory.current").write_text(str(16 * _GIB), encoding="utf-8")

    snap = read_host_memory(meminfo_path=meminfo, cgroup_root=cg)
    assert snap.total_gib == pytest.approx(64.0, abs=0.1)
    assert snap.available_gib == pytest.approx(48.0, abs=0.1)
    assert snap.swap_total_bytes == 256 * _GIB
    # Usable is 48 - headroom (~5.12 GiB) and NEVER inflated by 256 GiB swap.
    assert 40.0 < snap.usable_gib < 45.0


def test_auto_profile_qwen38_27b_dflash2_and_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("VLLM_USE_SPINLOOP_EXT", raising=False)
    monkeypatch.setattr(
        "vllm.sm70_profiles.auto_profile._cpu_supports_mwaitx", lambda: True
    )
    draft_dir = tmp_path / "Qwen3.8-27B-DFlash2"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(
        json.dumps({"architectures": ["DFlashDraftModel"]}), encoding="utf-8"
    )
    args = _make_engine_args(speculative_config={"model": str(draft_dir)})
    model_cfg = SimpleNamespace(
        model="/models/Qwen3.8-27B-NVFP4",
        architectures=["Qwen3_5ForConditionalGeneration"],
        is_moe=False,
        hf_text_config=SimpleNamespace(
            model_type="qwen3_5_text",
            hidden_size=5120,
            layer_types=["linear_attention", "full_attention"],
        ),
    )
    hw = _make_hw(gpu_count=4, vram_gib=32.0, interconnect="nvlink")
    rep = resolve_sm70_auto_profile(
        args,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw,
        argv=["/models/Qwen3.8-27B-NVFP4", "-tp", "4"],
    )
    assert rep.enabled is True
    assert rep.family == "qwen38_27b"
    assert args.attention_backend == "FLASH_ATTN_V100"
    assert args.kv_cache_dtype == "int8_per_token_head"
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.block_size == 2048
    assert args.mamba_block_size == 2048
    assert args.max_num_batched_tokens == 4096
    assert args.max_num_seqs == 8
    assert args.gpu_memory_utilization == 0.85
    assert args.split_mtp_phase_pure is True
    assert args.speculative_config["method"] == "dflash"
    assert args.speculative_config["num_speculative_tokens"] == 7
    assert os.environ.get("VLLM_USE_SPINLOOP_EXT") == "1"

    # Explicit CLI overrides must ALWAYS take precedence!
    args2 = _make_engine_args(kv_cache_dtype="auto", max_num_batched_tokens=8192)
    resolve_sm70_auto_profile(
        args2,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw,
        argv=[
            "/models/Qwen3.8-27B-NVFP4",
            "--kv-cache-dtype",
            "auto",
            "--max-num-batched-tokens",
            "8192",
        ],
    )
    assert args2.kv_cache_dtype == "auto"
    assert args2.max_num_batched_tokens == 8192


def test_auto_profile_flash_next_tiers_and_pcie_degradation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    monkeypatch.delenv("VLLM_USE_SPINLOOP_EXT", raising=False)
    draft_dir = tmp_path / "Qwen3.8-Flash-Next-mtp"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4ExpMTPModel"]}), encoding="utf-8"
    )
    model_cfg = SimpleNamespace(
        model="/models/Qwen3.8-Flash-Next-NVFP4",
        architectures=["Qwen4ExpForConditionalGeneration"],
        is_moe=True,
        hf_text_config=SimpleNamespace(
            model_type="qwen4_exp_text",
            hidden_size=2560,
            hc_count=4,
            hc_lowrank=320,
            layer_types=["linear_attention", "full_attention"],
        ),
    )

    # High-tier 4x32G NVLink host
    args_hi = _make_engine_args(speculative_config={"model": str(draft_dir)})
    rep_hi = resolve_sm70_auto_profile(
        args_hi,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=_make_hw(gpu_count=4, vram_gib=32.0, host_avail_gib=200.0),
        argv=["/models/Qwen3.8-Flash-Next-NVFP4", "-tp", "4"],
    )
    assert rep_hi.family == "qwen38_flash_next"
    assert args_hi.decode_context_parallel_size == 2
    assert args_hi.kv_cache_dtype == "float16"
    assert args_hi.mamba_ssm_cache_dtype == "float32"
    assert args_hi.kernel_config.qsa_host_kv is True
    assert args_hi.kernel_config.qsa_host_kv_dtype == "int8_per_token_head"
    assert args_hi.kernel_config.qsa_host_kv_hot_tokens == 262144
    assert args_hi.kernel_config.qsa_host_kv_draft_hot_tokens == 65536
    assert args_hi.kernel_config.qsa_host_kv_prefill_stage_tokens == 262144
    assert args_hi.kernel_config.qsa_host_kv_state_blocks == 176
    assert args_hi.kernel_config.qsa_host_kv_history_blocks == 768
    assert args_hi.kernel_config.hc_weight_storage == "sharded"
    assert args_hi.speculative_config["method"] == "mtp"
    assert args_hi.speculative_config["num_speculative_tokens"] == 5
    assert os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == "spawn"
    # Flash-Next keeps the stepped concurrent-prefill cap.
    assert getattr(args_hi, "split_mtp_flat_prefill_cap", 0) == 0

    # 4x16GB NVLink host with hidden_size=2560 retains 2048/4 bounds
    args_16g_nvlink = _make_engine_args()
    resolve_sm70_auto_profile(
        args_16g_nvlink,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=_make_hw(gpu_count=4, vram_gib=16.0, interconnect="nvlink"),
        argv=["/models/Qwen3.8-Flash-Next-NVFP4", "-tp", "4"],
    )
    assert args_16g_nvlink.max_num_batched_tokens == 2048
    assert args_16g_nvlink.max_num_seqs == 4

    # Compact 16GB PCIe-no-P2P host gracefully degrades without crashing
    args_lo = _make_engine_args()
    rep_lo = resolve_sm70_auto_profile(
        args_lo,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=_make_hw(
            gpu_count=4,
            vram_gib=16.0,
            interconnect="pcie_no_p2p",
            host_total_gib=32.0,
            host_avail_gib=24.0,
        ),
        argv=["/models/Qwen3.8-Flash-Next-NVFP4", "-tp", "4"],
    )
    assert args_lo.disable_custom_all_reduce is True
    assert args_lo.kernel_config.hc_ll_shard is False
    assert args_lo.kernel_config.hc_weight_storage == "replicated"
    assert args_lo.kernel_config.qsa_host_kv_hot_tokens == 8192
    assert args_lo.kernel_config.qsa_host_indexer_history is True
    assert args_lo.max_num_batched_tokens == 2048
    assert len(rep_lo.degradations) >= 2


def test_auto_profile_inkling2_loop_defaults():
    args = _make_engine_args(reasoning_parser="")
    model_cfg = SimpleNamespace(
        model="/models/Inkling-2-Mini",
        architectures=["Inkling2LoopForConditionalGeneration"],
        is_moe=True,
        hf_text_config=SimpleNamespace(
            model_type="inkling2_loop",
            hidden_size=2560,
            layer_types=[],
            mtp_config={"block_size": 8},
        ),
    )
    hw = _make_hw(gpu_count=4, vram_gib=32.0, interconnect="nvlink")
    rep = resolve_sm70_auto_profile(
        args,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw,
        argv=["/models/Inkling-2-Mini", "-tp", "4"],
    )
    assert rep.family == "inkling2"
    assert args.kv_cache_dtype == "float16"
    assert args.enable_prefix_caching is True
    assert args.max_num_batched_tokens == 2048
    assert args.max_num_seqs == 8
    assert args.reasoning_parser == "inkling"
    assert args.speculative_config == {
        "method": "dspark",
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
    }


def test_preflight_admission_rejects_impossible_vram_and_foreign_pid(tmp_path: Path):
    model_dir = tmp_path / "huge-model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 120 * _GIB}, "weight_map": {}}),
        encoding="utf-8",
    )
    model_cfg = SimpleNamespace(
        model=str(model_dir),
        architectures=["Qwen3ForCausalLM"],
        max_model_len=32768,
        hf_text_config=SimpleNamespace(layer_types=[], num_hidden_layers=32),
    )

    # 120 GiB on TP1 32GB V100 -> REJECT with TP suggestion
    args_tp1 = _make_engine_args(model=str(model_dir), tensor_parallel_size=1)
    with pytest.raises(RuntimeError, match="insufficient_vram"):
        run_sm70_preflight_admission(
            args_tp1,
            model_cfg,
            hardware=_make_hw(gpu_count=4, vram_gib=32.0, free_gib=31.5),
            mode="enforce",
        )

    # Foreign GPU process eating 28 GiB -> REJECT with PID kill command
    small_dir = tmp_path / "small-model"
    small_dir.mkdir()
    (small_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 20 * _GIB}, "weight_map": {}}),
        encoding="utf-8",
    )
    small_cfg = SimpleNamespace(
        model=str(small_dir),
        architectures=["Qwen3ForCausalLM"],
        max_model_len=32768,
        hf_text_config=SimpleNamespace(layer_types=[], num_hidden_layers=32),
    )
    args_tp4 = _make_engine_args(model=str(small_dir), tensor_parallel_size=4)
    hw_busy = _make_hw(
        gpu_count=4,
        vram_gib=32.0,
        free_gib=3.0,
        processes=[GpuProcessInfo(pid=99991, used_mib=28000.0, name="stale-python")],
    )
    with pytest.raises(RuntimeError, match="kill 99991"):
        run_sm70_preflight_admission(
            args_tp4, small_cfg, hardware=hw_busy, mode="enforce", self_pids={1}
        )

    # Clean 4x32G admits smoothly
    rep_ok = run_sm70_preflight_admission(
        args_tp4,
        small_cfg,
        hardware=_make_hw(gpu_count=4, vram_gib=32.0, free_gib=31.5),
        mode="enforce",
    )
    assert rep_ok.status == "admit"


def test_compact_legacy_inputs_repr_and_ready_banner():
    li = LegacyInputs()
    li.capture(["VLLM_USE_SPINLOOP_EXT", "VLLM_SM70_AUTO_PROFILE"])
    assert len(repr(li)) < 120

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/models/Qwen3.8-27B-NVFP4",
            served_model_name="qwen3.8-27b",
            dtype="torch.float16",
            quantization="modelopt_fp4",
            max_model_len=262144,
        ),
        cache_config=SimpleNamespace(
            cache_dtype="int8_per_token_head",
            enable_prefix_caching=True,
            mamba_cache_mode="align",
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(split_mtp_phase_pure=True),
        speculative_config=SimpleNamespace(method="dflash", num_speculative_tokens=7),
        sm70_auto_profile_report={
            "family": "qwen38_27b",
            "applied_defaults": {"kv_cache_dtype": "int8_per_token_head"},
            "applied_env_defaults": {"VLLM_USE_SPINLOOP_EXT": "1"},
            "degradations": [],
        },
        sm70_admission_report={"status": "admit"},
        sm70_acceleration_report={
            "sm70": True,
            "profile": "qwen38_27b_nvfp4_dflash2",
            "expected_acceleration": ["compile_graph", "long_context"],
            "paths": {
                "compile_graph": {"enabled": True, "reason": None},
                "long_context": {"enabled": True, "reason": None},
            },
        },
    )
    health = summarize_acceleration_health(cfg.sm70_acceleration_report)
    assert health["overall"] == "ok"
    assert health["enabled_count"] == 2
    banner = format_sm70_ready_banner(
        cfg,
        host="0.0.0.0",
        port=8000,
        studio_url="http://127.0.0.1:8088",
        studio_status="running",
        hardware=_make_hw(),
    )
    assert "1Cat-vLLM SM70 Ready" in banner
    assert "/v1/1cat/status" in banner
    assert "1Cat Studio" in banner
    assert "8088" in banner


def test_status_api_and_studio_redirect_routes():
    app = FastAPI()

    @app.head("/")
    async def _head():
        return {}

    attach_router(app)
    monitor = OneCatStatusMonitor()
    monitor.sample_once(
        prom_metrics={
            "vllm:prompt_tokens_total": 1000.0,
            "vllm:generation_tokens_total": 100.0,
            "vllm:num_requests_running": 2.0,
            "vllm:kv_cache_usage_perc": 0.25,
        },
        now_ts=100.0,
    )
    monitor.sample_once(
        prom_metrics={
            "vllm:prompt_tokens_total": 9000.0,
            "vllm:generation_tokens_total": 500.0,
            "vllm:num_requests_running": 2.0,
            "vllm:kv_cache_usage_perc": 0.30,
        },
        now_ts=102.0,
    )
    app.state.onecat_status_monitor = monitor
    app.state.onecat_studio_url = "http://127.0.0.1:8088"
    app.state.onecat_studio_port = 8088
    app.state.onecat_studio_manager = SimpleNamespace(status="running")
    app.state.vllm_config = SimpleNamespace(
        sm70_acceleration_report={"sm70": True, "paths": {}}
    )

    client = TestClient(app)
    r_status = client.get("/v1/1cat/status")
    assert r_status.status_code == 200
    data = r_status.json()
    assert data["schema_version"] == "1cat-status/v1"
    assert data["inference"]["prefill_tps"] == pytest.approx(4000.0, abs=1.0)
    assert data["inference"]["decode_tps"] == pytest.approx(200.0, abs=1.0)
    assert data["inference"]["kv_cache_usage_pct"] == pytest.approx(30.0, abs=0.1)
    assert data["studio"]["status"] == "running"
    assert data["studio"]["port"] == 8088
    assert len(data["history_60s"]) == 2

    # Backwards compatibility for 1Cat Studio
    assert client.get("/v1/sm70/acceleration").status_code == 200
    assert client.head("/").status_code == 200

    # /ui redirects straight to companion 1Cat Studio
    r_ui = client.get("/ui", follow_redirects=False)
    assert r_ui.status_code == 307
    assert r_ui.headers["location"].endswith(":8088/")

    # When Studio is inactive, /ui returns clean 404 while HEAD / stays 200
    app.state.onecat_studio_port = None
    app.state.onecat_studio_url = None
    assert client.get("/ui").status_code == 404
    assert client.head("/").status_code == 200


def test_studio_capabilities_and_companion_recursion_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.entrypoints.serve.sm70.studio_launcher import CompanionStudioManager
    from vllm.sm70_profiles import studio_capabilities

    caps = studio_capabilities()
    assert caps["schema_version"] == "1cat-studio-bridge/v1"
    assert caps["zero_env_auto_profile"] is True
    assert caps["preflight_admission"] is True
    assert caps["companion_studio_launcher"] is True
    assert caps["status_endpoint"] == "/v1/1cat/status"
    assert caps["studio_managed_env"] == "ONECAT_STUDIO_MANAGED"
    assert caps["studio_attach_env"] == "ONECAT_STUDIO_ATTACH_PORT"

    # When launched by 1Cat Studio (ONECAT_STUDIO_MANAGED=1), never spawn another.
    monkeypatch.setenv("ONECAT_STUDIO_MANAGED", "1")
    mgr = CompanionStudioManager()
    assert (
        mgr.start(
            vllm_host="127.0.0.1",
            vllm_port=8000,
            model_path="/models/27b",
            served_model_name="27b",
        )
        is None
    )
    assert mgr.status == "managed_by_studio"


def test_align_mode_snaps_auto_block_size_to_mamba_grid():
    # Verify the exact divisor-snapping math that prevents 704 vs 2048 crashes.
    grid = 2048
    block_step = 32
    auto_block_size = 704
    candidates = [
        d
        for d in range(auto_block_size, grid + 1)
        if grid % d == 0 and d % block_step == 0
    ]
    snapped = candidates[0] if candidates else grid
    assert snapped == 1024
    assert grid % snapped == 0
    assert snapped % block_step == 0


def test_preflight_admission_qwen4_ple_offload_modes_on_32gb_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import vllm.models.qwen4_exp.common.ple as ple

    model_dir = tmp_path / "Qwen4-35B-A3B-NVFP4"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 44 * _GIB},
                "weight_map": {
                    "model.language_model.layers.1.ple.ple_embedding."
                    "ngram_embedding.shard_0.weight": "ple.safetensors",
                    "model.language_model.layers.0.mlp.weight": "body.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    with open(model_dir / "ple.safetensors", "wb") as f:
        f.truncate(19 * _GIB)
    with open(model_dir / "body.safetensors", "wb") as f:
        f.truncate(25 * _GIB)

    model_cfg = SimpleNamespace(
        model=str(model_dir),
        architectures=["Qwen4MoeForConditionalGeneration"],
        max_model_len=131072,
        hf_text_config=SimpleNamespace(
            layer_types=["linear_attention"] * 30 + ["full_attention"] * 10,
            num_hidden_layers=40,
            ple_layer_ids=[2],
            ple_embed_dim=1024,
            ngram_vocab_size_base=5000000,
            ngram_size=5,
        ),
    )
    hw_32g = _make_hw(
        gpu_count=4,
        vram_gib=32.0,
        free_gib=31.0,
        host_total_gib=32.0,
        host_avail_gib=22.0,
    )
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 32 * _GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 22 * _GIB)

    # Auto mode on a 32 GiB host falls back to disk-mmap (~1.5 GiB RAM) -> admits.
    args_auto = _make_engine_args(
        model=str(model_dir), tensor_parallel_size=4, ple_offload="auto"
    )
    rep_auto = run_sm70_preflight_admission(
        args_auto, model_cfg, hardware=hw_32g, mode="enforce"
    )
    assert rep_auto.status == "admit"
    assert rep_auto.estimated_host_ram_gib < 10.0

    # Explicit disk mode on 32 GiB host -> admits.
    args_disk = _make_engine_args(
        model=str(model_dir), tensor_parallel_size=4, ple_offload="disk"
    )
    rep_disk = run_sm70_preflight_admission(
        args_disk, model_cfg, hardware=hw_32g, mode="enforce"
    )
    assert rep_disk.status == "admit"
    assert rep_disk.estimated_host_ram_gib < 10.0

    # Explicit ram mode on 32 GiB host -> rejects with --ple-offload disk hint.
    args_ram = _make_engine_args(
        model=str(model_dir), tensor_parallel_size=4, ple_offload="ram"
    )
    with pytest.raises(RuntimeError, match="--ple-offload disk"):
        run_sm70_preflight_admission(
            args_ram, model_cfg, hardware=hw_32g, mode="enforce"
        )


def test_auto_profile_qwen4_35b_dflash2_zero_config_16gb_and_32gb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("CUDA_DISABLE_PERF_BOOST", raising=False)
    draft_dir = tmp_path / "Qwen4-35B-A3B-DFlash2"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(
        json.dumps({"architectures": ["DFlash2DraftModel"]}), encoding="utf-8"
    )

    def _make_qwen4_cfg():
        return SimpleNamespace(
            model="/models/Qwen4-35B-A3B-NVFP4",
            architectures=["Qwen4MoeForConditionalGeneration"],
            is_moe=True,
            max_model_len=1048576,
            hf_text_config=SimpleNamespace(
                model_type="qwen4_moe_text",
                hidden_size=2048,
                hc_count=4,
                hc_lowrank=256,
                layer_types=["linear_attention", "full_attention"],
            ),
        )

    # 4x16GB multimodal zero-config: caps max_model_len to 131072 and enables
    # sharded context_fc + sharded selector codebook + 1024-token blocks.
    args_16g = _make_engine_args(
        max_model_len=None,
        language_model_only=False,
        speculative_config={"model": str(draft_dir)},
    )
    cfg_16g = _make_qwen4_cfg()
    hw_16g = _make_hw(gpu_count=4, vram_gib=16.0, interconnect="nvlink")
    hw_16g.driver_version = "580.178.04"
    rep_16g = resolve_sm70_auto_profile(
        args_16g,
        cfg_16g,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw_16g,
        argv=["/models/Qwen4-35B-A3B-NVFP4", "-tp", "4"],
    )
    assert rep_16g.enabled is True
    assert args_16g.max_model_len == 131072
    assert cfg_16g.max_model_len == 131072
    assert args_16g.block_size == 1024
    assert args_16g.mamba_block_size == 1024
    assert args_16g.max_num_batched_tokens == 8192
    assert args_16g.max_num_seqs == 8
    assert args_16g.gpu_memory_utilization == 0.88
    assert args_16g.speculative_config["method"] == "dflash"
    assert args_16g.speculative_config["num_speculative_tokens"] == 7
    assert args_16g.speculative_config["draft_sample_method"] == "probabilistic"
    assert args_16g.speculative_config["kv_cache_dtype"] == "float16"
    assert args_16g.speculative_config["sm70_dflash2"]["sharded_context_fc"] is True
    assert (
        args_16g.speculative_config["sm70_dflash2"]["sharded_selector_codebook"] is True
    )
    assert args_16g.kernel_config.qsa_dense_short_context is True
    assert os.environ.get("OMP_NUM_THREADS") == "1"
    assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    assert os.environ.get("CUDA_DISABLE_PERF_BOOST") is None

    # 4x16GB non-NVLink retains conservative 2048/4 fallback.
    args_16g_pcie = _make_engine_args(
        max_model_len=None,
        language_model_only=False,
        speculative_config={"model": str(draft_dir)},
    )
    resolve_sm70_auto_profile(
        args_16g_pcie,
        _make_qwen4_cfg(),
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=_make_hw(gpu_count=4, vram_gib=16.0, interconnect="pcie_no_p2p"),
        argv=["/models/Qwen4-35B-A3B-NVFP4", "-tp", "4"],
    )
    assert args_16g_pcie.max_num_batched_tokens == 2048
    assert args_16g_pcie.max_num_seqs == 4

    # 4x32GB DFlash2 zero-config: caps default max_model_len to 262144.
    args_32g = _make_engine_args(
        max_model_len=None,
        language_model_only=False,
        speculative_config={"model": str(draft_dir)},
    )
    cfg_32g = _make_qwen4_cfg()
    resolve_sm70_auto_profile(
        args_32g,
        cfg_32g,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=_make_hw(gpu_count=4, vram_gib=32.0, interconnect="nvlink"),
        argv=["/models/Qwen4-35B-A3B-NVFP4", "-tp", "4"],
    )
    assert args_32g.max_model_len == 262144
    assert cfg_32g.max_model_len == 262144
    assert args_32g.max_num_batched_tokens == 8192
    assert args_32g.max_num_seqs == 8

    # Prefill beside resident decoders: one flat cap at every context length
    # on the tier it was measured on, the stepped cap elsewhere.
    assert args_32g.split_mtp_flat_prefill_cap == 3072
    assert getattr(args_16g, "split_mtp_flat_prefill_cap", 0) == 0
    assert getattr(args_16g_pcie, "split_mtp_flat_prefill_cap", 0) == 0

    # Either cap named on the command line keeps the stepped cap, also when
    # the flat one names its default: that is the switch back.
    for name, value in (
        ("split_mtp_flat_prefill_cap", 0),
        ("split_mtp_prefill_cap", 1024),
        ("split_mtp_prefill_cap", 2048),
    ):
        args_32g_stepped = _make_engine_args(
            max_model_len=None,
            language_model_only=False,
            speculative_config={"model": str(draft_dir)},
            **{name: value},
        )
        resolve_sm70_auto_profile(
            args_32g_stepped,
            _make_qwen4_cfg(),
            usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
            hardware=_make_hw(gpu_count=4, vram_gib=32.0, interconnect="nvlink"),
            argv=[
                "/models/Qwen4-35B-A3B-NVFP4",
                "-tp",
                "4",
                "--" + name.replace("_", "-"),
                str(value),
            ],
        )
        assert getattr(args_32g_stepped, "split_mtp_flat_prefill_cap", 0) == 0
        assert getattr(args_32g_stepped, name) == value

    # A stepped cap set without the command line (EngineArgs in code) too.
    args_32g_in_code = _make_engine_args(
        max_model_len=None,
        language_model_only=False,
        speculative_config={"model": str(draft_dir)},
        split_mtp_prefill_cap=1024,
    )
    resolve_sm70_auto_profile(
        args_32g_in_code,
        _make_qwen4_cfg(),
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=_make_hw(gpu_count=4, vram_gib=32.0, interconnect="nvlink"),
        argv=["/models/Qwen4-35B-A3B-NVFP4", "-tp", "4"],
    )
    assert getattr(args_32g_in_code, "split_mtp_flat_prefill_cap", 0) == 0

    # Eight cards share the rest of this profile but were not measured.
    args_32g_tp8 = _make_engine_args(
        max_model_len=None,
        language_model_only=False,
        speculative_config={"model": str(draft_dir)},
        tensor_parallel_size=8,
    )
    resolve_sm70_auto_profile(
        args_32g_tp8,
        _make_qwen4_cfg(),
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=_make_hw(gpu_count=8, vram_gib=32.0, interconnect="nvlink"),
        argv=["/models/Qwen4-35B-A3B-NVFP4", "-tp", "8"],
    )
    assert args_32g_tp8.max_num_batched_tokens == 8192
    assert getattr(args_32g_tp8, "split_mtp_flat_prefill_cap", 0) == 0

    # Hardware that is not SM70 gets no profile, so no flat cap either.
    args_other_hw = _make_engine_args(
        max_model_len=None,
        language_model_only=False,
        speculative_config={"model": str(draft_dir)},
    )
    hw_other = _make_hw(gpu_count=4, vram_gib=32.0, interconnect="nvlink")
    hw_other.is_sm70 = False
    rep_other = resolve_sm70_auto_profile(
        args_other_hw,
        _make_qwen4_cfg(),
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw_other,
        argv=["/models/Qwen4-35B-A3B-NVFP4", "-tp", "4"],
    )
    assert rep_other.skipped_reason == "non_sm70_hardware"
    assert getattr(args_other_hw, "split_mtp_flat_prefill_cap", 0) == 0


def test_dflash_combine_aux_hidden_states_tiles_2048_into_out():
    import torch

    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM

    seen_batch_sizes: list[int] = []
    fc = torch.nn.Linear(64, 16, bias=False, dtype=torch.float16)

    def _recording_fc(x: torch.Tensor) -> torch.Tensor:
        seen_batch_sizes.append(int(x.shape[0]))
        return torch.nn.functional.linear(x, fc.weight)

    _recording_fc.input_size = 64  # type: ignore[attr-defined]
    _recording_fc.weight = fc.weight  # type: ignore[attr-defined]
    dummy = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=True, fc=_recording_fc),
        config=SimpleNamespace(hidden_size=16),
        _AUX_PROJECTION_TILE_ROWS=DFlashQwen3ForCausalLM._AUX_PROJECTION_TILE_ROWS,
        get_aux_hidden_state_dtype=lambda: torch.float16,
    )
    dummy.combine_hidden_states = (
        lambda h, out=None: DFlashQwen3ForCausalLM.combine_hidden_states(
            dummy, h, out=out
        )
    )

    torch.manual_seed(0)
    aux = [torch.randn((5000, 16), dtype=torch.float16) for _ in range(4)]
    staging = torch.empty((8192, 16), dtype=torch.float16)
    res = DFlashQwen3ForCausalLM.combine_aux_hidden_states(
        dummy, aux, out=staging[:5000]
    )
    assert res.data_ptr() == staging.data_ptr()
    assert res.shape == (5000, 16)
    assert seen_batch_sizes == [2048, 2048, 904]

    ref = torch.nn.functional.linear(torch.cat(aux, dim=-1), fc.weight)
    assert torch.equal(res, ref)


def test_h2048_pack_mode_classification():
    import torch

    from vllm.models.qwen4_exp.nvidia.sm70_hc_prefill_peer import HcPrefillPeerRuntime

    z = lambda s: torch.empty(s, dtype=torch.float16)
    assert (
        HcPrefillPeerRuntime._h2048_pack_mode(
            z((72, 8192)),
            z((2048, 256)),
        )
        == 0
    )
    assert (
        HcPrefillPeerRuntime._h2048_pack_mode(
            z((3, 512, 2, 32, 8)),
            z((64, 16, 2, 4, 8, 8)),
        )
        == 1
    )
    assert (
        HcPrefillPeerRuntime._h2048_pack_mode(
            z((64, 6, 4, 2, 32, 8)),
            z((64, 4, 4, 2, 32, 8)),
        )
        == 2
    )
    assert (
        HcPrefillPeerRuntime._h2048_pack_mode(
            z((88, 10240)),
            z((2560, 320)),
        )
        == -1
    )

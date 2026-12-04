# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace

import pytest
import torch

from tests.config.runtime_policy_utils import make_policy_defaults
from tests.utils import set_lazy_env
from vllm.compilation.sm70_decode_graph import (
    is_sm70_decode_graph_compiling,
    sm70_decode_graph_compilation,
    use_sm70_decode_graph_semantics,
)
from vllm.config import DeviceConfig
from vllm.config.execution_policy import ple_policy
from vllm.config.parallel import ParallelConfig
from vllm.config.vllm import (
    VllmConfig,
    _apply_qwen4exp_ple_cascade_defaults,
    _apply_sm70_qwen38_decode_defaults,
    _apply_sm70_qwen38_disk_ple_defaults,
    _is_sm70_qwen38_decode_compile_contract,
    _qwen4exp_ple_cascade_requested,
)


def _qwen38_model_config(
    architecture: str,
    *,
    language_model_only: bool | None = None,
    quantization: str | None = None,
) -> SimpleNamespace:
    text_config = SimpleNamespace(
        hidden_size=2560,
        num_hidden_layers=48,
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=640,
        hc_count=4,
        hc_lowrank=320,
        num_attention_heads=24,
        num_key_value_heads=2,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    multimodal_config = (
        None
        if language_model_only is None
        else SimpleNamespace(language_model_only=language_model_only)
    )
    return SimpleNamespace(
        architectures=(architecture,),
        dtype=torch.float16,
        hf_text_config=text_config,
        multimodal_config=multimodal_config,
        quantization=quantization,
    )


def test_sm70_decode_graph_compilation_context(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "1")

    assert not is_sm70_decode_graph_compiling()
    assert not use_sm70_decode_graph_semantics()
    with sm70_decode_graph_compilation():
        assert is_sm70_decode_graph_compiling()
        assert use_sm70_decode_graph_semantics()
    assert not is_sm70_decode_graph_compiling()


def test_sm70_decode_graph_legacy_semantics(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_SM70_QWEN38_DUAL_COMPILE", "0")
    assert use_sm70_decode_graph_semantics()


def test_qwen38_nomtp_dual_compile_contract() -> None:
    model_config = _qwen38_model_config("Qwen4ExpForCausalLM")
    parallel_config = SimpleNamespace(
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
    )

    assert _is_sm70_qwen38_decode_compile_contract(model_config, None, parallel_config)
    assert _is_sm70_qwen38_decode_compile_contract(
        model_config, SimpleNamespace(method="mtp"), parallel_config
    )
    parallel_config.tensor_parallel_size = 2
    assert _is_sm70_qwen38_decode_compile_contract(model_config, None, parallel_config)


def test_qwen38_nomtp_dual_compile_contract_accepts_awq_lm_only_wrapper() -> None:
    model_config = _qwen38_model_config(
        "Qwen4ExpForConditionalGeneration",
        language_model_only=True,
        quantization="awq",
    )
    parallel_config = SimpleNamespace(
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
    )

    assert _is_sm70_qwen38_decode_compile_contract(model_config, None, parallel_config)

    # The vision tower only feeds prefill; decode keeps the same lane.
    model_config.multimodal_config.language_model_only = False
    assert _is_sm70_qwen38_decode_compile_contract(model_config, None, parallel_config)

    model_config.multimodal_config = None
    assert not _is_sm70_qwen38_decode_compile_contract(
        model_config, None, parallel_config
    )


def _nomtp_default_config():
    return SimpleNamespace(
        model_config=_qwen38_model_config(
            "Qwen4ExpForConditionalGeneration",
            language_model_only=True,
            quantization="modelopt_fp4",
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            enable_expert_parallel=False,
            enable_dbo=False,
            data_parallel_size=1,
            nnodes_within_dp=1,
        ),
        cache_config=SimpleNamespace(
            cache_dtype="float16", mamba_ssm_cache_dtype="float32"
        ),
        lora_config=None,
    )


def test_qwen38_nomtp_defaults_preserve_overrides(monkeypatch):
    monkeypatch.setattr(os, "environ", {})
    cfg = _nomtp_default_config()
    disabled = "VLLM_SM70_QWEN38_FP16_GEMV"
    os.environ[disabled] = "0"
    defaults = make_policy_defaults()
    applied = _apply_sm70_qwen38_decode_defaults(cfg, is_sm70=True, defaults=defaults)
    assert disabled not in applied and defaults[disabled] == "0"
    assert len(applied) == 4
    assert defaults["VLLM_SM70_QWEN38_FUSED_HC_FP16"] == "1"
    assert "VLLM_SM70_RMSNORM_GATED_EXACT" not in defaults
    assert (
        _apply_sm70_qwen38_decode_defaults(cfg, is_sm70=True, defaults=defaults) == ()
    )
    assert "VLLM_SM70_QWEN4_EXP_ONLINE_QPN8" not in defaults
    assert "VLLM_SM70_NVFP4_QPN2" not in defaults


def test_qwen38_exact_gated_norm_preserves_explicit_override(monkeypatch):
    monkeypatch.setattr(os, "environ", {"VLLM_SM70_RMSNORM_GATED_EXACT": "0"})
    defaults = make_policy_defaults()
    applied = _apply_sm70_qwen38_decode_defaults(
        _nomtp_default_config(), is_sm70=True, defaults=defaults
    )
    assert "VLLM_SM70_RMSNORM_GATED_EXACT" not in applied
    assert defaults["VLLM_SM70_RMSNORM_GATED_EXACT"] == "0"


@pytest.mark.parametrize(
    "mismatch",
    [
        "device",
        "model",
        "dtype",
        "no_multimodal_config",
    ],
)
def test_qwen38_nomtp_defaults_reject_unqualified_contract(monkeypatch, mismatch):
    monkeypatch.setattr(os, "environ", {})
    cfg = _nomtp_default_config()
    if mismatch == "model":
        cfg.model_config.architectures = ("LlamaForCausalLM",)
    elif mismatch == "dtype":
        cfg.model_config.dtype = torch.bfloat16
    elif mismatch == "no_multimodal_config":
        cfg.model_config.multimodal_config = None
    defaults = make_policy_defaults()
    assert (
        _apply_sm70_qwen38_decode_defaults(
            cfg, is_sm70=mismatch != "device", defaults=defaults
        )
        == ()
    )
    assert not os.environ


@pytest.mark.parametrize(
    "path,value",
    [
        ("model_config.quantization", None),
        ("model_config.quantization", "awq"),
        ("model_config.hf_text_config.hidden_size", 5120),
        ("model_config.hf_text_config.num_hidden_layers", 32),
        ("model_config.hf_text_config.num_experts", 256),
        ("model_config.hf_text_config.num_attention_heads", 32),
        ("model_config.hf_text_config.indexer_budget", 4096),
        ("parallel_config.tensor_parallel_size", 2),
        ("parallel_config.tensor_parallel_size", 8),
        ("parallel_config.pipeline_parallel_size", 2),
        ("parallel_config.data_parallel_size", 2),
        ("parallel_config.nnodes_within_dp", 2),
        ("parallel_config.enable_expert_parallel", True),
        ("parallel_config.enable_dbo", True),
        ("cache_config.cache_dtype", "fp8_e4m3"),
        ("cache_config.mamba_ssm_cache_dtype", "float16"),
        ("lora_config", SimpleNamespace()),
    ],
)
def test_projection_defaults_do_not_depend_on_unrelated_model_policy(
    monkeypatch, path, value
):
    monkeypatch.setattr(os, "environ", {})
    cfg = _nomtp_default_config()
    obj = cfg
    *parents, field = path.split(".")
    for parent in parents:
        obj = getattr(obj, parent)
    setattr(obj, field, value)
    defaults = make_policy_defaults()
    _apply_sm70_qwen38_decode_defaults(cfg, is_sm70=True, defaults=defaults)
    for name in (
        "VLLM_SM70_QWEN38_FP16_GEMV",
        "VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16",
        "VLLM_SM70_QWEN38_FUSED_HC_FP16",
    ):
        assert defaults[name] == "1"
    if path in ("parallel_config.enable_expert_parallel", "parallel_config.enable_dbo"):
        assert "VLLM_SM70_MOE_ADD_ALLREDUCE" not in defaults


def test_parallel_config_initializes_ple_ipc_after_late_auto_enable(
    monkeypatch,
) -> None:
    for env_name in (
        "VLLM_SM70_QWEN38_HYBRID_PLE",
        "VLLM_PLE_CPU_OFFLOAD",
        "VLLM_PLE_DISK_OFFLOAD",
    ):
        set_lazy_env(monkeypatch, env_name, None)
    parallel_config = ParallelConfig()
    assert parallel_config._ple_offload_ipc_path == ""

    defaults = make_policy_defaults()
    _apply_sm70_qwen38_disk_ple_defaults(parallel_config, defaults=defaults)
    ipc_path = parallel_config._ple_offload_ipc_path

    assert defaults["VLLM_SM70_QWEN38_HYBRID_PLE"] == "0"
    assert defaults["VLLM_PLE_CPU_OFFLOAD"] == "1"
    assert defaults["VLLM_PLE_DISK_OFFLOAD"] == "1"
    assert ipc_path.startswith("ipc://")
    parallel_config.ensure_ple_offload_ipc_path()
    assert parallel_config._ple_offload_ipc_path == ipc_path


def test_qwen38_hybrid_ple_decode_uses_local_module(monkeypatch) -> None:
    from vllm.model_executor.layers.ple_offload_layer import PleOffloadLayer

    set_lazy_env(monkeypatch, "VLLM_PLE_CPU_OFFLOAD", "1")
    set_lazy_env(monkeypatch, "VLLM_SM70_QWEN38_HYBRID_PLE", "1")
    set_lazy_env(monkeypatch, "VLLM_SM70_QWEN38_DUAL_COMPILE", "1")

    class ToyPle(PleOffloadLayer):
        def __init__(self) -> None:
            super().__init__()
            self.initialized_locally = True
            self._is_cpu_offloaded = True

        def forward_impl(
            self,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor,
            *args: object,
            **kwargs: object,
        ) -> torch.Tensor:
            return hidden_states + input_ids

    layer = ToyPle()
    with sm70_decode_graph_compilation():
        output = layer(torch.tensor([2]), torch.tensor([3]))

    assert layer.initialized_locally
    torch.testing.assert_close(output, torch.tensor([5]))


def test_qwen38_hybrid_ple_skips_decode_offload_request(monkeypatch) -> None:
    from vllm.v1.ple_offload.connector import PleOffloadConnector

    set_lazy_env(monkeypatch, "VLLM_SM70_QWEN38_HYBRID_PLE", "1")
    launches: list[tuple[int, int]] = []
    connector = SimpleNamespace(
        _ple_policy=ple_policy(),
        _launch=lambda num_reqs, num_tokens: launches.append((num_reqs, num_tokens)),
        early_prefill=False,
        _host_result_regions={},
    )

    PleOffloadConnector.prepare_forward(
        connector, 1, 1, dummy_run=False, use_local_model=True
    )
    PleOffloadConnector.prepare_forward(
        connector, 1, 8192, dummy_run=False, use_local_model=False
    )

    assert launches == [(1, 8192)]


def test_qwen4exp_ple_cascade_starts_the_offload_worker(monkeypatch) -> None:
    for name in (
        "VLLM_PLE_CPU_OFFLOAD",
        "VLLM_PLE_DISK_OFFLOAD",
        "VLLM_SM70_QWEN38_HYBRID_PLE",
    ):
        set_lazy_env(monkeypatch, name, None)
    # The isolated worker constructs a model-less engine. It must remain usable
    # without inheriting admission or changing the process environment. On SM70
    # hosts VllmConfig() itself applies the Flash-V100 baseline defaults, so the
    # snapshot is taken after it.
    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    before = dict(os.environ)
    defaults = make_policy_defaults()
    assert not _qwen4exp_ple_cascade_requested(cfg, defaults=defaults)
    assert cfg.kernel_config.ple_disk_cascade_reason == "no PLE layers"
    assert dict(os.environ) == before

    parallel_config = ParallelConfig()
    assert parallel_config._ple_offload_ipc_path == ""
    _apply_qwen4exp_ple_cascade_defaults(parallel_config)
    assert dict(os.environ) == before
    assert parallel_config._ple_offload_ipc_path.startswith("ipc://")


@pytest.mark.parametrize(
    "method,width,admitted",
    [
        ("mtp", 4, True),
        ("mtp", 3, True),
        ("mtp", 8, True),
        ("eagle", 4, True),
        ("dflash", 4, True),
    ],
)
def test_qwen38_shared_defaults_match_operator_admission(
    monkeypatch, method, width, admitted
):
    from vllm.models.qwen4_exp.nvidia.sm70_fp16_gemv import _exact_runtime_contract

    monkeypatch.setattr(os, "environ", {})
    cfg = _nomtp_default_config()
    cfg.speculative_config = SimpleNamespace(
        method=method, num_speculative_tokens=width
    )
    assert _exact_runtime_contract(cfg) == admitted
    defaults = make_policy_defaults()
    applied = _apply_sm70_qwen38_decode_defaults(cfg, is_sm70=True, defaults=defaults)
    assert bool(applied) == admitted
    if admitted:
        assert len(applied) == (6 if method == "mtp" else 5)
        assert defaults["VLLM_SM70_QWEN38_FP16_GEMV"] == "1"
        assert defaults["VLLM_SM70_QWEN38_FUSED_HC_FP16"] == "1"
        assert ("VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS" in defaults) == (method == "mtp")


@pytest.mark.parametrize("tokens", [1, 5])
def test_hybrid_ple_admits_target_decode_widths(monkeypatch, tokens):
    from vllm.v1.ple_offload.connector import PleOffloadConnector

    monkeypatch.setenv("VLLM_SM70_QWEN38_HYBRID_PLE", "1")
    launches = []
    connector = SimpleNamespace(
        _ple_policy=ple_policy(),
        _launch=lambda *args: launches.append(args),
        early_prefill=False,
        _host_result_regions={},
    )
    PleOffloadConnector.prepare_forward(connector, 1, tokens, False, True)
    assert launches == []
    PleOffloadConnector.prepare_forward(connector, 1, tokens, False, False)
    assert launches == [(1, tokens)]


@pytest.mark.parametrize("decode_tokens", [1, 5])
@pytest.mark.parametrize(
    "compile_graph,capability,extra_warmup",
    [
        (False, (7, 0), False),
        (True, (7, 0), True),
        (True, (7, 5), True),
        (True, (8, 0), False),
    ],
)
def test_shared_capture_context_reaches_target_and_draft(
    monkeypatch, decode_tokens, compile_graph, capability, extra_warmup
):
    from contextlib import nullcontext

    from vllm.config.compilation import CUDAGraphMode
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.worker.gpu import cudagraph_utils as cg

    monkeypatch.setenv(
        "VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH", str(int(compile_graph))
    )
    queried_devices = []

    def get_capability(device_id):
        queried_devices.append(device_id)
        return DeviceCapability(*capability)

    monkeypatch.setattr(cg.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(cg.current_platform, "get_device_capability", get_capability)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(cg, "graph_capture", lambda **kwargs: nullcontext())
    monkeypatch.setattr(cg, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(
        cg,
        "get_offloader",
        lambda: SimpleNamespace(
            sync_prev_onload=lambda: None, join_after_forward=lambda: None
        ),
    )
    manager = object.__new__(cg.CudaGraphManager)
    manager.device = torch.device("cpu")
    manager.pool = None
    manager.capture_context = SimpleNamespace(stream=None)
    manager.graphs = {}
    manager._capture_descs = {
        mode: [
            cg.BatchExecutionDescriptor(
                cg_mode=mode, num_tokens=decode_tokens, num_reqs=1
            )
        ]
        for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL)
    }
    phases = []

    def create_forward(desc):
        def forward(mode):
            phases.append(is_sm70_decode_graph_compiling())

        return forward, (None, None)

    manager.capture(create_forward)
    assert phases == [False, False] + [True] * (3 if extra_warmup else 2)
    assert queried_devices == ([1] if compile_graph else [])
    assert not is_sm70_decode_graph_compiling()


def test_v2_capture_compilation_time_includes_specialized_models(monkeypatch):
    from contextlib import nullcontext

    from vllm.compilation import monitor
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.models.qwen4_exp.nvidia import model as target_module
    from vllm.models.qwen4_exp.nvidia import mtp as draft_module
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.worker import gpu_worker
    from vllm.v1.worker.worker_base import CompilationTimes

    set_lazy_env(monkeypatch, "VLLM_SM70_QWEN38_DUAL_COMPILE", "1")
    set_lazy_env(monkeypatch, "VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH", "0")
    config = VllmConfig()
    compilation = config.compilation_config
    compilation.mode = CompilationMode.VLLM_COMPILE
    compilation.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    compilation.cudagraph_capture_sizes = [6, 48]
    compilation.compile_sizes = []
    compilation.compilation_time = 10.0
    compilation.encoder_compilation_time = 7.0
    config.scheduler_config.max_num_batched_tokens = 8192
    config.scheduler_config.max_num_seqs = 8

    def make_view(*, target_model, vllm_config):
        return SimpleNamespace(vllm_config=vllm_config)

    monkeypatch.setattr(target_module, "_Qwen4ExpDecodeGraphModel", make_view)
    monkeypatch.setattr(draft_module, "_Qwen4ExpMTPDecodeGraphModel", make_view)
    monkeypatch.setattr(
        target_module, "set_current_vllm_config", lambda c: nullcontext()
    )
    monkeypatch.setattr(
        draft_module, "set_current_vllm_config", lambda c: nullcontext()
    )
    target = target_module.Qwen4ExpForCausalLM.__new__(
        target_module.Qwen4ExpForCausalLM
    )
    torch.nn.Module.__init__(target)
    target.vllm_config = config
    target.scheduler_config = config.scheduler_config
    target.model = torch.nn.Identity()
    target._sm70_decode_graph_model = None
    draft = draft_module.Qwen4ExpMTP.__new__(draft_module.Qwen4ExpMTP)
    torch.nn.Module.__init__(draft)
    draft.vllm_config = config
    draft.model = torch.nn.Identity()
    draft._sm70_decode_graph_model = None
    draft.prepare_sm70_draft_head = lambda: None
    # Exercise the multimodal wrapper's delegation, too.
    wrapped = target_module.Qwen4ExpForConditionalGeneration.__new__(
        target_module.Qwen4ExpForConditionalGeneration
    )
    torch.nn.Module.__init__(wrapped)
    wrapped.language_model = target

    starts = []

    def compile_view(view, seconds):
        starts.append(view.vllm_config.compilation_config.compilation_time)
        with monkeypatch.context() as m:
            clock = iter((0.0, seconds))
            m.setattr(monitor.time, "perf_counter", lambda: next(clock))
            with monitor.monitor_torch_compile(view.vllm_config):
                pass

    def capture_one(owner, seconds):
        # Graph capture builds the specialized decode model and compiles it
        # lazily; here the compile is driven directly through the monitor.
        assert owner.prepare_sm70_decode_graph_model()
        compile_view(owner._sm70_decode_graph_model, seconds)

    capture_one(target, 2.0)
    capture_one(draft, 3.0)
    worker = SimpleNamespace(
        compilation_config=compilation,
        model_runner=SimpleNamespace(
            model=wrapped, speculator=SimpleNamespace(model=draft)
        ),
        use_v2_model_runner=True,
    )
    result = CompilationTimes(
        language_model=gpu_worker.Worker._language_model_compilation_time(worker),
        encoder=compilation.encoder_compilation_time,
    )
    assert result.language_model == 15.0
    assert result.encoder == 7.0
    assert starts == [0.0, 0.0]
    for owner in (target, draft):
        view_config = owner._sm70_decode_graph_model.vllm_config.compilation_config
        ranges = view_config.get_compile_ranges()
        assert [(r.start, r.end) for r in ranges] == [(1, 48)]

    executor = SimpleNamespace(vllm_config=VllmConfig())
    executor.collective_rpc = lambda method, **kwargs: (
        [result, CompilationTimes(language_model=12.0, encoder=9.0)]
        if method == "compile_or_warm_up_model"
        else None
    )
    Executor.initialize_from_config(executor, [])
    assert (
        executor.vllm_config.compilation_config.compilation_time
        == result.language_model
    )
    assert executor.vllm_config.compilation_config.encoder_compilation_time == 9.0

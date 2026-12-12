# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU admission and dispatch regressions for the FP8-shared fused MoE decode.

Recording stand-ins replace every native operator, the runner's shared-expert
wrapper and both CUDA streams. These tests state which block is admitted, why
another is not, and which calls then run in which order and on which stream;
they make no arithmetic claim. Blocks are built in the production layout
(the runner owns the router gate) unless a test asks for the external one.
"""

import itertools
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch

# Imported before any operator namespace is replaced below: these modules
# register native fake implementations when they are first imported.
import vllm._sm70_ops  # noqa: F401
import vllm.model_executor.layers.fused_moe.sm70.fp4_workspace  # noqa: F401
from vllm import _custom_ops as custom_ops
from vllm import _prefill_custom_ops as prefill_ops
from vllm import envs
from vllm.config import sm70_runtime
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv
from vllm.models.qwen4_exp.nvidia import sm70_hcx as hcx
from vllm.sm70_profiles.acceleration import loaded_sm70_preparations
from vllm.utils import torch_utils

HD = 2560
RAW_OPS = (
    "nvfp4_grouped_w13_raw_preplanned_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_raw_shared_sm70_out",
)
PREPARED_OPS = (
    "nvfp4_grouped_w13_preplanned_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_shared_sm70_out",
)
NATIVE_OPS = (
    *hcx._FP8_SHARED_GATE_OPS,
    *PREPARED_OPS,
    "qwen38_router_shared_up_batch_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_raw_sm70_out",
)
# Production TP4 shapes. The stand-ins never read them, so blocks share them.
ROUTER_W = torch.zeros(512, HD, dtype=torch.float16)
GATE_UP_CODES = torch.zeros(HD, 320, dtype=torch.uint8)
GATE_UP_SCALES = torch.ones(1, 320, dtype=torch.float16)
DOWN_W = torch.zeros(HD, 160, dtype=torch.float16)
GATE_W = torch.zeros(1, HD, dtype=torch.float16)
# Layer-owned decode workspace that NvFp4MoEWorkspace.get_grouped slices.
WORKSPACE = dict(
    _nvfp4_sm70_output=torch.empty(18, HD, dtype=torch.float16),
    _nvfp4_sm70_gate_up=torch.empty(1, 320, dtype=torch.float16),
    _nvfp4_sm70_intermediate=torch.empty(180, 160, dtype=torch.float16),
    _nvfp4_sm70_sorted_output=torch.empty(1, HD, dtype=torch.float16),
)
EXPERT_BANKS = (
    "w13_tm_weight",
    "w13_tm_scales",
    "w13_raw_scale_codes",
    "w13_raw_global_scales",
    "w2_tm_weight",
    "w2_tm_scales",
    "w2_raw_scale_codes",
    "w2_raw_global_scales",
)
# Stand-in for the auxiliary stream of the runner's shared expert.
AUX = NS(name="aux_stream")
LAYOUTS = pytest.mark.parametrize("internal", [True, False])
_LOGGER_IDS = itertools.count()


def fallback(internal=True):
    """Calls of the unfused path: an internal-router runner owns the gate."""
    return ["forward_outputs"] if internal else ["gate", "forward_outputs"]


def handoff_calls(w13, w2, *, overlap=True):
    """Calls of the handoff, with the shared gate/up on the auxiliary stream."""
    gate_up = (
        ["stream_enter", "fused_silu", "stream_exit"] if overlap else ["fused_silu"]
    )
    join = ["join"] if overlap else []
    return [
        "wait_peer",
        "sync",
        *gate_up,
        "gate",
        "nvfp4_select_and_plan_sm70_out",
        w13,
        *join,
        w2,
    ]


@pytest.fixture(autouse=True)
def restore_precision():
    backend = torch.backends.cuda.matmul
    names = (
        "allow_fp16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    )
    before = [getattr(backend, name) for name in names]
    # The loader requires FP32 accumulation and reductions for this model.
    for name in names:
        setattr(backend, name, False)
    envs.disable_envs_cache()
    yield
    for name, value in zip(names, before):
        setattr(backend, name, value)
    envs.disable_envs_cache()


class Recorder:
    """Callable stand-in that records its name and arguments."""

    def __init__(self, calls, name, result, **attributes):
        self.calls, self.name, self.result = calls, name, result
        vars(self).update(attributes)

    def __call__(self, *args):
        self.calls.append((self.name, args))
        return self.result(*args)


def install_ops(monkeypatch, calls, missing=(), effects=None):
    """Replace ``torch.ops._C`` by recording stand-ins for the named operators."""
    effects = effects or {}
    monkeypatch.setattr(
        torch.ops,
        "_C",
        NS(
            **{
                name: Recorder(calls, name, effects.get(name, lambda *args: None))
                for name in NATIVE_OPS
                if name not in missing
            }
        ),
    )


class SharedExpertsStub:
    """The runner's shared-expert wrapper: sync point, order and stream."""

    def __init__(self, calls, layer, stream):
        self.calls, self._layer, self._stream = calls, layer, stream

    def maybe_sync_shared_experts_stream(self, x):
        self.calls.append(("sync", (x,)))

    def _determine_shared_experts_order(self, x):
        if self._stream is None:
            return SharedExpertsOrder.NO_OVERLAP
        return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED


def make_block(calls, *, raw=True, internal=True, overlap=True):
    """A MoE block as the loader leaves it for the production checkpoint."""
    gate_up = NS(
        sm70_fp8_qpn8=True,
        sm70_fp8_gated_silu=True,
        weight=GATE_UP_CODES,
        weight_scale_inv=GATE_UP_SCALES,
        bias=None,
        gather_output=False,
        quant_method=NS(apply_fused_silu_and_mul=lambda layer, x: None),
        forward_fused_silu_and_mul=Recorder(
            calls,
            "fused_silu",
            lambda x: torch.zeros(x.shape[0], 160, dtype=torch.float16),
        ),
    )
    shared_expert = NS(
        gate_up_proj=gate_up,
        down_proj=NS(weight=DOWN_W, bias=None, reduce_results=False),
        expert_gate=NS(weight=GATE_W, bias=None),
    )
    gate = Recorder(
        calls,
        "gate",
        lambda x: (torch.zeros(x.shape[0], 512, dtype=torch.float16), None),
        weight=ROUTER_W,
    )
    runner = NS(
        # FusedMoE hands the block's gate to its runner, which then calls it.
        gate=gate if internal else None,
        _fse_fuse_gate=False,
        router=NS(
            top_k=10,
            renormalize=True,
            scoring_func="softmax",
            eplb_state=None,
            capture_fn=None,
            # No modular kernel: the router then emits int32 ids.
            indices_type_getter=lambda: None,
        ),
        routed_scaling_factor=1.0,
        routed_input_transform=None,
        routed_output_transform=None,
        shared_experts=SharedExpertsStub(
            calls, shared_expert, AUX if overlap else None
        ),
        _forward_outputs=Recorder(
            calls,
            "forward_outputs",
            lambda x, logits: (torch.ones_like(x), torch.full_like(x, 2.0), HD),
        ),
    )
    experts = NS(
        is_internal_router=internal,
        runner=runner,
        sm70_nvfp4_grouped_batch=True,
        sm70_nvfp4_num_experts=512,
        sm70_nvfp4_hidden_size=HD,
        sm70_nvfp4_intermediate_size=160,
        sm70_nvfp4_top_k=10,
        sm70_nvfp4_qwen38_fused_swiglu_prefill=False,
        sm70_fp4_codec=NS(raw_scale=raw, raw_fast_qpn=True),
        sm70_fp4_decode_gemv=None,
        _nvfp4_grouped_rows=torch.empty(640, 8, dtype=torch.int32),
        _nvfp4_grouped_experts=torch.empty(640, dtype=torch.int32),
        _nvfp4_grouped_sizes=torch.empty(640, dtype=torch.int32),
        _nvfp4_grouped_total=torch.empty(1, dtype=torch.int32),
        **WORKSPACE,
        **{name: torch.empty(1) for name in EXPERT_BANKS},
    )
    return NS(
        _sm70_hcx_fused_moe_name="layer0",
        gate=gate,
        shared_expert=shared_expert,
        experts=experts,
    )


def make_config(switch=True):
    return NS(
        kernel_config=NS(
            sm70_hcx=True,
            layer_execution=NS(fused_moe_decode_fp8_shared=switch, batch_fastpath=True),
            sm70_moe=NS(routing=NS(value=lambda field: True)),
        )
    )


def capture_logs(monkeypatch):
    # A dedicated logger exercises the real once-deduplication without
    # depending on earlier tests or an initialized distributed group.
    logger = init_logger(f"test_fused_decode_fp8_shared.{next(_LOGGER_IDS)}")
    logs: dict[str, list[str]] = {"info": [], "warning": []}
    for level, sink in logs.items():
        monkeypatch.setattr(
            logger,
            level,
            lambda msg, *args, _sink=sink, **kwargs: _sink.append(msg % args),
        )
    monkeypatch.setattr(hcx, "logger", logger)
    return logs


@pytest.fixture
def calls(monkeypatch):
    """Engine facts admission reads: contract, native router and operators."""
    recorded: list[tuple] = []
    install_ops(monkeypatch, recorded)
    monkeypatch.setattr(gemv, "_batch_runtime_contract", lambda cfg=None: True)
    monkeypatch.setattr(custom_ops, "_load_native_sm70_router", lambda: True)
    return recorded


def _set(path, value):
    def mutate(block, cfg, monkeypatch):
        owner, *names, field = path.split(".")
        target = {"block": block, "cfg": cfg}[owner]
        for name in names:
            target = getattr(target, name)
        setattr(target, field, value)

    return mutate


def _patch(owner, name, value):
    return lambda block, cfg, monkeypatch: monkeypatch.setattr(owner, name, value)


def _allow_fp16_accumulation(*unused):
    # cuBLASModule serves this flag through __getattr__/__setattr__, so
    # monkeypatch.setattr would record it as absent and delete it on undo.
    # ``restore_precision`` puts the earlier value back.
    torch.backends.cuda.matmul.allow_fp16_accumulation = True


def _without_ops(*names):
    return lambda block, cfg, monkeypatch: install_ops(monkeypatch, [], missing=names)


def _prepared_scales_without_their_ops(block, cfg, monkeypatch):
    block.experts.sm70_fp4_codec = NS(raw_scale=False, raw_fast_qpn=True)
    install_ops(monkeypatch, [], missing=PREPARED_OPS[:1])


_GATE_UP = "block.shared_expert.gate_up_proj."
# Facts of the engine or the binary: they reject every block alike.
ENGINE_WIDE = {
    "sm70_hcx_disabled": _set("cfg.kernel_config.sm70_hcx", False),
    "batch_fastpath_disabled": _set(
        "cfg.kernel_config.layer_execution.batch_fastpath", False
    ),
    "batch_runtime_contract": _patch(
        gemv, "_batch_runtime_contract", lambda cfg=None: False
    ),
    "fp16_accumulation_enabled": _allow_fp16_accumulation,
    "router_exact_topk_disabled": _set(
        "cfg.kernel_config.sm70_moe.routing.value", lambda field: False
    ),
    "native_router_missing": _patch(
        custom_ops, "_load_native_sm70_router", lambda: False
    ),
    "fused_decode_ops_missing": _without_ops("nvfp4_select_and_plan_sm70_out"),
    "batch_reduce_dispatch_missing": _without_ops(
        "nvfp4_grouped_w2_batch_reduce_sm70_out"
    ),
}
# Facts of one block: its neighbors are still admitted.
PER_BLOCK = {
    "gate_up_not_channel_fp8_qpn8": _set(_GATE_UP + "sm70_fp8_gated_silu", False),
    "gate_up_code_layout": _set(
        _GATE_UP + "weight", torch.zeros(320, HD, dtype=torch.float16)
    ),
    "gate_up_scale_layout": _set(_GATE_UP + "weight_scale_inv", torch.ones(1, 320)),
    "gate_up_bias": _set(_GATE_UP + "bias", torch.zeros(320, dtype=torch.float16)),
    "gate_up_gather_output": _set(_GATE_UP + "gather_output", True),
    "gate_up_fused_silu_missing": _set(_GATE_UP + "quant_method", NS()),
    "fp16_shared_pack_present": _set(
        _GATE_UP + "_sm70_mtp_shared_packed",
        torch.zeros(10, 160, 2, 32, 8, dtype=torch.float16),
    ),
    "shared_down_layout": _set(
        "block.shared_expert.down_proj.weight", torch.zeros(HD, 160)
    ),
    "shared_down_bias": _set(
        "block.shared_expert.down_proj.bias", torch.zeros(HD, dtype=torch.float16)
    ),
    "shared_down_reduces": _set("block.shared_expert.down_proj.reduce_results", True),
    "shared_gate_layout": _set(
        "block.shared_expert.expert_gate.weight", torch.zeros(HD, dtype=torch.float16)
    ),
    "shared_gate_bias": _set(
        "block.shared_expert.expert_gate.bias", torch.zeros(1, dtype=torch.float16)
    ),
    # The runner would call a module other than the one the handoff calls.
    "router_gate_not_block_gate": _set("block.experts.runner.gate", NS()),
    # One F.linear over cat(gate.weight, shared_expert_gate.weight) instead.
    "router_fuses_shared_gate": _set("block.experts.runner._fse_fuse_gate", True),
    "shared_expert_not_runner_owned": _set(
        "block.experts.runner.shared_experts", None
    ),
    "router_weight_layout": _set(
        "block.gate.weight", torch.zeros(256, 2048, dtype=torch.float16)
    ),
    "router_not_softmax_top10": _set(
        "block.experts.runner.router.scoring_func", "sigmoid"
    ),
    "router_eplb": _set("block.experts.runner.router.eplb_state", NS()),
    "router_indices_dtype": _set(
        "block.experts.runner.router.indices_type_getter", lambda: torch.int64
    ),
    "routed_scaling_factor": _set("block.experts.runner.routed_scaling_factor", 2.0),
    "routed_transform": _set("block.experts.runner.routed_output_transform", NS()),
    "experts_not_grouped_batch": _set("block.experts.sm70_nvfp4_grouped_batch", False),
    "experts_shape": _set("block.experts.sm70_nvfp4_intermediate_size", 320),
    "experts_codec_missing": _set("block.experts.sm70_fp4_codec", None),
    "experts_route_plan_missing": _set("block.experts._nvfp4_grouped_rows", None),
    "experts_decode_gemv_route": _set("block.experts.sm70_fp4_decode_gemv", object()),
    "experts_raw_scale_without_fast_qpn": _set(
        "block.experts.sm70_fp4_codec", NS(raw_scale=True, raw_fast_qpn=False)
    ),
    "fused_w13_w2_ops_missing": _prepared_scales_without_their_ops,
}


def stamps(block):
    return {
        key: value
        for key, value in vars(block).items()
        if key.startswith("_sm70_fused_decode_fp8_shared")
    }


@LAYOUTS
@pytest.mark.parametrize("raw", [True, False])
def test_well_formed_blocks_are_admitted(raw, internal, calls, monkeypatch):
    logs = capture_logs(monkeypatch)
    blocks = [make_block(calls, raw=raw, internal=internal) for _ in range(3)]
    unrelated = NS()
    no_shared = make_block(calls)
    no_shared.shared_expert = None
    model = NS(modules=lambda: [unrelated, *blocks, no_shared])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 3
    for block in blocks:
        assert stamps(block) == {"_sm70_fused_decode_fp8_shared": True}
    assert vars(unrelated) == {} and stamps(no_shared) == {}
    assert len(logs["info"]) == 1
    assert "admitted for 3 layers" in logs["info"][0]
    assert "bounded-difference, not bit-identical" in logs["info"][0]
    assert logs["warning"] == []
    # Admission reads static facts only; it executes no operator or forward.
    assert calls == []


@pytest.mark.parametrize("reason", sorted({**ENGINE_WIDE, **PER_BLOCK}))
def test_each_violation_has_its_own_reason(reason, calls, monkeypatch):
    logs = capture_logs(monkeypatch)
    good, bad = make_block(calls), make_block(calls)
    cfg = make_config()
    {**ENGINE_WIDE, **PER_BLOCK}[reason](bad, cfg, monkeypatch)
    model = NS(modules=lambda: [good, bad])
    rejected = 2 if reason in ENGINE_WIDE else 1
    admitted = hcx.attach_sm70_fused_decode_fp8_shared(model, cfg)
    assert admitted == 2 - rejected
    assert stamps(bad) == {
        "_sm70_fused_decode_fp8_shared": False,
        "_sm70_fused_decode_fp8_shared_reason": reason,
    }
    if reason in ENGINE_WIDE:
        assert stamps(good) == stamps(bad)
    else:
        assert stamps(good) == {"_sm70_fused_decode_fp8_shared": True}
    assert len(logs["info"]) == admitted
    assert len(logs["warning"]) == 1
    assert f"{rejected} layers keep the unfused path" in logs["warning"][0]
    assert f"({reason}={rejected})" in logs["warning"][0]
    assert calls == []


@pytest.mark.parametrize("switch", [None, False])
def test_switch_off_reads_and_writes_nothing(switch, calls, monkeypatch):
    logs = capture_logs(monkeypatch)

    def unread(*args, **kwargs):
        raise AssertionError("admission ran with the switch off")

    monkeypatch.setattr(gemv, "_batch_runtime_contract", unread)
    monkeypatch.setattr(custom_ops, "_load_native_sm70_router", unread)
    block = make_block(calls)
    before = set(vars(block))
    model = NS(modules=lambda: [block])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config(switch)) == 0
    assert set(vars(block)) == before
    assert logs == {"info": [], "warning": []}
    assert calls == []


def test_48_rejections_produce_one_warning(calls, monkeypatch):
    logs = capture_logs(monkeypatch)
    blocks = [make_block(calls) for _ in range(48)]
    for block in blocks:
        block.shared_expert.gate_up_proj.sm70_fp8_qpn8 = False
    blocks[0].shared_expert.down_proj.weight = torch.zeros(HD, 160)
    blocks[0].shared_expert.gate_up_proj.sm70_fp8_qpn8 = True
    model = NS(modules=lambda: blocks)
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 0
    assert all(block._sm70_fused_decode_fp8_shared is False for block in blocks)
    assert logs["info"] == []
    assert len(logs["warning"]) == 1
    assert "48 layers keep the unfused path" in logs["warning"][0]
    assert (
        "(gate_up_not_channel_fp8_qpn8=47, shared_down_layout=1)" in logs["warning"][0]
    )


def test_switch_without_a_registered_block_is_reported(calls, monkeypatch):
    logs = capture_logs(monkeypatch)
    model = NS(modules=lambda: [NS(), NS(shared_expert=NS())])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 0
    assert logs["info"] == []
    assert len(logs["warning"]) == 1
    assert "no fused MoE decode block is registered" in logs["warning"][0]
    assert "the unfused path is retained" in logs["warning"][0]


def test_reattach_replaces_a_stale_reason(calls, monkeypatch):
    capture_logs(monkeypatch)
    block = make_block(calls)
    block.experts.sm70_nvfp4_grouped_batch = False
    model = NS(modules=lambda: [block])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 0
    assert block._sm70_fused_decode_fp8_shared_reason == "experts_not_grouped_batch"
    block.experts.sm70_nvfp4_grouped_batch = True
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 1
    assert stamps(block) == {"_sm70_fused_decode_fp8_shared": True}


def test_admission_is_visible_in_the_loaded_route_report(calls, monkeypatch):
    capture_logs(monkeypatch)
    model = torch.nn.Module()
    for index in range(2):
        block = torch.nn.Module()
        vars(block).update(vars(make_block(calls)))
        model.add_module(f"layer{index}", block)
    model.layer1.experts.sm70_nvfp4_grouped_batch = False
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 1
    report = loaded_sm70_preparations(model)["variants"]
    assert report["layer0"]["flags"] == {"_sm70_fused_decode_fp8_shared": True}
    assert report["layer0"]["reasons"] == {}
    assert report["layer1"]["flags"] == {"_sm70_fused_decode_fp8_shared": False}
    assert report["layer1"]["reasons"] == {
        "_sm70_fused_decode_fp8_shared_reason": "experts_not_grouped_batch"
    }


def names(calls):
    return [name for name, _ in calls]


def arguments(calls, name):
    """Arguments of the only recorded call of ``name``."""
    (found,) = [args for call, args in calls if call == name]
    return found


@pytest.fixture
def decode(calls, monkeypatch):
    """Run the decode operator body on CPU storage against the stand-ins."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    envs.disable_envs_cache()
    monkeypatch.setattr(
        sm70_runtime, "capture_runtime_trace", lambda: NS(qwen_mlp_internals=False)
    )
    # No TP group exists here: rows above the HC batch stay local partials.
    monkeypatch.setattr(hcx, "can_defer_ll_allreduce", lambda rows, batch_m=8: True)
    monkeypatch.setattr(
        prefill_ops,
        "wait_peer_prefill_if_needed",
        Recorder(calls, "wait_peer", lambda x: None),
    )

    @contextmanager
    def stream_scope(stream):
        calls.append(("stream_enter", (stream,)))
        try:
            yield
        finally:
            calls.append(("stream_exit", (stream,)))

    # Both CUDA streams: the scope a launch runs in, and the join that makes
    # the current stream wait for the auxiliary one.
    monkeypatch.setattr(torch.cuda, "stream", stream_scope)
    current = NS(wait_stream=Recorder(calls, "join", lambda stream: None))
    monkeypatch.setattr(torch_utils, "current_stream", lambda: current)

    def run(block, x):
        monkeypatch.setitem(hcx._FUSED_MOE_BLOCKS, "block", block)
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
            return hcx._fused_moe_decode(x, "block")

    return run


def hidden(rows):
    return torch.zeros(rows, HD, dtype=torch.float16)


def handoff_warnings(logs):
    return [text for text in logs["warning"] if "FP8-shared handoff declined" in text]


def fallback_warnings(logs):
    return [text for text in logs["warning"] if text.startswith("SM70 Wave-5 fallback")]


@LAYOUTS
@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("rows,split", [(2, 4), (5, 4), (6, 8), (8, 8)])
def test_admitted_block_hands_its_stage1_to_the_fused_launches(
    rows, split, raw, overlap, internal, calls, decode, monkeypatch
):
    logs = capture_logs(monkeypatch)
    w13, w2 = RAW_OPS if raw else PREPARED_OPS
    install_ops(monkeypatch, calls, effects={w2: lambda out, *args: out.fill_(7.0)})
    block = make_block(calls, raw=raw, internal=internal, overlap=overlap)
    block._sm70_fused_decode_fp8_shared = True
    logits = torch.zeros(rows, 512, dtype=torch.float16)
    act = torch.zeros(rows, 160, dtype=torch.float16)
    silu = block.shared_expert.gate_up_proj.forward_fused_silu_and_mul
    block.gate.result = lambda x: (logits, None)
    silu.result = lambda x: act
    x = hidden(rows)
    out = decode(block, x)
    # The fused router + shared-up launch never runs: there is no FP16 pack.
    # The runner's ``_forward_outputs`` never runs either, so the gate and the
    # gate/up projection are each computed exactly once.
    assert names(calls) == handoff_calls(w13, w2, overlap=overlap)
    for first in ("wait_peer", "sync", "fused_silu", "gate"):
        assert arguments(calls, first)[0] is x
    if overlap:
        # The gate/up launch is the only one inside the auxiliary stream, and
        # the current stream joins it after W13, before the launch that reads
        # the activation.
        assert arguments(calls, "stream_enter") == (AUX,)
        assert arguments(calls, "stream_exit") == (AUX,)
        assert arguments(calls, "join") == (AUX,)
    assert arguments(calls, "nvfp4_select_and_plan_sm70_out")[-1] is logits
    w13_args, w2_args = arguments(calls, w13), arguments(calls, w2)
    assert w13_args[1] is x and w13_args[-2:] == (split, False)
    assert w13_args[0] is w2_args[1]
    assert w2_args[0] is out and w2_args[-4] is x and w2_args[-3] is act
    assert w2_args[-2] is DOWN_W and w2_args[-1] is GATE_W
    assert out.shape == (rows, HD) and bool(torch.all(out == 7))
    assert len(logs["info"]) == 1
    assert "FP8-shared MoE decode enabled" in logs["info"][0]
    placement = (
        "overlapped on the auxiliary stream" if overlap else "inline before the router"
    )
    assert placement in logs["info"][0]
    assert logs["warning"] == []
    assert stamps(block) == {"_sm70_fused_decode_fp8_shared": True}


@LAYOUTS
def test_attached_block_takes_the_handoff(internal, calls, decode, monkeypatch):
    capture_logs(monkeypatch)
    block = make_block(calls, internal=internal)
    model = NS(modules=lambda: [block])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 1
    decode(block, hidden(5))
    assert names(calls) == handoff_calls(*RAW_OPS)


@LAYOUTS
@pytest.mark.parametrize("rows", [1, 9])
def test_rows_outside_the_fused_range_take_the_fallback(
    rows, internal, calls, decode, monkeypatch
):
    logs = capture_logs(monkeypatch)
    block = make_block(calls, internal=internal)
    block._sm70_fused_decode_fp8_shared = True
    out = decode(block, hidden(rows))
    assert names(calls) == fallback(internal)
    assert bool(torch.all(out == 3))
    assert logs == {"info": [], "warning": []}


@LAYOUTS
@pytest.mark.parametrize("stamp", [None, False])
@pytest.mark.parametrize("rows", [2, 5, 8])
def test_unstamped_block_keeps_the_existing_call_list(
    rows, stamp, internal, calls, decode, monkeypatch
):
    logs = capture_logs(monkeypatch)
    block = make_block(calls, internal=internal)
    if stamp is not None:
        block._sm70_fused_decode_fp8_shared = stamp
    out = decode(block, hidden(rows))
    # No stream is touched and nothing runs before the unfused path.
    assert names(calls) == fallback(internal)
    assert bool(torch.all(out == 3))
    assert logs["info"] == []
    # Only the warning that exists without the switch.
    assert len(logs["warning"]) == 1
    assert f"fallback for m={rows} " in logs["warning"][0]
    assert "packed_shared=False" in logs["warning"][0]


@pytest.mark.parametrize("stamped", [False, True])
def test_fp16_pack_keeps_the_four_launch_order(stamped, calls, decode, monkeypatch):
    logs = capture_logs(monkeypatch)
    block = make_block(calls)
    block._sm70_fused_decode_fp8_shared = stamped
    block.shared_expert.gate_up_proj._sm70_mtp_shared_packed = torch.zeros(
        10, 160, 2, 32, 8, dtype=torch.float16
    )
    decode(block, hidden(5))
    assert names(calls) == [
        "qwen38_router_shared_up_batch_fp32_sm70_out",
        "nvfp4_select_and_plan_sm70_out",
        *RAW_OPS,
    ]
    assert len(logs["info"]) == 1 and "fused 4-launch" in logs["info"][0]
    assert logs["warning"] == []


def _strided(values):
    """The same values with a gap after every element: not contiguous."""
    wide = torch.zeros(values.shape[0], 2 * values.shape[1], dtype=values.dtype)
    wide[:, ::2] = values
    return wide[:, ::2]


def _offset(values):
    """The same values one element into their storage: not 16-byte aligned."""
    flat = torch.zeros(values.numel() + 1, dtype=values.dtype)
    flat[1:] = values.flatten()
    return flat[1:].view(values.shape)


@pytest.mark.parametrize("relayout", [_strided, _offset])
def test_stage1_layout_is_restored_by_a_copy_not_a_second_projection(
    relayout, calls, decode, monkeypatch
):
    logs = capture_logs(monkeypatch)
    block = make_block(calls)
    block._sm70_fused_decode_fp8_shared = True
    logits = (torch.arange(5 * 512).view(5, 512) / 64).to(torch.float16)
    act = (torch.arange(5 * 160).view(5, 160) / 32).to(torch.float16)
    odd_logits, odd_act = relayout(logits), relayout(act)
    assert not (odd_act.is_contiguous() and odd_act.data_ptr() % 16 == 0)
    silu = block.shared_expert.gate_up_proj.forward_fused_silu_and_mul
    block.gate.result = lambda x: (odd_logits, None)
    silu.result = lambda x: odd_act
    decode(block, hidden(5))
    assert names(calls) == handoff_calls(*RAW_OPS)
    for used, source, value in (
        (arguments(calls, "nvfp4_select_and_plan_sm70_out")[-1], odd_logits, logits),
        (arguments(calls, RAW_OPS[1])[-3], odd_act, act),
    ):
        assert used is not source and torch.equal(used, value)
        assert used.is_contiguous() and used.data_ptr() % 16 == 0
    assert logs["warning"] == []
    assert stamps(block) == {"_sm70_fused_decode_fp8_shared": True}


def _no_activation(block, rows):
    silu = block.shared_expert.gate_up_proj.forward_fused_silu_and_mul
    silu.result = lambda x: None


def _fp32_activation(block, rows):
    silu = block.shared_expert.gate_up_proj.forward_fused_silu_and_mul
    silu.result = lambda x: torch.zeros(rows, 160)


def _narrow_logits(block, rows):
    block.gate.result = lambda x: (torch.zeros(rows, 256, dtype=torch.float16), None)


@LAYOUTS
@pytest.mark.parametrize(
    "spoil,term",
    [
        (_no_activation, "shared_act"),
        (_fp32_activation, "shared_act"),
        (_narrow_logits, "router_logits"),
    ],
)
def test_unusable_stage1_result_leaves_the_handoff_after_one_call(
    spoil, term, internal, calls, decode, monkeypatch
):
    logs = capture_logs(monkeypatch)
    block = make_block(calls, internal=internal)
    block._sm70_fused_decode_fp8_shared = True
    spoil(block, 5)
    for _ in range(3):
        out = decode(block, hidden(5))
        assert bool(torch.all(out == 3))
    # Stage 1 ran once, was joined, and the unchanged fallback ran in full.
    # The block then left the handoff: later calls repeat nothing.
    stage1 = handoff_calls(*RAW_OPS)[:6]
    assert stage1[-1] == "gate"
    assert names(calls) == [*stage1, "join", *fallback(internal) * 3]
    assert stamps(block) == {
        "_sm70_fused_decode_fp8_shared": False,
        "_sm70_fused_decode_fp8_shared_reason": f"{term}_layout",
    }
    assert logs["info"] == []
    assert len(handoff_warnings(logs)) == 1
    assert f"declined for m=5: {term} is not" in handoff_warnings(logs)[0]
    assert "keeps the unfused path from now on" in handoff_warnings(logs)[0]
    # The fallback warning that exists without the switch is still logged.
    assert len(fallback_warnings(logs)) == 1 and len(logs["warning"]) == 2


def _batch_invariant(monkeypatch, block, x):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    return x


def _mlp_trace(monkeypatch, block, x):
    monkeypatch.setattr(
        sm70_runtime, "capture_runtime_trace", lambda: NS(qwen_mlp_internals=True)
    )
    return x


def _strided_input(monkeypatch, block, x):
    return torch.zeros(x.shape[0], 2 * HD, dtype=torch.float16)[:, ::2]


def _fp16_accumulation(monkeypatch, block, x):
    _allow_fp16_accumulation()
    return x


def _router_capture(monkeypatch, block, x):
    block.experts.runner.router.capture_fn = lambda topk_ids: None
    return x


def _moved_down_weight(monkeypatch, block, x):
    block.shared_expert.down_proj.weight = torch.zeros(HD, 160)
    return x


@LAYOUTS
@pytest.mark.parametrize(
    "guard,term",
    [
        (_batch_invariant, "batch_invariant"),
        (_mlp_trace, "mlp_internals_trace"),
        (_strided_input, "input_layout"),
        (_fp16_accumulation, "fp16_accumulation_enabled"),
        (_router_capture, "router_capture"),
        (_moved_down_weight, "load_time_contract_changed"),
    ],
)
def test_runtime_guard_keeps_the_fallback_and_is_named(
    guard, term, internal, calls, decode, monkeypatch
):
    logs = capture_logs(monkeypatch)
    block = make_block(calls, internal=internal)
    block._sm70_fused_decode_fp8_shared = True
    x = guard(monkeypatch, block, hidden(5))
    for _ in range(2):
        out = decode(block, x)
        assert bool(torch.all(out == 3))
    # Nothing ran before the unfused path, and the block stays admitted.
    assert names(calls) == fallback(internal) * 2
    assert stamps(block) == {"_sm70_fused_decode_fp8_shared": True}
    assert logs["info"] == []
    assert len(handoff_warnings(logs)) == 1
    assert f"declined for m=5: {term};" in handoff_warnings(logs)[0]
    assert len(fallback_warnings(logs)) == 1 and len(logs["warning"]) == 2

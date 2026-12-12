# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 kernel checks for the FP8-shared fused MoE decode.

Synthetic weights of the production TP4 shapes in a block laid out like
production's: the runner owns the router gate, and the shared expert is the
real ``Qwen2MoeMLP.forward`` over projections the real compressed-tensors
channel-FP8 scheme prepared, wrapped by a real ``SharedExperts`` with its
auxiliary stream. The same block runs the unfused fallback and the handoff.
The stages the handoff reuses are compared bit for bit; the fused shared down
projection, gate and add are compared with today's operators within the
stated bound, because their FP32 summation order differs.

A real ``MoERunner`` needs an engine (forward context, FusedMoEConfig, TP
group). ``TodayRunner`` therefore repeats its call sequence for M=2..8 over
the production objects; everything it calls is the production code.
"""

from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm import _custom_ops as custom_ops
from vllm import _sm70_ops as sm70_ops
from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops
from vllm.model_executor.layers.fused_moe.router import fused_topk_router
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.sm70.fp4_codec import Fp4MoECodec
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.quantization import sm70_turbomind
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a16_fp8 import (  # noqa: E501
    CompressedTensorsW8A16Fp8,
)
from vllm.model_executor.layers.quantization.nvfp4_sm70_moe import (
    ModelOptNvFp4SM70MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.sm70_layer_workspaces import (
    LayerWorkspaceView,
)
from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv
from vllm.models.qwen4_exp.nvidia import sm70_hcx as hcx
from vllm.utils.torch_utils import current_stream

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="requires SM70",
)

HD, EXPERTS, INTER, TOP_K = 2560, 512, 160, 10
ROWS = (2, 5, 6, 8)
BLOCK = "fp8_shared_kernel_test"
PREFIX = "fp8_shared_kernel_test.layers.0.mlp"
# Packed NVFP4 expert banks and their scales for the TP4 shard.
W13_SHAPE, S13_SHAPE = (EXPERTS, HD, INTER // 4), (EXPERTS, HD // 16, 2 * INTER)
W2_SHAPE, S2_SHAPE = (EXPERTS, INTER, HD // 8), (EXPERTS, INTER // 16, HD)
# The fused W13 and W2 launches, by scale storage.
FUSED_OPS = {
    False: (
        "nvfp4_grouped_w13_preplanned_sm70_out",
        "nvfp4_grouped_w2_batch_reduce_shared_sm70_out",
    ),
    True: (
        "nvfp4_grouped_w13_raw_preplanned_sm70_out",
        "nvfp4_grouped_w2_batch_reduce_raw_shared_sm70_out",
    ),
}


def _require(namespace, *names):
    for name in names:
        if not hasattr(namespace, name):
            pytest.skip(f"{name} unavailable")


def _bits(tensor):
    return tensor.contiguous().view(torch.int16)


def _ordinal(tensor):
    """FP16 bit patterns as integers ordered like the values (+0 == -0)."""
    bits = _bits(tensor).to(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


def _relative_error(value, reference):
    return ((value.float() - reference).norm() / reference.norm()).item()


@pytest.fixture(autouse=True)
def production_policy(monkeypatch):
    """Engine facts of the production worker that no engine provides here."""
    # The loader requires FP32 accumulation and reductions for this model.
    # cuBLASModule serves these flags through __getattr__/__setattr__, so
    # monkeypatch.setattr would record them as absent and delete them on undo.
    backend = torch.backends.cuda.matmul
    names = (
        "allow_fp16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    )
    before = [getattr(backend, name) for name in names]
    for name in names:
        setattr(backend, name, False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    envs.disable_envs_cache()
    # MTP verification admits the batch router kernel, and the router policy
    # selects the exact native top-10 ("E512/K10 router top-k path enabled").
    monkeypatch.setattr(gemv, "mtp_batch_enabled", lambda field, cfg=None: True)
    monkeypatch.setattr(gemv, "_mtp_active", lambda: True)
    monkeypatch.setattr(
        fused_topk_router,
        "moe_routing_policy",
        lambda cfg=None: NS(value=lambda field: True),
    )
    yield
    for name, value in zip(names, before):
        setattr(backend, name, value)
    envs.disable_envs_cache()


class SharedProjection(torch.nn.Module):
    """A shared-expert projection prepared by the real channel-FP8 scheme.

    Only the TP bookkeeping of the vLLM linear layers is left out. The scheme
    prepares the weights as the loader does, and both forward entry points
    are the linear layers' own.
    """

    bias = None
    gather_output = skip_bias_add = reduce_results = False

    def __init__(self, weight, scale, prefix):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        self.orig_dtype = torch.float16
        self.prefix = prefix
        self.output_size_per_partition, self.input_size_per_partition = weight.shape
        self.scheme = object.__new__(CompressedTensorsW8A16Fp8)
        self.scheme.use_sm70_fp8_turbomind = True
        self.scheme.use_sm70_fp8_qpn8 = True
        self.quant_method = object.__new__(CompressedTensorsLinearMethod)
        self.quant_method.process_weights_after_loading(self)
        # What each gated-SiLU call returned and the stream it was issued on.
        self.seen = []

    def forward(self, x):
        # RowParallelLinear.forward without a TP reduction: the local partial.
        return self.quant_method.apply(self, x, None), None

    def forward_fused_silu_and_mul(self, x):
        out = MergedColumnParallelLinear.forward_fused_silu_and_mul(self, x)
        self.seen.append(NS(out=out, stream=torch.cuda.current_stream().cuda_stream))
        return out


class ExpertGate(torch.nn.Module):
    """The FP16 shared-expert gate: a ReplicatedLinear without bias."""

    bias = None

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return F.linear(x, self.weight), None


class SharedExpert(torch.nn.Module):
    """``Qwen2MoeMLP.forward`` over the real shared-expert projections."""

    layer_idx = None  # no diagnostic dump
    forward = Qwen2MoeMLP.forward

    def __init__(self, gate_up, down, gate_weight):
        super().__init__()
        self.gate_up_proj = gate_up
        self.down_proj = down
        self.expert_gate = ExpertGate(gate_weight)
        # What the production worker logs for these layers: the exact gate
        # ("exact single-token shared-expert gate enabled"), also for decode
        # batches ("exact shared-expert gate path enabled" at M=16).
        self._sm70_exact_shared_expert_gate = True
        self._sm70_batch_shared_expert_gate = True


class RouterGate:
    """The FP16 router as the loader leaves it: weight plus batch pack.

    Calls the opaque operator ``Qwen38SM70FP16LinearMethod.apply`` calls.
    """

    prefix = PREFIX + ".gate"

    def __init__(self, weight, packed):
        self.weight, self._sm70_mtp_router_packed = weight, packed
        self.seen = []

    def __call__(self, x):
        out = torch.ops.vllm.qwen38_sm70_fp16_gemv(
            x, self.weight, self.prefix, self._sm70_mtp_router_packed, False
        )
        self.seen.append(out)
        return out, None


class TodayRunner:
    """``MoERunner``'s M=2..8 sequence for this layout, over real objects.

    Each step is the call ``MoERunner._forward_impl`` and
    ``_apply_quant_method`` make, in their order: the shared-expert stream
    sync, the runner-owned gate, the router's ``select_experts``, the NVFP4
    method's ``apply`` and the shared expert through ``SharedExperts``.
    """

    routed_scaling_factor = 1.0
    routed_input_transform = routed_output_transform = None
    _fse_fuse_gate = False

    def __init__(self, experts, gate, router, method, shared_experts):
        self.experts, self.gate, self.router = experts, gate, router
        self.method, self.shared_experts = method, shared_experts
        self.forwards = 0
        self.today = None

    def _forward_outputs(self, x, router_logits):
        # An internal-router block passes its hidden states in this slot.
        assert router_logits is x
        self.forwards += 1
        shared = self.shared_experts
        shared.maybe_sync_shared_experts_stream(x)
        logits, _ = self.gate(x)
        shared.apply(x, SharedExpertsOrder.NO_OVERLAP)
        topk_weights, topk_ids = self.router.select_experts(
            hidden_states=x, router_logits=logits
        )
        routed = self.method.apply(self.experts, x, topk_weights, topk_ids, shared, x)
        shared.apply(x, SharedExpertsOrder.MULTI_STREAM_OVERLAPPED)
        shared_out = shared.output
        slots = x.shape[0] * TOP_K
        # The routed buffers are layer-owned and reused by the next call.
        self.today = NS(
            logits=logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            mid=self.experts._nvfp4_sm70_intermediate[:slots].clone(),
            routed=routed.clone(),
            shared=shared_out,
        )
        return shared_out, routed, HD


@pytest.fixture(scope="module")
def weights():
    import vllm._C  # noqa: F401

    _require(
        torch.ops._C,
        "fp8_sm70_prepare",
        "fp8_qpn8_prepare_sm70",
        "fp8_qpn8_dispatch_sm70_out",
        "qwen38_router_batch_sm70_out",
        *hcx._FP8_SHARED_GATE_OPS,
    )
    # The worker's dedicated stream, as in production: later launches and the
    # shared expert's auxiliary stream are ordered against it.
    current_stream()
    torch.manual_seed(20261212)
    dev = torch.device("cuda")
    # Channel-FP8 gate/up and down as the checkpoint stores them: E4M3 codes
    # and FP32 channel scales. Gate rows come first, up rows second.
    gate_up = (torch.randn(2 * INTER, HD, device=dev) * 16).to(torch.float8_e4m3fn)
    gate_up_scale = torch.rand(2 * INTER, 1, device=dev) * 0.005 + 0.002
    down = (torch.randn(HD, INTER, device=dev) * 16).to(torch.float8_e4m3fn)
    down_scale = torch.rand(HD, 1, device=dev) * 0.005 + 0.002
    gate_up_ref = gate_up.to(torch.float32) * gate_up_scale
    down_ref = down.to(torch.float32) * down_scale
    with pytest.MonkeyPatch.context() as patch:
        # Production keeps the memory-neutral QPN8 layout only
        # (VLLM_SM70_BATCH_GEMM_LAYOUTS=0); no engine config says so here.
        patch.setattr(
            sm70_turbomind,
            "should_prepare_channel_qpn8_batch_tm",
            lambda *args, **kwargs: False,
        )
        gate_up_layer = SharedProjection(
            gate_up, gate_up_scale, PREFIX + ".shared_expert.gate_up_proj"
        )
        # (2560, 160) has partial packing tiles, so the loader unpacks it.
        down_layer = SharedProjection(
            down, down_scale, PREFIX + ".shared_expert.down_proj"
        )
    if not (
        getattr(gate_up_layer, "sm70_fp8_qpn8", False)
        and getattr(gate_up_layer, "sm70_fp8_gated_silu", False)
    ):
        pytest.skip("the channel-FP8 scheme did not prepare the QPN8 gate/up layout")
    router = torch.randn(EXPERTS, HD, device=dev, dtype=torch.float16) * 0.02
    gate = torch.randn(1, HD, device=dev, dtype=torch.float16) * 0.05
    value = NS(
        router=router,
        router_packed=gemv._pack_router_batch_weight(router),
        gate_up=gate_up_layer,
        gate_up_ref=gate_up_ref,
        down_layer=down_layer,
        down=down_layer.weight,
        down_ref=down_ref,
        gate=gate,
        shared_expert=SharedExpert(gate_up_layer, down_layer, gate),
        w13=torch.randint(
            -(2**31), 2**31 - 1, W13_SHAPE, device=dev, dtype=torch.int32
        ),
        w2=torch.randint(-(2**31), 2**31 - 1, W2_SHAPE, device=dev, dtype=torch.int32),
        # Prepared FP16 scales, small enough to keep every stage finite.
        s13=torch.rand(S13_SHAPE, device=dev, dtype=torch.float16) * 0.05,
        s2=torch.rand(S2_SHAPE, device=dev, dtype=torch.float16) * 0.05,
        # Raw storage: E4M3 scale codes in [0.5, 2) times an FP32 global scale.
        c13=torch.randint(0x30, 0x40, S13_SHAPE, device=dev, dtype=torch.uint8),
        c2=torch.randint(0x30, 0x40, S2_SHAPE, device=dev, dtype=torch.uint8),
        g13=torch.rand(EXPERTS, 2, device=dev) * 0.02 + 0.005,
        g2=torch.rand(EXPERTS, device=dev) * 0.02 + 0.005,
    )
    torch.cuda.synchronize()
    yield value
    del value
    torch.cuda.empty_cache()


def make_block(w, *, raw=False, interleaved=False, overlap=True):
    """A MoE block laid out like production's: the runner owns the gate."""
    dev = w.router.device

    def plan(*shape):
        return torch.empty(*shape, dtype=torch.int32, device=dev)

    def half(*shape):
        return torch.empty(*shape, dtype=torch.float16, device=dev)

    experts = NS(
        is_internal_router=True,
        sm70_nvfp4_grouped_batch=True,
        sm70_nvfp4_num_experts=EXPERTS,
        sm70_nvfp4_hidden_size=HD,
        sm70_nvfp4_intermediate_size=INTER,
        sm70_nvfp4_top_k=TOP_K,
        sm70_nvfp4_qwen38_fused_swiglu_prefill=interleaved,
        sm70_moe_policy=NS(qpn_mtp5=True),
        sm70_fp4_decode_gemv=None,
        sm70_fp4_prefill_grouped=None,
        w13_tm_weight=w.w13,
        w13_tm_scales=w.s13,
        w13_raw_scale_codes=w.c13,
        w13_raw_global_scales=w.g13,
        w2_tm_weight=w.w2,
        w2_tm_scales=w.s2,
        w2_raw_scale_codes=w.c2,
        w2_raw_global_scales=w.g2,
        _nvfp4_grouped_rows=plan(640, 8),
        _nvfp4_grouped_experts=plan(640),
        _nvfp4_grouped_sizes=plan(640),
        _nvfp4_grouped_total=plan(1),
        _nvfp4_sm70_output=half(18, HD),
        _nvfp4_sm70_gate_up=half(1, 2 * INTER),
        _nvfp4_sm70_intermediate=half(18 * TOP_K, INTER),
        _nvfp4_sm70_sorted_output=half(1, HD),
    )
    experts.sm70_fp4_codec = Fp4MoECodec(
        "nvfp4",
        LayerWorkspaceView(experts, ""),
        LayerWorkspaceView(experts, "sm70_nvfp4_"),
        raw_scale=raw,
    )
    # The routed method as the loader binds it; no modular kernel wraps it.
    method = object.__new__(ModelOptNvFp4SM70MoEMethod)
    method.native_ops = sm70_ops
    method.moe_kernel = None
    shared = SharedExperts(
        w.shared_expert,
        moe_config=NS(
            moe_parallel_config=NS(
                enable_eplb=False,
                all2all_backend="allgather_reducescatter",
                use_fi_nvl_two_sided_kernels=False,
            )
        ),
        quant_method=method,
        enable_dbo=False,
    )
    if not overlap:
        # What VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 leaves: no auxiliary stream.
        shared._stream = None
    elif shared._stream is None:
        pytest.skip("no auxiliary stream for the shared expert on this platform")
    gate = RouterGate(w.router, w.router_packed)
    router = fused_topk_router.FusedTopKRouter(
        top_k=TOP_K,
        global_num_experts=EXPERTS,
        scoring_func="softmax",
        renormalize=True,
        indices_type_getter=lambda: None,
    )
    experts.runner = TodayRunner(experts, gate, router, method, shared)
    return NS(
        _sm70_hcx_fused_moe_name=BLOCK,
        _sm70_fused_decode_fp8_shared=True,
        gate=gate,
        shared_expert=w.shared_expert,
        experts=experts,
    )


def bank(w, stage, raw):
    """Weight and scale arguments of one expert stage, as the codec binds them."""
    if raw:
        return (
            getattr(w, stage),
            getattr(w, "c" + stage[1:]),
            getattr(w, "g" + stage[1:]),
        )
    return getattr(w, stage), getattr(w, "s" + stage[1:])


def new_plan(dev):
    return (
        torch.empty(640, 8, dtype=torch.int32, device=dev),
        torch.empty(640, dtype=torch.int32, device=dev),
        torch.empty(640, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.int32, device=dev),
    )


def hidden(rows, seed):
    torch.manual_seed(seed)
    x = torch.randn(rows, HD, device="cuda", dtype=torch.float16) * 0.25
    # Finished before another stream reads it.
    torch.cuda.synchronize()
    return x


@pytest.fixture
def decode(monkeypatch, weights):
    weights.gate_up.seen.clear()

    def run(block, x):
        monkeypatch.setitem(hcx._FUSED_MOE_BLOCKS, BLOCK, block)
        return hcx._fused_moe_decode(x, BLOCK)

    yield run
    weights.gate_up.seen.clear()


@pytest.fixture
def selection(monkeypatch):
    """Keep the top-k tensors the fused select+plan launch writes."""
    seen: dict[str, torch.Tensor] = {}
    native = torch.ops._C.nvfp4_select_and_plan_sm70_out

    def spy(weights, ids, source, rows, experts, sizes, total, logits):
        native(weights, ids, source, rows, experts, sizes, total, logits)
        seen.update(weights=weights, ids=ids, source=source, logits=logits)

    monkeypatch.setattr(torch.ops._C, "nvfp4_select_and_plan_sm70_out", spy)
    return seen


def test_gate_up_layer_matches_the_dequantised_reference(weights, decode):
    layer = weights.gate_up
    # The loader's packed layout, which admission reads.
    assert layer.weight.dtype == torch.uint8
    assert tuple(layer.weight.shape) == (HD, 2 * INTER)
    assert layer.weight_scale_inv.dtype == torch.float16
    assert tuple(layer.weight_scale_inv.shape) == (1, 2 * INTER)
    for rows in ROWS:
        x = hidden(rows, 300 + rows)
        act = layer.forward_fused_silu_and_mul(x)
        again = layer.forward_fused_silu_and_mul(x)
        torch.cuda.synchronize()
        assert act.shape == (rows, INTER) and act.dtype == torch.float16
        assert torch.isfinite(act).all()
        assert torch.equal(_bits(act), _bits(again))
        # FP32 product of E4M3 code and channel scale: gate rows, then up rows.
        gate, up = (x.float() @ weights.gate_up_ref.t()).chunk(2, dim=-1)
        error = _relative_error(act, F.silu(gate) * up)
        print(f"gate/up m={rows}: relative error to the FP32 reference {error:.3e}")
        assert error < 5e-3
        # The two halves are not interchangeable.
        assert _relative_error(act, F.silu(up) * gate) > 0.1


def test_down_layer_is_the_loaders_fp16_unpack(weights):
    layer = weights.down_layer
    assert getattr(layer, "sm70_fp8_fp16_dequant", False)
    assert not getattr(layer, "sm70_fp8_qpn8", False)
    # One rounding of the FP32 product of code and channel scale.
    assert torch.equal(_bits(layer.weight), _bits(weights.down_ref.to(torch.float16)))
    act = hidden(5, 77)[:, :INTER].contiguous()
    out, _ = layer(act)
    torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(F.linear(act, layer.weight)))


def test_router_gate_operator_selects_the_batch_router(weights):
    gate = RouterGate(weights.router, weights.router_packed)
    for rows in ROWS:
        x = hidden(rows, 500 + rows)
        logits, _ = gate(x)
        direct = torch.empty(rows, EXPERTS, dtype=torch.float16, device=x.device)
        torch.ops._C.qwen38_router_batch_sm70_out(direct, x, weights.router_packed)
        torch.cuda.synchronize()
        assert torch.equal(_bits(logits), _bits(direct))
        assert _relative_error(logits, x.float() @ weights.router.float().t()) < 1e-3


@pytest.mark.parametrize("raw", [False, True])
def test_real_layers_are_admitted_through_attach(raw, weights, monkeypatch):
    _require(torch.ops._C, *FUSED_OPS[raw])
    if not sm70_ops.has_nvfp4_grouped_batch_reduce_dispatch():
        pytest.skip("grouped batch-reduce dispatch unavailable")
    if not custom_ops._load_native_sm70_router():
        pytest.skip("native SM70 router unavailable")
    block = make_block(weights, raw=raw)
    del block._sm70_fused_decode_fp8_shared
    assert hcx._fp8_shared_block_reason(block) is None
    # The engine contract is a fact of the launch line, not of these layers.
    monkeypatch.setattr(gemv, "_batch_runtime_contract", lambda cfg=None: True)
    config = NS(
        kernel_config=NS(
            sm70_hcx=True,
            layer_execution=NS(fused_moe_decode_fp8_shared=True, batch_fastpath=True),
            sm70_moe=NS(routing=NS(value=lambda field: True)),
        )
    )
    model = NS(modules=lambda: [block])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, config) == 1
    assert block._sm70_fused_decode_fp8_shared is True


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("rows", ROWS)
def test_handoff_repeats_the_unfused_stages_bit_for_bit(
    rows, interleaved, raw, overlap, weights, decode, selection
):
    _require(torch.ops._C, *FUSED_OPS[raw])
    if not sm70_ops.has_nvfp4_grouped_batch_reduce_dispatch():
        pytest.skip("grouped batch-reduce dispatch unavailable")
    if not custom_ops._load_native_sm70_router():
        pytest.skip("native SM70 router unavailable")
    block = make_block(weights, raw=raw, interleaved=interleaved, overlap=overlap)
    experts, runner, gate_up = block.experts, block.experts.runner, weights.gate_up
    aux = runner.shared_experts._stream
    x = hidden(rows, 100 * rows + 10 * interleaved + raw)

    # Today: the unfused fallback of the same operator on the same block.
    block._sm70_fused_decode_fp8_shared = False
    out_today = decode(block, x)
    torch.cuda.synchronize()
    today = runner.today
    assert runner.forwards == 1 and not selection
    assert len(block.gate.seen) == 1 and len(gate_up.seen) == 1
    act_today = gate_up.seen[0]
    assert torch.isfinite(out_today).all()
    assert torch.equal(_bits(out_today), _bits(today.routed + today.shared))

    # The handoff. The runner's unfused path does not run again, and the
    # router and the gate/up projection are each computed exactly once.
    block._sm70_fused_decode_fp8_shared = True
    out = decode(block, x)
    torch.cuda.synchronize()
    assert runner.forwards == 1
    assert len(block.gate.seen) == 2 and len(gate_up.seen) == 2
    act = gate_up.seen[1]
    assert torch.isfinite(out).all()

    # Stage 1: router logits and the channel-FP8 gate/up activation, the
    # latter on the stream today's shared expert runs on.
    assert selection["logits"] is block.gate.seen[1]
    assert torch.equal(_bits(block.gate.seen[1]), _bits(today.logits))
    assert torch.equal(_bits(act.out), _bits(act_today.out))
    assert act.stream == act_today.stream
    if overlap:
        assert act.stream == aux.cuda_stream != current_stream().cuda_stream
    else:
        assert aux is None and act.stream == current_stream().cuda_stream

    # Stage 2: the top-10 of the router's own ``select_experts``.
    assert torch.equal(selection["ids"], today.topk_ids)
    assert torch.equal(
        selection["weights"].view(torch.int32), today.topk_weights.view(torch.int32)
    )

    # Stage 3: grouped W13 with the split the unfused path uses for this M.
    mid = experts._nvfp4_sm70_intermediate[: rows * TOP_K]
    assert torch.equal(_bits(mid), _bits(today.mid))

    # Stage 4. The fused launch rounds the routed sum and the shared term to
    # FP16 separately and adds them. Its shared term alone comes from the
    # same launch with zero routing weights; with it, the output must be
    # exactly today's routed half plus that term, cancellation included.
    shared_fused = torch.empty(rows, HD, dtype=torch.float16, device=x.device)
    getattr(torch.ops._C, FUSED_OPS[raw][1])(
        shared_fused,
        mid,
        *bank(weights, "w2", raw),
        torch.zeros_like(selection["weights"]),
        experts._nvfp4_grouped_rows,
        experts._nvfp4_grouped_experts,
        experts._nvfp4_grouped_sizes,
        experts._nvfp4_grouped_total,
        x,
        act.out,
        weights.down,
        weights.gate,
    )
    torch.cuda.synchronize()
    composed = (today.routed.float() + shared_fused.float()).to(torch.float16)
    assert torch.equal(_ordinal(out), _ordinal(composed))

    # End to end, the two paths differ by no more than their shared terms do,
    # plus the rounding of the two final sums (an FP16 ulp is at most 2^-10
    # of the value; two of them leave room for the FP32 intermediate).
    gap = (out.float() - out_today.float()).abs()
    shared_gap = (shared_fused.float() - today.shared.float()).abs()
    rounding = torch.maximum(out.abs(), out_today.abs()).float() * 2**-9 + 2**-23
    ulps = (_ordinal(out) - _ordinal(out_today)).abs()
    print(
        f"m={rows} raw={raw} overlap={overlap}: end-to-end FP16 ulp distance "
        f"histogram (last bin is >= 8) "
        f"{torch.bincount(ulps.flatten().clamp(max=8), minlength=9).tolist()}"
    )
    assert bool((gap <= shared_gap + rounding).all())


def today_shared(gate_op, w, x, act):
    """The unfused shared expert after its activation, by gate operator."""
    if gate_op == "module":
        # The real forward: the gate operator this build and policy reach.
        return w.shared_expert(x)
    down = F.linear(act, w.down)
    if gate_op == "exact":
        if not sm70_ops.has_qwen38_shared_gate_exact():
            pytest.skip("qwen38_shared_gate_exact_out unavailable")
        sm70_ops.qwen38_shared_gate_exact_out(down, x, w.gate)
        return down
    if gate_op == "sigmoid_mul":
        if not sm70_ops.has_qwen38_shared_gate_sigmoid_mul():
            pytest.skip("qwen38_shared_gate_sigmoid_mul_out unavailable")
        sm70_ops.qwen38_shared_gate_sigmoid_mul_out(down, F.linear(x, w.gate))
        return down
    if gate_op in ("fn_dot_mul", "fn_mul"):
        if not has_sm70_flashnext_prefill_ops():
            pytest.skip("Flash-Next prefill extension unavailable")
        if gate_op == "fn_dot_mul":
            return torch.ops.vllm.qwen38_fn_shared_gate_dot_mul(down, x, w.gate)
        return torch.ops.vllm.qwen38_fn_shared_gate_mul(down, F.linear(x, w.gate))
    # What both Flash-Next operators compute while a CUDA graph is captured.
    return torch.sigmoid(F.linear(x, w.gate)) * down


@pytest.mark.parametrize(
    "gate_op", ["module", "exact", "sigmoid_mul", "fn_dot_mul", "fn_mul", "torch"]
)
def test_fused_shared_down_gate_add_is_within_the_stated_bound(
    gate_op, weights, decode
):
    _require(torch.ops._C, *FUSED_OPS[False])
    w13_fused, w2_fused = (getattr(torch.ops._C, name) for name in FUSED_OPS[False])
    dev = weights.router.device
    differing = total = 0
    for rows in ROWS:
        x = hidden(rows, 7000 + rows)
        act = weights.gate_up.forward_fused_silu_and_mul(x)
        # A real route plan and intermediate keep the W2 warps busy, while
        # zero routing weights leave only the shared term in the output.
        logits = torch.empty(rows, EXPERTS, dtype=torch.float16, device=dev)
        torch.ops._C.qwen38_router_batch_sm70_out(logits, x, weights.router_packed)
        topk = torch.empty(rows, TOP_K, dtype=torch.float32, device=dev)
        ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
        source = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
        plan = new_plan(dev)
        torch.ops._C.nvfp4_select_and_plan_sm70_out(topk, ids, source, *plan, logits)
        mid = torch.empty(rows * TOP_K, INTER, dtype=torch.float16, device=dev)
        w13_fused(
            mid,
            x,
            *bank(weights, "w13", False),
            ids.view(-1),
            *plan,
            8 if 6 <= rows <= 8 else 4,
            False,
        )
        assert torch.isfinite(mid).all()
        out = torch.empty(rows, HD, dtype=torch.float16, device=dev)
        w2_fused(
            out,
            mid,
            *bank(weights, "w2", False),
            torch.zeros_like(topk),
            *plan,
            x,
            act,
            weights.down,
            weights.gate,
        )
        ref = today_shared(gate_op, weights, x, act)
        torch.cuda.synchronize()
        ulps = (_ordinal(out) - _ordinal(ref)).abs()
        # Printed before any threshold so a failure still reports the data.
        print(
            f"{gate_op} m={rows}: FP16 ulp distance histogram (last bin is >= 8) "
            f"{torch.bincount(ulps.flatten().clamp(max=8), minlength=9).tolist()}"
        )
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)
        large = ref.abs() >= 2**-10
        assert int(ulps[large].max()) <= 2
        differing += int((ulps != 0).sum())
        total += ulps.numel()
    # One FP16 gate that rounds the other way moves a whole row, so the
    # fraction is taken over every row of the four batch sizes.
    assert differing / total < 0.05


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("rows", ROWS)
def test_handoff_cudagraph_replay_is_bit_equal_to_eager(
    rows, raw, overlap, weights, decode
):
    _require(torch.ops._C, *FUSED_OPS[raw])
    block = make_block(weights, raw=raw, overlap=overlap)
    x = hidden(rows, 9000 + 10 * rows + raw)
    for _ in range(3):
        decode(block, x)
    torch.cuda.synchronize()
    # With overlap the capture holds the auxiliary-stream fork and its join.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = decode(block, x)
    assert block.experts.runner.forwards == 0
    for scale in (0.0, 0.01, 0.25, 3.0):
        x.normal_(0, scale)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        replayed = captured.clone()
        eager = decode(block, x)
        torch.cuda.synchronize()
        assert torch.isfinite(replayed).all()
        assert torch.equal(_bits(replayed), _bits(eager))
    assert block.experts.runner.forwards == 0


def test_select_and_plan_rejects_nine_rows():
    # The fused range ends at M=8 because this launch does.
    import vllm._C  # noqa: F401

    _require(torch.ops._C, "nvfp4_select_and_plan_sm70_out")
    dev = torch.device("cuda")
    logits = torch.zeros(9, EXPERTS, dtype=torch.float16, device=dev)
    topk = torch.empty(9, TOP_K, dtype=torch.float32, device=dev)
    ids = torch.empty(9, TOP_K, dtype=torch.int32, device=dev)
    source = torch.empty(9, TOP_K, dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match=r"\[1\.\.8, 512\]"):
        torch.ops._C.nvfp4_select_and_plan_sm70_out(
            topk, ids, source, *new_plan(dev), logits
        )

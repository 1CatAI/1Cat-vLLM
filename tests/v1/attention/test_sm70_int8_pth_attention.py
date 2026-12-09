# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SM70 per-token-head INT8 KV cache routing and defaults."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.config.sm70_device_fakes import PROFILE_ONLY
from vllm.config.kernel import KernelConfig
from vllm.engine.arg_utils import _resolve_sm70_flash_v100_kv_cache_dtype_alias
from vllm.platforms import current_platform
from vllm.v1.attention.kv_codecs import INT8_PER_TOKEN_HEAD
from vllm.v1.attention.ops import sm70_grouped as grouped

pytestmark = pytest.mark.cpu_test


def test_sm70_default_kv_cache_dtype_resolves_to_int8_pth(monkeypatch):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    model_cfg = SimpleNamespace(
        is_attention_free=False,
        use_mla=False,
        runner_type="generate",
        hf_text_config=SimpleNamespace(),
    )
    kernel_cfg = KernelConfig()
    assert kernel_cfg.qsa_host_kv_dtype == "int8_per_token_head"

    dtype, from_ckpt = _resolve_sm70_flash_v100_kv_cache_dtype_alias(
        "auto",
        "auto",
        profile=PROFILE_ONLY,
        model_config=model_cfg,
        kernel_config=kernel_cfg,
        attention_backend=None,
    )
    assert dtype == "int8_per_token_head"
    assert not from_ckpt

    # A checkpoint FP8 directive that reaches this resolver is kept and marked
    # as coming from the checkpoint. In create_engine_config the resolver runs
    # first and returns ("fp8", True); VllmConfig.__post_init__ resets that
    # directive to "auto" afterwards when checkpoint_kv_quant_allowed() is
    # false, which it is on Volta and Turing.
    dtype_ckpt, from_ckpt2 = _resolve_sm70_flash_v100_kv_cache_dtype_alias(
        "auto",
        "fp8",
        profile=PROFILE_ONLY,
        model_config=model_cfg,
        kernel_config=kernel_cfg,
        attention_backend="FLASH_ATTN_V100",
    )
    assert (dtype_ckpt, from_ckpt2) == ("fp8", True)

    # Explicit overrides remain untouched.
    assert _resolve_sm70_flash_v100_kv_cache_dtype_alias(
        "float16",
        "float16",
        profile=PROFILE_ONLY,
        model_config=model_cfg,
        kernel_config=kernel_cfg,
    ) == ("float16", False)
    assert _resolve_sm70_flash_v100_kv_cache_dtype_alias(
        "fp8_e4m3",
        "fp8_e4m3",
        profile=PROFILE_ONLY,
        model_config=model_cfg,
        kernel_config=kernel_cfg,
    ) == ("fp8_e4m3", False)
    assert _resolve_sm70_flash_v100_kv_cache_dtype_alias(
        "int8",
        "int8",
        profile=PROFILE_ONLY,
        model_config=model_cfg,
        kernel_config=kernel_cfg,
    ) == ("int8_per_token_head", False)

    # Host-KV QSA keeps device stub cache on auto while host KV uses INT8.
    host_kv_cfg = KernelConfig(qsa_host_kv=True)
    assert _resolve_sm70_flash_v100_kv_cache_dtype_alias(
        "auto",
        "auto",
        profile=PROFILE_ONLY,
        model_config=model_cfg,
        kernel_config=host_kv_cfg,
    ) == ("auto", False)


def test_grouped_contract_admits_int8_per_token_head():
    dev = torch.device("cuda:0")

    class Spec:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype
            self.device = dev
            self.ndim = len(shape)

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 64

        def stride(self, dim=None):
            s = []
            step = 1
            for d in reversed(self.shape):
                s.append(step)
                step *= d
            res = tuple(reversed(s))
            return res if dim is None else res[dim]

    op = SimpleNamespace(
        request_query_rows=(2, 3, 4, 5, 6, 7, 8),
        max_batch_size=16,
        multi_kv_heads=True,
        runtime_pages=True,
    )
    inst = SimpleNamespace(
        flash_attn_grouped_e4m3_fp32_paged=op,
        kv_cache_dtype="int8_per_token_head",
        use_smallq_decode_xqa=True,
        _flash_v100_window_size=lambda **kw: (-1, -1),
    )
    q = Spec((12, 12, 256), torch.float16)
    out = Spec((12, 12, 256), torch.float16)
    k_i8 = Spec((10, 544, 2, 256), torch.int8)
    v_i8 = Spec((10, 544, 2, 256), torch.int8)
    k_u8 = Spec((10, 544, 2, 256), torch.uint8)
    row_bt = Spec((12, 10), torch.int32)
    lengths = Spec((12,), torch.int32)
    meta = SimpleNamespace(
        block_table=Spec((4, 10), torch.int32),
        seq_lens=Spec((4,), torch.int32),
        causal=True,
        query_start_loc_cpu=torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32),
    )
    assert grouped.grouped_e4m3_fp32_allowed(
        inst, q, k_i8, v_i8, row_bt, lengths, meta, out=out, partition_size_hint=None
    )
    assert not grouped.grouped_e4m3_fp32_allowed(
        inst, q, k_u8, v_i8, row_bt, lengths, meta, out=out, partition_size_hint=None
    )
    assert grouped.GROUPED_CONTRACTS[INT8_PER_TOKEN_HEAD].codec is INT8_PER_TOKEN_HEAD


def test_triton_ensure_scale_caches_preserves_fused_writer_scales():
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.attention.kv_codecs import split_per_token_head_kv_cache

    head_size = 256
    carrier = torch.zeros((2, 2, 16, 2, head_size + 4), dtype=torch.int8)
    _, _, ks, vs = split_per_token_head_kv_cache(carrier, head_size)

    # Simulate a fused KV writer (e.g. sm70_qwen38_qk_norm_rope_cache) populating
    # real per-token-head scales before TritonAttentionImpl ever binds views.
    expected_k = torch.linspace(0.03, 0.09, ks.numel(), dtype=torch.float32).view_as(ks)
    expected_v = torch.linspace(0.10, 0.50, vs.numel(), dtype=torch.float32).view_as(vs)
    ks.copy_(expected_k)
    vs.copy_(expected_v)

    impl = TritonAttentionImpl.__new__(TritonAttentionImpl)
    impl.head_size = head_size
    impl._key_cache_view = None
    impl._value_cache_view = None
    impl._k_scale_cache = None
    impl._v_scale_cache = None
    impl._pth_cache_key = None

    impl._ensure_scale_caches(carrier)

    assert impl._k_scale_cache is not None
    assert impl._v_scale_cache is not None
    assert torch.equal(impl._k_scale_cache, expected_k)
    assert torch.equal(impl._v_scale_cache, expected_v)


def test_sm70_qk_rope_int8_sanitizes_nonfinite_and_uses_rne():
    import inspect

    from vllm.model_executor.layers.attention import sm70_qwen38_qk_rope

    src = inspect.getsource(sm70_qwen38_qk_rope)
    assert "tldevice.rint(" in src
    assert "_sanitize_fp16_finite(" in src
    assert "pf = _sanitize_fp16_finite(" in src
    assert "value = _sanitize_fp16_finite(" in src


def test_fp8_bridge_kv_pad_fallback_refreshes_cu_q(monkeypatch):
    from vllm.v1.attention.backends.flash_v100 import prefill as prefill_mod

    recorded_calls: list[dict[str, object]] = []

    def fake_uniform_cu_seqlens(q, *, batch_size, query_len, kv_len):
        return (
            torch.tensor([0, query_len], dtype=torch.int32),
            torch.tensor([0, kv_len], dtype=torch.int32),
        )

    def fake_try_dense_or_paged(
        query,
        key,
        value,
        *,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        out,
        seqused_k=None,
        block_table=None,
    ):
        recorded_calls.append(
            {
                "is_paged": block_table is not None,
                "q_shape": tuple(query.shape),
                "cu_q_end": int(cu_seqlens_q[-1].item()),
                "max_seqlen_q": int(max_seqlen_q),
                "max_seqlen_k": int(max_seqlen_k),
            }
        )
        # First call (dense) declines; second call (paged) accepts.
        if block_table is None:
            return None
        return out

    def fake_pad(query, out, key_out, value_out, *, seq_len, plan):
        padded_q = torch.zeros(
            (query.shape[0], query.shape[1] + 5, query.shape[2], query.shape[3]),
            dtype=query.dtype,
        )
        padded_out = torch.zeros_like(padded_q)
        return padded_q, padded_out, 2, 3

    monkeypatch.setattr(
        prefill_mod._dense_prefill, "uniform_cu_seqlens", fake_uniform_cu_seqlens
    )
    monkeypatch.setattr(
        prefill_mod._dense_prefill,
        "try_sm70_fa2_d256_prefill",
        fake_try_dense_or_paged,
    )
    monkeypatch.setattr(prefill_mod, "pad_fp8_bridge_query", fake_pad)

    q_len, seq_len, block_size, hq, hkv, d = 11, 29, 16, 6, 1, 256
    key_out = torch.zeros((4, block_size, hkv, d), dtype=torch.float16)
    value_out = torch.zeros_like(key_out)
    out_bt = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    monkeypatch.setattr(
        prefill_mod._dense_prefill,
        "get_fp8_prefill_bridge_workspace",
        lambda *args, **kw: (key_out, value_out, out_bt),
    )
    plan = SimpleNamespace(
        max_kv_tokens=64,
        max_query_tokens=64,
        head_groups=1,
    )
    impl = SimpleNamespace(
        scale=d**-0.5,
        kv_codec=INT8_PER_TOKEN_HEAD,
        fp8_bridge_head_groups=1,
        fp8_bridge_workspace_plan=plan,
        int8_pth_paged_kv_to_fp16=lambda *args: None,
        flash_attn_prefill_paged=lambda *args, **kw: pytest.fail(
            "unexpected fallback to flash_attn_prefill_paged"
        ),
    )
    query = torch.zeros((1, q_len, hq, d), dtype=torch.float16)
    carrier = torch.zeros((4, 2, block_size, hkv, d + 4), dtype=torch.int8)
    from vllm.v1.attention.kv_codecs import split_per_token_head_kv_cache

    kc, vc, _, _ = split_per_token_head_kv_cache(carrier, d)
    bt = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    out = torch.zeros_like(query)

    result = prefill_mod._run_fp8_prefill_bridge(
        impl,
        query=query,
        key_cache=kc,
        value_cache=vc,
        block_table=bt,
        seq_lens=seq_lens,
        seq_len=seq_len,
        k_scale=1.0,
        v_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        out=out,
    )

    assert result is not None
    out_tensor, exact = result
    assert exact is True
    assert out_tensor is out
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["is_paged"] is False
    assert recorded_calls[0]["cu_q_end"] == q_len + 5
    assert recorded_calls[1]["is_paged"] is True
    assert recorded_calls[1]["q_shape"] == (1, q_len, hq, d)
    assert recorded_calls[1]["cu_q_end"] == q_len
    assert recorded_calls[1]["max_seqlen_q"] == q_len
    assert recorded_calls[1]["max_seqlen_k"] == seq_len

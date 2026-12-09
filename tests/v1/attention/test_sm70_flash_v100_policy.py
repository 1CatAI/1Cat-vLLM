# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for SM70 FlashAttention-V100 routing policy."""

import sys
import types
import weakref
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests.config.sm70_device_fakes import PROFILE_ONLY

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VLLM_C_EXTENSIONS = ("vllm._C", "vllm._C_stable_libtorch")


@pytest.fixture
def local_flash_v100_model(tmp_path: Path) -> Callable[[], str]:
    def make_model() -> str:
        model_dir = tmp_path / "flash-v100-test-model"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "config.json").write_text(
            """
{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 1024,
  "intermediate_size": 4096,
  "num_hidden_layers": 1,
  "num_attention_heads": 4,
  "num_key_value_heads": 1,
  "head_dim": 256,
  "vocab_size": 32000,
  "max_position_embeddings": 2048,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "rope_theta": 10000.0
}
""",
            encoding="utf-8",
        )
        return str(model_dir)

    return make_model


def _load_selector():
    for module_name in VLLM_C_EXTENSIONS:
        sys.modules.setdefault(module_name, types.ModuleType(module_name))

    import vllm.envs as envs
    from vllm.platforms import cuda as cuda_platform
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    envs.disable_envs_cache()
    cuda_platform._get_backend_priorities.cache_clear()
    return (
        cuda_platform._get_backend_priorities,
        DeviceCapability,
        AttentionBackendEnum,
    )


@pytest.fixture(autouse=True)
def clear_backend_priority_cache():
    _get_backend_priorities, _, _ = _load_selector()
    _get_backend_priorities.cache_clear()
    yield
    _get_backend_priorities, _, _ = _load_selector()
    _get_backend_priorities.cache_clear()


def test_sm70_flash_v100_priority_default_on(monkeypatch):
    monkeypatch.delenv("VLLM_SM70_FLASH_ATTN_V100", raising=False)
    _get_backend_priorities, DeviceCapability, AttentionBackendEnum = _load_selector()

    backends = _get_backend_priorities(
        use_mla=False,
        device_capability=DeviceCapability(major=7, minor=0),
    )

    assert backends[:2] == [
        AttentionBackendEnum.FLASH_ATTN_V100,
        AttentionBackendEnum.TRITON_ATTN,
    ]
    assert AttentionBackendEnum.FLASH_ATTN not in backends


def test_split_paged_kv_cache_prefers_standard_axis_for_two_blocks():
    from vllm.v1.attention.backends.flash_attn_v100 import _split_paged_kv_cache

    kv_cache = torch.empty((2, 2, 4, 1, 8), dtype=torch.float16)
    kv_cache[:, 0].fill_(3)
    kv_cache[:, 1].fill_(7)

    key_cache, value_cache = _split_paged_kv_cache(kv_cache)

    assert torch.equal(key_cache, kv_cache[:, 0])
    assert torch.equal(value_cache, kv_cache[:, 1])


def test_sm70_mla_prefill_rejects_unsupported_configs(monkeypatch):
    from vllm.v1.attention.backends.mla.prefill import flash_attn as mod

    monkeypatch.setattr(mod, "_is_sm70_flash_v100_platform", lambda: True)
    monkeypatch.setattr(mod, "_flash_v100_dense_prefill_lse_usable", lambda: True)
    # The generic CUDA predicate can report a stub as available. SM70 selection
    # must remain independent of it.
    monkeypatch.setattr(mod, "is_flash_attn_varlen_func_available", lambda: True)
    capability = SimpleNamespace(major=7, minor=0)

    def reasons(dtype=torch.float16, qk_head_dim=256, v_head_dim=256):
        config = SimpleNamespace(
            dtype=dtype,
            is_r1_compatible=False,
            qk_head_dim=qk_head_dim,
            v_head_dim=v_head_dim,
        )
        return mod.FlashAttnPrefillBackend.validate_configuration(capability, config)

    assert reasons() == []
    assert any(
        "uniform" in reason for reason in reasons(qk_head_dim=192, v_head_dim=128)
    )
    assert any(
        "no compiled kernel" in reason
        for reason in reasons(qk_head_dim=80, v_head_dim=80)
    )
    assert any("requires float16" in reason for reason in reasons(dtype=torch.bfloat16))


def test_sm70_mla_selector_extracts_uniform_head_dims():
    from vllm.v1.attention.backends.mla.prefill.selector import _mla_head_dims

    hf_text_config = SimpleNamespace(
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf_text_config)
    )

    assert _mla_head_dims(vllm_config) == (256, 256)


def test_sm70_mla_prefill_accepts_equal_independent_causal_metadata(monkeypatch):
    from vllm.v1.attention.backends import flash_attn_v100 as flash_mod
    from vllm.v1.attention.backends.mla.prefill import flash_attn as mod

    monkeypatch.setattr(mod, "_is_sm70_flash_v100_platform", lambda: True)
    monkeypatch.setattr(mod, "_flash_v100_dense_prefill_lse_usable", lambda: True)

    calls = []

    def dense_lse(query, key, value, output, softmax_lse, *args, **kwargs):
        calls.append((args, kwargs))
        output.copy_(value.expand_as(output))
        softmax_lse.zero_()
        return output, softmax_lse

    monkeypatch.setattr(flash_mod, "flash_v100_dense_prefill_lse", dense_lse)
    impl = object.__new__(mod.FlashAttnPrefillBackend)
    impl.flash_attn_varlen_func = lambda *args, **kwargs: pytest.fail(
        "SM70 MLA prefill fell through to the unsupported FA2 stub"
    )

    query = torch.zeros((3, 1, 256), dtype=torch.float16)
    key = torch.zeros_like(query)
    value = torch.ones_like(query)
    cu_q = torch.tensor([0, 3], dtype=torch.int32)
    cu_k = cu_q.clone()

    output, lse = impl._flash_attn_varlen_diff_headdims(
        query,
        key,
        value,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        causal=True,
        return_softmax_lse=True,
    )

    assert len(calls) == 1
    assert torch.equal(output, value)
    assert torch.count_nonzero(lse) == 0


def test_sm70_flash_v100_priority_can_be_disabled(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_FLASH_ATTN_V100", "0")
    _get_backend_priorities, DeviceCapability, AttentionBackendEnum = _load_selector()

    backends = _get_backend_priorities(
        use_mla=False,
        device_capability=DeviceCapability(major=7, minor=0),
    )

    assert backends[:3] == [
        AttentionBackendEnum.FLASH_ATTN,
        AttentionBackendEnum.FLASHINFER,
        AttentionBackendEnum.TRITON_ATTN,
    ]
    assert AttentionBackendEnum.FLASH_ATTN_V100 not in backends


def test_flash_v100_priority_is_sm70_only(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_FLASH_ATTN_V100", "1")
    _get_backend_priorities, DeviceCapability, AttentionBackendEnum = _load_selector()

    backends = _get_backend_priorities(
        use_mla=False,
        device_capability=DeviceCapability(major=7, minor=5),
    )

    # Turing: FLASH_ATTN via the sm75 FA2 build, then TRITON_ATTN. FlashInfer is
    # not offered on 7.5 (its paged prefill fails with "invalid argument").
    assert backends[:3] == [
        AttentionBackendEnum.FLASH_ATTN,
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.FLEX_ATTENTION,
    ]
    assert AttentionBackendEnum.FLASHINFER not in backends
    assert AttentionBackendEnum.FLASH_ATTN_V100 not in backends


def test_sm70_fa2_d256_prefill_env_is_default_on(monkeypatch):
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_FLASH_V100_FA2_D256_PREFILL", raising=False)
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_FA2_D256_PREFILL is True

    monkeypatch.setenv("VLLM_FLASH_V100_FA2_D256_PREFILL", "0")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_FA2_D256_PREFILL is False


def test_sm70_d256_gqa_architecture_env_is_default_on(monkeypatch):
    import vllm.envs as envs

    name = "VLLM_FLASH_V100_PREFILL_D256_GQA_ARCH_128K_EXPERIMENTAL"
    monkeypatch.delenv(name, raising=False)
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_PREFILL_D256_GQA_ARCH_128K_EXPERIMENTAL is True

    monkeypatch.setenv(name, "0")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_PREFILL_D256_GQA_ARCH_128K_EXPERIMENTAL is False


def test_sm70_d256_gqa_v37_env_is_default_off(monkeypatch):
    import vllm.envs as envs

    name = "VLLM_FLASH_V100_PREFILL_D256_GQA_V37"
    monkeypatch.delenv(name, raising=False)
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_PREFILL_D256_GQA_V37 is False

    monkeypatch.setenv(name, "1")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_PREFILL_D256_GQA_V37 is True


def test_sm70_e4m3_batch_xqa_env_contract(monkeypatch):
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_FLASH_V100_E4M3_BATCH_XQA", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_E4M3_BATCH_XQA_OPTIMIZED", raising=False)
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_E4M3_BATCH_XQA is True
    assert envs.VLLM_FLASH_V100_E4M3_BATCH_XQA_OPTIMIZED is True

    monkeypatch.setenv("VLLM_FLASH_V100_E4M3_BATCH_XQA", "0")
    monkeypatch.setenv("VLLM_FLASH_V100_E4M3_BATCH_XQA_OPTIMIZED", "0")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_E4M3_BATCH_XQA is False
    assert envs.VLLM_FLASH_V100_E4M3_BATCH_XQA_OPTIMIZED is False


def test_sm70_mixed_prefill_decode_rows_env_is_default_on(monkeypatch):
    import vllm.envs as envs

    name = "VLLM_FLASH_V100_PREFILL_PREFIX_DECODE_ROWS"
    monkeypatch.delenv(name, raising=False)
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_PREFILL_PREFIX_DECODE_ROWS is True

    monkeypatch.setenv(name, "0")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_PREFILL_PREFIX_DECODE_ROWS is False


def test_sm70_e5m2_decode_fast_route_envs_are_default_on(monkeypatch):
    import vllm.envs as envs

    names = (
        "VLLM_FLASH_V100_XQA_E5M2_G6_DUAL_CTA",
        "VLLM_FLASH_V100_XQA_E5M2_G6_SPLIT_REDUCE",
        "VLLM_FLASH_V100_XQA_E5M2_PARTITION_PAGE_IDS",
        "VLLM_FLASH_V100_XQA_E5M2_PAIR_LOAD",
        "VLLM_FLASH_V100_XQA_E5M2_BATCH_WIDE_LOAD",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_E5M2_P1024_BEGIN", raising=False)
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_XQA_E5M2_G6_DUAL_CTA is True
    assert envs.VLLM_FLASH_V100_XQA_E5M2_G6_SPLIT_REDUCE is True
    assert envs.VLLM_FLASH_V100_XQA_E5M2_PARTITION_PAGE_IDS is True
    assert envs.VLLM_FLASH_V100_XQA_E5M2_PAIR_LOAD is True
    assert envs.VLLM_FLASH_V100_XQA_E5M2_BATCH_WIDE_LOAD is True
    assert envs.VLLM_FLASH_V100_XQA_E5M2_P1024_BEGIN == 61633

    for name in names:
        monkeypatch.setenv(name, "0")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_XQA_E5M2_G6_DUAL_CTA is False
    assert envs.VLLM_FLASH_V100_XQA_E5M2_G6_SPLIT_REDUCE is False
    assert envs.VLLM_FLASH_V100_XQA_E5M2_PARTITION_PAGE_IDS is False
    assert envs.VLLM_FLASH_V100_XQA_E5M2_PAIR_LOAD is False
    assert envs.VLLM_FLASH_V100_XQA_E5M2_BATCH_WIDE_LOAD is False

    monkeypatch.setenv("VLLM_FLASH_V100_XQA_E5M2_P1024_BEGIN", "49152")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_XQA_E5M2_P1024_BEGIN == 49152


def test_sm70_flash_v100_fp8_alias_resolves_to_e4m3(monkeypatch):
    import vllm.engine.arg_utils as arg_utils
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_SM70_FLASH_ATTN_V100", raising=False)
    envs.disable_envs_cache()
    monkeypatch.setattr(
        arg_utils, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )

    assert (
        arg_utils._resolve_sm70_flash_v100_kv_cache_dtype_alias(
            "fp8", "fp8", profile=PROFILE_ONLY
        )[0]
        == "fp8_e4m3"
    )
    assert (
        arg_utils._resolve_sm70_flash_v100_kv_cache_dtype_alias(
            "fp8_e5m2", "fp8_e5m2", profile=PROFILE_ONLY
        )[0]
        == "fp8_e5m2"
    )
    assert (
        arg_utils._resolve_sm70_flash_v100_kv_cache_dtype_alias(
            "fp8_e4m3", "fp8_e4m3", profile=PROFILE_ONLY
        )[0]
        == "fp8_e4m3"
    )
    assert (
        arg_utils._resolve_sm70_flash_v100_kv_cache_dtype_alias(
            "auto", "fp8_e4m3", profile=PROFILE_ONLY
        )[0]
        == "fp8_e4m3"
    )


def test_fp8_alias_keeps_upstream_e4m3_semantics_without_sm70_flash(
    monkeypatch,
):
    import vllm.engine.arg_utils as arg_utils
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_SM70_FLASH_ATTN_V100", "0")
    envs.disable_envs_cache()
    monkeypatch.setattr(
        arg_utils, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )

    assert (
        arg_utils._resolve_sm70_flash_v100_kv_cache_dtype_alias(
            "fp8", "fp8", profile=PROFILE_ONLY
        )[0]
        == "fp8"
    )


def test_fp8_alias_is_not_rewritten_outside_nvidia_cuda(monkeypatch):
    import vllm.engine.arg_utils as arg_utils
    import vllm.envs as envs
    from tests.config.sm70_device_fakes import (
        install_cuda_platform,
        placement_config,
    )
    from vllm.platforms.runtime_defaults import profile_devices

    monkeypatch.delenv("VLLM_SM70_FLASH_ATTN_V100", raising=False)
    envs.disable_envs_cache()
    platform = install_cuda_platform(monkeypatch, [(7, 0)], is_cuda=False)
    platform.get_device_capability = lambda device_id=None: pytest.fail(
        "non-CUDA platforms must not query an NVIDIA capability"
    )
    cfg = placement_config()
    profile = profile_devices(cfg.parallel_config, cfg.device_config.device)

    assert (
        arg_utils._resolve_sm70_flash_v100_kv_cache_dtype_alias(
            "fp8", "fp8", profile=profile
        )[0]
        == "fp8"
    )


def test_sm70_prefill_gather_dense_env_is_default_on(monkeypatch):
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_FLASH_V100_PREFILL_GATHER_DENSE", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_PREFILL_GATHER_DENSE_MIN_Q", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_PREFILL_GATHER_DENSE_MIN_KV", raising=False)
    envs.disable_envs_cache()

    assert envs.VLLM_FLASH_V100_PREFILL_GATHER_DENSE is True
    assert envs.VLLM_FLASH_V100_PREFILL_GATHER_DENSE_MIN_Q == 4096
    assert envs.VLLM_FLASH_V100_PREFILL_GATHER_DENSE_MIN_KV == 8192

    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_GATHER_DENSE", "0")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_PREFILL_GATHER_DENSE is False


def test_sm70_gemma_long_prefill_fused_env_is_default_on(monkeypatch):
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_SM70_GEMMA_LONG_PREFILL_FUSED", raising=False)
    envs.disable_envs_cache()
    assert envs.VLLM_SM70_GEMMA_LONG_PREFILL_FUSED is True

    monkeypatch.setenv("VLLM_SM70_GEMMA_LONG_PREFILL_FUSED", "0")
    envs.disable_envs_cache()
    assert envs.VLLM_SM70_GEMMA_LONG_PREFILL_FUSED is False


def test_sm70_prefill_dense_splitkv3_env_is_default_on(monkeypatch):
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3_MIN_KV", raising=False)
    monkeypatch.delenv(
        "VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3_Q8000_EXPERIMENTAL",
        raising=False,
    )
    envs.disable_envs_cache()

    assert envs.VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3 is True
    assert envs.VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3_MIN_KV == 32768
    assert envs.VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3_Q8000_EXPERIMENTAL is False

    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3", "0")
    envs.disable_envs_cache()
    assert envs.VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3 is False


def test_prefill_gather_dense_does_not_require_generic_dense_op(monkeypatch):
    import vllm.envs as envs
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    def paged_prefill(*args, **kwargs):
        raise AssertionError("constructor test must not execute the paged op")

    monkeypatch.setattr(
        flash_v100,
        "_get_flash_ops",
        lambda: (
            None,
            None,
            None,
            None,
            None,
            paged_prefill,
            None,
            None,
            None,
        ),
    )
    monkeypatch.setattr(
        flash_v100,
        "_get_fp8_e5m2_paged_kv_bridge_op",
        lambda: None,
    )
    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_GATHER_DENSE", "1")
    envs.disable_envs_cache()
    try:
        impl = flash_v100.FlashAttnV100Impl(
            num_heads=4,
            head_size=256,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
        )
    finally:
        envs.disable_envs_cache()

    assert impl.use_flash_v100_prefill_paged is True
    assert impl.use_flash_v100_prefill_contig_dense is False
    assert impl.use_flash_v100_prefill_gather_dense is True


def test_flash_v100_normalizes_resolved_float16_cache_dtype(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setattr(flash_v100, "_get_flash_ops", lambda: (None,) * 9)
    monkeypatch.setattr(
        flash_v100,
        "_get_fp8_e5m2_paged_kv_bridge_op",
        lambda: None,
    )

    impl = flash_v100.FlashAttnV100Impl(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="float16",
    )

    assert impl.kv_cache_dtype == "auto"


def test_prefill_gather_dense_reorders_random_pages_and_reuses_workspace(
    monkeypatch,
):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setattr(flash_v100, "_prefill_gather_dense_workspaces", {})
    key_cache = torch.arange(5 * 4 * 2, dtype=torch.float16).reshape(5, 4, 1, 2)
    value_cache = key_cache + 100
    block_table = torch.tensor([3, 1, 4], dtype=torch.int32)

    first = flash_v100._gather_paged_kv_to_exact_dense(
        key_cache,
        value_cache,
        block_table,
        seq_len=10,
    )
    assert first is not None
    key_dense, value_dense = first
    expected_key = torch.cat((key_cache[3], key_cache[1], key_cache[4]))[:10]
    expected_value = torch.cat((value_cache[3], value_cache[1], value_cache[4]))[:10]
    assert key_dense.shape == (1, 10, 1, 2)
    assert torch.equal(key_dense.squeeze(0), expected_key)
    assert torch.equal(value_dense.squeeze(0), expected_value)
    first_ptr = key_dense.data_ptr()

    second = flash_v100._gather_paged_kv_to_exact_dense(
        key_cache,
        value_cache,
        block_table,
        seq_len=8,
    )
    assert second is not None
    assert second[0].data_ptr() == first_ptr


def test_prefill_gather_dense_accepts_interleaved_kv_views(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setattr(flash_v100, "_prefill_gather_dense_workspaces", {})
    kv_cache = torch.arange(5 * 2 * 4 * 2, dtype=torch.float16).reshape(5, 2, 4, 1, 2)
    key_cache, value_cache = kv_cache.unbind(1)
    block_table = torch.tensor([3, 1, 4], dtype=torch.int32)

    assert key_cache.is_contiguous() is False
    gathered = flash_v100._gather_paged_kv_to_exact_dense(
        key_cache,
        value_cache,
        block_table,
        seq_len=10,
    )

    assert gathered is not None
    key_dense, value_dense = gathered
    expected_key = torch.cat((key_cache[3], key_cache[1], key_cache[4]))[:10]
    expected_value = torch.cat((value_cache[3], value_cache[1], value_cache[4]))[:10]
    assert torch.equal(key_dense.squeeze(0), expected_key)
    assert torch.equal(value_dense.squeeze(0), expected_value)


def test_prefill_gather_dense_falls_back_when_workspace_is_out_of_memory(
    monkeypatch,
):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    key_cache = torch.empty((5, 4, 1, 2), dtype=torch.float16)
    monkeypatch.setattr(flash_v100, "_prefill_gather_dense_workspaces", {})
    monkeypatch.setattr(flash_v100, "_warned_prefill_gather_oom", False)

    def raise_oom(*args, **kwargs):
        raise torch.OutOfMemoryError("expected test OOM")

    monkeypatch.setattr(flash_v100.torch, "empty", raise_oom)

    assert flash_v100._get_prefill_gather_dense_workspace(key_cache, 3) is None
    assert flash_v100._warned_prefill_gather_oom is True


def _assert_growth_releases_previous_workspace(
    *,
    cache: dict,
    grow: "Callable[[], object]",
) -> None:
    """Growth must drop the old buffers before allocating the larger ones.

    Holding the previous workspace across the growing allocation makes both
    resident at once, which is what upstream FlashMLA hit in vLLM #56902: the
    grown allocation can then fail on the memory its own predecessor owns.
    """
    assert len(cache) == 1
    previous = next(iter(cache.values()))
    alive = weakref.ref(previous[0])
    del previous

    observed: dict[str, bool] = {}
    real_empty = torch.empty

    def probe(*args, **kwargs):
        observed.setdefault("previous_alive", alive() is not None)
        return real_empty(*args, **kwargs)

    with mock.patch.object(torch, "empty", probe):
        grow()

    assert observed["previous_alive"] is False, (
        "previous workspace was still resident while the grown one was allocated"
    )


def test_prefill_gather_dense_growth_releases_previous_workspace(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    cache: dict = {}
    monkeypatch.setattr(flash_v100, "_prefill_gather_dense_workspaces", cache)
    key_cache = torch.empty((8, 4, 1, 2), dtype=torch.float16)

    assert flash_v100._get_prefill_gather_dense_workspace(key_cache, 2) is not None
    _assert_growth_releases_previous_workspace(
        cache=cache,
        grow=lambda: flash_v100._get_prefill_gather_dense_workspace(key_cache, 6),
    )


def test_prefill_gather_dense_growth_stops_at_block_table_width(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    cache: dict = {}
    monkeypatch.setattr(flash_v100, "_prefill_gather_dense_workspaces", cache)
    key_cache = torch.empty((32, 4, 1, 2), dtype=torch.float16)

    assert (
        flash_v100._get_prefill_gather_dense_workspace(key_cache, 8, max_blocks=10)
        is not None
    )
    assert next(iter(cache.values()))[0].shape[0] == 8

    # Doubling would reserve 16 pages, but only 10 are ever addressable.
    assert (
        flash_v100._get_prefill_gather_dense_workspace(key_cache, 9, max_blocks=10)
        is not None
    )
    assert next(iter(cache.values()))[0].shape[0] == 10


def test_fp8_prefill_bridge_growth_releases_previous_workspace(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    cache: dict = {}
    monkeypatch.setattr(flash_v100, "_fp8_prefill_bridge_workspaces", cache)
    monkeypatch.setattr(flash_v100, "FP8_PREFILL_BRIDGE_PAGE_SIZE", 4)
    key_cache = torch.empty((8, 4, 1, 2), dtype=torch.uint8)

    assert flash_v100._get_fp8_prefill_bridge_workspace(key_cache, 2) is not None
    _assert_growth_releases_previous_workspace(
        cache=cache,
        grow=lambda: flash_v100._get_fp8_prefill_bridge_workspace(key_cache, 6),
    )


def test_fp8_prefill_bridge_tail_growth_releases_previous_workspace(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    cache: dict = {}
    monkeypatch.setattr(flash_v100, "_fp8_prefill_bridge_tail_workspaces", cache)
    query = torch.empty((1, 8, 2, 4), dtype=torch.float16)

    assert flash_v100._get_fp8_prefill_bridge_tail_workspace(query, 4) is not None
    _assert_growth_releases_previous_workspace(
        cache=cache,
        grow=lambda: flash_v100._get_fp8_prefill_bridge_tail_workspace(query, 12),
    )


def test_workspace_growth_retries_once_after_releasing_cached_blocks(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    cache: dict = {}
    monkeypatch.setattr(flash_v100, "_prefill_gather_dense_workspaces", cache)
    monkeypatch.setattr(flash_v100, "_warned_prefill_gather_oom", False)
    key_cache = torch.empty((8, 4, 1, 2), dtype=torch.float16)

    attempts = {"count": 0}
    real_empty = torch.empty

    def fail_first(*args, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise torch.OutOfMemoryError("expected test OOM")
        return real_empty(*args, **kwargs)

    with mock.patch.object(torch, "empty", fail_first):
        workspace = flash_v100._get_prefill_gather_dense_workspace(key_cache, 3)
        warned = flash_v100._warned_prefill_gather_oom

    assert workspace is not None
    assert attempts["count"] == 2
    assert warned is False


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, True),
        ({"q_len": 2048}, False),
        ({"seq_len": 4096}, False),
        ({"seq_len": 8224}, True),
        ({"seq_len": 8225}, False),
        ({"num_seqs": 2}, True),
        ({"q_len": 8192, "seq_len": 8192, "num_seqs": 2}, True),
        ({"q_len": 8001, "seq_len": 128032, "num_seqs": 2}, True),
        ({"q_len": 8001, "seq_len": 128008}, False),
        ({"causal": False}, False),
    ],
)
def test_prefill_gather_dense_policy_is_evidence_bounded(overrides, expected):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = object.__new__(FlashAttnV100Impl)
    impl.use_flash_v100_prefill_gather_dense = True
    impl.prefill_gather_dense_min_q = 4096
    impl.prefill_gather_dense_min_kv = 8192
    key_cache = torch.empty((12, 784, 1, 256), dtype=torch.float16)
    value_cache = torch.empty_like(key_cache)
    kwargs = {
        "q_len": 4096,
        "seq_len": 8192,
        "head_dim": 256,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "causal": True,
        "window_size": (-1, -1),
        "num_seqs": 1,
        **overrides,
    }

    assert impl._should_use_prefill_gather_dense(**kwargs) is expected


def test_prefix_prefill_gathered_exact_dense_supports_multi_request_batch(
    monkeypatch,
):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = object.__new__(FlashAttnV100Impl)
    impl.num_heads = 6
    impl.num_kv_heads = 1
    impl.head_size = 256
    impl.scale = 0.0625
    impl.sliding_window = None
    impl.prefix_anchored_decode_window = None
    impl.kv_cache_dtype = "auto"
    impl.use_flash_v100_decode = False
    impl.use_decode_paged_prefill = False
    impl.smallq_decode_max_query_len = 0
    impl.smallq_decode_max_model_len = 0
    impl.use_flash_v100_prefill_paged = True
    impl.use_flash_v100_prefill_bfla = False
    impl.use_flash_v100_prefill_splitkv = False
    impl.use_flash_v100_prefill_contig_dense = True
    impl.prefill_contig_dense_allow_copy = False
    impl.prefill_contig_dense_min_q = 1536
    impl.prefill_contig_dense_min_kv = 8192
    impl.use_flash_v100_prefill_gather_dense = True
    impl.prefill_gather_dense_min_q = 4096
    impl.prefill_gather_dense_min_kv = 8192
    impl.use_fp8_prefill_bridge = False
    impl.flash_attn_prefill_paged_bfla = None
    impl.flash_attn_prefill_paged_splitkv = None
    impl.flash_attn_bhmd_func = None
    impl.flash_attn_func = None

    num_seqs = 2
    query_len = 8192
    seq_len = 8192
    page_size = 784
    num_pages = (seq_len + page_size - 1) // page_size
    query = torch.empty((num_seqs * query_len, 6, 256), dtype=torch.float16)
    output = torch.empty_like(query)
    key_cache = torch.empty(
        (num_seqs * num_pages, page_size, 1, 256), dtype=torch.float16
    )
    value_cache = torch.empty_like(key_cache)
    block_table = torch.stack(
        [
            torch.arange(
                (i + 1) * num_pages - 1,
                i * num_pages - 1,
                -1,
                dtype=torch.int32,
            )
            for i in range(num_seqs)
        ]
    )
    seq_lens = torch.full((num_seqs,), seq_len, dtype=torch.int32)
    query_start_loc = torch.arange(
        0,
        (num_seqs + 1) * query_len,
        query_len,
        dtype=torch.int32,
    )
    metadata = SimpleNamespace(
        causal=True,
        num_actual_tokens=num_seqs * query_len,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        block_table=block_table,
        ddtree_parent_ids=None,
        ddtree_num_tree_tokens_cpu=None,
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    routes: list[str] = []
    dense_calls = 0

    def exact_dense(query_arg, key_arg, value_arg, **kwargs):
        nonlocal dense_calls
        dense_calls += 1
        assert query_arg.shape == (1, query_len, 6, 256)
        assert key_arg.shape == (1, seq_len, 1, 256)
        assert value_arg.shape == key_arg.shape
        kwargs["out"].fill_(5)
        return kwargs["out"]

    def unexpected_paged(*args, **kwargs):
        raise AssertionError("eligible long prefill must not call the paged kernel")

    monkeypatch.setattr(flash_v100, "_prefill_gather_dense_workspaces", {})
    monkeypatch.setattr(
        flash_v100,
        "_get_sm70_splitd_d256_ops",
        lambda: (object(), object()),
    )
    monkeypatch.setattr(flash_v100, "_try_sm70_fa2_d256_prefill", exact_dense)
    monkeypatch.setattr(flash_v100, "_record_route", routes.append)
    monkeypatch.setattr(
        flash_v100,
        "_uniform_cu_seqlens",
        lambda *args, **kwargs: (
            torch.tensor([0, query_len], dtype=torch.int32),
            torch.tensor([0, seq_len], dtype=torch.int32),
        ),
    )
    impl.flash_attn_prefill_paged = unexpected_paged

    result = impl._flash_v100_prefill_with_prefix(
        layer,
        query,
        None,
        None,
        (key_cache, value_cache),
        metadata,
        output,
    )

    assert result is output
    assert torch.equal(output, torch.full_like(output, 5))
    assert dense_calls == num_seqs
    assert routes == ["prefill_prefix_gather_splitd_d256"] * num_seqs


def test_sm70_splitd_d256_loader_requires_exact_ops(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    fake_interface = types.ModuleType("vllm.vllm_flash_attn.flash_attn_interface")
    fake_package = types.ModuleType("vllm.vllm_flash_attn")
    fake_package.__dict__["flash_attn_interface"] = fake_interface
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", fake_package)
    monkeypatch.setitem(
        sys.modules,
        "vllm.vllm_flash_attn.flash_attn_interface",
        fake_interface,
    )

    fake_ops = SimpleNamespace(_vllm_fa2_C=SimpleNamespace())
    warnings: list[str] = []
    monkeypatch.setattr(flash_v100, "torch", SimpleNamespace(ops=fake_ops))
    monkeypatch.setattr(
        flash_v100.logger,
        "warning_once",
        lambda message, *args: warnings.append(message % args),
    )
    monkeypatch.setattr(flash_v100, "_sm70_splitd_d256_ops_checked", False)
    monkeypatch.setattr(flash_v100, "_sm70_splitd_d256_ops", None)
    assert flash_v100._get_sm70_splitd_d256_ops() is None
    assert len(warnings) == 1
    assert "sm70_d256_splitd_n32_dense_fwd" in warnings[0]

    dense = object()
    paged = object()
    fake_ops._vllm_fa2_C.sm70_d256_splitd_n32_dense_fwd = dense
    fake_ops._vllm_fa2_C.sm70_d256_splitd_n32_paged_fwd = paged
    monkeypatch.setattr(flash_v100, "_sm70_splitd_d256_ops_checked", False)
    assert flash_v100._get_sm70_splitd_d256_ops() == (dense, paged, None)

    splitkv3 = object()
    fake_ops._vllm_fa2_C.sm70_d256_splitd_n32_dense_splitkv3_fwd = splitkv3
    monkeypatch.setattr(flash_v100, "_sm70_splitd_d256_ops_checked", False)
    assert flash_v100._get_sm70_splitd_d256_ops() == (dense, paged, splitkv3)


def test_sm70_splitd_d256_loader_accepts_explicit_sidecar(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    fake_interface = types.ModuleType("vllm.vllm_flash_attn.flash_attn_interface")
    fake_package = types.ModuleType("vllm.vllm_flash_attn")
    fake_package.__dict__["flash_attn_interface"] = fake_interface
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", fake_package)
    monkeypatch.setitem(
        sys.modules,
        "vllm.vllm_flash_attn.flash_attn_interface",
        fake_interface,
    )

    namespace = SimpleNamespace()
    loaded: list[str] = []

    def load_library(path: str) -> None:
        loaded.append(path)
        namespace.sm70_d256_splitd_n32_dense_fwd = "dense"
        namespace.sm70_d256_splitd_n32_paged_fwd = "paged"

    fake_ops = SimpleNamespace(
        _vllm_fa2_C=namespace,
        load_library=load_library,
    )
    monkeypatch.setattr(flash_v100, "torch", SimpleNamespace(ops=fake_ops))
    monkeypatch.setenv("VLLM_SM70_FA2_D256_LIBRARY", "/tmp/stable-fa2.so")
    monkeypatch.setattr(flash_v100, "_sm70_splitd_d256_ops_checked", False)
    monkeypatch.setattr(flash_v100, "_sm70_splitd_d256_ops", None)

    assert flash_v100._get_sm70_splitd_d256_ops() == (
        "dense",
        "paged",
        None,
    )
    assert loaded == ["/tmp/stable-fa2.so"]


@pytest.mark.parametrize("v37", [False, True])
def test_sm70_d256_gqa_architecture_loader_is_optional(monkeypatch, v37):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_D256_GQA_V37", str(int(v37)))

    fake_interface = types.ModuleType("vllm.vllm_flash_attn.flash_attn_interface")
    fake_package = types.ModuleType("vllm.vllm_flash_attn")
    fake_package.__dict__["flash_attn_interface"] = fake_interface
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", fake_package)
    monkeypatch.setitem(
        sys.modules,
        "vllm.vllm_flash_attn.flash_attn_interface",
        fake_interface,
    )

    architecture = object()
    fake_ops = SimpleNamespace(
        _vllm_fa2_C=SimpleNamespace(
            sm70_d256_gqa_architecture_fwd=architecture,
            sm70_d256_gqa_v37_fwd=architecture,
            sm70_d256_gqa_accumulation_bits=lambda: 32,
        )
    )
    monkeypatch.setattr(flash_v100, "torch", SimpleNamespace(ops=fake_ops))
    monkeypatch.setattr(
        flash_v100,
        "_sm70_d256_gqa_architecture_op_checked",
        False,
    )
    monkeypatch.setattr(flash_v100, "_sm70_d256_gqa_architecture_op", None)

    assert flash_v100._get_sm70_d256_gqa_architecture_op() is architecture
    monkeypatch.setattr(flash_v100, "_sm70_d256_gqa_architecture_op", architecture)
    assert flash_v100._get_sm70_d256_gqa_architecture_op() is architecture


@pytest.mark.parametrize("bits", [None, 16, 32])
@pytest.mark.parametrize("q8192", [False, True])
def test_sm70_architecture_rejects_stale_accumulation(monkeypatch, bits, q8192):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_D256_GQA_V37", "0")
    architecture = object()
    native = SimpleNamespace(
        sm70_d256_gqa_architecture_fwd=architecture,
        sm70_d256_gqa_architecture_q8192_fwd=architecture,
    )
    if bits is not None:
        native.sm70_d256_gqa_accumulation_bits = lambda: bits
    monkeypatch.setattr(
        flash_v100, "torch", SimpleNamespace(ops=SimpleNamespace(_vllm_fa2_C=native))
    )
    name = "_sm70_d256_gqa_architecture" + ("_q8192" if q8192 else "") + "_op"
    monkeypatch.setattr(flash_v100, name, None)
    monkeypatch.setattr(flash_v100, name + "_checked", False)
    loader = getattr(flash_v100, "_get" + name)
    assert loader() is (architecture if bits == 32 else None)
    monkeypatch.setattr(flash_v100, name, architecture if bits == 32 else None)
    assert loader() is (architecture if bits == 32 else None)


def test_prefill_dense_splitkv3_workspace_reuses_exact_shape(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setattr(flash_v100, "_prefill_dense_splitkv3_workspaces", {})
    query = torch.empty((1, 2, 3, 4), dtype=torch.float16)

    first = flash_v100._get_prefill_dense_splitkv3_workspace(query)
    second = flash_v100._get_prefill_dense_splitkv3_workspace(query)

    assert first is not None
    assert second is not None
    assert first[0].shape == (3, 1, 2, 3, 4)
    assert first[1].shape == (3, 1, 2, 3)
    assert first[0].data_ptr() == second[0].data_ptr()
    assert first[1].data_ptr() == second[1].data_ptr()


def test_prefill_dense_splitkv3_workspace_oom_falls_back(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    query = torch.empty((1, 2, 3, 4), dtype=torch.float16)
    monkeypatch.setattr(flash_v100, "_prefill_dense_splitkv3_workspaces", {})
    monkeypatch.setattr(flash_v100, "_warned_prefill_dense_splitkv3_oom", False)

    def raise_oom(*args, **kwargs):
        raise torch.OutOfMemoryError

    monkeypatch.setattr(flash_v100.torch, "empty", raise_oom)

    assert flash_v100._get_prefill_dense_splitkv3_workspace(query) is None
    assert flash_v100._warned_prefill_dense_splitkv3_oom is True


def test_prefill_dense_splitkv3_policy_is_exact_shape_bounded(monkeypatch):
    import vllm.envs as envs
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3", "1")
    envs.disable_envs_cache()
    query = torch.empty((1, 4096, 6, 256), dtype=torch.float16, device="meta")
    key = torch.empty((1, 65536, 1, 256), dtype=torch.float16, device="meta")
    key_32k = torch.empty((1, 32768, 1, 256), dtype=torch.float16, device="meta")
    key_16k = torch.empty((1, 16384, 1, 256), dtype=torch.float16, device="meta")
    query_8k = torch.empty((1, 8000, 6, 256), dtype=torch.float16, device="meta")
    query_8192 = torch.empty((1, 8192, 6, 256), dtype=torch.float16, device="meta")

    assert flash_v100._should_use_prefill_dense_splitkv3(
        query,
        key,
        max_seqlen_q=4096,
        max_seqlen_k=65536,
        splitkv3_op=object(),
    )
    assert flash_v100._should_use_prefill_dense_splitkv3(
        query,
        key_32k,
        max_seqlen_q=4096,
        max_seqlen_k=32768,
        splitkv3_op=object(),
    )
    assert not flash_v100._should_use_prefill_dense_splitkv3(
        query,
        key_16k,
        max_seqlen_q=4096,
        max_seqlen_k=16384,
        splitkv3_op=object(),
    )
    assert not flash_v100._should_use_prefill_dense_splitkv3(
        query[:, :, :4],
        key,
        max_seqlen_q=4096,
        max_seqlen_k=65536,
        splitkv3_op=object(),
    )
    assert not flash_v100._should_use_prefill_dense_splitkv3(
        query_8k,
        key,
        max_seqlen_q=8000,
        max_seqlen_k=65536,
        splitkv3_op=object(),
    )

    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_DENSE_SPLITKV3_Q8000_EXPERIMENTAL", "1")
    envs.disable_envs_cache()
    assert flash_v100._should_use_prefill_dense_splitkv3(
        query_8k,
        key,
        max_seqlen_q=8000,
        max_seqlen_k=65536,
        splitkv3_op=object(),
    )
    assert not flash_v100._should_use_prefill_dense_splitkv3(
        query_8192,
        key,
        max_seqlen_q=8192,
        max_seqlen_k=65536,
        splitkv3_op=object(),
    )


def test_prefill_d256_gqa_architecture_policy_accepts_q8192_and_aligned_kv(
    monkeypatch,
):
    import vllm.envs as envs
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_D256_GQA_V37", "0")
    name = "VLLM_FLASH_V100_PREFILL_D256_GQA_ARCH_128K_EXPERIMENTAL"
    query = torch.empty((1, 8000, 6, 256), dtype=torch.float16, device="meta")
    query_8192 = torch.empty((1, 8192, 6, 256), dtype=torch.float16, device="meta")
    key = torch.empty((1, 128000, 1, 256), dtype=torch.float16, device="meta")
    value = torch.empty_like(key)

    monkeypatch.setenv(name, "0")
    envs.disable_envs_cache()
    assert not flash_v100._should_use_prefill_d256_gqa_architecture(
        query,
        key,
        value,
        max_seqlen_q=8000,
        max_seqlen_k=128000,
        softmax_scale=0.0625,
        architecture_op=object(),
    )

    monkeypatch.delenv(name, raising=False)
    envs.disable_envs_cache()
    for kv_len in range(16000, 256001, 8000):
        family_key = torch.empty(
            (1, kv_len, 1, 256), dtype=torch.float16, device="meta"
        )
        assert flash_v100._should_use_prefill_d256_gqa_architecture(
            query,
            family_key,
            torch.empty_like(family_key),
            max_seqlen_q=8000,
            max_seqlen_k=kv_len,
            softmax_scale=0.0625,
            architecture_op=object(),
        )
    for q_len, kv_len in ((8000, 12000), (8000, 128032), (8192, 262144)):
        family_query = torch.empty(
            (1, q_len, 6, 256), dtype=torch.float16, device="meta"
        )
        family_key = torch.empty(
            (1, kv_len, 1, 256), dtype=torch.float16, device="meta"
        )
        assert flash_v100._should_use_prefill_d256_gqa_architecture(
            family_query,
            family_key,
            torch.empty_like(family_key),
            max_seqlen_q=q_len,
            max_seqlen_k=kv_len,
            softmax_scale=0.0625,
            architecture_op=object(),
        )
    first_chunk_key = torch.empty((1, 8000, 1, 256), dtype=torch.float16, device="meta")
    assert flash_v100._should_use_prefill_d256_gqa_architecture(
        query,
        first_chunk_key,
        torch.empty_like(first_chunk_key),
        max_seqlen_q=8000,
        max_seqlen_k=8000,
        softmax_scale=0.0625,
        architecture_op=object(),
    )
    key_aligned_to_32 = torch.empty(
        (1, 128032, 1, 256), dtype=torch.float16, device="meta"
    )
    assert flash_v100._should_use_prefill_d256_gqa_architecture(
        query_8192,
        key_aligned_to_32,
        torch.empty_like(key_aligned_to_32),
        max_seqlen_q=8192,
        max_seqlen_k=128032,
        softmax_scale=0.0625,
        architecture_op=object(),
    )
    assert not flash_v100._should_use_prefill_d256_gqa_architecture(
        query[:, :7999],
        key,
        value,
        max_seqlen_q=7999,
        max_seqlen_k=128000,
        softmax_scale=0.0625,
        architecture_op=object(),
    )
    assert not flash_v100._should_use_prefill_d256_gqa_architecture(
        query,
        key[:, :127999],
        value[:, :127999],
        max_seqlen_q=8000,
        max_seqlen_k=127999,
        softmax_scale=0.0625,
        architecture_op=object(),
    )
    query_8193 = torch.empty((1, 8193, 6, 256), dtype=torch.float16, device="meta")
    assert not flash_v100._should_use_prefill_d256_gqa_architecture(
        query_8193,
        key,
        value,
        max_seqlen_q=8193,
        max_seqlen_k=128000,
        softmax_scale=0.0625,
        architecture_op=object(),
    )
    key_too_long = torch.empty((1, 262176, 1, 256), dtype=torch.float16, device="meta")
    assert not flash_v100._should_use_prefill_d256_gqa_architecture(
        query_8192,
        key_too_long,
        torch.empty_like(key_too_long),
        max_seqlen_q=8192,
        max_seqlen_k=262176,
        softmax_scale=0.0625,
        architecture_op=object(),
    )
    assert not flash_v100._should_use_prefill_d256_gqa_architecture(
        query,
        key,
        value,
        max_seqlen_q=8000,
        max_seqlen_k=128000,
        softmax_scale=1.0,
        architecture_op=object(),
    )


@pytest.mark.parametrize("query_len", [8001, 8065, 8192])
def test_sm70_79t_dispatch_keeps_q8000_core_and_exact_leading_fringe(query_len):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    architecture_calls = []
    dense_calls = []

    def architecture_op(query, key, value, out, softmax_scale, causal):
        architecture_calls.append((query.shape, key.shape, softmax_scale, causal))
        out.fill_(7)
        return out

    def dense_op(query, key, value, out, softmax_scale, causal):
        dense_calls.append((query.shape, key.shape, softmax_scale, causal))
        out.fill_(3)
        return out

    kv_len = 16384
    query = torch.zeros((1, query_len, 6, 1), dtype=torch.float16)
    key = torch.zeros((1, kv_len, 1, 1), dtype=torch.float16)
    value = torch.zeros_like(key)
    out = torch.empty_like(query)

    result = flash_v100._run_sm70_d256_gqa_79t_dispatch(
        query,
        key,
        value,
        out,
        softmax_scale=0.0625,
        architecture_op=architecture_op,
        dense_op=dense_op,
    )

    fringe_len = query_len - 8000
    padded_fringe_len = ((fringe_len + 63) // 64) * 64
    assert result is out
    assert architecture_calls == [
        (torch.Size([1, 8000, 6, 1]), key.shape, 0.0625, True)
    ]
    assert dense_calls == [
        (
            torch.Size([1, padded_fringe_len, 6, 1]),
            torch.Size([1, kv_len - 8000, 1, 1]),
            0.0625,
            True,
        )
    ]
    assert torch.all(out[:, :fringe_len] == 3)
    assert torch.all(out[:, fringe_len:] == 7)


@pytest.mark.parametrize("query_len", [8001, 8191, 8192])
def test_sm70_79t_q8192_dispatch_leading_pads_mixed_chunks(query_len):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    calls = []

    def architecture_op(query, key, value, out, softmax_scale, causal):
        calls.append((query.clone(), key.shape, softmax_scale, causal))
        out.fill_(11)
        return out

    query = torch.ones((1, query_len, 6, 1), dtype=torch.float16)
    key = torch.zeros((1, 16384, 1, 1), dtype=torch.float16)
    value = torch.zeros_like(key)
    out = torch.empty_like(query)

    result = flash_v100._run_sm70_d256_gqa_79t_q8192_dispatch(
        query,
        key,
        value,
        out,
        softmax_scale=0.0625,
        architecture_q8192_op=architecture_op,
    )

    padded_query, key_shape, scale, causal = calls[0]
    leading_padding = 8192 - query_len
    assert result is out
    assert padded_query.shape == (1, 8192, 6, 1)
    assert torch.all(padded_query[:, :leading_padding] == 0)
    assert torch.all(padded_query[:, leading_padding:] == 1)
    assert key_shape == key.shape
    assert scale == 0.0625
    assert causal is True
    assert torch.all(out == 11)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_prefill_d256_gqa_architecture_oom_uses_dense_fallback(monkeypatch):
    import vllm.envs as envs
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    if torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("SM70/V100 is required")

    name = "VLLM_FLASH_V100_PREFILL_D256_GQA_ARCH_128K_EXPERIMENTAL"
    monkeypatch.delenv(name, raising=False)
    envs.disable_envs_cache()
    monkeypatch.setattr(flash_v100, "_is_cuda_graph_capturing", lambda _: False)

    dense_calls = 0

    def dense_op(query, key, value, out, softmax_scale, causal):
        nonlocal dense_calls
        dense_calls += 1
        out.fill_(3)
        return out

    def architecture_oom(*args, **kwargs):
        raise torch.OutOfMemoryError("expected architecture workspace OOM")

    monkeypatch.setattr(
        flash_v100,
        "_get_sm70_splitd_d256_ops",
        lambda: (dense_op, object(), None),
    )
    monkeypatch.setattr(
        flash_v100,
        "_get_sm70_d256_gqa_architecture_op",
        lambda: architecture_oom,
    )
    monkeypatch.setattr(flash_v100, "_warned_prefill_d256_gqa_architecture_oom", False)

    query = torch.zeros((1, 8000, 6, 256), dtype=torch.float16, device="cuda")
    key = torch.zeros((1, 40000, 1, 256), dtype=torch.float16, device="cuda")
    value = torch.zeros_like(key)
    out = torch.zeros_like(query)
    cu_seqlens_q = torch.tensor([0, 8000], dtype=torch.int32, device="cuda")
    cu_seqlens_k = torch.tensor([0, 40000], dtype=torch.int32, device="cuda")

    result = flash_v100._try_sm70_fa2_d256_prefill(
        query,
        key,
        value,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=8000,
        max_seqlen_k=40000,
        softmax_scale=0.0625,
        causal=True,
        window_size=(-1, -1),
        out=out,
    )

    assert result is not None
    assert result.data_ptr() == out.data_ptr()
    assert dense_calls == 1
    assert torch.all(out == 3)
    assert flash_v100._warned_prefill_d256_gqa_architecture_oom is True


def test_dense_prefill_restores_uniform_batch_view_for_exact_splitd(monkeypatch):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    monkeypatch.setattr(
        flash_v100,
        "_get_flash_ops",
        lambda: (object(), None, None, None, None, None, None, None, None),
    )
    calls: list[tuple[int, ...]] = []

    def fake_splitd(query, key, value, **kwargs):
        calls.append(tuple(query.shape))
        assert query.data_ptr() == flat_query.data_ptr()
        assert key.data_ptr() == flat_key.data_ptr()
        assert value.data_ptr() == flat_value.data_ptr()
        return kwargs["out"]

    routes: list[str] = []
    monkeypatch.setattr(flash_v100, "_try_sm70_fa2_d256_prefill", fake_splitd)
    monkeypatch.setattr(flash_v100, "_record_route", routes.append)

    seq_len = 1024
    flat_query = torch.empty((seq_len, 2, 256), dtype=torch.float16)
    flat_key = torch.empty((seq_len, 2, 256), dtype=torch.float16)
    flat_value = torch.empty((seq_len, 2, 256), dtype=torch.float16)
    output = torch.empty_like(flat_query)
    cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32)

    result = flash_v100.flash_v100_dense_prefill(
        query=flat_query,
        key=flat_key,
        value=flat_value,
        output=output,
        query_start_loc=cu_seqlens,
        query_start_loc_device=cu_seqlens,
        num_actual_tokens=seq_len,
        softmax_scale=0.125,
    )

    assert result is output
    assert calls == [(1, seq_len, 2, 256)]
    assert routes == ["prefill_dense_splitd_d256"]


def test_flash_v100_prefill_live_token_mismatch_uses_prefix_path(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_PREFILL_USE_TRITON", raising=False)
    monkeypatch.setenv("VLLM_FLASH_V100_ALLOW_TRITON_FALLBACK", "0")
    monkeypatch.setenv("VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q", "16")

    impl = FlashAttnV100Impl(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl.use_flash_v100 = True
    impl.use_flash_v100_decode = True

    calls: list[str] = []

    def fail_dense(*args, **kwargs):
        calls.append("dense")
        raise AssertionError("dense prefill path should not be selected")

    def hit_prefix(*args, **kwargs):
        calls.append("prefix")
        return args[-1]

    impl._flash_v100_prefill = fail_dense  # type: ignore[method-assign]
    impl._flash_v100_prefill_with_prefix = hit_prefix  # type: ignore[method-assign]
    impl._maybe_compare_triton_output = lambda *args, **kwargs: None  # type: ignore[method-assign]

    query = torch.zeros((1, 4, 256), dtype=torch.float16)
    key = torch.zeros((1, 1, 256), dtype=torch.float16)
    value = torch.zeros((1, 1, 256), dtype=torch.float16)
    output = torch.zeros((1, 4, 256), dtype=torch.float16)
    kv_cache = torch.zeros((2, 1, 16, 1, 256), dtype=torch.float16)

    attn_metadata = SimpleNamespace(
        max_query_len=15,
        max_seq_len=15,
        num_actual_tokens=15,
        query_start_loc=torch.tensor([0, 15], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 15], dtype=torch.int32),
        seq_lens=torch.tensor([15], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([15], dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        causal=True,
        max_model_len=262144,
    )
    layer = SimpleNamespace(
        _k_scale_float=1.0,
        _v_scale_float=1.0,
        layer_name="language_model.model.layers.3.self_attn.attn",
    )

    result = impl.forward(
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == ["prefix"]


def test_flash_v100_cudagraph_capture_keeps_cpu_metadata(local_flash_v100_model):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=256,
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[15], query_lens=[15]),
        block_size=16,
        device=torch.device("cpu"),
    )

    attn_metadata = builder.build_for_cudagraph_capture(common)

    assert torch.equal(attn_metadata.query_start_loc_cpu, common.query_start_loc_cpu)
    assert torch.equal(attn_metadata.seq_lens_cpu, common.seq_lens_cpu)
    assert attn_metadata.causal is True


def test_flash_v100_decode_shape_hints_stay_backend_local(
    local_flash_v100_model,
):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=2048,
        max_num_seqs=1,
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[1025], query_lens=[1]),
        block_size=16,
        device=torch.device("cpu"),
    )

    runtime_metadata = builder.build(0, common)
    assert runtime_metadata.flash_v100_decode_max_seq_len_hint == 1025
    assert runtime_metadata.flash_v100_decode_workspace_seq_capacity_hint is None

    capture_metadata = builder.build_for_cudagraph_capture(common)
    assert capture_metadata.flash_v100_decode_max_seq_len_hint == 1025
    assert capture_metadata.flash_v100_decode_workspace_seq_capacity_hint == 1025
    assert capture_metadata.flash_v100_static_decode_seq_hint == 1025


def test_flash_v100_capture_decode_workspace_covers_graph_max_seq_len(
    local_flash_v100_model,
):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=2048,
        max_num_seqs=1,
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[1025], query_lens=[1]),
        block_size=16,
        device=torch.device("cpu"),
    )
    common.max_seq_len = 2048
    common.block_table_tensor = torch.zeros(
        (1, 2048 // 16),
        dtype=torch.int32,
        device=torch.device("cpu"),
    )

    capture_metadata = builder.build_for_cudagraph_capture(common)

    assert capture_metadata.flash_v100_decode_max_seq_len_hint == 1025
    assert capture_metadata.flash_v100_decode_workspace_seq_capacity_hint == 2048
    assert capture_metadata.flash_v100_static_decode_seq_hint == 2048


def test_flash_v100_smallq_cudagraph_metadata_uses_persistent_buffers(
    monkeypatch,
    local_flash_v100_model,
):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    monkeypatch.setenv("VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q", "16")

    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=256,
        max_num_seqs=2,
    )
    vllm_config.compilation_config.cudagraph_capture_sizes = [1, 2, 4]
    vllm_config.compilation_config.max_cudagraph_capture_size = 4
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )

    capture_common = create_common_attn_metadata(
        BatchSpec(seq_lens=[4], query_lens=[4]),
        block_size=16,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )
    capture_metadata = builder.build_for_cudagraph_capture(capture_common)
    capture_block_ptr = capture_metadata.smallq_decode_block_table.data_ptr()
    capture_lens_ptr = capture_metadata.smallq_decode_seq_lens.data_ptr()

    assert torch.equal(
        capture_metadata.smallq_decode_seq_lens,
        torch.tensor(
            [1, 2, 3, 4],
            dtype=torch.int32,
            device=capture_metadata.smallq_decode_seq_lens.device,
        ),
    )

    runtime_common = create_common_attn_metadata(
        BatchSpec(seq_lens=[8], query_lens=[4]),
        block_size=16,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )
    runtime_metadata = builder.build(0, runtime_common)

    assert runtime_metadata.smallq_decode_block_table.data_ptr() == capture_block_ptr
    assert runtime_metadata.smallq_decode_seq_lens.data_ptr() == capture_lens_ptr
    assert torch.equal(
        runtime_metadata.smallq_decode_seq_lens,
        torch.tensor([5, 6, 7, 8], dtype=torch.int32),
    )
    assert torch.equal(
        runtime_metadata.smallq_decode_block_table,
        runtime_common.block_table_tensor.repeat_interleave(
            torch.tensor([4], dtype=torch.int32),
            dim=0,
        ),
    )


def test_flash_v100_smallq_capture_can_bound_workspace_to_context_bucket(
    monkeypatch,
    local_flash_v100_model,
):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    monkeypatch.setenv("VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q", "16")
    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=2048,
        max_num_seqs=1,
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[1024], query_lens=[5]),
        block_size=16,
        device=torch.device("cpu"),
    )
    common.max_seq_len = 1024
    common.block_table_tensor = torch.zeros(
        (1, 2048), dtype=torch.int32, device=torch.device("cpu")
    )

    capture_metadata = builder.build_for_cudagraph_capture(common)

    # Capture normalizes the active small-query rows to q=5; the graph key's
    # bounded common max_seq_len controls the static workspace independently.
    assert capture_metadata.smallq_decode_max_seq_len_hint == 5
    assert capture_metadata.smallq_decode_workspace_seq_capacity_hint == 1024


def test_flash_v100_smallq_context_bucket_can_preserve_partition_size(
    monkeypatch,
    local_flash_v100_model,
):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    monkeypatch.setenv("VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q", "16")
    monkeypatch.setenv("VLLM_SM70_MTP_CONTEXT_BUCKET_PARTITION_SIZE", "1024")
    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=2048,
        max_num_seqs=1,
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[1024], query_lens=[5]),
        block_size=16,
        device=torch.device("cpu"),
    )
    common.max_seq_len = 1024
    common.block_table_tensor = torch.zeros(
        (1, 2048), dtype=torch.int32, device=torch.device("cpu")
    )

    capture_metadata = builder.build_for_cudagraph_capture(common)

    assert capture_metadata.smallq_decode_workspace_seq_capacity_hint == 1024
    assert capture_metadata.smallq_decode_partition_size_hint == 1024


def test_flash_v100_smallq_metadata_masks_cudagraph_padding(
    monkeypatch,
    local_flash_v100_model,
):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    monkeypatch.setenv("VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q", "16")

    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=256,
        max_num_seqs=3,
    )
    vllm_config.compilation_config.cudagraph_capture_sizes = [1, 2, 6]
    vllm_config.compilation_config.max_cudagraph_capture_size = 6
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )

    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[8, 7, 0], query_lens=[3, 2, 0]),
        block_size=16,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )
    common.num_actual_tokens = 6
    attn_metadata = builder.build(0, common)

    assert torch.equal(
        attn_metadata.smallq_decode_seq_lens,
        torch.tensor(
            [6, 7, 8, 6, 7, 0],
            dtype=torch.int32,
            device=attn_metadata.smallq_decode_seq_lens.device,
        ),
    )
    assert torch.equal(
        attn_metadata.smallq_decode_block_table[-1],
        torch.zeros_like(attn_metadata.smallq_decode_block_table[-1]),
    )


def test_flash_v100_smallq_replay_shape_overflow_fails_fast(
    monkeypatch,
    local_flash_v100_model,
):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    monkeypatch.setenv("VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q", "16")

    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=256,
        max_num_seqs=1,
    )
    vllm_config.compilation_config.cudagraph_capture_sizes = [1, 2]
    vllm_config.compilation_config.max_cudagraph_capture_size = 2
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )

    capture_common = create_common_attn_metadata(
        BatchSpec(seq_lens=[2], query_lens=[2]),
        block_size=16,
        device=torch.device("cpu"),
    )
    builder.build_for_cudagraph_capture(capture_common)

    runtime_common = create_common_attn_metadata(
        BatchSpec(seq_lens=[20], query_lens=[3]),
        block_size=16,
        device=torch.device("cpu"),
    )

    with pytest.raises(RuntimeError, match="persistent buffer capacity"):
        builder.build(0, runtime_common)


@pytest.mark.parametrize(
    ("max_num_seqs", "expected"),
    [
        (1, [1, 2]),
        (2, [1, 2]),
        (3, [1, 2, 3]),
        (4, [1, 2, 4]),
        (8, [1, 2, 4, 8]),
        (12, [1, 2, 4, 8, 12]),
        (16, [1, 2, 4, 8, 16]),
        (32, [1, 2, 4, 8, 16, 32]),
        (256, [1, 2, 4, 8, 16, 32]),
    ],
)
def test_sm70_nomtp_cudagraph_capture_sizes_cover_concurrency(
    max_num_seqs: int,
    expected: list[int],
):
    from vllm.config.vllm import _sm70_nomtp_cudagraph_capture_sizes

    assert _sm70_nomtp_cudagraph_capture_sizes(max_num_seqs) == expected


@pytest.mark.parametrize(
    ("max_num_seqs", "expected"),
    [
        (1, [5]),
        (2, [5, 10]),
        (4, [5, 10, 15, 20]),
        (6, [5, 10, 15, 20, 30]),
        (12, [5, 10, 15, 20, 30, 40, 60]),
        (16, [5, 10, 15, 20, 30, 40, 60, 80]),
        (32, [5, 10, 15, 20, 30, 40, 60, 80]),
    ],
)
def test_sm70_mtp_cudagraph_capture_sizes_cover_production_concurrency(
    max_num_seqs: int,
    expected: list[int],
):
    from vllm.config.vllm import _sm70_mtp_cudagraph_capture_sizes

    assert _sm70_mtp_cudagraph_capture_sizes(max_num_seqs, 5) == expected


def test_sm70_speculative_cudagraph_shapes_are_tp_independent_and_bounded():
    from vllm.config.vllm import _sm70_speculative_cudagraph_capture_sizes

    assert _sm70_speculative_cudagraph_capture_sizes(4, 5) == [
        1,
        2,
        4,
        5,
        8,
        9,
        10,
        15,
        18,
        20,
        64,
        96,
        128,
        160,
        192,
        256,
    ]
    # Verifier shapes stop at 32 requests; larger sizes are the mixed-step set.
    assert _sm70_speculative_cudagraph_capture_sizes(256, 5)[-1] == 256
    assert 32 * 5 in _sm70_speculative_cudagraph_capture_sizes(256, 5)
    assert 64 * 5 not in _sm70_speculative_cudagraph_capture_sizes(256, 5)
    for concurrency in (2, 4, 8, 16, 32):
        assert concurrency * 8 in _sm70_speculative_cudagraph_capture_sizes(32, 8)


def test_flash_v100_decode_query_does_not_attach_smallq_metadata(
    monkeypatch,
    local_flash_v100_model,
):
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_standard_kv_cache_spec,
        create_vllm_config,
    )
    from vllm.v1.attention.backends.flash_attn_v100 import (
        FlashAttnV100MetadataBuilder,
    )

    monkeypatch.setenv("VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q", "16")

    vllm_config = create_vllm_config(
        model_name=local_flash_v100_model(),
        max_model_len=256,
        max_num_seqs=1,
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)
    builder = FlashAttnV100MetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["language_model.model.layers.3.self_attn.attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )

    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[9], query_lens=[1]),
        block_size=16,
        device=torch.device("cpu"),
    )
    attn_metadata = builder.build(0, common)

    assert attn_metadata.smallq_decode_block_table is None
    assert attn_metadata.smallq_decode_seq_lens is None
    assert attn_metadata.smallq_query_start_loc is None


def test_flash_v100_smallq_forward_prefers_persistent_decode_metadata():
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = FlashAttnV100Impl(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )

    persistent_block_table = torch.tensor([[3], [3]], dtype=torch.int32)
    persistent_seq_lens = torch.tensor([8, 9], dtype=torch.int32)
    captured: dict[str, torch.Tensor] = {}

    def fake_decode(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        **kwargs,
    ):
        captured["block_table"] = block_table
        captured["seq_lens"] = seq_lens
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged = fake_decode  # type: ignore[method-assign]

    attn_metadata = SimpleNamespace(
        num_actual_tokens=2,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([9], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([9], dtype=torch.int32),
        block_table=torch.tensor([[7]], dtype=torch.int32),
        smallq_decode_block_table=persistent_block_table,
        smallq_decode_seq_lens=persistent_seq_lens,
        smallq_query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((2, 4, 256), dtype=torch.float16)
    output = torch.zeros((2, 4, 256), dtype=torch.float16)
    key_cache = torch.zeros((4, 16, 1, 256), dtype=torch.float16)
    value_cache = torch.zeros((4, 16, 1, 256), dtype=torch.float16)

    result = impl._flash_v100_small_query_prefill_as_decode(
        layer,
        query,
        key_cache,
        value_cache,
        attn_metadata,
        output,
        attn_metadata.query_start_loc,
        attn_metadata.seq_lens,
    )

    assert result is output
    assert captured["block_table"].data_ptr() == persistent_block_table.data_ptr()
    assert captured["seq_lens"].data_ptr() == persistent_seq_lens.data_ptr()
    assert torch.all(output == 1)


@pytest.mark.parametrize("query_len", [8, 16])
@pytest.mark.parametrize("page_size", [3296, 3456])
@pytest.mark.parametrize("kv_dtype", ["fp8_e5m2", "fp8_e4m3"])
def test_flash_v100_dflash2_grouped_verify_uses_original_request_metadata(
    query_len: int, page_size: int, kv_dtype: str
):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_dtype,
    )
    impl.use_dflash2_grouped_verify = True
    impl.dflash2_grouped_verify_max_query_tokens = 16
    captured: dict[str, object] = {}

    def grouped_verify(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        **kwargs,
    ):
        captured["block_table"] = block_table
        captured["seq_lens"] = seq_lens
        captured["one_pass"] = kwargs["one_pass"]
        kwargs["out"].fill_(1)

    impl.flash_attn_grouped_verify_paged = grouped_verify
    impl.flash_attn_decode_paged = lambda *args, **kwargs: pytest.fail(
        "exact DFlash2 grouped route fell through to independent rows"
    )
    original_block_table = torch.tensor([[7, 3]], dtype=torch.int32)
    original_seq_lens = torch.tensor([2056], dtype=torch.int32)
    attn_metadata = SimpleNamespace(
        num_actual_tokens=query_len,
        causal=True,
        is_dflash_selector_target=True,
        max_model_len=32768,
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
        seq_lens=original_seq_lens,
        block_table=original_block_table,
        smallq_decode_block_table=torch.zeros((query_len, 2), dtype=torch.int32),
        smallq_decode_seq_lens=torch.arange(2057 - query_len, 2057, dtype=torch.int32),
        smallq_query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=2.0)
    query = torch.zeros((query_len, 6, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    key_cache = torch.zeros((2, page_size, 1, 256), dtype=torch.uint8)
    value_cache = torch.zeros_like(key_cache)

    attn_metadata.max_model_len = 8192
    assert not impl._dflash2_grouped_verify_allowed(
        query,
        key_cache,
        value_cache,
        attn_metadata,
        num_query_tokens=query_len,
    )
    attn_metadata.max_model_len = 32768
    if kv_dtype == "fp8_e4m3":
        assert not impl._dflash2_grouped_verify_allowed(
            query,
            key_cache,
            value_cache,
            attn_metadata,
            num_query_tokens=query_len,
        )
        grouped_verify.supports_e4m3 = True  # type: ignore[attr-defined]
        assert not impl._dflash2_grouped_verify_allowed(
            query,
            key_cache,
            value_cache,
            attn_metadata,
            num_query_tokens=query_len,
        )
        return
    result = impl._flash_v100_small_query_prefill_as_decode(
        layer,
        query,
        key_cache,
        value_cache,
        attn_metadata,
        output,
        attn_metadata.query_start_loc,
        original_seq_lens,
    )

    assert result is output
    captured_block_table = captured["block_table"]
    captured_seq_lens = captured["seq_lens"]
    assert isinstance(captured_block_table, torch.Tensor)
    assert isinstance(captured_seq_lens, torch.Tensor)
    assert captured_block_table.data_ptr() == original_block_table.data_ptr()
    assert captured_seq_lens.data_ptr() == original_seq_lens.data_ptr()
    assert captured["one_pass"] is True
    assert torch.all(output == 1)


@pytest.mark.parametrize("page", [1648, 1728, 3296, 3456])
@pytest.mark.parametrize("native_available", [False, True])
def test_dflash2_e4m3_cannot_bypass_fp32_with_legacy_verifier(page, native_available):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=0.0625,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e4m3",
    )
    impl.use_dflash2_grouped_verify = True
    impl.use_smallq_decode_xqa = True
    impl.dflash2_grouped_verify_max_query_tokens = 16
    calls = []

    def legacy(*args, **kwargs):
        pytest.fail("E4M3 DFlash2 selected FP16 partial state")

    legacy.supports_e4m3 = True  # type: ignore[attr-defined]

    def precise(q, k, v, table, lengths, **kwargs):
        calls.append(("fp32", table, lengths))
        assert kwargs["k_scale"] == 0.5
        assert kwargs["v_scale"] == 1.25
        kwargs["out"].fill_(3)

    def scalar(q, k, v, table, lengths, **kwargs):
        calls.append(("scalar", table, lengths))
        kwargs["out"].fill_(2)

    impl.flash_attn_grouped_verify_paged = legacy
    impl.flash_attn_grouped_e4m3_fp32_paged = precise if native_available else None
    impl._call_flash_attn_decode_paged = scalar
    q = torch.zeros((8, 6, 256), dtype=torch.float16)
    kv = torch.zeros((2, page, 1, 256), dtype=torch.uint8)
    out = torch.empty_like(q)
    table = torch.tensor([[1, 0]], dtype=torch.int32)
    row_table = table.repeat(8, 1)
    # Padding must retain zero visibility rather than shift the causal boundary.
    lengths = torch.tensor(
        [2049, 2050, 2051, 2052, 2053, 2054, 0, 0], dtype=torch.int32
    )
    metadata = SimpleNamespace(
        num_actual_tokens=8,
        causal=True,
        is_dflash_selector_target=True,
        max_model_len=262144,
        block_table=table,
        seq_lens=torch.tensor([2054], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        smallq_decode_block_table=row_table,
        smallq_decode_seq_lens=lengths,
        smallq_query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
    )
    result = impl._flash_v100_small_query_prefill_as_decode(
        SimpleNamespace(_k_scale_float=0.5, _v_scale_float=1.25),
        q,
        kv,
        kv,
        metadata,
        out,
        metadata.query_start_loc,
        metadata.seq_lens,
    )
    assert result is out
    assert len(calls) == 1
    assert calls[0][0] == ("fp32" if native_available else "scalar")
    assert (
        calls[0][1].data_ptr() == (table if native_available else row_table).data_ptr()
    )
    assert calls[0][2].data_ptr() == lengths.data_ptr()
    assert bool((out == (3 if native_available else 2)).all())


def test_flash_v100_batched_grouped_workspace_preserves_single_request_layout():
    from flash_attn_v100.flash_attn_interface import _get_grouped_verify_workspace

    q8 = torch.empty((8, 6, 256), dtype=torch.float16, device="meta")
    q16 = torch.empty((16, 6, 256), dtype=torch.float16, device="meta")
    batched = torch.empty((32, 6, 256), dtype=torch.float16, device="meta")

    single_q8 = _get_grouped_verify_workspace(q8, 1)
    single_q16 = _get_grouped_verify_workspace(q16, 1)
    batch_q8 = _get_grouped_verify_workspace(batched, 4)

    assert tuple(single_q8.partial_out.shape) == (80, 8, 6, 256)
    assert tuple(single_q8.partial_lse.shape) == (80, 8, 6)
    assert tuple(single_q16.partial_out.shape) == (40, 16, 6, 256)
    assert tuple(single_q16.partial_lse.shape) == (40, 16, 6)
    assert tuple(batch_q8.partial_out.shape) == (4, 80, 8, 6, 256)
    assert tuple(batch_q8.partial_lse.shape) == (4, 80, 8, 6)


@pytest.mark.parametrize("batch_size", [2, 4, 8])
def test_flash_v100_dflash2_batched_grouped_verify_uses_exact_requests(
    batch_size: int,
):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e5m2",
    )
    impl.use_dflash2_grouped_verify = True
    impl.dflash2_grouped_verify_max_query_tokens = 16
    captured: dict[str, object] = {}

    def grouped_verify(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        **kwargs,
    ):
        captured["query"] = query
        captured["block_table"] = block_table
        captured["seq_lens"] = seq_lens
        kwargs["out"].fill_(1)

    impl.flash_attn_grouped_verify_paged = grouped_verify
    query_start_loc = torch.arange(0, (batch_size + 1) * 8, 8, dtype=torch.int32)
    original_block_table = torch.arange(batch_size * 2, dtype=torch.int32).view(
        batch_size, 2
    )
    original_seq_lens = torch.arange(2056, 2056 + batch_size, dtype=torch.int32)
    attn_metadata = SimpleNamespace(
        num_actual_tokens=batch_size * 8,
        num_reqs=batch_size,
        max_query_len=8,
        causal=True,
        is_dflash_selector_target=True,
        max_model_len=32768,
        query_start_loc=query_start_loc,
        seq_lens=original_seq_lens,
        block_table=original_block_table,
    )
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=2.0)
    query = torch.zeros((batch_size * 8, 6, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    key_cache = torch.zeros((2, 3296, 1, 256), dtype=torch.uint8)
    value_cache = torch.zeros_like(key_cache)

    impl.use_dflash2_batched_grouped_verify = False
    impl.dflash2_grouped_verify_request_major_abi_version = 1
    assert not impl._dflash2_grouped_verify_allowed(
        query,
        key_cache,
        value_cache,
        attn_metadata,
        num_query_tokens=batch_size * 8,
    )

    impl.use_dflash2_batched_grouped_verify = True
    impl.dflash2_grouped_verify_request_major_abi_version = 0
    assert not impl._dflash2_grouped_verify_allowed(
        query,
        key_cache,
        value_cache,
        attn_metadata,
        num_query_tokens=batch_size * 8,
    )

    impl.dflash2_grouped_verify_request_major_abi_version = 1
    result = impl._flash_v100_small_query_prefill_as_decode(
        layer,
        query,
        key_cache,
        value_cache,
        attn_metadata,
        output,
        query_start_loc,
        original_seq_lens,
    )

    assert result is output
    captured_query = captured["query"]
    captured_block_table = captured["block_table"]
    captured_seq_lens = captured["seq_lens"]
    assert isinstance(captured_query, torch.Tensor)
    assert isinstance(captured_block_table, torch.Tensor)
    assert isinstance(captured_seq_lens, torch.Tensor)
    assert captured_query.data_ptr() == query.data_ptr()
    assert captured_block_table.data_ptr() == original_block_table.data_ptr()
    assert captured_seq_lens.data_ptr() == original_seq_lens.data_ptr()
    assert tuple(captured_query.shape) == (batch_size * 8, 6, 256)
    assert tuple(captured_block_table.shape) == (batch_size, 2)
    assert tuple(captured_seq_lens.shape) == (batch_size,)
    assert torch.all(output == 1)


def test_flash_v100_dflash2_q16_falls_back_for_q8_native_binary():
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e5m2",
    )
    impl.use_dflash2_grouped_verify = True
    impl.dflash2_grouped_verify_max_query_tokens = 8
    impl.flash_attn_grouped_verify_paged = lambda *args, **kwargs: pytest.fail(
        "q16 must not enter a legacy q8 grouped-verifier binary"
    )
    impl.flash_attn_decode_paged_xqa = None
    captured: dict[str, torch.Tensor] = {}

    def decode(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        **kwargs,
    ):
        captured["block_table"] = block_table
        captured["seq_lens"] = seq_lens
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged = decode  # type: ignore[method-assign]
    persistent_block_table = torch.zeros((16, 2), dtype=torch.int32)
    persistent_seq_lens = torch.arange(2041, 2057, dtype=torch.int32)
    attn_metadata = SimpleNamespace(
        num_actual_tokens=16,
        causal=True,
        is_dflash_selector_target=True,
        max_model_len=32768,
        query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
        seq_lens=torch.tensor([2056], dtype=torch.int32),
        block_table=torch.tensor([[7, 3]], dtype=torch.int32),
        smallq_decode_block_table=persistent_block_table,
        smallq_decode_seq_lens=persistent_seq_lens,
        smallq_query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=2.0)
    query = torch.zeros((16, 6, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    key_cache = torch.zeros((2, 3456, 1, 256), dtype=torch.uint8)
    value_cache = torch.zeros_like(key_cache)

    assert not impl._dflash2_grouped_verify_allowed(
        query,
        key_cache,
        value_cache,
        attn_metadata,
        num_query_tokens=16,
    )
    result = impl._flash_v100_small_query_prefill_as_decode(
        layer,
        query,
        key_cache,
        value_cache,
        attn_metadata,
        output,
        attn_metadata.query_start_loc,
        attn_metadata.seq_lens,
    )

    assert result is output
    assert captured["block_table"].data_ptr() == persistent_block_table.data_ptr()
    assert captured["seq_lens"].data_ptr() == persistent_seq_lens.data_ptr()
    assert torch.all(output == 1)


def test_flash_v100_decode_forwards_shape_hints():
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = FlashAttnV100Impl(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )

    captured: dict[str, int | None] = {}

    def fake_decode(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        **kwargs,
    ):
        captured["max_seq_len_hint"] = kwargs.get("max_seq_len_hint")
        captured["workspace_seq_capacity_hint"] = kwargs.get(
            "workspace_seq_capacity_hint"
        )
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged = fake_decode  # type: ignore[method-assign]

    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([4097], dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=4097,
        flash_v100_decode_workspace_seq_capacity_hint=4097,
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((1, 4, 256), dtype=torch.float16)
    output = torch.zeros((1, 4, 256), dtype=torch.float16)
    kv_cache = torch.zeros((2, 4, 16, 1, 256), dtype=torch.float16)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert captured["max_seq_len_hint"] == 4097
    assert captured["workspace_seq_capacity_hint"] == 4097
    assert torch.all(output == 1)


def test_flash_v100_decode_uses_xqa_by_default_when_shape_supported(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_USE_XQA", raising=False)

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )

    calls: list[str] = []

    def hit_xqa(*args, **kwargs):
        calls.append("xqa")
        kwargs["out"].fill_(1)

    def fail_scalar(*args, **kwargs):
        raise AssertionError("scalar decode should not be selected")

    impl.flash_attn_decode_paged_xqa = hit_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = fail_scalar  # type: ignore[method-assign]

    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([4097], dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=4097,
        flash_v100_decode_workspace_seq_capacity_hint=4097,
        flash_v100_decode_active_num_partitions=torch.tensor([17], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    output = torch.zeros((1, 6, 256), dtype=torch.float16)
    kv_cache = torch.zeros((2, 4, 16, 1, 256), dtype=torch.float16)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == ["xqa"]
    assert torch.all(output == 1)


@pytest.mark.parametrize("dflash_target", [False, True])
@pytest.mark.parametrize("strategy", ["shared", "legacy"])
def test_flash_v100_decode_e4m3_respects_dflash_fp32_policy(
    monkeypatch, dflash_target, strategy
):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_USE_XQA", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e4m3",
    )
    # The real extension can select shared during construction, whereas the
    # source-only fixture lacks its revision. Exercise each declared strategy
    # independently of which optional extension is installed on the test host.
    impl.decode_strategy = strategy
    calls: list[tuple[str, int | None, str | None]] = []

    def hit_xqa(*args, **kwargs):
        calls.append(
            (
                "xqa",
                kwargs.get("partition_size_hint"),
                kwargs.get("kv_cache_dtype"),
            )
        )
        kwargs["out"].fill_(1)

    def hit_scalar(*args, **kwargs):
        assert dflash_target
        calls.append(("scalar", None, kwargs.get("kv_cache_dtype")))
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged_xqa = hit_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = hit_scalar  # type: ignore[method-assign]
    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        is_dflash_selector_target=dflash_target,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([1025], dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=1025,
        flash_v100_decode_workspace_seq_capacity_hint=262144,
        flash_v100_decode_active_num_partitions=torch.tensor([5], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=0.04, _v_scale_float=0.25)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = torch.zeros((2, 2, 1568, 1, 256), dtype=torch.uint8)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == [
        ("scalar", None, "fp8_e4m3")
        if dflash_target
        else ("xqa", 64 if strategy == "legacy" else None, "fp8_e4m3")
    ]
    assert torch.all(output == 1)


@pytest.mark.parametrize(
    ("batch_size", "enabled", "expected_route"),
    (
        (2, False, "scalar"),
        (2, True, "xqa"),
        (16, True, "xqa"),
        (17, True, "xqa"),
        (32, True, "xqa"),
    ),
)
def test_flash_v100_e4m3_batched_xqa_has_no_artificial_batch_cap(
    monkeypatch, batch_size, enabled, expected_route
):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.setenv("VLLM_FLASH_V100_E4M3_BATCH_XQA", "1" if enabled else "0")
    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e4m3",
    )
    calls: list[str] = []

    def hit_xqa(*args, **kwargs):
        calls.append("xqa")
        kwargs["out"].fill_(1)

    def hit_scalar(*args, **kwargs):
        calls.append("scalar")
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged_xqa = hit_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = hit_scalar  # type: ignore[method-assign]
    attn_metadata = SimpleNamespace(
        num_actual_tokens=batch_size,
        block_table=torch.zeros((batch_size, 2), dtype=torch.int32),
        seq_lens=torch.full((batch_size,), 16384, dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=16384,
        flash_v100_decode_workspace_seq_capacity_hint=32768,
        flash_v100_decode_active_num_partitions=torch.tensor([64], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=0.04, _v_scale_float=0.25)
    query = torch.zeros((batch_size, 6, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = torch.zeros((2, 2, 1568, 1, 256), dtype=torch.uint8)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == [expected_route]
    assert torch.all(output == 1)


@pytest.mark.parametrize(
    ("num_heads", "seq_len", "expected_route"),
    (
        (6, 4096, "scalar"),
        (6, 8192, "scalar"),
        (6, 16383, "scalar"),
        (6, 16384, "xqa"),
        (4, 65536, "scalar"),
        (8, 65536, "xqa"),
    ),
)
def test_flash_v100_fp8_e5m2_decode_xqa_long_context_gate(
    monkeypatch, num_heads, seq_len, expected_route
):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_USE_XQA", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_FP8_XQA_MIN_SEQ_LEN", raising=False)
    impl = FlashAttnV100Impl(
        num_heads=num_heads,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e5m2",
    )

    calls: list[str] = []

    def hit_xqa(*args, **kwargs):
        calls.append("xqa")
        kwargs["out"].fill_(1)

    def hit_scalar(*args, **kwargs):
        calls.append("scalar")
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged_xqa = hit_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = hit_scalar  # type: ignore[method-assign]
    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=seq_len,
        flash_v100_decode_workspace_seq_capacity_hint=262144,
        flash_v100_decode_active_num_partitions=torch.tensor([1], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((1, num_heads, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = torch.zeros((2, 4, 16, 1, 256), dtype=torch.uint8)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == [expected_route]
    assert torch.all(output == 1)


def test_flash_v100_fp8_prefill_bridge_accepts_mtp_aligned_tail():
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = object.__new__(FlashAttnV100Impl)
    impl.use_fp8_prefill_bridge = True
    impl.use_flash_v100_prefill_paged = True
    impl.kv_cache_dtype = "fp8_e5m2"
    key_cache = torch.empty((1, 1616, 2, 256), dtype=torch.uint8)
    value_cache = torch.empty_like(key_cache)

    assert impl._should_use_fp8_prefill_bridge(
        q_len=1616,
        head_dim=256,
        key_cache=key_cache,
        value_cache=value_cache,
        causal=True,
        window_size=(-1, -1),
    )


def test_flash_v100_fp8_prefill_bridge_prefers_logical_dense_exact(monkeypatch):
    from vllm.v1.attention.backends import flash_attn_v100 as mod
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = object.__new__(FlashAttnV100Impl)
    impl.kv_cache_dtype = "fp8_e5m2"
    impl.scale = 256**-0.5
    impl.fp8_bridge_head_groups = 1
    bridge_calls = []
    exact_calls = []

    def bridge_op(*args):
        bridge_calls.append(args)

    def exact_op(query, key, value, **kwargs):
        exact_calls.append((query, key, value, kwargs))
        kwargs["out"].fill_(3)
        return kwargs["out"]

    impl.fp8_e5m2_paged_kv_to_fp16 = bridge_op
    impl.flash_attn_prefill_paged = lambda *args, **kwargs: pytest.fail(
        "dense exact path unexpectedly fell back to paged prefill"
    )
    key_workspace = torch.empty((1, 784, 1, 256), dtype=torch.float16)
    value_workspace = torch.empty_like(key_workspace)
    output_block_table = torch.zeros((1, 1), dtype=torch.int32)
    monkeypatch.setattr(
        mod,
        "_get_fp8_prefill_bridge_workspace",
        lambda key_cache, required_blocks, max_blocks=None: (
            key_workspace,
            value_workspace,
            output_block_table,
        ),
    )
    monkeypatch.setattr(
        mod,
        "_uniform_cu_seqlens",
        lambda *args, **kwargs: (
            torch.tensor([0, 64], dtype=torch.int32),
            torch.tensor([0, 64], dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(mod, "_try_sm70_fa2_d256_prefill", exact_op)

    query = torch.zeros((1, 64, 6, 256), dtype=torch.float16)
    key_cache = torch.zeros((1, 64, 1, 256), dtype=torch.uint8)
    value_cache = torch.zeros_like(key_cache)
    block_table = torch.tensor([[0]], dtype=torch.int32)
    seq_lens = torch.tensor([64], dtype=torch.int32)
    out = torch.zeros_like(query)

    result = impl._run_fp8_prefill_bridge(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        seq_len=64,
        k_scale=1.0,
        v_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        out=out,
    )

    assert result is not None
    assert result[0] is out
    assert result[1] is True
    assert len(bridge_calls) == 1
    assert len(exact_calls) == 1
    _, dense_key, dense_value, kwargs = exact_calls[0]
    assert dense_key.shape == (1, 64, 1, 256)
    assert dense_value.shape == dense_key.shape
    assert dense_key.is_contiguous()
    assert dense_value.is_contiguous()
    assert kwargs["cu_seqlens_k"] is not None
    assert kwargs.get("block_table") is None
    assert torch.all(out == 3)


def test_flash_v100_fp8_prefill_bridge_workspace_oom_falls_back(monkeypatch):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    key_cache = torch.zeros((1, 1568, 1, 33), dtype=torch.uint8)
    mod._fp8_prefill_bridge_workspaces.clear()
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device: SimpleNamespace(cuda_stream=17),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *args, **kwargs: (_ for _ in ()).throw(torch.OutOfMemoryError()),
    )

    assert mod._get_fp8_prefill_bridge_workspace(key_cache, 2) is None


@pytest.mark.parametrize(
    ("static_seq_hint", "expected"),
    ((8192, False), (16384, True), (262144, True)),
)
def test_flash_v100_fp8_xqa_graph_capture_uses_static_context_hint(
    monkeypatch, static_seq_hint, expected
):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    monkeypatch.setattr(mod, "_is_cuda_graph_capturing", lambda query: False)
    metadata = SimpleNamespace(
        flash_v100_cudagraph_capture=True,
        flash_v100_decode_max_seq_len_hint=1,
        flash_v100_static_decode_seq_hint=static_seq_hint,
        flash_v100_decode_workspace_seq_capacity_hint=static_seq_hint,
    )

    assert mod._decode_fp8_xqa_allowed(metadata, torch.empty(1)) is expected


@pytest.mark.parametrize(
    ("routing_enabled", "graph_variant", "expected"),
    (
        (True, None, True),
        (True, 0, False),
        (True, -1, True),
        (False, None, False),
        (False, -1, False),
    ),
)
def test_flash_v100_batch_context_routing_isolated_by_graph_variant(
    routing_enabled,
    graph_variant,
    expected,
):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    assert (
        mod._batch_context_routing_for_graph_variant(
            routing_enabled,
            graph_variant,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("cache_dtype", "e4m3_enabled", "expected"),
    (
        ("fp8_e5m2", False, True),
        ("fp8_e4m3", True, True),
        ("fp8", True, True),
        ("fp8_e4m3", False, False),
        ("auto", True, False),
    ),
)
def test_flash_v100_batch_context_routing_accepts_exact_fp8_xqa_formats(
    monkeypatch,
    cache_dtype,
    e4m3_enabled,
    expected,
):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    monkeypatch.setenv("VLLM_FLASH_V100_E4M3_BATCH_XQA", "1" if e4m3_enabled else "0")
    assert mod._batch_context_routing_cache_dtype_supported(cache_dtype) is expected


@pytest.mark.parametrize("routing_enabled", (True, False))
def test_flash_v100_fp8_xqa_full_capacity_graph_preserves_baseline_xqa(
    monkeypatch,
    routing_enabled,
):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e5m2",
    )
    calls: list[tuple[str, bool]] = []

    def hit_xqa(*args, **kwargs):
        calls.append(("xqa", kwargs.get("batch_context_routing", False)))
        kwargs["out"].fill_(1)

    def hit_scalar(*args, **kwargs):
        calls.append(("scalar", False))
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged_xqa = hit_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = hit_scalar  # type: ignore[method-assign]
    attn_metadata = SimpleNamespace(
        num_actual_tokens=4,
        block_table=torch.zeros((4, 256), dtype=torch.int32),
        seq_lens=torch.full((4,), 1, dtype=torch.int32),
        flash_v100_cudagraph_capture=True,
        flash_v100_batch_context_routing=routing_enabled,
        flash_v100_decode_max_seq_len_hint=1,
        flash_v100_static_decode_seq_hint=262144,
        flash_v100_decode_workspace_seq_capacity_hint=262144,
        flash_v100_decode_active_num_partitions=torch.tensor([16], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((4, 6, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = torch.zeros((2, 2, 16, 1, 256), dtype=torch.uint8)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == [("xqa", routing_enabled)]
    assert torch.all(output == 1)


def test_flash_v100_mtp5_dual_cta_partition_policy(monkeypatch):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    monkeypatch.delenv("VLLM_FLASH_V100_XQA_MTP5_DUAL_CTA", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_MTP5_PARTITION_SIZE", raising=False)
    assert mod._mtp5_xqa_dual_cta_partition_size_hint() == 1024

    monkeypatch.setenv("VLLM_FLASH_V100_XQA_MTP5_DUAL_CTA", "0")
    assert mod._mtp5_xqa_dual_cta_partition_size_hint() is None

    monkeypatch.setenv("VLLM_FLASH_V100_XQA_MTP5_DUAL_CTA", "false")
    assert mod._mtp5_xqa_dual_cta_partition_size_hint() is None

    monkeypatch.setenv("VLLM_FLASH_V100_XQA_MTP5_DUAL_CTA", "1")
    monkeypatch.setenv("VLLM_FLASH_V100_XQA_MTP5_PARTITION_SIZE", "256")
    assert mod._mtp5_xqa_dual_cta_partition_size_hint() == 256

    monkeypatch.setenv("VLLM_FLASH_V100_XQA_MTP5_PARTITION_SIZE", "128")
    with pytest.raises(ValueError, match="must be one of"):
        mod._mtp5_xqa_dual_cta_partition_size_hint()


@pytest.mark.parametrize(("num_heads", "num_kv_heads"), [(6, 1), (12, 2)])
def test_flash_v100_mtp_verifier_uses_xqa_in_long_graph(
    monkeypatch,
    num_heads,
    num_kv_heads,
):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_SMALLQ_DECODE_USE_XQA", raising=False)
    monkeypatch.setenv("VLLM_FLASH_V100_XQA_MTP5_DUAL_CTA", "1")
    monkeypatch.setenv("VLLM_FLASH_V100_XQA_MTP5_PARTITION_SIZE", "1024")
    impl = FlashAttnV100Impl(
        num_heads=num_heads,
        head_size=256,
        scale=1.0,
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e5m2",
    )

    calls: list[tuple[str, int | None]] = []

    def hit_xqa(*args, **kwargs):
        calls.append(("xqa", kwargs.get("partition_size_hint")))
        kwargs["out"].fill_(1)

    def fail_scalar(*args, **kwargs):
        raise AssertionError("long-graph MTP verifier should use XQA")

    impl.flash_attn_decode_paged_xqa = hit_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = fail_scalar  # type: ignore[method-assign]
    smallq_seq_lens = torch.tensor(
        [65532, 65533, 65534, 65535, 65536], dtype=torch.int32
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=5,
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        seq_lens=torch.tensor([65536], dtype=torch.int32),
        smallq_decode_block_table=torch.zeros((5, 1), dtype=torch.int32),
        smallq_decode_seq_lens=smallq_seq_lens,
        smallq_query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        smallq_decode_max_seq_len_hint=5,
        smallq_decode_workspace_seq_capacity_hint=262144,
        smallq_decode_partition_size_hint=None,
        flash_v100_cudagraph_capture=True,
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((5, num_heads, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    key_cache = torch.zeros((1, 1616, num_kv_heads, 256), dtype=torch.uint8)
    value_cache = torch.zeros_like(key_cache)

    result = impl._flash_v100_small_query_prefill_as_decode(
        layer,
        query,
        key_cache,
        value_cache,
        attn_metadata,
        output,
        attn_metadata.smallq_query_start_loc,
        attn_metadata.seq_lens,
    )

    assert result is output
    assert calls == [("xqa", 1024)]
    assert torch.all(output == 1)


def test_flash_v100_mtp_context_bucket_keeps_scalar_verifier(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_SMALLQ_DECODE_USE_XQA", raising=False)
    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8_e5m2",
    )

    calls: list[str] = []

    def fail_xqa(*args, **kwargs):
        raise AssertionError("P256 context-bucket verifier must stay scalar")

    def hit_scalar(*args, **kwargs):
        calls.append("scalar")
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged_xqa = fail_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = hit_scalar  # type: ignore[method-assign]
    attn_metadata = SimpleNamespace(
        num_actual_tokens=5,
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        seq_lens=torch.tensor([768], dtype=torch.int32),
        smallq_decode_block_table=torch.zeros((5, 1), dtype=torch.int32),
        smallq_decode_seq_lens=torch.tensor(
            [764, 765, 766, 767, 768], dtype=torch.int32
        ),
        smallq_query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        smallq_decode_max_seq_len_hint=5,
        smallq_decode_workspace_seq_capacity_hint=4096,
        smallq_decode_partition_size_hint=256,
        flash_v100_cudagraph_capture=True,
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((5, 6, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    key_cache = torch.zeros((1, 1616, 1, 256), dtype=torch.uint8)
    value_cache = torch.zeros_like(key_cache)

    result = impl._flash_v100_small_query_prefill_as_decode(
        layer,
        query,
        key_cache,
        value_cache,
        attn_metadata,
        output,
        attn_metadata.smallq_query_start_loc,
        attn_metadata.seq_lens,
    )

    assert result is output
    assert calls == ["scalar"]
    assert torch.all(output == 1)


def test_flash_v100_decode_uses_xqa_for_qwen35_tp4_long_context(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_USE_XQA", raising=False)

    impl = FlashAttnV100Impl(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )

    calls: list[str] = []

    def hit_xqa(*args, **kwargs):
        calls.append("xqa")
        kwargs["out"].fill_(1)

    def fail_scalar(*args, **kwargs):
        raise AssertionError("scalar decode should not be selected")

    impl.flash_attn_decode_paged_xqa = hit_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = fail_scalar  # type: ignore[method-assign]

    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([32769], dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=1,
        flash_v100_decode_workspace_seq_capacity_hint=65536,
        flash_v100_decode_active_num_partitions=torch.tensor([1], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((1, 4, 256), dtype=torch.float16)
    output = torch.zeros((1, 4, 256), dtype=torch.float16)
    kv_cache = torch.zeros((2, 4, 16, 1, 256), dtype=torch.float16)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == ["xqa"]
    assert torch.all(output == 1)


def test_flash_v100_decode_plans_g6_page784_sawtooth_workspace(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH", raising=False)

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    partition_hints: list[int | None] = []

    def hit_xqa(*args, **kwargs):
        partition_hints.append(kwargs.get("partition_size_hint"))
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged_xqa = hit_xqa  # type: ignore[method-assign]
    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([180224], dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=180224,
        flash_v100_decode_workspace_seq_capacity_hint=262144,
        flash_v100_decode_active_num_partitions=torch.tensor([176], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = torch.zeros((2, 2, 784, 1, 256), dtype=torch.float16)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert partition_hints == [256]
    assert torch.all(output == 1)


def test_flash_v100_decode_sawtooth_rollback_preserves_default_planner(
    monkeypatch,
):
    from vllm.v1.attention.backends.flash_attn_v100 import (
        _g6_aligned_page_partition_size_hint,
    )

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    monkeypatch.setenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH", "0")
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    key_cache = torch.zeros((1, 784, 1, 256), dtype=torch.float16)

    assert (
        _g6_aligned_page_partition_size_hint(query, key_cache, key_cache, "auto")
        is None
    )


def test_flash_v100_decode_sawtooth_preserves_explicit_partition_override(
    monkeypatch,
):
    from vllm.v1.attention.backends.flash_attn_v100 import (
        _g6_aligned_page_partition_size_hint,
    )

    monkeypatch.setenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", "256")
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH", raising=False)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    key_cache = torch.zeros((1, 784, 1, 256), dtype=torch.float16)

    assert (
        _g6_aligned_page_partition_size_hint(query, key_cache, key_cache, "auto")
        is None
    )


def test_flash_v100_decode_sawtooth_workspace_supports_fp8_kv(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import (
        _g6_aligned_page_partition_size_hint,
    )

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH", raising=False)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    key_cache = torch.zeros((1, 784, 1, 256), dtype=torch.float16)

    assert (
        _g6_aligned_page_partition_size_hint(query, key_cache, key_cache, "auto") == 256
    )


def test_flash_v100_decode_e5m2_aligned_page_plans_p256_workspace(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import (
        _g6_aligned_page_partition_size_hint,
    )

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH", raising=False)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    key_cache = torch.zeros((1, 1568, 1, 256), dtype=torch.uint8)

    assert (
        _g6_aligned_page_partition_size_hint(query, key_cache, key_cache, "fp8_e5m2")
        == 256
    )


def test_flash_v100_decode_e5m2_partition_hint_is_page_size_generic(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import (
        _g6_aligned_page_partition_size_hint,
    )

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH", raising=False)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    key_cache = torch.zeros((1, 1616, 1, 256), dtype=torch.uint8)

    assert (
        _g6_aligned_page_partition_size_hint(query, key_cache, key_cache, "fp8_e5m2")
        == 256
    )


def test_flash_v100_decode_e5m2_keeps_small_pages_on_default_planner(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import (
        _g6_aligned_page_partition_size_hint,
    )

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH", raising=False)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    key_cache = torch.zeros((1, 16, 1, 256), dtype=torch.uint8)

    assert (
        _g6_aligned_page_partition_size_hint(query, key_cache, key_cache, "fp8_e5m2")
        is None
    )


def test_flash_v100_decode_e4m3_uses_exact_p64_partition_hint(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import (
        _g6_aligned_page_partition_size_hint,
    )

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_XQA_G6_P1024_SAWTOOTH", raising=False)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    key_cache = torch.zeros((1, 1568, 1, 256), dtype=torch.uint8)

    assert (
        _g6_aligned_page_partition_size_hint(query, key_cache, key_cache, "fp8_e4m3")
        == 64
    )


def test_flash_v100_decode_keeps_qwen35_tp4_short_context_on_scalar(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_USE_XQA", raising=False)
    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_XQA_Q4_MIN_SEQ_LEN", raising=False)

    impl = FlashAttnV100Impl(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )

    calls: list[str] = []

    def fail_xqa(*args, **kwargs):
        raise AssertionError("q_per_kv=4 short-context decode should stay scalar")

    def hit_scalar(*args, **kwargs):
        calls.append("scalar")
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged_xqa = fail_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = hit_scalar  # type: ignore[method-assign]

    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([4097], dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=4097,
        flash_v100_decode_workspace_seq_capacity_hint=8192,
        flash_v100_decode_active_num_partitions=torch.tensor([17], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((1, 4, 256), dtype=torch.float16)
    output = torch.zeros((1, 4, 256), dtype=torch.float16)
    kv_cache = torch.zeros((2, 4, 16, 1, 256), dtype=torch.float16)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == ["scalar"]
    assert torch.all(output == 1)


def test_flash_v100_decode_xqa_default_can_be_disabled(monkeypatch):
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.setenv("VLLM_FLASH_V100_DECODE_USE_XQA", "0")

    impl = FlashAttnV100Impl(
        num_heads=6,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )

    calls: list[str] = []

    def fail_xqa(*args, **kwargs):
        raise AssertionError("xqa decode should be disabled")

    def hit_scalar(*args, **kwargs):
        calls.append("scalar")
        kwargs["out"].fill_(1)

    impl.flash_attn_decode_paged_xqa = fail_xqa  # type: ignore[method-assign]
    impl.flash_attn_decode_paged = hit_scalar  # type: ignore[method-assign]

    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([4097], dtype=torch.int32),
        flash_v100_decode_max_seq_len_hint=4097,
        flash_v100_decode_workspace_seq_capacity_hint=4097,
        flash_v100_decode_active_num_partitions=torch.tensor([17], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((1, 6, 256), dtype=torch.float16)
    output = torch.zeros((1, 6, 256), dtype=torch.float16)
    kv_cache = torch.zeros((2, 4, 16, 1, 256), dtype=torch.float16)

    result = impl._flash_v100_decode(
        layer,
        query,
        query,
        query,
        kv_cache,
        attn_metadata,
        output,
    )

    assert result is output
    assert calls == ["scalar"]
    assert torch.all(output == 1)


def test_flash_v100_smallq_capture_requires_persistent_metadata(monkeypatch):
    from vllm.v1.attention.backends import flash_attn_v100
    from vllm.v1.attention.backends.flash_attn_v100 import FlashAttnV100Impl

    monkeypatch.setattr(
        flash_attn_v100,
        "_is_cuda_graph_capturing",
        lambda tensor: True,
    )

    impl = FlashAttnV100Impl(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )

    attn_metadata = SimpleNamespace(
        num_actual_tokens=2,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([9], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([9], dtype=torch.int32),
        block_table=torch.tensor([[7]], dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    query = torch.zeros((2, 4, 256), dtype=torch.float16)
    output = torch.zeros((2, 4, 256), dtype=torch.float16)
    key_cache = torch.zeros((4, 16, 1, 256), dtype=torch.float16)
    value_cache = torch.zeros((4, 16, 1, 256), dtype=torch.float16)

    with pytest.raises(RuntimeError, match="persistent smallq decode metadata"):
        impl._flash_v100_small_query_prefill_as_decode(
            layer,
            query,
            key_cache,
            value_cache,
            attn_metadata,
            output,
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
        )


def test_flash_v100_fp8_kv_route_summary_counts_repeated_hits(monkeypatch):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    monkeypatch.setenv("VLLM_FLASH_V100_ROUTE_SUMMARY", "1")
    monkeypatch.setattr(mod.atexit, "register", lambda callback: None)
    monkeypatch.setattr(mod, "_route_counts", {})
    monkeypatch.setattr(mod, "_route_summary_registered", False)
    monkeypatch.setattr(mod, "_logged_fp8_kv_prefill", False)
    monkeypatch.setattr(mod, "_logged_fp8_kv_decode", False)

    mod._log_fp8_kv_cache_route("decode", "fp8_e5m2", "scalar_paged")
    mod._log_fp8_kv_cache_route("decode", "fp8_e5m2", "scalar_paged")
    mod._log_fp8_kv_cache_route("prefill", "fp8_e5m2", "prefix")
    mod._log_fp8_kv_cache_route("decode", "auto", "scalar_paged")

    assert mod._route_counts["fp8_kv_decode"] == 2
    assert mod._route_counts["fp8_kv_decode_scalar_paged"] == 2
    assert mod._route_counts["fp8_kv_prefill"] == 1
    assert mod._route_counts["fp8_kv_prefill_prefix"] == 1


@pytest.mark.parametrize("mode", ["selected", "off", "batch2"])
def test_e4m3_fp32_smallq_forwards_live_lengths_or_falls_back(monkeypatch, mode):
    from typing import cast

    from vllm.v1.attention.backends import flash_attn_v100 as mod
    from vllm.v1.attention.backends.flash_v100 import verify
    from vllm.v1.attention.backends.flash_v100.config import V100AttnConfig

    monkeypatch.delenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE", raising=False)
    calls = []
    routes: list[str] = []

    def grouped(*args, **kwargs):
        calls.append((args, kwargs))
        kwargs["out"].fill_(3)

    def scalar(*args, **kwargs):
        calls.append((args, kwargs))
        kwargs["out"].fill_(2)

    executor = verify.VerificationExecutor(
        verify.VerificationConfig(
            policy=cast(V100AttnConfig, SimpleNamespace(use_smallq_decode_xqa=True)),
            kv_cache_dtype="fp8_e4m3",
            scale=0.0625,
            alibi_slopes=None,
            logits_soft_cap=0.0,
            grouped_enabled=False,
            grouped_batch_enabled=False,
            grouped_max_query=0,
            grouped_request_major_abi=0,
            grouped_min_model_len=0,
        ),
        verify.VerificationOps(
            grouped=None,
            fp16_grouped=None,
            e4m3_grouped=None if mode == "off" else grouped,
            xqa=None,
            window_size=lambda causal: (-1, -1),
            layer_info=None,
            xqa_codec=None,
            decode=scalar,
            admit_xqa_override=lambda *args, **kwargs: False,
        ),
    )
    q = torch.empty((5, 6, 256), dtype=torch.float16)
    k = torch.empty((1, 848, 1, 256), dtype=torch.uint8)
    table = torch.zeros((5, 310), dtype=torch.int32)
    lengths = torch.tensor([8193, 8194, 8195, 0, 0], dtype=torch.int32)
    metadata = SimpleNamespace(
        block_table=table[:1],
        seq_lens=torch.ones(2 if mode == "batch2" else 1, dtype=torch.int32),
    )
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=1.25)
    out = torch.empty_like(q)
    monkeypatch.setattr(mod, "_record_route", routes.append)
    executor.call_smallq_decode_paged(
        layer,
        q,
        k,
        k,
        table,
        lengths,
        metadata,
        out=out,
        max_seq_len_hint=8195,
        workspace_seq_capacity_hint=262880,
        partition_size_hint=None,
    )
    assert len(calls) == 1
    assert calls[0][0][4] is lengths
    assert calls[0][1]["k_scale"] == 0.5
    assert calls[0][1]["v_scale"] == 1.25
    if mode == "selected":
        assert calls[0][0][3] is metadata.block_table
        assert routes == [
            "fp8_kv_decode",
            "fp8_kv_decode_grouped_fp32",
            "prefill_smallq_e4m3_grouped_fp32",
        ]
        assert bool((out == 3).all())
    else:
        assert calls[0][0][3] is table
        assert routes == ["prefill_smallq_decode_scalar"]
        assert bool((out == 2).all())


@pytest.mark.parametrize("batch", [2, 8, 16])
@pytest.mark.parametrize("native_revision_six", [False, True])
def test_e4m3_fp32_request_major_admission_requires_native_revision(
    monkeypatch, batch, native_revision_six
):
    import flash_attn_v100

    from vllm.v1.attention.ops.sm70_e4m3_grouped import (
        grouped_e4m3_fp32_allowed,
    )

    monkeypatch.setattr(
        flash_attn_v100,
        "flash_attn_grouped_e4m3_fp32_available",
        lambda min_version=4: native_revision_six and min_version == 6,
    )
    query = torch.empty((batch * 8, 6, 256), dtype=torch.float16)
    output = torch.empty_like(query)
    cache = torch.empty((batch, 3296, 1, 256), dtype=torch.uint8)
    table = torch.zeros((batch * 8, 1), dtype=torch.int32)
    lengths = torch.full((batch * 8,), 2048, dtype=torch.int32)
    metadata = SimpleNamespace(
        block_table=table[::8].contiguous(),
        seq_lens=torch.full((batch,), 2048, dtype=torch.int32),
        causal=True,
    )
    instance = SimpleNamespace(
        flash_attn_grouped_e4m3_fp32_paged=object(),
        kv_cache_dtype="fp8_e4m3",
        use_smallq_decode_xqa=True,
        _flash_v100_window_size=lambda causal: (-1, -1),
    )
    assert (
        grouped_e4m3_fp32_allowed(
            instance,
            query,
            cache,
            cache,
            table,
            lengths,
            metadata,
            out=output,
            partition_size_hint=None,
        )
        is native_revision_six
    )


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("batch", [1, 2])
def test_prefill_architecture_admits_local_gqa_groups(monkeypatch, kv_heads, batch):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    monkeypatch.setenv("VLLM_FLASH_V100_PREFILL_D256_GQA_V37", "0")
    query = torch.empty(
        (batch, 8192, 6 * kv_heads, 256), dtype=torch.float16, device="meta"
    )
    key = torch.empty(
        (batch, 262144, kv_heads, 256), dtype=torch.float16, device="meta"
    )
    assert mod._should_use_prefill_d256_gqa_architecture(
        query,
        key,
        key,
        max_seqlen_q=8192,
        max_seqlen_k=262144,
        softmax_scale=0.0625,
        architecture_op=object(),
    )


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_gqa_group_dispatch_preserves_head_and_batch_mapping(kv_heads):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    q = torch.arange(2 * 7 * 6 * kv_heads * 4).reshape(2, 7, 6 * kv_heads, 4).float()
    k = torch.arange(2 * 9 * kv_heads * 4).reshape(2, 9, kv_heads, 4).float()
    v = k + 3
    out = torch.empty_like(q)
    calls = []

    def operator(query, key, value, output, scale, causal):
        assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        assert query.shape[2] == 6 and key.shape[2] == 1
        assert scale == 0.0625 and causal
        output.copy_(
            query + key[:, :7].expand_as(query) + value[:, :7].expand_as(query)
        )
        calls.append(1)
        return output

    mod._run_sm70_gqa_groups(operator, q, k, v, out, 0.0625, True)
    expected = (
        q + k[:, :7].repeat_interleave(6, dim=2) + v[:, :7].repeat_interleave(6, dim=2)
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert len(calls) == 2 * kv_heads


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("batch", [2, 4, 8, 16, 32])
def test_e4m3_xqa_policy_accepts_multiple_kv_heads(kv_heads, batch):
    from vllm.v1.attention.backends import flash_attn_v100 as mod

    q = torch.empty((batch, 6 * kv_heads, 256), dtype=torch.float16)
    assert mod._e4m3_batch_xqa_allowed(q)
    k = torch.empty((1, 800, kv_heads, 256), dtype=torch.uint8)
    assert mod._g6_aligned_page_partition_size_hint(q[:1], k, k, "fp8_e4m3") == 64


@pytest.mark.parametrize(
    ("query_len", "kv_len"), [(8001, 8032), (8064, 8128), (8160, 8160)]
)
def test_sm70_79t_short_first_chunk_preserves_causal_visibility(query_len, kv_len):
    import vllm.v1.attention.backends.flash_attn_v100 as flash_v100

    query = torch.zeros((1, query_len, 6, 1), dtype=torch.float32)
    key = torch.zeros((1, kv_len, 1, 1), dtype=torch.float32)
    value = torch.arange(kv_len, dtype=torch.float32).view(1, kv_len, 1, 1)
    out = torch.empty_like(query)

    def uniform_causal_attention(q, k, v, output, scale, causal):
        assert q.shape[1] == k.shape[1] == 8192
        assert causal
        # For zero Q/K, exact causal attention is the prefix mean of V.
        count = torch.arange(1, 8193).view(1, 8192, 1, 1)
        output.copy_((v.cumsum(dim=1) / count).expand_as(output))
        return output

    flash_v100._run_sm70_d256_gqa_79t_q8192_dispatch(
        query,
        key,
        value,
        out,
        softmax_scale=0.0625,
        architecture_q8192_op=uniform_causal_attention,
    )
    last_visible = kv_len - query_len + torch.arange(query_len)
    expected = (last_visible / 2).view(1, query_len, 1, 1).expand_as(out)
    torch.testing.assert_close(out, expected)

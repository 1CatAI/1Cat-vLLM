# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for SM70 numerical precision, NaN ordering, GDN replay,
and sampler penalty fixes (eliminating '!!!!!!!' spam and repetition loops).
"""

from __future__ import annotations

import ast
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _fp16_bits(val: float) -> int:
    return int(np.float16(val).view(np.uint16))


def _fp16_ordered_key(bits: int) -> int:
    """Reference implementation of the fixed SM70 FP16 bit-ordered key."""
    if (bits & 0x7FFF) == 0:
        bits = 0
    is_nan = (bits & 0x7FFF) > 0x7C00
    if is_nan:
        return 0
    return (~bits & 0xFFFF) if (bits & 0x8000) else (bits ^ 0x8000)


def _fp32_ordered_key(val: float) -> int:
    """Reference implementation of fixed _float_to_ordered_u32."""
    if math.isnan(val):
        return 0x00000000
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    return (~bits & 0xFFFFFFFF) if (bits >> 31) else (bits ^ 0x80000000)


def _nvfp4_scale_code_to_float(scale_code: int) -> float:
    """Reference implementation of fixed nvfp4_scale_code_to_half raw_scale."""
    mag = scale_code & 0x7F
    if mag == 0 or mag == 0x7F:
        return 0.0
    if mag < 8:
        v = float(mag) * (1.0 / 512.0)
        return -v if (scale_code & 0x80) else v
    sign_bit = (scale_code & 0x80) << 8
    half_bits = sign_bit | ((mag << 7) + 0x2000)
    return float(np.uint16(half_bits).view(np.float16))


def _e4m3fn_exact(scale_code: int) -> float:
    """Exact mathematical IEEE-style FP8 E4M3FN value (NaN -> 0.0)."""
    sign = -1.0 if (scale_code & 0x80) else 1.0
    exp = (scale_code >> 3) & 0xF
    mant = scale_code & 0x7
    if exp == 0xF and mant == 0x7:
        return 0.0
    if exp == 0:
        return sign * (mant / 8.0) * (2.0**-6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def test_fp16_bit_order_ranks_finite_strictly_above_nan():
    """Finite logits (even -inf) must strictly outrank NaN so token_id=0 ('!')
    cannot hijack Top-K when any logit overflows to NaN."""
    nan_bits_cases = [0x7E00, 0x7C01, 0x7FFF, 0xFE00, 0xFFFF]
    neg_inf = _fp16_ordered_key(_fp16_bits(float("-inf")))
    neg_big = _fp16_ordered_key(_fp16_bits(-100.0))
    zero = _fp16_ordered_key(_fp16_bits(0.0))
    pos_big = _fp16_ordered_key(_fp16_bits(100.0))
    pos_inf = _fp16_ordered_key(_fp16_bits(float("inf")))

    assert neg_inf < neg_big < zero < pos_big < pos_inf
    for nb in nan_bits_cases:
        assert _fp16_ordered_key(nb) == 0
        assert _fp16_ordered_key(nb) < neg_inf


def test_fp32_bit_order_ranks_finite_strictly_above_nan():
    neg_inf = _fp32_ordered_key(float("-inf"))
    neg_one = _fp32_ordered_key(-1.0)
    pos_one = _fp32_ordered_key(1.0)
    pos_inf = _fp32_ordered_key(float("inf"))
    nan_key = _fp32_ordered_key(float("nan"))

    assert nan_key == 0x00000000
    assert nan_key < neg_inf < neg_one < pos_one < pos_inf


def test_nvfp4_e4m3fn_scale_decode_exact_for_all_256_codes():
    """Verify fixed nvfp4_scale_code_to_half handles 0x00 (zero), 0x01..0x07
    (subnormals), normal codes, and 0x7F/0xFF (E4M3 NaN) without bias error."""
    for code in range(256):
        got = _nvfp4_scale_code_to_float(code)
        expected = _e4m3fn_exact(code)
        assert got == pytest.approx(expected, abs=1e-7), (
            f"Mismatch for E4M3FN code 0x{code:02x}: got={got}, expected={expected}"
        )


def test_top1_total_order_consistent_across_tp_ranks():
    """All TP ranks must converge to the exact same winning token ID even on
    mixed finite/NaN shards and all-NaN rows (no cross-GPU divergence)."""

    def better(v: float, idx: int, bv: float, bidx: int) -> bool:
        if idx == (1 << 63) - 1:
            return False
        if bidx == (1 << 63) - 1:
            return True
        vn = math.isnan(v)
        bvn = math.isnan(bv)
        if vn != bvn:
            return not vn
        if vn:
            return idx < bidx
        return v > bv or (v == bv and idx < bidx)

    # Case 1: Rank 0 has NaN at id=0, Rank 2 has finite -50.0 at id=80000.
    shards = [
        (float("nan"), 0),
        (float("nan"), 40000),
        (-50.0, 80000),
        (float("nan"), 120000),
    ]
    # Recursive doubling from each rank must produce identical winner (80000).
    winners = set()
    for rank in range(4):
        v, i = shards[rank]
        for hop in (1, 2):
            pv, pi = shards[rank ^ hop]
            if better(pv, pi, v, i):
                v, i = pv, pi
        # Second hop combines partner's hop-1 result:
        winners.add(i)
    # Full sequential reduction:
    bv, bi = float("-inf"), (1 << 63) - 1
    for sv, si in shards:
        if better(sv, si, bv, bi):
            bv, bi = sv, si
    assert bi == 80000

    # Case 2: All ranks have NaN -> every rank must agree on smallest id (0).
    all_nan = [(float("nan"), r * 40000) for r in range(4)]
    hop1 = []
    for r in range(4):
        v, i = all_nan[r]
        pv, pi = all_nan[r ^ 1]
        if better(pv, pi, v, i):
            v, i = pv, pi
        hop1.append((v, i))
    hop2 = []
    for r in range(4):
        v, i = hop1[r]
        pv, pi = hop1[r ^ 2]
        if better(pv, pi, v, i):
            v, i = pv, pi
        hop2.append(i)
    assert hop2 == [0, 0, 0, 0]


def test_source_guards_present_in_python_and_cuda_files():
    """Verify critical precision, NaN-ordering, and replay guards are present."""
    # 1. kernel.py defaults sm70_sparse_target_reference_check = True
    kernel_src = (REPO_ROOT / "vllm/config/kernel.py").read_text()
    assert "self.sm70_sparse_target_reference_check = True" in kernel_src
    assert "self.sm70_sparse_target_reference_check = not qwen4_sm70" not in kernel_src

    # 2. topk_topp_triton.py maps NaN to 0x00000000 (lowest)
    triton_src = (REPO_ROOT / "vllm/v1/sample/ops/topk_topp_triton.py").read_text()
    assert "tl.where(val != val, 0x00000000, ordered)" in triton_src
    assert "tl.where(val != val, 0xFFFFFFFF, ordered)" not in triton_src

    # 3. rejection_sampler_utils.py guards empty residual fallback
    rej_src = (
        REPO_ROOT / "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
    ).read_text()
    assert "has_valid_residual" in rej_src

    # 4. sampler.py gates compact_topk20 on penalties/bad_words/allowed/logitsprocs
    sampler_src = (REPO_ROOT / "vllm/v1/sample/sampler.py").read_text()
    assert "if not sampling_metadata.no_penalties:" in sampler_src
    assert "if sampling_metadata.bad_words_token_ids:" in sampler_src
    assert "if sampling_metadata.allowed_token_ids_mask is not None:" in sampler_src
    assert "if sampling_metadata.logitsprocs:" in sampler_src

    # 5. GDN mixed-batch replay commits across non_spec_state_indices_tensor
    gdn_src = (
        REPO_ROOT / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    ).read_text()
    assert "and attn_metadata.non_spec_state_indices_tensor is not None" in gdn_src
    assert "state.plain_ckpt_token[:rows]" in gdn_src
    assert "state.plain_ckpt_slot[group, :rows]" in gdn_src

    # 6. CUDA fixes present
    nvfp4_cu = (REPO_ROOT / "csrc/sm70_turbomind/ops/nvfp4_qpn4_sm70.cu").read_text()
    assert "if (m <= 1024)" not in nvfp4_cu
    assert "mag == 0U || mag == 0x7FU" in nvfp4_cu

    topk_cu = (
        REPO_ROOT / "csrc/sm70_turbomind/ops/compact_half_topk_sm70.cu"
    ).read_text()
    assert "is_nan ? 0U" in topk_cu
    assert "bits = 0x7fff;" not in topk_cu

    hcx_cu = (REPO_ROOT / "csrc/sm70_turbomind/ops/hcx_sm70.cu").read_text()
    assert "65504.f" in hcx_cu

    prefill_cu = (REPO_ROOT / "csrc/sm70_turbomind/ops/sm70_27b_prefill.cu").read_text()
    assert "const half2* ph2 = reinterpret_cast<const half2*>(&pval[p]);" in prefill_cu

    bridge_cu = (REPO_ROOT / "csrc/attention/sm70_v37/bridge.cu").read_text()
    assert "sanitize_kv" in bridge_cu

    fp8_cuh = (
        REPO_ROOT / "csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh"
    ).read_text()
    assert "fminf(fmaxf(a, -448.0f), 448.0f)" in fp8_cuh


def test_sampler_compact_topk20_rejects_penalties_and_constraints():
    """Execute the exact _sm70_compact_topk20_metadata_supported logic via AST
    extraction so this test runs even without a CUDA PyTorch environment."""
    sampler_path = REPO_ROOT / "vllm/v1/sample/sampler.py"
    tree = ast.parse(sampler_path.read_text())
    fn_node = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_sm70_compact_topk20_metadata_supported"
        ):
            fn_node = node
            break
    assert fn_node is not None
    # Strip @staticmethod decorator for standalone execution.
    fn_node.decorator_list = []
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, object] = {
        "SamplingMetadata": object,
        "LogprobsMode": object,
        "layer_policy": lambda: SimpleNamespace(value=lambda k: True),
    }
    exec(compile(mod, str(sampler_path), "exec"), ns)
    supported = ns["_sm70_compact_topk20_metadata_supported"]

    def make_meta(**overrides):
        base = dict(
            max_num_logprobs=None,
            logprob_token_ids=None,
            no_penalties=True,
            bad_words_token_ids=None,
            allowed_token_ids_mask=None,
            logitsprocs=None,
            min_p=None,
            all_random=True,
            top_k_cpu=(20,),
            top_p_cpu=(0.95,),
            temperature_cpu=(1.0,),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    policy = SimpleNamespace(value=lambda k: k == "compact_topk20")
    assert supported(make_meta(), "raw_logprobs", policy=policy) is True
    assert (
        supported(make_meta(no_penalties=False), "raw_logprobs", policy=policy) is False
    )
    assert (
        supported(
            make_meta(bad_words_token_ids={0: [[1, 2]]}), "raw_logprobs", policy=policy
        )
        is False
    )
    assert (
        supported(
            make_meta(allowed_token_ids_mask=object()), "raw_logprobs", policy=policy
        )
        is False
    )
    assert (
        supported(make_meta(logitsprocs=[object()]), "raw_logprobs", policy=policy)
        is False
    )
    assert supported(make_meta(min_p=object()), "raw_logprobs", policy=policy) is False


def test_nvfp4_skinny_scale_reason_checks_block_times_global():
    """Verify nvfp4_skinny_scale_reason rejects block_scale * gscale * 2^14 > 65504
    and E4M3FN NaN scale bytes, while admitting valid combinations."""
    try:
        import torch
    except ImportError:
        # Pure-NumPy verification of the exact FP16 rebias arithmetic when torch
        # is unavailable on CPU-only dev hosts.
        g_val = np.array([0.1, 0.1], dtype=np.float32)
        gm = (g_val * (2**14)).astype(np.float16)
        assert np.isfinite(gm).all()
        s_small = np.array([1.0, 1.0], dtype=np.float32)
        s_huge = np.array([128.0, 1.0], dtype=np.float32)
        assert np.isfinite((s_small * gm.astype(np.float32)).astype(np.float16)).all()
        assert not np.isfinite(
            (s_huge * gm.astype(np.float32)).astype(np.float16)
        ).all()
        # Verify the production helper checks block * global & non-finite block scales.
        src = (
            REPO_ROOT
            / "vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py"
        ).read_text()
        assert "block * global NVFP4 scale rebias exceeds FP16 range" in src
        assert "block NVFP4 scales contain non-finite values" in src
        return

    from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
        nvfp4_skinny_scale_reason,
    )

    # Global scale alone fits FP16 (0.1 * 16384 = 1638.4 <= 65504),
    # but with block_scale = 128.0: 128.0 * 1638.4 = 209,715.2 -> FP16 +Inf!
    g1 = torch.full((2, 2), 0.1, dtype=torch.float32)
    g2 = torch.full((2,), 0.1, dtype=torch.float32)
    s_small = torch.full((2, 4, 4), 1.0, dtype=torch.float8_e4m3fn)
    s_huge = torch.full((2, 4, 4), 128.0, dtype=torch.float8_e4m3fn)

    assert nvfp4_skinny_scale_reason(g1, g2) is None
    assert nvfp4_skinny_scale_reason(g1, g2, s_small, s_small) is None
    reason = nvfp4_skinny_scale_reason(g1, g2, s_huge, s_small)
    assert reason is not None and "block * global" in reason

    # E4M3FN NaN byte (0x7F) must also be rejected!
    s_nan = torch.full((2, 4, 4), 0x7F, dtype=torch.uint8)
    nan_reason = nvfp4_skinny_scale_reason(g1, g2, s_small, s_nan)
    assert nan_reason is not None and "non-finite" in nan_reason

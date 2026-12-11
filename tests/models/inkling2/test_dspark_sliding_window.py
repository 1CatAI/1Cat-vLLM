# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Inkling-2 SM70 DSpark sliding-window KV (#1816)
and combined #1673 (FP8 target / FP16 draft KV) + #1816 draft-KV contract.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def test_parse_global_read_window():
    from vllm.models.inkling2.sm70.dspark import _parse_global_read_window

    assert _parse_global_read_window("0") == 0
    assert _parse_global_read_window("4096") == 4096
    for bad in ("-1", "-4096", "abc", "4096.5"):
        with pytest.raises(ValueError):
            _parse_global_read_window(bad)


def test_combined_fp8_target_and_dspark_sliding_window_spec_contract():
    """Verify #1673 (force_fp16=True) + #1816 (SlidingWindowSpec) agree on
    draft KV dtype=float16 and sliding_window=4096 when target KV is fp8_e4m3.
    """
    import inspect

    from vllm.config import set_current_vllm_config
    from vllm.models.inkling2.sm70.attention import Inkling2AttentionPassCache
    from vllm.v1.kv_cache_interface import SlidingWindowSpec

    sig = inspect.signature(Inkling2AttentionPassCache.__init__)
    if "force_fp16" not in sig.parameters:
        pytest.skip("force_fp16 (#1673) not present on this checkout")

    fake_vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, cache_dtype="fp8_e4m3"),
        model_config=SimpleNamespace(dtype=torch.float16),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    with set_current_vllm_config(fake_vllm_config):
        cache = Inkling2AttentionPassCache(
            "dspark.global.cache",
            12,
            4,
            128,
            4096,
            force_fp16=True,
        )
        spec = cache.get_kv_cache_spec(fake_vllm_config)
    assert isinstance(spec, SlidingWindowSpec)
    assert spec.sliding_window == 4096
    assert spec.dtype == torch.float16
    assert spec.block_size == 16
    assert spec.num_kv_heads == 4
    assert spec.head_size == 128


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("sliding_window", [63, 64, 65])
def test_sliding_window_reclaim_wrap_and_partial_rejection_parity(
    sliding_window: int,
):
    """Compare full-allocation bounded-read block_attention vs a reclaimed
    SlidingWindowSpec-style FP16 draft KV pool whose recycled pages are
    overwritten with poison (1e4) before reuse, across aligned/unaligned
    windows (63, 64, 65 for page_size=16), chunked prefill, multiple wraps,
    and 0/1/partial/full speculative acceptances across reclaim boundaries.
    """
    from vllm.models.inkling2.sm70.ops.dspark import block_attention

    device = "cuda:0"
    torch.manual_seed(2026 + sliding_window)

    page_size = 16
    H, Hkv, D = 12, 4, 128
    block = 7
    eff_window = sliding_window + block
    scale = 1.0 / math.sqrt(D)

    max_seq = 256
    n_full_pages = (max_seq + block + page_size - 1) // page_size + 2
    k_full = torch.zeros(
        (n_full_pages, page_size, Hkv, D), dtype=torch.float16, device=device
    )
    v_full = torch.zeros(
        (n_full_pages, page_size, Hkv, D), dtype=torch.float16, device=device
    )
    bt_full = torch.arange(n_full_pages, dtype=torch.int32, device=device).unsqueeze(0)

    keep_pages = (eff_window + page_size - 1) // page_size + 1
    k_ring = torch.full(
        (keep_pages, page_size, Hkv, D), 1e4, dtype=torch.float16, device=device
    )
    v_ring = torch.full(
        (keep_pages, page_size, Hkv, D), 1e4, dtype=torch.float16, device=device
    )
    bt_ring = torch.zeros((1, n_full_pages), dtype=torch.int32, device=device)
    for lp in range(n_full_pages):
        bt_ring[0, lp] = lp % keep_pages

    def write_tokens(start_pos: int, count: int):
        k_tok = torch.randn((count, Hkv, D), dtype=torch.float16, device=device) * 0.25
        v_tok = torch.randn((count, Hkv, D), dtype=torch.float16, device=device) * 0.25
        for i in range(count):
            pos = start_pos + i
            lp = pos // page_size
            sl = pos % page_size
            k_full[lp, sl] = k_tok[i]
            v_full[lp, sl] = v_tok[i]
            rp = int(bt_ring[0, lp])
            if sl == 0:
                k_ring[rp].fill_(1e4)
                v_ring[rp].fill_(1e4)
            k_ring[rp, sl] = k_tok[i]
            v_ring[rp, sl] = v_tok[i]

    def verify_draft_step(ctx_len: int, label: str):
        write_tokens(ctx_len, block)
        total_len = ctx_len + block
        q = torch.randn((block, H, D), dtype=torch.float16, device=device) * 0.5
        seqlens = torch.tensor([total_len], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, block], dtype=torch.int32, device=device)
        out_full = torch.empty((block, H * D), dtype=torch.float16, device=device)
        out_ring = torch.empty((block, H * D), dtype=torch.float16, device=device)
        splits = max(1, min(16, -(-eff_window // 32)))
        block_attention(
            q,
            k_full,
            v_full,
            out_full,
            block_table=bt_full,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu_q,
            block=block,
            softmax_scale=scale,
            window=eff_window,
            num_splits=splits,
        )
        block_attention(
            q,
            k_ring,
            v_ring,
            out_ring,
            block_table=bt_ring,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu_q,
            block=block,
            softmax_scale=scale,
            window=eff_window,
            num_splits=splits,
        )
        torch.cuda.synchronize()
        assert k_ring.dtype == torch.float16 and v_ring.dtype == torch.float16
        assert torch.isfinite(out_ring).all(), f"{label}: non-finite output!"
        max_err = (out_full.float() - out_ring.float()).abs().max().item()
        assert max_err == 0.0, f"{label}: max_err={max_err} != 0.0 at ctx_len={ctx_len}"

    write_tokens(0, 40)
    write_tokens(40, 40)
    ctx = 80
    verify_draft_step(ctx, f"win{sliding_window}_post_chunked_prefill_80")

    for step_idx, committed in enumerate((1, 2, 7, 1, 3, 5, 1, 2, 7, 3, 1, 7, 4, 7)):
        write_tokens(ctx, committed)
        ctx += committed
        verify_draft_step(
            ctx, f"win{sliding_window}_round_{step_idx}_commit_{committed}_ctx_{ctx}"
        )

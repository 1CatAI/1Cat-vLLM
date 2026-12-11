#!/usr/bin/env python3
"""Deterministic regression suite for hybrid SWA + EAGLE/DSpark prefix caching
(SingleTypeKVCacheManager._cached_windows +
 SlidingWindowManager.find_longest_cache_hit).
"""

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
from vllm.v1.request import Request


def _make_hybrid_manager(use_eagle: bool, num_blocks: int = 8000):
    hfn = get_hash_fn_by_name("sha256")
    init_none_hash(hfn)
    hasher = get_request_block_hasher(4, hfn)
    g0 = KVCacheGroupSpec(
        ["conv"],
        SlidingWindowSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
            sliding_window=4,
        ),
    )
    g1 = KVCacheGroupSpec(
        ["local"],
        SlidingWindowSpec(
            block_size=32,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.float16,
            sliding_window=1024,
        ),
    )
    g2 = KVCacheGroupSpec(
        ["dspark"],
        SlidingWindowSpec(
            block_size=32,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.float16,
            sliding_window=4096,
        ),
    )
    g3 = KVCacheGroupSpec(
        ["full"],
        FullAttentionSpec(
            block_size=64, num_kv_heads=4, head_size=128, dtype=torch.uint8
        ),
    )
    cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(size=1024, shared_by=["conv", "local", "dspark", "full"])
        ],
        kv_cache_groups=[g0, g1, g2, g3],
    )
    mgr = KVCacheManager(
        kv_cache_config=cfg,
        max_model_len=32768,
        hash_block_size=4,
        enable_caching=True,
        use_eagle=use_eagle,
    )
    return mgr, hasher


@pytest.mark.parametrize("use_eagle", [False, True])
@pytest.mark.parametrize(
    "base_len",
    [
        500,
        511,
        512,
        513,  # exact alignment=64 boundary (8*64 -1, 0, +1)
        2047,
        2048,
        2049,  # < dspark_win=4096 (32*64 -1, 0, +1)
        4095,
        4096,
        4097,  # exact dspark_win=4096 boundary (64*64 -1, 0, +1)
        5875,
        10240,
    ],
)
def test_hybrid_swa_eagle_consecutive_append_hits(use_eagle: bool, base_len: int):
    """Every consecutive append turn T2..T5 must hit the aligned prefix boundary
    without alternating 0-hits or double-pop shrink spirals.
    """
    mgr, hasher = _make_hybrid_manager(use_eagle=use_eagle)
    alignment = 64
    eagle_drop = alignment if use_eagle else 0
    delta = 14
    lookahead = 7 if use_eagle else 0

    toks = list(range(100000 + base_len, 100000 + 2 * base_len))
    for t in range(1, 6):
        req = Request(
            request_id=f"e{int(use_eagle)}_{base_len}_{t}",
            prompt_token_ids=list(toks),
            sampling_params=SamplingParams(max_tokens=12),
            pooling_params=None,
            block_hasher=hasher,
        )
        comp_blocks, num_hit = mgr.get_computed_blocks(req)
        req.num_computed_tokens = num_hit
        rem = len(toks) - num_hit
        first = True
        while rem > 0:
            step = min(2000, rem)
            mgr.allocate_slots(
                req,
                step,
                new_computed_blocks=(comp_blocks if first else None),
                num_lookahead_tokens=lookahead,
            )
            first = False
            req.num_computed_tokens += step
            rem -= step
        for d in range(12):
            req.append_output_token_ids(900000 + t * 100 + d)
            mgr.allocate_slots(req, 1, num_lookahead_tokens=lookahead)
            req.num_computed_tokens += 1
        mgr.free(req)

        if t >= 2:
            unreused = len(toks) - num_hit
            # Upper bound: at most 1 partial block + EAGLE drop + delta new tokens
            # (with a small extra block margin when T1 ended mid-block).
            max_unreused = alignment + eagle_drop + delta + alignment
            assert unreused <= max_unreused, (
                f"use_eagle={use_eagle} base={base_len} T{t}: prompt={len(toks)} "
                f"hit={num_hit} unreused={unreused} > {max_unreused}"
            )
            if base_len >= 2047:
                assert (num_hit / len(toks)) >= 0.90, (
                    f"use_eagle={use_eagle} base={base_len} T{t}: "
                    f"hit_rate={num_hit / len(toks):.3f} < 0.90"
                )
        toks = toks + [500000 + t * 100 + j for j in range(delta)]


@pytest.mark.parametrize("use_eagle", [False, True])
@pytest.mark.parametrize("window_regime", [512, 4096])
def test_hybrid_swa_eagle_all_mod64_residues(use_eagle: bool, window_regime: int):
    """Exhaustive property sweep over every residue r in [0..63] modulo alignment=64
    (covering all residues mod bs=4, 32, 64) in both <4K and >=4K regimes."""
    alignment = 64
    eagle_drop = alignment if use_eagle else 0
    delta = 17
    lookahead = 7 if use_eagle else 0

    for r in range(64):
        base_len = window_regime + r
        mgr, hasher = _make_hybrid_manager(use_eagle=use_eagle, num_blocks=2000)
        toks = list(range(200000 + r * 10000, 200000 + r * 10000 + base_len))
        for t in range(1, 4):
            req = Request(
                request_id=f"res_{int(use_eagle)}_{window_regime}_{r}_{t}",
                prompt_token_ids=list(toks),
                sampling_params=SamplingParams(max_tokens=4),
                pooling_params=None,
                block_hasher=hasher,
            )
            comp_blocks, num_hit = mgr.get_computed_blocks(req)
            req.num_computed_tokens = num_hit
            mgr.allocate_slots(
                req,
                len(toks) - num_hit,
                new_computed_blocks=comp_blocks,
                num_lookahead_tokens=lookahead,
            )
            req.num_computed_tokens = len(toks)
            for d in range(4):
                req.append_output_token_ids(800000 + t * 100 + d)
                mgr.allocate_slots(req, 1, num_lookahead_tokens=lookahead)
                req.num_computed_tokens += 1
            mgr.free(req)

            if t >= 2:
                unreused = len(toks) - num_hit
                max_unreused = alignment + eagle_drop + delta + alignment
                assert unreused <= max_unreused, (
                    f"r={r} base={base_len} use_eagle={use_eagle} T{t}: "
                    f"prompt={len(toks)} hit={num_hit} "
                    f"unreused={unreused} > {max_unreused}"
                )
            toks = toks + [700000 + t * 100 + j for j in range(delta)]


@pytest.mark.parametrize("use_eagle", [False, True])
def test_hybrid_swa_eagle_sibling_branch_behavior(use_eagle: bool):
    """Document sibling-branch hit behavior under SWA conv_state (sw=4):
    - Sibling diverging AFTER the shared last_aligned boundary hits the shared prefix.
    - Sibling diverging INSIDE the last aligned block after a prior sibling advanced
      conv_state's single last_aligned slot misses because conv_state only retains
      _cached_windows(last_request) (addressed by a separate follow-up policy PR)."""
    mgr, hasher = _make_hybrid_manager(use_eagle=use_eagle, num_blocks=4000)
    alignment = 64
    lookahead = 7 if use_eagle else 0
    # Shared prefix of exact aligned length 4096 + 32 tokens = 4128
    shared = list(range(300000, 300000 + 4128))
    req_a = Request(
        request_id="sib_a",
        prompt_token_ids=shared + list(range(400000, 400032)),
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        block_hasher=hasher,
    )
    cb_a, hit_a = mgr.get_computed_blocks(req_a)
    assert hit_a == 0
    mgr.allocate_slots(
        req_a,
        len(req_a.prompt_token_ids),
        new_computed_blocks=cb_a,
        num_lookahead_tokens=lookahead,
    )
    req_a.num_computed_tokens = len(req_a.prompt_token_ids)
    mgr.free(req_a)

    # Sibling B shares exact first 4128 tokens (diverges after 4096 aligned boundary)
    req_b = Request(
        request_id="sib_b",
        prompt_token_ids=shared + list(range(500000, 500032)),
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        block_hasher=hasher,
    )
    _, hit_b = mgr.get_computed_blocks(req_b)
    # Expected hit: 4096 (non-eagle) or 4032 (eagle drops 1 aligned block = 64)
    expected_min = 4096 - (alignment if use_eagle else 0)
    assert hit_b >= expected_min, (
        f"use_eagle={use_eagle}: sibling B hit={hit_b} < {expected_min}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

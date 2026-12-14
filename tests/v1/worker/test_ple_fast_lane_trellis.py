# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression tests for native EXL3 PLE trellis fast lane and sync decoder."""

import concurrent.futures
import time

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.quantization.exl3 import mul1_codebook
from vllm.models.qwen4_exp.nvidia.ngram_trellis_embedding import (
    ngram_trellis_decode_rows,
)
from vllm.v1.ple_offload.fast_lane import request_shape

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops._C, "ple_fast_lane_trellis_start")
    or not hasattr(torch.ops._C, "exl3_ngram_trellis_decode_rows_cpu"),
    reason="native EXL3 PLE trellis fast lane ops are not built/loaded",
)

ROW_DIM = 160
HEADS = 16
HEADER = 8
EOS = 2
MULTIPLIERS = [
    0x9E3779B97F4A7C15 & 0x7FFFFFFFFFFFFFFF,
    0x517CC1B727220A95,
    0x2545F4914F6CDD1D,
]


def _python_mod(mixed: int, size: int) -> int:
    if mixed >= (1 << 63):
        mixed -= 1 << 64
    return mixed % size


def _ref_hash_rows(
    tokens: np.ndarray,
    starts: np.ndarray,
    context: np.ndarray,
    sizes: list[int],
    offsets: list[int],
    num_tokens: int,
    num_reqs: int,
) -> torch.Tensor:
    m0, m1, m2 = [int(x) & 0xFFFFFFFFFFFFFFFF for x in MULTIPLIERS]
    max_seq = max(int(starts[r + 1] - starts[r]) for r in range(num_reqs))
    num_valid = min(int(starts[num_reqs]), num_tokens)

    def token_at(req: int, index: int) -> int:
        if index < 2:
            return int(context[req * 2 + index])
        begin = min(int(starts[req]), num_valid)
        end = min(int(starts[req + 1]), num_valid)
        pos = begin + index - 2
        if pos < end:
            return int(tokens[pos])
        return EOS

    out: list[int] = []
    req = 0
    for pos in range(num_tokens):
        while req + 1 < num_reqs and pos >= int(starts[req + 1]):
            req += 1
        col = min(max(pos - int(starts[req]), 0), max_seq - 1)
        cur = token_at(req, col + 2) & 0xFFFFFFFFFFFFFFFF
        prev_v = token_at(req, col + 1)
        prev2_v = EOS if prev_v == EOS else token_at(req, col)
        prev = prev_v & 0xFFFFFFFFFFFFFFFF
        prev2 = prev2_v & 0xFFFFFFFFFFFFFFFF
        mixed2 = ((cur * m0) ^ (prev * m1)) & 0xFFFFFFFFFFFFFFFF
        mixed3 = (mixed2 ^ (prev2 * m2)) & 0xFFFFFFFFFFFFFFFF
        for h in range(8):
            out.append(_python_mod(mixed2, sizes[h]) + offsets[h])
        for h in range(8, HEADS):
            out.append(_python_mod(mixed3, sizes[h]) + offsets[h])
    return torch.tensor(out, dtype=torch.long)


def _ref_decode(
    shards: list[torch.Tensor],
    shard_rows: int,
    K: int,
    head_bias: torch.Tensor,
    head_offsets: torch.Tensor,
    row_ids: torch.Tensor,
) -> torch.Tensor:
    cb = mul1_codebook(torch.device("cpu"))
    rows = row_ids.to(torch.long).reshape(-1)
    shard_idx = torch.div(rows, shard_rows, rounding_mode="floor")
    local = rows - shard_idx * shard_rows
    words = shards[0].shape[1]
    packed = torch.empty((rows.numel(), words), dtype=torch.int16)
    for si in torch.unique(shard_idx).tolist():
        mask = shard_idx == si
        packed[mask] = shards[si][local[mask]]
    heads = torch.searchsorted(head_offsets, rows, right=True) - 1
    bias = head_bias[heads]
    return ngram_trellis_decode_rows(packed, K, cb, bias).to(torch.float16)


def _make_table(
    K: int = 8, num_shards: int = 3, shard_rows: int = 1024, seed: int = 42
):
    g = torch.Generator().manual_seed(seed)
    words = 1 + (ROW_DIM * K) // 16
    num_rows = num_shards * shard_rows
    shards = []
    for _ in range(num_shards):
        raw = torch.randint(
            -32768, 32768, (shard_rows, words), dtype=torch.int16, generator=g
        )
        scales = (torch.rand((shard_rows,), generator=g) * 0.25 + 0.01).to(
            torch.float16
        )
        raw[:, 0] = scales.view(torch.int16)
        shards.append(raw.contiguous())
    head_bias = (
        (torch.randn((HEADS, ROW_DIM), generator=g) * 0.1)
        .to(torch.float32)
        .contiguous()
    )
    per_head = num_rows // HEADS
    sizes = [per_head] * HEADS
    offsets = [h * per_head for h in range(HEADS)]
    head_offsets = torch.tensor(offsets, dtype=torch.long)
    return (
        shards,
        shard_rows,
        words * 2,
        num_rows,
        head_bias,
        sizes,
        offsets,
        head_offsets,
    )


@pytest.mark.parametrize("K", [8, 4])
def test_sync_decode_parity_concurrency_and_exception(K: int) -> None:
    shards, shard_rows, src_row_bytes, num_rows, head_bias, _, _, head_offsets = (
        _make_table(K=K, seed=100 + K)
    )
    shard_ptrs = [int(s.data_ptr()) for s in shards]
    g = torch.Generator().manual_seed(200 + K)
    all_ids = torch.randint(0, num_rows, (2048,), dtype=torch.long, generator=g)
    ref_all = _ref_decode(shards, shard_rows, K, head_bias, head_offsets, all_ids)

    for nt in (1, 2, 4, 8, 12, 16):
        got = torch.ops._C.exl3_ngram_trellis_decode_rows_cpu(
            shard_ptrs,
            shard_rows,
            src_row_bytes,
            num_rows,
            K,
            head_bias,
            head_offsets,
            all_ids,
            nt,
        )
        assert torch.equal(got, ref_all)

    def caller(cid: int) -> None:
        nts = [1, 4, 8, 12, 16, 8, 16, 2]
        ns = [64, 128, 256, 512, 1024, 1536, 2048, 333]
        for r in range(20):
            nt = nts[(cid + r) % len(nts)]
            n = ns[(cid * 3 + r) % len(ns)]
            start = (cid * 97 + r * 31) % (2048 - n + 1) if n < 2048 else 0
            sub_ids = all_ids[start : start + n].contiguous()
            got = torch.ops._C.exl3_ngram_trellis_decode_rows_cpu(
                shard_ptrs,
                shard_rows,
                src_row_bytes,
                num_rows,
                K,
                head_bias,
                head_offsets,
                sub_ids,
                nt,
            )
            assert torch.equal(got, ref_all[start : start + n])

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for fut in [ex.submit(caller, cid) for cid in range(8)]:
            fut.result()

    bad_ids = all_ids[:512].clone()
    bad_ids[300] = num_rows + 5
    with pytest.raises(RuntimeError):
        torch.ops._C.exl3_ngram_trellis_decode_rows_cpu(
            shard_ptrs,
            shard_rows,
            src_row_bytes,
            num_rows,
            K,
            head_bias,
            head_offsets,
            bad_ids,
            16,
        )

    got_after = torch.ops._C.exl3_ngram_trellis_decode_rows_cpu(
        shard_ptrs,
        shard_rows,
        src_row_bytes,
        num_rows,
        K,
        head_bias,
        head_offsets,
        all_ids,
        16,
    )
    assert torch.equal(got_after, ref_all)


@pytest.mark.parametrize(
    ("cache_bytes", "use_ring"),
    [(0, False), (16 << 20, True)],
)
def test_trellis_fast_lane_parallelism_switching_and_shutdown(
    cache_bytes: int, use_ring: bool
) -> None:
    K = 8
    (
        shards,
        shard_rows,
        src_row_bytes,
        num_rows,
        head_bias,
        sizes,
        offsets,
        head_offsets,
    ) = _make_table(K=K, seed=777)
    shard_ptrs = [int(s.data_ptr()) for s in shards]
    max_reqs, max_tokens = 16, 1024
    ring_reqs, ring_spec = 8, 5

    request = torch.zeros(request_shape(max_reqs, max_tokens), dtype=torch.long)
    draft_ring = (
        torch.zeros((HEADER + ring_reqs * (3 + ring_spec),), dtype=torch.long)
        if use_ring
        else None
    )
    results_bufs = [
        torch.empty((max_tokens, HEADS * ROW_DIM), dtype=torch.float16)
        for _ in range(4)
    ]
    flags = [torch.zeros((1,), dtype=torch.int32) for _ in range(4)]

    handle = torch.ops._C.ple_fast_lane_trellis_start(
        request,
        max_reqs,
        max_tokens,
        shard_ptrs,
        shard_rows,
        src_row_bytes,
        num_rows,
        K,
        head_bias,
        MULTIPLIERS,
        sizes,
        offsets,
        EOS,
        [int(b.data_ptr()) for b in results_bufs],
        [int(fl.data_ptr()) for fl in flags],
        cache_bytes,
        2000,
        True,
        draft_ring,
        ring_reqs if use_ring else 0,
        ring_spec if use_ring else 0,
        16,
    )
    try:
        rng = np.random.default_rng(1234 if cache_bytes == 0 else 5678)
        token_schedule = [1, 4, 64, 128, 6, 256, 32, 512, 8, 128, 64, 512]
        ring_round = 0
        for step, n_tok in enumerate(token_schedule):
            if use_ring and (step % 2 == 0):
                ring_round += 1
                draft_ring[2] = ring_reqs
                base = HEADER
                for r in range(ring_reqs):
                    draft_ring[base + r * 3 + 0] = int(rng.integers(10, 50000))
                    draft_ring[base + r * 3 + 1] = int(rng.integers(10, 50000))
                    draft_ring[base + r * 3 + 2] = int(rng.integers(10, 50000))
                dbase = base + ring_reqs * 3
                for r in range(ring_reqs * ring_spec):
                    draft_ring[dbase + r] = int(rng.integers(10, 50000))
                draft_ring[1] = ring_spec + 1
                draft_ring[0] = ring_round
                time.sleep(0.0005)

            for b in results_bufs:
                b[:n_tok].view(torch.int16).fill_(-8531)

            n_reqs = min(max_reqs, max(1, n_tok // 8))
            starts = np.linspace(0, n_tok, n_reqs + 1, dtype=np.int64)
            context = rng.integers(10, 50000, size=(n_reqs * 2,), dtype=np.int64)
            toks = rng.integers(10, 50000, size=(n_tok,), dtype=np.int64)

            s_off = HEADER
            c_off = s_off + max_reqs + 1
            t_off = c_off + max_reqs * 2
            request[s_off : s_off + n_reqs + 1] = torch.from_numpy(starts)
            request[c_off : c_off + n_reqs * 2] = torch.from_numpy(context)
            request[t_off : t_off + n_tok] = torch.from_numpy(toks)
            request[1] = n_tok
            request[2] = n_reqs

            for fl in flags:
                fl[0] = 0
            seq = step + 1
            request[0] = seq

            t0 = time.monotonic()
            while any(int(fl[0].item()) != 1 for fl in flags):
                assert time.monotonic() - t0 < 10.0, (
                    f"timeout at step={step} n_tok={n_tok}"
                )
                time.sleep(0.00005)

            assert int(request[4].item()) == seq
            row_ids = _ref_hash_rows(
                toks, starts, context, sizes, offsets, n_tok, n_reqs
            )
            expected = _ref_decode(
                shards, shard_rows, K, head_bias, head_offsets, row_ids
            ).reshape(n_tok, HEADS * ROW_DIM)
            for b in results_bufs:
                assert torch.equal(b[:n_tok], expected)

        st = torch.ops._C.ple_fast_lane_trellis_stats(handle).tolist()
        assert st[6] == 0
    finally:
        torch.ops._C.ple_fast_lane_trellis_stop(handle)

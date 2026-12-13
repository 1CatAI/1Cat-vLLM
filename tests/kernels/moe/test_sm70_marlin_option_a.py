# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and A/B benchmark tests for sm_70 Marlin Option A Dual-Stream P2P MoE."""

from __future__ import annotations

import argparse
import time

try:
    import pytest
except ImportError:  # pragma: no cover - allow standalone execution without pytest
    pytest = None  # type: ignore[assignment]
import torch

from vllm.model_executor.layers.fused_moe.experts.sm70_marlin_option_a import (
    MarlinOptionAMegaMoELayer,
    MarlinSharedForeignSlotPool,
    load_sm70_marlin_p2p_native,
    quantize_experts_to_marlin_u4b8,
    run_marlin_expert_subset,
)


def _skip_unless_multi_v100() -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        if pytest is not None:
            pytest.skip("Requires >= 2 CUDA GPUs")
        return False
    major, _minor = torch.cuda.get_device_capability(0)
    if major != 7:
        if pytest is not None:
            pytest.skip("sm_70 Marlin P2P borrowing test targets Volta (CC 7.x)")
        return False
    return True


def test_sm70_marlin_option_a_parity_and_graph_pool():
    if not _skip_unless_multi_v100():
        return
    native = load_sm70_marlin_p2p_native()
    for r in range(2):
        torch.cuda.set_device(r)
        _ = torch.empty((1,), device=f"cuda:{r}")
    native.enable_p2p(2)
    torch.cuda.set_device(0)

    # Verify CUDA-Graph safe double-buffered bank reuse
    pool = MarlinSharedForeignSlotPool(0, 2, 4096, 2048, 128, 2, native=native)
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        pool.ready_flags_banks[0].fill_(100)
        pool.acquire_bank(0, step_epoch=10, stream=stream)
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        pool.ready_flags_banks[0].fill_(100)
        pool.acquire_bank(0, step_epoch=10, stream=stream)
    stream.synchronize()
    g.replay()
    stream.synchronize()
    del pool, g, stream

    for H, I in [(4096, 2048), (5120, 2304)]:
        E, epr, top_k, T = 16, 8, 2, 1024
        torch.manual_seed(7)
        rank_banks, pools = [], []
        for r in range(2):
            w1 = torch.randn((epr, 2 * I, H), dtype=torch.float16, device=f"cuda:{r}") * 0.03
            w2 = torch.randn((epr, H, I), dtype=torch.float16, device=f"cuda:{r}") * 0.03
            rank_banks.append(quantize_experts_to_marlin_u4b8(w1, w2, group_size=128))
            pools.append(MarlinSharedForeignSlotPool(r, 4, H, I, group_size=128, num_banks=2, native=native))
            del w1, w2
        torch.cuda.empty_cache()

        layer = MarlinOptionAMegaMoELayer(native, rank_banks, pools, capacity_factor=1.05)
        xs, ids_l, ws_l = [], [], []
        for r in range(2):
            x = torch.randn((T, H), dtype=torch.float16, device=f"cuda:{r}") * 0.2
            ids = torch.zeros((T, top_k), dtype=torch.int32, device=f"cuda:{r}")
            hot = int(T * 0.85)
            ids[:hot, 0] = 0
            ids[hot:, 0] = torch.randint(1, E, (T - hot,), dtype=torch.int32, device=f"cuda:{r}")
            ids[:, 1] = torch.randint(1, E, (T,), dtype=torch.int32, device=f"cuda:{r}")
            w = torch.full((T, top_k), 0.5, dtype=torch.float32, device=f"cuda:{r}")
            xs.append(x); ids_l.append(ids); ws_l.append(w)

        ref_y = layer.forward_static_unbalanced(xs, ids_l, ws_l)
        opt_y, plan = layer.forward_option_a(xs, ids_l, ws_l, layer_id=0)
        err = max((opt_y[0] - ref_y[0]).abs().max().item(), (opt_y[1] - ref_y[1]).abs().max().item())
        assert int(plan.foreign_used[1]) >= 1
        assert err < 1e-3, f"Max error exceeded tolerance for H={H},I={I}: {err}"
        print(f"PASS Option A (H={H},I={I}): loads={list(plan.rank_total_load[:2])} used1={plan.foreign_used[1]} max_err={err:.6f}")
        del layer, rank_banks, pools
        torch.cuda.empty_cache()


def _bench_ms(fn, warmup: int = 2, iters: int = 8) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    return (time.perf_counter() - t0) / iters * 1000.0


def run_ab_benchmark() -> None:
    native = load_sm70_marlin_p2p_native()
    for r in range(2):
        torch.cuda.set_device(r)
        _ = torch.empty((1,), device=f"cuda:{r}")
    native.enable_p2p(2)
    torch.cuda.set_device(0)

    for H, I in [(4096, 2048), (5120, 2304)]:
        E, epr, top_k = 16, 8, 2
        torch.manual_seed(42)
        rank_banks, pools = [], []
        for r in range(2):
            w1 = torch.randn((epr, 2 * I, H), dtype=torch.float16, device=f"cuda:{r}") * 0.03
            w2 = torch.randn((epr, H, I), dtype=torch.float16, device=f"cuda:{r}") * 0.03
            rank_banks.append(quantize_experts_to_marlin_u4b8(w1, w2, group_size=128))
            pools.append(MarlinSharedForeignSlotPool(r, 4, H, I, group_size=128, num_banks=2, native=native))
            del w1, w2
        torch.cuda.empty_cache()

        layer = MarlinOptionAMegaMoELayer(native, rank_banks, pools, capacity_factor=1.05)
        for regime, T in [("skew_85pct", 2048), ("skew_85pct", 4096), ("collapse_100pct_r0", 2048)]:
            xs, ids_l, ws_l = [], [], []
            for r in range(2):
                x = torch.randn((T, H), dtype=torch.float16, device=f"cuda:{r}") * 0.2
                ids = torch.zeros((T, top_k), dtype=torch.int32, device=f"cuda:{r}")
                if regime == "skew_85pct":
                    hot = int(T * 0.85)
                    ids[:hot, 0] = 0
                    ids[hot:, 0] = torch.randint(1, E, (T - hot,), dtype=torch.int32, device=f"cuda:{r}")
                    ids[:, 1] = torch.randint(1, E, (T,), dtype=torch.int32, device=f"cuda:{r}")
                else:
                    ids[:, 0] = 0
                    ids[:, 1] = torch.randint(1, 6, (T,), dtype=torch.int32, device=f"cuda:{r}")
                w = torch.full((T, top_k), 0.5, dtype=torch.float32, device=f"cuda:{r}")
                xs.append(x); ids_l.append(ids); ws_l.append(w)

            prep = layer.prepare_dispatch_metadata(xs, ids_l, ws_l, layer_id=0)
            p = prep["plan"]
            unbal = [sum(p.expert_total_load[:epr]), sum(p.expert_total_load[epr:E])]
            bal = list(p.rank_total_load[:2])

            flat_x_u = torch.cat([xs[r].unsqueeze(1).expand(T, top_k, H).reshape(-1, H).to("cuda:0") for r in range(2)], 0)
            flat_e_u = torch.cat([ids_l[r].reshape(-1).to("cuda:0") for r in range(2)], 0)
            flat_w_u = torch.cat([ws_l[r].reshape(-1).to("cuda:0") for r in range(2)], 0)
            u_buckets = []
            for owner in range(2):
                m = (flat_e_u >= owner * epr) & (flat_e_u < (owner + 1) * epr)
                u_buckets.append((
                    flat_x_u[m].to(f"cuda:{owner}").contiguous(),
                    (flat_e_u[m] - owner * epr).to(torch.int32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                    flat_w_u[m].to(torch.float32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                ))
            torch.cuda.synchronize(0); torch.cuda.synchronize(1)

            def _unbal_k():
                ys = []
                for owner in range(2):
                    xb, eb, wb = u_buckets[owner]
                    b = layer.rank_banks[owner]
                    with torch.cuda.device(owner):
                        with torch.cuda.stream(layer.comp_streams[owner]):
                            ys.append(run_marlin_expert_subset(xb, b.w1_q, b.w1_s, b.w2_q, b.w2_s, eb, wb, layer.workspaces[owner], epr))
                for r in range(2):
                    layer.comp_streams[r].synchronize()
                return ys

            ref_y = layer.forward_static_unbalanced(xs, ids_l, ws_l)
            opt_y, _ = layer.forward_option_a(xs, ids_l, ws_l, layer_id=0)
            err = max((opt_y[0] - ref_y[0]).abs().max().item(), (opt_y[1] - ref_y[1]).abs().max().item())
            assert err < 1e-3

            uk = _bench_ms(_unbal_k)
            ok = _bench_ms(lambda: layer.execute_option_a_compute(prep, epoch_override=layer.next_epoch(), include_combine=False))
            ue = _bench_ms(lambda: layer.forward_static_unbalanced(xs, ids_l, ws_l))
            oe = _bench_ms(lambda: layer.forward_option_a(xs, ids_l, ws_l, layer_id=0))
            print(f"[H={H} I={I} {regime:16s} T={T}] {unbal}->{bal} | Kern {uk:.2f}ms->{ok:.2f}ms ({uk/ok:.2f}x) | E2E {ue:.2f}ms->{oe:.2f}ms ({ue/oe:.2f}x) | err={err:.5f}")
        del layer, rank_banks, pools
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    test_sm70_marlin_option_a_parity_and_graph_pool()
    if args.bench:
        run_ab_benchmark()

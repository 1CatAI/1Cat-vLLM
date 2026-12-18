# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure grouped NVFP4 MoE split-K for Qwen4-35B local TP2 geometry.

Run on a rebuilt SM70 wheel, after the fused split4 admission patch. This
benchmarks a synthetic local shard (not the distributed model). No tuning table
is selected or modified automatically. Optionally pass captured topk_ids to
repeat the same routing for all arms.
"""

import argparse
import json
import os
import random
import statistics
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm import _custom_ops as ops  # noqa: F401
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
    Nvfp4SkinnySm70Experts,
    _ScaleCaches,
    qpn_prepack,
    skinny_w1_splitk,
    skinny_w2_splitk,
)

E, H, INTER, K = 256, 2048, 256, 8


def packed_weights(n: int, k: int):
    codes = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8)
    # E4M3 0x38/0x40 are finite positive scale bytes.
    scales = torch.randint(0, 2, (E, n, k // 16), dtype=torch.uint8) * 8 + 56
    for e in range(E):
        q, s = qpn_prepack(codes[e], scales[e])
        codes[e].view(-1).copy_(q)
        scales[e].view(-1).copy_(s)
    return codes.cuda(), scales.cuda()


def graph_for(run, w1_split, w2_split):
    env = {
        "VLLM_SM70_SKINNY_W1_SPLITK": str(w1_split),
        "VLLM_SM70_SKINNY_W2_SPLITK": str(w2_split),
    }
    with patch.dict(os.environ, env):
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    return graph


def time_graph(graph, repeats):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    stop.record()
    stop.synchronize()
    return 1000.0 * start.elapsed_time(stop) / repeats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 24, 40, 64])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--route-ids", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("An available SM70 GPU is required")
    if not all(1 <= m <= 64 for m in args.tokens):
        parser.error("tokens must be in 1..64")
    if args.repeats < 1 or args.trials < 1:
        parser.error("repeats and trials must be positive")
    torch.manual_seed(1713)
    rng = random.Random(1713)
    w13, s13 = packed_weights(2 * INTER, H)
    w2, s2 = packed_weights(H, INTER)
    g1 = torch.full((E,), 0.05, device="cuda")
    g2 = torch.full((E,), 0.05, device="cuda")
    experts = Nvfp4SkinnySm70Experts.__new__(Nvfp4SkinnySm70Experts)
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    experts._scale_mode = 0
    experts._w1_block_scales, experts._w2_block_scales = s13, s2
    experts._scale_caches = _ScaleCaches(
        g1=g1.tolist(),
        g2=g2.tolist(),
        g1_t=g1,
        g2_t=g2,
        w1_scales_u8=s13,
        w2_scales_u8=s2,
    )
    route_ids = None
    if args.route_ids:
        route_ids = torch.load(args.route_ids, map_location="cpu", weights_only=True)
        if (
            not isinstance(route_ids, torch.Tensor)
            or route_ids.ndim != 2
            or route_ids.shape[1] != K
            or route_ids.dtype not in (torch.int32, torch.int64)
            or route_ids.shape[0] < max(args.tokens)
            or not ((route_ids >= 0) & (route_ids < E)).all()
        ):
            parser.error("route-ids must be integer [>=max(tokens),8] in [0,256)")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "geometry": [E, H, INTER, K],
                "scope": "synthetic local TP2 shard",
            }
        ),
        flush=True,
    )
    for m in args.tokens:
        x = torch.randn(m, H, device="cuda", dtype=torch.float16) * 0.1
        weights = torch.rand(m, K, device="cuda").softmax(-1)
        out = torch.empty_like(x)
        patterns = ("uniform", "skewed") if route_ids is None else ("captured",)
        for pattern in patterns:
            if route_ids is not None:
                ids = route_ids[:m].to("cuda").contiguous()
            else:
                bank = E if pattern == "uniform" else 16
                ids = torch.rand(m, bank, device="cuda").topk(K).indices
            ids = ids.to(torch.int32)

            def run(out=out, x=x, weights=weights, ids=ids):
                experts._apply_grouped(
                    out,
                    x,
                    w13,
                    w2,
                    weights,
                    ids,
                    MoEActivation.SILU,
                    None,
                    False,
                )

            base = (skinny_w1_splitk(m, H), skinny_w2_splitk(m, INTER))
            # Change only one stage at a time relative to the baseline.
            arms = sorted(
                {base}
                | {(s, base[1]) for s in (4, 8, 16)}
                | {(base[0], s) for s in (1, 2, 4, 8, 16)}
            )
            graphs = {arm: graph_for(run, *arm) for arm in arms}
            graphs[base].replay()
            reference = out.float().clone()
            if not torch.isfinite(reference).all():
                raise RuntimeError("Nonfinite baseline")
            for arm, graph in graphs.items():
                graph.replay()
                torch.testing.assert_close(
                    out.float(), reference, rtol=0.03, atol=0.005
                )
            samples = {arm: [] for arm in arms}
            for _ in range(args.trials):
                rng.shuffle(arms)
                for arm in arms:
                    samples[arm].append(time_graph(graphs[arm], args.repeats))
            for arm in sorted(arms):
                print(
                    json.dumps(
                        {
                            "tokens": m,
                            "routing": pattern,
                            "w1_splitk": arm[0],
                            "w2_splitk": arm[1],
                            "baseline": arm == base,
                            "median_us": statistics.median(samples[arm]),
                            "samples_us": samples[arm],
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()

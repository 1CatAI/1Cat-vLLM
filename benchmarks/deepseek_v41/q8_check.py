# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU check of v41q8.so against float64 (one GPU, synthetic inputs).

v41q8.so is built from a copy of the QPN8 kernels in which build.py rewrites
the block scale from one per 128 K values to one per 32 (V4.1 dense FP8
weights carry one UE8M0 scale per 32 x 32 block). Nothing else in the tree
runs it against a reference. This does, operator by operator:

    gemm, gemm2          M 1..8, every split the shape allows, 1 and 2 chains
    gemm_ksplit          K split across CTAs
    gemm_rows, gemm2_rows  M 9..64 (through fp8_linear.q8_rows / q8_rows2)
    gemm_channel         one scale per output channel (draft head)
    gemm_grouped         K 4096, groups of 1024 rows, and the same projection
                         group by group

Weights are random E4M3 codes of both signs with random UE8M0 block scales;
the reference is x @ W^T in float64 from the codes. Tolerance: rtol 1e-3,
atol 1e-4 on the FP16 result (as tests/models/test_deepseek_v41_fp8_linear.py).

Cases whose K is exactly split * 128 are counted apart: there a warp's K span
is one 128-K block, the condition of the kernel's block-scale hoist, which
must be off in the 32-K copy.

Synthetic data only. Needs v41q8.so beside v41k.so; pass v41k.so with --lib
or VLLM_V41K_LIB (default: the in-tree build). Exit status 1 on any case
outside the tolerance.

    python benchmarks/deepseek_v41/q8_check.py --lib /path/v41k.so
"""

import argparse
import json
import os
import sys

import torch

RTOL, ATOL = 1e-3, 1e-4
SHAPES = (
    (2048, 4096),
    (8192, 2048),
    (4096, 1024),
    (1024, 512),
    (5120, 576),
    (8192, 1280),
    (512, 5120),
    (1024, 4096),
)


def e4m3(raw):
    """E4M3 bytes -> float64 by the format's definition (no NaN codes here)."""
    r = raw.to(torch.int64)
    sign = 1.0 - 2.0 * ((r >> 7) & 1).double()
    exp, man = (r >> 3) & 15, (r & 7).double()
    normal = (1.0 + man / 8.0) * torch.exp2(exp.double() - 7.0)
    return sign * torch.where(exp == 0, man * 2.0**-9, normal)


def block_weight(raw, scale):
    """Codes [N, K] and UE8M0 exponents [N/32, K/32] -> the float64 matrix."""
    n, k = raw.shape
    s = torch.exp2(scale.double() - 127.0)
    s = s.repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)[:, :k]
    return e4m3(raw) * s


class Report:
    def __init__(self, verbose):
        self.rows, self.verbose = [], verbose

    def add(self, op, n, k, m, split, note, hoist, out, ref):
        expected = ref.half().double()
        diff = (out.double() - expected).abs()
        bad = (diff > ATOL + RTOL * expected.abs()) | ~torch.isfinite(out.double())
        diff = torch.nan_to_num(diff, nan=1e30, posinf=1e30)
        rel = float(diff.norm() / ref.norm().clamp_min(1e-30))
        ok = not bool(bad.any())
        self.rows.append(
            {"op": op, "n": n, "k": k, "m": m, "split": split, "hoist": hoist, "ok": ok}
        )
        if self.verbose or not ok:
            print(
                f"{op:12s} N={n:5d} K={k:5d} M={m:2d} split={split!s:>3s} "
                f"{note:16s} rel={rel:8.1e} outside={100 * float(bad.double().mean()):6.2f}% "
                f"{'ok ' if ok else 'BAD'}{' K == split*128' if hoist else ''}",
                file=sys.stderr,
            )


def run(report, fp8, dev, gen):
    ops = torch.ops.v41q8

    def randint(lo, hi, shape):
        return torch.randint(
            lo, hi, shape, generator=gen, device=dev, dtype=torch.uint8
        )

    def codes(n, k):
        return randint(0, 127, (n, k)) | (randint(0, 2, (n, k)) << 7)

    def inputs(*shape):
        return torch.randn(*shape, generator=gen, device=dev).half() * 0.1

    def empty(m, n):
        return torch.full((m, n), float("nan"), dtype=torch.float16, device=dev)

    for n, k in SHAPES:
        raw, scale = codes(n, k), randint(111, 119, (n // 32, k // 32))
        weight = block_weight(raw, scale)
        prepared = fp8.q8_prepare(raw, scale)
        packed, half_scales, auto = prepared
        groups, na = k // 16, (n // 64) * 32
        for m in (1, 6, 8):
            x = inputs(m, k)
            ref = x.double() @ weight.T
            out = fp8.q8_linear(x, prepared, n)  # the runtime's split, 2 chains
            report.add(
                "q8_linear", n, k, m, auto, "runtime's split", k == auto * 128, out, ref
            )
            for split in (4, 8, 16, 32):
                if groups % split:
                    continue
                for chains in (1, 2) if m == 6 else (2,):
                    out = empty(m, n)
                    ops.gemm(out, x, packed, half_scales, split, chains)
                    report.add(
                        "gemm",
                        n,
                        k,
                        m,
                        split,
                        f"chains={chains}",
                        k == split * 128,
                        out,
                        ref,
                    )
                if m == 6:
                    a, b = empty(m, na), empty(m, n - na)
                    ops.gemm2(a, b, x, packed, half_scales, split, 2)
                    out = torch.cat([a, b], 1)
                    report.add(
                        "gemm2", n, k, m, split, f"Na={na}", k == split * 128, out, ref
                    )
            for warps, parts in ((4, 1), (8, 1), (4, 2), (16, 1)):
                if m != 6 or groups % (warps * parts):
                    continue
                tickets = torch.zeros(n // 32, dtype=torch.int32, device=dev)
                out = empty(m, n)
                ops.gemm_ksplit(out, x, packed, half_scales, tickets, warps, parts, 2)
                report.add(
                    "gemm_ksplit", n, k, m, warps, f"parts={parts}", False, out, ref
                )
        for m in (9, 16, 33, 64):
            x = inputs(m, k)
            ref = x.double() @ weight.T
            out = fp8.q8_rows(x, packed, half_scales, n)
            report.add("gemm_rows", n, k, m, "-", "q8_rows", False, out, ref)
            if m in (9, 64):
                a, b = fp8.q8_rows2(x, packed, half_scales, na, n - na)
                out = torch.cat([a, b], 1)
                report.add("gemm2_rows", n, k, m, "-", f"Na={na}", False, out, ref)
        if (k // 16) % 16 == 0:
            w16 = (torch.randn(n, k, generator=gen, device=dev) * 0.05).half()
            channel = fp8.q8_channel_prepare(w16)
            row = w16.float().abs().amax(dim=1).clamp_min(1e-30) / 448.0
            raw_c = (
                (w16.float() / row[:, None]).to(torch.float8_e4m3fn).view(torch.uint8)
            )
            # with the FP16 scales the kernel is given
            weight_c = e4m3(raw_c) * (channel[1].double() / 256.0)[:, None]
            for m in (1, 6):
                x = inputs(m, k)
                out = fp8.q8_channel_linear(x, channel, n)
                report.add(
                    "gemm_channel",
                    n,
                    k,
                    m,
                    channel[2],
                    "",
                    False,
                    out,
                    x.double() @ weight_c.T,
                )

    # wo_a as the runtime has it: K 4096, groups of 1024 rows
    for g in (2, 8):
        n, k = g * 1024, 4096
        raw, scale = codes(n, k), randint(111, 119, (n // 32, k // 32))
        weight = block_weight(raw, scale)
        packed, half_scales, _ = fp8.q8_prepare(raw, scale)
        for m in (1, 6):
            x = inputs(m, g, k)
            ref = torch.cat(
                [
                    x[:, i].double() @ weight[i * 1024 : (i + 1) * 1024].T
                    for i in range(g)
                ],
                1,
            )
            tickets = torch.zeros(n // 32, dtype=torch.int32, device=dev)
            out = empty(m, n)
            ops.gemm_grouped(out, x.contiguous(), packed, half_scales, tickets, 4, 8, 2)
            report.add("gemm_grouped", n, k, m, 4, f"G={g} parts=8", False, out, ref)
            parts = []
            for i in range(g):
                rows = slice(i * 1024, (i + 1) * 1024)
                one = fp8.q8_prepare(
                    raw[rows].contiguous(), scale[i * 32 : (i + 1) * 32].contiguous()
                )
                parts.append(fp8.q8_linear(x[:, i].contiguous(), one, 1024))
            out = torch.cat(parts, 1)
            report.add(
                "per group", n, k, m, one[2], f"G={g}", k == one[2] * 128, out, ref
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lib", default=os.environ.get("VLLM_V41K_LIB", ""), help="v41k.so"
    )
    ap.add_argument("--seed", type=int, default=4132)
    ap.add_argument("--verbose", action="store_true", help="one line per case")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA device")
    if args.lib:
        os.environ["VLLM_V41K_LIB"] = args.lib

    from vllm.model_executor.layers.quantization.gguf_v41_moe import (
        default_v41k_library,
    )
    from vllm.models.deepseek_v41 import fp8_linear as fp8

    library = default_v41k_library().replace("v41k.so", "v41q8.so")
    if not fp8.q8_ready():
        sys.exit(f"{library} was not loaded (missing, or VLLM_V41_Q8 is not 1)")
    probe = torch.cat([torch.arange(0, 127), torch.arange(128, 255)]).to(torch.uint8)
    assert torch.equal(e4m3(probe).float(), probe.view(torch.float8_e4m3fn).float())

    dev = torch.device("cuda", 0)
    report = Report(args.verbose)
    run(report, fp8, dev, torch.Generator(device="cuda").manual_seed(args.seed))
    torch.accelerator.synchronize()

    rows = report.rows
    by_op = {}
    for r in rows:
        t = by_op.setdefault(r["op"], {"cases": 0, "outside": 0})
        t["cases"] += 1
        t["outside"] += 0 if r["ok"] else 1
    hoist = [r for r in rows if r["hoist"]]
    outside = sum(1 for r in rows if not r["ok"])
    out = {
        "library": library,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "rtol": RTOL,
        "atol": ATOL,
        "cases": len(rows),
        "outside": outside,
        "k_is_split_x_128": {
            "cases": len(hoist),
            "outside": sum(1 for r in hoist if not r["ok"]),
        },
        "by_operator": by_op,
        "ok": outside == 0,
    }
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

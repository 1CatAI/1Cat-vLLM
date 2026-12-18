# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real TP2 NCCL conditional-child qualification, not sampler admission."""

import datetime
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm import _sm70_ops  # noqa: F401


@torch.inference_mode()
def _worker(rank, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        for requests in (1, 2, 4):
            for width in (8, 16):
                rows = requests * width
                # Actual TP2 vocabulary width and reference collective payload.
                local = torch.empty((rows, 124160), dtype=torch.float16, device="cuda")
                gathered = torch.empty(
                    (2 * rows, 124160), dtype=torch.float16, device="cuda"
                )
                result = torch.empty((rows,), dtype=torch.float32, device="cuda")
                request_flags = torch.zeros(rows, dtype=torch.bool, device="cuda")
                flags = torch.empty_like(request_flags)
                counters = torch.zeros(2, dtype=torch.int64, device="cuda")

                def reference(gathered=gathered, local=local, result=result, rows=rows):
                    dist.all_gather_into_tensor(gathered, local)
                    # A consumer must run after the captured collective.
                    result.copy_(gathered[:rows, 0].float() + gathered[rows:, 0])

                local.fill_(rank + 1)
                reference()
                torch.cuda.synchronize()
                prefix = torch.cuda.CUDAGraph(keep_graph=True)
                ref = torch.cuda.CUDAGraph(keep_graph=True)
                compact = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(prefix):
                    flags.copy_(request_flags)
                with torch.cuda.graph(ref):
                    reference()
                with torch.cuda.graph(compact):
                    result.fill_(-13)

                # All ranks must agree on native capability before instantiation.
                status = torch.ops._C.sm70_sampler_graph_prepare_collective(
                    flags, ref.raw_cuda_graph()
                )
                if status == 0:
                    status = torch.ops._C.sm70_sampler_graph_attach_branch(
                        flags,
                        prefix.raw_cuda_graph(),
                        ref.raw_cuda_graph(),
                        compact.raw_cuda_graph(),
                        counters,
                    )
                statuses = [None, None]
                dist.all_gather_object(statuses, status)
                assert statuses == [0, 0], (
                    f"TP2 native conditional bridge rejected {requests=}, {width=}: "
                    f"{statuses}"
                )
                prefix.instantiate()

                # Both ranks take the same branch; a final-row flag must switch
                # the complete batch. Change input storage contents on every replay.
                for step in range(6):
                    local.fill_(rank + step + 1)
                    request_flags.zero_()
                    if step % 2:
                        request_flags[-1] = True
                    result.fill_(float("nan"))
                    prefix.replay()
                    expected = 2 * step + 3 if step % 2 else -13
                    assert torch.all(result == expected)
                assert counters.cpu().tolist() == [3, 3]
                torch.cuda.synchronize()
                # Release graph-owned buffers before trying another geometry.
                del prefix, ref, compact
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two GPUs")
def test_real_tp2_sampler_conditional_nccl_collective(tmp_path):
    if any(torch.cuda.get_device_capability(i) != (7, 0) for i in range(2)):
        pytest.skip("Requires two SM70 GPUs")
    if not hasattr(torch.ops._C, "sm70_sampler_graph_prepare_collective"):
        pytest.skip("Requires native sampler graph bridge")
    rendezvous = (tmp_path / "nccl-rendezvous").absolute().as_uri()
    context = mp.spawn(_worker, args=(rendezvous,), nprocs=2, join=False)
    # Capture/replay can hang on a rejected topology. Never let a qualification
    # test hang CI indefinitely; both children are stopped on timeout/failure.
    deadline = time.monotonic() + 180
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("TP2 conditional NCCL graph qualification timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()

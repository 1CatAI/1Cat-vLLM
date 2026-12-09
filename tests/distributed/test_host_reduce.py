# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The host-memory two-rank all-reduce gives NCCL's bits, eagerly and in a graph."""

import os
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

with suppress(ModuleNotFoundError):
    import vllm._C  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config.kernel import HostReduceConfig
from vllm.distributed.device_communicators.host_reduce import (
    HostReduceCommunicator,
)

SIZES = [8, 4096, 5120, 3 * 5120, 8 * 5120, 131072]


def _worker(rank: int, port: int, failures) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    init = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=2)
    cpu_group = dist.new_group(backend="gloo")
    comm = HostReduceCommunicator(cpu_group, device, "tp:0")
    try:
        assert comm.status["enabled"], comm.status
        generator = torch.Generator(device=device).manual_seed(1234 + rank)
        for size in SIZES:
            for _ in range(3):
                x = torch.randn(size, generator=generator, device=device)
                x = x.half()
                expected = x.clone()
                dist.all_reduce(expected)
                got = comm.all_reduce(x)
                assert got is not None
                assert torch.equal(got, expected), size
        static = torch.randn(5120, generator=generator, device=device).half()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = comm.all_reduce(static)
        for _ in range(4):
            static.copy_(torch.randn(5120, device=device).half())
            expected = static.clone()
            dist.all_reduce(expected)
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.equal(graph_out, expected)
        assert comm.all_reduce(torch.ones(3, device=device).half()) is None
        assert comm.all_reduce(torch.ones(8, device=device)) is None
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        failures.put(f"rank {rank}: {exc!r}")
        raise
    finally:
        comm.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not hasattr(torch.ops._C, "host_reduce_open"),
    reason="needs two GPUs and the native host all-reduce",
)
def test_host_reduce_matches_nccl():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    failures = ctx.Queue()
    mp.spawn(_worker, args=(port, failures), nprocs=2, join=True)
    assert failures.empty()


def _worker4(rank: int, port: int, failures) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    init = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=4)
    cpu_group = dist.new_group(backend="gloo")
    with _host_reduce_policy(HostReduceConfig(enable_tp4=True, max_bytes=524288)):
        comm = HostReduceCommunicator(cpu_group, device, "tp:0")
    try:
        assert comm.status["enabled"], comm.status
        assert comm.world_size == 4
        generator = torch.Generator(device=device).manual_seed(4321 + rank)
        for size in (2560, 6 * 2560, 48 * 2560, 72 * 2560):
            x = torch.randn(size, generator=generator, device=device).half()
            x2 = torch.randn(size, generator=generator, device=device).half()
            gathered = [torch.empty_like(x) for _ in range(4)]
            dist.all_gather(gathered, x)
            ref = (
                (gathered[0].float() + gathered[1].float())
                + (gathered[2].float() + gathered[3].float())
            ).half()
            got = comm.all_reduce(x)
            assert got is not None
            assert torch.equal(got, ref), f"mismatch size={size}"

            # Verify bit-identity across all 4 ranks
            got_all = [torch.empty_like(got) for _ in range(4)]
            dist.all_gather(got_all, got)
            for r in range(1, 4):
                assert torch.equal(got_all[0], got_all[r]), f"rank drift size={size}"

            # Verify fused sum2
            s_local = x + x2
            g_sum2 = [torch.empty_like(s_local) for _ in range(4)]
            dist.all_gather(g_sum2, s_local)
            ref2 = (
                (g_sum2[0].float() + g_sum2[1].float())
                + (g_sum2[2].float() + g_sum2[3].float())
            ).half()
            got2 = comm.all_reduce_sum2(x, x2)
            assert got2 is not None
            assert torch.equal(got2, ref2), f"sum2 mismatch size={size}"

        # CUDA graph capture + replay (both direct and striped sizes)
        for gsize in (6 * 2560, 48 * 2560):
            static = torch.randn(gsize, generator=generator, device=device).half()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out = comm.all_reduce(static)
            for _ in range(4):
                static.copy_(
                    torch.randn(gsize, generator=generator, device=device).half()
                )
                g_ref = [torch.empty_like(static) for _ in range(4)]
                dist.all_gather(g_ref, static)
                ref = (
                    (g_ref[0].float() + g_ref[1].float())
                    + (g_ref[2].float() + g_ref[3].float())
                ).half()
                graph.replay()
                torch.accelerator.synchronize()
                assert torch.equal(graph_out, ref), f"graph mismatch size={gsize}"
    except Exception as exc:  # noqa: BLE001
        failures.put(f"rank {rank}: {exc!r}")
        raise
    finally:
        comm.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4
    or not hasattr(torch.ops._C, "host_reduce4_open"),
    reason="needs four GPUs and the native 4-rank host all-reduce",
)
def test_host_reduce4_matches_fp32_and_graph():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    failures = ctx.Queue()
    mp.spawn(_worker4, args=(port, failures), nprocs=4, join=True)
    assert failures.empty()


def _host_reduce_policy(policy):
    kernel = SimpleNamespace(host_reduce=policy, collective_kernel_selections={})
    return patch(
        "vllm.distributed.device_communicators.host_reduce.get_current_vllm_config_or_none",
        return_value=SimpleNamespace(kernel_config=kernel),
    )


def _worker_cross_node_fallback(
    rank: int, world_size: int, port: int, mode: str, failures
) -> None:
    from multiprocessing import shared_memory

    import vllm.distributed.device_communicators.host_reduce as hr_mod

    os.environ["NCCL_P2P_DISABLE"] = "1"
    init = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world_size)
    device = torch.device("cuda", 0)
    open_called = []

    def _forbid_open(self) -> None:
        open_called.append(True)
        raise AssertionError("_open must not be called across nodes")

    orig_shm = shared_memory.SharedMemory

    def _remote_shm(*args, **kwargs):
        # Simulate ranks on another host that cannot open rank 0's /dev/shm probe.
        if not kwargs.get("create", False):
            raise FileNotFoundError("simulated remote node without shared /dev/shm")
        return orig_shm(*args, **kwargs)

    patches = [
        _host_reduce_policy(HostReduceConfig(enable_tp4=mode != "default")),
        patch.object(hr_mod.HostReduceCommunicator, "_open", _forbid_open),
        patch.object(hr_mod.current_platform, "is_cuda", return_value=True),
    ]
    expected_reason = "not_in_the_same_node"
    if mode == "default":
        expected_reason = "tp4_disabled_by_configuration"
    elif mode == "mock_same_node":
        same_node_vec = [True, True, False, False][:world_size]
        if world_size == 2:
            same_node_vec = [True, False]
        patches.append(
            patch.object(hr_mod, "in_the_same_node_as", return_value=same_node_vec)
        )
    elif mode == "real_shm_probe":
        remote_ranks = {1} if world_size == 2 else {2, 3}
        if rank in remote_ranks:
            patches.append(
                patch.object(shared_memory, "SharedMemory", side_effect=_remote_shm)
            )
    else:
        raise ValueError(f"unknown mode: {mode}")

    # Ensure operator presence check passes even in CPU-only environments so the
    # same-node shared-memory gate is definitely exercised.
    req_ops = hr_mod._OPS_2 if world_size == 2 else hr_mod._OPS_4
    missing_ops = [op for op in req_ops if not hasattr(torch.ops._C, op)]
    for op in missing_ops:
        patches.append(patch.object(torch.ops._C, op, object(), create=True))

    comm = None
    try:
        import contextlib

        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            comm = HostReduceCommunicator(dist.group.WORLD, device, "tp:0")

        assert not open_called, f"rank {rank}: _open was called"
        assert comm.handle is None, f"rank {rank}: unexpected handle {comm.handle}"
        assert comm.status["enabled"] is False, comm.status
        assert comm.status["reason"] == expected_reason, comm.status

        # Verify all ranks reached the exact same fallback decision.
        gathered_status: list[tuple[bool, str | None]] = [(False, None)] * world_size
        dist.all_gather_object(
            gathered_status, (comm.status["enabled"], comm.status["reason"])
        )
        assert gathered_status == [(False, expected_reason)] * world_size, (
            gathered_status
        )

        dummy = torch.ones(2560, dtype=torch.float16)
        assert comm.rejection_reason(dummy) == expected_reason
        assert comm.all_reduce(dummy) is None
        assert comm.all_reduce_sum2(dummy, dummy) is None
    except Exception as exc:  # noqa: BLE001
        failures.put(f"rank {rank} (ws={world_size}, mode={mode}): {exc!r}")
        raise
    finally:
        if comm is not None:
            comm.close()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("world_size", "mode"),
    [
        (4, "mock_same_node"),
        (4, "default"),
        (4, "real_shm_probe"),
        (2, "real_shm_probe"),
    ],
)
def test_host_reduce_cross_node_fallback(world_size: int, mode: str):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    failures = ctx.Queue()
    mp.spawn(
        _worker_cross_node_fallback,
        args=(world_size, port, mode, failures),
        nprocs=world_size,
        join=True,
    )
    assert failures.empty(), failures.get()

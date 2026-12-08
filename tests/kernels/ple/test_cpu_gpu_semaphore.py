# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers import ple_offload_layer


def test_semaphore_falls_back_when_stream_mem_ops_are_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ple_offload_layer, "stream_mem_ops_supported", lambda device=None: False
    )
    monkeypatch.setattr(
        ple_offload_layer.torch.cuda,
        "is_current_stream_capturing",
        lambda: False,
    )
    stream = SimpleNamespace(cuda_stream=3)
    monkeypatch.setattr(
        ple_offload_layer.torch.cuda,
        "current_stream",
        lambda: stream,
    )
    monkeypatch.setattr(
        ple_offload_layer,
        "_launch_spin_wait",
        lambda *args, **kwargs: pytest.fail("eager fallback must not launch PTX"),
    )
    monkeypatch.setattr(
        ple_offload_layer,
        "cuda_driver",
        SimpleNamespace(
            CUstream=lambda value: pytest.fail("fallback wrote with stream mem ops"),
            CUdeviceptr=lambda value: pytest.fail("fallback wrote with stream mem ops"),
            cuStreamWriteValue32=lambda *args: pytest.fail(
                "fallback wrote with stream mem ops"
            ),
            cuStreamWaitValue32=lambda *args: pytest.fail(
                "fallback waited with stream mem ops"
            ),
            CUstreamWaitValue_flags=SimpleNamespace(
                CU_STREAM_WAIT_VALUE_EQ=SimpleNamespace(value=1)
            ),
        ),
    )

    flag = torch.zeros(1, dtype=torch.int32)
    semaphore = ple_offload_layer.CpuGpuSemaphore.from_ipc_tensor(flag)
    semaphore.signal(stream)
    assert int(flag.item()) == ple_offload_layer.CpuGpuSemaphore.DONE_VALUE
    semaphore.reset(stream)
    assert int(flag.item()) == ple_offload_layer.CpuGpuSemaphore.RESET_VALUE
    semaphore.wait_reset(stream)

    flag.fill_(ple_offload_layer.CpuGpuSemaphore.DONE_VALUE)
    assert (
        ple_offload_layer._ple_offload_wait_impl(
            flag,
            torch.empty(4, 2),
            torch.empty(4, 2),
        )
        is None
    )


def test_stream_mem_ops_capability_is_false_when_driver_reports_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ple_offload_layer._STREAM_MEM_OPS_CACHE.clear()
    monkeypatch.setattr(
        ple_offload_layer,
        "cuda_driver",
        SimpleNamespace(
            CUdevice=lambda index: index,
            CUdevice_attribute=SimpleNamespace(
                CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS=object()
            ),
            cuDeviceGetAttribute=lambda attribute, device: (
                SimpleNamespace(value=0),
                0,
            ),
        ),
    )
    assert ple_offload_layer.stream_mem_ops_supported(torch.device("cuda", 0)) is False
    assert ple_offload_layer._STREAM_MEM_OPS_CACHE[0] is False
    ple_offload_layer._STREAM_MEM_OPS_CACHE.clear()

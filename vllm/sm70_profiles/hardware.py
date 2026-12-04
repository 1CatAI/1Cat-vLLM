# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-build-dependency SM70 hardware, memory, topology, and NVML probing.

Shared by SM70 auto-profiling, preflight admission control, and live
``/v1/1cat/status`` telemetry. All probes are read-only, fast (<100 ms), and
degrade gracefully when CUDA, NVML, or Linux ``/proc`` files are unavailable.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_GIB = 1024**3
_MIB = 1024**2

_NVML_LOCK = threading.Lock()
_NVML_LIB: ctypes.CDLL | None = None
_NVML_INITIALIZED: bool | None = None  # None=untried, True=ok, False=unavailable


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _NvmlProcessInfo(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _NvmlProcessInfoV1(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
    ]


@dataclass
class GpuProcessInfo:
    pid: int
    used_mib: float
    name: str = ""


@dataclass
class GpuDeviceSnapshot:
    index: int
    name: str
    uuid: str = ""
    compute_capability: tuple[int, int] | None = None
    total_mib: float = 0.0
    used_mib: float = 0.0
    free_mib: float = 0.0
    utilization_pct: int | None = None
    memory_util_pct: int | None = None
    temperature_c: int | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    nvlink_active_links: int = 0
    processes: list[GpuProcessInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HostMemorySnapshot:
    total_bytes: int = 0
    available_bytes: int = 0
    cgroup_limit_bytes: int | None = None
    cgroup_usage_bytes: int | None = None
    swap_total_bytes: int = 0
    effective_total_bytes: int = 0
    effective_available_bytes: int = 0
    os_headroom_bytes: int = 0
    usable_bytes: int = 0

    @property
    def total_gib(self) -> float:
        return self.effective_total_bytes / _GIB

    @property
    def available_gib(self) -> float:
        return self.effective_available_bytes / _GIB

    @property
    def usable_gib(self) -> float:
        return self.usable_bytes / _GIB

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_gib": round(self.total_bytes / _GIB, 2),
            "available_gib": round(self.available_bytes / _GIB, 2),
            "cgroup_limit_gib": (
                round(self.cgroup_limit_bytes / _GIB, 2)
                if self.cgroup_limit_bytes is not None
                else None
            ),
            "cgroup_usage_gib": (
                round(self.cgroup_usage_bytes / _GIB, 2)
                if self.cgroup_usage_bytes is not None
                else None
            ),
            "effective_total_gib": round(self.effective_total_bytes / _GIB, 2),
            "effective_available_gib": round(self.effective_available_bytes / _GIB, 2),
            "os_headroom_gib": round(self.os_headroom_bytes / _GIB, 2),
            "usable_gib": round(self.usable_bytes / _GIB, 2),
            "swap_excluded_gib": round(self.swap_total_bytes / _GIB, 2),
        }


@dataclass
class HardwareSnapshot:
    is_sm70: bool = False
    driver_version: str = ""
    gpu_count: int = 0
    visible_gpu_indices: list[int] = field(default_factory=list)
    gpus: list[GpuDeviceSnapshot] = field(default_factory=list)
    min_gpu_vram_gib: float = 0.0
    min_gpu_free_vram_gib: float = 0.0
    vram_tier: str = "unknown"  # "16gb" | "32gb" | "other" | "unknown"
    interconnect: str = (
        "unknown"  # "single_gpu" | "nvlink" | "pcie_p2p" | "pcie_no_p2p"
    )
    has_nvlink: bool = False
    has_p2p: bool = False
    tp4_nvlink_hc_qualified: bool | None = None
    host_memory: HostMemorySnapshot = field(default_factory=HostMemorySnapshot)
    native_ops: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_sm70": self.is_sm70,
            "driver_version": self.driver_version,
            "gpu_count": self.gpu_count,
            "visible_gpu_indices": list(self.visible_gpu_indices),
            "min_gpu_vram_gib": round(self.min_gpu_vram_gib, 2),
            "min_gpu_free_vram_gib": round(self.min_gpu_free_vram_gib, 2),
            "vram_tier": self.vram_tier,
            "interconnect": self.interconnect,
            "has_nvlink": self.has_nvlink,
            "has_p2p": self.has_p2p,
            "tp4_nvlink_hc_qualified": self.tp4_nvlink_hc_qualified,
            "host_memory": self.host_memory.to_dict(),
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "native_ops": dict(self.native_ops),
        }


def _read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    # cgroup v1 uses a huge sentinel (~2^63) for unlimited.
    if value <= 0 or value >= (1 << 60):
        return None
    return value


def read_host_memory(
    *,
    meminfo_path: Path | None = None,
    cgroup_root: Path | None = None,
) -> HostMemorySnapshot:
    """Read physical host RAM and cgroup memory limit, strictly excluding swap."""
    snap = HostMemorySnapshot()
    meminfo = meminfo_path or Path("/proc/meminfo")
    parsed: dict[str, int] = {}
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                parts = rest.strip().split()
                if not parts:
                    continue
                val = int(parts[0])
                unit = parts[1].lower() if len(parts) > 1 else ""
                if unit == "kb":
                    val *= 1024
                elif unit == "mb":
                    val *= _MIB
                parsed[key.strip()] = val
        except (OSError, ValueError):
            parsed = {}

    if parsed:
        snap.total_bytes = parsed.get("MemTotal", 0)
        if "MemAvailable" in parsed:
            snap.available_bytes = parsed["MemAvailable"]
        else:
            snap.available_bytes = (
                parsed.get("MemFree", 0)
                + parsed.get("Buffers", 0)
                + parsed.get("Cached", 0)
            )
        snap.swap_total_bytes = parsed.get("SwapTotal", 0)
    else:
        # Fallback for non-Linux development hosts (e.g. macOS unit tests).
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                snap.total_bytes = int(pages * page_size)
                snap.available_bytes = int(snap.total_bytes * 0.6)
        except (AttributeError, OSError, ValueError):
            pass

    cg_root = cgroup_root or Path("/sys/fs/cgroup")
    # cgroup v2
    cg_max = _read_int_file(cg_root / "memory.max")
    cg_cur = _read_int_file(cg_root / "memory.current")
    if cg_max is None:
        # cgroup v1 fallback
        cg_max = _read_int_file(cg_root / "memory" / "memory.limit_in_bytes")
        cg_cur = _read_int_file(cg_root / "memory" / "memory.usage_in_bytes")

    if cg_max is not None and (snap.total_bytes == 0 or cg_max < snap.total_bytes):
        snap.cgroup_limit_bytes = cg_max
        snap.cgroup_usage_bytes = cg_cur

    effective_total = snap.total_bytes
    effective_avail = snap.available_bytes
    if snap.cgroup_limit_bytes is not None:
        if effective_total == 0 or snap.cgroup_limit_bytes < effective_total:
            effective_total = snap.cgroup_limit_bytes
        if snap.cgroup_usage_bytes is not None:
            cg_avail = max(0, snap.cgroup_limit_bytes - snap.cgroup_usage_bytes)
            effective_avail = (
                min(effective_avail, cg_avail) if effective_avail > 0 else cg_avail
            )

    snap.effective_total_bytes = effective_total
    snap.effective_available_bytes = min(effective_avail, effective_total)
    # Reserve OS headroom: clamp(8% of total, 4 GiB, 12 GiB) so we never trigger
    # Linux OOM killer or fall into swap thrashing.
    if effective_total > 0:
        headroom = int(effective_total * 0.08)
        headroom = max(4 * _GIB, min(12 * _GIB, headroom))
        headroom = min(headroom, effective_total // 4)
    else:
        headroom = 0
    snap.os_headroom_bytes = headroom
    snap.usable_bytes = max(0, snap.effective_available_bytes - headroom)
    return snap


def _load_nvml() -> ctypes.CDLL | None:
    global _NVML_LIB, _NVML_INITIALIZED
    with _NVML_LOCK:
        if _NVML_INITIALIZED is True:
            return _NVML_LIB
        if _NVML_INITIALIZED is False:
            return None
        for lib_name in (
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib64/libnvidia-ml.so.1",
        ):
            try:
                lib = ctypes.CDLL(lib_name)
                if lib.nvmlInit_v2() == 0:
                    _NVML_LIB = lib
                    _NVML_INITIALIZED = True
                    return lib
            except OSError:
                continue
            except Exception:
                continue
        _NVML_INITIALIZED = False
        return None


def _read_proc_name(pid: int) -> str:
    try:
        comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
        if comm:
            return comm
    except OSError:
        pass
    return ""


def _parse_visible_gpu_indices(total_nvml_count: int) -> list[int]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or not raw.strip():
        return list(range(total_nvml_count))
    indices: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            idx = int(token)
        except ValueError:
            # UUID or MIG syntax: fall back to logical range
            return list(range(total_nvml_count))
        if 0 <= idx < total_nvml_count:
            indices.append(idx)
    return indices


def query_nvml_gpus(
    visible_only: bool = True,
) -> list[GpuDeviceSnapshot]:
    """Query per-GPU live telemetry via dynamic libnvidia-ml.so.1 (no pip dep)."""
    lib = _load_nvml()
    if lib is None:
        return []

    count = ctypes.c_uint(0)
    try:
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return []
    except Exception:
        return []

    total_count = int(count.value)
    if total_count <= 0:
        return []

    indices = (
        _parse_visible_gpu_indices(total_count)
        if visible_only
        else list(range(total_count))
    )
    snapshots: list[GpuDeviceSnapshot] = []
    for phys_idx in indices:
        handle = ctypes.c_void_p()
        try:
            if lib.nvmlDeviceGetHandleByIndex_v2(phys_idx, ctypes.byref(handle)) != 0:
                continue
        except Exception:
            continue

        name_buf = ctypes.create_string_buffer(96)
        name = f"GPU-{phys_idx}"
        try:
            if lib.nvmlDeviceGetName(handle, name_buf, ctypes.sizeof(name_buf)) == 0:
                name = name_buf.value.decode("utf-8", errors="replace").strip()
        except Exception:
            pass

        gpu_uuid = ""
        try:
            uuid_buf = ctypes.create_string_buffer(96)
            if lib.nvmlDeviceGetUUID(handle, uuid_buf, ctypes.sizeof(uuid_buf)) == 0:
                gpu_uuid = uuid_buf.value.decode("utf-8", errors="replace").strip()
        except Exception:
            pass

        cc: tuple[int, int] | None = None
        try:
            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            if (
                lib.nvmlDeviceGetCudaComputeCapability(
                    handle, ctypes.byref(major), ctypes.byref(minor)
                )
                == 0
            ):
                cc = (int(major.value), int(minor.value))
        except Exception:
            pass

        mem = _NvmlMemory()
        total_mib = used_mib = free_mib = 0.0
        try:
            if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0:
                total_mib = round(mem.total / _MIB, 1)
                used_mib = round(mem.used / _MIB, 1)
                free_mib = round(mem.free / _MIB, 1)
        except Exception:
            pass

        util_pct: int | None = None
        mem_util_pct: int | None = None
        try:
            util = _NvmlUtilization()
            if lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0:
                util_pct = int(util.gpu)
                mem_util_pct = int(util.memory)
        except Exception:
            pass

        temp_c: int | None = None
        try:
            temp = ctypes.c_uint(0)
            if lib.nvmlDeviceGetTemperature(handle, 0, ctypes.byref(temp)) == 0:
                temp_c = int(temp.value)
        except Exception:
            pass

        power_w: float | None = None
        try:
            mw = ctypes.c_uint(0)
            if lib.nvmlDeviceGetPowerUsage(handle, ctypes.byref(mw)) == 0:
                power_w = round(mw.value / 1000.0, 1)
        except Exception:
            pass

        power_limit_w: float | None = None
        try:
            lim_mw = ctypes.c_uint(0)
            if lib.nvmlDeviceGetPowerManagementLimit(handle, ctypes.byref(lim_mw)) == 0:
                power_limit_w = round(lim_mw.value / 1000.0, 1)
        except Exception:
            pass

        nvlink_links = 0
        try:
            state = ctypes.c_uint(0)
            for link in range(6):
                if (
                    lib.nvmlDeviceGetNvLinkState(
                        handle, ctypes.c_uint(link), ctypes.byref(state)
                    )
                    == 0
                    and state.value == 1
                ):
                    nvlink_links += 1
        except Exception:
            pass

        processes: list[GpuProcessInfo] = []
        try:
            fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
            struct_cls: type[ctypes.Structure] = _NvmlProcessInfo
            if fn is None:
                fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
            if fn is None:
                fn = getattr(lib, "nvmlDeviceGetComputeRunningProcesses", None)
                struct_cls = _NvmlProcessInfoV1
            if fn is not None:
                proc_count = ctypes.c_uint(32)
                buf = (struct_cls * 32)()
                rc = fn(handle, ctypes.byref(proc_count), buf)
                # NVML_ERROR_INSUFFICIENT_SIZE == 7
                if rc == 7 and proc_count.value > 0:
                    buf = (struct_cls * proc_count.value)()
                    rc = fn(handle, ctypes.byref(proc_count), buf)
                if rc == 0:
                    for idx in range(int(proc_count.value)):
                        item = buf[idx]
                        raw_bytes = int(item.usedGpuMemory)
                        # NVML_VALUE_NOT_AVAILABLE is UINT64_MAX
                        used_proc_mib = (
                            0.0
                            if raw_bytes >= (1 << 60)
                            else round(raw_bytes / _MIB, 1)
                        )
                        processes.append(
                            GpuProcessInfo(
                                pid=int(item.pid),
                                used_mib=used_proc_mib,
                                name=_read_proc_name(int(item.pid)),
                            )
                        )
        except Exception:
            pass

        snapshots.append(
            GpuDeviceSnapshot(
                index=phys_idx,
                name=name,
                uuid=gpu_uuid,
                compute_capability=cc,
                total_mib=total_mib,
                used_mib=used_mib,
                free_mib=free_mib,
                utilization_pct=util_pct,
                memory_util_pct=mem_util_pct,
                temperature_c=temp_c,
                power_w=power_w,
                power_limit_w=power_limit_w,
                nvlink_active_links=nvlink_links,
                processes=processes,
            )
        )

    return snapshots


_KEY_SM70_NATIVE_OPS: tuple[str, ...] = (
    "sm70_nvfp4_linear",
    "sm70_fp8_linear",
    "sm70_d256_gqa_architecture_q4096_fwd",
    "sm70_d256_gqa_architecture_q8192_fwd",
    "sm70_grouped_int8_pth_fwd",
    "sm70_scalar_int8_pth_fwd",
    "sm70_hcx_prepare",
    "sm70_qsa_host_attn",
    "sm70_gdn_verify",
)


def probe_native_sm70_ops() -> dict[str, bool]:
    """Inspect loaded ``torch.ops._C`` for key SM70 native kernels."""
    result: dict[str, bool] = {}
    try:
        import torch

        ops_c = getattr(torch.ops, "_C", None)
        if ops_c is None:
            return {name: False for name in _KEY_SM70_NATIVE_OPS}
        for name in _KEY_SM70_NATIVE_OPS:
            result[name] = hasattr(ops_c, name)
    except Exception:
        return {name: False for name in _KEY_SM70_NATIVE_OPS}
    return result


def classify_vram_tier(min_vram_gib: float) -> str:
    if min_vram_gib <= 0:
        return "unknown"
    if min_vram_gib <= 18.0:
        return "16gb"
    if min_vram_gib >= 28.0:
        return "32gb"
    return "other"


def query_nvml_driver_version() -> str:
    """Return NVIDIA driver version string via dynamic NVML, or empty string."""
    lib = _load_nvml()
    if lib is None:
        return ""
    try:
        buf = ctypes.create_string_buffer(80)
        if lib.nvmlSystemGetDriverVersion(buf, ctypes.sizeof(buf)) == 0:
            return buf.value.decode("utf-8", errors="replace").strip()
    except Exception:
        pass
    return ""


def _probe_tp4_nvlink_hc_qualified(physical_indices: list[int]) -> bool | None:
    """Return True iff the first 4 visible GPUs form a TP4 NVLink ring/mesh.

    TP4 sharded HyperConnection transport requires >=2 direct bidirectional
    NVLink peers per rank (4-ring or full mesh). Two isolated NVLink pairs have
    active links on every GPU (degree 1) and must fall back to replicated HC
    storage (#1647). Uses read-only NVML P2P status so no CUDA context is
    created in the parent process.
    """
    if len(physical_indices) < 4:
        return None
    lib = _load_nvml()
    if lib is None or lib.nvmlInit_v2() != 0:
        return None
    try:
        fn = getattr(lib, "nvmlDeviceGetP2PStatus", None)
        if fn is None:
            return None
        handles = []
        for idx in physical_indices[:4]:
            handle = ctypes.c_void_p()
            if (
                lib.nvmlDeviceGetHandleByIndex_v2(
                    ctypes.c_uint(idx), ctypes.byref(handle)
                )
                != 0
            ):
                return None
            handles.append(handle)
        # NVML_P2P_CAPS_INDEX_NVLINK == 2, NVML_P2P_STATUS_OK == 0
        direct = [[False] * 4 for _ in range(4)]
        status = ctypes.c_uint(0)
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                rc = fn(handles[i], handles[j], ctypes.c_uint(2), ctypes.byref(status))
                if rc != 0:
                    return None
                direct[i][j] = status.value == 0
        return all(
            sum(1 for j in range(4) if j != i and direct[i][j] and direct[j][i]) >= 2
            for i in range(4)
        )
    except Exception:
        return None
    finally:
        with contextlib.suppress(Exception):
            lib.nvmlShutdown()


def probe_hardware(
    *,
    include_native_ops: bool = True,
    probe_torch_p2p: bool = False,
) -> HardwareSnapshot:
    """Probe local GPU hardware, interconnect topology, and host memory.

    Notice ``probe_torch_p2p`` defaults to ``False`` so parent processes do not
    unnecessarily create a CUDA context before spawning TP worker processes.
    NVML provides accurate SM70 / VRAM / NVLink / process telemetry with zero
    CUDA context initialization overhead.
    """
    snap = HardwareSnapshot()
    snap.driver_version = query_nvml_driver_version()
    snap.host_memory = read_host_memory()
    if include_native_ops:
        snap.native_ops = probe_native_sm70_ops()

    gpus = query_nvml_gpus(visible_only=True)
    if not gpus:
        # Lightweight fallback via vLLM platform if NVML is absent.
        try:
            from vllm.platforms import current_platform

            if current_platform.is_cuda_alike():
                cap = current_platform.get_device_capability()
                total_bytes = current_platform.get_device_total_memory()
                if cap is not None:
                    import torch

                    count = torch.accelerator.device_count()
                    for idx in range(count):
                        gpus.append(
                            GpuDeviceSnapshot(
                                index=idx,
                                name=current_platform.get_device_name(idx),
                                compute_capability=(int(cap.major), int(cap.minor)),
                                total_mib=round(total_bytes / _MIB, 1),
                                free_mib=round(total_bytes / _MIB, 1),
                            )
                        )
        except Exception:
            pass

    snap.gpus = gpus
    snap.gpu_count = len(gpus)
    snap.visible_gpu_indices = [g.index for g in gpus]
    if gpus:
        caps = [g.compute_capability for g in gpus if g.compute_capability is not None]
        snap.is_sm70 = bool(caps) and all(cc == (7, 0) for cc in caps)
        totals_gib = [g.total_mib / 1024.0 for g in gpus if g.total_mib > 0]
        frees_gib = [g.free_mib / 1024.0 for g in gpus if g.total_mib > 0]
        if totals_gib:
            snap.min_gpu_vram_gib = min(totals_gib)
            snap.vram_tier = classify_vram_tier(snap.min_gpu_vram_gib)
        if frees_gib:
            snap.min_gpu_free_vram_gib = min(frees_gib)

        if len(gpus) == 1:
            snap.interconnect = "single_gpu"
            snap.has_nvlink = any(g.nvlink_active_links > 0 for g in gpus)
            snap.has_p2p = True
        else:
            all_nvlink = all(g.nvlink_active_links > 0 for g in gpus)
            snap.has_nvlink = all_nvlink
            if all_nvlink:
                snap.interconnect = "nvlink"
                snap.has_p2p = True
                if len(gpus) >= 4:
                    snap.tp4_nvlink_hc_qualified = _probe_tp4_nvlink_hc_qualified(
                        [g.index for g in gpus[:4]]
                    )
            else:
                has_p2p = False
                p2p_probed = False
                if probe_torch_p2p:
                    try:
                        import torch

                        if (
                            torch.accelerator.is_available()
                            and torch.accelerator.device_count() >= 2
                        ):
                            has_p2p = bool(torch.cuda.can_device_access_peer(0, 1))
                            p2p_probed = True
                    except Exception:
                        has_p2p = False
                else:
                    # Probe PCIe P2P via nvidia-smi without initializing CUDA in
                    # the parent process before worker spawn/fork.
                    try:
                        import subprocess

                        proc = subprocess.run(
                            ["nvidia-smi", "topo", "-p2p", "r"],
                            capture_output=True,
                            text=True,
                            timeout=3.0,
                            check=False,
                        )
                        out = proc.stdout if proc.returncode == 0 else ""
                        if out:
                            gpu_rows = []
                            for line in out.splitlines():
                                # Data rows start at column 0 with "GPU<idx>\t...";
                                # the header row starts with leading whitespace
                                # ("\tGPU0\tGPU1...") and must be skipped.
                                if not line.startswith("GPU"):
                                    continue
                                parts = line.split()
                                if (
                                    len(parts) >= 2
                                    and parts[0].startswith("GPU")
                                    and parts[0][3:].isdigit()
                                    and not parts[1].startswith("GPU")
                                ):
                                    gpu_rows.append(parts[1:])
                            if len(gpu_rows) >= 2:
                                vis_env = os.environ.get(
                                    "CUDA_VISIBLE_DEVICES", ""
                                ).strip()
                                vis_indices: list[int] | None = None
                                if vis_env:
                                    raw_tokens = [
                                        tok.strip()
                                        for tok in vis_env.split(",")
                                        if tok.strip()
                                    ]
                                    if raw_tokens and all(
                                        tok.isdigit() for tok in raw_tokens
                                    ):
                                        parsed = [int(tok) for tok in raw_tokens]
                                        if len(parsed) >= 2 and all(
                                            0 <= idx < len(gpu_rows) for idx in parsed
                                        ):
                                            vis_indices = parsed
                                check_idx = (
                                    vis_indices
                                    if vis_indices is not None
                                    else list(range(len(gpu_rows)))
                                )
                                has_p2p = all(
                                    c_idx < len(gpu_rows[r_idx])
                                    and gpu_rows[r_idx][c_idx] == "OK"
                                    for r_idx in check_idx
                                    for c_idx in check_idx
                                    if r_idx != c_idx
                                )
                                p2p_probed = True
                    except Exception:
                        has_p2p = False
                snap.has_p2p = has_p2p
                snap.interconnect = (
                    ("pcie_p2p" if has_p2p else "pcie_no_p2p")
                    if p2p_probed
                    else "unknown"
                )

    return snap

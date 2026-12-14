# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Common Qwen4Exp PLE helpers."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.distributed.utils import get_layers_outside_first_pp_rank
from vllm.logger import init_logger
from vllm.utils.mem_utils import format_gib

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


# Checkpoint tensors of the PLE table: ``...ngram_embedding.shard_<i>.weight``.
PLE_SHARD_PREFIX = "ngram_embedding.shard_"


def is_ple_checkpoint_shard(name: str) -> bool:
    """Whether a checkpoint tensor is a shard of the PLE embedding table.

    The ranks read only their rows of these shards and the disk tier serves
    the rest from the mapped checkpoint, so they must stay memory-mapped
    under direct I/O (see map_checkpoint_weight of the models).
    """
    return f".{PLE_SHARD_PREFIX}" in name or name.startswith(PLE_SHARD_PREFIX)


def check_ple_layers_on_first_pp_rank(text_config: Any, pp_size: int) -> None:
    """Refuse a pipeline split that puts a PLE layer beyond the first rank.

    The n-gram context and ``query_start_loc`` a PLE layer consumes are only
    prepared on the first pipeline rank, and later ranks receive no input ids
    at all. ``ple_layer_ids`` are 1-based: id ``L`` attaches the PLE module to
    decoder layer ``L - 1`` (see ``Qwen4ExpDecoderLayer``), so that is the
    index the partition has to keep on rank 0.
    """
    if pp_size <= 1:
        return
    ple_decoder_layers = [int(layer_id) - 1 for layer_id in text_config.ple_layer_ids]
    misplaced, first_rank_end = get_layers_outside_first_pp_rank(
        ple_decoder_layers, int(text_config.num_hidden_layers), pp_size
    )
    if misplaced:
        raise RuntimeError(
            "N-gram PLE embedding requires every PLE layer on the first pipeline "
            f"rank, which holds decoder layers 0..{first_rank_end - 1}, but the "
            f"PLE modules of decoder layers {misplaced} fall on a later stage. "
            "Either run with pipeline_parallel_size=1 or move the split with "
            "VLLM_PP_LAYER_PARTITION so those layers stay on rank 0."
        )


@dataclass(frozen=True)
class PLEShardOverlap:
    """Source and destination slices for one checkpoint embedding shard."""

    source_start: int
    destination_start: int
    row_count: int


def compute_ple_shard_overlap(
    *,
    checkpoint_start: int,
    checkpoint_rows: int,
    tp_start: int,
    tp_end: int,
) -> PLEShardOverlap | None:
    """Compute the overlap of a checkpoint shard and one TP vocabulary range."""

    if checkpoint_start < 0 or checkpoint_rows < 0:
        raise ValueError("checkpoint shard bounds must be non-negative")
    if tp_start < 0 or tp_end < tp_start:
        raise ValueError("invalid TP vocabulary range")
    checkpoint_end = checkpoint_start + checkpoint_rows
    overlap_start = max(checkpoint_start, tp_start)
    overlap_end = min(checkpoint_end, tp_end)
    if overlap_start >= overlap_end:
        return None
    return PLEShardOverlap(
        source_start=overlap_start - checkpoint_start,
        destination_start=overlap_start - tp_start,
        row_count=overlap_end - overlap_start,
    )


def copy_ple_embedding_shard_(
    destination: torch.Tensor,
    loaded_weight: torch.Tensor,
    *,
    checkpoint_start: int,
    tp_start: int,
    tp_end: int,
) -> int:
    """Copy the overlapping rows of a PLE checkpoint shard into a TP table."""

    if destination.ndim == 0 or loaded_weight.ndim != destination.ndim:
        raise ValueError("destination and loaded weight must have matching ranks")
    if destination.shape[1:] != loaded_weight.shape[1:]:
        raise ValueError(
            "embedding shard dimensions do not match: "
            f"{tuple(destination.shape[1:])} != {tuple(loaded_weight.shape[1:])}"
        )
    if destination.shape[0] < tp_end - tp_start:
        raise ValueError("destination does not cover the requested TP range")
    overlap = compute_ple_shard_overlap(
        checkpoint_start=checkpoint_start,
        checkpoint_rows=loaded_weight.shape[0],
        tp_start=tp_start,
        tp_end=tp_end,
    )
    if overlap is None:
        return 0
    source = loaded_weight.narrow(0, overlap.source_start, overlap.row_count)
    target = destination.narrow(0, overlap.destination_start, overlap.row_count)
    with torch.no_grad():
        # copy_ converts device and dtype itself. Staging through .to() would
        # leave a device-side copy of the slice cached by the allocator, one
        # checkpoint shard (0.37 GiB for Qwen3.8-Flash-Next) per card.
        target.copy_(source)
    return overlap.row_count


@dataclass(frozen=True)
class PLEPlacement:
    """How many PLE table rows live in each tier of one tensor-parallel rank.

    The tiers are consecutive ranges of the rank's rows: device memory first,
    then pinned host memory, then the disk tier the PLE offload worker reads
    from the mapped checkpoint.
    """

    vram_rows: int
    host_rows: int
    disk_rows: int

    @property
    def local_rows(self) -> int:
        """Rows the rank holds itself."""
        return self.vram_rows + self.host_rows

    @property
    def total_rows(self) -> int:
        return self.local_rows + self.disk_rows


def plan_ple_placement(
    *,
    total_rows: int,
    row_bytes: int,
    host_budget_bytes: int,
    vram_budget_bytes: int | None,
    disk_allowed: bool = False,
) -> PLEPlacement:
    """Split the PLE rows of one rank into device, host and disk tiers.

    The table is addressed by hashes, so every row is equally likely to be read
    and the split points carry no meaning beyond capacity -- so every tier is
    filled before the next, fastest first: the device up to its measured
    budget, then the pinned host share, and only then the disk tier, which is
    the mapped checkpoint and needs no budget. Without a device budget (no
    cascade) the host share is taken first and the device holds the rest
    unmeasured, as it always has. Rows are never dropped: a remainder with no
    tier left to hold it is an error.
    """

    if total_rows < 0 or row_bytes <= 0:
        raise ValueError("total_rows must be non-negative and row_bytes positive")
    if host_budget_bytes < 0:
        raise ValueError("host budget must be non-negative")
    if vram_budget_bytes is not None and vram_budget_bytes < 0:
        raise ValueError("device budget must be non-negative")
    if vram_budget_bytes is None:
        host_rows = min(total_rows, host_budget_bytes // row_bytes)
        vram_rows = total_rows - host_rows
    else:
        vram_rows = min(total_rows, vram_budget_bytes // row_bytes)
        host_rows = min(total_rows - vram_rows, host_budget_bytes // row_bytes)
    disk_rows = total_rows - host_rows - vram_rows
    if disk_rows and not disk_allowed:
        raise ValueError(
            f"The PLE table does not fit: {disk_rows} rows "
            f"({disk_rows * row_bytes} bytes) remain beyond the device and "
            "host tiers. Raise VLLM_QWEN4EXP_PLE_HOST_GIB, or set "
            "kernel_config.ple_disk_cascade to read the remainder from disk."
        )
    return PLEPlacement(vram_rows=vram_rows, host_rows=host_rows, disk_rows=disk_rows)


@dataclass(frozen=True)
class PLERemotePlacement:
    """Rows of one tensor-parallel rank that the PLE offload worker serves.

    ``tp_start`` and ``tp_end`` are the rank's vocabulary range as the
    checkpoint counts it, without padding. ``local_rows`` are the rows the
    rank keeps itself, counted from its first row (device tier followed by
    the pinned-host tier), so every rank-local id at or beyond it is read
    from the worker's output buffer, which the worker fills from the mapped
    checkpoint.
    """

    tp_start: int
    tp_end: int
    local_rows: int

    def __post_init__(self) -> None:
        if self.tp_start < 0 or self.tp_end < self.tp_start:
            raise ValueError("invalid TP vocabulary range")
        if self.local_rows < 0:
            raise ValueError("local_rows must be non-negative")

    @property
    def remote_rows(self) -> int:
        """Rows of this rank the worker has to serve."""
        return max(0, self.tp_end - self.tp_start - self.local_rows)


@dataclass(frozen=True)
class PLEDiskSegment:
    """Global row range ``[start, end)`` the worker reads from the checkpoint."""

    start: int
    end: int


def plan_ple_disk_segments(
    placements: Sequence[PLERemotePlacement],
) -> list[PLEDiskSegment]:
    """Row ranges the worker reads from the checkpoint, addressed by global id.

    Tensor-parallel ranks own disjoint vocabulary ranges, so the segments are
    disjoint and every row id falls into at most one of them.
    """

    ranges = sorted((placement.tp_start, placement.tp_end) for placement in placements)
    for (_, previous_end), (next_start, _) in pairwise(ranges):
        if next_start < previous_end:
            raise ValueError(f"tensor-parallel vocabulary ranges overlap: {ranges}")
    return [
        PLEDiskSegment(
            start=placement.tp_start + placement.local_rows, end=placement.tp_end
        )
        for placement in placements
        if placement.remote_rows
    ]


def ple_disk_mask(
    ids: torch.Tensor, segments: Sequence[PLEDiskSegment]
) -> torch.Tensor:
    """Which row ids the worker has to read from the mapped checkpoint."""

    mask = torch.zeros_like(ids, dtype=torch.bool)
    for segment in segments:
        mask |= (ids >= segment.start) & (ids < segment.end)
    return mask


def copy_ple_embedding_shard_tiers_(
    tiers: Sequence[tuple[int, torch.Tensor | None]],
    loaded_weight: torch.Tensor,
    *,
    checkpoint_start: int,
    tp_start: int,
    tp_end: int,
) -> int:
    """Copy one checkpoint shard into a table split across consecutive tiers.

    Each tier is a row count and the tensor holding those rows, or ``None``
    for rows another process holds. The tiers cover the TP-local range in
    order, so every tier is a plain sub-range of the same vocabulary interval
    and the single-target copy above handles each of them unchanged.
    """

    if tp_start < 0 or tp_end < tp_start:
        raise ValueError("invalid TP vocabulary range")
    if sum(rows for rows, _ in tiers) < tp_end - tp_start:
        raise ValueError("tiers do not cover the requested TP range")
    copied = 0
    tier_start = tp_start
    for rows, destination in tiers:
        # Storage includes vocabulary padding, while checkpoint TP bounds do
        # not. Padding can lie in any tier and must not reject a valid
        # checkpoint.
        tier_end = min(tp_end, tier_start + rows)
        if destination is not None and tier_start < tier_end:
            copied += copy_ple_embedding_shard_(
                destination,
                loaded_weight,
                checkpoint_start=checkpoint_start,
                tp_start=tier_start,
                tp_end=tier_end,
            )
        tier_start = tier_end
    return copied


def kv_cache_bytes_for_max_model_len(vllm_config: "VllmConfig") -> int:
    """Bytes this rank's KV cache needs to serve ``max_model_len``.

    Use the allocator's grouped layout so hybrid padding and shared pools are
    included before deciding how much of the PLE table can stay on device.

    The PLE table is placed while the model loads, but the worker settles the
    hybrid block size only after load_model(). Settle it here first: with the
    provisional block size the specs describe pages the allocator never uses,
    and CSA+linear models fail the cache geometry check outright. The call is
    idempotent, so the worker's later one changes nothing.
    """

    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.platforms import current_platform
    from vllm.v1.core.kv_cache_utils import (
        _max_memory_usage_bytes_from_groups,
        get_kv_cache_groups,
    )

    current_platform.update_block_size_for_backend(vllm_config)
    layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)  # type: ignore[type-abstract]
    specs = {}
    for name, layer in layers.items():
        spec = layer.get_kv_cache_spec(vllm_config)
        if spec is not None:
            specs[name] = spec
    groups = get_kv_cache_groups(vllm_config, specs)
    return _max_memory_usage_bytes_from_groups(vllm_config, groups)


def auto_ple_host_budget_bytes(
    *,
    table_bytes: int,
    device_total_bytes: int,
    device_allocated_bytes: int,
    gpu_memory_utilization: float,
    kv_cache_bytes: int,
    reserve_bytes: int,
) -> int:
    """Host bytes needed so the requested context still fits beside the table.

    The table stays in device memory and only what the context claims is
    spilled -- never more. Spilling beyond that would be wasted: with pipeline
    parallelism the weakest stage caps the block count for all of them, so
    surplus room on this rank buys nothing while pinned host memory is the
    scarcer resource.
    """

    if table_bytes < 0 or device_total_bytes <= 0:
        raise ValueError("table and device sizes must be non-negative")
    usable = int(device_total_bytes * gpu_memory_utilization)
    room_for_table = usable - device_allocated_bytes - kv_cache_bytes - reserve_bytes
    if room_for_table >= table_bytes:
        return 0
    return table_bytes - max(0, room_for_table)


def _meminfo_bytes(key: str) -> int | None:
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _read_cgroup_int(path: str) -> int | None:
    try:
        with open(path) as f:
            raw = f.read().strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    # cgroup v1 uses a large sentinel (~2^63) for unlimited.
    if value <= 0 or value >= (1 << 60):
        return None
    return value


def _cgroup_memory_bounds() -> tuple[int | None, int | None]:
    """Return ``(limit_bytes, current_bytes)`` from cgroup v2 or v1, or Nones."""
    cg_max = _read_cgroup_int("/sys/fs/cgroup/memory.max")
    cg_cur = _read_cgroup_int("/sys/fs/cgroup/memory.current")
    if cg_max is None:
        cg_max = _read_cgroup_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        cg_cur = _read_cgroup_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    return cg_max, cg_cur


def available_host_bytes() -> int | None:
    """Host memory currently available (cgroup-aware, swap excluded), or None."""

    avail = _meminfo_bytes("MemAvailable")
    cg_max, cg_cur = _cgroup_memory_bounds()
    if cg_max is not None and cg_cur is not None:
        cg_avail = max(0, cg_max - cg_cur)
        avail = cg_avail if avail is None else min(avail, cg_avail)
    return avail


def total_host_bytes() -> int | None:
    """Physical host memory bounded by container cgroup limit, or None."""

    total = _meminfo_bytes("MemTotal")
    cg_max, _ = _cgroup_memory_bounds()
    if cg_max is not None:
        total = cg_max if total is None else min(total, cg_max)
    return total


def memlock_limit_bytes() -> int | None:
    """Soft RLIMIT_MEMLOCK in bytes, or None when unlimited/unsupported."""
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except (ImportError, OSError, ValueError, AttributeError):
        return None
    if soft < 0 or soft == resource.RLIM_INFINITY:
        return None
    return int(soft)


def cap_host_budget_bytes(
    *,
    budget_bytes: int,
    available_bytes: int,
    reserve_bytes: int,
    ranks_sharing_host: int,
) -> int:
    """Bound a rank's pinned-host budget by its fair share of the host.

    Every tensor-parallel rank of the stage that owns the table pins its own
    share, and all of them draw on the same host memory. Reading MemAvailable
    per rank therefore double-books it: on a 30 GB host with 20 GB available,
    two ranks each saw room for 7 GiB, pinned 14 GiB together and pushed the
    engine processes, the checkpoint loading and everything else into swap
    (2026-09-06). The share is what remains after the reserve, divided by the
    ranks; a budget above it is cut to the share. What no longer spills stays
    on the device, and if the context then does not fit, the KV allocator
    reports the reachable max_model_len -- host memory is the hard limit,
    context the negotiable one.
    """

    if ranks_sharing_host <= 0:
        raise ValueError("ranks_sharing_host must be positive")
    share = max(0, available_bytes - reserve_bytes) // ranks_sharing_host
    return min(budget_bytes, share)


# Host memory kept free beside the hybrid default's pinned PLE share (engine
# processes, checkpoint loading, page cache of the disk-backed prefill path).
HYBRID_DEFAULT_HOST_RESERVE_BYTES = 8 << 30
# Fraction of the PLE table that must fit in pinned host memory; the hybrid
# placement keeps the rest in device memory beside the weights.
HYBRID_DEFAULT_HOST_FRACTION = 0.75
# Per-rank margin below the fair host share when the default fixes the budget.
HYBRID_DEFAULT_RANK_MARGIN_BYTES = 2 << 30


def _safetensors_tensor_bytes(
    shard_path: str, tensor_names: Sequence[str]
) -> int | None:
    """Read exact byte lengths of ``tensor_names`` from a safetensors header."""
    import json
    import struct

    try:
        with open(shard_path, "rb") as fp:
            raw_len = fp.read(8)
            if len(raw_len) != 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > (128 << 20):
                return None
            header = json.loads(fp.read(header_len))
        total = 0
        for name in tensor_names:
            meta = header.get(name)
            if not isinstance(meta, dict):
                return None
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not isinstance(offsets[0], int)
                or not isinstance(offsets[1], int)
                or offsets[1] < offsets[0]
            ):
                return None
            total += offsets[1] - offsets[0]
        return total if total > 0 else None
    except (OSError, ValueError, TypeError, KeyError, struct.error):
        return None


def ple_table_bytes(model_path: str | None) -> int | None:
    """Checkpoint bytes of the PLE n-gram tables, from a local safetensors index.

    Reads exact tensor byte spans from safetensors JSON headers so mixed shards
    containing non-PLE weights do not inflate the host RAM estimate; falls back
    to shard file sizes when headers are unavailable (e.g. synthetic tests).
    """
    import json
    import os

    try:
        with open(os.path.join(str(model_path), "model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
        shard_tensors: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            if "ngram_embedding" in k:
                shard_tensors.setdefault(shard, []).append(k)
        if not shard_tensors:
            return 0
        total = 0
        for shard, keys in shard_tensors.items():
            shard_path = os.path.join(str(model_path), shard)
            exact = _safetensors_tensor_bytes(shard_path, keys)
            total += exact if exact is not None else os.path.getsize(shard_path)
        return total
    except (OSError, KeyError, ValueError, TypeError):
        return None


def exact_ple_host_gib(model_path: str | None, tp_size: int) -> float | None:
    """Exact per-rank GiB needed to hold the full PLE table in pinned host RAM."""
    table = ple_table_bytes(model_path)
    if not table:
        return None
    ranks = max(int(tp_size), 1)
    per_rank_table = (table + ranks - 1) // ranks
    return math.ceil(per_rank_table / (1 << 30) * 100) / 100


def default_full_pinned_host_gib(model_path: str | None, tp_size: int) -> float | None:
    """Per-rank pinned-host PLE budget when the complete table fits safely in RAM.

    Guards against host OOM, container cgroup OOM kills, check_ple_host_share()
    rejections on busy hosts, and RLIMIT_MEMLOCK failures: returns a per-rank
    GiB budget only when cgroup-aware available physical RAM holds the full
    table alongside OS reserve and worker RSS headroom, and RLIMIT_MEMLOCK
    allows pinning each rank's shard. Otherwise returns None so callers fall
    back cleanly to file-backed disk-mmap offload (~1.5 GiB host cache, 0 VRAM).
    """
    table = ple_table_bytes(model_path)
    total = total_host_bytes()
    if not table or total is None:
        return None
    ranks = max(int(tp_size), 1)
    per_rank_table = (table + ranks - 1) // ranks
    if per_rank_table <= 0:
        return None
    memlock = memlock_limit_bytes()
    if memlock is not None and memlock < per_rank_table + (256 << 20):
        return None
    available = available_host_bytes()
    effective_avail = total if available is None else min(total, available)
    worker_headroom = max(16 << 30, (3 * ranks + 6) << 30)
    if effective_avail - table < worker_headroom:
        return None
    reserve = ple_host_reserve_bytes(total)
    share = max(0, effective_avail - reserve) // ranks
    max_per_rank = share - HYBRID_DEFAULT_RANK_MARGIN_BYTES
    if per_rank_table > max_per_rank:
        return None
    gib = math.ceil(per_rank_table / (1 << 30) * 100) / 100
    if int(gib * (1 << 30)) > max_per_rank:
        gib = round(max_per_rank / (1 << 30), 2)
        if int(gib * (1 << 30)) < per_rank_table:
            return None
    return gib


def default_hybrid_host_gib(model_path: str | None, tp_size: int) -> float | None:
    """Per-rank pinned-host PLE budget for the hybrid default, or None for disk.

    Hybrid decode gathers PLE rows on the GPU from local device and pinned-host
    shards instead of waiting each step for the CPU worker's disk lookup
    (Flash-Next NVFP4 MTP4 on 4x V100-32GB: 18.3 -> 15.7 ms per round). It is
    chosen when physical memory less a reserve holds three quarters of the
    table.

    Both the choice and the budget come from physical memory. Every engine
    process resolves these defaults, some after others pinned their shares,
    and a budget derived per process from MemAvailable left the hybrid lane
    crashing in its first decode graph replay; every startup with a fixed
    budget was stable.
    """
    table = ple_table_bytes(model_path)
    total = total_host_bytes()
    if not table or total is None:
        return None
    if total - HYBRID_DEFAULT_HOST_RESERVE_BYTES < table * HYBRID_DEFAULT_HOST_FRACTION:
        return None
    ranks = max(int(tp_size), 1)
    share = (total - ple_host_reserve_bytes(total)) // ranks
    budget = min(table // ranks, share - HYBRID_DEFAULT_RANK_MARGIN_BYTES)
    return round(budget / (1 << 30), 2) if budget > 0 else None


def apply_hybrid_ple_defaults(
    defaults, model_path: str | None, tp_size: int
) -> float | None:
    """Select hybrid placement when the host fits it; return its budget."""
    host_gib = default_hybrid_host_gib(model_path, tp_size)
    defaults["VLLM_SM70_QWEN38_HYBRID_PLE"] = "0" if host_gib is None else "1"
    if host_gib is not None and "VLLM_QWEN4EXP_PLE_HOST_GIB" not in defaults:
        defaults["VLLM_QWEN4EXP_PLE_HOST_GIB"] = str(host_gib)
    return host_gib


def apply_sm70_ple_defaults(
    defaults,
    model_path: str | None,
    tp_size: int,
    *,
    offload_mode: str = "auto",
    unquantized: Callable[[], str | None] = lambda: None,
) -> tuple[str, float | None]:
    """Choose full pinned-host or disk-mmap PLE placement for SM70.

    - ``"disk"``: Always offload to file-backed disk mmap (0 GiB GPU VRAM,
      0 GiB pinned host RAM, ~1.5 GiB CPU row cache).
    - ``"ram"``: Keep the full PLE table in pinned host RAM (0 GiB GPU VRAM).
    - ``"auto"``: Use full pinned-host RAM when cgroup-aware available memory
      and RLIMIT_MEMLOCK safely accommodate it; otherwise fall back directly
      to disk-mmap offload without spilling PLE rows into GPU VRAM.

    ``unquantized`` describes a table the disk tier cannot read, or returns
    None. ``"disk"`` is refused for such a table, and ``"auto"`` falls back to
    a split between device and pinned host memory (``"split"``, no default
    written): measured, or by ``VLLM_QWEN4EXP_PLE_HOST_GIB`` when it is set.
    """
    mode = (offload_mode or "auto").strip().lower()
    if mode == "disk":
        storage = unquantized()
        if storage is not None:
            raise ValueError(
                "--ple-offload disk is not supported for this checkpoint: the "
                "disk tier reads raw E4M3 or packed GGUF rows, and its PLE "
                f"table is neither ({storage}). Use ram (the whole table in "
                "pinned host memory) or auto (the same when host memory holds "
                "it, else a split with device memory; "
                "VLLM_QWEN4EXP_PLE_HOST_GIB sets the host share per rank)."
            )
        defaults["VLLM_SM70_QWEN38_HYBRID_PLE"] = "0"
        defaults["VLLM_PLE_CPU_OFFLOAD"] = "1"
        defaults["VLLM_PLE_DISK_OFFLOAD"] = "1"
        return "disk", None
    if mode == "ram":
        per_rank_gib = exact_ple_host_gib(model_path, tp_size)
        defaults["VLLM_SM70_QWEN38_HYBRID_PLE"] = "0"
        defaults["VLLM_PLE_CPU_OFFLOAD"] = "0"
        defaults["VLLM_PLE_DISK_OFFLOAD"] = "0"
        if per_rank_gib is not None and "VLLM_QWEN4EXP_PLE_HOST_GIB" not in defaults:
            defaults["VLLM_QWEN4EXP_PLE_HOST_GIB"] = str(per_rank_gib)
        return "pinned", per_rank_gib
    full_pinned_gib = default_full_pinned_host_gib(model_path, tp_size)
    if full_pinned_gib is not None:
        defaults["VLLM_SM70_QWEN38_HYBRID_PLE"] = "0"
        defaults["VLLM_PLE_CPU_OFFLOAD"] = "0"
        defaults["VLLM_PLE_DISK_OFFLOAD"] = "0"
        if "VLLM_QWEN4EXP_PLE_HOST_GIB" not in defaults:
            defaults["VLLM_QWEN4EXP_PLE_HOST_GIB"] = str(full_pinned_gib)
        return "pinned", full_pinned_gib
    if unquantized() is not None:
        if "VLLM_QWEN4EXP_PLE_HOST_GIB" not in defaults:
            logger.info_once(
                "Splitting the unquantized PLE table between device and pinned "
                "host memory (ple_offload=auto): the host cannot pin all of it "
                "(available memory or RLIMIT_MEMLOCK), and it has no disk tier. "
                "Set VLLM_QWEN4EXP_PLE_HOST_GIB to choose the host share per rank."
            )
        return "split", None
    defaults["VLLM_SM70_QWEN38_HYBRID_PLE"] = "0"
    defaults["VLLM_PLE_CPU_OFFLOAD"] = "1"
    defaults["VLLM_PLE_DISK_OFFLOAD"] = "1"
    return "disk", None


def env_gib_bytes(name: str) -> int | None:
    """Bytes of a GiB-valued PLE variable, or None when it is unset."""

    value_gib = getattr(envs, name)
    if value_gib is None:
        return None
    if not math.isfinite(value_gib) or value_gib < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value_gib}")
    return int(value_gib * 1024**3)


def _placement_gib_bytes(field: str, policy=None) -> int | None:
    from vllm.config import get_current_vllm_config_or_none

    if policy is None:
        config = get_current_vllm_config_or_none()
        if config is not None:
            policy = config.offload_config.ple
    if policy is not None:
        return policy.gib_bytes(field)
    # Independent pre-config compatibility entry uses the canonical alias table.
    from vllm.config.execution_policy import PlePlacementPolicy

    return env_gib_bytes(PlePlacementPolicy.aliases[field])


def ple_host_budget_bytes(*, policy=None) -> int | None:
    """Configured host bytes per rank for the PLE table, or None to derive them."""

    return _placement_gib_bytes("host_gib", policy)


def ple_disk_offload_requested() -> bool:
    """Whether legacy disk offload was explicitly requested before VllmConfig init."""
    from vllm.config.execution_policy import PlePlacementPolicy

    policy = PlePlacementPolicy()
    policy.resolve()
    return bool(policy.disk)


def ple_host_reserve_bytes(host_total_bytes: int, *, policy=None) -> int:
    """Host memory the placement leaves to everything else.

    The engine processes, the checkpoint loading and other tenants of the
    host need room that no single rank can measure; on a 30 GB host the
    default keeps 7.5 GiB.
    """

    reserve = _placement_gib_bytes("host_reserve_gib", policy)
    if reserve is not None:
        return reserve
    return host_total_bytes // 4


def ple_vram_reserve_bytes(device_total_bytes: int, *, policy=None) -> int:
    """Device memory the automatic placement keeps free.

    It covers the activation peak and the graph pool, which the engine only
    measures after the weights are placed -- so they cannot be read here. On
    a 48 GB card the gap between (weights + KV) and the utilization budget
    stayed between 1.8 and 2.3 GiB; the default leaves a slightly wider
    margin. Overshooting costs host memory, undershooting makes the KV
    allocator fail late.
    """

    reserve = _placement_gib_bytes("vram_reserve_gib", policy)
    if reserve is not None:
        return reserve
    return min(int(device_total_bytes * 0.08), 4 * 1024**3)


def ple_cascade_configured() -> bool:
    """Whether the overflow cascade is on: rows beyond the device and host
    tiers are read from the mapped checkpoint by the PLE offload worker."""

    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    kernel = getattr(config, "kernel_config", None)
    return bool(getattr(kernel, "ple_disk_cascade_active", False))


def check_ple_host_share(
    text_config: Any, ranks_sharing_host: int, *, policy=None
) -> None:
    """Refuse a configured pinned-host share the host cannot hold.

    Runs once before any rank starts. The ranks place their tables at the same
    time, so a rank that reads the host memory while a sibling already pins its
    share would count that share twice and refuse a configuration that fits.
    The reserve covers what the loading claims afterwards.
    """

    if not getattr(text_config, "ple_layer_ids", None):
        return
    budget = (
        ple_host_budget_bytes(policy=policy)
        if policy is not None
        else ple_host_budget_bytes()
    )
    available = available_host_bytes()
    total = total_host_bytes()
    if not budget or available is None or total is None:
        return
    reserve = (
        ple_host_reserve_bytes(total, policy=policy)
        if policy is not None
        else ple_host_reserve_bytes(total)
    )
    share = cap_host_budget_bytes(
        budget_bytes=budget,
        available_bytes=available,
        reserve_bytes=reserve,
        ranks_sharing_host=ranks_sharing_host,
    )
    if share < budget:
        raise ValueError(
            f"VLLM_QWEN4EXP_PLE_HOST_GIB asks for {format_gib(budget)} GiB of "
            f"pinned host memory per rank, but each of the {ranks_sharing_host} "
            f"tensor-parallel ranks may pin at most {format_gib(share)} GiB: "
            f"{format_gib(available)} GiB available, {format_gib(reserve)} GiB "
            "kept in reserve. Pass --ple-offload disk to offload PLE to disk "
            "mmap (~1.5 GiB RAM, 0 GiB VRAM), or lower "
            "VLLM_QWEN4EXP_PLE_HOST_GIB / VLLM_QWEN4EXP_PLE_HOST_RESERVE_GIB."
        )
    logger.info(
        "Qwen4Exp PLE host share %s GiB per rank fits: %d ranks, %s GiB "
        "available, %s GiB kept in reserve.",
        format_gib(budget),
        ranks_sharing_host,
        format_gib(available),
        format_gib(reserve),
    )

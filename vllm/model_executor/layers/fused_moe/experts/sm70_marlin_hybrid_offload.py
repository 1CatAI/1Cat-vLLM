# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""2-Tier Hybrid MoE Offload Engine for sm_70 Marlin (Hot HBM2 + Cold Pinned RAM)."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
    fused_marlin_moe,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
    marlin_moe_intermediate_size,
)
from vllm.scalar_type import scalar_types

logger = logging.getLogger(__name__)

_ENV_HOT_EXPERTS = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_HOT_EXPERTS"
_ENV_SLOTS = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_SLOTS"
_ENV_POLICY = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_POLICY"
_ENV_OVERLAP = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_OVERLAP"
_ENV_LFU_SLOTS = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_LFU_SLOTS"
_ENV_LFU_PROMOTE_BUDGET = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_LFU_PROMOTE_BUDGET"
_ENV_LFU_DECAY = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_LFU_DECAY"
_ENV_LFU_MIN_HITS = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_LFU_MIN_HITS"
_ENV_COPY_GATE = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_COPY_GATE"
_ENV_PTR_TABLE = "VLLM_SM70_MARLIN_HYBRID_OFFLOAD_PTR_TABLE"

MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING = 4
PEER_GRAPH_GATE_TIMEOUT_SECS = 120.0


@dataclass(frozen=True)
class Sm70MarlinHybridOffloadConfig:
    """Environment-controlled opt-in configuration for sm_70 Marlin hybrid offload."""

    hot_experts: int = 0
    num_slots_per_bank: int = 8
    policy: str = "norm"
    overlapped: bool = True
    num_lfu_slots: int = 0
    lfu_promote_budget: int = 2
    lfu_decay: float = 0.95
    lfu_min_hits: float = 1.2
    enable_copy_gate: bool = False
    enable_ptr_table: bool = False

    @property
    def enabled(self) -> bool:
        return self.hot_experts > 0


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def get_sm70_marlin_hybrid_offload_config() -> Sm70MarlinHybridOffloadConfig:
    raw_hot = os.environ.get(_ENV_HOT_EXPERTS, "0").strip()
    try:
        hot_experts = int(raw_hot) if raw_hot else 0
    except ValueError:
        hot_experts = 0

    raw_slots = os.environ.get(_ENV_SLOTS, "8").strip()
    try:
        num_slots = max(1, int(raw_slots)) if raw_slots else 8
    except ValueError:
        num_slots = 8

    policy = os.environ.get(_ENV_POLICY, "norm").strip().lower() or "norm"
    if policy not in ("norm", "first"):
        policy = "norm"

    overlapped = _parse_bool_env(_ENV_OVERLAP, True)

    raw_lfu = os.environ.get(_ENV_LFU_SLOTS, "0").strip()
    try:
        num_lfu_slots = max(0, int(raw_lfu)) if raw_lfu else 0
    except ValueError:
        num_lfu_slots = 0

    raw_budget = os.environ.get(_ENV_LFU_PROMOTE_BUDGET, "2").strip()
    try:
        lfu_promote_budget = max(0, int(raw_budget)) if raw_budget else 2
    except ValueError:
        lfu_promote_budget = 2

    raw_decay = os.environ.get(_ENV_LFU_DECAY, "0.95").strip()
    try:
        lfu_decay = min(1.0, max(0.5, float(raw_decay))) if raw_decay else 0.95
    except ValueError:
        lfu_decay = 0.95

    raw_min_hits = os.environ.get(_ENV_LFU_MIN_HITS, "1.2").strip()
    try:
        lfu_min_hits = max(0.0, float(raw_min_hits)) if raw_min_hits else 1.2
    except ValueError:
        lfu_min_hits = 1.2

    enable_copy_gate = _parse_bool_env(_ENV_COPY_GATE, False)
    enable_ptr_table = _parse_bool_env(_ENV_PTR_TABLE, False)

    return Sm70MarlinHybridOffloadConfig(
        hot_experts=hot_experts,
        num_slots_per_bank=num_slots,
        policy=policy,
        overlapped=overlapped,
        num_lfu_slots=num_lfu_slots,
        lfu_promote_budget=lfu_promote_budget,
        lfu_decay=lfu_decay,
        lfu_min_hits=lfu_min_hits,
        enable_copy_gate=enable_copy_gate,
        enable_ptr_table=enable_ptr_table,
    )


class Sm70CopyEngineGate:
    """Starvation-bounded Copy Engine arbiter between peer P2P copies and host offload DMA.

    Peer traffic keeps low-latency priority until `max_peer_streak` consecutive peer
    admissions occur while an offload batch is waiting, at which point an offload wave
    is admitted before peer traffic resumes.
    """

    def __init__(
        self,
        max_peer_streak: int = MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING,
        timeout_secs: float = PEER_GRAPH_GATE_TIMEOUT_SECS,
        allow_reentrant_peer: bool = False,
    ) -> None:
        self.max_peer_streak = max(1, int(max_peer_streak))
        self.timeout_secs = float(timeout_secs)
        self.allow_reentrant_peer = bool(allow_reentrant_peer)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._peer_active = 0
        self._offload_active = 0
        self._offload_waiting = 0
        self._peer_waiting = 0
        self._peer_streak = 0
        self._yield_to_offload = False
        self.peer_acquisitions = 0
        self.offload_acquisitions = 0
        self.offload_waves_granted = 0
        self.max_observed_peer_streak = 0

    def _should_yield_locked(self) -> bool:
        return self._yield_to_offload or (
            self._offload_waiting > 0 and self._peer_streak >= self.max_peer_streak
        )

    def should_yield_to_offload(self) -> bool:
        with self._lock:
            return self._should_yield_locked()

    def has_peer_activity(self) -> bool:
        with self._lock:
            return self._peer_active > 0 or self._peer_waiting > 0

    @contextmanager
    def acquire_peer_graph(self, timeout_secs: Optional[float] = None) -> Iterator[None]:
        budget = self.timeout_secs if timeout_secs is None else float(timeout_secs)
        deadline = time.monotonic() + budget
        with self._cv:
            waited = False
            while True:
                blocked_by_offload = self._offload_active > 0
                blocked_by_yield = self._should_yield_locked() and (
                    (not self.allow_reentrant_peer) or self._peer_active == 0
                )
                if not blocked_by_offload and not blocked_by_yield:
                    break
                if not waited:
                    self._peer_waiting += 1
                    waited = True
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self._peer_waiting -= 1
                    raise TimeoutError(
                        f"Sm70CopyEngineGate peer acquisition timed out after {budget:.1f}s"
                    )
                self._cv.wait(timeout=remaining)
            if waited:
                self._peer_waiting -= 1
            self._peer_active += 1
            self.peer_acquisitions += 1
            if self._offload_waiting > 0:
                self._peer_streak += 1
                if self._peer_streak > self.max_observed_peer_streak:
                    self.max_observed_peer_streak = self._peer_streak
                if self._peer_streak >= self.max_peer_streak:
                    self._yield_to_offload = True
            else:
                self._peer_streak = 0
        try:
            yield
        finally:
            with self._cv:
                self._peer_active -= 1
                if self._peer_active == 0:
                    self._cv.notify_all()

    @contextmanager
    def acquire_offload_batch(self, timeout_secs: Optional[float] = None) -> Iterator[None]:
        budget = self.timeout_secs if timeout_secs is None else float(timeout_secs)
        deadline = time.monotonic() + budget
        with self._cv:
            waited = False
            while True:
                peer_priority = (
                    self._peer_waiting > 0
                    and not self._yield_to_offload
                    and self._peer_streak < self.max_peer_streak
                )
                if self._peer_active == 0 and not peer_priority:
                    break
                if not waited:
                    self._offload_waiting += 1
                    waited = True
                if self._peer_streak >= self.max_peer_streak:
                    self._yield_to_offload = True
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self._offload_waiting -= 1
                    if self._offload_waiting == 0:
                        self._yield_to_offload = False
                    self._cv.notify_all()
                    raise TimeoutError(
                        f"Sm70CopyEngineGate offload acquisition timed out after {budget:.1f}s"
                    )
                self._cv.wait(timeout=remaining)
            if waited:
                self._offload_waiting -= 1
            if self._yield_to_offload:
                self.offload_waves_granted += 1
            self._offload_active += 1
            self.offload_acquisitions += 1
            self._peer_streak = 0
            self._yield_to_offload = False
        try:
            yield
        finally:
            with self._cv:
                self._offload_active -= 1
                if self._offload_active == 0:
                    self._cv.notify_all()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "peer_acquisitions": self.peer_acquisitions,
                "offload_acquisitions": self.offload_acquisitions,
                "offload_waves_granted": self.offload_waves_granted,
                "max_observed_peer_streak": self.max_observed_peer_streak,
            }


_SHARED_COPY_GATE_LOCK = threading.Lock()
_SHARED_COPY_GATE: Optional[Sm70CopyEngineGate] = None


def get_shared_copy_engine_gate() -> Sm70CopyEngineGate:
    """Process-wide CopyEngineGate shared across peer P2P and host-offload modules."""
    global _SHARED_COPY_GATE
    with _SHARED_COPY_GATE_LOCK:
        if _SHARED_COPY_GATE is None:
            _SHARED_COPY_GATE = Sm70CopyEngineGate()
        return _SHARED_COPY_GATE


def _tensor_nbytes(t: Optional[torch.Tensor]) -> int:
    if t is None:
        return 0
    return int(t.numel() * t.element_size())


def _is_nonempty_per_expert(t: Any, num_experts: int) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.ndim >= 1
        and int(t.shape[0]) == num_experts
        and t.numel() > 0
    )


def _replace_layer_attr(layer: torch.nn.Module, attr: str, tensor: torch.Tensor) -> None:
    existing = getattr(layer, attr, None)
    if isinstance(existing, torch.nn.Parameter):
        layer.register_parameter(
            attr, torch.nn.Parameter(tensor, requires_grad=False)
        )
    else:
        setattr(layer, attr, tensor)


def _layer_id_for_module(layer: torch.nn.Module) -> int:
    lid = getattr(layer, "layer_id", None)
    if isinstance(lid, int):
        return lid
    return 0


class SharedLayerColdSlotPool:
    """Double-buffered fixed-address GPU slot pool shared across MoE layers on a rank."""

    def __init__(
        self,
        device: torch.device,
        num_slots: int,
        w1_expert_shape: Tuple[int, ...],
        w1_dtype: torch.dtype,
        w2_expert_shape: Tuple[int, ...],
        w2_dtype: torch.dtype,
        w1_scale_expert_shape: Tuple[int, ...],
        w1_scale_dtype: torch.dtype,
        w2_scale_expert_shape: Tuple[int, ...],
        w2_scale_dtype: torch.dtype,
        *,
        w1_zp_expert_shape: Optional[Tuple[int, ...]] = None,
        w1_zp_dtype: Optional[torch.dtype] = None,
        w2_zp_expert_shape: Optional[Tuple[int, ...]] = None,
        w2_zp_dtype: Optional[torch.dtype] = None,
        w1_bias_expert_shape: Optional[Tuple[int, ...]] = None,
        w1_bias_dtype: Optional[torch.dtype] = None,
        w2_bias_expert_shape: Optional[Tuple[int, ...]] = None,
        w2_bias_dtype: Optional[torch.dtype] = None,
        num_banks: int = 2,
    ) -> None:
        assert num_banks >= 2 and num_slots >= 1
        self.device = torch.device(device)
        self.num_slots = int(num_slots)
        self.num_banks = int(num_banks)

        self.w1_banks = [
            torch.empty((self.num_slots, *w1_expert_shape), dtype=w1_dtype, device=self.device)
            for _ in range(self.num_banks)
        ]
        self.w2_banks = [
            torch.empty((self.num_slots, *w2_expert_shape), dtype=w2_dtype, device=self.device)
            for _ in range(self.num_banks)
        ]
        self.w1_scale_banks = [
            torch.empty(
                (self.num_slots, *w1_scale_expert_shape),
                dtype=w1_scale_dtype,
                device=self.device,
            )
            for _ in range(self.num_banks)
        ]
        self.w2_scale_banks = [
            torch.empty(
                (self.num_slots, *w2_scale_expert_shape),
                dtype=w2_scale_dtype,
                device=self.device,
            )
            for _ in range(self.num_banks)
        ]

        self.w1_zp_banks: Optional[List[torch.Tensor]] = (
            [
                torch.empty((self.num_slots, *w1_zp_expert_shape), dtype=w1_zp_dtype, device=self.device)
                for _ in range(self.num_banks)
            ]
            if w1_zp_expert_shape is not None and w1_zp_dtype is not None
            else None
        )
        self.w2_zp_banks: Optional[List[torch.Tensor]] = (
            [
                torch.empty((self.num_slots, *w2_zp_expert_shape), dtype=w2_zp_dtype, device=self.device)
                for _ in range(self.num_banks)
            ]
            if w2_zp_expert_shape is not None and w2_zp_dtype is not None
            else None
        )
        self.w1_bias_banks: Optional[List[torch.Tensor]] = (
            [
                torch.empty((self.num_slots, *w1_bias_expert_shape), dtype=w1_bias_dtype, device=self.device)
                for _ in range(self.num_banks)
            ]
            if w1_bias_expert_shape is not None and w1_bias_dtype is not None
            else None
        )
        self.w2_bias_banks: Optional[List[torch.Tensor]] = (
            [
                torch.empty((self.num_slots, *w2_bias_expert_shape), dtype=w2_bias_dtype, device=self.device)
                for _ in range(self.num_banks)
            ]
            if w2_bias_expert_shape is not None and w2_bias_dtype is not None
            else None
        )

        self.h2d_stream = torch.cuda.Stream(device=self.device, priority=-1)
        self.comp_stream = torch.cuda.Stream(device=self.device)
        self.workspace = marlin_make_workspace_new(self.device, 4)
        self._scratch_cache13: Optional[torch.Tensor] = None
        self._scratch_cache2: Optional[torch.Tensor] = None

    def bank_index(self, layer_id: int) -> int:
        return int(layer_id) % self.num_banks

    def get_nonblocking_caches(
        self,
        num_pairs: int,
        w13_shard_n: int,
        n_inter: int,
        hidden: int,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        need13 = max(1, num_pairs * max(w13_shard_n, hidden))
        need2 = max(1, num_pairs * n_inter)
        if (
            self._scratch_cache13 is None
            or self._scratch_cache13.dtype != dtype
            or self._scratch_cache13.numel() < need13
        ):
            self._scratch_cache13 = torch.empty((need13,), dtype=dtype, device=self.device)
        if (
            self._scratch_cache2 is None
            or self._scratch_cache2.dtype != dtype
            or self._scratch_cache2.numel() < need2
        ):
            self._scratch_cache2 = torch.empty((need2,), dtype=dtype, device=self.device)
        return self._scratch_cache13[:need13], self._scratch_cache2[:need2]

    def memory_footprint_bytes(self) -> int:
        total = _tensor_nbytes(self.workspace)
        for b in range(self.num_banks):
            for bank_list in (
                self.w1_banks,
                self.w2_banks,
                self.w1_scale_banks,
                self.w2_scale_banks,
                self.w1_zp_banks,
                self.w2_zp_banks,
                self.w1_bias_banks,
                self.w2_bias_banks,
            ):
                if bank_list is not None:
                    total += _tensor_nbytes(bank_list[b])
        return total

    def copy_chunk_to_bank(
        self,
        bank_idx: int,
        chunk_cold_indices: Sequence[int],
        state: "MarlinHybridOffloadLayerState",
        *,
        non_blocking: bool,
    ) -> None:
        for slot_i, cold_idx in enumerate(chunk_cold_indices):
            c = int(cold_idx)
            assert 0 <= c < state.num_cold, f"Cold index {c} out of [0, {state.num_cold})"
            self.w1_banks[bank_idx][slot_i].copy_(state.cold_w1[c], non_blocking=non_blocking)
            self.w2_banks[bank_idx][slot_i].copy_(state.cold_w2[c], non_blocking=non_blocking)
            self.w1_scale_banks[bank_idx][slot_i].copy_(
                state.cold_w1_scale[c], non_blocking=non_blocking
            )
            self.w2_scale_banks[bank_idx][slot_i].copy_(
                state.cold_w2_scale[c], non_blocking=non_blocking
            )
            if self.w1_zp_banks is not None and state.cold_w1_zp is not None:
                self.w1_zp_banks[bank_idx][slot_i].copy_(
                    state.cold_w1_zp[c], non_blocking=non_blocking
                )
            if self.w2_zp_banks is not None and state.cold_w2_zp is not None:
                self.w2_zp_banks[bank_idx][slot_i].copy_(
                    state.cold_w2_zp[c], non_blocking=non_blocking
                )
            if self.w1_bias_banks is not None and state.cold_w1_bias is not None:
                self.w1_bias_banks[bank_idx][slot_i].copy_(
                    state.cold_w1_bias[c], non_blocking=non_blocking
                )
            if self.w2_bias_banks is not None and state.cold_w2_bias is not None:
                self.w2_bias_banks[bank_idx][slot_i].copy_(
                    state.cold_w2_bias[c], non_blocking=non_blocking
                )


_SHARED_POOL_LOCK = threading.Lock()
_SHARED_POOLS: Dict[tuple, SharedLayerColdSlotPool] = {}


def clear_shared_cold_slot_pools() -> None:
    """Release cached cross-layer cold staging pools."""
    with _SHARED_POOL_LOCK:
        _SHARED_POOLS.clear()


def get_or_create_shared_cold_slot_pool(
    *,
    device: torch.device,
    num_slots: int,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    num_banks: int = 2,
) -> SharedLayerColdSlotPool:
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (
        dev.type,
        dev_idx,
        int(num_slots),
        int(num_banks),
        tuple(w1.shape[1:]),
        w1.dtype,
        tuple(w2.shape[1:]),
        w2.dtype,
        tuple(w1_scale.shape[1:]),
        w1_scale.dtype,
        tuple(w2_scale.shape[1:]),
        w2_scale.dtype,
        tuple(w1_zp.shape[1:]) if w1_zp is not None else None,
        w1_zp.dtype if w1_zp is not None else None,
        tuple(w2_zp.shape[1:]) if w2_zp is not None else None,
        w2_zp.dtype if w2_zp is not None else None,
        tuple(w1_bias.shape[1:]) if w1_bias is not None else None,
        w1_bias.dtype if w1_bias is not None else None,
        tuple(w2_bias.shape[1:]) if w2_bias is not None else None,
        w2_bias.dtype if w2_bias is not None else None,
    )
    with _SHARED_POOL_LOCK:
        pool = _SHARED_POOLS.get(key)
        if pool is None:
            pool = SharedLayerColdSlotPool(
                device=dev,
                num_slots=num_slots,
                w1_expert_shape=tuple(w1.shape[1:]),
                w1_dtype=w1.dtype,
                w2_expert_shape=tuple(w2.shape[1:]),
                w2_dtype=w2.dtype,
                w1_scale_expert_shape=tuple(w1_scale.shape[1:]),
                w1_scale_dtype=w1_scale.dtype,
                w2_scale_expert_shape=tuple(w2_scale.shape[1:]),
                w2_scale_dtype=w2_scale.dtype,
                w1_zp_expert_shape=tuple(w1_zp.shape[1:]) if w1_zp is not None else None,
                w1_zp_dtype=w1_zp.dtype if w1_zp is not None else None,
                w2_zp_expert_shape=tuple(w2_zp.shape[1:]) if w2_zp is not None else None,
                w2_zp_dtype=w2_zp.dtype if w2_zp is not None else None,
                w1_bias_expert_shape=tuple(w1_bias.shape[1:]) if w1_bias is not None else None,
                w1_bias_dtype=w1_bias.dtype if w1_bias is not None else None,
                w2_bias_expert_shape=tuple(w2_bias.shape[1:]) if w2_bias is not None else None,
                w2_bias_dtype=w2_bias.dtype if w2_bias is not None else None,
                num_banks=num_banks,
            )
            _SHARED_POOLS[key] = pool
        return pool


class MarlinLfuColdSlotCache:
    """Per-layer persistent HBM2 LFU cold-expert cache with zero-PCIe D2D promotion.

    Retains recurring Zipf cold experts in persistent HBM2 slots across decode/prefill
    steps, eliminating redundant PCIe Gen3 H2D transfers. Promotions copy directly
    Device-to-Device (HBM2 -> HBM2) from the transient `SharedLayerColdSlotPool` bank
    where a cold miss was just executed, enforcing `PatchBeforeOverwrite` and
    `NoEvictProtected` invariants (and optionally syncing a 1-CTA `Sm70ExpertPtrTable`
    when native bindings are available).
    """

    def __init__(
        self,
        *,
        num_local_experts: int,
        num_cold: int,
        hot_expert_ids: Sequence[int],
        cold_expert_ids: Sequence[int],
        num_lfu_slots: int,
        cold_w1: torch.Tensor,
        cold_w2: torch.Tensor,
        cold_w1_scale: torch.Tensor,
        cold_w2_scale: torch.Tensor,
        cold_w1_zp: Optional[torch.Tensor],
        cold_w2_zp: Optional[torch.Tensor],
        cold_w1_bias: Optional[torch.Tensor],
        cold_w2_bias: Optional[torch.Tensor],
        device: torch.device,
        promote_budget: int = 2,
        decay: float = 0.95,
        promote_min_hits: float = 1.2,
        enable_ptr_table: bool = False,
    ) -> None:
        self.num_local_experts = int(num_local_experts)
        self.num_cold = int(num_cold)
        self.num_slots = min(max(1, int(num_lfu_slots)), self.num_cold)
        self.device = device
        self.promote_budget = max(0, int(promote_budget))
        self.decay = float(decay)
        self.promote_min_hits = float(promote_min_hits)
        self.cold_expert_ids = list(cold_expert_ids)

        self.w1 = torch.empty((self.num_slots, *cold_w1.shape[1:]), dtype=cold_w1.dtype, device=device)
        self.w2 = torch.empty((self.num_slots, *cold_w2.shape[1:]), dtype=cold_w2.dtype, device=device)
        self.w1_scale = torch.empty(
            (self.num_slots, *cold_w1_scale.shape[1:]), dtype=cold_w1_scale.dtype, device=device
        )
        self.w2_scale = torch.empty(
            (self.num_slots, *cold_w2_scale.shape[1:]), dtype=cold_w2_scale.dtype, device=device
        )
        self.w1_zp = (
            torch.empty((self.num_slots, *cold_w1_zp.shape[1:]), dtype=cold_w1_zp.dtype, device=device)
            if cold_w1_zp is not None
            else None
        )
        self.w2_zp = (
            torch.empty((self.num_slots, *cold_w2_zp.shape[1:]), dtype=cold_w2_zp.dtype, device=device)
            if cold_w2_zp is not None
            else None
        )
        self.w1_bias = (
            torch.empty(
                (self.num_slots, *cold_w1_bias.shape[1:]), dtype=cold_w1_bias.dtype, device=device
            )
            if cold_w1_bias is not None
            else None
        )
        self.w2_bias = (
            torch.empty(
                (self.num_slots, *cold_w2_bias.shape[1:]), dtype=cold_w2_bias.dtype, device=device
            )
            if cold_w2_bias is not None
            else None
        )

        self.cold_to_lfu_dev = torch.full((self.num_cold,), -1, dtype=torch.int32, device=device)
        self.cold_to_lfu: Dict[int, int] = {}
        self.slot_owner: List[int] = [-1] * self.num_slots
        self.scores: Dict[int, float] = {}
        self.generation: List[int] = [1] * self.num_local_experts

        self.total_cold_requests = 0
        self.cache_hits = 0
        self.pcie_copies_saved = 0
        self.promotions = 0
        self.evictions = 0
        self.d2d_promotions = 0

        self.ptr_table: Any = None
        self._patch_op_cls: Any = None
        if enable_ptr_table:
            self._try_init_ptr_table(
                hot_expert_ids=hot_expert_ids,
                cold_w1=cold_w1,
                cold_w2=cold_w2,
                cold_w1_scale=cold_w1_scale,
                cold_w2_scale=cold_w2_scale,
            )

    def _try_init_ptr_table(
        self,
        *,
        hot_expert_ids: Sequence[int],
        cold_w1: torch.Tensor,
        cold_w2: torch.Tensor,
        cold_w1_scale: torch.Tensor,
        cold_w2_scale: torch.Tensor,
    ) -> None:
        try:
            from volta_phase2.idea7_ptr_table_lfu import Sm70ExpertPtrTable
            from volta_phase2.native_lib import Sm70PtrPatchOpC
        except Exception:
            return
        tbl = Sm70ExpertPtrTable(num_experts=self.num_local_experts, device=str(self.device))
        if tbl.native is None:
            return
        hot_set = set(int(e) for e in hot_expert_ids)
        ops = []
        for e in range(self.num_local_experts):
            is_hot = e in hot_set
            ops.append(
                Sm70PtrPatchOpC(
                    expert_id=e,
                    slot_id=e,
                    new_is_hbm=1 if is_hot else 0,
                    pad0=0,
                    w1_ptr=1 if is_hot else cold_w1.data_ptr(),
                    w1_scale_ptr=1 if is_hot else cold_w1_scale.data_ptr(),
                    w2_ptr=1 if is_hot else cold_w2.data_ptr(),
                    w2_scale_ptr=1 if is_hot else cold_w2_scale.data_ptr(),
                    w1_zp_ptr=0,
                    w2_zp_ptr=0,
                    generation=1,
                )
            )
        tbl.apply_patches(ops)
        self.ptr_table = tbl
        self._patch_op_cls = Sm70PtrPatchOpC

    @property
    def hit_rate(self) -> float:
        return self.cache_hits / max(self.total_cold_requests, 1)

    def memory_footprint_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in (
                self.w1,
                self.w2,
                self.w1_scale,
                self.w2_scale,
                self.w1_zp,
                self.w2_zp,
                self.w1_bias,
                self.w2_bias,
                self.cold_to_lfu_dev,
            )
        )

    def step_decay(self) -> None:
        if self.decay >= 1.0:
            return
        dead: List[int] = []
        for cid, sc in self.scores.items():
            nxt = sc * self.decay
            if nxt < 1e-4 and cid not in self.cold_to_lfu:
                dead.append(cid)
            else:
                self.scores[cid] = nxt
        for cid in dead:
            del self.scores[cid]

    def observe_cold_indices(self, uniq_cold_indices: Sequence[int]) -> Tuple[List[int], List[int]]:
        hits: List[int] = []
        misses: List[int] = []
        for cid in uniq_cold_indices:
            c = int(cid)
            self.total_cold_requests += 1
            self.scores[c] = self.scores.get(c, 0.0) + 1.0
            if c in self.cold_to_lfu:
                self.cache_hits += 1
                self.pcie_copies_saved += 1
                hits.append(c)
            else:
                misses.append(c)
        return hits, misses

    def plan_promotions(
        self,
        misses: Sequence[int],
        protected: Set[int],
    ) -> Dict[int, Tuple[int, int]]:
        """Select up to `promote_budget` recurring misses -> (lfu_slot, evicted_cold_idx)."""
        if self.promote_budget <= 0 or not misses:
            return {}
        ranked = sorted(misses, key=lambda c: self.scores.get(c, 0.0), reverse=True)
        plan: Dict[int, Tuple[int, int]] = {}
        reserved_slots: Set[int] = set()

        for cid in ranked:
            if len(plan) >= self.promote_budget:
                break
            c = int(cid)
            if c in self.cold_to_lfu:
                continue
            cand_score = self.scores.get(c, 0.0)
            free_slot = -1
            for s in range(self.num_slots):
                if self.slot_owner[s] < 0 and s not in reserved_slots:
                    free_slot = s
                    break
            if free_slot >= 0:
                if cand_score >= min(1.0, self.promote_min_hits):
                    plan[c] = (free_slot, -1)
                    reserved_slots.add(free_slot)
                continue

            if cand_score < self.promote_min_hits:
                continue

            victim_slot = -1
            victim_score = float("inf")
            for s in range(self.num_slots):
                if s in reserved_slots:
                    continue
                owner = self.slot_owner[s]
                if owner < 0 or owner in protected:
                    continue
                sc = self.scores.get(owner, 0.0)
                if sc < victim_score:
                    victim_score = sc
                    victim_slot = s
            if victim_slot >= 0 and cand_score >= victim_score:
                plan[c] = (victim_slot, self.slot_owner[victim_slot])
                reserved_slots.add(victim_slot)
        return plan

    def demote_before_overwrite(
        self,
        evicted_cold_idx: int,
        lfu_slot: int,
        state: "MarlinHybridOffloadLayerState",
    ) -> None:
        """Enforce PatchBeforeOverwrite: demote evicted mapping before slot write."""
        if evicted_cold_idx < 0:
            return
        self.cold_to_lfu.pop(evicted_cold_idx, None)
        self.slot_owner[lfu_slot] = -1
        self.cold_to_lfu_dev[evicted_cold_idx] = -1
        self.evictions += 1

        if self.ptr_table is not None and self._patch_op_cls is not None:
            e_local = self.cold_expert_ids[evicted_cold_idx]
            self.generation[e_local] += 1
            op = self._patch_op_cls(
                expert_id=e_local,
                slot_id=evicted_cold_idx,
                new_is_hbm=0,
                pad0=0,
                w1_ptr=state.cold_w1.data_ptr(),
                w1_scale_ptr=state.cold_w1_scale.data_ptr(),
                w2_ptr=state.cold_w2.data_ptr(),
                w2_scale_ptr=state.cold_w2_scale.data_ptr(),
                w1_zp_ptr=0,
                w2_zp_ptr=0,
                generation=self.generation[e_local],
            )
            self.ptr_table.apply_patches([op])

    def copy_from_bank_d2d(
        self,
        lfu_slot: int,
        pool: SharedLayerColdSlotPool,
        bank_idx: int,
        bank_slot_i: int,
    ) -> None:
        """Zero-PCIe HBM2 Device-to-Device promotion from the active cold bank slot."""
        self.w1[lfu_slot].copy_(pool.w1_banks[bank_idx][bank_slot_i], non_blocking=True)
        self.w2[lfu_slot].copy_(pool.w2_banks[bank_idx][bank_slot_i], non_blocking=True)
        self.w1_scale[lfu_slot].copy_(pool.w1_scale_banks[bank_idx][bank_slot_i], non_blocking=True)
        self.w2_scale[lfu_slot].copy_(pool.w2_scale_banks[bank_idx][bank_slot_i], non_blocking=True)
        if self.w1_zp is not None and pool.w1_zp_banks is not None:
            self.w1_zp[lfu_slot].copy_(pool.w1_zp_banks[bank_idx][bank_slot_i], non_blocking=True)
        if self.w2_zp is not None and pool.w2_zp_banks is not None:
            self.w2_zp[lfu_slot].copy_(pool.w2_zp_banks[bank_idx][bank_slot_i], non_blocking=True)
        if self.w1_bias is not None and pool.w1_bias_banks is not None:
            self.w1_bias[lfu_slot].copy_(
                pool.w1_bias_banks[bank_idx][bank_slot_i], non_blocking=True
            )
        if self.w2_bias is not None and pool.w2_bias_banks is not None:
            self.w2_bias[lfu_slot].copy_(
                pool.w2_bias_banks[bank_idx][bank_slot_i], non_blocking=True
            )
        self.d2d_promotions += 1

    def finish_promote(
        self,
        cold_idx: int,
        lfu_slot: int,
    ) -> None:
        self.slot_owner[lfu_slot] = cold_idx
        self.cold_to_lfu[cold_idx] = lfu_slot
        self.cold_to_lfu_dev[cold_idx] = lfu_slot
        self.promotions += 1

        if self.ptr_table is not None and self._patch_op_cls is not None:
            e_local = self.cold_expert_ids[cold_idx]
            self.generation[e_local] += 1
            op = self._patch_op_cls(
                expert_id=e_local,
                slot_id=lfu_slot,
                new_is_hbm=1,
                pad0=0,
                w1_ptr=self.w1[lfu_slot].data_ptr(),
                w1_scale_ptr=self.w1_scale[lfu_slot].data_ptr(),
                w2_ptr=self.w2[lfu_slot].data_ptr(),
                w2_scale_ptr=self.w2_scale[lfu_slot].data_ptr(),
                w1_zp_ptr=self.w1_zp[lfu_slot].data_ptr() if self.w1_zp is not None else 0,
                w2_zp_ptr=self.w2_zp[lfu_slot].data_ptr() if self.w2_zp is not None else 0,
                generation=self.generation[e_local],
            )
            self.ptr_table.apply_patches([op])

    def check_invariants(self) -> None:
        seen_owners: Set[int] = set()
        for s, owner in enumerate(self.slot_owner):
            if owner >= 0:
                assert owner not in seen_owners, f"Duplicate LFU owner cold_idx={owner}"
                seen_owners.add(owner)
                assert self.cold_to_lfu.get(owner) == s, (
                    f"cold_to_lfu[{owner}]={self.cold_to_lfu.get(owner)} != slot {s}"
                )
        assert len(self.cold_to_lfu) == len(seen_owners), "LFU slot map bijection broken"
        dev_list = self.cold_to_lfu_dev.cpu().tolist()
        for cid in range(self.num_cold):
            expected = self.cold_to_lfu.get(cid, -1)
            assert int(dev_list[cid]) == expected, (
                f"GPU cold_to_lfu_dev[{cid}]={dev_list[cid]} != expected {expected}"
            )


@dataclass
class MarlinHybridOffloadLayerState:
    num_local_experts: int
    num_hot: int
    num_cold: int
    layer_id: int
    hot_expert_ids: List[int]
    cold_expert_ids: List[int]
    local_to_hot: torch.Tensor  # [E] int32 GPU, -1 for cold
    local_to_cold: torch.Tensor  # [E] int32 GPU, -1 for hot
    cold_w1: torch.Tensor
    cold_w2: torch.Tensor
    cold_w1_scale: torch.Tensor
    cold_w2_scale: torch.Tensor
    cold_w1_zp: Optional[torch.Tensor]
    cold_w2_zp: Optional[torch.Tensor]
    cold_w1_bias: Optional[torch.Tensor]
    cold_w2_bias: Optional[torch.Tensor]
    shared_pool: SharedLayerColdSlotPool
    overlapped: bool
    original_vram_bytes: int
    resident_hot_vram_bytes: int
    pinned_cold_ram_bytes: int
    _cached_ep_key: Optional[int] = None
    _cached_hot_ep_map: Optional[torch.Tensor] = None
    lfu_cache: Optional[MarlinLfuColdSlotCache] = None
    copy_gate: Optional[Sm70CopyEngineGate] = None


def partition_marlin_moe_layer_for_hybrid_offload(
    layer: torch.nn.Module,
    *,
    num_hot_experts: int,
    num_slots_per_bank: int = 8,
    hot_expert_ids: Optional[Sequence[int]] = None,
    policy: str = "norm",
    overlapped: bool = True,
    w13_attr: str = "w13_qweight",
    w2_attr: str = "w2_qweight",
    w13_scale_attr: str = "w13_scales",
    w2_scale_attr: str = "w2_scales",
    w13_zp_attr: Optional[str] = "w13_qzeros",
    w2_zp_attr: Optional[str] = "w2_qzeros",
    w13_bias_attr: Optional[str] = "w13_bias",
    w2_bias_attr: Optional[str] = "w2_bias",
    w13_g_idx_attr: Optional[str] = "w13_g_idx",
    w2_g_idx_attr: Optional[str] = "w2_g_idx",
    w13_sort_attr: Optional[str] = "w13_g_idx_sort_indices",
    w2_sort_attr: Optional[str] = "w2_g_idx_sort_indices",
    set_weight_aliases: bool = False,
    num_lfu_slots: int = 0,
    lfu_promote_budget: int = 2,
    lfu_decay: float = 0.95,
    lfu_min_hits: float = 1.2,
    enable_copy_gate: bool = False,
    copy_gate: Optional[Sm70CopyEngineGate] = None,
    enable_ptr_table: bool = False,
) -> Optional[MarlinHybridOffloadLayerState]:
    """Partition repacked Marlin MoE weights on `layer` into HBM2 hot + pinned CPU cold tiers."""
    w1 = getattr(layer, w13_attr, None)
    w2 = getattr(layer, w2_attr, None)
    w1_s = getattr(layer, w13_scale_attr, None)
    w2_s = getattr(layer, w2_scale_attr, None)
    if w1 is None or w2 is None or w1_s is None or w2_s is None:
        logger.warning("Skipping hybrid offload: layer missing required Marlin tensors.")
        return None
    if not w1.is_cuda or not w2.is_cuda:
        logger.warning("Skipping hybrid offload: expected CUDA tensors on %s.", layer)
        return None

    num_experts = int(w1.shape[0])
    if num_hot_experts <= 0 or num_hot_experts >= num_experts:
        return None

    for g_attr in (w13_g_idx_attr, w2_g_idx_attr, w13_sort_attr, w2_sort_attr):
        if g_attr is None:
            continue
        g_t = getattr(layer, g_attr, None)
        if isinstance(g_t, torch.Tensor) and g_t.numel() > 0:
            logger.warning(
                "Skipping hybrid offload: actorder permutation tensor %s is non-empty.",
                g_attr,
            )
            return None

    if hot_expert_ids is not None:
        hot_ids = sorted({int(e) for e in hot_expert_ids})
        assert len(hot_ids) == num_hot_experts and all(0 <= e < num_experts for e in hot_ids), (
            f"Invalid hot_expert_ids={hot_ids} for num_experts={num_experts}, num_hot={num_hot_experts}"
        )
    elif policy == "norm":
        scores = w1_s.detach().float().reshape(num_experts, -1).norm(dim=1)
        top_idx = torch.topk(scores, k=num_hot_experts, largest=True, sorted=False).indices
        hot_ids = sorted(int(x) for x in top_idx.tolist())
    else:
        hot_ids = list(range(num_hot_experts))

    hot_set = set(hot_ids)
    cold_ids = [e for e in range(num_experts) if e not in hot_set]
    hot_idx_dev = torch.tensor(hot_ids, dtype=torch.int64, device=w1.device)
    cold_idx_dev = torch.tensor(cold_ids, dtype=torch.int64, device=w1.device)

    w1_zp = getattr(layer, w13_zp_attr, None) if w13_zp_attr else None
    w2_zp = getattr(layer, w2_zp_attr, None) if w2_zp_attr else None
    w1_bias = getattr(layer, w13_bias_attr, None) if w13_bias_attr else None
    w2_bias = getattr(layer, w2_bias_attr, None) if w2_bias_attr else None

    if not _is_nonempty_per_expert(w1_zp, num_experts):
        w1_zp = None
    if not _is_nonempty_per_expert(w2_zp, num_experts):
        w2_zp = None
    if not _is_nonempty_per_expert(w1_bias, num_experts):
        w1_bias = None
    if not _is_nonempty_per_expert(w2_bias, num_experts):
        w2_bias = None

    orig_bytes = (
        _tensor_nbytes(w1)
        + _tensor_nbytes(w2)
        + _tensor_nbytes(w1_s)
        + _tensor_nbytes(w2_s)
        + _tensor_nbytes(w1_zp)
        + _tensor_nbytes(w2_zp)
        + _tensor_nbytes(w1_bias)
        + _tensor_nbytes(w2_bias)
    )

    shared_pool = get_or_create_shared_cold_slot_pool(
        device=w1.device,
        num_slots=min(num_slots_per_bank, len(cold_ids)),
        w1=w1,
        w2=w2,
        w1_scale=w1_s,
        w2_scale=w2_s,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    )

    cold_w1 = w1.detach().index_select(0, cold_idx_dev).cpu().pin_memory()
    cold_w2 = w2.detach().index_select(0, cold_idx_dev).cpu().pin_memory()
    cold_w1_scale = w1_s.detach().index_select(0, cold_idx_dev).cpu().pin_memory()
    cold_w2_scale = w2_s.detach().index_select(0, cold_idx_dev).cpu().pin_memory()
    cold_w1_zp = (
        w1_zp.detach().index_select(0, cold_idx_dev).cpu().pin_memory()
        if w1_zp is not None
        else None
    )
    cold_w2_zp = (
        w2_zp.detach().index_select(0, cold_idx_dev).cpu().pin_memory()
        if w2_zp is not None
        else None
    )
    cold_w1_bias = (
        w1_bias.detach().index_select(0, cold_idx_dev).cpu().pin_memory()
        if w1_bias is not None
        else None
    )
    cold_w2_bias = (
        w2_bias.detach().index_select(0, cold_idx_dev).cpu().pin_memory()
        if w2_bias is not None
        else None
    )

    pinned_bytes = (
        _tensor_nbytes(cold_w1)
        + _tensor_nbytes(cold_w2)
        + _tensor_nbytes(cold_w1_scale)
        + _tensor_nbytes(cold_w2_scale)
        + _tensor_nbytes(cold_w1_zp)
        + _tensor_nbytes(cold_w2_zp)
        + _tensor_nbytes(cold_w1_bias)
        + _tensor_nbytes(cold_w2_bias)
    )

    hot_w1 = w1.detach().index_select(0, hot_idx_dev).contiguous()
    hot_w2 = w2.detach().index_select(0, hot_idx_dev).contiguous()
    hot_w1_s = w1_s.detach().index_select(0, hot_idx_dev).contiguous()
    hot_w2_s = w2_s.detach().index_select(0, hot_idx_dev).contiguous()

    hot_bytes = (
        _tensor_nbytes(hot_w1)
        + _tensor_nbytes(hot_w2)
        + _tensor_nbytes(hot_w1_s)
        + _tensor_nbytes(hot_w2_s)
    )

    _replace_layer_attr(layer, w13_attr, hot_w1)
    _replace_layer_attr(layer, w2_attr, hot_w2)
    _replace_layer_attr(layer, w13_scale_attr, hot_w1_s)
    _replace_layer_attr(layer, w2_scale_attr, hot_w2_s)
    if set_weight_aliases:
        layer.w13_weight = getattr(layer, w13_attr)
        layer.w2_weight = getattr(layer, w2_attr)

    if w1_zp is not None and w13_zp_attr:
        hot_zp1 = w1_zp.detach().index_select(0, hot_idx_dev).contiguous()
        hot_bytes += _tensor_nbytes(hot_zp1)
        _replace_layer_attr(layer, w13_zp_attr, hot_zp1)
    if w2_zp is not None and w2_zp_attr:
        hot_zp2 = w2_zp.detach().index_select(0, hot_idx_dev).contiguous()
        hot_bytes += _tensor_nbytes(hot_zp2)
        _replace_layer_attr(layer, w2_zp_attr, hot_zp2)
    if w1_bias is not None and w13_bias_attr:
        hot_b1 = w1_bias.detach().index_select(0, hot_idx_dev).contiguous()
        hot_bytes += _tensor_nbytes(hot_b1)
        _replace_layer_attr(layer, w13_bias_attr, hot_b1)
    if w2_bias is not None and w2_bias_attr:
        hot_b2 = w2_bias.detach().index_select(0, hot_idx_dev).contiguous()
        hot_bytes += _tensor_nbytes(hot_b2)
        _replace_layer_attr(layer, w2_bias_attr, hot_b2)

    for g_attr in (w13_g_idx_attr, w2_g_idx_attr, w13_sort_attr, w2_sort_attr):
        if g_attr is None:
            continue
        g_t = getattr(layer, g_attr, None)
        if (
            isinstance(g_t, torch.Tensor)
            and g_t.ndim == 2
            and int(g_t.shape[0]) == num_experts
            and int(g_t.shape[1]) == 0
        ):
            _replace_layer_attr(
                layer,
                g_attr,
                torch.empty((num_hot_experts, 0), dtype=g_t.dtype, device=g_t.device),
            )

    local_to_hot_cpu = [-1] * num_experts
    local_to_cold_cpu = [-1] * num_experts
    for h_slot, e_id in enumerate(hot_ids):
        local_to_hot_cpu[e_id] = h_slot
    for c_slot, e_id in enumerate(cold_ids):
        local_to_cold_cpu[e_id] = c_slot

    lfu_cache: Optional[MarlinLfuColdSlotCache] = None
    if num_lfu_slots > 0 and len(cold_ids) > 0:
        lfu_cache = MarlinLfuColdSlotCache(
            num_local_experts=num_experts,
            num_cold=len(cold_ids),
            hot_expert_ids=hot_ids,
            cold_expert_ids=cold_ids,
            num_lfu_slots=num_lfu_slots,
            cold_w1=cold_w1,
            cold_w2=cold_w2,
            cold_w1_scale=cold_w1_scale,
            cold_w2_scale=cold_w2_scale,
            cold_w1_zp=cold_w1_zp,
            cold_w2_zp=cold_w2_zp,
            cold_w1_bias=cold_w1_bias,
            cold_w2_bias=cold_w2_bias,
            device=w1.device,
            promote_budget=lfu_promote_budget,
            decay=lfu_decay,
            promote_min_hits=lfu_min_hits,
            enable_ptr_table=enable_ptr_table,
        )
        hot_bytes += lfu_cache.memory_footprint_bytes()

    active_gate = (
        copy_gate
        if copy_gate is not None
        else (get_shared_copy_engine_gate() if enable_copy_gate else None)
    )

    state = MarlinHybridOffloadLayerState(
        num_local_experts=num_experts,
        num_hot=num_hot_experts,
        num_cold=len(cold_ids),
        layer_id=_layer_id_for_module(layer),
        hot_expert_ids=hot_ids,
        cold_expert_ids=cold_ids,
        local_to_hot=torch.tensor(local_to_hot_cpu, dtype=torch.int32, device=w1.device),
        local_to_cold=torch.tensor(local_to_cold_cpu, dtype=torch.int32, device=w1.device),
        cold_w1=cold_w1,
        cold_w2=cold_w2,
        cold_w1_scale=cold_w1_scale,
        cold_w2_scale=cold_w2_scale,
        cold_w1_zp=cold_w1_zp,
        cold_w2_zp=cold_w2_zp,
        cold_w1_bias=cold_w1_bias,
        cold_w2_bias=cold_w2_bias,
        shared_pool=shared_pool,
        overlapped=overlapped,
        original_vram_bytes=orig_bytes,
        resident_hot_vram_bytes=hot_bytes,
        pinned_cold_ram_bytes=pinned_bytes,
        lfu_cache=lfu_cache,
        copy_gate=active_gate,
    )
    layer._sm70_marlin_hybrid_offload = state  # type: ignore[attr-defined]
    torch.cuda.empty_cache()
    return state


def maybe_enable_sm70_marlin_hybrid_offload(
    layer: torch.nn.Module,
    *,
    force: bool = False,
    **partition_kwargs: Any,
) -> Optional[MarlinHybridOffloadLayerState]:
    """Enable hybrid offload on `layer` if configured via env vars and running on sm_70."""
    cfg = get_sm70_marlin_hybrid_offload_config()
    if not cfg.enabled:
        return None
    if not force:
        if not torch.cuda.is_available():
            return None
        major, _minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        if major != 7:
            return None
    defaults: Dict[str, Any] = {
        "num_hot_experts": cfg.hot_experts,
        "num_slots_per_bank": cfg.num_slots_per_bank,
        "policy": cfg.policy,
        "overlapped": cfg.overlapped,
        "num_lfu_slots": cfg.num_lfu_slots,
        "lfu_promote_budget": cfg.lfu_promote_budget,
        "lfu_decay": cfg.lfu_decay,
        "lfu_min_hits": cfg.lfu_min_hits,
        "enable_copy_gate": cfg.enable_copy_gate,
        "enable_ptr_table": cfg.enable_ptr_table,
    }
    defaults.update(partition_kwargs)
    return partition_marlin_moe_layer_for_hybrid_offload(layer, **defaults)


class MarlinHybridOffloadExperts(MarlinExperts):
    """FusedMoEExpertsModular executing Tier-1 HBM2 hot experts overlapped with
    Tier-2 pinned-RAM cold experts streamed into a cross-layer double-buffered slot pool.
    """

    def __init__(
        self,
        *args: Any,
        offload_state: MarlinHybridOffloadLayerState,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.offload_state = offload_state

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        assert w1.dim() == 3 and w2.dim() == 3
        E = self.offload_state.num_local_experts
        K = a1.size(-1)
        N = marlin_moe_intermediate_size(w1, w2)
        if a1.dim() == 2:
            assert topk_ids.size(0) == a1.size(0)
            M = a1.size(0)
        else:
            M = a1.size(1)
        assert topk_ids.dim() == 2
        topk = topk_ids.size(1)
        return E, M, N, K, topk

    def _get_hot_ep_map(self, expert_map: torch.Tensor) -> torch.Tensor:
        state = self.offload_state
        key = id(expert_map) ^ int(expert_map.data_ptr())
        if state._cached_ep_key == key and state._cached_hot_ep_map is not None:
            return state._cached_hot_ep_map
        valid_local = (expert_map >= 0) & (expert_map < state.num_local_experts)
        clamped = torch.where(valid_local, expert_map, 0)
        hot_map = torch.where(valid_local, state.local_to_hot[clamped], -1)
        state._cached_ep_key = key
        state._cached_hot_ep_map = hot_map
        return hot_map

    def _prepare_cold_chunks(
        self,
        cold_slot_ids: torch.Tensor,
    ) -> List[Tuple[List[int], torch.Tensor, torch.Tensor]]:
        num_slots = self.offload_state.shared_pool.num_slots
        sort_idx = torch.argsort(cold_slot_ids, stable=True)
        uniq_t, counts_t = torch.unique_consecutive(
            cold_slot_ids[sort_idx], return_counts=True
        )
        uniq_list = [int(x) for x in uniq_t.tolist()]
        counts_list = [int(x) for x in counts_t.tolist()]
        dev = cold_slot_ids.device

        chunks: List[Tuple[List[int], torch.Tensor, torch.Tensor]] = []
        offset = 0
        for i in range(0, len(uniq_list), num_slots):
            chunk_cold_ids = uniq_list[i : i + num_slots]
            chunk_counts = counts_list[i : i + num_slots]
            chunk_total = sum(chunk_counts)
            perm_sub = sort_idx[offset : offset + chunk_total].contiguous()
            slot_ids_sub = torch.repeat_interleave(
                torch.arange(len(chunk_cold_ids), dtype=torch.int32, device=dev),
                torch.tensor(chunk_counts, dtype=torch.int64, device=dev),
            ).unsqueeze(1).contiguous()
            offset += chunk_total
            chunks.append((chunk_cold_ids, perm_sub, slot_ids_sub))
        return chunks

    def _run_cold_marlin(
        self,
        pool: SharedLayerColdSlotPool,
        bank_idx: int,
        x_sub: torch.Tensor,
        slot_ids_sub: torch.Tensor,
        w_sub: torch.Tensor,
        num_slots_active: int,
        activation: MoEActivation,
        apply_router_weight_on_input: bool,
        cache13: torch.Tensor,
        cache2: torch.Tensor,
        sub_out: torch.Tensor,
    ) -> torch.Tensor:
        w1_b = pool.w1_banks[bank_idx][:num_slots_active]
        w2_b = pool.w2_banks[bank_idx][:num_slots_active]
        w1s_b = pool.w1_scale_banks[bank_idx][:num_slots_active]
        w2s_b = pool.w2_scale_banks[bank_idx][:num_slots_active]
        w1zp_b = (
            pool.w1_zp_banks[bank_idx][:num_slots_active]
            if (self.w1_zp is not None and pool.w1_zp_banks)
            else None
        )
        w2zp_b = (
            pool.w2_zp_banks[bank_idx][:num_slots_active]
            if (self.w2_zp is not None and pool.w2_zp_banks)
            else None
        )
        w1b_b = (
            pool.w1_bias_banks[bank_idx][:num_slots_active]
            if (self.w1_bias is not None and pool.w1_bias_banks)
            else None
        )
        w2b_b = (
            pool.w2_bias_banks[bank_idx][:num_slots_active]
            if (self.w2_bias is not None and pool.w2_bias_banks)
            else None
        )

        return fused_marlin_moe(
            hidden_states=x_sub,
            w1=w1_b,
            w2=w2_b,
            bias1=w1b_b,
            bias2=w2b_b,
            w1_scale=w1s_b,
            w2_scale=w2s_b,
            topk_weights=w_sub,
            topk_ids=slot_ids_sub,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=num_slots_active,
            activation=activation,
            activation_func=self.activation,
            moe_sum=None,
            expert_map=None,
            input_global_scale1=self.a1_gscale,
            input_global_scale2=self.a2_gscale,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            g_idx1=None,
            g_idx2=None,
            sort_indices1=None,
            sort_indices2=None,
            w1_zeros=w1zp_b,
            w2_zeros=w2zp_b,
            workspace=pool.workspace,
            intermediate_cache13=cache13,
            intermediate_cache2=cache2,
            is_k_full=self.is_k_full,
            output=sub_out,
            input_dtype=self.input_dtype,
            clamp_limit=self.gemm1_clamp_limit,
        )

    def _run_lfu_marlin(
        self,
        lfu: MarlinLfuColdSlotCache,
        pool: SharedLayerColdSlotPool,
        x_sub: torch.Tensor,
        slot_ids_sub: torch.Tensor,
        w_sub: torch.Tensor,
        activation: MoEActivation,
        apply_router_weight_on_input: bool,
        cache13: torch.Tensor,
        cache2: torch.Tensor,
        sub_out: torch.Tensor,
    ) -> torch.Tensor:
        return fused_marlin_moe(
            hidden_states=x_sub,
            w1=lfu.w1,
            w2=lfu.w2,
            bias1=lfu.w1_bias if self.w1_bias is not None else None,
            bias2=lfu.w2_bias if self.w2_bias is not None else None,
            w1_scale=lfu.w1_scale,
            w2_scale=lfu.w2_scale,
            topk_weights=w_sub,
            topk_ids=slot_ids_sub,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=lfu.num_slots,
            activation=activation,
            activation_func=self.activation,
            moe_sum=None,
            expert_map=None,
            input_global_scale1=self.a1_gscale,
            input_global_scale2=self.a2_gscale,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            g_idx1=None,
            g_idx2=None,
            sort_indices1=None,
            sort_indices2=None,
            w1_zeros=lfu.w1_zp if self.w1_zp is not None else None,
            w2_zeros=lfu.w2_zp if self.w2_zp is not None else None,
            workspace=pool.workspace,
            intermediate_cache13=cache13,
            intermediate_cache2=cache2,
            is_k_full=self.is_k_full,
            output=sub_out,
            input_dtype=self.input_dtype,
            clamp_limit=self.gemm1_clamp_limit,
        )

    @staticmethod
    def _copy_chunk_guarded(
        pool: SharedLayerColdSlotPool,
        bank_idx: int,
        chunk_eids: Sequence[int],
        state: MarlinHybridOffloadLayerState,
        *,
        non_blocking: bool,
    ) -> None:
        gate = state.copy_gate
        if gate is None:
            pool.copy_chunk_to_bank(bank_idx, chunk_eids, state, non_blocking=non_blocking)
            return
        with gate.acquire_offload_batch():
            pool.copy_chunk_to_bank(bank_idx, chunk_eids, state, non_blocking=non_blocking)
            if gate.has_peer_activity() and non_blocking:
                pool.h2d_stream.synchronize()

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: Any,
        apply_router_weight_on_input: bool,
    ) -> None:
        if self._lora_context is not None:
            raise NotImplementedError(
                "LoRA with sm70 Marlin hybrid CPU offload is not yet supported."
            )

        state = self.offload_state
        pool = state.shared_pool
        M, K = hidden_states.shape
        top_k = topk_ids.shape[1]
        N = marlin_moe_intermediate_size(w1, w2)
        w13_shard_n = (2 if activation.is_gated else 1) * N

        flat_eid = topk_ids.reshape(-1)
        if expert_map is not None:
            in_range = (flat_eid >= 0) & (flat_eid < expert_map.numel())
            clamped_g = torch.where(in_range, flat_eid, 0)
            local_eid = torch.where(in_range, expert_map[clamped_g].to(torch.int64), -1)
        else:
            local_eid = flat_eid.to(torch.int64)

        valid_local = (local_eid >= 0) & (local_eid < state.num_local_experts)
        clamped_l = torch.where(valid_local, local_eid, 0)
        hot_slot = torch.where(valid_local, state.local_to_hot[clamped_l], -1)
        cold_slot = torch.where(valid_local, state.local_to_cold[clamped_l], -1)

        cold_idx = torch.nonzero(cold_slot >= 0, as_tuple=False).squeeze(-1)

        # Fast path: zero cold experts hit on this rank -> execute native MarlinExperts directly.
        if cold_idx.numel() == 0:
            if expert_map is not None:
                hot_ep_map = self._get_hot_ep_map(expert_map)
                fused_marlin_moe(
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    bias1=self.w1_bias,
                    bias2=self.w2_bias,
                    w1_scale=self.w1_scale,
                    w2_scale=self.w2_scale,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    global_scale1=self.g1_alphas,
                    global_scale2=self.g2_alphas,
                    input_global_scale1=self.a1_gscale,
                    input_global_scale2=self.a2_gscale,
                    w1_zeros=self.w1_zp,
                    w2_zeros=self.w2_zp,
                    quant_type_id=self.quant_type_id,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    global_num_experts=global_num_experts,
                    activation=activation,
                    activation_func=self.activation,
                    moe_sum=self.moe_sum,
                    expert_map=hot_ep_map,
                    output=output,
                    intermediate_cache13=workspace2,
                    intermediate_cache2=workspace13,
                    g_idx1=self.w13_g_idx,
                    g_idx2=self.w2_g_idx,
                    sort_indices1=self.w13_g_idx_sort_indices,
                    sort_indices2=self.w2_g_idx_sort_indices,
                    is_k_full=self.is_k_full,
                    input_dtype=self.input_dtype,
                    clamp_limit=self.gemm1_clamp_limit,
                )
            else:
                if not bool((hot_slot >= 0).all()):
                    output.zero_()
                    if not bool((hot_slot >= 0).any()):
                        return
                fused_marlin_moe(
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    bias1=self.w1_bias,
                    bias2=self.w2_bias,
                    w1_scale=self.w1_scale,
                    w2_scale=self.w2_scale,
                    topk_weights=topk_weights,
                    topk_ids=hot_slot.view(M, top_k),
                    global_scale1=self.g1_alphas,
                    global_scale2=self.g2_alphas,
                    input_global_scale1=self.a1_gscale,
                    input_global_scale2=self.a2_gscale,
                    w1_zeros=self.w1_zp,
                    w2_zeros=self.w2_zp,
                    quant_type_id=self.quant_type_id,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    global_num_experts=state.num_hot,
                    activation=activation,
                    activation_func=self.activation,
                    moe_sum=self.moe_sum,
                    expert_map=None,
                    output=output,
                    intermediate_cache13=workspace2,
                    intermediate_cache2=workspace13,
                    g_idx1=self.w13_g_idx,
                    g_idx2=self.w2_g_idx,
                    sort_indices1=self.w13_g_idx_sort_indices,
                    sort_indices2=self.w2_g_idx_sort_indices,
                    is_k_full=self.is_k_full,
                    input_dtype=self.input_dtype,
                    clamp_limit=self.gemm1_clamp_limit,
                )
            return

        # Hybrid path: note `output` can alias `workspace13` when num_chunks == 1, so we use
        # non-aliasing pool scratch caches across sub-calls before accumulating into `output`.
        output.zero_()
        hot_idx = torch.nonzero(hot_slot >= 0, as_tuple=False).squeeze(-1)

        flat_w = topk_weights.reshape(-1)
        flat_tok = torch.arange(M, dtype=torch.int64, device=hidden_states.device).repeat_interleave(
            top_k
        )
        flat_x = hidden_states.unsqueeze(1).expand(M, top_k, K).reshape(-1, K)

        lfu = state.lfu_cache
        promote_plan: Dict[int, Tuple[int, int]] = {}
        lfu_hit_idx: Optional[torch.Tensor] = None
        lfu_hit_slots: Optional[torch.Tensor] = None

        if lfu is not None:
            cold_slots_all = cold_slot[cold_idx].to(torch.int32)
            lfu.step_decay()
            uniq_cold_list = [int(x) for x in torch.unique(cold_slots_all).tolist()]
            _lfu_hits, miss_cold_list = lfu.observe_cold_indices(uniq_cold_list)
            promote_plan = lfu.plan_promotions(miss_cold_list, protected=set(uniq_cold_list))

            lfu_slot_per_pair = lfu.cold_to_lfu_dev[cold_slots_all.to(torch.int64)]
            hit_mask = lfu_slot_per_pair >= 0
            lfu_hit_idx = cold_idx[hit_mask]
            lfu_hit_slots = lfu_slot_per_pair[hit_mask]
            miss_idx = cold_idx[~hit_mask]
        else:
            miss_idx = cold_idx

        has_lfu = lfu is not None and lfu_hit_idx is not None and lfu_hit_idx.numel() > 0
        has_miss = miss_idx.numel() > 0

        if has_miss:
            cold_tok = flat_tok[miss_idx]
            x_cold = flat_x[miss_idx].contiguous()
            w_cold = flat_w[miss_idx].unsqueeze(1).contiguous()
            cold_chunks = self._prepare_cold_chunks(cold_slot[miss_idx].to(torch.int32))
        else:
            cold_tok = x_cold = w_cold = None
            cold_chunks = []

        max_pairs = max(
            int(hot_idx.numel()),
            int(lfu_hit_idx.numel()) if has_lfu and lfu_hit_idx is not None else 0,
            int(miss_idx.numel()),
            1,
        )
        cache13, cache2 = pool.get_nonblocking_caches(
            max_pairs, w13_shard_n, N, K, hidden_states.dtype
        )

        has_hot = hot_idx.numel() > 0
        if has_hot:
            x_hot = flat_x[hot_idx].contiguous()
            ids_hot = hot_slot[hot_idx].to(torch.int32).unsqueeze(1).contiguous()
            w_hot = flat_w[hot_idx].unsqueeze(1).contiguous()
            hot_tok = flat_tok[hot_idx]
            y_hot_buf = torch.empty((hot_idx.numel(), K), dtype=output.dtype, device=output.device)
        else:
            x_hot = ids_hot = w_hot = hot_tok = y_hot_buf = None

        if has_lfu:
            assert lfu_hit_idx is not None and lfu_hit_slots is not None
            x_lfu = flat_x[lfu_hit_idx].contiguous()
            ids_lfu = lfu_hit_slots.to(torch.int32).unsqueeze(1).contiguous()
            w_lfu = flat_w[lfu_hit_idx].unsqueeze(1).contiguous()
            lfu_tok = flat_tok[lfu_hit_idx]
            y_lfu_buf = torch.empty((lfu_hit_idx.numel(), K), dtype=output.dtype, device=output.device)
        else:
            x_lfu = ids_lfu = w_lfu = lfu_tok = y_lfu_buf = None

        def _run_hot_and_lfu() -> None:
            if has_hot:
                assert x_hot is not None and ids_hot is not None and w_hot is not None
                assert y_hot_buf is not None and hot_tok is not None
                fused_marlin_moe(
                    hidden_states=x_hot,
                    w1=w1,
                    w2=w2,
                    bias1=self.w1_bias,
                    bias2=self.w2_bias,
                    w1_scale=self.w1_scale,
                    w2_scale=self.w2_scale,
                    topk_weights=w_hot,
                    topk_ids=ids_hot,
                    global_scale1=self.g1_alphas,
                    global_scale2=self.g2_alphas,
                    input_global_scale1=self.a1_gscale,
                    input_global_scale2=self.a2_gscale,
                    w1_zeros=self.w1_zp,
                    w2_zeros=self.w2_zp,
                    quant_type_id=self.quant_type_id,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    global_num_experts=state.num_hot,
                    activation=activation,
                    activation_func=self.activation,
                    moe_sum=None,
                    expert_map=None,
                    output=y_hot_buf,
                    intermediate_cache13=cache13,
                    intermediate_cache2=cache2,
                    g_idx1=self.w13_g_idx,
                    g_idx2=self.w2_g_idx,
                    sort_indices1=self.w13_g_idx_sort_indices,
                    sort_indices2=self.w2_g_idx_sort_indices,
                    is_k_full=self.is_k_full,
                    input_dtype=self.input_dtype,
                    clamp_limit=self.gemm1_clamp_limit,
                )
                output.index_add_(0, hot_tok, y_hot_buf)
            if has_lfu:
                assert lfu is not None and x_lfu is not None and ids_lfu is not None
                assert w_lfu is not None and y_lfu_buf is not None and lfu_tok is not None
                self._run_lfu_marlin(
                    lfu=lfu,
                    pool=pool,
                    x_sub=x_lfu,
                    slot_ids_sub=ids_lfu,
                    w_sub=w_lfu,
                    activation=activation,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    cache13=cache13,
                    cache2=cache2,
                    sub_out=y_lfu_buf,
                )
                output.index_add_(0, lfu_tok, y_lfu_buf)

        def _promote_chunk_d2d(cur_bank: int, chunk_eids: Sequence[int]) -> None:
            if lfu is None or not promote_plan:
                return
            for slot_i, cold_local in enumerate(chunk_eids):
                info = promote_plan.get(int(cold_local))
                if info is None:
                    continue
                lfu_slot, evicted_cold = info
                lfu.demote_before_overwrite(evicted_cold, lfu_slot, state)
                lfu.copy_from_bank_d2d(lfu_slot, pool, cur_bank, slot_i)
                lfu.finish_promote(int(cold_local), lfu_slot)

        if not has_miss:
            _run_hot_and_lfu()
            return

        base_bank = pool.bank_index(state.layer_id)
        def_s = torch.cuda.current_stream(output.device)
        assert cold_tok is not None and x_cold is not None and w_cold is not None

        if state.overlapped:
            prep_ev = torch.cuda.Event()
            prep_ev.record(def_s)

            with torch.cuda.stream(pool.h2d_stream):
                pool.h2d_stream.wait_event(prep_ev)
                self._copy_chunk_guarded(pool, base_bank, cold_chunks[0][0], state, non_blocking=True)
            ev0 = torch.cuda.Event()
            ev0.record(pool.h2d_stream)

            _run_hot_and_lfu()

            def_s.wait_event(ev0)
            bank_done_ev: List[Optional[torch.cuda.Event]] = [None, None]
            for c_idx, (chunk_eids, perm_sub, slot_ids_sub) in enumerate(cold_chunks):
                cur_bank = (base_bank + c_idx) % pool.num_banks
                next_ev: Optional[torch.cuda.Event] = None
                if c_idx + 1 < len(cold_chunks):
                    nxt_bank = (base_bank + c_idx + 1) % pool.num_banks
                    nxt_eids = cold_chunks[c_idx + 1][0]
                    with torch.cuda.stream(pool.h2d_stream):
                        prev_done = bank_done_ev[nxt_bank]
                        if prev_done is not None:
                            pool.h2d_stream.wait_event(prev_done)
                        self._copy_chunk_guarded(pool, nxt_bank, nxt_eids, state, non_blocking=True)
                    next_ev = torch.cuda.Event()
                    next_ev.record(pool.h2d_stream)

                x_sub = x_cold[perm_sub].contiguous()
                w_sub = w_cold[perm_sub].contiguous()
                sub_out = torch.empty((x_sub.shape[0], K), dtype=output.dtype, device=output.device)
                self._run_cold_marlin(
                    pool,
                    cur_bank,
                    x_sub,
                    slot_ids_sub,
                    w_sub,
                    len(chunk_eids),
                    activation,
                    apply_router_weight_on_input,
                    cache13,
                    cache2,
                    sub_out,
                )
                output.index_add_(0, cold_tok[perm_sub], sub_out)
                _promote_chunk_d2d(cur_bank, chunk_eids)
                done_ev = torch.cuda.Event()
                done_ev.record(def_s)
                bank_done_ev[cur_bank] = done_ev
                if next_ev is not None:
                    def_s.wait_event(next_ev)
        else:
            _run_hot_and_lfu()

            for c_idx, (chunk_eids, perm_sub, slot_ids_sub) in enumerate(cold_chunks):
                cur_bank = (base_bank + c_idx) % pool.num_banks
                self._copy_chunk_guarded(pool, cur_bank, chunk_eids, state, non_blocking=False)
                torch.cuda.synchronize(output.device)
                x_sub = x_cold[perm_sub].contiguous()
                w_sub = w_cold[perm_sub].contiguous()
                sub_out = torch.empty((x_sub.shape[0], K), dtype=output.dtype, device=output.device)
                self._run_cold_marlin(
                    pool,
                    cur_bank,
                    x_sub,
                    slot_ids_sub,
                    w_sub,
                    len(chunk_eids),
                    activation,
                    apply_router_weight_on_input,
                    cache13,
                    cache2,
                    sub_out,
                )
                output.index_add_(0, cold_tok[perm_sub], sub_out)
                _promote_chunk_d2d(cur_bank, chunk_eids)


@dataclass
class MarlinExpertBank:
    w1_q: torch.Tensor
    w1_s: torch.Tensor
    w2_q: torch.Tensor
    w2_s: torch.Tensor
    hidden: int
    intermediate: int
    group_size: int = 128

    @property
    def num_experts(self) -> int:
        return int(self.w1_q.shape[0])

    @property
    def bytes_per_expert(self) -> int:
        return int(
            self.w1_q[0].numel() * self.w1_q.element_size()
            + self.w1_s[0].numel() * self.w1_s.element_size()
            + self.w2_q[0].numel() * self.w2_q.element_size()
            + self.w2_s[0].numel() * self.w2_s.element_size()
        )


def quantize_experts_to_marlin_u4b8(
    w1_fp16: torch.Tensor, w2_fp16: torch.Tensor, group_size: int = 128
) -> MarlinExpertBank:
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
        marlin_quantize,
    )

    num_exp, two_i, hidden = w1_fp16.shape
    intermediate = two_i // 2
    assert w2_fp16.shape == (num_exp, hidden, intermediate)
    w1_q_l, w1_s_l, w2_q_l, w2_s_l = [], [], [], []
    for i in range(num_exp):
        _, q1, s1, _, _, _ = marlin_quantize(w1_fp16[i].t().contiguous(), scalar_types.uint4b8, group_size, False)
        _, q2, s2, _, _, _ = marlin_quantize(w2_fp16[i].t().contiguous(), scalar_types.uint4b8, group_size, False)
        w1_q_l.append(q1); w1_s_l.append(s1); w2_q_l.append(q2); w2_s_l.append(s2)
    return MarlinExpertBank(
        w1_q=torch.stack(w1_q_l).contiguous(),
        w1_s=torch.stack(w1_s_l).contiguous(),
        w2_q=torch.stack(w2_q_l).contiguous(),
        w2_s=torch.stack(w2_s_l).contiguous(),
        hidden=hidden,
        intermediate=intermediate,
        group_size=group_size,
    )


class MarlinSharedForeignSlotPool:
    """Double-buffered fixed-address pool holding offloaded Marlin uint4b8 cold experts."""

    def __init__(
        self,
        device_id: int,
        num_slots: int,
        hidden: int,
        intermediate: int,
        group_size: int = 128,
        num_banks: int = 2,
    ) -> None:
        assert num_banks >= 2 and num_slots >= 1
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.num_slots = num_slots
        self.num_banks = num_banks
        self.hidden = hidden
        self.intermediate = intermediate
        self.group_size = group_size

        self.w1_q_banks = [torch.empty((num_slots, hidden // 16, 4 * intermediate), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.w1_s_banks = [torch.empty((num_slots, hidden // group_size, 2 * intermediate), dtype=torch.float16, device=self.device) for _ in range(num_banks)]
        self.w2_q_banks = [torch.empty((num_slots, intermediate // 16, 2 * hidden), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.w2_s_banks = [torch.empty((num_slots, intermediate // group_size, hidden), dtype=torch.float16, device=self.device) for _ in range(num_banks)]

    def bank_index(self, layer_id: int) -> int:
        return layer_id % self.num_banks

    def memory_footprint_bytes(self) -> int:
        total = 0
        for b in range(self.num_banks):
            for t in (self.w1_q_banks[b], self.w1_s_banks[b], self.w2_q_banks[b], self.w2_s_banks[b]):
                total += int(t.numel() * t.element_size())
        return total


def _run_marlin_expert_subset(
    hidden_states: torch.Tensor,
    w1_q: torch.Tensor, w1_s: torch.Tensor,
    w2_q: torch.Tensor, w2_s: torch.Tensor,
    topk_ids: torch.Tensor, topk_weights: torch.Tensor,
    workspace: torch.Tensor, global_num_experts: int,
) -> torch.Tensor:
    if hidden_states.shape[0] == 0:
        return torch.zeros_like(hidden_states)
    return fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1_q, w2=w2_q,
        bias1=None, bias2=None,
        w1_scale=w1_s, w2_scale=w2_s,
        topk_weights=topk_weights, topk_ids=topk_ids,
        quant_type_id=scalar_types.uint4b8.id,
        global_num_experts=global_num_experts,
        expert_map=None,
        workspace=workspace,
        is_k_full=True,
    )


class HybridV100OffloadEngine:
    """2-Tier Hybrid MoE Engine for large MoE models on 2x 16 GB V100s:

    - Tier 1 (resident in HBM2, TP=2 across GPU 0 & GPU 1): hot experts sharded along intermediate dim.
    - Tier 2 (pinned CPU RAM -> double-buffered MarlinSharedForeignSlotPool): cold Marlin uint4b8
      experts prefetched asynchronously on a dedicated high-priority H2D stream overlapped behind Tier 1
      and across alternating cold expert chunks.
    """

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        num_hot_experts: int,
        num_cold_experts: int,
        num_slots_per_bank: int = 8,
        group_size: int = 128,
        seed: int = 7,
        keep_vram_ref: bool = False,
    ) -> None:
        assert intermediate % (2 * group_size) == 0, (
            f"intermediate={intermediate} must be divisible by 2*group_size={2 * group_size}"
        )
        self.hidden = hidden
        self.intermediate = intermediate
        self.tp_intermediate = intermediate // 2
        self.num_hot = num_hot_experts
        self.num_cold = num_cold_experts
        self.num_experts = num_hot_experts + num_cold_experts
        self.group_size = group_size
        self.num_slots = num_slots_per_bank

        torch.manual_seed(seed)
        hot_w1_parts: List[List[torch.Tensor]] = [[], []]
        hot_w1s_parts: List[List[torch.Tensor]] = [[], []]
        hot_w2_parts: List[List[torch.Tensor]] = [[], []]
        hot_w2s_parts: List[List[torch.Tensor]] = [[], []]
        for start in range(0, num_hot_experts, 16):
            cnt = min(16, num_hot_experts - start)
            w1_h = torch.randn((cnt, 2 * intermediate, hidden), dtype=torch.float16, device="cuda:0") * 0.03
            w2_h = torch.randn((cnt, hidden, intermediate), dtype=torch.float16, device="cuda:0") * 0.03
            for r in range(2):
                g_sl = w1_h[:, r * self.tp_intermediate : (r + 1) * self.tp_intermediate, :]
                u_sl = w1_h[:, intermediate + r * self.tp_intermediate : intermediate + (r + 1) * self.tp_intermediate, :]
                w1_r = torch.cat([g_sl, u_sl], dim=1).to(f"cuda:{r}").contiguous()
                w2_r = w2_h[:, :, r * self.tp_intermediate : (r + 1) * self.tp_intermediate].to(f"cuda:{r}").contiguous()
                hb = quantize_experts_to_marlin_u4b8(w1_r, w2_r, group_size=group_size)
                hot_w1_parts[r].append(hb.w1_q); hot_w1s_parts[r].append(hb.w1_s)
                hot_w2_parts[r].append(hb.w2_q); hot_w2s_parts[r].append(hb.w2_s)
            del w1_h, w2_h

        self.hot_tp_banks: List[MarlinExpertBank] = [
            MarlinExpertBank(
                w1_q=torch.cat(hot_w1_parts[r], dim=0).contiguous(),
                w1_s=torch.cat(hot_w1s_parts[r], dim=0).contiguous(),
                w2_q=torch.cat(hot_w2_parts[r], dim=0).contiguous(),
                w2_s=torch.cat(hot_w2s_parts[r], dim=0).contiguous(),
                hidden=hidden,
                intermediate=self.tp_intermediate,
                group_size=group_size,
            )
            for r in range(2)
        ]

        cw1q_l, cw1s_l, cw2q_l, cw2s_l = [], [], [], []
        for start in range(0, num_cold_experts, 16):
            cnt = min(16, num_cold_experts - start)
            w1_c = torch.randn((cnt, 2 * intermediate, hidden), dtype=torch.float16, device="cuda:0") * 0.03
            w2_c = torch.randn((cnt, hidden, intermediate), dtype=torch.float16, device="cuda:0") * 0.03
            cb = quantize_experts_to_marlin_u4b8(w1_c, w2_c, group_size=group_size)
            cw1q_l.append(cb.w1_q.cpu()); cw1s_l.append(cb.w1_s.cpu())
            cw2q_l.append(cb.w2_q.cpu()); cw2s_l.append(cb.w2_s.cpu())
            del w1_c, w2_c, cb
        torch.cuda.empty_cache()

        self.cold_host_w1_q = torch.cat(cw1q_l, dim=0).pin_memory()
        self.cold_host_w1_s = torch.cat(cw1s_l, dim=0).pin_memory()
        self.cold_host_w2_q = torch.cat(cw2q_l, dim=0).pin_memory()
        self.cold_host_w2_s = torch.cat(cw2s_l, dim=0).pin_memory()
        if keep_vram_ref:
            self.cold_bank_ref = MarlinExpertBank(
                w1_q=self.cold_host_w1_q.to("cuda:0"),
                w1_s=self.cold_host_w1_s.to("cuda:0"),
                w2_q=self.cold_host_w2_q.to("cuda:0"),
                w2_s=self.cold_host_w2_s.to("cuda:0"),
                hidden=hidden,
                intermediate=intermediate,
                group_size=group_size,
            )
        else:
            self.cold_bank_ref = None

        self.cold_pool = MarlinSharedForeignSlotPool(
            device_id=0, num_slots=num_slots_per_bank,
            hidden=hidden, intermediate=intermediate, group_size=group_size, num_banks=2,
        )
        self.workspaces = [marlin_make_workspace_new(torch.device(f"cuda:{r}"), 4) for r in range(2)]
        self.comp_streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(2)]
        self.h2d_stream = torch.cuda.Stream(device="cuda:0", priority=-1)
        self._keepalive_hot = None

    def _run_hot_tp2(
        self, x_hot0: torch.Tensor, ids_hot0: torch.Tensor, w_hot0: torch.Tensor, sync: bool = False
    ) -> torch.Tensor:
        if x_hot0.shape[0] == 0:
            return torch.zeros_like(x_hot0)
        x1 = x_hot0.to("cuda:1")
        ids1 = ids_hot0.to("cuda:1")
        w1 = w_hot0.to("cuda:1")

        outs = []
        for r, (xr, ir, wr) in enumerate(((x_hot0, ids_hot0, w_hot0), (x1, ids1, w1))):
            b = self.hot_tp_banks[r]
            with torch.cuda.device(r):
                def_s = torch.cuda.current_stream(r)
                self.comp_streams[r].wait_stream(def_s)
                xr.record_stream(self.comp_streams[r])
                ir.record_stream(self.comp_streams[r])
                wr.record_stream(self.comp_streams[r])
                with torch.cuda.stream(self.comp_streams[r]):
                    yr = _run_marlin_expert_subset(
                        xr, b.w1_q, b.w1_s, b.w2_q, b.w2_s, ir, wr,
                        self.workspaces[r], self.num_hot,
                    )
                def_s.wait_stream(self.comp_streams[r])
                yr.record_stream(def_s)
                outs.append(yr)
        self._keepalive_hot = (x1, ids1, w1, outs[1])
        torch.cuda.nccl.all_reduce(outs)
        if sync:
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)
            self._keepalive_hot = None
        return outs[0]

    def _copy_chunk_to_bank(self, bank_idx: int, chunk_eids: List[int], non_blocking: bool) -> None:
        for slot_i, global_e in enumerate(chunk_eids):
            ce = int(global_e) - self.num_hot
            assert 0 <= ce < self.num_cold
            self.cold_pool.w1_q_banks[bank_idx][slot_i].copy_(self.cold_host_w1_q[ce], non_blocking=non_blocking)
            self.cold_pool.w1_s_banks[bank_idx][slot_i].copy_(self.cold_host_w1_s[ce], non_blocking=non_blocking)
            self.cold_pool.w2_q_banks[bank_idx][slot_i].copy_(self.cold_host_w2_q[ce], non_blocking=non_blocking)
            self.cold_pool.w2_s_banks[bank_idx][slot_i].copy_(self.cold_host_w2_s[ce], non_blocking=non_blocking)

    def _prepare_cold_chunks(
        self, x_cold0: torch.Tensor, cold_eids: torch.Tensor, w_cold0: torch.Tensor
    ) -> List[Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if x_cold0.shape[0] == 0:
            return []
        sort_idx = torch.argsort(cold_eids, stable=True)
        uniq_t, counts_t = torch.unique_consecutive(cold_eids[sort_idx], return_counts=True)
        uniq_list = [int(x) for x in uniq_t.tolist()]
        counts_list = [int(x) for x in counts_t.tolist()]

        prepared_chunks = []
        offset = 0
        for i in range(0, len(uniq_list), self.num_slots):
            chunk_eids = uniq_list[i : i + self.num_slots]
            chunk_counts = counts_list[i : i + self.num_slots]
            chunk_total = sum(chunk_counts)
            idx_sub = sort_idx[offset : offset + chunk_total].contiguous()
            x_sub = x_cold0[idx_sub].contiguous()
            w_sub = w_cold0[idx_sub].unsqueeze(1).contiguous()
            slot_sub = torch.repeat_interleave(
                torch.arange(len(chunk_eids), dtype=torch.int32, device="cuda:0"),
                torch.tensor(chunk_counts, dtype=torch.int64, device="cuda:0"),
            ).unsqueeze(1).contiguous()
            offset += chunk_total
            prepared_chunks.append((chunk_eids, idx_sub, x_sub, slot_sub, w_sub))
        return prepared_chunks

    def _run_cold_batched(self, x_cold0: torch.Tensor, prepared_chunks, layer_id: int) -> torch.Tensor:
        if not prepared_chunks:
            return torch.zeros_like(x_cold0)
        out_total = torch.zeros_like(x_cold0)
        base_bank = self.cold_pool.bank_index(layer_id)
        with torch.cuda.device(0):
            for c_idx, (chunk_eids, idx_sub, x_sub, slot_sub, w_sub) in enumerate(prepared_chunks):
                cur_bank = (base_bank + c_idx) % 2
                self._copy_chunk_to_bank(cur_bank, chunk_eids, non_blocking=False)
                torch.cuda.synchronize(0)
                y_sub = _run_marlin_expert_subset(
                    x_sub,
                    self.cold_pool.w1_q_banks[cur_bank], self.cold_pool.w1_s_banks[cur_bank],
                    self.cold_pool.w2_q_banks[cur_bank], self.cold_pool.w2_s_banks[cur_bank],
                    slot_sub, w_sub, self.workspaces[0], self.num_slots,
                )
                out_total.index_add_(0, idx_sub, y_sub)
                torch.cuda.synchronize(0)
        return out_total

    def _run_cold_first_and_rest(self, out_total: torch.Tensor, prepared_chunks, ev0, prep_ev, layer_id: int) -> torch.Tensor:
        base_bank = self.cold_pool.bank_index(layer_id)
        self.comp_streams[0].wait_event(prep_ev)
        self.comp_streams[0].wait_event(ev0)
        bank_done_ev = [None, None]
        with torch.cuda.device(0):
            for c_idx, (_ceids, idx_sub, x_sub, slot_sub, w_sub) in enumerate(prepared_chunks):
                cur_bank = (base_bank + c_idx) % 2
                next_ev = None
                if c_idx + 1 < len(prepared_chunks):
                    nxt_bank = (base_bank + c_idx + 1) % 2
                    nxt_chunk_eids = prepared_chunks[c_idx + 1][0]
                    with torch.cuda.stream(self.h2d_stream):
                        if bank_done_ev[nxt_bank] is not None:
                            self.h2d_stream.wait_event(bank_done_ev[nxt_bank])
                        self._copy_chunk_to_bank(nxt_bank, nxt_chunk_eids, non_blocking=True)
                    next_ev = torch.cuda.Event()
                    next_ev.record(self.h2d_stream)

                with torch.cuda.stream(self.comp_streams[0]):
                    y_sub = _run_marlin_expert_subset(
                        x_sub,
                        self.cold_pool.w1_q_banks[cur_bank], self.cold_pool.w1_s_banks[cur_bank],
                        self.cold_pool.w2_q_banks[cur_bank], self.cold_pool.w2_s_banks[cur_bank],
                        slot_sub, w_sub, self.workspaces[0], self.num_slots,
                    )
                    out_total.index_add_(0, idx_sub, y_sub)
                done_ev = torch.cuda.Event()
                done_ev.record(self.comp_streams[0])
                bank_done_ev[cur_bank] = done_ev
                if next_ev is not None:
                    self.comp_streams[0].wait_event(next_ev)

        self.h2d_stream.synchronize()
        self.comp_streams[0].synchronize()
        return out_total

    def forward(
        self,
        x0: torch.Tensor,
        topk_ids0: torch.Tensor,
        topk_weights0: torch.Tensor,
        layer_id: int = 0,
        overlapped: bool = True,
    ) -> torch.Tensor:
        with torch.cuda.device(0):
            T, top_k = topk_ids0.shape
            flat_eid = topk_ids0.reshape(-1)
            flat_w = topk_weights0.reshape(-1).to(torch.float32)
            flat_tok = torch.arange(T, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k)
            flat_x = x0.unsqueeze(1).expand(T, top_k, self.hidden).reshape(-1, self.hidden)

            is_hot = flat_eid < self.num_hot
            hot_idx = torch.nonzero(is_hot, as_tuple=False).squeeze(-1)
            cold_idx = torch.nonzero(~is_hot, as_tuple=False).squeeze(-1)

            x_hot = flat_x[hot_idx].contiguous() if hot_idx.numel() > 0 else torch.empty((0, self.hidden), dtype=x0.dtype, device="cuda:0")
            eid_hot = flat_eid[hot_idx].to(torch.int32).unsqueeze(1).contiguous() if hot_idx.numel() > 0 else torch.empty((0, 1), dtype=torch.int32, device="cuda:0")
            w_hot = flat_w[hot_idx].unsqueeze(1).contiguous() if hot_idx.numel() > 0 else torch.empty((0, 1), dtype=torch.float32, device="cuda:0")

            x_cold = flat_x[cold_idx].contiguous() if cold_idx.numel() > 0 else torch.empty((0, self.hidden), dtype=x0.dtype, device="cuda:0")
            eid_cold = flat_eid[cold_idx].to(torch.int32).contiguous() if cold_idx.numel() > 0 else torch.empty((0,), dtype=torch.int32, device="cuda:0")
            w_cold = flat_w[cold_idx].contiguous() if cold_idx.numel() > 0 else torch.empty((0,), dtype=torch.float32, device="cuda:0")

            out = torch.zeros_like(x0)
            prepared_chunks = self._prepare_cold_chunks(x_cold, eid_cold, w_cold)

            if overlapped and len(prepared_chunks) > 0:
                out_cold_total = torch.zeros_like(x_cold)
                prep_ev = torch.cuda.Event()
                prep_ev.record(torch.cuda.current_stream(0))
                out_cold_total.record_stream(self.comp_streams[0])
                for _ceids, idx_sub, x_sub, slot_sub, w_sub in prepared_chunks:
                    idx_sub.record_stream(self.comp_streams[0])
                    x_sub.record_stream(self.comp_streams[0])
                    slot_sub.record_stream(self.comp_streams[0])
                    w_sub.record_stream(self.comp_streams[0])

                bank0 = self.cold_pool.bank_index(layer_id)
                with torch.cuda.stream(self.h2d_stream):
                    self.h2d_stream.wait_event(prep_ev)
                    self._copy_chunk_to_bank(bank0, prepared_chunks[0][0], non_blocking=True)
                ev0 = torch.cuda.Event()
                ev0.record(self.h2d_stream)

                y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=False)
                if y_hot.shape[0] > 0:
                    out.index_add_(0, flat_tok[hot_idx], y_hot)

                y_cold = self._run_cold_first_and_rest(out_cold_total, prepared_chunks, ev0, prep_ev, layer_id)
                if y_cold.shape[0] > 0:
                    out.index_add_(0, flat_tok[cold_idx], y_cold)
            else:
                y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=True)
                if y_hot.shape[0] > 0:
                    out.index_add_(0, flat_tok[hot_idx], y_hot)
                if len(prepared_chunks) > 0:
                    y_cold = self._run_cold_batched(x_cold, prepared_chunks, layer_id=layer_id)
                    if y_cold.shape[0] > 0:
                        out.index_add_(0, flat_tok[cold_idx], y_cold)

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        self._keepalive_hot = None
        return out

    def forward_full_vram_reference(
        self, x0: torch.Tensor, topk_ids0: torch.Tensor, topk_weights0: torch.Tensor
    ) -> torch.Tensor:
        T, top_k = topk_ids0.shape
        flat_eid = topk_ids0.reshape(-1)
        flat_w = topk_weights0.reshape(-1).to(torch.float32)
        flat_tok = torch.arange(T, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k)
        flat_x = x0.unsqueeze(1).expand(T, top_k, self.hidden).reshape(-1, self.hidden)
        is_hot = flat_eid < self.num_hot
        hot_idx = torch.nonzero(is_hot, as_tuple=False).squeeze(-1)
        cold_idx = torch.nonzero(~is_hot, as_tuple=False).squeeze(-1)
        out = torch.zeros_like(x0)

        if hot_idx.numel() > 0:
            y_hot = self._run_hot_tp2(
                flat_x[hot_idx].contiguous(),
                flat_eid[hot_idx].to(torch.int32).unsqueeze(1).contiguous(),
                flat_w[hot_idx].unsqueeze(1).contiguous(),
                sync=True,
            )
            out.index_add_(0, flat_tok[hot_idx], y_hot)

        if cold_idx.numel() > 0:
            assert self.cold_bank_ref is not None
            cb = self.cold_bank_ref
            y_cold = _run_marlin_expert_subset(
                flat_x[cold_idx].contiguous(),
                cb.w1_q, cb.w1_s, cb.w2_q, cb.w2_s,
                (flat_eid[cold_idx] - self.num_hot).to(torch.int32).unsqueeze(1).contiguous(),
                flat_w[cold_idx].unsqueeze(1).contiguous(),
                self.workspaces[0], self.num_cold,
            )
            out.index_add_(0, flat_tok[cold_idx], y_cold)

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        return out

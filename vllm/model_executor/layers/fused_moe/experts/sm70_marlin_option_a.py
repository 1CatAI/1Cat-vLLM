# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Option A Dual-Stream P2P expert borrowing with GPU LLEP for sm_70 Marlin MoE."""

from __future__ import annotations

import ctypes
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
)
from vllm.scalar_type import scalar_types

SM70_MPA_MAX_RANKS = 8
SM70_MPA_MAX_EXPERTS = 512
SM70_MPA_MAX_SLOTS = 8


class Sm70MarlinRoutePlanC(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("num_experts", ctypes.c_int32),
        ("num_foreign_slots", ctypes.c_int32),
        ("capacity_per_rank", ctypes.c_int32),
        ("min_spill_tokens", ctypes.c_int32),
        ("pad", ctypes.c_int32 * 3),
        ("expert_total_load", ctypes.c_int32 * SM70_MPA_MAX_EXPERTS),
        ("home_tokens", ctypes.c_int32 * SM70_MPA_MAX_EXPERTS),
        ("rank_total_load", ctypes.c_int32 * SM70_MPA_MAX_RANKS),
        ("foreign_used", ctypes.c_int32 * SM70_MPA_MAX_RANKS),
        ("foreign_expert_id", (ctypes.c_int32 * SM70_MPA_MAX_SLOTS) * SM70_MPA_MAX_RANKS),
        ("foreign_src_rank", (ctypes.c_int32 * SM70_MPA_MAX_SLOTS) * SM70_MPA_MAX_RANKS),
        ("foreign_token_offset", (ctypes.c_int32 * SM70_MPA_MAX_SLOTS) * SM70_MPA_MAX_RANKS),
        ("foreign_token_count", (ctypes.c_int32 * SM70_MPA_MAX_SLOTS) * SM70_MPA_MAX_RANKS),
        ("foreign_relay_parent", (ctypes.c_int32 * SM70_MPA_MAX_SLOTS) * SM70_MPA_MAX_RANKS),
    ]


class Sm70MarlinTopologyConfigC(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("max_relay_hops", ctypes.c_int32),
        ("neighbor_mask", ctypes.c_uint8 * SM70_MPA_MAX_RANKS),
    ]

    @classmethod
    def full_mesh(cls, world_size: int, max_relay_hops: int = 1) -> "Sm70MarlinTopologyConfigC":
        cfg = cls(world_size=world_size, max_relay_hops=max_relay_hops)
        for r in range(world_size):
            cfg.neighbor_mask[r] = (((1 << world_size) - 1) ^ (1 << r)) & 0xFF
        return cfg


def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(t.data_ptr()))


def _sh(stream=None) -> int:
    return int(stream.cuda_stream) if stream is not None else 0


def _chk(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed with CUDA error {rc}")


class Sm70MarlinP2PNative:
    """ctypes wrapper for sm70_marlin_p2p_borrowing.cu kernels."""

    def __init__(self, lib_path: Path | str) -> None:
        lib = ctypes.CDLL(str(lib_path))
        self._lib = lib

        lib.sm70_marlin_enable_p2p.argtypes = [ctypes.c_int32]
        lib.sm70_marlin_enable_p2p.restype = ctypes.c_int32

        lib.sm70_marlin_exchange_counts_p2p.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint64,
        ]
        lib.sm70_marlin_exchange_counts_p2p.restype = ctypes.c_int32

        lib.sm70_marlin_llep_plan.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(Sm70MarlinTopologyConfigC), ctypes.c_void_p, ctypes.c_uint64,
        ]
        lib.sm70_marlin_llep_plan.restype = ctypes.c_int32

        lib.sm70_marlin_prepare_shared_slot_bank.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64,
        ]
        lib.sm70_marlin_prepare_shared_slot_bank.restype = ctypes.c_int32

        lib.sm70_marlin_push_expert_p2p.argtypes = [
            ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
        ]
        lib.sm70_marlin_push_expert_p2p.restype = ctypes.c_int32

        lib.sm70_marlin_wait_foreign_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64,
        ]
        lib.sm70_marlin_wait_foreign_slot.restype = ctypes.c_int32

    def enable_p2p(self, world_size: int) -> None:
        _chk(self._lib.sm70_marlin_enable_p2p(world_size), "sm70_marlin_enable_p2p")

    def exchange_counts_p2p(
        self, my_rank: int, world_size: int, num_experts: int,
        local_counts: torch.Tensor, peer_tables: torch.Tensor, peer_flags: torch.Tensor,
        epoch: int, stream=None,
    ) -> None:
        _chk(self._lib.sm70_marlin_exchange_counts_p2p(
            my_rank, world_size, num_experts,
            _ptr(local_counts), _ptr(peer_tables), _ptr(peer_flags), epoch, _sh(stream),
        ), "sm70_marlin_exchange_counts_p2p")

    def llep_plan(
        self, world_size: int, num_experts: int, num_slots: int, min_spill: int, cap_factor: float,
        local_table: torch.Tensor, local_flags: torch.Tensor, epoch: int,
        topo_c: Sm70MarlinTopologyConfigC, plan_buf: torch.Tensor, stream=None,
    ) -> None:
        _chk(self._lib.sm70_marlin_llep_plan(
            world_size, num_experts, num_slots, min_spill, cap_factor,
            _ptr(local_table), _ptr(local_flags), epoch,
            ctypes.byref(topo_c), _ptr(plan_buf), _sh(stream),
        ), "sm70_marlin_llep_plan")

    def prepare_shared_slot_bank(
        self, ready_flags: torch.Tensor, tile_counters: torch.Tensor,
        num_slots: int, prev_epoch: int, stream=None,
    ) -> None:
        _chk(self._lib.sm70_marlin_prepare_shared_slot_bank(
            _ptr(ready_flags), _ptr(tile_counters), num_slots, prev_epoch, _sh(stream),
        ), "sm70_marlin_prepare_shared_slot_bank")

    def push_expert_p2p(
        self, my_rank: int, plan_buf: torch.Tensor,
        lw1q: torch.Tensor, lw1s: torch.Tensor, lw2q: torch.Tensor, lw2s: torch.Tensor,
        pw1q: torch.Tensor, pw1s: torch.Tensor, pw2q: torch.Tensor, pw2s: torch.Tensor,
        pflags: torch.Tensor, experts_per_rank: int,
        w1qb: int, w1sb: int, w2qb: int, w2sb: int,
        epoch: int, grid_blocks: int = 32, stream=None,
    ) -> None:
        _chk(self._lib.sm70_marlin_push_expert_p2p(
            my_rank, _ptr(plan_buf),
            _ptr(lw1q), _ptr(lw1s), _ptr(lw2q), _ptr(lw2s),
            _ptr(pw1q), _ptr(pw1s), _ptr(pw2q), _ptr(pw2s),
            _ptr(pflags), experts_per_rank, w1qb, w1sb, w2qb, w2sb, epoch, grid_blocks, _sh(stream),
        ), "sm70_marlin_push_expert_p2p")

    def wait_foreign_slot(
        self, flags: torch.Tensor, plan_buf: torch.Tensor, my_rank: int, epoch: int, stream=None,
    ) -> None:
        _chk(self._lib.sm70_marlin_wait_foreign_slot(
            _ptr(flags), _ptr(plan_buf), my_rank, epoch, _sh(stream),
        ), "sm70_marlin_wait_foreign_slot")


def load_sm70_marlin_p2p_native(lib_path: Path | str | None = None) -> Sm70MarlinP2PNative:
    candidates: list[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_p = os.environ.get("SM70_MARLIN_P2P_LIB")
    if env_p:
        candidates.append(Path(env_p))
    for mod_name in ("vllm._moe_C", "vllm._C"):
        try:
            ext_mod = __import__(mod_name, fromlist=["__file__"])
            if getattr(ext_mod, "__file__", None):
                c_lib = Path(ext_mod.__file__)
                lib_probe = ctypes.CDLL(str(c_lib))
                if hasattr(lib_probe, "sm70_marlin_push_expert_p2p"):
                    return Sm70MarlinP2PNative(c_lib)
        except Exception:
            pass
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "libsm70_marlin_p2p.so",
        Path(tempfile.gettempdir()) / "libsm70_marlin_p2p.so",
    ])
    for p in candidates:
        if p.is_file():
            return Sm70MarlinP2PNative(p)
    raise FileNotFoundError(
        "sm70_marlin_p2p_borrowing symbols not found in vllm._moe_C, vllm._C, or SM70_MARLIN_P2P_LIB."
    )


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
    def w1_q_bytes_per_expert(self) -> int:
        return int(self.w1_q[0].numel() * self.w1_q.element_size())

    @property
    def w1_s_bytes_per_expert(self) -> int:
        return int(self.w1_s[0].numel() * self.w1_s.element_size())

    @property
    def w2_q_bytes_per_expert(self) -> int:
        return int(self.w2_q[0].numel() * self.w2_q.element_size())

    @property
    def w2_s_bytes_per_expert(self) -> int:
        return int(self.w2_s[0].numel() * self.w2_s.element_size())

    @property
    def bytes_per_expert(self) -> int:
        return (
            self.w1_q_bytes_per_expert
            + self.w1_s_bytes_per_expert
            + self.w2_q_bytes_per_expert
            + self.w2_s_bytes_per_expert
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
    """Double-buffered fixed-address P2P pool storing 4-tensor Marlin uint4b8 experts."""

    def __init__(
        self,
        device_id: int,
        num_slots: int,
        hidden: int,
        intermediate: int,
        group_size: int = 128,
        num_banks: int = 2,
        native: Optional[Sm70MarlinP2PNative] = None,
    ) -> None:
        assert num_banks >= 2
        assert 1 <= num_slots <= SM70_MPA_MAX_SLOTS
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.num_slots = num_slots
        self.num_banks = num_banks
        self.hidden = hidden
        self.intermediate = intermediate
        self.group_size = group_size
        self.native = native

        self.w1_q_banks = [torch.empty((num_slots, hidden // 16, 4 * intermediate), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.w1_s_banks = [torch.empty((num_slots, hidden // group_size, 2 * intermediate), dtype=torch.float16, device=self.device) for _ in range(num_banks)]
        self.w2_q_banks = [torch.empty((num_slots, intermediate // 16, 2 * hidden), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.w2_s_banks = [torch.empty((num_slots, intermediate // group_size, hidden), dtype=torch.float16, device=self.device) for _ in range(num_banks)]
        self.ready_flags_banks = [torch.zeros((num_slots,), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.tile_counters_banks = [torch.zeros((1 + SM70_MPA_MAX_SLOTS,), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.last_epoch_per_bank: Dict[int, int] = {b: 0 for b in range(num_banks)}

    def bank_index(self, layer_id: int) -> int:
        return layer_id % self.num_banks

    def acquire_bank(self, layer_id: int, step_epoch: int, stream=None) -> int:
        b = self.bank_index(layer_id)
        prev = self.last_epoch_per_bank[b]
        if self.native is not None and prev > 0:
            self.native.prepare_shared_slot_bank(
                self.ready_flags_banks[b], self.tile_counters_banks[b], self.num_slots, prev, stream=stream
            )
        self.last_epoch_per_bank[b] = step_epoch
        return b

    def memory_footprint_bytes(self) -> int:
        total = 0
        for b in range(self.num_banks):
            for t in (
                self.w1_q_banks[b], self.w1_s_banks[b],
                self.w2_q_banks[b], self.w2_s_banks[b],
                self.ready_flags_banks[b], self.tile_counters_banks[b],
            ):
                total += int(t.numel() * t.element_size())
        return total


def run_marlin_expert_subset(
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


class MarlinOptionAMegaMoELayer:
    """Multi-GPU Option A Dual-Stream P2P weight borrowing for sm_70 fused_marlin_moe."""

    def __init__(
        self,
        native: Sm70MarlinP2PNative,
        rank_banks: List[MarlinExpertBank],
        pools: List[MarlinSharedForeignSlotPool],
        *,
        min_spill_tokens: int = 128,
        capacity_factor: float = 1.05,
        topo_c: Optional[Sm70MarlinTopologyConfigC] = None,
    ) -> None:
        self.native = native
        self.world_size = len(rank_banks)
        self.rank_banks = rank_banks
        self.pools = pools
        self.experts_per_rank = rank_banks[0].num_experts
        self.num_experts = self.world_size * self.experts_per_rank
        self.hidden = rank_banks[0].hidden
        self.intermediate = rank_banks[0].intermediate
        self.min_spill_tokens = min_spill_tokens
        self.capacity_factor = capacity_factor
        self.topo_c = topo_c if topo_c is not None else Sm70MarlinTopologyConfigC.full_mesh(self.world_size)

        self.count_tables = [torch.zeros((self.world_size, self.num_experts), dtype=torch.int32, device=f"cuda:{r}") for r in range(self.world_size)]
        self.count_flags = [torch.zeros((self.world_size,), dtype=torch.int32, device=f"cuda:{r}") for r in range(self.world_size)]
        self.table_ptrs = [torch.tensor([t.data_ptr() for t in self.count_tables], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)]
        self.flag_ptrs = [torch.tensor([f.data_ptr() for f in self.count_flags], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)]
        self.plan_bufs = [torch.zeros((ctypes.sizeof(Sm70MarlinRoutePlanC),), dtype=torch.uint8, device=f"cuda:{r}") for r in range(self.world_size)]
        self.comp_streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(self.world_size)]
        self.copy_streams = [torch.cuda.Stream(device=f"cuda:{r}", priority=-1) for r in range(self.world_size)]
        self.workspaces = [marlin_make_workspace_new(torch.device(f"cuda:{r}"), 4) for r in range(self.world_size)]

        self.bank_peer_ptrs = []
        for b in range(pools[0].num_banks):
            w1q_p = [pools[r].w1_q_banks[b] for r in range(self.world_size)]
            w1s_p = [pools[r].w1_s_banks[b] for r in range(self.world_size)]
            w2q_p = [pools[r].w2_q_banks[b] for r in range(self.world_size)]
            w2s_p = [pools[r].w2_s_banks[b] for r in range(self.world_size)]
            fl_p = [pools[r].ready_flags_banks[b] for r in range(self.world_size)]
            self.bank_peer_ptrs.append({
                "w1_q": [torch.tensor([t.data_ptr() for t in w1q_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w1_s": [torch.tensor([t.data_ptr() for t in w1s_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w2_q": [torch.tensor([t.data_ptr() for t in w2q_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w2_s": [torch.tensor([t.data_ptr() for t in w2s_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "flags": [torch.tensor([t.data_ptr() for t in fl_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
            })
        self._epoch = 0
        self._bank_last_epoch = [0] * pools[0].num_banks

    def next_epoch(self) -> int:
        self._epoch += 1
        return self._epoch

    def forward_static_unbalanced(
        self, xs: List[torch.Tensor], topk_ids_list: List[torch.Tensor], topk_weights_list: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        world, epr = self.world_size, self.experts_per_rank
        outs = [torch.zeros_like(xs[r]) for r in range(world)]
        flat_x, flat_eid, flat_w, flat_r, flat_t = [], [], [], [], []
        for r in range(world):
            t_r, top_k = topk_ids_list[r].shape
            flat_x.append(xs[r].unsqueeze(1).expand(t_r, top_k, self.hidden).reshape(-1, self.hidden).to("cuda:0"))
            flat_eid.append(topk_ids_list[r].reshape(-1).to("cuda:0"))
            flat_w.append(topk_weights_list[r].reshape(-1).to("cuda:0"))
            flat_r.append(torch.full((t_r * top_k,), r, dtype=torch.int64, device="cuda:0"))
            flat_t.append(torch.arange(t_r, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k))
        all_x, all_eid, all_w, all_r, all_t = (
            torch.cat(flat_x, 0), torch.cat(flat_eid, 0), torch.cat(flat_w, 0),
            torch.cat(flat_r, 0), torch.cat(flat_t, 0),
        )
        rank_res = []
        for owner in range(world):
            lo, hi = owner * epr, (owner + 1) * epr
            m = (all_eid >= lo) & (all_eid < hi)
            if not bool(m.any()):
                rank_res.append((None, None, None))
                continue
            b = self.rank_banks[owner]
            with torch.cuda.device(owner):
                yo = run_marlin_expert_subset(
                    all_x[m].to(f"cuda:{owner}").contiguous(),
                    b.w1_q, b.w1_s, b.w2_q, b.w2_s,
                    (all_eid[m] - lo).to(torch.int32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                    all_w[m].to(torch.float32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                    self.workspaces[owner], epr,
                )
            rank_res.append((yo, all_r[m], all_t[m]))
        for r in range(world):
            torch.cuda.synchronize(r)
        for yo, ri, ti in rank_res:
            if yo is None:
                continue
            yc = yo.to("cuda:0")
            for dst in range(world):
                md = ri == dst
                if bool(md.any()):
                    outs[dst].index_add_(0, ti[md].to(f"cuda:{dst}"), yc[md].to(f"cuda:{dst}"))
        for r in range(world):
            torch.cuda.synchronize(r)
        return outs

    def prepare_dispatch_metadata(
        self, xs: List[torch.Tensor], topk_ids_list: List[torch.Tensor], topk_weights_list: List[torch.Tensor],
        layer_id: int = 0,
    ) -> dict:
        epoch = self.next_epoch()
        world, epr = self.world_size, self.experts_per_rank
        num_slots = min(self.pools[0].num_slots, SM70_MPA_MAX_SLOTS)

        lc_list = []
        for r in range(world):
            with torch.cuda.device(r):
                cur = torch.cuda.current_stream(r)
                lc = torch.bincount(topk_ids_list[r].reshape(-1).to(torch.int64), minlength=self.num_experts).to(torch.int32)
                self.comp_streams[r].wait_stream(cur)
                lc.record_stream(self.comp_streams[r])
                lc_list.append(lc)
                self.native.exchange_counts_p2p(
                    r, world, self.num_experts, lc, self.table_ptrs[r], self.flag_ptrs[r], epoch,
                    stream=self.comp_streams[r],
                )
        for r in range(world):
            with torch.cuda.device(r):
                self.native.llep_plan(
                    world, self.num_experts, num_slots, self.min_spill_tokens, self.capacity_factor,
                    self.count_tables[r], self.count_flags[r], epoch, self.topo_c, self.plan_bufs[r],
                    stream=self.comp_streams[r],
                )
        for r in range(world):
            self.comp_streams[r].synchronize()

        plan = Sm70MarlinRoutePlanC.from_buffer_copy(self.plan_bufs[0].cpu().numpy().tobytes())
        bank_idx = self.pools[0].bank_index(layer_id)

        spill_map: Dict[int, List[Tuple[int, int, int, int]]] = {}
        for h in range(world):
            for s in range(plan.foreign_used[h]):
                spill_map.setdefault(int(plan.foreign_expert_id[h][s]), []).append(
                    (h, s, int(plan.foreign_token_offset[h][s]), int(plan.foreign_token_count[h][s]))
                )

        flat_x, flat_eid, flat_w, flat_r, flat_t = [], [], [], [], []
        for r in range(world):
            t_r, top_k = topk_ids_list[r].shape
            flat_x.append(xs[r].unsqueeze(1).expand(t_r, top_k, self.hidden).reshape(-1, self.hidden).to("cuda:0"))
            flat_eid.append(topk_ids_list[r].reshape(-1).to("cuda:0"))
            flat_w.append(topk_weights_list[r].reshape(-1).to("cuda:0"))
            flat_r.append(torch.full((t_r * top_k,), r, dtype=torch.int64, device="cuda:0"))
            flat_t.append(torch.arange(t_r, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k))
        all_x, all_eid, all_w, all_r, all_t = (
            torch.cat(flat_x, 0), torch.cat(flat_eid, 0), torch.cat(flat_w, 0),
            torch.cat(flat_r, 0), torch.cat(flat_t, 0),
        )
        sort_idx = torch.argsort(all_eid, stable=True)
        counts_e = torch.bincount(all_eid[sort_idx].to(torch.int64), minlength=self.num_experts).tolist()
        offsets_e = [0]
        for c in counts_e[:-1]:
            offsets_e.append(offsets_e[-1] + c)

        nat_sl, nat_eid, for_sl, for_slot = ([[] for _ in range(world)] for _ in range(4))
        for e in range(self.num_experts):
            cnt = counts_e[e]
            if cnt == 0:
                continue
            base = offsets_e[e]
            keep = min(cnt, int(plan.home_tokens[e]))
            owner = e // epr
            if keep > 0:
                nat_sl[owner].append(sort_idx[base : base + keep])
                nat_eid[owner].append(torch.full((keep,), e - owner * epr, dtype=torch.int32, device="cuda:0"))
            cursor = keep
            for helper, slot_idx, _off, f_cnt in spill_map.get(e, []):
                take = min(cnt - cursor, f_cnt)
                if take <= 0:
                    continue
                for_sl[helper].append(sort_idx[base + cursor : base + cursor + take])
                for_slot[helper].append(torch.full((take,), slot_idx, dtype=torch.int32, device="cuda:0"))
                cursor += take

        per_rank = []
        for r in range(world):
            dev = f"cuda:{r}"
            if nat_sl[r]:
                idx_n = torch.cat(nat_sl[r])
                d_n = (all_x[idx_n].to(dev).contiguous(), torch.cat(nat_eid[r]).unsqueeze(1).to(dev).contiguous(),
                       all_w[idx_n].to(torch.float32).unsqueeze(1).to(dev).contiguous(), all_r[idx_n], all_t[idx_n])
            else:
                d_n = (torch.empty((0, self.hidden), dtype=xs[r].dtype, device=dev),
                       torch.empty((0, 1), dtype=torch.int32, device=dev),
                       torch.empty((0, 1), dtype=torch.float32, device=dev),
                       torch.empty((0,), dtype=torch.int64, device="cuda:0"),
                       torch.empty((0,), dtype=torch.int64, device="cuda:0"))
            if for_sl[r]:
                idx_f = torch.cat(for_sl[r])
                d_f = (all_x[idx_f].to(dev).contiguous(), torch.cat(for_slot[r]).unsqueeze(1).to(dev).contiguous(),
                       all_w[idx_f].to(torch.float32).unsqueeze(1).to(dev).contiguous(), all_r[idx_f], all_t[idx_f])
            else:
                d_f = (torch.empty((0, self.hidden), dtype=xs[r].dtype, device=dev),
                       torch.empty((0, 1), dtype=torch.int32, device=dev),
                       torch.empty((0, 1), dtype=torch.float32, device=dev),
                       torch.empty((0,), dtype=torch.int64, device="cuda:0"),
                       torch.empty((0,), dtype=torch.int64, device="cuda:0"))
            per_rank.append({
                "x_nat": d_n[0], "eid_nat": d_n[1], "w_nat": d_n[2], "r_nat": d_n[3], "t_nat": d_n[4],
                "x_for": d_f[0], "slot_for": d_f[1], "w_for": d_f[2], "r_for": d_f[3], "t_for": d_f[4],
            })
        for r in range(world):
            torch.cuda.synchronize(r)
        return {
            "epoch": epoch,
            "layer_id": layer_id,
            "bank_idx": bank_idx,
            "plan": plan,
            "per_rank": per_rank,
            "T_list": [int(x.shape[0]) for x in xs],
        }

    def execute_option_a_compute(
        self, prepared: dict, epoch_override: Optional[int] = None, include_combine: bool = True
    ) -> List[torch.Tensor]:
        world, epr = self.world_size, self.experts_per_rank
        bank_idx = prepared["bank_idx"]
        if epoch_override is not None:
            epoch = int(epoch_override)
            if epoch <= self._bank_last_epoch[bank_idx]:
                raise ValueError(
                    f"Non-monotonic epoch {epoch} <= bank {bank_idx} epoch {self._bank_last_epoch[bank_idx]}"
                )
            self._epoch = max(self._epoch, epoch)
        else:
            epoch = int(prepared["epoch"])
            if epoch <= self._bank_last_epoch[bank_idx]:
                epoch = self.next_epoch()
        self._bank_last_epoch[bank_idx] = epoch

        ptrs = self.bank_peer_ptrs[bank_idx]
        num_slots = self.pools[0].num_slots

        for r in range(world):
            with torch.cuda.device(r):
                cur = torch.cuda.current_stream(r)
                self.copy_streams[r].wait_stream(cur)
                self.comp_streams[r].wait_stream(cur)

        for r in range(world):
            b = self.rank_banks[r]
            with torch.cuda.device(r):
                self.native.push_expert_p2p(
                    r, self.plan_bufs[r], b.w1_q, b.w1_s, b.w2_q, b.w2_s,
                    ptrs["w1_q"][r], ptrs["w1_s"][r], ptrs["w2_q"][r], ptrs["w2_s"][r],
                    ptrs["flags"][r], epr,
                    b.w1_q_bytes_per_expert, b.w1_s_bytes_per_expert,
                    b.w2_q_bytes_per_expert, b.w2_s_bytes_per_expert,
                    epoch, stream=self.copy_streams[r],
                )

        y_nat_list: List[torch.Tensor] = []
        for r in range(world):
            pr, b = prepared["per_rank"][r], self.rank_banks[r]
            with torch.cuda.device(r):
                with torch.cuda.stream(self.comp_streams[r]):
                    y_nat_list.append(run_marlin_expert_subset(
                        pr["x_nat"], b.w1_q, b.w1_s, b.w2_q, b.w2_s,
                        pr["eid_nat"], pr["w_nat"], self.workspaces[r], epr,
                    ))

        y_for_list: List[torch.Tensor] = []
        for r in range(world):
            pr, pool = prepared["per_rank"][r], self.pools[r]
            with torch.cuda.device(r):
                with torch.cuda.stream(self.comp_streams[r]):
                    if pr["x_for"].shape[0] > 0:
                        self.native.wait_foreign_slot(
                            pool.ready_flags_banks[bank_idx], self.plan_bufs[r], r, epoch,
                            stream=self.comp_streams[r],
                        )
                        y_for_list.append(run_marlin_expert_subset(
                            pr["x_for"],
                            pool.w1_q_banks[bank_idx], pool.w1_s_banks[bank_idx],
                            pool.w2_q_banks[bank_idx], pool.w2_s_banks[bank_idx],
                            pr["slot_for"], pr["w_for"], self.workspaces[r], num_slots,
                        ))
                    else:
                        y_for_list.append(torch.empty((0, self.hidden), dtype=pr["x_nat"].dtype, device=f"cuda:{r}"))

        for r in range(world):
            self.comp_streams[r].synchronize()
            self.copy_streams[r].synchronize()
        if not include_combine:
            return y_nat_list + y_for_list

        outs = [torch.zeros((prepared["T_list"][r], self.hidden), dtype=y_nat_list[r].dtype, device=f"cuda:{r}") for r in range(world)]
        for src in range(world):
            pr = prepared["per_rank"][src]
            for yp, ri, ti in ((y_nat_list[src], pr["r_nat"], pr["t_nat"]), (y_for_list[src], pr["r_for"], pr["t_for"])):
                if yp.shape[0] == 0:
                    continue
                yc = yp.to("cuda:0")
                for dst in range(world):
                    m = ri == dst
                    if bool(m.any()):
                        outs[dst].index_add_(0, ti[m].to(f"cuda:{dst}"), yc[m].to(f"cuda:{dst}"))
        for r in range(world):
            torch.cuda.synchronize(r)
        return outs

    def forward_option_a(
        self, xs: List[torch.Tensor], topk_ids_list: List[torch.Tensor], topk_weights_list: List[torch.Tensor],
        layer_id: int = 0,
    ) -> Tuple[List[torch.Tensor], Sm70MarlinRoutePlanC]:
        prepared = self.prepare_dispatch_metadata(xs, topk_ids_list, topk_weights_list, layer_id=layer_id)
        return self.execute_option_a_compute(prepared), prepared["plan"]

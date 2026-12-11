# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from vllm.models.qwen4_exp.nvidia.ops.host_kv import HostQSAKV
from vllm.models.qwen4_exp.nvidia.ops.sm70_dcp2 import Sm70Dcp2Runtime
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
from vllm.platforms import current_platform

HEADS = (4, 6, 8, 12)
DTYPES = (torch.int8, torch.uint8, torch.float16)
PAGE, BLOCKS, DIM, ROWS = 32, 4, 256, 57


class _Owner(SimpleNamespace):
    def _windowed_rows(self, *args, **kwargs):
        self.windows += 1
        Qwen4ExpQSAAttention._windowed_rows(self, *args, **kwargs)


@pytest.fixture(scope="module")
def ops():
    if not torch.cuda.is_available() or not current_platform.is_device_capability(70):
        pytest.skip("requires V100")
    importlib.import_module("vllm._sm70_qsa_device_C")
    return torch.ops.vllm_sm70_qsa_device


def inputs(heads, dtype, rank):
    gen = torch.Generator().manual_seed(44 + rank)
    qgen = torch.Generator().manual_seed(7)
    q = torch.randn((ROWS, heads, DIM), generator=qgen).half()
    gate = torch.randn(q.shape, generator=qgen).half()
    shape = (BLOCKS, 2, PAGE, 1, DIM)
    if dtype == torch.float16:
        stored = torch.randn(shape, generator=gen).half() * 0.35
        scales = torch.ones((1, 2))
        plain = stored.float()
    else:
        scales = torch.rand((BLOCKS * PAGE, 2), generator=gen) * 0.02 + 0.01
        if dtype == torch.int8:
            stored = torch.randint(-16, 17, shape, generator=gen, dtype=torch.int8)
            decoded = stored.float()
        else:
            stored = (
                (torch.randn(shape, generator=gen) * 12)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            decoded = stored.view(torch.float8_e4m3fn).float()
        plain = (
            (decoded * scales.reshape(BLOCKS, PAGE, 2).transpose(1, 2)[..., None, None])
            .half()
            .float()
        )
    table = torch.tensor([[3, 0, 2, 1], [2, 1, 0, 3]], dtype=torch.int32)
    requests = (torch.arange(ROWS) % 2).int()
    lengths = torch.tensor([128, 103], dtype=torch.int32)
    indices = torch.randperm(BLOCKS * PAGE, generator=gen).int().repeat(ROWS, 1)
    indices[:, -1] = -1
    indices = torch.nn.functional.pad(indices, (0, 1), value=-1)
    positions = torch.arange(ROWS) + 62 - rank * 17
    indices[0] = -1
    positions[1] = -1 if rank == 0 else 100
    slot = indices.clamp_min(0).long()
    logical = plain[table[requests.long()]].transpose(1, 2)
    # [row, K/V, logical token, dim]
    logical = logical.reshape(ROWS, 2, BLOCKS * PAGE, DIM)
    gather = slot[:, None, :, None].expand(-1, 2, -1, DIM)
    key, value = logical.gather(2, gather).unbind(1)
    valid = (indices >= 0) & (indices <= positions[:, None])
    valid &= indices < lengths[requests.long(), None]
    scores = ((q.float() @ key.transpose(1, 2)) / 16).masked_fill(
        ~valid[:, None, :], -torch.inf
    )
    expected = scores.softmax(-1).nan_to_num() @ value
    lse = scores.logsumexp(-1) / torch.log(torch.tensor(2.0))
    return (
        (q, stored, scales, indices, table, requests, positions, lengths),
        gate,
        expected,
        lse,
    )


def check_attention(out, lse, expected, expected_lse):
    torch.testing.assert_close(out.cpu().float(), expected, atol=0.002, rtol=0.015)
    torch.testing.assert_close(lse.cpu(), expected_lse, atol=0.005, rtol=0.001)


def merge_ref(outputs, lses):
    lses = torch.stack(lses)
    # softmax is natural-base, so reweight using base-2 LSE.
    weights = (lses * torch.log(torch.tensor(2.0))).softmax(0).nan_to_num()
    return (torch.stack(outputs) * weights[..., None]).sum(0)


def _check_local_readers(ops, dcp, heads, dtype, rank, device):
    native = {}
    gathered_heads = dcp * heads
    data, _, expected, expected_lse = inputs(gathered_heads, dtype, rank)
    q, history, scales, indices, table, requests, positions, lengths = [
        item.to(device) for item in data
    ]
    out = torch.empty(q.shape, dtype=torch.float32, device=device)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=device)
    state = HostQSAKV(BLOCKS, PAGE, DIM, device, dtype=dtype, width=indices.shape[1])
    assert state.host is not None
    state.host.copy_(data[1])
    state.host_scales.copy_(data[2])
    owner = _Owner(
        host_kv=state,
        host_kv_decode_rows=48,
        host_kv_is_draft=False,
        qsa_dcp_sharded=dcp == 2,
        windows=0,
    )

    def record(path, out, lse, expected, expected_lse):
        check_attention(out, lse, expected, expected_lse)
        native[path] = (out.clone(), lse.clone())

    for path, pages in (("staged", BLOCKS), ("windowed", 1)):
        capacity = pages * PAGE * history.element_size()
        metadata = SimpleNamespace()
        owner.host_kv_prefill_stage_tokens = capacity
        Qwen4ExpQSAAttention._host_kv_forward_local(
            owner,
            q,
            indices,
            table,
            requests,
            positions,
            lengths,
            out,
            None,
            metadata=metadata,
            lse=lse,
        )
        assert metadata._qsa_stage_plans
        assert bool(owner.windows) == (path == "windowed")
        record(path, out, lse, expected, expected_lse)
    args = (
        q,
        state.history,
        state.scales,
        indices,
        table,
        requests,
        positions,
        lengths,
    )
    splits = (indices.shape[1] + 63) // 64
    partial = torch.empty((ROWS, gathered_heads, splits, DIM), device=device)
    split_state = torch.empty((ROWS, gathered_heads, splits, 2), device=device)
    ops.run(*args, out, None, partial, split_state, lse)
    record("split", out, lse, expected, expected_lse)
    ops.run_tiled(q, history, *args[2:], out, None, partial, split_state, 32, 1, lse)
    record("tiled", out, lse, expected, expected_lse)

    # Alternate cold mapped-host slots with hot hits. The resolved slots
    # already include the request, length and causal checks of the resolver.
    plain_idx = indices.clamp_min(0).long()
    physical = table[requests.long()[:, None], plain_idx // PAGE].long()
    slots = physical * PAGE + plain_idx % PAGE
    valid = (indices >= 0) & (indices <= positions[:, None])
    valid &= indices < lengths[requests.long(), None]
    resolved = torch.where(valid, torch.where(slots % 2 == 0, slots, -1), -2).int()
    hot = history.transpose(1, 2).reshape(BLOCKS * PAGE, 2, DIM).contiguous()
    if dtype != torch.float16:
        for tiles in (1, 2):
            hot_splits = (indices.shape[1] + 64 * tiles - 1) // (64 * tiles)
            hot_partial = torch.empty(
                (ROWS, gathered_heads, hot_splits, DIM), device=device
            )
            hot_state = torch.empty(
                (ROWS, gathered_heads, hot_splits, 2), device=device
            )
            ops.run_hot_fp8(
                *args,
                out,
                None,
                hot_partial,
                hot_state,
                hot,
                resolved,
                scales,
                tiles,
                None,
                None,
                lse,
            )
            record(f"hot_{tiles}", out, lse, expected, expected_lse)
            ops.run_hot_fp8_partial(
                *args,
                out,
                hot_partial,
                hot_state,
                hot,
                resolved,
                scales,
                tiles,
                None,
                None,
            )
            # Check the layout consumed by the fused DCP2 merge, including
            # row stride when H24 dispatches four groups.
            split_lse = hot_state[..., 0] + hot_state[..., 1].log2()
            ln2 = torch.log(torch.tensor(2.0))
            merged_lse = (split_lse * ln2).logsumexp(-1) / ln2
            weights = (split_lse * ln2).softmax(-1).nan_to_num()
            denom = hot_state[..., 1, None]
            split_out = torch.where(denom > 0, hot_partial / denom, 0)
            merged_out = (split_out * weights[..., None]).sum(-2)
            check_attention(merged_out, merged_lse, expected, expected_lse)
            native[f"fused_{tiles}"] = (hot_partial, hot_state)
    if dtype == torch.uint8:
        hot = hot.view(torch.float8_e4m3fn)
    if dtype != torch.float16:
        hot = (hot.float() * scales[..., None]).half()
    ops.run_hot(
        *args,
        out,
        None,
        partial,
        split_state,
        hot,
        resolved,
        1,
        None,
        None,
        lse,
    )
    record("fp16_hot", out, lse, expected, expected_lse)
    return native


@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_host_history_dcp1(ops, heads, dtype):
    _check_local_readers(ops, 1, heads, dtype, 0, torch.device("cuda", 0))


@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_staged_prefill_warms_triton_decode_cache(ops, dtype):
    device = torch.device("cuda", 0)
    tokens = 2 * PAGE
    state = HostQSAKV(
        2,
        PAGE,
        DIM,
        device,
        dtype=dtype,
        width=tokens,
        hot_tokens=2 * tokens,
        direct_device=False,
        hot_fp8=dtype != torch.float16,
    )
    assert not state.device_history_hot
    assert state.host is not None
    state.host[0].fill_(1)
    state.host[1].fill_(2)
    state.host_scales[:PAGE].fill_(0.25)
    state.host_scales[PAGE:].fill_(0.5)
    owner = _Owner(
        host_kv=state,
        host_kv_decode_rows=48,
        host_kv_is_draft=False,
        qsa_dcp_sharded=False,
        host_kv_prefill_stage_tokens=tokens * state.history.element_size(),
        windows=0,
    )
    q = torch.zeros((ROWS, 4, DIM), dtype=torch.float16, device=device)
    indices = torch.arange(tokens, dtype=torch.int32, device=device).repeat(ROWS, 1)
    table = torch.tensor([[1, 0]], dtype=torch.int32, device=device)
    requests = torch.zeros(ROWS, dtype=torch.int32, device=device)
    positions = torch.full((ROWS,), tokens - 1, dtype=torch.int64, device=device)
    lengths = torch.tensor([tokens], dtype=torch.int32, device=device)

    Qwen4ExpQSAAttention._host_kv_forward_local(
        owner,
        q,
        indices,
        table,
        requests,
        positions,
        lengths,
        torch.empty_like(q),
        None,
        metadata=SimpleNamespace(),
    )
    before = state.stats
    resolved = state.resolve(indices[:1], table, requests[:1], positions[:1], lengths)
    assert (resolved >= 0).all()
    assert (state.stats - before).tolist() == [tokens, 0, 0]
    slots = resolved[0].long()
    assert (state.hot_values[slots[:PAGE]] == 2).all()
    assert (state.hot_values[slots[PAGE:]] == 1).all()
    if state.hot_fp8:
        assert (state.hot_scales[slots[:PAGE]] == 0.5).all()
        assert (state.hot_scales[slots[PAGE:]] == 0.25).all()


def _check_dcp2_exchange(ops, runtime, heads, dtype, rank, device, rows):
    gen = torch.Generator().manual_seed(29 + rank)
    raw = torch.randn((rows, heads * 512 + 512), generator=gen).half().to(device)
    positions = torch.arange(rows, dtype=torch.long, device=device) - 1
    lengths = torch.tensor([rows + 2, rows - 20], dtype=torch.int32, device=device)
    interleave = 4
    q = raw.new_empty((rows, heads, DIM))
    key = raw.new_empty((rows, 1, DIM))
    ref_key = torch.empty_like(key)
    theta = (
        torch.arange(rows, device=device)[:, None]
        * 0.02
        * torch.ones(1, 16, device=device)
    )
    cos_sin = torch.cat((theta.cos(), theta.sin()), dim=1)
    weight = torch.linspace(-0.3, 0.2, DIM, device=device).half()
    slots = torch.arange(rows, device=device)
    reference, candidate = [
        HostQSAKV(
            BLOCKS,
            PAGE,
            DIM,
            device,
            dtype=dtype,
            width=128,
            hot_tokens=64,
            hot_fp8=dtype != torch.float16,
        )
        for _ in range(2)
    ]
    ops.prep_write(
        raw,
        slots,
        cos_sin,
        weight,
        weight,
        1e-5,
        q,
        ref_key,
        slots,
        reference.history,
        reference.scales,
        reference.tags,
        reference.page_slots,
        reference.hot_values,
        reference.hot_scales if reference.hot_fp8 else None,
        reference.epoch,
    )
    q_cpu = q.cpu()
    rank_queries = [torch.empty_like(q_cpu) for _ in range(2)]
    dist.all_gather(rank_queries, q_cpu)
    expected_q = torch.cat(rank_queries, dim=1)

    for fused in (False, True, True, False):
        if fused:
            gq, lp, ll = runtime.prep_write_q(
                raw,
                slots,
                cos_sin,
                weight,
                weight,
                1e-5,
                key,
                slots,
                candidate,
                positions,
                lengths,
                interleave,
            )
        else:
            # Give rank 1 distinct queries to expose swapped rank slots.
            gq, lp, ll = runtime.q_prep(q + rank, positions, lengths, interleave)
        expected_q_exchange = expected_q.clone()
        if not fused:
            expected_q_exchange[:, heads:] += 1
        torch.testing.assert_close(gq.cpu(), expected_q_exchange, atol=0, rtol=0)
        for values, local, offset in ((positions + 1, lp, -1), (lengths, ll, 0)):
            values = values.clamp_min(0)
            expected = (values // (2 * interleave)) * interleave
            expected += (values % (2 * interleave) - rank * interleave).clamp(
                0, interleave
            )
            torch.testing.assert_close(local, expected + offset)
        if fused:
            torch.testing.assert_close(key, ref_key, atol=0, rtol=0)
            torch.testing.assert_close(candidate.host, reference.host, atol=0, rtol=0)
            if dtype != torch.float16:
                torch.testing.assert_close(
                    candidate.host_scales, reference.host_scales, atol=0, rtol=0
                )


@torch.inference_mode()
def _check_dcp2_bulk(runtime, heads, rank, device, rows):
    """FlashNext arbitrary-M bulk Q exchange + LSE-combine+gate over NVLink.

    FP16 partials are the production bulk layout; the Q and O-FP16 channels
    share one epoch counter exactly like a real staged prefill step. The FP32
    combine layout overlaps the same slot bytes, so it is never interleaved
    here (production never mixes the two on one runtime).
    """
    gen = torch.Generator().manual_seed(97 + rank)
    interleave = 4
    lengths = torch.tensor(
        [rows + 5, max(rows - 20, 1)], dtype=torch.int32, device=device
    )
    for call in range(3):
        q = (torch.randn((rows, heads, DIM), generator=gen) * 0.3).half().to(device)
        positions = torch.arange(rows, dtype=torch.int64, device=device) - 1
        gq, lp, ll = runtime.q_prep_any_m(q, positions, lengths, interleave)
        gathered = [torch.empty_like(q.cpu()) for _ in range(2)]
        dist.all_gather(gathered, q.cpu())
        torch.testing.assert_close(gq.cpu(), torch.cat(gathered, dim=1), atol=0, rtol=0)
        for values, local, offset in ((positions + 1, lp, -1), (lengths, ll, 0)):
            values = values.clamp_min(0)
            expected = (values // (2 * interleave)) * interleave
            expected += (values % (2 * interleave) - rank * interleave).clamp(
                0, interleave
            )
            torch.testing.assert_close(local, expected + offset)
        po = (
            (torch.randn((rows, 2 * heads, DIM), generator=gen) * 0.2).half().to(device)
        )
        pl = torch.randn((rows, 2 * heads), generator=gen).float().to(device)
        pl[0, call % (2 * heads)] = -float("inf")
        gate = (torch.randn((rows, heads, DIM), generator=gen) * 2).half().to(device)
        out = torch.empty_like(gate)
        runtime.combine_gate_any_m(po, pl, gate, out)
        po_all = [torch.empty(rows, 2 * heads, DIM) for _ in range(2)]
        pl_all = [torch.empty(rows, 2 * heads) for _ in range(2)]
        dist.all_gather(po_all, po.cpu().float())
        dist.all_gather(pl_all, pl.cpu())
        own = slice(rank * heads, (rank + 1) * heads)
        merged = merge_ref(
            [po_all[rank][:, own], po_all[1 - rank][:, own]],
            [pl_all[rank][:, own], pl_all[1 - rank][:, own]],
        )
        expected = (merged.half().float() * gate.cpu().float().sigmoid()).half()
        torch.testing.assert_close(out.cpu(), expected, atol=0.002, rtol=0.015)
        if rank == 0:
            print(f"DCP2 bulk H{heads} rows={rows} call={call}: exchange+combine")


@torch.inference_mode()
def _dcp2_worker(rank, rendezvous):
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    importlib.import_module("vllm._sm70_qsa_device_C")
    ops = torch.ops.vllm_sm70_qsa_device
    group = SimpleNamespace(
        world_size=2,
        rank_in_group=rank,
        cpu_group=dist.group.WORLD,
    )
    try:
        for heads in HEADS:
            with patch("vllm.distributed.get_dcp_group", return_value=group):
                runtime = Sm70Dcp2Runtime(device, heads)
            assert runtime.enabled, runtime.reason
            assert runtime.bulk_enabled == (heads <= 8), (heads, runtime.reason)
            for dtype in DTYPES:
                native = _check_local_readers(ops, 2, heads, dtype, rank, device)
                for rows in (1, ROWS, 64):
                    _check_dcp2_exchange(ops, runtime, heads, dtype, rank, device, rows)
                cases = [inputs(2 * heads, dtype, peer) for peer in range(2)]
                head_slice = slice(rank * heads, (rank + 1) * heads)
                gate_cpu = cases[0][1][:, head_slice]
                gate = gate_cpu.contiguous().to(device)
                expected = merge_ref(
                    [case[2][:, head_slice] for case in cases],
                    [case[3][:, head_slice] for case in cases],
                )
                expected = (expected.half().float() * gate_cpu.float().sigmoid()).half()
                out = torch.empty_like(gate)
                for path, (value, aux) in native.items():
                    if path.startswith("fused_"):
                        runtime.merge_combine_gate(
                            value, aux, value.shape[2], gate, out
                        )
                    else:
                        runtime.combine_gate(value, aux.contiguous(), gate, out)
                    torch.testing.assert_close(
                        out.cpu(), expected, atol=0.002, rtol=0.015
                    )
                if rank == 0:
                    print(f"DCP2 local H{heads} {dtype}: readers, Q exchange and merge")
            if runtime.bulk_enabled:
                for rows in (300, 4200):
                    _check_dcp2_bulk(runtime, heads, rank, device, rows)
            dist.barrier()
            CustomAllreduce.free_shared_buffer(
                runtime._pointers, group=dist.group.WORLD
            )
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_host_history_dcp2_nvlink(ops, tmp_path):
    if torch.cuda.device_count() < 2 or not all(
        torch.cuda.can_device_access_peer(rank, 1 - rank) for rank in range(2)
    ):
        pytest.skip("requires two P2P-capable V100s")
    torch.multiprocessing.spawn(
        _dcp2_worker,
        args=((tmp_path / "dcp2-rendezvous").as_uri(),),
        nprocs=2,
    )

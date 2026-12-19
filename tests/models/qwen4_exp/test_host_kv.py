# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops.host_kv import HostQSAKV

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
@pytest.mark.parametrize("rows", [1, 5])
def test_direct_resolve_protected_capacity_fallback_and_changed_graph(dtype, rows):
    device = torch.device("cuda:0")
    state = HostQSAKV(
        9, 256, 256, device, hot_tokens=16, rows=rows, width=2051, dtype=dtype
    )
    key = torch.randn(2304, 1, 256, device=device, dtype=torch.float16)
    value = torch.randn_like(key)
    state.write(key, value, torch.arange(2304, device=device))
    torch.accelerator.synchronize()
    cached = state.host[0, :, :16, 0].transpose(0, 1)
    if dtype == torch.uint8:
        cached = cached.view(torch.float8_e4m3fn).float()
        cached = (cached * state.host_scales[:16, :, None]).half()
    state.hot_values.copy_(cached)
    state.tags.view(-1).copy_(torch.arange(4, device=device))
    state.page_slots[:4] = torch.arange(4, device=device)
    before = state.hot_values.clone()
    state.staging.fill_(float("nan"))
    indices = torch.arange(2051, dtype=torch.int32, device=device).repeat(rows, 1)
    table = torch.arange(9, dtype=torch.int32, device=device).view(1, -1)
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    positions = torch.full((rows,), 2050, dtype=torch.int64, device=device)
    lengths = torch.full((1,), 2051, dtype=torch.int32, device=device)

    def run():
        state.resolve_hot(indices, table, requests, positions, lengths)

    def check():
        torch.accelerator.synchronize()
        valid = (indices >= 0) & (indices <= positions[:, None])
        expected = torch.where(valid, -1, -2)
        expected = torch.where(valid & (indices < 16), indices, expected)
        assert torch.equal(state.resolved[:rows], expected)
        assert torch.equal(state.hot_values, before)
        assert torch.isnan(state.staging).all()
        assert not (state.page_slots == -2).any()
        assert not (state.stamps == -1).any()
        hits, misses, contended = state.stats.tolist()
        assert hits > 0 and misses > 0 and contended > 0

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    indices[:, -3:] = torch.tensor([-1, 2047, 2050], device=device)
    positions.fill_(2047)
    for _ in range(3):
        graph.replay()
        check()
    state.staging.zero_()


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
@pytest.mark.parametrize("initial_hand", [2**31 - 16, -16])
def test_direct_resolve_probe_range_wrap_and_changed_graph(dtype, initial_hand):
    device = torch.device("cuda:0")
    state = HostQSAKV(2, 64, 256, device, hot_tokens=64, rows=5, width=16, dtype=dtype)
    key = torch.randn(128, 1, 256, device=device, dtype=torch.float16)
    state.write(key, -key, torch.arange(128, device=device))
    indices = torch.arange(80, dtype=torch.int32, device=device).view(5, 16)
    table = torch.arange(2, dtype=torch.int32, device=device).view(1, -1)
    requests = torch.zeros(5, dtype=torch.int32, device=device)
    positions = torch.full((5,), 127, dtype=torch.int64, device=device)
    lengths = torch.full((1,), 128, dtype=torch.int32, device=device)

    def run():
        state.tags.fill_(-1)
        state.page_slots.fill_(-1)
        state.stamps.zero_()
        state.hands.fill_(initial_hand)
        state.resolve_hot(indices, table, requests, positions, lengths)

    def check():
        torch.accelerator.synchronize()
        resolved = state.resolved[:5]
        hits = resolved >= 0
        assert hits.any() and (resolved == -1).any()
        assert not (state.page_slots == -2).any()
        assert not (state.stamps == -1).any()
        probe_count = (state.hands.item() - initial_hand) % 2**32
        assert probe_count > 0 and probe_count % 16 == 0
        tokens = indices.cpu().long()
        codes = state.host.view(128 // 64, 2, 64, 256)[tokens // 64, :, tokens % 64]
        if dtype == torch.uint8:
            expected = (
                codes.view(torch.float8_e4m3fn).float()
                * state.host_scales[tokens, :, None]
            ).half()
        else:
            expected = codes
        actual = state.hot_values[resolved.clamp_min(0).long()].cpu()
        assert torch.equal(actual[hits.cpu()], expected[hits.cpu()])
        pages = state.tags.view(-1)
        live = pages >= 0
        assert torch.equal(
            state.page_slots[pages[live].long()],
            torch.arange(pages.numel(), device=device, dtype=torch.int32)[live],
        )

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    indices.add_(48)
    for _ in range(3):
        graph.replay()
        check()


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
def test_shared_physical_page_rewrite_updates_every_logical_alias(dtype):
    device = torch.device("cuda:0")
    state = HostQSAKV(2, 816, 256, device, hot_tokens=64, rows=2, width=4, dtype=dtype)
    key = torch.randn(1632, 1, 256, device=device, dtype=torch.float16)
    value = torch.randn_like(key)
    slots = torch.arange(1632, device=device)
    state.write(key, value, slots)
    table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    indices = torch.tensor(
        [[4, 5, 6, 7], [820, 821, 822, 823]], dtype=torch.int32, device=device
    )
    requests = torch.arange(2, dtype=torch.int32, device=device)
    positions = torch.full((2,), 823, dtype=torch.int64, device=device)
    lengths = torch.full((2,), 824, dtype=torch.int32, device=device)
    for _ in range(3):
        k, v, _ = state.gather(indices, table, requests, positions, lengths)
    for factor in (-1.0, 0.5):
        state.write(key[4:8] * factor, value[4:8] * factor, slots[4:8])
        k, v, _ = state.gather(indices, table, requests, positions, lengths)
        torch.accelerator.synchronize()
        for kind, actual in enumerate((k, v)):
            expected = state.host[0, kind, 4:8, 0]
            if dtype == torch.uint8:
                expected = (
                    expected.view(torch.float8_e4m3fn).float()
                    * state.host_scales[4:8, kind, None]
                ).half()
            torch.testing.assert_close(actual[0, :4, 0].cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(actual[1, :4, 0].cpu(), expected, rtol=0, atol=0)
        assert torch.count_nonzero(state.page_slots == -2).item() == 0


@pytest.mark.parametrize("rows", [1, 5, 20])
@pytest.mark.parametrize("page", [256, 816, 1568])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
def test_host_gather_collisions_rejection_and_graph(rows, page, dtype):
    torch.manual_seed(17)
    device = torch.device("cuda:0")
    blocks, width = 32, 2051
    state = HostQSAKV(
        blocks, page, 256, device, hot_tokens=64, rows=rows, width=width, dtype=dtype
    )
    count = blocks * page
    key = torch.randn(count, 1, 256, device=device, dtype=torch.float16)
    value = torch.randn_like(key) * 3
    slots = torch.arange(count, device=device, dtype=torch.int64)
    state.write(key, value, slots)
    torch.accelerator.synchronize()
    for kind, tensor in enumerate((key, value)):
        original = tensor.cpu().float().reshape(blocks, page, 256)
        if dtype == torch.float16:
            assert torch.equal(state.host[:, kind, :, 0], original.half())
            continue
        scales = original.double().abs().amax(-1).div(448).float().clamp_min(2.0**-126)
        expected = (original / scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
        assert torch.equal(state.host[:, kind, :, 0], expected.view(torch.uint8))
        assert torch.equal(state.host_scales[:, kind].view(blocks, page), scales)

    table = torch.stack((torch.arange(8), torch.arange(24, 32)))
    table = table.to(device=device, dtype=torch.int32)
    requests = torch.arange(rows, device=device, dtype=torch.int32) % 2
    indices = torch.arange(width, device=device, dtype=torch.int32).repeat(rows, 1)
    indices[:, 2048:] = torch.tensor([-1, 2047, 2050], device=device)
    positions = torch.full((rows,), 2047, device=device, dtype=torch.int64)
    lengths = torch.full((2,), 2048, device=device, dtype=torch.int32)

    def check(gather=True):
        if gather:
            actual_k, actual_v, remap = state.gather(
                indices, table, requests, positions, lengths
            )
        else:
            actual_k, actual_v = state.staging[:rows].unbind(1)
            remap = state.remapped[:rows]
        torch.accelerator.synchronize()
        cpu_indices = indices.cpu().long()
        valid = (
            (cpu_indices >= 0)
            & (cpu_indices <= positions.cpu()[:, None])
            & (cpu_indices < lengths.cpu()[requests.cpu().long(), None])
        )
        safe = cpu_indices.clamp(0, 2047)
        physical = table.cpu()[requests.cpu().long()[:, None], safe // page].long()
        for kind, actual in enumerate((actual_k, actual_v)):
            codes = state.host[physical, kind, safe % page, 0]
            if dtype == torch.uint8:
                scales = state.host_scales[physical * page + safe % page, kind]
                reference = codes.view(torch.float8_e4m3fn).float() * scales.unsqueeze(
                    -1
                )
            else:
                reference = codes
            reference = reference.masked_fill(~valid.unsqueeze(-1), 0).half()
            assert torch.equal(actual[:, :width, 0].cpu(), reference)
        expected = torch.arange(width).expand(rows, -1).masked_fill(~valid, -1)
        assert torch.equal(remap.cpu(), expected)
        assert torch.count_nonzero(state.page_slots == -2).item() == 0

    check()
    check()
    # Rejected speculative positions are rewritten, including previously hot pages.
    overwrite = slots[:8]
    state.write(-key[:8], -value[:8], overwrite)
    check()
    state.write(key[:8], value[:8], overwrite)
    check()
    # Fixed buffers remain valid across capture/replay and changed selections.
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        state.gather(indices, table, requests, positions, lengths)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        state.write(key[:8], value[:8], overwrite)
        state.gather(indices, table, requests, positions, lengths)
    indices[:, :4] = torch.tensor([12, 13, 14, 15], device=device)
    for _ in range(3):
        graph.replay()
    check(gather=False)
    check()


@pytest.mark.parametrize("rows", [5, 20])
def test_bounded_staging_attention_matches_reference_and_changed_graph(rows):
    from vllm.models.qwen4_exp.nvidia.ops.host_kv_attention import host_qsa_attention

    torch.manual_seed(1167)
    device = torch.device("cuda:0")
    states = [
        HostQSAKV(4, 816, 256, device, hot_tokens=64, rows=cap, dtype=torch.float16)
        for cap in (32, 8)
    ]
    key = torch.randn(3264, 1, 256, dtype=torch.float16, device=device)
    value = torch.randn_like(key)
    slots = torch.arange(3264, device=device)
    for state in states:
        state.write(key, value, slots)
    table = torch.arange(4, dtype=torch.int32, device=device).view(1, -1)
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    positions = torch.full((rows,), 2049, dtype=torch.int64, device=device)
    lengths = torch.full((1,), 2050, dtype=torch.int32, device=device)
    indices = torch.arange(2051, dtype=torch.int32, device=device).repeat(rows, 1)
    query = torch.randn(rows, 6, 256, dtype=torch.float16, device=device)
    gate = torch.randn_like(query)
    outputs = [torch.empty_like(query) for _ in states]

    def run():
        for state, output in zip(states, outputs):
            for start in range(0, rows, state.rows):
                stop = min(start + state.rows, rows)
                host_qsa_attention(
                    query[start:stop],
                    state,
                    indices[start:stop],
                    table,
                    requests[start:stop],
                    positions[start:stop],
                    lengths,
                    output[start:stop],
                    gate[start:stop],
                    launch_rows=rows,
                )

    run()
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    query.normal_()
    indices[:, :4] = torch.tensor([12, 13, 14, 15], device=device)
    graph.replay()
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
    captured = outputs[1].clone()
    run()
    torch.testing.assert_close(outputs[1], captured, rtol=0, atol=0)
    # Staging is sized to resolve_rows (max(rows, resolve_rows)), not rows:
    # both states can resolve up to 32 rows even though the second stages 8.
    assert states[1].staging.shape[0] == states[1].resolve_rows == 32
    assert states[0].staging.shape[0] == states[0].resolve_rows == 32


def test_host_cache_hot_pages_reused():
    device = torch.device("cuda:0")
    state = HostQSAKV(1, 256, 256, device, hot_tokens=1024, rows=5, width=128)
    key = torch.randn(256, 1, 256, dtype=torch.float16, device=device)
    state.write(key, key, torch.arange(256, device=device))
    indices = torch.arange(128, dtype=torch.int32, device=device).repeat(5, 1)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    requests = torch.zeros(5, dtype=torch.int32, device=device)
    positions = torch.full((5,), 255, dtype=torch.int64, device=device)
    lengths = torch.full((1,), 256, dtype=torch.int32, device=device)
    for _ in range(2):
        state.gather(indices, table, requests, positions, lengths)
    previous = state.stats.clone()
    state.gather(indices, table, requests, positions, lengths)
    delta = (state.stats - previous).cpu()
    assert delta[0] > delta[1]


@pytest.mark.parametrize("kwargs", [{"page_size": 7}, {"hot_tokens": 7}, {"dim": 128}])
def test_invalid_host_geometry(kwargs):
    args = dict(blocks=1, page_size=256, dim=256, device=torch.device("cuda:0"))
    with pytest.raises(ValueError):
        HostQSAKV(**(args | kwargs))


@pytest.mark.parametrize("visible", [1, 3, 128, 129, 2053])
def test_host_attention_causal_boundary_and_padding(visible):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    torch.manual_seed(23)
    device = torch.device("cuda:0")
    state = HostQSAKV(9, 256, 256, device, hot_tokens=4096, rows=5)
    key = torch.randn(2304, 1, 256, device=device, dtype=torch.float16)
    value = torch.randn_like(key)
    state.write(key, value, torch.arange(2304, device=device))
    complete = min(512, visible // 4) * 4
    selected = list(range(complete)) + list(range((visible // 4) * 4, visible))
    indices = torch.full((5, 2051), -1, dtype=torch.int32, device=device)
    indices[:, : len(selected)] = torch.tensor(selected, device=device)
    table = torch.arange(9, dtype=torch.int32, device=device).view(1, -1)
    requests = torch.zeros(5, dtype=torch.int32, device=device)
    positions = torch.full((5,), visible - 1, dtype=torch.int64, device=device)
    lengths = torch.full((1,), visible, dtype=torch.int32, device=device)
    query = torch.randn(5, 6, 256, dtype=torch.float16, device=device)
    output = torch.empty_like(query)
    k, v, remapped = state.gather(indices, table, requests, positions, lengths)
    qsa_sparse_paged_attention(
        query,
        k,
        v,
        remapped,
        state.table[:5],
        state.requests[:5],
        output,
        query_positions=state.positions[:5],
        sequence_lengths=state.lengths[:5],
    )
    scores = (
        torch.einsum("mhd,mkd->mhk", query.float(), k[:, : len(selected), 0].float())
        / 16
    )
    reference = torch.einsum(
        "mhk,mkd->mhd", scores.softmax(-1), v[:, : len(selected), 0].float()
    )
    assert torch.isfinite(output).all()
    assert ((output.float() - reference).norm() / reference.norm()).item() < 0.002
    assert torch.equal(
        state.lengths[:5], torch.full_like(state.lengths[:5], len(selected))
    )


def test_host_attention_empty_padded_rows():
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    device = torch.device("cuda:0")
    state = HostQSAKV(1, 816, 256, device, hot_tokens=64, rows=5)
    indices = torch.full((5, 2051), -1, dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    requests = torch.tensor([-1, 0, 0, -1, 0], dtype=torch.int32, device=device)
    positions = torch.full((5,), -1, dtype=torch.int64, device=device)
    lengths = torch.zeros(1, dtype=torch.int32, device=device)
    query = torch.randn(5, 6, 256, dtype=torch.float16, device=device)
    output = torch.empty_like(query)
    k, v, remapped = state.gather(indices, table, requests, positions, lengths)
    qsa_sparse_paged_attention(
        query,
        k,
        v,
        remapped,
        state.table[:5],
        state.requests[:5],
        output,
        query_positions=state.positions[:5],
        sequence_lengths=state.lengths[:5],
    )
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output).item() == 0


@pytest.mark.parametrize("rows", [1, 5, 20, 32])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
@pytest.mark.parametrize("context", [14, 255, 256, 257, 511, 512, 513, 2050])
def test_direct_host_attention_matches_staging_on_misses_and_replay(
    rows, dtype, context
):
    from vllm.models.qwen4_exp.nvidia.ops.host_kv_attention import host_qsa_attention
    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        expand_qsa_block_indices_cuda,
        qsa_sparse_paged_attention,
    )

    torch.manual_seed(19)
    device = torch.device("cuda:0")
    state = HostQSAKV(4, 816, 256, device, hot_tokens=64, rows=rows, dtype=dtype)
    direct_state = HostQSAKV(4, 816, 256, device, hot_tokens=64, rows=rows, dtype=dtype)
    key = torch.randn(3264, 1, 256, device=device, dtype=torch.float16)
    value = torch.randn_like(key)
    state.write(key, value, torch.arange(3264, device=device))
    direct_state.write(key, value, torch.arange(3264, device=device))
    table = torch.arange(4, dtype=torch.int32, device=device).view(1, -1)
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    if rows > 1:
        requests[-1] = -1
    positions = torch.full((rows,), context - 1, dtype=torch.int64, device=device)
    lengths = torch.full((1,), context, dtype=torch.int32, device=device)
    blocks = torch.arange(512, device=device, dtype=torch.int32).repeat(rows, 1)
    indices = expand_qsa_block_indices_cuda(
        blocks, positions, lengths, requests, compress_ratio=4, token_topk=2048
    )
    query = torch.randn(rows, 6, 256, dtype=torch.float16, device=device)
    reference, actual = torch.empty_like(query), torch.empty_like(query)
    gate = torch.randn_like(query)

    def run():
        k, v, remap = state.gather(indices, table, requests, positions, lengths)
        qsa_sparse_paged_attention(
            query,
            k,
            v,
            remap,
            state.table[:rows],
            state.requests[:rows],
            reference,
            query_positions=state.positions[:rows],
            sequence_lengths=state.lengths[:rows],
            output_gate=gate,
        )
        host_qsa_attention(
            query,
            direct_state,
            indices,
            table,
            requests,
            positions,
            lengths,
            actual,
            gate,
        )

    for _ in range(2):
        run()
    torch.accelerator.synchronize()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        state.write(key[:8], value[:8], torch.arange(8, device=device))
        direct_state.write(key[:8], value[:8], torch.arange(8, device=device))
        run()
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [5, 20])
@pytest.mark.parametrize("context", [257, 2050])
def test_e4m3_device_reference_matches_host_bytes_attention_and_replay(rows, context):
    from vllm.models.qwen4_exp.nvidia.ops.host_kv_attention import host_qsa_attention
    from vllm.models.qwen4_exp.nvidia.ops.qsa import expand_qsa_block_indices_cuda

    torch.manual_seed(37)
    device = torch.device("cuda:0")
    requests_count = rows // 5
    blocks = requests_count * 3
    cpu = HostQSAKV(blocks, 816, 256, device, hot_tokens=64, rows=rows)
    gpu = HostQSAKV(
        blocks, 816, 256, device, hot_tokens=64, rows=rows, device_reference=True
    )
    key = torch.randn(blocks * 816, 1, 256, device=device, dtype=torch.float16)
    value = torch.randn_like(key)
    slots = torch.arange(blocks * 816, device=device)
    cpu.write(key, value, slots)
    gpu.write(key, value, slots)
    torch.accelerator.synchronize()
    torch.testing.assert_close(cpu.history.cpu(), gpu.history.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(cpu.scales.cpu(), gpu.scales.cpu(), rtol=0, atol=0)
    table = torch.arange(blocks, device=device, dtype=torch.int32).view(
        requests_count, 3
    )
    requests = torch.arange(rows, device=device, dtype=torch.int32) // 5
    positions = context - 5 + torch.arange(rows, device=device, dtype=torch.int64) % 5
    lengths = torch.full((requests_count,), context, device=device, dtype=torch.int32)
    compressed = torch.arange(512, device=device, dtype=torch.int32).repeat(rows, 1)
    indices = expand_qsa_block_indices_cuda(
        compressed, positions, lengths, requests, 4, 2048
    )
    query = torch.randn(rows, 6, 256, device=device, dtype=torch.float16)
    gate = torch.randn_like(query)
    actual, expected = torch.empty_like(query), torch.empty_like(query)

    def run():
        host_qsa_attention(
            query, cpu, indices, table, requests, positions, lengths, actual, gate
        )
        host_qsa_attention(
            query, gpu, indices, table, requests, positions, lengths, expected, gate
        )

    for _ in range(2):
        run()
    torch.accelerator.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    rewrite_key, rewrite_value = key[:7].clone().neg_(), value[:7].clone().mul_(0.5)
    rewrite_slots = torch.arange(3, 10, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        cpu.write(rewrite_key, rewrite_value, rewrite_slots)
        gpu.write(rewrite_key, rewrite_value, rewrite_slots)
        run()
    for _ in range(3):
        graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(cpu.history.cpu(), gpu.history.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(cpu.scales.cpu(), gpu.scales.cpu(), rtol=0, atol=0)

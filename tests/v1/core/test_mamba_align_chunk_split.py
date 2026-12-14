# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.structured_output import StructuredOutputManager

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

MAMBA_BLOCK_SIZE = 816


def _split(
    request, num_new_tokens: int, *, interval=None, eagle=False, tail=True
) -> int:
    coordinator = SimpleNamespace(drop_eagle_group_ids={0} if eagle else set())
    coordinator.get_replay_boundaries = lambda request, block: (
        KVCacheCoordinator.get_replay_boundaries(coordinator, request, block)
    )
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, mamba_tail_checkpoint=tail),
        mamba_state_block_size=MAMBA_BLOCK_SIZE,
        max_num_scheduled_tokens=8192,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        use_eagle_block_drop=eagle,
        mamba_state_retention_interval=interval,
        kv_cache_manager=SimpleNamespace(coordinator=coordinator),
    )
    return Scheduler._mamba_block_aligned_split(scheduler, request, num_new_tokens)


def test_scheduler_records_mamba_group_block_size() -> None:
    mamba_spec = MambaSpec(
        block_size=MAMBA_BLOCK_SIZE,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )

    scheduler = create_scheduler(
        block_size=16,
        num_blocks=16,
        kv_cache_spec=mamba_spec,
    )

    assert scheduler.mamba_state_block_size == MAMBA_BLOCK_SIZE


@pytest.mark.parametrize("state_block_size", [816, 8192, 16384])
def test_full_chunk_states_use_dense_boundaries_only_under_contention(state_block_size):
    spec = MambaSpec(
        block_size=state_block_size,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    original = create_scheduler(
        max_num_batched_tokens=8192,
        block_size=state_block_size,
        num_blocks=16,
        kv_cache_spec=spec,
    )
    config = original.vllm_config
    config.cache_config.mamba_cache_mode = "align"
    config.cache_config.enable_prefix_caching = True
    scheduler = Scheduler(
        vllm_config=config,
        kv_cache_config=KVCacheConfig(16, [], [KVCacheGroupSpec(["mamba"], spec)]),
        structured_output_manager=StructuredOutputManager(config),
        block_size=state_block_size,
        hash_block_size=state_block_size,
    )
    assert scheduler.mamba_state_retention_interval == 0
    assert scheduler.mamba_dense_boundaries_on_contention == (state_block_size >= 8192)


@pytest.mark.parametrize("running,waiting", [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2)])
def test_contention_switch_keeps_single_request_sparse(running, waiting):
    replay_queries = []

    def replay_boundaries(request, block):
        replay_queries.append(block)
        return ()

    request = SimpleNamespace(
        num_computed_tokens=0,
        num_prompt_tokens=32768,
        num_tokens=32768,
    )
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        mamba_state_block_size=8192,
        use_eagle_block_drop=True,
        mamba_state_retention_interval=0,
        mamba_dense_boundaries_on_contention=True,
        running=[request] * running,
        waiting=[request] * waiting,
        kv_cache_manager=SimpleNamespace(
            coordinator=SimpleNamespace(get_replay_boundaries=replay_boundaries)
        ),
    )
    # Start between state boundaries to expose the dense split. This can occur
    # after a shared-prefix hit or a smaller chunk in the previous iteration.
    request.num_computed_tokens = 4096
    assert Scheduler._mamba_block_aligned_split(scheduler, request, 8192) == 4096
    assert replay_queries == ([] if running + waiting > 1 else [8192])


@pytest.mark.parametrize("mixed_alignment", [False, True])
def test_scheduler_only_batches_sparse_compatible_state_groups(mixed_alignment):
    mamba_spec = MambaSpec(
        block_size=MAMBA_BLOCK_SIZE,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    original = create_scheduler(block_size=16, num_blocks=16, kv_cache_spec=mamba_spec)
    config = original.vllm_config
    config.cache_config.mamba_cache_mode = "align"
    config.cache_config.enable_prefix_caching = True
    groups = [KVCacheGroupSpec(["mamba"], mamba_spec)]
    if mixed_alignment:
        groups.append(
            KVCacheGroupSpec(
                ["attention"],
                FullAttentionSpec(
                    block_size=512,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        )
    scheduler = Scheduler(
        vllm_config=config,
        kv_cache_config=KVCacheConfig(16, [], groups),
        structured_output_manager=StructuredOutputManager(config),
        block_size=16,
        hash_block_size=16 if mixed_alignment else MAMBA_BLOCK_SIZE,
    )
    assert scheduler.mamba_state_retention_interval == 0
    if mixed_alignment:
        # The cache can reuse this mixed layout at multiples of 26,112.
        # An 8K chunk starting at 24,480 would cross the retained state.
        request = SimpleNamespace(
            num_computed_tokens=24480,
            num_prompt_tokens=33500,
            num_tokens=33500,
            prefix_cache_boundaries=(),
        )
        assert scheduler.kv_cache_manager.coordinator.lcm_block_size == 26112
        assert scheduler._mamba_block_aligned_split(request, 8160) == 1632


def test_chunks_stop_at_every_mamba_state_boundary() -> None:
    prompt_len = 3 * MAMBA_BLOCK_SIZE + 30
    (request,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        block_size=16,
    )
    position = 0
    chunk_ends = []

    while position < prompt_len:
        request.num_computed_tokens = position
        num_new_tokens = _split(request, prompt_len - position)
        assert num_new_tokens > 0
        position += num_new_tokens
        chunk_ends.append(position)

    assert chunk_ends == [816, 1632, 2448, prompt_len]


@pytest.mark.parametrize("start", [0, 100, 816, 1000])
def test_sub_block_encoder_budget_makes_progress(start: int) -> None:
    request = SimpleNamespace(
        num_computed_tokens=start,
        num_prompt_tokens=3 * MAMBA_BLOCK_SIZE,
        num_tokens=3 * MAMBA_BLOCK_SIZE,
    )
    # An encoder-cache boundary can limit this request even when the global
    # token budget can accommodate a whole Mamba block.
    assert _split(request, 79) == 79


def test_repeated_sub_block_chunks_preserve_state_boundaries() -> None:
    prompt_len = 2 * MAMBA_BLOCK_SIZE + 30
    request = SimpleNamespace(
        num_computed_tokens=0,
        num_prompt_tokens=prompt_len,
        num_tokens=prompt_len,
    )
    boundaries = []
    while request.num_computed_tokens < prompt_len:
        remaining = prompt_len - request.num_computed_tokens
        chunk = _split(request, min(100, remaining))
        assert 0 < chunk <= min(100, remaining)
        previous = request.num_computed_tokens
        request.num_computed_tokens += chunk
        next_boundary = (previous // MAMBA_BLOCK_SIZE + 1) * MAMBA_BLOCK_SIZE
        assert request.num_computed_tokens <= next_boundary
        if request.num_computed_tokens == next_boundary:
            boundaries.append(next_boundary)

    assert boundaries == [816, 1632]


def _chunk_ends(length, *, interval=0, eagle=False, shared=0, tail=True):
    request = SimpleNamespace(
        num_computed_tokens=0,
        num_prompt_tokens=length,
        num_tokens=length,
        shared_prefix_boundary=shared,
    )
    ends = []
    while request.num_computed_tokens < length:
        remaining = length - request.num_computed_tokens
        chunk = _split(
            request, min(8192, remaining), interval=interval, eagle=eagle, tail=tail
        )
        assert 0 < chunk <= min(8192, remaining)
        request.num_computed_tokens += chunk
        ends.append(request.num_computed_tokens)
    return ends


def test_sparse_mtp_preserves_fine_resend_boundary_with_bulk_prefill():
    assert _chunk_ends(8192, eagle=True) == [7344, 8192]


@pytest.mark.parametrize("eagle", [False, True])
@pytest.mark.parametrize("length", [8160, 8161, 32768, 131040])
def test_sparse_keeps_both_replay_boundaries(eagle, length):
    ends = _chunk_ends(length, eagle=eagle)
    coordinator = SimpleNamespace(drop_eagle_group_ids={0} if eagle else set())
    boundaries = KVCacheCoordinator.get_replay_boundaries(
        coordinator, SimpleNamespace(num_tokens=length), MAMBA_BLOCK_SIZE
    )
    for boundary in boundaries:
        aligned = boundary // MAMBA_BLOCK_SIZE * MAMBA_BLOCK_SIZE
        if aligned:
            assert aligned in ends
    assert len(ends) <= length // 8000 + 3


@pytest.mark.parametrize("eagle", [False, True])
@pytest.mark.parametrize(
    "length", [50, MAMBA_BLOCK_SIZE - 1, 2 * MAMBA_BLOCK_SIZE + 30]
)
def test_sparse_does_not_split_at_unaligned_last_token(eagle, length):
    # A state ending at the unaligned position length - 1 is never cacheable;
    # stopping there only adds a step and changes the prefill chunking.
    ends = _chunk_ends(length, eagle=eagle)
    assert length - 1 not in ends
    assert all(end == length or end % MAMBA_BLOCK_SIZE == 0 for end in ends), ends


def test_sparse_keeps_detected_shared_prefix_boundary():
    assert 4896 in _chunk_ends(32768, eagle=True, shared=4896)


def test_periodic_retention_stops_at_all_retained_checkpoints():
    interval = 5 * MAMBA_BLOCK_SIZE
    ends = _chunk_ends(32768, eagle=True, interval=interval)
    assert set(range(interval, 32768, interval)) <= set(ends)
    assert 31824 in ends


def test_dense_retention_still_materializes_every_checkpoint():
    length = 3 * MAMBA_BLOCK_SIZE + 30
    assert _chunk_ends(length, interval=None) == [816, 1632, 2448, length]


@pytest.mark.parametrize("eagle", [False, True])
def test_without_tail_checkpoint_the_last_step_is_not_split(eagle):
    # 34711 tokens: four full chunks, then a 2071-token remainder.
    with_tail = _chunk_ends(34711, eagle=eagle)
    without = _chunk_ends(34711, eagle=eagle, tail=False)
    assert without == [8160, 16320, 24480, 32640, 34711]
    assert len(with_tail) > len(without)
    # Earlier chunks keep their aligned checkpoints.
    assert without[:-1] == with_tail[: len(without) - 1]


def _capped_chunk_ends(
    length, cap, *, start=0, interval=0, boundaries=(), partial_cache=False
):
    """Chunk ends of one prompt on 1024-token state blocks when every step is
    given at most `cap` tokens, as a prefill beside resident decoders is."""
    coordinator = SimpleNamespace(drop_eagle_group_ids=set())
    coordinator.get_replay_boundaries = lambda request, block: (
        KVCacheCoordinator.get_replay_boundaries(coordinator, request, block)
    )
    manager = SimpleNamespace(coordinator=coordinator)
    if partial_cache:
        # The partial prefix cache with decode checkpoints, nothing stored yet.
        manager.partial_cache = SimpleNamespace(contains=lambda key: False)
        manager.partial_block_size = manager.hash_block_size = 1024
        manager._enable_decode_ckpt = True
        manager._partial_key = lambda request, boundary: boundary
        manager.partial_prefix_stops = lambda request, start, end: (
            KVCacheManager.partial_prefix_stops(manager, request, start, end)
        )
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=1024, mamba_tail_checkpoint=True),
        mamba_state_block_size=1024,
        use_eagle_block_drop=False,
        mamba_state_retention_interval=interval,
        kv_cache_manager=manager,
    )
    request = SimpleNamespace(
        num_computed_tokens=start,
        num_prompt_tokens=length,
        num_tokens=length,
        prefix_cache_boundaries=boundaries,
        max_tokens=64,
        block_hashes=[0] * (length // 1024),
    )
    ends = []
    while request.num_computed_tokens < length:
        budget = min(cap, length - request.num_computed_tokens)
        chunk = Scheduler._mamba_block_aligned_split(scheduler, request, budget)
        assert 0 < chunk <= budget
        request.num_computed_tokens += chunk
        ends.append(request.num_computed_tokens)
    return ends


def test_three_block_cap_keeps_the_grid_and_the_tail_checkpoint():
    ends = _capped_chunk_ends(65543, 3072)
    assert ends == [3072 * k for k in range(1, 22)] + [65536, 65543]


def test_three_block_cap_realigns_after_a_hit_inside_a_block():
    # A partial prefix hit starts the prefill inside a block: the first chunk
    # is shortened to the grid, never stretched across a checkpoint.
    assert _capped_chunk_ends(65539, 3072, start=60928) == [63488, 65536, 65539]


def test_three_block_cap_stops_at_a_retained_message_boundary():
    ends = _capped_chunk_ends(8000, 3072, boundaries=(2048,))
    assert ends == [2048, 5120, 7168, 8000]


def test_three_block_cap_stops_at_every_periodic_checkpoint():
    ends = _capped_chunk_ends(20000, 3072, interval=8192)
    assert ends == [3072, 6144, 8192, 11264, 14336, 16384, 19456, 20000]


# Prompt tokens, and message boundaries as a request stores them (rounded down
# to 64 tokens): a message end 72 tokens before the prompt end with a block
# boundary between the two; message ends 72 and 8 tokens before it with none
# between; a message end 172 tokens before it; a short prompt whose last block
# boundary is on the 8192 grid; a system prompt, then a long first message.
_BOUNDARY_CASES = (
    (59400, (59328,)),
    (59912, (59840, 59904)),
    (59500, (59328,)),
    (8200, (8128,)),
    (20500, (17536,)),
)


@pytest.mark.parametrize("cap", [1024, 2048, 3072, 4096, 8192])
def test_capped_chunks_end_on_the_grid_at_a_boundary_or_at_the_prompt_end(cap):
    for length, boundaries in _BOUNDARY_CASES:
        ends = _capped_chunk_ends(
            length, cap, boundaries=boundaries, partial_cache=True
        )
        assert ends[-1] == length
        assert all(end % 1024 == 0 or end in boundaries for end in ends[:-1])
        # The tail checkpoint: the prompt's last block boundary ends a chunk.
        assert (length - 1) // 1024 * 1024 in ends


@pytest.mark.parametrize("cap", [1024, 2048, 3072, 4096, 8192])
def test_a_boundary_well_before_the_prompt_end_ends_a_chunk_at_every_cap(cap):
    # 80 tokens or more before the prompt end a message boundary is a stop for
    # every step, whatever its size.
    for length, boundary in ((59500, 59328), (20500, 17536)):
        ends = _capped_chunk_ends(
            length, cap, boundaries=(boundary,), partial_cache=True
        )
        assert boundary in ends


@pytest.mark.parametrize("cap", [2048, 3072, 4096])
def test_a_capped_step_never_reaches_past_the_step_a_prefill_alone_takes(cap):
    # Closer than 80 tokens to the prompt end a message boundary is not always
    # a chunk end. That is partial_prefix_stops' rule for a step that reaches
    # the prompt end, and it holds for a prompt prefilled alone (8192 tokens a
    # step) as it does beside decoders; which boundaries it gives up is not
    # asserted here. The cap takes no part in it: from the same position a
    # capped step ends where the uncapped one ends or before, so it passes no
    # boundary the uncapped step stops at.
    for length, boundaries in _BOUNDARY_CASES:
        start = 0
        for end in _capped_chunk_ends(
            length, cap, boundaries=boundaries, partial_cache=True
        ):
            alone = _capped_chunk_ends(
                length, 8192, start=start, boundaries=boundaries, partial_cache=True
            )
            assert end <= alone[0]
            start = end


def test_dense_retention_ignores_a_cap_above_one_block():
    # Every block is retained: a chunk is one block whatever the cap.
    one_block = _capped_chunk_ends(4126, 1024, interval=None)
    assert one_block == [1024, 2048, 3072, 4096, 4126]
    assert _capped_chunk_ends(4126, 3072, interval=None) == one_block

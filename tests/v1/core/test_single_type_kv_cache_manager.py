# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    MambaManager,
    PrefixAnchoredSWAManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    MambaSpec,
    PrefixAnchoredSWASpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def get_sliding_window_manager(sliding_window_spec, block_pool, enable_caching=True):
    # Tests don't exercise admission gating; pass a large cap that is a no-op.
    return SlidingWindowManager(
        sliding_window_spec,
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        max_admission_blocks_per_request=10**9,
    )


def get_chunked_local_attention_manager(
    chunked_local_attention_spec, block_pool, enable_caching=True
):
    return ChunkedLocalAttentionManager(
        chunked_local_attention_spec,
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        max_admission_blocks_per_request=10**9,
    )


def test_chunked_local_attention_possible_cached_prefix():
    block_size = 2
    chunked_local_attention_spec = ChunkedLocalAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(
        chunked_local_attention_spec, block_pool
    )

    def run_one_case(block_is_cached, tail_token, expect_length):
        block_hash_list = [
            BlockHash(str(i).encode()) for i in range(len(block_is_cached))
        ]

        block_pool.cached_block_hash_to_block._cache.clear()

        # Mock the block pool with the cached blocks
        for i, (block_hash, is_cached) in enumerate(
            zip(block_hash_list, block_is_cached)
        ):
            if is_cached:
                block_pool.cached_block_hash_to_block.insert(
                    make_block_hash_with_group_id(block_hash, 0),
                    block_pool.blocks[i + 10],
                )

        computed_blocks = manager.find_longest_cache_hit(
            block_hashes=block_hash_list,
            max_length=len(block_hash_list) * block_size + tail_token,
            kv_cache_group_ids=[0],
            block_pool=block_pool,
            kv_cache_spec=chunked_local_attention_spec,
            drop_eagle_block=False,
            alignment_tokens=block_size,
        )[0]
        assert len(computed_blocks) == expect_length

        assert all(
            block == block_pool.null_block
            for block in computed_blocks[: (expect_length - 1) // 2]
        )

    run_one_case([True], 0, 1)
    run_one_case([True], 1, 1)
    run_one_case([True, False], 0, 2)
    run_one_case([True, False], 1, 2)
    run_one_case([True, True], 0, 2)
    run_one_case([True, True], 1, 2)
    run_one_case([True, True, False], 0, 2)
    run_one_case([True, True, False], 1, 2)
    run_one_case([True, True, True], 0, 3)
    run_one_case([True, True, True], 1, 3)
    run_one_case([True, True, True, False], 0, 4)
    run_one_case([True, True, True, False], 1, 4)
    run_one_case([random.choice([True, False])] * 8 + [True], 1, 9)
    run_one_case([random.choice([True, False])] * 8 + [False], 1, 8)
    run_one_case([random.choice([True, False])] * 8 + [True, True], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [True, False], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [True, False], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, True], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, True], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, False], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, False], 1, 10)


def test_sliding_window_possible_cached_prefix():
    block_size = 2
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    def run_one_case(block_is_cached, expect_length):
        block_hash_list = [
            BlockHash(str(i).encode()) for i in range(len(block_is_cached))
        ]

        block_pool.cached_block_hash_to_block._cache.clear()

        # Mock the block pool with the cached blocks
        for i, (block_hash, is_cached) in enumerate(
            zip(block_hash_list, block_is_cached)
        ):
            if is_cached:
                block_pool.cached_block_hash_to_block.insert(
                    make_block_hash_with_group_id(block_hash, 0),
                    block_pool.blocks[i + 10],
                )

        computed_blocks = manager.find_longest_cache_hit(
            block_hashes=block_hash_list,
            max_length=len(block_hash_list) * block_size,
            kv_cache_group_ids=[0],
            block_pool=block_pool,
            kv_cache_spec=sliding_window_spec,
            drop_eagle_block=False,
            alignment_tokens=block_size,
        )[0]
        assert len(computed_blocks) == expect_length

        assert all(
            block == block_pool.null_block
            for block in computed_blocks[: expect_length - 2]
        )
        for i in range(2):
            if i < expect_length:
                block_index = expect_length - i - 1
                assert computed_blocks[block_index].block_id == block_index + 10

    run_one_case([False] * 10, 0)
    run_one_case([True], 1)
    run_one_case([True, False], 1)
    run_one_case([True, True], 2)
    run_one_case([True, True, False], 2)
    run_one_case([True, True, True], 3)
    run_one_case([True, True, True, False], 3)
    run_one_case(
        [True, True, False, True, False, False, True, True, False, True, True, True], 12
    )
    run_one_case(
        [True, True, False, True, False, False, True, True, False, False, False], 8
    )
    run_one_case(
        [True, True, False, True, False, False, True, True, False, False, False, True],
        8,
    )


def test_chunked_local_attention_remove_skipped_blocks():
    attention_spec = ChunkedLocalAttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,
    )

    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=2)

    manager = get_chunked_local_attention_manager(attention_spec, block_pool)

    null_block_id = block_pool.null_block.block_id

    def id_to_block_table(ids) -> list[KVCacheBlock]:
        return [
            KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
            for id_ in ids
        ]

    def assert_block_id(block_table: list[KVCacheBlock], ids: list[int]):
        for block, id_ in zip(block_table, ids):
            if id_ == null_block_id:
                assert block == block_pool.null_block
            else:
                assert block.block_id == id_

    original_block_ids = [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
    ]
    block_table = id_to_block_table(original_block_ids)
    manager.req_to_blocks["test"] = block_table

    manager.remove_skipped_blocks("test", 0)
    assert_block_id(block_table, original_block_ids)

    # For 4th token (0-indexed), token 0-3 is out of the local attention window.
    manager.remove_skipped_blocks("test", 4)
    assert_block_id(block_table, [null_block_id] * 2)

    # For 6th token (0-indexed), token 4 - 6 are in local attention window,
    # token 0 - 3 are out, 2 blocks can be removed.
    manager.remove_skipped_blocks("test", 6)
    assert_block_id(block_table, [null_block_id] * 2 + original_block_ids[2:])
    # For 12th token (0-indexed),
    # token 0-11 are out, 6 block can be removed.
    manager.remove_skipped_blocks("test", 12)
    assert_block_id(block_table, [null_block_id] * 6)


def test_sliding_window_remove_skipped_blocks():
    sliding_window_spec = SlidingWindowSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )

    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=2)

    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    null_block_id = block_pool.null_block.block_id

    def id_to_block_table(ids) -> list[KVCacheBlock]:
        return [
            KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
            for id_ in ids
        ]

    def assert_block_id(block_table: list[KVCacheBlock], ids: list[int]):
        for block, id_ in zip(block_table, ids):
            if id_ == null_block_id:
                assert block == block_pool.null_block
            else:
                assert block.block_id == id_

    original_block_ids = [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
    ]
    block_table = id_to_block_table(original_block_ids)
    manager.req_to_blocks["test"] = block_table

    manager.remove_skipped_blocks("test", 0)
    assert_block_id(block_table, original_block_ids)

    # 4 tokens are computed. Only token 0 is out of the sliding window. As
    # block 1000 also contains token 1 that is in the sliding window, block 1000
    # cannot be removed.
    manager.remove_skipped_blocks("test", 4)
    assert_block_id(block_table, original_block_ids)

    # 5 tokens are computed. Token 0 & 1 are out of the sliding window.
    # Block 1000 can be removed.
    manager.remove_skipped_blocks("test", 5)
    assert_block_id(block_table, [null_block_id] + original_block_ids[1:])

    # 6 tokens are computed. Token 0-2 are out of the sliding window.
    # Cannot remove new block as the block 1001 is still used by token 3.
    manager.remove_skipped_blocks("test", 6)
    assert_block_id(block_table, [null_block_id] + original_block_ids[1:])

    # 7 tokens are computed. Token 0-3 are out of the sliding window.
    # Block 1001 can be removed and block 1000 is already removed.
    manager.remove_skipped_blocks("test", 7)
    assert_block_id(block_table, [null_block_id] * 2 + original_block_ids[2:])

    # 11 tokens are computed. Token 0-7 are out of the sliding window.
    # Block 1002 & 1003 can be removed now. Block 1003 represents a longer
    # sequence, and is expected to be evicted earlier than 1002, so the order
    # of removed blocks should be [1003, 1002].
    manager.remove_skipped_blocks("test", 11)
    assert_block_id(block_table, [null_block_id] * 4 + original_block_ids[4:])


def test_sliding_window_hold_reply_window():
    """hold_reply_window: expired pages are freed one alignment plus two pages
    behind the live window, so the run a hit at the sequence's last aligned
    boundary reads is still held (and cached) when the request ends."""
    spec = SlidingWindowSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )
    block_pool = BlockPool(num_gpu_blocks=100, enable_caching=True, hash_block_size=2)
    manager = get_sliding_window_manager(spec, block_pool)
    manager.alignment_tokens = 4
    manager.hold_reply_window = True
    blocks = block_pool.get_new_blocks(8)
    manager.req_to_blocks["test"] = list(blocks)
    null = block_pool.null_block

    # 11 computed: tokens 0-7 left the window, the lag (4 + 2 * 2) keeps them.
    manager.remove_skipped_blocks("test", 11)
    assert null not in manager.req_to_blocks["test"]
    # 15 computed: 12 skipped, 4 past the lag: blocks 0 and 1 go.
    manager.remove_skipped_blocks("test", 15)
    table = manager.req_to_blocks["test"]
    assert table[:2] == [null, null] and null not in table[2:]


def test_get_num_blocks_to_allocate():
    block_size = 2
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,  # Placeholder value, not related to test result
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)
    cached_blocks_1 = [KVCacheBlock(i + 1) for i in range(10)]
    cached_blocks_2 = [block_pool.null_block for _ in range(5)] + [
        KVCacheBlock(i + 1) for i in range(5)
    ]

    assert (
        manager.get_num_blocks_to_allocate(
            "1", 20 * block_size, cached_blocks_1, 0, 20 * block_size
        )
        == 20
    )
    assert (
        manager.get_num_blocks_to_allocate(
            "2", 20 * block_size, cached_blocks_2, 0, 20 * block_size
        )
        == 15
    )


def test_evictable_cached_blocks_not_double_allocated():
    block_size = 2
    sliding_window_length = 2 * block_size
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=sliding_window_length,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    request_id = "req"
    evictable_block = block_pool.blocks[1]  # ref_cnt == 0, eviction candidate

    num_blocks_to_allocate = manager.get_num_blocks_to_allocate(
        request_id=request_id,
        num_tokens=2 * block_size,
        new_computed_blocks=[evictable_block],
        total_computed_tokens=block_size,
        num_tokens_main_model=2 * block_size,
    )
    # Free capacity check should count evictable cached blocks, but allocation
    # should only allocate the truly new block.
    assert num_blocks_to_allocate == 2

    manager.allocate_new_computed_blocks(
        request_id,
        [evictable_block],
        num_local_computed_tokens=block_size,
        num_external_computed_tokens=0,
    )
    new_blocks = manager.allocate_new_blocks(
        request_id, num_tokens=4, num_tokens_main_model=4
    )
    assert len(new_blocks) == 1
    assert len(manager.req_to_blocks[request_id]) == 2


def test_chunked_local_attention_get_num_blocks_to_allocate():
    block_size = 2
    attention_spec = ChunkedLocalAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,  # Placeholder value, not related to test result
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(attention_spec, block_pool)
    cached_blocks_1 = [KVCacheBlock(i + 1) for i in range(10)]
    cached_blocks_2 = [block_pool.null_block for _ in range(5)] + [
        KVCacheBlock(i + 1) for i in range(5)
    ]

    assert (
        manager.get_num_blocks_to_allocate(
            "1", 20 * block_size, cached_blocks_1, 0, 20 * block_size
        )
        == 20
    )
    assert (
        manager.get_num_blocks_to_allocate(
            "2", 20 * block_size, cached_blocks_2, 0, 20 * block_size
        )
        == 15
    )


def test_predictor_matches_allocator_blocks_calculation_with_admission_cap():
    """In forward steps, `get_num_blocks_to_allocate` must return exactly what
    `allocate_new_blocks` will pull; otherwise `block_pool.get_new_blocks`
    raises `ValueError: Cannot get N free blocks from the pool`.
    """
    block_size = 2
    sliding_window = 8  # 4-block live window
    cap = sliding_window // block_size

    spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=sliding_window,
    )
    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = SlidingWindowManager(
        spec,
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        max_admission_blocks_per_request=cap,
    )

    request_id = "req"
    total_computed = 0
    # Walk through request forward steps. Check num_blocks returned by
    # `get_num_blocks_to_allocate` matches what `allocate_new_blocks` pulls
    for num_tokens in (4, 8, 12, 16):
        predicted = manager.get_num_blocks_to_allocate(
            request_id=request_id,
            num_tokens=num_tokens,
            new_computed_blocks=[],
            total_computed_tokens=total_computed,
            num_tokens_main_model=num_tokens,
        )
        new_blocks = manager.allocate_new_blocks(
            request_id, num_tokens=num_tokens, num_tokens_main_model=num_tokens
        )
        assert predicted == len(new_blocks), (
            f"num_tokens={num_tokens}: predictor returned {predicted} "
            f"but allocator pulled {len(new_blocks)}"
        )
        total_computed = num_tokens


@pytest.mark.parametrize(
    "block_size,window,prefix,step,tail,expected_peak",
    [
        (2, 8, 30, 8, 96, 8),
        (832, 2880, 24960, 1664, 8 * 1664, 6),
        (2, 8, 0, 8, 96, 8),
    ],
    ids=["shared", "dflash2-shared", "cold"],
)
def test_sliding_window_admission_covers_peak(
    block_size, window, prefix, step, tail, expected_peak
):
    end = prefix + tail
    spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=window,
        dcp_sharded=False,
    )
    cap = spec.max_admission_blocks_per_request(step, end)
    pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=block_size)
    manager = SlidingWindowManager(
        spec,
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        max_admission_blocks_per_request=cap,
    )
    init_none_hash(sha256)
    consumer = Request(
        request_id="consumer",
        prompt_token_ids=list(range(end)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    hits = []
    if prefix:
        producer = Request(
            request_id="producer",
            prompt_token_ids=list(range(prefix)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block_size, sha256),
        )
        for computed in range(0, prefix, step):
            manager.remove_skipped_blocks(producer.request_id, computed)
            target = min(computed + step, prefix)
            manager.allocate_new_blocks(producer.request_id, target, target)
        manager.cache_blocks(producer, prefix)
        manager.remove_skipped_blocks(producer.request_id, prefix)
        (hits,) = manager.find_longest_cache_hit(
            consumer.block_hashes, prefix, [0], pool, spec, False, block_size
        )
        assert len(hits) * block_size == prefix
        assert hits[0].is_null and hits[-1].ref_cnt == 1

    request_id = consumer.request_id
    free_before = pool.get_num_free_blocks()
    predicted = manager.get_num_blocks_to_allocate(
        request_id, end, hits, prefix, end, apply_admission_cap=True
    )
    if prefix:
        # Exclusively held producer pages are deducted from the reservation.
        exclusive = sum(
            not blk.is_null and blk.ref_cnt == 1
            for blk in manager.req_to_blocks[producer.request_id]
        )
        assert exclusive > 0
        assert manager.get_num_blocks_to_allocate(
            producer.request_id, end, [], prefix, end, apply_admission_cap=True
        ) == max(cap - exclusive, 0)
        manager.allocate_new_computed_blocks(request_id, hits, prefix, 0)
        assert hits[-1].ref_cnt == 2
        # The same shared pages are already in the request table now.
        assert (
            manager.get_num_blocks_to_allocate(
                request_id, end, [], prefix, end, apply_admission_cap=True
            )
            == predicted
        )
    else:
        assert predicted == 9  # Pre-fix no-hit admission estimate.

    peak = 0
    for computed in range(prefix, end, step):
        manager.remove_skipped_blocks(request_id, computed)
        target = min(computed + step, end)
        manager.allocate_new_blocks(request_id, target, target)
        peak = max(peak, free_before - pool.get_num_free_blocks())
    assert peak == expected_peak
    assert predicted >= peak
    manager.free(request_id)
    if prefix:
        manager.free(producer.request_id)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def test_prefix_anchored_swa_remove_skipped_blocks_gap_range():
    block_size = 4
    spec = PrefixAnchoredSWASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        decode_sliding_window=8,
    )
    block_pool = BlockPool(
        num_gpu_blocks=2000, enable_caching=True, hash_block_size=block_size
    )
    manager = PrefixAnchoredSWAManager(
        spec,
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
    )

    null_block_id = block_pool.null_block.block_id
    original_block_ids = list(range(1000, 1010))
    block_table = [KVCacheBlock(id_) for id_ in original_block_ids]
    manager.req_to_blocks["test"] = block_table

    prefix_len = 16

    # Without num_prompt_tokens, gap blocks are not evicted (full-attention
    # default path).
    manager.remove_skipped_blocks("test", 28)
    assert [b.block_id for b in block_table] == original_block_ids

    # Gap = block 4 only (tokens [16, 20) fall in the gap).
    manager.remove_skipped_blocks("test", 28, num_prompt_tokens=prefix_len)
    expected = original_block_ids.copy()
    expected[4] = null_block_id
    assert [b.block_id for b in block_table] == expected

    # Window moves: blocks 5 and 6 also enter the gap; block 4 is already
    # null and stays null.
    manager.remove_skipped_blocks("test", 36, num_prompt_tokens=prefix_len)
    expected[5] = null_block_id
    expected[6] = null_block_id
    assert [b.block_id for b in block_table] == expected

    # Blocks holding the prefix and the live decode window are never touched.
    assert [b.block_id for b in block_table[:4]] == original_block_ids[:4]
    assert [b.block_id for b in block_table[7:]] == original_block_ids[7:]


def test_prefix_anchored_swa_spec_merge():
    def make_spec(window: int) -> PrefixAnchoredSWASpec:
        return PrefixAnchoredSWASpec(
            block_size=16,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.float16,
            decode_sliding_window=window,
        )

    merged = PrefixAnchoredSWASpec.merge([make_spec(128), make_spec(128)])
    assert isinstance(merged, PrefixAnchoredSWASpec)
    assert merged.decode_sliding_window == 128
    assert merged.block_size == 16
    assert merged.num_kv_heads == 2
    assert merged.head_size == 64
    assert merged.head_size_v == 64
    assert merged.dtype == torch.float16

    with pytest.raises(AssertionError):
        PrefixAnchoredSWASpec.merge([make_spec(128), make_spec(64)])


def test_prefix_anchored_swa_manager_registered():
    from vllm.v1.core.single_type_kv_cache_manager import (
        get_manager_for_kv_cache_spec,
        spec_manager_map,
    )

    assert spec_manager_map[PrefixAnchoredSWASpec] is PrefixAnchoredSWAManager

    spec = PrefixAnchoredSWASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
        decode_sliding_window=128,
    )
    block_pool = BlockPool(num_gpu_blocks=100, enable_caching=False, hash_block_size=16)
    manager = get_manager_for_kv_cache_spec(
        spec,
        max_in_flight_tokens=1024,
        max_model_len=4096,
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
    )
    assert isinstance(manager, PrefixAnchoredSWAManager)
    assert manager.decode_sliding_window == 128


def test_mamba_honors_eagle_cache_drop() -> None:
    block_size = 16
    num_blocks = 5
    full_group_id, mamba_group_id = 0, 1
    block_pool = BlockPool(
        num_gpu_blocks=64,
        enable_caching=True,
        hash_block_size=block_size,
    )
    block_hashes = [BlockHash(f"block-{i}".encode()) for i in range(num_blocks)]

    for group_id, block_offset in ((full_group_id, 10), (mamba_group_id, 20)):
        for index, block_hash in enumerate(block_hashes):
            block_pool.cached_block_hash_to_block.insert(
                make_block_hash_with_group_id(block_hash, group_id),
                block_pool.blocks[block_offset + index],
            )

    full_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float16,
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((1,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )

    def hit_length(manager, group_id, spec, use_eagle: bool) -> int:
        return len(
            manager.find_longest_cache_hit(
                block_hashes=block_hashes,
                max_length=num_blocks * block_size,
                kv_cache_group_ids=[group_id],
                block_pool=block_pool,
                kv_cache_spec=spec,
                drop_eagle_block=use_eagle,
                alignment_tokens=block_size,
            )[0]
        )

    assert (
        hit_length(FullAttentionManager, full_group_id, full_spec, False) == num_blocks
    )
    assert hit_length(MambaManager, mamba_group_id, mamba_spec, False) == num_blocks

    full_hit = hit_length(FullAttentionManager, full_group_id, full_spec, True)
    mamba_hit = hit_length(MambaManager, mamba_group_id, mamba_spec, True)
    assert full_hit == num_blocks - 1
    assert mamba_hit == full_hit


@pytest.mark.parametrize("origin", ["resume", "shared", "message"])
def test_sliding_window_checkpoint_survives_unrelated_allocation(origin):
    block = 64
    boundary = 4 * block
    end = 7 * block + 1
    spec = SlidingWindowSpec(
        block_size=block,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=2 * block,
    )
    pool = BlockPool(64, True, block)
    manager = get_sliding_window_manager(spec, pool)
    manager.retention_interval = 0
    init_none_hash(sha256)

    def request(name, length):
        return Request(
            request_id=name,
            prompt_token_ids=list(range(length)),
            sampling_params=SamplingParams(
                max_tokens=1,
                extra_args={"prefix_cache_boundaries": [boundary]}
                if origin == "message"
                else None,
            ),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block, sha256),
        )

    consumer = request("consumer", end)
    if origin == "resume":
        prime = request("prime", boundary + 1)
        manager.allocate_new_blocks(prime.request_id, boundary, boundary)
        manager.cache_blocks(prime, boundary)
        manager.free(prime.request_id)
        (hit,) = manager.find_longest_cache_hit(
            consumer.block_hashes, boundary, [0], pool, spec, False, block
        )
        assert len(hit) * block == boundary
        manager.allocate_new_computed_blocks(consumer.request_id, hit, boundary, 0)
    elif origin == "shared":
        consumer.shared_prefix_boundary = boundary

    manager.allocate_new_blocks(consumer.request_id, end, end)
    manager.cache_blocks(consumer, end)
    manager.remove_skipped_blocks(consumer.request_id, end - 1, end)
    # The next request can recycle expired pages. The saved window is still
    # evictable under real pressure, while unused capacity is available here.
    pool.get_new_blocks(5)
    (hit,) = manager.find_longest_cache_hit(
        consumer.block_hashes, boundary, [0], pool, spec, False, block
    )
    assert len(hit) * block == boundary

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional snapshots must not replace reusable full-prefix cache entries."""

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def manager():
    mamba = MambaSpec(
        block_size=2048,
        shapes=((4,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_speculative_blocks=5,
    )
    full = FullAttentionSpec(
        block_size=2048, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    config = KVCacheConfig(
        160,
        [],
        [
            *[KVCacheGroupSpec([f"mamba-{i}"], mamba) for i in range(4)],
            *[KVCacheGroupSpec([f"attention-{i}"], full) for i in range(2)],
        ],
        device_state_blocks=80,
        device_state_group_ids=(0, 1, 2, 3),
    )
    return KVCacheManager(
        config,
        65536,
        2048,
        partial_prefix_cache=True,
        enable_decode_ckpt=True,
        prefix_cache_retention_interval=0,
    )


def fill_free_state_with_prefixes(pool, uncached):
    blocks = pool.get_new_blocks(pool.get_num_free_blocks(0), 0)
    cached = blocks[: len(blocks) - uncached]
    for i, block in enumerate(cached):
        key = make_block_hash_with_group_id(BlockHash(i.to_bytes(32, "big")), i % 4)
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks)
    return [b.block_hash for b in cached]


def request():
    return Request(
        request_id="request",
        prompt_token_ids=list(range(128)),
        sampling_params=SamplingParams(max_tokens=32),
        pooling_params=None,
    )


@pytest.mark.parametrize("uncached", [0, 7, 8, 16])
def test_decode_checkpoint_preserves_full_prefixes(uncached):
    cm = manager()
    hashes = fill_free_state_with_prefixes(cm.block_pool, uncached)
    cm._maybe_mount_decode_ckpt(request(), 128)
    # Four Mamba groups share one state partition: together they need 8 pages.
    assert bool(cm.take_decode_ckpt_mounts()) == (uncached >= 8)
    assert all(
        cm.block_pool.cached_block_hash_to_block.get_one_block(h) is not None
        for h in hashes
    )


@pytest.mark.parametrize("uncached", [0, 3, 4, 8])
def test_prefill_snapshot_preserves_full_prefixes(uncached):
    cm = manager()
    req = request()
    for gid, m in enumerate(cm.coordinator.single_type_managers):
        m.req_to_blocks[req.request_id] = cm.block_pool.get_new_blocks(1, gid)
    hashes = fill_free_state_with_prefixes(cm.block_pool, uncached)
    cm._pending_snapshots.append((req, 64, req.num_preemptions))
    cm._materialize_snapshots()
    assert bool(cm.partial_cache.entries) == (uncached >= 4)
    assert all(
        cm.block_pool.cached_block_hash_to_block.get_one_block(h) is not None
        for h in hashes
    )


def test_mandatory_allocation_can_still_reclaim_cached_pages():
    cm = manager()
    hashes = fill_free_state_with_prefixes(cm.block_pool, 0)
    # Running work must remain admissible; the new restriction is optional-only.
    assert cm._can_allocate({0: 8})
    blocks = cm.block_pool.get_new_blocks(8, 0)
    assert len(blocks) == 8
    assert (
        sum(
            cm.block_pool.cached_block_hash_to_block.get_one_block(h) is None
            for h in hashes
        )
        == 8
    )


def test_snapshot_needs_uncached_history_as_well_as_state():
    cm = manager()
    pool = cm.block_pool
    history = pool.get_new_blocks(80, 4)
    for i, block in enumerate(history):
        key = make_block_hash_with_group_id(BlockHash(i.to_bytes(32, "big")), 4)
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(history)
    assert cm._can_allocate({0: 4, 4: 2})
    assert not cm._can_allocate_snapshot({0: 4, 4: 2})
    assert len(pool.cached_block_hash_to_block) == 80


def test_snapshot_admission_preserves_unpartitioned_cache():
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(8, True, 2048)
    cached = pool.get_new_blocks(6)
    for i, block in enumerate(cached):
        key = make_block_hash_with_group_id(BlockHash(i.to_bytes(32, "big")), 0)
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(cached)
    assert pool.can_allocate_without_eviction({0: 1})
    assert not pool.can_allocate_without_eviction({0: 1, 1: 1})
    assert len(pool.cached_block_hash_to_block) == 6


def insert_partial(cm, index, pinned=()):
    from vllm.v1.core.partial_prefix_cache import PartialEntry

    blocks = [cm.block_pool.get_new_blocks(1, g) for g in range(6)]
    entry = PartialEntry(
        key=(None, (index,), None, 0, ()),
        length=64 * (index + 1),
        blocks=blocks,
        copy_last=[True] * 6,
        ready_step=0,
        pinned_blocks=list(pinned),
    )
    cm.partial_cache.insert(entry)
    return entry


def test_required_work_reclaims_snapshot_before_full_prefix():
    cm = manager()
    entries = [insert_partial(cm, i) for i in range(4)]
    hashes = fill_free_state_with_prefixes(cm.block_pool, 23)
    assert len(hashes) == 40
    demand = {g: 6 for g in range(4)}
    assert cm._reclaim_partial_blocks(24, demand=demand, protected=entries[0])
    assert entries[0].key in cm.partial_cache.entries
    assert len(cm.partial_cache.entries) == 3
    for gid, n in demand.items():
        cm.block_pool.get_new_blocks(n, gid)
    assert all(
        cm.block_pool.cached_block_hash_to_block.get_one_block(h) for h in hashes
    )


def test_pending_hit_is_reserved_not_mistaken_for_new_scratch():
    cm = manager()
    entry = insert_partial(cm, 0)
    hashes = fill_free_state_with_prefixes(cm.block_pool, 1)
    hit = cm.block_pool.cached_block_hash_to_block.get_one_block(hashes[0])

    def demand():
        n = 1 + (hit.ref_cnt == 0)
        return n, {0: n}

    assert cm._reclaim_partial_blocks(
        2, demand={0: 2}, refresh_demand=demand, pending_hits=[hit]
    )
    assert hit.ref_cnt == 0
    assert entry.key in cm.partial_cache.entries
    # The actual request now claims its hit and one new scratch page.
    cm.block_pool.touch([hit])
    cm.block_pool.get_new_blocks(1, 0)
    assert all(
        cm.block_pool.cached_block_hash_to_block.get_one_block(h) for h in hashes
    )


def test_releasing_pinned_parent_does_not_invalidate_admission():
    cm = manager()
    pool = cm.block_pool
    parent = pool.get_new_blocks(1, 0)[0]
    key = make_block_hash_with_group_id(BlockHash(b"pinned-parent"), 0)
    parent.block_hash = key
    pool.cached_block_hash_to_block.insert(key, parent)
    entry = insert_partial(cm, 0, pinned=[parent])
    hashes = fill_free_state_with_prefixes(pool, 0)

    def demand():
        n = 4 + (parent.ref_cnt == 0)
        return n, {0: n}

    assert cm._reclaim_partial_blocks(
        4, demand={0: 4}, refresh_demand=demand, pending_hits=[parent]
    )
    assert entry.key not in cm.partial_cache.entries
    assert parent.ref_cnt == 0
    pool.touch([parent])
    pool.get_new_blocks(4, 0)
    assert pool.cached_block_hash_to_block.get_one_block(key) is parent
    assert all(pool.cached_block_hash_to_block.get_one_block(h) for h in hashes)


def test_failed_admission_releases_temporary_hit_reservation():
    cm = manager()
    hashes = fill_free_state_with_prefixes(cm.block_pool, 0)
    hit = cm.block_pool.cached_block_hash_to_block.get_one_block(hashes[0])
    before = cm.block_pool.get_num_free_blocks(0)
    assert not cm._reclaim_partial_blocks(
        80, demand={0: 80}, refresh_demand=lambda: (80, {0: 80}), pending_hits=[hit]
    )
    assert hit.ref_cnt == 0
    assert cm.block_pool.get_num_free_blocks(0) == before
    assert cm.block_pool.cached_block_hash_to_block.get_one_block(hashes[0]) is hit


def test_admission_exception_releases_temporary_hit_reservation():
    cm = manager()
    hashes = fill_free_state_with_prefixes(cm.block_pool, 0)
    hit = cm.block_pool.cached_block_hash_to_block.get_one_block(hashes[0])

    def fail():
        raise ValueError("bad admission")

    with pytest.raises(ValueError, match="bad admission"):
        cm._reclaim_partial_blocks(1, refresh_demand=fail, pending_hits=[hit])
    assert hit.ref_cnt == 0
    assert cm.block_pool.get_num_free_blocks(0) == 79


def partitioned_manager_160_128():
    mamba = MambaSpec(
        block_size=2048,
        shapes=((4,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_speculative_blocks=5,
    )
    full = FullAttentionSpec(
        block_size=2048, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    config = KVCacheConfig(
        288,
        [],
        [
            *[KVCacheGroupSpec([f"mamba-{i}"], mamba) for i in range(4)],
            *[KVCacheGroupSpec([f"attention-{i}"], full) for i in range(2)],
        ],
        device_state_blocks=160,
        device_state_group_ids=(0, 1, 2, 3),
    )
    return KVCacheManager(
        config,
        65536,
        2048,
        partial_prefix_cache=True,
        enable_decode_ckpt=True,
        prefix_cache_retention_interval=0,
    )


def test_partitioned_pinned_parents_do_not_steal_owned_entry_budget():
    cm = partitioned_manager_160_128()
    cache = cm.partial_cache
    assert cache is not None
    assert cache.max_blocks == 120
    assert cache.max_pinned_blocks == 64

    # Allocate 32 history-partition parents (e.g., two 35K-token dialogues).
    parents = cm.block_pool.get_new_blocks(32, 4)
    entries = []
    for i in range(20):
        # Alternate between the two 16-block parent chains.
        chain = parents[:16] if i % 2 == 0 else parents[16:]
        cm.block_pool.touch(chain)
        entries.append(insert_partial(cm, i, pinned=chain))

    # All 20 owned entries (120 owned blocks) plus 32 unique pinned history
    # blocks fit simultaneously without self-eviction.
    assert len(cache.entries) == 20
    assert cache.num_owned_blocks == 120
    assert len(cache.pinned_ref_counts) == 32
    assert cache.num_blocks == 152

    # Inserting a 21st entry triggers owned-block eviction down to 20 entries.
    cm.block_pool.touch(parents[:16])
    extra = insert_partial(cm, 20, pinned=parents[:16])
    assert len(cache.entries) == 20
    assert extra.key in cache.entries
    assert entries[0].key not in cache.entries
    assert cache.num_owned_blocks == 120

    cache.clear()
    cm.block_pool.free_blocks(parents)
    assert cache.num_owned_blocks == 0
    assert cache.num_blocks == 0
    assert not cache.pinned_ref_counts
    assert cm.block_pool.get_num_free_blocks() == 287


def test_partitioned_cache_still_enforces_pinned_parent_cap():
    cm = manager()
    cache = cm.partial_cache
    assert cache is not None
    assert cache.max_blocks == 60
    assert cache.max_pinned_blocks == 40

    # Three entries pinning 15 distinct history blocks each (45 > 40) must evict
    # the oldest entry even though owned_blocks (18) is well under 48.
    parents = cm.block_pool.get_new_blocks(45, 4)
    cm.block_pool.touch(parents[0:15])
    first = insert_partial(cm, 0, pinned=parents[0:15])
    cm.block_pool.touch(parents[15:30])
    second = insert_partial(cm, 1, pinned=parents[15:30])
    cm.block_pool.touch(parents[30:45])
    third = insert_partial(cm, 2, pinned=parents[30:45])

    assert first.key not in cache.entries
    assert second.key in cache.entries and third.key in cache.entries
    assert len(cache.pinned_ref_counts) == 30 <= cache.max_pinned_blocks

    cache.clear()
    cm.block_pool.free_blocks(parents)
    assert cache.num_owned_blocks == 0
    assert cache.num_blocks == 0
    assert not cache.pinned_ref_counts
    assert cm.block_pool.get_num_free_blocks() == 159


def test_unpartitioned_cache_preserves_combined_owned_and_pinned_cap():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.partial_prefix_cache import PartialEntry, PartialPrefixCache

    pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=256)
    cache = PartialPrefixCache(block_pool=pool, max_blocks=6)
    assert cache.max_pinned_blocks is None
    p1, p2, p3, p4, t1, t2 = pool.get_new_blocks(6)
    for p in (p1, p2, p3, p4):
        p.ref_cnt += 1
    e1 = PartialEntry(
        key=(None, (1,), None, 0, ()),
        length=1,
        blocks=[[t1]],
        copy_last=[True],
        ready_step=0,
        pinned_blocks=[p1, p2],
    )
    e2 = PartialEntry(
        key=(None, (2,), None, 0, ()),
        length=2,
        blocks=[[t2]],
        copy_last=[True],
        ready_step=0,
        pinned_blocks=[p3, p4],
    )
    cache.insert(e1)
    assert cache.num_owned_blocks == 1 and cache.num_blocks == 3
    cache.insert(e2)
    # 2 owned + 4 unique pinned == 6 <= max_blocks; both stay.
    assert len(cache.entries) == 2 and cache.num_blocks == 6

    p5, t3 = pool.get_new_blocks(2)
    p5.ref_cnt += 1
    e3 = PartialEntry(
        key=(None, (3,), None, 0, ()),
        length=3,
        blocks=[[t3]],
        copy_last=[True],
        ready_step=0,
        pinned_blocks=[p5],
    )
    cache.insert(e3)
    # Adding e3 would make 3 owned + 5 pinned == 8 > 6, evicting e1.
    assert e1.key not in cache.entries
    assert e2.key in cache.entries and e3.key in cache.entries
    assert cache.num_blocks <= 6
    cache.clear()
    pool.free_blocks([p1, p2, p3, p4, p5])
    assert cache.num_owned_blocks == 0 and cache.num_blocks == 0
    assert pool.get_num_free_blocks() == 31


def test_partitioned_hit_retention_counts_owned_blocks_not_pinned_history():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.partial_prefix_cache import PartialEntry, PartialPrefixCache

    pool = BlockPool(num_gpu_blocks=40, enable_caching=True, hash_block_size=256)
    # Partitioned budget: max_blocks=4 owned blocks, separate max_pinned_blocks=20.
    cache = PartialPrefixCache(block_pool=pool, max_blocks=4, max_pinned_blocks=20)
    parents = pool.get_new_blocks(10)
    for p in parents:
        p.ref_cnt += 1

    # One hit entry owns 1 block (<= 50% of max_blocks=4) and pins 10 history
    # blocks. Under combined num_blocks accounting, 2 * 11 > 4 would wrongly
    # mark hit_first=True and evict the hot entry ahead of cold entries.
    hot = PartialEntry(
        key=(None, (1,), None, 0, ()),
        length=1,
        blocks=[pool.get_new_blocks(1)],
        copy_last=[True],
        ready_step=0,
        pinned_blocks=list(parents),
    )
    cache.insert(hot)
    assert cache.lookup(None, [1, 2], 0, 2, None, 0, current_step=1) is hot

    # Fill the remaining 3 owned slots with cold entries, then insert a 4th cold
    # entry: hot (1 owned <= 2) must stay while the oldest cold entry is evicted.
    cold = []
    for i in range(4):
        ent = PartialEntry(
            key=(None, (50 + i,), None, 0, ()),
            length=50 + i,
            blocks=[pool.get_new_blocks(1)],
            copy_last=[True],
            ready_step=0,
        )
        cache.insert(ent)
        cold.append(ent)

    assert hot.key in cache.entries
    assert cold[0].key not in cache.entries
    assert all(e.key in cache.entries for e in cold[1:])
    cache.clear()
    pool.free_blocks(parents)
    assert pool.get_num_free_blocks() == 39


def test_partitioned_hit_retention_bounds_stale_hits_at_half_owned_cap():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.partial_prefix_cache import PartialEntry, PartialPrefixCache

    pool = BlockPool(num_gpu_blocks=40, enable_caching=True, hash_block_size=256)
    cache = PartialPrefixCache(block_pool=pool, max_blocks=4, max_pinned_blocks=20)

    # Four hit entries hold 4 owned blocks (> 50% of max_blocks=4).
    stale = []
    for i in range(4):
        ent = PartialEntry(
            key=(None, (10 + i,), None, 0, ()),
            length=10 + i,
            blocks=[pool.get_new_blocks(1)],
            copy_last=[True],
            ready_step=0,
            hit_count=2,
        )
        cache.insert(ent)
        stale.append(ent)

    # Two fresh unhit entries must evict the two oldest stale hit entries rather
    # than evicting the first fresh entry immediately.
    fresh = []
    for i in range(2):
        ent = PartialEntry(
            key=(None, (100 + i,), None, 0, ()),
            length=100 + i,
            blocks=[pool.get_new_blocks(1)],
            copy_last=[True],
            ready_step=0,
        )
        cache.insert(ent)
        fresh.append(ent)

    assert all(e.key in cache.entries for e in fresh)
    assert stale[0].key not in cache.entries and stale[1].key not in cache.entries
    assert stale[2].key in cache.entries and stale[3].key in cache.entries
    cache.clear()
    assert pool.get_num_free_blocks() == 39

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
from types import SimpleNamespace

import pytest

from vllm.entrypoints.openai.chat_completion.serving import (
    _AssistantReasoningCache,
    _PrefixCacheBoundaries,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.partial_prefix_cache import (
    PartialEntry,
    PartialPrefixCache,
    tail_mm_items,
)
from vllm.v1.request import PREFIX_CACHE_BOUNDARY_ALIGNMENT, Request

pytestmark = pytest.mark.cpu_test


def _entry(pool, key, length, ready_step, num_blocks=2):
    blocks = pool.get_new_blocks(num_blocks)
    return PartialEntry(
        key=key,
        length=length,
        blocks=[[block] for block in blocks],
        copy_last=[True] * num_blocks,
        ready_step=ready_step,
    )


def test_lookup_returns_longest_ready_matching_tail():
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=4)
    cache = PartialPrefixCache(block_pool=pool, max_blocks=16)
    parent = BlockHash(b"parent")
    cache.insert(_entry(pool, (parent, (1, 2), None, 0, ()), 6, ready_step=1))
    cache.insert(_entry(pool, (parent, (1, 2, 3), None, 0, ()), 7, ready_step=1))
    cache.insert(_entry(pool, (parent, (1, 9), None, 0, ()), 6, ready_step=1))
    tokens = [0, 0, 0, 0, 1, 2, 3, 4]
    hit = cache.lookup(parent, tokens, 4, 7, None, 0, current_step=2)
    assert hit is not None and hit.length == 7
    # The longer tail is past the lookup limit (prompt length - 1).
    hit = cache.lookup(parent, tokens, 4, 6, None, 0, current_step=2)
    assert hit is not None and hit.length == 6
    # Salt and LoRA are part of the key.
    assert cache.lookup(parent, tokens, 4, 7, "salt", 0, current_step=2) is None
    assert cache.lookup(parent, tokens, 4, 7, None, 3, current_step=2) is None


def test_entry_is_not_used_in_the_step_whose_copy_fills_it():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=4)
    cache = PartialPrefixCache(block_pool=pool, max_blocks=8)
    cache.insert(_entry(pool, (None, (5,), None, 0, ()), 1, ready_step=3))
    assert cache.lookup(None, [5, 6], 0, 1, None, 0, current_step=3) is None
    assert cache.lookup(None, [5, 6], 0, 1, None, 0, current_step=4) is not None


def test_eviction_releases_block_references():
    pool = BlockPool(num_gpu_blocks=9, enable_caching=True, hash_block_size=4)
    free_before = pool.get_num_free_blocks()
    cache = PartialPrefixCache(block_pool=pool, max_blocks=4)
    cache.insert(_entry(pool, (None, (1,), None, 0, ()), 1, ready_step=0))
    cache.insert(_entry(pool, (None, (2,), None, 0, ()), 1, ready_step=0))
    cache.insert(_entry(pool, (None, (3,), None, 0, ()), 1, ready_step=0))
    # Bounded by max_blocks: the oldest entry is gone and its blocks are free.
    assert not cache.contains((None, (1,), None, 0, ()))
    assert cache.num_blocks == 4
    assert pool.get_num_free_blocks() == free_before - 4
    cache.clear()
    assert cache.num_blocks == 0 and not cache.by_parent
    assert pool.get_num_free_blocks() == free_before


def test_eviction_takes_hit_entries_first_once_they_hold_half_the_cache():
    pool = BlockPool(num_gpu_blocks=17, enable_caching=True, hash_block_size=4)
    cache = PartialPrefixCache(block_pool=pool, max_blocks=8)

    def key(i):
        return (None, (i,), None, 0, ())

    # Four turns, each hit once by the turn after it and never again.
    for i in range(4):
        cache.insert(_entry(pool, key(i), 1, ready_step=0))
        assert cache.lookup(None, [i], 0, 1, None, 0, current_step=1) is not None
    # Two new turns. Each has to stay until its own next turn, so the oldest
    # hit entries go, not the entry that was inserted just before.
    cache.insert(_entry(pool, key(10), 1, ready_step=0))
    cache.insert(_entry(pool, key(11), 1, ready_step=0))
    assert cache.contains(key(10)) and cache.contains(key(11))
    assert not cache.contains(key(0)) and not cache.contains(key(1))
    assert cache.num_blocks == 8


def _request(boundaries):
    return Request(
        request_id="r",
        prompt_token_ids=list(range(1000)),
        sampling_params=SamplingParams(
            max_tokens=4, extra_args={"prefix_cache_boundaries": boundaries}
        ),
        pooling_params=None,
    )


def test_request_boundaries_align_to_recurrent_chunks():
    align = PREFIX_CACHE_BOUNDARY_ALIGNMENT
    request = _request([align - 1, align + 5, 3 * align, 999, 1000, 5000])
    assert request.prefix_cache_boundaries == (align, 3 * align, 999 // align * align)


class _Tokenizer:
    """ChatML-like template: one token per role marker and content word."""

    def apply_chat_template(
        self,
        messages,
        tools=None,
        chat_template=None,
        add_generation_prompt=False,
        tokenize=True,
        **kwargs,
    ):
        ids = []
        if tools:
            ids += [900] * len(tools)
        for message in messages:
            ids += [100, len(message["role"])]
            ids += [len(word) for word in message["content"].split()]
            ids += [101]
        if add_generation_prompt:
            ids += [100, 9] + ([7, 7] if kwargs.get("enable_thinking") else [8])
        return ids


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("system_words", [60, 61])
def test_chat_boundaries_end_messages_and_system_prompt(thinking, system_words):
    tokenizer = _Tokenizer()
    messages = [
        {"role": "system", "content": "brief " * system_words},
        {"role": "user", "content": "hello there"},
    ]
    kwargs = {"enable_thinking": thinking, "add_generation_prompt": True}
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=thinking
    )
    request = SimpleNamespace(messages=messages, tools=None)
    boundaries = _PrefixCacheBoundaries()(tokenizer, request, prompt, None, kwargs)
    system_end = len(tokenizer.apply_chat_template(messages[:1]))
    last_message_end = len(tokenizer.apply_chat_template(messages))
    # The fake tokenizer adds three tokens for the message markers.
    expected = (
        [system_end, last_message_end] if system_end >= 64 else [last_message_end]
    )
    assert boundaries == expected


def test_chat_boundaries_skip_prompts_that_do_not_match():
    tokenizer = _Tokenizer()
    request = SimpleNamespace(messages=[{"role": "user", "content": "hi"}], tools=None)
    assert _PrefixCacheBoundaries()(tokenizer, request, [1, 2, 3], None, {}) == []


def test_prefix_probes_omit_an_unset_chat_template_for_native_tokenizers():
    class NativeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            if "chat_template" in kwargs:
                raise TypeError(
                    "unsupported apply_chat_template argument: chat_template"
                )
            return _Tokenizer().apply_chat_template(messages, **kwargs)

    tokenizer = NativeTokenizer()
    messages = [
        {"role": "system", "content": "inventory " * 75},
        {"role": "user", "content": "Return only RED."},
    ]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    boundaries = _PrefixCacheBoundaries()(
        tokenizer, SimpleNamespace(messages=messages, tools=None), prompt, None, {}
    )
    assert boundaries == [
        len(tokenizer.apply_chat_template(messages[:1])),
        len(tokenizer.apply_chat_template(messages)),
    ]


def _image(identifier, offset, length):
    return SimpleNamespace(
        identifier=identifier,
        mm_position=SimpleNamespace(offset=offset, length=length),
    )


def test_tail_mm_items_only_reports_items_overlapping_the_tail():
    features = [_image("a", 0, 4), _image("b", 6, 4), _image("c", 20, 4)]
    assert tail_mm_items(features, 4, 12) == (("b", 2),)
    assert tail_mm_items(features, 2, 8) == (("a", -2), ("b", 4))
    assert tail_mm_items(None, 0, 8) == ()


def test_same_placeholder_tokens_with_another_image_do_not_hit():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=4)
    cache = PartialPrefixCache(pool, max_blocks=8)
    tokens = [5, 9, 9, 9, 6]
    tail = tuple(tokens)
    first = [_image("first", 1, 3)]
    key = (None, tail, None, 0, tail_mm_items(first, 0, len(tail)))
    cache.insert(_entry(pool, key, len(tail), 1))
    assert cache.lookup(None, tokens, 0, 5, None, 0, 2, first) is not None
    assert (
        cache.lookup(None, tokens, 0, 5, None, 0, 2, [_image("second", 1, 3)]) is None
    )
    assert cache.lookup(None, tokens, 0, 5, None, 0, 2) is None


def test_snapshot_is_skipped_when_the_pool_is_exhausted():
    # #1483: an unpartitioned pool passes the partition-quota check, so the
    # snapshot copy must also check aggregate free blocks instead of raising.
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )

    full = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float16
    )
    mamba = MambaSpec(
        block_size=16,
        shapes=((1,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        12, [], [KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["m"], mamba)]
    )
    cm = KVCacheManager(config, 1024, 16, partial_prefix_cache=True)
    assert cm.partial_cache is not None
    request = SimpleNamespace(
        request_id="r",
        num_preemptions=0,
        is_finished=lambda: False,
        all_token_ids=list(range(40)),
        block_hashes=[BlockHash(bytes([i])) for i in range(2)],
        cache_salt=None,
        lora_request=None,
        mm_features=[],
    )
    for manager in cm.coordinator.single_type_managers:
        manager.allocate_new_blocks("r", 40, 40)
    leftover = cm.block_pool.get_new_blocks(cm.block_pool.get_num_free_blocks())
    cm._pending_snapshots.append((request, 40, 0))

    cm._materialize_snapshots()

    assert not cm.partial_cache.entries
    assert not cm.take_block_copies()
    cm.block_pool.free_blocks(leftover)


class _StrictUserQueryTokenizer(_Tokenizer):
    """Simulates Qwen3.5/Qwen3-Coder templates that reject query-less renders."""

    def apply_chat_template(
        self,
        messages,
        tools=None,
        chat_template=None,
        add_generation_prompt=False,
        tokenize=True,
        **kwargs,
    ):
        if not any(m.get("role") == "user" for m in messages):
            raise ValueError("No user query found in messages.")
        return super().apply_chat_template(
            messages,
            tools=tools,
            chat_template=chat_template,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )


def test_chat_boundaries_probe_system_prompt_when_single_system_raises():
    tokenizer = _StrictUserQueryTokenizer()
    tool_obj = SimpleNamespace(
        model_dump=lambda exclude_none=True: {
            "type": "function",
            "function": {"name": "read_file"},
        }
    )
    system = {"role": "system", "content": "you are a coding agent " * 13}
    messages_a = [
        system,
        {"role": "user", "content": "inspect main file"},
    ]
    messages_b = [
        system,
        {"role": "user", "content": "run unit suite"},
    ]
    kwargs = {"add_generation_prompt": True}
    prompt_a = tokenizer.apply_chat_template(
        messages_a, tools=[{"name": "read_file"}], add_generation_prompt=True
    )
    prompt_b = tokenizer.apply_chat_template(
        messages_b, tools=[{"name": "read_file"}], add_generation_prompt=True
    )
    req_a = SimpleNamespace(messages=messages_a, tools=[tool_obj])
    req_b = SimpleNamespace(messages=messages_b, tools=[tool_obj])
    finder = _PrefixCacheBoundaries()
    bounds_a = finder(tokenizer, req_a, prompt_a, None, kwargs)
    bounds_b = finder(tokenizer, req_b, prompt_b, None, kwargs)
    assert len(bounds_a) == 2 and len(bounds_b) == 2
    sys_bound = bounds_a[0]
    assert bounds_b[0] == sys_bound
    assert prompt_a[:sys_bound] == prompt_b[:sys_bound]


def test_circular_buffer_group_enables_partial_prefix_cache_and_cow():
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
        SlidingWindowSpec,
    )

    full = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    ring = CircularBufferSpec(
        block_size=8, num_kv_heads=1, head_size=4, head_size_v=0, dtype=torch.float16
    )
    swa = SlidingWindowSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        sliding_window=128,
    )
    mamba = MambaSpec(
        block_size=128,
        shapes=((4,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        64,
        [],
        [
            KVCacheGroupSpec(["qsa"], full),
            KVCacheGroupSpec(["ring"], ring),
            KVCacheGroupSpec(["swa"], swa),
            KVCacheGroupSpec(["gdn"], mamba),
        ],
    )
    cm = KVCacheManager(config, 1024, 128, partial_prefix_cache=True)
    assert cm.partial_cache is not None
    free_initial = cm.block_pool.get_num_free_blocks()

    # Boundary 64 is 64-aligned and divisible by ring.block_size=8, but NOT by
    # partial_block_size=128. CircularBufferManager MUST still snapshot slot 0
    # and copy-on-write on hit!
    def _hasher(req):
        return [
            BlockHash(bytes(x % 256 for x in req.all_token_ids[i : i + 128]))
            for i in range(0, len(req.all_token_ids) // 128 * 128, 128)
        ]

    r1 = Request(
        request_id="r1",
        prompt_token_ids=list(range(100, 180)),
        sampling_params=SamplingParams(
            max_tokens=4, extra_args={"prefix_cache_boundaries": [64]}
        ),
        pooling_params=None,
        block_hasher=_hasher,
    )
    cm.new_step_starts()
    stops = cm.partial_prefix_stops(r1, 0, 80)
    assert stops == (64,)
    assert cm.allocate_slots(r1, 64) is not None
    r1.num_computed_tokens = 64

    # Next step materializes the snapshot at 64 across all 4 groups (0, 1, 2, 3).
    cm.new_step_starts()
    snap_copies, snap_groups = cm.take_block_copies_with_groups()
    assert len(snap_copies) == 4
    assert snap_groups == [0, 1, 2, 3]
    entry = next(iter(cm.partial_cache.entries.values()))
    assert entry.length == 64
    assert entry.copy_last == [True, True, True, True]

    assert cm.allocate_slots(r1, 16) is not None
    r1.num_computed_tokens = 80
    cm.free(r1)

    # Advance step so entry is ready, then hit with r2 sharing first 64 tokens.
    cm.new_step_starts()
    r2 = Request(
        request_id="r2",
        prompt_token_ids=list(range(100, 164)) + [200, 201, 202, 203],
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        block_hasher=_hasher,
    )
    comp_blocks, num_hit = cm.get_computed_blocks(r2)
    assert num_hit == 64
    assert cm.allocate_slots(r2, 4, num_hit, comp_blocks) is not None
    cow_copies, cow_groups = cm.take_block_copies_with_groups()
    assert len(cow_copies) == 4
    assert cow_groups == [0, 1, 2, 3]
    # Ring group's active block is a private CoW copy, not the cache entry's block.
    ring_mgr = cm.coordinator.single_type_managers[1]
    assert len(ring_mgr.req_to_blocks["r2"]) == 1
    assert ring_mgr.req_to_blocks["r2"][0] is not entry.blocks[1][0]

    cm.free(r2)
    for _ in range(4):
        cm.new_step_starts()
    cm.reset_prefix_cache()
    assert cm.block_pool.get_num_free_blocks() == free_initial


def test_chat_boundaries_include_multi_turn_user_fork_boundary():
    tokenizer = _StrictUserQueryTokenizer()
    shared_history = [
        {"role": "system", "content": "you are a coding agent"},
        {"role": "user", "content": "read server module"},
        {"role": "assistant", "content": "calling read tool now"},
    ]
    msg_a = shared_history + [{"role": "user", "content": "audit scheduler loop"}]
    msg_b = shared_history + [{"role": "user", "content": "audit cache eviction"}]
    kwargs = {"add_generation_prompt": True}
    prompt_a = tokenizer.apply_chat_template(msg_a, add_generation_prompt=True)
    prompt_b = tokenizer.apply_chat_template(msg_b, add_generation_prompt=True)
    finder = _PrefixCacheBoundaries()
    bounds_a = finder(
        tokenizer, SimpleNamespace(messages=msg_a, tools=None), prompt_a, None, kwargs
    )
    bounds_b = finder(
        tokenizer, SimpleNamespace(messages=msg_b, tools=None), prompt_b, None, kwargs
    )
    fork_end = len(tokenizer.apply_chat_template(shared_history))
    assert fork_end in bounds_a
    assert fork_end in bounds_b
    assert prompt_a[:fork_end] == prompt_b[:fork_end]


def test_partial_prefix_hit_reclaims_older_lru_entry_under_tight_pool():
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )

    full = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    mamba = MambaSpec(
        block_size=128,
        shapes=((4,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    # 12 blocks total (1 null + 11 usable): two 2-block partial entries + 6 held
    # blocks leave only 1 free block, so CoW hit needs to evict the older LRU!
    config = KVCacheConfig(
        12, [], [KVCacheGroupSpec(["qsa"], full), KVCacheGroupSpec(["gdn"], mamba)]
    )
    cm = KVCacheManager(config, 1024, 128, partial_prefix_cache=True)
    assert cm.partial_cache is not None

    def _hasher(_req):
        return []

    for idx, base in enumerate((100, 300)):
        req = Request(
            request_id=f"seed_{idx}",
            prompt_token_ids=list(range(base, base + 80)),
            sampling_params=SamplingParams(
                max_tokens=4, extra_args={"prefix_cache_boundaries": [64]}
            ),
            pooling_params=None,
            block_hasher=_hasher,
        )
        cm.new_step_starts()
        assert cm.allocate_slots(req, 64) is not None
        req.num_computed_tokens = 64
        cm.new_step_starts()
        cm.take_block_copies_with_groups()
        assert cm.allocate_slots(req, 16) is not None
        req.num_computed_tokens = 80
        cm.free(req)

    for _ in range(4):
        cm.new_step_starts()
    assert len(cm.partial_cache.entries) == 2

    # Leave only 1 free block (not enough for 2-group CoW without evicting seed_0).
    held = cm.block_pool.get_new_blocks(cm.block_pool.get_num_free_blocks() - 1)
    probe = Request(
        request_id="probe",
        prompt_token_ids=list(range(300, 364)) + [901, 902],
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        block_hasher=_hasher,
    )
    _, hit_tokens = cm.get_computed_blocks(probe)
    assert hit_tokens == 64
    assert len(cm.partial_cache.entries) == 1
    cm.block_pool.free_blocks(held)


def test_resuming_past_a_boundary_keeps_its_entry_recent():
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )

    full = FullAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    mamba = MambaSpec(
        block_size=256,
        shapes=((4,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    # 32 blocks: the partial cache holds 8, which is four 2-block entries.
    config = KVCacheConfig(
        32, [], [KVCacheGroupSpec(["qsa"], full), KVCacheGroupSpec(["gdn"], mamba)]
    )
    cm = KVCacheManager(config, 1024, 256, partial_prefix_cache=True)
    cache = cm.partial_cache
    assert cache is not None and cache.max_blocks == 8

    def _new(request_id, tokens, boundaries):
        return Request(
            request_id=request_id,
            prompt_token_ids=tokens,
            sampling_params=SamplingParams(
                max_tokens=4, extra_args={"prefix_cache_boundaries": boundaries}
            ),
            pooling_params=None,
            block_hasher=lambda _req: [],
        )

    def _run(request_id, tokens, boundaries):
        req = _new(request_id, tokens, boundaries)
        done = 0
        for stop in [*boundaries, len(tokens)]:
            cm.new_step_starts()
            cm.take_block_copies_with_groups()
            assert cm.allocate_slots(req, stop - done) is not None
            req.num_computed_tokens = done = stop
        cm.free(req)
        for _ in range(4):
            cm.new_step_starts()
            cm.take_block_copies_with_groups()

    system = list(range(1000, 1064))
    turn = system + list(range(2000, 2130))
    # Conversation A leaves entries at the end of its system prompt (64) and of
    # its first turn (192). Another request follows.
    _run("a1", turn, [64, 192])
    _run("x0", list(range(3000, 3080)), [64])
    # A's second turn resumes from 192, past the end of the system prompt.
    _, hit_tokens = cm.get_computed_blocks(
        _new("a2", turn[:192] + list(range(4000, 4040)), [64, 192])
    )
    assert hit_tokens == 192
    # Two more requests fill the cache. The oldest unused entry is the one of
    # x0, not the system prompt that A has just resumed past.
    _run("x1", list(range(5000, 5080)), [64])
    _run("x2", list(range(6000, 6080)), [64])
    assert cache.num_blocks == 8
    # Conversation B behind the same system prompt still resumes at its end.
    _, hit_tokens = cm.get_computed_blocks(
        _new("b1", system + list(range(7000, 7030)), [64])
    )
    assert hit_tokens == 64


def test_assistant_reasoning_cache_restores_omitted_reasoning_across_turns():
    cache = _AssistantReasoningCache(max_entries=16)
    prior_msgs = [
        {"role": "system", "content": "you are an agent"},
        {"role": "user", "content": "inspect src/wal.py"},
    ]
    # 1. Tool-calling turn recorded with compact JSON arguments, queried with
    # re-formatted JSON arguments and omitted reasoning_content.
    cache.record(
        prior_msgs,
        "",
        [("read_file", '{"path":"src/wal.py","start":1}')],
        "Need to inspect WAL header invariants first.",
        cache_salt="session-a",
        reasoning_ended=True,
    )
    restored = cache.lookup(
        prior_msgs,
        "",
        [
            {
                "id": "call_new_id",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{ "start": 1, "path": "src/wal.py" }',
                },
            }
        ],
        cache_salt="session-a",
    )
    assert restored == "Need to inspect WAL header invariants first."

    # 2. Identical tool call in a different conversation prefix or different
    # cache_salt MUST NOT leak reasoning across turns or sessions (no any_key).
    other_prior_same_tail = [
        {"role": "system", "content": "different repo"},
        {"role": "user", "content": "fix auth bug"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}],
        },
        {"role": "system", "content": "you are an agent"},
        {"role": "user", "content": "inspect src/wal.py"},
    ]
    same_tc = [
        {
            "id": "call_other",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": '{"path":"src/wal.py","start":1}',
            },
        }
    ]
    assert (
        cache.lookup(other_prior_same_tail, "", same_tc, cache_salt="session-a") is None
    )
    assert cache.lookup(prior_msgs, "", same_tc, cache_salt="session-b") is None

    # 3. Prior assistant tool_calls participate in context digest so distinct
    # tool trajectories with identical tool outputs do not collide.
    traj_a = prior_msgs + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "not found"},
    ]
    traj_b = prior_msgs + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": '{"path":"b.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "not found"},
    ]
    cache.record(
        traj_a, "File a.py is missing.", [], "Checked a.py.", cache_salt="session-a"
    )
    assert (
        cache.lookup(traj_a, "File a.py is missing.", [], cache_salt="session-a")
        == "Checked a.py."
    )
    assert (
        cache.lookup(traj_b, "File a.py is missing.", [], cache_salt="session-a")
        is None
    )

    # 4. Length-truncated unfinished thinking turns (reasoning_ended=False or
    # empty content + empty tool_calls) are never cached or fabricated as closed
    # </think> blocks on subsequent turns.
    cache.record(
        prior_msgs,
        "",
        [],
        "Partial truncated reasoning cut off mid-",
        cache_salt="session-a",
        reasoning_ended=False,
    )
    assert cache.lookup(prior_msgs, "", [], cache_salt="session-a") is None
    cache.record(
        prior_msgs,
        "",
        [],
        "Empty output turn",
        cache_salt="session-a",
        reasoning_ended=True,
    )
    assert cache.lookup(prior_msgs, "", [], cache_salt="session-a") is None


def test_decode_ckpt_promotes_64_aligned_output_and_coalesces_warm_tail():
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import RequestStatus

    full = FullAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    ring = CircularBufferSpec(
        block_size=8, num_kv_heads=1, head_size=4, head_size_v=0, dtype=torch.float16
    )
    mamba = MambaSpec(
        block_size=256,
        shapes=((4,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        64,
        [],
        [
            KVCacheGroupSpec(["qsa"], full),
            KVCacheGroupSpec(["ring"], ring),
            KVCacheGroupSpec(["gdn"], mamba),
        ],
    )
    cm = KVCacheManager(
        config,
        2048,
        256,
        partial_prefix_cache=True,
        enable_decode_ckpt=True,
    )
    assert cm.partial_cache is not None
    assert cm._enable_decode_ckpt is True
    free_initial = cm.block_pool.get_num_free_blocks()

    def _hasher(req):
        return [
            BlockHash(bytes(x % 256 for x in req.all_token_ids[i : i + 256]))
            for i in range(0, len(req.all_token_ids) // 256 * 256, 256)
        ]

    # Turn 1: prompt=90 tokens, generates 60 decode tokens -> total=150 -> B64=128.
    t1 = Request(
        request_id="t1",
        prompt_token_ids=list(range(10, 100)),
        sampling_params=SamplingParams(max_tokens=128),
        pooling_params=None,
        block_hasher=_hasher,
    )
    cm.new_step_starts()
    assert cm.allocate_slots(t1, 90) is not None
    assert cm.take_decode_ckpt_mounts() == []
    t1.num_computed_tokens = 90
    t1.append_output_token_ids([500])

    # First decode step mounts ping-pong Mamba checkpoint blocks.
    cm.new_step_starts()
    assert cm.allocate_slots(t1, 1) is not None
    mounts = cm.take_decode_ckpt_mounts()
    assert len(mounts) == 1
    req_id, even_ids, odd_ids = mounts[0]
    assert req_id == "t1" and len(even_ids) == 1 and len(odd_ids) == 1
    even_mamba_id = even_ids[0]  # 128 // 64 == 2 -> parity 0 (even)

    # Simulate decoding past 128 up to 150 tokens and finishing cleanly.
    t1.append_output_token_ids(list(range(501, 560)))
    t1.num_computed_tokens = 149
    t1.status = RequestStatus.FINISHED_STOPPED
    cm.free(t1)

    # Immediate next step (c=1 sequential multi-turn agent): Turn 2 arrives and
    # MUST hit 128 (including 38 decode-generated tokens!) in the SAME step with
    # zero (A->B, B->C) copy chains, and coalesce its near-end gen-prompt tail!
    cm.new_step_starts()
    t2_tokens = list(t1.all_token_ids[:149]) + list(range(700, 740))
    t2 = Request(
        request_id="t2",
        prompt_token_ids=t2_tokens,
        sampling_params=SamplingParams(
            max_tokens=128,
            extra_args={"prefix_cache_boundaries": [len(t2_tokens) - 10]},
        ),
        pooling_params=None,
        block_hasher=_hasher,
    )
    comp_blocks, hit = cm.get_computed_blocks(t2)
    assert hit == 128
    # Warm continuation skips the 10-token generation-prompt split -> 1 prefill step!
    assert cm.partial_prefix_stops(t2, hit, len(t2_tokens)) == ()
    assert cm.allocate_slots(t2, len(t2_tokens) - hit, hit, comp_blocks) is not None
    copies, _ = cm.take_block_copies_with_groups()
    dsts = {dst for _, dst in copies}
    srcs = {src for src, _ in copies}
    assert srcs.isdisjoint(dsts), (
        f"Unexpected chained block copy in same step: {copies}"
    )
    entry = next(iter(cm.partial_cache.entries.values()))
    assert entry.length == 128
    assert entry.blocks[2][0].block_id == even_mamba_id

    # Also verify client abort (FINISHED_ABORTED) promotes odd parity B64=192,
    # while preemption (RUNNING) does NOT promote and leaks zero blocks.
    t2.num_computed_tokens = len(t2_tokens)
    t2.append_output_token_ids([800])
    cm.new_step_starts()
    assert cm.allocate_slots(t2, 1) is not None
    _, _, odd_ids_2 = cm.take_decode_ckpt_mounts()[0]
    t2.append_output_token_ids(list(range(801, 830)))
    t2.num_computed_tokens = 205
    t2.status = RequestStatus.FINISHED_ABORTED
    cm.free(t2)
    cm.new_step_starts()
    cm.take_block_copies_with_groups()
    lengths = sorted(e.length for e in cm.partial_cache.entries.values())
    assert lengths == [128, 192]
    entry_192 = [e for e in cm.partial_cache.entries.values() if e.length == 192][0]
    assert entry_192.blocks[2][0].block_id == odd_ids_2[0]

    for _ in range(4):
        cm.new_step_starts()
    cm.reset_prefix_cache()
    assert cm.block_pool.get_num_free_blocks() == free_initial


def _first_request_then_sibling_hit(system_end, length, budget, block=1024):
    """Prefill a cold prompt the way the scheduler steps it, sparse retention
    and decode checkpoints on, then look up another conversation that shares
    only the system message. Returns (step ends, entry lengths, sibling hit)."""
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )

    full = FullAttentionSpec(
        block_size=block, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    mamba = MambaSpec(
        block_size=block,
        shapes=((4,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        512, [], [KVCacheGroupSpec(["qsa"], full), KVCacheGroupSpec(["gdn"], mamba)]
    )
    cm = KVCacheManager(
        config,
        65536,
        block,
        prefix_cache_retention_interval=0,
        partial_prefix_cache=True,
        enable_decode_ckpt=True,
    )
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block),
        mamba_state_block_size=block,
        use_eagle_block_drop=False,
        mamba_state_retention_interval=0,
        kv_cache_manager=cm,
    )

    def _hasher(req):
        tokens = req.all_token_ids
        parent = req.block_hashes[-1] if req.block_hashes else b""
        hashes = []
        for i in range(
            len(req.block_hashes) * block, len(tokens) // block * block, block
        ):
            content = repr(list(tokens[i : i + block])).encode()
            parent = BlockHash(hashlib.sha256(parent + content).digest())
            hashes.append(parent)
        return hashes

    first = Request(
        request_id="first",
        prompt_token_ids=list(range(length)),
        sampling_params=SamplingParams(
            max_tokens=64,
            # End of the system message, end of the user message.
            extra_args={"prefix_cache_boundaries": [system_end, length - 4]},
        ),
        pooling_params=None,
        block_hasher=_hasher,
    )
    ends = []
    while first.num_computed_tokens < length:
        cm.new_step_starts()
        cm.take_block_copies_with_groups()
        step = Scheduler._mamba_block_aligned_split(
            scheduler, first, min(budget, length - first.num_computed_tokens)
        )
        assert step > 0 and cm.allocate_slots(first, step) is not None
        first.num_computed_tokens += step
        ends.append(first.num_computed_tokens)
    cm.free(first)
    cm.new_step_starts()
    cm.take_block_copies_with_groups()

    sibling = Request(
        request_id="sibling",
        prompt_token_ids=list(range(system_end)) + list(range(90000, 90040)),
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
        block_hasher=_hasher,
    )
    _, hit = cm.get_computed_blocks(sibling)
    entries = sorted(e.length for e in cm.partial_cache.entries.values())
    return ends, entries, hit


@pytest.mark.parametrize("budget", [8192, 3072, 1024])
def test_gen_tail_coalescing_keeps_entry_the_tail_checkpoint_is_past(budget):
    # The prompt ends 6 tokens after a block boundary (34816) and the system
    # message 18 tokens before it. Its entry (34804, stored as 34752) is within
    # 80 tokens of the end, but the tail checkpoint is past the system message:
    # without the entry, a conversation behind the same system message finds
    # no state at all and prefills the whole prompt again.
    ends, entries, hit = _first_request_then_sibling_hit(34804, 34822, budget)
    assert hit == 34752
    assert entries == [34752]
    assert ends[-3:] == [34752, 34816, 34822]


@pytest.mark.parametrize("budget", [8192, 3072, 1024])
def test_gen_tail_coalescing_skips_entry_the_tail_checkpoint_covers(budget):
    # Same distances, but the last block boundary (33792) is before the system
    # message's entry (34680, stored as 34624): the tail checkpoint serves the
    # other conversation, and the entry gets no prefill step of its own.
    ends, entries, hit = _first_request_then_sibling_hit(34680, 34700, budget)
    assert hit == 33792
    assert entries == []
    assert ends[-2:] == [33792, 34700]


def test_partial_prefix_pins_full_parent_blocks_and_deduplicates_swarm_leaders():
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import RequestStatus

    full = FullAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    mamba = MambaSpec(
        block_size=256,
        shapes=((4,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        32,
        [],
        [
            KVCacheGroupSpec(["qsa"], full),
            KVCacheGroupSpec(["gdn"], mamba),
        ],
    )
    cm = KVCacheManager(
        config,
        2048,
        256,
        partial_prefix_cache=True,
        enable_decode_ckpt=True,
    )
    free_initial = cm.block_pool.get_num_free_blocks()

    def _hasher(req):
        return [
            BlockHash(
                bytes(((x * 31 + i) % 256) for x in req.all_token_ids[i : i + 256])
            )
            for i in range(0, len(req.all_token_ids) // 256 * 256, 256)
        ]

    # Swarm burst: leader is prefilling [0..600) with shared system boundary at 384.
    leader_tokens = list(range(100, 700))
    follower_tokens = list(range(100, 484)) + list(range(900, 1020))
    leader = Request(
        request_id="leader",
        prompt_token_ids=leader_tokens,
        sampling_params=SamplingParams(
            max_tokens=32,
            extra_args={"prefix_cache_boundaries": [384]},
        ),
        pooling_params=None,
        block_hasher=_hasher,
    )
    follower = Request(
        request_id="follower",
        prompt_token_ids=follower_tokens,
        sampling_params=SamplingParams(
            max_tokens=32,
            extra_args={"prefix_cache_boundaries": [384]},
        ),
        pooling_params=None,
        block_hasher=_hasher,
    )

    cm.new_step_starts()
    comp_l, hit_l = cm.get_computed_blocks(leader)
    assert hit_l == 0
    stops = cm.partial_prefix_stops(leader, 0, len(leader_tokens))
    assert stops == (384,)
    assert cm.allocate_slots(leader, 384, 0, comp_l) is not None
    # Follower shares both full block [0..256) and partial boundary 384 -> waits!
    assert cm.should_wait_for_inflight_snapshot(follower, [(leader, 0, 384)]) is True

    # Finish leader's 384-token boundary step -> snapshot is usable immediately
    # in the next step AND pins its FullAttention parent block [0..256)!
    leader.num_computed_tokens = 384
    cm.new_step_starts()
    assert cm.allocate_slots(leader, len(leader_tokens) - 384) is not None
    cm.take_block_copies_with_groups()
    leader.num_computed_tokens = len(leader_tokens)
    leader.status = RequestStatus.FINISHED_STOPPED
    cm.free(leader)

    entry_384 = next(iter(cm.partial_cache.entries.values()))
    assert entry_384.length == 384
    assert len(entry_384.pinned_blocks) == 1
    assert entry_384.pinned_blocks[0].ref_cnt >= 1

    # Allocate and free unrelated traffic to churn free_block_queue, then verify
    # follower STILL hits 384 (not degraded or invalidated due to parent eviction)!
    for k in range(6):
        noise = Request(
            request_id=f"noise-{k}",
            prompt_token_ids=[5000 + k * 500 + j for j in range(300)],
            sampling_params=SamplingParams(max_tokens=8),
            pooling_params=None,
            block_hasher=_hasher,
        )
        cm.new_step_starts()
        assert cm.allocate_slots(noise, 300) is not None
        noise.num_computed_tokens = 300
        noise.status = RequestStatus.FINISHED_STOPPED
        cm.free(noise)

    cm.new_step_starts()
    _, hit_f = cm.get_computed_blocks(follower)
    assert hit_f == 384

    cm.reset_prefix_cache()
    assert cm.block_pool.get_num_free_blocks() == free_initial


def test_short_conv_blocks_zeroed_on_alloc_and_decode_ckpt_mount():
    import torch

    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import RequestStatus

    for short_conv_type in (MambaAttentionBackendEnum.SHORT_CONV, "short_conv"):
        full = FullAttentionSpec(
            block_size=256, num_kv_heads=1, head_size=4, dtype=torch.float16
        )
        gdn = MambaSpec(
            block_size=256,
            shapes=((4,), (4, 4)),
            dtypes=(torch.float16, torch.float32),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            mamba_cache_mode="align",
        )
        ple = MambaSpec(
            block_size=256,
            shapes=((13, 16),),
            dtypes=(torch.float16,),
            mamba_type=short_conv_type,
            mamba_cache_mode="align",
        )
        config = KVCacheConfig(
            32,
            [],
            [
                KVCacheGroupSpec(["qsa"], full),
                KVCacheGroupSpec(["gdn"], gdn),
                KVCacheGroupSpec(["ple"], ple),
            ],
        )
        cm = KVCacheManager(
            config,
            2048,
            256,
            partial_prefix_cache=True,
            enable_decode_ckpt=True,
        )
        free_initial = cm.block_pool.get_num_free_blocks()

        req = Request(
            request_id="sc-zero-1",
            prompt_token_ids=list(range(80)),
            sampling_params=SamplingParams(max_tokens=32),
            pooling_params=None,
            block_hasher=lambda _r: [],
        )
        cm.new_step_starts()
        allocated = cm.allocate_slots(req, 80)
        assert allocated is not None
        zero_ids_prefill = set(cm.take_new_block_ids())
        assert allocated.blocks[0][0].block_id in zero_ids_prefill
        assert allocated.blocks[2][0].block_id in zero_ids_prefill
        assert allocated.blocks[1][0].block_id not in zero_ids_prefill

        req.num_computed_tokens = 80
        req.append_output_token_ids([501])
        cm.new_step_starts()
        assert cm.allocate_slots(req, 1) is not None
        mounts = cm.take_decode_ckpt_mounts()
        assert len(mounts) == 1
        _, even_ids, odd_ids = mounts[0]
        zero_ids_decode = set(cm.take_new_block_ids())
        # Group 2 (ple short_conv) is index 1 in _mamba_group_ids=(1, 2).
        assert even_ids[1] in zero_ids_decode
        assert odd_ids[1] in zero_ids_decode
        assert even_ids[0] not in zero_ids_decode

        req.status = RequestStatus.FINISHED_STOPPED
        cm.free(req)
        cm.reset_prefix_cache()
        assert cm.block_pool.get_num_free_blocks() == free_initial


def test_decode_ckpt_duplicate_snapshot_defers_chosen_release():
    import torch

    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import RequestStatus

    full = FullAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    gdn = MambaSpec(
        block_size=256,
        shapes=((4,),),
        dtypes=(torch.float16,),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        32,
        [],
        [
            KVCacheGroupSpec(["qsa"], full),
            KVCacheGroupSpec(["gdn"], gdn),
        ],
    )
    cm = KVCacheManager(
        config,
        2048,
        256,
        partial_prefix_cache=True,
        enable_decode_ckpt=True,
    )
    free_initial = cm.block_pool.get_num_free_blocks()

    prompt = list(range(90))
    out_tail = list(range(900, 950))
    r1 = Request(
        request_id="dup-1",
        prompt_token_ids=list(prompt),
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
        block_hasher=lambda _r: [],
    )
    r2 = Request(
        request_id="dup-2",
        prompt_token_ids=list(prompt),
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
        block_hasher=lambda _r: [],
    )
    cm.new_step_starts()
    assert cm.allocate_slots(r1, 90) is not None
    assert cm.allocate_slots(r2, 90) is not None
    r1.num_computed_tokens = 90
    r2.num_computed_tokens = 90
    r1.append_output_token_ids([899])
    r2.append_output_token_ids([899])

    cm.new_step_starts()
    assert cm.allocate_slots(r1, 1) is not None
    assert cm.allocate_slots(r2, 1) is not None
    mounts = dict((rid, (ev, od)) for rid, ev, od in cm.take_decode_ckpt_mounts())
    r2_even_blk_id = mounts["dup-2"][0][0]

    r1.append_output_token_ids(out_tail)
    r2.append_output_token_ids(out_tail)
    r1.num_computed_tokens = 140
    r2.num_computed_tokens = 140
    r1.status = RequestStatus.FINISHED_STOPPED
    r2.status = RequestStatus.FINISHED_STOPPED
    cm.free(r1)
    cm.free(r2)

    # Next step materializes dup-1 at boundary=128 and skips dup-2 via cache.contains;
    # dup-2's chosen_mamba block must stay held in _deferred_release for 3 steps.
    cm.new_step_starts()
    r2_even_blk = cm.block_pool.blocks[r2_even_blk_id]
    assert r2_even_blk.ref_cnt >= 1
    cm.new_step_starts()
    assert r2_even_blk.ref_cnt >= 1
    cm.new_step_starts()
    assert r2_even_blk.ref_cnt >= 1
    cm.new_step_starts()
    assert r2_even_blk.ref_cnt == 0

    cm.reset_prefix_cache()
    assert cm.block_pool.get_num_free_blocks() == free_initial


def test_spec_decode_crosses_2048_mamba_block_and_hits_full_and_partial_on_turn2():
    import torch

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import RequestStatus

    full = FullAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    mamba = MambaSpec(
        block_size=2048,
        shapes=((4,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        64,
        [],
        [
            KVCacheGroupSpec(["qsa"], full),
            KVCacheGroupSpec(["gdn"], mamba),
        ],
    )
    cm = KVCacheManager(
        config,
        8192,
        256,
        prefix_cache_retention_interval=8192,
        partial_prefix_cache=True,
        enable_decode_ckpt=True,
    )
    free_initial = cm.block_pool.get_num_free_blocks()

    def _hasher(req):
        start = len(req.block_hashes) * 256
        return [
            BlockHash(
                bytes(((x * 131 + i) % 256) for x in req.all_token_ids[i : i + 256])
            )
            for i in range(start, len(req.all_token_ids) // 256 * 256, 256)
        ]

    # Turn 1: prompt=1980 (< 2048), speculative decode steps cross 2048 up to 2120.
    prompt_ids = list(range(1000, 2980))
    t1 = Request(
        request_id="spec-t1",
        prompt_token_ids=prompt_ids,
        sampling_params=SamplingParams(
            max_tokens=256,
            extra_args={"prefix_cache_boundaries": [1975]},
        ),
        pooling_params=None,
        block_hasher=_hasher,
    )
    cm.new_step_starts()
    assert cm.allocate_slots(t1, 1980) is not None
    t1.num_computed_tokens = 1980
    t1.append_output_token_ids([5000])

    cur = 1980
    next_tok = 5001
    while cur < 2120:
        cm.new_step_starts()
        draft = list(range(next_tok, next_tok + 7))
        assert cm.allocate_slots(t1, 1 + len(draft), num_lookahead_tokens=len(draft))
        cm.take_decode_ckpt_mounts()
        t1.num_computed_tokens = cur + 8
        t1.append_output_token_ids(list(range(next_tok, next_tok + 8)))
        cur += 8
        next_tok += 8

    t1.status = RequestStatus.FINISHED_STOPPED
    cm.free(t1)

    cm.new_step_starts()
    t2_tokens = list(t1.all_token_ids[:2120]) + list(range(9000, 9160))
    t2 = Request(
        request_id="spec-t2",
        prompt_token_ids=t2_tokens,
        sampling_params=SamplingParams(
            max_tokens=64,
            extra_args={"prefix_cache_boundaries": [len(t2_tokens) - 5]},
        ),
        pooling_params=None,
        block_hasher=_hasher,
    )
    comp_blocks, hit = cm.get_computed_blocks(t2)
    assert hit == 2112
    assert cm.partial_prefix_stops(t2, hit, len(t2_tokens)) == ()
    assert cm.allocate_slots(t2, len(t2_tokens) - hit, hit, comp_blocks) is not None
    t2.status = RequestStatus.FINISHED_ABORTED
    cm.free(t2)

    for _ in range(4):
        cm.new_step_starts()
    cm.reset_prefix_cache()
    assert cm.block_pool.get_num_free_blocks() == free_initial


def test_partial_cache_dedups_pinned_blocks_and_protects_active_hit_on_eviction():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.partial_prefix_cache import PartialEntry, PartialPrefixCache

    pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=256)
    cache = PartialPrefixCache(block_pool=pool, max_blocks=20)
    parent_a, parent_b, sys_blk, t0, t1_blk, t2_blk = pool.get_new_blocks(6)

    sys_entry = PartialEntry(
        key=(None, (1, 2, 3), None, 0, ()),
        length=3,
        blocks=((sys_blk,),),
        copy_last=(True,),
        ready_step=0,
        pinned_blocks=(),
    )
    cache.insert(sys_entry)
    sys_entry.hit_count = 1

    turn_entries = []
    for i, tail in enumerate((t0, t1_blk, t2_blk)):
        for p in (parent_a, parent_b):
            p.ref_cnt += 1
        ent = PartialEntry(
            key=(None, tuple(range(100 + i)), None, 0, ()),
            length=100 + i,
            blocks=((tail,),),
            copy_last=(True,),
            ready_step=0,
            pinned_blocks=(parent_a, parent_b),
        )
        cache.insert(ent)
        turn_entries.append(ent)
    # 1 (sys_blk) + 3 (tails) + 2 (deduped parent_a, parent_b) == 6 blocks!
    assert cache.num_blocks == 6

    assert cache.evict_one(protected=turn_entries[0]) is True
    assert sys_entry.key in cache.entries
    assert turn_entries[0].key in cache.entries
    assert turn_entries[1].key not in cache.entries
    assert parent_a.ref_cnt == 3 and parent_b.ref_cnt == 3


def test_agent_prefix_boundaries_and_decoded_span_splicing():
    from vllm.entrypoints.openai.chat_completion.serving import (
        _AssistantReasoningCache,
        _PrefixCacheBoundaries,
    )

    class _MockChatTokenizer:
        chat_template = "Supported types are xhigh, high, medium, low"

        def get_vocab(self):
            return {
                "<|im_start|>": 1,
                "<|im_end|>": 2,
                "<think>": 3,
                "</think>": 4,
            }

        def encode(self, text: str, add_special_tokens: bool = False):
            if text == "\n":
                return [10]
            return [100 + (ord(ch) % 90) for ch in text]

        def apply_chat_template(
            self,
            messages,
            tools=None,
            chat_template=None,
            add_generation_prompt=False,
            tokenize=True,
            **kwargs,
        ):
            if kwargs.get("reasoning_effort") in ("max", "minimal", "none"):
                raise ValueError(f"Unsupported effort: {kwargs['reasoning_effort']}")
            ids: list[int] = []
            if tools:
                ids.extend([50] * 140)
            for msg in messages:
                ids.append(1)
                role = msg.get("role", "")
                ids.extend(self.encode(role))
                ids.append(10)
                if role == "assistant":
                    ids.append(3)
                    ids.append(10)
                    rc = (
                        msg.get("reasoning_content") or msg.get("reasoning") or ""
                    ).strip()
                    if rc:
                        ids.extend(self.encode(rc))
                    ids.append(10)
                    ids.append(4)
                    ids.append(10)
                    ids.append(10)
                content = msg.get("content", "")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            ids.extend(self.encode(part.get("text", "")))
                elif isinstance(content, str):
                    ids.extend(
                        self.encode(content.strip() if role == "assistant" else content)
                    )
                if role == "tool":
                    ids.extend(self.encode(msg.get("tool_call_id", "")))
                ids.append(2)
                ids.append(10)
            if add_generation_prompt:
                ids.extend([1, 101, 10, 3, 10])
            return ids

    tok = _MockChatTokenizer()
    bounds = _PrefixCacheBoundaries()
    rcache = _AssistantReasoningCache()

    sys_msg = {
        "role": "system",
        "content": [
            {"type": "text", "text": "S" * 80, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "D" * 40},
        ],
    }
    user_1 = {"role": "user", "content": [{"type": "text", "text": "Inspect repo"}]}
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    kwargs = {"reasoning_effort": "max"}
    t1_msgs = [sys_msg, user_1]
    t1_prompt = tok.apply_chat_template(
        t1_msgs, tools=tools, add_generation_prompt=True, reasoning_effort="xhigh"
    )
    gen_suffix = bounds._generation_prompt(tok, tok.chat_template, kwargs)
    assert gen_suffix == (1, 101, 10, 3, 10)
    b1 = bounds(
        tok,
        None,
        t1_prompt,
        tok.chat_template,
        kwargs,
        messages=t1_msgs,
        tools=tools,
    )
    assert 141 in b1
    assert 228 in b1
    assert len(t1_prompt) - len(gen_suffix) in b1

    decoded_out = [10] + tok.encode("plan") + [10, 4, 10, 10] + tok.encode("OK") + [2]
    rcache.record(
        t1_msgs,
        "OK",
        [],
        "\nplan",
        prompt_token_ids=t1_prompt,
        output_token_ids=decoded_out,
        gen_suffix=gen_suffix,
        im_end_id=2,
        nl_ids=(10,),
    )

    t2_msgs = [
        sys_msg,
        user_1,
        {"role": "assistant", "content": "OK"},
        {"role": "tool", "tool_call_id": "call_1", "content": "file contents"},
    ]
    rerendered_t2 = tok.apply_chat_template(
        [
            sys_msg,
            user_1,
            {"role": "assistant", "content": "OK", "reasoning_content": "\nplan"},
            t2_msgs[3],
        ],
        tools=tools,
        add_generation_prompt=True,
        reasoning_effort="xhigh",
    )
    expected_decode_prefix = list(t1_prompt) + decoded_out + [10]
    assert rerendered_t2[: len(expected_decode_prefix)] != expected_decode_prefix

    spliced_t2 = rcache.splice_prompt_tokens(t2_msgs, rerendered_t2, tok)
    assert spliced_t2[: len(expected_decode_prefix)] == expected_decode_prefix
    b2 = bounds(
        tok,
        None,
        spliced_t2,
        tok.chat_template,
        kwargs,
        messages=t2_msgs,
        tools=tools,
    )
    assert len(expected_decode_prefix) in b2


def test_reasoning_cache_rolling_digests_multimodal_isolation_and_placeholder_shift():
    from dataclasses import dataclass

    from vllm.entrypoints.openai.chat_completion.serving import _AssistantReasoningCache

    @dataclass
    class _FakePlaceholder:
        offset: int
        length: int
        is_embed: object = None

    class _MockTok:
        def get_vocab(self):
            return {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3}

        def encode(self, text: str, add_special_tokens: bool = False):
            return [10] if text == "\n" else [ord(c) for c in text]

    tok = _MockTok()
    rcache = _AssistantReasoningCache()

    img_a_user = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            {"type": "text", "text": "What is in this image?"},
        ],
    }
    img_b_user = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}},
            {"type": "text", "text": "What is in this image?"},
        ],
    }
    assert rcache._context_digest([img_a_user]) != rcache._context_digest([img_b_user])

    prompt_a = [1, 50, 99, 99, 99, 2, 10, 1, 60, 10, 3, 10]
    gen_sfx = (1, 60, 10, 3, 10)
    out_a = [10, 77, 78, 2]  # 4 tokens (1 extra leading newline token)
    rcache.record(
        [img_a_user],
        "A cat",
        [],
        "saw ears",
        prompt_token_ids=prompt_a,
        output_token_ids=out_a,
        gen_suffix=gen_sfx,
        im_end_id=2,
        nl_ids=(10,),
    )
    assert rcache.lookup([img_a_user], "A cat", []) == "saw ears"
    # Distinct image with identical text must NOT collide!
    assert rcache.lookup([img_b_user], "A cat", []) is None

    # Verify O(L) prefix_digests matches _context_digest(messages[:i]) for every i.
    conv = [
        img_a_user,
        {"role": "assistant", "content": "A cat"},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,CCC"},
                },
                {"type": "text", "text": "Compare with this second image"},
            ],
        },
    ]
    rolling = rcache.prefix_digests(conv)
    assert rolling == [rcache._context_digest(conv[:i]) for i in range(len(conv))]

    # Turn 2 has a historical image at offset 2 AND a new image after assistant_1.
    # Re-rendered assistant_1 dropped token 10 (length 8 instead of 9 -> delta = +1).
    rerendered_t2 = (
        [1, 50, 99, 99, 99, 2, 10]  # prefix_len = 7
        + [1, 60, 10, 3, 10, 77, 78, 2, 10]  # 9 tokens -> wait: cached span is 5+4+1=10
        + [1, 50, 88, 88, 88, 88, 2, 10]  # Turn 2 user with 4-token image at 7+9+2=18
        + [1, 60, 10, 3, 10]
    )
    mm_placeholders = {
        "image": [
            _FakePlaceholder(offset=2, length=3),
            _FakePlaceholder(offset=18, length=4),
        ]
    }
    spliced = rcache.splice_prompt_tokens(
        conv, rerendered_t2, tok, mm_placeholders=mm_placeholders
    )
    assert len(spliced) == len(rerendered_t2) + 1
    # Earlier placeholder unchanged; trailing placeholder shifted by +1!
    assert mm_placeholders["image"][0].offset == 2
    assert mm_placeholders["image"][1].offset == 19
    assert spliced[19 : 19 + 4] == [88, 88, 88, 88]


def test_prefix_tokenize_cache_exact_parity_and_incremental_encode():
    from vllm.renderers.base import _PrefixTokenizeCache

    class _CountingChatTokenizer:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def get_vocab(self):
            return {"<|im_start|>": 1000, "<|im_end|>": 1001}

        def encode(self, text: str, **kwargs) -> list[int]:
            self.calls.append(text)
            out: list[int] = []
            idx = 0
            while idx < len(text):
                if text.startswith("<|im_start|>", idx):
                    out.append(1000)
                    idx += len("<|im_start|>")
                elif text.startswith("<|im_end|>", idx):
                    out.append(1001)
                    idx += len("<|im_end|>")
                else:
                    out.append(ord(text[idx]))
                    idx += 1
            return out

    tok = _CountingChatTokenizer()
    cache = _PrefixTokenizeCache(tok)
    assert cache.enabled
    tok.calls.clear()

    sys_part = "<|im_start|>system\n" + ("S" * 1800) + "<|im_end|>\n"
    u1_part = "<|im_start|>user\n" + ("U" * 600) + "<|im_end|>\n"
    gen_part = "<|im_start|>assistant\n<think>\n"
    t1_text = sys_part + u1_part + gen_part

    plan1 = cache.plan(t1_text, {"add_special_tokens": False})
    assert plan1 is not None
    starts1, ckpts1, hit1 = plan1
    assert hit1 == -1
    ids1 = tok.encode(t1_text, add_special_tokens=False)
    cache.record_full(starts1, ckpts1, ids1)
    assert len(tok.calls) == 1

    # Turn 2 appends assistant_1 + tool_1 + gen_part; prefix cache must hit sys+u1!
    a1_part = "<|im_start|>assistant\n<think>\nok\n</think>\nhi<|im_end|>\n"
    u2_part = "<|im_start|>user\nfollow up<|im_end|>\n"
    t2_text = sys_part + u1_part + a1_part + u2_part + gen_part

    tok.calls.clear()
    plan2 = cache.plan(t2_text, {"add_special_tokens": False})
    assert plan2 is not None
    starts2, ckpts2, hit2 = plan2
    assert hit2 >= 0
    _, hit_pos, hit_digest = ckpts2[hit2]
    assert hit_pos == len(sys_part + u1_part)
    tail_ids = tok.encode(t2_text[hit_pos:], add_special_tokens=False)
    assert tok.calls == [a1_part + u2_part + gen_part]
    ids2 = cache.lookup(hit_digest) + tail_ids
    cache.record_full(starts2, ckpts2, ids2, hit2)

    ref_tok = _CountingChatTokenizer()
    assert ids2 == ref_tok.encode(t2_text, add_special_tokens=False)


def test_sm70_vision_default_unlimited_images_and_vit_sdpa_order():
    from vllm.config.multimodal import UNLIMITED_MM_ITEMS_PER_PROMPT, MultiModalConfig
    from vllm.platforms.cuda import CudaPlatform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    mm = MultiModalConfig()
    assert mm.get_limit_per_prompt("image") == UNLIMITED_MM_ITEMS_PER_PROMPT
    backends = CudaPlatform.get_supported_vit_attn_backends()
    assert AttentionBackendEnum.TORCH_SDPA in backends


def test_splice_hashes_the_prompt_once_for_many_recorded_answers(monkeypatch):
    """An agent conversation of many answers the engine generated: every answer's
    decoded span is spliced back, and the prompt's token ids are hashed once for
    all of them, not once per earlier answer (which grows with the square of the
    conversation)."""
    from vllm.entrypoints.openai.chat_completion import serving as chat_serving

    im_start, im_end, think, end_think, nl = 1, 2, 3, 4, 10
    roles = {"system": 201, "user": 202, "assistant": 203}

    class _Tokenizer:
        def get_vocab(self):
            return {
                "<|im_start|>": im_start,
                "<|im_end|>": im_end,
                "<think>": think,
                "</think>": end_think,
            }

        def encode(self, text: str, add_special_tokens: bool = False):
            if text == "\n":
                return [nl]
            return [100 + (ord(ch) % 90) for ch in text]

    tok = _Tokenizer()
    gen_suffix = (im_start, roles["assistant"], nl, think, nl)

    def render(messages):
        # Like templates that drop earlier turns' reasoning: an empty think block.
        ids: list[int] = []
        for msg in messages:
            ids += [im_start, roles[msg["role"]], nl]
            if msg["role"] == "assistant":
                ids += [think, nl, nl, end_think, nl, nl]
            ids += tok.encode(msg["content"]) + [im_end, nl]
        return ids + list(gen_suffix)

    rcache = _AssistantReasoningCache()
    messages = [{"role": "system", "content": "S" * 300}]
    expected = [im_start, roles["system"], nl] + tok.encode("S" * 300) + [im_end, nl]
    for turn in range(12):
        user = {"role": "user", "content": f"step {turn} " + "u" * 200}
        messages.append(user)
        expected += [im_start, roles["user"], nl]
        expected += tok.encode(user["content"]) + [im_end, nl]
        prompt = rcache.splice_prompt_tokens(messages, render(messages), tok)
        assert prompt == expected + list(gen_suffix)
        answer = f"done {turn}"
        output = [nl] + tok.encode(f"plan {turn}") + [nl, end_think, nl, nl]
        output += tok.encode(answer) + [im_end]
        rcache.record(
            messages,
            answer,
            [],
            f"plan {turn}",
            prompt_token_ids=prompt,
            output_token_ids=output,
            gen_suffix=gen_suffix,
            im_end_id=im_end,
            nl_ids=(nl,),
        )
        messages.append({"role": "assistant", "content": answer})
        expected += list(gen_suffix) + output + [nl]
    messages.append({"role": "user", "content": "last"})
    expected += [im_start, roles["user"], nl] + tok.encode("last") + [im_end, nl]

    hashed: list[int] = []
    blake2b = hashlib.blake2b

    class _CountingBlake2b:
        def __init__(self, data=b"", **kwargs):
            hashed.append(len(data))
            self._h = blake2b(data, **kwargs)

        def update(self, data):
            hashed.append(len(data))
            self._h.update(data)

        def digest(self):
            return self._h.digest()

        def hexdigest(self):
            return self._h.hexdigest()

    monkeypatch.setattr(
        chat_serving, "hashlib", SimpleNamespace(blake2b=_CountingBlake2b)
    )
    rcache.prefix_digests(messages)
    message_bytes = sum(hashed)
    hashed.clear()
    spliced = rcache.splice_prompt_tokens(messages, render(messages), tok)
    assert spliced == expected + list(gen_suffix)
    # Token ids are hashed as int32, so once over the prompt is 4 bytes a token.
    assert sum(hashed) - message_bytes <= 4 * len(spliced)

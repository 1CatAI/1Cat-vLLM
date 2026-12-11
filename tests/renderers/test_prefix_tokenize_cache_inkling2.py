"""Unit parity tests for Inkling-2 opt-in _PrefixTokenizeCache."""

from __future__ import annotations

import asyncio
import os
from array import array

import pytest
from transformers import AutoTokenizer

from vllm.inputs import TextPrompt
from vllm.renderers.base import BaseRenderer, _PrefixTokenizeCache
from vllm.renderers.params import TokenizeParams

MODEL_PATH = "/mnt/shared/v100-llm-models/Inkling-2-Mini-NVFP4"


@pytest.fixture(scope="module")
def inkling_tok():
    if not os.path.exists(MODEL_PATH):
        pytest.skip(f"Local checkpoint not available in CI: {MODEL_PATH}")
    return AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)


def _run_cached_encode(
    cache: _PrefixTokenizeCache,
    tok,
    text: str,
    encode_kwargs: dict | None = None,
) -> tuple[list[int], int]:
    """Mirror BaseRenderer._tokenize_prompt's exact _PrefixTokenizeCache flow."""
    if encode_kwargs is None:
        encode_kwargs = {"truncation": False, "add_special_tokens": False}
    plan = cache.plan(text, encode_kwargs)
    if plan is not None:
        starts, checkpoints, hit_idx = plan
        if hit_idx >= 0:
            _, hit_pos, hit_digest = checkpoints[hit_idx]
            prefix_ids = cache.lookup(hit_digest)
            tail_ids = tok.encode(
                text[hit_pos:], truncation=False, add_special_tokens=False
            )
            ids = prefix_ids + list(tail_ids)
            cache.record_full(starts, checkpoints, ids, hit_idx)
        else:
            ids = list(tok.encode(text, truncation=False, add_special_tokens=False))
            cache.record_full(starts, checkpoints, ids)
        max_len = encode_kwargs.get("max_length")
        if encode_kwargs.get("truncation") and max_len is not None:
            ids = ids[:max_len]
        return ids, hit_idx
    return list(tok.encode(text, **encode_kwargs)), -2


def _make_long_padding(tag: str = "alpha", reps: int = 80) -> str:
    return (
        f"def fn_{tag}(x, y):\n    return (x + y) * 1.0001  # 🚀 café 日本語\n"
    ) * reps


def test_default_flag_off_keeps_inkling_disabled(inkling_tok, monkeypatch):
    monkeypatch.delenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", raising=False)
    cache = _PrefixTokenizeCache(inkling_tok)
    assert cache.enabled is False
    assert cache._delim is None
    assert cache._im_start_id is None

    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "0")
    cache0 = _PrefixTokenizeCache(inkling_tok)
    assert cache0.enabled is False


def test_opt_in_flag_enables_end_message_delim(inkling_tok, monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    cache = _PrefixTokenizeCache(inkling_tok)
    assert cache.enabled is True
    assert cache._delim == "<|end_message|>"
    assert cache._im_start_id == 200010


def test_multiturn_append_whitespace_unicode_code_parity(inkling_tok, monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    cache = _PrefixTokenizeCache(inkling_tok)

    msgs = [
        {"role": "system", "content": "You are a precise coding assistant."},
        {"role": "user", "content": "Context:\n" + _make_long_padding("t1", 90)},
    ]
    r1 = inkling_tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    ids1, hit1 = _run_cached_encode(cache, inkling_tok, r1)
    assert hit1 == -1  # cold miss, recorded checkpoints
    assert ids1 == inkling_tok.encode(r1, add_special_tokens=False)

    turns = [
        ("Ack turn 1.\n\n", "  leading spaces + `code()` + 🚀 café 日本語"),
        ("```python\nx = 1\n```", "\n\ttabbed trailing newline\n"),
        ('{"key": "val", "n": 42}', "Final question?"),
        ("", "Empty assistant turn above!"),
    ]
    for asst, usr in turns:
        msgs = msgs + [
            {"role": "assistant", "content": asst},
            {"role": "user", "content": usr},
        ]
        rendered = inkling_tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        ids, hit_idx = _run_cached_encode(cache, inkling_tok, rendered)
        expected = inkling_tok.encode(rendered, add_special_tokens=False)
        assert hit_idx >= 0, "Expected warm prefix cache hit on appended turn"
        assert ids == expected


def test_tools_and_tool_calls_and_schema_mutation(inkling_tok, monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    cache = _PrefixTokenizeCache(inkling_tok)

    tools_v1 = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    tools_v2 = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk (v2 schema changed).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        }
    ]

    msgs = [
        {
            "role": "system",
            "content": "Agent system prompt.\n" + _make_long_padding("sys", 60),
        },
        {"role": "user", "content": "Inspect main.py"},
    ]
    r1 = inkling_tok.apply_chat_template(
        msgs, tools=tools_v1, tokenize=False, add_generation_prompt=True
    )
    ids1, hit1 = _run_cached_encode(cache, inkling_tok, r1)
    assert hit1 == -1
    assert ids1 == inkling_tok.encode(r1, add_special_tokens=False)

    msgs2 = msgs + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "main.py"}},
                }
            ],
        },
        {"role": "tool", "name": "read_file", "content": "print('hello world')"},
    ]
    r2 = inkling_tok.apply_chat_template(
        msgs2, tools=tools_v1, tokenize=False, add_generation_prompt=True
    )
    ids2, hit2 = _run_cached_encode(cache, inkling_tok, r2)
    assert hit2 >= 0
    assert ids2 == inkling_tok.encode(r2, add_special_tokens=False)

    # Mutate tool schema -> must still produce exact token IDs
    r3 = inkling_tok.apply_chat_template(
        msgs2, tools=tools_v2, tokenize=False, add_generation_prompt=True
    )
    ids3, _ = _run_cached_encode(cache, inkling_tok, r3)
    assert ids3 == inkling_tok.encode(r3, add_special_tokens=False)


def test_reasoning_effort_switch_parity(inkling_tok, monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    cache = _PrefixTokenizeCache(inkling_tok)

    msgs = [
        {"role": "system", "content": "System prompt."},
        {"role": "user", "content": _make_long_padding("re", 80)},
    ]
    for effort in ("high", "low", "none", "high"):
        r = inkling_tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        ids, _ = _run_cached_encode(cache, inkling_tok, r)
        assert ids == inkling_tok.encode(r, add_special_tokens=False)


def test_edited_earlier_turn_and_branched_conversations(inkling_tok, monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    cache = _PrefixTokenizeCache(inkling_tok)

    base = [
        {"role": "system", "content": "System."},
        {"role": "user", "content": "Turn 1:\n" + _make_long_padding("t1", 60)},
        {"role": "assistant", "content": "Reply 1."},
        {"role": "user", "content": "Turn 2 original message."},
    ]
    r_base = inkling_tok.apply_chat_template(
        base, tokenize=False, add_generation_prompt=True
    )
    ids_base, _ = _run_cached_encode(cache, inkling_tok, r_base)
    assert ids_base == inkling_tok.encode(r_base, add_special_tokens=False)

    # Edit Turn 1 (same length and different length)
    edited_same = list(base)
    edited_same[1] = {
        "role": "user",
        "content": "Turn 1:\n" + _make_long_padding("t9", 60),
    }
    r_es = inkling_tok.apply_chat_template(
        edited_same, tokenize=False, add_generation_prompt=True
    )
    ids_es, _ = _run_cached_encode(cache, inkling_tok, r_es)
    assert ids_es == inkling_tok.encode(r_es, add_special_tokens=False)

    edited_diff = list(base)
    edited_diff[3] = {"role": "user", "content": "Turn 2 COMPLETELY DIFFERENT EDIT!"}
    r_ed = inkling_tok.apply_chat_template(
        edited_diff, tokenize=False, add_generation_prompt=True
    )
    ids_ed, hit_ed = _run_cached_encode(cache, inkling_tok, r_ed)
    assert hit_ed >= 0  # hits checkpoint before Turn 2!
    assert ids_ed == inkling_tok.encode(r_ed, add_special_tokens=False)

    # Two distinct branches off `base`
    branch_a = base + [
        {"role": "assistant", "content": "Branch A reply"},
        {"role": "user", "content": "Branch A follow-up"},
    ]
    branch_b = base + [
        {"role": "assistant", "content": "Branch B reply"},
        {"role": "user", "content": "Branch B follow-up"},
    ]
    for br in (branch_a, branch_b):
        rb = inkling_tok.apply_chat_template(
            br, tokenize=False, add_generation_prompt=True
        )
        ids_b, hit_b = _run_cached_encode(cache, inkling_tok, rb)
        assert hit_b >= 0
        assert ids_b == inkling_tok.encode(rb, add_special_tokens=False)


def test_literal_delimiter_in_user_content(inkling_tok, monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    cache = _PrefixTokenizeCache(inkling_tok)

    msgs = [
        {"role": "system", "content": "System."},
        {
            "role": "user",
            "content": _make_long_padding("lit", 70)
            + "\nNote: the special token is literally <|end_message|> in this doc.\n",
        },
    ]
    r1 = inkling_tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    ids1, _ = _run_cached_encode(cache, inkling_tok, r1)
    assert ids1 == inkling_tok.encode(r1, add_special_tokens=False)

    msgs2 = msgs + [
        {"role": "assistant", "content": "Understood <|end_message|>."},
        {"role": "user", "content": "Continue."},
    ]
    r2 = inkling_tok.apply_chat_template(
        msgs2, tokenize=False, add_generation_prompt=True
    )
    ids2, _ = _run_cached_encode(cache, inkling_tok, r2)
    assert ids2 == inkling_tok.encode(r2, add_special_tokens=False)


def test_short_text_and_add_special_tokens_and_truncation(inkling_tok, monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    cache = _PrefixTokenizeCache(inkling_tok)

    short_msgs = [{"role": "user", "content": "hi"}]
    r_short = inkling_tok.apply_chat_template(
        short_msgs, tokenize=False, add_generation_prompt=True
    )
    assert cache.plan(r_short, {"add_special_tokens": False}) is None

    long_msgs = [{"role": "user", "content": _make_long_padding("tr", 70)}]
    r_long = inkling_tok.apply_chat_template(
        long_msgs, tokenize=False, add_generation_prompt=True
    )
    assert cache.plan(r_long, {"add_special_tokens": True}) is None

    ids_trunc, _ = _run_cached_encode(
        cache,
        inkling_tok,
        r_long,
        {"truncation": True, "max_length": 500, "add_special_tokens": False},
    )
    expected_trunc = inkling_tok.encode(r_long, add_special_tokens=False)[:500]
    assert ids_trunc == expected_trunc


# ---------------------------------------------------------------------------
# Hardening & production-path tests (Option 2)
# ---------------------------------------------------------------------------

QWEN4_MODEL_PATH = "/mnt/shared/v100-llm-models/Qwen4-35B-A3B-NVFP4"


class _AsyncTokAdapter:
    def __init__(self, tok):
        self._tok = tok

    async def encode(self, text: str, **kwargs):
        return self._tok.encode(text, **kwargs)


class _MinimalRenderer(BaseRenderer):
    """Minimal concrete BaseRenderer to exercise real _tokenize_prompt[_async]."""

    def __init__(self, tok):
        self.tokenizer = tok
        self._prefix_tok_cache = _PrefixTokenizeCache(tok)
        self._async_tok = _AsyncTokAdapter(tok)

    def get_tokenizer(self):
        return self.tokenizer

    def get_async_tokenizer(self):
        return self._async_tok

    def render_messages(self, messages, params):
        raise NotImplementedError

    async def render_messages_async(self, messages, params):
        raise NotImplementedError


def test_production_tokenize_prompt_sync_and_async_interleaved(
    inkling_tok, monkeypatch
):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    renderer = _MinimalRenderer(inkling_tok)
    assert renderer._prefix_tok_cache.enabled is True

    lookup_hits = 0
    orig_lookup = renderer._prefix_tok_cache.lookup

    def spy_lookup(digest: bytes):
        nonlocal lookup_hits
        lookup_hits += 1
        return orig_lookup(digest)

    monkeypatch.setattr(renderer._prefix_tok_cache, "lookup", spy_lookup)

    tok_params = TokenizeParams(
        max_total_tokens=1_048_576,
        max_output_tokens=16,
        add_special_tokens=False,
    )

    sess_a = [
        {"role": "system", "content": "Session A system."},
        {"role": "user", "content": "A1:\n" + _make_long_padding("sa", 70)},
    ]
    sess_b = [
        {"role": "system", "content": "Session B system."},
        {"role": "user", "content": "B1:\n" + _make_long_padding("sb", 70)},
    ]

    # Sync cold prime for Session A and Session B
    ra1 = inkling_tok.apply_chat_template(
        sess_a, tokenize=False, add_generation_prompt=True
    )
    rb1 = inkling_tok.apply_chat_template(
        sess_b, tokenize=False, add_generation_prompt=True
    )
    out_a1 = renderer._tokenize_prompt(TextPrompt(prompt=ra1), tok_params)
    out_b1 = renderer._tokenize_prompt(TextPrompt(prompt=rb1), tok_params)
    assert out_a1["prompt_token_ids"] == inkling_tok.encode(
        ra1, add_special_tokens=False
    )
    assert out_b1["prompt_token_ids"] == inkling_tok.encode(
        rb1, add_special_tokens=False
    )
    assert lookup_hits == 0

    # Interleaved warm appends through BOTH sync and async production paths
    sess_a2 = sess_a + [
        {"role": "assistant", "content": "A1 reply."},
        {"role": "user", "content": "A2 follow-up."},
    ]
    sess_b2 = sess_b + [
        {"role": "assistant", "content": "B1 reply."},
        {"role": "user", "content": "B2 follow-up."},
    ]
    sess_a_edit = [
        sess_a[0],
        {"role": "user", "content": "A1 EDITED:\n" + _make_long_padding("sa_edit", 70)},
    ]
    sess_a_branch = sess_a + [
        {"role": "assistant", "content": "A1 alt branch."},
        {"role": "user", "content": "A2 branch follow-up."},
    ]

    ra2 = inkling_tok.apply_chat_template(
        sess_a2, tokenize=False, add_generation_prompt=True
    )
    rb2 = inkling_tok.apply_chat_template(
        sess_b2, tokenize=False, add_generation_prompt=True
    )
    rae = inkling_tok.apply_chat_template(
        sess_a_edit, tokenize=False, add_generation_prompt=True
    )
    rab = inkling_tok.apply_chat_template(
        sess_a_branch, tokenize=False, add_generation_prompt=True
    )

    # Sync hits on A2 and B2
    out_a2 = renderer._tokenize_prompt(TextPrompt(prompt=ra2), tok_params)
    assert out_a2["prompt_token_ids"] == inkling_tok.encode(
        ra2, add_special_tokens=False
    )
    assert lookup_hits == 1

    out_b2 = renderer._tokenize_prompt(TextPrompt(prompt=rb2), tok_params)
    assert out_b2["prompt_token_ids"] == inkling_tok.encode(
        rb2, add_special_tokens=False
    )
    assert lookup_hits == 2

    # Async hits on edited A and branched A
    async def _run_async():
        out_ae = await renderer._tokenize_prompt_async(
            TextPrompt(prompt=rae), tok_params
        )
        out_ab = await renderer._tokenize_prompt_async(
            TextPrompt(prompt=rab), tok_params
        )
        return out_ae, out_ab

    out_ae, out_ab = asyncio.run(_run_async())
    assert out_ae["prompt_token_ids"] == inkling_tok.encode(
        rae, add_special_tokens=False
    )
    assert out_ab["prompt_token_ids"] == inkling_tok.encode(
        rab, add_special_tokens=False
    )
    # Both rae (hits system-message boundary) and rab (hits A1 boundary) hit cache!
    assert lookup_hits >= 4


@pytest.mark.skipif(
    not os.path.exists(QWEN4_MODEL_PATH),
    reason="Local Qwen4 checkpoint not available in CI",
)
def test_qwen4_im_start_regression_unaffected(monkeypatch):
    qwen_tok = AutoTokenizer.from_pretrained(QWEN4_MODEL_PATH, trust_remote_code=True)
    for flag in ("0", "1"):
        monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", flag)
        cache = _PrefixTokenizeCache(qwen_tok)
        assert cache.enabled is True
        assert cache._delim == "<|im_start|>"
        assert cache._im_start_id == qwen_tok.get_vocab()["<|im_start|>"]

        msgs = [
            {"role": "system", "content": "You are Qwen."},
            {"role": "user", "content": _make_long_padding("qwen", 80)},
        ]
        r1 = qwen_tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        ids1, hit1 = _run_cached_encode(cache, qwen_tok, r1)
        assert hit1 == -1
        assert ids1 == qwen_tok.encode(r1, add_special_tokens=False)

        msgs2 = msgs + [
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "Next step."},
        ]
        r2 = qwen_tok.apply_chat_template(
            msgs2, tokenize=False, add_generation_prompt=True
        )
        ids2, hit2 = _run_cached_encode(cache, qwen_tok, r2)
        assert hit2 >= 0
        assert ids2 == qwen_tok.encode(r2, add_special_tokens=False)


class _MockDualTok:
    """Mock tokenizer where both <|im_start|> and <|end_message|> are atomic."""

    def __init__(self, special_tokens: list[str]):
        self._vocab = {"<|im_start|>": 1001, "<|end_message|>": 1002}
        self.all_special_tokens = special_tokens

    def get_vocab(self):
        return self._vocab

    def encode(self, text: str, add_special_tokens: bool = False, **kwargs):
        out: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_start|>", i):
                out.append(1001)
                i += len("<|im_start|>")
            elif text.startswith("<|end_message|>", i):
                out.append(1002)
                i += len("<|end_message|>")
            else:
                out.append(ord(text[i]))
                i += 1
        return out


def test_dual_delimiter_precedence_prefers_im_start(monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    tok = _MockDualTok(special_tokens=["<|im_start|>", "<|end_message|>"])
    cache = _PrefixTokenizeCache(tok)
    assert cache.enabled is True
    assert cache._delim == "<|im_start|>"
    assert cache._im_start_id == 1001


def test_non_special_end_message_rejected(monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")

    class _MockEndOnlyTok(_MockDualTok):
        def __init__(self):
            self._vocab = {"<|end_message|>": 1002}
            self.all_special_tokens = []  # NOT registered as a special token!

    cache = _PrefixTokenizeCache(_MockEndOnlyTok())
    assert cache.enabled is False
    assert cache._delim is None


def test_memory_cap_under_long_context_churn(inkling_tok, monkeypatch):
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    # Default cap: 16_777_216 uint32 tokens (64 MiB)
    cache = _PrefixTokenizeCache(inkling_tok)
    assert cache._max_total_tokens == 16_777_216

    chunk_len = 887_000
    dummy = [1] * chunk_len
    for i in range(30):
        digest = i.to_bytes(16, "big")
        cache._put(digest, dummy)
        assert cache._total_tokens <= cache._max_total_tokens
        assert cache._total_tokens == sum(len(v) for v in cache._entries.values())

    # 16_777_216 // 887_000 == 18 entries max retained (~61.0 MiB <= 64 MiB)
    assert len(cache._entries) == 18
    # Oldest entries evicted, newest entry retained
    assert (0).to_bytes(16, "big") not in cache._entries
    assert (29).to_bytes(16, "big") in cache._entries
    # Verify only bytes keys & array('I') values (no retained prompt strings)
    for k, v in cache._entries.items():
        assert isinstance(k, bytes) and len(k) == 16
        assert isinstance(v, array) and v.typecode == "I"

    # Oversized single entry (> max_total_tokens) is safely ignored
    prev_total = cache._total_tokens
    cache._put((999).to_bytes(16, "big"), [1] * (cache._max_total_tokens + 1))
    assert (999).to_bytes(16, "big") not in cache._entries
    assert cache._total_tokens == prev_total


def _build_ci_portable_bpe_tokenizer():
    """Build a real Rust-backed HuggingFace PreTrainedTokenizerFast (ByteLevel BPE)
    in memory with <|end_message|> registered as a special token — zero network
    or checkpoint dependencies for required CI differential testing.
    """
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=512,
        special_tokens=[
            "<|unk|>",
            "<|message_system|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|content_text|>",
            "<|end_message|>",
        ],
    )
    corpus = [
        "def step_kernel(a, b, idx): return (a * 1.0001 + b) / (idx + 1)",
        "hello world foo bar baz 0123456789 {}[]()\"':;,./?!\n\t",
        "Session A system prompt. Session B follow-up turn. Edited branch.",
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.add_special_tokens([AddedToken("<|end_message|>", special=True)])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        additional_special_tokens=["<|end_message|>"],
    )


def test_ci_portable_real_bpe_sync_and_async_differential(monkeypatch):
    """Required CI-portable differential test (real Rust BPE tokenizer, no
    local checkpoint required): verifies sync & async _tokenize_prompt parity,
    actual cache hits, interleaved sessions, edits, branches, and literal
    <|end_message|> delimiters, plus Qwen policy isolation (None cap).
    """
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    bpe_tok = _build_ci_portable_bpe_tokenizer()
    renderer = _MinimalRenderer(bpe_tok)
    cache = renderer._prefix_tok_cache
    assert cache.enabled is True
    assert cache._delim == "<|end_message|>"
    assert cache._max_total_tokens == 16_777_216

    hits = 0
    orig_lookup = cache.lookup

    def spy_lookup(digest: bytes):
        nonlocal hits
        hits += 1
        return orig_lookup(digest)

    monkeypatch.setattr(cache, "lookup", spy_lookup)

    tok_params = TokenizeParams(
        max_total_tokens=1_048_576,
        max_output_tokens=16,
        add_special_tokens=False,
    )
    pad_a = ("def fn_a(x): return x + 1\n") * 120
    pad_b = ("def fn_b(y): return y * 2\n") * 120
    a1 = (
        "<|message_system|><|content_text|>SysA<|end_message|>"
        f"<|message_user|><|content_text|>{pad_a}<|end_message|>"
    )
    b1 = (
        "<|message_system|><|content_text|>SysB<|end_message|>"
        f"<|message_user|><|content_text|>{pad_b}<|end_message|>"
    )
    a2 = (
        a1 + "<|message_model|><|content_text|>Ok literal <|end_message|> "
        "inside<|end_message|><|message_user|><|content_text|>Next A<|end_message|>"
    )
    b2 = (
        b1 + "<|message_model|><|content_text|>Ok B<|end_message|>"
        "<|message_user|><|content_text|>Next B<|end_message|>"
    )

    # Cold primes
    assert renderer._tokenize_prompt(TextPrompt(prompt=a1), tok_params)[
        "prompt_token_ids"
    ] == bpe_tok.encode(a1, add_special_tokens=False)
    assert renderer._tokenize_prompt(TextPrompt(prompt=b1), tok_params)[
        "prompt_token_ids"
    ] == bpe_tok.encode(b1, add_special_tokens=False)
    assert hits == 0

    # Sync + async warm hits (interleaved, with literal delimiter in a2)
    assert renderer._tokenize_prompt(TextPrompt(prompt=a2), tok_params)[
        "prompt_token_ids"
    ] == bpe_tok.encode(a2, add_special_tokens=False)
    assert hits == 1

    out_b2 = asyncio.run(
        renderer._tokenize_prompt_async(TextPrompt(prompt=b2), tok_params)
    )
    assert out_b2["prompt_token_ids"] == bpe_tok.encode(b2, add_special_tokens=False)
    assert hits == 2


def test_qwen_cache_policy_unchanged_no_token_cap(monkeypatch):
    """Verify Qwen (<|im_start|>) keeps max_total_tokens=None (unchanged policy)."""
    monkeypatch.setenv("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "1")
    tok = _MockDualTok(special_tokens=["<|im_start|>", "<|end_message|>"])
    cache = _PrefixTokenizeCache(tok)
    assert cache._delim == "<|im_start|>"
    assert cache._max_total_tokens is None

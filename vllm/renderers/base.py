# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import hashlib
import os
import time
from abc import ABC, abstractmethod
from array import array
from collections import OrderedDict
from collections.abc import Awaitable, Iterable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Generic, overload

from typing_extensions import TypeVar

from vllm.inputs import (
    EmbedsInput,
    EmbedsPrompt,
    EncoderDecoderInput,
    EngineInput,
    MultiModalDataDict,
    MultiModalInput,
    MultiModalUUIDDict,
    SingletonInput,
    TextPrompt,
    TokensInput,
    TokensPrompt,
    build_enc_dec_input,
    embeds_input,
    split_enc_dec_input,
    tokens_input,
)
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY as mm_registry
from vllm.multimodal.cache import (
    BaseMultiModalProcessorCache,
    ShmCacheReference,
    take_cache_references,
)
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.parse import (
    MultiModalDataItems,
    MultiModalUUIDItems,
    parse_mm_uuids,
)
from vllm.multimodal.processing import BaseMultiModalProcessor
from vllm.multimodal.processing import ProcessorInputs as MMProcessorInputs
from vllm.multimodal.registry import MultiModalTimingRegistry
from vllm.tokenizers import TokenizerLike
from vllm.utils.async_utils import (
    AsyncMicrobatchTokenizer,
    make_async,
)
from vllm.utils.counter import AtomicCounter
from vllm.utils.torch_utils import set_default_torch_num_threads
from vllm.v1.metrics.stats import MultiModalCacheStats

from .embed_utils import safe_load_prompt_embeds
from .inputs import (
    DictPrompt,
    EncoderDecoderDictPrompt,
    EncoderDecoderTokPrompt,
    SingletonDictPrompt,
    SingletonTokPrompt,
    TokPrompt,
)
from .inputs.preprocess import extract_target_prompt
from .params import ChatParams, TokenizeParams

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.entrypoints.chat_utils import (
        ChatCompletionMessageParam,
        ConversationMessage,
    )

logger = init_logger(__name__)


_T = TypeVar("_T", bound=TokenizerLike, default=TokenizerLike)


class _PrefixTokenizeCache:
    """Bounded LRU cache of BPE token IDs up to ``<|im_start|>`` boundaries.

    When ``<|im_start|>`` is verified at startup to be an atomic special token
    that never merges across its left boundary, ``encode(text[:pos] +
    text[pos:], add_special_tokens=False)`` equals ``encode(text[:pos],
    add_special_tokens=False) + encode(text[pos:], add_special_tokens=False)``.
    Multi-turn agent sessions therefore encode only newly appended turns instead
    of re-tokenizing 40K-100K historical tokens on every turn.
    """

    _DELIM = "<|im_start|>"
    _INKLING2_DELIM = "<|end_message|>"
    _MIN_CHARS = 2048
    _DEFAULT_INKLING2_MAX_TOTAL_TOKENS = 16_777_216  # 64 MiB token-array budget

    def __init__(
        self,
        tokenizer: Any,
        max_entries: int = 96,
        max_total_tokens: int | None = None,
    ) -> None:
        self._max_entries = max_entries
        self._max_total_tokens: int | None = max_total_tokens
        self._total_tokens = 0
        self._entries: OrderedDict[bytes, array[int]] = OrderedDict()
        self._delim: str | None = None
        self._im_start_id: int | None = None
        if tokenizer is None:
            return
        candidates: list[str] = [self._DELIM]
        if os.environ.get("VLLM_INKLING2_TOKEN_PREFIX_CACHE", "0") == "1":
            candidates.append(self._INKLING2_DELIM)
        try:
            vocab = tokenizer.get_vocab()
            if not isinstance(vocab, Mapping):
                return
            special_tokens = set(getattr(tokenizer, "all_special_tokens", ()) or ())
            for delim in candidates:
                tok_id = vocab.get(delim)
                if (
                    not isinstance(tok_id, int)
                    or isinstance(tok_id, bool)
                    or tok_id < 0
                ):
                    continue
                if delim != self._DELIM and delim not in special_tokens:
                    continue
                alone = list(tokenizer.encode(delim, add_special_tokens=False))
                if alone != [tok_id]:
                    continue
                probes = (
                    ("hello\n", f"{delim}user\nworld"),
                    ("hello ", f"{delim}<|message_user|><|content_text|>world"),
                    ('foo"}', f"{delim}world"),
                )
                ok = True
                for probe_l, probe_r in probes:
                    full = list(
                        tokenizer.encode(probe_l + probe_r, add_special_tokens=False)
                    )
                    left = list(tokenizer.encode(probe_l, add_special_tokens=False))
                    right = list(tokenizer.encode(probe_r, add_special_tokens=False))
                    if not (right and right[0] == tok_id and full == left + right):
                        ok = False
                        break
                if ok:
                    self._delim = delim
                    self._im_start_id = tok_id
                    if self._max_total_tokens is None and delim == self._INKLING2_DELIM:
                        self._max_total_tokens = self._DEFAULT_INKLING2_MAX_TOTAL_TOKENS
                    break
        except Exception:
            self._delim = None
            self._im_start_id = None

    @property
    def enabled(self) -> bool:
        return self._im_start_id is not None

    def _put(self, digest: bytes, tokens: Sequence[int]) -> None:
        n_toks = len(tokens)
        if n_toks == 0 or (
            self._max_total_tokens is not None and n_toks > self._max_total_tokens
        ):
            return
        try:
            packed = array("I", tokens)
        except (OverflowError, TypeError):
            return
        prev = self._entries.get(digest)
        if prev is not None:
            self._total_tokens -= len(prev)
        self._entries[digest] = packed
        self._total_tokens += n_toks
        self._entries.move_to_end(digest)
        while len(self._entries) > self._max_entries or (
            self._max_total_tokens is not None
            and self._total_tokens > self._max_total_tokens
        ):
            _, evicted = self._entries.popitem(last=False)
            self._total_tokens -= len(evicted)

    def plan(
        self, text: str, encode_kwargs: Mapping[str, Any]
    ) -> tuple[list[int], list[tuple[int, int, bytes]], int] | None:
        if (
            self._im_start_id is None
            or self._delim is None
            or len(text) < self._MIN_CHARS
            or encode_kwargs.get("add_special_tokens", True)
        ):
            return None
        delim = self._delim
        dlen = len(delim)
        starts: list[int] = []
        pos = text.find(delim, 0)
        while pos != -1:
            starts.append(pos)
            pos = text.find(delim, pos + dlen)
        if not starts or starts[-1] == 0:
            return None
        checkpoints: list[tuple[int, int, bytes]] = []
        h = hashlib.blake2b(digest_size=16)
        prev = 0
        for s_idx, s_pos in enumerate(starts):
            if s_pos > 0:
                h.update(text[prev:s_pos].encode("utf-8"))
                prev = s_pos
                checkpoints.append((s_idx, s_pos, h.digest()))
        hit_ckpt_idx = -1
        for idx in range(len(checkpoints) - 1, -1, -1):
            if checkpoints[idx][2] in self._entries:
                hit_ckpt_idx = idx
                break
        return starts, checkpoints, hit_ckpt_idx

    def lookup(self, digest: bytes) -> list[int]:
        self._entries.move_to_end(digest)
        return self._entries[digest].tolist()

    def record_full(
        self,
        starts: list[int],
        checkpoints: list[tuple[int, int, bytes]],
        full_ids: Sequence[int],
        hit_ckpt_idx: int = -1,
    ) -> None:
        im_start_id = self._im_start_id
        if im_start_id is None:
            return
        delim_locs = [i for i, tid in enumerate(full_ids) if tid == im_start_id]
        if len(delim_locs) != len(starts):
            return
        n_ckpts = len(checkpoints)
        save_indices: set[int] = {n_ckpts - 1}
        if n_ckpts >= 2:
            save_indices.add(0)
            save_indices.add(n_ckpts - 2)
        for idx in range(7, n_ckpts, 8):
            save_indices.add(idx)
        for ckpt_idx in sorted(save_indices):
            if ckpt_idx <= hit_ckpt_idx:
                continue
            s_idx, _, digest = checkpoints[ckpt_idx]
            if 0 <= s_idx < len(delim_locs) and delim_locs[s_idx] > 0:
                self._put(digest, full_ids[: delim_locs[s_idx]])


@dataclass
class RenderedMultiModalItems:
    """What rendering inside `BaseRenderer.track_mm_cache_items` did to the
    multi-modal processor cache, so that it can be rolled back if the request
    is rejected before it reaches the engine client."""

    mm_hashes: list[str] = field(default_factory=list)
    """Hashes of the rendered items (for shadow caches to invalidate)."""

    references: list[ShmCacheReference] = field(default_factory=list)
    """Cache references handed out (shm cache). The render job appends them
    on the renderer thread, so they are complete by the time a rollback
    submitted after it runs, even if the caller stopped waiting for it."""

    submitted: bool = False
    """Whether a multi-modal render was submitted, i.e. a rollback can have
    anything to do."""


class BaseRenderer(ABC, Generic[_T]):
    def __init__(self, config: "VllmConfig", tokenizer: _T | None) -> None:
        super().__init__()

        self.config = config
        self.model_config = config.model_config
        self.api_process_rank = config.parallel_config._api_process_rank

        self.tokenizer = tokenizer
        self._rendered_mm_items: ContextVar[RenderedMultiModalItems | None] = (
            ContextVar("rendered_mm_items", default=None)
        )

        # Shared thread pool executor for blocking tokenizer and
        # multimodal preprocessing operations.  The multimodal processor
        # receives a deep-copied tokenizer (see #36557) so it is safe to
        # run tokenization and MM preprocessing concurrently.
        pool_workers = config.model_config.renderer_num_workers
        self._executor = ThreadPoolExecutor(max_workers=pool_workers)

        # Multimodal preprocessing is always offloaded to the thread pool
        # to keep the asyncio event loop responsive under concurrent load.
        self._mm_executor: Executor = self._executor

        # Lazy initialization since offline LLM doesn't use async
        self._async_tokenizer: AsyncMicrobatchTokenizer | None = None
        self._prefix_tok_cache = _PrefixTokenizeCache(self.tokenizer)

        self.mm_processor: BaseMultiModalProcessor | None = None
        self._readonly_mm_processor: BaseMultiModalProcessor | None = None
        self._mm_cache_stats: MultiModalCacheStats | None = None
        self._clear_mm_cache_async = make_async(
            self.clear_mm_cache, executor=self._executor
        )
        self._invalidate_mm_cache_items_async = make_async(
            self.invalidate_mm_cache_items, executor=self._mm_executor
        )
        # Cache references are counted on the renderer thread; giving them
        # back there keeps the single-writer cache single-threaded.
        self._rollback_mm_cache_items_async = make_async(
            self.rollback_mm_cache_items, executor=self._mm_executor
        )
        self._release_mm_cache_references_async = make_async(
            self.release_mm_cache_references, executor=self._mm_executor
        )
        self._add_mm_cache_references_async = make_async(
            self.add_mm_cache_references, executor=self._mm_executor
        )
        self._process_multimodal_async = make_async(
            self._process_multimodal, executor=self._mm_executor
        )
        if mm_registry.supports_multimodal_inputs(config.model_config):
            mm_processor_cache = mm_registry.processor_cache_from_config(config)

            with set_default_torch_num_threads():
                self.mm_processor = mm_registry.create_processor(
                    config.model_config,
                    tokenizer=self.tokenizer,
                    cache=mm_processor_cache,
                )

            if mm_processor_cache:
                self._mm_cache_stats = MultiModalCacheStats()

            # A second processor with its own processor-only cache.
            # Used by the tokenize endpoint so that tokenize-only
            # requests don't pollute the sender cache.
            ro_cache = mm_registry.processor_only_cache_from_config(config)
            if ro_cache is not None:
                with set_default_torch_num_threads():
                    self._readonly_mm_processor = mm_registry.create_processor(
                        config.model_config,
                        tokenizer=self.tokenizer,
                        cache=ro_cache,
                    )

            # This is used to generate internal request ID for MM processing
            # It has no relation to the request ID for engine core
            self._mm_req_counter = AtomicCounter()
            self._mm_timing_registry = MultiModalTimingRegistry(
                config.observability_config
            )

    def get_tokenizer(self) -> _T:
        tokenizer = self.tokenizer
        if tokenizer is None:
            raise ValueError("Tokenizer not available when `skip_tokenizer_init=True`")

        return tokenizer

    def get_async_tokenizer(self) -> AsyncMicrobatchTokenizer:
        if self._async_tokenizer is None:
            self._async_tokenizer = AsyncMicrobatchTokenizer(
                self.get_tokenizer(), executor=self._executor
            )

        return self._async_tokenizer

    def get_mm_processor(self) -> "BaseMultiModalProcessor":
        if self.mm_processor is None:
            raise ValueError("Multi-modal processor not available for text-only models")

        return self.mm_processor

    @property
    def mm_processor_cache(self) -> "BaseMultiModalProcessorCache | None":
        if self.mm_processor is None:
            return None

        return self.mm_processor.cache

    def stat_mm_cache(self) -> MultiModalCacheStats | None:
        mm_cache_stats = self._mm_cache_stats
        if mm_cache_stats is None:
            return None

        self._mm_cache_stats = MultiModalCacheStats()

        return mm_cache_stats

    def update_mm_cache_stats(self) -> None:
        mm_processor_cache = self.mm_processor_cache
        mm_cache_stats = self._mm_cache_stats

        if mm_processor_cache and mm_cache_stats:
            delta = mm_processor_cache.make_stats(delta=True)
            mm_cache_stats.record(delta.total, delta.hits)

    def clear_mm_cache(self) -> None:
        mm_processor_cache = self.mm_processor_cache
        if mm_processor_cache is not None:
            mm_processor_cache.clear_cache()

        if self._mm_cache_stats is not None:
            self._mm_cache_stats.reset = True

    def invalidate_mm_cache_items(self, mm_hashes: Sequence[str]) -> None:
        """Drop sender-cache entries whose engine-side copy may be missing
        (a request that sent them without data failed, see
        `MultiModalCacheMissError`), so the next request that uses them sends
        their data again."""
        mm_processor_cache = self.mm_processor_cache
        if mm_processor_cache is None:
            return

        for mm_hash in mm_hashes:
            mm_processor_cache.invalidate(mm_hash)

    def rollback_mm_cache_items(self, rendered: RenderedMultiModalItems) -> None:
        """Undo what rendering did to the sender cache for requests that were
        rejected before they reached the engine client.

        Shadow entries are invalidated as before. Cache references are given
        back unless the engine client took them: a request handed to it
        before the rejection (e.g. a non-streaming request that failed while
        generating) may have reached the workers, which then balance them.
        """
        self.invalidate_mm_cache_items(rendered.mm_hashes)

        mm_processor_cache = self.mm_processor_cache
        if mm_processor_cache is not None:
            mm_processor_cache.release_references(
                take_cache_references(rendered.references)
            )

    def release_mm_cache_references(
        self, references: Iterable[ShmCacheReference]
    ) -> None:
        """Give back cache references the caller took for a request that
        never reached the workers (see `take_cache_references`)."""
        mm_processor_cache = self.mm_processor_cache
        if mm_processor_cache is not None:
            mm_processor_cache.release_references(references)

    def add_mm_cache_references(
        self,
        references: Sequence[ShmCacheReference],
        sink: list[ShmCacheReference],
    ) -> bool:
        """Count one more cache reference to the item of each of `references`
        for another request that sends them (see
        `BaseMultiModalProcessorCache.add_references`)."""
        mm_processor_cache = self.mm_processor_cache
        if mm_processor_cache is None:
            return not references
        return mm_processor_cache.add_references(references, sink)

    @staticmethod
    def _clear_processor_cache(
        processor: "BaseMultiModalProcessor | None",
    ) -> None:
        if processor is None:
            return

        processor_cache = processor.cache
        if processor_cache is not None:
            processor_cache.clear_cache()

    def _warmup_mm_processor(
        self,
        processor: "BaseMultiModalProcessor",
        *,
        log_prefix: str,
    ) -> None:
        from vllm.multimodal.processing import TimingContext

        model_config = self.model_config
        mm_config = model_config.get_multimodal_config()
        mm_limits = {k: v for k, v in processor.info.allowed_mm_limits.items() if v > 0}

        start_time = time.perf_counter()
        processor_inputs = processor.dummy_inputs.get_dummy_processor_inputs(
            seq_len=model_config.max_model_len,
            mm_counts=dict.fromkeys(mm_limits, 1),
            mm_options=mm_config.limit_per_prompt,
        )
        _ = processor.apply(processor_inputs, timing_ctx=TimingContext(enabled=False))

        elapsed = time.perf_counter() - start_time
        logger.info("%s warmup completed in %.3fs", log_prefix, elapsed)

    def warmup(self, chat_params: ChatParams) -> None:
        """
        Warm up this renderer to avoid first-request latency.

        For chat requests:
        - Jinja2 template compilation
        """
        from vllm.entrypoints.chat_utils import ChatTemplateResolutionError

        try:
            logger.debug("Warming up chat template processing...")
            start_time = time.perf_counter()

            self.render_chat([[{"role": "user", "content": "warmup"}]], chat_params)

            elapsed = time.perf_counter() - start_time
            logger.debug("Chat template warmup completed in %.3fs", elapsed)
        except ChatTemplateResolutionError:
            logger.debug("This model does not support chat template.")
        except Exception:
            logger.warning("Chat template warmup failed", exc_info=True)

        if self.mm_processor:
            try:
                logger.debug("Warming up multi-modal processing...")
                self._warmup_mm_processor(
                    self.mm_processor,
                    log_prefix="Multi-modal",
                )
            except Exception:
                logger.warning("Multi-modal warmup failed")
            finally:
                self.clear_mm_cache()

        if self._readonly_mm_processor is not None:
            try:
                logger.debug("Warming up readonly multi-modal processing...")
                self._warmup_mm_processor(
                    self._readonly_mm_processor,
                    log_prefix="Readonly multi-modal",
                )
            except Exception:
                logger.warning("Readonly multi-modal warmup failed")
            finally:
                self._clear_processor_cache(self._readonly_mm_processor)

    async def clear_mm_cache_async(self) -> None:
        """Serialize clear_mm_cache through the shared executor to avoid
        races with concurrent process_inputs on the mm_processor_cache."""
        await self._clear_mm_cache_async()

    def invalidate_mm_cache_items_async(
        self, mm_hashes: Sequence[str]
    ) -> Awaitable[None]:
        """Run invalidate_mm_cache_items on the multimodal executor, like
        clear_mm_cache_async. The work is submitted when this is called, so it
        runs before any rendering submitted later; awaiting is optional."""
        return self._invalidate_mm_cache_items_async(mm_hashes)

    def rollback_mm_cache_items_async(
        self, rendered: RenderedMultiModalItems
    ) -> Awaitable[None]:
        """Run rollback_mm_cache_items on the multimodal executor. It runs
        after every render submitted before it, including one the caller
        stopped waiting for, so it sees all of their references."""
        return self._rollback_mm_cache_items_async(rendered)

    def release_mm_cache_references_async(
        self, references: Iterable[ShmCacheReference]
    ) -> Awaitable[None]:
        """Run release_mm_cache_references on the multimodal executor. The
        work is submitted when this is called; awaiting is optional."""
        return self._release_mm_cache_references_async(references)

    def add_mm_cache_references_async(
        self,
        references: Sequence[ShmCacheReference],
        sink: list[ShmCacheReference],
    ) -> Awaitable[bool]:
        """Run add_mm_cache_references on the multimodal executor, where the
        cache is written. The work is submitted when this is called, so a
        release of `sink` submitted later sees every reference it counted,
        also if the caller was cancelled while waiting."""
        return self._add_mm_cache_references_async(references, sink)

    @contextmanager
    def track_mm_cache_items(self):
        """Track rendered items until the serving layer accepts the request."""
        rendered = RenderedMultiModalItems()
        token = self._rendered_mm_items.set(rendered)
        try:
            yield rendered
        finally:
            self._rendered_mm_items.reset(token)

    @staticmethod
    def get_mm_hashes(engine_input: EngineInput) -> list[str]:
        encoder, decoder = split_enc_dec_input(engine_input)
        return [
            mm_hash
            for inputs in (encoder, decoder)
            if inputs is not None and inputs["type"] == "multimodal"
            for hashes in inputs["mm_hashes"].values()
            for mm_hash in hashes
        ]

    @staticmethod
    def get_mm_items(engine_input: EngineInput) -> list[MultiModalKwargsItem | None]:
        encoder, decoder = split_enc_dec_input(engine_input)
        return [
            mm_item
            for inputs in (encoder, decoder)
            if inputs is not None and inputs["type"] == "multimodal"
            for mm_items in inputs["mm_kwargs"].values()
            for mm_item in mm_items
        ]

    def shutdown(self) -> None:
        mm_processor_cache = self.mm_processor_cache
        if mm_processor_cache is not None:
            mm_processor_cache.close()

        if executor := getattr(self, "_executor", None):
            executor.shutdown(wait=False)

        if (
            mm_executor := getattr(self, "_mm_executor", None)
        ) is not None and mm_executor is not executor:
            mm_executor.shutdown(wait=False)

    def get_bos_token_id(self) -> int | None:
        if self.tokenizer is None:
            logger.warning_once(
                "Using None for BOS token id because tokenizer is not initialized"
            )
            return None

        return self.tokenizer.bos_token_id

    def get_eos_token_id(self) -> int | None:
        if self.tokenizer is None:
            logger.warning_once(
                "Using None for EOS token id because tokenizer is not initialized"
            )
            return None

        return self.tokenizer.eos_token_id

    def get_dec_start_token_id(self) -> int:
        """
        Obtain the decoder start token id employed by an encoder/decoder model,
        raising an error if it is not available.
        """
        dec_start_token_id = getattr(
            self.model_config.hf_config, "decoder_start_token_id", None
        )

        if dec_start_token_id is None:
            logger.warning_once(
                "Falling back on <BOS> for decoder start token id "
                "because decoder start token id is not available."
            )
            dec_start_token_id = self.get_bos_token_id()

        if dec_start_token_id is None:
            raise RuntimeError("Cannot find decoder start token id or <BOS>")

        return dec_start_token_id

    @cached_property
    def default_cmpl_tok_params(self) -> TokenizeParams:
        mm_processor = self.mm_processor
        if mm_processor is not None:
            return mm_processor.info.default_tok_params

        model_config = self.model_config
        encoder_config = model_config.encoder_config or {}

        return TokenizeParams(
            max_total_tokens=model_config.max_model_len,
            do_lower_case=encoder_config.get("do_lower_case", False),
            add_special_tokens=True,
        )

    @cached_property
    def default_chat_tok_params(self) -> TokenizeParams:
        mm_processor = self.mm_processor
        if mm_processor is not None:
            return mm_processor.info.default_tok_params

        model_config = self.model_config
        encoder_config = model_config.encoder_config or {}

        return TokenizeParams(
            max_total_tokens=model_config.max_model_len,
            do_lower_case=encoder_config.get("do_lower_case", False),
            add_special_tokens=False,
        )

    # Step 1: Convert raw inputs to prompts
    def render_prompt(
        self,
        prompt: DictPrompt | bytes,
    ) -> DictPrompt:
        if isinstance(prompt, bytes):
            embeds = safe_load_prompt_embeds(self.model_config, prompt)
            prompt = EmbedsPrompt(prompt_embeds=embeds)

        return prompt

    def render_prompts(
        self,
        prompts: Sequence[DictPrompt | bytes],
    ) -> list[DictPrompt]:
        if len(prompts) == 0:
            raise ValueError("You must pass at least one prompt")

        return [self.render_prompt(prompt) for prompt in prompts]

    async def render_prompts_async(
        self,
        prompts: Sequence[DictPrompt | bytes],
    ) -> list[DictPrompt]:
        return self.render_prompts(prompts)

    @abstractmethod
    def render_messages(
        self,
        messages: list["ChatCompletionMessageParam"],
        params: ChatParams,
    ) -> tuple[list["ConversationMessage"], DictPrompt]:
        raise NotImplementedError

    async def render_messages_async(
        self,
        messages: list["ChatCompletionMessageParam"],
        params: ChatParams,
    ) -> tuple[list["ConversationMessage"], DictPrompt]:
        return self.render_messages(messages, params)

    # Step 2: Tokenize prompts if necessary
    def _tokenize_prompt(
        self,
        prompt: TextPrompt,
        params: TokenizeParams,
    ) -> TokensPrompt:
        tokenizer = self.get_tokenizer()
        encode_kwargs = params.get_encode_kwargs()
        text = prompt["prompt"]
        cache = getattr(self, "_prefix_tok_cache", None)
        plan = (
            cache.plan(text, encode_kwargs)
            if cache is not None and params.truncate_prompt_tokens is None
            else None
        )
        if plan is not None and cache is not None:
            starts, checkpoints, hit_idx = plan
            if hit_idx >= 0:
                _, hit_pos, hit_digest = checkpoints[hit_idx]
                prefix_ids = cache.lookup(hit_digest)
                tail_ids = tokenizer.encode(
                    text[hit_pos:], truncation=False, add_special_tokens=False
                )
                prompt_token_ids = prefix_ids + list(tail_ids)
                cache.record_full(starts, checkpoints, prompt_token_ids, hit_idx)
            else:
                prompt_token_ids = list(
                    tokenizer.encode(text, truncation=False, add_special_tokens=False)
                )
                cache.record_full(starts, checkpoints, prompt_token_ids)
            max_len = encode_kwargs.get("max_length")
            if encode_kwargs.get("truncation") and max_len is not None:
                prompt_token_ids = prompt_token_ids[:max_len]
        else:
            prompt_token_ids = tokenizer.encode(text, **encode_kwargs)

        return TokensPrompt(prompt_token_ids=prompt_token_ids, **prompt)

    async def _tokenize_prompt_async(
        self,
        prompt: TextPrompt,
        params: TokenizeParams,
    ) -> TokensPrompt:
        tokenizer = self.get_async_tokenizer()
        encode_kwargs = params.get_encode_kwargs()
        text = prompt["prompt"]
        cache = getattr(self, "_prefix_tok_cache", None)
        plan = (
            cache.plan(text, encode_kwargs)
            if cache is not None and params.truncate_prompt_tokens is None
            else None
        )
        if plan is not None and cache is not None:
            starts, checkpoints, hit_idx = plan
            if hit_idx >= 0:
                _, hit_pos, hit_digest = checkpoints[hit_idx]
                prefix_ids = cache.lookup(hit_digest)
                tail_ids = await tokenizer.encode(
                    text[hit_pos:], truncation=False, add_special_tokens=False
                )
                prompt_token_ids = prefix_ids + list(tail_ids)
                cache.record_full(starts, checkpoints, prompt_token_ids, hit_idx)
            else:
                prompt_token_ids = list(
                    await tokenizer.encode(
                        text, truncation=False, add_special_tokens=False
                    )
                )
                cache.record_full(starts, checkpoints, prompt_token_ids)
            max_len = encode_kwargs.get("max_length")
            if encode_kwargs.get("truncation") and max_len is not None:
                prompt_token_ids = prompt_token_ids[:max_len]
        else:
            prompt_token_ids = await tokenizer.encode(text, **encode_kwargs)

        return TokensPrompt(prompt_token_ids=prompt_token_ids, **prompt)

    def _detokenize_prompt(self, prompt: TokensPrompt) -> TokensPrompt:
        tokenizer = self.get_tokenizer()
        prompt["prompt"] = tokenizer.decode(prompt["prompt_token_ids"])

        return prompt

    async def _detokenize_prompt_async(self, prompt: TokensPrompt) -> TokensPrompt:
        tokenizer = self.get_async_tokenizer()
        prompt["prompt"] = await tokenizer.decode(prompt["prompt_token_ids"])

        return prompt

    @overload
    def _tokenize_singleton_prompt(
        self,
        prompt: TextPrompt | TokensPrompt,
        params: TokenizeParams,
    ) -> TokensPrompt: ...

    @overload
    def _tokenize_singleton_prompt(  # type: ignore[misc]
        self,
        prompt: EmbedsPrompt,
        params: TokenizeParams,
    ) -> EmbedsPrompt: ...

    def _tokenize_singleton_prompt(
        self,
        prompt: SingletonDictPrompt,
        params: TokenizeParams,
    ) -> SingletonTokPrompt:
        if "prompt_token_ids" not in prompt and "prompt_embeds" not in prompt:
            if not isinstance(prompt.get("prompt"), str):
                raise TypeError(
                    "Expected prompt['prompt'] to be a string before tokenization; "
                    "use 'prompt_token_ids' for token ID inputs"
                )
            prompt = params.apply_pre_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]
            prompt = self._tokenize_prompt(prompt, params)

        if params.needs_detokenization and "prompt" not in prompt:
            if "prompt_token_ids" not in prompt:
                raise RuntimeError("Cannot run detokenization on embeddings")

            prompt = self._detokenize_prompt(prompt)  # type: ignore[arg-type]

        return params.apply_post_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]

    @overload
    async def _tokenize_singleton_prompt_async(
        self,
        prompt: TextPrompt | TokensPrompt,
        params: TokenizeParams,
    ) -> TokensPrompt: ...

    @overload
    async def _tokenize_singleton_prompt_async(  # type: ignore[misc]
        self,
        prompt: EmbedsPrompt,
        params: TokenizeParams,
    ) -> EmbedsPrompt: ...

    async def _tokenize_singleton_prompt_async(
        self,
        prompt: SingletonDictPrompt,
        params: TokenizeParams,
    ) -> SingletonTokPrompt:
        if "prompt_token_ids" not in prompt and "prompt_embeds" not in prompt:
            if not isinstance(prompt.get("prompt"), str):
                raise TypeError(
                    "Expected prompt['prompt'] to be a string before tokenization; "
                    "use 'prompt_token_ids' for token ID inputs"
                )
            prompt = params.apply_pre_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]
            prompt = await self._tokenize_prompt_async(prompt, params)

        if params.needs_detokenization and "prompt" not in prompt:
            if "prompt_token_ids" not in prompt:
                raise RuntimeError("Cannot run detokenization on embeddings")

            prompt = await self._detokenize_prompt_async(prompt)  # type: ignore[arg-type]

        return params.apply_post_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]

    def _tokenize_enc_dec_prompt(
        self,
        prompt: EncoderDecoderDictPrompt,
        params: TokenizeParams,
    ) -> EncoderDecoderTokPrompt:
        enc_prompt, dec_prompt = (
            self._tokenize_singleton_prompt(prompt["encoder_prompt"], params),
            (
                None
                if prompt["decoder_prompt"] is None
                else self._tokenize_singleton_prompt(prompt["decoder_prompt"], params)
            ),
        )

        return EncoderDecoderTokPrompt(
            encoder_prompt=enc_prompt,
            decoder_prompt=dec_prompt,
        )

    async def _tokenize_enc_dec_prompt_async(
        self,
        prompt: EncoderDecoderDictPrompt,
        params: TokenizeParams,
    ) -> EncoderDecoderTokPrompt:
        enc_prompt, dec_prompt = await asyncio.gather(
            self._tokenize_singleton_prompt_async(prompt["encoder_prompt"], params),
            (
                asyncio.sleep(0)
                if prompt["decoder_prompt"] is None
                else self._tokenize_singleton_prompt_async(
                    prompt["decoder_prompt"], params
                )
            ),
        )

        return EncoderDecoderTokPrompt(
            encoder_prompt=enc_prompt,
            decoder_prompt=dec_prompt,
        )

    def tokenize_prompt(
        self,
        prompt: DictPrompt,
        params: TokenizeParams,
    ) -> TokPrompt:
        if "encoder_prompt" in prompt:
            return self._tokenize_enc_dec_prompt(prompt, params)  # type: ignore[arg-type]

        return self._tokenize_singleton_prompt(prompt, params)

    def tokenize_prompts(
        self,
        prompts: Sequence[DictPrompt],
        params: TokenizeParams,
    ) -> list[TokPrompt]:
        return [self.tokenize_prompt(prompt, params) for prompt in prompts]

    async def tokenize_prompt_async(
        self,
        prompt: DictPrompt,
        params: TokenizeParams,
    ) -> TokPrompt:
        if "encoder_prompt" in prompt:
            return await self._tokenize_enc_dec_prompt_async(prompt, params)  # type: ignore[arg-type]

        return await self._tokenize_singleton_prompt_async(prompt, params)

    async def tokenize_prompts_async(
        self,
        prompts: Sequence[DictPrompt],
        params: TokenizeParams,
    ) -> list[TokPrompt]:
        return await asyncio.gather(
            *(self.tokenize_prompt_async(prompt, params) for prompt in prompts)
        )

    # Step 3: Add extra keys to the prompts
    def _apply_prompt_extras(
        self,
        prompts: Sequence[TokPrompt],
        prompt_extras: dict[str, Any] | None,
    ):
        if not prompt_extras:
            return

        for prompt in prompts:
            target_prompt = extract_target_prompt(self.model_config, prompt)
            target_prompt.update(prompt_extras)  # type: ignore[arg-type]

    # Step 4: Convert to engine inputs
    def _validate_mm_uuids(
        self,
        mm_data: MultiModalDataDict,
        mm_data_items: MultiModalDataItems,
        mm_uuid_items: MultiModalUUIDItems,
    ) -> None:
        # NOTE: Keys corresponding to `None` in `mm_data` don't appear in
        # `mm_data_items`
        modalities = mm_data.keys() | mm_uuid_items.keys()

        for modality in modalities:
            data_items = mm_data_items.get(modality)
            uuid_items = mm_uuid_items.get(modality)

            if data_items is None:
                if uuid_items is None:
                    raise ValueError(
                        f"multi_modal_data[{modality!r}] is empty but "
                        f"multi_modal_uuids[{modality!r}] is missing."
                    )

            elif uuid_items is not None:
                if len(data_items) != len(uuid_items):
                    raise ValueError(
                        f"If given, multi_modal_uuids[{modality!r}] must have "
                        f"same length as multi_modal_data[{modality!r}], but "
                        f"got {len(uuid_items)} vs {len(data_items)}."
                    )

                for i, item in enumerate(data_items):
                    if item is None and uuid_items[i] is None:
                        raise ValueError(
                            f"multi_modal_data[{modality!r}][{i}] is empty but "
                            f"multi_modal_uuids[{modality!r}][{i}] is missing."
                        )

    def _process_mm_uuids(
        self,
        mm_data: MultiModalDataDict,
        mm_data_items: MultiModalDataItems,
        mm_uuid_items: MultiModalUUIDItems,
        mm_req_id: str,
    ) -> MultiModalUUIDItems:
        model_config = self.model_config

        # NOTE: When users explicitly turn off BOTH prefix caching and input
        # processing caching, no multimodal features or embeddings will be
        # reused across requests, therefore identifying multimodal data items
        # by their content is no longer necessary, and we create uuids with
        # `<mm_req_id>-<modality>-<index>`, overriding even user-provided ones.
        if (
            model_config.multimodal_config
            and model_config.multimodal_config.mm_processor_cache_gb == 0
            and not self.config.cache_config.enable_prefix_caching
        ):
            mm_uuid_items = {
                modality: [f"{mm_req_id}-{modality}-{i}" for i in range(data_count)]
                for modality, data_count in mm_data_items.get_all_counts().items()
            }

        self._validate_mm_uuids(mm_data, mm_data_items, mm_uuid_items)

        return mm_uuid_items

    # TODO: Remove str and tokenization_kwargs after deprecating InputPreprocessor
    def _process_multimodal(
        self,
        prompt: list[int] | str,
        mm_data: MultiModalDataDict,
        mm_uuids: MultiModalUUIDDict | None,
        mm_processor_kwargs: Mapping[str, object] | None,
        tokenization_kwargs: dict[str, Any] | None,
        *,
        skip_mm_cache: bool = False,
        rendered: RenderedMultiModalItems | None = None,
    ) -> "MultiModalInput":
        """Run the multi-modal processor (on the renderer thread when called
        through `_process_multimodal_async`).

        The cache references it hands out are added to `rendered` here rather
        than by the caller, who may have stopped waiting (client disconnect)
        while the render still updated the cache.
        """
        mm_req_id = f"renderer{self.api_process_rank}-mm-{self._mm_req_counter.inc(1)}"

        if skip_mm_cache and self._readonly_mm_processor is not None:
            mm_processor = self._readonly_mm_processor
        else:
            mm_processor = self.get_mm_processor()

        mm_data_items = mm_processor.info.parse_mm_data(mm_data)
        mm_uuid_items = parse_mm_uuids(mm_uuids)

        mm_uuid_items = self._process_mm_uuids(
            mm_data, mm_data_items, mm_uuid_items, mm_req_id
        )

        mm_processor_inputs = MMProcessorInputs(
            prompt,
            mm_data_items,
            mm_uuid_items,
            hf_processor_mm_kwargs=mm_processor_kwargs or {},
            tokenization_kwargs=tokenization_kwargs or {},
        )
        mm_timing_ctx = self._mm_timing_registry.get(mm_req_id)

        references: list[ShmCacheReference] = []
        cache = mm_processor.cache
        with set_default_torch_num_threads():
            if cache is None:
                mm_inputs = mm_processor.apply(mm_processor_inputs, mm_timing_ctx)
            else:
                with cache.record_references(references):
                    try:
                        mm_inputs = mm_processor.apply(
                            mm_processor_inputs, mm_timing_ctx
                        )
                    except BaseException:
                        # The processor can fail after it updated the cache
                        # (e.g. placeholder validation); nothing will send
                        # these references, so give them back right here.
                        cache.release_references(take_cache_references(references))
                        raise

        if rendered is not None:
            rendered.references.extend(references)

        self.update_mm_cache_stats()

        return mm_inputs

    def _process_tokens(
        self,
        prompt: TokensPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> TokensInput | MultiModalInput:
        """Process token inputs, with multimodal preprocessing offloaded
        to the shared thread pool in the async variant.
        """
        prompt_token_ids = prompt["prompt_token_ids"]

        engine_input: TokensInput | MultiModalInput
        if multi_modal_data := prompt.get("multi_modal_data"):
            if (rendered := self._rendered_mm_items.get()) is not None:
                rendered.submitted = True
            engine_input = self._process_multimodal(
                prompt_token_ids,
                multi_modal_data,
                mm_processor_kwargs=prompt.get("mm_processor_kwargs"),
                tokenization_kwargs=None,  # Tokenization already done in Step 2
                mm_uuids=prompt.get("multi_modal_uuids"),
                skip_mm_cache=skip_mm_cache,
                rendered=rendered,
            )
        else:
            engine_input = tokens_input(prompt_token_ids)

        if prompt_text := prompt.get("prompt"):
            engine_input["prompt"] = prompt_text
        if cache_salt := prompt.get("cache_salt"):
            engine_input["cache_salt"] = cache_salt

        return engine_input

    def _process_embeds(self, prompt: EmbedsPrompt) -> EmbedsInput:
        if not self.model_config.enable_prompt_embeds:
            raise ValueError(
                "You must set `--enable-prompt-embeds` to input `prompt_embeds`."
            )

        prompt_embeds = prompt["prompt_embeds"]

        # prompt_embeds must be (seq_len, hidden_size), but if the user
        # passes in a batch of size 1, i.e. (1, seq_len, hidden_size),
        # we can unambiguously process the intent by squeezing the batch
        # dimension.
        if prompt_embeds.ndim == 3:
            prompt_embeds = prompt_embeds.squeeze(dim=0)

        if prompt_embeds.ndim != 2:
            raise ValueError("prompt_embeds must be of shape (seq_len, hidden_size).")

        # Tensors must be on CPU for serialization between processes
        # in the MsgpackEncoder. Casting to CPU here ensures that there is no
        # hidden device transfer in the critical path of generation.
        prompt_embeds = prompt_embeds.cpu()

        return embeds_input(
            prompt_embeds=prompt_embeds,
            cache_salt=prompt.get("cache_salt"),
            prompt_token_ids=prompt.get("prompt_token_ids"),
            is_token_ids=prompt.get("prompt_is_token_ids"),
        )

    async def _process_tokens_async(
        self,
        prompt: TokensPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> TokensInput | MultiModalInput:
        prompt_token_ids = prompt["prompt_token_ids"]

        engine_input: TokensInput | MultiModalInput
        if multi_modal_data := prompt.get("multi_modal_data"):
            # Read on the event loop: the render job runs on the renderer
            # thread, which does not see this context.
            if (rendered := self._rendered_mm_items.get()) is not None:
                rendered.submitted = True
            engine_input = await self._process_multimodal_async(
                prompt_token_ids,
                multi_modal_data,
                mm_processor_kwargs=prompt.get("mm_processor_kwargs"),
                tokenization_kwargs=None,
                mm_uuids=prompt.get("multi_modal_uuids"),
                skip_mm_cache=skip_mm_cache,
                rendered=rendered,
            )
        else:
            engine_input = tokens_input(prompt_token_ids)

        if prompt_text := prompt.get("prompt"):
            engine_input["prompt"] = prompt_text
        if cache_salt := prompt.get("cache_salt"):
            engine_input["cache_salt"] = cache_salt

        return engine_input

    def _process_singleton(
        self,
        prompt: SingletonTokPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> SingletonInput:
        if "prompt_embeds" in prompt:
            return self._process_embeds(prompt)  # type: ignore[arg-type]

        return self._process_tokens(prompt, skip_mm_cache=skip_mm_cache)  # type: ignore[arg-type]

    async def _process_singleton_async(
        self,
        prompt: SingletonTokPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> SingletonInput:
        if "prompt_embeds" in prompt:
            return self._process_embeds(prompt)  # type: ignore[arg-type]

        return await self._process_tokens_async(prompt, skip_mm_cache=skip_mm_cache)  # type: ignore[arg-type]

    def _process_enc_dec(
        self,
        prompt: EncoderDecoderTokPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> EncoderDecoderInput:
        enc_prompt = prompt["encoder_prompt"]
        dec_prompt = prompt["decoder_prompt"]

        skip_decoder_start_token = False
        if self.mm_processor is not None:
            from vllm.multimodal.processing import EncDecMultiModalProcessor

            if isinstance(self.mm_processor, EncDecMultiModalProcessor):
                skip_decoder_start_token = self.mm_processor.skip_decoder_start_token

        return build_enc_dec_input(
            encoder_input=self._process_singleton(
                enc_prompt, skip_mm_cache=skip_mm_cache
            ),
            decoder_input=(
                None
                if dec_prompt is None
                else self._process_singleton(dec_prompt, skip_mm_cache=skip_mm_cache)
            ),
            decoder_start_token_id=self.get_dec_start_token_id(),
            skip_decoder_start_token=skip_decoder_start_token,
        )

    async def _process_enc_dec_async(
        self,
        prompt: EncoderDecoderTokPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> EncoderDecoderInput:
        enc_prompt = prompt["encoder_prompt"]
        dec_prompt = prompt["decoder_prompt"]

        encoder_input, decoder_input = await asyncio.gather(
            self._process_singleton_async(enc_prompt, skip_mm_cache=skip_mm_cache),
            (
                asyncio.sleep(0)
                if dec_prompt is None
                else self._process_singleton_async(
                    dec_prompt, skip_mm_cache=skip_mm_cache
                )
            ),
        )

        return build_enc_dec_input(
            encoder_input=encoder_input,
            decoder_input=decoder_input,
            decoder_start_token_id=self.get_dec_start_token_id(),
        )

    def process_for_engine(
        self,
        prompt: TokPrompt,
        arrival_time: float,
        *,
        skip_mm_cache: bool = False,
    ) -> EngineInput:
        engine_input: EngineInput
        if "encoder_prompt" in prompt:
            engine_input = self._process_enc_dec(prompt, skip_mm_cache=skip_mm_cache)  # type: ignore[arg-type]
        else:
            engine_input = self._process_singleton(prompt, skip_mm_cache=skip_mm_cache)

        engine_input["arrival_time"] = arrival_time

        if (rendered := self._rendered_mm_items.get()) is not None:
            rendered.mm_hashes.extend(self.get_mm_hashes(engine_input))

        return engine_input

    async def process_for_engine_async(
        self,
        prompt: TokPrompt,
        arrival_time: float,
        *,
        skip_mm_cache: bool = False,
    ) -> EngineInput:
        engine_input: EngineInput
        if "encoder_prompt" in prompt:
            engine_input = await self._process_enc_dec_async(
                prompt,  # type: ignore[arg-type]
                skip_mm_cache=skip_mm_cache,
            )
        else:
            engine_input = await self._process_singleton_async(
                prompt, skip_mm_cache=skip_mm_cache
            )

        engine_input["arrival_time"] = arrival_time

        if (rendered := self._rendered_mm_items.get()) is not None:
            rendered.mm_hashes.extend(self.get_mm_hashes(engine_input))

        return engine_input

    # Top-level methods
    def render_cmpl(
        self,
        prompts: Sequence[DictPrompt | bytes],
        tok_params: TokenizeParams | None = None,
        *,
        prompt_extras: dict[str, Any] | None = None,
        skip_mm_cache: bool = False,
    ):
        arrival_time = time.time()

        if tok_params is None:
            tok_params = self.default_cmpl_tok_params

        dict_prompts = self.render_prompts(prompts)
        tok_prompts = self.tokenize_prompts(dict_prompts, tok_params)

        self._apply_prompt_extras(tok_prompts, prompt_extras)

        return [
            self.process_for_engine(prompt, arrival_time, skip_mm_cache=skip_mm_cache)
            for prompt in tok_prompts
        ]

    async def render_cmpl_async(
        self,
        prompts: Sequence[DictPrompt | bytes],
        tok_params: TokenizeParams | None = None,
        *,
        prompt_extras: dict[str, Any] | None = None,
        skip_mm_cache: bool = False,
    ):
        arrival_time = time.time()

        if tok_params is None:
            tok_params = self.default_cmpl_tok_params

        dict_prompts = await self.render_prompts_async(prompts)
        tok_prompts = await self.tokenize_prompts_async(dict_prompts, tok_params)

        self._apply_prompt_extras(tok_prompts, prompt_extras)

        return await asyncio.gather(
            *(
                self.process_for_engine_async(
                    p, arrival_time, skip_mm_cache=skip_mm_cache
                )
                for p in tok_prompts
            )
        )

    def render_chat(
        self,
        conversations: Sequence[list["ChatCompletionMessageParam"]],
        chat_params: ChatParams,
        tok_params: TokenizeParams | None = None,
        *,
        prompt_extras: dict[str, Any] | None = None,
        skip_mm_cache: bool = False,
    ):
        arrival_time = time.time()

        if tok_params is None:
            tok_params = self.default_chat_tok_params

        rendered = [
            self.render_messages(conversation, chat_params)
            for conversation in conversations
        ]

        out_conversations = list[list["ConversationMessage"]]()
        dict_prompts = list[DictPrompt]()
        for conv, prompt in rendered:
            out_conversations.append(conv)
            dict_prompts.append(prompt)

        tok_prompts = self.tokenize_prompts(dict_prompts, tok_params)

        self._apply_prompt_extras(tok_prompts, prompt_extras)

        eng_prompts = [
            self.process_for_engine(prompt, arrival_time, skip_mm_cache=skip_mm_cache)
            for prompt in tok_prompts
        ]

        return out_conversations, eng_prompts

    async def render_chat_async(
        self,
        conversations: Sequence[list["ChatCompletionMessageParam"]],
        chat_params: ChatParams,
        tok_params: TokenizeParams | None = None,
        *,
        prompt_extras: dict[str, Any] | None = None,
        skip_mm_cache: bool = False,
    ):
        arrival_time = time.time()

        if tok_params is None:
            tok_params = self.default_chat_tok_params

        rendered = [
            self.render_messages_async(conversation, chat_params)
            for conversation in conversations
        ]

        out_conversations = list[list["ConversationMessage"]]()
        dict_prompts = list[DictPrompt]()
        for conv, prompt in await asyncio.gather(*rendered):
            out_conversations.append(conv)
            dict_prompts.append(prompt)

        tok_prompts = await self.tokenize_prompts_async(dict_prompts, tok_params)

        self._apply_prompt_extras(tok_prompts, prompt_extras)

        eng_prompts = await asyncio.gather(
            *(
                self.process_for_engine_async(
                    p, arrival_time, skip_mm_cache=skip_mm_cache
                )
                for p in tok_prompts
            )
        )

        return out_conversations, eng_prompts

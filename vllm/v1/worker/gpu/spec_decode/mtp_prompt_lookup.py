# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt-lookup (n-gram) drafts beside MTP, same verify window (opt-in).

When a request is copying from its own context (a code edit that writes the
file out again), the text that follows the last occurrence of its newest
tokens is a better draft than the MTP chain, whose later positions are weak.
This module replaces a request's MTP drafts with that continuation; every
other request keeps its MTP drafts. Verification is unchanged, so greedy
output is identical and sampled output keeps its distribution (a draft is a
one-hot proposal that depends on committed tokens only).

The round never waits for its own tokens. The host keeps each request's
tokens one round behind (prompt at add_request, then every round's sampled
tokens once that round's copy event is done: the same on every TP rank). It
sends the continuation that starts at the token it expects next; the device
checks the round's own tokens against the start of that continuation and
drafts from behind them. Waiting for the round before also paces the host,
which by itself makes sampled decode 8-9% faster (mode "host").

Env: VLLM_SM70_MTP_PROMPT_LOOKUP=1 turns it on.
VLLM_SM70_MTP_PROMPT_LOOKUP_MIN (3) is the match length.
VLLM_SM70_MTP_PROMPT_LOOKUP_MODE is "agree" (take the lookup only when its
first token is MTP's first draft), "always", or "host" (pace the host only).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_MIN = max(1, int(os.environ.get("VLLM_SM70_MTP_PROMPT_LOOKUP_MIN", "3")))
_MODE = os.environ.get("VLLM_SM70_MTP_PROMPT_LOOKUP_MODE", "agree")
# Rounds between log lines; 0 = none (reading the count syncs the device).
_LOG_EVERY = int(os.environ.get("VLLM_SM70_MTP_PROMPT_LOOKUP_LOG", "0"))
# Prompt positions indexed per round (about 1 ms), never a whole prompt at once.
_CHUNK = 4096
_MASK = (1 << 64) - 1
_MUL = 1000003
_SLOTS: dict[int, _Hist] = {}
_GEN = [0]


def _keys(tokens: np.ndarray, n: int) -> np.ndarray:
    """Rolling keys of every n-gram of tokens (uint64, wraps)."""
    out = np.zeros(len(tokens) - n + 1, dtype=np.uint64)
    mul = np.uint64(_MUL)
    with np.errstate(over="ignore"):
        for j in range(n):
            out = out * mul + tokens[j : len(tokens) - n + 1 + j].astype(np.uint64)
    return out


def _key(tokens) -> int:
    k = 0
    for t in tokens:
        k = (k * _MUL + int(t)) & _MASK
    return k


class _Hist:
    """One request's tokens and the position after each n-gram's last occurrence."""

    __slots__ = ("gen", "buf", "n", "index", "indexed", "cur")

    def __init__(self, gen: int, tokens: list[int]) -> None:
        self.gen = gen
        self.n = len(tokens)
        self.buf = np.empty(self.n + 4096, dtype=np.int32)
        self.buf[: self.n] = tokens
        self.index: dict[int, int] = {}
        self.indexed = _MIN - 1  # positions p <= indexed are in the index
        self.cur = -1

    def append(self, tokens: np.ndarray) -> None:
        m = len(tokens)
        n = self.n
        if n + m > len(self.buf):
            buf = np.empty(2 * (n + m), dtype=np.int32)
            buf[:n] = self.buf[:n]
            self.buf = buf
        buf = self.buf
        buf[n : n + m] = tokens
        self.n = n = n + m
        cur = self.cur
        if cur >= 0:
            if np.array_equal(buf[cur : cur + m], tokens):
                cur += m
            else:
                cur = -1
        # Index the positions before the end; the end itself is looked up.
        # A long prompt is indexed a chunk a round, oldest first: until it is
        # done a match in the part not reached yet is simply not found.
        first = self.indexed + 1
        last = min(n - 1, first + _CHUNK - 1)
        if last >= first:
            if last - first > 32:
                keys = _keys(buf[first - _MIN : last], _MIN)
                self.index.update(zip(keys.tolist(), range(first, last + 1)))
            else:
                index = self.index
                for p in range(first, last + 1):
                    index[_key(buf[p - _MIN : p])] = p
            self.indexed = last
        if cur < 0 and n >= _MIN:
            tail = buf[n - _MIN : n]
            p = self.index.get(_key(tail), -1)
            if p >= 0 and np.array_equal(buf[p - _MIN : p], tail):
                cur = p
        self.cur = cur


def _disable(where: str) -> None:
    global _MODE
    if _MODE != "off":
        logger.exception("MTP n-gram drafts: error in %s, switched off.", where)
    _MODE = "off"
    _SLOTS.clear()


class _State:
    def __init__(self, spec) -> None:
        self.k = int(spec.num_speculative_steps)
        self.w = 2 * self.k + 1
        device = spec.draft_tokens.device
        self.prev = torch.zeros_like(spec.draft_tokens)
        self.ar_w = torch.arange(self.w, device=device)
        self.ar_k = torch.arange(self.k, device=device)
        self.hits = torch.zeros((), dtype=torch.int64, device=device)
        self.pending: tuple[Any, Any, Any, Any, list[int]] | None = None
        self.rounds = 0
        self.offered = 0
        self.rows = 0
        logger.info(
            "MTP n-gram drafts enabled: match %d tokens, mode %s, window %d.",
            _MIN,
            _MODE,
            self.k,
        )

    def step(self, batch, num_sampled, last_sampled, kw, drafts):
        # Nothing here may take the engine down: on any error the MTP drafts go
        # on as they are (they are only written at the very end) and the lookup
        # stays off. The inputs are the same on every TP rank, so is the error.
        try:
            return self._step(batch, num_sampled, last_sampled, kw, drafts)
        except Exception:
            _disable("draft step")
            return drafts

    def _step(self, batch, num_sampled, last_sampled, kw, drafts):
        event = kw.get("output_copy_event")
        sampled = kw.get("sampled_token_ids_cpu")
        counts = kw.get("num_sampled_tokens_cpu")
        if event is None or sampled is None or counts is None:
            return drafts
        mode = _MODE
        if mode == "off":
            self.pending = None
            return drafts
        num_reqs = batch.num_reqs
        slots_np = batch.idx_mapping_np[:num_reqs]
        pending = self.pending
        if pending is not None:
            # The round before this one: its tokens are on the host once its
            # copy event is done. The device is at most this round ahead.
            p_event, p_sampled, p_counts, p_slots, p_gens = pending
            p_event.synchronize()
            for b in range(len(p_slots)):
                m = int(p_counts[b])
                if m > 0:
                    hist = _SLOTS.get(int(p_slots[b]))
                    if hist is not None and hist.gen == p_gens[b]:
                        hist.append(p_sampled[b, :m])
        gens = []
        for s in slots_np:
            hist = _SLOTS.get(int(s))
            gens.append(-1 if hist is None else hist.gen)
        self.pending = (event, sampled, counts, slots_np.copy(), gens)
        self.rounds += 1
        slots = batch.idx_mapping[:num_reqs].long()
        if mode != "host" and not batch.has_structured_output_reqs:
            k, w = self.k, self.w
            cont = None
            for b in range(num_reqs):
                hist = _SLOTS.get(int(slots_np[b]))
                if hist is None or hist.cur < 0:
                    continue
                if cont is None:
                    cont = np.zeros((num_reqs, w), dtype=np.int32)
                    vlen = np.zeros(num_reqs, dtype=np.int32)
                v = min(w, hist.n - hist.cur)
                cont[b, :v] = hist.buf[hist.cur : hist.cur + v]
                vlen[b] = v
                self.rows += 1
            if cont is not None:
                self.offered += 1
                device = drafts.device
                # Fresh pinned blocks: the caching host allocator keeps each
                # until its copy has run.
                c = torch.from_numpy(cont)
                n = torch.from_numpy(vlen)
                if device.type == "cuda":
                    c = c.pin_memory().to(device, non_blocking=True)
                    n = n.pin_memory().to(device, non_blocking=True)
                c = c.long()
                d = num_sampled[:num_reqs].reshape(-1).long()
                # This round's tokens: the accepted drafts, then the sampled one.
                tokens = torch.nn.functional.pad(self.prev[slots], (0, w - k))
                ar = self.ar_w.unsqueeze(0)
                tokens = torch.where(
                    ar == (d - 1).unsqueeze(1),
                    last_sampled[slots].reshape(-1, 1).long(),
                    tokens,
                )
                bad = ((ar < d.unsqueeze(1)) & (c != tokens)).any(dim=1)
                ok = (d >= 1) & (d + k <= n.long()) & ~bad
                take = (d.unsqueeze(1) + self.ar_k.unsqueeze(0)).clamp_(max=w - 1)
                lookup = c.gather(1, take).to(drafts.dtype)
                if mode == "agree":
                    ok &= lookup[:, 0] == drafts[:, 0]
                drafts.copy_(torch.where(ok.unsqueeze(1), lookup, drafts))
                self.hits += ok.sum()
        self.prev[slots] = drafts
        if _LOG_EVERY and self.rounds % _LOG_EVERY == 0:
            logger.info(
                "MTP n-gram drafts: mode %s rounds=%d with_lookup=%d rows=%d taken=%d",
                mode,
                self.rounds,
                self.offered,
                self.rows,
                int(self.hits.item()),
            )
        return drafts


def install(cls) -> None:
    """Wrap an MTP speculator class; a no-op unless VLLM_SM70_MTP_PROMPT_LOOKUP=1."""
    if os.environ.get("VLLM_SM70_MTP_PROMPT_LOOKUP") != "1" or getattr(
        cls, "_prompt_lookup", False
    ):
        return
    from vllm.v1.worker.gpu.states import RequestState

    original_propose = cls.propose
    original_add = RequestState.add_request
    original_remove = getattr(RequestState, "remove_request", None)

    def add_request(self, req_id, prompt_len, all_token_ids, *args, **kwargs):
        original_add(self, req_id, prompt_len, all_token_ids, *args, **kwargs)
        try:
            if _MODE != "off":
                _GEN[0] += 1
                _SLOTS[self.req_id_to_index[req_id]] = _Hist(_GEN[0], all_token_ids)
        except Exception:
            _disable("add_request")

    def remove_request(self, req_id, *args, **kwargs):
        slot = self.req_id_to_index.get(req_id)
        if slot is not None:
            _SLOTS.pop(slot, None)
        assert original_remove is not None
        return original_remove(self, req_id, *args, **kwargs)

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        *args,
        **kwargs,
    ):
        drafts = original_propose(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            *args,
            **kwargs,
        )
        if self.method != "mtp" or self.draft_logits is not None:
            return drafts
        state = getattr(self, "_prompt_lookup_state", None)
        if state is None:
            state = self._prompt_lookup_state = _State(self)
        return state.step(input_batch, num_sampled, last_sampled, kwargs, drafts)

    RequestState.add_request = add_request  # type: ignore[method-assign]
    if original_remove is not None:
        RequestState.remove_request = remove_request  # type: ignore[method-assign]
    cls.propose = propose
    cls.requires_host_token_state = True
    cls._prompt_lookup = True

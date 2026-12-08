#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, UP031
"""How an answer opens when its prompt ends d tokens past a state-block boundary.

Standard library only. Needs a running vLLM server: POST /tokenize, /detokenize
and /v1/chat/completions.

For each d the script cuts a text so that one conversation (a system message
holding the text, then a short question) has, as the server counts it, exactly
BLOCKS x BLOCK + d prompt tokens. It sends each conversation under a cache_salt
nobody used (so nothing is cached), temperature 0, max_tokens 16, with logprobs
for the five likeliest tokens, and compares the answer with the answers the
same conversation gets when it is cut to d = 12: its first token, and its first
8 tokens. An answer also counts as wrong when a word comes twice in a row
("is is").

  python3 benchmarks/boundary_opening.py --url http://127.0.0.1:8000 --model NAME
  python3 benchmarks/boundary_opening.py --url http://127.0.0.1:8000 --model NAME --beside 3
  python3 benchmarks/boundary_opening.py --url http://127.0.0.1:8000 --model NAME --block 2048

This is the #1774 reproducer. Main 16d9cbf1c fails for d = 1-7 with DFlash2 at
1024-token blocks; a last prefill of those few rows is the failing step.

--block     the server's state-block size (--mamba-block-size; 1024 in the zero-config profile)
--blocks    block boundaries in front of the prompt's end (default: as many as fit in 9216 tokens)
--d         sizes to try, in tokens past the boundary (default 1-9)
--ref       the size to compare with (default 12)
--thinking  on, off or both (default): enable_thinking in chat_template_kwargs
--repeat    requests per size, each under a salt of its own (default 2)
--opening   how many tokens of an answer must be as at the reference size (default 8)
--beside    streamed requests that keep generating while each request is sent (default 0)
--text      a plain text file to cut the system message from (default: a text of common words)

Exit 0: every answer opens as at the reference size. 1: some do not. 2: the prompts could not be sized.
"""
import argparse
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

HEAD = "You are a careful assistant. Use this reference text when answering.\n\n"
ASK = "What is the first word of the reference text?"
STORY = (
    "Write a long story, at least three thousand words, about a lighthouse "
    "keeper and a ship in a storm. Part %d."
)
MARKS = ".,;:!?)\"'"
WORDS = (
    "the of and to in is that it was for on are as with his they at be this "
    "from have or by one had not but what all were when we there can an your "
    "which their said if do will each about how up out them then she many some "
    "so these would other into has more her two like him see time could no make "
    "than first been its who now people my made over did down only way find use "
    "may water long little very after words called just where most know get "
    "through back much before go good new write our used me man too any day "
    "same right look think also around another came come work three word must "
    "because does part even place well such here take why things help put years "
    "different away again off went old number great tell men say small every "
    "found still between name should home big give air line set own under read "
    "last never us left end along while might next sound below saw something "
    "thought both few those always looked show large often together asked house "
    "world going want school important until form food keep children feet land "
    "side without boy once animals life enough took sometimes four head above "
    "kind began almost live page got earth need far hand high year mother light "
    "parts country father let night following picture being study second eyes "
    "soon times story boys since white days ever paper hard near sentence better "
    "best across during today others however sure means knew try told young "
    "miles sun ways thing whole hear example heard several change answer room "
    "sea against top turned learn point city play toward five using himself "
    "usually"
).split()


def made_up(chars):
    """A text of common words in sentences, the same on every machine."""
    state = [20261207]

    def below(n):
        state[0] = (state[0] * 1103515245 + 12345) & 0x7FFFFFFF
        return (state[0] >> 8) % n

    out, size = [], 0
    while size < chars:
        s = [WORDS[below(len(WORDS))] for _ in range(7 + below(9))]
        out.append(s[0].capitalize() + " " + " ".join(s[1:]) + ".")
        size += len(out[-1]) + 1
    return "\n\n".join(" ".join(out[i : i + 6]) for i in range(0, len(out), 6))


def cut_places(text):
    """Where the text may end: behind every word, and in front of the marks that close one."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        k = j
        while k > i + 1 and text[k - 1] in MARKS:
            k -= 1
        if k < j:
            out.append(k)
        out.append(j)
        i = j
    return out


def convo(body):
    return [{"role": "system", "content": HEAD + body}, {"role": "user", "content": ASK}]


def twice(names):
    """The first word token that comes twice in a row in a list of token strings, else None."""
    for x, y in zip(names, names[1:]):
        w = (x or "").replace("Ġ", " ").strip()
        if x == y and len(w) > 1 and w.isalpha():
            return w + " " + w
    return None


class Stop(Exception):
    pass


class Server:
    def __init__(self, url, model, thinking):
        self.url, self.model = url.rstrip("/"), model
        self.kw = {"enable_thinking": bool(thinking)}
        self.seen, self.words, self.calls = {}, {}, 0

    def post(self, path, body, soft=False):
        req = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"content-type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            why = "HTTP %d on %s: %s" % (e.code, path, e.read()[:400].decode("utf8", "replace"))
        except Exception as e:
            why = "%s on %s: %s" % (type(e).__name__, path, e)
        if soft:
            return None
        raise Stop(why)

    def tokens(self, messages, gen=True):
        """(token ids, token strings or None) of a conversation as the server renders it."""
        key = json.dumps([messages, gen])
        if key not in self.seen:
            self.calls += 1
            r = self.post(
                "/tokenize",
                {
                    "model": self.model,
                    "messages": messages,
                    "add_generation_prompt": gen,
                    "chat_template_kwargs": self.kw,
                    "return_token_strs": True,
                },
            )
            ids = r.get("tokens")
            if not isinstance(ids, list) or not ids:
                raise Stop("/tokenize gave no token list")
            strs = r.get("token_strs")
            self.seen[key] = (
                ids,
                strs if isinstance(strs, list) and len(strs) == len(ids) else None,
            )
        return self.seen[key]

    def word(self, tok):
        if tok not in self.words:
            r = self.post("/detokenize", {"model": self.model, "tokens": [tok]}, soft=True)
            self.words[tok] = r.get("prompt") if isinstance(r, dict) else None
        return self.words[tok]

    def chat(self, messages, max_tokens):
        r = self.post(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "cache_salt": "boundary-opening-%s" % uuid.uuid4().hex,
                "return_token_ids": True,
                "chat_template_kwargs": self.kw,
                "logprobs": True,
                "top_logprobs": 5,
            },
        )
        c = (r.get("choices") or [{}])[0]
        m, u = c.get("message") or {}, r.get("usage") or {}
        toks = [t for t in (c.get("token_ids") or []) if isinstance(t, int)]
        lps = [x for x in ((c.get("logprobs") or {}).get("content") or []) if isinstance(x, dict)]
        lp = lps[0] if lps else None
        top = {}
        if lp is not None:
            for t in [lp] + list(lp.get("top_logprobs") or []):
                if isinstance(t.get("logprob"), (int, float)):
                    top[t.get("token")] = math.exp(t["logprob"])
        said = (m.get("reasoning_content") or m.get("reasoning") or "") + (m.get("content") or "")
        name = lp.get("token") if lp is not None else None
        if toks:
            first = toks[0]
            if name is None:
                name = self.word(first)
        else:
            first = name = name if name is not None else (said.split() or [""])[0]
        if toks:
            names = [x.get("token") for x in lps] if len(lps) == len(toks) else [self.word(t) for t in toks]
        else:
            names = [x.get("token") for x in lps] or said.split()
        return {
            "prompt": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "made": u.get("completion_tokens"),
            "finish": c.get("finish_reason"),
            "first": first,
            "name": name,
            "p": top.get(lp.get("token")) if lp is not None else None,
            "top": top,
            "said": said,
            "opening": list(toks) if toks else list(names),
            "names": names,
            "tag": "</think>" in (m.get("content") or ""),
        }


class Beside:
    """Streamed chat requests that keep generating while the caller sends its own request."""

    def __init__(self, srv, n, wait_s=300):
        self.stop, self.lock = threading.Event(), threading.Lock()
        self.going, self.ended, self.failed, self.threads = 0, 0, [], []
        for i in range(n):
            t = threading.Thread(target=self.run, args=(srv, i), daemon=True)
            t.start()
            self.threads.append(t)
        end = time.time() + wait_s
        while time.time() < end:
            with self.lock:
                if self.going + len(self.failed) >= n:
                    break
            time.sleep(0.02)
        if self.failed or self.going < n:
            self.close()
            raise Stop(
                "the streams beside did not start: %s"
                % ("; ".join(self.failed[:2]) or "no tokens in %d s" % wait_s)
            )

    def run(self, srv, i):
        body = {
            "model": srv.model,
            "messages": [{"role": "user", "content": STORY % (i + 1)}],
            "max_tokens": 4096,
            "temperature": 0.0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_salt": "boundary-opening-beside-%s" % uuid.uuid4().hex,
        }
        req = urllib.request.Request(
            srv.url + "/v1/chat/completions",
            json.dumps(body).encode(),
            {"content-type": "application/json"},
        )
        chunks = 0
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                for line in r:
                    if self.stop.is_set():
                        return
                    if line.startswith(b"data: {"):
                        chunks += 1
                        if chunks == 4:
                            with self.lock:
                                self.going += 1
            with self.lock:
                self.ended += 1
        except Exception as e:
            with self.lock:
                if chunks < 4:
                    self.failed.append("%s: %s" % (type(e).__name__, e))
                else:
                    self.ended += 1

    def close(self):
        """Stops the streams. Returns how many had already ended by themselves."""
        self.stop.set()
        for t in self.threads:
            t.join(timeout=60)
        with self.lock:
            return self.ended


def fit(srv, text, wanted):
    """{prompt tokens: the text cut so that the conversation has exactly that many}; None if a size is stepped over."""
    places = cut_places(text)

    def count(i):
        return len(srv.tokens(convo(text[: places[i]]))[0])

    out = {}
    for want in sorted(set(wanted)):
        lo, hi = 0, len(places) - 1
        if count(hi) < want:
            raise Stop("the text is too short for %d tokens" % want)
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (mid + 1, hi) if count(mid) < want else (lo, mid)
        hit = next(
            (
                i
                for i in (lo, lo + 1, lo - 1, lo + 2, lo - 2)
                if 0 <= i < len(places) and count(i) == want
            ),
            None,
        )
        if hit is None:
            return None
        out[want] = text[: places[hit]]
    return out


def numbers(spec, top):
    out = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    if not out or min(out) < 0 or max(out) >= top:
        raise ValueError(spec)
    return out


def one_mode(a, text, thinking, ds, T):
    """Runs one thinking mode. Returns the number of answers that did not open as at the reference size."""
    srv = Server(a.url, a.model, thinking)
    mode = "on" if thinking else "off"
    probe = convo("x")
    with_gen, strs = srv.tokens(probe, True)
    without = srv.tokens(probe, False)[0]
    gen = len(with_gen) - len(without) if with_gen[: len(without)] == without else None
    print(
        "\nthinking %s: the generation prompt has %s tokens%s; block %d, boundary T = %d x %d = %d tokens"
        % (
            mode,
            gen,
            " %r" % strs[len(without) :] if strs and gen else "",
            a.block,
            T // a.block,
            a.block,
            T,
        )
    )
    sizes = [T + d for d in [a.ref] + ds]
    starts = [0] + [i + 1 for i, ch in enumerate(text[:400]) if ch == " "]
    fitted = next((f for f in (fit(srv, text[s:], sizes) for s in starts[:6]) if f), None)
    if not fitted:
        fitted = {}
        for size in sizes:
            got = next((f for f in (fit(srv, text[s:], [size]) for s in starts[:24]) if f), None)
            if not got:
                raise Stop(
                    "could not cut the text to %d tokens (%d /tokenize calls)" % (size, srv.calls)
                )
            fitted.update(got)
        print(
            "NOTE: no single cut of this text gives every size; the text starts a few words later "
            "for some of them, and their openings are not compared"
        )
    print(
        "prompts sized with %d /tokenize calls; the text begins %r%s"
        % (
            srv.calls,
            fitted[sizes[0]][:40],
            "; %d streams generate beside every request" % a.beside if a.beside else "",
        )
    )

    ref, openings, wrong, per = {}, [], 0, []
    for d in [a.ref] + ds:
        ids, strs = srv.tokens(convo(fitted[T + d]), True)
        back = min(len(ids), d + 2)
        tail = ""
        if strs and d <= 24:
            tail = "; it ends  ... " + " ".join(
                ("| " if len(ids) - back + i == T else "") + repr(s) for i, s in enumerate(strs[-back:])
            )
        print(
            "d = %d%s: %d prompt tokens%s"
            % (d, " (the reference)" if d == a.ref else "", len(ids), tail)
        )
        same_start = fitted[T + d][:60] == fitted[T + a.ref][:60]
        bad = 0
        for _ in range(a.repeat):
            beside = Beside(srv, a.beside) if a.beside else None
            try:
                r = srv.chat(convo(fitted[T + d]), a.max_tokens)
            finally:
                early = beside.close() if beside else 0
            head = r["opening"][: a.opening]
            faults = []
            if d == a.ref:
                ref[r["first"]] = r["name"]
                openings.append((head, r["names"][: a.opening]))
                verdict = "reference"
            else:
                if r["first"] not in ref:
                    best = max([r["top"].get(n) or 0.0 for n in ref.values() if n is not None] or [0.0])
                    faults.append(
                        "DIFFERENT first token"
                        + (" (a reference token had p %.3f here)" % best if r["top"] else "")
                    )
                elif same_start and not any(
                    head == o[: len(head)] or o == head[: len(o)] for o, _ in openings
                ):
                    at, near = max(
                        (
                            (
                                next((i for i, (x, y) in enumerate(zip(head, o)) if x != y), min(len(head), len(o))),
                                n,
                            )
                            for o, n in openings
                        ),
                        key=lambda t: t[0],
                    )
                    got = r["names"][at] if at < len(r["names"]) else "(end)"
                    want = near[at] if at < len(near) else "(end)"
                    faults.append("DIFFERENT at token %d: %r where d %d has %r" % (at + 1, got, a.ref, want))
                verdict = ", ".join(faults) if faults else "as at d %d" % a.ref
            again = twice(r["names"])
            if again:
                faults.append(again)
                verdict += ", %r twice in a row" % again
            if r["tag"]:
                verdict += ", closing think tag in the answer"
            if d != a.ref and faults:
                bad += 1
            note = "" if r["prompt"] == T + d else " | NOTE: the server counted %s prompt tokens" % r["prompt"]
            if early:
                note += " | NOTE: %d of the streams beside had ended before the request did" % early
            shown = " ".join(
                [str(r["first"])] * isinstance(r["first"], int) + [repr(r["name"])] * (r["name"] is not None)
            )
            print(
                "   cached %s | first token %s%s | %s | %r%s"
                % (
                    r["cached"],
                    shown,
                    " p %.3f" % r["p"] if r["p"] is not None else "",
                    verdict,
                    r["said"][:70],
                    note,
                )
            )
        if d == a.ref and len(ref) > 1:
            print(
                "   NOTE: the reference size gave %d different first tokens; each of them counts as the reference"
                % len(ref)
            )
        if d != a.ref:
            per.append("d %d: %d of %d" % (d, bad, a.repeat))
            wrong += bad
    print("thinking %s, answers not as at d %d: %s" % (mode, a.ref, " | ".join(per)))
    return wrong


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="the server, e.g. http://127.0.0.1:8000")
    ap.add_argument("--model", required=True, help="the name the server serves the model under")
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--d", default="1-9")
    ap.add_argument("--ref", type=int, default=12)
    ap.add_argument("--thinking", choices=("on", "off", "both"), default="both")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--opening", type=int, default=8)
    ap.add_argument("--beside", type=int, default=0)
    ap.add_argument("--text")
    ap.add_argument("--max-tokens", type=int, default=16)
    a = ap.parse_args()
    try:
        ds = [d for d in numbers(a.d, a.block) if d != a.ref]
    except ValueError:
        ap.error("--d: numbers from 0 to block - 1, as 7 or 6,7,8 or 1-9")
    if not ds or not 0 <= a.ref < a.block or a.repeat < 1 or a.opening < 1 or a.beside < 0:
        ap.error(
            "--d needs a size that is not --ref; --ref from 0 to block - 1; --repeat and --opening at least 1"
        )
    T = (a.blocks or max(1, 9216 // a.block)) * a.block
    try:
        sys.stdout.reconfigure(errors="backslashreplace", line_buffering=True)
    except Exception:
        pass
    need = (T + max(ds + [a.ref]) + 600) * 7
    try:
        base = open(a.text, encoding="utf8").read().strip() if a.text else made_up(need)
    except OSError as e:
        print("the text cannot be read: %s" % e)
        return 2
    if len(base.split()) < 50:
        print("the text needs at least 50 words")
        return 2
    text = (base + "\n\n") * (need // len(base) + 1)
    wrong = 0
    try:
        for thinking in {"on": (True,), "off": (False,), "both": (True, False)}[a.thinking]:
            wrong += one_mode(a, text, thinking, ds, T)
    except Stop as e:
        print("STOPPED: %s" % e)
        return 2
    print(
        "\n%s"
        % (
            "every answer opens as at the reference size"
            if not wrong
            else "1 answer does not open as at the reference size"
            if wrong == 1
            else "%d answers do not open as at the reference size" % wrong
        )
    )
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())

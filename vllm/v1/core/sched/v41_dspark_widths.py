# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic DSpark speculative width controller for DeepSeek-V4.1 PP4.

Selects a uniform speculative verification/drafting width k in [0, max_width]
for each PP4 micro-batch of size B_micro so that:
  1. Every request in a micro-batch shares the same query length (1 + k),
     guaranteeing a 100% pre-captured FULL CUDA Graph hit on target decode.
  2. At higher concurrency (large B_micro), trailing low-acceptance draft
     positions are trimmed to prevent MoE unique-expert saturation and cut
     both target verification latency and Stage-3 drafter work.
  3. When adaptive mode is enabled, per-request positional acceptance hazards
     are tracked online and k maximizes E[tokens(k)] / cost(B_micro, k) with
     hysteresis, ramping k up on easy/code prompts and down on high-entropy
     prompts or high concurrency.
  4. All knobs can be overridden live via VLLM_V41_LIVE_FILE without restart:
       dspark_k <0..5|-1>           fixed width override (-1 disables override)
       dspark_widths <spec>         e.g. "1:5,2:5,4:4,8:3,16:2,32:1" or "5,5,4,3,2"
       dspark_adapt <0|1>           toggle online hazard adaptation
       dspark_min_k <0..5>          minimum adaptive width
       dspark_cost <spec>           "B:c0,c1,...;B2:c0,c1,..." ms/round table
"""

from __future__ import annotations

import vllm.envs as envs
from vllm.v1 import v41_live

# Default conditional hazard prior P(acc >= j+1 | acc >= j) from DeepSeek-V4.1 DSpark5.
_DEFAULT_COND_PRIOR = (0.72, 0.68, 0.63, 0.61, 0.60)

# Initial round-cost estimates (ms/round) for 16x V100 PP4xTP4 by (B_micro, k).
# Calibrated via live (c, k) sweep on Cluster 4 and overridable via dspark_cost.
_DEFAULT_COST_TABLE: dict[int, tuple[float, ...]] = {
    1: (13.30, 16.80, 17.85, 18.80, 19.70, 20.60),
    2: (22.00, 24.50, 26.80, 28.80, 30.80, 32.50),
    4: (25.50, 31.80, 35.50, 38.80, 42.20, 45.20),
    8: (30.50, 46.50, 51.50, 58.00, 64.50, 70.50),
    16: (42.00, 68.50, 82.50, 96.50, 118.00, 124.00),
    24: (55.00, 90.00, 115.00, 140.00, 172.00, 188.00),
    32: (68.00, 112.00, 148.00, 184.00, 224.00, 244.00),
}


def parse_widths_spec(spec: str, max_width: int) -> list[tuple[int, int]] | None:
    """Parse width specification into sorted (min_b_micro, width) breakpoints.

    Accepts either:
      - Breakpoint form: "1:5,2:5,4:4,8:3,16:2,32:1"
      - Dense CSV form:  "5,5,4,3,2" (1-indexed by B_micro, tail clamped)
    """
    raw = spec.strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return None
    if ":" in raw:
        pairs: list[tuple[int, int]] = []
        for part in parts:
            if ":" not in part:
                return None
            b_s, w_s = part.split(":", 1)
            b = max(1, int(b_s.strip()))
            w = max(0, min(max_width, int(w_s.strip())))
            pairs.append((b, w))
        pairs.sort(key=lambda x: x[0])
        return pairs
    dense: list[tuple[int, int]] = []
    for idx, part in enumerate(parts, start=1):
        w = max(0, min(max_width, int(part)))
        dense.append((idx, w))
    return dense


def parse_cost_spec(spec: str, max_width: int) -> dict[int, tuple[float, ...]] | None:
    """Parse live cost table: '1:17,18,19,20,21,22;8:31,39,48,56,65,74'."""
    raw = spec.strip()
    if not raw:
        return None
    out: dict[int, tuple[float, ...]] = {}
    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        b_s, vals_s = entry.split(":", 1)
        try:
            b = max(1, int(b_s.strip()))
            vals = [float(x.strip()) for x in vals_s.split(",") if x.strip()]
        except ValueError:
            continue
        if not vals:
            continue
        while len(vals) < max_width + 1:
            vals.append(vals[-1] * 1.12)
        out[b] = tuple(max(0.1, v) for v in vals[: max_width + 1])
    return out or None


class V41DSparkController:
    """Batch-aware + online Hazard adaptive DSpark width controller for V4.1 PP4."""

    def __init__(
        self,
        max_width: int,
        widths_spec: str | None = None,
        adapt: bool | None = None,
        min_width: int = 1,
        decay: float = 0.85,
        prior_n: float = 4.0,
        hyst: float = 0.025,
        probe_every: int = 12,
    ) -> None:
        self.max_width = max(0, int(max_width))
        env_widths = envs.VLLM_V41_DSPARK_WIDTHS if widths_spec is None else widths_spec
        env_adapt = envs.VLLM_V41_DSPARK_ADAPT == "1" if adapt is None else bool(adapt)
        self._env_widths_spec = env_widths
        self._env_breakpoints = parse_widths_spec(env_widths, self.max_width)
        self._env_adapt = env_adapt
        self.min_width = max(0, min(self.max_width, int(min_width)))
        self.decay = float(decay)
        self.prior_n = float(prior_n)
        self.hyst = float(hyst)
        self.probe_every = max(1, int(probe_every))

        prior = list(_DEFAULT_COND_PRIOR[: self.max_width])
        while len(prior) < self.max_width:
            prior.append(prior[-1] * 0.9 if prior else 0.5)
        self._prior = tuple(prior)

        self._cost_table: dict[int, tuple[float, ...]] = dict(_DEFAULT_COST_TABLE)
        self._cached_live_widths_str: str = ""
        self._cached_live_breakpoints: list[tuple[int, int]] | None = None
        self._cached_live_cost_str: str = ""
        self._cached_live_cost: dict[int, tuple[float, ...]] | None = None

        # req_id -> [reach[K], acc[K], sat_streak]
        self._req_state: dict[str, list] = {}
        # key ("req:<id>" for B=1 or "b:<B_micro>") -> [cur_k, steps_below_max]
        self._cur_k_state: dict[str, list[int]] = {}

    def _active_breakpoints(self) -> list[tuple[int, int]] | None:
        live_s = v41_live.get_str("dspark_widths", "")
        if live_s != self._cached_live_widths_str:
            self._cached_live_widths_str = live_s
            self._cached_live_breakpoints = (
                parse_widths_spec(live_s, self.max_width) if live_s else None
            )
        if self._cached_live_breakpoints is not None:
            return self._cached_live_breakpoints
        return self._env_breakpoints

    def _active_cost_table(self) -> dict[int, tuple[float, ...]]:
        live_s = v41_live.get_str("dspark_cost", "")
        if live_s != self._cached_live_cost_str:
            self._cached_live_cost_str = live_s
            self._cached_live_cost = (
                parse_cost_spec(live_s, self.max_width) if live_s else None
            )
        if self._cached_live_cost is not None:
            return self._cached_live_cost
        return self._cost_table

    @property
    def live_fixed_k(self) -> int:
        val = v41_live.get("dspark_k", -1)
        if val < 0:
            return -1
        return min(self.max_width, val)

    @property
    def adaptive_enabled(self) -> bool:
        live_val = v41_live.get("dspark_adapt", -1)
        if live_val >= 0:
            return live_val != 0
        return self._env_adapt

    @property
    def active_min_width(self) -> int:
        live_val = v41_live.get("dspark_min_k", -1)
        if live_val >= 0:
            return max(0, min(self.max_width, live_val))
        return self.min_width

    @property
    def is_active(self) -> bool:
        return (
            self.live_fixed_k >= 0
            or self._active_breakpoints() is not None
            or self.adaptive_enabled
        )

    def table_width(self, b_micro: int) -> int:
        bp = self._active_breakpoints()
        if not bp:
            return self.max_width
        b = max(1, int(b_micro))
        chosen = bp[0][1]
        for threshold, w in bp:
            if b >= threshold:
                chosen = w
            else:
                break
        return max(0, min(self.max_width, chosen))

    def cost_vector(self, b_micro: int) -> list[float]:
        """Linearly interpolate cost(B_micro, k) for k = 0..max_width."""
        table = self._active_cost_table()
        keys = sorted(table.keys())
        b = max(1, int(b_micro))
        if b <= keys[0]:
            vec = list(table[keys[0]])
        elif b >= keys[-1]:
            # Extrapolate linearly from the last two breakpoints for B > max key.
            if len(keys) >= 2:
                b0, b1 = keys[-2], keys[-1]
                v0, v1 = table[b0], table[b1]
                t = (b - b1) / float(b1 - b0)
                vec = [max(0.1, v1[i] + t * (v1[i] - v0[i])) for i in range(len(v1))]
            else:
                vec = list(table[keys[-1]])
        else:
            vec = list(table[keys[0]])
            for i in range(len(keys) - 1):
                b0, b1 = keys[i], keys[i + 1]
                if b0 <= b <= b1:
                    t = (b - b0) / float(b1 - b0)
                    v0, v1 = table[b0], table[b1]
                    vec = [v0[j] + t * (v1[j] - v0[j]) for j in range(len(v0))]
                    break
        while len(vec) < self.max_width + 1:
            vec.append(vec[-1] * 1.12)
        return vec[: self.max_width + 1]

    def feedback(
        self, req_id: str, num_draft_tokens: int, num_accepted_tokens: int
    ) -> None:
        if self.max_width <= 0 or num_draft_tokens <= 0:
            return
        state = self._req_state.get(req_id)
        if state is None:
            state = self._req_state[req_id] = [
                [0.0] * self.max_width,
                [0.0] * self.max_width,
                0,
            ]
        reach: list[float] = state[0]
        acc: list[float] = state[1]
        decay = self.decay
        for j in range(self.max_width):
            reach[j] *= decay
            acc[j] *= decay
        k = min(int(num_draft_tokens), self.max_width)
        a = max(0, min(int(num_accepted_tokens), k))
        for j in range(min(a + 1, k)):
            reach[j] += 1.0
            if j < a:
                acc[j] += 1.0
        state[2] = state[2] + 1 if a >= k else 0

    def request_hazards(self, req_id: str) -> list[float]:
        state = self._req_state.get(req_id)
        if state is None:
            return list(self._prior)
        reach, acc = state[0], state[1]
        q: list[float] = []
        prev_q = 1.0
        prev_p = 1.0
        for j in range(self.max_width):
            # Extrapolate unreached deeper positions smoothly from observed prefix.
            ext = min(prev_q * self._prior[j] / max(prev_p, 1e-6), 0.98)
            qj = (acc[j] + self.prior_n * ext) / (reach[j] + self.prior_n)
            qj = max(0.01, min(0.99, qj))
            q.append(qj)
            prev_q = qj
            prev_p = self._prior[j]
        return q

    def expected_tokens_curve(self, req_ids: list[str], max_k: int) -> list[float]:
        """Mean E[accepted_tokens + 1] across req_ids for k = 0..max_k."""
        if not req_ids:
            out = [1.0]
            term = 1.0
            for j in range(max_k):
                term *= self._prior[j]
                out.append(out[-1] + term)
            return out
        totals = [0.0] * (max_k + 1)
        for req_id in req_ids:
            q = self.request_hazards(req_id)
            toks = 1.0
            term = 1.0
            totals[0] += toks
            for k in range(1, max_k + 1):
                term *= q[k - 1]
                toks += term
                totals[k] += toks
        inv_n = 1.0 / float(len(req_ids))
        return [t * inv_n for t in totals]

    def select_k(self, req_ids: list[str], b_micro: int) -> int:
        """Choose uniform speculative width k for a micro-batch."""
        if self.max_width <= 0:
            return 0
        fixed = self.live_fixed_k
        if fixed >= 0:
            return fixed
        b = max(1, int(b_micro))
        cap = self.table_width(b)
        if not self.adaptive_enabled:
            return cap
        lo = min(self.active_min_width, cap)
        if lo >= cap:
            return cap

        # Adaptive mode optimizes over [lo, max_width] using measured cost(B, k),
        # bounded above by table_width(B) if an explicit table cap was set.
        hi = cap
        exp_toks = self.expected_tokens_curve(req_ids, hi)
        costs = self.cost_vector(b)
        rates = [exp_toks[k] / costs[k] for k in range(hi + 1)]
        best_k = max(range(lo, hi + 1), key=lambda k: rates[k])
        # For low-concurrency micro-batches (c <= 16, B_micro <= 4), keep full
        # speculative width hi unless a narrower width beats hi by > 6%, avoiding
        # premature trimming on mixed/code prompts where marginal verify cost is small.
        if b <= 4 and best_k < hi and rates[best_k] <= 1.06 * rates[hi]:
            best_k = hi

        state_key = f"req:{req_ids[0]}" if b == 1 and len(req_ids) == 1 else f"b:{b}"
        cur_entry = self._cur_k_state.get(state_key)
        if cur_entry is None:
            cur_k = best_k
            cur_entry = self._cur_k_state[state_key] = [cur_k, 0]
        else:
            cur_k = max(lo, min(hi, cur_entry[0]))
            if best_k != cur_k and rates[best_k] > (1.0 + self.hyst) * rates[cur_k]:
                cur_k = best_k
                cur_entry[0] = cur_k
                cur_entry[1] = 0
            else:
                cur_entry[0] = cur_k
                # Gentle exploration probe if locked below hi and saturating.
                if cur_k < hi:
                    sat = sum(
                        1
                        for rid in req_ids
                        if self._req_state.get(rid, [None, None, 0])[2] >= 2
                    )
                    if req_ids and sat * 2 >= len(req_ids):
                        cur_entry[1] += 1
                        if cur_entry[1] >= self.probe_every:
                            cur_entry[1] = 0
                            return min(hi, cur_k + 1)
                    else:
                        cur_entry[1] = 0
        return cur_k

    def forget(self, live_req_ids) -> None:
        if len(self._req_state) > len(live_req_ids):
            for req_id in list(self._req_state):
                if req_id not in live_req_ids:
                    del self._req_state[req_id]
        if len(self._cur_k_state) > len(live_req_ids) + 64:
            for key in list(self._cur_k_state):
                if key.startswith("req:") and key[4:] not in live_req_ids:
                    del self._cur_k_state[key]

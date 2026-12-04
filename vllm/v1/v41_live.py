# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_LIVE_FILE=path (diagnostic, default off): "key value" lines that
override V4.1 PP scheduling knobs while the server runs, re-read when the
file changes (A/B without a restart). Unset or missing keys use the
defaults the callers pass."""

import os
import time

import vllm.envs as envs

_PATH = envs.VLLM_V41_LIVE_FILE
_STATE: dict = {"checked": 0.0, "mtime": None, "values": {}, "strs": {}}


def _refresh() -> None:
    if not _PATH:
        return
    now = time.monotonic()
    if now - _STATE["checked"] > 0.5:
        _STATE["checked"] = now
        try:
            mtime = os.stat(_PATH).st_mtime_ns
        except OSError:
            mtime = 0
        if mtime != _STATE["mtime"]:
            values = {}
            strs = {}
            if mtime:
                with open(_PATH) as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        parts = line.split(None, 1)
                        if len(parts) == 2:
                            k, raw_v = parts[0], parts[1].strip()
                            strs[k] = raw_v
                            if raw_v.lstrip("-").isdigit():
                                values[k] = int(raw_v)
            _STATE.update(mtime=mtime, values=values, strs=strs)


def get(key: str, default: int) -> int:
    if not _PATH:
        return default
    _refresh()
    return _STATE["values"].get(key, default)


def get_str(key: str, default: str = "") -> str:
    if not _PATH:
        return default
    _refresh()
    return _STATE["strs"].get(key, default)

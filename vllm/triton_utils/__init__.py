# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from typing import TYPE_CHECKING

from vllm.triton_utils.importing import (
    HAS_TRITON,
    TritonLanguagePlaceholder,
    TritonPlaceholder,
)

if TYPE_CHECKING or HAS_TRITON:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice
else:
    triton = TritonPlaceholder()
    tl = TritonLanguagePlaceholder()
    tldevice = TritonLanguagePlaceholder()

LOG2E = 1.4426950408889634
LOGE2 = 0.6931471805599453


def set_worker_triton_cache_dir(cache_root: str) -> None:
    """Resolve the persistent cache before Inductor picks a graph-specific path."""
    if "TRITON_CACHE_DIR" in os.environ:
        return
    triton_home = os.environ.get("TRITON_HOME")
    os.environ["TRITON_CACHE_DIR"] = (
        os.path.join(triton_home, ".triton", "cache")
        if triton_home is not None
        else os.path.join(cache_root, "triton")
    )


__all__ = [
    "HAS_TRITON",
    "triton",
    "tl",
    "tldevice",
    "LOG2E",
    "LOGE2",
    "set_worker_triton_cache_dir",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Monitor unexpected Triton kernel JIT compilation during inference.

After server warmup completes, any Triton JIT compilation or autotuning
event indicates a cache miss or unexpected input shape that causes a
latency spike. This module registers hooks in the Triton runtime to
detect and log such events so they can be investigated.

Currently monitors:
- Triton ``@triton.autotune`` cache misses (via ``knobs.autotuning.print``)
- Triton kernel builds, one warning per build with the time it took
  (via ``knobs.compilation.listener``)
- With a Triton that has no compilation listener: ``@triton.jit`` first-time
  compilations (via ``knobs.runtime.jit_post_compile_hook``)
"""

import os

from vllm.logger import init_logger
from vllm.triton_utils.importing import HAS_TRITON

logger = init_logger(__name__)

_active: bool = False


def is_active() -> bool:
    """Return whether the JIT compilation monitor is currently active."""
    return _active


def activate() -> None:
    """Enable JIT compilation monitoring after warmup.

    Call once per worker process at the end of
    :func:`compile_or_warm_up_model`.  After activation every Triton
    kernel compilation or autotuning benchmark that happens during
    inference will be logged as a warning.

    Safe to call multiple times — subsequent calls are no-ops.

    If the user has explicitly set ``TRITON_PRINT_AUTOTUNING=0`` in
    their environment, autotuning printing is left disabled; the JIT
    compilation listener (or hook) is still registered regardless.
    """
    global _active
    if _active:
        return
    _active = True

    _setup_triton_autotuning_print()
    if not _setup_triton_compilation_listener():
        _setup_triton_jit_hook()

    logger.info(
        "Kernel JIT monitor activated — Triton JIT compilations "
        "during inference will be logged as warnings."
    )


# ------------------------------------------------------------------
# Triton autotuning print
# ------------------------------------------------------------------


def _setup_triton_autotuning_print() -> None:
    """Enable ``TRITON_PRINT_AUTOTUNING`` unless the user opted out."""
    if not HAS_TRITON:
        return
    from triton import knobs  # type: ignore[import-untyped]

    user_val = os.environ.get("TRITON_PRINT_AUTOTUNING")
    if user_val == "0":
        logger.debug(
            "TRITON_PRINT_AUTOTUNING=0 set by user — "
            "autotuning messages will stay suppressed."
        )
        return

    knobs.autotuning.print = True


# ------------------------------------------------------------------
# Triton compilation listener
# ------------------------------------------------------------------


def _setup_triton_compilation_listener() -> bool:
    """Register a compilation listener that warns on every kernel build.

    Triton calls ``knobs.compilation.listener`` at the end of every
    compilation and says whether the kernel came out of its disk cache.
    ``jit_post_compile_hook`` cannot tell: it fires for a kernel that was only
    loaded from disk too, and says nothing about the time a build took.

    Returns False when the installed Triton has no such listener.
    """
    if not HAS_TRITON:
        return False
    from triton import knobs  # type: ignore[import-untyped]

    compilation = getattr(knobs, "compilation", None)
    if compilation is None or not hasattr(compilation, "listener"):
        return False
    existing_listener = compilation.listener

    def _on_compile(**kwargs):
        # Triton internal API, like the hook below: accept **kwargs so an
        # upstream change cannot raise TypeError inside a kernel call.
        if not kwargs.get("cache_hit"):
            # Not warning_once: one kernel is built once per specialization
            # and per rank, and every one of those builds stalls the engine.
            logger.warning(
                "Triton kernel JIT compilation during inference: %s took "
                "%.2f s. This causes a latency spike; consider extending "
                "warmup to cover this shape/config.",
                getattr(kwargs.get("src"), "name", "<unknown>"),
                getattr(kwargs.get("times"), "total", 0) / 1e6,
            )
        if existing_listener is not None:
            existing_listener(**kwargs)

    compilation.listener = _on_compile
    return True


# ------------------------------------------------------------------
# Triton JIT compilation hook
# ------------------------------------------------------------------


def _setup_triton_jit_hook() -> None:
    """Register a ``jit_post_compile_hook`` that warns on compilation."""
    if not HAS_TRITON:
        return
    from triton import knobs  # type: ignore[import-untyped]

    existing_hook = knobs.runtime.jit_post_compile_hook

    def _on_jit_compile(**kwargs):
        # `jit_post_compile_hook` is Triton internal API and its
        # signature has changed across releases (kwargs added/renamed).
        # Accept **kwargs so an upstream change cannot crash this hook
        # with TypeError, and forward the full kwarg set to any
        # pre-existing hook unchanged.
        fn = kwargs.get("fn")
        fn_name = getattr(fn, "name", "<unknown>")
        logger.warning_once(
            "Triton kernel JIT compilation during inference: %s. "
            "This causes a latency spike; consider extending warmup "
            "to cover this shape/config.",
            fn_name,
        )
        if existing_hook is not None:
            return existing_hook(**kwargs)
        return None

    knobs.runtime.jit_post_compile_hook = _on_jit_compile

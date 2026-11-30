# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-local resources carried by an engine and its forward contexts.

Resources are bound after configuration transfer. The configuration's declared
fields stay serializable and hashable; this private runtime map is not a policy
input. A forward borrows the same owners, never a copy of their mutable state.
"""

from contextlib import ExitStack, contextmanager
from typing import Any, TypeVar

_Config = TypeVar("_Config")

# Per-device runtime limits recorded during Worker.init_device() so kernels
# invoked outside a set_current_vllm_config() context (such as weight
# post-processing or forward/warmup helpers) can still read the engine's
# true VRAM budget and dense prefill workspace ceiling without re-probing.
_DEVICE_GPU_MEMORY_BUDGET_BYTES: dict[int, int] = {}
_DEVICE_PREFILL_CEILING_ELEMENTS: dict[int, int] = {}
_DEVICE_TIE_WORD_EMBEDDINGS: dict[int, bool] = {}


def set_device_runtime_limits(
    device_index: int,
    *,
    gpu_memory_budget_bytes: int | None = None,
    prefill_ceiling_elements: int | None = None,
    tie_word_embeddings: bool | None = None,
) -> None:
    if gpu_memory_budget_bytes is not None and gpu_memory_budget_bytes > 0:
        _DEVICE_GPU_MEMORY_BUDGET_BYTES[int(device_index)] = int(
            gpu_memory_budget_bytes
        )
    if prefill_ceiling_elements is not None and prefill_ceiling_elements >= 0:
        _DEVICE_PREFILL_CEILING_ELEMENTS[int(device_index)] = int(
            prefill_ceiling_elements
        )
    if tie_word_embeddings is not None:
        _DEVICE_TIE_WORD_EMBEDDINGS[int(device_index)] = bool(tie_word_embeddings)


def get_device_gpu_memory_budget_bytes(device_index: int) -> int | None:
    resources = current_runtime_resources()
    if resources is not None:
        budget = resources.get("gpu_memory_budget_bytes")
        if isinstance(budget, int) and budget > 0:
            return budget
    return _DEVICE_GPU_MEMORY_BUDGET_BYTES.get(int(device_index))


def get_device_prefill_ceiling_elements(device_index: int) -> int:
    resources = current_runtime_resources()
    if resources is not None:
        ceiling = resources.get("sm70_prefill_ceiling_elements")
        if isinstance(ceiling, int) and ceiling > 0:
            return ceiling
    return _DEVICE_PREFILL_CEILING_ELEMENTS.get(int(device_index), 0)


def get_device_tie_word_embeddings(device_index: int) -> bool | None:
    resources = current_runtime_resources()
    if resources is not None and "tie_word_embeddings" in resources:
        return bool(resources["tie_word_embeddings"])
    return _DEVICE_TIE_WORD_EMBEDDINGS.get(int(device_index))


class _RuntimeResources(dict[str, Any]):
    """Configuration transfers carry policies, never worker-local live owners."""

    def __reduce__(self):
        return type(self), ()


def runtime_resources_for(config) -> dict[str, Any]:
    resources = getattr(config, "_runtime_resources", None)
    if not resources:
        from vllm.config.execution_policy import BOUND_POLICY_OWNERS

        policies = {}
        for path in BOUND_POLICY_OWNERS:
            policy = config
            for part in path.split("."):
                policy = getattr(policy, part, None)
            if policy is not None:
                policies[path] = policy
        resources = _RuntimeResources(
            {
                "execution_policies": policies,
                "fla_schedule": getattr(
                    getattr(getattr(config, "kernel_config", None), "gdn", None),
                    "schedule",
                    None,
                ),
                "spec_decode_trace": getattr(
                    getattr(config, "observability_config", None),
                    "spec_decode_trace",
                    None,
                ),
                "runtime_trace": getattr(
                    getattr(config, "observability_config", None), "runtime_trace", None
                ),
            }
        )
        config._runtime_resources = resources
        if resources["runtime_trace"] is not None:
            from vllm.diagnostics import EngineDiagnostics

            resources["diagnostics"] = EngineDiagnostics(resources["runtime_trace"])
    return resources


def current_runtime_resources() -> dict[str, Any] | None:
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if is_forward_context_available():
        return get_forward_context().runtime_resources
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return runtime_resources_for(config) if config is not None else None


def share_runtime_resources(derived: _Config, parent: Any) -> _Config:
    """Let a config derived from `parent` for the same worker borrow its
    resources and return it.

    `dataclasses.replace` does not carry this private map, so a drafter built
    from a copy of the target's config would bind its native owners to a fresh
    map, while it runs in the target's forward context, which activates only
    the target's owners.
    """
    # A private map outside the declared config fields, as in
    # runtime_resources_for: never serialized or hashed.
    setattr(derived, "_runtime_resources", runtime_resources_for(parent))  # noqa: B010
    return derived


def release_runtime_resources(config) -> None:
    """Release initialized owners without loading unused components."""
    resources = getattr(config, "_runtime_resources", {})
    for owner in resources.values():
        close = getattr(owner, "close", None)
        if close is not None:
            close()
    resources.clear()


@contextmanager
def activate_runtime_resources(resources):
    """Borrow provider execution contexts registered during initialization."""
    with ExitStack() as stack:
        for owner in resources.get("execution_context_owners", ()):
            stack.enter_context(owner.activate())
        yield

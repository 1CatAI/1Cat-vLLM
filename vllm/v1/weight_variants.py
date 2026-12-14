# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request weight variants (``--weight-variants``): generic runtime parts.

A variant is a plain LoRA adapter that the model merges into its own weights
in place. Weight addresses never change, so fused kernels and captured graphs
run unchanged for every variant, and the base path runs exactly the code it
would run without variants. The pieces here are model independent:

* the API layer maps a request's ``model`` to a variant id
  (:func:`tag_request_params`); clients cannot pick a variant any other way;
* the input processor salts the prefix cache per variant
  (:func:`weight_variant_cache_salt`);
* the scheduler runs one variant per step (:class:`WeightVariantGate`) and
  publishes it in ``SchedulerOutput.weight_variant``;
* the model runner builds the model's merge manager after loading weights
  (:func:`create_weight_variant_manager`) and switches it before each forward.

Variant ids follow the order of ``ModelConfig.weight_variants``: 0 is the base
weights and ``i`` the ``i``-th adapter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from vllm.logger import init_logger

if TYPE_CHECKING:
    import torch

    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)

# ``SamplingParams.extra_args`` key carrying the variant id of a request.
WEIGHT_VARIANT_ARG = "weight_variant"


def variant_names(model_config: ModelConfig) -> list[str]:
    return list(model_config.weight_variants or ())


def variant_name(names: list[str], variant_id: int) -> str:
    if variant_id <= 0:
        return "base"
    return names[variant_id - 1] if variant_id <= len(names) else "?"


def variant_id_for_model(model_config: ModelConfig, model_name: str | None) -> int:
    names = variant_names(model_config)
    if not model_name or model_name not in names:
        return 0
    return names.index(model_name) + 1


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------
def tag_request_params(params: Any, model_config: ModelConfig, model_name: str | None):
    """API layer: the request's ``model`` alone decides its variant.

    Any client-supplied ``weight_variant`` extra argument is dropped.
    """
    if not model_config.weight_variants:
        return
    variant = variant_id_for_model(model_config, model_name)
    if not hasattr(params, "extra_args"):
        if variant:
            raise ValueError(
                f"Model {model_name!r} is a weight variant; beam search is not "
                "supported for weight variants."
            )
        return
    extra = params.extra_args
    if not variant and not (extra and WEIGHT_VARIANT_ARG in extra):
        return
    tagged = dict(extra or {})
    tagged.pop(WEIGHT_VARIANT_ARG, None)
    if variant:
        tagged[WEIGHT_VARIANT_ARG] = variant
    params.extra_args = tagged


def request_variant(sampling_params: Any, num_variants: int) -> int:
    """Variant id of a request (0 for base or an invalid tag)."""
    extra = getattr(sampling_params, "extra_args", None)
    if not extra or num_variants <= 0:
        return 0
    value = extra.get(WEIGHT_VARIANT_ARG)
    if value is None or isinstance(value, bool):
        return 0
    try:
        variant = int(value)
    except (TypeError, ValueError):
        return 0
    return variant if 0 < variant <= num_variants else 0


def weight_variant_cache_salt(
    sampling_params: Any, cache_salt: str | None, model_config: ModelConfig
) -> str | None:
    """Keep the prefix-cache blocks of different variants apart."""
    if not model_config.weight_variants:
        return cache_salt
    names = variant_names(model_config)
    variant = request_variant(sampling_params, len(names))
    if not variant:
        return cache_salt
    return f"wv:{variant_name(names, variant)}:" + (cache_salt or "")


# --------------------------------------------------------------------------
# Scheduler: one variant per step
# --------------------------------------------------------------------------
_FAR_STEP = 1 << 62


class WeightVariantGate:
    """Wraps a scheduler's ``schedule`` so that a step only holds one variant.

    Requests of other variants are hidden for the duration of the call:
    running ones become ineligible (``next_decode_eligible_step``, which every
    phase computation already honours) and waiting ones are taken out of the
    queues and put back afterwards. When several variants have work, the
    resident one keeps the GPU for ``turn_steps`` steps with scheduled tokens,
    then the next one takes over.
    """

    def __init__(self, names: list[str], turn_steps: int) -> None:
        self.names = list(names)
        self.turn_steps = max(1, int(turn_steps))
        self.current = 0
        self.turn_done = 0
        self._in_schedule = False

    @classmethod
    def install(cls, scheduler: Any, model_config: ModelConfig) -> WeightVariantGate:
        gate = cls(variant_names(model_config), model_config.weight_variant_turn_steps)
        original = scheduler.schedule

        def schedule() -> SchedulerOutput:
            return gate.schedule(scheduler, original)

        scheduler.schedule = schedule
        logger.info(
            "Weight variants enabled in the scheduler: %s (turn=%d steps).",
            gate.names,
            gate.turn_steps,
        )
        return gate

    def _variant(self, request: Any) -> int:
        return request_variant(
            getattr(request, "sampling_params", None), len(self.names)
        )

    def schedule(self, scheduler: Any, original: Any) -> SchedulerOutput:
        if self._in_schedule:
            return original()
        current = self.current
        done = self.turn_done
        turn_steps = self.turn_steps
        running = list(scheduler.running)
        queues = [
            q
            for q in (
                getattr(scheduler, "waiting", None),
                getattr(scheduler, "skipped_waiting", None),
            )
            if q is not None
        ]
        active = {self._variant(r) for r in running}
        for queue in queues:
            active.update(self._variant(r) for r in queue)

        if not active or active == {current}:
            step_variant = current if not active else next(iter(active))
        elif current in active and done < turn_steps:
            step_variant = current
        else:
            ordered = sorted(active)
            later = [v for v in ordered if v > current]
            step_variant = later[0] if later else ordered[0]
        if step_variant != current:
            done = 0

        bumped: list[tuple[Any, int]] = []
        held: list[tuple[Any, list[Any]]] = []
        self._in_schedule = True
        try:
            for req in running:
                if self._variant(req) != step_variant:
                    bumped.append((req, req.next_decode_eligible_step))
                    req.next_decode_eligible_step = _FAR_STEP
            for queue in queues:
                drop = [r for r in queue if self._variant(r) != step_variant]
                if drop:
                    queue.remove_requests(drop)
                    held.append((queue, drop))
            output = original()
        finally:
            for req, old in bumped:
                if req.next_decode_eligible_step == _FAR_STEP:
                    req.next_decode_eligible_step = old
            for queue, drop in held:
                for req in reversed(drop):
                    queue.prepend_request(req)
            self._in_schedule = False

        output.weight_variant = step_variant
        self.current = step_variant
        if output.total_num_scheduled_tokens > 0:
            self.turn_done = done + 1
        else:
            # Nothing ran for this variant: let the next one go first.
            self.turn_done = turn_steps if len(active) > 1 else done
        if step_variant != current:
            logger.debug(
                "Weight variant turn: %s -> %s (active=%s)",
                variant_name(self.names, current),
                variant_name(self.names, step_variant),
                sorted(variant_name(self.names, v) for v in active),
            )
        return output


# --------------------------------------------------------------------------
# Model runner
# --------------------------------------------------------------------------
class WeightVariantManager(Protocol):
    """What the model runner needs from a model's merge manager."""

    def set_variant(self, variant: int | None) -> None:
        """Make ``variant`` resident before a forward (None keeps the current)."""
        ...


def create_weight_variant_manager(
    model: torch.nn.Module, vllm_config: VllmConfig, device: torch.device
) -> WeightVariantManager | None:
    """Build the model's merge manager on every tensor-parallel rank.

    The model declares its factory in ``MODELS_CONFIG_MAP``
    (``VerifyAndUpdateConfig.weight_variant_manager``); configuration has
    already rejected models without one. All ranks agree on the outcome: if
    any rank fails, startup fails on every rank instead of serving base
    weights under a variant name.
    """
    import torch

    from vllm.distributed import get_tp_group
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.utils.import_utils import resolve_obj_by_qualname

    model_config = vllm_config.model_config
    config_cls = MODELS_CONFIG_MAP.get(model_config.architecture)
    factory_name = getattr(config_cls, "weight_variant_manager", None)
    manager: WeightVariantManager | None = None
    error: BaseException | None = None
    try:
        if factory_name is None:
            raise ValueError(
                f"{model_config.architecture} does not support weight variants"
            )
        factory = resolve_obj_by_qualname(factory_name)
        manager = factory(model, vllm_config, device)
    except Exception as exc:  # reported after the ranks agree
        error = exc

    group = get_tp_group()
    ok = error is None
    if group.world_size > 1:
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        ok = bool(flag.item())
    if error is not None:
        raise RuntimeError(
            f"Weight variants failed to build on tensor-parallel rank "
            f"{group.rank_in_group}: {error}"
        ) from error
    if not ok:
        raise RuntimeError(
            "Weight variants failed to build on another tensor-parallel rank; "
            "see that rank's log."
        )
    return manager

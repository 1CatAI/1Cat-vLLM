# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.config import CompilationConfig, ModelConfig, VllmConfig
from vllm.v1.spec_decode import dflash
from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
    clone_draft_compilation_config,
)


def test_draft_config_copy_skips_non_init_fields():
    # VllmConfig declares sm70_acceleration_report with Field(init=False).
    # dataclasses.replace passes it to the constructor anyway, which pydantic
    # rejects; the DFlash/DSpark proposer copies the target config on load.
    config = VllmConfig(
        model_config=ModelConfig(model="facebook/opt-125m", max_model_len=512)
    )
    config.sm70_acceleration_report = {"profile": "test"}
    copy = dflash.replace(config, additional_config={"draft": True})
    assert copy.additional_config == {"draft": True}


def test_clone_draft_compilation_config_isolates_cache_and_shares_context():
    comp = CompilationConfig(cache_dir="/tmp/target-cache")
    comp.local_cache_dir = "/tmp/target-local"
    comp.traced_files.add("target.py")
    sentinel = object()
    comp.static_forward_context["layer.0"] = sentinel

    cloned = clone_draft_compilation_config(comp)
    assert cloned is not comp
    assert cloned.static_forward_context is comp.static_forward_context
    assert cloned.cache_dir == ""
    assert cloned.local_cache_dir == ""
    assert cloned.traced_files == set()
    assert cloned.runtime is not comp.runtime
    cloned.cache_dir = "/tmp/draft-cache"
    cloned.traced_files.add("draft.py")
    assert comp.cache_dir == "/tmp/target-cache"
    assert comp.traced_files == {"target.py"}

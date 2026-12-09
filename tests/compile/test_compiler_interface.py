# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from vllm.compilation.compiler_interface import (
    InductorAdaptor,
    InductorStandaloneAdaptor,
)


@pytest.mark.parametrize("override", ["worker", "triton_home", "explicit"])
def test_worker_triton_cache_survives_graph_switch(tmp_path, monkeypatch, override):
    from vllm.triton_utils import set_worker_triton_cache_dir

    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_HOME", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    root = tmp_path / "vllm"
    expected = root / "triton"
    if override == "triton_home":
        monkeypatch.setenv("TRITON_HOME", str(tmp_path))
        expected = tmp_path / ".triton" / "cache"
    elif override == "explicit":
        expected = tmp_path / "operator-cache"
        monkeypatch.setenv("TRITON_CACHE_DIR", str(expected))

    set_worker_triton_cache_dir(str(root))
    for graph in ("first", "second"):
        InductorAdaptor().initialize_cache(str(tmp_path / graph))
        assert os.environ["TRITON_CACHE_DIR"] == str(expected)


@pytest.mark.parametrize("save_format", ["binary", "unpacked"])
def test_inductor_standalone_load_uses_current_cache_dir(
    tmp_path: Path,
    save_format: str,
):
    old_cache_dir = tmp_path / "old"
    new_cache_dir = tmp_path / "new"
    key = "artifact_shape_None_subgraph_0"

    adaptor = InductorStandaloneAdaptor(save_format=save_format)
    adaptor.initialize_cache(str(new_cache_dir))

    # Simulate a handle persisted before the cache directory was relocated.
    handle = (key, str(old_cache_dir / key))

    with (
        patch(
            "torch._inductor.CompiledArtifact.load",
            return_value=MagicMock(),
        ) as load_mock,
        patch(
            "torch._inductor.compile_fx.graph_returns_tuple",
            return_value=True,
        ),
    ):
        adaptor.load(
            handle=handle,
            graph=MagicMock(),
            example_inputs=[],
            graph_index=0,
            compile_range=MagicMock(),
        )

    load_mock.assert_called_once_with(
        path=str(new_cache_dir / key),
        format=save_format,
    )

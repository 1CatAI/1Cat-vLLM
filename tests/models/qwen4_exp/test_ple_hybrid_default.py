# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import vllm.models.qwen4_exp.common.ple as ple

GIB = 1 << 30


def _checkpoint(tmp_path, table_gib: int):
    weight_map = {
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight": (
            "model-plefp8-00000.safetensors"
        ),
        "model.language_model.layers.0.mlp.gate.weight": "model-bf16-00001.safetensors",
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    with open(tmp_path / "model-plefp8-00000.safetensors", "wb") as f:
        f.truncate(table_gib * GIB)  # sparse: only the size matters
    return str(tmp_path)


def test_table_bytes_counts_only_ple_shards(tmp_path):
    path = _checkpoint(tmp_path, 3)
    assert ple.ple_table_bytes(path) == 3 * GIB
    assert ple.ple_table_bytes("org/remote-model") is None


def test_hybrid_default_uses_physical_memory(monkeypatch, tmp_path):
    path = _checkpoint(tmp_path, 40)
    # MemAvailable is never consulted: processes resolving the defaults after
    # others pinned their shares must reach the same placement.
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 0)
    # Reserve 64/4 = 16 GiB, fair share (64 - 16) / 4 - 2 = 10 GiB per rank,
    # table share 40 / 4 = 10 GiB.
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 64 * GIB)
    assert ple.default_hybrid_host_gib(path, 4) == 10.0
    # 0.75 * 40 GiB + 8 GiB reserve = 38 GiB is the smallest host for hybrid.
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 37 * GIB)
    assert ple.default_hybrid_host_gib(path, 4) is None
    assert ple.default_hybrid_host_gib("org/remote-model", 4) is None


def test_apply_keeps_an_explicit_host_budget(monkeypatch, tmp_path):
    path = _checkpoint(tmp_path, 40)
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 64 * GIB)
    defaults: dict[str, str] = {}
    assert ple.apply_hybrid_ple_defaults(defaults, path, 4) == 10.0
    assert defaults == {
        "VLLM_SM70_QWEN38_HYBRID_PLE": "1",
        "VLLM_QWEN4EXP_PLE_HOST_GIB": "10.0",
    }
    defaults = {"VLLM_QWEN4EXP_PLE_HOST_GIB": "7"}
    ple.apply_hybrid_ple_defaults(defaults, path, 4)
    assert defaults["VLLM_QWEN4EXP_PLE_HOST_GIB"] == "7"
    defaults = {}
    assert ple.apply_hybrid_ple_defaults(defaults, None, 4) is None
    assert defaults == {"VLLM_SM70_QWEN38_HYBRID_PLE": "0"}


def test_table_bytes_reads_exact_safetensors_header(tmp_path):
    import struct

    shard = tmp_path / "mixed-00000.safetensors"
    header = json.dumps(
        {
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.shard_0.weight": {
                "dtype": "F8_E4M3",
                "shape": [1024, 256],
                "data_offsets": [0, 262144],
            },
            "model.language_model.layers.0.mlp.weight": {
                "dtype": "F16",
                "shape": [1024, 1024],
                "data_offsets": [262144, 2359296],
            },
        }
    ).encode("utf-8")
    with open(shard, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.truncate(5 * 1024 * 1024)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.layers.1.ple.ple_embedding."
                    "ngram_embedding.shard_0.weight": shard.name,
                    "model.language_model.layers.0.mlp.weight": shard.name,
                }
            }
        )
    )
    assert ple.ple_table_bytes(str(tmp_path)) == 262144


def test_full_pinned_default_respects_available_ram_cgroup_and_memlock(
    monkeypatch, tmp_path
):
    path = _checkpoint(tmp_path, 19)
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 56 * GIB)
    monkeypatch.setattr(ple, "memlock_limit_bytes", lambda: None)
    # 64 GiB host with 56 GiB available & unlimited memlock -> 4.75 GiB/rank.
    assert ple.default_full_pinned_host_gib(path, 4) == 4.75

    # Busy 64 GiB host (only 32 GiB available) -> fall back to disk (None)
    # instead of tripping check_ple_host_share() or OOMing.
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 32 * GIB)
    assert ple.default_full_pinned_host_gib(path, 4) is None

    # Restricted RLIMIT_MEMLOCK (e.g. Docker default 64 KiB) -> disk (None).
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 56 * GIB)
    monkeypatch.setattr(ple, "memlock_limit_bytes", lambda: 64 * 1024)
    assert ple.default_full_pinned_host_gib(path, 4) is None

    # 32 GiB host / container -> disk (None).
    monkeypatch.setattr(ple, "memlock_limit_bytes", lambda: None)
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 32 * GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 28 * GIB)
    assert ple.default_full_pinned_host_gib(path, 4) is None
    assert ple.default_full_pinned_host_gib("org/remote-model", 4) is None


def test_apply_sm70_ple_defaults_modes_and_cgroup_bounds(monkeypatch, tmp_path):
    path = _checkpoint(tmp_path, 19)
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 56 * GIB)
    monkeypatch.setattr(ple, "memlock_limit_bytes", lambda: None)

    # Explicit disk overrides ample RAM.
    d_disk: dict[str, str] = {}
    assert ple.apply_sm70_ple_defaults(d_disk, path, 4, offload_mode="disk") == (
        "disk",
        None,
    )
    assert d_disk == {
        "VLLM_SM70_QWEN38_HYBRID_PLE": "0",
        "VLLM_PLE_CPU_OFFLOAD": "1",
        "VLLM_PLE_DISK_OFFLOAD": "1",
    }

    # Auto on tight 32 GiB container falls back directly to pure disk (not hybrid).
    monkeypatch.setattr(ple, "total_host_bytes", lambda: 32 * GIB)
    monkeypatch.setattr(ple, "available_host_bytes", lambda: 26 * GIB)
    d_auto: dict[str, str] = {}
    assert ple.apply_sm70_ple_defaults(d_auto, path, 4, offload_mode="auto") == (
        "disk",
        None,
    )
    assert d_auto["VLLM_SM70_QWEN38_HYBRID_PLE"] == "0"
    assert d_auto["VLLM_PLE_DISK_OFFLOAD"] == "1"
    assert "VLLM_QWEN4EXP_PLE_HOST_GIB" not in d_auto

    # Explicit ram forces pinned even on tight host (validated later by admission).
    d_ram: dict[str, str] = {}
    assert ple.apply_sm70_ple_defaults(d_ram, path, 4, offload_mode="ram") == (
        "pinned",
        4.75,
    )
    assert d_ram["VLLM_PLE_CPU_OFFLOAD"] == "0"
    assert d_ram["VLLM_QWEN4EXP_PLE_HOST_GIB"] == "4.75"

    # Cgroup limits bound total_host_bytes() and available_host_bytes().
    monkeypatch.undo()
    monkeypatch.setattr(
        ple,
        "_meminfo_bytes",
        lambda k: 256 * GIB if k == "MemTotal" else 200 * GIB,
    )
    monkeypatch.setattr(ple, "_cgroup_memory_bounds", lambda: (32 * GIB, 8 * GIB))
    assert ple.total_host_bytes() == 32 * GIB
    assert ple.available_host_bytes() == 24 * GIB


def test_sm70_ple_prefetch_skips_disk_offload_shell():
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer

    # Pure disk offload strips Qwen4ExpNGramEmbedding.__init__ on GPU workers,
    # leaving an empty nn.Module shell with no embedding_dim or ngram_embedding.
    disk_layer = SimpleNamespace(
        _sm70_hcx_diagnostics=False,
        ple_embedding=SimpleNamespace(),
    )
    assert Qwen4ExpPLELayer._supports_sm70_ple_prefetch(disk_layer) is False  # type: ignore[arg-type]

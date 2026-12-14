# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from argparse import ArgumentError
from contextlib import AbstractContextManager, nullcontext
from types import SimpleNamespace
from typing import Annotated, Literal

import pytest
from pydantic import Field

from vllm.config import AttentionConfig, CompilationConfig, ModelConfig, config
from vllm.engine.arg_utils import (
    _UNSET_RETENTION_INTERVAL,
    EngineArgs,
    _expand_json_human_readable_numbers,
    contains_type,
    get_kwargs,
    get_type,
    get_type_hints,
    is_not_builtin,
    is_type,
    literal_to_kwargs,
    optional_type,
    parse_type,
)
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.parametrize(
    ("type", "value", "expected"),
    [
        (int, "42", 42),
        (float, "3.14", 3.14),
        (str, "Hello World!", "Hello World!"),
        (json.loads, '{"foo":1,"bar":2}', {"foo": 1, "bar": 2}),
    ],
)
def test_parse_type(type, value, expected):
    parse_type_func = parse_type(type)
    assert parse_type_func(value) == expected


def test_optional_type():
    optional_type_func = optional_type(int)
    assert optional_type_func("None") is None
    assert optional_type_func("42") == 42


@pytest.mark.parametrize(
    ("type_hint", "type", "expected"),
    [
        (int, int, True),
        (int, float, False),
        (list[int], list, True),
        (list[int], tuple, False),
        (Literal[0, 1], Literal, True),
    ],
)
def test_is_type(type_hint, type, expected):
    assert is_type(type_hint, type) == expected


@pytest.mark.parametrize(
    ("type_hints", "type", "expected"),
    [
        ({float, int}, int, True),
        ({int, tuple}, int, True),
        ({int, tuple[int]}, int, True),
        ({int, tuple[int, ...]}, int, True),
        ({int, tuple[int]}, float, False),
        ({int, tuple[int, ...]}, float, False),
        ({str, Literal["x", "y"]}, Literal, True),
    ],
)
def test_contains_type(type_hints, type, expected):
    assert contains_type(type_hints, type) == expected


@pytest.mark.parametrize(
    ("type_hints", "type", "expected"),
    [
        ({int, float}, int, int),
        ({int, float}, str, None),
        ({str, Literal["x", "y"]}, Literal, Literal["x", "y"]),
    ],
)
def test_get_type(type_hints, type, expected):
    assert get_type(type_hints, type) == expected


@pytest.mark.parametrize(
    ("type_hints", "expected"),
    [
        ({Literal[1, 2]}, {"type": int, "choices": [1, 2]}),
        ({str, Literal["x", "y"]}, {"type": str, "metavar": ["x", "y"]}),
        ({Literal[1, "a"]}, Exception),
    ],
)
def test_literal_to_kwargs(type_hints, expected):
    context: AbstractContextManager[object] = nullcontext()
    if expected is Exception:
        context = pytest.raises(expected)
    with context:
        assert literal_to_kwargs(type_hints) == expected


@config
class NestedConfig:
    field: int = 1
    """field"""


@config
class DummyConfig:
    regular_bool: bool = True
    """Regular bool with default True"""
    optional_bool: bool | None = None
    """Optional bool with default None"""

    optional_bool_or_str: bool | str | None = None
    """Optional bool-or-str with default None"""

    optional_literal: Literal["x", "y"] | None = None
    """Optional literal with default None"""
    tuple_n: tuple[int, ...] = Field(default_factory=lambda: (1, 2, 3))
    """Tuple with variable length"""
    tuple_2: tuple[int, int] = Field(default_factory=lambda: (1, 2))
    """Tuple with fixed length"""
    list_n: list[int] = Field(default_factory=lambda: [1, 2, 3])
    """List with variable length"""
    list_literal: list[Literal[1, 2]] = Field(default_factory=list)
    """List with literal choices"""
    list_union: list[str | type[object]] = Field(default_factory=list)
    """List with union type"""
    set_n: set[int] = Field(default_factory=lambda: {1, 2, 3})
    """Set with variable length"""
    literal_literal: Literal[Literal[1], Literal[2]] = 1
    """Literal of literals with default 1"""
    json_tip: dict = Field(default_factory=dict)
    """Dict which will be JSON in CLI"""
    nested_config: NestedConfig = Field(default_factory=NestedConfig)
    """Nested config"""


@pytest.mark.parametrize(
    ("type_hint", "expected"),
    [
        (int, False),
        (DummyConfig, True),
    ],
)
def test_is_not_builtin(type_hint, expected):
    assert is_not_builtin(type_hint) == expected


@pytest.mark.parametrize(
    ("type_hint", "expected"),
    [
        (Annotated[int, "annotation"], {int}),
        (int | None, {int, type(None)}),
        (Annotated[int | None, "annotation"], {int, type(None)}),
        (Annotated[int, "annotation"] | None, {int, type(None)}),
    ],
    ids=["Annotated", "or_None", "Annotated_or_None", "or_None_Annotated"],
)
def test_get_type_hints(type_hint, expected):
    assert get_type_hints(type_hint) == expected


def test_get_kwargs():
    kwargs = get_kwargs(DummyConfig)
    print(kwargs)

    # bools should not have their type set
    assert kwargs["regular_bool"].get("type") is None
    assert kwargs["optional_bool"].get("type") is None
    # optional bool-or-str should accept an optional string value
    assert kwargs["optional_bool_or_str"]["type"] is str
    assert kwargs["optional_bool_or_str"]["nargs"] == "?"
    assert kwargs["optional_bool_or_str"]["const"] is True
    assert "action" not in kwargs["optional_bool_or_str"]
    # optional literals should have None as a choice
    assert kwargs["optional_literal"]["choices"] == ["x", "y", "None"]
    # tuples should have the correct nargs
    assert kwargs["tuple_n"]["nargs"] == "+"
    assert kwargs["tuple_2"]["nargs"] == 2
    # lists should work
    assert kwargs["list_n"]["type"] is int
    assert kwargs["list_n"]["nargs"] == "+"
    # lists with literals should have the correct choices
    assert kwargs["list_literal"]["type"] is int
    assert kwargs["list_literal"]["nargs"] == "+"
    assert kwargs["list_literal"]["choices"] == [1, 2]
    # lists with unions should become str type.
    # If not, we cannot know which type to use for parsing
    assert kwargs["list_union"]["type"] is str
    # sets should work like lists
    assert kwargs["set_n"]["type"] is int
    assert kwargs["set_n"]["nargs"] == "+"
    # literals of literals should have merged choices
    assert kwargs["literal_literal"]["choices"] == [1, 2]
    # dict should have json tip in help
    json_tip = "Should either be a valid JSON string or JSON keys"
    assert json_tip in kwargs["json_tip"]["help"]
    # nested config should construct the nested config
    assert kwargs["nested_config"]["type"]('{"field": 2}') == NestedConfig(2)  # type: ignore[call-arg]


def test_hf_token_get_kwargs():
    kwargs = get_kwargs(ModelConfig)["hf_token"]

    assert kwargs["type"] is str
    assert kwargs["nargs"] == "?"
    assert kwargs["const"] is True
    assert "action" not in kwargs


class _FakeSM70Platform:
    @staticmethod
    def is_cuda_alike():
        return True

    @staticmethod
    def get_device_capability():
        return SimpleNamespace(major=7, minor=0)


class _FakeSM75Platform(_FakeSM70Platform):
    @staticmethod
    def get_device_capability():
        return SimpleNamespace(major=7, minor=5)


def _fake_qwen_hybrid_model_config():
    return SimpleNamespace(
        hf_text_config=SimpleNamespace(
            mtp_num_hidden_layers=1,
            layer_types=["linear_attention", "full_attention"],
        ),
        is_moe=False,
    )


def _fake_qwen4_moe_model_config():
    return SimpleNamespace(
        architectures=["Qwen4MoeForConditionalGeneration"],
        is_moe=True,
        hf_text_config=SimpleNamespace(
            model_type="qwen4_moe_text",
            mtp_num_hidden_layers=1,
            vocab_size=248320,
            hidden_size=2048,
            layer_types=["linear_attention", "full_attention"],
        ),
    )


def _apply_sm70_defaults(
    monkeypatch,
    *,
    env=None,
    speculative_config=None,
    enable_prefix_caching=None,
    max_num_seqs=None,
    max_num_batched_tokens=None,
    performance_mode="balanced",
    kernel_config=None,
    model_config=None,
    **engine_kwargs,
):
    for key in (
        "VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS",
        "VLLM_1CAT_ENABLE_QWEN35_MTP_DEFAULTS",
        "VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS",
        "VLLM_1CAT_DISABLE_QWEN35_MTP_DEFAULTS",
        "VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("vllm.engine.arg_utils.current_platform", _FakeSM70Platform())
    monkeypatch.setattr(
        "vllm.engine.arg_utils.get_model_path", lambda model, revision: model
    )

    args = EngineArgs(
        model="dummy",
        tensor_parallel_size=4,
        enable_prefix_caching=enable_prefix_caching,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        performance_mode=performance_mode,
        **engine_kwargs,
    )
    args.speculative_config = speculative_config
    if kernel_config is not None:
        args.kernel_config = kernel_config
    args._maybe_apply_sm70_mtp_defaults(
        UsageContext.OPENAI_API_SERVER,
        _fake_qwen_hybrid_model_config() if model_config is None else model_config,
    )
    return args


def test_sm70_serving_defaults_do_not_auto_enable_mtp(monkeypatch):
    args = _apply_sm70_defaults(monkeypatch)

    assert args.speculative_config is None
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.compilation_config.cudagraph_capture_sizes is None


def test_sm70_hybrid_prefix_cache_defaults_to_release_geometry(monkeypatch):
    # #1422: the generic 16-token geometry never yields a reusable checkpoint.
    args = _apply_sm70_defaults(monkeypatch)

    assert args.block_size == 2048
    assert args.mamba_block_size == 2048
    assert args.partial_prefix_cache is True
    assert args.prefix_cache_retention_interval == 8192


def test_sm70_hybrid_prefix_cache_keeps_explicit_geometry(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        enable_prefix_caching=True,
        block_size=2048,
        mamba_block_size=8192,
        partial_prefix_cache=False,
    )

    assert args.block_size == 2048
    assert args.mamba_block_size == 8192
    assert args.partial_prefix_cache is False
    # The interval is only defaulted for the verified 2048/2048 geometry.
    assert args.prefix_cache_retention_interval == _UNSET_RETENTION_INTERVAL


@pytest.mark.parametrize("interval", [0, 4096, None])
def test_sm70_hybrid_prefix_cache_keeps_explicit_interval(monkeypatch, interval):
    # An explicit 0 (no periodic checkpoints) or None (dense admission) is a
    # choice, not "unset".
    args = _apply_sm70_defaults(monkeypatch, prefix_cache_retention_interval=interval)

    assert args.block_size == 2048
    assert args.prefix_cache_retention_interval == interval


def test_prefix_cache_retention_interval_cli_keeps_explicit_zero():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    assert (
        parser.parse_args([]).prefix_cache_retention_interval
        == _UNSET_RETENTION_INTERVAL
    )
    parsed = parser.parse_args(["--prefix-cache-retention-interval", "0"])
    assert parsed.prefix_cache_retention_interval == 0


def test_sm70_hybrid_prefix_cache_host_kv_keeps_tail_checkpoints(monkeypatch):
    # Periodic checkpoints evicted other sessions' tail states from the small
    # host-KV state pool (Flash-Next 64K x4: 28.9 -> 97.9 tok/s without them).
    args = _apply_sm70_defaults(
        monkeypatch, kernel_config=SimpleNamespace(qsa_host_kv=True)
    )

    assert args.block_size == 2048
    assert args.prefix_cache_retention_interval == _UNSET_RETENTION_INTERVAL


def test_sm70_hybrid_prefix_cache_geometry_needs_prefix_caching(monkeypatch):
    args = _apply_sm70_defaults(monkeypatch, enable_prefix_caching=False)

    assert args.block_size is None
    assert args.mamba_block_size is None
    assert args.partial_prefix_cache is None


def test_partial_prefix_cache_cli_is_tri_state():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    assert parser.parse_args([]).partial_prefix_cache is None
    assert parser.parse_args(["--partial-prefix-cache"]).partial_prefix_cache
    assert (
        parser.parse_args(["--no-partial-prefix-cache"]).partial_prefix_cache is False
    )


def test_sm70_mtp_defaults_require_env_opt_in(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        env={"VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS": "1"},
    )

    assert args.speculative_config == {
        "method": "mtp",
        "num_speculative_tokens": 4,
        "use_local_argmax_reduction": True,
        "draft_sample_method": "greedy",
        "attention_backend": "FLASH_ATTN_V100",
    }
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.max_num_seqs is None
    assert args.compilation_config.cudagraph_capture_sizes is None


def test_sm70_mtp_split_cudagraphs_are_opt_in(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        env={
            "VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS": "1",
            "VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS": "1",
        },
    )

    assert args.compilation_config.cudagraph_capture_sizes is None


def test_sm70_mtp_split_cudagraphs_cover_production_batches(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        env={
            "VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS": "1",
            "VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS": "1",
        },
        max_num_seqs=16,
    )

    assert args.compilation_config.cudagraph_capture_sizes == [
        5,
        10,
        15,
        20,
        30,
        40,
        60,
        80,
    ]


def test_sm70_mtp_defaults_treat_zero_env_as_disabled(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        env={"VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS": "0"},
    )

    assert args.speculative_config is None
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"


def test_sm70_mtp_defaults_treat_zero_disable_env_as_disabled(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        env={
            "VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS": "1",
            "VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS": "0",
        },
    )

    assert args.speculative_config is not None
    assert args.speculative_config["method"] == "mtp"


def test_sm70_explicit_mtp_still_gets_safe_defaults(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    )

    assert args.speculative_config == {
        "method": "mtp",
        "num_speculative_tokens": 2,
        "draft_sample_method": "greedy",
        "use_local_argmax_reduction": True,
        "attention_backend": "FLASH_ATTN_V100",
    }
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.max_num_seqs is None


def test_sm70_qwen4_moe_does_not_auto_enable_mtp(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        env={"VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS": "1"},
        model_config=_fake_qwen4_moe_model_config(),
    )

    assert args.speculative_config is None


def test_sm70_qwen4_moe_explicit_mtp_does_not_force_local_argmax(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        speculative_config={"method": "mtp", "num_speculative_tokens": 4},
        model_config=_fake_qwen4_moe_model_config(),
    )

    assert args.speculative_config["method"] == "mtp"
    assert args.speculative_config["num_speculative_tokens"] == 4
    assert args.speculative_config["attention_backend"] == "FLASH_ATTN_V100"
    assert args.speculative_config.get("use_local_argmax_reduction") is not True


def test_sm70_qwen4_moe_keeps_explicit_local_argmax(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 4,
            "use_local_argmax_reduction": True,
        },
        model_config=_fake_qwen4_moe_model_config(),
    )

    assert args.speculative_config["use_local_argmax_reduction"] is True


def test_sm70_explicit_dflash_preserves_probabilistic_default(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        speculative_config={"method": "dflash", "num_speculative_tokens": 7},
    )

    assert args.speculative_config == {
        "method": "dflash",
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
        "attention_backend": "FLASH_ATTN_V100",
    }
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.max_num_seqs is None
    assert args.max_num_batched_tokens is None


def test_sm70_dflash_interactivity_preserves_capacity_defaults(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        speculative_config={"method": "dflash", "num_speculative_tokens": 7},
        performance_mode="interactivity",
    )

    assert args.speculative_config == {
        "method": "dflash",
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
        "attention_backend": "FLASH_ATTN_V100",
    }
    assert args.max_num_seqs is None
    assert args.max_num_batched_tokens is None


def test_sm70_dflash_interactivity_preserves_capacity_overrides(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        speculative_config={"method": "dflash", "num_speculative_tokens": 7},
        max_num_seqs=4,
        max_num_batched_tokens=8192,
        performance_mode="interactivity",
    )

    assert args.max_num_seqs == 4
    assert args.max_num_batched_tokens == 8192


def test_sm70_dflash_defaults_ignore_legacy_mtp_disable(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        env={"VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS": "1"},
        speculative_config={"method": "dflash", "num_speculative_tokens": 7},
        performance_mode="interactivity",
    )

    assert args.speculative_config["attention_backend"] == "FLASH_ATTN_V100"
    assert args.speculative_config["draft_sample_method"] == "probabilistic"
    assert args.max_num_seqs is None
    assert args.max_num_batched_tokens is None


def test_sm70_speculative_defaults_do_not_apply_to_sm75(monkeypatch):
    monkeypatch.setattr("vllm.engine.arg_utils.current_platform", _FakeSM75Platform())
    args = EngineArgs(model="dummy", tensor_parallel_size=4)
    args.speculative_config = {"method": "dflash", "num_speculative_tokens": 7}

    args._maybe_apply_sm70_mtp_defaults(
        UsageContext.OPENAI_API_SERVER,
        _fake_qwen_hybrid_model_config(),
    )

    assert args.speculative_config == {
        "method": "dflash",
        "num_speculative_tokens": 7,
    }


def test_sm70_explicit_dflash_accepts_explicit_greedy(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        speculative_config={
            "method": "dflash",
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
        },
        enable_prefix_caching=True,
    )

    assert args.speculative_config["draft_sample_method"] == "greedy"
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"


@pytest.mark.parametrize(
    ("cli_args", "expected"),
    [
        ([], None),
        (["--hf-token"], True),
        (["--hf-token", "hf_secret"], "hf_secret"),
        (["--hf-token", "None"], "None"),
    ],
)
def test_hf_token_cli_arg(cli_args, expected):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    args = parser.parse_args(cli_args)

    assert args.hf_token == expected


@pytest.mark.parametrize(
    ("arg", "expected"),
    [
        (None, dict()),
        ('{"video": {"num_frames": 123} }', {"video": {"num_frames": 123}}),
        (
            '{"video": {"num_frames": 123, "fps": 1.0, "foo": "bar"}, "image": {"foo": "bar"} }',  # noqa
            {
                "video": {"num_frames": 123, "fps": 1.0, "foo": "bar"},
                "image": {"foo": "bar"},
            },
        ),
    ],
)
def test_media_io_kwargs_parser(arg, expected):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    if arg is None:
        args = parser.parse_args([])
    else:
        args = parser.parse_args(["--media-io-kwargs", arg])

    assert args.media_io_kwargs == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["-O", "1"], "1"),
        (["-O", "2"], "2"),
        (["-O", "3"], "3"),
        (["-O0"], "0"),
        (["-O1"], "1"),
        (["-O2"], "2"),
        (["-O3"], "3"),
    ],
)
def test_optimization_level(args, expected):
    """
    Test space-separated optimization levels (-O 1, -O 2, -O 3) map to
    optimization_level.
    """
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed_args = parser.parse_args(args)
    assert parsed_args.optimization_level == expected
    assert parsed_args.compilation_config.mode is None


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["-cc.mode=0"], 0),
        (["-cc.mode=1"], 1),
        (["-cc.mode=2"], 2),
        (["-cc.mode=3"], 3),
    ],
)
def test_mode_parser(args, expected):
    """
    Test compilation config modes (-cc.mode=int) map to compilation_config.
    """
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed_args = parser.parse_args(args)
    assert parsed_args.compilation_config.mode == expected


def test_compilation_config():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    # default value
    args = parser.parse_args([])
    assert args.compilation_config == CompilationConfig()

    # set to string form of a dict
    args = parser.parse_args(
        [
            "-cc",
            '{"mode": 3, "cudagraph_capture_sizes": [1, 2, 4, 8], "backend": "eager"}',
        ]
    )
    assert (
        args.compilation_config.mode == 3
        and args.compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8]
        and args.compilation_config.backend == "eager"
    )

    # set to string form of a dict
    args = parser.parse_args(
        [
            "--compilation-config="
            '{"mode": 3, "cudagraph_capture_sizes": [1, 2, 4, 8], '
            '"backend": "inductor"}',
        ]
    )
    assert (
        args.compilation_config.mode == 3
        and args.compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8]
        and args.compilation_config.backend == "inductor"
    )


def test_attention_config():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    # default value
    args = parser.parse_args([])
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config == AttentionConfig()

    # set backend via dot notation
    args = parser.parse_args(["--attention-config.backend", "FLASH_ATTN"])
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config.backend is not None
    assert engine_args.attention_config.backend.name == "FLASH_ATTN"

    # set backend via --attention-backend shorthand
    args = parser.parse_args(["--attention-backend", "FLASHINFER"])
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_backend is not None
    assert engine_args.attention_backend == "FLASHINFER"

    # set all fields via dot notation
    args = parser.parse_args(
        [
            "--attention-config.backend",
            "FLASH_ATTN",
            "--attention-config.flash_attn_version",
            "3",
            "--attention-config.use_prefill_decode_attention",
            "true",
            "--attention-config.flash_attn_max_num_splits_for_cuda_graph",
            "16",
            "--attention-config.use_trtllm_attention",
            "true",
            "--attention-config.disable_flashinfer_q_quantization",
            "true",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config.backend is not None
    assert engine_args.attention_config.backend.name == "FLASH_ATTN"
    assert engine_args.attention_config.flash_attn_version == 3
    assert engine_args.attention_config.use_prefill_decode_attention is True
    assert engine_args.attention_config.flash_attn_max_num_splits_for_cuda_graph == 16
    assert engine_args.attention_config.use_trtllm_attention is True
    assert engine_args.attention_config.disable_flashinfer_q_quantization is True

    # set to string form of a dict with all fields
    args = parser.parse_args(
        [
            "--attention-config="
            '{"backend": "FLASHINFER", "flash_attn_version": 2, '
            '"use_prefill_decode_attention": false, '
            '"flash_attn_max_num_splits_for_cuda_graph": 8, '
            '"use_trtllm_attention": false, '
            '"disable_flashinfer_q_quantization": false}',
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config.backend is not None
    assert engine_args.attention_config.backend.name == "FLASHINFER"
    assert engine_args.attention_config.flash_attn_version == 2
    assert engine_args.attention_config.use_prefill_decode_attention is False
    assert engine_args.attention_config.flash_attn_max_num_splits_for_cuda_graph == 8
    assert engine_args.attention_config.use_trtllm_attention is False
    assert engine_args.attention_config.disable_flashinfer_q_quantization is False

    # test --attention-backend flows into VllmConfig.attention_config
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--attention-backend",
            "FLASH_ATTN",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    vllm_config = engine_args.create_engine_config()
    assert vllm_config.attention_config.backend == AttentionBackendEnum.FLASH_ATTN

    # test --attention-config.backend flows into VllmConfig.attention_config
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--attention-config.backend",
            "FLASHINFER",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    vllm_config = engine_args.create_engine_config()
    assert vllm_config.attention_config.backend == AttentionBackendEnum.FLASHINFER

    # test --attention-backend and --attention-config.backend are mutually exclusive
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--attention-backend",
            "FLASH_ATTN",
            "--attention-config.backend",
            "FLASHINFER",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    with pytest.raises(ValueError, match="mutually exclusive"):
        engine_args.create_engine_config()


def test_prefix_cache_default():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args([])

    # should be None by default (depends on model).
    engine_args = EngineArgs.from_cli_args(args=args)
    assert engine_args.enable_prefix_caching is None

    # with flag to turn it on.
    args = parser.parse_args(["--enable-prefix-caching"])
    engine_args = EngineArgs.from_cli_args(args=args)
    assert engine_args.enable_prefix_caching

    # with disable flag to turn it off.
    args = parser.parse_args(["--no-enable-prefix-caching"])
    engine_args = EngineArgs.from_cli_args(args=args)
    assert not engine_args.enable_prefix_caching


@pytest.mark.parametrize(
    ("arg", "expected", "option"),
    [
        (None, None, "mm-processor-kwargs"),
        ("{}", {}, "mm-processor-kwargs"),
        ('{"num_crops": 4}', {"num_crops": 4}, "mm-processor-kwargs"),
        ('{"foo": {"bar": "baz"}}', {"foo": {"bar": "baz"}}, "mm-processor-kwargs"),
    ],
)
def test_composite_arg_parser(arg, expected, option):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    if arg is None:
        args = parser.parse_args([])
    else:
        args = parser.parse_args([f"--{option}", arg])
    assert getattr(args, option.replace("-", "_")) == expected


def test_human_readable_model_len():
    # `exit_on_error` disabled to test invalid values below
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser(exit_on_error=False))

    args = parser.parse_args([])
    assert args.max_model_len is None

    args = parser.parse_args(["--max-model-len", "1024"])
    assert args.max_model_len == 1024

    # Lower
    args = parser.parse_args(["--max-model-len", "1m"])
    assert args.max_model_len == 1_000_000
    args = parser.parse_args(["--max-model-len", "10k"])
    assert args.max_model_len == 10_000
    args = parser.parse_args(["--max-model-len", "2g"])
    assert args.max_model_len == 2_000_000_000
    args = parser.parse_args(["--max-model-len", "2t"])
    assert args.max_model_len == 2_000_000_000_000

    # Capital
    args = parser.parse_args(["--max-model-len", "3K"])
    assert args.max_model_len == 2**10 * 3
    args = parser.parse_args(["--max-model-len", "10M"])
    assert args.max_model_len == 2**20 * 10
    args = parser.parse_args(["--max-model-len", "4G"])
    assert args.max_model_len == 2**30 * 4
    args = parser.parse_args(["--max-model-len", "4T"])
    assert args.max_model_len == 2**40 * 4

    # Decimal values
    args = parser.parse_args(["--max-model-len", "10.2k"])
    assert args.max_model_len == 10200
    # ..truncated to the nearest int
    args = parser.parse_args(["--max-model-len", "10.2123451234567k"])
    assert args.max_model_len == 10212
    args = parser.parse_args(["--max-model-len", "10.2123451234567m"])
    assert args.max_model_len == 10212345
    args = parser.parse_args(["--max-model-len", "10.2123451234567g"])
    assert args.max_model_len == 10212345123
    args = parser.parse_args(["--max-model-len", "10.2123451234567t"])
    assert args.max_model_len == 10212345123456

    # Special value -1 for auto-fit to GPU memory
    args = parser.parse_args(["--max-model-len", "-1"])
    assert args.max_model_len == -1

    # 'auto' is an alias for -1
    args = parser.parse_args(["--max-model-len", "auto"])
    assert args.max_model_len == -1
    args = parser.parse_args(["--max-model-len", "AUTO"])
    assert args.max_model_len == -1

    # Invalid (do not allow decimals with binary multipliers)
    for invalid in ["1a", "pwd", "10.24", "1.23M", "1.22T"]:
        with pytest.raises(ArgumentError):
            parser.parse_args(["--max-model-len", invalid])


def test_numa_bind_args():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--numa-bind",
            "--numa-bind-nodes",
            "0",
            "0",
            "1",
            "1",
            "--numa-bind-cpus",
            "0-3",
            "4-7",
            "8-11",
            "12-15",
        ]
    )
    engine_args = EngineArgs.from_cli_args(args=args)
    assert engine_args.numa_bind is True
    assert engine_args.numa_bind_nodes == [0, 0, 1, 1]
    assert engine_args.numa_bind_cpus == ["0-3", "4-7", "8-11", "12-15"]


def test_ir_op_priority():
    from vllm.config.kernel import IrOpPriorityConfig, KernelConfig

    ir_op_priority = IrOpPriorityConfig(rms_norm=["vllm_c"])
    cfg1 = EngineArgs(ir_op_priority=ir_op_priority).create_engine_config()
    cfg2 = EngineArgs(
        kernel_config=KernelConfig(ir_op_priority=ir_op_priority)
    ).create_engine_config()
    assert cfg1.kernel_config.ir_op_priority == cfg2.kernel_config.ir_op_priority

    with pytest.raises(ValueError, match="rms_norm"):
        _ = EngineArgs(
            ir_op_priority=ir_op_priority,
            kernel_config=KernelConfig(ir_op_priority=ir_op_priority),
        ).create_engine_config()


@pytest.mark.parametrize(
    ("input_json", "expected_json"),
    [
        # Decimal suffixes (lowercase)
        ('{"x": 80g}', '{"x": 80000000000}'),
        ('{"x": 1k}', '{"x": 1000}'),
        ('{"x": 5m}', '{"x": 5000000}'),
        ('{"x": 2t}', '{"x": 2000000000000}'),
        # Binary suffixes (uppercase)
        ('{"x": 1K}', f'{{"x": {2**10}}}'),
        ('{"x": 1G}', f'{{"x": {2**30}}}'),
        # Decimal values
        ('{"x": 1.5g}', '{"x": 1500000000}'),
        # Quoted strings must NOT be modified
        ('{"my_key": 80g}', '{"my_key": 80000000000}'),
        ('{"name": "80g"}', '{"name": "80g"}'),
        ('{"model_name": "foo_bar"}', '{"model_name": "foo_bar"}'),
        # Multiple values
        ('{"a": 1k, "b": 2m}', '{"a": 1000, "b": 2000000}'),
        # Plain numbers are untouched
        ('{"x": 42}', '{"x": 42}'),
        # Nested JSON
        ('{"outer": {"inner": 10g}}', '{"outer": {"inner": 10000000000}}'),
    ],
)
def test_expand_json_human_readable_numbers(input_json, expected_json):
    assert _expand_json_human_readable_numbers(input_json) == expected_json


@pytest.mark.parametrize(
    "uri",
    ["s3://bucket/model", "gs://bucket/model", "az://container/model"],
)
def test_cloud_storage_uri_skips_get_model_path(uri, monkeypatch):
    """Cloud storage URIs should not be passed to get_model_path()
    when HF_HUB_OFFLINE=1, as they are not valid HF repo IDs."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

    args = EngineArgs(model=uri)
    # model should remain the original cloud URI, not raise
    assert args.model == uri


def test_cloud_storage_tokenizer_skips_get_model_path(monkeypatch):
    """Cloud storage tokenizer URI should not be passed to
    get_model_path() when HF_HUB_OFFLINE=1."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

    args = EngineArgs(model="s3://bucket/model", tokenizer="s3://bucket/tokenizer")
    assert args.model == "s3://bucket/model"
    assert args.tokenizer == "s3://bucket/tokenizer"


def test_engine_args_defaults_to_non_mixed_phase_pure_scheduling():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed = parser.parse_args([])
    assert parsed.mixed_prefill_step_latency_ms == 0.0
    assert parsed.split_mtp_phase_pure is None
    assert parser.parse_args(["--split-mtp-phase-pure"]).split_mtp_phase_pure is True
    assert (
        parser.parse_args(["--no-split-mtp-phase-pure"]).split_mtp_phase_pure is False
    )


def test_sm70_hybrid_prefix_cache_applies_even_when_mtp_defaults_disabled(monkeypatch):
    args = _apply_sm70_defaults(
        monkeypatch,
        env={"VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS": "1"},
    )
    assert args.speculative_config is None
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.block_size == 2048
    assert args.mamba_block_size == 2048
    assert args.partial_prefix_cache is True

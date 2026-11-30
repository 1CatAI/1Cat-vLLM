# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for dual-format (XML + JSON + Mixed) Qwen3 tool calling.

Covers:
1. Mixed XML + JSON tool calls in the same turn (XML->JSON, JSON->XML,
   interleaved 6-call parallel turns, multi-JSON bursts followed by XML).
2. Literal nested ``<tool_call>`` / ``<function=...>`` / ``<parameter=...>`` /
   ``</tool_call>`` tags inside both XML and JSON tool arguments (e.g. writing
   markdown docs/reports).
3. Inline prose mentioning ``<function=...>`` or ``<tool_call>`` must never
   hijack natural language into phantom tool calls.
4. JSON ``"parameters"`` key alias and JSON arrays of tool calls inside
   ``<tool_call>...</tool_call>``.
5. Streaming/non-streaming parity with ``flush_tool_calls()`` across arbitrary
   chunk widths (1, 3, 7, 25, full) for both ``Qwen3CoderToolParser`` and
   ``Qwen3XMLToolParser``.
6. Anthropic non-streaming ``messages_full_converter`` resilience on empty or
   non-dict tool arguments.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.chat_completion.tool_stream import (
    StreamedToolCall,
    flush_tool_calls,
    record_tool_calls,
)
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
from vllm.tool_parsers.qwen3xml_tool_parser import Qwen3XMLToolParser


def _mock_tokenizer():
    tok = MagicMock()
    tok.get_vocab.return_value = {"<tool_call>": 151657, "</tool_call>": 151658}
    return tok


TOOLS = [
    ChatCompletionToolsParam(
        type="function",
        function={
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    ),
    ChatCompletionToolsParam(
        type="function",
        function={
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    ),
    ChatCompletionToolsParam(
        type="function",
        function={
            "name": "edit_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    ),
    ChatCompletionToolsParam(
        type="function",
        function={
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    ),
    ChatCompletionToolsParam(
        type="function",
        function={
            "name": "grep",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "context": {"type": "integer"},
                    "line_numbers": {"type": "boolean"},
                },
                "required": ["pattern"],
            },
        },
    ),
]


def _assert_dual_parity(
    parser_cls,
    model_output: str,
    expected_calls: list[tuple[str, dict[str, Any]]],
    *,
    expected_content: str | None = None,
    widths: tuple[int, ...] = (1, 3, 7, 25, 9999),
) -> None:
    tok = _mock_tokenizer()
    req = ChatCompletionRequest(model="qwen38", messages=[], tools=TOOLS)

    non_parser = parser_cls(tok, tools=TOOLS)
    res_non = non_parser.extract_tool_calls(model_output, req)
    assert res_non.tools_called == (len(expected_calls) > 0)
    got_non = [
        (tc.function.name, json.loads(tc.function.arguments))
        for tc in res_non.tool_calls
    ]
    assert got_non == expected_calls
    if expected_content is not None:
        assert (res_non.content or "") == expected_content

    for width in widths:
        st_parser = parser_cls(tok, tools=TOOLS)
        seen: dict[int, StreamedToolCall] = {}
        content_parts: list[str] = []
        prev = ""
        for pos in range(0, len(model_output), width):
            chunk = model_output[pos : pos + width]
            cur = prev + chunk
            delta = st_parser.extract_tool_calls_streaming(
                prev, cur, chunk, [], [], [], req
            )
            if delta:
                if delta.content:
                    content_parts.append(delta.content)
                if delta.tool_calls:
                    record_tool_calls(delta.tool_calls, seen)
            prev = cur

        delta_fin, _ = flush_tool_calls(st_parser, prev, req, None, seen)
        if delta_fin and delta_fin.tool_calls:
            record_tool_calls(delta_fin.tool_calls, seen)

        got_stream = [
            (seen[idx].name, json.loads("".join(seen[idx].arguments)))
            for idx in sorted(seen)
        ]
        assert got_stream == expected_calls, (
            f"{parser_cls.__name__} width={width}: {got_stream!r} != {expected_calls!r}"
        )
        if expected_content is not None:
            assert "".join(content_parts) == expected_content


@pytest.mark.parametrize("parser_cls", [Qwen3CoderToolParser, Qwen3XMLToolParser])
def test_mixed_interleaved_xml_and_json_parallel_6(parser_cls):
    model_output = "\n".join(
        [
            '<tool_call>\n{"name": "write_file", "arguments": {"path": "tmp/json/a1.json", "content": "json1 中文"}}\n</tool_call>',
            '<tool_call>\n{"name": "write_file", "arguments": {"path": "tmp/json/a2.json", "content": "json2 📝"}}\n</tool_call>',
            "<tool_call>\n<function=write_file>\n<parameter=path>\ntmp/xml/b1.xml\n</parameter>\n<parameter=content>\n<x>xml1 中文</x>\n</parameter>\n</function>\n</tool_call>",
            '<tool_call>\n{"name": "bash", "arguments": {"command": "ls tmp/ | wc -l"}}\n</tool_call>',
            "<tool_call>\n<function=edit_file>\n<parameter=path>\ntmp/xml/b1.xml\n</parameter>\n<parameter=old_text>\nxml1 中文\n</parameter>\n<parameter=new_text>\nxml1 更新 ✅\n</parameter>\n<parameter=replace_all>\ntrue\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=grep>\n<parameter=pattern>\n更新\n</parameter>\n<parameter=path>\ntmp/xml\n</parameter>\n<parameter=context>\n2\n</parameter>\n<parameter=line_numbers>\ntrue\n</parameter>\n</function>\n</tool_call>",
        ]
    )
    expected: list[tuple[str, dict[str, Any]]] = [
        ("write_file", {"path": "tmp/json/a1.json", "content": "json1 中文"}),
        ("write_file", {"path": "tmp/json/a2.json", "content": "json2 📝"}),
        ("write_file", {"path": "tmp/xml/b1.xml", "content": "<x>xml1 中文</x>"}),
        ("bash", {"command": "ls tmp/ | wc -l"}),
        (
            "edit_file",
            {
                "path": "tmp/xml/b1.xml",
                "old_text": "xml1 中文",
                "new_text": "xml1 更新 ✅",
                "replace_all": True,
            },
        ),
        (
            "grep",
            {"pattern": "更新", "path": "tmp/xml", "context": 2, "line_numbers": True},
        ),
    ]
    _assert_dual_parity(parser_cls, model_output, expected)


@pytest.mark.parametrize("parser_cls", [Qwen3CoderToolParser, Qwen3XMLToolParser])
def test_xml_and_json_containing_literal_tool_tags_plus_following_call(parser_cls):
    doc_body = (
        "先判断 `<tool_call>` 和 `</tool_call>` 内部是否以 `<function=` 和 `</function>` 开头：\n"
        "```xml\n"
        "<tool_call><function=write_file><parameter=path>foo</parameter></function></tool_call>\n"
        "```\n"
        "```json\n"
        '<tool_call>{"name":"write_file","arguments":{"path":"bar"}}</tool_call>\n'
        "```\n"
        "结束。"
    )
    # 1. XML wrapper containing literal XML + JSON tool examples + second call
    xml_out = (
        f"<tool_call>\n<function=write_file>\n<parameter=path>\ntmp/reports/doc.md\n</parameter>\n"
        f"<parameter=content>\n{doc_body}\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>\ntmp/xml/a1.xml\n</parameter>\n"
        "<parameter=offset>\n1\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>"
    )
    expected: list[tuple[str, dict[str, Any]]] = [
        ("write_file", {"path": "tmp/reports/doc.md", "content": doc_body}),
        ("read_file", {"path": "tmp/xml/a1.xml", "offset": 1, "limit": 5}),
    ]
    _assert_dual_parity(parser_cls, xml_out, expected)

    # 2. JSON wrapper containing literal XML + JSON tool examples + second call
    json_out = (
        f"<tool_call>\n{json.dumps({'name': 'write_file', 'arguments': {'path': 'tmp/reports/doc.md', 'content': doc_body}}, ensure_ascii=False)}\n</tool_call>\n"
        f"<tool_call>\n{json.dumps({'name': 'read_file', 'parameters': {'path': 'tmp/xml/a1.xml', 'offset': 1, 'limit': 5}}, ensure_ascii=False)}\n</tool_call>"
    )
    _assert_dual_parity(parser_cls, json_out, expected)


@pytest.mark.parametrize("parser_cls", [Qwen3CoderToolParser, Qwen3XMLToolParser])
def test_prose_mentioning_function_and_tool_tags_does_not_hijack(parser_cls):
    prose = (
        "结论：解析器先检查 `<tool_call>` 内部是否以 `<function=` 开头（XML）"
        "或以 `{` 开头（JSON）。\n```xml\n<function=write_file>\n```\n全部测试完成！"
    )
    _assert_dual_parity(parser_cls, prose, [], expected_content=prose)


@pytest.mark.parametrize("parser_cls", [Qwen3CoderToolParser, Qwen3XMLToolParser])
def test_json_parameters_alias_and_array_payload(parser_cls):
    model_output = (
        '<tool_call>\n{"name": "read_file", "parameters": {"path": "a.txt", "offset": 2}}\n</tool_call>\n'
        '<tool_call>\n[{"name": "bash", "arguments": {"command": "pwd"}}, '
        '{"name": "read_file", "arguments": {"path": "b.txt"}}]\n</tool_call>'
    )
    expected: list[tuple[str, dict[str, Any]]] = [
        ("read_file", {"path": "a.txt", "offset": 2}),
        ("bash", {"command": "pwd"}),
        ("read_file", {"path": "b.txt"}),
    ]
    _assert_dual_parity(parser_cls, model_output, expected)


@pytest.mark.parametrize("parser_cls", [Qwen3CoderToolParser, Qwen3XMLToolParser])
def test_json_with_spurious_xml_closing_tags_fences_and_concatenation(parser_cls):
    """Qwen3.8 XML muscle memory sometimes appends </parameter></function> after JSON."""
    model_output = (
        '<tool_call>\n{"name": "write_file", "arguments": {"path": "tmp/json/j1.json", "content": "中文 📝"}}\n'
        "</parameter>\n</function>\n</tool_call>\n"
        '<tool_call>\n```json\n{"name": "bash", "arguments": {"command": "ls tmp/json | wc -l"}}\n```\n</tool_call>\n'
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n'
        '{"name": "read_file", "arguments": {"path": "b.txt"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "c.txt"}}\n'
        "<tool_call>\n<function=read_file>\n<parameter=path>\nd.txt\n</parameter>\n</function>\n</tool_call>\n"
        '<tool_call>\n<function={"name": "write_file", "arguments": {"path": "tmp/json/fn_eq.json", "content": "Flash-Next 📝"}}\n</tool_call>\n'
        '<tool_call>\n<function={"name": "bash", "arguments": {"command": "ls"}}>\n</function>\n</tool_call>'
    )
    expected: list[tuple[str, dict[str, Any]]] = [
        ("write_file", {"path": "tmp/json/j1.json", "content": "中文 📝"}),
        ("bash", {"command": "ls tmp/json | wc -l"}),
        ("read_file", {"path": "a.txt"}),
        ("read_file", {"path": "b.txt"}),
        ("read_file", {"path": "c.txt"}),
        ("read_file", {"path": "d.txt"}),
        ("write_file", {"path": "tmp/json/fn_eq.json", "content": "Flash-Next 📝"}),
        ("bash", {"command": "ls"}),
    ]
    _assert_dual_parity(parser_cls, model_output, expected)


def test_anthropic_full_converter_handles_empty_and_non_dict_tool_args():
    from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionResponse,
        ChatCompletionResponseChoice,
        ChatMessage,
    )
    from vllm.entrypoints.openai.engine.protocol import (
        FunctionCall,
        ToolCall,
        UsageInfo,
    )

    resp = ChatCompletionResponse(
        id="chatcmpl-1",
        model="qwen38",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            type="function",
                            function=FunctionCall(name="ls", arguments=""),
                        ),
                        ToolCall(
                            id="call_2",
                            type="function",
                            function=FunctionCall(name="echo", arguments='["a", "b"]'),
                        ),
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    svc = object.__new__(AnthropicServingMessages)
    svc.stop_reason_map = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
    }
    out = svc.messages_full_converter(resp, request=None)
    assert out.stop_reason == "tool_use"
    assert len(out.content) == 2
    assert out.content[0].input == {}
    assert out.content[1].input == {"value": ["a", "b"]}

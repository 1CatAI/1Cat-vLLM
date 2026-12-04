# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import regex as re
from xgrammar import Grammar, StructuralTag
from xgrammar.structural_tag import (
    OptionalFormat,
    RegexFormat,
    SequenceFormat,
    TagFormat,
    TagsWithSeparatorFormat,
)

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.envs import VLLM_ENFORCE_STRICT_TOOL_CALLING
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.qwen_xml_tool_grammar import adjust_qwen_xml_tool_request
from vllm.tool_parsers.structural_tag_registry import (
    get_enable_structured_outputs_in_reasoning,
    get_model_structural_tag,
)
from vllm.tool_parsers.utils import (
    coerce_to_schema_type,
    extract_types_from_schema,
    find_tool_properties,
)

logger = init_logger(__name__)

_VALID_FUNC_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:/-]*$")
_JSON_DECODER = json.JSONDecoder()


@dataclass(frozen=True)
class _ToolBlock:
    """One scanned top-level tool block (XML, JSON, or malformed/empty)."""

    kind: Literal["xml", "json", "empty"]
    start: int
    end: int | None
    body_start: int
    body_end: int | None
    has_wrapper: bool = True


def _is_valid_function_name(name: str) -> bool:
    return bool(name and _VALID_FUNC_NAME_RE.match(name))


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _is_inside_ranges(pos: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in ranges)


def _is_nested_tool_call_opener(
    text: str,
    tc_pos: int,
    *,
    tool_call_start_token: str,
    tool_call_prefix: str,
    is_complete: bool,
) -> bool | None:
    """Return True if ``<tool_call>`` at ``tc_pos`` opens a nested tool example.

    Inline prose mentions such as ``inside `<tool_call>` starts`` are followed
    by backticks/text rather than ``<function=`` or a JSON object/array, so
    they return False and never unbalance nesting depth. Returns None while
    streaming if not enough characters have arrived yet to decide.
    """
    after = _skip_ws(text, tc_pos + len(tool_call_start_token))
    if after >= len(text):
        return False if is_complete else None
    rem = text[after:]
    if rem.startswith(tool_call_prefix) or rem[0] in ("{", "["):
        return True
    if not is_complete and tool_call_prefix.startswith(rem):
        return None
    return False


def _find_json_block_end(
    text: str,
    json_start: int,
    *,
    tool_call_start_token: str = "<tool_call>",
    tool_call_end_token: str,
    is_complete: bool,
) -> tuple[Literal["json", "empty"], int | None, int | None]:
    """Find the balanced JSON end + closing ``</tool_call>`` outside strings.

    Handles:
    - Literal ``</tool_call>`` / ``<function=...>`` inside JSON string values.
    - Multiple concatenated JSON objects inside one ``<tool_call>`` wrapper.
    - Spurious XML closing tags (``</parameter>``, ``</function>``) or markdown
      fences (```` ``` ````) that XML-trained Qwen models occasionally append
      after a valid JSON tool call right before ``</tool_call>``.
    - Implicit close when the next ``<tool_call>`` starts immediately after valid JSON.
    """
    n = len(text)
    cur = json_start
    last_json_end = -1

    while cur < n:
        try:
            _, obj_end = _JSON_DECODER.raw_decode(text, cur)
        except json.JSONDecodeError:
            if last_json_end != -1:
                break
            # Distinguish incomplete streaming JSON from malformed closed JSON
            # (e.g. ``<tool_call>{"name":</tool_call>``) without letting literal
            # ``</tool_call>`` inside a JSON string prematurely close the block.
            in_str = False
            esc = False
            i = json_start
            end_len = len(tool_call_end_token)
            while i < n:
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "<" and text.startswith(tool_call_end_token, i):
                        return ("empty", i, i + end_len)
                i += 1
            return ("json", None, None) if not is_complete else ("empty", None, None)
        last_json_end = obj_end
        nxt = _skip_ws(text, obj_end)
        if nxt < n and text[nxt] in ("{", "["):
            cur = nxt
            continue
        cur = nxt
        break

    if last_json_end == -1:
        return ("empty", None, None)

    after = _skip_ws(text, last_json_end)
    trailing_wrappers = (">", "</parameter>", "</function>", "```")
    while after < n:
        matched_wrapper = False
        for wrapper in trailing_wrappers:
            if text.startswith(wrapper, after):
                after = _skip_ws(text, after + len(wrapper))
                matched_wrapper = True
                break
        if not matched_wrapper:
            break

    if text.startswith(tool_call_end_token, after):
        return ("json", last_json_end, after + len(tool_call_end_token))
    if text.startswith(tool_call_start_token, after):
        return ("json", last_json_end, after)
    if not is_complete:
        rem = text[after:]
        pending_tokens = (
            *trailing_wrappers,
            tool_call_end_token,
            tool_call_start_token,
        )
        if not rem or any(tok.startswith(rem) for tok in pending_tokens):
            return ("json", None, None)
    if is_complete and after >= n:
        return ("json", last_json_end, n)

    # Trailing non-whitespace garbage after valid JSON before </tool_call>.
    close_idx = text.find(tool_call_end_token, after)
    if close_idx != -1:
        return ("empty", close_idx, close_idx + len(tool_call_end_token))
    return ("empty", None, None)


def _is_inline_quoted_tag(
    text: str,
    tag_start: int,
    tag_len: int,
    *,
    is_complete: bool,
) -> bool | None:
    """Return True if a tag is wrapped in matching inline quotes/backticks.

    E.g. `` `<tool_call>` ``, `` `</tool_call>` ``, `` "</function>" ``.
    Returns None while streaming if preceded by a quote/backtick and the next
    character after the tag has not arrived yet.
    """
    if tag_start <= 0:
        return False
    quote = text[tag_start - 1]
    if quote not in ("`", '"', "'"):
        return False
    after = tag_start + tag_len
    if after >= len(text):
        return False if is_complete else None
    return text[after] == quote


def _find_xml_block_end(
    text: str,
    body_start: int,
    *,
    tool_call_start_token: str,
    tool_call_end_token: str,
    tool_call_prefix: str,
    is_complete: bool,
    function_end_token: str = "</function>",
) -> tuple[int | None, int | None]:
    """Find the closing ``</tool_call>`` balancing nested tool-call examples."""
    tc_depth = 1
    scan = body_start
    last_close_idx = -1
    start_len = len(tool_call_start_token)
    end_len = len(tool_call_end_token)
    n = len(text)

    while scan < n:
        next_open = text.find(tool_call_start_token, scan)
        next_close = text.find(tool_call_end_token, scan)
        if next_open != -1 and (next_close == -1 or next_open < next_close):
            is_opener = _is_nested_tool_call_opener(
                text,
                next_open,
                tool_call_start_token=tool_call_start_token,
                tool_call_prefix=tool_call_prefix,
                is_complete=is_complete,
            )
            if is_opener is None:
                return (None, None)
            if is_opener:
                tc_depth += 1
            scan = next_open + start_len
        elif next_close != -1:
            quoted_close = _is_inline_quoted_tag(
                text, next_close, end_len, is_complete=is_complete
            )
            if quoted_close is None:
                return (None, None)
            if quoted_close:
                scan = next_close + end_len
                continue
            last_close_idx = next_close
            if tc_depth == 1:
                if (
                    not text[body_start:next_close]
                    .rstrip()
                    .endswith(function_end_token)
                ):
                    scan = next_close + end_len
                    continue
                return (next_close, next_close + end_len)
            tc_depth -= 1
            scan = next_close + end_len
        else:
            break

    if is_complete and last_close_idx != -1:
        return (last_close_idx, last_close_idx + end_len)
    return (None, None)


def _find_nested_tool_ranges(
    text: str,
    start_offset: int,
    *,
    tool_call_start_token: str,
    tool_call_end_token: str,
    tool_call_prefix: str,
    function_end_token: str,
    is_complete: bool,
) -> list[tuple[int, int]]:
    """Return ``(start, end)`` spans of literal nested tool/function examples.

    Any ``<parameter=...>``, ``</parameter>``, or ``</function>`` inside these
    spans belongs to literal file/report content rather than the outer call.
    """
    ranges: list[tuple[int, int]] = []
    scan = start_offset
    n = len(text)
    tc_start_len = len(tool_call_start_token)
    fn_prefix_len = len(tool_call_prefix)
    fn_end_len = len(function_end_token)

    while scan < n:
        next_tc = text.find(tool_call_start_token, scan)
        next_fn = text.find(tool_call_prefix, scan)
        if next_tc == -1 and next_fn == -1:
            break

        if next_tc != -1 and (next_fn == -1 or next_tc < next_fn):
            is_opener = _is_nested_tool_call_opener(
                text,
                next_tc,
                tool_call_start_token=tool_call_start_token,
                tool_call_prefix=tool_call_prefix,
                is_complete=is_complete,
            )
            if is_opener is None:
                ranges.append((next_tc, n))
                break
            if is_opener:
                body_ws = _skip_ws(text, next_tc + tc_start_len)
                if body_ws < n and text[body_ws] in ("{", "["):
                    _, _, blk_end = _find_json_block_end(
                        text,
                        body_ws,
                        tool_call_end_token=tool_call_end_token,
                        is_complete=is_complete,
                    )
                else:
                    _, blk_end = _find_xml_block_end(
                        text,
                        body_ws,
                        tool_call_start_token=tool_call_start_token,
                        tool_call_end_token=tool_call_end_token,
                        tool_call_prefix=tool_call_prefix,
                        is_complete=is_complete,
                        function_end_token=function_end_token,
                    )
                if blk_end is None:
                    ranges.append((next_tc, n))
                    break
                ranges.append((next_tc, blk_end))
                scan = blk_end
            else:
                scan = next_tc + tc_start_len
        else:
            # Bare nested <function=NAME>...</function> inside a parameter.
            gt = text.find(">", next_fn + fn_prefix_len)
            if gt == -1:
                if not is_complete:
                    ranges.append((next_fn, n))
                break
            cand_name = text[next_fn + fn_prefix_len : gt]
            if _is_valid_function_name(cand_name):
                fn_close = text.find(function_end_token, gt + 1)
                if fn_close == -1:
                    if not is_complete:
                        ranges.append((next_fn, n))
                        break
                    scan = gt + 1
                else:
                    ranges.append((next_fn, fn_close + fn_end_len))
                    scan = fn_close + fn_end_len
            else:
                scan = next_fn + fn_prefix_len

    return ranges


def _find_bare_function_start(
    text: str,
    *,
    tool_call_prefix: str,
    is_complete: bool,
) -> int:
    """Find a bare ``<function=NAME>`` at a structural line boundary.

    Rejects inline prose mentions such as ``以 `<function=` 开头`` and fenced
    markdown examples so normal explanations are never hijacked as tool calls.
    """
    scan = 0
    prefix_len = len(tool_call_prefix)
    n = len(text)
    while scan < n:
        idx = text.find(tool_call_prefix, scan)
        if idx == -1:
            return -1
        scan = idx + prefix_len
        line_start = text.rfind("\n", 0, idx) + 1
        if text[line_start:idx].strip():
            continue
        # Do not trigger on bare <function=...> inside markdown fenced blocks.
        if text[:idx].count("```") % 2 == 1:
            continue
        gt = text.find(">", scan)
        if gt == -1:
            if not is_complete:
                partial_name = text[scan:]
                if not partial_name or _is_valid_function_name(partial_name):
                    return idx
            continue
        name = text[scan:gt]
        if not _is_valid_function_name(name):
            continue
        return idx
    return -1


def parse_qwen_json_tool_calls(payload: str) -> list[ToolCall]:
    """Parse JSON tool call(s) inside ``<tool_call>...</tool_call>``.

    Supports ``{"name": ..., "arguments": ...}``, ``{"name": ..., "parameters": ...}``,
    stringified JSON arguments, a JSON list of tool-call objects, and multiple
    concatenated JSON objects inside one wrapper.
    """
    text = payload.strip()
    if not text:
        return []

    items: list[Any] = []
    pos = 0
    n = len(text)
    while pos < n:
        pos = _skip_ws(text, pos)
        if pos >= n:
            break
        try:
            raw_obj, end_pos = _JSON_DECODER.raw_decode(text, pos)
        except (TypeError, json.JSONDecodeError):
            return []
        if isinstance(raw_obj, dict):
            items.append(raw_obj)
        elif isinstance(raw_obj, list) and raw_obj:
            items.extend(raw_obj)
        else:
            return []
        pos = end_pos

    if not items:
        return []

    calls: list[ToolCall] = []
    for raw_call in items:
        if not isinstance(raw_call, dict):
            return []
        name = raw_call.get("name")
        if not isinstance(name, str) or not name:
            return []
        if "arguments" in raw_call:
            arguments = raw_call.get("arguments")
        elif "parameters" in raw_call:
            arguments = raw_call.get("parameters")
        else:
            arguments = {}
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return []
        if not isinstance(arguments, dict):
            return []
        calls.append(
            ToolCall(
                type="function",
                function=FunctionCall(
                    name=name,
                    arguments=json.dumps(arguments, ensure_ascii=False),
                ),
            )
        )
    return calls


class Qwen3CoderToolParser(ToolParser):
    supports_required_and_named: bool = not VLLM_ENFORCE_STRICT_TOOL_CALLING

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)

        self.current_tool_name_sent: bool = False
        self.prev_tool_call_arr: list[dict] = []
        # Override base class type - we use string IDs for tool calls
        self.current_tool_id: str | None = None  # type: ignore
        self.streamed_args_for_tool: list[str] = []

        # Sentinel tokens for streaming mode
        self.tool_call_start_token: str = "<tool_call>"
        self.tool_call_end_token: str = "</tool_call>"
        self.tool_call_prefix: str = "<function="
        self.function_end_token: str = "</function>"
        self.parameter_prefix: str = "<parameter="
        self.parameter_end_token: str = "</parameter>"
        self.is_tool_call_started: bool = False
        self.failed_count: int = 0

        # Enhanced streaming state - reset for each new message
        self._reset_streaming_state()

        # Regex patterns
        self.tool_call_complete_regex = re.compile(
            r"<tool_call>(.*?)</tool_call>", re.DOTALL
        )
        self.tool_call_regex = re.compile(
            r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", re.DOTALL
        )
        self.tool_call_function_regex = re.compile(
            r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL
        )
        self.tool_call_parameter_regex = re.compile(
            r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)",
            re.DOTALL,
        )

        if not self.model_tokenizer:
            raise ValueError(
                "The model tokenizer must be passed to the ToolParser "
                "constructor during construction."
            )

        self.tool_call_start_token_id = self.vocab.get(self.tool_call_start_token)
        self.tool_call_end_token_id = self.vocab.get(self.tool_call_end_token)

        if self.tool_call_start_token_id is None or self.tool_call_end_token_id is None:
            raise RuntimeError(
                "Qwen3 XML Tool parser could not locate tool call start/end "
                "tokens in the tokenizer!"
            )

        logger.debug(
            "vLLM Successfully import tool parser %s !", self.__class__.__name__
        )

    def _generate_tool_call_id(self) -> str:
        """Generate a unique tool call ID."""
        return f"call_{uuid.uuid4().hex[:24]}"

    def _reset_streaming_state(self):
        """Reset all streaming state."""
        self.current_tool_index = 0
        self.is_tool_call_started = False
        self.header_sent = False
        self.current_tool_id = None
        self.current_function_name = None
        self.current_param_name = None
        self.current_param_value = ""
        self.param_count = 0
        self.in_param = False
        self.param_raw_streamed = 0
        self.in_function = False
        self.accumulated_text = ""
        self.json_started = False
        self.json_closed = False
        # Store accumulated parameters for type conversion
        self.accumulated_params = {}
        self.streaming_request = None
        self.json_tool_calls_streamed = 0
        # Unified cursor over scanned _ToolBlock entries and emitted prose offset.
        self.block_cursor = 0
        self.skipped_tool_blocks = 0
        self.content_search_start = 0
        self.content_emitted_end = 0
        self.xml_block_scan_pos = 0
        self.xml_block_emitted_any = False

    def _reset_xml_call_state(self) -> None:
        self.header_sent = False
        self.current_tool_id = None
        self.current_function_name = None
        self.current_param_name = None
        self.current_param_value = ""
        self.param_count = 0
        self.in_param = False
        self.param_raw_streamed = 0
        self.in_function = False
        self.json_started = False
        self.json_closed = False
        self.accumulated_params = {}

    def _scan_tool_blocks(self, text: str, *, is_complete: bool) -> list[_ToolBlock]:
        """Scan top-level XML, JSON, and malformed ``<tool_call>`` blocks.

        Shared by both streaming and non-streaming extraction so mixed XML+JSON
        turns, literal nested tool-call examples, and bursts always produce the
        exact same sequence of tool calls and indices.
        """
        blocks: list[_ToolBlock] = []
        n = len(text)
        pos = 0
        tc_start_len = len(self.tool_call_start_token)
        tc_end_len = len(self.tool_call_end_token)

        while pos < n:
            tc_idx = text.find(self.tool_call_start_token, pos)
            if tc_idx == -1:
                break
            body_start = tc_idx + tc_start_len
            # Inline prose mentions such as `` `<tool_call>` `` or examples inside
            # markdown fenced code blocks (```...```) are literal text, not tool calls.
            is_inline_quoted = (
                tc_idx > 0
                and text[tc_idx - 1] in ("`", '"', "'")
                and body_start < n
                and text[body_start] == text[tc_idx - 1]
            )
            if is_inline_quoted or text[:tc_idx].count("```") % 2 == 1:
                pos = body_start
                continue
            ws_end = _skip_ws(text, body_start)
            if ws_end >= n:
                if not is_complete:
                    blocks.append(
                        _ToolBlock("empty", tc_idx, None, body_start, None, True)
                    )
                break

            # Allow optional markdown code fence right after <tool_call>
            # (e.g. ```json\n{...}\n```) OR Flash-Next hybrid prefix
            # `<function={"name": ..., "arguments": ...}`.
            json_probe = ws_end
            if text.startswith("```", json_probe):
                fence_nl = text.find("\n", json_probe + 3)
                if fence_nl == -1:
                    if not is_complete:
                        blocks.append(
                            _ToolBlock("empty", tc_idx, None, body_start, None, True)
                        )
                        break
                else:
                    json_probe = _skip_ws(text, fence_nl + 1)
                    if json_probe >= n and not is_complete:
                        blocks.append(
                            _ToolBlock("empty", tc_idx, None, body_start, None, True)
                        )
                        break
            elif text.startswith(self.tool_call_prefix, json_probe):
                after_fn_eq = _skip_ws(text, json_probe + len(self.tool_call_prefix))
                if after_fn_eq >= n and not is_complete:
                    blocks.append(
                        _ToolBlock("empty", tc_idx, None, body_start, None, True)
                    )
                    break
                if after_fn_eq < n and text[after_fn_eq] in ("{", "["):
                    json_probe = after_fn_eq

            if json_probe < n and text[json_probe] in ("{", "["):
                kind, body_end, blk_end = _find_json_block_end(
                    text,
                    json_probe,
                    tool_call_start_token=self.tool_call_start_token,
                    tool_call_end_token=self.tool_call_end_token,
                    is_complete=is_complete,
                )
                blocks.append(
                    _ToolBlock(
                        kind,
                        tc_idx,
                        blk_end,
                        json_probe if kind == "json" else body_start,
                        body_end,
                        True,
                    )
                )
                if blk_end is None:
                    break
                pos = blk_end
                continue

            if text.startswith(self.tool_call_prefix, ws_end):
                body_end, blk_end = _find_xml_block_end(
                    text,
                    ws_end,
                    tool_call_start_token=self.tool_call_start_token,
                    tool_call_end_token=self.tool_call_end_token,
                    tool_call_prefix=self.tool_call_prefix,
                    is_complete=is_complete,
                    function_end_token=self.function_end_token,
                )
                blocks.append(
                    _ToolBlock("xml", tc_idx, blk_end, ws_end, body_end, True)
                )
                if blk_end is None:
                    break
                pos = blk_end
                continue

            if not is_complete and self.tool_call_prefix.startswith(text[ws_end:]):
                blocks.append(_ToolBlock("empty", tc_idx, None, body_start, None, True))
                break

            close_idx = text.find(self.tool_call_end_token, ws_end)
            if close_idx == -1:
                if not is_complete:
                    blocks.append(
                        _ToolBlock("empty", tc_idx, None, body_start, None, True)
                    )
                break
            blocks.append(
                _ToolBlock(
                    "empty",
                    tc_idx,
                    close_idx + tc_end_len,
                    body_start,
                    close_idx,
                    True,
                )
            )
            pos = close_idx + tc_end_len

        # Qwen3-Coder can emit a bare <function=NAME> block without a wrapping
        # <tool_call> tag. Only accept it at a structural line boundary with a
        # valid function identifier so prose mentioning `<function=...>` never
        # creates phantom tool calls.
        if not blocks:
            bare_idx = _find_bare_function_start(
                text,
                tool_call_prefix=self.tool_call_prefix,
                is_complete=is_complete,
            )
            if bare_idx != -1:
                body_end, blk_end = _find_xml_block_end(
                    text,
                    bare_idx,
                    tool_call_start_token=self.tool_call_start_token,
                    tool_call_end_token=self.tool_call_end_token,
                    tool_call_prefix=self.tool_call_prefix,
                    is_complete=is_complete,
                    function_end_token=self.function_end_token,
                )
                if blk_end is None:
                    fn_ranges = _find_nested_tool_ranges(
                        text,
                        bare_idx + len(self.tool_call_prefix),
                        tool_call_start_token=self.tool_call_start_token,
                        tool_call_end_token=self.tool_call_end_token,
                        tool_call_prefix=self.tool_call_prefix,
                        function_end_token=self.function_end_token,
                        is_complete=is_complete,
                    )
                    fn_close = self._find_outer_function_end(
                        text, bare_idx + len(self.tool_call_prefix), fn_ranges
                    )
                    if fn_close != -1 and is_complete:
                        body_end = fn_close + len(self.function_end_token)
                        blk_end = body_end
                blocks.append(
                    _ToolBlock("xml", bare_idx, blk_end, bare_idx, body_end, False)
                )

        return blocks

    def _find_outer_function_end(
        self,
        text: str,
        start_offset: int,
        nested_ranges: list[tuple[int, int]],
        *,
        is_complete: bool = True,
    ) -> int:
        """Find the closing ``</function>`` outside literal nested tool spans."""
        scan = start_offset
        end_len = len(self.function_end_token)
        while True:
            pos = text.find(self.function_end_token, scan)
            if pos == -1:
                return -1
            if _is_inside_ranges(pos, nested_ranges):
                scan = pos + end_len
                continue
            quoted = _is_inline_quoted_tag(text, pos, end_len, is_complete=is_complete)
            if quoted is None:
                return -1
            if quoted:
                scan = pos + end_len
                continue
            suffix = _skip_ws(text, pos + end_len)
            if suffix >= len(text):
                return pos if is_complete else -1
            rem = text[suffix:]
            if rem.startswith(self.tool_call_end_token) or rem.startswith(
                self.tool_call_prefix
            ):
                return pos
            if not is_complete and (
                self.tool_call_end_token.startswith(rem)
                or self.tool_call_prefix.startswith(rem)
            ):
                return -1
            scan = pos + end_len

    def _convert_param_value(
        self, param_value: str, param_name: str, param_config: dict, func_name: str
    ) -> Any:
        """Convert parameter value based on its type in the schema."""
        if not isinstance(param_value, str):
            return param_value
        param_schema = param_config.get(param_name, {})
        param_types = extract_types_from_schema(param_schema)
        return coerce_to_schema_type(param_value, param_types)

    def _is_streamable_string_param(
        self, param_name: str, param_config: dict[str, Any]
    ) -> bool:
        """Return True only when the schema strictly types the param as string."""
        if param_name not in param_config:
            return False
        raw_types = extract_types_from_schema(param_config[param_name])
        normalized = {t.strip().lower() for t in raw_types}
        return normalized in ({"string"}, {"str"}, {"text"})

    def _safe_streamable_string_len(self, raw_body: str, min_offset: int) -> int:
        """Safe prefix length of an open XML string value that cannot be markup.

        Holds back:
        1. Any unclosed nested ``<tool_call>`` / ``<function=`` example span.
        2. Any complete ``</parameter>`` outside nested spans whose suffix could
           still become a structural boundary once more lookahead tokens arrive.
        3. Any trailing ``<...`` suffix that could complete into a closing,
           sibling, or nested opener tag.
        4. One trailing ``\\n``, because XML parameter parsing strips a single
           final ``\\n`` immediately preceding ``</parameter>``.
        """
        safe_end = len(raw_body)
        nested_ranges = _find_nested_tool_ranges(
            raw_body,
            0,
            tool_call_start_token=self.tool_call_start_token,
            tool_call_end_token=self.tool_call_end_token,
            tool_call_prefix=self.tool_call_prefix,
            function_end_token=self.function_end_token,
            is_complete=False,
        )
        if nested_ranges and nested_ranges[-1][1] == len(raw_body):
            safe_end = min(safe_end, nested_ranges[-1][0])

        container_prefixes = (
            self.function_end_token,
            self.tool_call_end_token,
            self.parameter_prefix,
        )
        search_from = max(0, min_offset)
        while True:
            close_idx = raw_body.find(self.parameter_end_token, search_from)
            if close_idx == -1 or close_idx >= safe_end:
                break
            if _is_inside_ranges(close_idx, nested_ranges):
                search_from = close_idx + len(self.parameter_end_token)
                continue
            rem = raw_body[close_idx + len(self.parameter_end_token) :].lstrip()
            could_be_structural = (
                not rem
                or any(tok.startswith(rem) for tok in container_prefixes)
                or (rem.startswith(self.parameter_prefix) and ">" not in rem)
            )
            if not could_be_structural and rem.startswith(self.function_end_token):
                after_fn = rem[len(self.function_end_token) :].lstrip()
                if (
                    not after_fn
                    or after_fn.startswith(self.tool_call_end_token)
                    or after_fn.startswith(self.tool_call_prefix)
                    or self.tool_call_end_token.startswith(after_fn)
                    or self.tool_call_prefix.startswith(after_fn)
                ):
                    could_be_structural = True
            if could_be_structural:
                safe_end = close_idx
                break
            search_from = close_idx + len(self.parameter_end_token)

        # Also hold back bare `</function>` whose suffix could still complete
        # into `</tool_call>` or a sibling `<function=` when `</parameter>` was
        # omitted.
        fn_search = max(0, min_offset)
        while True:
            fn_idx = raw_body.find(self.function_end_token, fn_search)
            if fn_idx == -1 or fn_idx >= safe_end:
                break
            if _is_inside_ranges(fn_idx, nested_ranges):
                fn_search = fn_idx + len(self.function_end_token)
                continue
            after_fn = raw_body[fn_idx + len(self.function_end_token) :].lstrip()
            if (
                not after_fn
                or after_fn.startswith(self.tool_call_end_token)
                or after_fn.startswith(self.tool_call_prefix)
                or self.tool_call_end_token.startswith(after_fn)
                or self.tool_call_prefix.startswith(after_fn)
            ):
                safe_end = fn_idx
                break
            fn_search = fn_idx + len(self.function_end_token)

        lt_idx = raw_body.rfind("<", 0, safe_end)
        if lt_idx != -1:
            tail = raw_body[lt_idx:safe_end]
            tag_prefixes = (
                self.parameter_end_token,
                self.function_end_token,
                self.tool_call_end_token,
                self.parameter_prefix,
                self.tool_call_start_token,
                self.tool_call_prefix,
            )
            if any(tok.startswith(tail) for tok in tag_prefixes) or (
                tail.startswith(self.parameter_prefix) and ">" not in tail
            ):
                safe_end = lt_idx

        if safe_end > 0 and raw_body[safe_end - 1] == "\n":
            safe_end -= 1
        return max(min_offset, safe_end)

    def _parameter_start_positions(
        self,
        text: str,
        param_config: dict,
        nested_ranges: list[tuple[int, int]] | None = None,
    ) -> list[int]:
        """Find parameter tags without treating inline or nested examples as markup."""
        positions: list[int] = []
        seen_names: set[str] = set()
        search_idx = 0
        ranges = nested_ranges or []
        while True:
            position = text.find(self.parameter_prefix, search_idx)
            if position == -1:
                break
            search_idx = position + len(self.parameter_prefix)
            if ranges and _is_inside_ranges(position, ranges):
                continue

            name_end = text.find(">", search_idx)
            if name_end == -1:
                break
            name = text[search_idx:name_end]
            if not name or "\n" in name or "<" in name:
                continue

            line_start = text.rfind("\n", 0, position) + 1
            at_line_boundary = not text[line_start:position].strip()
            after_close = text[:position].rstrip().endswith(self.parameter_end_token)
            after_function_header = False
            if not positions:
                function_start = text.rfind(self.tool_call_prefix, 0, position)
                if function_start != -1:
                    function_header_end = text.find(">", function_start)
                    after_function_header = (
                        function_header_end != -1
                        and not text[function_header_end + 1 : position].strip()
                    )
                elif not text[:position].strip():
                    after_function_header = True

            is_structural = at_line_boundary or after_close or after_function_header
            if not is_structural:
                continue
            if param_config and name not in param_config and not after_function_header:
                continue
            if not at_line_boundary and after_close and name in seen_names:
                # Inline literal `</parameter><parameter=dup>` inside a string
                # argument whose parameter name was already seen is not a real
                # structural boundary (#1638).
                continue
            seen_names.add(name)
            positions.append(position)
        return positions

    def _find_structural_parameter_end(
        self,
        text: str,
        *,
        value_start: int,
        next_parameter_start: int | None,
        container_end: int | None,
        allow_text_end: bool,
        nested_ranges: list[tuple[int, int]] | None = None,
    ) -> int | None:
        """Return a closing tag only when its suffix is structural."""
        search_idx = value_start
        limit = next_parameter_start
        if limit is None:
            limit = container_end
        if limit is None:
            limit = len(text)
        ranges = nested_ranges or []

        while True:
            position = text.find(self.parameter_end_token, search_idx)
            if position == -1 or position >= limit:
                return None
            if ranges and _is_inside_ranges(position, ranges):
                search_idx = position + len(self.parameter_end_token)
                continue
            suffix = position + len(self.parameter_end_token)
            while suffix < len(text) and text[suffix].isspace():
                suffix += 1
            if next_parameter_start is not None and suffix == next_parameter_start:
                return position
            if container_end is not None and suffix == container_end:
                return position
            if allow_text_end and suffix == len(text):
                return position
            search_idx = position + len(self.parameter_end_token)

    def _effective_tools(self) -> list[Any]:
        if self.tools:
            return self.tools
        req = getattr(self, "streaming_request", None)
        if req is not None and getattr(req, "tools", None):
            return req.tools
        return []

    def _parse_xml_function_call(self, function_call_str: str) -> ToolCall | None:
        # Extract function name
        end_index = function_call_str.find(">")
        if end_index == -1:
            return None
        function_name = function_call_str[:end_index]
        if not _is_valid_function_name(function_name):
            return None
        param_config = find_tool_properties(self._effective_tools(), function_name)
        parameters = function_call_str[end_index + 1 :]
        nested_ranges = _find_nested_tool_ranges(
            parameters,
            0,
            tool_call_start_token=self.tool_call_start_token,
            tool_call_end_token=self.tool_call_end_token,
            tool_call_prefix=self.tool_call_prefix,
            function_end_token=self.function_end_token,
            is_complete=True,
        )
        param_dict = {}
        param_starts = self._parameter_start_positions(
            parameters, param_config, nested_ranges=nested_ranges
        )
        for param_index, position in enumerate(param_starts):
            name_start = position + len(self.parameter_prefix)
            name_end = parameters.find(">", name_start)
            if name_end == -1:
                continue
            param_name = parameters[name_start:name_end]
            value_start = name_end + 1
            next_start = (
                param_starts[param_index + 1]
                if param_index + 1 < len(param_starts)
                else None
            )
            value_end = self._find_structural_parameter_end(
                parameters,
                value_start=value_start,
                next_parameter_start=next_start,
                container_end=len(parameters),
                allow_text_end=True,
                nested_ranges=nested_ranges,
            )
            if value_end is None:
                value_end = next_start if next_start is not None else len(parameters)
            param_value = parameters[value_start:value_end]
            # Remove prefix and trailing \n
            if param_value.startswith("\n"):
                param_value = param_value[1:]
            if param_value.endswith("\n"):
                param_value = param_value[:-1]

            if param_name not in param_dict:
                param_dict[param_name] = self._convert_param_value(
                    param_value, param_name, param_config, function_name
                )
        return ToolCall(
            type="function",
            function=FunctionCall(
                name=function_name, arguments=json.dumps(param_dict, ensure_ascii=False)
            ),
        )

    @staticmethod
    def _parse_json_function_call(payload: str) -> ToolCall | None:
        """Parse a single alternate Qwen/OpenCode JSON body inside ``<tool_call>``."""
        calls = parse_qwen_json_tool_calls(payload)
        return calls[0] if len(calls) == 1 else None

    @staticmethod
    def _parse_json_function_calls(payload: str) -> list[ToolCall]:
        """Parse one or more JSON tool calls inside ``<tool_call>``."""
        return parse_qwen_json_tool_calls(payload)

    def _parse_xml_block(self, block_body: str) -> list[ToolCall]:
        """Parse one or more top-level ``<function=...>`` entries in an XML block."""
        calls: list[ToolCall] = []
        scan = 0
        n = len(block_body)
        prefix_len = len(self.tool_call_prefix)
        end_len = len(self.function_end_token)
        while scan < n:
            fn_pos = block_body.find(self.tool_call_prefix, scan)
            if fn_pos == -1:
                break
            name_start = fn_pos + prefix_len
            name_end = block_body.find(">", name_start)
            if name_end == -1:
                break
            fn_name = block_body[name_start:name_end]
            if not _is_valid_function_name(fn_name):
                # Malformed <function=bad\n</function>: skip past closing tag.
                fn_close = block_body.find(self.function_end_token, name_start)
                if fn_close == -1:
                    break
                scan = fn_close + end_len
                continue
            nested_ranges = _find_nested_tool_ranges(
                block_body,
                name_end + 1,
                tool_call_start_token=self.tool_call_start_token,
                tool_call_end_token=self.tool_call_end_token,
                tool_call_prefix=self.tool_call_prefix,
                function_end_token=self.function_end_token,
                is_complete=True,
            )
            fn_close = self._find_outer_function_end(
                block_body, name_end + 1, nested_ranges
            )
            if fn_close == -1:
                parsed = self._parse_xml_function_call(block_body[name_start:])
                if parsed is not None:
                    calls.append(parsed)
                break
            parsed = self._parse_xml_function_call(block_body[name_start:fn_close])
            if parsed is not None:
                calls.append(parsed)
            scan = fn_close + end_len
        return calls

    def _trailing_tool_marker_prefix(self, text: str) -> str:
        """Return the unfinished suffix of a possible tool-call marker."""
        markers = (self.tool_call_start_token, self.tool_call_prefix)
        for marker in markers:
            max_len = min(len(marker) - 1, len(text))
            for prefix_len in range(max_len, 0, -1):
                if text.endswith(marker[:prefix_len]):
                    return marker[:prefix_len]
        return ""

    def _pending_tool_marker_delta_prefix(
        self, previous_text: str, current_text: str, delta_text: str
    ) -> str | None:
        """Hold only an unfinished marker prefix without dropping plain text."""
        previous_prefix = self._trailing_tool_marker_prefix(previous_text)
        current_prefix = self._trailing_tool_marker_prefix(current_text)
        if not previous_prefix and not current_prefix:
            return None

        pending_and_delta = previous_prefix + delta_text
        if current_prefix:
            return pending_and_delta[: -len(current_prefix)]
        return pending_and_delta

    def _complete_unstreamed_arguments(
        self,
        tool_text: str,
        nested_ranges: list[tuple[int, int]],
        *,
        is_complete: bool = False,
    ) -> str | None:
        """Arguments of a function that closed before any of them were sent."""
        if self.streamed_args_for_tool[self.current_tool_index]:
            return None
        func_start = tool_text.find(self.tool_call_prefix) + len(self.tool_call_prefix)
        func_header_end = tool_text.find(">", func_start)
        if func_header_end == -1:
            return None
        func_content_end = self._find_outer_function_end(
            tool_text,
            func_header_end + 1,
            nested_ranges,
            is_complete=is_complete,
        )
        if func_content_end == -1:
            return None
        parsed_tool = self._parse_xml_function_call(
            tool_text[func_start:func_content_end]
        )
        return parsed_tool.function.arguments if parsed_tool is not None else None

    def _finish_streaming_function(
        self,
        tool_text: str,
        nested_ranges: list[tuple[int, int]],
        *,
        is_complete: bool = True,
    ) -> None:
        """Finalize one streamed XML function and its JSON argument state."""
        self.json_closed = True

        func_start = tool_text.find(self.tool_call_prefix) + len(self.tool_call_prefix)
        func_header_end = tool_text.find(">", func_start)
        func_content_end = (
            self._find_outer_function_end(
                tool_text,
                func_header_end + 1,
                nested_ranges,
                is_complete=is_complete,
            )
            if func_header_end != -1
            else -1
        )
        if func_content_end != -1:
            func_content = tool_text[func_start:func_content_end]
            try:
                parsed_tool = self._parse_xml_function_call(func_content)
                if parsed_tool and self.current_tool_index < len(
                    self.prev_tool_call_arr
                ):
                    self.prev_tool_call_arr[self.current_tool_index]["arguments"] = (
                        parsed_tool.function.arguments
                    )
            except Exception:
                logger.debug(
                    "Failed to parse tool call during streaming: %s",
                    tool_text,
                    exc_info=True,
                )

        if self.current_tool_index < len(self.streamed_args_for_tool):
            self.streamed_args_for_tool[self.current_tool_index] += "}"
        else:
            logger.warning(
                "streamed_args_for_tool out of sync: index=%d len=%d",
                self.current_tool_index,
                len(self.streamed_args_for_tool),
            )

        self.in_function = False
        self.accumulated_params = {}

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        prev_request = self.streaming_request
        self.streaming_request = request
        try:
            blocks = self._scan_tool_blocks(model_output, is_complete=True)
            if not blocks:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )

            valid_tool_calls: list[ToolCall] = []
            for blk in blocks:
                if blk.kind == "json":
                    body = model_output[
                        blk.body_start : blk.body_end
                        if blk.body_end is not None
                        else len(model_output)
                    ]
                    valid_tool_calls.extend(self._parse_json_function_calls(body))
                elif blk.kind == "xml":
                    body = model_output[
                        blk.body_start : blk.body_end
                        if blk.body_end is not None
                        else len(model_output)
                    ]
                    valid_tool_calls.extend(self._parse_xml_block(body))

            if not valid_tool_calls:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )

            self.prev_tool_call_arr = [
                {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
                for tc in valid_tool_calls
            ]

            content = model_output[: blocks[0].start]
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=valid_tool_calls,
                content=content if content else None,
            )

        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        finally:
            self.streaming_request = prev_request

    @staticmethod
    def _append_delta_tool_call(
        acc: list[DeltaToolCall], incoming: DeltaToolCall
    ) -> None:
        for idx, prev in enumerate(acc):
            if prev.index == incoming.index:
                prev_fn = prev.function
                inc_fn = incoming.function
                merged_name = (prev_fn.name if prev_fn and prev_fn.name else None) or (
                    inc_fn.name if inc_fn and inc_fn.name else None
                )
                merged_args = ((prev_fn.arguments or "") if prev_fn else "") + (
                    (inc_fn.arguments or "") if inc_fn else ""
                )
                acc[idx] = DeltaToolCall(
                    index=prev.index,
                    id=prev.id or incoming.id,
                    type=prev.type or incoming.type,
                    function=DeltaFunctionCall(
                        name=merged_name,
                        arguments=merged_args,
                    ),
                )
                return
        acc.append(incoming)

    def _emit_prose_before(
        self,
        current_text: str,
        limit: int,
        *,
        between_tool_blocks: bool,
        content_parts: list[str],
    ) -> None:
        if limit <= self.content_emitted_end:
            return
        segment = current_text[self.content_emitted_end : limit]
        self.content_emitted_end = limit
        if not segment:
            return
        # Skip pure whitespace separating consecutive tool calls (e.g.
        # `</tool_call>\n<tool_call>`), while preserving spaces before visible
        # prose after a skipped malformed block (`<tool_call>bad</tool_call> After.`).
        if between_tool_blocks and segment.strip() == "":
            return
        content_parts.append(segment)

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        if not previous_text:
            self._reset_streaming_state()
            self.streaming_request = request

        # Handle empty-text EOS token after all tool calls (or plain text) finished.
        if not delta_text:
            if delta_token_ids and self.tool_call_end_token_id not in delta_token_ids:
                blocks = self._scan_tool_blocks(current_text, is_complete=False)
                has_open = any(b.end is None for b in blocks)
                if (
                    len(self.prev_tool_call_arr) > 0
                    and not has_open
                    or not has_open
                    and current_text
                ):
                    return DeltaMessage(content="")
            return None

        self.accumulated_text = current_text
        blocks = self._scan_tool_blocks(current_text, is_complete=False)
        tool_calls: list[DeltaToolCall] = []
        content_parts: list[str] = []

        while self.block_cursor < len(blocks):
            blk = blocks[self.block_cursor]
            # Flush any plain text preceding this block.
            self._emit_prose_before(
                current_text,
                blk.start,
                between_tool_blocks=(self.block_cursor > 0),
                content_parts=content_parts,
            )

            if blk.kind == "empty":
                if blk.end is None:
                    self.is_tool_call_started = True
                    break
                self.skipped_tool_blocks += 1
                self.block_cursor += 1
                self.content_emitted_end = blk.end
                self.content_search_start = blk.end
                continue

            if blk.kind == "json":
                if blk.end is None:
                    self.is_tool_call_started = True
                    break
                body = current_text[
                    blk.body_start : blk.body_end
                    if blk.body_end is not None
                    else blk.end
                ]
                parsed_calls = self._parse_json_function_calls(body)
                if parsed_calls:
                    for parsed in parsed_calls:
                        call_index = self.current_tool_index
                        call_id = self._generate_tool_call_id()
                        arguments = parsed.function.arguments
                        self.prev_tool_call_arr.append(
                            {
                                "name": parsed.function.name,
                                "arguments": arguments,
                            }
                        )
                        self.streamed_args_for_tool.append(arguments)
                        self._append_delta_tool_call(
                            tool_calls,
                            DeltaToolCall(
                                index=call_index,
                                id=call_id,
                                function=DeltaFunctionCall(
                                    name=parsed.function.name,
                                    arguments=arguments,
                                ),
                                type="function",
                            ),
                        )
                        self.current_tool_index += 1
                else:
                    self.skipped_tool_blocks += 1

                self.block_cursor += 1
                self.content_emitted_end = blk.end
                self.content_search_start = blk.end
                self._reset_xml_call_state()
                continue

            # blk.kind == "xml"
            self.is_tool_call_started = True
            tool_text = current_text[
                blk.start : blk.end if blk.end is not None else len(current_text)
            ]
            # Drain all incremental steps available in this XML block (handles
            # speculative bursts and multiple sibling <function=...> calls).
            while True:
                sub_text = tool_text[self.xml_block_scan_pos :]
                msg = self._stream_xml_tool_block(
                    sub_text, block_closed=(blk.end is not None)
                )
                if msg is not None:
                    if msg.content:
                        content_parts.append(msg.content)
                    for tc in msg.tool_calls or []:
                        self._append_delta_tool_call(tool_calls, tc)
                if self.json_closed:
                    fn_pos = sub_text.find(self.tool_call_prefix)
                    fn_hdr = (
                        sub_text.find(">", fn_pos + len(self.tool_call_prefix))
                        if fn_pos != -1
                        else -1
                    )
                    nested = (
                        _find_nested_tool_ranges(
                            sub_text,
                            fn_hdr + 1,
                            tool_call_start_token=self.tool_call_start_token,
                            tool_call_end_token=self.tool_call_end_token,
                            tool_call_prefix=self.tool_call_prefix,
                            function_end_token=self.function_end_token,
                            is_complete=(blk.end is not None),
                        )
                        if fn_hdr != -1
                        else []
                    )
                    fn_end = (
                        self._find_outer_function_end(
                            sub_text,
                            fn_hdr + 1,
                            nested,
                            is_complete=(blk.end is not None),
                        )
                        if fn_hdr != -1
                        else -1
                    )
                    self.current_tool_index += 1
                    self.xml_block_emitted_any = True
                    self._reset_xml_call_state()
                    if fn_end != -1:
                        self.xml_block_scan_pos += fn_end + len(self.function_end_token)
                        continue
                    self.xml_block_scan_pos = len(tool_text)
                    break
                if msg is None:
                    break

            if blk.end is not None:
                if self.header_sent:
                    self.current_tool_index += 1
                    self.xml_block_emitted_any = True
                if not self.xml_block_emitted_any:
                    self.skipped_tool_blocks += 1
                self._reset_xml_call_state()
                self.xml_block_scan_pos = 0
                self.xml_block_emitted_any = False
                self.block_cursor += 1
                self.content_emitted_end = blk.end
                self.content_search_start = blk.end
                continue

            # XML block is still open; stop and wait for next delta.
            break

        # All currently visible blocks are closed: stream any trailing prose
        # (holding back a potential unfinished `<tool_call>` / `<function=` prefix).
        if self.block_cursor >= len(blocks):
            self.is_tool_call_started = False
            held_prefix = self._trailing_tool_marker_prefix(current_text)
            safe_limit = len(current_text) - len(held_prefix)
            if safe_limit > self.content_emitted_end:
                tail = current_text[self.content_emitted_end : safe_limit]
                # Skip pure whitespace right after a closed tool block while waiting
                # for either EOS or the next `<tool_call>`.
                if self.block_cursor > 0 and tail.strip() == "":
                    pass
                else:
                    self.content_emitted_end = safe_limit
                    content_parts.append(tail)

        if not tool_calls and not content_parts:
            return None
        return DeltaMessage(
            content="".join(content_parts) if content_parts else None,
            tool_calls=tool_calls,
        )

    def _stream_xml_tool_block(
        self,
        tool_text: str,
        *,
        block_closed: bool,
    ) -> DeltaMessage | None:
        """Stream the progress of one XML ``<tool_call>`` block."""
        # Looking for function header
        if not self.header_sent:
            if self.tool_call_prefix in tool_text:
                func_start = tool_text.find(self.tool_call_prefix) + len(
                    self.tool_call_prefix
                )
                func_end = tool_text.find(">", func_start)

                if func_end != -1:
                    func_name = tool_text[func_start:func_end]
                    if not _is_valid_function_name(func_name):
                        return None
                    self.current_function_name = func_name
                    self.current_tool_id = self._generate_tool_call_id()
                    self.header_sent = True
                    self.in_function = True

                    nested_ranges = _find_nested_tool_ranges(
                        tool_text,
                        func_end + 1,
                        tool_call_start_token=self.tool_call_start_token,
                        tool_call_end_token=self.tool_call_end_token,
                        tool_call_prefix=self.tool_call_prefix,
                        function_end_token=self.function_end_token,
                        is_complete=block_closed,
                    )

                    complete_arguments: str | None = None
                    func_content_end = self._find_outer_function_end(
                        tool_text,
                        func_end + 1,
                        nested_ranges,
                        is_complete=block_closed,
                    )
                    if func_content_end != -1:
                        parsed_tool = self._parse_xml_function_call(
                            tool_text[func_start:func_content_end]
                        )
                        if parsed_tool is not None:
                            complete_arguments = parsed_tool.function.arguments

                    self.prev_tool_call_arr.append(
                        {
                            "name": self.current_function_name,
                            "arguments": complete_arguments or "{}",
                        }
                    )
                    self.streamed_args_for_tool.append(complete_arguments or "")

                    if complete_arguments is not None:
                        self.json_started = True
                        self.json_closed = True
                        self.in_function = False

                    return DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self.current_tool_index,
                                id=self.current_tool_id,
                                function=DeltaFunctionCall(
                                    name=self.current_function_name,
                                    arguments=complete_arguments or "",
                                ),
                                type="function",
                            )
                        ]
                    )
            return None

        # We've sent header, now handle function body
        if self.in_function:
            func_start = tool_text.find(self.tool_call_prefix) + len(
                self.tool_call_prefix
            )
            func_header_end = tool_text.find(">", func_start)
            nested_ranges = _find_nested_tool_ranges(
                tool_text,
                func_header_end + 1 if func_header_end != -1 else 0,
                tool_call_start_token=self.tool_call_start_token,
                tool_call_end_token=self.tool_call_end_token,
                tool_call_prefix=self.tool_call_prefix,
                function_end_token=self.function_end_token,
                is_complete=block_closed,
            )

            if not self.json_started:
                if func_header_end == -1 or (
                    not tool_text[func_header_end + 1 :].strip() and not block_closed
                ):
                    return None
                self.json_started = True
                complete_arguments = self._complete_unstreamed_arguments(
                    tool_text, nested_ranges, is_complete=block_closed
                )
                if complete_arguments is not None:
                    self.json_closed = True
                    self.in_function = False
                    self.accumulated_params = {}
                    self.prev_tool_call_arr[self.current_tool_index]["arguments"] = (
                        complete_arguments
                    )
                    self.streamed_args_for_tool[self.current_tool_index] = (
                        complete_arguments
                    )
                    return DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self.current_tool_index,
                                function=DeltaFunctionCall(
                                    arguments=complete_arguments
                                ),
                            )
                        ]
                    )
                self.streamed_args_for_tool[self.current_tool_index] += "{"
                if self.current_tool_index < len(self.prev_tool_call_arr):
                    self.prev_tool_call_arr[self.current_tool_index]["arguments"] = (
                        self.streamed_args_for_tool[self.current_tool_index]
                    )
                return DeltaMessage(
                    tool_calls=[
                        DeltaToolCall(
                            index=self.current_tool_index,
                            function=DeltaFunctionCall(arguments="{"),
                        )
                    ]
                )

            param_config = find_tool_properties(
                self._effective_tools(), self.current_function_name or ""
            )
            param_starts = self._parameter_start_positions(
                tool_text, param_config, nested_ranges=nested_ranges
            )
            outer_fn_end = self._find_outer_function_end(
                tool_text,
                func_header_end + 1 if func_header_end != -1 else 0,
                nested_ranges,
                is_complete=block_closed,
            )
            outer_tc_end = (
                len(tool_text) - len(self.tool_call_end_token)
                if block_closed and tool_text.endswith(self.tool_call_end_token)
                else -1
            )

            json_fragments = []
            while self.param_count < len(param_starts):
                param_idx = param_starts[self.param_count]
                param_start = param_idx + len(self.parameter_prefix)
                remaining = tool_text[param_start:]

                if ">" not in remaining:
                    break

                name_end = remaining.find(">")
                current_param_name = remaining[:name_end]

                value_start = param_start + name_end + 1
                next_param_idx = (
                    param_starts[self.param_count + 1]
                    if self.param_count + 1 < len(param_starts)
                    else None
                )
                boundaries = [
                    b
                    for b in (outer_fn_end, outer_tc_end)
                    if b != -1 and b >= value_start
                ]
                container_end = min(boundaries) if boundaries else None
                value_end = self._find_structural_parameter_end(
                    tool_text,
                    value_start=value_start,
                    next_parameter_start=next_param_idx,
                    container_end=container_end,
                    allow_text_end=False,
                    nested_ranges=nested_ranges,
                )
                if value_end is None:
                    if next_param_idx is not None:
                        value_end = next_param_idx
                    elif container_end is not None:
                        value_end = container_end
                    else:
                        if (
                            not self.in_param
                            and current_param_name in self.accumulated_params
                        ):
                            break
                        if self._is_streamable_string_param(
                            current_param_name, param_config
                        ):
                            if len(tool_text) <= value_start:
                                break
                            body_start = value_start + (
                                1 if tool_text[value_start] == "\n" else 0
                            )
                            raw_body = tool_text[body_start:]
                            already = self.param_raw_streamed if self.in_param else 0
                            safe_len = self._safe_streamable_string_len(
                                raw_body, already
                            )
                            if not self.in_param:
                                key_prefix = (
                                    f'"{current_param_name}": "'
                                    if not self.accumulated_params
                                    else f', "{current_param_name}": "'
                                )
                                escaped = json.dumps(
                                    raw_body[:safe_len], ensure_ascii=False
                                )[1:-1]
                                json_fragments.append(key_prefix + escaped)
                                self.in_param = True
                                self.current_param_name = current_param_name
                                self.param_raw_streamed = safe_len
                            elif safe_len > self.param_raw_streamed:
                                escaped = json.dumps(
                                    raw_body[self.param_raw_streamed : safe_len],
                                    ensure_ascii=False,
                                )[1:-1]
                                json_fragments.append(escaped)
                                self.param_raw_streamed = safe_len
                        break

                param_value = tool_text[value_start:value_end]
                if param_value.startswith("\n"):
                    param_value = param_value[1:]
                if param_value.endswith("\n"):
                    param_value = param_value[:-1]

                if not self.in_param and current_param_name in self.accumulated_params:
                    self.param_count += 1
                    continue

                is_first_emitted = len(self.accumulated_params) == 0
                self.current_param_name = current_param_name
                self.accumulated_params[current_param_name] = param_value

                if self.in_param:
                    tail_raw = param_value[self.param_raw_streamed :]
                    escaped_tail = json.dumps(tail_raw, ensure_ascii=False)[1:-1]
                    json_fragment = f'{escaped_tail}"'
                    self.in_param = False
                    self.param_raw_streamed = 0
                    self.param_count += 1
                    json_fragments.append(json_fragment)
                    continue

                converted_value = self._convert_param_value(
                    param_value,
                    current_param_name,
                    param_config,
                    self.current_function_name or "",
                )
                serialized_value = json.dumps(converted_value, ensure_ascii=False)

                if is_first_emitted:
                    json_fragment = f'"{current_param_name}": {serialized_value}'
                else:
                    json_fragment = f', "{current_param_name}": {serialized_value}'

                self.param_count += 1
                json_fragments.append(json_fragment)

            if json_fragments:
                combined = "".join(json_fragments)

                if self.current_tool_index < len(self.streamed_args_for_tool):
                    self.streamed_args_for_tool[self.current_tool_index] += combined
                    if self.current_tool_index < len(self.prev_tool_call_arr):
                        self.prev_tool_call_arr[self.current_tool_index][
                            "arguments"
                        ] = self.streamed_args_for_tool[self.current_tool_index]
                else:
                    logger.warning(
                        "streamed_args_for_tool out of sync: index=%d len=%d",
                        self.current_tool_index,
                        len(self.streamed_args_for_tool),
                    )

                if not self.json_closed and not self.in_param and outer_fn_end != -1:
                    self._finish_streaming_function(
                        tool_text, nested_ranges, is_complete=block_closed
                    )
                    combined += "}"

                return DeltaMessage(
                    tool_calls=[
                        DeltaToolCall(
                            index=self.current_tool_index,
                            function=DeltaFunctionCall(arguments=combined),
                        )
                    ]
                )

            if not self.json_closed and not self.in_param and outer_fn_end != -1:
                self._finish_streaming_function(
                    tool_text, nested_ranges, is_complete=block_closed
                )
                return DeltaMessage(
                    tool_calls=[
                        DeltaToolCall(
                            index=self.current_tool_index,
                            function=DeltaFunctionCall(arguments="}"),
                        )
                    ]
                )

        return None

    _uses_qwen_xml_tool_grammar = True

    def adjust_request(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ChatCompletionRequest | ResponsesRequest:
        if adjust_qwen_xml_tool_request(request, logger):
            return request
        return super().adjust_request(request)

    def get_structural_tag(self, request: ChatCompletionRequest):
        if not request.tools:
            return None
        reasoning = get_enable_structured_outputs_in_reasoning()

        def _build(tools):
            tag = get_model_structural_tag(
                model="qwen_3_5",
                tools=tools,
                tool_choice=request.tool_choice,
                reasoning=reasoning,
            )
            if tag is None:
                return None
            fmt = tag.format
            if reasoning and isinstance(fmt, SequenceFormat) and len(fmt.elements) == 2:
                prefix_fmt, suffix_fmt = fmt.elements
                if isinstance(suffix_fmt, TagsWithSeparatorFormat):
                    suffix_fmt = suffix_fmt.model_copy(update={"separator": "\n"})
                    fmt = SequenceFormat(elements=[prefix_fmt, suffix_fmt])
            else:
                if isinstance(fmt, TagsWithSeparatorFormat):
                    fmt = fmt.model_copy(update={"separator": "\n"})
                if isinstance(fmt, TagsWithSeparatorFormat | TagFormat):
                    fmt = SequenceFormat(
                        elements=[
                            OptionalFormat(
                                content=RegexFormat(pattern="[ \\n\\t]{1,8}")
                            ),
                            fmt,
                        ]
                    )
            return StructuralTag(format=fmt)

        tag = _build(request.tools)
        if tag is None:
            return None
        try:
            Grammar.from_structural_tag(json.dumps(tag.model_dump()))
            return tag
        except Exception as exc:
            logger.warning(
                "Qwen3CoderToolParser: tool schemas are not xgrammar-compatible "
                "(%s); retrying with unconstrained tool arguments.",
                exc,
            )
            relaxed_tools = [tool.model_copy(deep=True) for tool in request.tools]
            for tool in relaxed_tools:
                tool.function.parameters = None
            relaxed_tag = _build(relaxed_tools)
            if relaxed_tag is None:
                return None
            try:
                Grammar.from_structural_tag(json.dumps(relaxed_tag.model_dump()))
                return relaxed_tag
            except Exception:
                return tag

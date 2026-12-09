# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike


class Qwen3ReasoningParser(BaseThinkingReasoningParser):
    """
    Reasoning parser for the Qwen3/Qwen3.5 model family.

    The Qwen3 model family uses <think>...</think> tokens to denote reasoning
    text. Starting with Qwen3.5, the chat template places <think> in the
    prompt so only </think> appears in the generated output. The model
    provides a strict switch to disable reasoning output via the
    'enable_thinking=False' parameter.

    When thinking is disabled, the template places <think>\\n\\n</think>\\n\\n
    in the prompt. The serving layer detects this via prompt_is_reasoning_end
    and routes deltas as content without calling the streaming parser.

    NOTE: Models up to the 2507 release (e.g., Qwen/Qwen3-235B-A22B-Instruct-2507)
    use an older chat template where the model generates <think> itself.
    This parser handles both styles: if <think> appears in the generated output
    it is stripped before extraction (non-streaming) or skipped (streaming).

    NOTE: Qwen3.5 models may emit <tool_call> inside the thinking block
    without closing </think> first. <tool_call> is treated as an implicit
    end of reasoning, matching the approach in KimiK2ReasoningParser.
    """

    def __init__(self, tokenizer: "TokenizerLike", *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)

        chat_kwargs = kwargs.get("chat_template_kwargs", {}) or {}
        # Qwen3 defaults to thinking enabled; only treat output as
        # pure content when the user explicitly disables it.
        effort = chat_kwargs.get("reasoning_effort")
        self.thinking_enabled = (
            chat_kwargs.get("enable_thinking", True) is not False and effort != "none"
        )

        self._tool_call_tag = "<tool_call>"
        self._tool_call_token_id = self.vocab.get(self._tool_call_tag)
        self._tool_call_end_tag = "</tool_call>"
        self._tool_call_end_token_id = self.vocab.get(self._tool_call_end_tag)

        special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
        self._end_is_special = self.end_token_id in special_ids
        self._boundary_is_special = bool(
            self._end_is_special
            or (
                self._tool_call_token_id is not None
                and self._tool_call_token_id in special_ids
            )
        )

    def prepare_first_output_text(self, text: str, token_ids: Sequence[int]) -> str:
        # Qwen4's template has already closed thinking. Its tokenizer keeps
        # special tokens for tool parsing, so a second structural end may
        # otherwise become visible. Ordinary tokens spelling the tag are text.
        if (
            not self.thinking_enabled
            and self._end_is_special
            and len(token_ids) > 0
            and token_ids[0] == self.end_token_id
        ):
            return text.removeprefix(self.end_token)
        return text

    def adjust_request(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> "ChatCompletionRequest | ResponsesRequest":
        """Preserve </think>/<tool_call> when marked special (e.g. Qwen4)."""
        if self._boundary_is_special:
            if hasattr(request, "skip_special_tokens"):
                request.skip_special_tokens = False
            if hasattr(request, "spaces_between_special_tokens"):
                request.spaces_between_special_tokens = False
        return request

    @property
    def start_token(self) -> str:
        """The token that starts reasoning content."""
        return "<think>"

    @property
    def end_token(self) -> str:
        """The token that ends reasoning content."""
        return "</think>"

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        if not self.thinking_enabled:
            return True
        start_token_id = self.start_token_id
        end_token_id = self.end_token_id
        tool_call_token_id = self._tool_call_token_id
        tool_call_end_token_id = self._tool_call_end_token_id

        for i in range(len(input_ids) - 1, -1, -1):
            token_id = input_ids[i]
            if token_id == start_token_id:
                # Found <think> before </think> or <tool_call>
                return False
            if token_id == end_token_id:
                return True
            if tool_call_token_id is not None and token_id == tool_call_token_id:
                # Only treat as implicit reasoning end if this <tool_call>
                # is NOT followed by </tool_call>.  Paired occurrences are
                # template examples in the prompt, not model output.
                if tool_call_end_token_id is not None and any(
                    input_ids[j] == tool_call_end_token_id
                    for j in range(i + 1, len(input_ids))
                ):
                    continue
                return True
        return False

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        if super().is_reasoning_end_streaming(input_ids, delta_ids):
            return True
        if self._tool_call_token_id is not None:
            return self._tool_call_token_id in delta_ids
        return False

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """
        Extract content token ids from the input_ids.
        """
        result = super().extract_content_ids(input_ids)
        if result:
            return result
        # Fall back only when no explicit </think> end token exists: content
        # starts at the FIRST <tool_call> (implicit reasoning end) so parallel
        # tool calls before the last <tool_call> are never dropped.
        if (
            self.end_token_id not in input_ids
            and self._tool_call_token_id is not None
            and self._tool_call_token_id in input_ids
        ):
            tool_call_index = input_ids.index(self._tool_call_token_id)
            return input_ids[tool_call_index:]
        return []

    strip_post_reasoning_newlines: int = 2

    @staticmethod
    def _strip_post_end_newlines(text: str, limit: int = 2) -> tuple[str, int]:
        removed = 0
        while removed < limit and text.startswith("\n"):
            text = text[1:]
            removed += 1
        return text, removed

    def extract_reasoning(
        self, model_output: str, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> tuple[str | None, str | None]:
        """
        Extract reasoning content from the model output.

        The <think> token is placed in the prompt by the chat template,
        so typically only </think> appears in the generated output.
        If <think> is present (e.g. from a different template), it is
        stripped before extraction.

        When thinking is explicitly disabled and no </think> appears,
        returns (None, model_output) — all output is content.
        Otherwise (thinking enabled, default), a missing </think> means
        the output was truncated and everything is reasoning:
        returns (model_output, None).

        Returns:
            tuple[Optional[str], Optional[str]]: reasoning content and content
        """

        # Only strip a leading <think> tag. Partitioning anywhere in the text
        # would wipe out normal answers that mention "<think>" literally after
        # </think> (or when thinking is disabled).
        stripped = model_output.lstrip()
        has_leading_start = stripped.startswith(self.start_token)

        if not self.thinking_enabled:
            # Thinking explicitly disabled: only split if the output genuinely
            # starts with an explicit <think>...</think> block; otherwise keep
            # the entire output verbatim as content.
            if has_leading_start:
                after_start = stripped[len(self.start_token) :]
                if self.end_token in after_start:
                    reasoning, _, content = after_start.partition(self.end_token)
                    content, _ = self._strip_post_end_newlines(
                        content, self.strip_post_reasoning_newlines
                    )
                    return reasoning, content or None
            return None, model_output

        if has_leading_start:
            model_output = stripped[len(self.start_token) :]

        if self.end_token in model_output:
            reasoning, _, content = model_output.partition(self.end_token)
            content, _ = self._strip_post_end_newlines(
                content, self.strip_post_reasoning_newlines
            )
            return reasoning, content or None

        # No </think> — check for implicit reasoning end via <tool_call>.
        tool_call_index = model_output.find(self._tool_call_tag)
        if tool_call_index != -1:
            reasoning = model_output[:tool_call_index]
            tool_choice = getattr(request, "tool_choice", None)
            has_tools = bool(getattr(request, "tools", None))
            has_structured_json = (
                getattr(request, "response_format", None) is not None
                and (not has_tools or tool_choice == "none")
            ) or tool_choice not in (None, "auto", "none")
            if has_structured_json:
                content = model_output[
                    tool_call_index + len(self._tool_call_tag) :
                ].lstrip()
                if content.endswith(self._tool_call_end_tag):
                    content = content[: -len(self._tool_call_end_tag)].rstrip()
            else:
                content = model_output[tool_call_index:]
            return reasoning or None, content or None
        # Thinking enabled but no </think>: output was truncated.
        # Everything generated so far is reasoning.
        return model_output, None

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        """
        Extract reasoning content from a streaming delta.

        Since <think> is placed in the prompt by the chat template, all
        generated tokens before </think> are reasoning and tokens after
        are content.

        NOTE: When thinking is disabled, no think tokens appear in the
        generated output. The serving layer detects this via
        prompt_is_reasoning_end and routes deltas as content without
        calling this method.
        """
        if not self.thinking_enabled:
            return DeltaMessage(content=delta_text) if delta_text else None

        # If reasoning has already ended in previous_token_ids, route the entire
        # delta as content without re-splitting on literal </think> or subsequent
        # <tool_call> blocks.
        if self.end_token_id in previous_token_ids or (
            self._tool_call_token_id is not None
            and self._tool_call_token_id in previous_token_ids
        ):
            return DeltaMessage(content=delta_text) if delta_text else None

        # Strip a leading <think> from the very first delta if present (old
        # template / edge case where the model generates <think> itself). Never
        # strip a literal <think> that appears mid-reasoning or mid-answer.
        if self.start_token_id in delta_token_ids and not previous_text.strip():
            stripped_delta = delta_text.lstrip()
            if stripped_delta.startswith(self.start_token):
                delta_text = stripped_delta[len(self.start_token) :]

        if self.end_token_id in delta_token_ids:
            # End token in this delta: split reasoning from content.
            end_index = delta_text.find(self.end_token)
            if end_index >= 0:
                reasoning = delta_text[:end_index]
                content = delta_text[end_index + len(self.end_token) :]
                content, removed = self._strip_post_end_newlines(
                    content, self.strip_post_reasoning_newlines
                )
                self._remaining_post_end_newlines = (
                    0 if content else self.strip_post_reasoning_newlines - removed
                )
                if not reasoning and not content:
                    return None
                return DeltaMessage(
                    reasoning=reasoning if reasoning else None,
                    content=content if content else None,
                )
            # end_token_id in IDs but not in text (already stripped)
            return None

        # Implicit reasoning end via <tool_call>.
        if (
            self._tool_call_token_id is not None
            and self._tool_call_token_id in delta_token_ids
        ):
            tool_index = delta_text.find(self._tool_call_tag)
            if tool_index >= 0:
                reasoning = delta_text[:tool_index]
                content = delta_text[tool_index:]
                return DeltaMessage(
                    reasoning=reasoning if reasoning else None,
                    content=content if content else None,
                )

        # No end token in this delta.
        if not delta_text:
            # Nothing left after stripping start token.
            return None
        elif self.end_token_id in previous_token_ids:
            # End token already passed: everything is content now.
            return DeltaMessage(content=delta_text)
        elif (
            self._tool_call_token_id is not None
            and self._tool_call_token_id in previous_token_ids
        ):
            return DeltaMessage(content=delta_text)
        else:
            # No end token yet: still in reasoning phase.
            return DeltaMessage(reasoning=delta_text)

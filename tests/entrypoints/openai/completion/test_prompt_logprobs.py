# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Echoed prompt logprobs of a completion aborted mid-prefill.

A request aborted while its prompt is still being processed carries logprobs
for the prompt tokens the engine reached, or none at all, so the list is
shorter than ``prompt_token_ids``. ``echo=True`` prepends it to the output
logprobs and the builder indexes one entry per token, so the missing prompt
positions have to be padded with None (upstream vLLM #68605): otherwise the
rows no longer line up with the tokens and every position comes back without
a probability.
"""

import asyncio
import json

import pytest

from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata
from vllm.inputs import tokens_input
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput

PROMPT_IDS = [9, 1, 2, 3]

# One prompt logprob row per prompt position, keyed by the token id it belongs
# to. Position 0 has no row, as the engine never scores the first prompt token.
ROWS = {
    i: {PROMPT_IDS[i]: Logprob(logprob=-1.0, rank=1, decoded_token=None)}
    for i in range(4)
}

# Only the prompt token the engine reached keeps its logprob; the positions it
# never got to are None, one per prompt token.
CASES = [
    pytest.param([None], [None] * 4, id="first-row-only"),
    pytest.param([None, ROWS[1]], [None, -1.0, None, None], id="stopped-at-second"),
    pytest.param(None, [None] * 4, id="no-prompt-logprobs"),
]


def _aborted_output(prompt_logprobs) -> RequestOutput:
    """A request aborted mid-prefill: prompt logprobs cover only the prompt
    tokens that were processed, and nothing was generated."""
    return RequestOutput(
        request_id="r",
        prompt="Hi",
        prompt_token_ids=PROMPT_IDS,
        prompt_logprobs=prompt_logprobs,
        outputs=[
            CompletionOutput(
                index=0,
                text="",
                token_ids=[],
                cumulative_logprob=None,
                logprobs=[],
                finish_reason="abort",
            )
        ],
        finished=True,
    )


def _echo_request(stream: bool, max_tokens: int = 8) -> CompletionRequest:
    return CompletionRequest(
        model="m",
        prompt=PROMPT_IDS,
        max_tokens=max_tokens,
        logprobs=0,
        echo=True,
        stream=stream,
        return_tokens_as_token_ids=True,
    )


def _serving() -> OpenAIServingCompletion:
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.enable_prompt_tokens_details = False
    serving.enable_force_include_usage = False
    serving.enable_log_outputs = False
    serving.system_fingerprint = None
    serving.return_tokens_as_token_ids = False
    return serving


def _stream_choices(serving, request, prompt_logprobs):
    async def results():
        yield 0, _aborted_output(prompt_logprobs)

    async def collect():
        lines = []
        async for line in serving.completion_stream_generator(
            request,
            [tokens_input(PROMPT_IDS, prompt="Hi")],
            results(),
            "r",
            0,
            "m",
            num_prompts=1,
            tokenizer=None,
            request_metadata=RequestResponseMetadata(request_id="r"),
        ):
            lines.append(line)
        return lines

    choices = []
    for line in asyncio.run(collect()):
        data = line.removeprefix("data: ").strip()
        assert '"error"' not in data
        if data == "[DONE]":
            continue
        choices += json.loads(data)["choices"]
    return choices


@pytest.mark.parametrize("max_tokens", [0, 8])
@pytest.mark.parametrize("prompt_logprobs,expected", CASES)
def test_echo_logprobs_of_request_aborted_mid_prefill(
    prompt_logprobs, expected, max_tokens
):
    response = _serving().request_output_to_completion_response(
        [_aborted_output(prompt_logprobs)],
        _echo_request(stream=False, max_tokens=max_tokens),
        "r",
        0,
        "m",
        None,
        RequestResponseMetadata(request_id="r"),
    )

    choice = response.choices[0]
    assert choice.finish_reason == "abort"
    assert choice.logprobs is not None
    # One entry per prompt token, so clients can index by prompt position
    assert len(choice.logprobs.tokens) == len(PROMPT_IDS)
    assert choice.logprobs.token_logprobs == expected


@pytest.mark.parametrize("max_tokens", [0, 8])
@pytest.mark.parametrize("prompt_logprobs,expected", CASES)
def test_stream_echo_logprobs_of_request_aborted_mid_prefill(
    prompt_logprobs, expected, max_tokens
):
    token_logprobs = [
        prob
        for choice in _stream_choices(
            _serving(),
            _echo_request(stream=True, max_tokens=max_tokens),
            prompt_logprobs,
        )
        if choice["logprobs"] is not None
        for prob in choice["logprobs"]["token_logprobs"]
    ]

    assert len(token_logprobs) == len(PROMPT_IDS)
    assert token_logprobs == expected


@pytest.mark.parametrize("max_tokens", [0, 8])
def test_stream_echo_without_logprobs_skips_prompt_padding(monkeypatch, max_tokens):
    def pad(*args):
        raise AssertionError("prompt logprobs padded without logprobs requested")

    monkeypatch.setattr(
        "vllm.entrypoints.openai.completion.serving._padded_prompt_logprobs", pad
    )
    request = _echo_request(stream=True, max_tokens=max_tokens)
    request.logprobs = None

    choices = _stream_choices(_serving(), request, None)
    assert choices
    assert all(c["logprobs"] is None for c in choices)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`top_logprobs` of `/v1/completions` are keyed by the decoded token string.

Candidates that decode to the same string share one entry: the byte fragments
of a multi-byte character (Thai, CJK or emoji text) all decode to "". The
entry has to carry the highest logprob of the candidates that share the
string, otherwise a less likely candidate overwrites the sampled token's own
entry (upstream vLLM #65741).
"""

from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.logprobs import Logprob


def _completion() -> OpenAIServingCompletion:
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.return_tokens_as_token_ids = False
    return serving


# As the engine orders a row: the sampled token first, then the ranks. 8158 is
# a leading byte fragment of U+0E58, 3023 and 378 are other fragments, so all
# three decode to "" while the sampled 3023 only holds rank 2.
FRAGMENTS = {
    3023: Logprob(logprob=-1.5, rank=2, decoded_token=""),
    8158: Logprob(logprob=-0.5, rank=1, decoded_token=""),
    378: Logprob(logprob=-14.0, rank=3, decoded_token=""),
}


def test_top_logprobs_keep_highest_entry_on_string_collision():
    out = _completion()._create_completion_logprobs(
        token_ids=[3023],
        top_logprobs=[FRAGMENTS],
        num_output_top_logprobs=2,
        tokenizer=None,
    )

    assert out.tokens == [""]
    assert out.token_logprobs == [-1.5]
    # The "" entry holds the highest of the three fragments, not the last
    assert out.top_logprobs == [{"": -0.5}]


def test_top_logprobs_return_top_k_plus_one_distinct_entries():
    row = {
        3023: Logprob(logprob=-1.5, rank=2, decoded_token="a"),
        8158: Logprob(logprob=-0.5, rank=1, decoded_token="b"),
        378: Logprob(logprob=-14.0, rank=3, decoded_token="c"),
    }

    top = (
        _completion()
        ._create_completion_logprobs(
            token_ids=[3023],
            top_logprobs=[row],
            num_output_top_logprobs=1,
            tokenizer=None,
        )
        .top_logprobs
    )
    assert top == [{"a": -1.5, "b": -0.5}]

    top = (
        _completion()
        ._create_completion_logprobs(
            token_ids=[3023],
            top_logprobs=[row],
            num_output_top_logprobs=2,
            tokenizer=None,
        )
        .top_logprobs
    )
    assert top == [{"a": -1.5, "b": -0.5, "c": -14.0}]

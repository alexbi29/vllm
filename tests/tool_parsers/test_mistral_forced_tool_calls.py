# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A forced `tool_choice` leaves no way around the tool call, in Chat and Responses."""

import json
from pathlib import Path

import mistral_common
import pytest
from transformers.tokenization_mistral_common import MistralCommonBackend

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.parser.mistral import MistralParser
from vllm.tokenizers.mistral import MistralTokenizer

SPECIAL = [
    *("<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]"),
    *("[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]"),
    *("[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]", "[PREFIX]", "[MIDDLE]"),
    *("[SUFFIX]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]"),
    *("[AUDIO]", "[BEGIN_AUDIO]", "[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]"),
]
PARAMETERS = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
NAMES = ["get_weather", "get_time"]
CHAT_TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": PARAMETERS}}
    for name in NAMES
]
RESPONSES_TOOLS = [
    {"type": "function", "name": name, "parameters": PARAMETERS} for name in NAMES
]


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory) -> MistralTokenizer:
    """A v13 tokenizer with thinking tokens, made from the one in mistral-common."""
    data = Path(mistral_common.__file__).parent / "data" / "tekken_240911.json"
    tekken = json.loads(data.read_text())
    tekken["config"]["version"] = "v13"
    tekken["special_tokens"] = [
        {"rank": rank, "token_str": token, "is_control": True}
        for rank, token in enumerate(SPECIAL)
    ]
    path = tmp_path_factory.mktemp("tokenizer")
    (path / "tekken.json").write_text(json.dumps(tekken))
    return MistralTokenizer(MistralCommonBackend.from_pretrained(str(path)))


def _chat(tokenizer, tool_choice, **kwargs) -> ChatCompletionRequest:
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "Hello"}],
        tools=CHAT_TOOLS,
        tool_choice=tool_choice,
        **kwargs,
    )
    adjusted = MistralParser(tokenizer, request.tools).adjust_request(request)
    assert isinstance(adjusted, ChatCompletionRequest)
    return adjusted


def _responses(tokenizer, tool_choice, **kwargs) -> ResponsesRequest:
    request = ResponsesRequest(
        model="m",
        input="Hello",
        tools=RESPONSES_TOOLS,
        tool_choice=tool_choice,
        **kwargs,
    )
    adjusted = MistralParser(tokenizer, request.tools).adjust_request(request)
    assert isinstance(adjusted, ResponsesRequest)
    return adjusted


def _grammar(request) -> str:
    if isinstance(request, ResponsesRequest):
        structured_outputs = request.extract_structured_outputs()
    else:
        structured_outputs = request.structured_outputs
    assert request._grammar_from_parser
    return structured_outputs.grammar


def _accepts(tokenizer, grammar: str, *parts: str) -> bool:
    """Whether the output made of `parts` (special tokens or text) is complete."""
    import llguidance

    matcher = llguidance.LLMatcher(
        tokenizer.llg_tokenizer, llguidance.LLMatcher.grammar_from_lark(grammar)
    )
    assert not matcher.is_error(), matcher.get_error()
    tekken = tokenizer.tokenizer
    for part in parts:
        ids = (
            [tekken.get_special_token(part)]
            if part in SPECIAL
            else tekken.encode(part, bos=False, eos=False)
        )
        for token in ids:
            if not matcher.consume_token(token):
                return False
    return matcher.is_accepting()


THINK = ("[THINK]", "Which tool?", "[/THINK]")
CALL = ("[TOOL_CALLS]", "get_time", "[ARGS]", '{"city": "Oslo"}')
OTHER_CALL = ("[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": "Oslo"}')
CHOICES = {
    "chat required": (_chat, "required"),
    "chat named": (_chat, {"type": "function", "function": {"name": "get_time"}}),
    "responses required": (_responses, "required"),
    "responses named": (_responses, {"type": "function", "name": "get_time"}),
}


@pytest.mark.parametrize("name", CHOICES)
def test_forced_call_cannot_be_avoided(tokenizer, name):
    build, tool_choice = CHOICES[name]
    grammar = _grammar(build(tokenizer, tool_choice))
    assert _accepts(tokenizer, grammar, *THINK, *CALL)
    assert _accepts(tokenizer, grammar, *CALL)
    assert not _accepts(tokenizer, grammar, *THINK, "Hello! How can I help?")
    assert not _accepts(tokenizer, grammar, *THINK, "Hello!", *CALL)
    assert not _accepts(tokenizer, grammar, *THINK)
    assert _accepts(tokenizer, grammar, *THINK, *OTHER_CALL) == ("required" in name)


@pytest.mark.parametrize("build", [_chat, _responses])
def test_parallel_tool_calls(tokenizer, build):
    many = _grammar(build(tokenizer, "required"))
    one = _grammar(build(tokenizer, "required", parallel_tool_calls=False))
    assert _accepts(tokenizer, many, *THINK, *CALL, *OTHER_CALL)
    assert not _accepts(tokenizer, one, *THINK, *CALL, *OTHER_CALL)


def test_auto_still_allows_text_before_a_call(tokenizer):
    grammar = _grammar(_chat(tokenizer, "auto"))
    assert _accepts(tokenizer, grammar, *THINK, "Let me look.", *CALL)
    assert _accepts(tokenizer, grammar, *THINK, "Hello!")


def test_unforced_responses_requests_are_unchanged(tokenizer):
    request = _responses(tokenizer, "auto")
    assert not request._grammar_from_parser
    assert request.extract_structured_outputs() is None


def test_user_constraint_wins_over_the_forced_call(tokenizer):
    request = _responses(tokenizer, "required", structured_outputs={"regex": "a+"})
    assert request.extract_structured_outputs().regex == "a+"


def test_unknown_tool_is_rejected(tokenizer):
    with pytest.raises((VLLMValidationError, ValueError)):
        _responses(tokenizer, {"type": "function", "name": "missing"})


def test_required_without_function_tools_is_unchanged(tokenizer):
    request = ResponsesRequest(
        model="m",
        input="Hello",
        tools=[{"type": "web_search_preview"}],
        tool_choice="required",
    )
    request = MistralParser(tokenizer, request.tools).adjust_request(request)
    assert request.extract_structured_outputs() is None

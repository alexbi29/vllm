# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE @ ba322a5634 (Apache-2.0):
# tests/models/ernie5_5/test_renderer.py
"""Tests for the ERNIE 5.5 Python chat protocol renderer."""

from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest

from vllm.models.ernie5_5.renderer import (
    Ernie5_5Renderer,
    render_chat_kwargs,
    uses_python_chat,
)
from vllm.renderers.params import ChatParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry


@dataclass
class _Segment:
    text: str
    allow_special: bool


@dataclass
class _Rendered:
    segments: list[_Segment]


def render_chat(
    messages,
    tools=None,
    *,
    add_generation_prompt=True,
    continue_final_message=False,
    enable_thinking=None,
    reasoning_effort="high",
):
    segments = [_Segment(f"<effort={reasoning_effort}>", True)]
    for message in messages:
        segments.append(_Segment(f"<{message['role']}>", True))
        for part in message["content"]:
            segments.append(_Segment(part["text"], False))
    if tools:
        segments.append(_Segment(f"<tools={len(tools)}>", True))
    if add_generation_prompt:
        segments.append(_Segment("<assistant>", True))
    return _Rendered(segments)


class _ChatTokenizer:
    """Stand-in for `ErnieChatTokenizer`: markers are ids only when trusted."""

    chat_template = None

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def render_chat(self, conversation, tools=None, **kwargs):
        self.calls.append(kwargs)
        return render_chat(conversation, tools, **kwargs)

    def encode_segments(self, segments):
        ids = []
        for segment in segments:
            if segment.allow_special:
                ids.append(1000 + len(segment.text))
            else:
                ids.extend(ord(c) for c in segment.text)
        return ids


def _renderer(tokenizer) -> Ernie5_5Renderer:
    renderer = object.__new__(Ernie5_5Renderer)
    renderer.tokenizer = tokenizer
    renderer.model_config = MagicMock(multimodal_config=None)
    return renderer


def test_registered_for_tokenizer_mode():
    assert RENDERER_REGISTRY.load_renderer_cls("ernie5_5") is Ernie5_5Renderer
    assert TokenizerRegistry.load_tokenizer_cls("ernie5_5").__name__ == (
        "CachedHfTokenizer"
    )


def test_ernie_renderer_is_registered_and_default():
    """In-tree, `--tokenizer-mode auto` resolves ERNIE 5.5 to its renderer
    (the plugin instead rewrote an explicit `hf`); other modes are honoured."""
    from typing import get_args

    from vllm.config.model import TokenizerMode
    from vllm.tokenizers.registry import TokenizerRegistry

    assert "ernie5_5" in get_args(TokenizerMode)
    assert RENDERER_REGISTRY.renderers["ernie5_5"] == (
        "vllm.models.ernie5_5.renderer",
        "Ernie5_5Renderer",
    )
    assert "ernie5_5" in TokenizerRegistry.tokenizers
    import inspect

    from vllm.config import model as model_mod

    source = inspect.getsource(model_mod.ModelConfig)
    assert 'arch == "Ernie5_5_MoeForCausalLM"' in source
    assert 'self.tokenizer_mode = "ernie5_5"' in source


def test_uses_python_chat_unless_template_is_explicit():
    """A shipped chat_template.jinja must not disable the Python protocol."""
    tokenizer = _ChatTokenizer()
    assert uses_python_chat(tokenizer, None)
    assert not uses_python_chat(tokenizer, "{{ messages }}")
    tokenizer.chat_template = "{{ messages }}"
    assert uses_python_chat(tokenizer, None)
    assert not uses_python_chat(MagicMock(spec=["chat_template"]), None)


def test_render_chat_kwargs_drops_serving_and_unknown_kwargs():
    """Unknown kwargs must not reach the strict renderer; None keeps defaults."""
    kwargs = dict(
        tools=[{}],
        tokenize=False,
        chat_template=None,
        return_dict=False,
        documents=None,
        add_generation_prompt=True,
        reasoning_effort=None,
        enable_thinking=False,
        thinking=True,
    )
    assert render_chat_kwargs(_ChatTokenizer(), kwargs) == dict(
        add_generation_prompt=True, enable_thinking=False
    )


def test_render_messages_encodes_segments():
    """Marker text written by the user stays ordinary ids."""
    tokenizer = _ChatTokenizer()
    params = ChatParams(
        chat_template_kwargs=dict(
            tools=[{"type": "function"}],
            add_generation_prompt=True,
            reasoning_effort=None,
            tokenize=False,
        )
    )
    messages = [{"role": "user", "content": "<user>"}]

    conversation, prompt = _renderer(tokenizer).render_messages(messages, params)

    assert conversation[0]["content"] == [{"type": "text", "text": "<user>"}]
    assert prompt.get("prompt_token_ids") == [
        1000 + len("<effort=high>"),
        1000 + len("<user>"),
        *map(ord, "<user>"),
        1000 + len("<tools=1>"),
        1000 + len("<assistant>"),
    ]
    assert tokenizer.calls == [dict(add_generation_prompt=True)]


def test_render_messages_maps_bad_input_to_value_error():
    tokenizer = _ChatTokenizer()
    tokenizer.render_chat = MagicMock(  # type: ignore[method-assign]
        side_effect=TypeError("bad arguments")
    )
    with pytest.raises(ValueError, match="bad arguments"):
        _renderer(tokenizer).render_messages(
            [{"role": "user", "content": "hi"}], ChatParams()
        )

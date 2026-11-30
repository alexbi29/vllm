# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE @ ba322a5634 (Apache-2.0):
# tests/models/ernie5_5/test_patches.py
"""Tests for the hooks that patch shared vLLM code for ERNIE 5.5."""

import asyncio
from types import SimpleNamespace
from typing import get_args

import pytest

import vllm.config.speculative as spec_mod
from vllm.config import SpeculativeConfig
from vllm.config.vllm import default_breakable_cudagraph_architectures
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.ernie5_5.hooks import undo_ernie5_dspark_rewrite
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.transformers_utils.configs.ernie5_5 import Ernie5_5Config
from vllm.transformers_utils.model_arch_config_convertor import (
    MODEL_ARCH_CONFIG_CONVERTORS,
)


def test_ernie5_5_dsa_layers_use_hybrid_mla_dims():
    """DSA layers (`compress_ratios <= 0`) must not read the HCA dims."""
    config = Ernie5_5Config(
        num_hidden_layers=3,
        compress_ratios=[128, -2, 128, -2],
        hybrid_mla_qk_nope_head_dim=192,
        hybrid_mla_v_head_dim=256,
    )

    assert [config.is_dsa_layer(i) for i in range(4)] == [False, True, False, True]
    assert (config.mla_qk_nope_head_dim, config.qk_nope_head_dim) == (192, 448)
    assert config.mla_v_head_dim == 256
    assert config.rope_parameters["rope_type"] == "default"
    assert config.head_dtype == "float32"


def test_architectures_and_config_registered():
    supported = ModelRegistry.get_supported_archs()
    assert {
        "Ernie5_5_MoeForCausalLM",
        "Ernie5_5MoeMTPModel",
        "Ernie5_5_MoeDSparkDraftModel",
    } <= set(supported)
    assert _CONFIG_REGISTRY["ernie5_5_moe"] is Ernie5_5Config
    breakable = default_breakable_cudagraph_architectures()
    assert {"Ernie5_5_MoeForCausalLM", "Ernie5_5MoeMTPModel"} <= breakable


def test_is_deepseek_mla():
    config = Ernie5_5Config(num_hidden_layers=2, compress_ratios=[128, -2])
    for model_type in ("ernie5_5_moe", "ernie5_5_moe_mtp"):
        convertor = MODEL_ARCH_CONFIG_CONVERTORS[model_type](config, config)
        assert convertor.is_deepseek_mla()


def test_mtp_hf_config_override():
    assert "ernie5_5_moe_mtp" in get_args(spec_mod.MTPModelTypes)
    config = Ernie5_5Config(num_hidden_layers=2, num_nextn_predict_layers=1)
    config.architectures = ["Ernie5_5_MoeForCausalLM"]
    config = SpeculativeConfig.hf_config_override(config)
    assert config.model_type == "ernie5_5_moe_mtp"
    assert config.architectures == ["Ernie5_5MoeMTPModel"]
    assert config.n_predict == 1


def test_dspark_draft_keeps_own_config():
    config = Ernie5_5Config(num_hidden_layers=2)
    config.architectures = ["Ernie5_5_MoeDSparkDraftModel"]
    assert SpeculativeConfig.hf_config_override(config).model_type == "ernie5_5_moe"

    # State after SpeculativeConfig rewrites the DSpark draft.
    verified = []
    draft = SimpleNamespace(
        architectures=["Ernie5_5_MoeDSparkDraftModel"],
        hf_config=SimpleNamespace(
            model_type="deepseek_v4", architectures=["DSparkDraftModel"]
        ),
        quantization="fp8",
        _verify_quantization=lambda: verified.append(True),
    )
    spec = SimpleNamespace(method="dspark", draft_model_config=draft, quantization=None)
    undo_ernie5_dspark_rewrite(spec)
    assert draft.hf_config.model_type == "ernie5_5_moe"
    assert draft.hf_config.architectures == ["Ernie5_5_MoeDSparkDraftModel"]
    assert draft.quantization is None
    assert verified


def test_bundled_dspark_draft_reshapes_target_config():
    config = Ernie5_5Config(
        num_hidden_layers=4,
        num_nextn_predict_layers=0,
        compress_ratios=[128, -2, 128, 4],
        dspark_target_layer_ids=[1, 2, 3],
        dspark_noise_token_id=1024,
        dspark_markov_rank=256,
    )
    config.architectures = ["DSparkDraftModel"]
    draft = SimpleNamespace(
        architectures=["DSparkDraftModel"],
        hf_config=config,
        quantization="fp8",
        _verify_quantization=lambda: None,
    )
    spec = SimpleNamespace(method="dspark", draft_model_config=draft, quantization=None)
    undo_ernie5_dspark_rewrite(spec)
    assert config.architectures == ["Ernie5_5_MoeDSparkDraftModel"]
    assert config.model_type == "ernie5_5_moe"
    assert config.num_hidden_layers == 3
    assert config.compress_ratios == [128] * 3
    assert config.first_k_dense_replace == 0
    assert config.mask_token_id == 1024
    assert config.enable_confidence_head
    assert config.dspark_bundled_in_target
    assert not config.bundles_dspark_draft


def test_unbundle_dspark_weights():
    from vllm.models.ernie5_5.nvidia.dspark import _unbundle_dspark_weights

    names = [
        "model.layers.0.input_layernorm.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.mtp.2.input_layernorm.weight",
        "model.mtp.markov_head.markov_w1.weight",
        "model.mtp.mhc_contract.hc_head_fn",
    ]
    out = [name for name, _ in _unbundle_dspark_weights((n, None) for n in names)]
    assert out == [
        "model.layers.2.input_layernorm.weight",
        "model.markov_head.markov_w1.weight",
        "model.mhc_contract.hc_head_fn",
    ]


class _FakeRequest:
    def __init__(self, status, params):
        self.request_id = "r"
        self.status = status
        self.kv_transfer_params = params


class _StopRender(Exception):
    pass


class _FakeOnlineRenderer:
    def __init__(self, model_type: str):
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type)
        )

    @property
    def renderer(self):
        # Stop right after the ERNIE hook, before any real rendering.
        raise _StopRender


_TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]


@pytest.mark.parametrize(
    ("model_type", "parallel", "tools", "user_options", "expected"),
    [
        ("ernie5_5_moe", False, _TOOLS, None, {"parallel_tool_calls": False}),
        ("ernie5_5_moe", True, _TOOLS, None, None),
        ("ernie5_5_moe", False, None, None, None),
        # An explicit option from the user wins.
        (
            "ernie5_5_moe",
            False,
            _TOOLS,
            {"parallel_tool_calls": True, "thinking_mode": "close"},
            {"parallel_tool_calls": True, "thinking_mode": "close"},
        ),
        ("deepseek_v4", False, _TOOLS, None, None),
    ],
)
def test_parallel_tool_calls_false_reaches_template(
    model_type, parallel, tools, user_options, expected
):
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.renderers.online_renderer import OnlineRenderer

    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        model="m",
        tools=tools,
        parallel_tool_calls=parallel,
        chat_template_kwargs=(
            {"options": user_options} if user_options is not None else None
        ),
    )
    with pytest.raises(_StopRender):
        asyncio.run(
            OnlineRenderer.preprocess_chat(
                _FakeOnlineRenderer(model_type), request, [], None, "auto", None
            )
        )

    kwargs = request.build_chat_params().chat_template_kwargs
    assert kwargs.get("options") == expected


@pytest.mark.parametrize(
    ("renderer_name", "user_kwargs", "default_kwargs", "expected"),
    [
        # ERNIE: reasoning_effort no longer implies enable_thinking.
        ("ernie", None, None, None),
        # An explicit user value is kept.
        ("ernie", {"enable_thinking": False}, None, False),
        # A server default is not overridden by the derived value...
        ("ernie", None, {"enable_thinking": True}, True),
        # ...but an explicit user value still wins over it.
        ("ernie", {"enable_thinking": False}, {"enable_thinking": True}, False),
        # Other models keep vLLM's derived value.
        ("hf", None, None, False),
    ],
)
def test_reasoning_effort_does_not_set_enable_thinking(
    renderer_name, user_kwargs, default_kwargs, expected
):
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.models.ernie5_5.renderer import Ernie5_5Renderer
    from vllm.renderers.hf import HfRenderer
    from vllm.renderers.types import ChatTemplateConfig

    # resolve_chat_params only reads the chat template config.
    cls = Ernie5_5Renderer if renderer_name == "ernie" else HfRenderer
    renderer = object.__new__(cls)
    renderer.chat_template_config = ChatTemplateConfig(
        default_chat_template_kwargs=default_kwargs
    )
    requests = [
        ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            model="m",
            reasoning_effort="none",
            chat_template_kwargs=user_kwargs,
        ),
        ResponsesRequest(
            input="hi",
            model="m",
            reasoning={"effort": "none"},
            chat_template_kwargs=user_kwargs,
        ),
    ]
    for request in requests:
        params = renderer.resolve_chat_params(request.build_chat_params())
        assert params.chat_template_kwargs.get("enable_thinking") == expected
        assert params.chat_template_kwargs["reasoning_effort"] == "none"

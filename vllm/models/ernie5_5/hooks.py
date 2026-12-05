# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE @ ba322a5634 (Apache-2.0):
# src/vllm_ernie/models/ernie5_5/patches.py
"""ERNIE 5.5 hooks called from shared vLLM code.

The plugin monkey-patched these into vLLM; in-tree, the shared code calls them
directly. Kept import-light (no torch, no model code): request paths import it.
"""

import dataclasses
from typing import Any

ERNIE5_MODEL_TYPE = "ernie5_5_moe"
ERNIE5_MTP_MODEL_TYPE = "ernie5_5_moe_mtp"
ERNIE5_ARCH = "Ernie5_5_MoeForCausalLM"
ERNIE5_MTP_ARCH = "Ernie5_5MoeMTPModel"
ERNIE5_DSPARK_ARCH = "Ernie5_5_MoeDSparkDraftModel"
ERNIE5_TOKENIZER_MODE = "ernie5_5"  # unref: ignore[unused-variable]
ERNIE5_BREAKABLE_CUDAGRAPH_ARCHITECTURES = (  # unref: ignore[unused-variable]
    ERNIE5_MTP_ARCH,
    ERNIE5_ARCH,
)

# Set once this process loads the ERNIE 5.5 renderer. Request-level hooks such
# as build_chat_params see no model config, so they read this instead.
_serving_ernie5 = False


def mark_serving_ernie5() -> None:
    global _serving_ernie5
    _serving_ernie5 = True


def is_serving_ernie5() -> bool:  # unref: ignore[unused-function]
    return _serving_ernie5


def is_ernie5_deepseek_mla(hf_text_config: Any) -> bool:
    """ERNIE 5.5's hybrid HCA/DSA attention is DeepSeek-style MLA."""
    if hasattr(hf_text_config, "compress_ratios"):
        return getattr(hf_text_config, "head_dim", None) is not None
    return getattr(hf_text_config, "kv_lora_rank", None) is not None


def ernie5_hf_config_override(hf_config: Any) -> Any:
    """Draft (MTP) view of an ERNIE 5.5 target config, as for DeepSeek MTP."""
    if (
        getattr(hf_config, "model_type", None) == ERNIE5_MODEL_TYPE
        and hf_config.architectures[0] != ERNIE5_DSPARK_ARCH
    ):
        hf_config.model_type = ERNIE5_MTP_MODEL_TYPE
        n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
        hf_config.update({"n_predict": n_predict, "architectures": [ERNIE5_MTP_ARCH]})
    return hf_config


def undo_ernie5_dspark_rewrite(spec_config: Any) -> None:
    """Restore the ERNIE DSpark draft config that the generic DSpark setup
    rewrote to `DSparkDraftModel` (and to the target's quantization)."""
    from vllm.transformers_utils.configs.ernie5_5 import Ernie5_5Config

    draft = spec_config.draft_model_config
    hf_config = draft.hf_config
    if spec_config.method != "dspark" or hf_config.architectures != [
        "DSparkDraftModel"
    ]:
        return
    if ERNIE5_DSPARK_ARCH not in draft.architectures:
        # Without a draft path the draft config is the target's.
        if not (
            isinstance(hf_config, Ernie5_5Config) and hf_config.bundles_dspark_draft
        ):
            return
        hf_config.to_bundled_dspark_draft()
    hf_config.model_type = ERNIE5_MODEL_TYPE
    hf_config.architectures = [ERNIE5_DSPARK_ARCH]
    draft.quantization = spec_config.quantization
    draft._verify_quantization()


def default_bundled_dspark_tokens(spec_config: Any) -> None:
    """Without a draft path, take the DSpark block size from the target."""
    target = spec_config.target_model_config
    hf_config = getattr(target, "hf_config", None)
    if (
        spec_config.method == "dspark"
        and spec_config.model is None
        and spec_config.num_speculative_tokens is None
        # ERNIE targets only: this runs for every speculative config.
        and getattr(hf_config, "model_type", None) == ERNIE5_MODEL_TYPE
        and getattr(hf_config, "bundles_dspark_draft", False) is True
    ):
        spec_config.num_speculative_tokens = target.hf_config.dspark_block_size


def with_parallel_tool_calls_option(request: Any) -> None:
    """Pass `parallel_tool_calls=false` to the chat template as an option.

    The ERNIE template reads `options.parallel_tool_calls` and announces
    parallel calls unless it is false; `ChatParams` has no such field.
    """
    if not getattr(request, "tools", None):
        return
    if getattr(request, "parallel_tool_calls", True) is not False:
        return
    kwargs = dict(request.chat_template_kwargs or {})
    options = dict(kwargs.get("options") or {})
    options.setdefault("parallel_tool_calls", False)
    kwargs["options"] = options
    request.chat_template_kwargs = kwargs


def without_injected_enable_thinking(params: Any, user_kwargs: dict | None) -> Any:
    """Drop a derived `enable_thinking` unless the user set it.

    vLLM derives `enable_thinking = reasoning_effort != "none"` for templates
    that need an explicit opt-in. ERNIE 5.5 thinks by default and renders
    `reasoning_effort` itself, so the derived value would turn `"none"`
    into thinking off and override `--default-chat-template-kwargs`.
    """
    template_kwargs = params.chat_template_kwargs
    if (
        not _serving_ernie5
        or "enable_thinking" not in template_kwargs
        or "enable_thinking" in (user_kwargs or {})
    ):
        return params
    return dataclasses.replace(
        params,
        chat_template_kwargs={
            k: v for k, v in template_kwargs.items() if k != "enable_thinking"
        },
    )

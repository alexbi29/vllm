# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends import flash_attn
from vllm.v1.kv_cache_interface import AttentionSpec, is_quantized_kv_cache


def _impl(**overrides):
    impl = object.__new__(flash_attn.FlashAttentionImpl)
    values = {
        "vllm_flash_attn_version": 2,
        "attn_type": AttentionType.DECODER,
        "head_size": 128,
        "alibi_slopes": None,
        "logits_soft_cap": 0,
        "sinks": None,
        "kv_cache_dtype": "auto",
        "num_heads": 32,
        "num_kv_heads": 2,
        "num_queries_per_kv": 16,
    }
    values.update(overrides)
    for name, value in values.items():
        setattr(impl, name, value)
    impl._can_use_sm120_swa_splitkv = (
        impl.vllm_flash_attn_version == 2
        and impl.attn_type == AttentionType.DECODER
        and impl.head_size == 128
        and impl.alibi_slopes is None
        and not impl.logits_soft_cap
        and impl.sinks is None
        and not is_quantized_kv_cache(impl.kv_cache_dtype)
        and impl.num_heads % impl.num_kv_heads == 0
        and impl.num_queries_per_kv in (4, 8, 16, 32)
    )
    return impl


def _config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=15, max_num_new_slots_for_drafting=0
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )


def _spec():
    return AttentionSpec(
        block_size=64,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
    )


def _probe(monkeypatch, impls):
    monkeypatch.setattr(flash_attn.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        flash_attn.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    monkeypatch.setattr(
        flash_attn.FlashAttentionMetadataBuilder,
        "_cudagraph_support",
        AttentionCGSupport.UNIFORM_BATCH,
    )
    monkeypatch.setattr(
        flash_attn,
        "get_layers_from_vllm_config",
        lambda _config, _type, _names=None: {
            str(index): SimpleNamespace(impl=impl) for index, impl in enumerate(impls)
        },
    )
    return flash_attn.FlashAttentionMetadataBuilder.get_varlen_cudagraph_max_query_len(
        _config(), _spec()
    )


@pytest.mark.parametrize("ratio", [4, 8, 16, 32])
def test_eligible_sm120_splitkv_bound(monkeypatch, ratio):
    assert (
        _probe(
            monkeypatch,
            [_impl(num_heads=ratio * 2, num_queries_per_kv=ratio)],
        )
        == 16
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_heads": 4, "num_queries_per_kv": 2},
        {"logits_soft_cap": 30},
        {"sinks": object()},
        {"alibi_slopes": [0.1] * 32},
        {"vllm_flash_attn_version": 3},
    ],
)
def test_ineligible_sm120_splitkv_bound(monkeypatch, overrides):
    assert _probe(monkeypatch, [_impl(**overrides)]) is None


def test_all_matching_layers_must_be_eligible(monkeypatch):
    assert _probe(monkeypatch, [_impl(), _impl(logits_soft_cap=30)]) is None


def test_no_registered_layers_does_not_advertise_support(monkeypatch):
    assert _probe(monkeypatch, []) is None

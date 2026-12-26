# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends import flash_attn
from vllm.v1.kv_cache_interface import AttentionSpec, is_quantized_kv_cache
from vllm.v1.worker.gpu import attn_utils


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


def _spec(block_size=64):
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
    )


def _probe(monkeypatch, impls, block_size=64, draft_indices=()):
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
            str(index): SimpleNamespace(
                impl=impl, is_draft_layer=index in draft_indices
            )
            for index, impl in enumerate(impls)
        },
    )
    return flash_attn.FlashAttentionMetadataBuilder.get_varlen_cudagraph_max_query_len(
        _config(), _spec(block_size)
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


def test_draft_layers_are_excluded(monkeypatch):
    eligible = _impl()
    ineligible = _impl(logits_soft_cap=30)
    assert _probe(monkeypatch, [eligible, ineligible], draft_indices={1}) == 16
    assert _probe(monkeypatch, [ineligible, eligible], draft_indices={1}) is None
    assert _probe(monkeypatch, [ineligible], draft_indices={0}) is None


def test_non_power_of_two_page_is_rejected(monkeypatch):
    assert _probe(monkeypatch, [_impl()], block_size=48) is None


def test_power_of_two_page_is_allowed(monkeypatch):
    assert _probe(monkeypatch, [_impl()], block_size=16) == 16


def test_unsupported_backend_uses_effective_builder_spec(monkeypatch):
    seen = {}

    class Builder:
        kv_cache_spec = _spec(block_size=16)

        def get_cudagraph_support(self, _config, _spec):
            return AttentionCGSupport.UNIFORM_BATCH

        def get_varlen_cudagraph_max_query_len(self, _config, spec):
            seen["block_size"] = spec.block_size
            return 16

    group = SimpleNamespace(
        kv_cache_spec=_spec(block_size=48),
        layer_names=["target"],
        backend=SimpleNamespace(__name__="TestBackend"),
        get_metadata_builder=lambda _index: Builder(),
    )
    monkeypatch.setattr(
        attn_utils, "groups_with_metadata_builders", lambda groups: groups
    )
    result = attn_utils.get_varlen_cudagraph_unsupported_backend(
        [[group]], _config(), 16
    )
    assert result is None
    assert seen["block_size"] == 16


def test_no_registered_layers_does_not_advertise_support(monkeypatch):
    assert _probe(monkeypatch, []) is None

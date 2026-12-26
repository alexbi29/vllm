# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the narrowly scoped NVFP4 context-K/V scale candidate."""

from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.models import qwen3_dflash
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3Model,
    _is_nvfp4_context_kv_ratio_case,
    _load_context_kv_rows,
)
from vllm.models.common.ops import draft_context_kv


def _ratio_model(num_layers: int = 2, kv_size: int = 4, k_groups: int = 2):
    total_out = num_layers * 2 * kv_size
    proj = nn.Module()
    proj.weight = nn.Parameter(
        torch.zeros((total_out, k_groups * 8), dtype=torch.uint8),
        requires_grad=False,
    )
    proj.weight_scale = nn.Parameter(
        torch.zeros((total_out, k_groups), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    proj.weight_scale_2 = nn.Parameter(
        torch.zeros((1,), dtype=torch.float32), requires_grad=False
    )
    proj.input_scale = nn.Parameter(
        torch.zeros((1,), dtype=torch.float32), requires_grad=False
    )
    proj.weight.weight_loader = _load_context_kv_rows
    proj.weight_scale.weight_loader = _load_context_kv_rows

    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                kv_size=kv_size,
                qkv_proj=SimpleNamespace(tp_rank=0, num_kv_head_replicas=1),
            )
        )
        for _ in range(num_layers)
    ]
    model = SimpleNamespace(
        hf_to_vllm_mapper=DFlashQwen3Model.hf_to_vllm_mapper,
        layers=layers,
        _context_kv_proj=proj,
        _context_kv_is_nvfp4=True,
        _context_kv_use_ratios=True,
        _context_kv_ratios=None,
        _context_kv_ws2={},
        _context_kv_block_scale_shards=set(),
        _context_kv_input_scale=None,
        _context_kv_offsets=[i * 2 * kv_size for i in range(num_layers + 1)],
    )
    model._load_context_kv = MethodType(DFlashQwen3Model._load_context_kv, model)
    model._finalize_nvfp4_context_kv_ratios = MethodType(
        DFlashQwen3Model._finalize_nvfp4_context_kv_ratios, model
    )
    return model, proj, kv_size, k_groups


def _checkpoint(
    model,
    kv_size: int,
    k_groups: int,
    global_scales: dict[tuple[int, str], float],
):
    weights = []
    expected_weight = torch.zeros_like(model._context_kv_proj.weight)
    expected_scale = torch.zeros_like(model._context_kv_proj.weight_scale)
    for layer_idx in range(len(model.layers)):
        for shard_idx, shard_id in enumerate(("k", "v")):
            offset = model._context_kv_offsets[layer_idx] + shard_idx * kv_size
            packed = torch.full(
                (kv_size, k_groups * 8),
                fill_value=(layer_idx * 2 + shard_idx + 1) * 17,
                dtype=torch.uint8,
            )
            block = torch.full(
                (kv_size, k_groups),
                fill_value=0.5 + 0.125 * (layer_idx * 2 + shard_idx + 1),
                dtype=torch.float32,
            ).to(torch.float8_e4m3fn)
            expected_weight[offset : offset + kv_size] = packed
            expected_scale[offset : offset + kv_size] = block
            prefix = "midlayer" if layer_idx == 0 else f"layers.{layer_idx}"
            base = f"{prefix}.self_attn.{shard_id}_proj"
            weights.extend(
                [
                    (f"{base}.weight", packed),
                    (f"{base}.weight_scale", block),
                    (
                        f"{base}.weight_scale_2",
                        torch.tensor(global_scales[(layer_idx, shard_id)]),
                    ),
                    (
                        f"{base}.input_scale",
                        torch.tensor([0.1 + 0.1 * (layer_idx * 2 + shard_idx)]),
                    ),
                ]
            )
    return weights, expected_weight, expected_scale


def _reload(model, weights) -> None:
    model._context_kv_ws2.clear()
    model._context_kv_block_scale_shards.clear()
    model._context_kv_input_scale = None
    list(DFlashQwen3Model._tee_context_kv(model, weights))
    DFlashQwen3Model._finalize_nvfp4_context_kv_scales(model)


def test_nvfp4_ratio_loader_preserves_bytes_and_refills_in_place():
    model, proj, kv_size, k_groups = _ratio_model()
    original = {
        (0, "k"): 0.25,
        (0, "v"): 0.5,
        (1, "k"): 1.0,
        (1, "v"): 0.125,
    }
    weights, expected_weight, expected_scale = _checkpoint(
        model, kv_size, k_groups, original
    )
    _reload(model, weights)

    torch.testing.assert_close(proj.weight, expected_weight, rtol=0, atol=0)
    assert torch.equal(proj.weight_scale, expected_scale)
    assert proj.weight_scale_2.item() == 1.0
    torch.testing.assert_close(
        model._context_kv_ratios,
        torch.tensor([[0.25, 0.5], [1.0, 0.125]]),
        rtol=0,
        atol=0,
    )
    assert proj.input_scale.item() == pytest.approx(0.4)

    ratios_ptr = model._context_kv_ratios.data_ptr()
    scale_ptr = proj.weight_scale.data_ptr()
    global_ptr = proj.weight_scale_2.data_ptr()
    changed = {
        (0, "k"): 0.5,
        (0, "v"): 0.25,
        (1, "k"): 0.125,
        (1, "v"): 2.0,
    }
    changed_weights, _, _ = _checkpoint(model, kv_size, k_groups, changed)
    _reload(model, changed_weights)
    torch.testing.assert_close(
        model._context_kv_ratios,
        torch.tensor([[0.25, 0.125], [0.0625, 1.0]]),
        rtol=0,
        atol=0,
    )
    assert proj.weight_scale_2.item() == 2.0
    assert torch.equal(proj.weight_scale, expected_scale)

    _reload(model, weights)
    torch.testing.assert_close(
        model._context_kv_ratios,
        torch.tensor([[0.25, 0.5], [1.0, 0.125]]),
        rtol=0,
        atol=0,
    )
    assert model._context_kv_ratios.data_ptr() == ratios_ptr
    assert proj.weight_scale.data_ptr() == scale_ptr
    assert proj.weight_scale_2.data_ptr() == global_ptr


def test_nvfp4_ratio_zero_maxima_and_partial_zero_reload():
    model, proj, kv_size, k_groups = _ratio_model()
    positive = {
        (0, "k"): 0.25,
        (0, "v"): 0.5,
        (1, "k"): 1.0,
        (1, "v"): 0.125,
    }
    weights, _, _ = _checkpoint(model, kv_size, k_groups, positive)
    _reload(model, weights)
    ratios_ptr = model._context_kv_ratios.data_ptr()

    partial = {
        (0, "k"): 0.0,
        (0, "v"): 0.5,
        (1, "k"): 0.0,
        (1, "v"): 1.0,
    }
    partial_weights, _, _ = _checkpoint(model, kv_size, k_groups, partial)
    _reload(model, partial_weights)
    torch.testing.assert_close(
        model._context_kv_ratios,
        torch.tensor([[0.0, 0.5], [0.0, 1.0]]),
        rtol=0,
        atol=0,
    )

    zero = {key: 0.0 for key in positive}
    zero_weights, _, _ = _checkpoint(model, kv_size, k_groups, zero)
    _reload(model, zero_weights)
    assert proj.weight_scale_2.item() == 0.0
    assert torch.count_nonzero(model._context_kv_ratios).item() == 0
    assert torch.isfinite(model._context_kv_ratios).all().item()
    assert model._context_kv_ratios.data_ptr() == ratios_ptr

    _reload(model, weights)
    torch.testing.assert_close(
        model._context_kv_ratios,
        torch.tensor([[0.25, 0.5], [1.0, 0.125]]),
        rtol=0,
        atol=0,
    )
    assert model._context_kv_ratios.data_ptr() == ratios_ptr


@pytest.mark.parametrize(
    "case",
    [
        "missing_global",
        "missing_block",
        "nan_global",
        "negative_global",
        "bad_scalar",
        "nan_block",
        "duplicate_global",
    ],
)
def test_nvfp4_ratio_rejects_invalid_metadata_before_publication(case):
    model, proj, kv_size, k_groups = _ratio_model()
    scales = {
        (0, "k"): 0.25,
        (0, "v"): 0.5,
        (1, "k"): 1.0,
        (1, "v"): 0.125,
    }
    weights, _, _ = _checkpoint(model, kv_size, k_groups, scales)
    _reload(model, weights)
    old_global = proj.weight_scale_2.clone()
    old_block_scales = proj.weight_scale.clone()
    old_ratios = model._context_kv_ratios.clone()
    old_ratios_ptr = model._context_kv_ratios.data_ptr()

    invalid = list(weights)
    if case == "missing_global":
        invalid = [
            item
            for item in invalid
            if not item[0].endswith("weight_scale_2")
            or "layers.1.self_attn.v_proj" not in item[0]
        ]
    elif case == "missing_block":
        invalid = [
            item
            for item in invalid
            if not item[0].endswith("weight_scale")
            or "layers.1.self_attn.v_proj" not in item[0]
        ]
    elif case == "nan_global":
        invalid = [
            (
                name,
                torch.tensor(float("nan"))
                if name.endswith("weight_scale_2")
                and "layers.1.self_attn.v_proj" in name
                else value,
            )
            for name, value in invalid
        ]
    elif case == "negative_global":
        invalid = [
            (
                name,
                torch.tensor(-1.0)
                if name.endswith("weight_scale_2")
                and "layers.1.self_attn.v_proj" in name
                else value,
            )
            for name, value in invalid
        ]
    elif case == "bad_scalar":
        invalid = [
            (
                name,
                torch.tensor([0.1, 0.2])
                if name.endswith("weight_scale_2")
                and "layers.1.self_attn.v_proj" in name
                else value,
            )
            for name, value in invalid
        ]
    elif case == "nan_block":
        invalid = [
            (
                name,
                torch.full_like(value, float("nan"))
                if name.endswith("weight_scale") and "layers.1.self_attn.v_proj" in name
                else value,
            )
            for name, value in invalid
        ]
    elif case == "duplicate_global":
        duplicate = next(
            item
            for item in invalid
            if item[0] == "layers.1.self_attn.v_proj.weight_scale_2"
        )
        invalid.append(duplicate)

    with pytest.raises(ValueError):
        _reload(model, invalid)
    assert torch.equal(proj.weight_scale_2, old_global)
    assert torch.equal(proj.weight_scale, old_block_scales)
    assert torch.equal(model._context_kv_ratios, old_ratios)
    assert model._context_kv_ratios.data_ptr() == old_ratios_ptr


def _ratio_attention():
    config = ModelOptNvFp4Config(
        quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True
    )
    qkv = SimpleNamespace(
        quant_config=config,
        quant_method=object(),
        bias=None,
        params_dtype=torch.bfloat16,
        tp_size=1,
    )
    return SimpleNamespace(
        qkv_proj=qkv,
        attn=SimpleNamespace(
            kv_cache_torch_dtype=torch.bfloat16, kv_cache_dtype="bfloat16"
        ),
    )


def test_nvfp4_ratio_eligibility_is_narrow():
    assert _is_nvfp4_context_kv_ratio_case([_ratio_attention()])
    for field, value in (
        ("bias", torch.zeros(1)),
        ("params_dtype", torch.float16),
        ("tp_size", 2),
    ):
        attn = _ratio_attention()
        setattr(attn.qkv_proj, field, value)
        assert not _is_nvfp4_context_kv_ratio_case([attn])
    attn = _ratio_attention()
    attn.attn.kv_cache_torch_dtype = torch.float8_e4m3fn
    assert not _is_nvfp4_context_kv_ratio_case([attn])
    attn = _ratio_attention()
    attn.qkv_proj.quant_config.quant_method = "NVFP4"
    assert not _is_nvfp4_context_kv_ratio_case([attn])


def test_nvfp4_fallback_norm_uses_ratio_storage(monkeypatch):
    ratios = torch.tensor([[0.5, 0.25], [2.0, 0.125]])
    weight = torch.ones((2, 2), dtype=torch.bfloat16)
    model = SimpleNamespace(
        _context_kv_use_ratios=True,
        _context_kv_ratios=ratios,
        _k_norm_weights=weight,
        _rms_norm_eps=1e-6,
    )
    calls = []

    def fake_norm(kv, norm_weight, norm_ratios, eps):
        calls.append((kv, norm_weight, norm_ratios, eps))
        return kv + 1

    monkeypatch.setattr(qwen3_dflash, "normalize_context_k_with_ratios", fake_norm)
    all_k = torch.zeros((2, 2, 1, 2), dtype=torch.bfloat16)
    actual = DFlashQwen3Model._normalize_context_k(model, all_k)
    assert len(calls) == 1
    assert calls[0][2] is ratios
    torch.testing.assert_close(actual, all_k + 1)


def test_nvfp4_nonshared_slots_apply_ratios_once(monkeypatch):
    from unittest import mock

    layers, num_ctx, heads, dim = 2, 2, 1, 2
    all_k = torch.zeros((layers, num_ctx, heads, dim), dtype=torch.bfloat16)
    all_v = (
        torch.arange(layers * num_ctx * heads * dim)
        .reshape(layers, num_ctx, heads, dim)
        .to(torch.bfloat16)
    )
    ratios = torch.tensor([[0.5, 0.25], [2.0, 0.125]])
    norm_weight = torch.ones((layers, dim), dtype=torch.bfloat16)

    def fake_norm(kv, weight, norm_ratios, eps):
        return (kv.float() * norm_ratios[:, 0].view(layers, 1, 1, 1)).to(kv.dtype)

    monkeypatch.setattr(qwen3_dflash, "normalize_context_k_with_ratios", fake_norm)
    updates = []
    attn_layers = [
        SimpleNamespace(
            kv_cache=torch.zeros(1),
            impl=SimpleNamespace(do_kv_cache_update=lambda *args: updates.append(args)),
        )
        for _ in range(layers)
    ]
    model = SimpleNamespace(
        _num_attn_layers=layers,
        _head_dim=dim,
        _num_kv_heads=heads,
        _fused_context_kv_writer=object(),
        _context_kv_use_ratios=True,
        _context_kv_ratios=ratios,
        _k_norm_weights=norm_weight,
        _rms_norm_eps=1e-6,
        _attn_layers=attn_layers,
        layers=[
            SimpleNamespace(self_attn=SimpleNamespace(v_scale=None))
            for _ in range(layers)
        ],
        _project_context_kv=mock.Mock(return_value=(all_k, all_v.clone())),
        _apply_context_rope=lambda *args: None,
    )
    model._normalize_context_k = MethodType(
        DFlashQwen3Model._normalize_context_k, model
    )
    slots = [torch.arange(num_ctx) + i * 10 for i in range(layers)]
    DFlashQwen3Model.precompute_and_store_context_kv(
        model,
        torch.zeros((num_ctx, 2), dtype=torch.bfloat16),
        torch.arange(num_ctx),
        slots,
    )
    model._project_context_kv.assert_called_once()
    assert len(updates) == layers
    for layer_idx, update in enumerate(updates):
        expected_k = (all_k[layer_idx].float() * ratios[layer_idx, 0]).to(
            torch.bfloat16
        )
        expected_v = (all_v[layer_idx].float() * ratios[layer_idx, 1]).to(
            torch.bfloat16
        )
        torch.testing.assert_close(update[1], expected_k, rtol=0, atol=0)
        torch.testing.assert_close(update[2], expected_v, rtol=0, atol=0)


def test_context_writer_forwards_ratios_without_rebuilding_cache_pointers(monkeypatch):
    kv = torch.zeros((2, 1, 2, 1, 4), dtype=torch.bfloat16)
    weight = torch.ones((1, 4), dtype=torch.bfloat16)
    positions = torch.arange(2)
    rope = torch.ones((2, 4), dtype=torch.bfloat16)
    slots = torch.arange(2)
    cache = torch.zeros((1, 1, 2, 8), dtype=torch.bfloat16)
    backend = SimpleNamespace(get_name=lambda: "FLASHINFER")
    attn = SimpleNamespace(
        kv_cache=cache,
        kv_cache_dtype="bfloat16",
        _k_scale=None,
        _v_scale=None,
        attn_backend=backend,
        impl=SimpleNamespace(dcp_world_size=1),
        kv_sharing_target_layer_name=None,
    )
    ratios = torch.tensor([[0.5, 0.25]], dtype=torch.float32)
    calls = []
    pointer_calls = []

    monkeypatch.setattr(
        draft_context_kv.torch.cuda,
        "is_current_stream_capturing",
        lambda: False,
    )
    monkeypatch.setattr(
        draft_context_kv,
        "async_tensor_h2d",
        lambda values, device, dtype: (
            pointer_calls.append(values)
            or torch.tensor(values, dtype=dtype, device=device)
        ),
    )
    monkeypatch.setattr(
        draft_context_kv,
        "store_context_kv",
        lambda *args: calls.append(args),
    )
    writer = draft_context_kv.ContextKVWriter()
    args = ([attn], kv, weight, positions, rope, slots, 1e-6)
    writer(*args, kv_ratios=ratios)
    writer(*args, kv_ratios=None)
    assert calls[0][-1] is ratios
    assert calls[1][-1] is None
    assert len(pointer_calls) == 1

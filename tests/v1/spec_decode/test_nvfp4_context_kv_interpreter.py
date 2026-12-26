# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-interpreter coverage for NVFP4 context-K/V ratio arithmetic.

Run with `TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES=''`.  The tests are skipped
in ordinary suites, where these Triton kernels would otherwise require a GPU.
"""

import os

import pytest
import torch

from vllm.models.common.ops.draft_context_kv import (
    normalize_context_k_with_ratios,
    store_context_kv,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="requires Triton's CPU interpreter",
)


def test_fallback_norm_applies_ratio_before_sum_of_squares():
    torch.manual_seed(7)
    for dim in (4, 128):
        layers, rows, heads = 2, 3, 1
        kv = torch.randn(layers, rows, heads, dim).to(torch.bfloat16)
        weight = torch.randn(layers, dim).to(torch.bfloat16)
        ratios = torch.tensor([[0.5, 0.25], [2.0, 0.125]])
        eps = 1e-6
        actual = normalize_context_k_with_ratios(kv, weight, ratios, eps)
        scaled = kv.float() * ratios[:, 0].view(layers, 1, 1, 1)
        total = (scaled * scaled).sum(-1, keepdim=True)
        expected = (
            scaled * torch.rsqrt(total / dim + eps) * weight.float()[:, None, None, :]
        ).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("use_ratios", [False, True])
def test_fused_writer_ratio_and_disabled_paths_preserve_null_slots(use_ratios):
    torch.manual_seed(11)
    layers, rows, heads, dim, page = 2, 3, 1, 4, 2
    blocks = 2
    kv = torch.randn(rows, layers, 2, heads, dim).to(torch.bfloat16)
    weight = torch.randn(layers, dim).to(torch.bfloat16)
    ratios = torch.tensor([[0.5, 0.25], [2.0, 0.125]]) if use_ratios else None
    ratio_values = ratios if ratios is not None else torch.ones((layers, 2))
    positions = torch.arange(rows, dtype=torch.int64)
    angles = torch.randn(rows, dim // 2)
    rope = torch.cat((angles.cos(), angles.sin()), -1).to(torch.bfloat16)
    slots = torch.tensor([0, 1, -1], dtype=torch.int64)
    storage = torch.full(
        (blocks, layers, heads, page, 2 * dim), -7.0, dtype=torch.bfloat16
    )
    caches = list(storage.unbind(1))
    pointers = torch.tensor([c.data_ptr() for c in caches], dtype=torch.int64)

    store_context_kv(
        kv,
        weight,
        positions,
        rope,
        pointers,
        slots,
        caches[0],
        1e-6,
        kv_ratios=ratios,
    )

    expected = storage.clone()
    for layer in range(layers):
        key = kv[:, layer, 0].float() * ratio_values[layer, 0]
        total = (key * key).sum(-1, keepdim=True)
        key = key * torch.rsqrt(total / dim + 1e-6) * weight[layer].float()
        key = key.to(torch.bfloat16).float()
        for row in range(rows):
            if slots[row] < 0:
                continue
            position = positions[row]
            cosine = rope[position, : dim // 2].float()
            sine = rope[position, dim // 2 :].float()
            first = key[row, :, : dim // 2]
            second = key[row, :, dim // 2 :]
            rotated = torch.cat(
                (first * cosine - second * sine, second * cosine + first * sine),
                -1,
            )
            slot = slots[row].item()
            expected[slot // page, layer, :, slot % page, :dim] = rotated.to(
                torch.bfloat16
            )
            value = (kv[row, layer, 1].float() * ratio_values[layer, 1]).to(
                torch.bfloat16
            )
            expected[slot // page, layer, :, slot % page, dim:] = value
    torch.testing.assert_close(storage, expected, rtol=0.03, atol=0.03)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy

import pytest
import torch
from torch import nn

from vllm.models.qwen4_exp.nvidia.repeated_block import share_repeated_block


def test_repeated_block_only_shares_identical_weight_storage():
    first = nn.Linear(4, 4).requires_grad_(False)
    first.register_buffer("cache", torch.zeros(4))
    second = nn.Linear(4, 4).requires_grad_(False)
    layers = nn.ModuleList(
        [
            copy.deepcopy(m)
            for m in [first, first, second, first, second, first, second, first]
        ]
    )
    layers[3].bias[0] += 1
    layers[5].bias.requires_grad_(True)
    weights = list(layers.parameters())
    x = torch.arange(4.0)
    before = [m(x) for m in layers]
    size = first.weight.nbytes + second.weight.nbytes + second.bias.nbytes
    assert share_repeated_block(layers, [1, 2, 3]) == 2 * size
    assert all(a is b for a, b in zip(weights, layers.parameters()))
    for i, layer in enumerate(layers):
        assert torch.equal(layer(x), before[i])
        if 3 <= i <= 6:
            assert layer.weight.data_ptr() == layers[1 + (i - 1) % 2].weight.data_ptr()
    assert len({m.weight.data_ptr() for m in layers}) == 4
    assert len({m.bias.data_ptr() for m in layers}) == 6
    layers[3].cache.fill_(1)
    assert not layers[1].cache.any()
    assert share_repeated_block(layers, [1, 2, 3]) == 0


def test_signed_zero_and_packed_bits():
    layers = nn.ModuleList([nn.Module(), nn.Module()])
    for layer, zero in zip(layers, [0.0, -0.0]):
        layer.register_parameter(
            "zero", nn.Parameter(torch.tensor(zero), requires_grad=False)
        )
        packed = torch.tensor([0xFF, 0x7F, 0x80], dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        layer.register_parameter("packed", nn.Parameter(packed, requires_grad=False))
    assert share_repeated_block(layers, [0, 1, 2]) == 3
    assert layers[0].packed.data_ptr() == layers[1].packed.data_ptr()
    assert layers[1].zero.signbit()


@pytest.mark.parametrize(
    "block", [[-1, 1, 2], [0, 0, 2], [0, 1, 1], [0, 2, 2], [0, True, 2], [1, 1]]
)
def test_invalid_repeated_block(block):
    with pytest.raises(ValueError, match="qwen4_repeated_block"):
        share_repeated_block(nn.ModuleList([nn.Module(), nn.Module()]), block)

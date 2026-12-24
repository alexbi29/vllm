# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5's fused linear-attention decode kernel against the separate kernels."""

import pytest
import torch

HEADS = 24
CONV_DIM = 704 * HEADS

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (12, 0)),
    reason="needs an SM10x or SM120 GPU",
)


@pytest.fixture
def layer():
    generator = torch.Generator("cuda").manual_seed(0)

    def randn(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(shape, device="cuda", generator=generator) * scale).to(
            dtype
        )

    return randn, {
        "conv_weight": randn(CONV_DIM, 4, scale=0.4),
        "norm_weight": randn(64 * HEADS, scale=0.2) + 1,
        "a_log": randn(HEADS, dtype=torch.float32) - 1.5,
        "dt_bias": randn(HEADS, dtype=torch.float32),
    }


def _separate(layer, x, logits, conv_state, state, slots, accepted):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.models.mistral.mistral5.nvidia.gdp import (
        compute_log_decay,
        gated_delta_net_decode,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        RMSNormGated,
    )

    starts = torch.arange(0, len(x) + 1, 4, device="cuda", dtype=torch.int32)
    qkv = causal_conv1d_update(
        x[:, :CONV_DIM].clone(),
        conv_state,
        layer["conv_weight"],
        None,
        "silu",
        conv_state_indices=slots[:, 0],
        num_accepted_tokens=accepted,
        query_start_loc=starts,
        max_query_len=4,
    )
    q, k, v = qkv.split([128 * HEADS, 384 * HEADS, 192 * HEADS], dim=-1)
    output = gated_delta_net_decode(
        q.view(-1, HEADS, 128),
        k.view(-1, HEADS, 3, 128),
        v.view(-1, HEADS, 3, 64),
        compute_log_decay(layer["a_log"], logits[:, :HEADS], layer["dt_bias"], None),
        logits[:, HEADS:].float().sigmoid().view(-1, HEADS, 3),
        state,
        slots,
        starts,
        accepted,
    )
    norm = RMSNormGated(
        64 * HEADS,
        eps=1e-5,
        group_size=64,
        norm_before_gate=False,
        activation="silu",
        device="cuda",
        dtype=torch.bfloat16,
    )
    norm.weight.data.copy_(layer["norm_weight"])
    return norm(output.reshape(-1, 64 * HEADS), x[:, CONV_DIM:].contiguous())


def _fused(layer, x, logits, conv_state, state, slots, accepted):
    from vllm.models.mistral.mistral5.nvidia.gdp_recurrence import gdp_recurrence

    return gdp_recurrence(
        x,
        logits,
        lower_bound=None,
        eps=1e-5,
        conv_state=conv_state,
        state=state,
        slots=slots,
        accepted=accepted,
        out=x.new_empty(len(x), 64 * HEADS),
        **layer,
    )


@pytest.mark.parametrize("requests", [1, 4, 5, 16])
@torch.inference_mode()
def test_matches_the_separate_kernels(layer, requests):
    randn, weights = layer
    num_slots = 4 * requests + 1
    conv = [randn(num_slots, CONV_DIM, 6)] * 2
    state = [randn(num_slots, HEADS, 64, 128, dtype=torch.float32, scale=0.1)] * 2
    conv, state = [t.clone() for t in conv], [t.clone() for t in state]
    slots = torch.arange(1, num_slots, device="cuda", dtype=torch.int32).view(-1, 4)
    for step in range(6):
        x, logits = randn(4 * requests, 768 * HEADS), randn(4 * requests, 4 * HEADS)
        accepted = (torch.arange(requests, device="cuda") + step).int() % 4 + 1
        want = _separate(weights, x, logits, conv[0], state[0], slots, accepted)
        got = _fused(weights, x, logits, conv[1], state[1], slots, accepted)
        assert torch.equal(conv[0], conv[1])
        assert (state[0] - state[1]).norm() <= 1e-6 * state[0].norm()
        assert (want == got).float().mean() > 0.995
        # Two BF16 rounding steps.
        torch.testing.assert_close(got, want, rtol=2**-6, atol=1e-5)


@torch.inference_mode()
def test_padding_requests_touch_nothing(layer):
    randn, weights = layer
    conv = randn(5, CONV_DIM, 6)
    state = randn(5, HEADS, 64, 128, dtype=torch.float32)
    conv_before, state_before = conv[0].clone(), state[0].clone()
    slots = torch.tensor([[1, 2, 3, 4], [0] * 4], device="cuda", dtype=torch.int32)
    accepted = torch.ones(2, device="cuda", dtype=torch.int32)
    out = _fused(
        weights,
        randn(8, 768 * HEADS),
        randn(8, 4 * HEADS),
        conv,
        state,
        slots,
        accepted,
    )
    assert out[:4].any() and not out[4:].any()
    assert torch.equal(conv[0], conv_before) and torch.equal(state[0], state_before)

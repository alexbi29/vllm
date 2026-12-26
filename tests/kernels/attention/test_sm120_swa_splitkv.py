# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM12x split-KV attention for sliding-window and verification queries."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ),
        reason="SM12x only",
    ),
]


@pytest.mark.parametrize("window", [-1, 2047])
@pytest.mark.parametrize("page", [64, 256])
@pytest.mark.parametrize("graph", [False, True])
def test_device_query_lengths_match_reference(window, page, graph):
    """Uneven per-request lengths, also when a graph captured with full-length
    requests replays them: lengths come from the device query_start_loc."""
    from vllm.v1.attention.ops.sm120_swa_splitkv import (
        SM120_SPLITKV_MAX_QUERY_LEN,
        sm120_swa_gqa_splitkv_attention,
    )

    generator = torch.Generator("cuda").manual_seed(0)
    heads, kv_heads, dim, requests = 32, 2, 128, 4
    longest = SM120_SPLITKV_MAX_QUERY_LEN
    tokens = 32
    context = [40, 3000, 777, 2500]
    pages = [-(-(c + longest) // page) for c in context]
    table = torch.zeros((requests, max(pages)), dtype=torch.int32, device="cuda")
    order = torch.randperm(sum(pages), device="cuda", generator=generator).int()
    start = 0
    for i, count in enumerate(pages):
        table[i, :count] = order[start : start + count]
        start += count
    shape = (sum(pages), page, kv_heads, dim)
    k, v, q = (
        torch.randn(s, device="cuda", generator=generator).to(torch.bfloat16)
        for s in (shape, shape, (tokens, heads, dim))
    )
    lengths = torch.zeros(requests, dtype=torch.int32, device="cuda")
    offsets = torch.zeros(requests + 1, dtype=torch.int32, device="cuda")
    total = torch.zeros(requests, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    def set_lengths(values):
        lengths.copy_(torch.tensor(values, device="cuda"))
        offsets[1:].copy_(lengths.cumsum(0))
        total.copy_(torch.tensor(context, device="cuda") + lengths)

    def run():
        sm120_swa_gqa_splitkv_attention(
            q=q,
            k_cache=k,
            v_cache=v,
            out=out,
            cu_seqlens_q=offsets,
            seqused_k=total,
            block_table=table,
            max_seqlen_q=longest,
            softmax_scale=dim**-0.5,
            window_left=window,
            causal=True,
        )

    set_lengths([8, 8, 8, 8])
    run()
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            run()
        replay = captured.replay
    else:
        replay = run
    for values in ([8, 8, 8, 8], [1, 16, 4, 11], [16, 1, 1, 14], [2, 3, 0, 1]):
        set_lengths(values)
        replay()
        row = 0
        for i, count in enumerate(values):
            length = context[i] + count
            position = torch.arange(length, device="cuda")
            rows = table[i].long()[position // page], position % page
            keys, vals = (x[rows].double().repeat_interleave(16, 1) for x in (k, v))
            query = q[row : row + count].double()
            score = torch.einsum("qhd,khd->hqk", query, keys) * dim**-0.5
            last = context[i] + torch.arange(count, device="cuda")
            distance = last[:, None] - position[None, :]
            hidden = distance < 0
            if window >= 0:
                hidden |= distance > window
            score.masked_fill_(hidden, -torch.inf)
            expected = torch.einsum("hqk,khd->qhd", score.softmax(-1), vals)
            torch.testing.assert_close(
                out[row : row + count].double(), expected, rtol=0, atol=2e-2
            )
            row += count

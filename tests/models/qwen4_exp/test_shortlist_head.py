# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp target logits scored by a quantized head and then exactly."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)

from vllm.models.qwen4_exp.nvidia.shortlist_head import rescore_likely_tokens

MARGIN = 4.0


@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("vocab_size", [1024, 5000])
def test_likely_tokens_get_exact_logits_and_the_tail_is_kept(rows, vocab_size):
    torch.manual_seed(rows + vocab_size)
    weight = torch.randn(vocab_size, 256, device="cuda", dtype=torch.bfloat16)
    # Point each row at a few tokens so that its logits have a clear top.
    hidden = 0.1 * torch.randn(rows, 256, device="cuda")
    for i in range(rows):
        picks = torch.randint(vocab_size, (5,))
        hidden[i] += (0.05 * torch.arange(1, 6)[:, None].cuda() * weight[picks]).sum(0)
    hidden = hidden.bfloat16()
    exact = hidden.float() @ weight.float().T
    noise = 0.2 * torch.randn_like(exact)
    approx = (exact + noise).bfloat16()

    logits = approx.clone()
    rescore_likely_tokens(logits, hidden, weight, MARGIN)

    likely = approx >= approx.amax(1, keepdim=True).float() - MARGIN
    assert likely.any(1).all() and not likely.all()
    torch.testing.assert_close(
        logits[likely].float(), exact[likely], rtol=2**-7, atol=1e-3
    )
    assert torch.equal(logits[~likely], approx[~likely])
    assert torch.equal(logits.argmax(1), exact.bfloat16().argmax(1))


def test_flat_rows_are_rescored_completely():
    weight = torch.randn(3000, 256, device="cuda", dtype=torch.bfloat16)
    hidden = torch.zeros(2, 256, device="cuda", dtype=torch.bfloat16)
    logits = 0.5 * torch.rand(2, 3000, device="cuda").bfloat16()
    rescore_likely_tokens(logits, hidden, weight, MARGIN)
    assert not logits.any()

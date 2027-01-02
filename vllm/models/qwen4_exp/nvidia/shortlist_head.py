# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target logits from a quantized lm_head copy, exact for every likely token.

The BF16 lm_head is the largest single read of a small decode step. Here an
NVFP4 copy scores the whole vocabulary, and every token whose score comes within
`margin` of its row's best is scored again with the BF16 weight. The copy is off
by up to about 2 logits on Qwen4-35B-A3B, so with a margin well above that the
best token is always exact, and approximate logits remain only on tokens less
likely than about exp(-margin) times the best one.
"""

import torch

from vllm.config.quantization import QuantSpec
from vllm.model_executor.layers.quantization.online.lm_head import (
    quantized_lm_head_copy,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Static
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.triton_utils import tl, triton

from .low_latency_gemm import Qwen4ExpLowLatencyEmbeddingMethod

_BLOCK_TOKENS = 1024


@triton.jit(do_not_specialize=["vocab_size", "margin"])
def _rescore_logits_kernel(
    logits_ptr,  # [rows, vocab], BF16, updated in place
    logits_stride,
    best_ptr,  # [rows], the largest entry of each row
    hidden_ptr,  # [rows, HIDDEN]
    hidden_stride,
    weight_ptr,  # [vocab, HIDDEN]
    weight_stride,
    vocab_size,
    margin,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tokens = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    logits_ptr += row.to(tl.int64) * logits_stride
    scores = tl.load(
        logits_ptr + tokens, mask=tokens < vocab_size, other=float("-inf")
    ).to(tl.float32)
    likely = scores >= tl.load(best_ptr + row).to(tl.float32) - margin
    count = tl.sum(likely.to(tl.int32))
    if count == 0:
        return
    dims = tl.arange(0, HIDDEN)
    hidden = tl.load(hidden_ptr + row.to(tl.int64) * hidden_stride + dims)
    hidden = hidden.to(tl.float32)
    rank = tl.cumsum(likely.to(tl.int32), axis=0)
    for i in range(1, count + 1):
        token = tl.sum(tl.where(likely & (rank == i), tokens, 0))
        weight = tl.load(weight_ptr + token.to(tl.int64) * weight_stride + dims)
        score = tl.sum(weight.to(tl.float32) * hidden)
        tl.store(logits_ptr + token, score.to(tl.bfloat16))


def rescore_likely_tokens(
    logits: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor, margin: float
) -> None:
    """Replace every entry of `logits` within `margin` of its row's best by
    the exact product of `hidden` and that token's row of `weight`."""
    assert logits.dtype == hidden.dtype == weight.dtype == torch.bfloat16
    rows, vocab_size = logits.shape
    assert hidden.shape == (rows, weight.shape[1]) and weight.shape[0] == vocab_size
    _rescore_logits_kernel[(rows, triton.cdiv(vocab_size, _BLOCK_TOKENS))](
        logits,
        logits.stride(0),
        logits.amax(dim=1),
        hidden,
        hidden.stride(0),
        weight,
        weight.stride(0),
        vocab_size,
        margin,
        HIDDEN=weight.shape[1],
        BLOCK=_BLOCK_TOKENS,
        num_warps=4,
    )


class ShortlistLMHeadMethod(Qwen4ExpLowLatencyEmbeddingMethod):
    """Scores with `copy`, then exactly for the tokens within `margin`."""

    def __init__(self, copy: ParallelLMHead, margin: float) -> None:
        super().__init__()
        self.copy = copy
        self.margin = margin

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None or x.dim() != 2 or x.shape[0] == 0:
            return super().apply(layer, x, bias)
        logits = self.copy.quant_method.apply(self.copy, x)
        rescore_likely_tokens(logits, x, layer.weight, self.margin)
        return logits


def enable_shortlist_head(lm_head: ParallelLMHead, margin: float) -> None:
    """Score `lm_head` through an NVFP4 copy; adds the copy's memory."""
    if isinstance(lm_head.quant_method, ShortlistLMHeadMethod):
        return
    if lm_head.weight.dtype != torch.bfloat16:
        raise ValueError("The shortlist lm_head needs an unquantized BF16 lm_head.")
    copy = quantized_lm_head_copy(lm_head, QuantSpec(weight=kNvfp4Static))
    # A submodule, so that weight updates re-derive it with the other copies.
    lm_head.shortlist_copy = copy
    lm_head.quant_method = ShortlistLMHeadMethod(copy, margin)

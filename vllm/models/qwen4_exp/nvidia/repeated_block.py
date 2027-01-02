# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Storage sharing for unrolled, repeated Qwen4 decoder blocks."""

import torch
from torch import nn

from vllm.logger import init_logger

logger = init_logger(__name__)


@torch.no_grad()
def share_repeated_block(layers: nn.ModuleList, block: list[int]) -> int:
    """Share identical frozen parameters after kernel packing, never layer state."""
    if (
        not isinstance(block, (list, tuple))
        or len(block) != 3
        or any(type(x) is not int for x in block)
    ):
        raise ValueError("qwen4_repeated_block expects [start, width, passes]")
    start, width, passes = block
    end = start + width * passes
    if start < 0 or width < 1 or passes < 2 or end > len(layers):
        raise ValueError(
            f"Invalid qwen4_repeated_block {block} for {len(layers)} layers"
        )

    shared = 0
    count = 0
    for i in range(start + width, end):
        source = layers[start + (i - start) % width]
        params = dict(source.named_parameters())
        for name, dst in layers[i].named_parameters():
            src = params.get(name)
            if (
                src is None
                or src.requires_grad
                or dst.requires_grad
                or src.device != dst.device
                or src.is_meta
                or src.dtype != dst.dtype
                or src.shape != dst.shape
                or src.stride() != dst.stride()
                or not src.is_contiguous()
                or src.data_ptr() == dst.data_ptr()
            ):
                continue
            # Compare bytes, including signed zeros and packed floating-point codes.
            if torch.equal(
                src.reshape(-1).view(torch.uint8), dst.reshape(-1).view(torch.uint8)
            ):
                dst.set_(src)
                shared += dst.nbytes
                count += 1
    logger.info(
        "Qwen4 repeated block %s shared %d parameters (%.3f GiB)",
        block,
        count,
        shared / 2**30,
    )
    return shared

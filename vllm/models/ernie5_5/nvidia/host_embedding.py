# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned-host placement of ERNIE 5.5's input embedding table.

The table (201,216 x 4,096 BF16, 0.77 GiB per TP2 rank) is read a handful of
rows per step, so the GPU reads it in place from pinned host memory through a
UVA view; the bundled DSpark draft shares the target's module. Lossless: the
lookup reads the same values.
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)


def move_embedding_to_host(embed: VocabParallelEmbedding) -> int:
    """Move `embed`'s weight to pinned host memory; return the device bytes freed."""
    param = embed.weight
    if not param.is_cuda or hasattr(embed, "_host_weight"):
        return 0
    host = torch.empty(param.shape, dtype=param.dtype, pin_memory=True)
    host.copy_(param.data)
    # The UVA view does not own the pinned storage.
    embed._host_weight = host
    param.data = get_accelerator_view_from_cpu_tensor(host)
    torch.accelerator.empty_cache()
    nbytes = host.numel() * host.element_size()
    logger.info(
        "ERNIE 5.5 embed_tokens in pinned host memory: %.2f GiB", nbytes / 2**30
    )
    return nbytes

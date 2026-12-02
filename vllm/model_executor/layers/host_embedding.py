# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned-host placement of a model's input embedding table.

An embedding table is read a handful of rows per step (e.g. ERNIE 5.5's
201,216 x 4,096 BF16, 0.77 GiB per TP2 rank, or DeepSeek-V4's 129,280 x 4,096,
0.49 GiB), so the GPU can read it in place from pinned host memory through a
UVA view and give the device memory to the KV cache. DSpark/MTP drafts that
alias the target's module share it. Lossless: the lookup reads the same values,
and the pointer is fixed, so CUDA graphs keep working.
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
    logger.info("embed_tokens in pinned host memory: %.2f GiB", nbytes / 2**30)
    return nbytes

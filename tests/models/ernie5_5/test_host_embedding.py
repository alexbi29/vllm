# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from torch import nn

from vllm.models.ernie5_5.nvidia.host_embedding import move_embedding_to_host
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")


class _Embedding(nn.Module):
    def __init__(self, num: int, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(num, dim, dtype=torch.bfloat16, device="cuda"),
            requires_grad=False,
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(ids, self.weight)


def test_host_embedding_is_lossless_and_frees_device_memory():
    torch.manual_seed(0)
    embed = _Embedding(4096, 512)
    ids = torch.randint(0, 4096, (300,), device="cuda")
    ref = embed(ids)
    before = torch.accelerator.memory_allocated()

    moved = move_embedding_to_host(embed)

    assert moved == 4096 * 512 * 2
    assert before - torch.accelerator.memory_allocated() == moved
    # Still a CUDA tensor to the kernels, now backed by pinned host memory.
    assert embed.weight.is_cuda
    assert embed._host_weight.is_pinned()
    assert torch.equal(embed(ids), ref)
    # CUDA-graph replays read the same pointer.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = embed(ids)
    graph.replay()
    assert torch.equal(out, ref)
    # Idempotent.
    assert move_embedding_to_host(embed) == 0

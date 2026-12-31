# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE @ ba322a5634 (Apache-2.0):
# tests/models/ernie5_5/test_dsa_backend.py

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="ERNIE 5.5 DSA requires CUDA"
)

WINDOW, TOPK = 128, 2048


def test_merge_swa_topk_appends_window():
    """The indexer writes contiguous top-k rows; attention reads wider rows."""
    from vllm.models.ernie5_5.nvidia.attention import merge_swa_topk

    positions = torch.tensor([0, 5, 127, 128, 200, 2175, 2176, 5000], device="cuda")
    num_tokens, width = positions.shape[0], TOPK + WINDOW
    topk = torch.randint(
        0, 1 << 20, (num_tokens, TOPK), dtype=torch.int32, device="cuda"
    )
    out = torch.full((num_tokens, width), -7, dtype=torch.int32, device="cuda")

    merge_swa_topk(topk, out, positions, WINDOW)

    for row, pos in enumerate(positions.tolist()):
        seq = pos + 1
        n, w = min(max(seq - WINDOW, 0), TOPK), min(seq, WINDOW)
        expected = torch.full((width,), -1, dtype=torch.int32)
        expected[:n] = topk[row, :n].cpu()
        expected[n : n + w] = torch.arange(seq - w, seq, dtype=torch.int32)
        torch.testing.assert_close(out[row].cpu(), expected, rtol=0, atol=0)


def test_dsa_page_keeps_layer_config_but_page_size():
    from vllm.models.ernie5_5.nvidia.attention import DSA_BLOCK_SIZE, dsa_page
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    spec = MLAAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=576, dtype=torch.uint8
    )
    config = FullAttentionManager.layer_config(spec)
    paged = dsa_page(config)
    assert paged.spec.block_size == DSA_BLOCK_SIZE
    assert paged.manager_config == config.manager_config
    assert paged.spec.page_size_bytes * 256 == spec.page_size_bytes * DSA_BLOCK_SIZE


@pytest.mark.parametrize("spec", [None, SimpleNamespace()])
def test_dsa_kernel_block_sizes_accept_kv_cache_spec(spec):
    """VLLM passes the layer's KV spec when picking kernel block sizes."""
    from vllm.models.ernie5_5.nvidia.attention import (
        Ernie5_5FlashMLASparseBackend,
        Ernie5_5IndexerBackend,
    )
    from vllm.v1.attention.backend import MultipleOf

    for backend in (Ernie5_5FlashMLASparseBackend, Ernie5_5IndexerBackend):
        assert backend.get_supported_kernel_block_sizes() == [MultipleOf(64)]
        assert backend.get_supported_kernel_block_sizes(spec) == [MultipleOf(64)]


@pytest.mark.parametrize("num_rows", [1, 2, 5, 6, 7, 64, 129, 1026])
def test_hadamard_rows_matches_dense(num_rows):
    """Row counts whose numel is not a multiple of 512 included."""
    from vllm.models.ernie5_5.nvidia.attention import hadamard_rows

    dim = 128
    h = torch.ones(1, 1)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = (h / dim**0.5).cuda()
    x = torch.randn(num_rows, dim, device="cuda", dtype=torch.bfloat16)

    out = hadamard_rows(x)

    assert out.shape == x.shape
    ref = x.float() @ h
    assert ((out.float() - ref).norm() / ref.norm()).item() < 1e-2

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native SM120 prefill reader for Gemma4's raw compact global KV.

Same arithmetic as the 2D Triton reader in triton_unified_attention.py, which
stays the path for decode, verification and every unsupported launch.
"""

from functools import cache

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# Below this many query tokens the launch is too small to matter.
COMPACT_PREFILL_MIN_QUERY_LEN = 64


@cache
def _has_kernel() -> bool:
    if not (current_platform.is_cuda() and current_platform.is_device_capability(120)):
        return False
    try:
        import vllm._C_stable_libtorch  # noqa: F401

        return torch._C._dispatch_has_kernel_for_dispatch_key(
            "_C::gemma4_compact_prefill", "CUDA"
        )
    except (ImportError, RuntimeError):  # RuntimeError: extension without the op
        return False


def compact_prefill_supported(k: torch.Tensor, v: torch.Tensor) -> bool:
    """`k` and `v` must be the [blocks, block, heads, dim] views of one cache
    of 640-word rows, with either tokens or heads outermost in a block. Blocks may
    be padded to the page size of a shared KV pool."""
    if not envs.VLLM_GEMMA4_COMPACT_PREFILL or not _has_kernel():
        return False
    _, block, heads, _ = k.shape
    supported = (
        k.stride()[1:] in ((heads * 640, 640, 1), (640, block * 640, 1))
        and k.stride(0) % 8 == 0
        and v.stride() == k.stride()
        and v.data_ptr() == k.data_ptr() + 128 * k.element_size()
        and block % 16 == 0
    )
    if supported:
        logger.info_once("Gemma4 compact KV prefill uses the native SM120 kernel.")
    else:
        logger.warning_once(
            "Gemma4 compact KV prefill falls back to Triton: unsupported cache "
            "layout with strides %s.",
            str(k.stride()),
        )
    return supported


def compact_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    out: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start: torch.Tensor,
    rope: torch.Tensor,
    k_norm: torch.Tensor,
    scale: float,
) -> None:
    kv_cache = k.as_strided((*k.shape[:3], 640), k.stride())
    torch.ops._C.gemma4_compact_prefill(
        q, kv_cache, out, block_table, seq_lens, query_start, rope, k_norm, scale
    )

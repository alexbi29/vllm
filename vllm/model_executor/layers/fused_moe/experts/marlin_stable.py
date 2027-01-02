# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-CTA stable Marlin routing for small batches without expert parallelism."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _max_index(a, b):
    return tl.maximum(a, b)


@triton.jit(do_not_specialize=["num_routes", "num_slots"])
def _stable_align_kernel(
    ids,
    sorted_ids,
    expert_ids,
    padded_count,
    num_routes,
    num_slots,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
):
    route = tl.arange(0, WIDTH)
    expert = tl.load(ids + route, mask=route < num_routes, other=NUM_EXPERTS)
    expert = tl.where((expert >= 0) & (expert < NUM_EXPERTS), expert, NUM_EXPERTS)
    # Sorting on both fields fixes assignment order across physical split-K tiles.
    key = tl.sort(expert.to(tl.int32) * WIDTH + route)
    expert = key // WIDTH
    prev = tl.gather(expert, tl.maximum(route - 1, 0), axis=0)
    start = tl.associative_scan(
        tl.where(expert != prev, route, 0), axis=0, combine_fn=_max_index
    )
    offset = (route - start) % BLOCK_M
    valid = expert < NUM_EXPERTS
    first = (offset == 0) & valid
    block = tl.cumsum(first.to(tl.int32), axis=0) - 1

    slot = tl.arange(0, SLOTS)
    tl.store(sorted_ids + slot, num_routes, mask=slot < num_slots)
    tl.store(expert_ids + route, -1, mask=route * BLOCK_M < num_slots)
    tl.debug_barrier()
    tl.store(sorted_ids + block * BLOCK_M + offset, key % WIDTH, mask=valid)
    tl.store(expert_ids + block, expert, mask=first)
    tl.store(padded_count, tl.sum(first.to(tl.int32), axis=0) * BLOCK_M)


def stable_marlin_align(
    topk_ids: torch.Tensor, block_size_m: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group flat routes by expert and pad each expert to a whole block."""
    n = topk_ids.numel()
    assert 0 < n <= 1024 and topk_ids.is_contiguous()
    # Same capacities and sentinels as moe_align_block_size.
    slots = min(n * block_size_m, n + num_experts * (block_size_m - 1))
    order = topk_ids.new_empty(slots, dtype=torch.int32)
    experts = topk_ids.new_empty(triton.cdiv(slots, block_size_m), dtype=torch.int32)
    count = topk_ids.new_empty(1, dtype=torch.int32)
    _stable_align_kernel[(1,)](
        topk_ids,
        order,
        experts,
        count,
        n,
        slots,
        num_experts,
        block_size_m,
        triton.next_power_of_2(n),
        triton.next_power_of_2(slots),
        num_warps=1 if n <= 64 else 4,
    )
    return order, experts, count

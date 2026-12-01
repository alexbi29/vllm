# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 KV cache grouping.

All groups share one block pool whose blocks are as wide as the widest group.
The DSA caches (sparse MLA plus indexer, 64-token pages) set that width; the
default packing then also splits the 37 HCA layers' compressed caches, a few
KB per block, into as many groups as the sliding-window caches. Each such
group takes its own block for every 256 tokens of every request, so most of
those blocks stay empty. Merging groups that share a block table policy while
they still fit the block removes that waste. Conversely, a group wider than the
block the DSA caches need (rounded up to the MLA page the blocks align to) is
split first, so it does not widen every block by a page.
"""

import dataclasses
import math

from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig


def _group_bytes(group: KVCacheGroup) -> int:
    return sum(spec.page_size_bytes for spec in group.kv_cache_specs.values())


def _mergeable(a: KVCacheGroup, b: KVCacheGroup) -> bool:
    return (
        a.manager_config == b.manager_config
        and a.block_size == b.block_size
        and a.dcp_sharded == b.dcp_sharded
        and a.host_resident == b.host_resident
        and a.enable_kv_transfer == b.enable_kv_transfer
        and a.role == b.role
        # Pipeline-stage projections would need merging too.
        and not a.unprojected_specs
        and not b.unprojected_specs
    )


def coalesce_kv_cache_groups(groups: list[KVCacheGroup]) -> list[KVCacheGroup]:
    """Merge groups with a common block table policy that fit one block."""
    if len(groups) <= 1:
        return groups
    block_bytes = max(map(_group_bytes, groups))
    merged: list[KVCacheGroup] = []
    for group in groups:
        for target in merged:
            if (
                _mergeable(target, group)
                and _group_bytes(target) + _group_bytes(group) <= block_bytes
            ):
                target.kv_cache_specs.update(group.kv_cache_specs)
                break
        else:
            merged.append(group)
    return merged


def _alignment(group: KVCacheGroup) -> int:
    return math.lcm(
        *(spec.get_block_stride_alignment() for spec in group.kv_cache_specs.values())
    )


def split_wide_kv_cache_groups(groups: list[KVCacheGroup]) -> list[KVCacheGroup]:
    """Re-split groups that are wider than the block the aligned groups need.

    A block is the widest group rounded up to every spec's block-stride
    alignment. The DSA MLA cache aligns blocks to its own page (41,984 B per
    64 tokens), so a group just a few KB wider than the DSA group costs a whole
    extra MLA page in every block of the pool: with the MXFP4 indexer cache
    the DSA group needs 7 pages, but the default 8-layer sliding-window groups
    (8 x 37,440 B) needed 8. Each family of interchangeable groups (same block
    table policy) that has a member wider than that is regrouped evenly into
    the fewest groups that fit. A no-op when nothing is aligned or everything
    already fits.
    """
    alignments = [_alignment(group) for group in groups]
    alignment = math.lcm(*alignments) if alignments else 1
    aligned = [g for g, a in zip(groups, alignments) if a > 1]
    if alignment <= 1 or not aligned:
        return groups
    block_bytes = round_up(max(g.page_size_bytes for g in aligned), alignment)
    families: list[list[KVCacheGroup]] = []
    for group in groups:
        for family in families:
            if _mergeable(family[0], group):
                family.append(group)
                break
        else:
            families.append([group])
    out: list[KVCacheGroup] = []
    for family in families:
        if max(g.page_size_bytes for g in family) <= block_bytes:
            out.extend(family)
            continue
        specs = [item for g in family for item in g.kv_cache_specs.items()]
        max_page = max(spec.page_size_bytes for _, spec in specs)
        per_group = block_bytes // max_page
        if per_group == 0:
            # A single layer is wider than the block: nothing to gain.
            out.extend(family)
            continue
        num_groups = -(-len(specs) // per_group)
        base, extra = divmod(len(specs), num_groups)
        start = 0
        for i in range(num_groups):
            end = start + base + (1 if i < extra else 0)
            out.append(
                dataclasses.replace(family[0], kv_cache_specs=dict(specs[start:end]))
            )
            start = end
    return out


class Ernie5_5KVCacheGrouping(SupportsKVCacheGrouping):
    """vLLM's default KV cache grouping, with small groups coalesced."""

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        groups = get_kv_cache_groups(vllm_config, layer_configs)
        return coalesce_kv_cache_groups(split_wide_kv_cache_groups(groups))

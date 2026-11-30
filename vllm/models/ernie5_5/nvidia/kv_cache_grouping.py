# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 KV cache grouping.

All groups share one block pool whose blocks are as wide as the widest group.
The DSA caches (sparse MLA plus indexer, 64-token pages) set that width; the
default packing then also splits the 37 HCA layers' compressed caches, a few
KB per block, into as many groups as the sliding-window caches. Each such
group takes its own block for every 256 tokens of every request, so most of
those blocks stay empty. Merging groups that share a block table policy while
they still fit the block removes that waste.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping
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


class Ernie5_5KVCacheGrouping(SupportsKVCacheGrouping):
    """vLLM's default KV cache grouping, with small groups coalesced."""

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        return coalesce_kv_cache_groups(get_kv_cache_groups(vllm_config, layer_configs))

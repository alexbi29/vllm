# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 KV cache grouping with the real per-layer page sizes (SM120 TP2)."""

from dataclasses import dataclass

import pytest

from vllm.models.ernie5_5.nvidia.kv_cache_grouping import (
    coalesce_kv_cache_groups,
    split_wide_kv_cache_groups,
)
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import KVCacheGroup

MLA_PAGE = 41984  # 64 tokens x 656 B fp8_ds_mla; blocks align to it
SWA_PAGE = 37440
STATE_PAGE = 32832
HCA_PAGE = 1728


@dataclass(frozen=True)
class _Spec:
    page_size_bytes: int
    alignment: int = 1

    def get_block_stride_alignment(self) -> int:
        return self.alignment


def _group(kind: str, names: range, page: int, block: int, align: int = 1):
    return KVCacheGroup(
        {f"layers.{i}.{kind}": _Spec(page, align) for i in names},
        manager_config=kind.split(".")[0],
        block_size=block,
    )


def _ernie_groups(indexer_page: int) -> list[KVCacheGroup]:
    """The default vLLM grouping of ERNIE 5.5's caches."""
    swa = [range(0, 8), range(8, 16), range(16, 23), range(23, 30), range(30, 37)]
    dsa = KVCacheGroup(
        {
            **{f"layers.{i}.attn": _Spec(MLA_PAGE, MLA_PAGE) for i in range(6)},
            **{f"layers.{i}.indexer": _Spec(indexer_page) for i in range(6)},
        },
        manager_config="full64",
        block_size=64,
    )
    return [
        *(_group("swa.window", r, SWA_PAGE, 64) for r in swa),
        _group("hca.full", range(37), HCA_PAGE, 256),
        *(_group("state.window", r, STATE_PAGE, 8) for r in swa),
        dsa,
    ]


def _block_bytes(groups: list[KVCacheGroup]) -> int:
    return round_up(max(g.page_size_bytes for g in groups), MLA_PAGE)


def _layers(groups):
    return [name for g in groups for name in g.kv_cache_specs]


def test_fp8_indexer_layout_is_unchanged():
    # 6 x 41,984 + 6 x 8,448 B needs 8 MLA pages anyway.
    groups = _ernie_groups(8448)
    split = split_wide_kv_cache_groups(groups)
    assert [g.kv_cache_specs for g in split] == [g.kv_cache_specs for g in groups]
    assert _block_bytes(split) == 8 * MLA_PAGE


def test_mxfp4_indexer_regroups_sliding_window_caches():
    # 6 x 41,984 + 6 x 4,352 B fits 7 pages; 8 x 37,440 B SWA groups did not.
    groups = _ernie_groups(4352)
    assert _block_bytes(groups) == 8 * MLA_PAGE
    split = split_wide_kv_cache_groups(groups)
    assert _block_bytes(split) == 7 * MLA_PAGE
    swa = [g for g in split if g.manager_config == "swa"]
    assert [len(g.kv_cache_specs) for g in swa] == [7, 6, 6, 6, 6, 6]
    # Every layer kept once, in order; other families untouched.
    assert _layers(split) == _layers(groups)
    others = [g.kv_cache_specs for g in split if g.manager_config != "swa"]
    assert others == [g.kv_cache_specs for g in groups if g.manager_config != "swa"]
    # Coalescing afterwards does not widen the block again.
    assert _block_bytes(coalesce_kv_cache_groups(split)) == 7 * MLA_PAGE


def test_no_aligned_group_is_a_no_op():
    groups = [
        _group("swa.window", range(8), SWA_PAGE, 64),
        _group("a.b", range(2), 4, 64),
    ]
    assert split_wide_kv_cache_groups(groups) == groups


@pytest.mark.parametrize("model_type", ["ernie5_5_moe", "deepseek_v32"])
def test_sm120_mxfp4_indexer_gate(monkeypatch, model_type):
    from types import SimpleNamespace

    from vllm.v1.attention.backends.mla import indexer

    monkeypatch.setattr(indexer.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        indexer.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(resolve_indexer_kv_dtype=lambda d: "mxfp4"),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
    )
    if model_type == "ernie5_5_moe":
        assert indexer.dsa_indexer_uses_fp4(cfg)
    else:
        with pytest.raises(ValueError, match="sm_120"):
            indexer.dsa_indexer_uses_fp4(cfg)


def test_row_aligned_dsa_blocks_drop_the_page_padding():
    # Aligned to one 656 B row instead of a 64-row page, the DSA group's
    # 278,016 B sets a 278,144 B block instead of seven MLA pages (293,888 B);
    # the sliding-window split stays 7+6+6+6+6+6.
    row = 656
    groups = _ernie_groups(4352)
    dsa = groups[-1]
    groups[-1] = KVCacheGroup(
        {
            name: _Spec(
                spec.page_size_bytes,
                row if isinstance(spec, _Spec) and spec.alignment > 1 else 1,
            )
            for name, spec in dsa.kv_cache_specs.items()
        },
        manager_config=dsa.manager_config,
        block_size=dsa.block_size,
    )
    split = split_wide_kv_cache_groups(groups)
    block = round_up(max(g.page_size_bytes for g in split), row)
    assert block == 278_144 < 7 * MLA_PAGE
    swa = [g for g in split if g.manager_config == "swa"]
    assert [len(g.kv_cache_specs) for g in swa] == [7, 6, 6, 6, 6, 6]

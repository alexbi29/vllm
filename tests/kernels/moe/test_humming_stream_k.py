# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`KernelConfig.humming_moe_stream_k` removes Stream-K from every tuning entry."""

import pytest

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as fhm


def test_without_stream_k_keeps_the_rest_of_the_table():
    table = [
        (0, 4, {"use_stream_k": True, "num_stages": 4}),
        (4, 1 << 30, {"use_stream_k": False, "num_stages": 3}),
    ]
    assert fhm._without_stream_k(table) == [
        (0, 4, {"use_stream_k": False, "num_stages": 4}),
        (4, 1 << 30, {"use_stream_k": False, "num_stages": 3}),
    ]
    assert table[0][2]["use_stream_k"], "the shared heuristics table was modified"


@pytest.mark.parametrize("enabled", [True, False])
def test_option_reaches_the_kernel(enabled):
    config = VllmConfig(kernel_config=KernelConfig(humming_moe_stream_k=enabled))
    with set_current_vllm_config(config):
        assert fhm._use_stream_k() is enabled


def test_stream_k_stays_on_by_default():
    assert KernelConfig().humming_moe_stream_k

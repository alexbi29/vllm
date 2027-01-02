# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

pytestmark = pytest.mark.skipif(
    not (has_humming() and current_platform.is_cuda()),
    reason="requires humming and CUDA",
)


def test_humming_input_quant_compiles_fullgraph():
    """Humming's forward helpers look up `DeviceInfo` on every call; vLLM
    traces them with `fullgraph=True` (vllm-project/humming#147)."""
    import vllm.utils.humming as hm

    weight_schema = hm.HummingWeightSchema(b_dtype="int4", weight_scale_group_size=128)
    input_schema = hm.HummingInputSchema(a_dtype="int8")
    from humming.transform import prepare_layer_config

    config = prepare_layer_config(
        shape_n=256,
        shape_k=256,
        weight_schema=weight_schema,
        input_schema=input_schema,
        torch_dtype=torch.bfloat16,
        device=torch.device("cuda"),
    )
    x = torch.randn(16, 256, dtype=torch.bfloat16, device="cuda")

    def quant(t: torch.Tensor):
        return hm.may_process_input(config, t)

    expected = quant(x)
    actual = torch.compile(quant, fullgraph=True)(x)
    for a, e in zip(actual, expected):
        if e is None:
            assert a is None
        else:
            torch.testing.assert_close(a, e)


@pytest.mark.parametrize("enabled", [False, True])
def test_humming_mxfp8_dense_plan(dist_init, enabled):
    from vllm import envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.kernels.linear import (
        HummingMxfp8LinearKernel,
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.linear import ReplicatedLinear

    cfg = KernelConfig(humming_mxfp8_batch_invariant=enabled)
    with set_current_vllm_config(VllmConfig(kernel_config=cfg)), torch.device("cuda"):
        layer = ReplicatedLinear(256, 256, bias=False, params_dtype=torch.bfloat16)
        layer.weight = torch.nn.Parameter(
            torch.ones(256, 256).to(torch.float8_e4m3fn), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.full((256, 8), 127, dtype=torch.uint8), requires_grad=False
        )
        kernel = HummingMxfp8LinearKernel(Mxfp8LinearLayerConfig((256, 256)))
        kernel.process_weights_after_loading(layer)
        plan = json.loads(kernel.humming.compute_config)
        assert plan["use_batch_invariant"] == (enabled or envs.VLLM_BATCH_INVARIANT)
        tuning = kernel.humming.tuning_config
        if not enabled or envs.VLLM_BATCH_INVARIANT:
            assert tuning is None
        elif (
            kernel.humming.layer_config.sm_version == 120
            and kernel.humming.layer_config.use_block_scaled_mma
        ):
            assert tuning is not None
            last = 0
            for lo, hi, tile in json.loads(tuning):
                assert last == lo < hi
                assert not tile["use_stream_k"]
                assert tile["block_shape"][2] == tile["warp_shape"][2]
                last = hi
            assert last >= 8192
        x = torch.ones(4, 256, dtype=torch.bfloat16)
        assert torch.equal(kernel.apply_weights(layer, x), torch.full_like(x, 256))

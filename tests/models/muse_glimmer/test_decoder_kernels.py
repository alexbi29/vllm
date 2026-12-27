# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch

from vllm.models.muse_glimmer.common.kernels import (
    apply_packed_gate,
    fused_sandwich_norm,
    fused_weightless_qk_norm_rope,
    scale_and_soft_cap,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DTYPE = torch.bfloat16
SEED = 13


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(32, 2), (4, 1)])
@pytest.mark.parametrize("cache_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [1, 19])
def test_weightless_qk_norm_rope(
    num_q_heads: int,
    num_kv_heads: int,
    cache_dtype: torch.dtype | None,
    num_tokens: int,
) -> None:
    set_random_seed(SEED)
    q_size, kv_size = 128 * num_q_heads, 128 * num_kv_heads
    # A merged output gate leaves a gap of q_size columns between QKV rows.
    width = q_size + 2 * kv_size
    stride = width + q_size if num_q_heads == 32 else width
    qkv = torch.randn(num_tokens, stride, dtype=DTYPE, device="cuda")[:, :width]
    qkv[0, :128] = 0
    positions = torch.arange(2 * num_tokens, device="cuda")[::2]
    cache = None
    if cache_dtype is not None:
        angles = torch.randn(2 * num_tokens, 64, device="cuda")
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(cache_dtype)
    eps, scale = 1e-5, 3.87
    actual = fused_weightless_qk_norm_rope(
        qkv, positions, cache, num_q_heads, num_kv_heads, eps, scale
    )

    for is_q, src, dst in zip(
        [True, False], qkv.split([q_size, kv_size, kv_size], dim=-1)[:2], actual
    ):
        x = src.reshape(num_tokens, -1, 128).float()
        ref = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(DTYPE)
        if is_q:
            ref = ref * scale
        if cache is not None:
            cos, sin = cache[positions, None].float().chunk(2, dim=-1)
            a, b = ref.float().chunk(2, dim=-1)
            ref = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(DTYPE)
        torch.testing.assert_close(dst, ref.flatten(1), atol=0.032, rtol=0.01)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("rows", [0, 1, 19, 512])
def test_glimmer_packed_gate(rows: int) -> None:
    set_random_seed(SEED)
    x = torch.randn(rows, 4096, device="cuda", dtype=DTYPE)
    qkvg = torch.randn(rows, 8704, device="cuda", dtype=DTYPE)
    gate = qkvg[:, -4096:]
    expected = torch.sigmoid(gate) * x
    assert torch.equal(apply_packed_gate(x, gate), expected)


@pytest.mark.parametrize("scale,cap", [(1 / math.sqrt(26), 20.0), (0.3, 25.0)])
def test_scale_and_soft_cap_all_bf16_logits(scale, cap):
    bits = torch.arange(1 << 16, dtype=torch.int32, device=current_platform.device_type)
    logits = bits.to(torch.int16).view(torch.bfloat16)
    # Cover every bit pattern and a partially filled final block.
    logits = torch.cat([logits, logits[:3]])
    expected = cap * torch.tanh((logits * scale) / cap)
    actual = scale_and_soft_cap(logits, scale, cap)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_scale_and_soft_cap_preserves_fp32_head():
    logits = torch.linspace(-40, 40, 128).view(8, 16).T
    expected = 20 * torch.tanh((logits * 0.3) / 20)
    assert torch.equal(scale_and_soft_cap(logits, 0.3, 20), expected)
    assert torch.equal(scale_and_soft_cap(logits, 0.3, None), logits * 0.3)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("rows", [0, 1, 33, 512])
def test_muse_sandwich_norm(rows: int) -> None:
    def norm(t, weight, eps):
        t = t.float()
        scale = torch.rsqrt(t.square().mean(-1, keepdim=True) + eps)
        return t * scale * (1.0 + weight.float())

    set_random_seed(1064)
    width = 6656
    # Independent row strides and storage offsets, with a dense decode case.
    pad = 7 if rows == 33 else 0
    x = torch.randn(rows, width + pad, device="cuda", dtype=DTYPE)[:, :width]
    residual = torch.randn(rows, width + 2 * pad, device="cuda", dtype=DTYPE)[
        :, -width:
    ]
    if rows > 1:
        x[0].zero_()
    post, pre = torch.randn(2, width, device="cuda", dtype=DTYPE)
    actual, out = fused_sandwich_norm(x, residual, post, pre, 1e-8, 1e-5)
    added = norm(x, post, 1e-8) + residual.float()
    expected = norm(added, pre, 1e-5)
    for a, b in ((actual, expected.bfloat16()), (out, added.bfloat16())):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.is_contiguous()
        assert (a.float() - b.float()).norm() <= 0.001 * b.float().norm()


@pytest.fixture
def scale6_ops():
    from pathlib import Path

    from vllm.models.muse_glimmer.nvidia import scale6

    if (
        not current_platform.is_cuda()
        or not current_platform.is_device_capability(120)
        or not Path(scale6.__file__).with_name("_scale6.so").is_file()
    ):
        pytest.skip("requires the optional Muse SM120 module")
    return scale6


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
def test_scale6_native_expansion(scale6_ops):
    """Check the optional SM120 extension against the original scale layout."""
    scale6 = scale6_ops
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    scales = [
        torch.randint(64, 127, shape, dtype=torch.uint8, device="cuda", generator=gen)
        for shape in ((39936, 416), (6656, 1248))
    ]
    for mask in ((True, True), (True, False), (False, True)):
        original = [s.view(torch.float8_e4m3fn) for s in scales]
        data = [
            scale6.pack_scales(x) if eligible else x
            for x, eligible in zip(original, mask)
        ]
        got = scale6.Scale6MLP(*mask).expand(data)
        for actual, expected in zip(got, scales):
            assert torch.equal(actual.view(torch.uint8), expected)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@torch.inference_mode()
def test_scale6_mlp_dispatch(scale6_ops, default_vllm_config, dist_init):
    """Compare both sides of the inline cutoff and a partial fallback."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
    from vllm.models.muse_glimmer.common.model import MuseGlimmerMLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    default_vllm_config.kernel_config.linear_backend_per_quant = {
        "nvfp4_w4a4": "flashinfer_cutlass"
    }
    quant = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    with torch.device("cuda"), set_default_torch_dtype(DTYPE):
        mlp = MuseGlimmerMLP(6656, 19968, "silu", quant)
        for proj in (mlp.gate_up_proj, mlp.down_proj):
            proj.weight.random_(0, 256, generator=gen)
            proj.weight_scale.view(torch.uint8).random_(70, 100, generator=gen)
            proj.weight_scale_2.fill_(0.0001)
            proj.input_scale.fill_(0.005)
            proj.quant_method.process_weights_after_loading(proj)
    mlp.down_proj.weight_scale.view(torch.uint8)[0, 0] = 63
    x = torch.randn(257, 6656, device="cuda", dtype=DTYPE, generator=gen)
    sizes = [1, 8, 16, 64, 128, 256, 257]
    expected = [mlp(x[:n]) for n in sizes]
    scale6_ops.pack_model(torch.nn.ModuleList([torch.nn.ModuleDict({"mlp": mlp})]))
    assert mlp.scale6.packed == (True, False)
    for n, ref in zip(sizes, expected):
        assert torch.isfinite(ref).all() and torch.equal(mlp(x[:n]), ref)
    with pytest.raises(RuntimeError, match="export"):
        mlp.state_dict()

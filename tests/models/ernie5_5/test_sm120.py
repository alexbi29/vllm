# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 on SM12x: config schema, backend selection and the DSA sink."""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.transformers_utils.configs.ernie5_5 import Ernie5_5Config

PATTERN = [128] * 7 + [-2]


def test_layer_types_follow_compress_ratios():
    config = Ernie5_5Config(num_hidden_layers=8, compress_ratios=PATTERN)
    assert config.layer_types == ["heavily_compressed_attention"] * 7 + [
        "indexed_attention"
    ]
    assert config.compress_rates["heavily_compressed_attention"] == 128
    # The DSpark draft rewrite keeps the derived views in step.
    config.dspark_target_layer_ids = [5, 6, 7]
    config.dspark_noise_token_id = 1024
    config.to_bundled_dspark_draft()
    assert config.layer_types == ["heavily_compressed_attention"] * 3


@pytest.mark.parametrize(
    ("major", "kv_dtype", "hca", "dsa"),
    [
        (
            12,
            "fp8",
            "Ernie5_5HCAFlashInferSM120Attention",
            "FLASHINFER_MLA_SPARSE_SM120",
        ),
        (
            12,
            "auto",
            "Ernie5_5HCAFlashInferSM120Attention",
            "FLASHINFER_MLA_SPARSE_SM120",
        ),
        (10, "fp8", "Ernie5_5HCAFlashMLAAttention", "FLASHMLA_SPARSE"),
        (10, "auto", "Ernie5_5HCAFlashInferAttention", "FLASHMLA_SPARSE"),
        (9, "fp8", "Ernie5_5HCAFlashMLAAttention", "FLASHMLA_SPARSE"),
    ],
)
def test_attention_selection_by_capability(monkeypatch, major, kv_dtype, hca, dsa):
    from vllm.models.ernie5_5.nvidia import attention

    monkeypatch.setattr(
        attention.current_platform,
        "get_device_capability",
        lambda: SimpleNamespace(major=major, minor=0),
    )
    assert attention.select_ernie5_5_hca_cls(kv_dtype).__name__ == hca
    backend = attention.select_dsa_backend()
    assert backend.get_name() == dsa
    assert backend.supports_sink()


@pytest.mark.parametrize("major", [12, 10])
@pytest.mark.parametrize("max_model_len", [131072, 1048576])
def test_indexer_prefill_rows(monkeypatch, major, max_model_len):
    """FlashInfer SM120 shares no prefill KV-gather workspace with the indexer:
    two contexts instead of FlashMLA's 16-40, so one request always fits."""
    from vllm.models.ernie5_5.nvidia import attention

    monkeypatch.setattr(
        attention.current_platform,
        "get_device_capability",
        lambda: SimpleNamespace(major=major, minor=0),
    )
    monkeypatch.setattr(
        attention, "get_max_prefill_buffer_size", lambda cfg: 40 * max_model_len
    )
    cfg = SimpleNamespace(model_config=SimpleNamespace(max_model_len=max_model_len))
    rows = attention.indexer_prefill_rows(cfg)
    assert rows == (2 if major == 12 else 40) * max_model_len
    assert rows >= max_model_len


def _dequant_fp8_ds_mla(rows: torch.Tensor) -> torch.Tensor:
    """[N, 656] uint8 rows: 512 FP8 NoPE, 4 FP32 scales, 64 BF16 RoPE."""
    n = rows.shape[0]
    nope = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    scales = rows[:, 512:528].contiguous().view(torch.float32)
    rope = rows[:, 528:656].contiguous().view(torch.bfloat16).float()
    nope = (nope.view(n, 4, 128) * scales[:, :, None]).view(n, 512)
    return torch.cat([nope, rope], dim=-1)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() is None
    or current_platform.get_device_capability().major != 12,
    reason="FlashInfer's packed sparse MLA kernels are SM12x only",
)
@pytest.mark.parametrize("num_heads", [32, 64])
def test_flashinfer_sm120_sparse_mla_applies_sink(num_heads):
    """The SM120 DSA path with a sink matches a dequantized reference."""
    from vllm import _custom_ops as ops
    from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )

    if not has_flashinfer_sparse_mla_sm120():
        pytest.skip("FlashInfer without the SM120 sparse MLA API")
    torch.manual_seed(0)
    device = "cuda"
    num_pages, page, topk, num_tokens = 6, 64, 2176, 5
    num_kv = num_pages * page
    kv_c = torch.randn(num_kv, 512, device=device, dtype=torch.bfloat16)
    k_pe = torch.randn(num_kv, 64, device=device, dtype=torch.bfloat16)
    cache = torch.zeros(num_pages, page, 656, device=device, dtype=torch.uint8)
    ops.concat_and_cache_mla(
        kv_c,
        k_pe,
        cache,
        torch.arange(num_kv, device=device),
        kv_cache_dtype="fp8_ds_mla",
        scale=torch.ones(1, device=device),
    )
    q = torch.randn(num_tokens, num_heads, 576, device=device, dtype=torch.bfloat16)
    # Rows of distinct slots, shorter than topk, padded with -1 like the
    # merged indexer + window rows of ERNIE's DSA layers.
    indices = torch.full((num_tokens, topk), -1, device=device, dtype=torch.int32)
    lengths = [1, 17, 128, 200, num_kv]
    for t, n in enumerate(lengths):
        indices[t, :n] = torch.randperm(num_kv, device=device)[:n].int()
    sinks = torch.randn(num_heads, device=device, dtype=torch.float32)
    scale = 576**-0.5

    impl = FlashInferMLASparseSM120Impl.__new__(FlashInferMLASparseSM120Impl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = 512
    impl.qk_nope_head_dim = 192
    impl.qk_rope_head_dim = 64
    impl.scale = scale
    impl.kv_scale_format = "pow2_fp32"
    impl._workspace_buffer = None
    impl.sinks = None
    out_plain = impl._run_mqa_kernel(q, cache, indices).float()
    impl.sinks = sinks
    out_sink = impl._run_mqa_kernel(q, cache, indices).float()

    kv = _dequant_fp8_ds_mla(cache.view(num_kv, 656))
    natural_err, log2_err = 0.0, 0.0
    for t, n in enumerate(lengths):
        k = kv[indices[t, :n].long()]
        scores = (q[t].float() @ k.T) * scale
        lse = torch.logsumexp(scores, dim=1, keepdim=True)
        ref_plain = torch.exp(scores - lse) @ k[:, :512]
        # The sink adds exp(sink) to the denominator only (natural log).
        keep = torch.sigmoid(lse - sinks[:, None])
        # The same sink misread as a base-2 logit.
        keep_log2 = torch.sigmoid(lse - sinks[:, None] * math.log(2))
        # FP8 Q in the kernel bounds the agreement at a few percent.
        for out, ref in ((out_plain[t], ref_plain), (out_sink[t], ref_plain * keep)):
            err = (out - ref).norm() / ref.norm()
            assert err < 5e-2, f"row {t} ({n} keys): relative error {err:.4f}"
        natural_err += (out_sink[t] - ref_plain * keep).norm().item()
        log2_err += (out_sink[t] - ref_plain * keep_log2).norm().item()
    assert natural_err < 0.5 * log2_err, (natural_err, log2_err)
    # The sink must change the result, not just stay within tolerance of it.
    changed = (out_sink - out_plain).norm() / out_plain.norm()
    assert changed > 0.1, f"sink moved the output by only {changed:.4f}"


def test_sm120_backends_accept_adaptive_verification(monkeypatch):
    """Adaptive verification trims verify requests on device: the SM120 DSA
    indexer takes flattened single-token rows, and the SWA and sparse MLA
    builders replay decode graphs of any per-request split up to 1 + drafts."""
    from vllm.v1.attention.backends.mla import indexer
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseSM120Backend,
        FlashInferMLASparseSM120MetadataBuilder,
    )
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadataBuilder,
    )

    monkeypatch.setattr(indexer.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        indexer.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    monkeypatch.setattr(indexer, "has_deep_gemm", lambda: True)
    assert indexer._supports_flattened_device_query_lens()
    assert indexer.DeepseekV32IndexerBackend.supports_device_cpu_query_lens_mismatch()

    assert (
        FlashInferMLASparseSM120Backend.get_builder_cls()
        is FlashInferMLASparseSM120MetadataBuilder
    )
    cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=7, max_num_new_slots_for_drafting=0
        )
    )
    for builder in (
        FlashInferMLASparseSM120MetadataBuilder,
        DeepseekSparseSWAMetadataBuilder,
    ):
        assert builder.get_varlen_cudagraph_max_query_len(cfg, None) == 8


def test_hca_blocks_take_multiples_of_256(monkeypatch):
    """The SM120 HCA backend runs any multiple of 256 tokens per block; the
    knob moves only the HCA spec's block size."""
    from vllm.models.ernie5_5.nvidia import attention
    from vllm.v1.attention.backend import MultipleOf

    backend = attention.Ernie5_5HCAFlashInferSM120Attention.backend_cls
    assert backend is attention.Ernie5_5HCAFlashInferSM120Backend
    assert backend.get_name() == "FLASHINFER_MLA_SPARSE_DSV4"
    (sizes,) = backend.get_supported_kernel_block_sizes()
    assert isinstance(sizes, MultipleOf) and sizes.base == 256

    spec = SimpleNamespace(block_size=256, page_size_bytes=1728)
    layer_config = SimpleNamespace(spec=spec)
    monkeypatch.setattr(
        attention.dataclasses,
        "replace",
        lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw}),
    )
    assert attention.hca_page(layer_config, 1024).spec.block_size == 1024
    with pytest.raises(ValueError, match="multiple of 256"):
        attention.hca_page(layer_config, 640)


@pytest.mark.parametrize("row_aligned", [False, True])
def test_dsa_backend_block_alignment(monkeypatch, row_aligned):
    """`ernie5_5_dsa_row_aligned` selects a DSA backend that aligns pool blocks
    to one cache row; otherwise the parent's 64-row page."""
    from vllm.models.ernie5_5.nvidia import attention
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse

    monkeypatch.setattr(
        attention.current_platform,
        "get_device_capability",
        lambda: SimpleNamespace(major=12, minor=0),
    )
    align = lambda spec, rows: rows  # noqa: E731
    monkeypatch.setattr(attention, "align_blocks_to_rows", align)
    monkeypatch.setattr(flashinfer_mla_sparse, "align_blocks_to_rows", align)
    backend = attention.select_dsa_backend(row_aligned)
    assert backend.get_name() == "FLASHINFER_MLA_SPARSE_SM120"
    assert issubclass(backend, attention.FlashInferMLASparseSM120Backend)
    assert backend.customize_spec(None) == (1 if row_aligned else 64)


@pytest.mark.parametrize("block_size", [-256, 300])
def test_hca_block_size_config_validation(block_size):
    from vllm.config import VllmConfig
    from vllm.config.kernel import KernelConfig

    kernel_config = KernelConfig(ernie5_5_hca_block_size=block_size)
    with pytest.raises(ValueError, match="multiple of 256"):
        kernel_config.set_platform_defaults(VllmConfig())


def test_ernie_kernel_config_is_part_of_the_compile_hash():
    """The options change compiled graphs or KV layouts, so they key the cache."""
    from vllm.config.kernel import KernelConfig

    base = KernelConfig().compile_factors()
    for field, value in (
        ("embed_tokens_host", True),
        ("ernie5_5_embed_tokens_host", True),
        ("ernie5_5_vha_bf16_reduce", True),
        ("ernie5_5_hca_block_size", 1024),
        ("ernie5_5_dsa_row_aligned", True),
    ):
        assert KernelConfig(**{field: value}).compile_factors() != base, field


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() is None
    or current_platform.get_device_capability().major != 12,
    reason="FlashInfer's packed sparse MLA kernels are SM12x only",
)
def test_flashinfer_sm120_one_row_pages_address_the_same_rows():
    """Row-aligned pool blocks leave flat rows that 64-row pages cannot tile;
    one-row pages read the same rows. Prefill-sized batches match bitwise;
    decode-sized ones (runtime page-size kernels) to BF16 rounding."""
    from vllm import _custom_ops as ops
    from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )

    if not has_flashinfer_sparse_mla_sm120():
        pytest.skip("FlashInfer without the SM120 sparse MLA API")
    torch.manual_seed(0)
    device, heads, topk, num_kv = "cuda", 32, 2176, 64 * 256
    rows = torch.zeros(num_kv, 656, device=device, dtype=torch.uint8)
    ops.concat_and_cache_mla(
        torch.randn(num_kv, 512, device=device, dtype=torch.bfloat16),
        torch.randn(num_kv, 64, device=device, dtype=torch.bfloat16),
        rows.view(-1, 1, 656),
        torch.arange(num_kv, device=device),
        kv_cache_dtype="fp8_ds_mla",
        scale=torch.ones(1, device=device),
    )
    impl = FlashInferMLASparseSM120Impl.__new__(FlashInferMLASparseSM120Impl)
    impl.num_heads, impl.kv_lora_rank = heads, 512
    impl.qk_nope_head_dim, impl.qk_rope_head_dim = 192, 64
    impl.scale, impl.kv_scale_format = 576**-0.5, "pow2_fp32"
    impl._workspace_buffer = None
    impl.sinks = torch.randn(heads, device=device, dtype=torch.float32)
    for num_tokens in (1, 8, 64, 80, 512):
        q = torch.randn(num_tokens, heads, 576, device=device, dtype=torch.bfloat16)
        indices = torch.full((num_tokens, topk), -1, device=device, dtype=torch.int32)
        for t in range(num_tokens):
            n = int(torch.randint(1, topk + 1, ()))
            indices[t, :n] = torch.randperm(num_kv, device=device)[:n].int()
        ref = impl._run_mqa_kernel(q, rows.view(-1, 64, 656), indices).float()
        out = impl._run_mqa_kernel(q, rows.view(-1, 1, 656), indices).float()
        if num_tokens > 64 or num_tokens == 1:
            assert torch.equal(out, ref), num_tokens
        else:
            assert (out - ref).norm() / ref.norm() < 1e-2, num_tokens

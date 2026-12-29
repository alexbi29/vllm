# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM12x split-KV attention for sliding-window and verification queries."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ),
        reason="SM12x only",
    ),
]


@pytest.mark.parametrize("window", [-1, 2047])
@pytest.mark.parametrize("page", [64, 256])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("fp8", [False, True])
def test_device_query_lengths_match_reference(window, page, graph, fp8):
    """Uneven per-request lengths, also when a graph captured with full-length
    requests replays them: lengths come from the device query_start_loc."""
    from vllm.v1.attention.ops.sm120_swa_splitkv import (
        SM120_SPLITKV_MAX_QUERY_LEN,
        sm120_swa_gqa_splitkv_attention,
    )

    generator = torch.Generator("cuda").manual_seed(0)
    heads, kv_heads, dim, requests = 32, 2, 128, 4
    longest = SM120_SPLITKV_MAX_QUERY_LEN
    tokens = 32
    context = [40, 3000, 777, 2500]
    pages = [-(-(c + longest) // page) for c in context]
    table = torch.zeros((requests, max(pages)), dtype=torch.int32, device="cuda")
    order = torch.randperm(sum(pages), device="cuda", generator=generator).int()
    start = 0
    for i, count in enumerate(pages):
        table[i, :count] = order[start : start + count]
        start += count
    shape = (sum(pages), page, kv_heads, dim)
    k, v, q = (
        torch.randn(s, device="cuda", generator=generator).to(torch.bfloat16)
        for s in (shape, shape, (tokens, heads, dim))
    )
    k_scale = v_scale = None
    k_ref, v_ref = k, v
    if fp8:
        # Different scales catch a K/V mix-up; the reference reads the stored values.
        k_scale = torch.tensor(1 / 64, device="cuda")
        v_scale = torch.tensor(1 / 32, device="cuda")
        k, v = (
            (x.float() / scale).to(torch.float8_e4m3fn)
            for x, scale in ((k, k_scale), (v, v_scale))
        )
        k_ref, v_ref = (
            (x.float() * scale).to(torch.bfloat16)
            for x, scale in ((k, k_scale), (v, v_scale))
        )
    lengths = torch.zeros(requests, dtype=torch.int32, device="cuda")
    offsets = torch.zeros(requests + 1, dtype=torch.int32, device="cuda")
    total = torch.zeros(requests, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    def set_lengths(values):
        lengths.copy_(torch.tensor(values, device="cuda"))
        offsets[1:].copy_(lengths.cumsum(0))
        total.copy_(torch.tensor(context, device="cuda") + lengths)

    def run():
        sm120_swa_gqa_splitkv_attention(
            q=q,
            k_cache=k,
            v_cache=v,
            out=out,
            cu_seqlens_q=offsets,
            seqused_k=total,
            block_table=table,
            max_seqlen_q=longest,
            softmax_scale=dim**-0.5,
            window_left=window,
            causal=True,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    set_lengths([8, 8, 8, 8])
    run()
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            run()
        replay = captured.replay
    else:
        replay = run
    for values in ([8, 8, 8, 8], [1, 16, 4, 11], [16, 1, 1, 14], [2, 3, 0, 1]):
        set_lengths(values)
        replay()
        row = 0
        for i, count in enumerate(values):
            length = context[i] + count
            position = torch.arange(length, device="cuda")
            rows = table[i].long()[position // page], position % page
            keys, vals = (
                x[rows].double().repeat_interleave(16, 1) for x in (k_ref, v_ref)
            )
            query = q[row : row + count].double()
            score = torch.einsum("qhd,khd->hqk", query, keys) * dim**-0.5
            last = context[i] + torch.arange(count, device="cuda")
            distance = last[:, None] - position[None, :]
            hidden = distance < 0
            if window >= 0:
                hidden |= distance > window
            score.masked_fill_(hidden, -torch.inf)
            expected = torch.einsum("hqk,khd->qhd", score.softmax(-1), vals)
            torch.testing.assert_close(
                out[row : row + count].double(), expected, rtol=0, atol=2e-2
            )
            row += count


@pytest.mark.parametrize("window", [None, 2048])
@pytest.mark.parametrize("queries", [1, 16, 600])
def test_fp8_kv_triton_backend_routes_here(monkeypatch, window, queries):
    """FP8 KV selects the Triton backend: decode, verification and prefill must
    take this kernel, with a BF16 query, and match the unified kernel."""
    from types import SimpleNamespace

    import vllm.v1.attention.backends.triton_attn as triton_attn

    generator = torch.Generator("cuda").manual_seed(0)
    heads, kv_heads, dim, page, length = 32, 2, 128, 64, 3000
    pages = -(-length // page)
    impl = triton_attn.TritonAttentionImpl(
        heads, dim, dim**-0.5, kv_heads, None, window, "fp8"
    )
    assert not impl.supports_quant_query_input
    layer = SimpleNamespace(
        _q_scale=torch.tensor(1.0, device="cuda"),
        _k_scale=torch.tensor(1 / 64, device="cuda"),
        _v_scale=torch.tensor(1 / 32, device="cuda"),
        use_mm_prefix=False,
    )
    # Logical (blocks, KV heads, block size, K then V).
    cache = torch.randn(
        (pages, kv_heads, page, 2 * dim), device="cuda", generator=generator
    )
    cache = (cache * 48).to(torch.float8_e4m3fn)
    query = torch.randn((queries, heads, dim), device="cuda", generator=generator).to(
        torch.bfloat16
    )
    segments = (16, heads, 16)
    metadata = triton_attn.TritonAttentionMetadata(
        num_actual_tokens=queries,
        max_query_len=queries,
        query_start_loc=torch.tensor([0, queries], dtype=torch.int32, device="cuda"),
        max_seq_len=length,
        seq_lens=torch.tensor([length], dtype=torch.int32, device="cuda"),
        block_table=torch.arange(pages, dtype=torch.int32, device="cuda")[None],
        causal=True,
        seq_threshold_3D=64,
        num_par_softmax_segments=16,
        softmax_segm_output=torch.empty((*segments, dim), device="cuda"),
        softmax_segm_max=torch.empty(segments, device="cuda"),
        softmax_segm_expsum=torch.empty(segments, device="cuda"),
    )
    calls = []
    split = triton_attn.sm120_swa_gqa_splitkv_attention
    monkeypatch.setattr(
        triton_attn,
        "sm120_swa_gqa_splitkv_attention",
        lambda **kwargs: (calls.append(kwargs["max_seqlen_q"]), split(**kwargs)),
    )

    def run():
        out = torch.empty_like(query)
        impl.forward(layer, query, None, None, cache, metadata, out)
        return out

    routed = run()
    assert calls == [queries]
    impl._can_use_sm120_splitkv = False
    unified = run()
    assert calls == [queries]
    torch.testing.assert_close(routed, unified, rtol=0, atol=1e-2)


@pytest.mark.parametrize(
    "prefilling, widths",
    [
        ([False, False], [16, 16]),
        ([True, False], [16, 16]),
        ([False, True], [16, 16]),
        ([True, True], [16, 16]),
        ([False, False], [0, 1]),
        ([False, True], [0, 1]),
    ],
)
def test_invariant_global_verification_matches_decode(
    monkeypatch, dist_init, prefilling, widths
):
    """A short prompt and a verification can have identical query lengths."""
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionBackend,
        FlashAttentionMetadataBuilder,
    )
    from vllm.v1.attention.ops.sm120_swa_splitkv import sm120_swa_gqa_splitkv_attention
    from vllm.v1.kv_cache_interface import AttentionSpec

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device = torch.device("cuda")
    scale = 128**-0.5
    config = create_vllm_config("Qwen/Qwen3-1.7B", block_size=256)
    spec = AttentionSpec(
        block_size=256, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    with set_current_vllm_config(config):
        layer = Attention(
            32,
            128,
            scale,
            num_kv_heads=2,
            prefix="model.layers.0.attn",
            attn_backend=FlashAttentionBackend,
        )
        builder = FlashAttentionMetadataBuilder(
            spec, [layer.layer_name], config, device
        )

        def build(lens, lengths, flags):
            cm = create_common_attn_metadata(
                BatchSpec(lens, lengths), 256, device, arange_block_indices=True
            )
            cm.is_prefilling = torch.tensor(flags, device="cpu")
            return builder.build(0, cm)

        gen = torch.Generator(device).manual_seed(29)
        kv = torch.randn((2, 2, 256, 256), device=device, generator=gen).bfloat16()
        q = torch.randn((32, 32, 128), device=device, generator=gen).bfloat16()
        # Both requests extend a cached prefix. Preserve short prefills, and
        # compare verification against successive one-token decode calls.
        md = build([64, 64], widths, prefilling)
        if widths[0] == 0:
            # A padded batch with an inactive request before the live row.
            md.num_actual_tokens = 2
            single = build([64], [1], [prefilling[1]])
            actual = layer.impl.forward(
                layer, q, None, None, kv, md, output=torch.empty_like(q)
            )
            expected = layer.impl.forward(
                layer, q[:1], None, None, kv[1:], single, output=torch.empty_like(q[:1])
            )
            torch.testing.assert_close(actual[:1], expected, rtol=0, atol=0)
            return
        out = layer.impl.forward(
            layer, q, None, None, kv, md, output=torch.empty_like(q)
        )
        expected = torch.empty_like(q)
        k, v = kv.transpose(1, 2).split(128, dim=-1)
        sm120_swa_gqa_splitkv_attention(
            q,
            k,
            v,
            expected,
            md.query_start_loc,
            md.seq_lens,
            md.block_table,
            max_seqlen_q=16,
            softmax_scale=scale,
            window_left=-1,
            batch_invariant=True,
        )
        for j, prefill in enumerate(prefilling):
            if prefill:
                continue
            for t in range(16):
                i = j * 16 + t
                single = build([49 + t], [1], [False])
                layer.impl.forward(
                    layer,
                    q[i : i + 1],
                    None,
                    None,
                    kv[j : j + 1],
                    single,
                    output=expected[i : i + 1],
                )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_invariant_speculative_logprobs(tmp_path, monkeypatch, vllm_runner):
    """Force real multi-row verification by including every possible next ID."""
    from transformers import LlamaConfig, LlamaForCausalLM

    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    # Keep process-wide invariant operator registrations out of other tests.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        LlamaForCausalLM(config).save_pretrained(tmp_path)

    def run(spec):
        with vllm_runner(
            str(tmp_path),
            dtype="bfloat16",
            attention_config={
                "backend": "FLASH_ATTN",
            },
            max_model_len=192,
            max_num_seqs=1,
            max_num_batched_tokens=192,
            block_size=256,
            enforce_eager=True,
            kv_cache_memory_bytes=32 << 20,
            gpu_memory_utilization=0.05,
            skip_tokenizer_init=True,
            disable_log_stats=False,
            speculative_config=spec,
        ) as runner:
            out = runner.llm.generate(
                {"prompt_token_ids": list(range(128))},
                SamplingParams(
                    temperature=0,
                    max_tokens=8,
                    logprobs=4,
                    detokenize=False,
                    ignore_eos=True,
                ),
            )[0].outputs[0]
            if spec:
                metrics = {m.name: m for m in runner.llm.get_metrics()}
                assert metrics["vllm:spec_decode_num_draft_tokens"].value > 0
            assert len(out.token_ids) == 8
            return out.token_ids, out.logprobs

    assert run(None) == run(
        {
            "method": "ngram",
            "prompt_lookup_min": 1,
            "prompt_lookup_max": 2,
            "num_speculative_tokens": 3,
        }
    )

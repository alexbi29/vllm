# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With `prefill_context_kv_only`, a DFlash-based drafter frees the weights
outside its draft model's `context_kv_modules()`. The context K/V it stores
must not change."""

import pytest
import torch
from torch import nn

from vllm.config import KVTransferConfig, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode import init_speculator

NUM_CONTEXT_TOKENS = 37


def _load_speculator(target: str, draft: str, method: str, k: int):
    vllm_config = EngineArgs(
        model=target,
        speculative_config={
            "method": method,
            "model": draft,
            "num_speculative_tokens": k,
            "prefill_context_kv_only": True,
        },
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"shared_storage_path": "local_storage"},
        ),
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=1024,
        max_num_seqs=8,
        enforce_eager=True,
    ).create_engine_config()
    model_config = vllm_config.model_config
    vocab_size = model_config.get_vocab_size()
    hidden_size = model_config.get_hidden_size()
    device = torch.device("cuda")
    with set_current_vllm_config(vllm_config):
        speculator = init_speculator(vllm_config, device, req_states=None)
        # Drafts share only the embedding and the LM head with the target.
        target_model = nn.Module()
        target_model.model = nn.Module()
        with device:
            target_model.model.embed_tokens = VocabParallelEmbedding(
                vocab_size, hidden_size, params_dtype=model_config.dtype
            )
            target_model.lm_head = ParallelLMHead(
                vocab_size, hidden_size, params_dtype=model_config.dtype
            )
        speculator.load_model(target_model)
    return speculator, target_model


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    ("target", "draft", "method", "k"),
    [
        # DFlashQwen3Model's list, which DSpark, DFlash2 and XPress return too.
        ("Qwen/Qwen3-8B", "z-lab/Qwen3-8B-DFlash-b16", "dflash", 16),
        # A draft model with its own context K/V path and list.
        ("google/gemma-4-12B-it", "deepseek-ai/dspark_gemma4_12b_block7", "dspark", 7),
    ],
)
def test_freeing_keeps_context_kv(dist_init, monkeypatch, target, draft, method, k):
    speculator, target_model = _load_speculator(target, draft, method, k)
    model = speculator.model
    attn_layers = model.model._attn_layers

    def context_kv() -> list[torch.Tensor]:
        written: list[torch.Tensor] = []
        for attn in attn_layers:
            monkeypatch.setattr(
                attn.impl,
                "do_kv_cache_update",
                lambda layer, key, value, kv_cache, slots: written.extend(
                    (key.clone(), value.clone())
                ),
            )
        generator = torch.Generator("cuda").manual_seed(0)
        target_states = torch.randn(
            NUM_CONTEXT_TOKENS,
            model.model.fc.input_size,
            generator=generator,
            device="cuda",
            dtype=speculator.dtype,
        )
        positions = torch.arange(NUM_CONTEXT_TOKENS, device="cuda")
        model.precompute_and_store_context_kv(
            model.combine_hidden_states(target_states), positions, positions
        )
        return written

    with torch.inference_mode():
        before = context_kv()
        speculator.free_unused_weights(target_model)
        assert any(param.numel() == 0 for param in model.parameters())
        after = context_kv()

    assert len(before) == len(after) == 2 * len(attn_layers)
    assert all(torch.equal(b, a) for b, a in zip(before, after))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_writer_passes_and_refills_ratios(monkeypatch):
    """`ContextKVWriter` forwards the FP32 shard ratios to the fused store:
    content matches the direct kernel, an unchanged configuration does not
    rebuild the pointer tables, and an in-place refill (as `refill_derived`
    does on reload) is visible to a captured graph replay."""
    from types import SimpleNamespace

    from vllm import _custom_ops as ops
    from vllm.models.common.ops import draft_context_kv
    from vllm.models.common.ops.draft_context_kv import ContextKVWriter

    torch.manual_seed(42)
    rows, layers, heads, dim, page = 64, 2, 2, 128, 16
    kv = torch.randn(rows, layers, 2, heads, dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(layers, dim, device="cuda", dtype=kv.dtype)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64)
    angles = torch.randn(rows, dim // 2, device="cuda")
    rope = torch.cat((angles.cos(), angles.sin()), -1).to(kv.dtype)
    ratios = torch.tensor([0.5, 0.5, 1.0, 1.0], device="cuda", dtype=torch.float32)
    slots = positions.contiguous()
    slots[2::4] = -1
    shape = ((rows + page - 1) // page, layers, heads, page, 2 * dim)
    storage = torch.zeros(shape, device="cuda", dtype=kv.dtype)
    caches = list(storage.unbind(1))
    attns = [
        SimpleNamespace(
            kv_cache=caches[i],
            kv_cache_dtype="bfloat16",
            attn_backend=SimpleNamespace(get_name=lambda: "FLASH_ATTN"),
            impl=SimpleNamespace(dcp_world_size=1),
            kv_sharing_target_layer_name=None,
        )
        for i in range(layers)
    ]
    writer = ContextKVWriter()
    h2d_calls = []

    original_h2d = draft_context_kv.async_tensor_h2d

    def counting_h2d(addr, device, dtype):
        h2d_calls.append(len(addr))
        return original_h2d(addr, device, dtype)

    monkeypatch.setattr(draft_context_kv, "async_tensor_h2d", counting_h2d)

    def run():
        writer(attns, kv, weight, positions, rope, slots, 1e-6, ratios)

    # Direct kernel reference: the staged path with the ratio applied to K
    # before its norm and to V before the store.
    staged = kv.permute(2, 1, 0, 3, 4).contiguous()
    keys = torch.empty_like(staged[0])
    for layer in range(layers):
        key = staged[0][layer].float() * ratios[2 * layer]
        key = (
            key
            * torch.rsqrt((key * key).mean(-1, keepdim=True) + 1e-6)
            * weight[layer].float()
        )
        keys[layer] = key
    ops.rotary_embedding(
        positions.repeat(layers),
        keys.view(layers * rows, -1),
        None,
        dim,
        rope,
        True,
    )
    expected = torch.zeros(shape, device="cuda", dtype=kv.dtype)
    valid = slots >= 0
    ids = slots[valid]
    for layer in range(layers):
        expected[ids // page, layer, :, ids % page, :dim] = keys[layer][valid].to(
            kv.dtype
        )
        expected[ids // page, layer, :, ids % page, dim:] = (
            staged[1][layer].float() * ratios[2 * layer + 1]
        )[valid].to(kv.dtype)

    run()
    written = torch.zeros(shape, dtype=torch.bool, device="cuda")
    for slot in slots[valid]:
        written[slot // page, :, :, slot % page, :] = True
    torch.testing.assert_close(
        storage[written], expected[written], rtol=0.01, atol=0.015625
    )
    assert torch.equal(storage[~written], torch.zeros_like(storage[~written]))
    assert len(h2d_calls) == 1

    # Unchanged configuration: no pointer-table rebuild, no extra H2D copy.
    run()
    assert len(h2d_calls) == 1

    # In-place ratio refill is visible to a captured graph replay.
    storage.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    eager_old = storage.clone()
    ratios.mul_(1.5)
    run()
    eager_new = storage.clone()
    assert not torch.equal(eager_new, eager_old)
    storage.zero_()
    graph.replay()
    torch.testing.assert_close(storage, eager_new, rtol=0, atol=0)

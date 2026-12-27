# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/baidu/vLLM-ERNIE @ ba322a5634 (Apache-2.0):
# src/vllm_ernie/models/ernie5_5/nvidia/attention.py
"""HCA and DSA attention for ERNIE 5 (NVIDIA)."""

import copy
import dataclasses
import functools
from typing import TYPE_CHECKING, ClassVar, cast

import torch
from torch import nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    CacheConfig,
    VllmConfig,
    get_current_vllm_config,
    get_layers_from_vllm_config,
)
from vllm.config.cache import CacheDType
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import downcast_to_mxfp
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.models.deepseek_v4.common.ops.fused_indexer_q import MXFP4_BLOCK_SIZE
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferMLAAttention,
    DeepseekV4FlashInferMLASparseBackend,
    DeepseekV4FlashInferSM120Attention,
)
from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.ernie5_5 import Ernie5_5Config
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    get_num_sms,
    get_paged_mqa_logits_metadata,
    get_tma_aligned_size,
    has_deep_gemm,
)
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
)
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseBackend,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerMetadataBuilder,
    dsa_indexer_uses_fp4,
    get_max_prefill_buffer_size,
)
from vllm.v1.attention.backends.mla.sparse_utils import align_blocks_to_rows
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
from vllm.v1.kv_cache_layout import KVCacheLayout

from .flashindexer import FLASHINDEXER_TOPK_HEADS, flashindexer_context
from .indexer_fused_topk import (
    FusedTopkConfig,
    PrefillChunkSlices,
    build_fused_topk_config,
    fused_topk_context,
    select_split_config,
    split_prefill_chunks,
    warmup_fused_topk,
)
from .quant_config import keeps_fp8_wo_a

logger = init_logger(__name__)

VHA_RANK = 16
# FlashMLA sparse and the paged MQA logits kernels both use 64-token pages.
DSA_BLOCK_SIZE = 64
INDEXER_QUANT_BLOCK = 128


def hadamard_rows(x: torch.Tensor) -> torch.Tensor:
    """Hadamard transform per row, zero-padded around a hadacore tail overrun."""
    num_rows = x.shape[0]
    pad = -num_rows % max(1, 512 // x.shape[1])
    if pad:
        x = nn.functional.pad(x, (0, 0, 0, pad))
    return ops.hadacore_transform(x, inplace=False)[:num_rows]


def _check_attn_tp(config: Ernie5_5Config) -> None:
    tp_size = get_tensor_model_parallel_world_size()
    for name in ("o_groups", "num_attention_heads", "hybrid_mla_num_attention_heads"):
        if getattr(config, name) % tp_size:
            raise ValueError(
                f"ERNIE 5.5 attention TP size {tp_size} must divide "
                f"{name}={getattr(config, name)}."
            )


class VHAPostMix(nn.Module):
    """Head mixing `o[h] <- sum_g m[h, g] * o[g]` with `m = I + V @ U^T`."""

    def __init__(self, num_heads: int, rank: int = VHA_RANK) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.bf16_reduce = (
            get_current_vllm_config().kernel_config.ernie5_5_vha_bf16_reduce
        )
        num_local_heads = num_heads // self.tp_size
        self.U = nn.Parameter(torch.zeros(num_local_heads, rank), requires_grad=False)
        self.V = nn.Parameter(torch.zeros(num_local_heads, rank), requires_grad=False)
        for param in (self.U, self.V):
            set_weight_attrs(param, {"weight_loader": self._load_local_heads})
        if self.tp_size == 1:
            self.register_buffer("m", torch.eye(num_heads), persistent=False)

    def _load_local_heads(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        rows = param.shape[0]
        param.data.copy_(loaded[self.tp_rank * rows : (self.tp_rank + 1) * rows])

    def fold(self) -> None:
        if self.tp_size != 1:
            return
        # Recomputed from U/V each time so repeated calls and weight
        # reloads stay idempotent; in place to keep CUDA graph addresses.
        eye = torch.eye(self.U.shape[0], dtype=self.U.dtype, device=self.U.device)
        self.m.copy_(torch.addmm(eye, self.V, self.U.t()))

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        # o: [num_tokens, num_local_heads, head_dim]
        if self.tp_size == 1:
            return torch.matmul(self.m, o)
        # TP: o + V @ all_reduce(U^T @ o) over this rank's heads, in fp32.
        # The reduced tensor is rank x head_dim per token, ~6x a hidden-state
        # all-reduce, and over PCIe it dominates TP2 prefill; the opt-in BF16
        # reduce halves it. Each rank still accumulates in fp32; the BF16
        # rounding (2^-9) is far below the FP8 quantization of `o` that follows.
        num_tokens = o.shape[0]
        u = self.U.t().expand(num_tokens, -1, -1)
        z = torch.bmm(u, o, out_dtype=torch.float32)
        if self.bf16_reduce:
            z = tensor_model_parallel_all_reduce(z.to(torch.bfloat16)).float()
        else:
            z = tensor_model_parallel_all_reduce(z)
        v = self.V.float().expand(num_tokens, -1, -1)
        return torch.bmm(v, z).add_(o).to(o.dtype)


def fold_vha(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, VHAPostMix):
            module.fold()


@triton.jit
def _vha_inv_rope_quant_kernel(
    o_ptr,
    m_ptr,
    positions_ptr,
    cos_sin_ptr,
    out_ptr,
    scale_ptr,
    num_tokens,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    out_stride_group,
    scale_stride_group,
    scale_stride_k,
    NUM_HEADS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # One program per (token, 128-wide chunk of every head).
    tok = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    heads = tl.arange(0, NUM_HEADS)
    group = heads // HEADS_PER_GROUP
    head_in_group = heads % HEADS_PER_GROUP
    # Byte `chunk` of each head's packed int32 UE8M0 scale (little endian).
    scale_idx = group * scale_stride_group + head_in_group * scale_stride_k + tok
    scale_bytes = scale_ptr + scale_idx * 4 + chunk
    if tok >= num_tokens:
        # TMA-aligned padding rows of the scale buffer.
        tl.store(scale_bytes, tl.zeros((NUM_HEADS,), dtype=tl.uint8))
        return
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(
        o_ptr + tok * o_stride_token + heads[:, None] * o_stride_head + cols[None, :]
    )
    mix = tl.load(m_ptr + heads[:, None] * NUM_HEADS + heads[None, :])
    # Head mixing with fp32 accumulation, then inverse RoPE on interleaved pairs.
    y = tl.dot(mix.to(x.dtype), x, out_dtype=tl.float32)
    if chunk * BLOCK + BLOCK > NOPE_DIM:
        rope = chunk * (BLOCK // 2) + tl.arange(0, BLOCK // 2) - NOPE_DIM // 2
        is_rope = rope >= 0
        pos = tl.load(positions_ptr + tok)
        cs = cos_sin_ptr + pos * cache_stride_pos + tl.maximum(rope, 0)
        cos = tl.load(cs, mask=is_rope, other=1.0)[None, :]
        sin = tl.load(cs + HALF_ROPE, mask=is_rope, other=0.0)[None, :]
        y_even, y_odd = tl.split(tl.reshape(y, (NUM_HEADS, BLOCK // 2, 2)))
        y = tl.reshape(
            tl.join(y_even * cos + y_odd * sin, y_odd * cos - y_even * sin),
            (NUM_HEADS, BLOCK),
        )
    # Per-(head, 128) UE8M0 scale, as fused_inv_rope_fp8_quant.
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10)
    scale = tl.math.exp2(tl.ceil(tl.log2(amax * (1.0 / FP8_MAX))))
    y_q = tl.clamp(y / scale[:, None], -FP8_MAX, FP8_MAX)
    out_rows = out_ptr + group * out_stride_group + tok * HEADS_PER_GROUP * HEAD_DIM
    out_rows += head_in_group * HEAD_DIM
    tl.store(out_rows[:, None] + cols[None, :], y_q.to(tl.float8e4nv))
    exp_byte = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
    tl.store(scale_bytes, exp_byte.to(tl.uint8))


def vha_inv_rope_fp8_quant(
    o: torch.Tensor,
    mix: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_groups: int,
    nope_dim: int,
    rope_dim: int,
) -> QuantizedActivation:
    """VHA head mixing + `fused_inv_rope_fp8_quant` (SM100 layout) in one kernel."""
    num_tokens, num_heads, head_dim = o.shape
    block = 128
    heads_per_group = num_heads // n_groups
    assert head_dim == nope_dim + rope_dim and head_dim == 4 * block
    assert o.stride(-1) == 1 and nope_dim % 2 == 0
    width = heads_per_group * head_dim
    out = torch.empty(
        (n_groups, num_tokens, width), dtype=torch.float8_e4m3fn, device=o.device
    )
    aligned = get_tma_aligned_size(num_tokens, torch.int32.itemsize)
    scale = torch.empty(
        (n_groups, heads_per_group, aligned), dtype=torch.int32, device=o.device
    )
    if aligned:
        _vha_inv_rope_quant_kernel[(aligned, head_dim // block)](
            o,
            mix,
            positions,
            cos_sin_cache,
            out,
            scale.view(torch.uint8),
            num_tokens,
            o.stride(0),
            o.stride(1),
            cos_sin_cache.stride(0),
            out.stride(0),
            scale.stride(0),
            scale.stride(1),
            NUM_HEADS=num_heads,
            HEADS_PER_GROUP=heads_per_group,
            HEAD_DIM=head_dim,
            NOPE_DIM=nope_dim,
            HALF_ROPE=rope_dim // 2,
            BLOCK=block,
            FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
            num_warps=4,
        )
    return QuantizedActivation(
        data=out.transpose(0, 1),
        scale=scale.permute(2, 0, 1)[:num_tokens],
        orig_dtype=o.dtype,
        orig_shape=out.transpose(0, 1).shape,
        quant_key=kFp8Dynamic128Sym,
    )


@triton.jit
def _sigmoid_mul_quant_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    scale_ptr,
    num_rows,
    x_stride,
    gate_stride,
    scale_stride_k,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # One program per (BLOCK_M rows, 4 quant groups = one packed scale int32).
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < num_rows
    rows = rows.to(tl.int64)
    cols = tl.program_id(0) * 4 * BLOCK + tl.arange(0, 4 * BLOCK)
    mask = row_mask[:, None] & (cols < HIDDEN)[None, :]
    x = tl.load(x_ptr + rows[:, None] * x_stride + cols[None, :], mask=mask, other=0.0)
    g = tl.load(
        gate_ptr + rows[:, None] * gate_stride + cols[None, :], mask=mask, other=0.0
    )
    # Same bf16 roundings as `x * torch.sigmoid(gate)`.
    s = tl.sigmoid(g.to(tl.float32)).to(x.dtype).to(tl.float32)
    y = (x.to(tl.float32) * s).to(x.dtype).to(tl.float32)
    y = tl.reshape(y, (BLOCK_M, 4, BLOCK))
    amax = tl.maximum(tl.max(tl.abs(y), axis=2), 1e-10)
    exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
    y_q = tl.clamp(y * tl.math.exp2(-exponent)[:, :, None], -FP8_MAX, FP8_MAX)
    tl.store(
        out_ptr + rows[:, None] * HIDDEN + cols[None, :],
        tl.reshape(y_q, (BLOCK_M, 4 * BLOCK)).to(out_ptr.dtype.element_ty),
        mask=mask,
    )
    shifts = tl.arange(0, 4) * 8
    packed = tl.sum((exponent.to(tl.int32) + 127) << shifts[None, :], axis=1)
    tl.store(scale_ptr + tl.program_id(0) * scale_stride_k + rows, packed, row_mask)


def sigmoid_mul_quant_fp8(
    x: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`x * sigmoid(gate)` as 1x128 UE8M0 FP8 with DeepGEMM-packed scales."""
    block = 128
    num_rows, hidden = x.shape
    assert gate.shape == x.shape and hidden % (4 * block) == 0
    assert x.stride(-1) == 1 and gate.stride(-1) == 1
    out = torch.empty((num_rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    packs = hidden // (4 * block)
    aligned = get_tma_aligned_size(num_rows, torch.int32.itemsize)
    scale = torch.empty_strided(
        (num_rows, packs), (1, aligned), dtype=torch.int32, device=x.device
    )
    block_m = 4
    if num_rows:
        _sigmoid_mul_quant_kernel[(packs, triton.cdiv(num_rows, block_m))](
            x,
            gate,
            out,
            scale,
            num_rows,
            x.stride(0),
            gate.stride(0),
            scale.stride(1),
            HIDDEN=hidden,
            BLOCK=block,
            BLOCK_M=block_m,
            FP8_MAX=torch.finfo(torch.float8_e4m3fn).max,
            num_warps=4,
        )
    return out, scale


class GatedDeepGemmLinear:
    """`linear(x * sigmoid(gate))` with the gate fused into the input FP8 quant."""

    def __init__(self, linear: nn.Module, kernel) -> None:
        self.linear = linear
        self.kernel = kernel

    @classmethod
    def wrap(cls, linear: nn.Module) -> "GatedDeepGemmLinear | None":
        from vllm.model_executor.kernels.linear.fp8.deep_gemm import (
            DeepGemmFp8BlockLinearKernel,
        )

        kernel = getattr(linear.quant_method, "fp8_linear", None)
        # The fused quant writes packed int32 UE8M0 scales (SM100/SM120 only;
        # Hopper takes float32 scales).
        if (
            get_tensor_model_parallel_world_size() != 1
            or not isinstance(kernel, DeepGemmFp8BlockLinearKernel)
            or not kernel.use_deep_gemm_e8m0
            or DeepGemmQuantScaleFMT.from_oracle() != DeepGemmQuantScaleFMT.UE8M0
            or linear.input_size % 512
        ):
            return None
        return cls(linear, kernel)

    def __call__(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        q, scale = sigmoid_mul_quant_fp8(x, gate)
        params = self.kernel._get_layer_params(self.linear)
        return self.kernel.apply_block_scaled_mm(
            A=q, B=params.weight, As=scale, Bs=params.block_scale
        )


if TYPE_CHECKING:
    # The mixin only ever precedes a DeepseekV4Attention subclass.
    _HCAAttentionBase = DeepseekV4Attention
else:
    _HCAAttentionBase = object


class Ernie5_5HCAAttentionMixin(_HCAAttentionBase):
    """Adds the ERNIE 5 gate and VHA to an HCA attention class."""

    def __init__(self, vllm_config: VllmConfig, prefix: str, **kwargs) -> None:
        _check_attn_tp(vllm_config.model_config.hf_config)
        super().__init__(vllm_config, prefix, **kwargs)  # type: ignore[call-arg]
        # wo_a stays FP8 only for 128x128 block-FP8 checkpoints.
        if not keeps_fp8_wo_a(vllm_config.quant_config):
            self.wo_a = DeepseekV4GroupedWoA(
                self.wo_a.input_size,
                self.wo_a.output_size,
                n_groups=self.n_groups,
                bias=False,
                quant_config=None,
                return_bias=False,
                prefix=f"{prefix}.wo_a",
            )
            self.wo_a.is_bmm = True
            self.wo_a.bmm_batch_size = self.n_local_groups
        # Split by group like wo_a.
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=vllm_config.quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self.vha = VHAPostMix(self.n_heads)
        # One kernel for VHA + inverse RoPE + FP8 quant (TP=1, FP8 wo_a, SM100).
        # Its tl.dot over heads needs a power-of-two head count >= 16.
        num_heads = self.n_local_heads
        self._fuse_vha_quant = (
            self.vha.tp_size == 1
            and self.wo_a.weight.dtype == torch.float8_e4m3fn
            and self._tma_aligned_scales
            and self._einsum_recipe[2] == 128
            and self.head_dim == 512
            and self.nope_head_dim + self.rope_head_dim == self.head_dim
            and self.nope_head_dim % 2 == 0
            and num_heads >= 16
            and num_heads & (num_heads - 1) == 0
            and num_heads % self.n_local_groups == 0
        )
        self._fused_wo_b = GatedDeepGemmLinear.wrap(self.wo_b)
        # HCA has no indexer, so the gate runs on aux stream 1 during attention.
        self.gate_events = [torch.cuda.Event(), torch.cuda.Event()]

    def _gate(self, qr: torch.Tensor) -> torch.Tensor:
        # The fused wo_b input quant applies the sigmoid itself.
        if self._fused_wo_b is not None:
            return self.o_gate(qr)
        return torch.sigmoid(self.o_gate(qr))

    def _gated_wo_b(self, gate: torch.Tensor):
        if self._fused_wo_b is not None:
            return lambda z: self._fused_wo_b(z, gate)
        return lambda z: self.wo_b(z * gate)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        o_padded = torch.empty(
            (num_tokens, self.padded_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        qr_kv, kv_score, indexer_kv_score, indexer_weights = (
            self._run_parallel_input_projections(hidden_states)
        )
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
        aux_stream = None
        if (
            self.aux_stream_list is not None
            and self.indexer is None
            and num_tokens <= envs.VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD
        ):
            aux_stream = self.aux_stream_list[1]
        _, gate = maybe_execute_in_parallel(
            lambda: self._prepare_and_attn(
                hidden_states,
                qr,
                kv,
                qr_scale,
                kv_score,
                indexer_kv_score,
                indexer_weights,
                positions,
                o_padded,
            ),
            lambda: self._gate(qr),
            self.gate_events[0],
            self.gate_events[1],
            aux_stream,
        )
        # VHA acts on the head axis and inverse RoPE on the dim axis, so
        # mixing before the fused inverse-RoPE o_proj is exact.
        o = o_padded[:, : self.n_local_heads, :]
        if self._fuse_vha_quant:
            o = vha_inv_rope_fp8_quant(
                o,
                self.vha.m,
                positions,
                self.rotary_emb.cos_sin_cache,
                n_groups=self.n_local_groups,
                nope_dim=self.nope_head_dim,
                rope_dim=self.rope_head_dim,
            )
        else:
            o = self.vha(o)
        return deep_gemm_fp8_o_proj(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.wo_a,
            self._gated_wo_b(gate),
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            o_lora_rank=self.o_lora_rank,
            einsum_recipe=self._einsum_recipe,
            tma_aligned_scales=self._tma_aligned_scales,
        )


class Ernie5_5HCAFlashInferAttention(
    Ernie5_5HCAAttentionMixin, DeepseekV4FlashInferMLAAttention
):
    """HCA layer on FlashInfer TRTLLM-gen sparse MLA (bf16 KV cache)."""


class Ernie5_5HCAFlashMLAAttention(
    Ernie5_5HCAAttentionMixin, DeepseekV4FlashMLAAttention
):
    """HCA layer on FlashMLA sparse MLA (`fp8_ds_mla` KV cache)."""


class Ernie5_5HCAFlashInferSM120Backend(DeepseekV4FlashInferMLASparseBackend):
    """FlashInfer's SM120 sparse MLA for HCA layers on any multiple of 256
    tokens per block.

    The kernels address compressed entries through the cache tensor's own
    block shape and stride, and the compressor writes through the slot
    mapping, so a larger block only changes how many compressed entries
    each block holds. Keeps the parent name, which shared code keys on.
    """

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(256)]


def hca_page(layer_config: KVCacheLayerConfig, block_size: int) -> KVCacheLayerConfig:
    """Put an HCA cache on `block_size`-token pages.

    At 128x compression a 256-token page holds two entries per layer, so the
    37 HCA layers fill about a fifth of the pool block that every group
    shares, and a long request spends one pool block per 256 tokens on them
    next to one per 64 tokens on the DSA group. 1,024-token pages still fit
    the pool block and cut the HCA group's share of blocks fourfold.
    """
    if block_size % 256:
        raise ValueError(
            f"ernie5_5_hca_block_size must be a multiple of 256, got {block_size}"
        )
    return dataclasses.replace(
        layer_config,
        spec=dataclasses.replace(layer_config.spec, block_size=block_size),
    )


class Ernie5_5HCAFlashInferSM120Attention(
    Ernie5_5HCAAttentionMixin, DeepseekV4FlashInferSM120Attention
):
    """HCA layer on FlashInfer's SM120 sparse MLA kernels (SM12x)."""

    backend_cls = Ernie5_5HCAFlashInferSM120Backend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        layer_config = super().get_kv_cache_config(vllm_config)
        block_size = vllm_config.kernel_config.ernie5_5_hca_block_size
        if layer_config is None or not block_size:
            return layer_config
        return hca_page(layer_config, block_size)


def select_ernie5_5_hca_cls(kv_cache_dtype: str) -> type[DeepseekV4Attention]:
    """FlashInfer's SM120 kernels on SM12x (as DeepSeek-V4 selects there);
    elsewhere FlashInfer for the plain bf16 KV row, FlashMLA for
    `fp8_ds_mla`."""
    capability = current_platform.get_device_capability()
    if capability is not None and capability.major == 12:
        return Ernie5_5HCAFlashInferSM120Attention
    if kv_cache_dtype.startswith("fp8"):
        return Ernie5_5HCAFlashMLAAttention
    return Ernie5_5HCAFlashInferAttention


def dsa_page(layer_config: KVCacheLayerConfig) -> KVCacheLayerConfig:
    """Put a DSA cache on its own 64-token page.

    The DSA caches (sparse MLA and indexer) hold every token, while each HCA
    layer keeps two compressed entries per 256 tokens. On the scheduler's
    256-token page the six DSA MLA layers fill nearly all of every block and
    so set the block size that all groups share; the indexer, left on 64,
    then pays a whole block per 64 tokens. On 64-token pages both DSA caches
    pack into one group of about 300 KB per block, and the sliding-window
    and compressor-state groups split to match.
    """
    return dataclasses.replace(
        layer_config,
        spec=dataclasses.replace(layer_config.spec, block_size=DSA_BLOCK_SIZE),
    )


@triton.jit
def _merge_swa_topk_kernel(
    topk_ptr,
    out_ptr,
    positions_ptr,
    topk_stride,
    out_stride,
    WINDOW: tl.constexpr,
    TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    seq_len = tl.load(positions_ptr + row).to(tl.int32) + 1
    indexer_len = tl.minimum(tl.maximum(seq_len - WINDOW, 0), TOPK)
    swa_len = tl.minimum(seq_len, WINDOW)
    cols = tl.arange(0, BLOCK)
    is_topk = cols < indexer_len
    topk = tl.load(topk_ptr + row * topk_stride + cols, mask=is_topk, other=-1)
    swa_idx = seq_len - swa_len + cols - indexer_len
    vals = tl.where(is_topk, topk, tl.where(cols < indexer_len + swa_len, swa_idx, -1))
    tl.store(out_ptr + row * out_stride + cols, vals, mask=cols < WIDTH)


def merge_swa_topk(
    topk_indices: torch.Tensor,
    out: torch.Tensor,
    positions: torch.Tensor,
    window: int,
) -> None:
    """Write each indexer top-k row followed by the sliding window into `out`.

    Each row becomes `[topk[:n] | seq-w .. seq-1 | -1 ...]` with request-local
    token indices, where `n = min(max(seq - window, 0), topk)`, `w =
    min(seq, window)` and `seq = position + 1`. The indexer writes its
    output assuming a row stride of `topk`, so it cannot fill `out` directly.

    Args:
        topk_indices: `[num_tokens, topk]` int32 indexer output.
        out: `[num_tokens, width]` int32 buffer, `width >= topk + window`.
        positions: `[num_tokens]` token positions.
        window: Sliding window size.

    """
    num_tokens = positions.shape[0]
    if num_tokens == 0:
        return
    topk, width = topk_indices.shape[1], out.shape[1]
    assert width >= topk + window
    _merge_swa_topk_kernel[(num_tokens,)](
        topk_indices,
        out,
        positions,
        topk_indices.stride(0),
        out.stride(0),
        WINDOW=window,
        TOPK=topk,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
    )


class Ernie5_5IndexerMetadataBuilder(DeepseekV32IndexerMetadataBuilder):
    """Excludes the trailing sliding window from the indexer KV range."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Must match the indexer op's workspace reservation.
        self.max_prefill_buffer_size = (
            indexer_prefill_rows(self.vllm_config) // self.compress_ratio
        )
        self.window = self.vllm_config.model_config.hf_config.sliding_window
        self.windowed_seq_lens_buffer = torch.zeros_like(self.decode_seq_lens_buffer)
        # Built after weight loading, which settles each indexer's fused top-k.
        indexer_cache_by_layer_name = get_layers_from_vllm_config(
            self.vllm_config, Ernie5_5IndexerCache, self.layer_names
        )
        self.split_config = select_split_config(
            [cache.fused_topk_config for cache in indexer_cache_by_layer_name.values()]
        )

    # The base is a staticmethod; this one reads the fused top-k split config.
    def _split_indexer_prefill_chunks(  # type: ignore[override]
        self,
        compressed_seq_lens_cpu: torch.Tensor,
        prefill_query_lens_cpu: torch.Tensor,
        workspace_size: int,
        max_logits_bytes: int,
        request_offset: int = 0,
        fused_mqa_topk_eligible: bool = False,
        prefill_mqa_heads: int | None = None,
    ) -> list[PrefillChunkSlices]:
        # The fused top-k needs no logits matrix, so its requests stay whole.
        vllm_split = functools.partial(
            super()._split_indexer_prefill_chunks,
            fused_mqa_topk_eligible=fused_mqa_topk_eligible,
            prefill_mqa_heads=prefill_mqa_heads,
        )
        args = (
            compressed_seq_lens_cpu,
            prefill_query_lens_cpu,
            workspace_size,
            max_logits_bytes,
            request_offset,
        )
        if self.split_config is None:
            return vllm_split(*args)
        return split_prefill_chunks(self.split_config, vllm_split, *args)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV32IndexerMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if metadata.prefill is not None:
            metadata.prefill.chunks = [
                dataclasses.replace(
                    chunk,
                    cu_seqlen_ke=torch.maximum(
                        chunk.cu_seqlen_ke - self.window, chunk.cu_seqlen_ks
                    ),
                )
                for chunk in metadata.prefill.chunks
            ]
        if metadata.decode is not None:
            seq_lens = metadata.decode.seq_lens
            windowed = self.windowed_seq_lens_buffer[: seq_lens.numel()].view(
                seq_lens.shape
            )
            torch.sub(seq_lens, self.window, out=windowed)
            windowed.clamp_min_(0)
            schedule_metadata = metadata.decode.schedule_metadata
            if current_platform.is_cuda() and has_deep_gemm():
                schedule = get_paged_mqa_logits_metadata(
                    windowed,
                    self.kv_cache_spec.num_states,
                    get_num_sms(),
                    indices=metadata.decode.indices,
                )
                schedule_metadata = self.scheduler_metadata_buffer[: schedule.shape[0]]
                schedule_metadata[:] = schedule
            metadata.decode = dataclasses.replace(
                metadata.decode,
                seq_lens=windowed,
                schedule_metadata=schedule_metadata,
            )
        return metadata


def _dsa_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
    # DSA layers own a 64-token KV group, so their kernel block stays 64. A
    # multiple (instead of exactly 64) lets KV connectors, which pick one kernel
    # block size for all backends, keep the 256-token manager block.
    return [MultipleOf(DSA_BLOCK_SIZE)]


class Ernie5_5FlashMLASparseBackend(FlashMLASparseBackend):
    # Keeps the parent name: shared code keys the fp8_ds_mla KV layout on
    # "FLASHMLA_SPARSE".

    get_supported_kernel_block_sizes = staticmethod(_dsa_kernel_block_sizes)


class Ernie5_5IndexerBackend(DeepseekV32IndexerBackend):
    # Keeps the parent name: shared MLA code keys on it.

    get_supported_kernel_block_sizes = staticmethod(_dsa_kernel_block_sizes)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The 64-token DSA pages are packed beside the 256-token HCA pages
        # inside each block, so the block dim must be outermost.
        return (KVCacheLayout.BLNHC, KVCacheLayout.BLHNC)

    @staticmethod
    def get_builder_cls() -> type[Ernie5_5IndexerMetadataBuilder]:
        return Ernie5_5IndexerMetadataBuilder


class Ernie5_5IndexerCache(DeepseekV32IndexerCache):
    # Set by `Ernie5_5Indexer.setup_fused_topk`, read by the metadata builder.
    fused_topk_config: FusedTopkConfig | None = None

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return dsa_page(super().get_kv_cache_config(vllm_config))

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Ernie5_5IndexerBackend


@triton.jit
def _store_indexer_fp4(
    values_ptr,
    scales_ptr,
    cache_ptr,
    slots_ptr,
    values_stride,
    scales_stride,
    cache_stride,
    PAGE_SIZE: tl.constexpr,
    VALUE_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0:
        return
    page_base = slot // PAGE_SIZE * cache_stride
    offset = slot % PAGE_SIZE
    values = tl.arange(0, VALUE_BYTES)
    scales = tl.arange(0, SCALE_BYTES)
    # DeepGEMM pages hold all packed values first, then all UE8M0 scales.
    tl.store(
        cache_ptr + page_base + offset * VALUE_BYTES + values,
        tl.load(values_ptr + row * values_stride + values),
    )
    tl.store(
        cache_ptr + page_base + PAGE_SIZE * VALUE_BYTES + offset * SCALE_BYTES + scales,
        tl.load(scales_ptr + row * scales_stride + scales),
    )


class Ernie5_5Indexer(nn.Module):
    """Lightning indexer scoring the tokens older than the sliding window."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Ernie5_5Config,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig,
        topk_indices_buffer: torch.Tensor | None,
        swa_topk_buffer: torch.Tensor | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.hidden_size = config.hidden_size
        self.rope_dim = config.mla_qk_rope_head_dim
        self.use_fp4_kv = dsa_indexer_uses_fp4(vllm_config)
        if self.use_fp4_kv:
            parallel_config = vllm_config.parallel_config
            pcp_size = parallel_config.prefill_context_parallel_size
            dcp_size = parallel_config.decode_context_parallel_size
            # The external FP4 cache writer does not handle CP-sharded inputs.
            if pcp_size != 1 or dcp_size != 1:
                raise NotImplementedError(
                    "ERNIE 5.5 MXFP4 indexer currently requires PCP=DCP=1 "
                    "(prefill_context_parallel_size=1 and "
                    "decode_context_parallel_size=1). "
                    f"Got PCP={pcp_size}, DCP={dcp_size}."
                )
        logger.info_once(
            "Using %s indexer cache for Lightning Indexer.",
            "MXFP4" if self.use_fp4_kv else "FP8",
        )
        self.wq_b = ReplicatedLinear(
            config.mla_q_lora_rank,
            self.n_head * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.head_dim, self.n_head],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6)
        # Partial RoPE on the leading rope_dim of each head.
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=True,
            rope_parameters={
                **config.mla_rope_parameters,
                "partial_rotary_factor": self.rope_dim / self.head_dim,
            },
        )
        # The hadacore transform is orthonormal, so only the usual softmax and
        # head-count scaling is folded into the weights.
        self.weights_scale = self.head_dim**-0.5 * self.n_head**-0.5
        # Read by the sparse MLA impl through its indexer, so this holds the
        # merged rows; the op writes its top-k to a buffer of row stride topk.
        self.topk_indices_buffer = swa_topk_buffer
        if self.use_fp4_kv:
            # MXFP4 stores two values per byte plus one UE8M0 byte per 32 values.
            # head_dim bytes = 64 packed values + 4 UE8M0 scales = 68.
            k_cache_head_dim = self.head_dim // 2 + self.head_dim // MXFP4_BLOCK_SIZE
        else:
            # head_dim bytes = 128 fp8 + 4 fp32 scale = 132.
            k_cache_head_dim = self.head_dim + self.head_dim // INDEXER_QUANT_BLOCK * 4
        self.k_cache = Ernie5_5IndexerCache(
            head_dim=k_cache_head_dim,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
        )
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            INDEXER_QUANT_BLOCK,
            "ue8m0",
            config.index_topk,
            self.head_dim,
            vllm_config.model_config.max_model_len,
            indexer_prefill_rows(vllm_config),
            topk_indices_buffer,
            skip_k_cache_insert=self.use_fp4_kv,
            use_fp4_cache=self.use_fp4_kv,
        )
        # Set by `attach_flashindexer_gate`, which the target model calls on its own
        # DSA layers; a draft layer keeps the placeholder and scores all heads.
        self.linear_gate = None

    def setup_fused_topk(self, vllm_config: VllmConfig) -> None:
        """Serve large prefill chunks with HALOps fused MQA logits + top-k."""
        # A FlashIndexer gate hands the logits kernel only the heads it selects.
        num_heads = self.n_head if self.linear_gate is None else FLASHINDEXER_TOPK_HEADS
        config = build_fused_topk_config(
            vllm_config,
            num_heads=num_heads,
            head_dim=self.head_dim,
            top_k=self.indexer_op.topk_tokens,
            use_fp4_kv=self.use_fp4_kv,
            kv_cache_prefix=self.k_cache.prefix,
        )
        self.k_cache.fused_topk_config = config
        if config is not None:
            warmup_fused_topk(config)

    def forward(
        self, hidden_states: torch.Tensor, qr: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim)
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights = kw.split([self.head_dim, self.n_head], dim=-1)
        k = self.k_norm(k)

        # In place on CUDA, so no split + cat around the rope part.
        q, k = self.rotary_emb(positions, q, k)
        q = hadamard_rows(q.view(-1, self.head_dim))
        k = hadamard_rows(k)

        if self.use_fp4_kv:
            q, q_scale = self._quantize_fp4(q, k)
            # Group-32 Q scales travel with Q and cannot be folded into weights.
            # The FP4 logits kernels take FP32 weights.
            weights = weights.float() * self.weights_scale
            q_with_scale = (q, q_scale)
        else:
            q, q_scale = per_token_group_quant_fp8(
                q, INDEXER_QUANT_BLOCK, column_major_scales=False, use_ue8m0=True
            )
            q = q.view(-1, self.n_head, self.head_dim)
            weights = weights * q_scale.view(-1, self.n_head) * self.weights_scale
            q_with_scale = (q, None)
        k_input = None if self.use_fp4_kv else k
        with fused_topk_context(self.k_cache.fused_topk_config):
            if self.linear_gate is None:
                return self.indexer_op(hidden_states, q_with_scale, k_input, weights)
            # The patched prefill logits kernel reads its gate input from here.
            with flashindexer_context(self, hidden_states, weights):
                return self.indexer_op(hidden_states, q_with_scale, k_input, weights)

    def _quantize_fp4(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Small row tiles keep decode Q from underfilling the GPU.
        q_values, q_scales, _ = downcast_to_mxfp(
            q,
            axis=-1,
            BLOCK_OUT_DIM=4 if q.shape[0] <= 1024 else 16,
            BLOCK_QUANT_DIM=self.head_dim,
        )
        metadata = get_forward_context().attn_metadata
        # Profiling has neither an allocated cache nor a real slot mapping.
        if isinstance(metadata, dict):
            cache = self.k_cache.kv_cache
            indexer_metadata = metadata[self.k_cache.prefix]
            assert isinstance(indexer_metadata, DeepseekV32IndexerMetadata)
            slots = indexer_metadata.slot_mapping
            num_tokens = min(k.shape[0], slots.numel())
            if num_tokens:
                k_values, k_scales, _ = downcast_to_mxfp(
                    k[:num_tokens],
                    axis=-1,
                    BLOCK_OUT_DIM=min(triton.next_power_of_2(num_tokens), 32),
                    BLOCK_QUANT_DIM=self.head_dim,
                )
                _store_indexer_fp4[(num_tokens,)](
                    k_values,
                    k_scales,
                    cache,
                    slots,
                    k_values.stride(0),
                    k_scales.stride(0),
                    cache.stride(0),
                    PAGE_SIZE=cache.shape[1],
                    VALUE_BYTES=self.head_dim // 2,
                    SCALE_BYTES=self.head_dim // MXFP4_BLOCK_SIZE,
                    num_warps=1,
                )
        return (
            q_values.view(-1, self.n_head, self.head_dim // 2),
            q_scales.view(torch.int32).view(-1, self.n_head),
        )


def setup_fused_topk(model: nn.Module) -> None:
    """Set up every indexer's fused top-k; call once its weights are loaded."""
    vllm_config = get_current_vllm_config()
    for module in model.modules():
        if isinstance(module, Ernie5_5Indexer):
            module.setup_fused_topk(vllm_config)


class Ernie5_5MLAAttention(MLAAttention):
    """Sparse MLA layer whose KV cache uses the DSA page size."""

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return dsa_page(super().get_kv_cache_config(vllm_config))


class Ernie5_5FlashInferMLASparseSM120Backend(FlashInferMLASparseSM120Backend):
    """FlashInfer's SM120 sparse MLA for the DSA layers, optionally on row-aligned
    pool blocks.

    The parent aligns pool blocks to its 64-row kernel pages (41,984 B), and
    the DSA group (six MLA pages plus six indexer pages, 278,016 B with the
    MXFP4 indexer) then sets the pool block to seven MLA pages: 5.4% of every
    block is padding. With `row_aligned` (`--kernel-config
    '{"ernie5_5_dsa_row_aligned": true}'`), blocks align to one 656 B row
    instead. The kernels then see one-row pages (see
    `FlashInferMLASparseSM120Impl`): prefill addresses flat rows either way,
    and decode switches to the runtime page-size kernels, which accumulate
    2-64-token batches in a different split order (BF16-rounding-level).
    Keeps the parent name, which shared code keys on.
    """

    row_aligned: ClassVar[bool] = False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if not cls.row_aligned:
            return super().customize_spec(spec)
        return align_blocks_to_rows(spec, 1)


class Ernie5_5RowAlignedFlashInferMLASparseSM120Backend(
    Ernie5_5FlashInferMLASparseSM120Backend
):
    row_aligned: ClassVar[bool] = True


def select_dsa_backend(row_aligned: bool = False) -> type[AttentionBackend]:
    """The sink-capable sparse MLA backend for this GPU.

    FlashMLA's sparse kernels are SM90/SM100 only; SM12x uses FlashInfer's
    packed SM120 kernels, which take the same `fp8_ds_mla` cache and sink.
    `row_aligned` applies to SM12x only.
    """
    capability = current_platform.get_device_capability()
    if capability is not None and capability.major == 12:
        if row_aligned:
            return Ernie5_5RowAlignedFlashInferMLASparseSM120Backend
        return Ernie5_5FlashInferMLASparseSM120Backend
    return Ernie5_5FlashMLASparseBackend


def indexer_prefill_rows(vllm_config: VllmConfig) -> int:
    """Rows of the indexer's prefill K-gather workspace, the bound the chunk
    planner packs prefill requests under and the indexer op reserves.

    `get_max_prefill_buffer_size` sizes it to fit inside FlashMLA sparse's
    prefill KV-gather workspace (8 indexer rows per 576-wide bf16 entry, times
    `sparse_mla_prefill_workspace_factor` x `max_model_len`), which the two
    share. FlashInfer's SM120 sparse MLA reads the paged cache in place and has
    no such workspace, so that size (16-40x the context) would be reserved for
    the indexer alone. There, two full contexts suffice: no request is ever split,
    and a step's prefills are only scored in more chunks when their contexts
    together exceed it.
    """
    if issubclass(select_dsa_backend(), FlashInferMLASparseSM120Backend):
        return 2 * vllm_config.model_config.max_model_len
    return get_max_prefill_buffer_size(vllm_config)


def _check_sink_backend(
    backend: type[AttentionBackend], head_size: int, kv_cache_dtype: str
) -> None:
    capability = current_platform.get_device_capability()
    if capability is None:
        raise RuntimeError("ERNIE 5.5 DSA needs a known CUDA device capability.")
    invalid_reasons = backend.validate_configuration(
        head_size=head_size,
        dtype=torch.get_default_dtype(),
        kv_cache_dtype=cast(CacheDType, kv_cache_dtype),
        block_size=DSA_BLOCK_SIZE,
        use_mla=True,
        has_sink=True,
        use_sparse=True,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=capability,
        attn_type=AttentionType.DECODER,
    )
    if invalid_reasons:
        raise RuntimeError(
            f"ERNIE 5.5 DSA cannot use the sink-capable {backend.get_name()} "
            "backend: " + ", ".join(invalid_reasons)
        )


class Ernie5_5DSAAttention(nn.Module):
    """MLA layer with a DSA indexer, attention sink, VHA and an output gate."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        swa_topk_buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        _check_attn_tp(config)
        quant_config = vllm_config.quant_config
        # MLAAttention may canonicalize the dtype on the config it is given.
        cache_config = copy.copy(vllm_config.cache_config)
        self.num_heads = config.mla_num_heads
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.q_lora_rank = config.mla_q_lora_rank
        self.kv_lora_rank = config.mla_kv_lora_rank
        self.qk_nope_head_dim = config.mla_qk_nope_head_dim
        self.qk_rope_head_dim = config.mla_qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.mla_v_head_dim
        self.window = config.sliding_window

        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
            disable_tp=True,
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        # Named like the HCA output projection so one mapper rule covers both.
        self.wo_b = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_b",
        )
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self._fused_wo_b = GatedDeepGemmLinear.wrap(self.wo_b)
        self.vha = VHAPostMix(self.num_heads)
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=config.mla_rope_parameters,
        )
        self.attn_sink = nn.Parameter(
            torch.empty(self.num_local_heads, dtype=torch.float32), requires_grad=False
        )

        dsa_backend = select_dsa_backend(
            vllm_config.kernel_config.ernie5_5_dsa_row_aligned
        )
        _check_sink_backend(
            dsa_backend,
            self.kv_lora_rank + self.qk_rope_head_dim,
            cache_config.cache_dtype,
        )
        # The dense MLA prefill backends cannot apply the sink.
        get_current_vllm_config().attention_config.sparse_mla_force_mqa = True

        self.indexer = Ernie5_5Indexer(
            vllm_config,
            config,
            quant_config,
            cache_config,
            topk_indices_buffer,
            swa_topk_buffer,
            prefix=f"{prefix}.indexer",
        )
        self.mla_attn = Ernie5_5MLAAttention(
            num_heads=self.num_local_heads,
            scale=self.qk_head_dim**-0.5,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=self.kv_b_proj,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_backend=dsa_backend,
            use_sparse=True,
            indexer=self.indexer,
            topk_indices_buffer=swa_topk_buffer,
            sinks=self.attn_sink,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        q_c, kv_lora = self.fused_qkv_a_proj(hidden_states)[0].split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
        )
        q_c = self.q_a_layernorm(q_c)
        gate = self.o_gate(q_c)
        q = self.q_b_proj(q_c)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        kv_c_normed = self.kv_a_layernorm(kv_c)
        q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
            positions, q[..., self.qk_nope_head_dim :], k_pe.unsqueeze(1)
        )

        attn_out = torch.empty(
            (num_tokens, self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._indexer_and_attn(
            hidden_states, q_c, positions, q, kv_c_normed, k_pe, attn_out
        )
        o = self.vha(attn_out.view(num_tokens, self.num_local_heads, self.v_head_dim))
        if self._fused_wo_b is not None:
            return self._fused_wo_b(o.flatten(1), gate)
        return self.wo_b(o.flatten(1) * torch.sigmoid(gate))

    @eager_break_during_capture
    def _indexer_and_attn(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor,
        positions: torch.Tensor,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Indexer, window merge and sparse MLA in one eager segment."""
        num_tokens = hidden_states.shape[0]
        self.indexer(hidden_states, q_c, positions)
        indexer_topk = self.indexer.indexer_op.topk_indices_buffer
        merged_topk = self.indexer.topk_indices_buffer
        assert indexer_topk is not None and merged_topk is not None
        merge_swa_topk(
            indexer_topk[:num_tokens],
            merged_topk[:num_tokens],
            positions[:num_tokens],
            self.window,
        )
        self.mla_attn.impl.record_logical_topk_ready()  # type: ignore[attr-defined]
        out.copy_(self.mla_attn(q, kv_c_normed, k_pe, output_shape=out.shape))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless resident Qwen4Exp NVFP4 scales for SM120 FlashInfer CUTLASS."""

from dataclasses import dataclass
from functools import cache

import regex as re
import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.nvfp4_csf import (
    GpuPaletteScales,
    PaletteScales,
    decode_palette_pair,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

# Offline FlashInfer CUTLASS (GEMM1, GEMM2) tactics for Qwen4Exp NVFP4 experts
# on SM120, keyed by the per-rank expert shapes (w13_weight, w2_weight) and then
# by row count. Row counts without an entry use default dispatch.
# - Qwen3.8-Flash-Next E512/top10/H2560: TP1 holds I=640 per rank and TP2
#   I=320 (TP1 measured on FlashInfer 0.7.2, TP2 on 0.7.4, both at 450 W with
#   deterministic finalization).
# - Qwen4-35B-A3B E256/top8/H2048: TP1 holds I=512 per rank and TP2 I=256
#   (measured on FlashInfer 0.7.6.post1 at 300 W with deterministic
#   finalization; rows are the MTP3 verify batches and the 4096-token chunk).
_SM120_MOE_TACTICS: dict[
    tuple[tuple[int, ...], tuple[int, ...]], dict[int, tuple[int, int]]
] = {
    ((512, 1280, 1280), (512, 2560, 320)): {
        4: (12, 28),
        8: (12, 28),
        16: (12, 31),
        64: (12, 29),
        2048: (13, 31),
        6912: (14, 17),
        8000: (9, 26),
        8191: (10, 26),
        8192: (10, 17),
    },
    ((512, 640, 1280), (512, 2560, 160)): {
        4: (13, 29),
        8: (13, 29),
        16: (12, 28),
        64: (13, 28),
        2048: (14, 31),
        6912: (8, 26),
        8000: (2, 26),
        8191: (2, 26),
        8192: (2, 26),
    },
    ((256, 1024, 1024), (256, 2048, 256)): {
        4: (13, 29),
        8: (13, 29),
        16: (13, 29),
        24: (13, 29),
        32: (13, 29),
        40: (12, 28),
        48: (12, 28),
        56: (13, 29),
        64: (13, 29),
        2048: (15, 30),
        4096: (10, 26),
    },
    ((256, 512, 1024), (256, 2048, 128)): {
        4: (13, 29),
        8: (13, 29),
        16: (13, 28),
        24: (13, 28),
        32: (13, 28),
        40: (12, 28),
        48: (12, 28),
        56: (13, 28),
        64: (12, 28),
        2048: (14, 26),
        4096: (8, 26),
    },
}
# Routed experts per token of each table's model; a table applies only to it.
_SM120_MOE_TACTICS_TOP_K: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {
    ((512, 1280, 1280), (512, 2560, 320)): 10,
    ((512, 640, 1280), (512, 2560, 160)): 10,
    ((256, 1024, 1024), (256, 2048, 256)): 8,
    ((256, 512, 1024), (256, 2048, 128)): 8,
}
# Tensor-parallel sizes whose per-rank shapes have a measured table.
_SM120_MOE_TACTICS_TP_SIZES = (1, 2)
# FlashInfer releases these tables are qualified on. A tactic id is an index into
# FlashInfer's SM120 candidate tile list, so a release is added only after that
# list is checked unchanged and every pair is re-timed against default dispatch
# with identical output (0.7.6.post1: both tables, all rows).
_SM120_MOE_TACTICS_FLASHINFER = (
    "0.7.2",
    "0.7.2.post1",
    "0.7.4",
    "0.7.6.post1",
    "0.7.7",
)


@cache
def _validated_sm120_moe_tactics(
    device_index: int,
    shapes: tuple[tuple[int, ...], tuple[int, ...]],
) -> dict[int, tuple[int, int]]:
    import flashinfer
    from flashinfer.fused_moe.core import ActivationType, get_cutlass_fused_moe_module
    from flashinfer.utils import device_support_pdl

    table = _SM120_MOE_TACTICS.get(shapes)
    if table is None:
        raise ValueError(
            "SM120 MoE tactics are measured for Qwen3.8-Flash-Next E512/top10/H2560 "
            "and Qwen4-35B-A3B E256/top8/H2048 experts at TP1 or TP2, not per-rank "
            f"shapes {shapes}"
        )
    # Qualify the native tactic inventory below after the dependency check.
    if flashinfer.__version__ not in _SM120_MOE_TACTICS_FLASHINFER:
        raise RuntimeError(
            "Qwen4Exp SM120 MoE tactics are qualified on FlashInfer "
            f"{', '.join(_SM120_MOE_TACTICS_FLASHINFER)}, not {flashinfer.__version__}"
        )
    device = torch.device("cuda", device_index)
    with torch.accelerator.device_index(device_index):
        runner = (
            get_cutlass_fused_moe_module("120")
            .MoERunner(
                x_dtype=torch.uint8,
                weight_dtype=torch.long,
                output_dtype=torch.bfloat16,
                top_k=_SM120_MOE_TACTICS_TOP_K[shapes],
                tp_size=1,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
                cluster_size=1,
                cluster_rank=0,
                enable_alltoall=False,
                use_deepseek_fp8_block_scale=False,
                use_w4_group_scaling=False,
                use_mxfp8_act_scaling=False,
                min_latency_mode=False,
                enable_pdl=device_support_pdl(device),
                activation_type=ActivationType.Swiglu,
                use_packed_weights=False,
                use_fused_finalize=False,
                use_wfp4afp8_humming=False,
            )
            .fused_moe_runner
        )
        counts = (runner.get_gemm1_tactic_count(), runner.get_gemm2_tactic_count())
        if counts != (16, 16) or any(
            runner.get_tactic_occupancy(tactic) <= 0
            for pair in table.values()
            for tactic in pair
        ):
            raise RuntimeError("FlashInfer CUTLASS tactics differ from the SM120 plans")
    logger.info_once("Qwen4Exp SM120 offline MoE tactics enabled: %s", str(table))
    return table


@triton.jit(do_not_specialize=["NUM", "CAPACITY"])
def _select_active(
    TopK,
    Output,
    NUM,
    EXPERTS: tl.constexpr,
    CAPACITY,
    ROUTE_BLOCK: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
):
    lane = tl.arange(0, ROUTE_BLOCK)
    ids = tl.load(TopK + lane, lane < NUM, -1)
    valid = (lane < NUM) & (ids >= 0) & (ids < EXPERTS)
    counts = tl.histogram(ids.to(tl.int32), EXPERT_BLOCK, mask=valid)
    expert = tl.arange(0, EXPERT_BLOCK)
    active = (counts > 0) & (expert < EXPERTS)
    positions = tl.cumsum(active.to(tl.int32)) - 1
    tl.store(Output + expert, -1, expert < CAPACITY)
    tl.debug_barrier()
    tl.store(Output + positions, expert, active & (positions < CAPACITY))


def _reject_export(module, prefix, keep_vars):
    raise RuntimeError(
        "State export is unsupported with resident NVFP4 scale compression"
    )


@dataclass
class ResidentNvfp4Scales:
    codecs: tuple[GpuPaletteScales, GpuPaletteScales]
    scratch: tuple[torch.Tensor, torch.Tensor]
    all_ids: torch.Tensor
    selected_ids: torch.Tensor
    moe_tactics: dict[int, tuple[int, int]] | None = None

    def decode(self, topk_ids):
        if not topk_ids.is_contiguous():
            raise ValueError("Resident NVFP4 routing IDs must be contiguous")
        experts = self.codecs[0].shape[0]
        count = topk_ids.numel()
        if count == 0:
            return
        # Large prefills generally visit every expert; avoid route preparation.
        if count >= 8 * experts:
            ids = self.all_ids
        else:
            capacity = min(count, experts)
            ids = self.selected_ids[:capacity]
            _select_active[(1,)](
                topk_ids,
                ids,
                count,
                experts,
                capacity,
                triton.next_power_of_2(count),
                triton.next_power_of_2(experts),
                num_warps=4,
            )
        decode_palette_pair(self.codecs, self.scratch, ids)


def _select_sm120_moe_tactics(config, experts, layer, device):
    if not getattr(config.kernel_config, "qwen4_exp_sm120_moe_tactics", False):
        return None
    expert_shapes = (tuple(layer.w13_weight.shape), tuple(layer.w2_weight.shape))
    if (
        expert_shapes not in _SM120_MOE_TACTICS
        or experts.out_dtype != torch.bfloat16
        or experts.moe_config.experts_per_token
        != _SM120_MOE_TACTICS_TOP_K[expert_shapes]
    ):
        raise ValueError(
            "SM120 MoE tactics require BF16 NVFP4 experts measured per rank: "
            "Qwen3.8-Flash-Next E512/top10/H2560 with I640 (TP1) or I320 (TP2), "
            "or Qwen4-35B-A3B E256/top8/H2048 with I512 (TP1) or I256 (TP2)"
        )
    return _validated_sm120_moe_tactics(device.index, expert_shapes)


def _is_qwen4_exp_backbone_layer(config, layer) -> bool:
    if config.model_config.hf_text_config.model_type != "qwen4_exp_text":
        return False
    from vllm.compilation import backends

    # Draft (MTP) experts keep default dispatch.
    if backends.model_tag != "backbone":
        return False
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", layer.layer_name)
    return not (
        match and int(match[1]) >= config.model_config.hf_text_config.num_hidden_layers
    )


def prepare_sm120_moe_tactics(experts, layer) -> dict[int, tuple[int, int]] | None:
    """Offline SM120 tactics for experts whose scales stay uncompressed.

    With `nvfp4_scale_compression` the resident scales carry the tactics
    instead; both use deterministic (non-fused) finalization."""
    config = get_current_vllm_config_or_none()
    if (
        config is None
        or not getattr(config.kernel_config, "qwen4_exp_sm120_moe_tactics", False)
        or config.kernel_config.nvfp4_scale_compression
        or experts.weight_quant_dtype != "nvfp4"
        or not _is_qwen4_exp_backbone_layer(config, layer)
    ):
        return None
    return _select_sm120_moe_tactics(config, experts, layer, layer.w13_weight.device)


def validate_sm120_moe_tactics(config):
    """Tactics without scale compression: FlashInfer CUTLASS NVFP4 experts of a
    Qwen4Exp model on SM120, each rank holding every expert (no EP)."""
    from vllm.platforms import current_platform

    model = config.model_config
    parallel = config.parallel_config
    if (
        model is None
        or model.hf_text_config.model_type != "qwen4_exp_text"
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability(120)
        or config.kernel_config.moe_backend not in ("auto", "flashinfer_cutlass")
    ):
        raise ValueError(
            "Qwen4Exp SM120 MoE tactics require Qwen4Exp on SM120 with FlashInfer "
            "CUTLASS"
        )
    if (
        parallel.enable_expert_parallel
        or parallel.enable_eplb
        or parallel.tensor_parallel_size not in _SM120_MOE_TACTICS_TP_SIZES
    ):
        raise ValueError(
            "qwen4_exp_sm120_moe_tactics are measured for TP1 and TP2 expert "
            "shapes without expert parallelism"
        )


def prepare_resident_nvfp4_scales(experts, layer):
    config = get_current_vllm_config_or_none()
    if config is None or not config.kernel_config.nvfp4_scale_compression:
        return None
    if config.model_config.hf_text_config.model_type != "qwen4_exp_text":
        return None
    from vllm.compilation import backends

    if backends.model_tag != "backbone":
        return None
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", layer.layer_name)
    if match and int(match[1]) >= config.model_config.hf_text_config.num_hidden_layers:
        return None
    if experts.weight_quant_dtype != "nvfp4":
        return None
    original = (experts.w1_scale, experts.w2_scale)
    if any(
        s is None
        or s.dtype != torch.float8_e4m3fn
        or s.ndim != 3
        or not s.is_contiguous()
        for s in original
    ):
        raise ValueError(
            "Resident NVFP4 compression requires contiguous native FP8 scales"
        )
    encoded = tuple(
        PaletteScales.from_native(s.detach().cpu().view(torch.uint8).numpy())
        for s in original
    )
    raw_bytes = sum(s.numel() for s in original)
    compressed_bytes = sum(c.nbytes for c in encoded)
    if compressed_bytes >= raw_bytes:
        logger.warning_once("Keeping incompressible NVFP4 scales uncompressed")
        return None
    device = original[0].device
    shapes = tuple(tuple(s.shape) for s in original)
    key = (ResidentNvfp4Scales, shapes, device)

    def allocate():
        scratch = tuple(
            torch.empty(shape, dtype=torch.uint8, device=device) for shape in shapes
        )
        all_ids = torch.arange(shapes[0][0], dtype=torch.int32, device=device)
        selected = torch.empty_like(all_ids)
        return scratch, all_ids, selected

    scratch, all_ids, selected = current_workspace_manager().get_persistent_resource(
        key, allocate
    )
    codecs = tuple(c.to_gpu(device) for c in encoded)
    resident = ResidentNvfp4Scales(codecs, scratch, all_ids, selected)
    resident.moe_tactics = _select_sm120_moe_tactics(config, experts, layer, device)
    decode_palette_pair(codecs, scratch, all_ids)
    experts.quant_config._w1.scale = scratch[0].view(torch.float8_e4m3fn)
    experts.quant_config._w2.scale = scratch[1].view(torch.float8_e4m3fn)
    for name, scale in zip(("w13_weight_scale", "w2_weight_scale"), scratch):
        param = getattr(layer, name)
        param.data = scale.view(torch.float8_e4m3fn)
    layer.register_state_dict_pre_hook(_reject_export)
    logger.info(
        "Resident NVFP4 scales: %.2f -> %.2f MiB; shared scratch %.2f MiB",
        raw_bytes / 2**20,
        compressed_bytes / 2**20,
        raw_bytes / 2**20,
    )
    return resident


def validate_nvfp4_scale_compression(config):
    from vllm.platforms import current_platform

    model = config.model_config
    parallel = config.parallel_config
    if (
        model is None
        or model.hf_text_config.model_type != "qwen4_exp_text"
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability(120)
        or config.kernel_config.moe_backend not in ("auto", "flashinfer_cutlass")
    ):
        raise ValueError(
            "NVFP4 scale compression requires Qwen4Exp on SM120 with FlashInfer CUTLASS"
        )
    # Tensor parallelism shards each expert's scales, so every rank compresses
    # its own shard and routes with the replicated global expert ids. Expert
    # parallelism would remap those ids and is not supported.
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.enable_expert_parallel
        or parallel.enable_eplb
        or parallel.use_ubatching
        or model.enable_sleep_mode
        or config.lora_config is not None
        or config.offload_config.uva.cpu_offload_gb > 0
        or config.offload_config.prefetch.offload_group_size > 0
    ):
        raise ValueError(
            "NVFP4 scale compression requires PP1/DP1 without "
            "EP/EPLB, ubatching, sleep, LoRA or CPU weight offload"
        )
    if (
        getattr(config.kernel_config, "qwen4_exp_sm120_moe_tactics", False)
        and parallel.tensor_parallel_size not in _SM120_MOE_TACTICS_TP_SIZES
    ):
        raise ValueError(
            "qwen4_exp_sm120_moe_tactics are measured for TP1 and TP2 expert "
            "shapes; disable them for other tensor_parallel_size values"
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional lossless storage for Glimmer's two dense SM120 MLP projections."""

import ctypes
from functools import cache
from pathlib import Path

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
    FlashInferCutlassNvFp4LinearKernel,
)
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.platforms import current_platform
from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

logger = init_logger(__name__)
_SHAPES = ((39936, 6656), (6656, 19968))
# FlashInfer SM120 tile IDs with weights on operand A, indexed by ceil(log2(M)).
_GATE = (0, 0, 0, 4, 2, 0, 14, 16, 18)
_DOWN = (4, 0, 4, 4, 4, 4, 4, 14, 16)


def validate_config(config: VllmConfig) -> None:
    parallel = config.parallel_config
    offload = config.offload_config
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability(120)
        and config.model_config.dtype == torch.bfloat16
        and config.model_config.quantization == "modelopt_mixed"
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and not parallel.use_ubatching
        and not config.model_config.enable_sleep_mode
        and not offload.uva.cpu_offload_gb
        and not offload.prefetch.offload_group_size
        and config.lora_config is None
        and not envs.VLLM_BATCH_INVARIANT
        and (
            config.model_config.enforce_eager
            or config.compilation_config.use_breakable_cudagraph
        )
    ):
        raise ValueError(
            "Muse scale6 requires SM120, BF16 ModelOpt mixed precision, TP1/PP1, "
            "eager or breakable graphs, no LoRA, sleep, offload, batch invariance "
            "or microbatch overlap"
        )


@cache
def _native():
    import flashinfer

    if flashinfer.__version__ != "0.7.7":
        raise RuntimeError("Muse scale6 requires FlashInfer 0.7.7")
    path = Path(__file__).with_name("_scale6.so")
    if not path.is_file():
        raise RuntimeError("Build Muse scale6 with tools/muse_glimmer_scale6/build.py")
    lib = ctypes.CDLL(str(path))
    ptr = ctypes.c_void_p
    i = ctypes.c_int
    for tile in (0, 1, 3, 4):
        fn = getattr(lib, f"scale6_{tile}")
        fn.argtypes = [ptr] * 6 + [i, i, i, ptr, ctypes.c_size_t, ptr, i]
        fn.restype = i
    lib.expand.argtypes = [ptr] * 4 + [i, i, ptr]
    lib.expand.restype = i
    return lib


def pack_scales(scale: torch.Tensor) -> torch.Tensor | None:
    """Repack a CUTLASS-swizzled E4M3 matrix. Check the range at load only."""
    if (
        scale.dtype != torch.float8_e4m3fn
        or scale.ndim != 2
        or not scale.is_contiguous()
    ):
        return None
    rows, cols = scale.shape
    if not rows or not cols or rows % 128 or cols % 8:
        return None
    data = scale.view(torch.uint8)
    return _pack(data) if _fits(data).item() else None


def _fits(data: torch.Tensor) -> torch.Tensor:
    return torch.all((data >= 64) & (data < 127))


def _pack(data: torch.Tensor) -> torch.Tensor:
    rows, cols = data.shape
    # Undo the 128x4 row permutation and pair consecutive scale tiles.
    words = (
        data.view(rows // 128, cols // 8, 2, 32, 4, 4)
        .transpose(3, 4)
        .reshape(rows // 128, cols // 8, 4, 64, 4)
    )
    result = (words[:, :, :3] & 63).contiguous()
    for j in range(3):
        result[:, :, j] |= (words[:, :, 3] >> (2 * j)) << 6
    return result


def _reject_export(*args):
    raise RuntimeError("Weight export is unsupported with Muse scale6")


def pack_model(layers: torch.nn.ModuleList) -> None:
    """Called after ModelOpt has finalized scales, including any shard folds."""
    _native()
    projections = []
    for layer in layers:
        mlp = layer.mlp
        if mlp.scale6 is not None:
            raise RuntimeError("Muse scale6 was already initialized")
        pair = (mlp.gate_up_proj, mlp.down_proj)
        for proj, (n, k) in zip(pair, _SHAPES):
            if not (
                type(getattr(proj.quant_method, "kernel", None))
                is FlashInferCutlassNvFp4LinearKernel
                and proj.bias is None
                and proj.weight.is_cuda
                and proj.weight.dtype == torch.uint8
                and proj.weight.shape == (n, k // 2)
                and proj.weight.is_contiguous()
                and proj.weight_scale.shape == (n, k // 16)
                and proj.weight_scale.device == proj.weight.device == proj.alpha.device
                and proj.alpha.dtype == torch.float32
                and proj.alpha.numel() == 1
            ):
                raise ValueError(
                    "Muse scale6 requires Glimmer 1.5 FlashInfer CUTLASS W4A4 MLPs"
                )
            projections.append(proj)

    # Allocating each smaller plane out of the original weight segments pins
    # their unused tails. Give all packed planes a single dedicated storage.
    eligible = []
    for proj in projections:
        scale = proj.weight_scale
        if scale.dtype != torch.float8_e4m3fn or not scale.is_contiguous():
            raise ValueError("Expected contiguous E4M3 weight scales")
        eligible.append(_fits(scale.view(torch.uint8)))
    if not eligible:
        return
    flags = torch.stack(eligible).tolist()
    raw = sum(p.weight_scale.nbytes for p, ok in zip(projections, flags) if ok)
    arena = torch.empty(
        raw // 4 * 3, dtype=torch.uint8, device=projections[0].weight.device
    )
    offset = 0
    for proj, ok in zip(projections, flags):
        if ok:
            data = _pack(proj.weight_scale.view(torch.uint8))
            chunk = arena.narrow(0, offset, data.numel()).view_as(data)
            chunk.copy_(data)
            proj.weight_scale.data = chunk
            proj.register_state_dict_pre_hook(_reject_export)
            offset += data.numel()
    assert offset == arena.numel()
    for layer, gate, down in zip(layers, flags[::2], flags[1::2]):
        if gate or down:
            layer.mlp.scale6 = Scale6MLP(gate, down)
    logger.info(
        "Muse scale6 packed %d/%d MLP matrices, saved %d bytes before scratch",
        sum(flags),
        len(flags),
        raw - arena.nbytes,
    )


def _gemm(proj, x, scale, tactic):
    qa = proj.quant_method.kernel.prepare_input(proj, x)
    if tactic is None:
        return flashinfer_scaled_fp4_mm(
            qa.data,
            proj.weight,
            qa.scale,
            scale,
            proj.alpha,
            qa.orig_dtype,
            backend="cutlass",
        )
    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
    from flashinfer.utils import _get_stream_cache_buf

    m = qa.data.shape[0]
    n, k2 = proj.weight.shape
    if (
        qa.orig_dtype != torch.bfloat16
        or qa.data.dtype != torch.uint8
        or qa.data.shape != (m, k2)
        or not qa.data.is_contiguous()
        or qa.scale.numel() != ((m + 127) // 128) * 128 * (k2 // 8)
        or qa.scale.element_size() != 1
        or not qa.scale.is_contiguous()
        or qa.scale.device != qa.data.device
        or qa.data.device != proj.weight.device
        or scale.numel() != n * (k2 // 8) * 3 // 4
    ):
        raise ValueError("Invalid scale6 NVFP4 GEMM inputs")
    out = torch.empty((m, n), device=qa.data.device, dtype=qa.orig_dtype)
    ws = _get_stream_cache_buf(
        "mm_fp4_workspace", DEFAULT_WORKSPACE_SIZE, qa.data.device
    )
    stream = torch.cuda.current_stream(qa.data.device)
    run = getattr(_native(), f"scale6_{tactic // 4}")
    status = run(
        out.data_ptr(),
        qa.data.data_ptr(),
        proj.weight.data_ptr(),
        qa.scale.data_ptr(),
        scale.data_ptr(),
        proj.alpha.data_ptr(),
        m,
        n,
        k2 * 2,
        ws.data_ptr(),
        ws.numel(),
        stream.cuda_stream,
        int(bool(tactic & 2)),
    )
    if status:
        raise RuntimeError(f"Muse scale6 GEMM failed with status {status}")
    return out


class Scale6MLP:
    def __init__(self, gate: bool, down: bool):
        self.packed = (gate, down)

    def expand(self, scales):
        # The buffer belongs to this call. Stream-ordered allocations permit
        # reuse across layers without sharing mutable state across streams.
        n1, n2 = (
            n * (k // 16) if packed else 0
            for (n, k), packed in zip(_SHAPES, self.packed)
        )
        buf = torch.empty(n1 + n2, device=scales[0].device, dtype=torch.uint8)
        a, b = buf.split([n1, n2])
        status = _native().expand(
            scales[0].data_ptr(),
            scales[1].data_ptr(),
            a.data_ptr() if n1 else buf.data_ptr(),
            b.data_ptr() if n2 else buf.data_ptr(),
            n1 // 1024,
            n2 // 1024,
            torch.cuda.current_stream(buf.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Muse scale6 expansion failed with status {status}")
        return tuple(
            chunk.view(n, k // 16).view(torch.float8_e4m3fn) if chunk.numel() else old
            for chunk, old, (n, k) in zip((a, b), scales, _SHAPES)
        )

    def __call__(self, mlp, x: torch.Tensor) -> torch.Tensor:
        gate, down = mlp.gate_up_proj, mlp.down_proj
        if (
            x.dtype != torch.bfloat16
            or x.shape[-1] != 6656
            or x.device != gate.weight.device
        ):
            raise ValueError(
                "Muse scale6 requires local BF16 activations of width 6656"
            )
        shape = x.shape
        x = x.reshape(-1, 6656)
        m = x.shape[0]
        if not m:
            return x.view(shape)
        scales = (gate.weight_scale, down.weight_scale)
        if m > 256:
            scales = self.expand(scales)
            t1 = t2 = None
        else:
            bucket = (m - 1).bit_length()
            t1 = _GATE[bucket] if self.packed[0] else None
            t2 = _DOWN[bucket] if self.packed[1] else None
        y = _gemm(gate, x, scales[0], t1)
        z = maybe_fused_act_quant(mlp.act_fn, y, down)
        return _gemm(down, z, scales[1], t2).view(shape)

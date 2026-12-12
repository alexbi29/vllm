# NVIDIA Model Optimizer

The [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) is a library designed to optimize models for inference with NVIDIA GPUs. It includes tools for Post-Training Quantization (PTQ) and Quantization Aware Training (QAT) of Large Language Models (LLMs), Vision Language Models (VLMs), and diffusion models.

We recommend installing the library with:

```bash
pip install nvidia-modelopt
```

## Supported ModelOpt checkpoint formats

vLLM detects ModelOpt checkpoints via `hf_quant_config.json` and supports the
following `quantization.quant_algo` values:

- `FP8`: per-tensor weight scale (+ optional static activation scale).
- `FP8_PER_CHANNEL_PER_TOKEN`: per-channel weight scale and dynamic per-token activation quantization.
- `FP8_PB_WO` (ModelOpt may emit `fp8_pb_wo`): block-scaled FP8 weight-only (typically 128×128 blocks).
- `W8A16_FP8`: per-tensor FP8 weight-only linear layers with 16-bit
  activations. vLLM selects a W8A16 kernel for these layers, also on GPUs with
  FP8 tensor cores: Humming where it is installed, otherwise FP8 Marlin.
  To select another kernel for these layers only, use
  `--kernel-config '{"linear_backend_per_quant":{"w8a16_fp8":"marlin"}}'`;
  `--linear-backend` sets the default backend for all linear layer types.
  MoE experts are not supported.
- `NVFP4`: ModelOpt NVFP4 checkpoints (use `quantization="modelopt_fp4"`).
- `W4A16_NVFP4`: weight-only ModelOpt NVFP4 checkpoints with 16-bit
  activations (use `quantization="modelopt_fp4"`).
- `MXFP8`: ModelOpt MXFP8 checkpoints (use `quantization="modelopt_mxfp8"`).
- `INT8_PB_WO`: block-scaled INT8 weight-only linear layers and MoE experts
  with 16-bit activations (use `quantization="modelopt_int8"`): a symmetric
  int8 `weight` and a `weight_scale` per `group_size` input elements (for
  example 16 or 32). `group_size` is required. vLLM serves these layers with
  its mixed-precision (WNA16) kernels, such as Marlin and Humming on NVIDIA and
  Triton on ROCm. MoE experts run on NVIDIA GPUs only, on the WNA16 MoE
  kernels (Marlin, Triton, or Humming with `--moe-backend humming`).
- `MIXED_PRECISION`: per-layer formats specified by `quantized_layers`
  (use `quantization="modelopt_mixed"`). Each layer may use any format above;
  `INT8_PB_WO` layers take their own `group_size`. `INT8_PB_WO` routed
  experts must use it for every expert and projection of their MoE layer, with
  one `group_size`. A token embedding marked `W4A16_NVFP4` stays packed and only
  the looked-up rows are dequantized; the model must build its embedding with
  the checkpoint prefix, as Nemotron-H does. Such an embedding cannot be tied to
  the LM head, so checkpoints that tie it are rejected.
- `PRQ1`, `PRQ2`, and `PRQ3` are per-layer formats for `MIXED_PRECISION` on
  SM120/SM121. [ModelOpt exports these formats](https://github.com/NVIDIA/Model-Optimizer/pull/3809).
  Each input width per rank must divide evenly into groups of 16, 32, 64, 128,
  or 256 weights. G64, G256, and routed PRQ1/PRQ3 require
  [FlashInfer B12X native support](https://github.com/flashinfer-ai/flashinfer/pull/10844).
  PRQ quantizes weights only: dense layers and routed ReLU2 experts run with
  BF16 activations. Routed experts use the b12x MoE backend, which supports
  tensor parallelism without expert parallelism.

For per-tensor `FP8`, vLLM converts E4M3FN weights and scales to E4M3FNUZ
when required by the GPU, for example on AMD MI300.

For Qwen3-based DFlash and DSpark drafts, `quantized_layers` and exclusion lists
use the exported checkpoint's module names. vLLM maps these names to the draft's
module prefix and decoder layer indices before constructing quantized layers.

!!! note
    For NVFP4 checkpoints, vLLM selects a GEMM kernel automatically at load
    time from the backends available on the current platform (CUTLASS,
    FlashInfer, Marlin, and others). On GPUs without a supported native FP4
    GEMM kernel, vLLM falls back to weight-only (W4A16) execution via Marlin
    and logs a warning; this may reduce throughput for compute-heavy
    workloads. Use `--linear-backend` to override the automatic selection
    (this replaces the deprecated `VLLM_NVFP4_GEMM_BACKEND` environment
    variable). Values relevant to NVFP4 include `cutlass`,
    `flashinfer_cutlass`, `flashinfer_cutedsl`, `flashinfer_trtllm`,
    `flashinfer_cudnn`, and `marlin`; see `KernelConfig` on the
    [Engine Arguments](../../configuration/engine_args.md) page and shown by
    `vllm serve --help=KernelConfig`.

!!! note
    For models quantized to MXFP8 with BF16 activations on SM100-family GPUs,
    use `--linear-backend flashinfer_trtllm` to select FlashInfer's TensorRT-LLM
    GEMM backend.

For Muse Spark NVFP4 on NVIDIA, the prepared-input FlashInfer TRT-LLM path
skips CUDA-graph padding rows when routing runs outside the expert kernel.
The router writes expert IDs of `-1` and zero weights in its existing fused
kernel. This requires a padding mask matching the routed token layout;
other dispatch paths retain their backend-specific behavior.
Set `VLLM_MOE_SKIP_PADDING=0` before starting the engine to disable this
optimization for comparisons.

## Benchmarking with dummy weights

For performance experiments with random weights, use `--load-format dummy`.
FP8 weights get random codes across the FP8 range, as checkpoints use it, so
compute-bound steps draw realistic power (a narrow range runs faster than real
weights on power-capped GPUs).
ModelOpt NVFP4 MoE layers initialize positive quantization scales with matching
gate/up global scales, including for FlashInfer MegaMoE
(`--moe-backend flashinfer_moe_ep_cutedsl`). On SM107 GPUs, see
[FlashInfer MegaMoE on SM107](../../serving/expert_parallel_deployment.md#flashinfer-megamoe-on-sm107).
Muse Spark's NVIDIA `deep_gemm_mega_moe` backend also supports dummy loading:
it initializes valid NVFP4 scales and finalizes its expert weights and residual
constants before the first forward. Enable expert parallelism for this backend.
Dummy weights are for benchmarking, not model quality evaluation. Normal
checkpoint loading uses the checkpoint's scales.

## Quantizing HuggingFace Models with PTQ

You can quantize HuggingFace models using the example scripts provided in the Model Optimizer repository. The primary script for LLM PTQ is typically found within the `examples/llm_ptq` directory.

Below is an example showing how to quantize a model using modelopt's PTQ API:

??? code

    ```python
    import modelopt.torch.quantization as mtq
    from transformers import AutoModelForCausalLM

    # Load the model from HuggingFace
    model = AutoModelForCausalLM.from_pretrained("<path_or_model_id>")

    # Select the quantization config, for example, FP8
    config = mtq.FP8_DEFAULT_CFG

    # Define a forward loop function for calibration
    def forward_loop(model):
        for data in calib_set:
            model(data)

    # PTQ with in-place replacement of quantized modules
    model = mtq.quantize(model, config, forward_loop)
    ```

After the model is quantized, you can export it to a quantized checkpoint using the export API:

```python
import torch
from modelopt.torch.export import export_hf_checkpoint

with torch.inference_mode():
    export_hf_checkpoint(
        model,  # The quantized model.
        export_dir,  # The directory where the exported files will be stored.
    )
```

The quantized checkpoint can then be deployed with vLLM. As an example, the following code shows how to deploy `nvidia/Llama-3.1-8B-Instruct-FP8`, which is the FP8 quantized checkpoint derived from `meta-llama/Llama-3.1-8B-Instruct`, using vLLM:

??? code

    ```python
    from vllm import LLM, SamplingParams

    def main():
        model_id = "nvidia/Llama-3.1-8B-Instruct-FP8"

        # Ensure you specify quantization="modelopt" when loading the modelopt checkpoint
        llm = LLM(model=model_id, quantization="modelopt", trust_remote_code=True)

        sampling_params = SamplingParams(temperature=0.8, top_p=0.9)

        prompts = [
            "Hello, my name is",
            "The president of the United States is",
            "The capital of France is",
            "The future of AI is",
        ]

        outputs = llm.generate(prompts, sampling_params)

        for output in outputs:
            prompt = output.prompt
            generated_text = output.outputs[0].text
            print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")

    if __name__ == "__main__":
        main()
    ```

## Running the OpenAI-compatible server

To serve a local ModelOpt checkpoint via the OpenAI-compatible API:

```bash
vllm serve <path_to_exported_checkpoint> \
  --quantization modelopt \
  --host 0.0.0.0 --port 8000
```

## Testing (local checkpoints)

vLLM's ModelOpt unit tests are gated by local checkpoint paths and are skipped
by default in CI. To run the tests locally:

```bash
export VLLM_TEST_MODELOPT_FP8_PC_PT_MODEL_PATH=<path_to_fp8_pc_pt_checkpoint>
export VLLM_TEST_MODELOPT_FP8_PB_WO_MODEL_PATH=<path_to_fp8_pb_wo_checkpoint>
pytest -q tests/quantization/test_modelopt.py
```

## Resident Qwen4Exp NVFP4 scales on SM120

Qwen3.8-Flash-Next NVFP4 can retain routed-expert block scales in a lossless
four-bit encoding with exact byte exceptions. Active experts reconstruct into
one shared native-layout buffer pair before the existing FlashInfer CUTLASS
GEMMs. The FP4 weights, scale values and MTP expert weights are unchanged.

```bash
vllm serve nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --engram-config '{"cpu_offload":true}' \
  --tensor-parallel-size 1 \
  --max-model-len 262144 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.97 --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --kernel-config '{"nvfp4_scale_compression":true}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

This option defaults off and requires SM120 and FlashInfer CUTLASS (selected
automatically for the opt-in). Tensor parallelism is supported: each rank
compresses its own shard of the expert scales and routes with the replicated
global expert ids. Pipeline/data parallelism, EP/EPLB, overlapping
microbatches, sleep, LoRA and CPU expert-weight offload are unsupported. PLE host offload is supported. Weight reload, mutation, checksums
and state export fail explicitly while scales alias mutable shared buffers.

Compression adds reconstruction work. Measure GPU KV capacity, decode,
uncached prefill and energy on the intended workload before enabling it.
Decode and short-prefill batches select active experts with a GPU histogram;
large prefills reconstruct all experts without route preparation.
The independent `--use-replayssm` option replays GDN and PLE drafts from a
per-request history with MTP; it can be evaluated separately or together with
resident compression.

Async scheduling is supported: forwards stay ordered on one stream, so the
shared scale buffers are never reused while a layer still reads them.

Two lossless capacity/latency options are independent of the kernel config:

- `VLLM_QWEN4_EXP_EMBED_TOKENS_HOST=1` keeps the target's input embedding
  table (1.18 GiB) in pinned host memory and reads its rows through UVA. The
  MTP drafter shares it. Lookups are exact; the freed memory goes to the KV
  cache.
- `"draft_lm_head_token_ranges": [[0, 98304], [248000, 248320]]` in
  `--speculative-config` restricts the MTP drafter's logits to those token-id
  ranges (row slices of the shared head, no copy). Qwen's BPE ids are roughly
  frequency ordered, so this drops about 60% of each draft step's head
  bandwidth at an unchanged acceptance length; target verification is
  unchanged. With tensor parallelism each rank scores the part of the ranges
  inside its vocab shard, and the logits are gathered as for the full head.
  Adding `"draft_lm_head_quantization": "fp8"` quantizes only those rows,
  with fitted per-row scales, into one compact FP8 head. On SM120 this raised
  C1 decode by about 5% at an unchanged acceptance rate, for about 250 MiB
  less KV cache.

`VLLM_QWEN4_EXP_FP8_DENSE=<regex>` (optionally with
`VLLM_QWEN4_EXP_FP8_DENSE_KERNEL=CutlassFp8BlockLinearKernel`) requantizes
matching BF16 target projections, e.g. `linear_attn\.(in_proj_qkvz|out_proj)$`,
to 128x128-block FP8 with dynamic 1x128 activation scales. This is lossy:
Qwen's own FP8 checkpoint keeps these layers in BF16. Qualify output quality
before enabling it.

Post-load FP8 placement releases the original BF16 backing allocation while
preserving the parameter object and its weight loader. This allows the smaller
FP8 weights to return memory to the KV-cache budget. It and the host embedding
move run in the model's post-load hook, after every checkpoint shard is
loaded, so they also apply to checkpoints such as Qwen's FP8 one whose shard
order loads the language model in several `load_weights` calls.

On NVIDIA, QSA rotates the normalized indexer queries and compressed keys
in FP32 before storing them at the configured precision. This avoids rounding
individual products before subtraction. Near the selection cutoff, corrected
scores can change which blocks are used.

The following kernel options also default off:

- `qwen4_exp_sm120_bf16_gemm` selects measured small-row BF16 projection
  plans in the target and MTP models. Other shapes and row counts retain
  standard dispatch.
- `qwen4_exp_sm120_moe_tactics` selects offline FlashInfer CUTLASS MoE
  tactics for the measured E512/top10/H2560 shapes: I640 per rank at TP1 and
  I320 per rank at TP2 (other tensor-parallel sizes are rejected). It requires
  resident scale compression and FlashInfer 0.7.2, 0.7.2.post1, 0.7.4 or
  0.7.6.post1; startup checks the native tactic table. These plans use
  deterministic FP32 expert reduction instead of atomic BF16 finalization.
  Other row counts use default tactics with the same deterministic
  finalization. Older plans used atomic finalization and can change logits
  and response length between identical requests. At TP2 the selected pairs
  reduce full-wrapper MoE time by 7-43% versus default dispatch on SM120 at
  450 W and match its output exactly on the screened inputs.
- `qwen4_exp_sm120_stable_marlin` orders routed tokens within each Marlin
  expert on Qwen4-35B-A3B (SM120, TP1, EP1, LoRA disabled). It keeps
  expert selection and weights intact. Up to 128 rows use a fused packing
  kernel for contiguous top-8 routes. Larger batches sort after alignment,
  which adds work during prefill. Enable it to reduce variation from
  split-K reductions when repeating a request.
- `qwen4_exp_sm120_stable_qsa` sorts the 512 selected blocks of four
  tokens by logical position before sparse attention and draft reuse
  on Qwen4 (SM120, TP1). This option works independently of stable
  Marlin packing. It preserves the selected set and padding. Ties at
  the selection cutoff can still change which blocks are selected.
- `qwen4_exp_sm120_qsa_bf16_query` retains BF16 queries with an FP8 KV cache
  for Qwen4-35B-A3B on SM120 at TP1. It avoids rounding the query to E4M3
  before attention. The dot product uses FP16 inputs and accumulates in FP32.
  The query buffer uses two bytes per element instead of one. The stored keys,
  values, scales and indexer precision are unchanged. This option defaults off.
  Check prefill latency before enabling it.
- `qwen4_exp_sm120_qsa_prefill` selects a one-split, 32-key QSA tile for BF16
  prefills with two local KV heads and at least 2048 rows (TP1 for
  Qwen3.8-Flash-Next; with TP2 each rank has one KV head and the option has no
  effect).
- `qwen4_exp_sm120_hc_up_mix` fuses the HC up projection with sigmoid and
  four-stream mixing at 6912, 8191 and 8192 rows. It preserves BF16 gate
  rounding and requires HC4/H2560/rank320 without LoRA. Other configurations
  retain the existing HC path.

To evaluate these options with the serving configuration above, use
`--use-replayssm` and replace its kernel configuration with:

```json
{
  "nvfp4_scale_compression": true,
  "qwen4_exp_sm120_bf16_gemm": true,
  "qwen4_exp_sm120_moe_tactics": true,
  "qwen4_exp_sm120_qsa_prefill": true,
  "qwen4_exp_sm120_hc_up_mix": true
}
```

These plans were measured on an RTX PRO 6000 at a fixed 450 W power limit.
They preserve the weight format and BF16 KV cache, but different GEMM and
attention reductions can change logits and generated continuations. Evaluate
quality, throughput, prefill and GPU-board energy on the intended workload
before enabling them.

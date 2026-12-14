# Quantization Guide

Model quantization is a technique that reduces model size and computational overhead by lowering the numerical precision of weights and activations, thereby saving memory and improving inference speed.

vLLM Ascend supports multiple quantization methods. This guide provides instructions for using different quantization tools and running quantized models on vLLM Ascend.

> **Note**
>
> You can choose to convert the model yourself or use the quantized model we uploaded.
> See [Kimi-K2-Instruct-W8A8](https://www.modelscope.cn/models/vllm-ascend/Kimi-K2-Instruct-W8A8).
> Before you quantize a model, ensure sufficient RAM is available.

## Quantization Tools

vLLM Ascend supports models quantized by two main tools: `ModelSlim` and `LLM-Compressor`.

### 1. ModelSlim (Recommended)

[ModelSlim](https://gitcode.com/Ascend/msmodelslim) is an Ascend-friendly compression tool focused on acceleration, using compression techniques, and built for Ascend hardware. It includes a series of inference optimization technologies such as quantization and compression, aiming to accelerate large language dense models, MoE models, multimodal understanding models, multimodal generation models, etc.

#### Installation

To use ModelSlim for model quantization, install it from its [official repository](https://gitcode.com/Ascend/msmodelslim):

```bash
# Install 26.0.0 version, this is currently the latest stable branch
git clone https://gitcode.com/Ascend/msmodelslim.git -b 26.0.0

cd msmodelslim

bash install.sh
```

#### Model Quantization

The following example shows how to generate W8A8 quantized weights for the [Qwen3-MoE model](https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen3-MOE/README.md):

**Quantization Script:**

```bash
cd example/Qwen3-MOE

# Support multi-card quantization
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False

# Set model and save paths
export MODEL_PATH="/path/to/your/model"
export SAVE_PATH="/path/to/your/quantized_model"

# Run quantization script
python3 quant_qwen_moe_w8a8.py --model_path $MODEL_PATH \
--save_path $SAVE_PATH \
--anti_dataset ../common/qwen3-moe_anti_prompt_50.json \
--calib_dataset ../common/qwen3-moe_calib_prompt_50.json \
--trust_remote_code True
```

After quantization completes, the output directory will contain the quantized model files.

For more examples, refer to the [official examples](https://gitcode.com/Ascend/msmodelslim/tree/master/example).

### 2. LLM-Compressor

[LLM-Compressor](https://github.com/vllm-project/llm-compressor) is a unified compressed model library for faster vLLM inference.

#### Installation

```bash
pip install llmcompressor
```

#### Model Quantization

`LLM-Compressor` provides various quantization scheme examples.

##### Dense Quantization

An example to generate W8A8 dynamic quantized weights for dense model:

```bash
# Navigate to LLM-Compressor examples directory
cd examples/quantization/llm-compressor

# Run quantization script
python3 w8a8_int8_dynamic.py
```

##### MoE Quantization

An example to generate W8A8 dynamic quantized weights for MoE model:

```bash
# Navigate to LLM-Compressor examples directory
cd examples/quantization/llm-compressor

# Run quantization script
python3 w8a8_int8_dynamic_moe.py
```

For more content, refer to the [official examples](https://github.com/vllm-project/llm-compressor/tree/main/examples).

The quantization types currently supported by LLM-Compressor can be viewed in the [`compressed_tensors_config`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/quantization/configs/compressed_tensors_config.py) file.

### 3. Native FP8 checkpoints (no quantization step needed)

Many models are now published directly in FP8, for example [Qwen/Qwen3.8-27B-FP8](https://modelscope.cn/models/Qwen/Qwen3.8-27B-FP8) and [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash). Their `config.json` carries `"quant_method": "fp8"` together with a `weight_block_size`, meaning every quantized weight is stored as `float8_e4m3fn` plus one `float32` scale per weight block. vLLM Ascend detects these checkpoints and, on hardware with an FP8 matmul, serves them as published, so no offline re-quantization is required:

```bash
vllm serve /path/to/Qwen3.8-27B-FP8 --trust-remote-code
vllm serve /path/to/GLM-5.3-Flash --tensor-parallel-size 8 --trust-remote-code
```

How the weights are executed is selected by `fp8_mode` in `--additional-config`:

| `fp8_mode` | Weight layout kept on device | Matmul used on 950PR&950DT |
| --- | --- | --- |
| `mxfp8` (default) | re-quantized to MXFP8, one E8M0 scale per 32 elements | MXFP8 matmul / grouped matmul |
| `native` | checkpoint values kept, one `float32` scale per 128x128 tile | block-wise FP8 (G-B) matmul / grouped matmul |

```bash
# Keep the checkpoint layout: no re-quantization of the weights at load time.
vllm serve /path/to/Qwen3.8-27B-FP8 --trust-remote-code \
    --additional-config '{"fp8_mode": "native"}'
```

`mxfp8` stays the default because it is currently the faster of the two; `native` keeps the checkpoint layout but its performance is still being optimized. Once that gap closes, `native` is expected to become the only path, and both `fp8_mode` and the MXFP8 implementation will be deprecated and removed, so no mode selection will be needed.

`native` needs `weight_block_size` `[128, 128]` and an 950PR&950DT device. A block scale cannot describe a shard smaller than one 128x128 tile, so every per-rank (and every replicated) dimension must span whole 128-wide tiles: checkpoints with narrow fused layers, such as a shared-expert `gate_up_proj`, must use a smaller `--tensor-parallel-size`. A fused projection may still end in a partial tile, which is how a DeepSeek/GLM-style `fused_qkv_a_proj` keeps its 576-wide `kv_a` half loadable, as long as every sub-matrix boundary inside it falls on a 128-wide tile boundary. Dynamic EPLB and the fused MC2 / MegaMoe path have no block-wise FP8 support. Since `native` is an explicit opt-in, any of these conditions fails at startup with an explanatory error instead of silently changing the numbers.

Either mode needs an FP8 matmul, so A2/A3 and Atlas 300I Duo reject such a checkpoint at startup. Dequantizing it into the model dtype there would double the weight footprint to run an unquantized GEMM, which is not what the checkpoint promises: serve the BF16 release of the model on those devices, or re-quantize it with ModelSlim or LLM-Compressor.

Layers the checkpoint left unquantized, such as `visual.merger.*` on multimodal models, are listed in `ignored_layers` or `modules_to_not_convert` and are served unquantized.

Only the block-wise flavour is supported. A native FP8 checkpoint without `weight_block_size` (per-tensor or per-channel scales) has no Ascend execution path yet; re-quantize it with ModelSlim or LLM-Compressor instead.

### 4. Online INT8 quantization from BF16 weights

Use `--quantization int8_per_channel` with a BF16 checkpoint and BF16 compute on A2, A3 or Ascend 950. The loader quantizes each selected weight to INT8 with one scale per output channel. The existing W8A8 kernels quantize activations dynamically per token. You do not need a calibration dataset or a second checkpoint.

!!! warning "Experimental"

    This path supports initial layerwise loading of Linear layers and gated routed experts without expert bias. It does not support FP16 compute, online LM heads, pre-quantized inputs, direct reload or training-time weight updates. The peak memory during loading depends on the order of the checkpoint tensors.

The Ascend shorthand selects both Linear layers and routed experts. The following commands select the same recipe.

```bash
vllm serve /path/to/Qwen3-30B-A3B --quantization int8_per_channel

vllm serve /path/to/Qwen3-30B-A3B --quantization online \
    --quantization-config '{"linear":"int8_per_channel_static","moe":"int8_per_channel_static"}'
```

To select only Linear layers, use `--quantization online` and set only `linear`. Use `moe` alone for routed experts. Leave the activation field unset for dynamic per-token INT8. Weight-only quantization and explicit `"activation": null` are unsupported. Avoid the `int8_per_channel_weight_only` shorthand, which some vLLM versions normalize to W8A8.

```bash
vllm serve /path/to/Qwen3-8B --quantization online \
    --quantization-config '{"linear":"int8_per_channel_static"}'
```

Use `ignore` to skip layers or `targets` to select individual projections. Explicit `targets` replace the shorthand's defaults. Use a weight specification inside `targets` and reserve `int8_per_channel` for the top-level `--quantization` option. All shards of a fused layer must use the same recipe. MLA/SFA consumes `kv_b_proj` in floating point. Broad recipes skip it and explicit requests to quantize it are rejected. The following example selects only the routed experts.

```bash
vllm serve /path/to/Qwen3-30B-A3B --quantization online \
    --quantization-config '{"targets":{"*mlp.experts*":{"weight":"int8_per_channel_static"}}}'
```

For tensor-parallel INT8, ranks that split the input dimension reduce the row maxima during loading. Tensor-sharded experts spanning data or prefill context parallel groups are unsupported. Each model must also support the requested compute dtype.

## Running Quantized Models

Once you have a quantized model which is generated by **ModelSlim**, you can use vLLM Ascend for inference by specifying the `--quantization ascend` parameter to enable quantization features, while for models quantized by **LLM-Compressor**, it is not necessary to add this parameter.

On Atlas 300I Duo, the ModelSlim backend does not support W4A4 or W4A8.
For Qwen3-14B, see the [W8A8SC-310 example](../../tutorials/models/Qwen3-Dense.md#51-single-node-online-deployment).

### ModelSlim W8A8 HiFloat8 on Ascend 950

On Ascend 950PR and 950DT, use a ModelSlim checkpoint whose
`quant_model_description.json` marks the quantized weights as `W8A8_HIF8`.
For example, to serve a compatible GLM-5.3-Flash checkpoint, run

```bash
vllm serve /path/to/GLM-5.3-Flash-W8A8-HIF8 \
    --quantization ascend --tensor-parallel-size 8 --enable-expert-parallel
```

The loader expects HiFloat8 codes stored as `uint8` and an FP32 `weight_scale`
per output channel. ModelSlim HiFloat8 weights omit `weight_offset`. All
components of a fused projection must use the same scheme. In particular,
the six input projections of a KDA layer must agree. Layers marked `FLOAT`
remain unquantized. Enabling HiFloat8 for the KV cache alone does not
enable HiFloat8 linear or routed expert weights.

The optional checkpoint field `hif8_act_quant_mode` selects
`dynamic_pertensor` (default) or `cast`. Dynamic quantization uses one
activation scale for the entire input tensor and defaults to
`hif8_dst_type_max=16.0`. The linear kernel receives this scale separately
from the per-channel weight scales. Routed experts combine the two scales
for each grouped matrix multiplication.

To use the activation mode from the [GLM-5.3-Flash accuracy evaluation on Ascend 950DT](../../tutorials/models/GLM5.3-Flash.md#73-w8a8-hifloat8-accuracy-on-ascend-950dt),
set the top-level field `"hif8_act_quant_mode": "cast"` in the local
`quant_model_description.json` before starting the server. This mode casts
activations directly to HiFloat8 without computing an activation scale.

### Offline Inference

```python
import torch

from vllm import LLM, SamplingParams

prompts = [
    "Hello, my name is",
    "The future of AI is",
]
# Set sampling parameters
sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=40)

llm = LLM(model="/path/to/your/quantized_model",
          max_model_len=4096,
          trust_remote_code=True,
          # Set appropriate TP and DP values
          tensor_parallel_size=2,
          data_parallel_size=1,
          # Specify `quantization="ascend"` to enable quantization for models quantized by ModelSlim
          quantization="ascend")

outputs = llm.generate(prompts, sampling_params)
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

### Online Inference

```bash
# Corresponding to offline inference
python -m vllm.entrypoints.api_server \
    --model /path/to/your/quantized_model \
    --max-model-len 4096 \
    --port 8000 \
    --tensor-parallel-size 2 \
    --data-parallel-size 1 \
    --served-model-name quantized_model \
    --quantization ascend \
    --trust-remote-code
```

## References

- [ModelSlim GitCode](https://gitcode.com/Ascend/msmodelslim)
- [LLM-Compressor GitHub](https://github.com/vllm-project/llm-compressor)
- [vLLM Quantization Guide](https://docs.vllm.ai/en/latest/features/quantization/)

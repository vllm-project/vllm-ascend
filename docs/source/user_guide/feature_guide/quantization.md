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

#### Experimental W2A8 Inference

DeepSeek-V4-Flash on Ascend 950 uses mixed W2 and MXFP4 expert weights with
dynamic MXFP8 activations. Both eager and graph execution require a separately
installed FlashInfer Ascend grouped feed-forward network (FFN) operator.

##### Check the ModelSlim checkpoint

Use a converted `deepseek_v4` directory with `config.json`, the tokenizer,
`quant_model_weights.safetensors.index.json` and all indexed shards.
`quant_model_description.json` must declare `model_quant_type` as `W2A8`.
Non-expert `W8A8_FP8` layers require `group_size=128`.

Each `layers.{layer}.ffn.experts.{expert}` needs separate `w1` (gate), `w3` (up)
and `w2` (down) projections without permutation tensors. Gate and up must share
a precision. The supported gate/up and down pairs are W2/W2, W2/MXFP4 and
MXFP4/MXFP4. Label each field in the quantization description as follows.

| Label | Fields per projection |
| --- | --- |
| `W2A8` | `packed_indices` (uint8), `codebooks` (E4M3) and `out_dim_scale` (uint64) |
| `W4A8_MXFP` | `weight` (packed uint8) and `scale` (E8M0) |

Each `out_dim_scale` word stores a positive finite FP32 value in its lower
32 bits. The upper 32 bits and the lowest 13 FP32 bits must be zero.

##### Build and check the Ascend 950 operator

Use [FlashInfer Ascend PR 32](https://gitcode.com/Ascend/flashinfer-ascend/pull/32)
at the revision below. It supports padded capacity, zero live rows and graph
capture for `mixed_quant_group_matmul_activation_quant_down`. The package
version alone does not identify these capabilities.

Build the A5 wheel in a clean vLLM Ascend environment with the serving versions
of CANN, PyTorch and `torch_npu`, the CANN development tools, CMake and a C++17
compiler. PR 32 documents a PyTorch 2.10 environment. Compatibility with the
PyTorch 2.13 stack needs verification on Ascend 950. Install only one package
providing the `flashinfer` module in each worker environment.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
git clone --no-checkout https://gitcode.com/Ascend/flashinfer-ascend.git
cd flashinfer-ascend
git fetch origin refs/merge-requests/32/head
git checkout --detach 414bf05983a9b58bd60fbc06edf088cf2ee2a75f
git submodule update --init --recursive
export FLASHINFER_CATLASS_ROOT="$PWD/3rdparty/catlass"
python3 -m pip install 'setuptools>=64,<81' wheel ninja pyyaml 'pytest>=8.3.2,<9'
python3 -m flashinfer.operators generate
python3 -m flashinfer.operators check
python3 -m flashinfer.aot.wheels --soc Ascend950 --output-dir dist
python3 -m pip install --no-deps dist/flashinfer_ascend_a5-*.whl
cd ..
```

Run the installed wheel checks outside the FlashInfer checkout. The vLLM Ascend
loader registers the Torch operator and checks its schema, `PrivateUse1` and
`Meta` kernels. The capability query checks the declaration. The self-test
executes the installed operator on an NPU.

```bash
python3 - <<'PY'
import torch
import torch_npu
from flashinfer.npu import GraphCapability, graph_requirements
from vllm_ascend.quantization.methods.w2a8.w2a8_runtime import FLASHINFER_KERNEL_ID, load_grouped_operator

load_grouped_operator(torch)
capability, _ = graph_requirements(FLASHINFER_KERNEL_ID)
assert capability == GraphCapability.CAPTURE_SAFE, capability
print(FLASHINFER_KERNEL_ID, capability)
PY
python3 -m flashinfer selftest --kernel-id ascendc/gemm/mixed_quant_group_matmul_activation_quant_down/native/Ascend950
```

Start fresh workers after installation. If you preload other custom operators,
include the wheel's `flashinfer/data/op_packages/*/packages/vendors/flashinfer_mixed_quant_group_matmul_activation_quant_down`
directory in `ASCEND_CUSTOM_OPP_PATH` before the first custom operation.
CANN caches the vendor registry at first use.

##### Run an eager smoke test

Use four visible Ascend 950 devices with sufficient free memory for TP4, DP1
and EP4. Set `MODEL` to the converted checkpoint.

```bash
MODEL=/models/DeepSeek-V4-Flash-ModelSlim-W2A8
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$MODEL" \
    --host 127.0.0.1 --port 8000 --served-model-name dsv4-w2a8 \
    --quantization ascend --dtype bfloat16 --tokenizer-mode deepseek_v4 \
    --tensor-parallel-size 4 --data-parallel-size 1 \
    --enable-expert-parallel --expert-placement-strategy linear \
    --max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 8 \
    --enable-chunked-prefill --block-size 32 --kv-cache-dtype fp8 \
    --attention-config '{"indexer_kv_dtype":"fp8"}' \
    --enforce-eager --compilation-config '{"mode":0,"cudagraph_mode":"NONE"}' \
    --additional-config '{"enable_flashcomm1":false,"mix_placement":false,"enable_shared_expert_dp":false}'
```

From another terminal, check for a nonempty completion and inspect the worker logs.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"dsv4-w2a8","prompt":"The capital of France is","temperature":0,"max_tokens":32}'
```

Use BF16 model activations and linear placement of complete experts across
1, 2, 4 or 8 ranks. PCP2/4 requires eager prefill with TP1/DP1. Combined TP
and DP, shared-expert DP, FlashComm, DCP, EPLB, speculative decoding, LoRA,
pipeline parallelism, weight offload and sleep mode are unsupported.
`FULL_DECODE_ONLY` graphs require `enable_static_kernel=false` under
`ascend_compilation_config`.

On Ascend 950, run `python3 -m pytest -q tests/operators/mixed_quant_group_matmul_activation_quant_down/`
from the pinned FlashInfer checkout to check precision, padding and graph replay.
Before deployment, verify model accuracy, memory use and throughput, and compare
decode replay with eager output as live row counts change, including empty ranks.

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

## Running Quantized Models

Once you have a quantized model which is generated by **ModelSlim**, you can use vLLM Ascend for inference by specifying the `--quantization ascend` parameter to enable quantization features, while for models quantized by **LLM-Compressor**, it is not necessary to add this parameter.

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

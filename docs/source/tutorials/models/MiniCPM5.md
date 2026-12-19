# MiniCPM5-1B / MiniCPM5-2B

## 1 Introduction

MiniCPM5-1B and MiniCPM5-2B are the small dense language models in OpenBMB's
MiniCPM5 series. Both are standard `LlamaForCausalLM` checkpoints
(`model_type=llama`) with a SwiGLU MLP and RoPE, so they run on vLLM Ascend's
generic Llama path with **no model-specific Ascend kernel and no
`--model-impl` override**. This tutorial covers the Ascend-specific
configuration, deployment, functional verification, accuracy evaluation, and
known limitations.

| Model | Params | hidden | layers | context | weights (BF16) |
| --- | --- | --- | --- | --- | --- |
| MiniCPM5-1B | ~1B | 1536 | 24 | 32K | ~2.1 GiB |
| MiniCPM5-2B | ~2B | 2048 | 42 | 128K | ~4.8 GiB |

The models are marked experimental in the support matrix until the single-card
E2E accuracy cases pass in CI on Atlas A2 hardware.

## 2 Supported Features

| Feature | Status | Notes |
| --- | --- | --- |
| BF16 inference | ✅ | `--dtype bfloat16`; checkpoints are BF16 |
| FP16 inference | 🟡 | Not part of the validated configuration |
| Tensor parallelism | 🟡 | TP1 validated; TP is generic and works when heads divide |
| Expert parallelism | ❌ | Dense models, no MoE experts |
| Pipeline / data parallelism | 🟡 | Handled by generic paths; not separately qualified |
| Chunked prefill, prefix caching | 🟡 | Enabled by default; not separately qualified |
| ACLGraph | ✅ | Generic path; `--enforce-eager` is the fallback |
| Quantization (W8A8/W4A8) | ❌ | No Ascend quantized checkpoint provided or validated |
| LoRA, speculative decoding, MTP | ❌ | Not provided by these checkpoints |
| Atlas 300I DUO (310P) | ❌ | Not supported by this configuration |

Refer to the [Supported Models](../../user_guide/support_matrix/supported_models.md)
page for the authoritative matrix and to the
[Feature Guide](../../user_guide/feature_guide/index.md) for feature configuration.

### Supported dtype, devices, and limits

- **dtype:** BF16 only for the validated path. Use `--dtype bfloat16`.
- **devices:** Atlas A2 inference products. A3 uses the same software path but
  is not part of the current validated matrix. Atlas 300I DUO (310P) is unsupported.
- **parallelism:** single NPU (`--tensor-parallel-size 1`) is the default.
- **context length:** 1B supports 32K and 2B supports 128K from
  `max_position_embeddings`. Start with `--max-model-len 4096`, the value used by
  the E2E configuration, and raise it only after checking NPU memory.
- **memory:** BF16 weights are ~2.1 GiB (1B) and ~4.8 GiB (2B), so a single
  32 GB card is sufficient. The E2E configuration uses `--gpu-memory-utilization 0.8`
  to keep headroom on small cards; on 64 GB cards it can be relaxed.

## 3 Prerequisites

### 3.1 Model Weight

| Weight version | Hardware requirement | Download |
| --- | --- | --- |
| `MiniCPM5-1B` (BF16) | 1 Atlas A2 NPU (32 GB is enough) | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-1B) \| [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B) |
| `MiniCPM5-2B` (BF16) | 1 Atlas A2 NPU (32 GB is enough) | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B) \| [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B) |

> **Path description:** Download the checkpoint to a directory of your choice and
> record the absolute path, for example `/models/MiniCPM5-2B`. Replace
> `<YOUR_MODEL_PATH>` in the commands below with that path.

Both checkpoints are plain Llama configs, so `--trust-remote-code` is **not**
required.

### 3.2 Environment Check

```bash
npu-smi info
python -c "import torch, torch_npu; print(torch.npu.device_count(), torch.npu.get_device_name(0))"
```

The command should report at least one available Ascend NPU.

## 4 Installation

Use the vLLM Ascend image that matches the vLLM version installed in the
container. The following example uses the documented release placeholder;
replace it with the actual image tag for your environment.

```bash
export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}

docker run --rm \
  --name vllm-ascend-minicpm5 \
  --shm-size=1g \
  --net=host \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /root/.cache:/root/.cache \
  -v /models:/models \
  -it $IMAGE bash
```

Verify the runtime:

```bash
pip show vllm vllm-ascend
```

Both packages must be present. For source installation, follow the
[Installation Guide](../../getting_started/installation.md).

## 5 Online Service Deployment

### 5.1 Single-NPU Deployment

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

vllm serve <YOUR_MODEL_PATH> \
  --served-model-name minicpm5-2b \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.8 \
  --host 0.0.0.0 \
  --port 8000
```

Successful startup contains:

```text
INFO:     Application startup complete.
```

Recommended parameter meanings:

| Parameter | Recommended value | Reason |
| --- | --- | --- |
| `--dtype` | `bfloat16` | Matches the checkpoint and validated kernels |
| `--max-model-len` | `4096` | Conservative tested length; raise after checking memory |
| `--tensor-parallel-size` | `1` | Single-card baseline |
| `--gpu-memory-utilization` | `0.8` | Leaves headroom on 32 GB cards for activations |

Use the same command for `MiniCPM5-1B` with `--served-model-name minicpm5-1b`.

## 6 Functional Verification

Chat Completions request:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minicpm5-2b",
    "messages": [
      {"role": "user", "content": "用一句话介绍杭州。"}
    ],
    "temperature": 0,
    "max_tokens": 64
  }'
```

Expected result: HTTP 200, a non-empty `choices[0].message.content`, and
`finish_reason` equal to `stop` or `length`.

Offline API:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="<YOUR_MODEL_PATH>",
    dtype="bfloat16",
    max_model_len=4096,
    gpu_memory_utilization=0.8,
)
outputs = llm.generate(
    ["The capital of France is", "1, 1, 2, 3, 5, 8,"],
    SamplingParams(temperature=0.0, max_tokens=32),
)
for output in outputs:
    print(output.outputs[0].text)
```

## 7 Accuracy Evaluation

The E2E configuration evaluates GSM8K with 5-shot prompting using the standard
`Question:/Answer:` prompt (no chat template):

```bash
python -m pytest -sv tests/e2e/models \
  --config tests/e2e/models/configs/MiniCPM5-2B.yaml \
  --tp-size 1
```

Reference results on Atlas A2 (910B2 64 GB, TP1, BF16, ACLGraph), lm-eval 0.4.13,
GSM8K 5-shot:

| Model | strict-match | flexible-extract |
| --- | --- | --- |
| MiniCPM5-1B | see `MiniCPM5-1B.yaml` | see `MiniCPM5-1B.yaml` |
| MiniCPM5-2B | 0.7271 | 0.7210 |

The YAML thresholds are compared against the measured value with the existing
`RTOL=0.05` in `test_lm_eval_correctness.py`.

## 8 Performance Evaluation

Use a workload representative of the target service:

```bash
vllm bench serve \
  --model minicpm5-2b \
  --tokenizer <YOUR_MODEL_PATH> \
  --dataset-name random \
  --random-input 1024 \
  --random-output 256 \
  --num-prompts 200 \
  --request-rate 1 \
  --save-result \
  --result-dir ./benchmarks/minicpm5-2b
```

Record TTFT, TPOT, output throughput, request throughput, and NPU memory.
Performance depends on the Atlas model, driver/CANN version, `max-model-len`,
batch size, and whether ACLGraph is enabled; do not compare runs collected with
different settings.

## 9 Known Limitations and Troubleshooting

- **BF16 only.** W8A8/W4A8, FP16, and quantized community checkpoints are
  outside the validated path.
- **Long context is theoretical.** The E2E configuration uses 4096 tokens.
  Long-context accuracy and peak memory at 32K/128K have not been qualified.
- **No custom kernels.** Both models reuse the upstream Llama path; do not add a
  `vllm_ascend/models/minicpm5.py` unless a reproducible Ascend kernel defect is
  demonstrated.
- **Out of memory.** Lower `--max-model-len` first, then reduce
  `--gpu-memory-utilization`; use `--enforce-eager` if graph capture is unstable
  in memory-constrained containers.

For environment and general parameter issues, see the [Public FAQs](../../faqs.md).

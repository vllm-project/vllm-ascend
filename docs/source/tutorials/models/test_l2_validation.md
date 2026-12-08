# Nemotron-Nano-9B-v2

## 1 Introduction

Nemotron-Nano-9B-v2 is a hybrid Mamba-Transformer model released by NVIDIA. It targets
long-context reasoning and tool-calling workloads. vLLM-Ascend supports it on Atlas A2
and Atlas A3 series products.

The model weights are distributed in BF16 and FP8 checkpoints. This tutorial walks
through installation, single-node deployment, verification, accuracy evaluation and
performance evaluation.

## 2 Supported Features

Please refer to the [Supported Features List](../../user_guide/support_matrix/supported_models.md)
for the full support matrix.

Please refer to the [Feature Guide](../../user_guide/feature_guide/index.md) for feature
configuration information.

## 3 Prerequisites

### 3.1 Model Weight

Download the weights from Hugging Face:

```bash
hf download nvidia/Nemotron-Nano-9B-v2 --local-dir /mnt/weights/Nemotron-Nano-9B-v2
```

## 4 Environment Setup

### 4.1 Install vLLM-Ascend

|vllm_ascend_version| is the version validated in this document.

```bash
pip install vllm-ascend==|vllm_ascend_version|
```

:::{note}
Install the matching torch-npu package before running the model.
:::

## 5 Single-Node Deployment

### 5.1 Online Serving

Start the server with the following command:

```bash
vllm serve /mnt/weights/Nemotron-Nano-9B-v2 \
  --served-model-name nemotron-nano \
  --gpu-memory-utilization 1.5 \
  --max-model-len 131072 \
  --tensor-parallel-size 1
```

=== "A3"

    ```bash
    vllm serve /mnt/weights/Nemotron-Nano-9B-v2 --tensor-parallel-size 2
    ```

::::{tab-item} A2

```bash
vllm serve /mnt/weights/Nemotron-Nano-9B-v2 --tensor-parallel-size 1
```

::::

## 6 Verification

Send a request to the running service:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "nemotron-nano", "messages": [{"role": "user", "content": "Hello"}]}'
```

## 7 Accuracy Evaluation

### 7.1 AIME25

```bash
lm_eval --model local-completions \
  --model_args base_url=http://localhost:8000/v1/completions \
  --tasks aime25 --batch_size 8
```

```text
| Task   | Metric | Value |
| ------ | ------ | ----- |
| aime25 | acc    | 0.821 |
```

## 8 Performance Evaluation

Measure serving throughput with the benchmark client:

```bash
vllm bench serve --model nemotron-nano --num-prompts 1000 \
  --input-len 4096 --output-len 512
```

```text
============ Serving Benchmark Result ============
Successful requests:                     1000
Output token throughput (tok/s):         2350.62
Mean TTFT (ms):                          118.40
```

## 10 Troubleshooting

If the server exits during startup with an OOM error, the weights did not fit into the
available device memory. See [Single-Node Deployment](#51-online-serving) for the launch
options.

| Symptom | Cause |
| --- | --- |
| Server exits with OOM | Device memory is insufficient |

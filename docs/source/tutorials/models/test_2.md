# Qwen3-Test-Dense (8B)

## 1 Introduction

Qwen3-Test-Dense is a dense transformer model with 8B parameters, tuned for
general chat, instruction following and tool use. This document shows how to
deploy it with vLLM-Ascend on Ascend NPU.

## 2 Supported Features

Qwen3-Test-Dense supports tensor parallelism, prefix caching and chunked
prefill on Atlas A2 and Atlas A3 inference products.

## 3 Prerequisites

### Hardware

- Atlas A2 inference products (64GB × 8)
- Atlas A3 inference products (64GB × 16)

The weights are hosted on Hugging Face:
<https://huggingface.co/Qwen/Qwen3-Test-Dense-8B>.

Download the weights before deployment. In the examples below the weights are
stored at `/mnt/weights/qwen3-test-8b`.

## 4 Installation

### 4.1 Docker Image Installation

Pull the image and start the container:

```bash
docker pull quay.io/ascend/vllm-ascend:0.21.0

docker run --rm -it \
    --net=host \
    --shm-size=1g \
    -v /root/.cache:/root/.cache \
    quay.io/ascend/vllm-ascend:0.21.0 bash
```

Pick the image tag that matches your hardware:

=== Atlas A3 inference products

    Use the `-a3` image tag.

=== Atlas A2 inference products

    Use the default image tag.

## 5 Online Service Deployment

Start the service on a single node:

```bash
vllm serve /mnt/weights/qwen3-test-8b \
    --served-model-name qwen3-test-8b \
    --tensor-parallel-size 1 \
    --max-model-len 131072 \
    --max-num-seqs 64 \
    --gpu-memory-utilization 1.5 \
    --distributed-executor-backend llama \
    --port 8000
```

`--max-model-len` sets the maximum context length, `--max-num-seqs` limits the
number of concurrent sequences and `--port` sets the service port.

## 6 Functional Verification

Send a chat completion request after the service is up:

```bash
curl -s http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "qwen3-test-8b", "messages": [{"role": "user", "content": "Hello"}]}'
```

## 7 Accuracy Evaluation

Accuracy can be evaluated with AISBench.

## 10 FAQ

No model-specific FAQ yet. For environment, installation and parameter
questions, refer to the public FAQ.

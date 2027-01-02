# Qwen3.5-35B-A3B

## 1 Introduction

Qwen3.5-35B-A3B is a sparse MoE model in the Qwen3.5 family, with 35B total parameters and about 3B activated parameters per token. It uses the hybrid attention architecture of the Qwen3.5 family (linear attention combined with full attention), which makes it suitable for long-context online serving on Ascend hardware.

vLLM Ascend has supported `Qwen3.5-35B-A3B` since `v0.17.0rc1`. This tutorial focuses on single-node online serving of the native BF16 checkpoint on the Atlas 800I A3 Series using one A3 Series card (two dies) with tensor parallelism (TP=2) across the two dies.

The deployment examples in this guide were validated on vLLM Ascend `v0.30.0`. If you use a newer version, check its release notes to see whether you need to adjust the configuration.

## 2 Supported Features

Refer to [supported features](../../user_guide/support_matrix/supported_features.md) to get the model's supported feature matrix, including BF16, chunked prefill, automatic prefix caching, asynchronous scheduling, tensor parallelism, expert parallelism, and ACLGraph support.

Refer to [Feature Guide](../../user_guide/feature_guide/index.md) to get feature configuration details.

## 3 Prerequisites

### 3.1 Model Weight

| Weight Version | Hardware Requirements | Download Links |
| -------------- | --------------------- | -------------- |
| `Qwen3.5-35B-A3B` (BF16 version) | 1 A3 Series card (two dies, TP=2, validated in this tutorial); a full A3 Series node (64GB x 16) also works with a larger TP size | [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen3.5-35B-A3B) |

Set `VLLM_USE_MODELSCOPE=True` to download the model weight from ModelScope, or download it in advance and record the local path. Ensure the model path in the subsequent deployment command matches this directory.

## 4 Installation

### 4.1 Docker Image Installation {: #41-docker-image-installation }

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

{% include "getting_started/installation/ascend_docker_runtime_glibc_warning.inc.md" %}

Refer to [using Docker](../../getting_started/installation.md#installation-ascend-docker-runtime) for the complete installation guide.

=== "A3 Series"

    The following example starts a container with the two dies of one A3 Series card (`/dev/davinci0` and `/dev/davinci1`) for the TP=2 deployment used in this tutorial. Download the model weight to `/root/.cache` in advance, or mount the directory that contains it.

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3
    export NAME=vllm-ascend-qwen3.5-35b

    docker run -d --init -it --name "$NAME" \
        --platform linux/arm64 \
        --shm-size=10g \
        --device /dev/davinci0 \
        --device /dev/davinci1 \
        --device /dev/davinci_manager \
        --device /dev/devmm_svm \
        --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -v /root/.cache:/root/.cache \
        -p 8000:8000 \
        "$IMAGE" bash
    ```

### 4.2 Source Code Installation

You can also build and install `vllm-ascend` from source. Refer to [set up using Python](../../getting_started/installation.md#installation-software-environment).

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment

The following example runs the native BF16 checkpoint on one A3 Series card (two visible dies `0,1`) with TP=2 and up to 33792 context length.

```shell
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export LD_PRELOAD=/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/libjemalloc.so
export HCCL_OP_EXPANSION_MODE="AIV"
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export GE_USE_STATIC_MEMORY=1
export ACLNN_CACHE_LIMIT=100000

vllm serve /root/.cache/models/Qwen3.5-35B-A3B \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 2 \
  --data-parallel-size 1 \
  --served-model-name qwen3.5-35b \
  --dtype bfloat16 \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-model-len 33792 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --async-scheduling \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1,2,4,8,16,24,32,48,64,96,128,160,192,256]}' \
  --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": true, "enable_super_kernel": true}, "enable_fused_mc2": 1}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  2>&1 | tee vllm_serve_qwen3.5-35b.log
```

**Key parameters:**

- `ASCEND_RT_VISIBLE_DEVICES=0,1` and `--tensor-parallel-size 2` run one model instance on one A3 Series card using its two dies (`0,1`). Adjust the visible dies according to the available devices.
- `VLLM_USE_V2_MODEL_RUNNER=1` selects Model Runner V2 for this deployment example.
- `VLLM_ENGINE_READY_TIMEOUT_S=3600` extends the engine ready timeout. Enabling static kernel generation and full decode ACLGraph capture increases the first startup time, so allow enough time for the service to finish graph capture before sending requests.
- `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` reduces memory fragmentation for large KV cache allocations.
- `LD_PRELOAD` enables jemalloc, which is bundled with the CANN toolkit shipped in the image and reduces host memory allocator overhead. `ascend-toolkit/latest` resolves to the toolkit version installed in the image; if the library is not found at this path, locate it with `find /usr/local/Ascend -name "libjemalloc*"` and use that path instead.
- `HCCL_OP_EXPANSION_MODE=AIV` enables the AIV expansion mode for HCCL communication operators.
- `OMP_NUM_THREADS=1` and `TASK_QUEUE_ENABLE=1` reduce host-side scheduling overhead.
- `GE_USE_STATIC_MEMORY=1` and `ACLNN_CACHE_LIMIT=100000` stabilize GE memory planning and enlarge the ACLNN cache for long-context workloads.
- `--dtype bfloat16` runs the native BF16 checkpoint.
- `--mamba-ssm-cache-dtype bfloat16` sets the storage dtype of the linear-attention (Mamba SSM) state cache used by the hybrid attention layers.
- `--max-model-len 33792` sets the maximum input plus output length for a single request. Ensure enough KV cache is available for the required context length; reduce it if startup reports OOM.
- `--max-num-seqs 256` allows up to 256 concurrently scheduled requests. Reduce it if KV cache or graph capture memory is insufficient.
- `--max-num-batched-tokens 16384` limits the number of tokens processed in one scheduler step and improves prefill throughput for long-input workloads.
- `--gpu-memory-utilization 0.90` sets the fraction of device memory available to the model executor. Reduce it if startup or runtime requests report OOM.
- `--async-scheduling` enables asynchronous scheduling to overlap host scheduling with device execution.
- `--compilation-config` enables full decode ACLGraph replay (`FULL_DECODE_ONLY`) and lists the decode batch sizes captured during startup. Include the batch sizes that match your target concurrency.
- `--additional-config` enables npugraph_ex, static kernel generation, and Super Kernel through `ascend_compilation_config`, and enables fused MC2 operators for MoE dispatch/combine (`enable_fused_mc2`).
- `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` enables Qwen3.5 MTP speculative decoding with three draft tokens per step. Tune the number of speculative tokens based on your workload.

## 6 Functional Verification

After the server is started, send a request to verify basic model functionality. Replace `<SERVED_MODEL_NAME>` with the value of `--served-model-name` from your launcher (`qwen3.5-35b` in the example above).

```shell
curl http://<server_ip>:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<SERVED_MODEL_NAME>",
    "prompt": "The future of AI is",
    "max_tokens": 50,
    "temperature": 0
  }'
```

Expected result: the HTTP status is 200 and the JSON response contains a `choices` field with generated text.

## 7 Accuracy Evaluation

### 7.1 Using AISBench

Refer to [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md) for details.

### 7.2 Using Language Model Evaluation Harness

Refer to [Using lm_eval](../../developer_guide/evaluation/using_lm_eval.md) for installation and usage details. When using online serving, set `base_url` to the endpoint started in [Section 5](#5-online-service-deployment), and set `TOKENIZER_PATH` to the local directory that contains the tokenizer files for the served checkpoint from [Section 3.1](#31-model-weight). For example:

```shell
SERVED_MODEL_NAME="qwen3.5-35b"
TOKENIZER_PATH="/root/.cache/models/Qwen3.5-35B-A3B"
BASE_URL="http://127.0.0.1:8000/v1/completions"

lm_eval \
  --model local-completions \
  --model_args "model=${SERVED_MODEL_NAME},tokenizer=${TOKENIZER_PATH},tokenizer_backend=huggingface,base_url=${BASE_URL},tokenized_requests=False,trust_remote_code=True" \
  --tasks gsm8k \
  --output_path ./
```

## 8 Performance Evaluation

### 8.1 Using AISBench

Refer to [Using AISBench for performance evaluation](../../developer_guide/evaluation/using_ais_bench.md#execute-performance-evaluation) for details.

### 8.2 Using vLLM Benchmark

Refer to [vLLM benchmark](https://docs.vllm.ai/en/latest/benchmarking/) for more details.

## 9 Performance Tuning

### 9.1 Recommended Configurations

The following configuration is for reference only and follows the deployment example in [Section 5.1](#51-single-node-online-deployment). The optimal configuration depends on hardware type, maximum input/output length, request concurrency, prefix cache hit rate, and workload mix. Refer to [Section 9.2](#92-tuning-guidelines) to tune it for your workload.

| Scenario | Deployment Mode | Total NPUs | Weight Version | Key Considerations |
| -------- | --------------- | ---------- | -------------- | ------------------ |
| Throughput-oriented online serving | Single-node online serving | 2 (1 A3 Series card, two dies) | BF16 | [Section 5.1](#51-single-node-online-deployment): TP=2, DP=1, `--max-model-len 33792`, `--max-num-seqs 256`, `--max-num-batched-tokens 16384`, full decode ACLGraph with explicit capture sizes, static kernel generation, Qwen3.5 MTP with 3 speculative tokens. |

### 9.2 Tuning Guidelines

Refer to [Public Performance Tuning Documentation](../../developer_guide/performance_and_debug/optimization_and_tuning.md) for general tuning methods, and refer to [Feature Matrix](../../user_guide/support_matrix/feature_matrix.md) for feature descriptions.

Recommended tuning order:

1. Use single-node deployment. If more throughput is required, increase local DP groups within the same node.
2. Choose the maximum context length with `--max-model-len`. Long context increases KV cache usage, so reduce `--max-num-seqs` or `--gpu-memory-utilization` if OOM occurs.
3. Tune `--max-num-seqs` according to service concurrency. Requests above this value wait in the queue and the waiting time is counted in TTFT and TPOT.
4. Tune `--max-num-batched-tokens`. Larger values usually improve prefill throughput but increase activation memory. Decode-heavy workloads usually need smaller values.
5. Tune `--gpu-memory-utilization`. Increase it to provide more KV cache, but leave headroom for runtime memory fluctuation and expert imbalance.
6. Tune ACLGraph capture. `FULL_DECODE_ONLY` is recommended for decode. If you set `cudagraph_capture_sizes` manually, include the decode batch sizes that match your target concurrency (the example in [Section 5.1](#51-single-node-online-deployment) covers 1 to 256).
7. Enable Qwen3.5 MTP speculative decoding (`mtp`) and check the acceptance rate in the serving logs. Tune the number of speculative tokens based on acceptance rate, request concurrency, and measured latency and throughput.

!!! note

    Enabling static kernel generation and Super Kernel increases compilation time during startup. Wait for the service to finish graph capture and report that it is ready before sending requests, or raise `VLLM_ENGINE_READY_TIMEOUT_S` if startup exceeds the default timeout.

### 9.3 Model-Specific Optimizations

| Optimization | Enablement | Benefit | Notes |
| ------------ | ---------- | ------- | ----- |
| Hybrid attention support | Enabled by model implementation | Supports Qwen3.5 long-context inference. | Tune context length based on KV cache capacity; set `--mamba-ssm-cache-dtype` explicitly if you need a different state cache dtype. |
| Full decode ACLGraph | `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY", "cudagraph_capture_sizes": [...]}'` | Reduces operator dispatch overhead and stabilizes decode performance. | Recommended for decode-heavy serving. |
| Qwen3.5 MTP speculative decoding | `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` | Improves decode throughput and single-stream speed. | Validate stability, TTFT, TPOT, and throughput for your workload. |
| Asynchronous scheduling | `--async-scheduling` | Overlaps host scheduling with device execution. | Recommended for online serving. |
| Fused MC2 operators | `--additional-config '{"enable_fused_mc2": 1}'` | Uses fused HCCL operators for MoE dispatch/combine. | Applies to MoE models; keep it enabled in this deployment example. |

## 10 FAQ

For common environment, installation, and general parameter issues, refer to [Public FAQs](../../faqs.md). This section covers model-specific issues for Qwen3.5-35B-A3B and the container startup error described under [glibc version error when starting the container](#docker-runtime-glibc-faq).

### 10.1 Why does the service report OOM during startup or soon after accepting requests?

**Phenomenon:** The service fails during profile run, or it starts successfully but reports OOM when real traffic arrives.

**Cause:** Long-context serving of the hybrid-attention model consumes a large KV cache. Large `--max-model-len`, large `--max-num-seqs`, large `--max-num-batched-tokens`, or high `--gpu-memory-utilization` can leave insufficient HBM headroom.

**Solution:** Lower `--max-model-len`, lower `--max-num-seqs`, lower `--max-num-batched-tokens`, or reduce `--gpu-memory-utilization`. Keep `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`.

### 10.2 Why does enabling prefix caching not improve performance?

**Phenomenon:** Prefix caching is enabled, but throughput or latency does not improve.

**Cause:** Prefix caching only helps when requests share reusable prefixes. For random prompts or low cache hit rates, it may add memory pressure without visible gains.

**Solution:** Enable prefix caching for repeated-prefix workloads. For random benchmark datasets or memory-constrained long-context workloads, compare with `--no-enable-prefix-caching`.

### 10.3 Container Start Fails with a glibc Version Error {: #docker-runtime-glibc-faq }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}

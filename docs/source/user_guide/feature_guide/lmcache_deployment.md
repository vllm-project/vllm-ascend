# LMCache Deployment

This document describes how to deploy LMCache, a KV cache management engine for LLM serving on vLLM Ascend, and how to verify that prefix cache reuse reduces Time To First Token and increases throughput. It is intended for users who serve models with vLLM Ascend.

## Feature Introduction

[LMCache](https://github.com/LMCache/LMCache) is a KV cache management engine for LLM serving. On vLLM Ascend it runs in multiprocess (MP) mode: a standalone `lmcache server` process stores KV caches in host memory, and each vLLM instance attaches to it through the `LMCacheMPConnector` built into vLLM. Requests that share a prefix with an earlier request load its KV cache from LMCache instead of recomputing it, which reduces Time To First Token (TTFT) and increases throughput.

The supported vLLM Ascend version, hardware, and software stack are listed in the prerequisites of the [Ascend NPU](https://docs.lmcache.ai/platform/devices/npu/index.html) page in the LMCache documentation. The same page covers the installation and links to the deployment guides.

### Usage Scenarios

| Scenario | Applicable Conditions |
|---|---|
| Requests that share a prefix | Multi-turn conversations, a common system prompt, or RAG context that is reused across requests |
| Prefixes evicted from the vLLM prefix cache | The LMCache server keeps KV caches in host memory, which usually provides more capacity than the NPU memory behind vLLM's own prefix cache |

### Constraints and Limitations

| Category | Description |
|---|---|
| Hardware | Listed in the prerequisites of the LMCache documentation. |
| Deployment Scenario | Single node: the LMCache server and vLLM Ascend run on the same host. |
| Model | Listed under the supported KV cache formats of the LMCache documentation. |
| Software Dependencies | LMCache installed in the same Python environment as vLLM Ascend, because the connector imports the `lmcache` package. |

## Feature Usage

### Environment Preparation

- Start a vLLM Ascend container as described in the [Installation Guide](../../getting_started/installation.md).
- Inside the container, install LMCache in the same Python environment as vLLM Ascend, as described in the LMCache documentation.

### Usage Example

1. Start the LMCache server:

    ```bash
    lmcache server --chunk-size 128 --l1-size-gb 50 \
        --eviction-policy LRU
    ```

2. Once the server has started, start vLLM in a second shell. The model arguments are the same as for a run without LMCache; see the [model tutorials](../../tutorials/models/index.md):

    ```bash
    vllm serve <model> \
        ... \
        --kv-transfer-config '{
          "kv_connector": "LMCacheMPConnector",
          "kv_role": "kv_both"
        }'
    ```

    Expected output: vLLM starts without errors, and `curl http://localhost:8000/v1/models` returns HTTP 200 with the model.

### Verifying the Feature

To make the check unambiguous, add `--no-enable-prefix-caching` to the vLLM command, so that a reused prefix can only come from LMCache and not from vLLM's built-in prefix cache.

1. Send the same long prompt, at least several hundred tokens, twice:

    ```bash
    curl http://localhost:8000/v1/completions \
        -H "Content-Type: application/json" \
        -d '{
          "model": "<model>",
          "prompt": "<long prompt>",
          "max_tokens": 32
        }'
    ```

2. Check the engine statistics in the vLLM log. Expected output: after the second request, the periodic statistics report a non-zero `External prefix cache hit rate`, for example:

    ```output
    ... External prefix cache hit rate: 42.7%
    ```

## Configuration Parameters

| Parameter | Type | Default Value | Required | Value Range | Description |
|------|------|--------|------|----------|------|
| `kv_connector` | str | `None` | Yes | `LMCacheMPConnector` | The vLLM connector that attaches to the LMCache server |
| `kv_role` | str | `None` | Yes | `kv_both` | The instance both stores and reuses KV cache |
| `--chunk-size` | int | 256 | No | Positive integer | Minimum number of tokens in a KV cache chunk |
| `--l1-size-gb` | float | `None` | Yes | Positive number | Size of the KV cache that the server keeps in host memory, in GB |
| `--eviction-policy` | str | `None` | Yes | `LRU`, `ARC`, `IsolatedLRU`, `noop` | Eviction policy of the host-memory cache; must be passed together with `--l1-size-gb` |

The remaining `lmcache server` options are listed by `lmcache server --help` and described in the LMCache documentation.

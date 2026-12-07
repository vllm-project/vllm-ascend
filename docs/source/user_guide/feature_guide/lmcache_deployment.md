# LMCache Deployment

## Overview

[LMCache](https://github.com/LMCache/LMCache) is a KV cache management engine for LLM serving. It stores KV caches outside the vLLM process and reuses them across requests, which reduces Time To First Token (TTFT) and increases throughput.

On the Ascend NPU, LMCache runs in multiprocess (MP) mode: a standalone `lmcache server` process owns the KV cache, and each vLLM instance attaches to it through the `LMCacheMPConnector`. The connector ships with vLLM, so vLLM Ascend needs no extra configuration beyond `--kv-transfer-config`.

See the [prerequisites](https://docs.lmcache.ai/platform/devices/npu/index.html#prerequisites) in the LMCache documentation for the supported hardware and software versions.

## Getting Started

### Start a vLLM Ascend container

Start a container as described in the [Installation Guide](../../getting_started/installation.md). The [MP mode on Ascend NPU](https://docs.lmcache.ai/platform/devices/npu/mp_mode.html) page in the LMCache documentation covers the transfer modes, supported models, limitations, the changes its deployment guides make to the `docker run` command, and the guides themselves.

### Install LMCache

Inside the container, install LMCache in the same Python environment as vLLM Ascend, following the [installation steps](https://docs.lmcache.ai/platform/devices/npu/index.html#installation) in the LMCache documentation.

### Start LMCache and vLLM

Start the LMCache server:

```bash
lmcache server --chunk-size 128 --l1-size-gb 50 \
    --eviction-policy LRU
```

Once the server has started, start vLLM in a second shell. The model arguments are the same as for a run without LMCache; see the [model tutorials](../../tutorials/models/index.md):

```bash
vllm serve <model> \
    ... \
    --kv-transfer-config '{
      "kv_connector": "LMCacheMPConnector",
      "kv_role": "kv_both"
    }'
```

`--chunk-size` and `--l1-size-gb` depend on the model and the workload; see [Running vLLM-Ascend with LMCache](https://docs.lmcache.ai/platform/devices/npu/index.html#running-vllm-ascend-with-lmcache) for how to choose them and how to verify a cache hit.

# Batch Invariance

!!! note

    Batch invariance is currently in beta. Some features are still under active development.
    Track progress and planned improvements at [tracking issue #5487](https://github.com/vllm-project/vllm-ascend/issues/5487)

!!! note

    To install the batch invariance custom operator library, set `VLLM_BATCH_INVARIANT=1` before building vllm-ascend.
    For installation instructions, see [installing in an existing CANN environment](../../getting_started/installation.md#installation-existing-cann-install).

This document shows how to enable batch invariance in vLLM Ascend. Batch invariance ensures that the output of a model is deterministic and independent of the batch size or the order of requests in a batch.

## Motivation

Batch invariance is crucial for several use cases:

- **Framework debugging**: Deterministic outputs make it easier to debug issues in the inference framework, as the same input will always produce the same output regardless of batching.
- **Model debugging**: Helps identify issues in model implementations by ensuring consistent behavior across different batch configurations.
- **Reinforcement Learning (RL)**: RL training often requires deterministic rollouts for reproducibility and stable training.
- **Large-scale inference systems**: Systems that use vLLM as a component benefit from deterministic behavior for testing, validation, and consistency guarantees.

## Hardware Requirements

Batch invariance supports Atlas A2, A3, and 950PR&950DT Products.

## Software Requirements

Batch invariance requires custom operators for Atlas A2, A3, and 950PR&950DT Products. Set `VLLM_BATCH_INVARIANT=1` before building vllm-ascend from source to build and install the required operator packages.

The `batch_invariant_ops` build and installation process consists of two stages as in the [build_batch_invariant_ops.sh](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/build_batch_invariant_ops.sh), which must run in order:

1. Install the operator run package. It provides the device-side batch-invariant operators implemented with Ascend C.
2. Build and install the `batch_invariant_ops` wheel. It provides the PyTorch extension interfaces that invoke the AscendC operators.

!!! note

    A prebuilt vllm-ascend wheel does not include the `csrc` directory or `csrc/build_batch_invariant_ops.sh`, and setting `VLLM_BATCH_INVARIANT=1` while installing that wheel does not rebuild the operators. Manual operator installation requires a matching vllm-ascend source checkout. `<vllm-ascend-source-dir>` in the following commands refers to that checkout, not the wheel's `site-packages` directory.

### Install from source

#### Option 1: Install vllm-ascend and the operator packages together

The environment variable is consumed by the source build. It works with both a regular source installation and an editable source installation when custom kernel compilation is enabled:

```bash
cd <vllm-ascend-source-dir>

# Regular source installation
COMPILE_CUSTOM_KERNELS=1 VLLM_BATCH_INVARIANT=1 \
    pip install . --no-build-isolation

# Editable source installation
COMPILE_CUSTOM_KERNELS=1 VLLM_BATCH_INVARIANT=1 \
    pip install -e . --no-build-isolation
```

#### Option 2: Install the operator packages if vllm-ascend is already installed

Obtain a vllm-ascend source tree that matches the installed package version, then build and install the operator packages from that source tree.

**A2:**

```bash
cd <vllm-ascend-source-dir>
bash csrc/build_batch_invariant_ops.sh ascend910b
```

**A3:**

```bash
cd <vllm-ascend-source-dir>
bash csrc/build_batch_invariant_ops.sh ascend910_93
```

**950PR&950DT Products:**

```bash
cd <vllm-ascend-source-dir>
bash csrc/build_batch_invariant_ops.sh ascend950
```

### Use Docker images

The A2, A3, and 950PR&950DT Products Docker images for Ubuntu and openEuler build vllm-ascend from source with `VLLM_BATCH_INVARIANT=1`, so the image build installs both the AscendC operator run package and the `batch_invariant_ops` wheel. This build-time environment variable is not retained as a runtime setting. Set `VLLM_BATCH_INVARIANT=1` when starting the server or running offline inference to enable batch invariance.

### Quick Check

After installation, verify the ops are available:

```bash
python -c "
import batch_invariant_ops
import torch
op = torch.ops.batch_invariant_ops.npu_matmul_batch_invariant
print(op)
assert 'npu_matmul_batch_invariant' in str(op)
"
```

## Enabling Batch Invariance

Batch invariance can be enabled by setting the `VLLM_BATCH_INVARIANT` environment variable to `1`:

```bash
export VLLM_BATCH_INVARIANT=1
```

### Online Inference (Server Mode)

To start a vLLM server with batch invariance enabled:

```bash
VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-8B \
    --no-enable-chunked-prefill \
    --no-enable-prefix-caching \
    --block-size 128
```

Then use the OpenAI-compatible client:

```python
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1",
)

# These requests will produce deterministic outputs
# regardless of batch size or order
response = client.completions.create(
    model="Qwen/Qwen3-8B",
    prompt="The future of AI is",
    max_tokens=100,
    temperature=0.7,
    seed=42,
)

print(response.choices[0].text)
```

### Offline Inference

For offline batch inference with batch invariance:

```python
import os
os.environ["VLLM_BATCH_INVARIANT"] = "1"

from vllm import LLM, SamplingParams

prompts = [
    "The future of AI is",
    "Machine learning enables",
    "Deep learning models can",
]

sampling_params = SamplingParams(
    temperature=0.7,
    max_tokens=100,
    seed=42,
)

llm = LLM(
    model="Qwen/Qwen3-8B",
    tensor_parallel_size=1,
    enable_prefix_caching=False,
    enable_chunked_prefill=False,
    block_size=128,
)

# Outputs will be deterministic regardless of batch size
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}")
    print(f"Generated: {generated_text!r}\n")
```

## Scheduling Limitations

Outside the experimental Qwen4 path below, chunked prefill, prefix caching, and request preemption (eviction and recomputation) are not supported with batch invariance.

These scheduling features are not disabled automatically. You must explicitly disable chunked prefill and prefix caching in your configuration, and pair the chunked prefill disabling with a KV cache block size of 128 — pass `--block-size 128` together with `--no-enable-chunked-prefill` when starting the server, or `block_size=128` together with `enable_chunked_prefill=False` for offline inference — as shown in the examples above.

Request preemption is triggered when the KV cache runs out: the preempted request is evicted and recomputed later. The recomputed prefill includes the tokens generated before the preemption, so attention processes them through the prefill (P) path instead of the original decode (D) path — the P and D computations cannot be aligned, which breaks batch invariance. To reduce the chance of preemption, increase the available KV cache or lower the per-request and concurrent pressure:

- Decrease `--max-num-seqs` so fewer requests share the KV cache.
- Set `--max-model-len` to the smallest value your workload needs, and cap the per-request output length (`max_tokens`).
- Increase `--gpu-memory-utilization` to leave more memory for the KV cache.

Use the startup logs (`NPU KV cache size` and `Maximum concurrency for ... tokens per request`) to size your workload against the KV cache capacity, and watch the engine stats: `NPU KV cache usage` approaching 100% signals imminent preemption. See the [preemption FAQ](../../faqs.md#22-why-does-tpot-increase-drastically-as-concurrency-grows) for details.

### Experimental Qwen4 scheduling support

For implementation guidance, see [Register batch-invariant implementations](../../developer_guide/Design_Documents/batch_invariance.md).

Set `VLLM_BATCH_INVARIANT=1` before importing the model. During registration, each enabled provider binds its implementations as a group. With BI disabled, the worker keeps the original callables without loading the providers. Selection is independent of the checkpoint architecture and layer count. Workers apply `rl_config.enabled=true` with `rl_config.enable_batch_invariant=true` before binding the attention layers and registering custom operators. Use a fresh worker when changing modes. All users of the registered backends in a process share this setting.

The Gated Delta Network (GDN) backend uses the decode recurrence during prefill on Ascend 950. Its scheduler alignment is one token because the recurrence saves state at each scheduled boundary. Prefix caching still follows the cache block boundaries. Other devices keep their existing GDN implementation and alignment. Profiling and decode-only batches keep the original implementation. Mixed batches update decode slots separately before restoring the prefill states. The native QSA dispatch sends live rows to the fixed-width generic block sparse attention (GBSA) operator. These choices can increase prefill latency.

The shared Qwen3.8-Flash and Qwen4 attention path selects packed attention and per-request index metadata before inference. HyperConnection mix and combine use the same decomposed implementation from layer construction, before weight layout conversion. The shared mixture-of-experts policy keeps a single collective across token counts. It uses AllGather when expert parallelism is inactive, the hardware requires it, or the engine captures full graphs. Other configurations with effective expert parallelism use AllToAll. Declaring backend support alone does not enable BI.

The Ascend BI layers advertise support on dedicated raw-key, compressed-key and short-convolution backends. The upstream cache backends retain their own capability declarations. The Qwen4 path reuses the per-request prefill indexer for both small and large compressed-key pages. The packed attention operator orders selected key/value blocks logically and requires CANN GBSA v8 metadata. The last partial tile repeats a live row for padding and discards the extra outputs.

The per-layer embedding (PLE) gate uses explicit last-axis reductions and BF16 rounding. The decomposed gate can require additional kernel launches and temporary storage.

Full graph replay is restricted to single-token decode. Multi-request prefill uses live request boundaries. The BI variants of QSA, GDN and PLE require unquantized BF16 weights and reject speculative decoding and context parallelism. QSA requires BF16 cache pages and indexer keys and excludes HiSparse. GDN requires the fused backend with internal prefill checkpoints disabled. Unsupported configurations raise an error. The scheduling tests below target Qwen4-35B-A3B and do not establish scheduling invariance for every model using these operators.

Run the four-card end-to-end tests from the repository root with the Qwen/Qwen4-35B-A3B checkpoint available to the runner.

```bash
VLLM_BATCH_INVARIANT=1 pytest -v tests/e2e/pull_request/four_card/rlhf/consistency/batch_invariant/test_qwen4.py
```

The cases compare token IDs and selected FP32 log probabilities across batch sizes, prompt replay, chunked prefill, mixed requests, prefix hits, and preemption with recomputation. The split test checks scheduler iteration sizes for one-token tails at prompt lengths 65, 129 and 193 with prefix caching disabled. Cache tests require actual hits for 4093, 4096 and 4130 tokens. The expert-parallel case requires a multi-rank group and verifies successful full-graph decode replays on every rank. Each comparison runs in one engine and does not exercise cross-engine cache transfer.

## Tested Models

Batch invariance has been tested and verified on the following models:

| Model | Atlas A2 | Atlas A3 | 950PR&950DT Products |
| --- | :---: | :---: | :---: |
| `Qwen/Qwen3-1.7B` | ✅ | ✅ | ✅ |
| `Qwen/Qwen3-8B` | ✅ | ✅ | ✅ |
| `Qwen/Qwen3-30B-A3B` | ✅ | ✅ | ✅ |
| `Qwen/Qwen3-235B-A22B` | ✅ | ✅ | ✅ |
| `Qwen/Qwen3.5-35B-A3B` | ✅ | ✅ | ❌ |

Other models may also work, but these have been explicitly validated. If you encounter issues with a specific model, please report them on the [GitHub issue tracker](https://github.com/vllm-project/vllm-ascend/issues/new/choose).

## Implementation Details

When batch invariance is enabled, vLLM:

1. Uses deterministic kernel implementations for attention and other operations
2. Ensures consistent numerical behavior across different batch sizes
3. Disables certain optimizations that may introduce non-determinism

!!! note

    Enabling batch invariance may impact performance compared to the default non-deterministic mode. This trade-off is intentional to guarantee reproducibility.

## Future Improvements

The batch invariance feature is under active development. Planned improvements include:

- Support for additional NPUs series
- Expanded model coverage
- Performance optimizations
- Additional testing and validation

For the latest status and to contribute ideas, see the [tracking issue #5487](https://github.com/vllm-project/vllm-ascend/issues/5487).

# Speculative Decoding Guide

This guide shows how to use Speculative Decoding with vLLM Ascend, covering the speculator-verifier principle, supported methods, sampling and verification settings, configuration parameters, and feature verification; it applies to users deploying LLM inference on Ascend NPUs.

## Feature Introduction

This guide shows how to use Speculative Decoding with vLLM Ascend. Speculative decoding is a technique which improves inter-token latency in memory-bound LLM inference.

### Working Principle

vLLM Ascend follows upstream vLLM's **speculator-verifier** architecture for speculative decoding.

1. The **Speculator** generates draft (speculative) tokens using various methods, from simple n-gram matching to neural-network-based draft models.
2. The **Rejection Sampler** verifies draft tokens against the target model's output, accepting matches and rejecting mismatches, with optional block verification configured through `speculative_config.rejection_sample_method`.

### Use Cases

| `method` | Draft source or purpose |
| --- | --- |
| [`ngram`](#n-gram) | Prompt n-gram matches on the NPU |
| [`suffix`](#suffix-decoding) | Matches from request history and completed responses |
| [`eagle`](#eagle) | A matching EAGLE checkpoint |
| [`eagle3`](#eagle-3) | A matching EAGLE-3 checkpoint |
| [`mtp`](#mtp) | Multi-Token Prediction weights built into the target or supplied by a matching assistant checkpoint |
| [`dflash`](#dflash) | A DFlash, [DFlash2](#dflash2), [LiLiCorr](#lilicorr), or [DSpine](#dspine) checkpoint |
| [`dspark`](#dspark) | A matching DSpark checkpoint |
| [`draft_model`](#standalone-draft-model) | A compatible standalone draft LLM with the same vocabulary size |
| [`extract_hidden_states`](#hidden-state-extraction) | Target hidden states for draft-model training |

### Constraints and Limitations

See [DFlash](#dflash) for draft checkpoint and graph requirements, [Sampling Configuration](#sampling-configuration) for verification constraints, and [Other Speculative Decoding Settings](#other-speculative-decoding-settings) for deployment limits.

!!! warning

    In the rare cases where decode uses FIA with the TND layout, set `num_speculative_tokens` to at most `15`.

## Feature Usage

### Configuration Examples

For offline inference, set `speculative_config` in `LLM()`. For online serving, pass the same
settings as JSON to `vllm serve --speculative-config` (`-sc`). Each example below
shows both forms. Use local checkpoint paths when you already have the weights.

The examples use `K` for the draft length set by `num_speculative_tokens`.

#### N-gram

With `ngram`, set `prompt_lookup_min` and `prompt_lookup_max` to bound the
n-gram lengths to search.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-1.7B",
    speculative_config={
        "method": "ngram",
        "num_speculative_tokens": 3,
        "prompt_lookup_min": 2,
        "prompt_lookup_max": 5,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-1.7B \
  --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

#### Suffix Decoding

This NPU suffix decoding implementation is available only with Model Runner V2.
It differs from the earlier Model Runner V1 CPU implementation based on Arctic
Inference and does not require Arctic Inference.

Suffix decoding generates draft tokens by matching repeated token sequences,
without loading an additional draft model. Like n-gram decoding, it searches
within a request's prompt and generated output. It can also reuse completed
responses from other requests and use frequency counts to choose continuations.

The following examples use `Qwen2.5-7B-Instruct` on one NPU. Replace
`/path/to/Qwen2.5-7B-Instruct` with your local model directory. The examples use
four draft tokens and a reduced corpus of 65,536 tokens for a small setup.

- Offline inference

    ```python
    import os

    from vllm import LLM, SamplingParams


    if __name__ == "__main__":
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        llm = LLM(
            model="/path/to/Qwen2.5-7B-Instruct",
            tensor_parallel_size=1,
            max_model_len=2048,
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            gpu_memory_utilization=0.5,
            enforce_eager=True,
            enable_prefix_caching=False,
            speculative_config={
                "method": "suffix",
                "num_speculative_tokens": 4,
                "suffix_decoding_corpus_tokens": 65536,
            },
        )
        sampling_params = SamplingParams(temperature=0, max_tokens=128)
        prompts = ["Continue the sequence: red blue green red blue green red blue"]

        for output in llm.generate(prompts, sampling_params):
            print(output.outputs[0].text)
    ```

- Online inference

    ```shell
    export ASCEND_RT_VISIBLE_DEVICES=0

    vllm serve /path/to/Qwen2.5-7B-Instruct \
      --served-model-name qwen \
      --tensor-parallel-size 1 \
      --max-model-len 2048 \
      --max-num-seqs 8 \
      --max-num-batched-tokens 1024 \
      --gpu-memory-utilization 0.5 \
      --no-enable-prefix-caching \
      --async-scheduling \
      --enforce-eager \
      --speculative-config '{"method":"suffix","num_speculative_tokens":4,"suffix_decoding_corpus_tokens":65536}'
    ```

##### Configuration

Set these options inside `speculative_config`:

- **`num_speculative_tokens`**: Set explicitly. Number of draft slots per request
  per step; the examples use `4`.
- **`suffix_decoding_max_tree_depth`**: Default `24`. Maximum suffix match length.
  A value of `1` uses request history only; corpus matching requires at least `2`.
- **`suffix_decoding_corpus_tokens`**: Default `1048576`. Token capacity of the
  shared corpus. Set to `0` to disable cross-request retrieval.
- **`suffix_decoding_max_cached_requests`**: Default `10000`. Set to `0` to disable
  the corpus. Positive values do not limit the number of cached requests in this
  implementation.
- **`enable_adaptive_verification`**: Default `false`. Supply per-slot acceptance
  estimates for adaptive verification; see below for requirements.

`suffix_decoding_max_spec_factor` and `suffix_decoding_min_token_prob` are
upstream deprecated options and have no effect on this implementation.
For common speculative decoding options, see [Configuration Parameters](#configuration-parameters).

##### How it works

Suffix decoding combines two sources of draft tokens:

1. **Request history:** Search the request's own prompt and generated tokens for
   the longest matching suffix, up to `suffix_decoding_max_tree_depth` tokens.
2. **Shared corpus:** Store completed responses, together with up to three
   preceding prompt tokens, in an NPU-resident ring buffer. Hash indexes based
   on two-token and four-token contexts locate candidate positions. Matches
   are extended, and prefix-consistent frequency voting selects continuations.

##### Memory usage

With the default capacity, corpus and index storage consume approximately
**36 MiB** on the NPU. Suffix decoding also uses dense request token history:

```text
history bytes = max_num_seqs * max_model_len * 4
```

Scratch buffers require additional memory. These allocations are separate from
the KV cache. Reducing `suffix_decoding_corpus_tokens` reduces corpus storage.
Reducing `max_num_seqs` or `max_model_len` reduces dense history storage.
Disabling the corpus leaves request-local matching and its history allocation
in place.

##### Shared corpus and reproducibility

!!! warning "The corpus is shared across requests"

    Completed responses can be used by other requests, including requests with
    different `cache_salt` values or LoRA adapters. Set
    `suffix_decoding_corpus_tokens` to `0` where requests must not influence
    each other's drafting.

A fixed sampling seed alone does not make outputs reproducible with a shared
corpus or adaptive verification. For reproducible seeded sampling, disable the
corpus and leave adaptive verification off.

##### Adaptive Verification with Suffix Decoding

Adaptive verification is optional and disabled by default. It learns acceptance
statistics by draft source, match length and draft position, then supplies
per-slot confidence estimates to help select the verification budget.

To enable it, add `"enable_adaptive_verification": true` to
`speculative_config`. It requires full decode graphs and an Ascend target
attention backend that supports variable query lengths; it cannot be combined
with the eager examples above without changing the graph configuration.

At higher concurrency, verifying every draft slot can increase compute cost.
Evaluate latency and throughput with your workload before choosing the draft
length and enabling adaptive verification. See the
[upstream adaptive verification guide](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/adaptive_verification.md)
for the general mechanism.

#### EAGLE

Set `method` to `eagle`, `model` to the matching draft checkpoint, and
`draft_tensor_parallel_size` to 1. The example uses ModelScope checkpoints.

**Offline inference**

```python
import os

os.environ["VLLM_USE_MODELSCOPE"] = "True"
from vllm import LLM, SamplingParams

llm = LLM(
    model="LLM-Research/Meta-Llama-3.1-8B-Instruct",
    speculative_config={
        "method": "eagle",
        "model": "vllm-ascend/EAGLE-LLaMA3.1-Instruct-8B",
        "num_speculative_tokens": 3,
        "draft_tensor_parallel_size": 1,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
VLLM_USE_MODELSCOPE=True vllm serve LLM-Research/Meta-Llama-3.1-8B-Instruct \
  --speculative-config '{
    "method":"eagle",
    "model":"vllm-ascend/EAGLE-LLaMA3.1-Instruct-8B",
    "num_speculative_tokens":3,
    "draft_tensor_parallel_size":1
  }'
```

#### EAGLE-3

Set `method` to `eagle3` and `model` to the matching draft checkpoint.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "eagle3",
        "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
        "num_speculative_tokens": 3,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3}'
```

#### MTP

Set `method` to `mtp`. For a target with built-in MTP weights, omit `model`
from the speculative config.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.5-4B",
    dtype="float16",
    mamba_ssm_cache_dtype="float16",
    max_model_len=4096,
    speculative_config={
        "method": "mtp",
        "num_speculative_tokens": 1,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3.5-4B \
  --dtype float16 \
  --mamba-ssm-cache-dtype float16 \
  --max-model-len 4096 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

For a target that uses an assistant, such as Gemma 4, set `model` in the
`speculative_config` to the matching assistant checkpoint. See the
[Gemma 4 tutorial](../../tutorials/models/Gemma4.md) for deployment.

!!! note "Single-layer MTP"

    DeepSeek checkpoints with one MTP prediction layer reuse it for longer
    drafts. Start with `K=1` and check accuracy and throughput before increasing it.

#### DFlash

Set `method` to `dflash` and `model` to a checkpoint trained for the target.
The checkpoint's architecture selects the DFlash variant.

##### DFlash2

Use a `DFlash2DraftModel` checkpoint and the target's unquantized,
full-vocabulary LM head. The checkpoint supplies the candidate selector
settings and supported draft lengths.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.8-27B",
    tensor_parallel_size=2,
    max_model_len=2048,
    enable_prefix_caching=False,
    compilation_config={
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": [8, 16],
    },
    speculative_config={
        "method": "dflash",
        "model": "z-lab/Qwen3.8-27B-DFlash2",
        "num_speculative_tokens": 7,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3.8-27B \
  --tensor-parallel-size 2 \
  --max-model-len 2048 \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[8,16]}' \
  --speculative-config '{"method":"dflash","model":"z-lab/Qwen3.8-27B-DFlash2","num_speculative_tokens":7}'
```

Full draft ACLGraph capture requires full decode ACLGraphs on the target and a
draft attention backend that supports full graph capture for uniform decode batches.

##### LiLiCorr

Use a matching `LiLiCorrDraftModel` checkpoint and set `K` at or below the
trained block size minus one. Both plain and convolutional checkpoints support
greedy and probabilistic drafting with standard TP.

Set `"enforce_eager": true` in `speculative_config`.
Fine-grained embedding or LM-head TP and PCP vocabulary sharding are
unsupported. Quantized draft weights require an Ascend-supported format.

##### DSpine

Use a matching `DSpineDraftModel` checkpoint and set `num_speculative_tokens`
to the checkpoint block size minus one. Both Tencent and Speculators checkpoint
layouts are supported.

**Online serving**

```shell
vllm serve Qwen/Qwen3.8-27B \
  --language-model-only \
  --speculative-config '{
    "method": "dflash",
    "model": "tencent/Qwen3.8-27B-DSpine-b16",
    "num_speculative_tokens": 15
  }'
```

DSpine uses the target's tensor-parallel group and LM head. Draft sampling
defaults to `greedy`. Set `draft_sample_method` to `probabilistic` for
probabilistic proposals. A fixed seed can produce different drafts on Ascend
and CUDA. Set `enable_adaptive_verification` to `true` to enable
[adaptive verification](#adaptive-verification).

Exact transition scoring requires an unquantized LM head and unquantized
refinement projections in ND format. Fine-grained LM head TP, PCP vocabulary
weight sharding, QuaRot targets, FP64 Gumbel sampling and batch-sharded draft
logits are unsupported. The DFlash restrictions on pipeline and context
parallelism also apply.

#### DSpark

Set `method` to `dspark`, `model` to a matching draft checkpoint, and `K` to
a length supported by that checkpoint. If an MLA draft uses BF16 while the
target uses FP8 KV cache, set `"kv_cache_dtype":"bfloat16"` in
`speculative_config`.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    compilation_config={
        "cudagraph_mode": "FULL_DECODE_ONLY",
    },
    speculative_config={
        "method": "dspark",
        "model": "deepseek-ai/dspark_qwen3_8b_block7",
        "num_speculative_tokens": 7,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"dspark","model":"deepseek-ai/dspark_qwen3_8b_block7","num_speculative_tokens":7}'
```

On 950DT, GLM with a compatible GQA draft can use CANN FlashAttn.
Compatible MLA drafts can use FlashMLA. Both paths require FP16 or BF16
queries and an unquantized draft KV cache. FlashAttn pads 192-wide GQA heads
to 256, using one third more draft KV cache memory for those heads. MLA
drafts fall back to FIA if the FlashMLA query-head layout is unsupported.

For per-request verification lengths, see [Adaptive Verification](#adaptive-verification).

#### Standalone Draft Model

Set `method` to `draft_model` and `model` to a compatible standalone draft.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    enforce_eager=True,
    enable_prefix_caching=False,
    speculative_config={
        "method": "draft_model",
        "model": "Qwen/Qwen3-0.6B",
        "num_speculative_tokens": 3,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --enforce-eager \
  --no-enable-prefix-caching \
  --speculative-config '{"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":3}'
```

#### Hidden State Extraction

Use `extract_hidden_states` with `num_speculative_tokens=1` to collect training
data for EAGLE-style drafts. Select layers with
`draft_model_config.hf_config.eagle_aux_hidden_state_layer_ids` and use
`ExampleHiddenStatesConnector` with `kv_role="kv_producer"`. The connector
writes one `.safetensors` file per request to `shared_storage_path`. See the
[upstream offline example](https://docs.vllm.ai/en/latest/features/speculative_decoding/extract_hidden_states/#offline-example).

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {
            "hf_config": {
                "eagle_aux_hidden_state_layer_ids": [2, 18, 34],
            },
        },
    },
    kv_transfer_config={
        "kv_connector": "ExampleHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "shared_storage_path": "/dev/shm/hidden_states",
        },
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=1)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].kv_transfer_params["hidden_states_path"])
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method":"extract_hidden_states",
    "num_speculative_tokens":1,
    "draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[2,18,34]}}
  }' \
  --kv-transfer-config '{
    "kv_connector":"ExampleHiddenStatesConnector",
    "kv_role":"kv_producer",
    "kv_connector_extra_config":{"shared_storage_path":"/dev/shm/hidden_states"}
  }'
```

!!! note

    For prompt-only collection, request one output token with `max_tokens=1`.
    The connector saves prompt hidden states by default. Set
    `include_output_tokens` in the request's `kv_transfer_params` to collect
    generated-token hidden states as well.

### Sampling Configuration

#### Draft Sampling

Draft sampling is greedy by default. For draft models that support probabilistic
sampling, add this to `speculative_config` to sample at the request temperature.

```json
{
  "draft_sample_method": "probabilistic"
}
```

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "eagle3",
        "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
        "num_speculative_tokens": 3,
        "draft_sample_method": "probabilistic",
    },
)
sampling_params = SamplingParams(temperature=0.7, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method": "eagle3",
    "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
    "num_speculative_tokens": 3,
    "draft_sample_method": "probabilistic"
  }'
```

#### Block Verification

Add this to `speculative_config` to verify draft tokens as a block while
preserving the target sampling distribution.

```json
{
  "rejection_sample_method": "block"
}
```

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "eagle3",
        "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
        "num_speculative_tokens": 3,
        "rejection_sample_method": "block",
    },
)
sampling_params = SamplingParams(temperature=0.7, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method": "eagle3",
    "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
    "num_speculative_tokens": 3,
    "rejection_sample_method": "block"
  }'
```

Greedy requests retain greedy verification. Use Block Verification separately
from Entropy Verify and synthetic rejection sampling.

#### Entropy Verify

Entropy Verify changes the acceptance threshold for
non-greedy requests to improve throughput.

Keep `rejection_sample_method` at its default, `"standard"`, and add this to
`additional_config` (`--additional-config` for online serving).

```json
{
  "rejection_sampler_config": {
    "enable_entropy_verify": true
  }
}
```

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "eagle3",
        "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
        "num_speculative_tokens": 3,
        "rejection_sample_method": "standard",
    },
    additional_config={
        "rejection_sampler_config": {
            "enable_entropy_verify": True,
        },
    },
)
sampling_params = SamplingParams(temperature=0.7, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method": "eagle3",
    "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
    "num_speculative_tokens": 3,
    "rejection_sample_method": "standard"
  }' \
  --additional-config '{
    "rejection_sampler_config": {
      "enable_entropy_verify": true
    }
  }'
```

| Option | Default | Effect |
| --- | --- | --- |
| `posterior_threshold` | `0.95` | Caps the threshold. Valid range is `(0, 1]`. |
| `posterior_alpha` | `0.4` | Controls the entropy adjustment. Use a nonnegative value or 0 for a fixed threshold. |

The threshold per position is `min(exp(-entropy * posterior_alpha), posterior_threshold)`,
using entropy computed after request sampling settings.

!!! warning

    Changing the acceptance threshold can change generated tokens. Evaluate
    output quality on your workload before using Entropy Verify in production.

#### Synthetic Rejection Sampling

Set `"rejection_sample_method":"synthetic"` to
benchmark the verifier at controlled acceptance rates.

Set exactly one of these fields in `speculative_config`.

- `synthetic_acceptance_rates` is a non-increasing list of `K` probabilities
    in `[0, 1]`. The probability at position `i` covers accepting the prefix
    through that position.
- `synthetic_acceptance_length` is the target mean acceptance length in
    `[1, K + 1]`.

For `K=3`, add these fields to your existing `speculative_config`.

```json
{
  "rejection_sample_method": "synthetic",
  "synthetic_acceptance_rates": [0.9, 0.6, 0.3]
}
```

To target the same mean acceptance length of `2.8`, use the following configuration.

```json
{
  "rejection_sample_method": "synthetic",
  "synthetic_acceptance_length": 2.8
}
```

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "eagle3",
        "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
        "num_speculative_tokens": 3,
        "rejection_sample_method": "synthetic",
        "synthetic_acceptance_rates": [0.9, 0.6, 0.3],
    },
)
sampling_params = SamplingParams(temperature=0.7, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method": "eagle3",
    "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
    "num_speculative_tokens": 3,
    "rejection_sample_method": "synthetic",
    "synthetic_acceptance_rates": [
      0.9,
      0.6,
      0.3
    ]
  }'
```

!!! warning

    Synthetic mode accepts draft tokens according to configured rates,
    independently of the target distribution. Use it only for benchmarks and
    validation.

##### Ascend-specific Notes

Ascend supports synthetic acceptance for both greedy and non-greedy
requests. The NPU rejection kernel draws uniform values with FP32 Triton
`tl.rand` and clamps them away from zero. The configuration fields match
upstream vLLM.

### Other Speculative Decoding Settings

#### P/D Separation

Set `num_speculative_tokens` on the prefill and decode roles when speculative decoding is enabled.

- For hybrid Mamba models, set the same value on both roles.
- For other models, set `1` on prefill and at least `1` on decode.

See the [P/D deployment guide](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md) for role-specific serving and parallelism settings.

#### Adaptive Verification

With a DSpark checkpoint that has a confidence head, set
`"enable_adaptive_verification":true` to select a verification length per
request.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    compilation_config={
        "cudagraph_mode": "FULL_DECODE_ONLY",
    },
    speculative_config={
        "method": "dspark",
        "model": "deepseek-ai/dspark_qwen3_8b_block7",
        "num_speculative_tokens": 7,
        "enable_adaptive_verification": True,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{
    "method":"dspark",
    "model":"deepseek-ai/dspark_qwen3_8b_block7",
    "num_speculative_tokens":7,
    "enable_adaptive_verification":true
  }'
```

!!! warning

    Enable full decode ACLGraphs on the target. Fully eager and pure
    `PIECEWISE` modes are unsupported, as are PP, PCP, DCP, and LoRA.
    Commercial use is restricted.

Compare fixed and adaptive verification at your serving concurrency.
Adaptive verification can add latency in latency-sensitive or host-bound
workloads. Gains can be limited when draft acceptance is already high.
Check scheduled and admitted draft counts in DEBUG logs when diagnosing
performance.

##### Hybrid Gated DeltaNet Targets

Adaptive verification on hybrid GDN targets requires triton-ascend and is
unsupported on 310P. See the
[upstream adaptive verification guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/).

#### RecoverSSM

RecoverSSM reconstructs
the accepted recurrent state from compact replay records during speculative
decoding. This substantially reduces NPU memory use and can slightly speed up
Mamba layers in compute-bound workloads. The examples below use
Qwen3.6-35B-A3B with MTP.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.6-35B-A3B",
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=4096,
    enable_prefix_caching=False,
    mamba_cache_mode="none",
    mamba_ssm_cache_dtype="float32",
    use_replayssm=True,
    speculative_config={
        "method": "mtp",
        "num_speculative_tokens": 4,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3.6-35B-A3B \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --no-enable-prefix-caching \
  --mamba-ssm-cache-dtype float32 \
  --use-replayssm \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

!!! warning

    RecoverSSM is experimental. Validate accuracy and performance on your
    workload before deployment. Enable speculative decoding and disable
    stochastic rounding. With prefix caching, use Mamba cache mode `align`
    and a block size of at least `K + 1`. Without prefix caching, use `none`.

    For direct prefill/decode (P/D) transfer, use `MooncakePullConnector` or
    `MooncakeConnectorV2`.
    Enable RecoverSSM on both roles and match the model weights, speculative
    method and window, draft checkpoint if used, prefix-caching settings,
    state dtypes, and convolution layout.

#### Dynamic Speculative Decoding

Add `num_speculative_tokens_per_batch_size` to `speculative_config`.
Each entry is an inclusive `[min_batch_size, max_batch_size, draft_length]`
range. A draft length of 0 disables drafting for that range.

The following settings use three, one, or zero draft tokens as the batch grows.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "eagle3",
        "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
        "num_speculative_tokens": 3,
        "num_speculative_tokens_per_batch_size": [
            [1, 64, 3],
            [65, 128, 1],
            [129, 512, 0],
        ],
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method":"eagle3",
    "model":"RedHatAI/Qwen3-8B-speculator.eagle3",
    "num_speculative_tokens":3,
    "num_speculative_tokens_per_batch_size":[[1,64,3],[65,128,1],[129,512,0]]
  }'
```

Use DP=1 and DCP=1. With DP greater than 1, the engine falls back to a fixed
draft length. Ascend rejects DCP greater than 1 when the dynamic schedule is
active.

### Verifying the Feature

For online serving, check the draft-token counter before and after sending a generation request to the same server.

```shell
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:spec_decode_num_draft_tokens_total'
```

An increase in the counter confirms that speculative decoding generated draft tokens.
See [vLLM's Prometheus metrics for speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/acceptance_metrics/#relationship-to-prometheus-metrics).

## Configuration Parameters {: #configuration-parameters}

| Parameter | Type | Default | Required | Allowed values and meaning |
| --- | --- | --- | --- | --- |
| `method` | `str` | `None` | When the method cannot be inferred | Speculative decoding method. See [Use Cases](#use-cases) for supported methods. |
| `model` | `str` | `None` | When separate draft or assistant weights cannot be resolved automatically | Local path or checkpoint ID for the draft or assistant model. |
| `num_speculative_tokens` | `int` | `None` | When the draft length cannot be inferred | Positive number of draft tokens to generate per step (`K`). Some checkpoints supply it through `n_predict`. |
| `draft_tensor_parallel_size` | `int` | `None` | No | Tensor parallel size of the draft model. Set to `1` or the target TP size, subject to the drafter's requirements. |

## DMTP (experimental)

Requires vLLM [PR #71185](https://github.com/vllm-project/vllm/pull/71185).
Apply that PR to the vLLM checkout before enabling DMTP. Ascend uses its upstream
method registration, checkpoint configuration and DMTP draft model, including
T1 conditioning and DFlash2 candidate scoring. Ascend supplies the NPU draft
attention, vocabulary-parallel TopK and native MTP execution.

Ascend configuration validation permits asynchronous scheduling, prefix caching,
multimodal targets and TP sizes other than two for experiments. Target and draft
TP sizes must still match; PP/DP/PCP/DCP must remain one. Greedy drafting,
standard verification, BF16 and model/checkpoint compatibility checks remain.

The fixed seven-token configuration check lives in the upstream vLLM dependency.
To experiment with other requested lengths, also apply companion vLLM commit
[`428387a55c`](https://github.com/SkychenLee/vllm/commit/428387a55c7536efab14c5043fbf49bc1ff2335c),
available on `SkychenLee/vllm:dmtp_adn`. Updating only vLLM-Ascend does not remove
that upstream check. The validated core baseline is `65ada0c40e` plus the DMTP
implementation at `2a4ef1f770` and this companion commit; later revisions of
PR #71185 require a separate compatibility check.

Removing configuration checks does not complete runtime support. In earlier A3
TP2 probes, asynchronous text requests matched the synchronous baseline, and
image requests completed. Eager prefix-cache reuse failed because the private
native MTP KV was not restored. A requested draft length of three failed during
profiling because the residual path still assumes eight query rows. Other TP
sizes have configuration-test coverage only. These observations came from the
experimental branch; they are not new inference results for this PR.

The BF16 [Qwen3.6-27B DMTP draft](https://huggingface.co/Piggy12/Qwen3.6-27B-DMTP)
uses the target's native MTP layer to predict the first candidate. DFlash2 receives
the last emitted token, the MTP candidate and six masks. It scores six more
candidates and the target verifies all seven together.

The tested baseline uses Ascend A3 with TP2 and text generation. Use
standard tensor parallelism, synchronous scheduling, disabled
prefix caching and a context within the draft model's limit (3,072 tokens for
the tested Qwen3.6-27B DMTP checkpoint). Draft proposals are greedy. For
requests with a positive temperature, the standard verifier accepts or
resamples tokens using the target distribution. Each rank holds a copy of the
native predictor and its private KV cache. Its KV storage is allocated for the configured request
slots and context length, so bound `max-num-seqs` when sizing the engine.

On supported A3 hardware, installing `flash_attn_npu_3` enables FA3 automatically
for the target's full-attention layers and all five draft layers. This path uses
device-side sequence lengths for speculative attention. Without `--enforce-eager`,
FA3 is also required for the batched native MTP predictor. Its accepted-prefix
lengths and KV write locations stay on device. Target verification, native MTP
and DFlash2 use ACLGraph for supported decode batch sizes. Long prefill and
mixed batches that do not fit a native decode graph use batched FA3 without graph
replay. FA3 tiling runs before replay and reads device lengths.

Set
`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` to restrict graph
execution to decode. `--enforce-eager` remains available for the original
per-request native MTP path, including deployments without FA3. The relaxed
configuration checks do not guarantee correct prefix-cache reuse or arbitrary
draft lengths.

The target verifies each proposed token. On A3 with BF16, the target can rank
near-tied tokens differently when it processes the same prefix incrementally or
in a single prefill. Greedy output can therefore diverge from a target-only run.

```bash
vllm serve Qwen/Qwen3.6-27B \
  --tensor-parallel-size 2 --dtype bfloat16 --language-model-only \
  --no-async-scheduling --no-enable-prefix-caching \
  --max-model-len 3072 --max-num-seqs 4 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"dmtp","model":"Piggy12/Qwen3.6-27B-DMTP","num_speculative_tokens":7}'
```

To compare DMTP with target-only decoding, run the same requests on the same
two NPUs with the same graph and scheduling settings, omitting
`--speculative-config` for the baseline. After warmup, divide total generated
tokens by wall time for each run. The pooled acceptance length is
`1 + accepted_tokens / num_drafts`, using the differences in
`vllm:spec_decode_num_accepted_tokens_total` and `vllm:spec_decode_num_drafts_total`
from `/metrics` over the measured requests.

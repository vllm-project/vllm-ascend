# Speculative Decoding Guide

This guide shows how to use Speculative Decoding with vLLM Ascend, covering the speculator-verifier principle, supported methods, sampling and verification settings, configuration parameters, and feature verification; it applies to users deploying LLM inference on Ascend NPUs.

## Feature Introduction

Speculative decoding is a technique that improves inter-token latency in memory-bound LLM inference.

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
| [`dflash`](#dflash) | A DFlash, [DFlash2](#dflash2), [LiLiCorr](#lilicorr), [DSpine](#dspine), or [XPress](#xpress) checkpoint |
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
For general method details and full option references, see the
[upstream vLLM Speculative Decoding guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/).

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

With `suffix`, draft tokens are matched from request history and completed
responses without a separate draft model. See the
[upstream Suffix Decoding guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/)
for corpus options, cross-request sharing, and reproducibility.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-1.7B",
    speculative_config={
        "method": "suffix",
        "num_speculative_tokens": 4,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3-1.7B \
  --speculative-config '{"method":"suffix","num_speculative_tokens":4}'
```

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
The checkpoint's architecture selects the DFlash variant. Draft ACLGraph
capture requires full decode ACLGraphs on the target.

##### DFlash2

Use a matching `DFlash2DraftModel` checkpoint with an unquantized,
full-vocabulary LM head.

**Supported model examples**

| Target model | DFlash2 draft checkpoint | `aux_hidden_state` |
| --- | --- | --- |
| Qwen3.8-27B | `z-lab/Qwen3.8-27B-DFlash2` | Not required |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-DFlash2` | `hc_mix` |

For models that require `aux_hidden_state`, use the source the draft was
trained on. If the draft configuration omits this field, set it via
`--hf-overrides`, for example `--hf-overrides '{"aux_hidden_state":"hc_mix"}'`.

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

##### LiLiCorr

Use a matching `LiLiCorrDraftModel` checkpoint and set `K` at or below the
trained block size minus one. Both plain and convolutional checkpoints support
greedy and probabilistic drafting with standard TP.

```shell
vllm serve Qwen/Qwen3.8-27B \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"dflash","model":"niannianxu/Qwen3.8-27B-LiLiCorr-block8-epoch0","num_speculative_tokens":7}'
```

Fine-grained embedding or LM-head TP and PCP vocabulary sharding are
unsupported. Quantized draft weights require an Ascend-supported format.

##### DSpine

Use a matching `DSpineDraftModel` checkpoint and set `K` to the checkpoint
block size minus one. See the
[upstream DSpine notes](https://docs.vllm.ai/en/latest/features/speculative_decoding/#dspine).

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.8-27B",
    language_model_only=True,
    speculative_config={
        "method": "dflash",
        "model": "tencent/Qwen3.8-27B-DSpine-b16",
        "num_speculative_tokens": 15,
    },
)
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3.8-27B \
  --language-model-only \
  --speculative-config '{"method":"dflash","model":"tencent/Qwen3.8-27B-DSpine-b16","num_speculative_tokens":15}'
```

An unquantized LM head is required; fine-grained LM-head TP, PCP vocabulary
sharding, and QuaRot targets are unsupported.

##### XPress

Use a matching XPress draft checkpoint.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    compilation_config={
        "cudagraph_mode": "FULL_DECODE_ONLY",
    },
    speculative_config={
        "method": "dflash",
        "model": "UIUC-SSAIL/Qwen3-8B-XPress-b16",
        "num_speculative_tokens": 15,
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
  --speculative-config '{"method":"dflash","model":"UIUC-SSAIL/Qwen3-8B-XPress-b16","num_speculative_tokens":15}'
```

Only `greedy` draft sampling is supported; fine-grained LM-head TP is
unsupported.

!!! warning

    Set `num_speculative_tokens` between `1` and `block_size - 1`, because one
    block slot is reserved for the anchor token. Exceeding `block_size - 1`
    raises a startup error.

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

Add this to `speculative_config` to verify draft tokens as a block.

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

Greedy requests retain greedy verification. Block Verification preserves the
target distribution when Entropy Verify is disabled. Synthetic rejection
sampling uses a separate verification method.

#### Entropy Verify

Entropy Verify changes the acceptance threshold for
non-greedy requests to improve throughput.

Set `rejection_sample_method` to `"standard"` (the default) or `"block"` and add
the following to `additional_config` (`--additional-config` for online serving).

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

To combine the two features, change `"rejection_sample_method": "standard"` to
`"rejection_sample_method": "block"` in either example above. Each draft
prefix uses the entropy at its last position. Rejected tokens still use
block verification's recovery distribution.

!!! warning

    Entropy Verify can change the sampling distribution in both standard and
    block verification. Increasing `posterior_alpha` can lower the acceptance
    threshold for high-entropy tokens. This may improve throughput but reduce
    output quality. Evaluate both on your workload before using Entropy Verify
    in production.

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

Set `"enable_adaptive_verification": true` in `speculative_config` to select a
verification length per request. Model-based drafters without a confidence head
(such as EAGLE, MTP, and DFlash) automatically use the online acceptance
estimator; DSpark checkpoints with a confidence head use it by default (set
`"use_confidence_head": false` to use the online estimator instead). See the
[upstream Adaptive Verification guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/)
for supported confidence sources, estimator details, and cost profiling.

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
    Without a confidence head, `use_local_argmax_reduction` is unsupported.
    Commercial use is restricted.

Adaptive verification on hybrid Gated DeltaNet targets requires triton-ascend
and is unsupported on 310P.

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

#### Draft Temperature Scale

Set `draft_temperature_scale` in `speculative_config` to scale the request
temperature for draft tokens only. With probabilistic drafting and a scale
of `0.5`, a request temperature of `0.8` gives a draft temperature of `0.4`.

**Offline inference**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.5-4B",
    speculative_config={
        "method": "mtp",
        "num_speculative_tokens": 3,
        "draft_sample_method": "probabilistic",
        "draft_temperature_scale": 0.5,
    },
)
sampling_params = SamplingParams(temperature=0.8, max_tokens=32)
outputs = llm.generate(["The future of AI is"], sampling_params)
print(outputs[0].outputs[0].text)
```

**Online serving**

```shell
vllm serve Qwen/Qwen3.5-4B \
  --speculative-config '{
    "method": "mtp",
    "num_speculative_tokens": 3,
    "draft_sample_method": "probabilistic",
    "draft_temperature_scale": 0.5
  }'
```

Ascend 310P does not support draft temperature scaling.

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
| `draft_temperature_scale` | `float` or `None` | `None` | No | Finite, non-negative scale for model-based drafts. Positive values require probabilistic drafting. Zero selects greedy drafting. See [Draft Temperature Scale](#draft-temperature-scale). |

# MoE Expert Offload Guide

## Feature Introduction

MoE expert offload lets you serve a mixture-of-experts (MoE) model on a single
Ascend 950 NPU when all its routed expert weights would exceed device memory.
The CPU holds the routed expert weights, and the NPU caches a configurable
number of experts per layer. Loading weights from the CPU can increase latency.

The default offload path is **lossless**. It preserves the model's choice of
experts for each token. The [optional DSpark expert pool](#optional-dspark-expert-pool)
can change those choices and affect accuracy.

### Working Principle

- **Prefill** uses all routed experts in each layer and reuses two NPU buffers across layers.
- **Decode** reuses experts already on the NPU and loads missing experts from CPU memory as needed.

### Constraints and Limitations

- Use a single Ascend 950PR or 950DT with ModelRunner V2. Keep tensor, data,
  pipeline, and context parallel sizes at 1. Disable expert parallelism and
  expert parallel load balancing (EPLB).
- Expert offload currently supports only W4A8-MXFP and W8A8-MXFP routed experts.
  Support for additional quantization schemes is planned. All offloaded layers
  must share the same expert layout. Supported load formats are `auto`,
  `safetensors`, and `pt`.
- Use eager execution or decode-only graphs with compilation mode `NONE`
  and graph mode `FULL_DECODE_ONLY`. Piecewise and mixed graphs are unsupported.
- If you reuse an existing launch command, check for [incompatible options](#incompatible-options).
- Speculative decoding is optional. Expert offload supports checkpoint-native
  DeepSeek V4 DSpark and GLM-5.3-Flash MTP with eager drafting and fixed
  verification. Only DSpark supports the optional expert pool.

## Feature Usage

This example serves **DeepSeek-V4-Flash** on one Ascend 950 NPU. It uses
DSpark to draft five tokens per step and an ACL graph to verify them on the
target model. Expert offload preserves native routing. The optional lossy
DSpark expert pool is disabled.

### Environment Preparation

Use the [DeepSeek-V4-Flash installation instructions](../../tutorials/models/DeepSeek-V4-Flash.md#4-installation)
to prepare a matching vLLM and vLLM Ascend environment for this release
({{ vllm_ascend_version }}). Download the
[DeepSeek-V4-Flash-0731 checkpoint](../../tutorials/models/DeepSeek-V4-Flash.md#31-model-weight)
to a local directory. Allow enough host RAM for all routed expert weights
and temporary allocations during loading.

### Usage Example

Set `MODEL` to the checkpoint directory and select one visible NPU.
The DeepSeek-V4-Flash-0731 checkpoint includes the DSpark draft weights.
When you omit `model` from `--speculative-config`, DSpark uses the same
checkpoint as the target model.

The example serves up to two concurrent requests with 84 resident expert slots per
layer. If you [adjust the slot count](#tuning-suggestions) or change concurrency,
check the [graph capture sizes](#graph-capture-sizes) as well.

```bash
export MODEL=/path/to/DeepSeek-V4-Flash-0731
export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_USE_V2_MODEL_RUNNER=1

vllm serve "$MODEL" \
    --served-model-name dsv4 \
    --host 127.0.0.1 \
    --port 8000 \
    --tokenizer-mode deepseek_v4 \
    --block-size 32 \
    --max-model-len 131072 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 2 \
    --enable-prefix-caching \
    --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
    --additional-config '{"expert_offload_config":{"enabled":true,"num_device_experts":84}}'
```

- `--max-model-len 131072` sets a 128K context limit per request. For example, a 120K prompt leaves up to 8K tokens for output. To run two full-length requests, check the startup log for a `Maximum concurrency` estimate of at least `2.0x` at 131,072 tokens per request. If KV cache capacity is insufficient, lower the context limit or reduce the number of resident experts.
- `--enable-prefix-caching` lets requests reuse cached KV blocks for identical prompt prefixes, reducing prefill work on a cache hit.

### Graph Capture Sizes and Expert Capacity {: #graph-capture-sizes }

Expert offload requires `"mode":"NONE"` to disable model compilation.
`"cudagraph_mode":"FULL_DECODE_ONLY"` still enables graph replay for target
model decoding. Keep `"enforce_eager":true` inside `--speculative-config` so
only the draft model runs eagerly.

vLLM selects graph sizes automatically. With five draft tokens and one
anchor per request, a full verification step uses six tokens per request.
Each offloaded layer must satisfy `padded_tokens × top_k <= num_device_experts`.

DeepSeek-V4-Flash selects six routed experts per token. The runtime checks
the worst case before capture, counting padding and assuming that every
token selects a different set of experts with no overlap. It removes
oversized graphs from both capture and dispatch.

| Requests in a full verification step | Graph size (tokens) | Slots needed per layer | With 84 slots |
| --- | --- | --- | --- |
| 1 | 6 | 6 × 6 = 36 | Eligible |
| 2 | 12 | 12 × 6 = 72 | Eligible |
| 3 | 18 | 18 × 6 = 108 | Filtered out |

With 84 slots, the 6-token and 12-token graphs fit. Increasing
`--max-num-seqs` to 3 alone cannot enable the 18-token graph. Each layer
would need at least 108 slots.

### Verifying the Feature

Check the server's startup arguments for `expert_offload_config` with
`enabled` set to `true` and `num_device_experts` set to `84`. When offload is
enabled, initialization fails if the runner finds no compatible routed layers.

Once the server is ready, send a request from another terminal.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "dsv4",
        "prompt": "List the numbers from 1 to 100 in order, separated by commas. 1, 2, 3,",
        "max_tokens": 128,
        "temperature": 0
    }'
```

Check that `choices[0].text` contains generated text and `usage.completion_tokens`
is positive. Then check the server logs during generation.

- **DSpark** logs `SpecDecoding metrics` with a positive number of drafted tokens.
- **Target graph replay** logs `ACL graph replay is active for the V2 target model` once, on the first replay.

To check individual graph sizes, optionally add `--cudagraph-metrics` to
`vllm serve` and restart the server. Send two requests concurrently. A row
with `Unpadded Tokens` and `Padded Tokens` both equal to `12`, `Runtime Mode`
of `FULL`, and a positive `Count` confirms replay of the 12-token graph.
Prefill and steps without a matching graph can show `NONE`.

### Optional DSpark Expert Pool

**This optimization is lossy.** It limits the experts available to some
verification positions and can change the generated text. To evaluate its
impact, first run DSpark with native routing, then repeat the same workload
with the pool enabled. Compare accuracy as well as latency.

The launch example already enables DSpark with native routing. To enable the
pool, replace only the `--additional-config` argument and restart the server.

```bash
--additional-config '{"expert_offload_config":{"enabled":true,"num_device_experts":84,"protected_positions":2,"suffix_experts":2}}'
```

In this **P2E2** example, the anchor and the first draft position each
contribute their full TopK to the candidate pool. Each of the four remaining
draft positions contributes two candidates. Each position still selects
TopK experts. Batches containing prefill use native routing.

## Configuration Parameters

Pass these fields under `expert_offload_config` in a single `--additional-config`
object. See [Additional Configuration](../configuration/additional_config.md#expert_offload_config)
for DSpark router requirements and mixed-batch behavior.

| Parameter | Type | Default | Required | Range | Description |
| --- | --- | --- | --- | --- | --- |
| `enabled` | bool | `false` | Yes for offload | `true` or `false` | Enable expert weight offload. |
| `num_device_experts` | int | `null` | When enabled | `top_k <= num_device_experts < num_experts` | Resident NPU slots per routed layer. |
| `protected_positions` | int | `null` | Pool only | `1` to `num_speculative_tokens + 1` | Leading positions that contribute their full TopK, including the anchor. |
| `suffix_experts` | int | `null` | Pool only | `0` to `top_k` | Candidates contributed by each remaining position. |

Set both pool parameters together. Omit both or set both to `null` to preserve
native routing. Setting `suffix_experts` to zero still enables the pool when
`protected_positions` is set.

## Tuning Suggestions

1. Check the model's number of routed experts per layer (`num_experts`) and
   experts selected per token (`top_k`). The slot count must satisfy the
   range above for every offloaded layer. Each slot holds the weights of one expert.
2. Budget NPU memory for non-offloaded weights, the two full-layer buffers,
   runtime workspaces, and the KV cache. Each extra slot adds one expert's
   weights and quantization scales **in every offloaded layer**.
3. Start at low concurrency. If the model runs out of device memory during
   loading or leaves too little room for the KV cache, reduce
   `num_device_experts` and restart. If host RAM runs out, reducing the slot
   count does not shrink the full host copy.
4. With the target context length and concurrency, increase the slot count
   in small steps. Keep the prompts and output lengths fixed and compare
   time to first token and time per output token. Larger batches can select
   more distinct experts, so repeat the test when concurrency changes.

For example, suppose a model has 48 offloaded layers and one expert with
its scales occupies 8 MiB on the NPU. Raising the slot count from 80 to 84
adds roughly `4 × 48 × 8 MiB = 1536 MiB` of resident weights. The two shared
buffers stay the same size. Use the expert size in the device layout for
this estimate, including any padding.

## FAQs

### Which options should I remove from an existing launch command? {: #incompatible-options }

The single-device example already omits these options. If you adapt another
deployment, check the following settings before starting the server.

- **Parallelism.** Keep expert parallelism and EPLB disabled and all parallel sizes at 1.
- **Other features.** Even on one NPU, expert offload cannot run with generic CPU weight offload, LoRA, sleep mode, KV transfer, dual batch overlap (DBO), or RL weight reloading.
- **Ascend options.** Leave `mix_placement`, `enable_force_eplb`, `enable_fused_mc2`, and `multistream_overlap_shared_expert` at their disabled defaults in `--additional-config`.

### Why does the target model run eagerly?

Remove the top-level `--enforce-eager` flag if present. If verification
steps still run eagerly, check the [slot requirement](#graph-capture-sizes)
for the batch. Reduce concurrency or increase `num_device_experts` if
memory permits.

### Why does startup report an unsupported quantization method?

Check the quantization scheme of the routed expert layers in the checkpoint.
The offload path accepts W4A8-MXFP and W8A8-MXFP. Changing the slot count
cannot make a different weight layout compatible.

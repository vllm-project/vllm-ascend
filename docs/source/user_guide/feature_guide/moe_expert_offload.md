# MoE Expert Offload Guide

## Feature Introduction

Expert offload reduces NPU memory usage for mixture-of-experts (MoE) models
by storing routed expert weights in CPU memory and caching a configurable
number of experts per layer on the NPU. Loading weights from the CPU can
increase latency.

### Working Principle

- **Prefill** uses all routed experts in each layer and reuses two NPU buffers across layers.
- **Decode** reuses experts already on the NPU and loads missing experts from CPU memory as needed.

### Usage Scenarios

Use expert offload when the routed expert weights exceed the available
memory on a single Ascend 950PR, 950DT, or A2 device.

- **Native routing (default).** Choose this lossless mode to preserve the model's choice of experts for each token.
- **[DSpark expert pool](#optional-dspark-expert-pool) (optional).** This lossy optimization limits expert choices at some verification positions to reduce weight transfers. Use it only with DSpark and evaluate the impact on accuracy before deployment.

### Constraints and Limitations

- Keep tensor, data, pipeline, and context parallel sizes at 1. Disable
  expert parallelism and expert parallel load balancing (EPLB).
- Ascend 950 supports W4A8-MXFP and W8A8-MXFP routed experts.
  Ascend A2 supports unquantized BF16, bias-free SwiGLU routed experts with
  fused gate/up and separate down projections. All offloaded layers
  must share the same expert layout. Supported load formats are `auto`,
  `safetensors`, and `pt`.
- Run the target model in eager mode or use decode-only graphs with
  `mode=NONE` and `cudagraph_mode=FULL_DECODE_ONLY` in `--compilation-config`.
  Compiled, piecewise, and mixed graphs are unsupported.
- If you reuse an existing launch command, check for [incompatible options](#incompatible-options).
- On Ascend 950, speculative decoding is optional. Offload supports checkpoint-native
  DeepSeek V4 DSpark and GLM-5.3-Flash MTP. Both require eager drafting
  (set `"enforce_eager": true` in `--speculative-config`) and fixed verification.
  Only DSpark supports the optional expert pool.

### BF16 on Ascend A2

Use ModelRunner V2, BF16 weights, and native routing. Disable speculative
decoding and leave DSpark pool fields unset. For example, with 128 routed
experts and Top-8, cache 96 experts per layer with the existing option:

```bash
--additional-config '{"expert_offload_config":{"enabled":true,"num_device_experts":96}}'
```

Choose the slot count for the model and available memory. Allow space for
both full-layer buffers, the KV cache, and pinned host weights. The runtime
uses the model's expert count, Top-K, and projection shapes. It keeps the
default LRC replacement policy and native weight transfers.

Decode graph capture requires `padded_tokens * top_k <= num_device_experts`
in every offloaded layer. With these example settings, eight single-token
requests fit, while sixteen use eager execution. Eager decode uses the
full-layer pool only when the distinct routed experts exceed the slot count.
This example covers text inference with Qwen3-VL-30B-A3B-Instruct on one 910B2.

## Feature Usage

This example serves **DeepSeek-V4-Flash** on one Ascend 950 NPU with
DSpark, native expert routing, and up to two concurrent requests.

### Environment Preparation

Follow the [DeepSeek-V4-Flash installation instructions](../../tutorials/models/DeepSeek-V4-Flash.md#4-installation)
for vLLM Ascend {{ vllm_ascend_version }} and download the
[DeepSeek-V4-Flash-0731 checkpoint](../../tutorials/models/DeepSeek-V4-Flash.md#31-model-weight).
Allow enough host RAM for all routed expert weights and temporary allocations
during loading.

### Usage Example

Set `MODEL` to the local checkpoint directory and select one NPU.
DeepSeek-V4-Flash-0731 includes the DSpark draft weights, so DSpark uses
the target checkpoint when you omit `model` from `--speculative-config`.

```bash
export MODEL=/path/to/DeepSeek-V4-Flash-0731
export ASCEND_RT_VISIBLE_DEVICES=0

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

- `--compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}'` disables compilation and enables full graph replay for decode. Expert offload skips graph capture if `padded_tokens × top_k` exceeds `num_device_experts` in any layer. With DSpark 5, two requests verify `2 × (5 + 1) = 12` tokens. At `top_k=6`, the graph requires `12 × 6 = 72` slots per layer, within the configured 84.
- `--max-model-len 131072` sets a 128K context limit per request. For example, a 120K prompt leaves up to 8K tokens for output. To run two full-length requests, check the startup log for a `Maximum concurrency` estimate of at least `2.0x` at 131,072 tokens per request. If KV cache capacity is insufficient, lower the context limit or reduce the number of resident experts.
- `--enable-prefix-caching` lets requests reuse cached KV blocks for identical prompt prefixes, reducing prefill work on a cache hit.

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
steps still run eagerly, check the [slot requirement](#usage-example)
for the batch. Reduce concurrency or increase `num_device_experts` if
memory permits.

### Why does startup reject the expert weights?

Check the routed expert weights against the device requirements.

- On Ascend A2, use unquantized BF16 weights and bias-free SwiGLU experts
  with a fused gate/up projection and a separate down projection. Disable
  speculative decoding and leave the DSpark expert pool disabled.
- On Ascend 950, use W4A8-MXFP or W8A8-MXFP routed experts.

Changing `num_device_experts` only changes the number of resident slots.
It cannot make a different weight layout compatible.

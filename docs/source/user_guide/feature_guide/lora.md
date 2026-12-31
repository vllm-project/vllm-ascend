# LoRA Adapters

This document describes how to enable and configure LoRA adapters for vLLM-Ascend serving, covering supported hardware, LoRA parameters, the single-slot fast path, and base and LoRA request examples. It applies to users deploying LoRA adapters on Atlas A2 and Atlas A3.

## Feature Introduction

LoRA serves a frozen base model together with low-rank adapters. The client selects an adapter by setting `model` to the `name` registered in `--lora-modules`. The base weights stay loaded.

Argument semantics and adapter file layout follow the [vLLM LoRA guide](https://docs.vllm.ai/en/latest/features/lora/). In the launch command, `...` stands for the other flags of that deployment.

## Supported Hardware

LoRA on vLLM-Ascend is supported on Atlas 300I Duo, Atlas A2, and Atlas A3.

LoRA applies to both dense models and mixture-of-experts (MoE) models. The base model stays frozen. Each request selects an adapter by the `name` registered at startup. The current MoE support status is as follows:

| MoE mode | Tensor parallel (AllGather) | Expert parallelism (AlltoAllV or AllGather) |
| --- | --- | --- |
| Non-quantized | Supported with DP size 1 | Supported with DP size 1 or the [fixed-adapter configuration](#cross-dp-expert-lora-with-a-fixed-adapter) |
| W8A8 dynamic quantization | Supported with DP size 1 | Supported with DP size 1 |
| W4A8 dynamic quantization (per-channel) | Supported with DP size 1 (Atlas A3) | Supported with DP size 1 (Atlas A3) |

Without EP, MoE gathers hidden states across DP ranks but uses a local LoRA mapping. This can apply the wrong adapter to remote tokens. For routed expert LoRA, use `--data-parallel-size 1` or enable EP for the supported BF16 configuration below.

Other MoE quantization methods, Fused MC2, and EPLB are not supported with LoRA.

### LoRA with expert parallelism

With `--enable-lora` and `--enable-expert-parallel`, expert parallelism (EP) uses AlltoAllV for eager and piecewise execution. Batches that run in `FULL` mode automatically use AllGather to avoid a host wait during graph capture. For example, `FULL_DECODE_ONLY` keeps AlltoAllV for eager prefill and uses AllGather for captured decode.

For full-graph expert LoRA, use the following settings.

- Set `--expert-placement-strategy linear` and leave `additional_config.mix_placement` disabled. Choose an EP size that divides the number of routed experts evenly.
- Set the prefill context parallelism (PCP) size to 1 with `--prefill-context-parallel-size 1`.
- Disable MoE sequence parallelism by leaving `additional_config.enable_flashcomm1` unset. If your environment sets `VLLM_ASCEND_ENABLE_FLASHCOMM1`, unset it as well.
- Leave `--fully-sharded-loras` off.
- For a single data parallel (DP) rank, use e.g. `--tensor-parallel-size 2 --data-parallel-size 1 --enable-expert-parallel` for two EP ranks.

### Cross-DP expert LoRA with a fixed adapter

For cross-DP EP decode graph replay, use `FULL_DECODE_ONLY` with an unquantized BF16 model, internal DP load balancing and one fixed adapter. Leave runtime LoRA updates disabled. For an eager comparison, replace the compilation option with `--enforce-eager` and keep the same adapter and deployment settings.

```bash
VLLM_ALLOW_RUNTIME_LORA_UPDATING=0 vllm serve "$MODEL" \
  --dtype bfloat16 --data-parallel-size 2 --enable-expert-parallel \
  --enable-lora --max-loras 1 --lora-modules "A=$ADAPTER" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

To verify the deployment, check that `GET /v1/models` lists both the base model and `A`. Send two concurrent requests to `POST /v1/completions` with the same prompt, one using the base model ID and the other using `"model": "A"`. Both should return HTTP 200 and generated text.

If startup fails with a `ValueError`, check that `--enable-expert-parallel` is set. For full graph replay, the error identifies the unmet requirement, such as `FULL_DECODE_ONLY`, an unquantized BF16 model, `--max-loras 1` or static DP coordination on main.

- On vLLM main, the upstream static DP manager coordinates adapter loading. Keep `--max-cpu-loras` equal to `--max-loras` (the default).
- On vLLM v0.35.0, use `vllm serve` with exactly one adapter in `--lora-modules`. The serving frontend preloads it on all internal DP ranks. The worker cannot inspect the frontend adapter list or verify checkpoint contents. Ensure the same immutable checkpoint is accessible on every worker before serving. Starting without a preload or loading an adapter on only some ranks is unsupported and can produce incorrect outputs.

Base and adapter requests can run together. During graph replay, expert owners gather the token slots in the same order as the hidden states. Even an idle owner can receive a peer's LoRA tokens, so slot 0 must keep the same weights throughout serving. External or hybrid load balancing, changing adapters at runtime and using multiple adapters are unsupported for this configuration.

Cross-DP expert LoRA with EP rejects quantized models and quantized experts in every execution mode, including eager prefill. With W8A8, a rank serving only base requests can receive LoRA tokens from a peer. The ranks can then disagree on whether to exchange quantization scales or apply the LoRA delta. Use `--data-parallel-size 1` for W8A8 expert LoRA with or without EP.

For unquantized models, eager, `NONE` and `PIECEWISE` retain their existing AllToAllV behavior and upstream restrictions. The additional AllGather checks apply only to modes with full graph replay.

### GLM-5.3-Flash

Use `--enable-lora` for KDA, MLA and MLP text projections, including shared experts. KDA packs `q_proj`, `k_proj`, `v_proj`, `b_proj`, `f_a_proj` and `g_a_proj`. MLA packs `q_a_proj` and `kv_a_proj_with_mqa`. To include `lm_head`, explicitly select it in `--lora-target-modules` or use `--enable-lora-embedding-modules` with unrestricted targets.

Exclude `embed_tokens`, KDA `conv1d`, absorbed `kv_b_proj` and the KPool indexer (`wq_b`, `wk`, `weights_proj`) from the adapter. Disable MoE sequence parallelism and the separate KDA input-projection TP group.

Omit `--fully-sharded-loras` if the adapter targets any of the six KDA inputs packed into `in_proj_qkvbfg_a`. Other projections follow the existing vLLM and Ascend LoRA sharding rules.

## LoRA Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--enable-lora` | flag | off | Enables LoRA and loads the adapters given by `--lora-modules`. |
| `--lora-modules` | `name=path` or JSON | none | Registers an adapter. JSON fields are `name`, `path`, and `base_model_name`. A MoE adapter may also set `is_3d_lora_weight`. |
| `--max-loras` | int | 1 | Maximum number of adapters active in one batch. |
| `--max-lora-rank` | int | 16 | Upper bound on the adapter rank `r`. Must be one of 8, 16, 32, 64, and must be greater than or equal to `r`. |
| `--fully-sharded-loras` | flag | off | Shards the full LoRA computation across tensor-parallel ranks. By default only part of that computation is sharded. |

### --enable-lora

`--enable-lora` turns LoRA serving on. Adapters listed in `--lora-modules` are loaded only when this flag is set. Runtime load and unload also require it.

### --lora-modules

Use `--lora-modules "A=$ADAPTER"` to register the adapter directory in `$ADAPTER` under the name `A`. Use JSON to specify additional fields such as `base_model_name` or `is_3d_lora_weight`.

`name` is the value the client sends as `model`. `path` is the PEFT adapter directory, which contains `adapter_config.json` and the weight file. `base_model_name` records the base checkpoint the adapter was trained on. The client does not send `base_model_name`.

For a fused PEFT MoE adapter, set `is_3d_lora_weight` to `true`. The expert LoRA weights are then one stacked tensor, such as `experts.gate_up_proj` and `experts.down_proj`. Per-expert keys use `false`. Non-MoE models ignore this field. Layout rules are in the upstream [vLLM LoRA guide](https://docs.vllm.ai/en/latest/features/lora/).

### --max-loras and --max-lora-rank

`--max-lora-rank` must be one of 8, 16, 32, or 64, and it must be at least the rank `r` in `adapter_config.json`. `--max-loras 1` keeps a single device slot. That is the setting used by the fast path in the next section.

### --fully-sharded-loras

Without this flag, tensor parallelism shards only part of the LoRA computation. `--fully-sharded-loras` shards the rest as well. Use it when the sequence is long, the rank is high, or the tensor-parallel size is large. It does not change the request `model` name. The checked launches in this page leave it off.

## Performance

**Single-slot fast path.** On Atlas A2 and Atlas A3, `--max-loras 1`, `--fully-sharded-loras` left off, BF16 weights, a rank in {8, 16, 32, 64}, and at most 128 tokens select two kernels. Shrink splits the long input dimension (split-K) so more compute units work on a small token count. Expand is fused: it reduces those partials, applies the adapter mask and scale, multiplies by B, and adds the delta into the base output in one launch. More than one active adapter, `--fully-sharded-loras`, or a rank outside that set stays on the general SGMV/BGMV path.

**Fully sharded LoRA.** Add `--fully-sharded-loras` when partial sharding is the limiter. This path does not use the fused single-slot kernels above.

## Usage Example

### Qwen3.5-27B

```bash
vllm serve /path/to/Qwen3.5-27B \
    ... \
    --enable-lora \
    --max-loras 1 \
    --max-lora-rank 8 \
    --lora-modules '{"name": "mix-lora", "path": "/path/to/Qwen3.5-27B-lora", "base_model_name": "Qwen/Qwen3.5-27B"}'
```

To use the fully sharded path, add `--fully-sharded-loras` on the same command.

### DeepSeek-V4.1

DeepSeek-V4.1 LoRA is supported on Atlas A3 across language-model attention (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`), shared-expert, and per-channel W4A8 routed-expert projections under `data_parallel_size=1` (the FlashMLA attention backend on Atlas A5 and `engram.wkv` are not yet supported). HF `.attn.`, `.ffn.`, and `.w1`/`.w2`/`.w3` keys map onto `language_model.` automatically; vision and aligner modules stay frozen.

```bash
export WEIGHTS_DIR=/path/to/DeepSeek-V4.1-Flash-W4A8
export ADAPTER_ROOT=/path/to/deepseek-v4.1-lora

VLLM_USE_BREAKABLE_CUDAGRAPH=1 vllm serve "${WEIGHTS_DIR}" \
    --served-model-name deepseek-lora \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --quantization ascend --enable-lora --max-loras 1 --max-lora-rank 8 \
    --lora-modules "adapter=${ADAPTER_ROOT}" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config '{"enable_fused_mc2":0}'
```

For eager validation, replace `--compilation-config ...` with `--enforce-eager`.

### Request

The two calls differ only in `model`. A base request uses the served model name and runs the frozen base weights only. A LoRA request uses the `name` from `--lora-modules` and adds that adapter on top of the same base. `base_model_name` inside `--lora-modules` is not a request name.

Base:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen3.5-27B",
        "messages": [
            {"role": "user", "content": "Introduce LoRA in one sentence."}
        ],
        "max_tokens": 64,
        "temperature": 0
    }'
```

LoRA:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mix-lora",
        "messages": [
            {"role": "user", "content": "Introduce LoRA in one sentence."}
        ],
        "max_tokens": 64,
        "temperature": 0
    }'
```

`Qwen3.5-27B` is the served base name from this example. If the launch sets `--served-model-name`, use that string instead. A successful call returns HTTP 200 and a non-empty `choices[0].message.content`.

## Dynamic LoRA

The server can load and unload adapters after startup. Start it with `--enable-lora`, and set:

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
```

Load an adapter. `lora_name` is the `model` value used by later requests. `lora_path` is the adapter directory.

```bash
curl -X POST http://127.0.0.1:8000/v1/load_lora_adapter \
    -H "Content-Type: application/json" \
    -d '{"lora_name": "mix-lora", "lora_path": "/path/to/lora"}'
```

Unload that adapter:

```bash
curl -X POST http://127.0.0.1:8000/v1/unload_lora_adapter \
    -H "Content-Type: application/json" \
    -d '{"lora_name": "mix-lora"}'
```

A successful load returns `Success: LoRA adapter 'mix-lora' added successfully.` A successful unload returns `Success: LoRA adapter 'mix-lora' removed successfully.` After unload, requests with `"model": "mix-lora"` no longer select that adapter. The base model remains available.

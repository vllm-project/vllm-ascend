# Structured Decisions Models

Structured decision models return a probability distribution over the options for each typed question.
See the [upstream Structured Decisions Models guide](https://docs.vllm.ai/en/latest/models/structured_decisions_models/) for the model architectures, read strategies, and decision heads.

## Ascend validation

Each row records the hardware, software, and inputs covered by the linked validation.
Hardware outside the listed configuration is unverified for these decision workloads.

| Model | Verified hardware | Verified vLLM revision | Verified vLLM Ascend revision or change | Verified decision inputs |
| --- | --- | --- | --- | --- |
| `Cloudflare/clef` | One Ascend 950DT, BF16 | [`24420b7`](https://github.com/vllm-project/vllm/commit/24420b7a341af37a9bc3186e6fc6062512e0aa58) | [CLEF adapter](https://github.com/vllm-project/vllm-ascend/pull/21445) | Text and image |
| `Cloudflare/clef-flash` | One Ascend 950DT, BF16 | [`24420b7`](https://github.com/vllm-project/vllm/commit/24420b7a341af37a9bc3186e6fc6062512e0aa58) | [CLEF Flash adapter](https://github.com/vllm-project/vllm-ascend/pull/21445) | Text and image, including PIECEWISE graph replay |
| `Cloudflare/clef-omni` | One Ascend 950DT, BF16, eager, TP=1 | [`62d4bc3c7e`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e) | [`50d1866ba7`](https://github.com/vllm-project/vllm-ascend/commit/50d1866ba7), [r207 nightly validation](https://github.com/vllm-project/vllm-ascend/pull/24136) | Text, PNG image, WAV audio, and MP4 video |
| `vllm-sr/d3-edge` and `vllm-sr/d3-nano` | One Ascend 950DT per model | [`766c837b`](https://github.com/vllm-project/vllm/commit/766c837b) | [Decision 3.0 adapter](https://github.com/vllm-project/vllm-ascend/pull/19804) with the [bidirectional attention fix](https://github.com/vllm-project/vllm-ascend/pull/19919) | Text, with media inputs disabled |
| `LiquidAI/d1-3B` | One Ascend 950DT, BF16 | [`ba15685ab`](https://github.com/vllm-project/vllm/commit/ba15685ab) | [Liquid d1 adapter](https://github.com/vllm-project/vllm-ascend/pull/22324) | Text and image in eager and FULL_DECODE_ONLY modes |
| `google/diffusiongemma-26B-A4B-it` | One Ascend 950DT, BF16, TP=1 | [`c410543`](https://github.com/vllm-project/vllm/commit/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15) | [DiffusionGemma support](https://github.com/vllm-project/vllm-ascend/pull/22665) | Text and image through the structured diffusion server |

## Online serving

The [upstream System One endpoint guide](https://docs.vllm.ai/en/latest/models/structured_decisions_models/#typesafe-system-one-endpoint)
describes the request format, question types, and limits. The accepted media fields depend on the checkpoint.

The optional [structured diffusion server](https://github.com/vllm-project/vllm-ascend/pull/22665)
exposes `POST /v1/systemone` for DiffusionGemma.

To serve Clef-Omni with the validated settings, run the following command and send requests to `POST /v1/systemone`.

```bash
vllm serve Cloudflare/clef-omni --revision 189097bdeaaaea246bd876310d4ae30f9a50415a --dtype bfloat16 --enforce-eager --max-model-len 4096
```

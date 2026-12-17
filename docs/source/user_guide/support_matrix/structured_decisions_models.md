# Structured Decisions Models

Structured decision models return a probability distribution over the options for each typed question.
See the [upstream Structured Decisions Models guide](https://docs.vllm.ai/en/latest/models/structured_decisions_models/) for the model architectures, read strategies, and decision heads.

## Ascend validation

**Verified** means the decision inputs passed on the listed hardware and software. Other hardware and configurations are unverified for these workloads.
The revision columns identify the software used for each run. The Doc column links to the validation reports.

| Model | Support | Supported Hardware | Verified vLLM revision | Verified vLLM Ascend revision | Validation scope | Doc |
| --- | --- | --- | --- | --- | --- | --- |
| `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` | Verified | One Ascend 950DT | [`c5e0ae8`](https://github.com/vllm-project/vllm/commit/c5e0ae883657bf60ef160c7bbd2f49a244a0fb51) | [`957536a`](https://github.com/vllm-project/vllm-ascend/commit/957536a33495f1dfaced371a2a512f91324e8bf9) | BF16 eager, TP=1, per-question text decisions via `/v1/systemone` and `/v1/decisions`, with Transformers 5.23.0 | [Nemotron validation](https://github.com/vllm-project/vllm-ascend/pull/26710) |
| `Cloudflare/clef` | Verified | One Ascend 950DT | [`24420b7`](https://github.com/vllm-project/vllm/commit/24420b7a341af37a9bc3186e6fc6062512e0aa58) | Revision not recorded | BF16 text and image decisions | [CLEF Flash validation](https://github.com/vllm-project/vllm-ascend/pull/21445) |
| `Cloudflare/clef-flash` | Verified | One Ascend 950DT | [`24420b7`](https://github.com/vllm-project/vllm/commit/24420b7a341af37a9bc3186e6fc6062512e0aa58) | [`ae8900c`](https://github.com/vllm-project/vllm-ascend/commit/ae8900c0dd9add859daa8dec638b6cc3847b8485) | BF16 text and image decisions with PIECEWISE graph replay | [CLEF Flash validation](https://github.com/vllm-project/vllm-ascend/pull/21445) |
| `Cloudflare/clef-omni` | Verified | One Ascend 950DT | [`62d4bc3c7e`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e) | [`50d1866ba7`](https://github.com/vllm-project/vllm-ascend/commit/50d1866ba7) (r207 nightly) | BF16 eager, TP=1, with text, PNG image, WAV audio, and MP4 video | [CLEF-Omni validation](https://github.com/vllm-project/vllm-ascend/pull/24136) |
| `vllm-sr/d3-edge` and `vllm-sr/d3-nano` | Verified | One Ascend 950DT per model | [`766c837b`](https://github.com/vllm-project/vllm/commit/766c837b) | Exact revision not recorded for the two-checkpoint run | Text pooling with media inputs disabled. The separate System One endpoint test passed on Ascend [`9a7eba51`](https://github.com/vllm-project/vllm-ascend/commit/9a7eba5103ffc5187bd75143cfb7c55cdb36bb9f) with vLLM [`24420b7`](https://github.com/vllm-project/vllm/commit/24420b7a341af37a9bc3186e6fc6062512e0aa58). | [Decision 3.0 validation](https://github.com/vllm-project/vllm-ascend/pull/19804) |
| `LiquidAI/d1-3B` | Verified | One Ascend 950DT | [`ba15685ab`](https://github.com/vllm-project/vllm/commit/ba15685ab) | [`f1f1ba4a44`](https://github.com/vllm-project/vllm-ascend/commit/f1f1ba4a44eec466096cc7c7138d72fab55beab3) | BF16 text and image decisions in eager and `FULL_DECODE_ONLY` modes | [Liquid d1 validation](https://github.com/vllm-project/vllm-ascend/pull/22324) |
| `kakaocorp/kanana-2-v-decide-3b-2611` | Verified | One Ascend 950DT | [`c5e0ae8`](https://github.com/vllm-project/vllm/commit/c5e0ae883657bf60ef160c7bbd2f49a244a0fb51) | [`957536a`](https://github.com/vllm-project/vllm-ascend/commit/957536a33495f1dfaced371a2a512f91324e8bf9) | BF16 eager, TP=1, text and image decisions via `/v1/systemone` | [Kanana validation](#kanana-2-v-decide-3b) |
| `google/diffusiongemma-26B-A4B-it` | Verified | One Ascend 950DT | [`c410543`](https://github.com/vllm-project/vllm/commit/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15) | [`0e23e1a`](https://github.com/vllm-project/vllm-ascend/commit/0e23e1abb37648e59864b4cef9f49a172db9fd61) | BF16, TP=1, with text and image decisions through the structured diffusion server | [DiffusionGemma validation](https://github.com/vllm-project/vllm-ascend/pull/22665) |

### Experimental validation

**Experimental** means the decision inputs passed on the listed patched or prototype build only. These results do not establish support on a stock vLLM Ascend release.
Elephant-1 and Mammoth-1 require the local PrefixLM prototype used for these tests. The prototype is unavailable in released artifacts, and both models returned HTTP 500 on their first `/v1/systemone` request on the unpatched revision.
The Gemma 4 run used an older snapshot with the ModelSlim fix applied. The fix has since merged into `main`, and the full configuration has yet to be verified on a stock release.

| Model | Status | Test hardware | Tested vLLM revision | Tested vLLM Ascend build | Validation scope | Doc |
| --- | --- | --- | --- | --- | --- | --- |
| `Eco-Tech/gemma-4-31B-it-w4a4-mxfp4` | Experimental | Four Ascend 950DTs | [`62d4bc3c7e`](https://github.com/vllm-project/vllm/commit/62d4bc3c7e) | [`43fd43d181`](https://github.com/vllm-project/vllm-ascend/commit/43fd43d18185e4b503c0081f83a33b02e80874af) with the ModelSlim fix from [#24164](https://github.com/vllm-project/vllm-ascend/pull/24164), since merged into `main` | MXFP4 eager, TP=4, text and image decisions through `/v1/systemone` using `Gemma4ForConditionalGeneration` and `NextTokenStrategy` | [Validation results](https://github.com/vllm-project/vllm-ascend/pull/24247#gemma-4-31b-mxfp4-validation) |
| `baselabs/elephant-1` | Experimental | One Ascend 950DT | [`65ada0c4`](https://github.com/vllm-project/vllm/commit/65ada0c40e18d1100deee9c3deb351326a309e82) | [`10b4de08`](https://github.com/vllm-project/vllm-ascend/commit/10b4de08cd394e1ed64045c828c9c23b610055a6) with an unreleased local PrefixLM prototype | BF16 eager, TP=1, text decisions through `/v1/systemone`, prefix cache disabled | [Validation results](https://github.com/vllm-project/vllm-ascend/pull/24247) |
| `baselabs/mammoth-1` | Experimental | One Ascend 950DT | [`65ada0c4`](https://github.com/vllm-project/vllm/commit/65ada0c40e18d1100deee9c3deb351326a309e82) | [`10b4de08`](https://github.com/vllm-project/vllm-ascend/commit/10b4de08cd394e1ed64045c828c9c23b610055a6) with an unreleased local PrefixLM prototype | BF16 eager, TP=1, text decisions through `/v1/systemone`, prefix cache disabled | [Validation results](https://github.com/vllm-project/vllm-ascend/pull/24247) |

## Online serving

Use the software revisions in the validation table. Send `state` and `questions` to
`POST /v1/systemone` using the [upstream request examples](https://docs.vllm.ai/en/latest/models/structured_decisions_models/#example).

### Decision 3.0

```bash
vllm serve vllm-sr/d3-edge --max-model-len 4096 --limit-mm-per-prompt '{"image":0,"video":0}'
```

Use the same command with `vllm-sr/d3-nano`. Ascend validation covered text.

### Liquid d1-3B

```bash
vllm serve LiquidAI/d1-3B --max-model-len 4096
```

Send text and optional top-level `images` to `/v1/systemone`.

### DiffusionGemma

Start the vLLM engine:

```bash
vllm serve google/diffusiongemma-26B-A4B-it --served-model-name dgemma \
    --host 127.0.0.1 --port 8010 --dtype bfloat16 --max-model-len 2048 \
    --diffusion-config '{"canvas_length":64}'
```

From the matching vLLM source checkout, run the [structured diffusion server](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/examples/features/structured_diffusion/structured_server.py) in a second terminal:

```bash
python examples/features/structured_diffusion/structured_server.py \
    --upstream http://127.0.0.1:8010 --model dgemma \
    --tokenizer google/diffusiongemma-26B-A4B-it --canvas 64 --host 127.0.0.1 --port 8011
```

Send text or image decisions to `http://127.0.0.1:8011/v1/systemone`. The two canvas sizes must match.

### Elephant-1 and Mammoth-1

Text serving requires the local PrefixLM prototype described in the [validation report](https://github.com/vllm-project/vllm-ascend/pull/24247). The tested prototype used eager mode with prefix caching disabled.

### Gemma 4 31B MXFP4

This is the experimental configuration from the validation table. Use the ModelSlim fix and four Ascend 950DTs.

```bash
vllm serve Eco-Tech/gemma-4-31B-it-w4a4-mxfp4 --quantization ascend \
    --tensor-parallel-size 4 --max-model-len 2048 --enforce-eager
```

Send text and optional top-level `images` to `/v1/systemone`.

### Nemotron 3.5 Decision 8B

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --max-model-len 32768 --max-num-batched-tokens 32768
```

- Requires Transformers 5.23.0 or newer.
- `/v1/systemone` and `/v1/decisions` accept text and score one question per read. Packed reads are unavailable on the tested Ascend backend.

### CLEF and CLEF-Flash

Choose one checkpoint:

```bash
vllm serve Cloudflare/clef --max-model-len 16384
vllm serve Cloudflare/clef-flash --max-model-len 16384
```

Ascend validation covered text and images through `/v1/systemone`.

### CLEF-Omni

Send text and optional `images`, `audio`, or `videos` to `/v1/systemone`.

```bash
vllm serve Cloudflare/clef-omni --revision 189097bdeaaaea246bd876310d4ae30f9a50415a --dtype bfloat16 --enforce-eager --max-model-len 4096
```

### Kanana-2-v-decide 3B

Kanana scores candidate answers by comparing their embeddings to the question embedding. It serves text and top-level `images` on `/v1/systemone`. At the tested vLLM revision, `/v1/decisions` returns HTTP 501 for this model.

```bash
vllm serve kakaocorp/kanana-2-v-decide-3b-2611 \
    --revision 12820d654ed9789a0f7f48daeee1703c3483c464 \
    --served-model-name kanana --trust-remote-code --dtype bfloat16 --enforce-eager \
    --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 32 \
    --kv-cache-memory-bytes 6442450944
```

The same-checkpoint Kakao Transformers BF16 SDPA reference agreed on 160/160 top options across 64 text and image requests. Maximum absolute option-probability differences were 0.00546 on AG News, 0.02596 on Typed Decisions, and 0.01612 on rendered SST-2.
Kakao reports public Decision Index 0.4.1 scores of 61.34 for text and 61.12 for vision. Those scores use different benchmarks from the System One Bench results below.
[Kakao model card](https://huggingface.co/kakaocorp/kanana-2-v-decide-3b-2611)

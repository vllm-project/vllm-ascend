# Muse-Glimmer-1.5-30B

## 1. Introduction

Muse-Glimmer-1.5-30B is a dense multimodal model with text, image and video inputs. This guide covers the vLLM Ascend registration for `MuseGlimmerForConditionalGeneration` and the BF16 / mixed W4A8-W8A8 validation scope on Atlas A3.

## 2. Supported Features

- Text generation through OpenAI-compatible Chat Completions.
- BF16 checkpoints and the mixed W4A8/W8A8 checkpoint described below.
- Recipient-aware reasoning/content separation with `--reasoning-parser muse_glimmer`.
- Dense model: expert parallelism, FlashComm1 and MTP are not applicable. The optional DFlash2 assistant is outside this guide.

The original all-W4A8 artifact is not a supported deployment on the tested runtime: its A8W4 grouped-matmul path rejects `mlp.down_proj` with K=19968. In the mixed recipe, all 52 down projections use W8A8; other text attention/MLP linear weights remain W4A8. Vision, embeddings and LM Head remain FLOAT.

## 3. Environment Preparation

Use a vLLM Ascend build containing this registration. Do not upgrade Transformers independently of the runtime. The validation environment used vLLM 0.32.0, vLLM Ascend 0.32.0rc1 and Transformers 5.19.0.

Example local paths:

```text
/models/Muse-Glimmer-1.5-30B
/models/Muse-Glimmer-1.5-30B-W4A8-mixed-Ascend
```

The mixed artifact must contain `quant_model_description.json` and requires `--quantization ascend`.

## 4. Deployment

### 4.1 BF16

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 vllm serve /models/Muse-Glimmer-1.5-30B \
  --host 0.0.0.0 --port 8000 --served-model-name muse-glimmer \
  --tensor-parallel-size 2 --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --trust-remote-code
```

A constrained single-die text-only baseline can use `--max-model-len 2048 --max-num-seqs 4 --gpu-memory-utilization 0.99 --enforce-eager --limit-mm-per-prompt '{"image":0,"video":0}'`. This mode does not validate multimodal inference.

### 4.2 Mixed W4A8/W8A8

```bash
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve \
  /models/Muse-Glimmer-1.5-30B-W4A8-mixed-Ascend \
  --host 0.0.0.0 --port 8000 --served-model-name muse-glimmer \
  --tensor-parallel-size 1 --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --trust-remote-code --quantization ascend
```

## 5. Functional Verification

Send a text request:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"What is 2+2? Answer with one number."}],"temperature":0,"max_tokens":64}'
```

A successful response has HTTP 200 and non-empty `choices[0].message.content`. Image verification should additionally use an `image_url` content part and check a non-empty answer. A service that only starts but fails its first real request has not passed functional verification.

## 6. Accuracy Evaluation

The evaluation uses AISBench with the first 300 GSM8K prompts, greedy decoding, `max_tokens=512`, batch size 16 and seed 42. BF16 and mixed runs use the same prompts and scorer. Per-question correctness is retained for paired comparison.

| Model | GSM8K-300 accuracy | Scope |
|---|---:|---|
| BF16 | 46.33%（139/300） | 单 die、2048 context、纯文本基线 |
| Mixed W4A8/W8A8 | 54.33%（163/300） | 单 die、32768 context、量化服务 |

两轮 AISBench 的原始 0 分均来自输出解析不适配，不是有效精度结论。表中结果由不变的逐题生成重评分得到：BF16 按 `assistant to=user` 分离，混合结果按 `</think>` 分离，再调用原始 `gsm8k_postprocess`。混合比 BF16 高 8.00pp，但配对 McNemar 精确双侧 p=0.0515，且仍有截断/缺最终段样本；不能把该差值解释为稳定的量化收益。

当前在线图片请求仍在 prompt replacement 处失败，未通过多模态功能验收。离线 processor 的文本与完整图片模板替换已验证，但这不是在线图片服务通过的证据。

## 7. Performance

No throughput, TTFT/TPOT or capacity benchmark is claimed by this guide. Startup logs and task accuracy are separate evidence. Video, long-context capacity, DFlash2 and production performance remain outside the current validation scope.

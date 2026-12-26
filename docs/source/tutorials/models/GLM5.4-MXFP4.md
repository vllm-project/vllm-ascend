# GLM-5.4 MXFP4 + FP8 on Ascend 950DT (experimental)

## Introduction

Run [Inferact/GLM-5.4-MXFP4-FP8](https://huggingface.co/Inferact/GLM-5.4-MXFP4-FP8)
on one node with eight 96 GiB Ascend 950DT NPUs. vLLM Ascend reads the
original checkpoint using its built-in ModelSlim backend. It preserves
the packed MXFP4 routed experts and their per-block scales. Shared experts
use channelwise FP8. At load time the loader converts `kv_b_proj` and
`indexer.wk` to BF16 for sparse attention.

## Supported features

This example uses colocated inference with tensor parallelism (TP8), expert
parallelism and decode graph replay. The accuracy run used text prompts,
BF16 KV cache, no MTP and no FlashComm1. The example does not cover
disaggregated serving or a 1M context window.

## Environment preparation

Use a vLLM Ascend build with the
[GLM Loop target model](https://github.com/vllm-project/vllm-ascend/pull/28115)
and mixed MXFP4 + FP8 support. This example was verified with the GLM Loop
changes at `6ec168506` and vLLM `cd32c411e0`. Earlier vLLM snapshots may
fail during warmup or KV cache layout selection.

Mount the complete checkpoint at `/model`
inside the container. Keep the original configuration, tokenizer, chat
template, index and all 142 safetensors shards together.

## Deployment

Start the server with the original model directory. Leave `--quantization`
and `--load-format` unset. The Ascend `mxfp4` entry selects the backend
from the checkpoint metadata. A GLM Loop checkpoint with
`fp8_channelwise_layers` uses ModelSlim and the mixed loader. Packed
compressed-tensors checkpoints with `config_groups` keep their own parser
and loader. Checkpoints declaring both layouts are rejected. No separate plugin, converted checkpoint or
ModelSlim description file is required.

```bash
vllm serve /model --host 127.0.0.1 --port 8000 --served-model-name glm54 \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --max-model-len 131072 --max-num-seqs 64 --max-num-batched-tokens 128 \
    --seed 42 --no-enable-prefix-caching --gpu-memory-utilization 0.86 \
    --limit-mm-per-prompt '{"video":0,"image":1}' --skip-mm-profiling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64]}'
```

To inspect a checkpoint separately, run this optional command from the
repository root. Add `--metadata-only` to validate just the configuration
and index before downloading the shards.

```bash
python examples/quantization/glm54_mxfp4/preflight.py /model
```

## Functional verification

Run this request from a second terminal in the same container.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"glm54","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":1024}'
```

Check that the final answer is 391.

## Accuracy evaluation

The reference run used the same weight conversion before automatic loader
selection was added. The [checkpoint revision](https://huggingface.co/Inferact/GLM-5.4-MXFP4-FP8/tree/2c3a081fb2d8281bbb5549aa27c7a7d2fca0de70)
scored 1,291/1,319 (97.88%) on GSM8K test (4-shot) and 1,264/1,346
(93.91%) on C-Eval validation (0-shot, 52 subjects). The run used EvalScope
1.13.0 adapters, 64 concurrent requests, seed 42, temperature 1.0, top-p 0.95
and one sample per question. Scoring excluded text through `</think>`.
One C-Eval response reached the 32,768-token output limit without a final
answer and counted as incorrect.

## Performance considerations

The model occupied 49.79 GiB per NPU before KV cache allocation. The reference
run reported a total KV cache capacity of 304,729 tokens. The 131,072-token
per-request limit does not guarantee 64 concurrent requests at that length.
The 128-token scheduling budget can limit prefill throughput.

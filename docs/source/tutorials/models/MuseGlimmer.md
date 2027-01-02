# Muse Glimmer 1.5 30B (Experimental)

## 1 Introduction

Muse Glimmer 1.5 30B combines a dense text decoder with a vision encoder for question answering, mathematical reasoning, and image and video understanding.
Its text decoder uses grouped-query attention with a 2,048-token sliding window and full attention
every fourth layer. This guide covers BF16 text, image and video inference on Ascend 950DT with eager execution.

The regression uses the vLLM Ascend development branch with the vLLM revision
pinned in [`.github/vllm-main-verified.commit`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/vllm-main-verified.commit).
Support is experimental. The settings below describe the initial validation configuration.
The current validated hardware is Ascend 950DT. Validation on Ascend A2 and A3 is planned and pending.

## 2 Supported Features

| Feature | Configuration used in this guide |
| --- | --- |
| Hardware and precision | Ascend 950DT, BF16 |
| Input and output | Text, image or video input; text output |
| Execution | Single node, tensor parallelism, eager mode |
| Prefill | Chunked prefill enabled, prefix caching disabled |
| Model context capacity | 1,048,576 tokens |
| Context in the examples | Text: 131,072 tokens; multimodal: 8,192 tokens including completion |
| Tool calling | `--enable-auto-tool-choice --tool-call-parser muse_glimmer` |

See [Supported Models](../../user_guide/support_matrix/supported_models.md) and the
[Feature Guide](../../user_guide/feature_guide/index.md) for the wider support matrix and configuration options.

## 3 Prerequisites

### 3.1 Model Weight

| Checkpoint | Hardware | Download |
| --- | --- | --- |
| Muse Glimmer 1.5 30B BF16 | Ascend 950DT | [Hugging Face](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) or [ModelScope](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B) |

Download the complete checkpoint, including its tokenizer, configuration, processor files and text and vision weight shards.
The validation runs used Hugging Face revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`.
For example, with the Hugging Face CLI and access to the model, run:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B \
    --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
    --local-dir /models/Muse-Glimmer-1.5-30B
```

Record the directory visible to all workers, for example `/models/Muse-Glimmer-1.5-30B`.
Replace `<YOUR_MODEL_PATH>` with that directory in the commands below.

## 4 Installation

For Ascend 950DT, complete the [environment and driver checks](../../getting_started/installation.md#installation-requirements)
and activate a clean Python environment with CANN configured. Start in an empty directory.
The commands below install vLLM Ascend from its development branch and use the vLLM
revision verified for that checkout.

```bash
git clone --depth 1 --branch main https://github.com/vllm-project/vllm-ascend.git
git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git
git -C vllm checkout --detach "$(cat vllm-ascend/.github/vllm-main-verified.commit)"

VLLM_TARGET_DEVICE=empty python -m pip install -e ./vllm \
    --extra-index-url https://download.pytorch.org/whl/cpu/
python -m pip install -e ./vllm-ascend \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly
```

Complete the Ascend 950DT steps in the [installation guide](../../getting_started/installation.md#installation).
Keep both source directories in place because the packages are installed in editable mode.
Verify that the plugin imports and the runtime can see the NPUs:

```bash
python - <<'PY'
import torch
import torch_npu
import vllm
import vllm_ascend

assert torch.npu.device_count() > 0, "Check NPU visibility"
print("NPU device check passed")
PY
```

Expected final line:

```text
NPU device check passed
```

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment

Run prefill and decode on the same node. The examples use the tensor parallel size
from the validation run. When adapting them, choose a size that divides the 32 query
heads evenly and fits the weights and KV cache in the available device memory.
The decoder replicates its two KV heads when the tensor parallel size exceeds two.

#### Text-only deployment

```bash
# Replace <YOUR_MODEL_PATH> with the directory recorded in Section 3.1.
export MODEL_PATH="<YOUR_MODEL_PATH>"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
vllm serve "$MODEL_PATH" \
    --served-model-name muse-glimmer \
    --host 127.0.0.1 --port 8000 \
    --language-model-only --dtype bfloat16 \
    --tensor-parallel-size 4 --enforce-eager \
    --block-size 128 --no-enable-prefix-caching --enable-chunked-prefill \
    --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --max-model-len 131072 --gpu-memory-utilization 0.8 \
    --enable-auto-tool-choice --tool-call-parser muse_glimmer
```

The scheduler can process up to 2,048 tokens per iteration across at most 32 sequences.
Longer prompts span multiple prefill iterations. The engine targets 80% of device memory.
The number of concurrent long requests depends on the available KV cache.

For chat completions, add `--reasoning-parser muse_glimmer` to the launch command.
The built-in vLLM parser separates `to=self` reasoning from the `to=user` answer.
Display `choices[0].message.content` as the final answer. The raw text completions
in Section 6 do not require this flag.

For function calling, the startup commands also include
`--enable-auto-tool-choice --tool-call-parser muse_glimmer`. The `muse_glimmer`
tool parser converts `to=tool` messages into OpenAI-compatible `tool_calls`.
Add both tool-calling flags only when requests use `tools`; for PD deployment,
add them to both the Prefill and Decode commands. See the vLLM tool calling
documentation (<https://docs.vllm.ai/en/latest/features/tool_calling/>) for
a request example.

Check readiness from another terminal. If the check fails, inspect the startup log and the
[FAQ](#10-faq) before sending requests.

```bash
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
```

Expected output:

```text
200
```

#### Multimodal deployment

Stop the text-only service before starting this example.

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
vllm serve "<YOUR_MODEL_PATH>" \
    --served-model-name muse-glimmer --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size 4 --dtype bfloat16 --enforce-eager \
    --max-model-len 8192 --max-num-seqs 2 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.7 --no-enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser muse_glimmer \
    --reasoning-parser muse_glimmer --limit-mm-per-prompt '{"image":1,"video":1}'
```

Use the tensor parallel size appropriate for the available devices. The `--language-model-only` option must be omitted so the vision encoder is loaded. A successful `curl -fsS http://127.0.0.1:8000/health` returns HTTP 200.

## 6 Functional Verification

Start the text-only service and send two raw prompts. The command prints the first word of each completion in input order.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"muse-glimmer","prompt":["The capital of France is","2 + 2 ="],"temperature":0,"max_tokens":8}' \
    | python -c 'import json, sys
for choice in sorted(json.load(sys.stdin)["choices"], key=lambda c: c["index"]):
    print(choice["text"].split()[0].rstrip("."))'
```

Expected output:

```text
Paris
4
```

### 6.1 Offline Generation

Stop the server before reusing the devices. Save this example as `glimmer.py`.

```python
import os

from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(
        model=os.environ["MODEL_PATH"],
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=4,
        enforce_eager=True,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=2048,
        max_num_seqs=32,
        max_model_len=131072,
        gpu_memory_utilization=0.8,
    )
    prompts = ["The capital of France is", "2 + 2 ="]
    params = SamplingParams(temperature=0, max_tokens=8)
    for result in llm.generate(prompts, params, use_tqdm=False):
        print(result.outputs[0].text.split()[0].rstrip("."))
```

```bash
# Replace <YOUR_MODEL_PATH> with the directory recorded in Section 3.1.
MODEL_PATH="<YOUR_MODEL_PATH>" VLLM_WORKER_MULTIPROC_METHOD=spawn python glimmer.py
```

The final two lines should match the online example.

### 6.2 Multimodal Generation

Start the multimodal service from Section 5 before running these requests.

Save the following as `multimodal_chat.py`. Supply either a PNG image or MP4 video and a question about its content.

```python
import base64
import sys
from pathlib import Path

import requests

path = Path(sys.argv[1])
media_type, mime = {".png": ("image_url", "image/png"),
                    ".mp4": ("video_url", "video/mp4")}[path.suffix.lower()]
data = base64.b64encode(path.read_bytes()).decode("ascii")
response = requests.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "muse-glimmer",
        "messages": [{"role": "user", "content": [
            {"type": media_type, media_type: {"url": f"data:{mime};base64,{data}"}},
            {"type": "text", "text": sys.argv[2]},
        ]}],
        "temperature": 0, "max_tokens": 512, "reasoning_effort": "low",
    },
    timeout=150,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

For a solid red image named `red.png`:

```bash
python multimodal_chat.py red.png 'What color fills the entire image? Answer with one color name.'
```

Expected answer: `red`. For a video named `red-blue.mp4` containing red frames followed by blue frames:

```bash
python multimodal_chat.py red-blue.mp4 'What two colors fill the screen in this video, in chronological order? Answer with just the two color names.'
```

Expected answer: `red blue`.

## 7 Accuracy Evaluation

### 7.1 Functional Verification

Stop the server and run the regression test from the `vllm-ascend` repository root.
It checks that individual requests and a mixed-length batch produce the expected answers.
The longer request fills the test's 2,048-token context with 2,040 input tokens and eight
generated tokens.

```bash
# Replace <YOUR_MODEL_PATH> with the directory recorded in Section 3.1.
MUSE_GLIMMER_MODEL_PATH="<YOUR_MODEL_PATH>" python -m pytest -q \
    tests/e2e/pull_request/four_card/test_muse_glimmer.py
```

Expect two passing tests. The multimodal regression checks text, two images and two videos with opposite color order. For dataset-level evaluation, see [Using AISBench](../../developer_guide/evaluation/using_ais_bench.md).
Record the prompt format, reasoning effort and generation limit alongside each score.

### 7.2 Accuracy Results

The following text-generation results were measured using Muse Glimmer 1.5 30B BF16 on Ascend 950DT with eager execution, TP4 and one greedy sample per question.

| Dataset | Correct / Total | Accuracy |
| --- | ---: | ---: |
| GSM8K | 1,279 / 1,319 | 96.97% |
| GPQA Diamond | 160 / 198 | 80.81% |
| AIME 2026 | 28 / 30 | 93.33% |
| MMLU-Pro | 10,047 / 12,032 | 83.50% |

The evaluation used an offline vLLM generation driver with the checkpoint chat template. GSM8K, GPQA Diamond and MMLU-Pro used low reasoning effort. AIME 2026 used high reasoning effort and a 131,072-token context. Truncated responses and inputs exceeding the evaluation budget count as incorrect.

## 8 Performance Evaluation

Restart the text-only server from Section 5.1. Warm it up with the text prompts in Section 6, then measure short completions
with the [serving benchmark](../../developer_guide/performance_and_debug/performance_benchmark.md).

```bash
# Replace <YOUR_MODEL_PATH> with the directory recorded in Section 3.1.
vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 \
    --model muse-glimmer --tokenizer "<YOUR_MODEL_PATH>" \
    --dataset-name random --random-input-len 512 --random-output-len 128 \
    --num-prompts 32 --max-concurrency 2 --ignore-eos \
    --save-result --result-dir . --result-filename glimmer.json
python - <<'PY'
import json

with open("glimmer.json", encoding="utf-8") as f:
    result = json.load(f)
print("Completed requests:", result["completed"])
print("Generated tokens:", result["total_output_tokens"])
PY
```

Expected summary for a successful run with fixed output length:

```text
Completed requests: 32
Generated tokens: 4096
```

Compare output tokens per second, time to first token and time per output token in the
benchmark report. Keep prompt lengths, concurrency and sampling settings fixed across runs. For multimodal performance measurements, also keep media resolution, duration and frame sampling fixed.

## 9 Performance Tuning

### 9.1 Recommended Configurations

Use these starting points for the eager example. Tune against your own workload.

| Goal | Setting to try | What to check |
| --- | --- | --- |
| Longer prompts | Keep chunked prefill enabled and reserve space for the response. | Check that the prompt and completion together fit within 131,072 tokens. |
| Low latency | Send one request at a time. | Measure time to first token and time per output token. |
| Higher throughput | Start with two concurrent requests and increase client concurrency gradually. | Check throughput, tail latency and available KV cache memory. |

### 9.2 Tuning Guidelines

See [Performance tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md)
and the [Feature Matrix](../../user_guide/support_matrix/feature_matrix.md) before combining features.

## 10 FAQ

See the [public FAQs](../../faqs.md) for general installation and runtime issues.

**Why does the server reject a prompt that fits the checkpoint's advertised context?**

The server enforces `--max-model-len` across the prompt and completion. The 2,048-token
sliding window applies only to local attention layers. Count special tokens and reserve
space for `max_tokens`. The full 1,048,576-token context has not been validated on
Ascend 950DT. Check KV cache capacity and verify longer requests before raising the limit.

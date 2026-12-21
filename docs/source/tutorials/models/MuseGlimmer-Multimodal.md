# Muse Glimmer 1.5 30B Multimodal (Experimental)

## 1 Introduction

Muse Glimmer 1.5 30B combines a dense text decoder with a vision encoder for image and video understanding. This guide validates multimodal chat completions using the upstream vLLM processor on Ascend 950DT. The development branch uses the revision in [`.github/vllm-main-verified.commit`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/vllm-main-verified.commit).

## 2 Supported Features

| Feature | Validated configuration |
| --- | --- |
| Hardware and precision | Ascend 950DT, BF16 |
| Input | Text, image or video |
| Execution | Single-node tensor parallelism, eager |
| Media limit in this example | One image or one video per request |
| Context limit in this example | 8,192 tokens |

## 3 Prerequisites

### 3.1 Model Weight

Download the complete [Hugging Face checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) or [ModelScope checkpoint](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B), including vision weights and processor files. Record the local checkpoint directory and replace `<YOUR_MODEL_PATH>` in the following commands.

## 4 Installation

Use an Ascend 950DT environment and follow the [installation guide](../../getting_started/installation.md). In an activated Python environment with CANN configured, install the development branch and its verified vLLM revision:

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

Verify the available hardware with `npu-smi info`, and check that `vllm --version` exits successfully. Keep both source directories in place for the editable installation.

## 5 Online Service Deployment {: #5-online-service-deployment }

### 5.1 Single-Node Online Deployment

```bash
vllm serve "<YOUR_MODEL_PATH>" \
    --served-model-name glimmer --host 0.0.0.0 --port 8000 \
    --tensor-parallel-size 4 --dtype bfloat16 --enforce-eager \
    --max-model-len 8192 --max-num-seqs 2 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.7 --no-enable-prefix-caching \
    --reasoning-parser muse_glimmer --limit-mm-per-prompt '{"image":1,"video":1}'
```

Use the tensor parallel size appropriate for the available devices. The `--language-model-only` option must be omitted so the vision encoder is loaded. A successful `curl -fsS http://127.0.0.1:8000/health` returns HTTP 200.

## 6 Functional Verification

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
        "model": "glimmer",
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

The regression uses a text request, two distinct solid-color images, and two six-second videos with opposite color order. Stop the server before running the test from the repository root:

```bash
MUSE_GLIMMER_MODEL_PATH="<YOUR_MODEL_PATH>" python -m pytest -q \
    tests/e2e/pull_request/four_card/test_muse_glimmer_multimodal.py
```

All five requests must return the expected answers. These are functional checks of media handling, not dataset-level multimodal accuracy measurements.

## 8 Performance Evaluation

For serving performance, follow the [performance benchmark guide](../../developer_guide/performance_and_debug/performance_benchmark.md). Multimodal latency depends on input resolution, video duration and frame sampling. Compare requests using identical media and generation settings. This guide establishes functional coverage only.

## 9 Performance Tuning

### 9.1 Recommended Configurations

Start with the media limits and context capacity in Section 5. Increase them according to the workload and available memory. Keep the processor settings fixed when comparing tensor parallel configurations.

### 9.2 Tuning Guidelines

See [performance tuning](../../developer_guide/performance_and_debug/optimization_and_tuning.md) for measuring latency and throughput under different workload settings.

## 10 FAQ

**Why does a video consume more prompt tokens than an image?** The processor encodes sampled video frames into visual tokens. Reserve context space for these tokens as well as text and generated tokens.

---
name: vllm-ascend-install-serve
description: "Install and run vLLM Ascend on Huawei Ascend NPUs: verify npu-smi, pull the official quay.io/ascend/vllm-ascend image, start a container with Ascend Docker Runtime, run offline LLM inference, and serve models with vllm serve on port 8000."
---

# vLLM Ascend install and serve

## Overview

Get a working vLLM Ascend runtime on Ascend hardware and confirm offline or online inference. Prefer the official container images; only fall back to pip/source install when the user asks.

Docs:

- Quick start: <https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html>
- Installation: <https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html>
- Support matrix: <https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/>

## Hard constraints

- Target hardware is Ascend NPU (Atlas 800I A2/A3, Atlas 300I Duo, Atlas 200I Pro, 950PR/950DT, and related products listed in the docs). Do not invent CUDA flags or NVIDIA device mounts.
- Container hosts need [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) so `ASCEND_VISIBLE_DEVICES` selects NPUs. Confirm with `docker info --format 'default={{.DefaultRuntime}}'` → `default=ascend`. If the host cannot install the runtime, use the manual device-mapping flags from the installation guide.
- Match a full validated software stack (Python, CANN, TorchNPU, vLLM, vllm-ascend). Do not mix versions across releases; see the [release compatibility matrix](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html#release-compatibility-matrix).
- Default API port is `8000`. Prefer stable tagged images from the README (for example `v0.30.0`) unless the user asks for `nightly-main` or another tag.
- Prefer Ascend-specific configuration via `--additional-config` / `LLM(additional_config=...)`. Do not invent new `VLLM_ASCEND_*` environment variables.

## Playbook

### 1) Host preflight

```bash
npu-smi info
```

Expect listed devices with `Health` = `OK` and no driver init errors. If `npu-smi` is missing or unhealthy, stop and point the user at Ascend HDK/driver install before continuing.

### 2) Pull and start the container (recommended)

Pick the image for the hardware and OS. Examples for Atlas A2 Ubuntu:

```bash
# Prefer a stable tag from the project README / docs for this release line
export IMAGE=quay.io/ascend/vllm-ascend:v0.30.0
# openEuler: append -openeuler (example: v0.30.0-openeuler)
# A3: append -a3 (example: v0.30.0-a3); Atlas 300I Duo / 200I Pro: append -310p
# 950DT / A5: append -a5
# Nightly main for contributors: quay.io/ascend/vllm-ascend:nightly-main (A3: nightly-main-a3)


docker pull "$IMAGE"

export MODEL_CACHE="${HOME}/.cache"
mkdir -p "$MODEL_CACHE"

docker run --rm \
    --name vllm-ascend \
    --shm-size=1g \
    -e ASCEND_VISIBLE_DEVICES=0 \
    -v "$MODEL_CACHE:/root/.cache" \
    -p 8000:8000 \
    -it "$IMAGE" bash
```

If Hugging Face downloads fail inside the container:

```bash
export VLLM_USE_MODELSCOPE=True
pip install "modelscope>=1.18.1,<1.38"
```

Or pass a local model directory instead of a Hub ID.

### 3) Offline inference smoke test

Inside the container, write and run:

```python
from vllm import LLM, SamplingParams

prompts = [
    "Hello, my name is",
    "The future of AI is",
]
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
llm = LLM(model="Qwen/Qwen3-0.6B")
outputs = llm.generate(prompts, sampling_params)
assert len(outputs) == len(prompts)
for output in outputs:
    text = output.outputs[0].text
    assert text.strip()
    print(f"Prompt: {output.prompt!r}, Generated text: {text!r}")
```

```bash
python3 example.py
```

Success signals:

- Logs show the Ascend platform plugin loading (`Platform plugin ascend is activated` / `vllm_ascend:register`).
- Each prompt yields nonempty generated text.

### 4) Online serving smoke test

```bash
vllm serve Qwen/Qwen3-0.6B &
```

Wait for Uvicorn on `http://0.0.0.0:8000`, then:

```bash
curl --fail http://localhost:8000/v1/models

curl --fail http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3-0.6B",
        "prompt": "Beijing is a",
        "max_tokens": 5,
        "temperature": 0
    }'
```

Confirm nonempty `choices[0].text`. Startup alone is not enough.

Stop the background server carefully (confirm PID before kill):

```bash
VLLM_PID=$(pgrep -f "vllm serve")
kill -2 "$VLLM_PID"
```

### 5) Ascend-specific knobs

When the user needs Ascend behavior (graph mode, EPLB, flashcomm1, NZ weights, runtime guard, and so on), use `--additional-config` JSON rather than new env vars. See the `vllm-ascend-additional-config` skill and <https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/additional_config.html>.

Example:

```bash
vllm serve Qwen/Qwen3-8B --additional-config='{"enable_flashcomm1":true}'
```

### 6) Next steps

- Other models: support matrix and model tutorials under the docs site.
- Multi-node / EP / disaggregated prefill: feature tutorials.
- Failures after a green host check: [FAQ](https://docs.vllm.ai/projects/ascend/en/latest/faqs.html).
- New or broken architectures: hand off to `vllm-ascend-model-adapter`.

## Deliverable

Report: image/tag used, hardware path (A2/A3/300I/…), offline and/or online evidence (commands + nonempty completion), and any remaining blockers.

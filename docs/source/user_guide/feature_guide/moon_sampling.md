# Moon sampling on Ascend A2, A3 and A5

## Feature Introduction

Moon filters FP32 logits before the V2 sampler draws a token. On a single
Ascend 910B3 (A2), 910_9382 (A3) or 950PR_9579 (A5), the worker can select Moon automatically
for Top-K requests up to K=128, including requests that also set Top-P.
The device handles ties without waiting for a host decision. This feature is
available in development builds containing the Moon custom operators.
No extra sampling flag or list of batch sizes is required.

### Working Principle

```text
V2 sampler → active batch check → Small, Wide or standard filter → token draw
```

1. The worker checks all active requests together. If every K is between 1 and 31, it selects Small. If every K is between 1 and 128 and at least one exceeds 31, it selects Wide.
2. Moon ranks groups of logits by their maximum scores, then selects tokens from the highest-ranked groups. If the shortlist cannot resolve the cutoff or its ties, the NPU rereads the original row on the same stream.
3. Top-K keeps all scores tied at the cutoff. If Top-P splits a tie, higher token IDs survive first. Moon preserves selected logits and sets masked logits to negative infinity. The V2 sampler draws the token as usual.

For example, requests with K=20 and K=128 run together on Wide. Replacing the second request with standalone Top-P sends both requests to the standard filter. Any disabled K, K above 128 or missing required operator also sends the entire batch to the standard filter.

### Constraints and Limitations

Use one worker on one NPU with colocated prefill and decode, a vocabulary of exactly 248,320 tokens and `FULL_DECODE_ONLY` graphs. The model can run in BF16. The following model and device combinations were verified on revision `2cfc423`:

| Hardware | Model |
| --- | --- |
| A2 (910B3) | Qwen3.5-2B |
| A3 (910_9382) | Qwen3.5-0.8B |

On A5, the V2 route was verified separately with Qwen3.5-2B using the
CANN build from `Dockerfile.a5` at revision `ddb3453`.
Build the wheel with `SOC_VERSION=ascend950pr_9579`.
Other 950 variants, including 950DT, use the standard filter.

The A2 distribution wheel targets `ascend910b1` at build time. The
worker checks the actual chip at startup. Only a 910B3 can use this
route with an A2 wheel. A 910B1, other unvalidated chips and builds
without the device operator keep the stock filter.

The standard filter handles multi-rank execution (including data parallel size greater than 1), eager-only execution, speculative decoding, grammar masks, batch-invariant mode and custom mask values. The worker also uses the standard filter during compilation, TorchScript or FX tracing and active stream capture.

The filter accepts 1–128 rows of FP32 logits, one int32 K per row and optionally one FP32 P per row. All tensors must be contiguous, 32-byte aligned and on the same NPU. Unsupported layouts or missing request metadata trigger fallback. Host and device sampling values must agree. Each row must have a finite maximum and contain no NaNs or positive infinities. Dispatch does not scan device values to check these preconditions.

**Numerical behavior.** Moon targets the FP32 behavior of CANN's `torch_npu.npu_top_k_top_p`, which can differ from exact arithmetic. For example, with K=2 and scores 0 and −200, the smaller probability underflows to zero. Passing an explicit P=1 tensor to the filter still runs the cumulative probability calculation and can remove the second token. Passing no P tensor skips that calculation and keeps both.

If cutoff ties leave more than 4,096 candidates on A2/A3 or 5,120 on 950PR_9579, the Top-P calculation uses CANN's finite padding value (`-1e30`). For extreme logits near or below that value, padding can affect normalization and the number of tokens retained. A softmax over only the real candidates can therefore give a different result.

## Feature Usage

### Environment Preparation

Follow the [installation guide](../../getting_started/installation.md) for a development build with custom operators enabled (`COMPILE_CUSTOM_KERNELS=1`). The development branch targets vLLM `{{ main_vllm_commit }}`, CANN `{{ main_cann_version }}`, PyTorch `{{ main_pytorch_version }}` and torch-npu `{{ main_torch_npu_version }}`. Verify the filter against CANN on your installed stack before comparing results across versions.

### Usage Example

**Step 1.** Make one NPU visible and set `MODEL` to the local Qwen3.5 model directory. Replace the example path with your own.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export MODEL=/path/to/Qwen3.5-2B
```

**Step 2.** Start the local server with the V2 runner. The example captures decode graphs for batch sizes 1, 8 and 64. These sizes do not determine which batches qualify for Moon.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name moon \
    --language-model-only --dtype bfloat16 --max-model-len 256 \
    --max-num-seqs 64 --no-enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,8,64]}'
```

**Step 3.** Once the server is listening on port 8000, run this request in a second terminal with the OpenAI Python client installed.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
response = client.completions.create(
    model="moon",
    prompt="Explain matrix multiplication in one paragraph.",
    temperature=1.0,
    top_p=0.95,
    max_tokens=40,
    extra_body={"top_k": 20},
)
print(response.choices[0].text)
```

The client prints the generated completion. The exact text varies with sampling.

### Verifying the Feature

A successful completion alone does not identify the filter. Stop the server with Ctrl+C, then use the same shell and installed wheel to run the paired generation benchmark. Replace the checkout path and choose a new output file. The second command captures a separate Small kernel trace.

```bash
cd /path/to/vllm-ascend
python benchmarks/benchmark_moon_generation.py --model "$MODEL" --output moon.jsonl
python benchmarks/benchmark_moon.py --batches 64 --profile ./moon-profile
```

The generation benchmark checks operator calls, compares filtered logits with CANN and checks token IDs. A successful run ends `moon.jsonl` with a `summary` record.

To check the active route in an NPU profile, look for `moon_device_scan`,
`moon_device_finish` and either `moon_repair_k` or `moon_repair_p`.
The wide kernels use the names `moon_wide_device_scan`,
`moon_wide_device_finish`, `moon_wide_repair_k` and `moon_wide_repair_p`.
The repair kernel inspects each row and skips rows already completed.
Seeing that kernel in a trace alone does not mean every row needed repair.
For a comparison, use the same model, graph settings, active batch
composition and sampling parameters on both builds. A change to eager
execution also changes model execution time.

## Configuration Parameters

Moon has no separate enable switch. The table lists the effective values required for Moon. The server can inherit sampling defaults from the model's `generation_config.json`. The runner and graph defaults depend on the vLLM build and engine configuration. Set them explicitly as shown above.

| Parameter | Type | Default | Required for Moon | Supported values | Description below |
| --- | --- | --- | --- | --- | --- |
| `VLLM_USE_V2_MODEL_RUNNER` | bool | vLLM | ✓ | `1` | 1 |
| `cudagraph_mode` | str | vLLM | ✓ | `FULL_DECODE_ONLY` | 2 |
| `top_k` | int | — | ✓ | 1–128 | 3 |
| `top_p` | float | `1.0` | — | 0 < P ≤ 1 | 4 |

1. `VLLM_USE_V2_MODEL_RUNNER` selects the V2 runner at startup.
2. `cudagraph_mode` in `--compilation-config` enables full graphs for decode only.
3. `top_k` sets the cutoff rank per request. With no model or request setting, Top-K is disabled and the batch uses the standard filter.
4. `top_p` limits cumulative probability after Top-K and can vary by request. Top-P alone does not enable Moon.

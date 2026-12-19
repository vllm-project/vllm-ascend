# Moon sampling on Ascend A2 and A3

## Feature Introduction

Moon filters FP32 logits before the V2 sampler draws a token. On a single
Ascend 910B3 (A2) or 910_9382 (A3), the worker can select Moon automatically
for Top-K requests up to K=128, including requests that also set Top-P.
The device handles ties without waiting for a host decision. This feature is
available in development builds containing the Moon custom operators.
No extra sampling flag or list of batch sizes is required.

## Feature Usage

The tested configuration uses a build with custom operators,
one worker, a vocabulary of 248,320 tokens and `FULL_DECODE_ONLY` graphs.
The model may run in BF16. The filter receives FP32 logits after the model
has produced them.

The A2 distribution wheel targets `ascend910b1` at build time. The
worker checks the actual chip at startup. Only a 910B3 can use this
route with an A2 wheel. A 910B1, other unvalidated chips and builds
without the device operator keep the stock filter.

Start a local server with a compatible Qwen3.5 model and V2 runner.
Use a single visible NPU and a model directory with a vocabulary of 248,320.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name moon \
    --language-model-only --dtype bfloat16 --max-model-len 256 \
    --max-num-seqs 64 --no-enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,8,64]}'
```

With the OpenAI Python client installed, request a completion.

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

## Configuration Parameters

| Parameter | Effect |
| --- | --- |
| `top_k` | Selects the cutoff rank for each request. |
| `top_p` | Optionally limits the cumulative probability after Top-K. |
| `cudagraph_mode` | Use `FULL_DECODE_ONLY` for the automatic route. |

The worker checks the whole active batch. Each of its 1 to 128 rows must
have a Top-K value from 1 through 128. Top-P can vary by request.

| Active Top-K values | Filter for the entire batch |
| --- | --- |
| All between 1 and 31 | Moon small kernel |
| All between 1 and 128, at least one above 31 | Moon wide kernel |
| Any disabled or above 128 | Standard filter |

For example, requests with K=20 and K=128 run together on the wide
kernel. Replacing the second request with standalone Top-P sends both
requests to the standard filter. A missing wide operator also sends the
whole batch to the standard filter when the batch requires it.

## Fallback and output

Eager execution, speculative decoding, grammar masks, batch-invariant
execution, additional ranks and unsupported devices keep the standard
route. The worker also skips Moon if the operator is unavailable or if
the input metadata or tensor layout is unsuitable.

Top-K includes all scores tied at the cutoff. When Top-P splits a group
of equal scores, the higher token IDs survive first. Moon preserves
selected logits and replaces masked logits with negative infinity. As
with the reference comparison, each input row should have a finite
maximum and no NaNs or positive infinities.

## Verification

A successful completion alone does not identify the filter. From the source
checkout, run the paired generation benchmark with the installed wheel.
It checks operator calls and token IDs before reporting throughput.
The second command captures a separate Small kernel trace.

```bash
python benchmarks/benchmark_moon_generation.py --model "$MODEL" --output moon.jsonl
python benchmarks/benchmark_moon.py --batches 64 --profile ./moon-profile
```

To check the active route in an NPU profile, look for `moon_device_scan`,
`moon_device_finish` and either `moon_repair_k` or `moon_repair_p`.
The wide kernels use the names `moon_wide_device_scan`,
`moon_wide_device_finish`, `moon_wide_repair_k` and `moon_wide_repair_p`.
The repair kernel inspects each row and skips rows already completed.
Seeing that kernel in a trace alone does not mean every row needed repair.
For a comparison, use the same model, graph settings, active batch
composition and sampling parameters on both builds. A change to eager
execution also changes model execution time.

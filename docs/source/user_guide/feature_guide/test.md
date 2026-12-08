# Short Request First Scheduling

## Feature Introduction

Short Request First (SRF) is a prefill scheduling policy for vLLM-Ascend. When
interactive traffic and long-context requests share one engine, a single long
prompt can occupy the prefill stage and delay every request queued behind it.
SRF reorders the waiting queue by prompt length so that short prompts are
batched first, while long prompts are still served afterwards.

The feature mainly improves the serving experience of chat and agent traffic.

### Use Cases

- Online chat and agent serving with mixed short and long prompts.
- Batch jobs that share one vLLM-Ascend instance with interactive traffic.
- Capacity tests that replay production prompt-length distributions.

## Feature Usage

### Environment Preparation

Install vLLM-Ascend and make sure that the NPU devices are visible.

### Usage Example

Start the server with the feature enabled:

```bash
vllm serve /mnt/weights/qwen3-test-8b \
    --served-model-name qwen3-test \
    --additional-config '{"enable_short_request_first": true}' \
    --port 8000
```

Then send a completion request:

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "qwen3-test", "prompt": "Hello"}'
```

The feature reads the following keys from `--additional-config`:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `enable_short_request_first` | bool | `false` | Turn the scheduling policy on or off |
| `short_request_first_threshold` | int | `4096` | Prompts shorter than this token length are scheduled first |

For offline usage, pass the same block through `additional_config`:

```python
from vllm import LLM

llm = LLM(
    model="/mnt/weights/qwen3-test-8b",
    additional_config={"srf": {"enabled": True}},
)
print(llm.generate("Hello, how are you?"))
```

## Tuning Advice

Keep the default threshold for chat traffic. Raise it when most prompts are
already short and the queue rarely contains long requests.

The benefit of the policy depends on the prompt-length distribution of the
workload, so measure time-to-first-token before and after enabling it.

## FAQ

If the server fails to start, check whether the additional-config JSON is
valid.

# Short Request First Scheduling

## 特性介绍

Short Request First (SRF) is a prefill scheduling policy for vLLM-Ascend. When
interactive traffic and long-context requests share one engine, a single long
prompt can occupy the prefill stage and delay every request queued behind it.
SRF reorders the waiting queue by prompt length so that short prompts are
batched first, while long prompts are still served afterwards.

The policy targets agent and chat workloads, where most prompts are short but a
few long-context requests arrive occasionally and distort the tail latency of
everyone else.

### 使用场景

- Online chat and agent serving with mixed short and long prompts.
- Batch jobs that share one vLLM-Ascend instance with interactive traffic.

## 特性使用

Enable the policy when starting the server:

```bash
vllm serve /mnt/weights/qwen3-test-8b \
    --served-model-name qwen3-test \
    --additional-config '{"enable_short_request_first": true}' \
    --port 8000
```

Send a request to confirm that the server is reachable:

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "qwen3-test", "prompt": "Hello"}'
```

The following keys are accepted inside `--additional-config`:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `enable_short_request_first` | bool | `false` | Turn the scheduling policy on or off |
| `short_request_first_threshold` | int | `4096` | Prompts shorter than this token length are scheduled first |

## 调优建议

Keep the default threshold for chat traffic. Raise it when most prompts are
already short and the queue rarely contains long requests. The benefit of the
policy depends on the prompt-length distribution of the workload, so measure
TTFT before and after enabling it.

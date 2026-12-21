# ShortRequestFirst Prefill Scheduling

ShortRequestFirst reduces head-of-line blocking during prefill by letting short prompts run before long prompts. ShortRequestFirst is designed for mixed prompt-length traffic where a few long requests can otherwise delay many short ones.

## When to use it

Enable ShortRequestFirst when:

- request lengths are highly skewed
- short-request TTFT matters more than strict FCFS ordering
- the service uses the FCFS scheduler, with either synchronous or asynchronous scheduling

Keep it disabled if the workload is mostly uniform, or if FCFS ordering is more important than short-request latency.

## Configuration

Add `short_request_first_config` to `scheduler_config`. It is supported by FCFS synchronous and asynchronous scheduling in ordinary deployments, on PD-disaggregated prefill (P) nodes, and in PD-mixed deployments. It does not require `recompute_scheduler_enable`:

```json
{
  "scheduler_config": {
    "short_request_first_config": {
      "enabled": true,
      "threshold": 256,
      "long_max_wait_ms": 2000
    }
  }
}
```

### Fields

- `enabled` (bool, default `false`)
  Turns ShortRequestFirst on or off.
- `threshold` (int, default `256`)
  Requests with `num_prompt_tokens <= threshold` are treated as short requests.
- `short_queue_policy` (string, default `"fcfs"`)
  Set this to `"sjf"` to admit the shortest job first within the short queue. Keep the engine's `--scheduling-policy` set to `fcfs`.
- `long_max_wait_ms` (float, default `0`)
  Maximum time a long request may wait behind short requests before it can be promoted ahead of them.
  `0` disables long-request promotion and keeps strict short-request priority.

## Threshold tuning

If `threshold` is too low, most requests fall into the `long` lane and the split largely stops helping. If it is too high, most requests fall into the `short` lane and the split also stops helping.

In practice, `threshold` should sit near the boundary between the short-request main cluster and the long-request tail. The goal is not to pick a fixed midpoint of all request lengths, and not to move the threshold close to the longest requests.

If you do not yet have a refined traffic model, start with `P70-P85` of prompt length as an engineering baseline and then refine it using the real request-length histogram. For a clear bimodal workload, the threshold usually belongs near the upper edge of the short-request cluster rather than near the longest prompts.

In short: the right threshold is usually the valley between short-request and long-request populations. When detailed distribution modeling is unavailable, `P70-P85` is a practical starting range.

## long_max_wait_ms tuning

`long_max_wait_ms` is a fairness gate, not a throughput-optimization knob. It controls when a long request stops waiting under normal short-first behavior and becomes eligible for aged-long promotion.

Tune `threshold` first. If degradation warnings appear frequently, first suspect that `threshold` is too small for the current traffic mix, then consider increasing `long_max_wait_ms`.

A practical tuning flow is:

- start with `long_max_wait_ms = 0` to establish a strict short-first baseline
- measure the waiting-time distribution of long requests under that baseline
- define `W_normal` as the normal upper tail of long-request waiting, typically `P90` or `P95`
- define `W_slo` as the maximum additional queueing delay that your service can tolerate for long requests
- set `long_max_wait_ms` somewhere inside `[W_normal, W_slo]`

Within that interval, bias the value toward `W_slo` if short-request TTFT matters more, or toward `W_normal` if long-request fairness matters more. If `W_normal` is already close to `W_slo`, the main issue is more likely the threshold choice or overall system capacity than the wait parameter itself.

Do not size `long_max_wait_ms` from average short-request TTFT. It is usually better anchored to the tail of long-request waiting under strict short-first behavior.

In short: `long_max_wait_ms` should be derived from the long-request waiting tail under strict short-first scheduling and bounded by the long-request queueing delay your service can accept. If aged-long promotions happen repeatedly, increase `threshold` first and only then increase `long_max_wait_ms`.

## Scheduling behavior

The waiting queue is split into three lanes:

- `immediate`
  Recovery-style requests such as preempted requests or requests with already computed tokens.
- `short`
  Requests whose prompt length is at or below `threshold`.
- `long`
  Requests whose prompt length is above `threshold`.

Dispatch priority is:

`immediate > aged-long > short > long`

That means:

- immediate requests always win
- short requests run before ordinary long requests
- if the oldest long request waits past `long_max_wait_ms`, it can jump ahead of waiting short requests

With `"short_queue_policy": "sjf"` and a threshold of 256, three waiting prompts of 128, 16 and 64 tokens are admitted in the order 16, 64, 128. A 128-token prompt that is already running keeps its place. The queue captures the token count on each insertion and breaks ties by arrival time. Requests with equal counts and arrival times keep their queue order when the scheduler skips them.

A steady stream of smaller prompts can delay larger prompts in the short queue indefinitely. The `long_max_wait_ms` setting only promotes requests in the long queue.

## Degradation warning

If long requests are promoted ahead of waiting short requests for three consecutive dispatches, vLLM Ascend emits a warning. This indicates the feature is drifting toward long-request priority, usually because the threshold is too small for the current traffic mix.

When this warning appears:

- increase `short_request_first_config.threshold`
- or disable `short_request_first_config.enabled`

ShortRequestFirst also emits an aggregate stats log every 5s so queue behavior is visible without adding extra configuration.

## Scheduler compatibility

ShortRequestFirst changes only the waiting-queue policy. It requires FCFS scheduling and supports both synchronous and asynchronous scheduling, including in combination with profiling-chunk scheduling. It is not supported with batch-job-aware scheduling or on PD-disaggregated D nodes (`kv_role='kv_consumer'`).

The `additional_config.scheduler_config.enable_balance_scheduling` setting keeps its existing behavior: it controls balance scheduling's cross-DP admission logic. ShortRequestFirst is installed independently of whether balance scheduling is enabled, so the balance-disabled path continues to delegate scheduling to vLLM while using the ShortRequestFirst waiting queue.

## Minimal examples

Disable it explicitly:

```bash
vllm serve <model> \
  --additional-config '{"scheduler_config": {"short_request_first_config": {"enabled": false}}}'
```

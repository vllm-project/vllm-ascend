# Bounded Asynchronous Completion with Graph-Buffer Leases

Multi-worker inference can serialize independent work when CPU result handling
shares the replay path or waits for device-wide completion. Copying graph
outputs asynchronously on a separate copy stream only helps when the graph
outputs stay protected until both the device copy and the host consumption have
finished. This page describes the opt-in completion-token contract and the
bounded lease pool that implements its ownership rules.

For the motivation and scope, see
[RFC #28412](https://github.com/vllm-project/vllm-ascend/issues/28412). Related
work to coordinate with: [#24241](https://github.com/vllm-project/vllm-ascend/issues/24241)
(fused pinned-host I/O) and
[#27789](https://github.com/vllm-project/vllm-ascend/issues/27789) (drafter step
completion through KV connector wrappers).

## Completion token and lease contract

A completion token owns three things until it is released:

1. a slot in a bounded pinned host pool;
2. the source graph output that the copy reads;
3. the lease on the graph bank the output lives in.

The lifecycle is:

1. **Acquire** a lease from the bounded pool. If the pool is exhausted, the
   caller gets explicit backpressure (`CompletionPoolExhausted`) instead of
   unbounded pinned memory growth.
2. **Submit** the D2H copy on the copy stream after the replay event, then
   record the copy completion event for that lease.
3. **Consume** the pinned host slot after the copy event completes. Blocking
   waits stay outside the main receive loop.
4. **Release** the lease. Only now may the graph bank be overwritten by the
   next replay.

Two invariants are required:

- **Exactly one release per generation**: a stale or repeated completion must
  not release the lease of a newer generation that reuses the same slot.
- **No release before device + host completion**: the bank lease is released
  only after the copy event completed and the host finished consuming the slot.

## Bounded lease pool

`vllm_ascend/worker/v2/completion.py` provides the ownership building block:

- `BoundedCompletionPool(capacity)` — fixed-capacity slot pool.
- `acquire(bank_id)` — reserves a slot and returns a `CompletionLease` with the
  slot, bank identity and monotonically increasing generation.
- `release(lease)` — releases the slot only when the lease still matches the
  slot's current generation; stale or repeated releases return `False`.
- `occupancy()` and `high_watermark` — aggregate pool occupancy for metrics.

The pool tracks ownership and backpressure only. The caller performs the device
copy and records the completion event. The pool is currently an opt-in building
block and is not wired into the default runner path; integrating it with the
runner result handoff, graph-bank leases and copy-wait metrics is follow-up
work that should keep the existing synchronous path as the default.

## Testing

Unit tests in `tests/ut/worker/v2/test_completion.py` cover capacity and
backpressure, slot reuse across generations, stale/repeated releases, invalid
capacity and concurrent acquires. Device-level copy/reference parity, slow
consumers, saturation and drain/shutdown need real NPU hardware and are expected
with the runner integration.

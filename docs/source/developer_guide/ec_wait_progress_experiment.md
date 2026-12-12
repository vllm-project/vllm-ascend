# Mooncake EC progress during pipeline-result waits

This experimental change builds on the early load acknowledgement in #25417.
Both new switches default to false under `additional_config.scheduler_config`.

| Variant | early_load_ack | wait_progress | wait_preload |
| --- | --- | --- | --- |
| B | true | false | false |
| B+C | true | true | false |
| B+C+D | true | true | true |

Use the full `enable_ec_mooncake_` prefix for each column above.

C drains EC notifications on the EngineCore owner thread while the multiprocess
executor polls ordered model results. It does not call the token scheduler, update
model results out of order, or allocate KV blocks. Polling yields for 1 ms between
checks; upstream arrival throttling still applies.

D admits available loads belonging to live requests and submits at most one
EC-only collective RPC at a time. Each Worker processes it on its existing serial
RPC loop. Receiving ranks attach embeddings without executing a forward; PP1 is a
no-op. Early acknowledgements still require every receiving TP rank. Ordered RPC
metadata remains the fallback and worker failures propagate. This does not
promise that a load can preempt a currently running Worker call.

The EngineCore patch is needed because the current blocking wait has no connector
progress extension point. The intended upstream replacement is an owner-thread
progress callback in that wait. The patch is installed in the engine child;
unconfigured instances delegate to the original method. No model math or kernel
specialization is changed. Scheduling can still change runtime batch shapes, so
JIT behavior must be measured separately.

## Validation protocol

Use the same revision, topology, routing, cache policy and tracing for all three
variants. Warm up independently before taking the formal-before metrics snapshot.
Compare fixed image shapes and text lengths, unique image identifiers, identical
concurrency and output lengths. Record full formal and matched steady-state
windows; report tails separately rather than silently deleting them.

For each request align queue entry, all-image arrival, load RPC submission, each
Worker load start, all-required-rank attachment, READY and first prefill schedule.
Check that segment sums close to the request queue duration and reconcile full
formal means with metrics deltas. Report E-to-first-prefill latency, TTFT, output
throughput and D TPOT as well as the individual optimized intervals. Earlier
AVAILABLE or earlier submission alone is not an end-to-end performance result.

Before a performance claim, validate outputs, abort/retry and buffer lifetime,
small-model/shared-path coverage, and cold versus steady-state JIT compilation.
The feature is scoped by the dedicated Mooncake P path, not model size or whether
E shares a physical device with D. Other executors and multi-host local ACKs need
separate validation.

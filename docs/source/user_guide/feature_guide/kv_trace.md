# KV Trace

KV Trace checks the KV-cache addresses used by Model Runner V2. Enable it when
investigating stale addresses or conflicting access to cache blocks.

## Enable KV Trace

KV Trace is disabled by default. This example logs violations while serving.

```bash
vllm serve Qwen/Qwen3-0.6B \
  --additional-config '{"kv_trace":{"enabled":true}}'
```

Set `action` to `raise` to fail an execution that reports a violation before
returning its result. The default action is `log`. Set `slot` to `false` to
disable write checks while keeping read checks.

## Interpret violations

- Dummy execution checks the native and backend-provided write slots for
  addresses outside padding or the reserved scratch block. Where the metadata
  exposes a paged read range, dummy reads may only use the null block.
- Request execution checks the visible block table and token write slots
  against the scheduler's request-to-block bindings where the native paging
  coordinates can be compared. A write conflicts if another request reads or
  writes the same slot. Shared prefix reads are allowed.

Search the worker log for `kv_trace.violation`. Each message identifies the
execution phase, data-parallel rank, cache group, layer, and failed read or write
check. Request violations include the request ID when known.

These checks use address metadata and do not inspect KV tensor contents. The
normal-request comparison requires a full-history paged cache and matching
request rows. Profiling, opaque address layouts, and request projections
without matching scheduler coordinates are outside this comparison. Enabling
KV Trace can synchronize copies of address metadata to the host.

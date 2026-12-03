# Shared object layout for Ascend Store and pool-backed PD

This experimental format lets ordinary `AscendStoreConnector` and
`LayerwisePoolConnector` share complete prefix objects. The latter lives under
`pd_pool/` and composes the ordinary pool implementation. It does not
inherit Mooncake V2's transport or replace the existing proxy.

## Implementation boundary

| Module | Responsibility |
| --- | --- |
| `kv_pool/ascend_store/shared_layout.py` | Bind registered Ascend tensors to logical Store shards and byte ranges; build compatible object identities |
| `kv_pool/ascend_store/shared_io.py` | Allocate or lease objects, copy selected ranges, publish complete objects, release client leases |
| `kv_pool/ascend_store/shared_transfer.py` | Build ordinary request plans, find recoverable prefixes and consume layer readiness callbacks |
| `kv_pool/ascend_store/pool_scheduler.py` | Existing request/save-range policy, committed checkpoint lifetime and completion events |
| `pd_pool/scheduler.py` | CPD request boundary and handoff metadata, composed with `KVPoolScheduler` |
| `pd_pool/worker.py` | Complete PD receives and PD-only tail/state publication, composed with `KVPoolWorker` |
| `pd_pool/connector.py` | vLLM connector callbacks, HMA loaded-group selection and MRV2 state-copy integration |

The only shared Mooncake extraction is the pure stateful prompt truncation
helper, `mooncake.utils.truncate_stateful_prefill_request`. Existing V2 delegates
to it. No P2P send/receive implementation is copied into the pool.

## Object identity and byte order

`SharedPoolLayout` reuses upstream `HeadMajorStoreLayout` and `MambaStoreLayout`
for logical shard ownership and component ranges. Ascend supplies physical
tensor views, page strides, compression ratios and padding constraints. The
upstream StoreLayout/SSM helper interfaces are runtime prerequisites; an older
wheel without those interfaces is not a supported drop-in deployment.

A full-object key is an existing Ascend `PoolKey` containing:

- model identity and prefix block hash;
- logical Store shard, rather than physical local rank identity;
- a versioned schema fingerprint and `kv` or `state` role;
- the original KV cache group index from `kv_cache_config.kv_cache_groups`.

The schema includes ordered target owners, component/spec semantics, Store TP,
block/hash granularity and explicit `cache_prefix` identifying weights/epoch.
It excludes local addresses, request ID, P/D role and layerwise/bulk mode.
P and D must agree on KV cache group indices, grouping and schema. Group
indices are preserved for full objects, partial objects and request-state
snapshots, and are included in the handoff compatibility check. Upgrade both
peers together; objects previously written with a forced zero group index
are not reused by nonzero groups.

This is a new versioned namespace. It does **not** reinterpret legacy
rank-local pool objects with an incompatible payload order.

For dense HND attention, content is packed logically as owner 0 K/V, owner 1
K/V, and so on, using whole head shards. K/V remain separate local tensors;
plans reference their original addresses without a temporary packed tensor.
Page padding is excluded. NHD-to-HND conversion is not provided.

One-head MLA/indexer uses replicated content: rank zero writes, all ranks read,
and physical TP does not multiply its key space. Actual component widths,
dtypes and compression ratios determine ranges. Empty rope components are
omitted. Set `store_tp_size` to producer TP on both PD engines. Consumer
TP must divide producer TP. Where a GQA head has several physical replicas,
one member writes and every member can read that head's logical shard.
For GDN checkpoints the upstream Mamba layout slices Q, K and V separately
and assigns whole recurrent units. Each D rank restores all its Store shards.
Configure a common block and hash granularity for hybrid models whose
automatically selected page sizes vary with TP. The handoff includes an
identifier derived from the registered schemas. Incompatible receivers report
a request-level load failure before touching any destination pages.

## Ordinary pool lifecycle

```mermaid
flowchart TD
    S[KVPoolScheduler.get_num_new_matched_tokens] --> Q[LookupKeyClient.lookup]
    Q --> W[LookupKeyServer: SharedPoolTransfer.lookup]
    W --> H[Common recoverable boundary across target groups]
    H --> A[KVPoolScheduler.update_state_after_alloc]
    A --> M[KVPoolScheduler.build_connector_meta: ReqMeta]
    M --> P[SharedPoolTransfer.prepare_step / _plans]
    P --> L[SharedPoolLayout.objects]
    L --> I[MemcacheStoreLayoutIO.begin]
    I --> C[copy: all ranges or ready owner ranges]
    C --> F[finish: publish complete writes and release leases]
```

Ordinary lookup requires contiguous attention content and the recurrent
checkpoint at the same logical boundary. It does not require every historical
state checkpoint. Reads restore the final checkpoint rather than replaying
historical state pages. Circular request-lifetime buffers are excluded from
ordinary prefix lookup and are reconstructed through the aligned replay path.

`store_tp_size` opts ordinary pooling into this format. Outside that opt-in,
the existing path remains selected. Ordinary saving publishes complete blocks
only; it never writes or searches for a partial tail. `save_decode_cache`
allows committed decode blocks to become prefixes reusable by a P instance.
Save ranges must remain within accepted **and already computed** tokens.

Layerwise mode changes copy timing, not key or payload format. Reads and writes
in either mode can interoperate. Before publishing, every planned component
must have been copied. `MemcacheStoreLayoutIO` uses existing backend wrappers
for readability, allocation, add/remove lease, key information and write finish,
and the native `store.batch_copy` operation for data movement.

Client-local reference counts retain a shared lease while multiple requests use
the same object. Failed lease acquisition is distinguished from a successfully
acquired lease needing cleanup. After transfers drain, returned lease-release failures are logged without failing
the completed transfer; backend TTL reclaims any remaining leases. Local cleanup
records are cleared so a stale retry cannot release a later session's lease.
Allocation, copy and publication failures still fail the operation.
These local counters do not prove the native backend's internal lease state.

## PD handoff

`PoolPDScheduler` handles CPD flags, while ordinary scheduling still owns full
blocks. P may save ready layers; D restores its complete receive plan before
continuing model execution. The existing proxy forwards `kv_transfer_params`.
It does not compute keys, transmit addresses or need a new endpoint protocol.

For stateful models, P computes through prompt token N-1 and D recomputes the
last prompt token. Ordinary full blocks use the same schema and hashes as
prefix pooling. PD alone writes compact partial attention objects and exact
recurrent/circular state snapshots. Tail keys include the full prompt identity,
valid boundary and a distinct namespace; hashing only trailing tokens is unsafe.
The prompt identity includes prefix-cache salt and extra-key semantics.

P publishes its final handoff only after save completion. The forwarded fields
are protocol version, original prompt length, CPD direction flags and, when
needed, speculative-token count for compatibility checking. D reconstructs
object keys from its request and matching schema. No raw key list is forwarded.
PD objects are not actively deleted after handoff; normal pool eviction applies.

## Worker ownership and completion

Scheduler-side grouped specs can lose per-owner draft information. After cache
registration, the worker supplies a versioned group manifest through the
existing lookup RPC: target groups, ordinary-prefix groups and stateful status.
PD uses this authoritative description for loaded-group selection. This RPC
is between local scheduler and worker, not a proxy wire-format extension.

The connector forwards pool completion events through
`build_connector_worker_meta`, `update_connector_output` and
`has_pending_push_work`. This releases pinned committed Mamba checkpoints,
including after cancellation. Speculative scratch blocks must not be pinned.

## Guardrails and follow-up work

Current runtime requires MemCache with synchronous reads, MRV2 eager, PP=PCP=DCP=1,
explicit compatible schema/weight namespaces and supported cache specs.
Shared layer-buffer reuse, KV events, host-resident groups and dense NHD are
not enabled by this change. Address-level TP tests are not heterogeneous
full-model acceptance. Stateful runtime currently rejects unequal Store TP.

PD receive failure is reported through request-level `failed_recving` together
with completion, rather than ambiguous hybrid block IDs. The existing Ascend
guard against hybrid `kv_load_failure_policy=recompute` remains intact.
Ordinary synchronous lookup-to-lease eviction races do not yet have equivalent
request-level failure isolation. Concurrent writer/eviction semantics, native
in-flight lease guarantees and performance need further production validation.

See [Flash integration and validation](glm53flash_pool_stage1.md) for the
validated model configuration and explicit limitations.

### MemCache publication and soft-pin PD handoff

This checkout temporarily mocks both backend soft-pin methods with per-key
success returns, without accessing the native soft-pin API. Handoff eviction
protection is disabled; accuracy validation requires enough pool capacity to
avoid eviction. The lifecycle below describes the native integration to
restore when the API is generally available. Ordinary read/write operations
and their native leases remain active.

`batch_alloc` owns a write lease; `batch_write_finish(WRITE_OK)` consumes
it and publishes the object. An incomplete write remains unpublished and
expires by native TTL. Ordinary layerwise prefix transfers retain their
existing Store sessions.

After publication, P calls `soft_pin_add` for full blocks, attention tails
and recurrent state. Each logical consumer share receives one reference,
including replicated objects. The producer scheduler still waits for every
local TP rank to report publication and pin success before returning the
handoff. It keeps no handoff read leases, hold list, or cleanup thread.

D uses the existing backend `get`, which calls SDK `batch_get_into_layers`
with complete object buffers in serialized byte order. The SDK acquires and
finishes its internal read operations and checks copy results; the framework
does not call `batch_add_lease` or `batch_remove_lease` for this receive.
Only after every read succeeds does D call `soft_pin_dec`. It releases the
complete handoff key set, including objects satisfied by a local cache hit.
There is no D-to-P release notification. Cancelling an in-flight receive still
waits for the native copy to return before releasing destination blocks.

`handoff_ttl_s` defaults to 600 seconds and accepts 5 to 3600. P bounds response
delivery with its monotonic dispatch deadline and supplies a conservative wall
clock deadline for D cleanup. Native pins use a 30-second allowance. Failed
reads and abandoned handoffs leave cleanup to native TTL. Soft pin is an
eviction preference, not a residency guarantee: missing keys fail the receive.

A handoff ID deduplicates decrements within one D replica. Dispatch each handoff
to only one D replica; cross-replica retries are not supported. P and D clocks
must be synchronized for the cleanup deadline. A late handoff may still read
resident objects, but never decrements a possibly recreated pin. Ambiguous
unpin errors are logged without retrying a reference decrement.

Upgrade P and D together. `ascend_shared_softpin_v1` and
`ascend_shared_mtp_softpin_v2` distinguish this c24cc1f-based protocol from older
lease handoffs and the earlier d505 soft-pin MTP key format. Restoring native
protection requires the MemCache soft-pin API from PR 779, previously tested at commit
`0a9df9365caacd6b6d6135709c7ea6f8ac3b5b4a`. Native checks cover duplicate-key
reference counts, TTL, missing keys, and byte-exact keyed reads into scattered
NPU buffers with different vector counts.

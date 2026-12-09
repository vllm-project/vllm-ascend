# Pool-backed PD connector

**Experimental, opt-in.** Select `LayerwisePoolConnector` in
`--kv-transfer-config` to run pool-backed PD. To share full blocks with an
ordinary `AscendStoreConnector`, explicitly set `store_tp_size` and a matching
`cache_prefix` on that connector. Existing native pool and Mooncake deployments
can keep their current configuration.

The MemCache soft-pin calls are currently stubs. A handoff can lose its cached
objects under eviction pressure. Use this feature for evaluation with enough
pool capacity to retain objects until the consumer loads them. Each D worker
currently retains completed handoff IDs for its process lifetime.

## Scope

Implement the public `LayerwisePoolConnector` here. Support both bulk and
layerwise execution with the same object format and request lifecycle.
The phase-one target is GLM-5.3-Flash BF16 with its actual MLA/indexer,
KDA recurrent state and circular indexer-tail layout. Do not change model
structure, forward computation or the speculative algorithm to fit the connector.

Reference `../kv_p2p/mooncake/` for the separation of vLLM connector callbacks,
scheduler-side request ownership, worker-side execution and serializable
metadata. Use pool-backed transport by composition, without inheriting an
entire Mooncake or AscendStore connector or copying their transport code.

## Files

Create implementation files as their functionality is added, rather than
checking in empty classes or speculative extension points.

| File | Responsibility |
| --- | --- |
| `connector.py` | `LayerwisePoolConnector`: bridge vLLM callbacks to the scheduler/worker; registration remains in the existing KV-transfer registry |
| `scheduler.py` | `PoolPDScheduler`: compose `KVPoolScheduler`; interpret CPD flags and track final prompt publication |
| `worker.py` | `PoolPDWorker`: compose `KVPoolWorker`/`SharedPoolTransfer`; execute full-block and tail reads, handle layer readiness and report receive completion/failure |
| `metadata.py` | Versioned PD handoff descriptors and scheduler-to-worker/worker-to-scheduler records; no duplicate pool key or tensor-layout definitions |

Do not introduce `base_scheduler.py`, `base_worker.py` or separate push/pull
implementations until there are actual implementations requiring that split.
Bulk/layerwise are execution modes, not separate connector hierarchies.

## Dependency and ownership boundary

```text
vLLM connector callbacks
    -> pd_pool/connector.py
        -> pd_pool/scheduler.py  (request lifecycle)
        -> pd_pool/worker.py     (device-side orchestration)
            -> kv_pool/ascend_store/shared_layout.py
            -> kv_pool/ascend_store/shared_io.py
            -> existing MemcacheBackend

AscendStoreConnector / ordinary pool worker
    -> the same common pool layout and I/O
```

- The common pool owns content keys, schema compatibility, component ranges,
  TP shard/replica rules, allocation, copy and publication.
- PD owns CPD request semantics, handoff readiness and receive completion.
- Keep pool modules independent of `pd_pool` request types and proxy semantics.
- PD constructs a real `KVPoolWorker` for common backend setup, actual-cache
  registration and prefix lookup, then composes its `SharedPoolTransfer`.
  It neither subclasses a connector nor imitates a fake pool worker. Ordinary
  full-block scheduling stays in `KVPoolScheduler`; PD-specific tails and
  request completions stay here. Layout and native I/O contain no CPD flags.
- Call existing public Mooncake helpers when their contracts fit. If a useful
  helper is coupled to P2P state, extract only the required pure calculation
  within KV-transfer code, preserving V2 behavior and adding regression coverage.
- No model-name conditionals in generic I/O. Select component behavior from
  actual cache specs, registered tensors, ownership and readiness contracts.

## Full blocks and PD tails

Full blocks use identical keys and payloads across ordinary pooling and PD.
Ordinary pooling neither writes nor searches for incomplete tails.

PD alone stores immutable partial objects identified by model/schema, the
prefix-content hash through the valid tail, valid token length, logical shard
and an explicit partial-object discriminator. Both sides reconstruct the key;
do not add proxy metadata merely to pass key lists or addresses.

Reuse common component range planning and native I/O for full and partial
objects. The ordinary scheduler still admits only full-block prefix hits.
PD supplies the exact valid transfer range, including the tail.
The async D allocation covers only the first `prompt_length - 1` tokens.
When the last prompt token alone starts a new block, D skips that one-token
tail object: its block is allocated later for local recomputation. Larger
tails are restored into the allocated tail block before D resumes.

The current experimental backend mocks `soft_pin_add` and `soft_pin_dec`:
both immediately return per-key success without calling the native API.
There is no handoff eviction protection. Run with enough pool capacity to
avoid eviction; the soft-pin lifecycle below describes the intended native
integration, not protection supplied by this mock.

Do not delete tails after a request completes. Let the pool's normal eviction
policy reclaim them. P soft-pins published objects; D reads complete objects
by key through the SDK, then unpins its share, including local cache hits.
The SDK owns read protection during these copies. D sends no release message
to P. Receive completion remains necessary before D uses the restored cache;
it does not trigger tail deletion. See the shared pool design for the finite
TTL, single-consumer-replica dispatch and synchronized-clock requirements.

## Proxy and MTP

Reuse the existing CPD proxy flow and `kv_transfer_params` envelope. If the
actual producer-computed boundary cannot be derived by D, describe that range
through the existing transfer contract where possible. Do not make the proxy
understand layouts, TP rank mapping, MTP configuration or physical block IDs.

Reuse existing MTP execution and V2 target/draft behavior. P and D must use
the same speculative token count. P publishes the computed MTP history and D
restores it before the first forward. D then generates subsequent proposals
locally. The MTP handoff protocol distinguishes this payload from the earlier
target-only payload.
D full-block publication must stay within accepted tokens with materialized
KV; reuse existing committed-hash/save-range logic. Do not implement a new
speculative algorithm or Flash recurrent-state recovery here.

## Initial acceptance

1. GLM-5.3-Flash BF16 MLA, indexer, KDA and circular tail components, equal
   TP8, MRV2 eager, PP=PCP=DCP=1; full recovery checkpoints and PD tails.
2. Original proxy end-to-end; ordinary pool writes read by PD and PD writes
   read by ordinary pooling, including D full-block writeback reused by P.
3. Matching MTP configuration, accepted/rejected-token writeback, the four
   bulk/layerwise combinations and cancellation/concurrency/preemption.
4. Divisible P TP ≥ D TP with P TP carried in each request's handoff. One D
   replica must handle requests from different compatible P TP sizes without
   restarting. Match block and hash granularity. PCP/DCP and additional
   quantized KV formats have separate validation requirements.

Test the facade and lifecycle separately from component byte recovery. Include
incomplete publication, receive failure, repeated requests and concurrent
readers. Model acceptance requires native MemCache/NPU and output/computation
evidence, not only CPU address tests or an HTTP 200.

Production changes stay inside PD/pooling and necessary KV-transfer
registration. Any model, runner, attention, core scheduler/allocator, global
patch or upstream change requires a concrete blocker and a separately explained
minimal fix. Corresponding tests and documentation use their normal directories.

## Current request flow

```mermaid
flowchart TD
    Proxy[Existing CPD proxy: do_remote_decode] --> PS[PoolPDScheduler.build_connector_meta]
    PS --> Full[KVPoolScheduler: committed full blocks each prefill chunk]
    PS --> Tail[Final prompt step: content digest and valid tail length]
    Full --> PW[PoolPDWorker.prepare / save_layer / finish]
    Tail --> PW
    PW --> Pool[SharedPoolLayout + MemcacheStoreLayoutIO]
    Pool --> Done[wait_for_save completes publication]
    Done --> Pin[P soft_pin_add for every consumer share]
    Pin --> Reply[request_finished: protocol version and prompt length]
    Reply --> Forward[Existing proxy forwards kv_transfer_params unchanged]
    Forward --> DS[PoolPDScheduler: prompt length minus one external tokens]
    DS --> DW[Queue whole-request read on each D rank]
    DW --> Unpin[SDK keyed read succeeds, then D soft_pin_dec]
    Unpin --> Result{All ranks completed?}
    Result -->|pending| Wait[Keep destination blocks pinned while older requests decode]
    Wait --> Result
    Result -->|yes| Decode[D recomputes final prompt token, then decodes]
    Result -->|error after draining| Fail[Request-level failed_recving and finished_recving]
    Decode --> Writeback[Existing save_decode_cache: committed full blocks]
    Writeback --> Pool
```

The response envelope contains `do_remote_prefill`, `do_remote_decode`,
`pool_pd_protocol`, `remote_num_prompt_tokens`, `pool_pd_handoff_id`,
`pool_pd_store_tp`, `pool_pd_schema`,
and, for stateful or speculative
handoffs, `pool_pd_mtp_tokens`. The last field checks the configured draft
width. The envelope contains no object keys,
physical block addresses or producer ranks. Full hashes are the
request's committed prefix hashes. `prompt_digest` uses upstream extra-hash
identity (salt, LoRA, multimodal content and embeddings) plus the entire prompt;
the common layout adds schema, logical shard and valid tail length.

Both connectors require `backend=memcache` and an explicit shared `cache_prefix`.
`LayerwisePoolConnector` defaults `store_tp_size` to its own TP. P normally uses `kv_producer`; D uses
`kv_consumer` and may set `save_decode_cache=true`. Both use MRV2 with PP=PCP=DCP=1. P uses layerwise callbacks in eager mode
when `use_layerwise` is enabled. D supports FULL_DECODE_ONLY. Each consumer
rank uses one background thread for PD reads. The scheduler admits the new
request after every rank finishes, including its target, draft and state
copies. A cancelled request retains its destination until any running copy
returns. Set `background_pd_receive=false` to run PD reads on the step thread.
Decode cache writes still complete through the step's normal save path. The ordinary pool
prefix path still supports either read timing.

D does not need P's TP in its launch configuration. P returns its Store TP
in `kv_transfer_params.pool_pd_store_tp`; the proxy forwards the complete
envelope unchanged. D selects the corresponding layout per request, validates
`pool_pd_schema` against that layout before reading or releasing references,
and uses the same topology for decode writeback. Layouts for different producer
TP sizes coexist without changing the ordinary pool's configured lookup layout.
P TP must still be a positive multiple of D TP; PP=PCP=DCP=1 remains required.
An explicit P `store_tp_size` must equal P TP. An explicit D `store_tp_size`
only selects its ordinary pool layout, not the topology of incoming handoffs.
For ordinary `AscendStoreConnector` interoperability, continue to configure
`store_tp_size` to match the objects to be looked up. Legacy handoffs without
`pool_pd_store_tp` are interpreted as same-TP transfers.

Producer tail-allocation and handoff soft-pin failures propagate as worker
exceptions after cleanup. They are not converted into per-request handoff
errors, and the connector does not install a custom Core scheduler.

PD read failures are reported per request, without hybrid block-ID rollback.
The existing Ascend platform rejects hybrid `kv_load_failure_policy=recompute`;
this connector does not remove that guard. Ordinary synchronous pool reads
still have an open lookup-to-lease eviction failure-isolation gap. Successful interoperability does not prove that gap closed.

The upstream dependency must include StoreLayout from vLLM PR #54307 and
the corresponding cache-spec/state-splitting interfaces, including `is_draft`.
An image with a newer Ascend package may still contain an older vLLM checkout.
Check the actual imported source and dependencies; copying only `layout.py`
into an older upstream installation does not establish compatibility.

Target objects retain their original layout. MTP layers and their auxiliary
indexer layers use separate draft objects. A reusable draft block is keyed by
the current full-block hash and the subsequent input actually consumed by the
drafter (one token for GLM-5.3-Flash). Changes later in the next block permit
reuse. At the end of the published prompt, a block without enough lookahead
uses the prompt digest and block end for the handoff. Deploy the MTP v2
protocol on both endpoints together. Object keys include the KV cache group ID. P and D must agree on group
indices and layouts. The scheduler manifest includes groups restored by the active
connector.

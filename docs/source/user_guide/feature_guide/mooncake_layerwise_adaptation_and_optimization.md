# Mooncake Layerwise KV Cache Pooling

This document introduces Mooncake layerwise KV cache pooling, which transfers KV caches between Ascend NPUs and a shared Mooncake Store one layer at a time to reuse cached prefixes across requests and vLLM instances. It is intended for deployments with long shared prefixes or multiple serving instances sharing one Mooncake Store.

## Feature Introduction

Mooncake layerwise KV cache pooling transfers KV caches between Ascend NPUs and
a shared Mooncake Store one layer at a time. It uses `AscendStoreConnector` with
`backend="mooncake"` and `use_layerwise=true` to reuse cached prefixes across
requests and vLLM instances.

Layerwise transfer allows KV loading and saving to overlap attention computation.
It also stores the layers of a cache block in one remote object, reducing
metadata overhead compared with creating a separate object for every layer.

For Mooncake service deployment and general pool configuration, see
[KV Cache Pool (Ascend Store)](kv_cache_pool_ascend_store.md). For models with
multiple cache groups, see [Mooncake Layerwise Hybrid Attention](mooncake_hybrid_attention.md).

### Usage Scenarios

- Repeated requests with long shared prefixes, such as system prompts or document contexts.
- Multiple serving instances that share prefixes through the same Mooncake Store.
- Prefill workloads where KV transfer can overlap per-layer attention computation.

### Constraints and Limitations

For the cross-backend contract, see the [single authoritative five-dimension binary support matrix](kv_cache_pool_ascend_store.md#layerwise-support-matrix). The Mooncake-specific notes below supplement that matrix rather than replacing it.

| Category | Constraint |
| --- | --- |
| Software | Requires a Mooncake NPU client with session and range transfer APIs; use Mooncake 0.3.14 or later. Required interfaces are checked at startup. |
| Deployment | Use the corresponding producer/consumer role on each P/D node. Decode pool reads and writes are controlled separately by `enable_lookup` and `save_decode_cache`. Lookup defaults to enabled on Prefill and disabled on Decode. |
| Parallelism | Instances sharing layerwise objects must use matching TP, PP, PCP, and DCP sizes and the same PP layer partition. Models with `use_mla=True` support stacked PCP and DCP with matching KV interleave sizes. |
| PP | Uneven layer partitions are supported, but each stage must own layers in every cache group. Empty stage-local cache groups are not supported. |
| Cache layout | Readers and writers must agree on model weights, cache format, block sizes, and transfer mode. Use separate pool namespaces for incompatible configurations. |
| Buffer reuse | Mooncake layerwise transfer does not enable cross-layer reuse of NPU cache buffers. |
| KVPP | Experimental for non-hybrid MLA/SFA models with `load_async=false`. See [KVPP](kvpp.md) for its support scope. |

Hybrid models have additional cache-state and execution-mode requirements in the
[hybrid attention guide](mooncake_hybrid_attention.md#constraints-and-limitations).

## How It Works

### Block Storage and Layerwise Transfer

For each cache block and storing rank, Mooncake keeps one object containing the
cache entries of all layers owned by that rank and pipeline stage:

```text
Remote object for one cache block
├── Layer 0: cache entries
├── Layer 1: cache entries
└── Layer 2: cache entries
```

Saving a layer writes only its byte ranges into this object. Loading a layer
reads those ranges into the local NPU cache before the layer consumes them.
Offsets follow the actual cache layout, including multiple entries in one
physical layer and entries with different sizes.

For a single cache group and pipeline stage, `B` blocks, `L` layers, and `R`
storing ranks require approximately `B × R` objects, compared with `B × L × R`
objects in a per-layer object layout. This reduces metadata and lookup work,
the total KV payload remains the same.

### Computation and Transfer Overlap

The connector prefetches future layers while the current layer computes
attention. `layerwise_prefetch_layers` controls how far ahead loads are submitted.
The current layer waits for its own load to finish before using restored KV.
Saves start after the corresponding cache updates are ready.

Transfers run asynchronously, with device events protecting cache access and
queue backpressure limiting outstanding work. Transfer may continue into later
computation or communication. The amount of overlap depends on attention time,
cache size, and available bandwidth.

### Complete Snapshots and Prefix Reuse

A remote object becomes reusable only after all of its layer ranges have been
written and committed. A prefix hit requires readable objects from every
required storing rank and pipeline stage. Partially written objects are not
reported as reusable cache.

During chunked prefill, later chunks can restore the committed prefix layer by
layer. Read sessions keep shared objects available while they are in use and
are released when the reads finish. Failed writes are revoked so that later
requests cannot consume an incomplete snapshot.

## Usage

### Prepare Mooncake

Install the Mooncake NPU client, start `mooncake_master`, and configure the
Ascend network and `mooncake.json` following the **Mooncake Backend** section of
[KV Cache Pool (Ascend Store)](kv_cache_pool_ascend_store.md). Select a client
version that meets the layerwise requirement above rather than the older
non-layerwise installation example.

Set the configuration path and use the same hash seed on all sharing instances:

```bash
export MOONCAKE_CONFIG_PATH=/path/to/mooncake.json
export PYTHONHASHSEED=0
```

Sharing instances must connect to the same Store and tenant, with compatible
model and cache configurations. For independently launched services on the same
host, assign distinct `lookup_rpc_port` identifiers and HTTP ports.

### Configure Prefill and Decode Nodes

Follow the **PD Disaggregation Scenario** in the
[Mooncake deployment guide](kv_cache_pool_ascend_store.md#scenario-1-mooncake-backend)
for node startup, P/D transfer, and proxy configuration. Configure the
`AscendStoreConnector` on each node as follows:

**Prefill (P) node:**

```json
{
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
        "lookup_rpc_port": "0",
        "backend": "mooncake",
        "use_layerwise": true,
        "layerwise_prefetch_layers": 1
    }
}
```

**Decode (D) node:**

```json
{
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_consumer",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
        "lookup_rpc_port": "0",
        "backend": "mooncake",
        "use_layerwise": true,
        "layerwise_prefetch_layers": 1
    }
}
```

These examples show the Store connector configuration. In the deployment
guide's `MultiConnector`, update the `AscendStoreConnector` entry and set
`kv_load_failure_policy` on the top-level `kv-transfer-config`.

The Prefill node saves and reuses prefixes through the pool. Decode pool reads
and writes are disabled by default; P/D KV transfer is handled by the other
connector in `MultiConnector`. To enable Decode pool loading, add
`"enable_lookup": true` to its `kv_connector_extra_config`. Setting
`use_layerwise=true` alone does not enable consumer pool access.

The `recompute` policy above applies to non-hybrid models. For hybrid models,
use `fail` as shown in the [hybrid attention guide](mooncake_hybrid_attention.md#usage).
Select model, parallelism, token-budget, and execution-mode options according
to the corresponding model deployment guide.

### Decode Context Parallelism (DCP)

Mooncake block-key layerwise pooling supports standalone DCP
(`prefill_context_parallel_size=1`, `decode_context_parallel_size>1`) with the
same TP/PP/DCP topology and PP layer partition on both sides. See the
[Context Parallel Guide](context_parallel.md#dcp-usage) for the
topology constraints. Keys append `@dcp_size:N@dcp_rank:R`; DCP=1 keys are
unchanged. A block is a hit only after every PP stage and DCP rank committed it.

Stacked PCP and DCP require a model with `use_mla=True`, including sparse MLA
models that use SFA. With `DCP = PCP`, one TP replica writes each shard. With
`DCP = PCP × TP`, each rank writes the shard it owns. The
layout namespace includes the topology and KV interleave size. See
[Combining PCP and DCP](context_parallel.md#combining-pcp-and-dcp).

Every cache group must be DCP-sharded. Sliding-window, recurrent/align-state
and circular-buffer groups require DCP to be disabled. The smallest cacheable
block size must divide all others. Leave `--prefix-match-unit` unset with DCP.
GQA/MQA models do not support DCP.

Instances reading the same layerwise objects must match the writer's topology
and PP partition. For P/D deployments sharing Store objects, set the peer's
`prefill_dcp_size` / `decode_dcp_size` and `prefill_pcp_size` /
`decode_pcp_size` in the Store connector configuration. When only Prefill
uses the layerwise pool, a separate P/D connector handles transfer to Decode.

### Use Cached Prefixes

Send inference requests through the normal OpenAI-compatible API:

```bash
curl 'http://<proxy-host>:<proxy-port>/v1/completions' \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<served-model-name>",
    "prompt": "Explain how KV cache reuse reduces repeated prefill computation.",
    "max_tokens": 64,
    "temperature": 0
  }'
```

The response contains generated text in `choices`. To reuse the pool, submit
requests with the same tokenized prefix long enough to cover complete cache
blocks. The first request populates the Store; later requests can load committed
blocks and compute the remaining tokens. A final partial block is recomputed.

To check cross-instance reuse, send a long shared prefix to one instance, wait
for its request to finish, then send it to another instance connected to the same
pool. Check external prefix-cache hits in the serving metrics or logs. Requests
repeated on one instance may instead hit its local prefix cache.

## Configuration Parameters

Set these options in the `AscendStoreConnector`'s `kv_connector_extra_config`.
When using `MultiConnector`, place them under the Store connector entry.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `backend` | string | `"mooncake"` | Selects the Mooncake Store backend. |
| `use_layerwise` | bool | `false` | Set to `true` to enable layerwise save and load. |
| `load_async` | bool | `false` | Keep `false` for layerwise loading. Future-layer prefetch is managed by the layerwise transfer pipeline. |
| `layerwise_prefetch_layers` | int / string | `1` | Positive asynchronous prefetch distance in layers. Accepts only a positive `int` (excluding `bool`) or a trimmed string of ASCII decimal digits representing a positive integer. Booleans, floats, non-positive values, empty strings, signs, exponents, underscores, and non-ASCII digits are rejected. Larger values submit loads earlier without changing NPU KV cache block allocation. |
| `prefill_pcp_size` | Positive int | Local PCP size | Producer PCP size for the consumer's Store topology check. |
| `decode_pcp_size` | Positive int | Local PCP size | Consumer PCP size for the producer's Store topology check. |
| `prefill_dcp_size` | Positive int | Local DCP size | Producer DCP size for the consumer's Store topology check. |
| `decode_dcp_size` | Positive int | Local DCP size | Consumer DCP size for the producer's Store topology check. |

Mooncake layerwise range transfers submit all active keys and their complete
segments in one call per cache group. Remove `layerwise_max_transfer_blocks`
and `layerwise_max_transfer_bytes` from `kv_connector_extra_config` when
upgrading. These settings are now ignored.

For roles, placement, tenancy, and other pool options, see
[Ascend Store configuration](kv_cache_pool_ascend_store.md#kv-transfer-config-common-parameters).

## Tuning Suggestions

- Start with the default prefetch distance of `1`. Increase it if layers wait
  for remote loads; reduce it if early transfers contend with other communication.
- Evaluate time to first token and throughput with representative prompt lengths
  and prefix hit rates. Benefits depend on how much transfer the attention
  computation can hide and on contention with HCCL or expert-parallel traffic.

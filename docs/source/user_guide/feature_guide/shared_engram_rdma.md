# Shared host Engram over HIXL

This opt-in DeepSeek V4.1 backend keeps one immutable Engram table in an external owner process. Independent prefill and decode instances retrieve selected quantized rows over HIXL instead of loading a complete host table per instance. This backend supports INT8 codes with E8M0 or FP32 scales, and FP8 E4M3 codes with E8M0 scales.

## Data path

```text
Consumer NPU hashes, gathered across the existing Engram group
  -> one CPU copy of both layers' local head IDs
  -> TCP request containing IDs
Owner ordinary DRAM table
  -> CPU gather into a registered, pinned host buffer for this reader
  -> HIXL READ into the consumer's bounded HBM buffer
  -> NPU dequantization into BF16 rows
  -> existing TP/DP row exchange and graph-input preparation
  -> existing model execution
```

This is explicit selected-row transfer. The NPU does not dereference a remote DRAM pointer. The owner does not stage the entire table into HBM. TP/DP collectives, selected-row HBM storage and graph-input copies remain. Engram lookup runs before decode graph replay; the decoder graph mode does not need to be disabled. KVPool storage and Mooncake P/D KV transfer retain their existing connectors.

On 910B, the standalone owner (`--backend a2`) and reader use device RoCE by default for both DeepSeek Engram and Qwen PLE, including within the same pod. HCCS can reject the reader's HBM suballocation during registration and cannot read the owner's pinned host stage on this path. Configure device RoCE on both sides. You can keep `--listen-port` without a resource file. Explicit `--local-comm-res` (owner) or `local_comm_res` (reader) takes precedence on that endpoint.

On 950DT/950PR configure HIXL device UB/URMA endpoints. HIXL selects the transport from the communication resources. 950DT/950PR small-table FP8 lookup has been exercised across two nodes. Full-model and multi-reader qualification remain separate.

On 950DT/950PR, provide a device UB endpoint JSON with owner `--local-comm-res` and consumer `local_comm_res`. For multiple devices, the path may contain `{physical}`, replaced with the process physical device ID. Each process needs resources generated for its own device. Set owner `--fabric ub` to bypass the 910B RoCE-specific alternate-device workaround; the endpoint resources must still specify device UB.

The two-layer hash copy happens before either layer enqueues its TP exchange. This removes the second ID copy's dependency on the first layer's queued exchange. Each HIXL read still waits for the previous use of its shared local buffer before reuse.

When the owner advertises batch lookup and both layers' selected rows fit within `capacity`, one request packs both layers and one HIXL READ fetches them. Each layer is then dequantized into its own local BF16 result before the existing exchanges. This keeps the registered receive buffer unchanged, with bounded simultaneous per-layer results. Larger batches, older owners and the direct single-rank graph-buffer path retain per-layer lookup. No new collective or decoder graph requirement is introduced.

## Build and start

Consumers can use the unified input
`--additional-config '{"engram_config":{"cpu_offload":true,"standalone_pool":{"endpoints":["OWNER_IP:29500"]}}}'`.
The installed device selects A2/A5 automatically; owner launch commands remain
unchanged. See [Engram configuration](../configuration/additional_config.md#engram_config).

The native adapter uses the installed CANN HIXL headers and library rather than the HIXL Python extension. The CMake build includes `libengram_hixl.so` when the HIXL library is present. For a standalone build against an installed SDK:

```bash
g++ -O2 -std=c++17 -fPIC -shared csrc/engram_hixl/native.cpp \
  -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" \
  -lcann_hixl -lascendcl -lmetadef -pthread -o libengram_hixl.so
```

Start the owner with reachable, distinct control and HIXL endpoints:

```bash
python -m vllm_ascend.shared_engram \
  --backend a2 \
  --model /path/to/checkpoint \
  --endpoint OWNER_IP:29500 --engine-endpoint OWNER_IP:29501 \
  --device 0 --listen-port 26666 --library-path /absolute/path/libengram_hixl.so \
  --ready-file /path/to/owner-ready.json
```

Wait for `POOL_READY` from this owner process, and merge the following into each consumer's existing `--additional-config`:

```json
{
  "engram_config": {
    "cpu_offload": true,
    "dp_shared_memory": true,
    "standalone_pool": {
      "endpoints": ["OWNER_IP:29500"],
      "capacity": 65536,
      "library_path": "/absolute/path/libengram_hixl.so"
    }
  }
}
```

For A5, use `--backend a5` for the owner; consumers detect the device automatically. Select the owner transport explicitly with `--fabric ub` or `--fabric roce` as appropriate.

Owner `--listen-port` and `--local-comm-res` are mutually exclusive. Consumers may set `listen_port` or `local_comm_res` in `engram_config.standalone_pool`. These options are mutually exclusive and omitted by default.

Upgrade both the owner and consumer images with the matching `libengram_hixl.so`. The A2 default transport requires the `engram_hixl_create_roce` entry point. Updating only Python files leaves an older image without that symbol. If you supply `--library-path` or `library_path`, rebuild the custom library from the same revision.

Set `engram_config.standalone_pool.timeout_seconds` to bound individual control socket operations, including the wait for a close acknowledgement. The default is 120 seconds. This setting does not bound HIXL transfers.

`capacity` is a minimum number of selected rows in one lookup, not a token count. The consumer chooses the larger of 65536, configured capacity, and the maximum batch or graph size multiplied by the largest per-TP single-layer head count, then sends that capacity to the owner on attach. The supported limit is 262144 rows; configurations requiring more fail at startup. Two-layer batches may fall back to per-layer lookup. A single-layer lookup exceeding the negotiated capacity fails locally without retiring the reader and is not split automatically. The consumer allocates a bounded packed-row HBM buffer; the owner allocates a pinned stage of the same capacity per connected consumer. Other Engram result/exchange buffers remain additional allocations.

The consumer requires the accompanying core loader change that invokes the model's unused-checkpoint-weight filter before materializing a tensor. Metadata-only parameters alone do not prevent a loader from temporarily loading the full table. The multimodal wrapper forwards this filter too.

## Placement and lifecycle

The owner runs as a separate process and needs an NPU for HIXL even though its persistent table is in DRAM. It may be co-located with a model instance; reserve distinct HIXL device listen ports to avoid a conflict with model communication. In the 910B device RoCE configuration, a reader using the owner's device connects through another visible owner device. This implementation does not use a direct local-memory lookup. Verify the available devices and resource accounting for the deployment.

Readers compare checkpoint metadata and sampled boundary weights before attaching. Each owner has a generation; mismatched generations and invalid lookup shapes fail explicitly. Sampling is a compatibility check, not a full checkpoint checksum or a model-quality evaluation.
Owner and readers must use matching protocol versions: attachment includes the physical device ID as well as row dtype and index metadata, so mixed old and new versions reject attachment.

Set a positive `--shutdown-timeout` on every consumer. On normal shutdown, the reader waits for its NPU work, disconnects and deregisters the local transport, then asks each owner to retire its stage. Call `close()` explicitly when using a reader directly. The interpreter exit hook cannot run after a forced kill.

A local lookup error, such as an invalid output shape after a successful READ, closes the reader after pending buffer users finish. Create a new reader to retry. Capacity errors are recoverable on the same reader with a smaller batch.

If a READ, NPU synchronization or transport teardown fails, the buffer may still be in use. The reader retains it and refuses further lookups. An unexpected socket EOF also leaves the owner's stage reserved.

If one rank fails, peers can remain blocked in a collective after the API returns an error. Check the workers and the owner's `POOL_CLIENTS` or `POOL_DRAINING` logs. A nonzero `retained` count prevents shutdown even when `sessions` and `pending` reach zero. Stop all consumers using that owner and confirm that their transfers have stopped before replacing it. Automatic reclamation after crashes and transparent owner failover are not implemented.

Set `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` high enough for readers to close; the shared backend defaults it to 120 seconds if unset.

## Validation and performance claims

Focused tests cover protocol bounds, checkpoint compatibility, loading under a non-CPU default device, packed-row handling, batched ID ordering and both supported scale representations. Full-size checkpoint row probes cover both Engram layers, nonzero head offsets and invalid-ID masking. End-to-end validation must additionally preserve the intended P/D topology, decoder graph configuration, KVPool capacity and production request distribution.

Report unique table bytes, owner/staging memory, device buffers and task reservations separately. DP-shared native host mappings must not be multiplied by the worker count. Process PSS may omit driver-managed Host allocations. Restoring a larger KVPool can increase total configured DRAM even while eliminating duplicated Engram tables. Small lookup microbenchmarks alone do not establish serving throughput or SLO equivalence.

## Static multi-owner placement

To distribute tables across owners, start each owner with the same checkpoint
and `--shard-count N`, and give it a distinct `--shard-index` in [0, N).
Use distinct control and HIXL endpoints for each owner. An owner with a
co-located reader also binds its HIXL port + 1, so leave that port free and
distinct from every configured endpoint. After every owner reports
`POOL_READY`, pass their control endpoints in shard-index order:

```json
{"engram_config":{"cpu_offload":true,"dp_shared_memory":true,"standalone_pool":{"endpoints":["OWNER0:29500","OWNER1:29500"]}}}
```

For A5, use the owner communication resources described above.
Consumers validate the checkpoint and shard layout, select rows from their
owner and restore the original order. A worker uses one HIXL receive buffer
and transport for the ordered owners. The capacity limit still applies to each
request. Stop consumers before owners. All owners are required for the life of
the deployment; there is no automatic failover.

For a single owner, pass a one-element `endpoints` list. The legacy
`endpoint` string form is still accepted.

The multi-owner 910B component test used a distinct physical NPU for each owner
and consumer. In the tested environment, two owner processes sharing one NPU
failed when the consumer connected to the second owner. The multi-owner test
covered INT8 codes with FP32 scales; FP8 multi-owner and 950DT/950PR multi-owner
validation remain outstanding.

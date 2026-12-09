# DeepSeek V4.1 Flash with PD disaggregation, HiSparse, and Prefill pooling

The tested r249 topology used two eight-device Ascend 950DT nodes with
DeepSeek-V4.1-Flash-1017. This change ports the Decode-side cache layout and an
optional Host-read staging path onto the standalone HiSparse base. Validate on
the standalone PR's pinned Core before relying on this combination.

| Stage | Parallelism | KV connectors, in order |
| --- | --- | --- |
| Prefill | DP4, TP1, PCP2 | MooncakeConnectorV2, AscendStoreConnector |
| Decode | DP8, TP1, PCP1 | HiSparseConnector, MooncakeConnectorV2 |

Both stages use MooncakeConnectorV2 with MemFabric for per-request PD handoff.
The Prefill stage also uses AscendStoreConnector to share prefixes across its
replicas. Choose either Mooncake Store (`protocol: ascend` in its Store config)
or MemCache (`ock.mmc.local_service.protocol = device_urma` in its local config).
Changing the Prefill Store does not change the PD transport. Decode only uses
its local HiSparse Host KV and the PD connector.

## KV transfer configuration

Prefill uses the following `--kv-transfer-config` with
`--prefill-context-parallel-size 2`. Set the Store backend to `memcache` for
MemCache and point the selected backend at its own configured Store service.

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_producer",
  "kv_port": 26010,
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 26010,
        "kv_connector_extra_config": {"transfer_backend": "memfabric", "use_layerwise": false}
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"backend": "mooncake", "lookup_rpc_port": "0", "use_layerwise": false}
      }
    ]
  }
}
```

Decode uses PCP1, `--attention-config '{"hisparse_config":{"eager_host_mirror":true}}'`,
and the following `--kv-transfer-config`. Source 20 history enters the HiSparse
Host pool. Indexer KV stays on device. SWA and compressor ring state travel with
the handoff so Decode can run its first model step.

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "kv_port": 27010,
  "kv_connector_extra_config": {
    "dsv41_sources": [20],
    "connectors": [
      {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {"host_pool_gib": 4.0, "dsv41_sources": [20]}
      },
      {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": 27010,
        "kv_connector_extra_config": {
          "transfer_backend": "memfabric",
          "use_layerwise": false,
          "memfabric_hisparse_read_staging_bytes": 8388608
        }
      }
    ]
  }
}
```

The optional staging setting gives the Decode worker a registered 8 MiB NPU
buffer for reads that target Host KV. Remove that key to use direct reads into
the Host pool when the transport supports them.

## Functional verification

For each backend, the r249 run sent two prefixes through different Prefill
replicas. The initial request had zero external prefix hits on Prefill. The
repeated request restored 2,048 tokens from the Store. Generated token IDs
matched between the initial and repeated requests. With the Prefill Store
disabled, Prefill external hits stayed at zero and PD still delivered the
request to Decode. These measurements cover functional reuse on r249. PCP8,
long-context throughput, and the full test on the pinned upstream Core are
pending.

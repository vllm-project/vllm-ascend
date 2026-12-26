# GLM host-staged Mooncake TCP

Select `Glm53H2HConnector` on both endpoints to enable host-only TCP KV transfer. The stock Mooncake connector continues to use its existing transfer engine and cache-layout policy.

## Prefill

```json
{
  "kv_connector": "Glm53H2HConnector",
  "kv_connector_module_path": "vllm_ascend.distributed.kv_transfer.kv_p2p.glm53_h2h_connector",
  "kv_role": "kv_producer",
  "kv_port": 23500,
  "kv_connector_extra_config": {
    "prefill": {"tp_size": 8, "dp_size": 2},
    "decode": {"tp_size": 2, "dp_size": 4},
    "host_tcp_auth_file": "/path/to/shared-key"
  }
}
```

## Decode

```json
{
  "kv_connector": "Glm53H2HConnector",
  "kv_connector_module_path": "vllm_ascend.distributed.kv_transfer.kv_p2p.glm53_h2h_connector",
  "kv_role": "kv_consumer",
  "kv_port": 23500,
  "kv_connector_extra_config": {
    "prefill": {"tp_size": 8, "dp_size": 2},
    "decode": {"tp_size": 2, "dp_size": 4},
    "host_tcp_auth_file": "/path/to/shared-key",
    "incoming_mla_basis_dir": "/path/to/verified-mla-basis",
    "incoming_mla_prefill_host": "192.0.2.10",
    "incoming_mla_backend": "npu"
  }
}
```

Pass these objects as `--kv-transfer-config`. The secret file contains the same externally provisioned 32-byte hex-encoded secret on both endpoints. The P address must match the address advertised in the handoff metadata. Use a private network. The TCP connector requires explicit P and D roles and uses PP=1, PCP=1 and DCP=1. Sleep mode is unsupported. Engine TP and DP must match the values in the connector config.

For a verified pair with different 512-dimensional MLA cache representations, the consumer uses the supplied matrix and per-layer factors from `glm53-mla-basis.npz` and its `expected.json` manifest. The optional import is scoped to the configured P address. Omit the three `incoming_mla_*` settings for a cache-compatible pair. The connector ships code and configuration examples. Operators supply credentials and pair-specific conversion data.

The receive path handles fixed indexer tail pages, de-duplicates aliased transfer slots, and logs host staging, network read, H2D and MLA conversion timings. Scheduler and TP mapping follow upstream Mooncake. Hardware validation for an upstream build should include output parity, a long context request, and evidence that the consumer used host TCP.

## Code ownership

- The host TCP transport owns the shared host buffer, authenticated stage negotiation, TCP reads and device copies.
- The opt-in connector owns KV routing and the GLM layout policy. It delegates optional cache imports through a request-local callback.
- The GLM model cache importer owns basis verification, span validation, and the CPU/NPU coordinate transform. It completes after the TCP copy and before marking the request ready.
- The existing SFA attention backend builds the local SMLA operator plan.

## V1 reuse

V1 stays unchanged. The GLM entry follows the independent D2RH connector pattern and inherits the V1 scheduler, connector API, request lifecycle, peer metadata, acknowledgements and cache helpers. The GLM worker owns initialization and buffer registration because V1 directly binds its native backend. The GLM receiver owns the read planner and the cache import lifecycle.

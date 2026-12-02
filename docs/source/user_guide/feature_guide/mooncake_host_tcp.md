# Mooncake host TCP for disaggregated prefill

MooncakeConnectorV1 can stage device KV through host memory when direct device-to-device transfer is unavailable. Enable the experimental path with `use_host_tcp: true` in `kv_connector_extra_config` on both endpoints and use explicit `kv_producer` and `kv_consumer` roles. Set `GLM_STAGE_KEY` to the same externally supplied 32-byte hex-encoded secret in both services. The transport assumes a private network. Sleep mode is unsupported for this transport.

For verified model pairs with different 512-dimensional MLA cache representations, configure `incoming_mla_basis_dir` and `incoming_mla_prefill_host` on the consumer. Supply `glm53-mla-basis.npz` and its `expected.json` manifest from that model pair. Select the device conversion with `GLM_MLA_BACKEND=npu`. Keep this optional conversion disabled for peers that already share a compatible cache basis.

The ring-state changes target the PP=1, DCP=1 path. Transport and MLA timings are exposed in the consumer logs. The module does not ship conversion weights or deployment secrets.

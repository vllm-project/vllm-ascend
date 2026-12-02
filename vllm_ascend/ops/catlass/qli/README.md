# CATLASS QLI v2 port

Source: the supplied `catlass-glm5.4` example snapshot at
`examples/python/tla_dsl/experimental/kernel/indexer/quant_lightning_indexer_v2`,
imported on 2026-12-01. `source_manifest.json` records the original file hashes.
The snapshot has no supplied Git revision; the hashes identify it exactly.
Compiler dependency: `ascend-catlass==2.3.0`, architecture 3510.

Production entry point: `quant_lightning_indexer_v2_single`.
It accepts a shared metadata plan or launches the fused metadata planner, then
`qli_v2_single_main` with S1, local top-k and LD merge. The original module names
are retained for comparison.

Port changes:

- Keep the production dependency graph; omit standalone benchmark APIs and
  independent reference kernels.
- Use package imports and fixed validated BF16 role-pipeline defaults. No
  environment-based algorithm switches are added.
- Describe physical key and scale page strides explicitly. Descriptor aliases
  expose only base pointers; page-bounded DMA applies the actual byte strides.
- Share plans across compatible attention layers within one forward context and
  stream, including full graph capture. Refresh plans on the next forward or
  repeated first-layer invocation. Keep standalone and piecewise capture plans
  per invocation, and tensor workspaces per layer.
- Bound compiled-artifact caches and lock cold compilation across workers.
- Pass the device's real cube-core count from the attention adapter.

The original optimized numerical algorithm, scheduling and top-k selection are
preserved. User configuration and shape checks live in `attention/catlass_qli.py`.

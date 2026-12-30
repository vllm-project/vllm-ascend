# Preload model weights on Ascend

Preload keeps processed model weights in NPU memory so a local `vllm serve`
process can map them instead of reading the checkpoint again. The daemon and
server must run as the same user on the same host and use the same model,
data type, tensor-parallel size, and NPU placement.

Preload requires the legacy vLLM `WeightCacheDaemon` API. Builds using
`WeightVault` after [vLLM #76924](https://github.com/vllm-project/vllm/pull/76924)
reject `--load-format ipc_cache` on Ascend. Other load formats are unaffected.
Preload supports Atlas A2 and A3 with non-quantized BF16 or FP16 text models
using ND weights. Set `weight_nz_mode` to `0` on both commands. For MoE models,
use standard tensor parallelism and keep expert parallelism, EPLB, and fused
MC2 disabled.

## Start the daemon and server

Run these commands in separate terminals, replacing `/path/to/model` with
your checkpoint:

```bash
vllm preload --model /path/to/model --dtype bfloat16 \
  --additional-config '{"weight_nz_mode":0}'
```

```bash
vllm serve /path/to/model --dtype bfloat16 \
  --additional-config '{"weight_nz_mode":0}' \
  --load-format ipc_cache --model-loader-extra-config '{"fallback":false}'
```

With `fallback:false`, the server fails if it cannot use the cache. With the
default `fallback:true`, an unavailable daemon or a cache configuration mismatch
lets the server fall back to disk. IPC-mapped weights are shared and cannot be
reset in place; a disk fallback loads private weights.

## Requirements and limitations

- Preload is not available in the vLLM v0.34.0 and v0.35.0 releases, which
  still ship the earlier weight cache layout. With those versions,
  `--load-format ipc_cache` is rejected at startup; other load formats are
  unaffected.
- Weights are always shared zero-copy; do not pass a `mode` key in
  `--model-loader-extra-config`.
- The default `torch_ipc` backend selects `npu_ipc` on Ascend. You can also pass
  `--weight-cache-backend npu_ipc` to `vllm preload`. Ascend does not support
  `vmm_ipc`, daemon-to-daemon seeding, or shared warmup caches.

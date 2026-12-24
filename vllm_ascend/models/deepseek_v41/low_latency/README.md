# DeepSeek-V4.1 Specialized Decode Backend (Ascend 950DT TP8)

Self-contained specialized BS=1 low-latency decode backend for DeepSeek-V4.1-Flash + DSpark on 8× Ascend 950DT, aligned with upstream vLLM RFC #60904 / PR #67315.

## Activation

Enable via the single unified vLLM switch (automatically validates deployment invariants and enables `weight_nz_mode=2`):

```bash
vllm serve <model> \
  --tensor-parallel-size 8 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
  --additional-config '{"decode_backend":"latency_specialized"}'
# or equivalently: --monokernel
```

## Architecture

- **`__init__.py`**: Switch query (`is_specialized_decode_enabled`) and startup fail-fast validator (`validate_specialized_decode_deployment`).
- **`executor.py`**: Explicit whole-decode executors (`TargetSpecializedDecoder` for T=6 40L, `DraftSpecializedDecoder` for T=5 3L), keeping stock `model.py` / `dspark.py` layer loops clean.
- **`fused_layer.py`**: Unified Track F multi-layer superkernel descriptor builder, `FusedDecodeLayerStrategy` (L0/L1/Short-Graph), and fused HC boot.
- **`attention.py`**: QKV/indexer weight packing, C1/C2 source & L20 QLI publish, consumer projection, and native SMLA / DSpark SWA metadata builders.
- **`moe.py`**: TP8 MXFP4 padded rotation shard, in-place packing, and local/standalone FP4 MoE runners.
- **`spec_decode.py`**: `LowLatencyDSparkController`, MIX BF16 LMHead projection, sharded UbMem verify/sample, and fused target/draft staging.
- **`runtime.py`**: `DecodeMetadataReplay`, `LowLatencyGraphPolicy` (Long + Short ACLGraph), and `LowLatencyDecodeRuntime`.
- **`engram.py`**: `TP8DeviceEngramRuntime` for L1/L14 device-side hash+lookup and overlapped WKV projection.
- **`guards.py`**: Typed lifecycle dataclasses and lightweight module predicates.

External kernel primitives are supplied by `ascend-dsv41-kernels` (ABI 1.0).

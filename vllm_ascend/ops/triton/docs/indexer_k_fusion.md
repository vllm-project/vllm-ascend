# indexer_k_norm_rope_int8_store

## Description

- **Function**: publish DeepSeek V4.1 pre-normalization `wk(latent)` output into
  ordinary paged INT8 key and FP16 dequantization-scale caches. `wk` remains a
  separate GEMM. Production caller: `DeepseekV41Indexer.update_keys`.
- **Formula**: `n = bf16(x * rsqrt(mean(x*x) + eps) * weight)`; when bias is
  loaded, materialize `n = bf16(fp32(n) + bias)`; apply interleaved
  partial RoPE to the final R columns and round its result to BF16; let
  `abs_max = max(abs(key))`, `scale = abs_max * (1.0 / 127)`; set
  `safe_max = abs_max` for a nonzero row and 1 otherwise.
  `denom = maximum(abs(key), safe_max)` requests a vector division without
  changing the per-token quantization factor. Round `fp32(key) * (127 / denom)`
  to nearest-even, convert to INT32, clamp into [-127,127], narrow to INT8
  and store the contiguous key row. Store scale in FP16. A zero post-RoPE
  row produces zero key and zero scale.
- **Algorithm flow**: one program per token; validate physical slot on device;
  normalize, rotate, quantize and scatter to that unique slot. Invalid slots
  perform no writes. No intermediate global buffers are allocated.
- **Supported modes**: ordinary A2/A3 caches, with or without loaded RMSNorm
  bias. A5 packed/folded publication uses the caller's existing implementation.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| k_pre | Input | Pre-normalization wk output, [T,D] | BF16 | last-axis stride 1 |
| weight | Input | RMSNorm weights, [D] | BF16/FP32 | strided vector |
| bias | Input | Optional loaded RMSNorm bias, [D] | BF16/FP32/None | positive-stride vector |
| eps | Attribute | Finite positive RMSNorm epsilon | Python float | scalar |
| cos, sin | Input | Source-selected paired RoPE angles, [T,R] or [T,1,1,R] | FP32 | physical strides |
| slots | Input | Unique valid [block,offset] coordinates, [T,2] | INT32/INT64 | physical strides |
| k_cache | Input/Output | Caller-owned paged keys, [B,P,1,D] | INT8 | contiguous row, page gaps allowed |
| scale_cache | Input/Output | Caller-owned scales, [B,P,1,1] | FP16 | nonoverlapping rows/page gaps allowed |

## Constraints

- All tensors are on one NPU. D is an even power of two; R is positive/even
  and no greater than D. Adjacent cos/sin columns repeat the same angle as in
  `rope_dsv4.py`. Arbitrary, independently varying adjacent columns are unsupported.
- All numerical inputs are finite. Valid physical slots must be unique;
  negative or out-of-bounds coordinates are skipped. Caller guarantees value
  constraints and stream ordering without host reads in the hot path.
- Inputs do not alias writable outputs. Only valid cache rows are modified;
  k_pre, weight, bias, angles and slot metadata remain unchanged. T=0 is a no-op
  after shape/dtype/device validation. No implicit layout or dtype conversion.
- Positive row/page gaps are supported subject to wrapper checks. Unsupported
  formats are rejected; packed/folded formats are dispatched outside this wrapper.
- Graph callers retain stable input/output storage and update slot contents
  in place. The kernel reads current slots on each replay; only the current
  valid destinations may change, including when earlier slots remain cached.
- Model dimensions, vector-column strides and bias presence select compiled
  variants. Row/slot/cache addressing and cache bounds stay dynamic;
  `rms_eps` is a runtime float. No contiguous copies are inserted.
- Warmup: `IndexerKFusionKernel` derives from `AscendTritonJitKernel`.
  `DeepseekV41Indexer.__init__` registers `_INDEXER_K_FUSION_KERNEL` for
  K-owning ordinary-cache layers inside the runner's model-construction
  registry window. The public operator calls that same instance at runtime.
  `warmup_inputs` supplies compile-only `TritonWarmupTensor` metadata;
  precompilation does not execute cache writes or allocate device tensors.
- The warmup domain uses the model's D/R, BF16 input, FP32 angles,
  INT8/FP16 caches, BF16/FP32 weight, INT32/INT64 slots and absent/BF16/FP32
  bias. This is 12 logical keys per D/R and vector-stride configuration.
  Logical key counts are not measured backend compilation counts. Production
  buffers are represented as 16-byte-aligned, with unit vector strides.
  Other vector-stride triples can be registered with `vector_strides`.
  Non-unit bias strides can be registered with `bias_stride`.
  Unregistered column strides or unaligned views may still compile lazily;
  the wrapper continues to accept the original documented layouts.
  Row/page strides, bounds and token counts do not expand the warmup key
  space. `enable_fp_fusion=False` is shared by warmup and runtime.

## Origin and Differences

- **Origin**: developed for the existing DeepSeek V4.1
  `RMSNorm -> partial rotary -> npu_dynamic_quant -> two cache scatters` path.
- **Differences**: fuses these operations; retains BF16 boundaries and the FP32
  quantization scale, including the separate BF16 boundary before bias addition.
  No model projection GEMM is fused. Packed/folded caches retain the baseline.
- **Accuracy reference**: native NPU RMSNorm, production
  `DeviceOperator.apply_partial_rotary_inplace` with FP32 angles and native
  dynamic quantization on identical inputs, with in-place bias addition after native
  RMSNorm when loaded. INT8 outputs must match exactly under the
  declared contract. FP16 scales use rtol=2^-9, atol=2^-9, max error<=0.1,
  with at least 99% of elements within combined tolerance. Unwritten cache
  storage and input tensors require exact equality. The small-magnitude test
  also requires positive representable native scales to remain positive,
  compares scales with zero absolute tolerance, and checks dequantized keys.

## Test Cases

```bash
python -m pytest tests/ut/ops/test_indexer_k_fusion.py tests/ut/models/test_deepseek_v41_indexer_k_fusion.py -q
python -m pytest tests/ut/model_executor/warmup/test_jit_warmup_indexer_k_fusion.py -q
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_k_fusion.py
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_k_fusion.py --dsv41-model-config /path/to/checkpoint/config.json
```

The optional test-only `--dsv41-model-config` reads index_head_dim,
qk_rope_head_dim, head_dim and rms_norm_eps from the deployed config.json
(or its text_config). Without it, the dimensions are explicitly labelled
interface-example. Tests cover loaded zero/nonzero bias, strided bias,
rounding ties (including half-absmax inputs), zero and small scales,
and graph replay after changing slots, including invalid coordinates and
untouched physical padding.

## Example

```python
from vllm_ascend.ops.triton.indexer_k_fusion import indexer_k_norm_rope_int8_store

indexer_k_norm_rope_int8_store(k_pre, weight, eps, cos, sin, slots, k_cache, scale_cache, bias=loaded_bias)
```

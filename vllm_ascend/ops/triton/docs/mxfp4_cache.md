# MXFP4 cache and scale writes

## Description

The C4A4 fallback calls `write_mxfp4_cache` to quantize V and write packed K, packed V, and dynamic K scales. It then calls `scatter_v_scales` to copy the current layer's checkpoint E8M0 V scales into the cache. Both use `slot_mapping` to locate the target pages in `PA_NZ`, `PA_BBND`, and `PA_BNBD` layouts.

- `quantize_mxfp4_v` encodes `V[t,h,d] * reciprocal[h,d]` as FP4 E2M1 using round-to-nearest-even and packs two channels per byte. The even channel occupies the low nibble. Large contiguous inputs use dense Triton tiles. Strided inputs use indexed loads.
- `scatter_v_scales` writes both 32-token descales for each addressed 64-token pair. It skips repeated consecutive pairs and uses tiles of 128 slot indices once the input reaches 1,024 tokens. Writing both entries gives QFA a valid descale even when only half of the pair contains tokens.

ACLGraph replay reads the current values, scale bytes, and slots at the captured addresses. The [fused D256 Prepare operator](../../../../csrc/attention/mxfp4_fwht_qkv_cube_cache/read.md) performs the corresponding writes inside the Ascend C kernel when the fused path is selected.

## Parameters

| Parameter | Direction | Description | Type | Layout |
| --- | --- | --- | --- | --- |
| `key` | Input | Already packed K values | FP4 bytes | `[T,H,D/2]`, contiguous |
| `value` | Input | Value to quantize | Floating point | `[T,H,D]`, contiguous or strided |
| `key_scale` | Input | Dynamic K scales | E8M0 bytes | `[T,H,D/64,2]`, contiguous |
| `reciprocal` | Input | One reciprocal per head channel | Floating point | `H*D` elements |
| Packed V | Output of `quantize_mxfp4_v` | Two E2M1 values per byte | `uint8` | `[T,H,D/2]`, contiguous |
| `kv_cache` | In/out | Paged cache views for `write_mxfp4_cache` | Byte views | `K`, `V`, `K scale`, `V scale` |
| `value_scale` | Input | Checkpoint V scale for each KV head and channel | E8M0 bytes | `[H,D]` or flattened, contiguous |
| `cache` | In/out | Paged V scale view for `scatter_v_scales` | E8M0 bytes | Two descales per channel and 64-token pair |
| `slot_mapping` | Input | Physical token slots, with negative entries for padding | Integer indices | One entry per token, supports strided input |

## Constraints

- Standalone V quantization requires positive `H` and even, positive `D`. Input and reciprocals must be floating-point tensors on the same device. A zero-length token axis returns an empty packed tensor.
- The cache writer accepts `D=128` or `D=256`. The cache views may have padding between physical pages. Page lengths are multiples of 64 tokens.
- Callers supply in-range nonnegative slots and order cache writes before QFA reads or page reuse. Padding slots leave the cache unchanged. Both wrappers update their cache views in place.

## Origin and differences

These Triton kernels implement the cache-write path for the unfused Qwen C4A4 attention backend on Ascend. Page address calculation uses the runtime slot mapping and the cache view's strides.

## Test cases

The tests compare packed bytes against PyTorch references, including strided inputs, padded cache pages, static scale writes, and replay with updated slots and scales. They compare the entire backing allocation to check that untouched pages and other cache components keep their original bytes.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mxfp4_cache.py
```

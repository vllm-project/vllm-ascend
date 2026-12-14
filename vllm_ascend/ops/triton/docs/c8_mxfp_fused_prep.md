# C8 MXFP8 fused preparation

## Description

- **Function**: Prepare QFA inputs and write the PA_NZ K/V cache for C8 MXFP8 attention in one Triton launch. The C8 attention backend is the only production caller.
- **Formula**: For each 32-element Q/K group, compute an E8M0 scale from its maximum absolute value and quantize to FP8 E4M3. Quantize V with the layer's reciprocal scale. Write Q, Q scales, K/V cache rows, and K scales. V scales are populated separately by the model runner.
- **Algorithm flow**: Each program handles one token and one Q or KV head. Q programs write quantized Q and N2TGD scales; KV programs quantize K/V and scatter their values and K scales to the mapped cache slot. Negative slots skip K/V writes; their K scales are written to null block 0, matching the existing scatter path.
- **Supported modes**: Experimental opt-in for Ascend 950PR/950DT C8 MXFP8 attention. Other devices and shapes use the existing operators.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | Query tokens | BF16 | `[T, 16, 256]` |
| `key`, `value` | Input | Optional KV tokens owned by this layer | BF16 | `[T, 2, 256]` |
| `v_recip` | Input | Reciprocal V quantization scale | BF16/FP16/FP32 | `[512]` |
| `kv_cache` | Input/Output | K, V, K-scale and V-scale PA_NZ cache views | FP8/uint8 | 512-token pages |
| `metadata` | Input | Actual token count and slot mapping | int32/int64 | `[T]` slots |
| Return values | Output | Quantized Q and N2TGD Q scales | FP8 E4M3 / E8M0 | `[T,16,256]`, `[2,T,8,4,2]` |

## Constraints

The integration selects the kernel only when `ascend_fusion_config.c8_mxfp_fused_prep=true`, the 950 C8 backend and tensor guards pass, and the QFA N2TGD sequence bound holds. The switch defaults to false. Unsupported input falls back to the existing operators. K/V and K-scale cache writes are in place; V-scale cache contents are untouched.

## Origin and Differences

- **Origin**: Developed for the existing C8 MXFP8 attention path, using `npu_dynamic_mx_quant`, `npu_quantize`, `npu_scatter_pa_kv_cache`, and K-scale scatter as the reference.
- **Differences**: Combines Q/K quantization, V quantization, cache writes and Q-scale layout generation in one launch for the profiled Qwen3.6-35B geometry. QFA metadata generation and QFA remain unchanged.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_c8_mxfp_fused_prep.py
```

On Ascend 950DT with CANN 9.3.0.P253, all 18 cases passed: the NPU test compares every Q and Q-scale byte and the full paged-cache allocation for 3, 12, 17 and 48 tokens, page crossings, zero rows, padded slots, Q-only operation, and graph replay with changed inputs. A first run exposed CANN's zero-group E8M0 byte 0; the kernel now matches it. Three deterministic service prompts and 20 additional paired requests produced identical text on fused and default paths using the image's r295 source with this PR's attention/config/kernel changes overlaid. The full PR source needs a newer image: it calls `aclnnAddRmsNormBias`, which is absent from the r295 CANN image. Model accuracy on a standard dataset and production serving performance remain unmeasured. The 2026-12-08 profile establishes only the baseline operator sequence.

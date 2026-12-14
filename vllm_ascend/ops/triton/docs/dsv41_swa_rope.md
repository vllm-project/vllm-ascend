# dsv41_swa_rope

## Description

- **Function**: Applies FP32 interleaved partial RoPE to normalized BF16 DeepSeek V4.1 SWA KV rows and scatters them directly into the paged SWA cache on Atlas A3 pure-decode batches (`AscendDSAV41Impl._try_store_swa_with_rope`). Non-A3 devices (such as Atlas A2 decode covered by `#21183`), A5 packed-cache paths, PCP, prefill, and mixed batches retain their existing execution paths.
- **Formula**: Preserves the non-rotary prefix (`[0, nope_head_dim)`). On the rotary tail (`R = head_dim - nope_head_dim`), computes `x * cos + rotate_interleaved(x) * sin` in FP32 with `enable_fp_fusion=False` to match `inplace_partial_rotary_mul` `0-ULP` rounding, then stores BF16 directly to `cache[page, offset, 0, :]`. Negative page or offset coordinates (`PAD` rows) leave the cache untouched.
- **Algorithm flow**:
  1. Query the Atlas A3 auxiliary vector-core budget `swa_aux_vector_core_budget() = vec_cores // 5` (`8` of `40` AIV cores across `4` of `20` physical `1-AIC + 2-AIV` core groups on Ascend 910C/A3; returns `0` on non-A3 devices or when device core count is unavailable).
  2. Launch a persistent 1D grid of `num_programs = min(num_tokens, budget)` programs (`do_not_specialize=["num_tokens"]`) iterating over token rows with a grid-stride loop so background Triton vector occupancy matches `set_stream_limit` on the SWA overlap stream.
  3. Copy the unrotated prefix and compute/store the rotated tail for each valid `(page >= 0) & (offset >= 0)` coordinate.
- **Supported modes**: Atlas A3 (`AscendDeviceType.A3`) native BF16 paged SWA caches in both eager execution and ACLGraph (`NPUGraph`) capture/replay. Atlas A2 (`910B`), 310P, and 950PR&950DT (`A5` packed-cache) are N/A for this entry point and take their dedicated or baseline writers.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `kv` | Input | RMSNorm-normalized SWA KV rows `[num_tokens, head_dim]` | bf16 | ND |
| `cos`, `sin` | Input | Rotary tables `[num_tokens, 1, 1, rotary_dim]` | fp32 | ND |
| `cache` | Input/Output | Paged SWA cache `[num_pages, block_size, 1, head_dim]` | bf16 | ND |
| `slots` | Input | Page/offset coordinates `[num_tokens, 2]`; negative coordinates are skipped | int32 / int64 | ND |
| `head_dim`, `nope_head_dim` | Attribute | Full head width and unrotated prefix width (`rotary_dim = head_dim - nope_head_dim`) | int | scalar |

## Constraints

- Active only when `get_ascend_device_type() == AscendDeviceType.A3` and the queried vector-core count is positive.
- All tensor inputs must reside on the same NPU device in base ND format (`not is_internal_npu_format`).
- `rotary_dim` must be positive and even; `kv`, `cos`, `sin`, and `cache` must have unit innermost stride (`stride(-1) == 1`), while outer strides are passed explicitly to the kernel.
- Valid `(page, offset)` destinations within a single launch must be distinct; negative coordinates denote `PAD` tokens and leave the target cache unchanged.

## Origin and Differences

- **Origin**: Developed for `vllm-ascend` DeepSeek V4.1 Atlas A3 dual-stream SWA preparation (`vllm_ascend/ops/triton/dsv41_swa_rope.py` and `vllm_ascend/attention/dsa_v41.py`), fusing `inplace_partial_rotary_mul` and `scatter_cache_sk` after hardware-throttled `aclnnRmsNorm`.
- **Differences**:
    - Eliminates the intermediate rotated-KV buffer and enforces the Atlas A3 `1/5` (`8/40` AIV) auxiliary-stream core budget via a persistent grid-stride loop because Triton kernels bypass `torch_npu.npu.set_stream_limit`;
    - Disables FP contraction (`enable_fp_fusion=False`) so cache elements match the unfused `inplace_partial_rotary_mul` + `scatter_cache_sk` chain at `0-ULP` (`rtol=0, atol=0`).

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dsv41_swa_rope.py
pytest -sv tests/ut/models/test_deepseek_v41_preprocess.py
```

The single-card Atlas A3 NPU suite verifies `0-ULP` (`rtol=0, atol=0`) cache-element parity against `DeviceOperator.apply_partial_rotary_inplace` + `scatter_cache_sk` across token counts straddling the 8-program budget (`1, 6, 7, 8, 9, 24, 96, 384`), `int32`/`int64` slot coordinates, negative `PAD` rows, page boundaries, non-contiguous outer strides, concurrent auxiliary-stream execution, and `NPUGraph` capture/replay with updated inputs and slot mappings.

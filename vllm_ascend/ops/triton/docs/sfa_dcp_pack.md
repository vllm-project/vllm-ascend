# SFA DCP history packing

## Description

- **Function**: `try_pack_sfa_history` prepares the local send buffer for SFA DCP prefill and mixed batches with separate NoPE and RoPE caches.
- **Formula**: `out[p, t, 0, :] = concat(nope[ids[p], t, 0, :], rope[ids[p], t, 0, :])`.
- **Algorithm flow**: Each tile reads one physical page ID and copies 32 consecutive token rows from both caches into the compact output. Four tiles cover a page. The kernel uses signed 16-bit words to preserve all bit patterns.
- **Supported modes**: Atlas A2. The attention helper uses the existing tensor path on other devices and for unsupported inputs.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| nope | Input | Latent KV pages | BF16 or FP16 | [N, 128, 1, 512] |
| rope | Input | Rotary key pages | Same as nope | [N, 128, 1, 64] |
| ids | Input | Physical page IDs in send order | INT32 | [P] |
| out | Output | New contiguous buffer or None on declined dispatch | Same as nope | [P, 128, 1, 576] |

## Constraints

All inputs must be contiguous, 16-byte aligned and on the same NPU. The compact metadata builder supplies valid IDs in [0, N). The wrapper does not read IDs on the host. P must be at least 640. Inputs are read-only. The caller skips this path for packed caches and zero-width RoPE. The helper runs during prefill, outside full decode graph capture. The single aligned INT16/INT32 specialization uses a runtime page count. Both floating-point formats share the same warmup key.

## Origin and Differences

- **Origin**: New Ascend Triton kernel inspired by direct page loading in [DeepInfer](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/load_paged_kv_cache.py).
- **Differences**: The SFA path uses complete pages and a single interleaved HCCL send buffer. The kernel removes two selected-cache temporaries. The existing rank order, collective and split widths are preserved.

## Test Cases

The reference uses two independent `index_select` calls and concatenation. All words must match exactly. The benchmark measures packing only and reports paired timings and peak allocated bytes.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_sfa_dcp_pack.py
python benchmarks/benchmark_sfa_dcp_pack.py
```

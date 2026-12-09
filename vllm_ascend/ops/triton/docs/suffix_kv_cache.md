# Suffix KV cache scatter

## Description

`vllm_ascend.ops.triton.spec_decode.suffix_kv_cache.scatter` copies each input K/V row to its paged cache slot in place. It divides the slot into block and token positions, then applies the cache strides for NHD or HND. The kernel honors the independent source strides of K and V.

## Parameters

| Parameter | Role | Shape and dtype |
| --- | --- | --- |
| `key`, `value` | Input | BF16 `[T, H, D]`, including strided views |
| `key_cache`, `value_cache` | In/out | Dense BF16 `[B, N, H, D]` for NHD or `[B, H, N, D]` for HND |
| `slots` | Input | Dense int32 or int64 `[T]` |
| `head_major` | Attribute | Boolean selecting HND when true |

## Constraints

- All tensors must be on the same NPU. K and V must have the same shape, and their cache tensors must have matching geometry and separate storage. The head count and dimension must be positive powers of two.
- Each valid destination slot must be unique. `-1` denotes padding. Invalid slot values are masked after clamping address formation. Empty input and invalid slots leave the cache unchanged.
- The suffix FIA caller applies its own hardware, model and cache eligibility checks. The writer uses device-resident slot values and supports changing those values between graph replays of the same geometry.

## Origin and Differences

This Triton writer supports the contiguous split K/V allocation used by the qualified suffix FIA path. Explicit stride mapping allows either physical cache layout without transposing or making a contiguous copy of a strided source row.

## Test Cases

Single-card tests compare every cache cell against a logical CPU scatter. They cover both layouts, cross-block slots, strided sources, padding, invalid slots and unchanged input tensors.

```bash
pytest -sv tests/e2e/pull_request/one_card/spec_decode/test_suffix_kv_cache.py
```

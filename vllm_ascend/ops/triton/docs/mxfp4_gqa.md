# MXFP4 GQA cache writers

## Description

`write_dynamic_v` assigns one program per token and 64-channel tile. Only the final row in each contiguous group writes. It decodes the cached prefix of a partial group, includes new values in the maximum and repacks the valid rows. The exponent cannot shrink on an append. This can retain rounding error across chunk boundaries. `write_high` stores BF16 K and V in two extra cache components.

## Parameters

- Inputs are BF16 K/V of shape `[tokens, 2, 256]` and one physical slot per token. Negative slots are padding.
- The in-place V destination has shape `[pages, 2, 4, 128, 32]`. E8M0 scales have shape `[pages, 2, 16, 2, 16, 2]`.
- Each optional BF16 destination has shape `[pages, 2, 128, 256]`. Page stride includes the rest of the packet.

## Constraints

Ascend 950, TP=1, 128-token pages. Each group must have one contiguous run of new slots in chronological order. The caller handles allocation, connector waits and completion notifications. The grid varies with token count. Page pitch and capacity specialize the kernel.

## Origin and Differences

Unlike static per-channel V, dynamic V shares one exponent per channel across 32 consecutive tokens. Window protection retains full BF16 shadow pages for this experimental implementation. It does not reduce cache traffic.

## Test Cases

See `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mxfp4_gqa.py` for split appends and padding.

## Example

After the K/V scatter, call `write_dynamic_v(value, slots, cache[2], cache[3])`. In window mode also call `write_high(key, value, slots, cache)` before publishing the cache.

# INT8 QFA paged cache scatter

## Description

The GQA attention backend calls `scatter_kv_payload` once for K and once for V, then calls `scatter_k_descale` for K's dynamic FP32 scale. All three functions write views into the same allocation. A scheduler page contains the INT8 K payload, the FP32 per-token/head K descale and the INT8 V payload in that order. Physical pages can have padding or hold neighboring layers in the gap.

## Parameters

| Argument | Shape | Type | Meaning |
| --- | --- | --- | --- |
| K or V payload | `[T, H, D]` | INT8 | Quantized input for `scatter_kv_payload` |
| K descale | `[T, H]` | FP32 | Input for `scatter_k_descale` |
| K or V destination | `[pages, H, D/32, B, 32]` | INT8 | PA_NZ view with unit innermost stride |
| K descale destination | `[pages, H, B]` | FP32 | Descale section of each packet |
| Slot indices | Two vectors of length `T` | Integer | Physical page ID and position within the page |

Here `B` is the physical packet's token capacity. Both operations mutate the destination and return `None`.

## Algorithm and constraints

The payload grid launches one program per token and KV head. It writes the head in 32-byte fragments using the destination's page, head, fragment and token strides. The descale grid launches one program per token and writes that token's heads using the descale view's own strides. The base pointer of each view includes its storage offset. Both kernels use 64-bit destination offsets. An empty index vector skips launch.

For a physical slot `s`, the writer uses `b = s // B` and `p = s % B`. A payload byte at dimension `d` goes to `cache[b, h, d // 32, p, d % 32]`. Its K descale goes to `k_descale[b, h, p]`. The local KV head count and fragment count are powers of two. Callers supply valid, disjoint slots for live tokens. Padded tokens can target the reserved null block. Capture/replay retains buffer shapes, strides and addresses.

## Origin and tests

The implementation adapts the scatter from [PR #21570](https://github.com/vllm-project/vllm-ascend/pull/21570). The CPU suite checks launch arguments, shape errors and empty batches. The single-card suite compares all bytes of sentinel-filled storage after scatter and exercises capture/replay.

```bash
python -m pytest -q tests/ut/attention/test_qfa_kv_scatter.py
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qfa_kv_scatter.py
```

# qfa_quant_cache

## Description

`vllm_ascend.ops.triton.qfa_quant_cache.qfa_quant_cache` prepares INT8 grouped-query
attention inputs on Ascend A3. The wrapper returns quantized Q and its FP32
descales. It mutates the caller's K, K descale and V packet views in place.

For each Q or K row, compute `peak = max(abs(row))` in FP32. Store
`peak * (1 / 127)` as its descale. Multiply the row by
`127 / max(peak, 1e-30)` and round to nearest even. For V, divide by the
calibrated per-head scale in FP32, clamp to [-128, 127] and round to nearest even.

One launch distributes two kinds of work across the available vector cores.
Each task processes one head. The wrapper estimates row storage from the
head width, input element size, FP32 intermediates and output casts.
It rounds the number of rows that fit the cached UB capacity down to a power
of two. This gives the Q tile limit. K and V share the same UB budget,
so their tile limit is half the Q limit, capped by the page size and token
count and rounded down to a power of two.

Both loops share the grid. Estimate the payload rows per vector core as
`ceil(T * (H + 2 * K) / cores)`, counting Q once and K and V separately.
Up to two rows per core, use single-slot KV tasks. Otherwise round the
estimate up to a power of two to amortize tile setup, then apply the KV
limit. For 48 vector cores, 192 KiB UB, 128 slots per page and BF16
inputs with H=8, K=1 and D=256, batches of 8, 16, 32 and 64 tokens
use 1, 4, 8 and 16 KV rows per task, respectively.

After quantization, the kernel checks
whether all slots form a consecutive run within one valid page. In that
case it packs K and V into PA_NZ on chip and writes a run per fragment,
plus the K descales. Otherwise it checks and writes individual slots.
A partial tile masks its reads and uses an invalid page for padding.
Strided channels always use single-slot KV tasks.
Single-slot tasks halve the Q tile height, with a minimum of one row.

For T tokens and tile heights Rq and Rkv, launch at most
`ceil(T / Rq) * H + ceil(T / Rkv) * K` programs, capped at the device's
vector core count. Each program processes a consecutive range of KV tiles
to spread page crossings across cores. A second loop in the same kernel
assigns Q tile j to program `(nk + j) % grid`, where nk is the KV task count.
This keeps small batches from starting both loops on the same cores. Slot checks run on device on every replay.

## Parameters

| Parameter | Direction | Description | Data type | Shape |
| --- | --- | --- | --- | --- |
| q | Input | Query | BF16 or FP16 | [T, H, D] |
| k, v | Input | Key and value | BF16 or FP16 | [T, K, D] |
| v_scale | Input | Positive calibrated divisor | FP32 | [K] |
| pages, offsets | Input | Page number and position | INT64 | [T] |
| kc, vc | In-place | Paged K and V payloads | INT8 | [P, K, D/32, B, 32] |
| kd | In-place | Paged K descales | FP32 | [P, K, B, 1] |
| qo | Output | Query payload | INT8 | [T, H, D] |
| qs | Output | Contiguous query descales | FP32 | [H, T] |

## Constraints

The worker initializes Triton device properties before execution. Use the
three views built by `create_cache_component_views` with the shapes and dtypes
from `qfa_int8_packet_shapes_and_dtypes` on the same device as the inputs.
P is the page count and B is the number of slots per page. Pages may have
padding. The payloads and descales share the same byte pitch. Each head must
contain a power-of-two number of 32-byte fragments, as required by the QFA
cache planner. The kernel uses the actual input strides, including split QKV views.

Live slots must be unique. Out-of-range destinations skip the KV writes.
The caller maps negative padding slots to reserved slot zero. Empty steps
launch no kernel. Token count, task counts and page count are runtime values.
With JIT warmup enabled, fused producers register after KV cache binding so
that the block size and page stride come from the physical K view. For each
distinct layout the registry compiles the reachable tile heights and full/tail
variants for contiguous Q, K and V before graph capture. The launcher uses
the same tiling rules during warmup and inference. Other input strides, such
as views into packed QKV, can require separate compilation on first use.
A2 and PCP-partitioned steps retain split preparation. PCP gathers KV across
ranks, so the KV token count can differ from the local Q token count.
KV-sharing consumers skip writes.

## Origin and Differences

This kernel combines native Q/K dynamic quantization, per-head V quantization,
[packet scatter](qfa_kv_scatter.md) and the Q descale transpose. Compared with
the Ascend C implementation in [FlashInfer Ascend PR 156](https://gitcode.com/Ascend/flashinfer-ascend/pull/156/discuss),
K and V share a task. FlashInfer still supplies attention and its metadata.
A successful producer call notifies the transfer layer exactly once.

## Test Cases

Run on one A3 device with the repository's vLLM dependencies installed.

```bash
python -m pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_qfa_quant_cache.py
python -m pytest -q tests/ut/attention/test_qfa_impl_guards.py
```

The device test uses native quantization and CPU indexing as the reference.
For Q and live K descales separately, at least 99% of FP32 values must satisfy
`rtol=2^-10` and `atol=2^-16` combined, with maximum absolute error at most
0.01. INT8 payloads, untouched slots and padding must match byte for byte.
Replay changes the data and slots and checks that invalid destinations leave
the packet untouched.

## Example

```python
from vllm_ascend.ops.triton.qfa_quant_cache import qfa_quant_cache

# Inside a cache-producing step, with indices from _step_slot_index.
q_int8, q_descale_nt = qfa_quant_cache(
    q, k, v, v_scale, pages, offsets, k_nz, k_descale, v_nz
)
```

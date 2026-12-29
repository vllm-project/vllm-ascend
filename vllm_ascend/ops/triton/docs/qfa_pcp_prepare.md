# QFA INT8 prefill and PCP cache replication

## Description

- **Function** — Quantize local KV and scatter K, K descale and V into each receiver's PA_NZ packet.
- **Formula** — For each Q or K token and head, let `a = max(abs(x))`. Store `a / 127` in FP32 and `round(x * 127 / max(a, 1e-30))` clipped to [-127, 127] in INT8. For V, divide by the calibrated per-head scale, round to nearest even and saturate to [-128, 127].
- **Algorithm flow** — Serving assigns all vector programs to KV quantization and local and peer writes. A tile covers eight rows of one head. Eight consecutive slots in one page use 256-byte stores per fragment. For other tiles, the kernel checks each physical slot before writing all eight 32-byte fragments of that row and its FP32 K descale. It skips padding and out-of-range slots. After publication, the caller uses native Q quantization and transposes the descales to NT layout.
- **Supported modes** — A3, single trusted host, BF16 inputs, INT8 QFA, TP1, PCP2, no graph capture or sleep. PCP4 and serial scheduling controls are benchmark-only.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query | Input | Local queries, U actual rows | BF16 | [U, 32, 256] |
| key, value | Input | Local padded KV, T rows | BF16 | [T, 2, 256] |
| v_scale | Input | Positive per-head calibration | FP32 | [2] |
| addresses | Input/Output | Local then peer packet base addresses. Underlying caches are mutated | INT64 | [2] |
| slots | Input | Physical destinations of this sender's rows in receiver rank order | INT32 or INT64 | [2, T] |
| rank | Attribute | Local PCP rank | int | scalar |
| pages, block, pitch | Attribute | Page count, tokens per page and physical bytes per page | int | scalars |
| programs | Attribute | Q and KV program counts. Serving passes (0, vector core count) | int pair | N/A |
| out | Output | Optional benchmark Q and NT descales. Serving allocates neither and returns (None, None) | INT8, FP32 | [U, 32, 256], [32, U] |

## Constraints

The caller owns the mappings and the original allocation for the lifetime of queued work. Each receiver stores K and V as [pages, 2, 8, block, 32] with [pages, 2, block, 1] FP32 K descales between them. The physical stride may include trailing padding. All peers must agree on page geometry. Slot -1 suppresses a write. Every valid destination has exactly one sender. The head and channel dimensions of each input must be packed. The token stride may include other projection outputs. U can be zero and cannot exceed T.

The attention implementation gathers the receiver slot tables on the PCP group once per step, retaining the sender column. Each layer uses a device AllReduce after the kernel to order remote writes before cache notification and QFA. If IPC setup fails, the group uses collective exchange and local scatter. The operator never retries after launching stores. Token lengths are runtime parameters. Projection strides, page geometry and program counts specialize the kernel.

## Origin and Differences

- **Origin** — Shared implementation for the PCP QKV benchmark and the serving backend.
- **Differences** — Serving reads actual receiver slots, including tails, and uses a separate padded KV length. Only the standalone controls run Triton Q programs and write NT descales directly. The QFA reader and its block table remain unchanged.

## Test Cases

Run the single-device reference against two separate cache replicas, then test transport and serving as described in the [benchmark instructions](../../../../benchmarks/pcp_qkv/README.md).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qfa_pcp_prepare.py
pytest -q tests/ut/attention/test_qfa_pcp2.py
```

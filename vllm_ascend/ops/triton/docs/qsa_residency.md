# QSA HiSparse MXFP8 group refill and page transfers

## Description

- **Function** — [QSA offload](../../../models/qwen4_exp/hisparse_offload.py) calls [`qsa_refill_groups` and `qsa_refill_pages`](../qwen4_exp/qsa_residency.py) to move KV between registered host memory and native GBSA pages. Both update their destination and counters in place and return `None`.
- **Formula** — Each page holds 32 four-token groups. For logical group `g`, the table column is `g // 32` and the group offset is `g % 32`. Each group transfers 1,024 K bytes, 1,024 V bytes and 32 dynamic K-scale bytes. A full page transfers `32 * 2080 + 1024 = 67584` bytes including static V scales.
- **Algorithm flow** — For decode, convert the last three token indices to group IDs by integer division by four. Filter to the cold interval and elect one writer per request and group across all query rows, including speculative rows. One writer per touched page restores the static V scales from device memory. For page transfers, copy all four planes of each mapped page in the requested direction. Neither path copies the final 2,048 padding bytes.
- **Supported modes** — Ascend 950 (A5), eager execution and graph replay, one local KV head of dimension 256.

## Parameters

Both wrappers take the common arguments below. Only `qsa_refill_groups` takes `compact`, `req_ids` and `v_scale`. Only `qsa_refill_pages` takes the optional keyword `offload`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `host`, `device` | Input or in-place output | Mapped host pages and native device pages. The destination is `device` unless `offload=True`. | UINT8 | Each `[pages, 128, 544]` with independent page counts and strides |
| `host_pages`, `device_pages` | Input | Physical page IDs for the two pools | INT32 | Matching `[requests, columns]`, unit column stride |
| `start`, `end` | Attribute | Table columns in the half-open interval `[start, end)` | `int` | Scalars |
| `stats` | In-place output | Accumulated host-to-device groups, host-to-device bytes, device-to-host bytes and missing mappings, in that order | INT64 | Contiguous `[4]` |
| `compact` | Input | LightningIndexerV2 group IDs followed by three token IDs. Negative entries are padding. | INT32 | `[rows, topk + 3]`, typically 515 columns |
| `req_ids` | Input | Request table row for each query. IDs outside the batch are ignored. | INT32 or INT64 | `[rows]` |
| `v_scale` | Input | Static per-channel V scale bytes | E8M0 | 256 contiguous elements |
| `offload` | Attribute | Copy device pages to host when true. Defaults to false. | `bool` | Scalar |

## Constraints

All tensors, including the mapped host view, must be addressable on the same NPU. Keep the mapping alive through replay and serialize counter updates on the execution stream. Page interiors are contiguous in K, V, K-scale and V-scale plane order. Base addresses and page strides must be four-byte aligned. The caller supplies disjoint destinations for distinct logical pages.

Require `0 <= start <= end <= columns`. An empty interval performs no transfers. Page copies skip a pair if either table entry is `-1`. Other invalid pairs increment the missing count. A selected group requires both mappings, so a missing page counts once per unique request and group, even for `-1`. A full refill adds 32 groups to the counters. The byte counts measure payload and exclude padding and locally restored V scales during group refill.

Capture uses fixed buffer geometry. The page tables and selections may change on replay. The group kernel specializes on selection width, tile size and parallelism. Warm the required variants and transfer directions before capture.

## Origin and Differences

These model-specific kernels use the [native MXFP8 cache layout](qsa.md). They transfer prefill pages and refill selected decode groups directly into the strided pages that GBSA reads. Repeated selections share a transfer within the call. The kernels retain no hit history across calls.

## Test Cases

Run on Ascend 950. The test checks host and device bytes, inter-page gaps, padding and all four counters against a CPU reference. It covers overlapping MTP selections, masked and out-of-range pages, both transfer directions and changing inputs during graph replay.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_residency.py
```

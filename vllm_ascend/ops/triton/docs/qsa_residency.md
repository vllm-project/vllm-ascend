# QSA HiSparse MXFP4 and MXFP8 group refill and page transfers

## Description

- **Function** — [QSA offload](../../../models/qwen4_exp/hisparse_offload.py) calls [`qsa_refill_groups` and `qsa_refill_pages`](../qwen4_exp/qsa_residency.py) to move KV between registered host memory and native GBSA pages. Both update their destination and counters in place. Group refill returns a Boolean mask of failed requests. Page transfer returns `None`.
- **Formula** — Each page holds 32 four-token groups. For logical group `g`, the table column is `g // 32` and the group offset is `g % 32`. A group transfer moves its K and V payloads plus 32 dynamic K-scale bytes. A full page also includes 1,024 bytes of static V scales.
- **Algorithm flow** — During decode, convert the last three token indices to group IDs by integer division by four. Filter to the cold interval and elect one writer per request and group across all query rows, including speculative rows. One writer per touched page restores the static V scales from device memory. Page transfers copy all four planes of each mapped page in the requested direction. Padding is left untouched.
- **Supported modes** — Ascend 950 (A5), eager execution and graph replay, one local KV head of dimension 256.

| Format | K or V bytes per group | Bytes per group read | Bytes per full page read or written | Padding bytes per page |
| --- | ---: | ---: | ---: | ---: |
| MXFP4 C4 | 512 | 1,056 | 34,816 | 0 |
| MXFP8 C8 | 1,024 | 2,080 | 67,584 | 2,048 |

## Parameters

Both wrappers take the common arguments below. Only `qsa_refill_groups` takes `compact`, `req_ids`, `v_scale` and `failed`. Only `qsa_refill_pages` takes the optional keyword `offload`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `host`, `device` | Input or in-place output | Mapped host pages and native device pages. The destination is `device` unless `offload=True`. | UINT8 | Each `[pages, 128, 544]` for C8 or `[pages, 128, 272]` for C4 with independent page counts and strides |
| `host_pages`, `device_pages` | Input | Physical page IDs for the two pools | INT32 | Matching `[requests, columns]`, unit column stride |
| `start`, `end` | Attribute | Table columns in the half-open interval `[start, end)` | `int` | Scalars |
| `stats` | In-place output | Accumulated host-to-device groups, host-to-device bytes, device-to-host bytes and missing mappings, in that order | INT64 | Contiguous `[4]` |
| `compact` | Input | LightningIndexerV2 group IDs followed by three token IDs. Negative entries are padding. | INT32 | `[rows, topk + 3]`, typically 515 columns |
| `req_ids` | Input | Request table row for each query. IDs outside the batch are ignored. | INT32 or INT64 | `[rows]` |
| `v_scale` | Input | Static per-channel V scale bytes | E8M0 | 256 contiguous elements |
| `failed` | In-place output | Set to one on any required group miss. The worker clears this flag once per step. | INT32 | One element |
| Return value of `qsa_refill_groups` | Output | Requests with a required group miss in this call | BOOL | `[requests]` |
| `offload` | Attribute | Copy device pages to host when true. Defaults to false. | `bool` | Scalar |

## Constraints

All tensors, including the mapped host view, must be addressable on the same NPU. Keep the mapping alive through replay and serialize counter updates on the execution stream. Page interiors are contiguous in K, V, K-scale and V-scale plane order. Base addresses and page strides must be four-byte aligned. The caller supplies disjoint destinations for distinct logical pages.

Require `0 <= start <= end <= columns`. An empty interval performs no transfers. Page copies skip a pair if either table entry is `-1`. Other invalid pairs increment the missing count. A selected cold group requires two positive, in-range page IDs. A missing page counts once per unique request and group, even for `-1`. A full refill adds 32 groups to the counters. The byte counts measure payload and exclude padding and locally restored V scales during group refill.

In mixed batches and decode without LRU, a failed group refill masks the affected request's KV length and page table before GBSA. This covers all speculative queries sharing the group and their implicit tails. Other requests keep their own visibility. The worker checks the shared flag before returning tokens.

Capture uses fixed buffer geometry. The page tables and selections may change on replay. The group kernel specializes on selection width, tile size and parallelism. Warm the required variants and transfer directions before capture.

## Origin and Differences

These model-specific kernels use the [native MX cache layout](qsa.md). They transfer prefill pages and refill selected decode groups directly into the strided pages that GBSA reads. Repeated selections share a transfer within the call. The basic refill kernels retain no hit history across calls.

The optional [LRU refill](../qwen4_exp/qsa_lru.py) reuses slots across pure decode steps.
It accepts a contiguous per-state queue of packed int32 entries, request
boundaries, scheduler state IDs and one activation flag per request.
A zero or negative page ID is invalid on this path. An inactive request
keeps identity mapping while its cold interval is still being written.
The map uses negative one-based physical group slots for successful
refills and hits, zero for identity mapping and a positive value for a failed refill.
GBSA remaps only after sorting logical groups to preserve the accumulation order.
Each row supplies 512 explicit four-token group indices. The three trailing
columns describe residual tokens which GBSA reads in place. MTP2 and MTP3
can therefore select at most 1536 and 2048 distinct groups per request,
respectively. The queue is scoped to one request and layer. Importing a
prefix invalidates the old queue for that scheduler slot. A failed copy
invalidates the slot for retry and sets a shared int32 failure flag.
The worker clears this flag once per step. GBSA input preparation masks
the affected query, and the worker rejects the step before delivering
its output. The six counters extend the basic four with hit and temporary
overflow group counts.

## Test Cases

Run on Ascend 950. The tests check C4 and C8 page transfers in both directions, masked and out-of-range pages, and overlapping MTP selections. Graph replay exercises failed-copy retry, LRU eviction and temporary overflow. The GBSA check verifies that remapping preserves logical sort order.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_residency.py
```

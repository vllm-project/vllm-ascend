# KVTC packing and dequantization

## Description

The [KVTC codec](../kvtc_codec.py) converts grouped PCA coefficients to and from the CPU offload format. The [dispatcher](../../../kvtc/quantization.py) calls CANN for asymmetric quantization. For each integer bucket, `FusedCodec.pack` transposes the payload from token-major to group-major order and writes the scale and negated native offset in token-major order. A constant row uses zero codes, unit scale and the original value as its offset.

`FusedCodec.decode` reads each bucket, sign-extends 4-bit or 8-bit codes and reconstructs the projected features using `(q + offset) * scale`. It copies BF16 features directly and zeroes any padding required by the reconstruction matrix. Neither operation performs the PCA matrix multiplication or the host transfer.

## Parameters

Here B denotes the block count, T the tokens per block, G the groups in the current bucket, W their width and M the total number of integer groups.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `layout`, `device` | Attribute | Ordered group descriptors and target NPU | QuantLayout, torch.device | Host objects |
| `values` | Input | Original projected values for constant detection | BF16 | B × T × G × W, contiguous |
| `q` | Input | CANN codes, eight INT4 values per packed word or one INT8 per byte | INT32, INT8 | Flattened rows of W/8 or W |
| `scale`, `offset` | Input | Native parameters before conversion | FP32 | B × T × G elements |
| `group`, `count` | Attribute | First group and number of groups in the bucket | Group descriptor, int | Host objects |
| `out` (pack), `buffers` (decode) | Output, input | Per-type payloads and shared scales and offsets | INT32, INT8, BF16, FP16 metadata | B × payload elements, metadata B × T × M |
| `out` (decode) | Output | Padded coefficients for reconstruction | BF16 | B × T × padded feature count |

## Constraints

- Ascend A2 with Triton enabled, T = 128 and at least one INT4 group.
- Supported widths are 8, 16, 64, 256 and 1024 for INT4, 16, 64 and 256 for INT8, and 2 for BF16.
- The dispatcher checks contiguity, zero storage offsets and signed 32-bit indexing. It uses grouped operations for ineligible calls.
- At startup a two-block comparison checks the payload, metadata and reconstruction against the native path before enabling fused execution. A failure logs a warning and leaves the native codec active.

## Origin and Differences

This implementation combines KVTC layout conversion and constant handling in the pack kernel. Decode writes directly into the reconstruction buffer. Both paths use the same calibration schema, CANN quantizer and CPU representation.

## Test Cases

Run the [A2 parity tests](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_kvtc_codec.py) from the repository root with Triton installed.

```bash
python -m pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_kvtc_codec.py
```

The cases compare encoded bytes and decoded values for mixed-width layouts, constant rows and partial batches, including a 2,914-feature key layout.

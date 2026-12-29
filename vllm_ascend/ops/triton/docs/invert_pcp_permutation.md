# invert_pcp_permutation

## Description

- **Function** — Build the inverse token order and validity mask for recurrent prefill context parallelism (PCP).
- **Formula** — For each live logical row `i`, set `scatter[restore[i]] = i` and `valid[restore[i]] = True`.
- **Algorithm flow** — Each program reads up to 512 physical positions. The two stores share the destination offset. An empty input launches no kernel. Unwritten padding retains its initial value.
- **Supported modes** — NPU eager metadata builds. CPU, full graph and capture use the existing PyTorch path.

## Parameters

All parameters are required. The wrapper returns `None` and updates both outputs in place.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| restore | Input | Logical to physical row map | int64 | [N], contiguous or strided |
| scatter | Output | Physical to logical row map | int64 | Contiguous [C] |
| valid | Output | Live physical rows | bool | Contiguous [C] |

## Constraints

All tensors must reside on the same NPU with distinct storage. The caller zeros both outputs before launch.
The input is a partial permutation with distinct entries in `[0, C)` and `0 <= N <= C`.
The grid depends on N. N and C are runtime scalar arguments. Only the tile size is explicitly constexpr.
The caller reuses the result across compatible groups within the same eager metadata build.

## Origin and Differences

- **Origin** — The two `scatter_` calls in `PCPRecurrentMetadataBuilderMixin._attach_pcp`.
- **Differences** — One kernel computes both outputs and generates logical offsets and true bits without allocating a tensor of ones.

## Test Cases

Compare both outputs exactly with a CPU inverse permutation, including an empty input, tile boundaries and padding.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_prepare.py -k invert_pcp_permutation
```

## Example

With `restore = [0, 3, 1]` and capacity 4, the result is `scatter = [0, 2, 0, 1]` and `valid = [True, True, False, True]`.
The mask distinguishes the first logical row from an unused physical slot.

# quantize_pcp_kv and scatter_pcp_kv

## Description

The QFA INT8 writer quantizes strided K and V directly into the buffer sent to
the prefill context parallel (PCP) group. One AllGather exchanges the new rows.
A second kernel reads the rank packets and writes K, V and the K descale into
the existing PA_NZ pages. Q and its sequence lengths stay local.

For each token and KV head, let `a = max(abs(K))`. The K descale is
`a * (1 / 127)`. Quantized K uses `round(K * (127 / max(a, 1e-30)))`.
V uses `clamp(round(V / v_scale[head]), -128, 127)`. Both round to nearest
with ties to even in FP32.

Each rank writes two segments in one allocation. The first holds the rows to
exchange. The second holds an optional replicated decode prefix, retained
locally. Within each segment the sections are contiguous INT8 K, INT8 V,
then FP32 K descales. They occupy `H * (2 * D + 4)` bytes per token. For a
prefix of P rows, received row i from rank r uses slot `r * T + P + i`.
Prefix row j uses slot j once. Negative slots are skipped. No rank-major
tensor is flattened across disjoint sections or copied to unpack the payload.

The kernels target A2/A3 eager and graph execution. Token counts and prefix
lengths are runtime values. The presence of a prefix, input and page strides,
local head geometry and tile size specialize the kernels.

Each kernel launches at most one program per detected vector core. Quantization
groups 16 token-head pairs per task. Scatter uses the PCP row budget to select a power-of-two
tile size from the available vector cores, UB capacity, head dimension and K/V
payload widths. Each rank and the local prefix have independent tail masks.
Programs stride by the grid size until all tasks finish.

## Parameters

| Parameter | Direction | Shape and type | Meaning |
| --- | --- | --- | --- |
| key, value | Input | [T, H, D] BF16 or FP16 | Local padded rows, explicit strides |
| v_scale | Input | H contiguous FP32 values | Calibrated positive per-head scales |
| prefix | Input | int | Number of leading replicated rows |
| send, local | Output | Flat INT8 views | Exchanged segment and optional prefix |
| packet | Input | Flat INT8 | AllGather of send in rank order |
| rows | Input | int | T, the original local padded extent |
| slots | Input | [PCP × T] integer | Expanded rank-major slot mapping |
| kv_cache | Output | PA_NZ K, FP32 K descales, PA_NZ V | Page-strided views updated in place |

## Constraints

Use the existing INT8 cache geometry with D a power of two from 32 through
256. K and V share the same cache strides. Each valid slot must belong to an
allocated page and have a unique writer. Each participant uses the same T,
H, D and P. Fully replicated decode bypasses both kernels and communication.

## Origin and Differences

The local QFA writer uses native per-token K and per-head V quantization and
three cache scatters. PCP fuses the quantization and packet stores, then the
three cache writes. The wire format is independent of the paged cache pitch.

## Test Cases

Compare the full raw cache with the native quantization reference, including
page padding, negative slots, multiple heads, mixed decode, noncontiguous
sources and batches with more tasks than vector cores.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qfa_kv_scatter.py -k pcp
```

## Example

For two ranks with three rows each and one replicated decode row, each rank
sends two rows. The four received rows write slots at indices 1, 2, 4 and 5.
The local prefix writes index 0. Index 3 is its duplicate.

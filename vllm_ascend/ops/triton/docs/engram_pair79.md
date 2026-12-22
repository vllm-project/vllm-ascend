# Engram pair79 lookup

## Description

- **Function** — [`lookup_pair79`](../engram_pair79.py) reads the local hash heads of a private, registered Engram table directly from host memory. It writes BF16 vectors into caller-owned output on the current NPU stream.
- **Formula** — Let `D` be the ascending 79-value INT8 alphabet, `p[j]` the 13-bit code for pair `j` and `s[g]` the exact FP16 scale for group `g`. Columns `2j` and `2j+1` contain `D[p[j] // 79] * s[j // 16]` and `D[p[j] % 79] * s[j // 16]`, respectively.
- **Algorithm flow** — Read the ID for one token and local head. Convert the local row number to a 64-bit byte offset into the contiguous mapping. Read 224 bytes, reconstruct the 128 pair indices, gather both values of each pair and apply the eight group scales. A nonlocal ID reads a safe row and writes positive zero.
- **Supported modes** — Atlas A2, DeepSeek V4.1 private Host/UVA INT8 tables, eager execution and NPU graph replay.

## Parameters

All parameters are required. `T` counts tokens, `H` counts visible hash heads, and `R = vocab_end - vocab_start`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `buf` | Input | Private, registered rows packed by `engram_pair79_pack` | `HostUvaBuffer` | Contiguous CPU uint8 `[R, 224]` and NPU int64 base pointers |
| `lut` | Input | Pair dictionary and precomputed bit selectors from `pair79_dictionary` | FP16 | Contiguous NPU `[8192, 2]` |
| `ids` | Input | Global row IDs, including nonlocal IDs | INT32 or INT64 | NPU `[T, H]`, inner stride 1 |
| `head_start` | Attribute | First local column in `ids` | int | Scalar |
| `local_heads` | Attribute | Number of local columns to write | int | Scalar |
| `pad_heads` | Attribute | Output head stride per token | int | Scalar |
| `output` | Output | In-place destination, also returned | BF16 | Contiguous NPU `[T * pad_heads, 256]` |
| `vocab_start` | Attribute | First row ID in this shard, inclusive | int | Scalar |
| `vocab_end` | Attribute | End of the shard, exclusive | int | Scalar |

## Constraints

- Require `0 <= vocab_start < vocab_end`, `0 <= head_start`, `head_start + local_heads <= H` and `0 < local_heads <= pad_heads`. Padding heads remain untouched. Zero tokens launch no kernel.
- Input and output offsets within `ids` and `output` must fit signed 32-bit indexing. The host mapping uses 64-bit addressing. The loader validates the alphabet and raw E8M0 exponents in `[113, 136]` before lookup.
- All device tensors must reside on the same NPU. The owner must keep the mapping, its pointer tensor, dictionary, IDs and output at stable addresses through the last graph replay. The output must be separate from the inputs.
- The grid uses at most one program per vector core. For `C` vector cores and `N = T * local_heads`, each program reads one row when `N <= C`. Larger launches use a strided loop, grouping four reads at `N >= 4C` and six at `N >= 18C`. A final loop covers the remaining rows.
- The kernel selects the four- or six-row loop at runtime. `rows`, `start` and `end` use `do_not_specialize` so changing batch size or shard bounds within the same integer type can reuse one compiled variant. ID stride, head layout and vector core count remain compile-time parameters. Pointer dtypes, alignment, scalar types and compiler options can also affect JIT variants. No standalone warmup is registered. Use the same wrapper before capture and during capture.

## Origin and Differences

- **Origin** — Ascend-specific implementation for the packed layout consumed by [DeepSeek V4.1 Engram](../../../models/deepseek_v41/engram/embedding.py).
- **Differences** — The [plain lookup](../engram_lookup.py) can read separate code and scale buffers. This path reads the pair indices and scales together and reuses a dictionary across rows. It requires a single private mapping and leaves the existing plain dispatch unchanged.

## Test Cases

The [single-card test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_pair79.py) checks all 6,241 pairs in every position against original INT8 codes and E8M0 scales. It compares BF16 bit patterns exactly and covers strided TP8-style ID slices, large global IDs, invalid IDs, padding, dispatch boundaries and graph replay with changed IDs. It also checks that varying the batch size and shard bounds with a fixed layout compiles one variant.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_pair79.py
```

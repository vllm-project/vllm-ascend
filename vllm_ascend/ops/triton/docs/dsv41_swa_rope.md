# DeepSeek V4.1 SWA RoPE and cache scatter

## Description

- **Function**: Apply interleaved partial RoPE to BF16 SWA KV rows and write them directly to the paged cache. `AscendDSAV41Impl._try_store_swa_with_rope` selects this path for native caches; unsupported layouts use the existing rotary and scatter operators.
- **Formula**: Preserve the non-rotary prefix. For the rotary tail, compute `x * cos + rotate_interleaved(x * sin)` in FP32, then cast to BF16. Negative page or offset coordinates leave the cache unchanged.
- **Algorithm flow**: A persistent grid processes rows with a grid-stride loop. The grid is capped at `max(4, vector_cores // 5)` to bound background vector work independently of the runtime stream limit. Writes change only the addressed cache rows.
- **Supported modes**: Native BF16 caches on applicable Ascend NPUs. The motivating workload is DeepSeek V4.1 on Ascend 910C; cross-device execution, ACL graph capture, model accuracy, and performance remain to be validated on hardware.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `kv` | Input | Normalized KV rows, `[T, D]` | BF16 | ND |
| `cos`, `sin` | Input | Rotary tables, `[T, 1, 1, R]` | FP32 | ND |
| `cache` | Input/Output | Paged SWA cache, `[pages, block_size, 1, D]` | BF16 | ND |
| `slots` | Input | Page/offset coordinates, `[T, 2]`; negative coordinates are PAD | INT32 or INT64 | ND |
| `head_dim`, `nope_head_dim` | Attribute | Full width and preserved prefix width; `R = head_dim - nope_head_dim` | Integer | N/A |

## Constraints

All inputs share an NPU device. The rotary width is positive and even. KV, rotary tables, and cache have unit final stride; other strides are passed to the kernel. Rotary tables and slot mappings cover all KV rows. Coordinates must be within the allocated cache, and valid rows must have distinct destinations. The caller owns cache synchronization and records auxiliary-stream use of temporary inputs, including slot mappings.

The public wrapper is `store_swa_with_rope`; callers first check `can_store_swa_with_rope`. The production shape is `D=512`, `nope_head_dim=448`, and block size 128. Packed A5 cache writes and PCP cache publication retain their existing paths.

## Origin and Differences

- **Origin**: Model-specific fusion of the existing partial rotary and paged scatter operations.
- **Differences**: Avoids a separate rotated-KV intermediate and limits persistent vector programs. FP fusion is disabled to preserve the production reference's operation ordering. `num_tokens` does not specialize the kernel; shape-dependent widths, strides, dtypes, and compiler targets can create variants. Compilation counts and serving-time specialization still need hardware measurement.

## Test Cases

The NPU regression compares cache contents with the production rotary and scatter operators using `rtol=0, atol=0`, including PAD rows, page boundaries, token counts around the eight-program budget on 910C, and an auxiliary stream with independent main-stream work:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dsv41_swa_rope.py
```

These hardware cases have not been run in the macOS CPU maintenance environment. CPU tests cover guard selection, launch-grid limits, and stream lifetime bookkeeping; they do not establish 0-ULP NPU results. Model-level accuracy and matched baseline/candidate performance measurements are still required.

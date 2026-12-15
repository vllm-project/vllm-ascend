# gather_paged_field

## Description

- **Function**: Gather a byte-aligned field from logical positions in paged KV storage.
- **Formula**: slot = block_table[position // page_size] * page_size + position % page_size; output = cache[slot,start:end].
- **Algorithm flow**: Load/store 32-bit words, 16 rows per program; output is reinterpreted as bytes.
- **Supported modes**: Generic Triton entry points target Atlas A2/A3 and 950PR&950DT Products; model dispatch restrictions are described below. This move adds no hardware qualification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `cache` | Input | Dense byte rows [physical_rows,row_bytes] | uint8 | ND |
| `table` | Input | Shared [pages] or per-request [B,pages], dense page columns | integer | ND |
| `positions` | Input | Contiguous logical row IDs | integer | ND |
| `page_size, start, end` | Attribute | Page size and 4-byte-aligned byte interval | int | N/A |
| `output` | Output | Fresh byte field for each logical position | uint8 | ND |

## Constraints

The model dispatcher checks dense/aligned input storage. Invalid logical IDs must be masked before dispatch. Cache/table/positions are read-only. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: Target and draft now use the canonical target gather kernel. The aligned byte-field entry retains 16 rows per program and four warps; the same kernel also serves the target’s contiguous-page and strided packed-row readers. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

One row-strided per-request table with cross-page positions. Complete 656-byte C8 rows match exact CPU indexing and the input cache is unchanged. The canonical numerical test runs on an A5 NPU. CPU unit tests retain essential host behavior; they do not emulate the kernel. No full-model accuracy or performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_gather_paged_field.py::test_paged_fields_match_exact_bytes
```

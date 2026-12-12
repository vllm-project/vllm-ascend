# TileLang operator layout

TileLang operator implementations live under `vllm_ascend/ops/tilelang/`, with
their operator documents in `docs/`.

This inventory covers every non-`__init__.py` Python module under this package,
including launch wrappers, utilities, and TileLang kernel definitions.

Warmup uses the shared upstream JIT registry. The generic
`ascend_jit_warmup.py` stays at the package root.

## Adding or moving an operator

Paths below are relative to `vllm_ascend/ops/tilelang/`.

| Operator ownership | Implementation | Operator document |
| --- | --- | --- |
| Model-layer, attention, runner, or utility operator | `<operator>.py` or `<functional-dir>/<operator>.py` | `docs/<operator>.md` |

Use functional subdirectories when grouping related operators. Use the
[operator documentation template](docs/tilelang_description_specification.md)
for the operator document. When adding or moving a module, update this
inventory, production imports, warmup registrations, tests and mock targets,
and documentation examples and links together.

## Shared infrastructure

| Module | Purpose |
| --- | --- |
| [ascend_jit_warmup.py](ascend_jit_warmup.py) | Ascend `VllmTileLangJitKernel` adapter with NPU device ownership and ACL Graph capture checks. |

## Operators

| Module | Production callers | Documentation |
| --- | --- | --- |
| [candidate_block_max.py](candidate_block_max.py) | DeepSeek V4.1 C1 indexer | [Candidate block scores](docs/candidate_block_max.md) |
| [candidate_compact_lengths.py](candidate_compact_lengths.py) | DeepSeek V4.1 C1 indexer | [Visible token counts](docs/candidate_compact_lengths.md) |
| [restore_candidate_indices.py](restore_candidate_indices.py) | DeepSeek V4.1 C1 indexer | [Logical token indices](docs/restore_candidate_indices.md) |
| [qsfa_nope_prefill.py](qsfa_nope_prefill.py) | GLM-5.3-Flash SFA prefill | [Packed FP8 QSFA](docs/qsfa_nope_prefill.md) |
| [qsfa_nope_ordered_prefill.py](qsfa_nope_ordered_prefill.py) | Packed FP8 QSFA launcher | [Packed FP8 QSFA](docs/qsfa_nope_prefill.md) |
| [qsfa_nope_common.py](qsfa_nope_common.py) | Packed FP8 QSFA kernel | [Packed FP8 QSFA](docs/qsfa_nope_prefill.md) |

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
| [candidate_blocks.py](candidate_blocks.py), [_candidate_blocks.py](_candidate_blocks.py) | DeepSeek V4.1 C1 indexer | [Candidate block selection](docs/candidate_blocks.md) |

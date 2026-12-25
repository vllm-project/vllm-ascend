# Triton and TileLang Operators

## Triton Operators

When adding, modifying, or reviewing Triton operators, follow the [Triton operator contribution guidelines](../../docs/source/developer_guide/contribution/triton_operators.md) for deliverables, functionality, accuracy, performance, and code quality.

Contributors and reviewers must check:

- The documented interface, production integration, and compatibility across applicable devices.
- Operator and model accuracy and performance evidence, with test coverage appropriate to framework-wide or model-specific use.
- Public wrapper usage, documented side effects, and JIT specialization and recompilation risks.
- When warmup is used, required variants, registration in the selected component's active registry window, and reuse of the same wrapper for runtime calls.

For warmup integration or changes, read [Triton JIT warmup on Ascend](../../docs/source/developer_guide/Design_Documents/triton_jit_warmup.md) for the startup flow, registration locations, and validation steps.

---

## TileLang Operators

Follow the [TileLang contribution guide](../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md) when adding, changing or reviewing an operator, its callers or its tests.

Before editing, trace a representative input from the production caller through the public wrapper to the output or state update. Identify which component owns fallback and where the first caller-visible write occurs. Keep TileLang eligibility and specialization rules in the operator. Callers coordinate shared input preparation, communication and state management.

Apply the checks relevant to the change.

- Standalone operators can live at the package root. Group related implementations by function or algorithm family. A single production caller does not justify a model-specific directory.
- Use only the [TileLang Ascend DSL](../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md#tilelang-dsl-requirements) for new device logic. Do not extend handwritten device helpers or patch compiler output.
- Check the [operator inventory](tilelang/README.md), [documented interface](tilelang/docs/tilelang_description_specification.md) and supported devices against the production path. Match the `torch.compile` schema, FakeTensor behavior and declared mutations to the actual outputs, aliases and writes.
- For 950PR&950DT Products, check the Cube/Vector split, L0C-to-UB transfer via `T.dual_copy` or workspace staging, and buffer lifetimes. Trace indexing changes through the last valid write of a boundary tile. Check accumulation and casts against an independent reference.
- Follow the [JIT warmup guide](../../docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md). Use `HAS_TILELANG` for package detection and defer compiler imports. Register the selected `AscendTileLangJitKernel` in the active `JitWarmupRegistry` window. For each warmed key, verify that runtime calls reuse the same wrapper and executable without recompiling. Never compile during graph capture.
- In [dispatch tests](../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md#testing), use call counts or a trace to verify which implementation ran under default settings. A correct output alone can hide fallback. Check that a declined call leaves inputs and state intact and triggers fallback exactly once. For recurrent updates, verify that the next call consumes the written state without a reset.

Before submitting, apply the [TileLang review checklist](../../.github/agent-review/L2/tilelang/checklist.md) to the final diff. Show the author which input exercises the change and which assertion would catch a regression. Report the tested revision, commands, results and remaining gaps. Distinguish forced runs from default dispatch and CPU checks from NPU execution. Report accuracy and performance separately for the operator and the model. Never attest to human review or approval on someone else's behalf.

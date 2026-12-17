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

When adding, modifying, or reviewing TileLang operators, follow the [TileLang operator contribution guidelines](../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md) for deliverables, functionality, accuracy, performance, and code quality.

Contributors and reviewers must check:

- The documented interface (`vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md`), package layout (`vllm_ascend/ops/tilelang/README.md`), `torch.compile` schema and FakeTensor registration, and compatibility across applicable devices.
- Operator and model accuracy and performance evidence, with single-card accuracy tests under `tests/e2e/nightly/single_node/ops/tilelang/test_<operator>.py` and CPU unit tests under `tests/ut/model_executor/warmup/` when applicable.
- 950PR&950DT Products kernel design: Cube/Vector (`T.SimtVF`/`T.SimdVF`) split, L0C-to-UB (`T.dual_copy`) vs workspace staging, persistent workspace allocation, and JIT specialization and recompilation risks.
- Lazy compiler imports (`HAS_TILELANG` for package detection), `AscendTileLangJitKernel` registration in the active `JitWarmupRegistry` window, and reuse of the same wrapper for runtime calls.

For warmup integration or changes, read [TileLang JIT warmup on Ascend](../../docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md) for the startup flow, registration locations, and validation steps.

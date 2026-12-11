# Operator contribution quality bar

This page defines the quality bar for low-level operator contributions:
Triton kernels and TileLang kernels. This page states the requirements once, so the
Triton and TileLang pages do not restate them and drift apart. Authors use it
to prepare a PR, reviewers use it to judge one.

Backend-specific content stays on the backend pages: deliverable paths, the
upstream kernel override contract, the specialization model, coding
guidelines and testing commands in
[Contributing Triton operators](triton_operators.md), and the CustomOp and
`torch.compile` registration, JIT wrapper, 950 kernel design, dependencies
and testing in
[Contributing TileLang operators](contributing_tilelang_operators.md).

## Who this is for

- Authors of a new Triton or TileLang operator, an upstream kernel override,
  or a rework of an existing operator.
- Reviewers of such PRs, including the AI review checklists under
  `.github/agent-review/` (see [AI code review](../../community/ai-review.md)).

Repository-wide PR requirements outside the operator itself are in the
[contribution guide](index.md).

## Objectives

An operator contribution meets quality requirements in four areas:

1. **Functionality:** The operator implements the documented inputs, outputs
    and behavior, and preserves that behavior on every applicable device the
    project supports. It is not restricted to one device: optimization for
    one device keeps functionality and correctness on the others, through
    supported dispatch or an existing fallback.
2. **Accuracy:** Operator outputs match an independent reference
    implementation and model results match the baseline, under the
    [reference accuracy criteria](#reference-accuracy-criteria).
3. **Performance:** Performance optimization PRs improve over a measured
    baseline. Every other PR avoids unjustified regressions; new
    functionality may accept an end-to-end regression, quantified and
    explained.
4. **Clean code:** The implementation is readable and maintainable, compiles
    with the minimum set of variants the workload needs, declares every
    external effect, and follows the
    [clean code baseline](#clean-code-baseline).

## What your PR must include

### Files

- [ ] PR description.
- [ ] Source files and a public Python wrapper under the backend package,
      `vllm_ascend/ops/triton/` or `vllm_ascend/ops/tilelang/`.
- [ ] Markdown operator document named after the operator, filled in per the
      backend template (`vllm_ascend/ops/triton/docs/triton_description_specification.md`
      or `vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md`)。
      exact paths and placement rules on the backend pages.
- [ ] Test files: single-card operator tests and, when applicable, CPU unit
      tests and warmup unit tests; exact locations on the backend pages.
- [ ] Repository-wide deliverables: see the [contribution guide](index.md)
      and [release note guide](https://github.com/vllm-project/vllm-ascend/blob/main/release_notes/README.md).

### Statements the PR description must make

- [ ] Functionality, inputs and outputs, production callers, and whether the
    operator is framework-wide or model-specific.
- [ ] Motivation, such as model support, a bug fix, a performance
    optimization, or temporary compatibility. A temporary implementation
    states its replacement and removal plan.
- [ ] Cross-device compatibility, backed by the actual validation results:
    name the devices exercised and the inputs used.
- [ ] Operator accuracy results against a reference implementation.
- [ ] Model accuracy results against the baseline: name the evaluation
    dataset (for example GPQA) and record the dataset revision, prompt
    template, sampling settings and seed.
- [ ] Operator and model performance results against the baseline, with the
    comparison conditions of [Performance evidence](#performance-evidence).
- [ ] A recompilation risk assessment per
    [JIT specialization and recompilation risk](#jit-specialization-and-recompilation-risk).

## Functionality

- [ ] The implementation matches the documented inputs, outputs and behavior,
    including dispatch conditions for hardware, dtype, shape, strides and
    configuration.
- [ ] The operator document matches the implementation and identifies the
    reference implementation, the applicable accuracy criteria and the test
    entry points.
- [ ] The operator is integrated into the corresponding model or shared
    operator call path: an entry in the `vllm_ascend/triton_kernel_overrides.py`
    override table for Triton kernels replacing upstream kernels, or an
    existing CustomOp or attention entry point otherwise.
- [ ] Where the integration goes through `torch.compile`, the PR provides the
    operator schema, FakeTensor implementation and mutation declarations.

## Accuracy evidence

- [ ] Tests cover all declared input categories and relevant boundaries,
    including shapes, dtypes and layouts.
- [ ] For a framework-wide operator, tests cover the general interface and
    representative real shapes from applicable models. For a model-specific
    operator, tests cover the real shapes and parameter combinations
    reachable in the target models under the declared configurations.
- [ ] Representative cases and boundaries are parameterized, without
    redundant cases.
- [ ] Where the operator mutates inputs or external state, tests check the
    mutation across successive invocations, not only the returned output.
- [ ] Comparisons match the output semantics: data-movement outputs and
    integer or index outputs (indices, flags, counts) are compared exactly。
    floating-point outputs use the criteria below.

Use the [reference accuracy criteria](#reference-accuracy-criteria) below
for the floating-point outputs.

### Reference accuracy criteria { #reference-accuracy-criteria }

- **Absolute tolerance (`atol`)**: a fixed error allowance, including when the reference is near zero.
- **Relative tolerance (`rtol`)**: an error allowance proportional to the absolute reference value.

Compare each output element `actual_i` with its reference `golden_i`:

$$
\left|\mathrm{actual}_i-\mathrm{golden}_i\right| \leq \mathrm{atol}+\mathrm{rtol}\cdot\left|\mathrm{golden}_i\right|
$$

| Output dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| FP16 | $2^{-9}$ | $2^{-9}$ | 0.1 |
| BF16 | $2^{-6}$ | $2^{-6}$ | 1 |
| FP32 | $2^{-10}$ | $2^{-16}$ | 0.01 |

Both conditions must hold:

1. At least 99% of elements satisfy the combined tolerance.
2. The maximum absolute error across all elements does not exceed the corresponding limit.

The maximum-error rule is $\max\left(\mathrm{fixed\_limit},\;32\cdot\mathrm{ULP}_{1.0}\right)$, where $\mathrm{fixed\_limit}$ is the Maximum absolute error listed for the output dtype in the table and $\mathrm{ULP}_{1.0}$ is the unit in the last place at 1.0 for that dtype.

## Performance evidence

- [ ] A performance optimization PR shows improvement over the baseline.
    Any other PR states why an end-to-end regression is justified and
    quantifies it on the target workload. Model results may be reported as
    percentage changes rather than absolute figures.
- [ ] Every comparison states the benchmark shape and dtype, the hardware,
    the software versions, the inputs and model configuration, the baseline
    compared against, and the measurement methodology, so the numbers can be
    reproduced.
- [ ] Model performance is reported on a representative workload, identifying
    the latency or throughput metric (for example a GSM8K run reporting
    tokens per second).
- [ ] For operators that compile at runtime, cold compilation, cache
    restoration and steady execution are measured separately, and persistent
    workspace or graph-buffer memory costs are accounted for.

## Clean code baseline

- [ ] Naming: `snake_case` for functions, ordinary parameters and local
    variables; `UPPER_SNAKE_CASE` for constants and compile-time parameters.
    No unexplained magic numbers: use named constants or derived expressions,
    and explain the purpose and selection rationale of algorithm and tuning
    constants.
- [ ] Clear responsibility boundaries and comments explaining important
    design choices. When two kernels would duplicate the same computation,
    factor the shared part out or document why separate implementations are
    required.
- [ ] A public Python wrapper is the only entry point for callers: input
    validation, output allocation, grid or compile-key construction and
    tiling are encapsulated in it. Callers do not launch or compile kernels
    directly.
- [ ] Supported shapes, dtypes, layouts and in-place behavior are documented.
    Unsupported inputs are rejected or served by an existing documented
    fallback.
- [ ] No silent changes to caller-visible dtype, layout, contents or external
    state. Permitted in-place behavior is documented and tested.
- [ ] Compilation and execution errors retain their diagnostics.
- [ ] Warmup and runtime execution use the same launch or compile-key
    configuration rules.
- [ ] The backend-specific coding guidelines also apply:
    [Triton](triton_operators.md#triton-operator-coding-guidelines) and
    [TileLang](contributing_tilelang_operators.md#tilelang-operator-coding-guidelines).

## JIT specialization and recompilation risk

The PR description includes a recompilation risk assessment covering:

- [ ] **White-box analysis:** every key the kernel is compiled with —
    constexpr values, specialization controls, compile-key fields, compiler
    options — and why each is a key.
- [ ] **Black-box validation:** observed shapes and specialization or
    compile metadata on a representative workload, with compilation counts
    separated by startup and serving phases.
- [ ] Causes and mitigation of unnecessary variants, plus the compilation
    conditions that remain.

Reduce unnecessary specialization before warming up the required variants.
Where warmup is used:

- [ ] Source files include the wrapper and the registration site for the
    required variants.
- [ ] Test files cover the key space, the registration windows and runtime
    coverage.
- [ ] The operator document describes warmup scope and related configuration.

For integration, see the upstream
[vLLM JIT kernel warmup guide](https://docs.vllm.ai/en/latest/contributing/jit_kernel_warmup/)
and the Ascend design documents for
[Triton](../Design_Documents/triton_jit_warmup.md) and
[TileLang](../Design_Documents/tilelang_jit_warmup.md). For what creates a
new specialization or compile key, see the backend models:
[Triton specialization and recompilation](triton_operators.md#jit-specialization-and-recompilation)
and
[TileLang specialization and recompilation](contributing_tilelang_operators.md#jit-specialization-and-recompilation).

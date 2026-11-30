# Contributing Triton operators

## Deliverables checklist

- [ ] PR description.
- [ ] Source files.
- [ ] Markdown operator document: `vllm_ascend/ops/triton/docs/<operator>.md`.
- [ ] Test files: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/`; warmup unit tests, when applicable: `tests/ut/model_executor/warmup/`.
- [ ] Repository-wide deliverables: see the [contribution guide](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/contribution/index.html) and [release note guide](https://github.com/vllm-project/vllm-ascend/blob/main/release_notes/README.md).

## Overall objectives

Triton operators merged into the project should meet quality requirements in four areas:

1. **Functionality:** Implement the required functionality and preserve compatibility across applicable devices supported by the project.
2. **Accuracy:** Meet operator-level and model-level accuracy criteria.
3. **Performance:** Performance optimization PRs improve over the baseline. Other PRs avoid unjustified performance regressions.
4. **Clean Code:** Keep code readable and maintainable, use reasonable specialization, and avoid undeclared external side effects.

## Detailed requirements

Contributors must provide the following content in the deliverables before merge.

### Functionality

- [ ] The PR description includes:
    - [ ] Functionality, inputs and outputs, production callers, and whether the operator is framework-wide or model-specific.
    - [ ] Motivation, such as model support, a bug fix, performance optimization, or temporary compatibility. Temporary implementations include a replacement and removal plan.
    - [ ] Cross-device compatibility and actual validation results. Operators should not be restricted to one particular device; device-specific optimization preserves functionality and correctness on other applicable devices.
- [ ] The Markdown document follows the [operator template](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/docs/triton_description_specification.md), describing functionality, algorithm, parameters, constraints, origin and differences, and test entry points.
- [ ] The implementation matches the documented inputs, outputs, and behavior.
- [ ] The operator is integrated into the corresponding model or shared operator call path in vLLM-Ascend.

### Accuracy

- [ ] The PR description includes:
    - [ ] Operator accuracy results against a reference implementation.
    - [ ] Model accuracy results against the baseline on an evaluation dataset such as GPQA, with evaluation settings.
- [ ] Test files provide:
    - [ ] Coverage of all declared input categories and relevant boundaries.
    - [ ] For framework-wide operators, coverage of the general interface and representative real shapes from applicable models.
    - [ ] For model-specific operators, coverage of real shapes and parameter combinations reachable in the target models under the declared configurations.
    - [ ] Parameterized representative cases and boundaries, avoiding redundant cases.
- [ ] The Markdown document identifies the reference implementation, applicable accuracy criteria, and test commands.

See [Reference accuracy criteria](#reference-accuracy-criteria) in the appendix. Data movement and integer or index outputs require exact comparison as appropriate to their semantics.

### Performance

For non-performance PRs, avoid unjustified performance regressions. New functionality may justify a reasonable end-to-end regression; quantify and explain it. Model performance may be reported as percentage changes rather than absolute figures.

- [ ] The PR description includes:
    - [ ] Operator performance results against the baseline.
    - [ ] Model performance results on a workload such as GSM8K, identifying latency or throughput metrics.
    - [ ] Matching comparison conditions, including versions, devices, inputs, model configuration, and measurement methodology.

### Clean Code

- [ ] Source files meet these requirements:
    - [ ] Clear responsibility boundaries, reasonable reuse, and comments explaining important design choices. See [coding guidelines](#triton-operator-coding-guidelines).
    - [ ] Clear naming consistent with surrounding code. Operator documents are named after the operator and follow the [repository layout](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/README.md).
    - [ ] No silent changes to caller-visible dtype, layout, contents, or external state. Permitted in-place behavior is documented and tested.
- [ ] The PR description includes a recompilation risk assessment based on [JIT specialization and recompilation](#jit-specialization-and-recompilation):
    - [ ] **White-box analysis:** Parameter domains, specialization triggers, and justification for annotations such as constexpr and specialization controls.
    - [ ] **Black-box validation:** Observed shapes and specialization metadata on a workload such as GPQA, with compilation counts separated by startup and serving phases.
    - [ ] Causes and mitigation of unnecessary variants, plus remaining compilation conditions.
- [ ] Where warmup is used:
    - [ ] Source files include the wrapper and registration site for required variants.
    - [ ] Test files cover key space, registration windows, and runtime coverage.
    - [ ] The Markdown document describes warmup scope and related configuration.

Reduce unnecessary specialization before warming up required variants. See the upstream [vLLM JIT kernel warmup guide](https://docs.vllm.ai/en/latest/contributing/jit_kernel_warmup/) for integration. For Ascend registration and validation, see [Triton JIT warmup on Ascend](../Design_Documents/triton_jit_warmup.md).

## Appendix

### Reference accuracy criteria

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

The maximum-error rule is $\max\left(\mathrm{fixed\_limit},\;32\cdot\mathrm{ULP}_{1.0}\right)$, where $\mathrm{ULP}_{1.0}$ is the unit in the last place at 1.0 for the output dtype; use the explicit limits in the table.

### Triton operator coding guidelines

#### Naming

- Use `snake_case` for functions, ordinary parameters, and local variables, for example `hidden_size` and `num_tokens`.
- Use `UPPER_SNAKE_CASE` for constants and compile-time parameters, for example `BLOCK_SIZE`. Use `tl.constexpr` only when compile-time evaluation is needed.
- For Tensor arguments of a Triton kernel, prefer `xxx_ptr` names, for example `input_ptr` and `output_ptr`.
- Replace unexplained magic numbers with named constants or derived expressions. Explain the purpose and selection rationale of algorithm and tuning constants.

#### Public interface and integration

- Expose a Python wrapper; callers use it instead of launching the kernel directly.
- Encapsulate input handling, output allocation, grid calculation and tiling in the wrapper.
- Document supported shapes, dtypes, layouts and in-place behavior. Reject unsupported inputs or use an existing fallback.
- Use consistent launch-configuration rules for warmup and runtime execution.

#### Interface structure example

The following pseudocode shows the interface boundaries; it is not a runnable operator implementation.

```python
@triton.jit
def _your_op_kernel(input_ptr, output_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    ...


def your_op(input):
    # Validate inputs and prepare the output.
    ...
    # Select tiling and calculate the grid internally.
    ...
    _your_op_kernel[grid](
        input, output, num_elements, BLOCK_SIZE=block_size
    )
    return output
```

Callers import and use the public entry point:

```python
from path.to.your_op import your_op

output = your_op(input)
```

### JIT specialization and recompilation

A new specialization requires compilation when no reusable artifact is cached. The table covers ordinary Tensor and scalar arguments; exact specialization rules depend on the Triton version and backend.

| Input or configuration | Specialization trigger |
| --- | --- |
| `tl.constexpr` | Compile-time value changes. |
| Tensor dtype | Pointer element type changes. |
| Tensor address | Alignment class changes; the full address is not the key. |
| Tensor shape / stride | Changes affect separately passed scalars, constexpr values, alignment or compiler options. |
| Runtime integer | Inferred type or default specialization class changes, such as exact `1`, multiples of `16`, or other values. |
| Runtime float / bool | Type changes; values alone do not specialize unless passed as constexpr. |
| Optional argument | Switching between `None` and a Tensor changes the signature. |
| Compiler options | Effective compilation settings change. |

Changing only Tensor contents or the launch grid does not create a new specialization. Source, compiler, target and cache-state changes can also affect artifact reuse.

Specialization controls:

- `do_not_specialize`: suppress value/alignment specialization for selected runtime arguments; type differences and explicit constexpr values still matter.
- `do_not_specialize_on_alignment`: suppress alignment/divisibility specialization; other specialization remains.
- Validate accuracy and performance after reducing specialization, then use warmup for required variants.

An `autotune` key selects tuning cases. Retuning and loading a persistent cache are distinct from recompiling a kernel.

References: [Triton JIT API](https://triton-lang.org/main/python-api/generated/triton.jit.html), [autotune API](https://triton-lang.org/main/python-api/generated/triton.autotune.html), [triton-ascend JIT implementation](https://github.com/Ascend/triton-ascend/blob/main/python/triton/runtime/jit.py), [backend specialization](https://github.com/Ascend/triton-ascend/blob/main/python/triton/backends/compiler.py), [compilation cache](https://github.com/Ascend/triton-ascend/blob/main/python/triton/compiler/compiler.py).

## Memory checking Triton kernels

Use `tools/run_triton_memcheck.py` to check a single-process Python script or
pytest invocation. Install the CANN environment, triton-ascend and MindStudio
mssanitizer first. The runner requires a fresh output directory, enables Triton
instrumentation before imports, and uses a separate compilation cache. The device
argument is a physical device ID, which can differ from the card number shown by
`npu-smi`.

```bash
python tools/run_triton_memcheck.py \
  --device 0 --kernel-name memcheck_copy_control \
  --output-dir /tmp/triton-memcheck-good \
  -- tools/triton_memcheck_smoke.py
```

The runner disables the PyTorch NPU caching allocator **in the test child only**
using the existing `PYTORCH_NO_NPU_MEMORY_CACHING` setting. This makes allocation
lifetimes visible to the checker and avoids stale cross-launch ownership reports
when cached allocations are reused. These settings are diagnostic process
bootstrap controls; they add no vLLM configuration or environment variables.
Do not use instrumented runs as performance measurements.

Before accepting results for an operator, verify that the checker detects an
intentional invalid access:

```bash
python tools/run_triton_memcheck.py \
  --device 0 --kernel-name memcheck_copy_control \
  --output-dir /tmp/triton-memcheck-bad \
  -- tools/triton_memcheck_smoke.py --out-of-bounds
```

This command must exit nonzero and report an illegal 40-byte read. Run the control
only on a device authorized for testing. A checker that passes both controls is
not providing reliable memory validation. Then replace the target with your test,
for example `-- -m pytest -q path/to/test.py`, and select its kernel name. Tests
that spawn additional Python workers need separate checks for those workers;
this runner records completion and synchronization of the direct child only.

Read `summary.json`, `memcheck.log` and `target.log` together. A zero exit status
from mssanitizer alone is insufficient: some versions return zero even when the
target fails. The runner requires successful target completion, NPU
synchronization and at least one completed kernel check. Memory diagnostics,
unknown checker warnings and incomplete records fail the run. The specific
`VECTOR_MASK_0/1 was not reset to default` register warnings remain in the full
log and are counted separately as `passed_with_warnings`; this is a memory-check
result, **not** a warning-free kernel certification. Investigate register-state
warnings separately. Each run uses a new directory to prevent stale results from
being accepted. Increase `--cache-size` if instrumentation exhausts its record
buffer (the value is MB per block). This allocation scales with the kernel's
blocks and instrumented core types. On a busy device, reduce the value if the
checker cannot allocate its record area, then verify that the smaller buffer
still records every check without overflow. An allocation failure is a failed
run, not evidence of an operator memory-access bug.

### Compatibility with the affected mssanitizer 26.2.0 build

The mssanitizer build `ec8b9896111f569580115f7b435774f31cb3acff`, with msopscommon
`892c3ca76b71c3167804977c12db9000abf0b9df`, appends a recording pointer to the
host argument buffer. Triton launchers that already reserve a final `DTData`
pointer consequently pass the recording pointer in the wrong slot. This can
crash an instrumented tail-copy kernel or silently miss an invalid access.

For this exact build, add `--legacy-host-args` to **both** control commands and
the operator check. The opt-in adapter verifies the tool build and expected
Triton source layout, then excludes the reserved final pointer from the argument
size supplied to `aclrtLaunchKernelWithHostArgs`. The old checker appends its
pointer into that slot. Only the generated launcher in the diagnostic child is
adapted; installed libraries and production operator sources are not edited.
Device printing is incompatible with sharing this slot and is rejected.

The preferred long-term fix belongs in the checker's launcher interception.
[Upstream msopcom handles an existing recording slot](https://github.com/Ascend/msopcom/blob/5088f790962332bbe9701abba817612a901e2a65/csrc/acl_rt_impl/HijackedFuncOfAclrtLaunchKernelWithHostArgsImpl.cpp).
After upgrading to a tool build containing that fix, omit the legacy flag and
rerun both controls. The adapter should be removed when this affected build no
longer needs support; it must not be generalized to unverified checker ABIs.

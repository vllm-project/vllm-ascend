# Contributing Triton operators

This page covers the Triton-specific parts of an operator contribution:
deliverable paths, the upstream kernel override contract, the Triton coding
guidelines, the Triton specialization model and the testing commands. The
shared quality bar — functionality, accuracy, performance and clean code
requirements, including everything the PR description must state — is in the
[operator contribution quality bar](operator_quality_bar.md).

## Deliverables checklist

- [ ] PR description, stating everything required by
    [What your PR must include](operator_quality_bar.md#what-your-pr-must-include).
- [ ] Source files under `vllm_ascend/ops/triton/`.
- [ ] Markdown operator document: `vllm_ascend/ops/triton/docs/<operator>.md`,
    filled in following the template in
    `vllm_ascend/ops/triton/docs/triton_description_specification.md`. The
    template defines document content only; where operators and documents
    are placed, and how they are named, is defined in the layout and
    inventory in `vllm_ascend/ops/triton/README.md`. Documents in that
    directory are outside the site's `docs_dir` (`mkdocs.yml` builds
    `docs/source` only), so they are read on GitHub, not on the
    documentation site.
- [ ] Test files: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/`;
    warmup unit tests, when applicable: `tests/ut/model_executor/warmup/`.
- [ ] Repository-wide deliverables: see the [contribution guide](index.md)
    and [release note guide](https://github.com/vllm-project/vllm-ascend/blob/main/release_notes/README.md).

## Upstream kernel overrides

Some operators replace a Triton kernel or host wrapper *defined in upstream vLLM*, so upstream call sites run the Ascend implementation without source changes. Register these in the override table instead of editing call sites or adding monkey patches.

- [ ] Add the entry to the table in `vllm_ascend/triton_kernel_overrides.py`:
    - [ ] The key targets the module where the upstream object is *defined* (`func.__module__`), never a from-import copy site; the dispatcher's identity sweep rebinds every copy automatically. A class attribute mounts as module path plus class name, for example `vllm.v1.worker.gpu.sample.output.SamplingMaskTensors.from_logits`.
    - [ ] The value is either a plain callable (host implementation or launch adapter) or a raw `@triton.jit` kernel. Plain callables are wrapped in `KernelOverride`; raw kernels are swapped in directly, must mirror the original's parameter names and order, and are the only shape that works for Triton *device functions*.
    - [ ] The entry comment states why the override exists, which copy sites it covers, and its removal condition (`TODO: Remove when/after ...`).
- [ ] Keep the signature contract that `tests/ut/ops/test_triton_kernel_overrides.py` enforces:
    - [ ] The impl carries every explicit parameter of the original by name; an impl-side `**kwargs` may only absorb extras that the original's own `**kwargs` accepts.
    - [ ] Parameters shared with the original keep the original's relative order; otherwise a keyword-only `[grid]` relaunch binds values to the wrong slots.
    - [ ] NPU-only parameters sit in the impl's tail and carry defaults, so upstream call sites that omit them still work.
    - [ ] No deviations: if the impl cannot carry the original's signature, wrap it in an upstream-signature entry that adapts internally (see `apply_top_k_top_p`); never rename or reorder an original parameter.
- [ ] Update `EXPECTED_OVERRIDE_COUNT` in the test file to the new table size.
- [ ] Run `TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_triton_kernel_overrides.py` and make it green.
- [ ] Warmup: raw-kernel values keep compiling before graph capture; plain-callable values compile lazily on first launch. Register the impl's own warmup variants as described in [Triton JIT warmup on Ascend](../Design_Documents/triton_jit_warmup.md).
- [ ] Keep table value modules import-side-effect free: no device calls and no imports that initialize the device at module top level. The worker hook imports the whole table before the device is selected, so a module-level import of an upstream module with import-time device queries (for example `vllm.third_party.flash_linear_attention.ops.utils`) wakes the NPU too early -- defer such imports into the function body. `tests/e2e/pull_request/one_card/test_kernel_override_table_import.py` fails if any table import wakes the NPU.
- [ ] Host helpers that upstream kernels evaluate inside `@triton.jit` bodies at compile time (for example `triton.next_power_of_2`) cannot go through the table: `KernelOverride` is a runtime callable that the Triton compiler rejects. Keep such shims in `vllm_ascend/patch/worker/patch_triton.py` under its stated retirement plan.

The table's module docstring in `vllm_ascend/triton_kernel_overrides.py` is the reference text for these rules.

## Triton operator coding guidelines

The shared [clean code baseline](operator_quality_bar.md#clean-code-baseline)
applies. In addition:

### Naming

- Use `snake_case` for functions, ordinary parameters, and local variables, for example `hidden_size` and `num_tokens`.
- Use `UPPER_SNAKE_CASE` for constants and compile-time parameters, for example `BLOCK_SIZE`. Use `tl.constexpr` only when compile-time evaluation is needed.
- For Tensor arguments of a Triton kernel, prefer `xxx_ptr` names, for example `input_ptr` and `output_ptr`.

### Interface structure example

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

## JIT specialization and recompilation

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

## Testing

From the repository root, run the override contract tests:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/test_triton_kernel_overrides.py
```

The override table must import without initializing the NPU;
`tests/e2e/pull_request/one_card/test_kernel_override_table_import.py`
enforces this in CI on a card. Single-card accuracy tests live under
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/`, run with the
command given in the operator document. For Ascend warmup registration and
validation, see [Triton JIT warmup on Ascend](../Design_Documents/triton_jit_warmup.md).

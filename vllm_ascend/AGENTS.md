# vLLM Ascend Plugin Guidelines

These guidelines apply throughout `vllm_ascend/`. Also follow the [module guides for your task](../AGENTS.md#domain-specific-instructions).

## Setup and Environment

### No New Environment Variables

Adding an environment variable is not allowed. New configuration goes into vLLM's additional config mechanism: a typed key under `--additional-config` (offline: `LLM(additional_config={...})`), following the existing sub-config patterns in [vllm_ascend/ascend_config.py](ascend_config.py) and documented in [Additional Configuration](../docs/source/user_guide/configuration/additional_config.md). The project has already migrated most configuration from environment variables to additional config (see the [migration guide](../docs/source/user_guide/configuration/additional_config.md#migration-guide)); do not reverse it.

The only exception is a variable that must be introduced because additional config cannot cover the case, for example a value needed before the vLLM config exists (process bootstrap, subprocess launch). In that case the PR must state the strong reason. "It is simpler" is not one, and neither is "the surrounding code already uses an environment variable".

When an environment variable must be introduced, define it in the centralized `env_variables` dictionary in [vllm_ascend/envs.py](envs.py).

**Requirements:**

- Add documentation for each environment variable in the `env_variables` dict comment
- Specify default values and valid ranges
- Indicate whether the variable is sensitive (credentials, keys)

**Never**: Hardcode environment variable names throughout the codebase. Reference them from the central module using `from vllm_ascend import envs`.

### Configuration Review Requirement

Both configuration channels are strictly managed. The PR must justify the channel it chooses.

For a **new additional config key** (the recommended channel), the PR must show:

- Why existing configuration cannot cover the use case
- Typed parsing and validation in `vllm_ascend/ascend_config.py`, following the existing sub-config pattern (e.g. `EplbConfig`, `RlConfig`), not raw dict access scattered across the code
- A table entry in [Additional Configuration](../docs/source/user_guide/configuration/additional_config.md) with type, default, and behavior
- A name that generalizes beyond the model or workload that motivated it

For a **new environment variable**, the PR must show why it must be introduced. This is the exception, and it is held to the strongest bar:

- The strong reason additional config cannot cover the use case
- The default value works for all supported hardware
- Documentation is added to the `env_variables` dict and reflected in the user-facing [environment variables](../docs/source/user_guide/configuration/env_vars.md) page

---

## NPU-Specific Considerations

### Tensor item() Operations

**Warning**: `tensor.item()` operations cause synchronization overhead on NPU when the `tensor` is on device.

If the `tensor` is a device tensor, calling `item()` triggers a synchronous data transfer from NPU to CPU. This can severely degrade performance in hot paths, causing `AsyncScheduler` to block here.

**Review Requirements:**

1. Profile synchronization introduced in hot paths before merging
2. Consider alternative patterns:
    - Keep values on device when possible
    - Batch operations to reduce sync frequency
    - Use device-side operations (e.g., `torch.argmax`, `torch.sum`)
3. Document when `item()` is unavoidable (e.g., logging, conditional logic)

The [Runtime Guard](../docs/source/user_guide/feature_guide/runtime_guard.md) design shows the pattern for a device-side check whose host wait is deferred instead of blocking the step.

### Memory and Performance

Additional NPU-specific best practices:

- Avoid CPU-NPU memory transfers in hot paths
- Prefer in-place operations where safe (e.g., `x.add_()`, `x.mul_()`)
- Monitor memory fragmentation, especially for long-running processes
- Test with realistic workloads on actual NPU hardware (e.g. Ascend 910B, 910C, 310P)

---

## Model and Plugin Architecture

### vLLM Ascend Plugin Architecture

vLLM Ascend is a **hardware plugin** that integrates with upstream vLLM via the pluggable hardware interface. Prefer existing upstream implementations and extension points. Ascend-specific model adaptations are also registered in the [model registry](models/__init__.py); follow existing registration and inheritance patterns when working on these models.

Choose the integration approach that fits the change:

1. **Patching** (in `vllm_ascend/patch/`):
    - `vllm_ascend/patch/platform/` - Platform-level patches (distributed, scheduling)
    - `vllm_ascend/patch/worker/` - Worker-level patches (model-specific behavior)
    - Patch is not the best solution for all cases. Use it when necessary.

2. **Inheritance**:
    - `NPUModelRunner(GPUModelRunner)` - Extend vLLM model runner with NPU-specific behavior
    - Add NPU-specific components via composition (e.g., `AclGraphManager`)
    - Custom Operators - NPU-specific custom operators (e.g., `AscendRMSNorm`)

3. **External upstream contributions** where appropriate

When adding or adapting a model, follow the step-by-step walkthrough in the [vllm-ascend-model-adapter skill](../.agents/skills/vllm-ascend-model-adapter/SKILL.md).

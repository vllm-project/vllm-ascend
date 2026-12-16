# vLLM Ascend Development Guidelines

This document provides instructions for contributors to the vLLM Ascend project. Please read and follow these guidelines to ensure code quality, maintainability, and consistency.

Read linked documentation when it applies to the current task, using the relevant sections. Continue authorized local implementation and validation while preparing the evidence needed for PR review.

**Before opening a PR — do these in order, they are not optional:**

1. `bash format.sh ci`
2. If the PR adds a test file, register it as described under [Testing](#testing) (`estimated_times.yaml`, plus `test_config.yaml` for A5)
3. Decide on a release note by writing the user sentence in [Release Notes](#release-notes). No user sentence means no fragment.
4. Fill in the [PR template](.github/PULL_REQUEST_TEMPLATE.md), including the explicit release note decision
5. Title the PR with a change-type tag from the accepted list in [Commit Messages and Pull Requests](#commit-messages-and-pull-requests)

**After opening it:** CI is comment-driven and does not start when you push, and merging needs maintainers (a run-scope label, owner approvals). Do not work this out from memory: read the bot's comments on the PR and do what they ask, and say in the PR when a maintainer's action is needed.

---

## Table of Contents

- [Setup and Environment](#setup-and-environment)
    - [No New Environment Variables](#no-new-environment-variables)
    - [Configuration Review Requirement](#configuration-review-requirement)
- [Testing](#testing)
- [Code Style](#code-style)
    - [Rules Enforced by Lint](#rules-enforced-by-lint)
    - [Python Conventions](#python-conventions)
    - [Naming Conventions](#naming-conventions)
- [Triton Operators](#triton-operators)
- [TileLang Operators](#tilelang-operators)
- [NPU-Specific Considerations](#npu-specific-considerations)
    - [Tensor item() Operations](#tensor-item-operations)
    - [Memory and Performance](#memory-and-performance)
- [Model and Plugin Architecture](#model-and-plugin-architecture)
    - [vLLM Ascend Plugin Architecture](#vllm-ascend-plugin-architecture)
    - [Patching Requirement](#patching-requirement)
    - [Model Runner Changes](#model-runner-changes)
- [Release Notes](#release-notes)
- [Commit Messages and Pull Requests](#commit-messages-and-pull-requests)
    - [Duplicate-work checks](#duplicate-work-checks)
    - [Commit Message Format](#commit-message-format)
    - [Pull Request Title Format](#pull-request-title-format)
    - [Pull Request Template](#pull-request-template)
- [Quick Start for Contributors](#quick-start-for-contributors)
- [References](#references)

---

## Setup and Environment

### No New Environment Variables

Adding an environment variable is not allowed. New configuration goes into vLLM's additional config mechanism: a typed key under `--additional-config` (offline: `LLM(additional_config={...})`), following the existing sub-config patterns in [vllm_ascend/ascend_config.py](vllm_ascend/ascend_config.py) and documented in [Additional Configuration](docs/source/user_guide/configuration/additional_config.md). The project has already migrated most configuration from environment variables to additional config (see the [migration guide](docs/source/user_guide/configuration/additional_config.md#migration-guide)); do not reverse it.

The only exception is a variable that must be introduced because additional config cannot cover the case, for example a value needed before the vLLM config exists (process bootstrap, subprocess launch). In that case the PR must state the strong reason. "It is simpler" is not one, and neither is "the surrounding code already uses an environment variable".

When an environment variable must be introduced, define it in the centralized `env_variables` dictionary in [vllm_ascend/envs.py](vllm_ascend/envs.py).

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
- A table entry in [Additional Configuration](docs/source/user_guide/configuration/additional_config.md) with type, default, and behavior
- A name that generalizes beyond the model or workload that motivated it

For a **new environment variable**, the PR must show why it must be introduced. This is the exception, and it is held to the strongest bar:

- The strong reason additional config cannot cover the use case
- The default value works for all supported hardware
- Documentation is added to the `env_variables` dict and reflected in the user-facing [environment variables](docs/source/user_guide/configuration/env_vars.md) page

---

## Testing

Run tests appropriate to the change and complete required checks. Broaden or repeat testing when new changes, failures, or unresolved risks justify it.

When preparing or reviewing a PR, read the [Choose coverage for your change](docs/source/developer_guide/contribution/testing.md#choose-coverage-for-your-change) and [Write the PR description](docs/source/developer_guide/contribution/pull_requests.md#write-the-pr-description) for coverage, hardware evidence, and validation reporting. Use the other sections of the same guide for environment setup and test commands as needed.

**What you can verify without NPU hardware:**

- Unit tests run on CPU: `TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut` (commands and mocking conventions in the [Unit tests](docs/source/developer_guide/contribution/testing.md#unit-tests) section)
- Format and lint checks: `bash format.sh ci`
- Documentation link check, when docs changed: `python .github/workflows/scripts/check_md_links.py <file-or-directory>` after `pip install -r docs/requirements-linkcheck.txt`
- New test files are registered as described below

**Adding a test file — update the CI metadata in the same PR:**

- Every new file under `tests/e2e/pull_request/` needs one line under `estimated_times:` in [`.github/workflows/scripts/estimated_times.yaml`](.github/workflows/scripts/estimated_times.yaml). The value is seconds and a rough estimate is fine: CI replaces it with the measured time. Without the entry, the `select-tests` job fails its configuration check.
- A test that only runs on A5 (Ascend 950) needs two entries in [`.github/workflows/scripts/test_config.yaml`](.github/workflows/scripts/test_config.yaml), because the directory defaults route `one_card` to A2 and `two_card`/`four_card` to A3:
    - a `runner_mapping` rule for the file with `default: a5-4`, with a comment stating why it needs A5. Without it the test is scheduled on the wrong hardware.
    - the file path appended to `curated_tests.a5`, so that it is part of the A5 suite.
- A new file under `tests/ut/` needs no entry anywhere.
- Leave the entries of other test files alone; the daily workflow owns their measured values.

**Writing a unit test:** mirror the source path (`vllm_ascend/worker/x.py` → `tests/ut/worker/test_x.py`), use the `unittest` style, and mock the device functions so the test passes on a machine without an NPU.

**Do not over-write unit tests.** The suite already carries 10k+ test functions, and bulk-generated tests have made it drift toward redundancy. Reviewers reject tests that add volume without adding information. Rules:

- **Every test must assert a behavior that would catch a real regression.** Do not write tests that can never fail or that restate the source: asserting a constant equals its own literal, asserting `isinstance(x, MagicMock)` on an attribute of a mock, asserting an attribute `is not None` as the only check, or asserting a code path the code does not have (e.g. setting a flag the module under test never reads).
- **Do not duplicate coverage.** Before adding a test, check whether an existing test already pins the behavior — same file, sibling feature files, or a previous PR for the same module. One behavior is pinned once; new inputs for the same behavior go into an existing `subTest`/`parametrize` table, not a new test function.
- **Merge copy-paste, don't grow it.** Tests that repeat an identical `@patch` stack and differ only in literal values must be written as one table-driven test (a `subTest` loop in `unittest` classes — `pytest.mark.parametrize` does not work there — or `@pytest.mark.parametrize` in pytest-style tests), keeping every case and assertion.
- **Reuse fixtures and helpers.** `tests/ut/conftest.py` already mocks the device module graph; per-directory helpers (`tests/ut/kvpp_utils.py`, `distributed/ascend_store/cache_config_helpers.py`, `distributed/kv_transfer/kv_connector_utils.py`) exist. Extract a file-local helper when several tests share a fixture block instead of copying it again.
- **Prefer behavior over wiring.** Do not build tests whose only substance is `mock.assert_called_once_with(...)` on everything the method touches; assert the observable result first, and keep call-order/call-target assertions only where the order or the target is the actual contract.
- **Match the scale of the change.** A bug fix or small feature gets a few targeted tests. Writing a test class per attribute, per config field, or per review round is a review finding, not thoroughness.

E2E, multi-card, and performance tests require real NPU hardware. Do not attempt them in a CPU-only environment; delegate that coverage to CI and say so in the PR.

---

## Code Style

### Rules Enforced by Lint

`bash format.sh ci` runs the pre-commit hooks, including four repository-specific rules:

- Use `import regex as re`. `import re` is forbidden.
- Log with `from vllm.logger import logger`. `init_logger(__name__)` is forbidden in `vllm_ascend/` modules because their log records are silently dropped.
- Never combine context managers with `and` / `or` in a `with` statement. Nest the statements instead.
- A function longer than 100 lines needs a docstring or a comment explaining it.

CI also runs mypy on Python 3.10, 3.11 and 3.12. `bash format.sh ci` does not run mypy locally, so type errors can still fail the PR.

### Python Conventions

- **Imports**: All imports at the top of the file. Valid exceptions:
    - Circular imports (use inline imports)
    - Lazy loading for worker/isolation processes
    - Type-checking imports wrapped in `if TYPE_CHECKING:`

- **Global Variables**: Avoid new global variables. Pass dependencies explicitly through function parameters.

    **Allowed:**
    - Constants named `ALL_UPPER_CASE`
    - Immutable configuration objects

    If mutable module-level state is necessary, explain its lifetime and concurrency implications in the PR.

- **Constants and Naming**: Follow the surrounding module. Introduce a named constant when a number's meaning is not clear at its use site, and use names that describe functionality rather than implementation details. No lint checks this.

### Naming Conventions

- **Classes**: `PascalCase` (e.g., `NPUModelRunner`, `AclGraphManager`)
- **Functions/Methods**: `snake_case` (e.g., `forward_pass`, `compute_attention`)
- **Constants**: `ALL_UPPER_CASE`
- **Variables**: `snake_case` (e.g., `token_ids`, `sequence_lengths`)

---

## Triton Operators

When adding, modifying, or reviewing Triton operators, follow the [Triton operator contribution guidelines](docs/source/developer_guide/contribution/triton_operators.md) for deliverables, functionality, accuracy, performance, and code quality.

Contributors and reviewers must check:

- The documented interface, production integration, and compatibility across applicable devices.
- Operator and model accuracy and performance evidence, with test coverage appropriate to framework-wide or model-specific use.
- Public wrapper usage, documented side effects, and JIT specialization and recompilation risks.
- When warmup is used, required variants, registration in the selected component's active registry window, and reuse of the same wrapper for runtime calls.

For warmup integration or changes, read [Triton JIT warmup on Ascend](docs/source/developer_guide/Design_Documents/triton_jit_warmup.md) for the startup flow, registration locations, and validation steps.

---

## TileLang Operators

Follow the [TileLang contribution guide](docs/source/developer_guide/contribution/contributing_tilelang_operators.md) when adding, changing or reviewing an operator, its callers or its tests.

Before editing, trace a representative input from the production caller through the public wrapper to the output or state update. Identify which component owns fallback and where the first caller-visible write occurs. Keep TileLang eligibility and specialization rules in the operator. Callers coordinate shared input preparation, communication and state management.

Apply the checks relevant to the change.

- Standalone operators can live at the package root. Group related implementations by function or algorithm family. A single production caller does not justify a model-specific directory.
- Check the [operator inventory](vllm_ascend/ops/tilelang/README.md), [documented interface](vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md) and supported devices against the production path. Match the `torch.compile` schema, FakeTensor behavior and declared mutations to the actual outputs, aliases and writes.
- For 950PR&950DT Products, check the Cube/Vector split, L0C-to-UB transfer via `T.dual_copy` or workspace staging, and buffer lifetimes. Trace indexing changes through the last valid write of a boundary tile. Check accumulation and casts against an independent reference.
- Follow the [JIT warmup guide](docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md). Use `HAS_TILELANG` for package detection and defer compiler imports. Register the selected `AscendTileLangJitKernel` in the active `JitWarmupRegistry` window. For each warmed key, verify that runtime calls reuse the same wrapper and executable without recompiling. Never compile during graph capture.
- In [dispatch tests](docs/source/developer_guide/contribution/contributing_tilelang_operators.md#testing), use call counts or a trace to verify which implementation ran under default settings. A correct output alone can hide fallback. Check that a declined call leaves inputs and state intact and triggers fallback exactly once. For recurrent updates, verify that the next call consumes the written state without a reset.

Before submitting, apply the [TileLang review checklist](.github/agent-review/L2/tilelang/checklist.md) to the final diff. Show the author which input exercises the change and which assertion would catch a regression. Report the tested revision, commands, results and remaining gaps. Distinguish forced runs from default dispatch and CPU checks from NPU execution. Report accuracy and performance separately for the operator and the model. Never attest to human review or approval on someone else's behalf.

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

The [Runtime Guard](docs/source/user_guide/feature_guide/runtime_guard.md) design shows the pattern for a device-side check whose host wait is deferred instead of blocking the step.

### Memory and Performance

Additional NPU-specific best practices:

- Avoid CPU-NPU memory transfers in hot paths
- Prefer in-place operations where safe (e.g., `x.add_()`, `x.mul_()`)
- Monitor memory fragmentation, especially for long-running processes
- Test with realistic workloads on actual NPU hardware (e.g. Ascend 910B, 910C, 310P)

---

## Model and Plugin Architecture

### vLLM Ascend Plugin Architecture

vLLM Ascend is a **hardware plugin** that integrates with upstream vLLM via the pluggable hardware interface. Prefer existing upstream implementations and extension points. Ascend-specific model adaptations are also registered in the [model registry](vllm_ascend/models/__init__.py); follow existing registration and inheritance patterns when working on these models.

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

When adding or adapting a model, follow the step-by-step walkthrough in the [vllm-ascend-model-adapter skill](.agents/skills/vllm-ascend-model-adapter/SKILL.md).

### Patching Requirement

Explain new patches in the PR for architectural review.

When adding or changing a patch, read the [patch strategy](docs/source/developer_guide/Design_Documents/patch.md) for lifecycle, registration, and removal-plan requirements. A new patch has four concrete steps:

1. Create `vllm_ascend/patch/platform/patch_{module}.py` or `vllm_ascend/patch/worker/patch_{module}.py`.
2. Import it in that sub-package's `__init__.py`.
3. Add a description block to [`vllm_ascend/patch/__init__.py`](vllm_ascend/patch/__init__.py) with `Target`, `Why`, `How`, `Related PR` and `Future plan`. No test catches a missing block.
4. Add unit and E2E tests.

Your PR must explain:

- Which upstream component the patch targets and why
- How the patch stays minimal and focused
- The performance implications
- The long-term plan for upstream contribution

### Model Runner Changes

Explain new `model_runner` behavior in the PR for architectural review.

Your PR must explain:

- Why existing extension points cannot cover the new behavior
- The performance implications on NPU hardware
- Compatibility with existing model implementations
- Long-term maintainability and test coverage

**NPU Model Runner Files:**

- `vllm_ascend/worker/v2/model_runner.py` - vLLM v2 model runner

---

## Release Notes

Every PR with a user-facing change must ship a release note fragment in the same PR. The
fragment is written for users of the released wheel or Docker image, not for reviewers:
a reader who never sees the diff should be able to tell what changed for them and whether
they need to do anything.

**Write a fragment for**: new models, hardware, or operators; new features; changes to
user-facing APIs, parameters, environment variables, or configuration; breaking changes,
deprecations, and default behavior changes; dependency and toolchain updates (CANN,
TorchNPU, Triton-Ascend, vLLM alignment); performance improvements; and bug fixes users
could have hit (hangs, OOM, wrong outputs, broken metrics).

**Do not write a fragment for**: internal refactors, code moves, logging and typing
cleanups; tests, CI, build scripts, development tooling; documentation typo fixes and
small edits (guides for brand-new scenarios are the exception, category `documentation`);
and plumbing for future features that is still invisible to users. If the only honest
sentence is "refactored X" or "prepared Y for Z", users cannot observe the change — no
fragment.

**How to write the text** (full rules and examples in
[release_notes/README.md](release_notes/README.md#writing-the-text)):

- Say what the user gets, not what the code does. Name user-facing switches exactly (env
  vars, config keys, CLI flags); skip file, class, and kernel-level narration.
- Performance entries: state the scenario (model, workload, hardware) and the effect
  (measured metric and magnitude, or the concrete user-visible mechanism). Never invent
  numbers.
- Breaking and config entries: old behavior → new behavior, the exact switch, the
  migration step, and what happens if the user does nothing.
- Bug fixes: the user-visible symptom and when it occurs, not the internal root cause.
- The unit of a release note is the net change relative to the previous release. A fix for
  a bug **already shipped in a released version** needs a `bugfix` fragment; a fix for a
  bug that never reached a released artifact needs no fragment of its own. A revert of a PR
  merged after the last release needs no fragment either. In both unreleased cases, remove
  the cancelled PR's not-yet-archived fragment in the fix/revert PR. See
  [release_notes/README.md](release_notes/README.md#changes-that-cancel-out-before-a-release).

Add `release_notes/fragments/<PR number>.yaml` following `release_notes/TEMPLATE.yaml` — open the PR first to get its number, then push the fragment to the same PR.

**Decide with this procedure instead of defaulting to "add one":**

1. Write the one-sentence user statement: "Users can now ...", "Users no longer ...", or
   "Users should be aware that ...". It must name what changes when they install the new
   wheel or image — not a file, class, kernel, or what the diff did.
2. If you cannot write it, or it only describes the implementation ("refactored X",
   "prepared Y", "adjusted Z to ..."), there is **no** fragment. Say "no user-facing
   change: <reason>" in the PR body instead.
3. If you can, the fragment's `text` **is** that sentence, plus what the user needs to act:
   the exact switch, name, or migration step. No preamble about the code.

"Unsure" is not a reason to add a fragment; it is a reason to redo step 1. The cost runs both
ways: a missing entry is hard to recover at release time, and a vague extra entry has to be
re-investigated against the PR before it can be dropped. Reviewers confirm the inclusion
decision and the wording together with the code; there is no CI gate.

For release management workflows (release checklist issues, critical bug triage, fragment aggregation), use the [vllm-ascend-release skill](.agents/skills/vllm-ascend-release/SKILL.md).

---

## Commit Messages and Pull Requests

### Duplicate-work checks

Before proposing a PR, run these checks:

```bash
gh issue view <issue_number> --repo vllm-project/vllm-ascend --comments
gh pr list --repo vllm-project/vllm-ascend --state open --search "<issue_number> in:body"
gh pr list --repo vllm-project/vllm-ascend --state open --search "<short area keywords>"
```

- If an open PR already addresses the same fix, do not open another.
- If your approach is materially different, explain the difference in the issue.

### Commit Message Format

Follow the [Conventional Commits](https://www.conventionalcommits.org/) format and **must include a sign-off**:

```bash
git commit -s -m "<type>: <summary>" -m "<body - explaining what changed and why>"
```

**Valid Types**: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`

The `type:` prefix is a convention; CI does not check commit messages. The sign-off (DCO) is required: `-s` adds it, and the local pre-commit hook adds it if you forget.

Follow the [commit message guidelines](docs/source/developer_guide/contribution/pull_requests.md#commit-messages-and-dco) for the problem, fix, and validation.

### Pull Request Title Format

Include one change-type tag in the PR title. The CI title check accepts exactly these ten, case-insensitively:

`[BugFix]`, `[Performance]`, `[Test]`, `[CI]`, `[Feature]`, `[Doc]`, `[Misc]`, `[Community]`, `[Refactor]`, `[Revert]`

A title without one of them fails the check. A bracketed tag naming the module may sit next to it, as in `[BugFix][KV Pool] ...`. This differs from the `type:` prefix used in commit messages.

### Pull Request Template

When creating a PR, please follow the template in `.github/PULL_REQUEST_TEMPLATE.md` and ensure the following sections are completed:

> **Note**: A bot rewrites the PR description on every push. It removes all HTML comments and every line starting with `- vLLM`, then appends the `- vLLM main:` line. If you update the description via API or CLI, keep that line.

- **What this PR does / why we need it?** - Clearly describe the changes and their purpose
- **Does this PR introduce _any_ user-facing change?** - Indicate if there are any user-visible changes
- **How was this patch tested?** - Describe how you tested the changes. Examples:
    - Unit tests added/updated: list the test files
    - Manual testing: provide the test steps and commands
    - CI testing: indicate if only CI verification is needed

    **Only report test runs you actually performed.** Without NPU hardware, write "CI testing only" and let CI produce the hardware evidence — never claim NPU or performance results that were not produced.

If the change renames or deletes files, update `.github/CODEOWNERS` in the same PR; entries pointing at removed paths fail the CI gate for everyone (see the [CODEOWNERS approval gate](docs/source/developer_guide/contribution/pull_requests.md#codeowners-approval-gate)).

Document public APIs and reflect user-facing behavior changes in the project docs.

---

## Quick Start for Contributors

For environment setup, use the [contribution guide](docs/source/developer_guide/contribution/setup.md) as needed.

Before pushing, run the required checks for all file types, including Markdown:

```bash
pip install -r requirements-lint.txt  # first-time setup
bash format.sh ci
```

Inspect any formatter changes and include them in the commit.

If `format.sh ci` fails, fix real lint and format errors. Exception: the `gitleaks-offline-scan` hook can fail locally for environment or git-history reasons even when no secret was added — if gitleaks is the only failure and the diff adds no secrets, proceed and let CI confirm.

Push to your fork and create the PR against the upstream repository, following the commit and PR requirements above.

---

## References

- [vLLM Hardware Plugin RFC](https://github.com/vllm-project/vllm/issues/11162)
- [Documentation](https://docs.vllm.ai/projects/ascend/en/latest/)
- [Contributors Guide](https://docs.vllm.ai/projects/ascend/en/latest/community/contributors.html)

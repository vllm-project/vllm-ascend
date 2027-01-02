# vLLM Ascend Development Guidelines

This document provides instructions for contributors to the vLLM Ascend project. Please read and follow these guidelines to ensure code quality, maintainability, and consistency.

Read linked documentation when it applies to the current task, using the relevant sections. Continue authorized local implementation and validation while preparing the evidence needed for PR review.

**Before opening a PR — do these in order, they are not optional:**

1. `bash format.sh ci`
2. If the PR adds a test file, register it as described under [Testing](tests/AGENTS.md) (`estimated_times.yaml`, plus `test_config.yaml` for A5)
3. Decide on a release note by writing the user sentence in [Release Notes](release_notes/AGENTS.md). No user sentence means no fragment.
4. Fill in the [PR template](.github/PULL_REQUEST_TEMPLATE.md), including the explicit release note decision
5. Title the PR with a change-type tag from the accepted list in [Commit Messages and Pull Requests](#commit-messages-and-pull-requests)

**After opening it:** CI is comment-driven and does not start when you push, and merging needs maintainers (a run-scope label, owner approvals). Do not work this out from memory: read the bot's comments on the PR and do what they ask, and say in the PR when a maintainer's action is needed.

---

## Table of Contents

- [Domain-specific instructions](#domain-specific-instructions)
- [Configuration](#configuration)
- [Code Style](#code-style)
    - [Rules Enforced by Lint](#rules-enforced-by-lint)
    - [Python Conventions](#python-conventions)
    - [Naming Conventions](#naming-conventions)
- [Architecture and Workarounds](#architecture-and-workarounds)
- [Commit Messages and Pull Requests](#commit-messages-and-pull-requests)
    - [Three-step PR reasoning](#three-step-pr-reasoning)
    - [Duplicate-work checks](#duplicate-work-checks)
    - [Commit Message Format](#commit-message-format)
    - [Pull Request Title Format](#pull-request-title-format)
    - [Pull Request Template](#pull-request-template)
- [Quick Start for Contributors](#quick-start-for-contributors)
- [References](#references)

---

## Domain-specific instructions

Before making or reviewing changes, identify the affected components and read the relevant instructions below.
Read the applicable `AGENTS.md` files in order from the repository root down to each affected directory.

| Task | Instructions |
| --- | --- |
| Adding or reviewing configuration options or environment variables | [Environment variable restrictions](vllm_ascend/AGENTS.md#no-new-environment-variables) and [configuration review](vllm_ascend/AGENTS.md#configuration-review-requirement) |
| Choosing an integration approach or adapting a model | [Plugin architecture and model adaptation](vllm_ascend/AGENTS.md#vllm-ascend-plugin-architecture) |
| NPU tensor reads, memory use or performance | [Synchronization](vllm_ascend/AGENTS.md#tensor-item-operations) and [memory and performance](vllm_ascend/AGENTS.md#memory-and-performance) |
| Triton operators, callers, dispatch, tests or JIT warmup | [Triton](vllm_ascend/ops/AGENTS.md#triton-operators) |
| TileLang operators, callers, dispatch, tests or JIT warmup | [TileLang](vllm_ascend/ops/AGENTS.md#tilelang-operators) |
| Attention backends | [Plugin guidelines](vllm_ascend/AGENTS.md) and, where applicable, [context parallel attention](docs/source/developer_guide/Design_Documents/context_parallel.md#attention-execution) or [full graph replay](docs/source/developer_guide/Design_Documents/ACL_Graph.md#host-side-attention-parameter-update-for-full-graph-replay) |
| Model runner and worker behavior | [Model runner](vllm_ascend/worker/AGENTS.md) |
| Upstream patches | [Patches](vllm_ascend/patch/AGENTS.md) |
| Choosing or running checks, adding or modifying tests | [Testing](tests/AGENTS.md) |
| Writing or updating documentation | [Writing documentation](docs/source/developer_guide/contribution/doc_writing.md) |
| Adding, moving or reviewing coding agent instructions and skills | [Editing agent instructions](docs/source/developer_guide/contribution/editing_agent_instructions.md) |
| Preparing or reviewing a PR | [Testing](tests/AGENTS.md) and [release note decision](release_notes/AGENTS.md) |
| Writing a release note or managing a release | [Release notes and release management skill](release_notes/AGENTS.md) |

For changes spanning multiple components, read all applicable guides, even when the affected files are outside the corresponding directories.
Follow linked references as needed.

---

## Configuration

- **Prefer automatic derivation**: Before adding a field to `AscendConfig` or a new `additional_config` key, check whether the value can be inferred from the model, hardware profile, or existing configuration. Adding an external parameter is the last resort.
- **Document user-visible keys**: A new user-visible configuration key must be documented in `docs/source/user_guide/configuration/additional_config.md` with key, type, default, valid range, and when it takes effect, plus migration notes when behavior changes.
- **Validate at startup**: External parameters must be validated for unsupported hardware or combinations at startup: raise an error or explicitly reject in `platform.py` (`check_and_update_config` / `_validate_model_config`) or in `AscendConfig` validation, rather than failing at runtime.

## Code Style

### Rules Enforced by Lint

`bash format.sh ci` runs the pre-commit hooks, including four repository-specific rules:

- Use `import regex as re`. `import re` is forbidden.
- Log with the shared `from vllm.logger import logger`, or, in code that must be level-controlled from `runtime_config.json`, with `logger = init_logger_ascend(__name__)` from `vllm_ascend.logger`. `init_logger(__name__)` is forbidden in `vllm_ascend/` modules: on Ascend deployments vLLM's `init_logger` is replaced by the UCM logging framework, whose loggers ignore Python `setLevel`. Only `init_logger_ascend` loggers can be targeted by `ascend_log.debug` / `ascend_log.modules`.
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

- **Explain complex conditions**: When a changed condition has many non-obvious terms or a nested `if` stack, add a concise comment for each non-obvious clause explaining why it is necessary. If a clause exists because of operator generality, an upstream limitation, or temporary compatibility, also add a TODO following **Workaround tracking** below. Simplifying the condition is optional once its reasoning is documented.

- **English only**: Comments, documentation, and tests must be in English. Chinese comments in code, tests, or English documentation are not allowed. Official Chinese localization files (`README.zh.md`, `docs/source/locale/zh_CN/**`, and the paired `docs/source/_templates/*.zh.md` templates) are exempt.

- **Explain why**: Workarounds, compatibility paths, and special branches need a comment explaining why they are needed; otherwise readers cannot judge whether the code can be removed.

- **No silent `None` on failure**: Returning `None` as a valid optional, absent, or not-found result is fine. Returning `None` for an unsupported or failed operation is a problem when callers do not expect or handle it and would later raise an error or continue with invalid state; in that case provide a fallback or raise an explicit error.

### Naming Conventions

- **Classes**: `PascalCase` (e.g., `NPUModelRunner`, `AclGraphManager`)
- **Functions/Methods**: `snake_case` (e.g., `forward_pass`, `compute_attention`)
- **Constants**: `ALL_UPPER_CASE`
- **Variables**: `snake_case` (e.g., `token_ids`, `sequence_lengths`)

## Architecture and Workarounds

- **Workaround tracking**: Any workaround for an operator, upstream, or temporary compatibility limitation must have a TODO comment next to the code tracking it. The TODO must identify the root cause or limitation, describe the workaround, and say when or under what condition the code can be removed. Link the upstream issue or PR when one exists; an upstream identifier is not required when none exists. Keep the workaround in one place instead of scattering compatibility branches, and prefer fixing the upstream defect or operator limitation.

- **Reuse upstream**: Do not duplicate or redefine an existing upstream implementation. Reuse the upstream class or function when possible; if it cannot be reused, explain why in a comment or the PR description.

- **No model-specific branches in shared paths**: Model-specific branches or classes must not leak into shared paths. Abstract it; if a temporary exception is unavoidable, track it with a TODO under **Workaround tracking**.

- **Upstream first for general optimizations**: A general optimization should be proposed upstream. If it stays local, add a TODO explaining when it can be removed.

- **Measure performance**: An optimization must show a measurable benefit (comparison data and scenario). Do not add a special path without it.

---

## Commit Messages and Pull Requests

### Three-step PR reasoning

Before writing code and when filling in the PR description, reason through
these three steps and present them in the PR description under
**What this PR does / why we need it?**:

1. **Purpose** — What problem does this PR solve, for whom, and what is the
   expected benefit (correctness, performance, usability, maintainability)?
   Is the need real, does an equivalent implementation already exist, and
   should the change be solved upstream instead of in vllm-ascend?
2. **Implementation** — Given that purpose, why is this the right approach?
   Is it the smallest necessary change, does it reuse existing extension
   points or upstream capabilities, and is there a simpler or more general
   alternative?
3. **Architecture** — If the purpose is important and the current
   implementation is the only feasible one, which dependency forces it
   (upstream vLLM, torch_npu, CANN/operators, another module)? Has the
   dependency owner been asked to fix it (upstream issue/PR)? If the change is
   a workaround, add a TODO next to it tracking the root cause and when or
   under what condition it can be removed; link the upstream issue or PR if one
   exists.

Keep the three points short and concrete. If a step does not apply (for
example, a pure documentation fix), say so in one line instead of omitting it.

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

> When editing the PR description via API or CLI, preserve the `- vLLM main:` line if present. [CI Gate Status](docs/source/developer_guide/contribution/pull_requests.md#what-the-bots-do) maintains it after CI reports results for PRs targeting `main`.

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

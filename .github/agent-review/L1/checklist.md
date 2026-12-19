# L1 Global Checklist

Cross-domain rules every PR is checked against. Owned by all maintainers
(multi-approval to change). Distilled from `AGENTS.md`; keep entries stable
IDs (`L1#slug`) so agent findings can cite them.

## Configuration

- `L1#no-new-env-vars` [Default: MUST-FIX]: Adding an environment variable is not allowed. New
  configuration goes in vLLM's additional config mechanism
  (`vllm_ascend/ascend_config.py`). The only exception is a variable that
  must be introduced because additional config cannot cover the case (e.g.
  a value needed before the vLLM config exists); the PR must state that
  strong reason, and the variable is defined in `vllm_ascend/envs.py` and
  documented. "It is simpler" and "the surrounding code already uses one"
  are not reasons.
- `L1#no-raw-dict-config` [Default: MUST-FIX]: New config keys need typed parsing in
  `ascend_config.py` following the sub-config pattern (`EplbConfig`,
  `RlConfig`), a table entry in the additional config docs, and a name that
  generalizes beyond the motivating workload.

## Code style

- `L1#top-level-imports` [Default: SHOULD-FIX]: Imports at the top of the file, except circular
  imports, lazy worker/isolation-process loading, and `TYPE_CHECKING` blocks.
- `L1#no-new-globals` [Default: MUST-FIX]: No new module-level mutable globals; pass dependencies
  explicitly. Allowed: `ALL_UPPER_CASE` constants and immutable config.
- `L1#no-magic-numbers` [Default: SHOULD-FIX]: Magic numbers become named constants.

## NPU hot paths

- `L1#no-item-sync` [Default: MUST-FIX]: `tensor.item()` on a device tensor forces an NPU→CPU
  sync and blocks AsyncScheduler in hot paths. Requires profiling evidence
  and a documented justification; prefer device-side ops or batching.
- `L1#no-cpu-transfer-hot-path` [Default: SHOULD-FIX]: Avoid CPU↔NPU transfers in hot paths; prefer
  in-place ops where safe.

## Architecture

- `L1#upstream-reuse` [Default: SHOULD-FIX]: When a change copies upstream
  logic, identify the exact hook or helper in the target branch's pinned
  vLLM revision. Show that it preserves the required inputs, call order,
  device behavior and error handling. Keep adaptations needed for NPU
  behavior or supported versions that lack the hook. For a temporary
  backport, check the removal condition against the upstream PR or commit
  and the supported versions. An implementation on upstream main alone
  does not establish availability in a release.
- `L1#shared-responsibility` [Default: SHOULD-FIX]: Trace callers of a new
  helper across models and backends. Flag a shared operation that forces
  an unrelated model to import another model's private adapter, or a
  common interface that now requires model-specific state from all callers.
  Identify the shared operation and its actual consumers. Similar names
  or hypothetical future users alone do not justify a new abstraction.
- `L1#targeted-change` [Default: SHOULD-FIX]: When a change for one parameter,
  model or configuration introduces a broad scan or pattern match, trace
  the selection against real inputs. Show an unintended match or repeated
  work on a hot path where a direct lookup preserves all supported cases.
  Allow enumeration needed for aliases, shards or dynamic registration.
- `L1#workaround` [Default: SHOULD-FIX]: For a temporary fallback, identify
  the failing operation, the affected configurations and how normal
  behavior can be restored. Flag a bypass that also disables a working
  path outside the affected range. Name a supported caller and the change
  it experiences. Allow documented fallback for unsupported inputs.
  Use `general#silent-corruption` for swallowed errors or incorrect results.
- `L1#patch-justified` [Default: MUST-FIX]: New `vllm_ascend/patch/` entries must name the
  upstream component, stay minimal, and carry an upstream-contribution plan.
- `L1#model-runner-justified` [Default: MUST-FIX]: New `model_runner` behavior must explain why
  existing extension points cannot cover it, and its NPU performance and
  compatibility impact.
- `L1#model-registry-pattern` [Default: MUST-FIX]: Adapted models register in
  `vllm_ascend/models/__init__.py` following existing inheritance patterns;
  follow the model-adapter walkthrough for new models.

## PR hygiene

- `L1#pr-scope` [Default: SHOULD-FIX]: Compare the stated goal with the
  changed behavior. Flag an independent fix, optimization or refactor
  only when you can identify the separate change and explain why the
  main change works without it. Keep linked changes to callers, tests
  and documentation together, including prerequisites the change needs.
- `L1#release-note` [Default: SHOULD-FIX]: User-facing changes ship a release note fragment in
  `release_notes/fragments/<PR>.yaml`. Internal refactors, tests, CI and
  doc typos do not. Performance entries need a scenario and a measured
  effect; config changes need old → new + migration.
- `L1#commit-format` [Default: MUST-FIX]: Conventional Commits (`feat|fix|perf|refactor|test|docs|chore:`)
  with a sign-off; PR titles use bracketed tags (`[BugFix]`, `[Feature]`, `[Doc]`).
- `L1#tests-run` [Default: SHOULD-FIX]: Unit tests for `vllm_ascend/` belong in
  `tests/ut/` and must be runnable on CPU. Flag dependencies on real NPU
  hardware that are not mocked by the test or existing fixtures.
- `L1#no-bloated-ut` [Default: SHOULD-FIX]: Do not over-write unit tests (`tests/ut/`).
  Flag tests that add volume without catching real regressions:
  (1) tautological assertions that can never fail or restate the source
  (asserting a constant equals its literal, `isinstance(x, MagicMock)` on a
  mock attribute, `is not None` as the only check, or toggling a flag the
  module never reads);
  (2) duplicate coverage in local tests or the pinned upstream suite.
  Cite the existing case and show it exercises the same path and assertion.
  Retain tests that cover Ascend dispatch, overrides or compatibility.
  Add distinct inputs to an existing `subTest`/`parametrize` table when possible.
  (3) copy-pasted `@patch` stacks differing only in literals (merge into one
  `subTest`/`parametrize` table);
  (4) duplicated mock fixture boilerplate instead of reusing `tests/ut/conftest.py`
  or a local helper;
  (5) pure wiring tests whose only substance is `mock.assert_called_once_with(...)`
  instead of asserting observable behavior;
  (6) test volume disproportionate to a small change (e.g. a separate test
  class per attribute, config field, or review round).

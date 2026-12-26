# L1 Global Checklist

Cross-domain rules every PR is checked against. Owned by all maintainers
(multi-approval to change). Distilled from `AGENTS.md`; keep entries stable
IDs (`L1#slug`) so agent findings can cite them.

## Code style

- `L1#top-level-imports` [Default: SHOULD-FIX]: Imports at the top of the file, except circular
  imports, lazy worker/isolation-process loading, and `TYPE_CHECKING` blocks.
- `L1#no-new-globals` [Default: MUST-FIX]: No new module-level mutable globals; pass dependencies
  explicitly. Allowed: `ALL_UPPER_CASE` constants and immutable config. If mutable module-level
  state is necessary, the PR must explain its lifetime and concurrency implications.
- `L1#no-magic-numbers` [Default: SHOULD-FIX]: Introduce a named constant when a number's meaning
  is not clear at its use site. Exceptions: 0/1/2, indices, and test data. No lint checks this.
- `L1#simplify-conditions` [Default: SHOULD-FIX]: When a changed condition has many
  non-obvious terms or a nested `if` stack, add a concise comment for each non-obvious
  clause explaining why it is necessary. Applies to changed boolean expressions and
  repeated special cases in shared paths. If a clause exists because of operator
  generality, an upstream limitation, or temporary compatibility, add a TODO comment
  following `L1#workaround-sunset`. Simplifying the condition is optional when its
  reasoning is documented; flag a changed complex condition without that explanation.
- `L1#english` [Default: SHOULD-FIX]: Comments, documentation, and tests must be in English.
  Applies to code comments, docstrings, test comments, and English documentation files. Flag any
  Chinese text in these places; it must be translated to English. Exceptions: official
  Chinese localization files (`README.zh.md`, `docs/source/locale/zh_CN/**`, and the paired
  `docs/source/_templates/*.zh.md` templates).
- `L1#comment-why` [Default: SHOULD-FIX]: Workarounds, compatibility paths, and special branches
  need a comment explaining why they are needed; otherwise readers cannot judge whether the code
  can be removed. Applies to any branch that exists for a specific model, chip, operator, or
  upstream limitation. Flag a special branch without a comment explaining the reason. For
  branches covered by `L1#workaround-sunset`, cite that rule instead of reporting the same
  code twice.
- `L1#no-silent-none` [Default: SHOULD-FIX]: Report a changed function that returns `None` for
  an unsupported or failed operation when a caller does not expect or handle `None`, so the
  caller later raises an error or continues with invalid state. Also report a missing fallback
  that forces callers to add such `None` handling. Do not report a normal `return None` that
  intentionally represents an optional, absent, or not-found result under the function's
  contract; `None` is allowed when it is not a silent failure.

## NPU hot paths

- `L1#no-item-sync` [Default: MUST-FIX]: `tensor.item()` on a device tensor forces an NPU→CPU
  sync and blocks AsyncScheduler in hot paths. Hot paths include per-token/per-request loops in
  `model_runner`, `worker`, attention, and sampling. Requires profiling evidence and a documented
  justification; prefer device-side ops or batching.
- `L1#no-cpu-transfer-hot-path` [Default: SHOULD-FIX]: Avoid CPU↔NPU transfers in hot paths; prefer
  in-place ops where safe. Hot paths are the same per-token/per-request loops as
  `L1#no-item-sync`.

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
  compatibility impact. The explanation must be in the PR description or a code comment.
- `L1#model-registry-pattern` [Default: MUST-FIX]: Adapted models register in
  `vllm_ascend/models/__init__.py` following existing inheritance patterns;
  follow the model-adapter walkthrough for new models.
- `L1#workaround-sunset` [Default: MUST-FIX]: Any workaround for an operator, upstream, or
  temporary compatibility limitation must have a TODO comment next to the code tracking it.
  The TODO must identify the root cause or limitation, describe the workaround, and say when
  or under what condition the code can be removed. Link the upstream issue or PR when one
  exists; an upstream identifier is not required when none exists. Keep the workaround in one
  place instead of scattering compatibility branches, and prefer fixing the upstream defect or
  operator limitation. Applies to workarounds, temporary compatibility code, and TODO comments
  that track such code. Flag: (1) a workaround without a TODO; (2) a TODO that does not explain
  why the workaround exists or when it can be removed; (3) the same workaround duplicated
  across branches or files.
- `L1#reuse-upstream` [Default: SHOULD-FIX]: Do not duplicate or redefine an existing upstream
  implementation. Reuse the upstream class or function when possible; if it cannot be reused,
  explain why in a comment or the PR description. Applies to new variables, helpers, classes,
  and weight-handling code. Flag: (1) redefining a variable/helper that upstream already
  provides; (2) duplicated logic between two paths that can be normalized; (3) code that should
  be merged into vLLM.
- `L1#no-model-branch` [Default: SHOULD-FIX]: Model-specific branches or classes must not leak
  into shared paths. Abstract it; if a temporary exception is unavoidable, track it with a TODO
  under `L1#workaround-sunset`. Applies to shared builders, model forward, and shared ops.
  Flag: (1)
  `isinstance` checks on model-specific classes in shared builders; (2) model-specific fallback
  logic in model forward instead of the selection function; (3) model-specific information that
  should come from `KVCacheSpec`.
- `L1#upstream-pr` [Default: SHOULD-FIX]: A general optimization should be proposed upstream. If
  it stays local, add a TODO explaining when it can be removed. Applies to optimizations that
  are not Ascend-specific. Flag a local optimization without an upstream PR or a TODO with a
  removal condition. For workarounds for an operator/upstream limitation, cite
  `L1#workaround-sunset` instead.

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
- `L1#perf-measured` [Default: SHOULD-FIX]: An optimization must show a measurable benefit
  (comparison data and scenario). Do not add a special path without it. Applies to new
  special-case fast paths, custom operators, `format_cast`/`contiguous` calls in forward,
  hard-to-understand constants, and performance claims. Flag: (1) an optimization without
  comparison data or a scenario; (2) a special path without justification; (3) a hard-to-
  understand constant or custom op that could be replaced by optimizing the underlying op.
  Evidence must name the baseline and PR revisions, the model/workload, the NPU type and card
  count, and the measured metric.
- `L1#codeowners-new-files` [Default: SHOULD-FIX]: A new file must be covered by an applicable
  owner entry in `.github/CODEOWNERS` in the same PR. An existing directory glob satisfies
  this; do not require a new line for every file. Add or update an entry only when no existing
  pattern covers the new file or directory and it is not intentionally exempt. Paths marked
  `SKIP(owner)` are deliberate exemptions. The CODEOWNERS gate only warns on unowned files;
  this rule requires coverage. Flag only a new file or directory that has neither an
  applicable owner nor a `SKIP(owner)` exemption. This complements the rename/delete
  requirement in `AGENTS.md`.
- `L1#commit-format` [Default: MUST-FIX]: Conventional Commits (`feat|fix|perf|refactor|test|docs|chore:`)
  with a sign-off; PR titles contain exactly one change-type tag from the accepted list in
  `AGENTS.md` (`Pull Request Title Format`). Optional module tags may sit alongside it, as in
  `[BugFix][KV Pool]`; they do not replace the change-type tag.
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

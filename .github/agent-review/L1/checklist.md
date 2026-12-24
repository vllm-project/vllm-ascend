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
- `L1#simplify-conditions` [Default: SHOULD-FIX]: A judgment with too many conditions must be
  simplified, or each condition must have a comment explaining why it is necessary. Applies to
  changed boolean expressions, nested `if` stacks, and repeated special cases in shared paths.
  Flag: (1) a condition with many `and`/`or` terms or nested branches that is hard to follow;
  (2) repeated special cases that can be replaced by a capability/profile check or a helper;
  (3) "frightening" judgment logic that makes the code unmaintainable. Exceptions: conditions
  that are inherently necessary and each has a comment explaining why.
- `L1#english` [Default: SHOULD-FIX]: Comments, documentation, and tests must be in English.
  Applies to code comments, docstrings, test comments, and English documentation files. Flag any
  Chinese text in these places; it must be translated to English. Exceptions: official
  localization files (`README.zh.md`, `docs/source/locale/zh_CN/`).
- `L1#comment-why` [Default: SHOULD-FIX]: Workarounds, compatibility paths, and special branches
  need a comment explaining why they are needed; otherwise readers cannot judge whether the code
  can be removed. Applies to any branch that exists for a specific model, chip, operator, or
  upstream limitation. Flag a special branch without a comment explaining the reason. For
  workarounds that also need a TODO with a removal condition, cite `L1#workaround-sunset`
  instead of reporting the same code twice.
- `L1#no-silent-none` [Default: SHOULD-FIX]: Do not silently return `None` or silently fail.
  Provide a complete fallback implementation or raise an explicit error. Applies to functions
  that return `None` on an unsupported path and to callers that must add redundant `None`
  checks. Flag: (1) returning `None` without signaling an error; (2) a missing fallback branch
  that forces callers to check for `None`; (3) silent failure that hides an unsupported case.

## NPU hot paths

- `L1#no-item-sync` [Default: MUST-FIX]: `tensor.item()` on a device tensor forces an NPU→CPU
  sync and blocks AsyncScheduler in hot paths. Hot paths include per-token/per-request loops in
  `model_runner`, `worker`, attention, and sampling. Requires profiling evidence and a documented
  justification; prefer device-side ops or batching.
- `L1#no-cpu-transfer-hot-path` [Default: SHOULD-FIX]: Avoid CPU↔NPU transfers in hot paths; prefer
  in-place ops where safe. Hot paths are the same per-token/per-request loops as
  `L1#no-item-sync`.

## Architecture

- `L1#patch-justified` [Default: MUST-FIX]: New `vllm_ascend/patch/` entries must name the
  upstream component, stay minimal, and carry an upstream-contribution plan.
- `L1#model-runner-justified` [Default: MUST-FIX]: New `model_runner` behavior must explain why
  existing extension points cannot cover it, and its NPU performance and
  compatibility impact. The explanation must be in the PR description or a code comment.
- `L1#model-registry-pattern` [Default: MUST-FIX]: Adapted models register in
  `vllm_ascend/models/__init__.py` following existing inheritance patterns;
  follow the model-adapter walkthrough for new models.
- `L1#workaround-sunset` [Default: MUST-FIX]: Any workaround for an operator or upstream
  limitation must carry a TODO comment next to the code stating the root cause (which operator
  or upstream limitation), the workaround, and the removal condition (upstream PR/issue number
  or version). Temporary code must be removable when the condition expires: state the sunset
  condition, link the upstream PR, and keep the workaround in one place instead of scattering
  compatibility branches. Prefer fixing an upstream defect or operator limitation with the
  upstream project or operator owner (issue, PR, or request) over keeping a long-lived fork in
  vllm-ascend. Applies to workarounds, temporary compatibility code, and TODO comments. Flag:
  (1) a workaround without a TODO; (2) a TODO without a removal condition; (3) compatibility
  branches scattered across files; (4) a long-lived fork without an upstream request.
- `L1#reuse-upstream` [Default: SHOULD-FIX]: Do not duplicate or redefine an existing upstream
  implementation. Reuse the upstream class or function when possible; if it cannot be reused,
  explain why in a comment or the PR description. Applies to new variables, helpers, classes,
  and weight-handling code. Flag: (1) redefining a variable/helper that upstream already
  provides; (2) duplicated logic between two paths that can be normalized; (3) code that should
  be merged into vLLM.
- `L1#no-model-branch` [Default: SHOULD-FIX]: Model-specific branches or classes must not leak
  into shared paths. Abstract it or add a TODO. Applies to shared builders, model forward, and
  shared ops. Flag: (1)
  `isinstance` checks on model-specific classes in shared builders; (2) model-specific fallback
  logic in model forward instead of the selection function; (3) model-specific information that
  should come from `KVCacheSpec`.
- `L1#upstream-pr` [Default: SHOULD-FIX]: A general optimization should be proposed upstream. If
  it stays local, add a TODO explaining when it can be removed. Applies to optimizations that
  are not Ascend-specific. Flag a local optimization without an upstream PR or a TODO with a
  removal condition. For workarounds for an operator/upstream limitation, cite
  `L1#workaround-sunset` instead.

## PR hygiene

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
- `L1#codeowners-new-files` [Default: SHOULD-FIX]: New files must be added to
  `.github/CODEOWNERS` with the owner for their directory in the same PR. The CODEOWNERS gate
  only warns on unowned files; this rule requires the author to add the owner. Applies to new
  files and directories. Flag a new file/directory not covered by `.github/CODEOWNERS`. This
  complements the rename/delete requirement in `AGENTS.md`.
- `L1#commit-format` [Default: MUST-FIX]: Conventional Commits (`feat|fix|perf|refactor|test|docs|chore:`)
  with a sign-off; PR titles use one bracketed tag from the accepted list in `AGENTS.md`
  (`[BugFix]`, `[Performance]`, `[Test]`, `[CI]`, `[Feature]`, `[Doc]`, `[Misc]`, `[Community]`,
  `[Refactor]`, `[Revert]`).
- `L1#tests-run` [Default: SHOULD-FIX]: Unit tests for `vllm_ascend/` belong in
  `tests/ut/` and must be runnable on CPU. Flag dependencies on real NPU
  hardware that are not mocked by the test or existing fixtures.
- `L1#no-bloated-ut` [Default: SHOULD-FIX]: Do not over-write unit tests (`tests/ut/`).
  Flag tests that add volume without catching real regressions:
  (1) tautological assertions that can never fail or restate the source
  (asserting a constant equals its literal, `isinstance(x, MagicMock)` on a
  mock attribute, `is not None` as the only check, or toggling a flag the
  module never reads);
  (2) duplicate coverage already pinned in the same file or sibling tests
  (add new inputs to an existing `subTest`/`parametrize` table instead);
  (3) copy-pasted `@patch` stacks differing only in literals (merge into one
  `subTest`/`parametrize` table);
  (4) duplicated mock fixture boilerplate instead of reusing `tests/ut/conftest.py`
  or a local helper;
  (5) pure wiring tests whose only substance is `mock.assert_called_once_with(...)`
  instead of asserting observable behavior;
  (6) test volume disproportionate to a small change (e.g. a separate test
  class per attribute, config field, or review round).

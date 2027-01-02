# L1 Global Checklist

Cross-domain rules every PR is checked against. Owned by all maintainers
(multi-approval to change). Distilled from `AGENTS.md`; keep entries stable
IDs (`L1#slug`) so agent findings can cite them.

## Configuration

- `L1#env-var-source` [Default: MUST-FIX]: vLLM-Ascend must not add new environment variables;
  new configuration belongs in `AscendConfig` or `additional_config`. Business code may read
  environment variables that are defined by runtime dependencies, upstream vLLM, or another
  component. Every direct environment variable read, including `os.getenv()`,
  `os.environ.get()`, and `os.environ[...]`, must have a comment identifying its source.
  Reference vLLM-Ascend-defined variables through
  `vllm_ascend/envs.py`; adding such a variable is governed by
  `L2-external-interface#no-new-env-vars`. Do not read an environment variable that is neither
  defined in `envs.py` nor identified as owned by a documented external source. Applies to
  added or changed environment reads in all modules.
- `L1#no-raw-dict-config` [Default: MUST-FIX]: Business code must not read configuration
  through raw dictionary access on `additional_config`, such as
  `getattr(vllm_config, "additional_config", None).get("key", default)`,
  `vllm_config.additional_config.get("key", default)`, or `additional_config["key"]`.
  New configuration keys are parsed into typed fields in `AscendConfig`; business code
  consumes those typed fields. Applies to added or changed configuration reads in all
  modules, including modules outside the external-interface domain. Flag a direct raw
  dictionary read of a configuration key in business code. The typed-parsing, naming, and
  documentation requirements for new keys are in `L2-external-interface#no-raw-dict-config`.

## Code style

- `L1#top-level-imports` [Default: SHOULD-FIX]: Imports at the top of the file, except circular
  imports, lazy worker/isolation-process loading, and `TYPE_CHECKING` blocks.
- `L1#no-new-globals` [Default: MUST-FIX]: No new module-level mutable globals; pass dependencies
  explicitly. Allowed: `ALL_UPPER_CASE` constants and immutable config. If mutable module-level
  state is necessary, the PR must explain its lifetime and concurrency implications.
- `L1#no-magic-numbers` [Default: SHOULD-FIX]: Introduce a named constant when a number's meaning
  is not clear at its use site. Judge literal values such as 0, 1, and 2 by whether their
  meaning is evident in context instead of exempting them unconditionally; indices and test
  data are exempt. No lint checks this.
- `L1#english` [Default: SHOULD-FIX]: Comments, documentation, and tests must be in English.
  Applies to code comments, docstrings, test comments, and English documentation files. Flag any
  Chinese text in these places; it must be translated to English. Exceptions: official
  Chinese localization files (`README.zh.md`, `docs/source/locale/zh_CN/**`, and the paired
  `docs/source/_templates/*.zh.md` templates); literal test inputs and expected outputs;
  multilingual example content; and language-switch links.
- `L1#comment-why` [Default: SHOULD-FIX]: Workarounds, compatibility paths, special branches,
  and changed conditions with many non-obvious terms or nested `if` stacks need a concise comment
  explaining why each non-obvious clause or branch is necessary; otherwise readers cannot judge
  whether the code can be removed. Applies to any branch or condition that exists for a specific
  model, chip, operator, or upstream limitation. Do not require redundant comments for
  self-explanatory code. If a branch exists because the change lacks generalization verification
  and therefore needs many conditions to restrict its scope, add a TODO comment describing the
  future reduction or removal plan. Simplifying the condition is optional when its reasoning is
  documented; flag an unexplained complex condition. For branches covered by
  `L1#workaround-sunset`, cite that rule instead of reporting the same code twice.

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
  compatibility impact. The explanation must be in the PR description; do not rely on a code
  comment, as required by `vllm_ascend/worker/AGENTS.md`.
- `L1#model-registry-pattern` [Default: MUST-FIX]: Adapted models register in
  `vllm_ascend/models/__init__.py` following existing inheritance patterns;
  follow the model-adapter walkthrough for new models.
- `L1#workaround-sunset` [Default: SHOULD-FIX]: Any workaround for an operator, upstream, or
  temporary compatibility limitation must have a TODO comment next to the code tracking it.
  The TODO must identify the root cause or limitation, describe the workaround, and say when
  or under what condition the code can be removed. Link the upstream issue or PR when one
  exists; an upstream identifier is not required when none exists. Keep the workaround in one
  place instead of scattering compatibility branches, and prefer fixing the upstream defect or
  operator limitation. Applies to workarounds, temporary compatibility code, and TODO comments
  that track such code. Flag: (1) a workaround without a TODO; (2) a TODO that does not explain
  why the workaround exists or when it can be removed; (3) the same workaround duplicated
  across branches or files. Missing or incomplete tracking defaults to SHOULD-FIX; raise to
  MUST-FIX only when the workaround causes a demonstrated correctness or compatibility failure,
  or when duplicated workarounds produce inconsistent behavior with real impact. Monkey patches
  still require the dedicated sunset issue under `L2-patch#sunset-issue` (MUST-FIX).
- `L1#reuse-upstream` [Default: SHOULD-FIX]: Do not duplicate or redefine an existing upstream
  implementation. Reuse the upstream class or function when possible; if it cannot be reused,
  explain why in a comment or the PR description. Applies to new variables, helpers, classes,
  and weight-handling code. Flag: (1) redefining a variable/helper that upstream already
  provides; (2) duplicated logic between two paths that can be normalized; (3) code that should
  be merged into vLLM.

## PR hygiene

- `L1#release-note` [Default: SHOULD-FIX]: User-facing changes ship a release note fragment in
  `release_notes/fragments/<PR>.yaml`. Internal refactors, tests, CI and
  doc typos do not. Performance entries need a scenario and a measured
  effect; config changes need old → new + migration.
- `L1#codeowners-new-files` [Default: SHOULD-FIX]: A new file must be covered by an applicable
  owner entry in `.github/CODEOWNERS` in the same PR. An existing directory glob satisfies
  this; do not require a new line for every file. Add or update an entry only when no existing
  pattern covers the new file or directory and it is not intentionally exempt. Paths marked
  `SKIP(owner)` are deliberate exemptions. The CODEOWNERS gate only warns on unowned files;
  this rule requires coverage. Flag only a new file or directory that has neither an
  applicable owner nor a `SKIP(owner)` exemption. This complements the rename/delete
  requirement in `AGENTS.md`.
- `L1#commit-format` [Default: MUST-FIX]: Conventional Commits (`feat|fix|perf|refactor|test|docs|chore:`)
  with a sign-off; PR titles contain at least one change-type tag from the accepted list in
  `AGENTS.md` (`Pull Request Title Format`). Optional module tags may sit alongside it, as in
  `[BugFix][KV Pool]`; they do not replace the change-type tags, and multiple change-type tags
  are allowed.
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

## Retired rule IDs

These IDs were merged or removed in the follow-up to #27800. Historical findings may still cite
them; future reviews use the current rule that covers the same concern.

| Former ID | Current mapping |
| --- | --- |
| `L1#simplify-conditions` | `L1#comment-why` |
| `L1#upstream-pr` | `L1#reuse-upstream` |
| `L1#no-silent-none` | `general#runtime-crash`, `general#contract-break`, `general#logic-boundary`, `general#silent-corruption` |
| `L1#no-model-branch` | Removed; model implementations are model-specific, not shared paths |
| `L1#no-new-env-vars` | `L2-external-interface#no-new-env-vars` for new definitions and `L1#env-var-source` for reads |
| `L1#perf-measured` | Removed; performance claims are checked by `general#claim-mismatch` and missing measurements are coverage gaps |

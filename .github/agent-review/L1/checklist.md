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
  that are inherently necessary and each has a comment explaining why. Examples: PR #17594
  `device_op.py:66` ("too many conditions, simplify or add comments"); PR #17567
  `kimi_k3.py:109` ("do we need all these judgments?"); PR #25457 `platform.py:2323` ("remove
  this large number of judgment criteria and write the code more universally"); PR #24658
  `linear.py:111` ("remove these frightening judgment logics"); PR #26103 `utils.py:1610`
  ("simplify this judgement"); PR #25711 `attn_utils.py:1699` ("unmaintainable, please simplify").
- `L1#english` [Default: SHOULD-FIX]: Comments, documentation, and tests must be in English.
  Applies to code comments, docstrings, test comments, and English documentation files. Flag any
  Chinese text in these places; it must be translated to English. Exceptions: official
  localization files (`README.zh.md`, `docs/source/locale/zh_CN/`). Examples: PR #16456
  `kda_state_copy_plan.py:198` ("change Chinese annotations to English"); PR #16981
  `gbsa_gather性能优化方案.md` ("convert Chinese markdown to English"); PR #23122
  `test_msa_m3.py:1899` ("change Chinese annotation to English"); PR #20878
  `docs/kimi_k31_pcp.md` ("convert Chinese doc to English").
- `L1#comment-why` [Default: SHOULD-FIX]: Workarounds, compatibility paths, and special branches
  need a comment explaining why they are needed; otherwise readers cannot judge whether the code
  can be removed. Applies to any branch that exists for a specific model, chip, operator, or
  upstream limitation. Flag a special branch without a comment explaining the reason. For
  workarounds that also need a TODO with a removal condition, cite `L1#workaround-sunset`
  instead of reporting the same code twice. Examples: PR #24599 `attn_utils.py:674` ("add
  annotation to explain why we need it"); PR #18236 `lmhead_tp_utils.py:41` (explain this is a
  temporary solution for lmheadtp and that `should_skip_allreduce_across_dp_group` will be
  improved to solve the padding problem).
- `L1#no-silent-none` [Default: SHOULD-FIX]: Do not silently return `None` or silently fail.
  Provide a complete fallback implementation or raise an explicit error. Applies to functions
  that return `None` on an unsupported path and to callers that must add redundant `None`
  checks. Flag: (1) returning `None` without signaling an error; (2) a missing fallback branch
  that forces callers to check for `None`; (3) silent failure that hides an unsupported case.
  Examples: PR #21014 `device_op.py:74` ("why return None directly? Will this lead to silent
  bug?"); PR #21014 `device_op.py:1201` (implement the fallback branch in the function so
  callers do not need `None` checks); PR #21014 `indexer_q.py:84` ("will `return None` lead to
  silent bug?").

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
  branches scattered across files; (4) a long-lived fork without an upstream request. Examples:
  PR #20244 `model_runner.py:1334` (operator-restriction workaround needs a TODO with root
  cause, workaround, and resolution plan); PR #22085 `ascend_config.py:467` (TODO explaining why
  the code is needed and when it can be removed); PR #18425 `eplb_communicator.py:147` (TODO to
  revert when inplacecopy is supported on A5); PR #22665 `model_runner.py:310` (TODO to remove
  when FIA is sunset); PR #25210 `platform.py:2262` (TODO with sunset plan); PR #17270
  `linear_op.py:156` (remove after `mmreducescatter` is enabled on all models); PR #16981
  `attn_utils.py:1707` (adapt strided KV cache and sunset contiguous KV cache code); PR #25588
  `block_table.py:83` (common optimization: open a vLLM PR and add a TODO to remove the local
  code when merged); PR #17675 (PR comment: explain the FIA host-tensor dependency, the
  replacement operator, and the async-scheduling impact); PR #19572 `stair.py:291` (raise an
  issue with `torch_npu` about the dtype mismatch); PR #19017 `attention_c8_mxfp.py:373` (add a
  demand to operator developers instead of writing KV cache with `[]`); PR #18311
  `model_runner.py:596` (why not merge these codes into vLLM); PR #24148
  `model_states/default.py:365` (why add this to `forward_context` when vLLM does not need it).
- `L1#reuse-upstream` [Default: SHOULD-FIX]: Do not duplicate or redefine an existing upstream
  implementation. Reuse the upstream class or function when possible; if it cannot be reused,
  explain why in a comment or the PR description. Applies to new variables, helpers, classes,
  and weight-handling code. Flag: (1) redefining a variable/helper that upstream already
  provides; (2) duplicated logic between two paths that can be normalized; (3) code that should
  be merged into vLLM. Examples: PR #22665 `model_runner.py:333` (reuse upstream code instead of
  redefining `decode_query_len`); PR #18116 `w8a8_mxfp8.py:469` (normalize weight handling
  between megamoe and the small-op path); PR #21680 `model_runner.py:796` (why distinguish
  `model_execute` and `dummy_run` here; if required, add an annotation).
- `L1#no-model-branch` [Default: SHOULD-FIX]: Model-specific branches or classes must not leak
  into shared paths (for example, a `MetadataBuilder` subclass check inside `build_*`). Abstract
  it or add a TODO. Applies to shared builders, model forward, and shared ops. Flag: (1)
  `isinstance` checks on model-specific classes in shared builders; (2) model-specific fallback
  logic in model forward instead of the selection function; (3) model-specific information that
  should come from `KVCacheSpec`. Examples: PR #21627 `attn_utils.py:683` (`MetadataBuilder`
  subclass branch in `build_dattn_metadata`); PR #25457 `attn_utils.py:2118` (use `KVCacheSpec`
  uniformly for tensor transformation); PR #24365 `routed_experts.py:572` (fallback
  `moe_comm_method` in model forward instead of `select_moe_comm_method`).
- `L1#upstream-pr` [Default: SHOULD-FIX]: A general optimization should be proposed upstream. If
  it stays local, add a TODO explaining when it can be removed. Applies to optimizations that
  are not Ascend-specific. Flag a local optimization without an upstream PR or a TODO with a
  removal condition. For workarounds for an operator/upstream limitation, cite
  `L1#workaround-sunset` instead. Examples: PR #25588 `block_table.py:83` (common performance
  optimization: open a PR to the vLLM repository and add a TODO to remove the local code when
  merged); PR #18311 `model_runner.py:596` (why not merge these codes into vLLM).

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
  count, and the measured metric. Examples: PR #25207 `kimi_kda.py:81` ("how much is the
  performance benefit? `KDA_CONCAT_SIX_BETA_COLUMNS` is hard to understand; optimize `torch.cat`
  instead"); PR #24480 `deepgemm_lmhead.py:57` (why `format_cast` and `contiguous` in forward;
  falling back to `super()._apply_head` may be faster); PR #25711 `attn_utils.py:1699`
  (unmaintainable optimization code).
- `L1#codeowners-new-files` [Default: SHOULD-FIX]: New files must be added to
  `.github/CODEOWNERS` with the owner for their directory in the same PR. The CODEOWNERS gate
  only warns on unowned files; this rule requires the author to add the owner. Applies to new
  files and directories. Flag a new file/directory not covered by `.github/CODEOWNERS`. This
  complements the rename/delete requirement in `AGENTS.md`. Examples: PR #20167
  `flash_attention_v3.py`; PR #18604 `distributed/expert_transfer/`; PR #21373
  `compilation/static_kernel.py`; PR #21634 `ops/lightning_indexer_v2.py`; PR #22115
  `attention/quant_flashmla.py`; PR #22516 `ops/kda_recoverssm_records.py`; PR #25282
  `ops/gdn_recoverssm_ascendc.py`.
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

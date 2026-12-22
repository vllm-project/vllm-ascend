# L1 Reviewer-Experience Rules

Rules distilled from zzzzwwjj's review comments (130 comments, 28 rules).
They supplement `L1/checklist.md`; cite the specific `L1#rb-*` ID in findings.
Source: <https://zzzzwwjj.github.io/vllm-ascend-review> and
<https://github.com/zzzzwwjj/vllm-ascend-review/blob/main/docs/REVIEW-RULES.md>.

Default severities: `MUST-FIX` blocks merging, `SHOULD-FIX` asks for a fix,
`NIT` is a suggestion.

## Configuration and switches

- `L1#rb-config-env` [Default: MUST-FIX]: Do not add `VLLM_ASCEND_*` environment
  variables. User-facing switches go through typed configuration in
  `vllm_ascend/ascend_config.py`; reuse an existing upstream switch when it can
  express the setting. This restates `L1#no-new-env-vars`.
- `L1#rb-config-auto` [Default: SHOULD-FIX]: Derive the setting automatically
  when possible. Adding an external parameter is the last resort; first check
  whether the value can be inferred from the model, hardware, or existing
  configuration.
- `L1#rb-config-docs` [Default: SHOULD-FIX]: A new user-visible configuration key
  must be documented in `docs/source/user_guide/configuration/additional_config.md`
  (key, default, when it takes effect) with migration notes, and its release
  note fragment is named after the PR number. This complements
  `L1#no-raw-dict-config`.
- `L1#rb-config-validate` [Default: SHOULD-FIX]: External parameters need
  validation. Unsupported hardware or parameter combinations must fail at
  startup or be explicitly rejected, not fail later at runtime.

## Temporary workarounds and TODOs

- `L1#rb-todo-workaround` [Default: MUST-FIX]: Any workaround for an operator or
  upstream limitation must carry a TODO next to the code: root cause, workaround,
  and removal condition (upstream PR/issue number or version).
- `L1#rb-sunset` [Default: SHOULD-FIX]: Temporary code must be removable when the
  condition expires: state the sunset condition, link the upstream PR, and keep
  the workaround in one place instead of scattering compatibility branches.
- `L1#rb-upstream-first` [Default: SHOULD-FIX]: Prefer fixing an upstream defect
  or operator limitation with the upstream project or operator owner (issue, PR,
  or request) over keeping a long-lived fork in vllm-ascend.

## Code structure and maintainability

- `L1#rb-simplify` [Default: SHOULD-FIX]: Too many conditionals need
  simplification, or a comment explaining why each branch is necessary.
  Unmaintainable special-case stacks are a finding.
- `L1#rb-file-placement` [Default: SHOULD-FIX]: Put code in the right file.
  Sub-flows do not belong in the main flow file (`worker.py`,
  `model_runner.py`), and shared logic does not belong in a model-specific
  directory.
- `L1#rb-reuse-upstream` [Default: SHOULD-FIX]: Do not duplicate or redefine an
  existing upstream implementation. Reuse the upstream class or function when
  possible; if it cannot be reused, explain why.
- `L1#rb-remove-dead` [Default: SHOULD-FIX]: Delete unused classes, functions,
  variables, and branches completely.
- `L1#rb-no-model-branch` [Default: SHOULD-FIX]: Model-specific branches or
  classes must not leak into shared paths (for example, a `MetadataBuilder`
  subclass check inside `build_*`). Abstract it or add a TODO.

## Performance and optimization

- `L1#rb-perf-measured` [Default: SHOULD-FIX]: An optimization must show a
  measurable benefit (comparison data and scenario). Do not add a special path
  without it.
- `L1#rb-optimize-op` [Default: SHOULD-FIX]: Optimize the underlying operator
  instead of bypassing it (for example, optimize `torch.cat` or matmul rather
  than running linear through gmm).
- `L1#rb-upstream-pr` [Default: SHOULD-FIX]: A general optimization should be
  proposed upstream. If it stays local, add a TODO explaining when it can be
  removed.

## Documentation, comments, and English

- `L1#rb-english` [Default: MUST-FIX]: Comments, documentation, and tests must be
  in English. Chinese comments or documentation are a hard defect and must be
  fixed.
- `L1#rb-doc-placement` [Default: SHOULD-FIX]: Put documentation in the right
  place and explain why: model-specific notes go in that model's tutorial;
  operator documentation goes in the ops directory.
- `L1#rb-comment-why` [Default: SHOULD-FIX]: Workarounds, compatibility paths,
  and special branches need a comment explaining why they are needed.

## Ownership and collaboration

- `L1#rb-codeowners` [Default: MUST-FIX]: New files must be added to
  `.github/CODEOWNERS` with the owner for their directory. The CODEOWNERS gate
  only warns on unowned files; this rule requires the author to add the owner in
  the same PR.
- `L1#rb-owner-routing` [Default: SHOULD-FIX]: Route changes to the module owner:
  attention backends follow the model owner;
  `vllm_ascend/worker/v2/{input_batch,model_runner,model_states,block_table,states,utils}.py`
  have designated owners in `.github/CODEOWNERS`. Request those owners for
  changes to these files, and update `.github/CODEOWNERS` in the same PR when
  ownership changes.
- `L1#rb-no-mrv1` [Default: SHOULD-FIX]: Do not add Model Runner V1 code paths.
  The V1 runner has been removed; only Model Runner V2 is supported.
- `L1#rb-model-dir` [Default: SHOULD-FIX]: Model-specific classes and files go
  under `vllm_ascend/models/<model>/`, not in shared ops or under a generic
  class name.

## Correctness and robustness

- `L1#rb-no-silent-none` [Default: MUST-FIX]: Do not silently return `None` or
  silently fail. Provide a complete fallback implementation or raise an explicit
  error.
- `L1#rb-cross-hw` [Default: SHOULD-FIX]: When changing one backend or chip,
  check whether other backends and chips (310P, A3, A5) have the same problem.
- `L1#rb-no-risky-op` [Default: MUST-FIX]: Risky operations are not allowed, for
  example operations in logging or configuration paths that can cause problems
  (side effects, exceptions, or unsafe evaluation).
- `L1#rb-startup-validate` [Default: SHOULD-FIX]: Validate at startup what can be
  validated at startup (for example, model/platform checks) instead of exposing
  the error at runtime.

## PR hygiene

- `L1#rb-pr-title` [Default: NIT]: PR titles carry a bracketed tag (`[Feature]`,
  `[BugFix]`, `[Performance]`, `[Misc]`, etc.). This complements
  `L1#commit-format`.
- `L1#rb-pr-scope` [Default: SHOULD-FIX]: One PR does one thing. Unrelated
  changes bundled into the PR should be split out.

## Relationship to the three-step logic chain

`L1/principles.md` (purpose → implementation → architecture) guides whether the
PR should exist and whether the approach is reasonable. The `L1#rb-*` rules
above decide the specific findings and their default severities.

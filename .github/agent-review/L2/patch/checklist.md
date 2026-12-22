# Patch Domain Checklist

Rules for PRs touching `vllm_ascend/patch/`. The patch catalog in
`vllm_ascend/patch/__init__.py` is the source of truth: platform patches
apply globally before workers start, worker patches apply per worker.

- `L2-patch#registered` [Default: MUST-FIX]: Every new patch file must be registered in
  `vllm_ascend/patch/__init__.py` with the correct classification —
  platform (global) vs worker (non-global). An unregistered or
  misclassified patch is a MUST-FIX.
- `L2-patch#catalog-entry` [Default: SHOULD-FIX]: The catalog entry must carry targets, why,
  how and future_plan (+ related_pr when one exists). A new or changed
  patch without a catalog update, or with an empty why/future_plan, is a
  SHOULD-FIX.
- `L2-patch#upstream-plan` [Default: MUST-FIX]: Every patch carries a removal path ("remove
  when upstream merges X"). A patch with no related_pr and no future_plan
  means an unbounded lifetime — raise as MUST-FIX for discussion.
- `L2-patch#minimal-target` [Default: SHOULD-FIX]: Patches target the smallest upstream symbol
  set necessary. Broad-target patches (e.g. rewriting
  `torch.distributed.all_reduce` globally) need an explicit justification
  in the catalog why-field; flag patches that grew targets without one.
- `L2-patch#deprecated-channel` [Default: SHOULD-FIX]: A patch enabled via a deprecated env var
  (e.g. the since-removed balance scheduling `VLLM_ASCEND_BALANCE_SCHEDULING`) must keep
  additional_config as the primary switch and mark the env var deprecated;
  new patches must not add env-var-only switches.
- `L2-patch#behavior-audit` [Default: SHOULD-FIX]: Patches silently change upstream behavior for
  ALL users of the plugin, not only the opt-in feature. A patch that alters
  semantics without a feature switch (config/env) needs explicit
  justification in the PR.
- `L2-patch#sunset-issue` [Default: MUST-FIX]: Every new monkey patch,
  including new overrides in existing patch files, must have a dedicated
  sunset issue as required by
  [Patch Tracker #26187](https://github.com/vllm-project/vllm-ascend/issues/26187).
  The corresponding `Future Plan` entry in
  `vllm_ascend/patch/__init__.py` must include a link to the dedicated
  sunset issue. An upstream PR or a textual removal plan alone is
  insufficient. Contributors must also link their sunset issue back to
  #26187 for centralized tracking.

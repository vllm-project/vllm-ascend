# External Interface Domain Checklist

Rules for PRs touching the external configuration surface:
`vllm_ascend/ascend_config.py` and `vllm_ascend/envs.py`. These files define
the user-facing switches of vLLM Ascend; changes here affect every deployment
and are hard to remove after release. Owned by the owners of those files (see
CODEOWNERS). Entries cite stable IDs (`L2-external-interface#slug`).

## Adding or changing a switch

- `L2-external-interface#no-new-env-vars` [Default: MUST-FIX]: Adding a new
  vLLM-Ascend-defined environment variable is prohibited. This rule applies
  when a new key is added to the centralized `env_variables` dict in
  `vllm_ascend/envs.py`. Reads of environment variables controlled by other
  components are outside this rule and are allowed; an `os.getenv` or
  `os.environ.get` call alone is not a violation. New vLLM-Ascend configuration
  must be a typed field in `AscendConfig` (`vllm_ascend/ascend_config.py`),
  following the existing sub-config pattern (`EplbConfig`, `RlConfig`), and must
  reuse an existing upstream vLLM switch when it can express the setting. The
  only exception is when additional config cannot cover the case, for example a
  value needed before the vLLM config exists (process bootstrap, subprocess
  launch). The PR must state that strong reason, define the variable in the
  centralized `env_variables` dict in `envs.py`, document its default, valid
  range, and whether it is sensitive (credentials or keys), and reflect it in
  `docs/source/user_guide/configuration/env_vars.md`. "It is simpler" and "the
  surrounding code already uses one" are not reasons.

- `L2-external-interface#config-derive-automatically` [Default: SHOULD-FIX]:
  Before adding a field to `AscendConfig` or a new `additional_config` key,
  check whether the value can be inferred from the model, hardware profile, or
  existing configuration. Adding an external parameter is the last resort.
  Applies to new fields in `AscendConfig` and new `additional_config` keys.
  Flag a new external parameter whose value could be derived automatically.

- `L2-external-interface#config-documentation` [Default: MUST-FIX]: A new
  user-visible configuration key must be documented in
  `docs/source/user_guide/configuration/additional_config.md` with its key,
  type, default, valid range, and when it takes effect, plus migration notes
  when behavior changes. Applies to new fields in `AscendConfig` and new
  `additional_config` keys. Flag a missing or incomplete entry for such a key.

- `L2-external-interface#config-startup-validation` [Default: MUST-FIX]:
  External parameters must be validated for unsupported hardware or combinations
  at startup: raise an error or explicitly reject in `platform.py`
  (`check_and_update_config` / `_validate_model_config`) or in `AscendConfig`
  validation, rather than failing at runtime. Applies to new fields in
  `AscendConfig` and new `additional_config` keys. Flag missing validation that
  allows an unsupported combination to fail later at runtime.

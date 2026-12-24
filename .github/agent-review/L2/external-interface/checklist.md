# External Interface Domain Checklist

Rules for PRs touching the external configuration surface:
`vllm_ascend/ascend_config.py` and `vllm_ascend/envs.py`. These files define
the user-facing switches of vLLM Ascend; changes here affect every deployment
and are hard to remove after release. Owned by the owners of those files (see
CODEOWNERS). Entries cite stable IDs (`L2-external-interface#slug`).

## Adding or changing a switch

- `L2-external-interface#no-new-env-vars` [Default: MUST-FIX]: Adding a new
  `VLLM_ASCEND_*` environment variable in `vllm_ascend/envs.py` is prohibited.
  Applies to any new key in the `env_variables` dict or any new
  `os.getenv("VLLM_ASCEND_...")` read. User-facing switches must be typed
  fields in `AscendConfig` (`vllm_ascend/ascend_config.py`), following the
  existing sub-config pattern (`EplbConfig`, `RlConfig`), and must reuse an
  existing upstream vLLM switch when it can express the setting. The only
  exception is a variable that must exist before the vLLM config is available
  (process bootstrap, subprocess launch); the PR must state that strong
  reason, define the variable in the centralized `env_variables` dict in
  `envs.py`, document its default, valid range and sensitivity, and reflect it
  in `docs/source/user_guide/configuration/env_vars.md`. "It is simpler" and
  "the surrounding code already uses one" are not reasons.

- `L2-external-interface#config-discipline` [Default: SHOULD-FIX]: New external
  parameters must be justified, documented, and validated. Applies to new
  fields in `AscendConfig`, new `additional_config` keys, and new environment
  variables. Flag:
  - **Prefer automatic derivation.** Before adding a field to `AscendConfig`
    or a new `additional_config` key, check whether the value can be inferred
    from the model, hardware profile, or existing configuration. Adding an
    external parameter is the last resort.
  - **Document user-visible keys.** A new user-visible configuration key must
    be documented in
    `docs/source/user_guide/configuration/additional_config.md` with key, type,
    default, valid range, and when it takes effect, plus migration notes when
    behavior changes. The release note fragment must be named after the PR
    number.
  - **Validate at startup.** External parameters must be validated for
    unsupported hardware or combinations at startup: raise an error or
    explicitly reject in `platform.py` (`check_and_update_config` /
    `_validate_model_config`) or in `AscendConfig` validation, rather than
    failing at runtime.

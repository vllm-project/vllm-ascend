---
name: vllm-ascend-contribute
description: "Contribute to vllm-ascend: set up lint, run format.sh / CPU unit tests, follow DCO Signed-off-by and conventional commits, prefer --additional-config over new env vars, and prepare a PR that matches the project checklist."
---

# vLLM Ascend contribute and test

## Overview

Guide a contributor through local lint, unit tests, commit/DCO rules, and PR readiness for `vllm-project/vllm-ascend`.

Docs:

- Contributing: <https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/contribution/index.html>
- Testing: <https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/contribution/testing.html>
- Project rules: `AGENTS.md` at the repo root

## Hard constraints

- Commits must be DCO-signed: `git commit -s`. Include a conventional-commit style subject (`feat:`, `fix:`, `perf:`, `refactor:`, `test:`, `docs:`, `chore:`).
- Do **not** add new environment variables for user-facing config. Prefer typed keys under `--additional-config` in `vllm_ascend/ascend_config.py` and document them in `docs/source/user_guide/configuration/additional_config.md`. Env vars are last resort (bootstrap only) and must live in `vllm_ascend/envs.py` as `VLLM_ASCEND_*`.
- Keep imports at module top unless circular/lazy/`TYPE_CHECKING` exceptions apply. Avoid new mutable globals and magic numbers.
- Avoid `tensor.item()` on NPU device tensors in hot paths (sync cost). Prefer device-side ops or batched host transfers.
- Unit tests run on CPU with mocks. E2E / multi-card / performance need real NPU hardware — do not claim NPU results that were not produced; write "CI testing only" when appropriate.
- User-facing changes need a release-note fragment `release_notes/fragments/<PR number>.yaml` after the PR number exists. Pure internal/docs/tooling usually does not.
- If files are renamed/deleted, update `.github/CODEOWNERS` in the same change.
- New patches under `vllm_ascend/patch/` and new `model_runner` behavior need architectural justification in the PR description.

## Playbook

### 1) Lint setup (any OS)

```bash
python3 -m venv .venv
source ./.venv/bin/activate
pip install -r requirements-lint.txt
bash format.sh
# Full CI-style hooks:
bash format.sh ci
```

Inspect formatter edits and include them in the commit. If only `gitleaks-offline-scan` fails locally and the diff adds no secrets, proceed and let CI confirm.

### 2) CPU unit tests

From a prepared env (see testing guide). On CPU hosts:

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/$(uname -m)-linux/devlib
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut
# or a single file:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/test_ascend_config.py
```

Unit test layout: mirror source under `tests/ut/` with a `test_` prefix. Mock device-specific calls. Use the unittest style already in the tree.

Contributor containers often use `quay.io/ascend/vllm-ascend:nightly-main` with `ASCEND_VISIBLE_DEVICES` for NPU work; E2E examples:

```bash
VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/one_card/
```

Only run E2E when Ascend hardware (or CI) is available.

### 3) Implement the change

- Prefer upstream vLLM extension points; Ascend-specific models register in `vllm_ascend/models/__init__.py`.
- Patches: `vllm_ascend/patch/platform/` or `vllm_ascend/patch/worker/` — keep them minimal and document removal/upstream plan.
- Model runner: `vllm_ascend/worker/v2/model_runner.py` for v2.

### 4) Commit

```bash
git add <paths>
git commit -s -m "<type>: <summary>" -m "<why / validation>"
```

Body: problem, fix, and what you ran. No AI attribution trailers.

### 5) PR description (template)

Fill `.github/PULL_REQUEST_TEMPLATE.md`:

- What / why
- User-facing change? (yes → release note fragment)
- How tested (commands actually run; "CI testing only" without NPU)

Preserve any auto-appended `- vLLM version:` / `- vLLM main:` lines if editing an existing PR body.

Duplicate-work checks before proposing:

```bash
gh issue view <issue_number> --repo vllm-project/vllm-ascend --comments
gh pr list --repo vllm-project/vllm-ascend --state open --search "<issue_number> in:body"
gh pr list --repo vllm-project/vllm-ascend --state open --search "<short area keywords>"
```

## Related skills

- Model adaptation / NPU validation: `vllm-ascend-model-adapter`
- Ascend config keys: `vllm-ascend-additional-config`
- Release checklist / notes: `vllm-ascend-release`

## Deliverable

A focused diff, signed commit(s), lint/UT evidence, and a PR body that matches the checklist — without claiming hardware tests that were not run.

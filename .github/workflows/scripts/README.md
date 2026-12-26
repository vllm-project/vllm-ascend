# Workflow scripts

Helper scripts and shell entry points called by the workflows in this
directory. Data files (routing configs, timing tables, runner labels) live in
[`../configs/`](../configs/). Unit tests for the decision-core scripts live in
[`tests/`](tests/) and are developer-run (`pytest .github/workflows/scripts/tests/`);
they are not wired into any CI lane.

## PR gate (`pr_test.yaml`)

| File | Purpose |
| --- | --- |
| `ci_gate.py` | Gate verdict: aggregates every check into the required `ci-gate` result and the failure comment reasons. Includes the revert-waiver re-verification, the `non_ut_src` label axis, and the live `nightly-failure` label read. |
| `selection_mode.py` | Decides the select-tests mode: all / smoke / recommended / none. |
| `select_tests.py` | Collects, skips, routes and partitions tests into runner groups (`test_groups`). |
| `coverage.py` | Validates the coverage config (`estimated_times` entries, CPU-UT exclusions). |
| `merge_extra_recommended_tests.py` | Merges the OBS extra-recommendation list into the recommendation. |
| `run_selected_tests.sh` | Runs one selected test group on a runner. |
| `resolve_vllm_refs.py` | Resolves which vLLM refs a PR tests against (main vs `releases/v*`, `main2main` widening). |
| `revert_waiver.py` | Verifies `skip_ci` waivers for `[Revert]` PRs (`--confirm` re-checks on reruns). |
| `revoke_revert_waiver.py` | Revokes a waiver; used by `bot_revoke_revert_waiver.yaml`. |
| `codeowner_gate.py` | CODEOWNERS coverage + approval checks inside the gate job. |
| `refresh_ci_gate.py` | Re-runs the gate job in place; used by `bot_ci_gate_refresh.yaml`. |
| `coverage_comment.py` | Posts the coverage recommendation comment; used by `_selected_tests.yaml`. |
| `nightly_result_label.py` | Applies/removes the `nightly-failure` label; used by `bot_nightly_result_label.yaml`. |
| `ai_review.py` | AI code review agent runner; used by `ai_review.yml`. |

## Nightly, upstream and scheduled suites

| File | Purpose |
| --- | --- |
| `run_suite.py` | Executes a suite for the upstream lane; used by `_selected_tests_upstream.yaml` and `schedule_e2e_upstream_test.yaml`. |
| `resolve_daily_tests.py` / `resolve_nightly_tests.py` | Resolve the daily/nightly suites from the configs; used by the schedule workflows. `resolve_nightly_tests.py` validates base-config runner labels against the checkout's `.github/actionlint.yaml` and PR-derived labels against the trusted base-checkout allowlist (dispatch-box and CPU/build pools are rejected). |
| `resolve_latest_release_branch.py` | Picks the release branch a coverage run targets; used by `schedule_test_coverage.yaml`. |
| `collect_build_info.py` | Collects build metadata; used by `_collect_build_info.yaml`. |
| `collect_download.py` | Collects download artifacts for nightly runs. |
| `collect_merged_new_tests.py` | Collects newly added tests across merged PRs; used by `pr_supplement_new_tests.yaml`. |
| `update_daily_issue.py` | Updates the daily-test tracking issue. |
| `update_estimated_times.py` | Rewrites `estimated_times.yaml` from measured CI timings; used by `schedule_daily_test.yaml`. |
| `install_main2main_flow.sh` | Sets up the main2main dual-version environment; used by `_main2main_pr_job.yaml`. |

## csrc build cache

| File | Purpose |
| --- | --- |
| `resolve_csrc_cache_targets.py` | Computes csrc cache targets from `../configs/csrc_cache_targets.json`. |
| `prepare_csrc_l1_restore.py` | Prepares the L1 csrc cache restore for the `csrc-l1-restore` composite action (`.github/actions/csrc-l1-restore`), used by the build and nightly workflows. |
| `stage_ci_actions.sh` | Stages GitHub Actions runners for build/E2E jobs. |

## Lint, docs and i18n

| File | Purpose |
| --- | --- |
| `gitleaks.sh` | Secret scan entry point for pre-commit and the `pre-commit` job. |
| `run_mypy_parallel.py` | Runs mypy across Python versions in parallel. |
| `check_md_links.py` | Documentation link check; used by `schedule_doc_linkcheck.yaml`. |
| `po_translate.py` / `detect_po_changes.py` | zh_CN translation pipeline; used by `schedule_doc_translate.yaml`. |
| `assemble_coverage.py` | Assembles coverage reports; used by `_selected_tests.yaml`. |

## Layout notes

- Config data lives in [`../configs/`](../configs/): `test_config.yaml`
  (routing + curated suites), `estimated_times.yaml` (per-file run times),
  `runner_label.json` (runner labels), `csrc_cache_targets.json`,
  `main2main_tests.json`, `upstream_config.yaml` (upstream suite pins).
- `wheel/` holds the per-platform wheel publishing tools (PEP 8006 variants);
  used by `schedule_release_code_and_wheel.yml`.
- Scripts that decide the gate verdict or the test selection
  (`ci_gate.py`, `selection_mode.py`, `select_tests.py`, `coverage.py`,
  `run_selected_tests.sh`, `resolve_vllm_refs.py`) are
  pinned by unit tests and listed in `pr_test.yaml`'s `ci_pipeline_logic`
  path filter: a PR touching them selects more of the suite.

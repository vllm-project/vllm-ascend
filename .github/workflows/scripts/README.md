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
| `main2main_automerge.py` | Requests GitHub squash auto-merge for the tested head after `ci-e2e-main2main` succeeds. |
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

### Main2main auto-merge

`publish-suite-status` requests auto-merge before dispatching the gate evaluation.
The `main2main` label authorizes auto-merge for any author or fork.
The step checks that the label is still present and that the PR is open,
ready for review, targeting `main`, and at the tested commit.
The step reuses the repository's `PAT_TOKEN` so a merge can trigger downstream
push workflows. The token must have permission to enable auto-merge.
If the secret is unset, the step skips the request.

Each retry rechecks the live PR before requesting auto-merge again. The step
retries twice after 1s and 2s, honoring numeric `Retry-After` delays up to 60s.
Longer delays and permanent errors stop retries.

The step leaves existing auto-merge requests intact. A failed request does
not change the CI result. A maintainer can enable auto-merge manually or
merge an already mergeable PR. Repeating `/ci run` skips a suite that already
passed on the same commit.

## PR triage

| Workflow | [`pr_labeler.py`](pr_labeler.py) command | What it does |
| --- | --- | --- |
| [`bot_pr_create.yaml`](../bot_pr_create.yaml) | `label-first-timer` | On PR open, adds `first-time-contributor` if the author is human and has no merged PRs in this repository. |
| [`bot_pr_labeler.yaml`](../bot_pr_labeler.yaml) | `sync` | Syncs path and conflict labels. Removes `fast-track` on a new commit or a confirmed conflict. |
| [`bot_ci_gate_status.yaml`](../bot_ci_gate_status.yaml) | `update-fast-track` | Adds `fast-track` to eligible PRs when all tests selected for the current commit pass. Removes it if any fail. |

On PR open, reopen or push, `sync` reads [`.github/labeler.yml`](../../labeler.yml)
from the PR's base branch. The script runs directly on the CPU runner with
only the Python standard library. Keep the file's block indentation and use
one `changed-files` / `any-glob-to-any-file` rule per label with single-quoted
globs. If a rule is unsupported, the bot skips all path label changes but
still handles `merge-conflicts` and `fast-track`.

A single `*` matches within a path segment and `**` spans directories.
The bot adds matching labels and removes only configured path labels that no
longer match. Branch scans and conflict retries skip path matching.

The repository must already have `merge-conflicts` and the configured path
labels. The bot creates `first-time-contributor` and `fast-track` on first use.
A manual change to either review label stops the bot from managing that label
for the rest of the PR.

In `pr_labeler.py`, `FAST_TRACK_ALLOWLIST` and `FAST_TRACK_DENYLIST`
start empty and accept lowercase author logins. They apply only to `fast-track`.
The denylist takes precedence. The allowlist waives only the need for five
merged PRs or a follow-up commit.

The head commit counts as a follow-up when its `committedDate` is later than
the latest `submittedAt` from another human reviewer. The check ignores who
pushed the commit. It excludes reviews by the PR author and accounts with
GitHub's `Bot` type or a `[bot]` suffix.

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
| `csrc_hash.py` | Computes the shared Git index digest for tracked native build inputs. |
| `nightly_csrc_l0.py` | Records and verifies native outputs for PR Nightly images and run-local artifacts. |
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

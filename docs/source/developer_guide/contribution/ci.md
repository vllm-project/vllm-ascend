# How CI works

This page explains what runs on a pull request, how to read the results, and what to do when it fails. If you only need the commands, go to [Slash Commands](../../community/slash-commands.md). To submit the pull request itself, see [Submit a pull request](./pull_requests.md).

## What runs on a pull request

One workflow, [`pr_test.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/pr_test.yaml) (`PR CI`), serves three modes; the trigger picks the mode and every mode writes its own per-suite commit status on the PR head SHA. The required `ci-gate` GitHub Actions check run is then computed by aggregating them.

| Mode | When it runs | What it does | Status |
| --- | --- | --- | --- |
| `basic` | PR opened or reopened | The lightweight tier: PR title check, secret scan, lint hooks and mypy (`pre-commit`), advisory CodeQL (`codeql`), the coverage recommendation, test selection, and the selected unit tests on CPU (`unit-test`). | `ci-basic` |
| `e2e` | `/ci run` | Runs whatever the PR's current labels authorize: the lightweight tier if `ci-basic` is not already green on this commit, plus the precise NPU E2E with `ready-precise`. Dispatches the `main2main` mode when that label is present. | `ci-e2e` |
| `main2main` | `/ci run` with `main2main` | The full suite on both the verified vLLM main commit and the matched release tag. | `ci-e2e-main2main` |
| `publish-suite-status` job (last step of `PR CI`) | After each PR CI mode's jobs finish | Packages the suite's verdict artifact; for dispatched modes (`e2e`, `main2main`), writes the mode's own suite status and dispatches `ci-gate-evaluate` to `bot_ci_gate_status.yaml`. | `ci-e2e` / `ci-e2e-main2main` |
| gate bot | After a `basic` run, a `ci-gate-evaluate` dispatch, or a review | `.github/workflows/bot_ci_gate_status.yaml` is the single writer of the required `ci-gate` GitHub Actions check run (via `GITHUB_TOKEN` `checks: write`): it publishes `ci-basic` for `basic` runs (fork PR runs have no secrets to write it themselves), and runs `ci_gate_status.py` for `basic` runs, review signals, and `ci-gate-evaluate` dispatches (from `publish-suite-status`, `/ci skip`, `/ci ignore-owner`, and the nightly-result bot). | `ci-basic` / `ci-gate` |

Modes run in isolated concurrency groups, so one mode's run never cancels another in flight; the per-suite statuses are what prevents one suite's result from being overwritten by another's.

The last row matters most for you. `ci-gate` is the status that blocks or allows the merge, and it fails when a required suite failed or when something is still missing, such as a test label or an owner approval.

CodeQL (`codeql`) runs as an advisory security scan: a failed or cancelled scan reports a warning but does not block `ci-gate` and does not skip `unit-test` or the E2E jobs.

The repository does not run the full test suite on every pull request. The NPU runners are a shared resource, so the run is limited to what the change can affect.

## Triggers and labels

The lightweight tier (`basic` mode) runs when a pull request is opened or reopened. A push does not start anything, because an intermediate commit would otherwise occupy the NPU runners: the new commit simply has no `ci-gate` status yet, so the pull request stays blocked until someone comments `/ci run` (or the pull request is reopened), which tests the latest commit for the scopes its current labels authorize.

Labels authorize scopes but never trigger runs by themselves: after a maintainer adds `ready-precise` or `main2main`, someone comments `/ci run` to execute the newly authorized suite. Adding any other label starts nothing.

Which suites `/ci run` executes is decided by the labels and by the changed paths.

| Label or change | `/ci run` executes |
| --- | --- |
| no run-enabling label | The lightweight tier only (skipped when `ci-basic` is already green on this commit). Source changes are reported by the gate as "needs `ready-precise`". |
| `ready-precise` | The lightweight tier plus the tests that cover the changed lines and every test file the pull request adds or changes. |
| `main2main` | Dispatches the `main2main` mode instead of the precise suite: the full suite, once against the verified vLLM main commit and once against the matched release tag. |
| A change that only touches the test selection or execution pipeline logic, for example `select_tests.py` | The smoke pair from `curated_tests.smoke`: one unit test and one E2E test, proving the machinery end to end. The E2E part still waits for a label. |
| A change that touches both the pipeline and source files, for example `requirements.txt` | The recommendation, with the CPU unit tests forced in as a fallback so the dependency change cannot merge with zero tests run. |

Only users with triage permission or above can add a label. The PR author cannot.

A pull request that changes source code cannot merge until a `/ci run` with `ready-precise` or `main2main` has passed. These paths count as source code:

- `vllm_ascend/`, `setup.py`, `csrc/`, `cmake/`, `CMakeLists.txt`
- `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `packages.txt`
- `tests/e2e/pull_request/`
- `tools/`

A pull request whose only source change is under `tests/ut/` does not need a label: it cannot change NPU behavior, so the gate passes once the lightweight tier has passed (the changed test files are selected automatically). This also means it can merge from the `basic` mode alone, without any `/ci run`.

Markdown files are excluded, and so are two files that cannot change runtime behavior: the comment catalog in `vllm_ascend/patch/__init__.py` and `tools/collect_contributors.py`.

Adding any other label — for example the `documentation` and `module:*` labels that the bot adds — triggers no workflow at all and leaves the existing statuses untouched.

## How tests are selected

With `ready-precise` or no label, CI selects tests in two steps:

1. The `lb-actions/precision-test` plugin recommends the tests that cover the changed lines, using the coverage mapping built from earlier runs. If a changed line has no mapping, it falls back to the enclosing function and then to the file.
2. `select_tests.py` routes each recommended test to a runner by its path and splits the tests of each runner into balanced groups, using the estimated run time of each test.

The selected unit tests run in `unit-test`. The selected E2E tests run only when a label asks for them.

A PR that only changes the test selection or execution pipeline (the `ci_pipeline_logic` paths) runs the smoke pair from `curated_tests.smoke` instead: one unit test and one E2E test that prove the machinery end to end. A PR that also touches source files (for example `requirements.txt`) is recommended tests as usual, and its dependency change additionally forces the CPU unit tests so it can never merge with zero tests run.

Test files that the pull request adds or changes are always selected, even before any coverage mapping exists for them. The mapping matters for later pull requests: a test is recommended for a change when an earlier run has recorded that the test covers those lines.

## Which runner a test runs on

The rules live in the `runner_mapping` section of `configs/test_config.yaml`. This is the only copy of them in the documentation. `select_tests.py` applies them in this order:

1. The most specific pattern wins. Patterns are sorted longest first.
2. A few individual files are pinned to a partition by a pattern of their own, for example A5-only tests to the `a5-4` partition.
3. The directory decides the default partition. Unit tests do not go through these rules: every file under `tests/ut/` is collected into one group that runs in the `unit-test` job on a CPU runner.

| Test path | Partition | Hardware |
| --- | --- | --- |
| `tests/e2e/pull_request/one_card/` | `a2-1` | A2, one card |
| `tests/e2e/pull_request/two_card/ops/` | `a3-2-ops` | Generic A3, two cards |
| `tests/e2e/pull_request/two_card/` | `a3-2` | A3, two cards |
| `tests/e2e/pull_request/four_card/` | `a3-4` | A3, four cards |
| A pinned A5 test | `a5-4` | A5, four cards |

4. A file whose name contains `_310p` uses the `310p` entry of the directory it is in, when that entry exists:

| Test path | Partition | Hardware |
| --- | --- | --- |
| `tests/e2e/pull_request/one_card/_310p/` | `310p-1` | 310P, one card |
| `tests/e2e/pull_request/two_card/_310p/` | `310p-2` | 310P, two cards |
| `tests/e2e/pull_request/four_card/_310p/` | `310p-4` | 310P, four cards |

The `partition` section of the same file maps each partition to the exact runner label and says how many balanced groups it is split into.

`a3-2-ops` keeps single-card operator tests together in one group. For device runs without coverage, the runner distributes the selected tests across both cards and runs one pytest process per card. When partitioning by time, the selector uses the per-file value from `estimated_times.yaml` first (also for `::nodeid` selections) and falls back to 45 seconds for operator files without an estimate. New PR E2E files still need an estimated-time entry.

`tests/e2e/pull_request/eight_card/` holds no test files and has no routing rule. A test placed there is not selected. With `/ci e2e` it is skipped with a warning, and the run fails with `No valid test paths matched` when nothing else is left. Do not place a test there.

To see where a test is routed without opening a pull request:

```bash
python3 .github/workflows/scripts/select_tests.py \
  --explicit-e2e-tests tests/e2e/pull_request/one_card/model_runner_v2/test_qwen3_0_6B_basic.py
```

## Reading the results

- **Suite statuses and `ci-gate` check run.** Each suite mode posts one commit status on the tested commit (`ci-basic`, `ci-e2e`, `ci-e2e-main2main`), and `ci-gate` — the aggregated GitHub Actions check run — decides whether the pull request can merge. All of them appear in the PR's Checks tab.
- **Gate comment.** When the gate fails or is pending, a bot posts one comment headed `ci-gate: failure` (or `pending`). It lists every reason: a failed suite, a missing test label, or files that wait for an owner approval. The comment is updated in place after each evaluation, and its header states the commit it describes and the time of that evaluation (UTC+8), so a stale verdict is visible as such. When the gate passes, it flips to a `success` note. Read this comment first.
- **Coverage comment.** After the tests, a bot posts the lines of your change that the tests did not cover.
- **Job logs.** Open the failed workflow run in the Checks tab for the log of the failing job.

## When CI fails

**`pre-commit` failed.** Run `bash format.sh ci` locally and fix what it reports. mypy only runs in CI, so open the job log when the local run passes and CI still fails. See [Code style](./code_style.md).

**`select-tests` failed.** Open the job and find the failing step: the checkout, the configuration check, or the selection itself. The configuration check fails, for example, when a PR E2E test file has no entry in `estimated_times.yaml`, when a CPU unit test has one, or when a routing pattern is invalid. Register the test as described in [Add a test to the PR suite](./testing.md#add-a-test-to-the-pr-suite).

**An E2E test failed.**

- Look at the log group of the failed test in the job log. Each test has its own group.
- A test that fails on the main branch fails on your pull request for the same reason. Check the recent nightly runs before you debug your change.
- Some tests fail intermittently. The sleep-wake tests ([#19063](https://github.com/vllm-project/vllm/issues/19063), [#19686](https://github.com/vllm-project/vllm/issues/19686)) and `test_d3` ([#21410](https://github.com/vllm-project/vllm/issues/21410)) are known to be flaky. Comment `/ci rerun` to run only the failed jobs again.
- When several pull requests fail in the same shared test, first suspect a recent change on the main branch that the test was rebased on.

**The gate asks for a test label.** A maintainer has to add `ready-precise` or `main2main`, then someone comments `/ci run` to execute the newly authorized suite. Ask for the label in a comment if nobody has. This only happens when the PR changes non-UT source code; a PR that only changes `tests/ut/` merges without a label.

**The gate reports missing owner approvals.** See [CODEOWNERS approval gate](./pull_requests.md#codeowners-approval-gate).

## Workflow conventions

### The schedule_ prefix

Workflow files under `.github/workflows/` whose names start with `schedule_` belong to the recurring CI family: nightly, weekly, documentation, coverage, and similar periodic jobs. The `schedule_` prefix does **not** guarantee that the workflow declares a GitHub Actions `schedule:` (cron) trigger.

Some `schedule_*.yaml` files omit `schedule:` on purpose and are dispatched by the project's external automation through `workflow_dispatch` instead. The external scheduler has more control over when resource-heavy NPU jobs run.

Workflows with a native cron trigger:

| Workflow | Additional triggers |
| --- | --- |
| `schedule_codeql_image_build.yaml` | `create` (release branches), `pull_request`, `workflow_dispatch`, `push` |
| `schedule_doc_linkcheck.yaml` | PR path filter, `workflow_dispatch` |
| `schedule_doc_translate.yaml` | `workflow_dispatch` |
| `schedule_e2e_upstream_test.yaml` | - |
| `schedule_lint_image_build.yaml` | `create` (release branches), `pull_request`, `workflow_dispatch`, `push` |
| `schedule_stale_manage.yaml` | `issue_comment` |

Workflows without a cron trigger, dispatched externally via `workflow_dispatch`:

| Workflow | Additional triggers |
| --- | --- |
| `schedule_daily_test.yaml` | `repository_dispatch` |
| `schedule_doc_getting_started_test.yaml` | PR path filter |
| `schedule_e2e_test.yaml` | - |
| `schedule_image_build_and_push.yaml` | PR label, `push` |
| `schedule_main2main.yaml` | - |
| `schedule_nightly_image_build_with_base.yaml` | - |
| `schedule_nightly_test_310p.yaml` | - |
| `schedule_nightly_test_a2.yaml` | - |
| `schedule_nightly_test_a3.yaml` | - |
| `schedule_nightly_test_a3_560t.yaml` | - |
| `schedule_nightly_test_a5.yaml` | - |
| `schedule_release_code_and_wheel.yml` | `push` |
| `schedule_test_coverage.yaml` | - |
| `schedule_weekly_test_310p.yaml` | - |
| `schedule_weekly_test_a2.yaml` | - |
| `schedule_weekly_test_a3.yaml` | - |
| `schedule_weekly_test_a3_560t.yaml` | - |

`pr_main2main_command.yml` also patrols the newest open main2main pull request every two hours: it comments the next slash command (`/pr main2main --resolve-review`, `/pr main2main --rebase`, `/pr main2main --fix`, `/ci run`, or `/ci rerun`) instead of running maintenance work directly. It runs on a `repository_dispatch` event (`main2main-patrol`) that the external scheduler fires, so it does not appear in the table. One workflow outside the `schedule_` family has a cron trigger: `recipes-preview-comment.yml`, which refreshes recipe preview links hourly.

### Lightweight CI images

CI helper jobs use
`swr.ap-southeast-1.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend/vllm-ascend-ci:lite-tools`
for test planning, workflow orchestration, PR automation, artifact processing
and report uploads. The image supports AMD64 and ARM64. Set the
`CI_IMAGE_REGISTRY` repository variable (under **Settings → Secrets and
variables → Actions → Variables**) to override the registry host used by
these CPU jobs when they run in a different region. The value is a bare
registry host with no scheme, path, or trailing slash (for example
`swr.cn-north-12.myhuaweicloud.com`), because the workflows prefix it to
`/base_image/ascend-ci/vllm-ascend/vllm-ascend-ci:<tag>`.

Run **Image Build Tools** manually to publish to Quay. The `tag` input defaults
to `lite-tools`. Wait for the image to sync to SWR before merging changes that
require new tools. PRs validate both architectures without publishing.

See [Lint Images](https://github.com/vllm-project/vllm-ascend/blob/main/.github/TEST_README.md#lint-images)
for pre-commit images and registry credentials.

CodeQL container images are built per branch from
`.github/workflows/dockerfiles/Dockerfile.codeql`. Each image pre-extracts
the pinned bundle into `/opt/codeql-toolcache/CodeQL/<version>/x64` with a
`.complete` marker; the PR `codeql` job links it into `RUNNER_TOOL_CACHE`
so `tools: linked` uses the bundled CLI instead of extracting the archive
on every run.

- `.../vllm-ascend-ci:codeql-main` for main.
- `.../vllm-ascend-ci:codeql-releases-v*` for release branches.

Each branch pins the CodeQL bundle version compatible with its
`github/codeql-action` version. The image is based on Ubuntu 24.04 and must
ship Git 2.38 or newer: because the repository has the
`csrc/third_party/catlass` submodule, older Git disables CodeQL overlay
analysis and forces every PR scan to build a full database.

The main image is rebuilt daily by the scheduled **Image Build CodeQL**
workflow. Non-PR builds triggered from main also build a Python overlay-base
database from the checked-out branch and store the database and
`base-database-oids.json` under `/opt/codeql-overlay-base`. The PR `codeql`
job copies that snapshot into `$RUNNER_TEMP/codeql_databases` and sets
`CODEQL_OVERLAY_DATABASE_MODE=overlay`, so only files changed since the image
was built are re-extracted and cached query stages are reused. When an image
has no overlay-base database the job falls back to a full analysis.

Upgrading main does not change release-branch images.

Run **Image Build CodeQL** manually (optionally with `release_branch`) to
publish a new bundle version to Quay.

Wait for the image to sync to SWR before merging the consumer workflow.

### Authoring a workflow

- Bot and orchestration jobs run on the self-hosted CPU pool. Never place them on GitHub-hosted runners, and never let them consume NPU machines.
- A job that needs tooling declares a `container:` image. Do not assume that a tool exists on the runner host. The images are built from `.github/workflows/dockerfiles/`.
- Untrusted text such as PR titles, comment bodies, and branch names travels through files or environment variables. It is never interpolated into a shell command line.
- `actions/checkout` uses `persist-credentials: false` unless the job pushes.
- A workflow that fork pull requests can trigger must not execute pull request code in a step that holds credentials.
- Comment-driven workflows declare a `concurrency` group keyed by the pull request or issue number, so that a burst of comments does not interleave.
- A workflow that selects, routes, or runs tests forces the full suite on every pull request that changes it.

`.github/TEST_README.md` in the repository describes the selective testing system and its scripts in detail.

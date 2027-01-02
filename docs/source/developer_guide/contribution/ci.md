# How CI works

This page explains what runs on a pull request, how to read the results, and what to do when it fails. If you only need the commands, go to [Slash Commands](../../community/slash-commands.md). To submit the pull request itself, see [Submit a pull request](./pull_requests.md).

## What runs on a pull request

One workflow, [`pr_test.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/pr_test.yaml) (`PR CI`), serves three modes. An authorized `/ci run` comment triggers a single `pr-ci-run` dispatch. The `prepare` job selects the mode from the PR's labels and the suite results already available for the current commit.

| Mode | When it runs | What it does | Status |
| --- | --- | --- | --- |
| `basic` | PR opened or reopened, or `/ci run` when only the lightweight tier is missing | Checks the PR title, runs the secret scan, lint hooks, mypy and advisory CodeQL, then selects and runs recommended CPU unit tests. | `ci-basic` |
| `e2e` | `/ci run` with `ready-precise` | Runs the precise NPU E2E tests and any missing basic checks in the same run. | `ci-e2e` |
| `main2main` | `/ci run` with `main2main` | Runs any missing basic checks and the full suite, including unit tests. PRs targeting `main` test both the verified vLLM main commit and the matched release tag. Release branches test only the release tag. | `ci-e2e-main2main` |
| `publish-suite-status` job | After the tests finish | Packages the verdict artifact. For `/ci run`, it publishes each suite's result on the tested commit and dispatches `ci-gate-evaluate` to the gate bot. | `ci-basic` / `ci-e2e` / `ci-e2e-main2main` |
| gate bot | After an automatic `basic` run, a `ci-gate-evaluate` dispatch, or a review | `.github/workflows/bot_ci_gate_status.yaml` publishes `ci-basic` from the artifact for PR open and reopen events, since fork PR runs lack write credentials. It aggregates suite results and reviews into the required `ci-gate` commit status. | `ci-basic` / `ci-gate` |

All three modes share one concurrency group per PR. In Actions, the run title shows the scope requested at dispatch, for example `PR CI · main2main · PR #123`. A `/ci run` request waits for the active run to finish. The `prepare` job then rejects requests for an outdated head SHA and checks the current labels and suite results. A passing `ci-basic` status stays green even if a later E2E suite fails.

The last row matters most for you. `ci-gate` is the status that blocks or allows the merge, and it fails when a required suite failed or when something is still missing, such as a test label or an owner approval.

CodeQL (`codeql`) runs as an advisory security scan: a failed or cancelled scan reports a warning but does not block `ci-gate` and does not skip `unit-test` or the E2E jobs.

The repository does not run the full test suite on every pull request. The NPU runners are a shared resource, so the run is limited to what the change can affect.

## Triggers and labels

Opening or reopening a pull request runs the lightweight tier (`basic` mode). For PRs targeting `main`, a push triggers the `pr_cancel_command.yml` workflow on `synchronize`. It cancels the previous PR CI run without starting tests or publishing results for the new commit. Release branches use their own workflows and may leave the previous run active. Comment `/ci run` to test the new commit.

Labels authorize scopes but never trigger runs by themselves: after a maintainer adds `ready-precise` or `main2main`, someone comments `/ci run` to execute the newly authorized suite. Adding any other label starts nothing.

Which suites `/ci run` executes is decided by the labels and by the changed paths.

| Label or change | `/ci run` executes |
| --- | --- |
| no run-enabling label | The lightweight tier only (skipped when `ci-basic` is already green on this commit). Source changes are reported by the gate as "needs `ready-precise`". |
| `ready-precise` | The lightweight tier plus the tests that cover the changed lines and every test file the pull request adds or changes. |
| `main2main` | The full suite, including all selected CPU unit tests even if `ci-basic` already passed. This label takes precedence over `ready-precise`. |
| A change that only touches the test selection or execution pipeline logic, for example `select_tests.py` | The smoke pair from `curated_tests.smoke`: one unit test and one E2E test, proving the machinery end to end. The E2E part still waits for a label. |
| A change that touches both the pipeline and source files, for example `requirements.txt` | The recommendation, with the CPU unit tests forced in as a fallback so the dependency change cannot merge with zero tests run. |

Only users with triage permission or above can add a label. The PR author cannot.

For PRs targeting `main`, the `main2main` label also authorizes GitHub auto-merge, including for PRs from personal forks. After the full suite passes, CI requests auto-merge if the label is still present and the tested commit is still the PR head. GitHub still requires the usual reviews and checks.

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
2. File-specific patterns take precedence over directory defaults. A5-only tests use the smallest registered A5 partition that fits the test.
3. The directory decides the default partition. Unit tests do not go through these rules: every file under `tests/ut/` is collected into one group that runs in the `unit-test` job on a CPU runner.

| Test path | Partition | Hardware |
| --- | --- | --- |
| `tests/e2e/pull_request/one_card/` | `a2-1` | A2, one card |
| `tests/e2e/pull_request/two_card/ops/` | `a3-2-ops`, plus `also: a5-1` | Generic A3, two cards, and A5, one card |
| `tests/e2e/pull_request/two_card/` | `a3-2` | A3, two cards |
| `tests/e2e/pull_request/four_card/` | `a3-4` | A3, four cards |
| A pinned A5 test using one card | `a5-1` | A5, one card |
| A pinned A5 test using two cards | `a5-2` | A5, two cards |
| A pinned A5 test using four cards | `a5-4` | A5, four cards |

4. A file whose name contains `_310p` uses the `310p` entry of the directory it is in, when that entry exists:

| Test path | Partition | Hardware |
| --- | --- | --- |
| `tests/e2e/pull_request/one_card/_310p/` | `310p-1` | 310P, one card |
| `tests/e2e/pull_request/two_card/_310p/` | `310p-2` | 310P, two cards |
| `tests/e2e/pull_request/four_card/_310p/` | `310p-4` | 310P, four cards |

The `partition` section of the same file maps each partition to the exact runner label and says how many balanced groups it is split into.

`a3-2-ops` keeps single-card operator tests together in one group. For device runs without coverage, the runner distributes the selected tests across both cards and runs one pytest process per card. The `also: a5-1` entry in `runner_mapping` schedules the same selected files on the single-card A5 runner `linux-a5-1`, and they run there as one pytest batch. When partitioning by time, the selector uses the per-file value from `estimated_times.yaml` first (also for `::nodeid` selections) and falls back to 45 seconds for operator files without an estimate. New PR E2E files still need an estimated-time entry.

`tests/e2e/pull_request/eight_card/` holds no test files and has no routing rule. A test placed there is not selected. With `/ci e2e` it is skipped with a warning, and the run fails with `No valid test paths matched` when nothing else is left. Do not place a test there.

To see where a test is routed without opening a pull request:

```bash
python3 .github/workflows/scripts/select_tests.py \
  --explicit-e2e-tests tests/e2e/pull_request/one_card/model_runner_v2/test_qwen3_0_6B_basic.py
```

## Reading the results

- **Suite statuses and `ci-gate` commit status.** Each suite has its own commit status (`ci-basic`, `ci-e2e`, `ci-e2e-main2main`), even when two suites share a run. The aggregated `ci-gate` commit status decides whether the pull request can merge. All of them appear in the PR's merge status box.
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

PR scans use the CodeQL image for the target branch (`codeql-main` or
`codeql-releases-v*`). They reuse the bundled CLI when its version matches
`github/codeql-action`. Python scans also reuse the image's overlay-base
database for incremental analysis. If the database is missing, Python runs
a full scan.

To upgrade a branch, update the bundle version in `Dockerfile.codeql` and
`pr_test.yaml`. Run **Image Build CodeQL** (set `release_branch` for a release)
and wait for the image to sync from Quay to SWR before merging the workflow change.

### Authoring a workflow

- Bot and orchestration jobs run on the self-hosted CPU pool. Never place them on GitHub-hosted runners, and never let them consume NPU machines.
- A job that needs tooling declares a `container:` image. Do not assume that a tool exists on the runner host. The images are built from `.github/workflows/dockerfiles/`.
- Untrusted text such as PR titles, comment bodies, and branch names travels through files or environment variables. It is never interpolated into a shell command line.
- `actions/checkout` uses `persist-credentials: false` unless the job pushes.
- A workflow that fork pull requests can trigger must not execute pull request code in a step that holds credentials.
- Comment-driven workflows declare a `concurrency` group keyed by the pull request or issue number, so that a burst of comments does not interleave.
- A workflow that selects, routes, or runs tests forces the full suite on every pull request that changes it.

`.github/TEST_README.md` in the repository describes the selective testing system and its scripts in detail.

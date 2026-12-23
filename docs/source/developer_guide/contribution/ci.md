# How CI works

This page explains what runs on a pull request, how to read the results, and what to do when it fails. If you only need the commands, go to [Slash Commands](../../community/slash-commands.md). To submit the pull request itself, see [Submit a pull request](./pull_requests.md).

## What runs on a pull request

One workflow, [`pr_test.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/pr_test.yaml), runs on every pull request. Its jobs run in this order:

| Job | What it does |
| --- | --- |
| `pre-commit` | Checks the PR title, scans for secrets, runs the lint hooks and mypy, and works out which groups of paths the pull request changed. |
| `select-tests` | Runs the coverage recommendation pipeline, decides the mode (full suite / smoke pair / recommendation / nothing), and turns the selection into the list of tests and the runner groups for this run. |
| `precision-test-plug` | Gray-scale shadow run of the tools team's precision-test plugin. Its results are collected for the plugin cutover and are not consumed by the pipeline; failures are tolerated. |
| `cpu-ut` | Runs the selected unit tests on CPU. |
| `run-selected-tests` | Runs the selected E2E tests on NPU runners against the verified vLLM main commit. With `main2main` it runs twice, also against the matched release tag. It only runs with `ready-precise` or `main2main`. |
| `run-selected-tests-upstream` | Runs a selection of the upstream vLLM tests against the verified vLLM main commit. It only runs with `ready-precise`. |
| `run-selected-tests-a5` | Runs the curated A5 tests. It only runs with `ready-a5`. |
| `gate` | Collects the results of every job into the required `ci-gate` check. |

The last job matters most for you. `ci-gate` is the check that blocks or allows the merge, and it fails when a required job failed or when something is still missing, such as a test label or an owner approval.

The repository does not run the full test suite on every pull request. The NPU runners are a shared resource, so the run is limited to what the change can affect.

## Triggers and labels

The workflow runs when a pull request is opened or reopened, when a label is added, and when you comment `/ci run`. A push does not start it, because an intermediate commit would otherwise occupy the NPU runners. The `ci-gate` check stays pending on a commit that was never tested, so the pull request cannot merge untested.

Which tests run is decided by the labels and by the changed paths.

| Label or change | Selection |
| --- | --- |
| `main2main` | The full suite, once against the verified vLLM main commit and once against the matched release tag. |
| A change that only touches the test selection or execution pipeline logic, for example `select_tests.py` | The smoke pair from `curated_tests.smoke`: one unit test and one E2E test, proving the machinery end to end. The E2E part still waits for a label. |
| A change that touches both the pipeline and source files, for example `requirements.txt` | The recommendation, with the CPU unit tests forced in as a fallback so the dependency change cannot merge with zero tests run. |
| `ready-precise`, or no label | The tests that cover the changed lines, and every test file the pull request adds or changes. |
| `ready-a5` | The curated A5 tests in addition. On its own it does not start the recommended E2E suite. |

Only users with triage permission or above can add a label. The PR author cannot.

A pull request that changes source code cannot merge until a run with `ready-precise` or `main2main` has passed. Without a label, the recommended tests and the CPU unit tests still run, and the gate fails with a message that asks for a label. These paths count as source code:

- `vllm_ascend/`, `setup.py`, `csrc/`, `cmake/`, `CMakeLists.txt`
- `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `packages.txt`
- `tests/e2e/pull_request/`
- `tools/` and `.github/workflows/scripts/test_selector.py`

A pull request whose only source change is under `tests/ut/` does not need a label: it cannot change NPU behavior, so the CI gate passes once pre-commit and the CPU unit tests (the changed test files are selected automatically) have passed.

Markdown files are excluded, and so are two files that cannot change runtime behavior: the comment catalog in `vllm_ascend/patch/__init__.py` and `tools/collect_contributors.py`.

Other labels, such as the `documentation` and `module:*` labels that the bot adds, only create skipped jobs. They are titled `E2E (ignored label): <label>` and are not failures.

## How tests are selected

With `ready-precise` or no label, CI selects tests in two steps:

1. `test_selector.py` builds a mapping from test cases to the source lines they cover, from the coverage data of earlier runs. It then recommends the tests that cover the changed lines. If a changed line has no mapping, it falls back to the enclosing function and then to the file.
2. `select_tests.py` routes each recommended test to a runner by its path and splits the tests of each runner into balanced groups, using the estimated run time of each test.

The selected unit tests run in `cpu-ut`. The selected E2E tests run only when a label asks for them.

A PR that only changes the test selection or execution pipeline (the `ci_pipeline_logic` paths) runs the smoke pair from `curated_tests.smoke` instead: one unit test and one E2E test that prove the machinery end to end. A PR that also touches source files (for example `requirements.txt`) is recommended tests as usual, and its dependency change additionally forces the CPU unit tests so it can never merge with zero tests run.

Test files that the pull request adds or changes are always selected, even before any coverage mapping exists for them. The mapping matters for later pull requests: a test is recommended for a change when an earlier run has recorded that the test covers those lines.

## Which runner a test runs on

The rules live in the `runner_mapping` section of `configs/test_config.yaml`. This is the only copy of them in the documentation. `select_tests.py` applies them in this order:

1. The most specific pattern wins. Patterns are sorted longest first.
2. A few individual files are pinned to a partition by a pattern of their own, for example A5-only tests to the `a5-4` partition.
3. The directory decides the default partition. Unit tests do not go through these rules: every file under `tests/ut/` is collected into one group that runs in the `cpu-ut` job on a CPU runner.

| Test path | Partition | Hardware |
| --- | --- | --- |
| `tests/e2e/pull_request/one_card/` | `a2-1` | A2, one card |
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

`tests/e2e/pull_request/eight_card/` holds no test files and has no routing rule. A test placed there is not selected. With `/ci e2e` it is skipped with a warning, and the run fails with `No valid test paths matched` when nothing else is left. Do not place a test there.

To see where a test is routed without opening a pull request:

```bash
python3 .github/workflows/scripts/select_tests.py \
  --explicit-e2e-tests tests/e2e/pull_request/one_card/model_runner_v2/test_qwen3_0_6B_basic.py
```

## Reading the results

- **Checks tab.** Each job of the workflow is a check. `ci-gate` is the one that decides whether the pull request can merge.
- **Gate comment.** When `ci-gate` fails, a bot posts one comment headed `ci-gate failed`. It lists every reason: a failed job, a missing test label, or files that wait for an owner approval. The comment is updated in place after each new run. When the gate passes, it is marked as resolved and kept for the history. A pull request that passed on its first run has no such comment. Read this comment first.
- **Coverage comment.** After the tests, a bot posts the lines of your change that the tests did not cover.
- **Job logs.** Open the failed job in the Checks tab for the log of the failing step.

## When CI fails

**`pre-commit` failed.** Run `bash format.sh ci` locally and fix what it reports. mypy only runs in CI, so open the job log when the local run passes and CI still fails. See [Code style](./code_style.md).

**`select-tests` failed.** Open the job and find the failing step: the checkout, the configuration check, or the selection itself. The configuration check fails, for example, when a PR E2E test file has no entry in `estimated_times.yaml`, when a CPU unit test has one, or when a routing pattern is invalid. Register the test as described in [Add a test to the PR suite](./testing.md#add-a-test-to-the-pr-suite).

**An E2E test failed.**

- Look at the log group of the failed test in the job log. Each test has its own group.
- A test that fails on the main branch fails on your pull request for the same reason. Check the recent nightly runs before you debug your change.
- Some tests fail intermittently. The sleep-wake tests ([#19063](https://github.com/vllm-project/vllm/issues/19063), [#19686](https://github.com/vllm-project/vllm/issues/19686)) and `test_d3` ([#21410](https://github.com/vllm-project/vllm/issues/21410)) are known to be flaky. Comment `/ci rerun` to run only the failed jobs again.
- When several pull requests fail in the same shared test, first suspect a recent change on the main branch that the test was rebased on.

**The gate asks for a test label.** A maintainer has to add `ready-precise` or `main2main`. Ask for it in a comment if nobody has. This only happens when the PR changes non-UT source code; a PR that only changes `tests/ut/` merges without a label.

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

`pr_main2main_command.yml` also patrols the open main2main pull requests every two hours. It runs on a `repository_dispatch` event (`main2main-patrol`) that the external scheduler fires, so it does not appear in the table. One workflow outside the `schedule_` family has a cron trigger: `recipes-preview-comment.yml`, which refreshes recipe preview links hourly.

### Lightweight CI images

CI helper jobs use
`swr.ap-southeast-1.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend/vllm-ascend-ci:lite-tools`
for test planning, workflow orchestration, PR automation, artifact processing
and report uploads. The image supports AMD64 and ARM64.

Run **Image Build Tools** manually to publish to Quay. The `tag` input defaults
to `lite-tools`. Wait for the image to sync to SWR before merging changes that
require new tools. PRs validate both architectures without publishing.

See [Lint Images](https://github.com/vllm-project/vllm-ascend/blob/main/.github/TEST_README.md#lint-images)
for pre-commit images and registry credentials.

CodeQL container images are built per branch from
`.github/workflows/dockerfiles/Dockerfile.codeql`.

- `.../vllm-ascend-ci:codeql-main` for main.
- `.../vllm-ascend-ci:codeql-releases-v*` for release branches.

Each branch pins the CodeQL bundle version compatible with its
`github/codeql-action` version.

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

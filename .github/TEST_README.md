# CI Workflow Guide

This document describes the CI workflows for `vllm-ascend`, how to add tests, and how the selective testing system works.

## Workflow Overview

| Workflow | Trigger | What it runs |
|----------|---------|---------------|
| `pr_test.yaml` | PR opened/reopened (basic mode) or a `/ci run` comment (per-label suites; labels themselves trigger nothing) | Lint + selective tests (UT + E2E), one commit status per suite |
| `_selected_tests.yaml` | Called by `pr_test.yaml` | Runs tests selected by `select_tests.py` |
| `pr_e2e_command.yml` | PR comment `/ci e2e` | Runs specific E2E tests |
| `schedule_nightly_test_a2.yaml` | External scheduler (`workflow_dispatch`) | Nightly E2E on A2 runners |
| `schedule_nightly_test_a3.yaml` | External scheduler (`workflow_dispatch`) | Nightly E2E on A3 runners |
| `schedule_weekly_test_a3.yaml` | External scheduler (`workflow_dispatch`) | Weekly E2E on A3 runners |

## Repository-local Actions in Container Jobs

On our container runners, calling `uses: ./.github/actions/<name>` directly can
fail with:

```text
Can't find 'action.yml', 'action.yaml' or 'Dockerfile' under '.../.github/actions/<name>'.
```

The runner workspace (`/home/runner/_work/<repo>/<repo>`) and container workspace
(`/__w/<repo>/<repo>`) are not synchronized when the runner loads the action.
Copy `.github` to the shared temporary directory before calling it:

```text
/__w/
├── <repo>/
│   └── <repo>/                 # workspace; local uses paths start here
│       └── .github/
└── _temp/                     # $RUNNER_TEMP
    └── ci-workflow/
        └── .github/actions/...
```

With this layout, `./../../_temp` resolves to `$RUNNER_TEMP`. A layout change can
break the action path; the staging script checks this layout before copying.
Update the static `uses` path if needed.

```yaml
- name: Check layout and stage actions
  shell: bash
  run: bash .github/workflows/scripts/stage_ci_actions.sh

- name: Restore incremental cache
  uses: ./../../_temp/ci-workflow/.github/actions/csrc-l1-restore
  with:
    cache-dir: csrc/build_cache
    architecture: ${{ runner.arch }}
    soc-version: a2
    source-root: .
```

Run staging after checkout and use the same `if` condition as the action call.
For a subdirectory checkout, set staging `working-directory` to that directory
and pass `.` to the script; adjust the action's `source-root` accordingly.

## Lint Images

Pre-commit and its cache builder pull from the SWR Hong Kong mirror at
`swr.ap-southeast-1.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend/vllm-ascend-ci`.

- Main/development branches: `lint-main`.
- Release branches: `lint-releases-v*`, selected from the PR target branch or
  cache workflow branch.

**Image Build Lint** publishes an initial AMD64 lint image when a `releases/v*`
branch is created. Pushes to `main` or `releases/v*` that change build inputs
rebuild only that branch's image. The daily schedule refreshes only `lint-main`.
PRs that change build inputs only validate the build.

To rebuild an older release, run **Image Build Lint** from `main` and set
`release_branch` to the full branch name. For example:

```bash
gh workflow run schedule_lint_image_build.yaml -R vllm-project/vllm-ascend \
  --ref main -f release_branch=releases/v0.30.0
```

This uses the workflow from `main` and the Dockerfile, requirements and verified
vLLM commit from `releases/v0.30.0` to publish `lint-releases-v0.30.0`. Wait for
the tag to sync to SWR before switching the release's CI to it. Leaving
`release_branch` blank builds the branch selected in **Run workflow**.

Both image builders publish to `quay.io/atlas-ci/vllm-ascend-ci` using the
repository variable `QUAY_ASCEND_CI_USERNAME` and secret `QUAY_ASCEND_CI_PASSWORD`.
Other CI helper jobs use the [lightweight tools image](../docs/source/developer_guide/contribution/ci.md#lightweight-ci-images).

## Selective Testing System

When a PR changes source files, the precision-test plugin
(`lb-actions/precision-test`) recommends tests from historical coverage data
and the PR diff, then `select_tests.py` routes the recommended tests to
runners and emits a GitHub Actions matrix.

```text
PR changed files
    │
    ▼
precision-test plugin ──► recommended pytest targets
                                         │
                              select_tests.py --test-list-file
                                         │
                            e2e_runners.yaml partition routing
                                         │
                              logical partition
                                         │
                            partition runner_label
                                         │
                              runner_label.json
                                         │
                                  test_groups JSON
```

## Key Files

| File | Role |
|------|------|
| `lb-actions/precision-test` | Recommends tests from coverage data and the PR diff |
| `.github/workflows/scripts/select_tests.py` | Routes test targets to runners and emits the matrix |
| `.github/workflows/configs/test_config.yaml` | Routing metadata: curated suites, skip list, partitions |
| `.github/workflows/configs/e2e_runners.yaml` | E2E runner manifest (logical partition → test file list) |
| `.github/workflows/configs/estimated_times.yaml` | Per-file estimated seconds for load-balanced partitioning |
| `.github/workflows/configs/runner_label.json` | Defines runner labels, chip types, NPU count, and image tags |

`e2e_runners.yaml` groups every e2e test file into partition blocks such as
`a3-2` or `a3-4`. The e2e tree mirrors the `vllm_ascend/` source layout, so
the runner (chip type + card count) is declared by the block a file is
listed in instead of being derived from the path. An optional `also` field on a
`partition` entry in `test_config.yaml` copies its selected files onto one or more extra partitions after
skip filtering and the global dedup pass, so the same files can run on a
second runner. After selection, skip filtering, and containment-aware
deduplication, each entry in `partition` selects an exact key from
`runner_label.json` and sets the load-balanced group count.
Logical partition names are display aliases such as `a3-2` and `a3-4`; each
maps to an exact `runner_label.json` key (now `linux-aarch64-a3-800i-N`).
GitHub jobs render them as `a3-2 card-(part 1-3)` while the numeric
`partition` value remains available for artifacts and load balancing.

Workflows that temporarily reroute selected tests can use
`--runner-label-override` with an exact label from `runner_label.json`. This
override is applied after pinned routes, has the highest priority, and creates
a transient single-shard partition for that invocation.

## `select_tests.py` Modes

| Mode | Flag | Used by |
|------|------|---------|
| Recommended | `--test-list-file <file>` | PR precision testing (plugin recommendation) |
| Explicit | `--explicit-e2e-tests <path>...` | `/ci e2e` PR comment command |
| Full suite | `--all-tests` | `main2main` PRs, scheduled full scans |
| Curated | `--curated <name>` | Curated suites (e.g. A5) |

The `main2main` PR label reuses the full-suite selection and executes it twice,
against both the verified vLLM main commit and the matched vLLM release tag.
Release branches (`releases/v*`) are frozen, so their PRs run tests against the
matched vLLM release tag only. The `pre-commit` job still checks out the
branch's pinned `.github/vllm-main-verified.commit` for the static checks
(mypy), because mypy must resolve every `import vllm...` target at once.

`test_config.yaml` holds the routing metadata consumed by all modes:

| Field | Description |
|-------|-------------|
| `curated_tests` | Named test lists selected via `--curated <name>` |
| `skip_tests` | Test files removed from any selection after scanning |
| `partition` | Logical partition → runner label + load-balanced group count |

`e2e_runners.yaml` holds the e2e runner assignment grouped by partition and
`estimated_times.yaml` holds per-file estimated seconds for load-balanced
partitioning. The selector uses that estimate first, including for selected
pytest node IDs, and falls back to 45 seconds for operator files in the
`a3-2-ops` partition without an estimate. New PR E2E files still need an entry, except the `a3-2-ops` operator partition.
They are separate files so routing- and timing-only PRs do not trigger the
full suite; changes to `test_config.yaml` still do.

## Runner Routing

### UT Routing

No decorator is needed. Every file under `tests/ut/` runs on the CPU runner: `tests/ut/conftest.py` installs mocks for `torch_npu` and `triton.runtime` when no NPU is present, so 310P-specific tests under `tests/ut/_310p/` also run on CPU.

### E2E Routing

All E2E tests run on NPU. The e2e tree under `tests/e2e/pull_request/`
mirrors the `vllm_ascend/` source layout; the runner for each test file is
declared in `.github/workflows/configs/e2e_runners.yaml`:

| Partition | Runner |
|-----------|--------|
| `a2-1` | A2 NPU x1 |
| `a3-2` | A3 NPU x2 |
| `a3-2-gemma4` | A3 NPU x2 (560T, Gemma 4 isolation) |
| `a3-2-ops` | Generic A3 NPU x2 (single-card operator tests, one group), plus A5 NPU x1 (`also: a5-1`) |
| `a3-4` | A3 NPU x4 |
| `a5-1` | A5 NPU x1 |
| `a5-2` | A5 NPU x2 |
| `a5-4` | A5 NPU x4 |
| `310p-1` | 310P NPU x1 |
| `310p-2` | 310P NPU x2 |
| `310p-4` | 310P NPU x4 |

Files under the top-level `unscheduled:` key are registered but manual-only (not scheduled by PR CI, estimates exempt). Every test file under `tests/e2e/pull_request/` must appear in exactly one
manifest partition block; the `select-tests` job fails when a PR E2E test
file is unlisted or listed twice, and `coverage.py` flags stale entries. The rendered documentation keeps the user-facing copy of
the routing rules in `docs/source/developer_guide/contribution/ci.md`.

## Adding a New UT Test

1. Put the test under `tests/ut/<module>/test_foo.py`, mirroring the path of the source file it covers. It runs on CPU.

No configuration change is needed: the precision-testing recommendation and `--all-tests` mode pick the file up automatically from the test tree.

## Adding a New E2E Test

1. Put the test in the directory that mirrors the source module it covers,
   e.g. `tests/e2e/pull_request/attention/test_new_feature.py` for
   `vllm_ascend/attention/`. 310P-specific tests keep the `_310p/` directory
   and the `_310p` filename suffix.

2. Append the file to the partition block matching the runner it needs
   (chip type + card count) in `.github/workflows/configs/e2e_runners.yaml`,
   and add one line for the file under `estimated_times:` in `estimated_times.yaml`.
   A rough estimate in seconds is enough. `select_tests.py` fails if a test
   file is missing from the manifest or listed in two blocks, and
   `coverage.py` flags stale entries.

3. For a test that runs only on A5, list it under the [A5 partition](../docs/source/developer_guide/contribution/ci.md#which-runner-a-test-runs-on)
   block matching its card count (`a5-1`, `a5-2` or `a5-4`) in the manifest;
   to also include it in the curated A5 suite, append the file to
   `curated_tests.a5` in `test_config.yaml`.

## Adding a Curated Suite

Add a named list to `curated_tests` in `.github/workflows/configs/test_config.yaml`:

```yaml
curated_tests:
  kvpp:
    - tests/e2e/pull_request/worker/v2/test_kvpp.py
```

Then run it with `select_tests.py --curated kvpp` (optionally combined with
`--runner-label-override`). Note `curated_tests.a5` is kept for manual local
runs only; no workflow references it since the A5 tests joined the regular
selection.

## Running Selective Tests Locally

```bash
# Route based on a recommended test list (mirrors the PR precision flow)
printf 'tests/ut/config/test_envs.py\ntests/e2e/pull_request/attention/test_mla_precision.py\n' > /tmp/recommended.txt
python3 .github/workflows/scripts/select_tests.py --test-list-file /tmp/recommended.txt

# Run a specific subset of e2e tests (mirrors the /ci e2e slash command)
python3 .github/workflows/scripts/select_tests.py \
  --explicit-e2e-tests tests/e2e/pull_request/attention/test_mla_precision.py \
                        tests/e2e/pull_request/distributed/test_data_parallel_tp2.py

# Run a single test method (supports the same ::nodeid syntax as pytest)
python3 .github/workflows/scripts/select_tests.py \
  --explicit-e2e-tests \
    tests/e2e/pull_request/attention/test_mla_precision.py::TestClass::test_method

# Run the full suite (mirrors main2main PRs and scheduled scans)
python3 .github/workflows/scripts/select_tests.py --all-tests

# Run a curated suite
python3 .github/workflows/scripts/select_tests.py --curated kvpp
```

## Testing Changes to the CI Workflow Scripts

The pytest suites for the scripts under `.github/workflows/scripts/` live in
`.github/workflows/scripts/tests/`. They are outside `tests/`, so neither the
`cpu-ut` partition nor any other CI lane runs them; run them manually. For
example:

```bash
PYTHONPATH=.github/workflows/scripts pytest -sv .github/workflows/scripts/tests/test_codeowner_gate.py
ruff check .github/workflows/scripts/codeowner_gate.py .github/workflows/scripts/tests/test_codeowner_gate.py
bash format.sh ci
```

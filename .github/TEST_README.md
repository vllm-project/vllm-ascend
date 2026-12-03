# CI Workflow Guide

This document describes the CI workflows for `vllm-ascend`, how to add tests, and how the selective testing system works.

## Workflow Overview

| Workflow | Trigger | What it runs |
|----------|---------|---------------|
| `pr_test.yaml` | PR opened/reopened, a label is added, or a `/run` comment | Lint + selective tests (UT + E2E) |
| `_selected_tests.yaml` | Called by `pr_test.yaml` | Runs tests selected by `select_tests.py` |
| `_parse_trigger.yaml` | PR comment `/e2e` | Parses comment to run specific E2E tests |
| `_pre_commit.yml` | Called by `pr_test.yaml` | Lint and format checks |
| `schedule_nightly_test_a2.yaml` | Cron | Nightly E2E on A2 runners |
| `schedule_nightly_test_a3.yaml` | Cron | Nightly E2E on A3 runners |
| `schedule_weekly_test_a3.yaml` | Cron | Weekly E2E on A3 runners |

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

## Selective Testing System

When a PR changes source files, the precision-testing pipeline
(`test_selector.py`) recommends tests from historical coverage data and the
PR diff, then `select_tests.py` routes the recommended tests to runners and
emits a GitHub Actions matrix.

```text
PR changed files
    │
    ▼
test_selector.py (coverage + AST) ──► recommended pytest targets
                                         │
                              select_tests.py --test-list-file
                                         │
                            e2e_runners.yaml per-file routing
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
| `.github/workflows/scripts/test_selector.py` | Recommends tests from coverage data and the PR diff (AST based) |
| `.github/workflows/scripts/select_tests.py` | Routes test targets to runners and emits the matrix |
| `.github/workflows/scripts/test_config.yaml` | Routing metadata: curated suites, skip list, partitions |
| `.github/workflows/scripts/e2e_runners.yaml` | Per-file e2e runner manifest (test path → logical partition) |
| `.github/workflows/scripts/estimated_times.yaml` | Per-file estimated seconds for load-balanced partitioning |
| `.github/workflows/scripts/runner_label.json` | Defines runner labels, chip types, NPU count, and image tags |

`e2e_runners.yaml` maps every e2e test file to a logical partition such as
`a3-2` or `a3-4`. The e2e tree mirrors the `vllm_ascend/` source layout, so
the runner (chip type + card count) is declared per file in the manifest
instead of being derived from the path. After selection, skip filtering, and
containment-aware deduplication, each entry in `partition` selects an exact
key from `runner_label.json` and sets the load-balanced group count.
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
| Recommended | `--test-list-file <file>` | PR precision testing (coverage/AST recommendation) |
| Explicit | `--explicit-e2e-tests <path>...` | `/e2e` PR comment command |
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

`e2e_runners.yaml` holds the per-file e2e runner assignment and
`estimated_times.yaml` holds per-test estimated seconds for load-balanced
partitioning. They are separate files so routing- and timing-only PRs do not
trigger the full suite; changes to `test_config.yaml` still do.

## Runner Routing

### UT Routing

No decorator is needed. UT runner routing is determined by path:

| Directory pattern | Runner |
|-------------------|--------|
| `tests/ut/<module>/` | CPU |
| `tests/ut/<module>/a2/` | A2 NPU x1 |
| `tests/ut/<module>/a2_2/` | A2 NPU x2 |
| `tests/ut/<module>/a3_2/` | A3 NPU x2 |
| `tests/ut/<module>/a3_4/` | A3 NPU x4 |
| `tests/ut/<module>/310p/` | 310P NPU x1 |

`tests/ut/_310p/` is intentionally not treated as `310p/`; it runs on CPU in mock mode.

### E2E Routing

All E2E tests run on NPU. The e2e tree under `tests/e2e/pull_request/`
mirrors the `vllm_ascend/` source layout; the runner for each test file is
declared in `.github/workflows/scripts/e2e_runners.yaml`:

| Partition | Runner |
|-----------|--------|
| `a2-1` | A2 NPU x1 |
| `a3-2` | A3 NPU x2 |
| `a3-4` | A3 NPU x4 |
| `a5-4` | A5 NPU x4 |
| `310p-1` | 310P NPU x1 |
| `310p-2` | 310P NPU x2 |
| `310p-4` | 310P NPU x4 |

## Adding a New UT Test

1. Put the test in the right directory:

   - CPU: `tests/ut/<module>/test_foo.py`
   - A2 x1: `tests/ut/<module>/a2/test_foo.py`
   - A2 x2: `tests/ut/<module>/a2_2/test_foo.py`
   - A3 x2: `tests/ut/<module>/a3_2/test_foo.py`
   - A3 x4: `tests/ut/<module>/a3_4/test_foo.py`
   - 310P x1: `tests/ut/<module>/310p/test_foo.py`

The directory determines the runner. No configuration change is needed: the
precision-testing recommendation and `--all-tests` mode pick the file up
automatically from the test tree.

## Adding a New E2E Test

1. Put the test in the directory that mirrors the source module it covers,
   e.g. `tests/e2e/pull_request/attention/test_new_feature.py` for
   `vllm_ascend/attention/`. 310P-specific tests keep the `_310p/` directory
   and the `_310p` filename suffix.

2. Register the file in `.github/workflows/scripts/e2e_runners.yaml` with the
   partition matching the runner it needs (chip type + card count), and add
   its estimated runtime to `estimated_times.yaml`. `select_tests.py` fails
   if a test file has no manifest entry, and `coverage.py` flags stale
   entries.

## Adding a Curated Suite

Add a named list to `curated_tests` in `.github/workflows/scripts/test_config.yaml`:

```yaml
curated_tests:
  a5:
    - tests/e2e/pull_request/distributed/test_data_parallel_tp2.py
```

Then run it with `select_tests.py --curated a5` (optionally combined with
`--runner-label-override`).

## Running Selective Tests Locally

```bash
# Route based on a recommended test list (mirrors the PR precision flow)
printf 'tests/ut/test_envs.py\ntests/e2e/pull_request/attention/test_mla_precision.py\n' > /tmp/recommended.txt
python3 .github/workflows/scripts/select_tests.py --test-list-file /tmp/recommended.txt

# Run a specific subset of e2e tests (mirrors the /e2e slash command)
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
python3 .github/workflows/scripts/select_tests.py --curated a5
```

## Testing Changes to `select_tests.py`

```bash
PYTHONPATH=.github/workflows/scripts pytest -sv .github/workflows/scripts/test_select_tests.py
ruff check .github/workflows/scripts/select_tests.py .github/workflows/scripts/test_select_tests.py
bash format.sh ci
```

# Run E2E tests on a PR

This document explains how to trigger specific E2E tests against your PR code via a
comment command, without running the PR-selected test suite.

## When to use /ci e2e

The `PR CI` workflow ([`pr_test.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/pr_test.yaml)) runs a PR-selected set of tests from a `/ci run` comment when the PR carries the `ready-precise` or `main2main` label (the label authorizes the suite; it does not trigger anything by itself). `main2main` runs the full suite twice, once against the verified vLLM main commit and once against the matched vLLM release tag, which is expensive in CI resources and time. On release branches (`releases/v*`) the workflow tests only the matched vLLM release tag, because those branches are matched to a released upstream version.

That full-suite cost is why the per-test trigger exists: authorized users can
trigger only the specific test files they care about by posting a `/ci e2e` comment
on the PR. Use it while iterating on a fix or when you need one test re-run on
real hardware; the label-plus-`/ci run` gate still covers pre-merge validation
(see [Submit a pull request](./pull_requests.md)).

## Triggering

### 1. Post a comment

Post a comment on the PR specifying which test paths to run:

```text
/ci e2e [test-path-1] [test-path-2] ...
```

- The PR must carry one of the `ready-precise` or `main2main` labels
  before `/ci e2e` can run; otherwise the bot rejects the request without
  allocating NPU runners.
- Each path must be a valid pytest path under `tests/e2e/pull_request/<subdir>/`;
  paths from other directories (for example `tests/e2e/nightly/`) are rejected.
- Multiple paths can be listed in a single comment, separated by spaces.
- A specific test case can be targeted using `::` notation.

| Comment format | Effect |
|---|---|
| `/ci e2e tests/e2e/pull_request/attention/test_mla_precision.py` | Run one test file |
| `/ci e2e tests/e2e/pull_request/distributed/test_data_parallel_tp2.py` | Run one test file |
| `/ci e2e path1 path2 path3` | Run multiple files, each routed by the runner manifest |
| `/ci e2e tests/e2e/pull_request/attention/test_mla_precision.py::test_case` | Run a specific test case |

The comment triggers the workflow on the labeled PR; without a
`ready-precise` or `main2main` label the bot rejects it.

### 2. Wait for results

GitHub Actions will trigger the `Handle /ci e2e Command` workflow. Only the hardware jobs matching
the provided test paths will run, which saves CI resources.

To re-trigger after fixing an issue: pushing a new commit does not start CI by
itself. Post `/ci e2e` again to re-run these paths, or `/ci run` to run the full PR
gate on the latest commit.

### Who can trigger

The PR author, or any user with triage permission or above (`triage`, `write`,
`maintain`, or `admin`, plus custom repository roles that grant push) on the
repository, can post the `/ci e2e` command. Anyone else gets a bot error reply
and must ask someone authorized to post it.

## Runner routing

The workflow routes each test file to the correct hardware runner via the
manifest
`.github/workflows/configs/e2e_runners.yaml`.
Each partition block lists the test files routed to it, and the partition
selects an exact runner label from `runner_label.json`:

| Partition | Hardware | Runner |
|---|---|---|
| `a3-2` | A3 NPU x2 (560T) | `linux-aarch64-a3-800i-2` |
| `a3-4` | A3 NPU x4 (560T) | `linux-aarch64-a3-800i-4` |
| `a3-2-gemma4` | A3 NPU x2 (560T, Gemma 4 isolation) | `linux-aarch64-a3-800i-2` |
| `a3-2-ops` | A3 NPU x2 (generic pool, operator tests; also A5 x1 via `also: a5-1`) | `linux-aarch64-a3-2` |
| `a2-1` | A2 NPU x1 | `linux-aarch64-a2-1` |
| `a5-1` | A5 NPU x1 | `linux-a5-1` |
| `a5-2` | A5 NPU x2 | `linux-a5-2` |
| `a5-4` | A5 NPU x4 | `linux-a5-4` |
| `310p-1` | Ascend 310P x1 | `linux-aarch64-310p-1` |
| `310p-2` | Ascend 310P x2 | `linux-aarch64-310p-2` |
| `310p-4` | Ascend 310P x4 | `linux-aarch64-310p-4` |

When paths from multiple partitions are listed in a single comment, each partition's
tests run on its respective hardware in parallel.

## Test Path Reference

The `tests/e2e/pull_request/` directory mirrors the `vllm_ascend/` source
layout, so a test lives next to the module it covers:

```text
tests/e2e/pull_request/
├── attention/         # tests for vllm_ascend/attention/
├── distributed/       # tests for vllm_ascend/distributed/
├── ops/               # tests for vllm_ascend/ops/
├── worker/            # tests for vllm_ascend/worker/
├── ...
```

310P-specific tests keep the `_310p/` directory and the `_310p` filename
suffix; their runner is declared in the manifest like every other test:

```text
tests/e2e/pull_request/_310p/            # 310P tests (x1 / x2 / x4 per manifest)
```

Which runner a given path runs on is declared in the runner manifest
`.github/workflows/configs/e2e_runners.yaml`. The canonical routing table lives in
[Which runner a test runs on](./ci.md#which-runner-a-test-runs-on).

## Comparison with PR-Selected Tests

| Aspect | PR-selected tests (`ready-precise`) | Per-test comment trigger |
|---|---|---|
| Trigger | `ready-precise` label + `/ci run` comment | `/ci e2e` comment (requires the `ready-precise` / `main2main` label) |
| Scope | Tests recommended by the precision-testing pipeline (coverage + AST based) | Only specified test paths |
| Who can trigger | A maintainer adds the label; the PR author or a triage+ user comments `/ci run` | PR author or triage+ collaborator |
| Use case | Pre-merge validation | Iterative debugging of specific tests |

## Examples

Run a single-card test:

```text
/ci e2e tests/e2e/pull_request/attention/test_mla_precision.py
```

Run a two-card test:

```text
/ci e2e tests/e2e/pull_request/distributed/eplb/test_qwen3_moe_eplb.py
```

Run tests across multiple hardware categories in one comment:

```text
/ci e2e tests/e2e/pull_request/distributed/eplb/test_qwen3_moe_eplb.py tests/e2e/pull_request/quantization/test_w8a16_fp8_moe_a5.py
```

Re-trigger after fixing an issue: pushing a new commit does not start CI by itself.
Post `/ci e2e` again to re-run these paths, or `/ci run` to run the full PR gate on the
latest commit.

## Troubleshooting

**The workflow did not start after I posted the comment.**

- Check that the comment starts exactly with `/ci e2e` followed by at least one path,
  with no leading spaces or extra characters before the slash.
- To re-trigger after fixing an issue, push the fix and post `/ci e2e` again (or `/ci run`
  for the full PR gate on the latest commit).

**Tests ran on the wrong hardware.**

- Check that the path points to an existing test file under `tests/e2e/pull_request/`.
  Every `test_*.py` must have an entry in `.github/workflows/configs/e2e_runners.yaml`;
  an unregistered `test_*.py` fails the configuration check at startup. Only non-test
  paths are skipped with a warning; if no path remains after filtering,
  the run fails with `No valid test paths matched`.

**The `parse-comment` job skipped with a permission error.**

- Only the PR author or users with triage permission or above can use the comment
  trigger. Ask the PR author or a maintainer to post the `/ci e2e` comment instead.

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

- The PR must carry one of the `ready-precise`, `ready-a5`, or `main2main` labels
  before `/ci e2e` can run; otherwise the bot rejects the request without
  allocating NPU runners.
- Each path must be a valid pytest path under `tests/e2e/pull_request/<subdir>/`;
  paths from other directories (for example `tests/e2e/nightly/`) are rejected.
- Multiple paths can be listed in a single comment, separated by spaces.
- A specific test case can be targeted using `::` notation.

| Comment format | Effect |
|---|---|
| `/ci e2e tests/e2e/pull_request/one_card/test_foo.py` | Run one test file on one_card |
| `/ci e2e tests/e2e/pull_request/two_card/test_bar.py` | Run one test file on two_card |
| `/ci e2e path1 path2 path3` | Run multiple files, routed by path pattern |
| `/ci e2e tests/e2e/pull_request/one_card/test_foo.py::test_case` | Run a specific test case |

The comment itself triggers the workflow — no label is required.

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

## Test path layout

The `tests/e2e/pull_request/` directory is organized by hardware category:

```text
tests/e2e/pull_request/
├── one_card/          # Single card tests
├── two_card/          # Two card tests
├── four_card/         # Four card tests
└── eight_card/        # No routing rule. Do not add tests here.
```

310P tests use a subdirectory whose name contains `_310p` under the corresponding card directory:

```text
tests/e2e/pull_request/one_card/_310p/   # 310P single card
tests/e2e/pull_request/two_card/_310p/   # 310P two card
tests/e2e/pull_request/four_card/_310p/  # 310P four card
```

Which runner a given path runs on is decided by the `runner_mapping` patterns in
`.github/workflows/configs/test_config.yaml` combined with the partition-to-label
mapping. The canonical routing table lives in
[Which runner a test runs on](./ci.md#which-runner-a-test-runs-on).

## Troubleshooting

**The workflow did not start after I posted the comment.**

- Check that the comment starts exactly with `/ci e2e` followed by at least one path,
  with no leading spaces or extra characters before the slash.
- To re-trigger after fixing an issue, push the fix and post `/ci e2e` again (or `/ci run`
  for the full PR gate on the latest commit).

**Tests ran on the wrong hardware.**

- Check that the path includes the expected directory segment (`one_card`, `two_card`,
  `four_card`, or `_310p`). A path that matches no routing rule, for example one under
  `eight_card/`, is skipped with a warning in the job log. If nothing is left, the run
  fails with `No valid test paths matched`. See the routing table in
  [Which runner a test runs on](./ci.md#which-runner-a-test-runs-on).

**The `parse-comment` job skipped with a permission error.**

- Only the PR author or users with triage permission or above can use the comment
  trigger. Ask the PR author or a maintainer to post the `/ci e2e` comment instead.

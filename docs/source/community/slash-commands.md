# Slash Commands

vLLM Ascend supports slash commands in pull request and issue comments to trigger CI workflows. See [Permission](#permission) for who can trigger each command and [NPU runner priority](#npu-runner-priority) for how to prioritize a test run.

## Available Commands

### /ci e2e

Run specific E2E tests under `tests/e2e/pull_request/`. Tests are automatically routed to the appropriate NPU runner based on the test path. Requires one of the `ready-precise` or `main2main` labels on the PR.

**Examples:**

```text
# Run a single test on the default runner (a2 single card)
/ci e2e tests/e2e/pull_request/one_card/test_attention.py

# Run multiple tests across different runners
/ci e2e tests/e2e/pull_request/one_card/test_attention.py tests/e2e/pull_request/two_card/test_parallel.py

# Run tests on Atlas 300I Duo
/ci e2e tests/e2e/pull_request/one_card/_310p/test_310p_ops.py
```

**Routing:** each path is routed by the rules in [Which runner a test runs on](../developer_guide/contribution/ci.md#which-runner-a-test-runs-on). In short, a `_310p` directory runs on Atlas 300I Duo, `two_card` and `four_card` run on A3, and `one_card` runs on A2.

> Only test paths under `tests/e2e/pull_request/` are supported. Tests in `tests/e2e/nightly/`, `tests/e2e/models/`, or `tests/e2e/doctests/` are not accepted by `/ci e2e`. Use `/ci nightly` for nightly tests.

For doctests, run the **Doc Test** workflow manually in GitHub Actions, or let a relevant PR change trigger it automatically. See [Run doctest](../developer_guide/contribution/testing.md#run-doctest) for supported cases and local commands.

Tests are run against both the community vLLM version and the latest release.

### /ci nightly

Trigger specific nightly test cases on A2 and A3. Supports only PR comments. Test case names correspond to the `test_config.name` entries defined in `.github/workflows/configs/nightly_config.yaml`.

> **Merge blocking:** a PR-triggered `/ci nightly` run is a pre-merge validation. When the **newest** non-presmoke run of a triggered workflow concludes `failure`, `cancelled`, `timed_out`, or `startup_failure`, it sets the `nightly-failure` label, and `ci-gate` blocks merging until the latest run of every triggered workflow succeeds. A run superseded by a newer run of the same workflow, and a newest run cancelled by the scheduled drain, carry no verdict and do not set the label. `/ci nightly --presmoke` runs do not affect the label, and `/ci weekly` is not part of this gate. See [Merge Blocking](../developer_guide/contribution/nightly_ci_test.md#merge-blocking).

**Usage:**

| Syntax | Scope |
|---|---|
| `/ci nightly <test_cases>` | Runs on `main` branch |
| `/ci nightly <test_cases> --branch <branch>` | Runs on the specified branch |
| `/ci nightly <test_cases> --aop_enabled` | Enable AOP hooks (bisect / classify) on failure |
| `/ci nightly <test_cases> --log-path <path>` | Upload a test file or directory as a downloadable artifact |
| `/ci nightly <test_cases> --profile` | Capture profiling traces during selected YAML-driven AISBench performance benchmarks |
| `/ci nightly <test_cases> --vllm-ref <ref>` | Install the given vLLM commit / tag / branch instead of the image-baked vLLM |

Use `--branch <name>` to specify a target branch. Without `--branch`, all arguments are treated as test cases (separated by commas or spaces) and the branch defaults to `main`.

Use `--vllm-ref <ref>` to override the upstream vLLM version. `<ref>` is a vLLM commit SHA (full 40-char SHA recommended — GitHub cannot fetch abbreviated SHAs directly), a release tag (e.g. `v0.29.0`), or a branch name (e.g. `main`). The ref is fetched into the image's editable checkout at `/vllm-workspace/vllm` and reinstalled with `VLLM_TARGET_DEVICE=empty` (no kernel compilation), on single-node, multi-node, and accuracy test jobs alike; on multi-node it is installed in every pod. This applies to `/ci weekly` as well. Not specifying `--vllm-ref` keeps the vLLM version baked into the nightly image, exactly as before.

> **Note**: vLLM derives its version from git tags at build time. A release tag installs the exact version (e.g. `0.29.0+empty`), but a bare SHA or branch name carries no tag information, so the installed version falls back to `0.1.dev1+g<sha>` — a warning is printed in the job log when this happens. Version-gated code paths in vllm-ascend may misbehave under such a fallback version, so prefer release tags for reliable results.
>
> **Note**: vllm-ascend only tracks a specific vLLM version per branch (see the `vLLM version:` line auto-maintained in the PR description). Passing an incompatible vLLM ref may fail at install time or at the runtime version check; for a dev commit, set the `VLLM_VERSION` env var as described in the [versioning policy](versioning_policy.md) if needed. Also note that with `--aop_enabled`, the bisect pipeline may re-switch vLLM to the version expected by each bisected commit.

Use `--aop_enabled` to enable the AOP (Aspect-Oriented Programming) pipeline, which
automatically captures test results, classifies failures (env vs. code), and triggers
binary bisect for genuine failures. By default, AOP hooks are disabled.

Use `--profile` to collect Ascend PyTorch Profiler traces. Select benchmarks by
their exact YAML keys and choose either a time offset or a successful-request
completion threshold:

| Option | Default | Meaning |
|---|---|---|
| `--profile-benchmark-names <names>` | All performance benchmarks | Comma-separated YAML benchmark keys to capture. |
| `--profile-start-after <seconds>` | `60` | Delay from the first formal request, after AISBench internal warmup. |
| `--profile-start-after-requests <count>` | Disabled | Start after this many successful formal requests complete. Mutually exclusive with `--profile-start-after`. |
| `--profile-duration <seconds>` | `8` | Requested capture duration. |
| `--profile-output <mode>` | `parsed` | Publish raw and parsed archives, or use `raw` for raw archives only. |
| `--profile-with-stack` | Disabled | Collect stack/module attribution with additional overhead. |

The 60-second default applies when neither start option is specified. Profiling
can reduce throughput and increase latency enough to fail performance baselines.
Download the `profile-artifact-<key>` GitHub Artifact for manifests and archive
links. See [Profile from a PR comment](../developer_guide/contribution/ci_profiling.md)
for capture-window selection, downloads, and troubleshooting.

Use `--log-path <path>` to collect a file or directory from `node0` after
the test, including when the test fails. Absolute paths refer to the test
container; relative paths start at `/vllm-workspace/vllm-ascend`. For
multi-node tests, pass a compact JSON map to select paths on each node:
`--log-path '{"node0":"logs/leader.txt","node1":"/tmp/test-logs"}'`.
To collect multiple paths from one node, repeat that node in a single
mapping, for example
`--log-path '[{"node1":"logs/worker.txt"},{"node1":"/tmp/test-logs"}]'`.
The equivalent list of single-path entries is also supported:
`--log-path '[{"node1":"logs/worker.txt"},{"node1":"/tmp/test-logs"}]'`.
Multiple paths from one node are placed under `path-1/`, `path-2/`, etc.
inside that node's archive. The JSON must not contain spaces. Each selected
node produces a `nodeN.tar.gz` file in the workflow run's **Artifacts** section.
Single-node tests upload the selected paths as `download-artifact.tar.gz`. Missing
paths are reported in the workflow log. System and credential directories
cannot be selected.

Nightly jobs can also upload paths without `--log-path`. Set a JSON array of
files or directories in `.github/workflows/configs/log_download_defaults.json`,
for example `["/root/ascend/log", "/tmp/test-logs"]`. Every node checks the
same paths and archives the ones that exist locally. Missing configured paths
are skipped on that node. A `--log-path` request adds paths for that run and
continues to use the requested node mapping.

> **Note**: When commenting on a PR, the tests run on the PR branch automatically in the triggered workflow; the `--branch` flag is primarily used in issue comments.

**Common test case names (A2):**

`test_custom_op`, `test_custom_op_multi_card`, `qwen3-vl-32b-instruct-w8a8`, `qwen3-32b-int8`, `MiniMax-M2.5-w8a8-QuaRot-A2`, `Qwen3.5-27B-w8a8-A2`, `Qwen3.5-397B-A17B-w4a8-mtp`, `accuracy-group-1`

**Common test case names (A3):**

`multi-node-deepseek-v3.2-W8A8-EP`, `mtpx-deepseek-r1-0528-w8a8`, `deepseek-r1-0528-w8a8`, `kimi-k2-thinking`, `qwen3-vl-235b-a22b-instruct-w8a8`, `custom-multi-ops`, etc.

**Examples:**

```text
# Run a single test case on main branch
/ci nightly qwen3-vl-32b-instruct-w8a8

# Run on a specific release branch
/ci nightly qwen3-vl-32b-instruct-w8a8 --branch releases/v0.24.0

# Run all tests on a specific branch
/ci nightly all --branch my-feature-branch

# Run multiple test cases (comma-separated)
/ci nightly test_custom_op,multi-node-deepseek-v3.2-W8A8-EP

# Run multiple test cases (space-separated, also works)
/ci nightly test_custom_op accuracy-group-1

# Run accuracy group tests (branch defaults to main)
/ci nightly accuracy-group-1

# Enable AOP bisect for all tests
/ci nightly all --aop_enabled

# Run specific test with AOP on a release branch
/ci nightly test_custom_op --branch releases/v0.24.0 --aop_enabled

# Profile the perf benchmark for eight seconds, starting after 60 seconds
/ci nightly DeepSeek-V4-Flash-W8A8-A3 --profile --profile-benchmark-names perf --profile-start-after 60 --profile-duration 8

# Start profiling after 100 successful formal requests instead
/ci nightly DeepSeek-V4-Flash-W8A8-A3 --profile --profile-benchmark-names perf --profile-start-after-requests 100 --profile-duration 8

# Download a directory from a single-node test
/ci nightly test_custom_op --log-path /tmp/test-logs

# Download a file relative to the test repository
/ci nightly test_custom_op --log-path logs/output.txt

# Download logs from the leader and a worker pod
/ci nightly multi-node-deepseek-v3.2-W8A8-EP --log-path '{"node0":"/tmp/test-logs","node1":"/tmp/test-logs"}'

# Download two files from the same worker pod
/ci nightly multi-node-deepseek-v3.2-W8A8-EP --log-path '[{"node1":"logs/worker.txt"},{"node1":"logs/metrics.txt"}]'

# Run against a specific vllm release tag
/ci nightly qwen3-vl-32b-instruct-w8a8 --vllm-ref v0.29.0

# Run against a specific vllm commit (full SHA) on a release branch
/ci nightly test_custom_op --branch releases/v0.24.0 --vllm-ref 84030bbe3d74d99bad477a3d2e37a973ccd8865c
```

This triggers `workflow_dispatch` on the `schedule_nightly_test_*.yaml` workflows that carry the selected test cases.

> **Note**: These `schedule_*` workflows do not declare a GitHub Actions `schedule:` (cron) trigger; they are dispatched externally via `workflow_dispatch`. See [The schedule_ prefix](../developer_guide/contribution/ci.md#the-schedule_-prefix).

### /ci presmoke

Build a "pre-merge" smoke image of this PR by dispatching the nightly image-build workflow (`schedule_nightly_image_build_with_base.yaml`). Both image layers are built from the PR head ref, so the code and Dockerfiles under review are the ones actually built — image-build breakage is caught before merging.

**Usage:**

| Syntax | Description |
|---|---|
| `/ci presmoke <chip>...` | Build the selected chips: `a2`, `a3`, `310p`, `a5` |
| `/ci presmoke all` | Build every chip |
| `/ci presmoke ... --branch <name>` | Choose the branch whose standard tag is built (default `main`) |
| `/ci presmoke ... --publish` | Also publish into the standard nightly image repositories (write+ only) |
| `/ci presmoke ... --os ubuntu\|openeuler` | Build only the selected OS variant instead of both (`all`, the default) |
| `/ci presmoke ... --module <name>` | Append a module suffix to the published image tag, e.g. `nightly-ci-main-a2-cann`. `<name>` uses lowercase letters, digits, and hyphens only and must start with a letter or digit; omit the option to keep the standard tag. Names `openeuler` and `openeuler-*` are reserved for the openEuler variant |

**Examples:**

```text
# Build the PR image for two chips
/ci presmoke a2 a3

# Build every chip
/ci presmoke all

# Publish into the standard nightly image repositories (write+ only)
/ci presmoke all --publish
```

Chip names are the only accepted positional arguments — any other positional value is rejected with a bot reply, and a bare `/ci presmoke` dispatches nothing. The build is full-scale (Ubuntu and openEuler on amd64 and arm64) unless `--os` selects a single variant. Pass `--branch <name>` to choose the branch whose standard tag is used (default `main`), so the tag names match the standard nightly images.

By default the images stay in the isolated `-presmoke` CI repositories — the standard nightly image repositories and the quay.io / cn-north-4 syncs are never touched — so a presmoke build cannot leak into nightly test results. `--publish` overrides that and writes the build into the standard image repositories, which is why it requires write+ on top of the triage+ the command itself needs (a write member can already merge code, so publishing the image is not a higher risk).

To run nightly tests on top of the presmoke images, add the nightly-only `--presmoke` flag to `/ci nightly` (for example `/ci nightly test_custom_op --presmoke`); the flag only switches the image source, and `/ci presmoke` is the command that builds those images. Add `--module <name>` to both commands to build and test a module-suffixed image tag (for example `/ci presmoke a2 --module cann` followed by `/ci nightly test_custom_op --presmoke --module cann`); on `/ci nightly`, `--module` is only valid together with `--presmoke`.

### /ci weekly

Trigger specific weekly test cases. The syntax for test case names and the `--branch`, `--aop_enabled`, and `--vllm-ref` options is the same as `/ci nightly`; see the [`/ci nightly`](#ci-nightly) section for that syntax. `--log-path` and `--profile` are not supported by `/ci weekly`. The differences:

| `/ci nightly` | `/ci weekly` |
|---|---|
| Test case names come from `nightly_config.yaml` | Test case names come from `weekly_config.yaml` |
| Dispatches the `schedule_nightly_test_*.yaml` workflows | Dispatches the `schedule_weekly_test_*.yaml` workflows |

**Examples:**

```text
# Run one weekly test case
/ci weekly Kimi-K3-W4A8-A3-1M-PD

# All weekly tests on a release branch
/ci weekly all --branch releases/v0.24.0
```

**Permission:** users with triage+ permission on the repository only, like `/ci nightly`.

> **Note**: `/ci nightly`, `/ci presmoke` and `/ci weekly` are all blocked during the nightly maintenance window (a Beijing-time `HH:MM-HH:MM` window, when enabled via the `NIGHTLY_COMMAND_BLOCK_WINDOW` repository variable). The bot replies that the command is temporarily disabled; retry after the window ends.

### /ci download

Download the models and datasets added by a PR to the CI model caches. Use it for PRs that change `.github/workflows/misc/model_dataset_list.json`: an NPU test cannot run a model that is not on the cluster disk yet, and the download itself is network bound, so it is delegated to the dedicated model-library pipeline instead of an NPU runner.

**Usage:**

| Syntax | Description |
|---|---|
| `/ci download` | Download the models and datasets added by this PR |

The command takes no arguments. It compares `.github/workflows/misc/model_dataset_list.json` at the PR head with `main`, flattens the `models` groups, and requests only the entries that `main` does not list yet. Requests are sent per cluster and only for clusters that receive something, so a PR adding a model to `models.a2` produces a single request and does not touch `a3` or `a5`. Datasets are not per cluster, so a new dataset is requested for every cluster. The pipeline is idempotent, so running the command again is cheap.

The clusters and the `model_dataset_list.json` groups they carry are `a2` → `models.a2`; `a3` (800TB disk) → `models.a3` + `models.310p`; `a3-560t` (560TB disk used by the accuracy E2E tests) → `models.a3` + `models.310p`; `a5` → `models.a5`. The Atlas 300I Duo tests mount the a3 volume, which is why `models.310p` travels with both a3 disks.

The requests are dispatched to `ascend-gha-runners/sync-tools`, which routes each one to the right cluster disks. The workflow itself runs on a CPU runner, so no Ascend runner is occupied, and no repository secret is needed on the PR branch — the command also works for PRs from forks. The run waits up to 3 hours for the dispatched downloads, then comments the per-cluster result with a link to the workflow run.

**Manual download:** run the **model downloader** workflow from the Actions UI (`workflow_dispatch`). Its inputs are `models` and `datasets` (`org/name` ids, comma or newline separated) and `cluster` (`all`, `a2`, `a3`, `a3-560t` or `a5`). Only the selected clusters are requested, and the items are taken verbatim instead of being diffed against `main`, which makes this the way to repair a cache whose ledger drifted from `model_dataset_list.json`.

> **Note**: unlike most other commands, `/ci download` does not accept a PR author exception. Only users with triage+ permission can trigger it, because the request is forwarded into another repository's workflow.

### /pr cherry-pick

Cherry-pick a PR's commits onto a specified target branch and create a new PR. This is useful for backporting fixes to release branches.

**Usage:**

| Syntax | Description |
|---|---|
| `/pr cherry-pick <target_branch>` | Cherry-pick onto the specified branch |

**Examples:**

```text
# Cherry-pick to a release branch
/pr cherry-pick releases/v0.24.0

# Cherry-pick to main
/pr cherry-pick main
```

A new PR will be created with the title format `[Cherry-pick] <original_title> (from #<PR_NUMBER>)` and a body linking back to the original PR.

If the cherry-pick encounters merge conflicts, the command will report the failure and the cherry-pick must be done manually.

### /pr revert

Revert a merged PR by creating a new PR that reverses its changes. The revert targets the same base branch the original PR was merged into.

**Usage:**

| Syntax | Description |
|---|---|
| `/pr revert` | Revert this PR (no arguments needed) |

**Example:**

```text
/pr revert
```

A new PR will be created with the title format `[Revert] Revert "original_title" (#PR_NUMBER)` and a body linking back to the original PR and its merge commit.

Only merged PRs can be reverted. If the revert encounters merge conflicts (e.g. because the base branch has diverged significantly), the command will report the failure and the revert must be done manually.

### /ci run

Test the **latest** commit of this PR with the `PR CI` workflow. For PRs targeting
`main`, a push cancels the previous PR CI run without starting tests on the new
commit. Comment `/ci run` when the PR is ready.

One run covers the suites authorized by the current labels. With no test label,
only the lightweight tier runs (`pre-commit`, `unit-test` and advisory `codeql`).
`ready-precise` adds precise NPU E2E tests. `main2main` takes precedence and runs
the full suite against both vLLM versions on `main`. The run reuses a passing `ci-basic`
result for the same commit and reports each suite's status separately.

If another PR CI run is active on this PR, `/ci run` waits for it to finish before
checking the commit and suite results.

- If the PR head has changed, the request expires. Comment `/ci run` on the new commit.
- If every suite authorized by the PR's **current** labels already **passed**, `/ci run`
  refuses — the commit is verified for that scope, so push a new commit if the code
  changed, or ask for a wider label (`ready-precise` / `main2main`) and
  comment `/ci run` again.
- If a suite authorized by the current labels **failed** and none is pending, `/ci run`
  refuses as well and points to `/ci rerun`, which retries only the failed jobs on that
  same commit and is much cheaper than the full matrix. A `cancelled` run is not treated
  as a verdict on the code, so such a commit can still be tested with `/ci run`.

The CODEOWNERS approval gate is not evaluated by `/ci run` itself; it is evaluated by
the `ci-gate` aggregator after each suite completion and whenever a review is submitted.

**Examples:**

```text
# Run the PR gate on the latest commit
/ci run
```

### /pr main2main

Maintain the `main2main` auto pull requests that the scheduled Main2Main flow
opens from the `submitter-dev` fork. The command only acts on the PR it is
commented on, and refuses personal `main2main` PRs whose author is not
`submitter-dev`.

**Permission:** a user listed in the repository variable
`MAIN2MAIN_OPERATORS` (ask a repository admin to be added), or a user with
triage+ permission. The PR author has no exception — eligible PRs are authored
by the `submitter-dev` flow account, which never comments.

**Usage:**

| Syntax | Description |
|---|---|
| `/pr main2main --rebase` | Rebase this PR onto the latest `main`, resolving conflicts, then request E2E on the new head |
| `/pr main2main --fix` | Repair this PR's failing CI through a verified fix chain, then write the verified branch back (see below) |
| `/pr main2main --resolve-review` | Address all open AI review findings and unresolved human review threads |
| `/pr main2main --resolve-review F001 F002` | Address only the listed AI review findings |

Conflict resolution runs the `main2main_flow` agent under deterministic guards
(pin files keep their values, `.github/` is not rewritten, no conflict markers or
Python syntax errors survive). A failed resolution aborts and leaves the branch
untouched. `--resolve-review` pushes a follow-up commit, replies to every item,
resolves the human threads it fixed, and asks AI review to validate the result.
Both actions request E2E on the new head, because pushing does not run CI on its own.

`--fix` runs a four-stage chain inside the shared `_main2main_pr_job.yaml`
reusable workflow (mode `fix`): **scan** collects the
PR's failing jobs together with their logs and per-target test-log artifacts,
and classifies them — rebase-conflict or CSRC-drift signatures stop the chain
with a pointer to `/pr main2main --rebase`, infrastructure failures are reported
only (use `/ci rerun` for those), and real test/lint failures continue. **apply**
runs one agent round over that evidence on the fork and publishes the result to
a `main2main/fix/{pr}/r{round}` verification branch — the PR head does not move
yet. **verify** reruns exactly the failed targets through the repository's own
test selection (UT on the CPU groups, E2E on the hardware each test belongs
to), matrixed over the vLLM versions the failures were seen on. **write-back**
pushes the verified branch onto the PR head only after that verification is
green (a round that routed nothing to the runner CI counts as green: its branch
only carries the locally lint-verified fixes, and the re-armed full CI stays
the final gate), then requests E2E on the new head. A red verification triggers
exactly one retry round (the retry continues from the previous verification
branch, so the earlier fix is never lost); after two rounds without green, the
chain stops and reports.

Both actions also write the fixed branch back to the fork's `main2main_baseline`
ref when the branch's vLLM level is at least the baseline's, so the next daily
Main2Main run inherits the fixes instead of re-hitting the same conflicts.

A two-hourly patrol maintains the newest open `submitter-dev` `main2main` PR:
the project's external scheduler fires a `main2main-patrol`
`repository_dispatch` event at the repository every two hours, and the patrol
job of `pr_main2main_command.yml` (which also hosts this command) inspects the
PR and comments at most one slash command — it never runs rebase/fix itself.
Older open PRs are left alone, and a busy PR (pending AI-review/CI statuses,
active PR CI or main2main command runs, or a head pushed within 15 minutes)
is skipped until the next round.

Initial PRs are created with the `main2main` + `ai-review` labels and a
`/review` comment. The patrol then applies this precedence (each command
carries a hidden marker so the same head + action is not requested twice):

```mermaid
flowchart TD
    A["main2main-patrol (every 2 hours)"] --> B["newest open main2main PR"]
    B --> C{"busy? (pending status / active run / recent push)"}
    C -- yes --> Z["do nothing"]
    C -- no --> D{"open AI-review finding?"}
    D -- yes --> E["comment /pr main2main --resolve-review"]
    D -- no --> F{"mergeable_state = dirty?"}
    F -- yes --> G["comment /pr main2main --rebase"]
    F -- no --> H{"ci-e2e-main2main failed?"}
    H -- yes --> I{"failed job classification"}
    I -- "infra only" --> J["comment /ci rerun"]
    I -- "content/code" --> K["comment /pr main2main --fix"]
    I -- "rebase/csrc" --> G
    I -- "unknown" --> Z
    H -- no --> L{"AI review cleared and CI not started?"}
    L -- yes --> M["comment /ci run"]
    L -- no --> Z
```

`/pr main2main --resolve-review` pushes fixes and requests AI review
validation but does not request CI; the patrol comments `/ci run` only after
the review has no open findings. A successful `--rebase` or `--fix`
write-back requests `/ci run` itself; `/ci rerun` only retries failed jobs.
PR selection happens server-side, so the scheduler only supplies the event.

The implementation lives in
[`vllm-ascend/main2main_flow`](https://github.com/vllm-ascend/main2main_flow)
(`main2main_flow/pr_maintenance`) and is installed by the
`.github/workflows/scripts/install_main2main_flow.sh` script, which tracks
that repository's `main` branch: fixes to the maintenance flow take effect
without a vllm-ascend change.

### /ci rerun

Re-run failed CI workflows on the current PR commit. Useful when CI jobs failed or were cancelled due to infrastructure issues.

Only jobs that did not complete successfully are re-run (failed, cancelled, timed out, or startup-failed). Jobs that already succeeded are left untouched. Runs with `cancelled` / `timed_out` / `startup_failure` conclusions are re-run per remaining job, and runs whose failure also contains cancelled jobs (e.g. a vLLM matrix leg cancelled by fail-fast) are handled the same way. Tests executed through reusable workflows (e.g. `Selected Tests`) are re-run via their caller job and are not duplicated.

**Examples:**

```text
# Re-run failed / cancelled CI jobs on this PR
/ci rerun
```

### /ci cancel

Force-cancel all workflow runs on the current PR commit. This cancels runs directly triggered on the PR head commit, such as the automatic and `/ci run`-triggered PR CI workflows. Workflows triggered by slash commands (e.g., `/ci e2e`, `/ci rerun`, `/ci download`, `/ci nightly`) or downstream nightly/weekly workflows are **not** affected, as those run on the `main` branch.

**Scope:**

| Cancelled | Not cancelled |
|---|---|
| `pr_test.yaml` (`PR CI`) — the basic mode and the `/ci run`-triggered suites | `/ci e2e` command runs |
| `schedule_doc_getting_started_test.yaml` | `/ci rerun` command runs |
| `schedule_doc_linkcheck.yaml` | `/ci nightly` / `/ci weekly` command runs |
| `schedule_image_build_and_push.yaml` (if labeled) | Downstream nightly/weekly test workflows |

**Examples:**

```text
# Force-cancel all CI runs on this PR
/ci cancel
```

> Note: This uses the `force-cancel` API endpoint, which can cancel runs even when they are in a pending or queued state waiting for runners.

### /ci ignore-owner

Waive files from the [CODEOWNERS approval gate](../developer_guide/contribution/pull_requests.md#codeowners-approval-gate) (part of the `ci-gate` verdict). This is a maintainer escape hatch for changes an owner approval would not add value for — for example small docs fixes a maintainer can judge directly — so use it sparingly: a waived file gets no owner review at all.

**Usage:**

| Syntax | Description |
|---|---|
| `/ci ignore-owner <path>...` | Waive the matching files. Arguments are paths — a file, directory, or glob with CODEOWNERS pattern semantics — not an owner's `@handle` |
| `/ci ignore-owner` | Waives the whole PR |
| `/ci ignore-owner clear` | Revokes the waiver |

**Examples:**

```text
# Waive two files
/ci ignore-owner docs/a.md docs/b.md

# Waive a directory
/ci ignore-owner vllm_ascend/ops/

# Waive the whole PR
/ci ignore-owner

# Revoke the waiver
/ci ignore-owner clear
```

Use a new top-level PR comment with the command on its first line — inline review replies do not trigger it, and anything after the first line is ignored. Semantics:

- Only users with **write** permission or above can use it. Unlike `/ci run`, the PR-author exemption does not apply: an author without write+ cannot waive their own reviewers.
- The newest valid command replaces earlier ones. A command from a user without write+ is skipped rather than counted, so a drive-by comment can neither grant nor revoke a waiver.
- The waiver persists for the lifetime of the PR, across pushes, and the commenter's permission is re-validated on every CI run — a waiver never outlives its author's access.
- The handler re-evaluates the gate without re-running any CI job: a waiver turns a red `ci-gate` status green, and `/ci ignore-owner clear` or a narrower command turns a stale green gate red again. Failures caused by code or tests stay red.
- Every waived file is reported as a warning in the gate comment and the job log, so waivers stay visible. The CODEOWNERS health check (entries pointing at deleted paths) is never waivable.

The authoritative decision is made by the gate evaluator (`.github/workflows/scripts/ci_gate_status.py`, which runs `codeowner_gate.py` from the base-branch checkout), which re-reads the PR comments on every evaluation; the command handler only confirms and triggers the re-evaluation. See the [CODEOWNERS approval gate](../developer_guide/contribution/pull_requests.md#codeowners-approval-gate) section of the testing guide for the full gate rules.

### /ci skip

Grant or revoke the CI waiver for an eligible `[Revert]` pull request. Replaces the old `skip_ci` label triggers: adding the label alone neither starts a workflow run nor grants the waiver — a maintainer (write access or above) must explicitly comment `/ci skip`. The gate re-verifies all conditions live (revert title, `skip_ci` label applied by a write+ user, no protected `.github/` paths touched, and an active `write+` `/ci skip` comment) before writing `ci-gate` as waived.

**Usage:**

| Syntax | Description |
|---|---|
| `/ci skip` | Grant the waiver. Requires the `skip_ci` label on the PR. |
| `/ci skip revoke` | Revoke the waiver (also removes the label) and re-evaluate the gate. |

**Examples:**

```text
# Grant the CI waiver for this revert PR
/ci skip

# Revoke it and go back to regular CI
/ci skip revoke
```

Semantics:

- Only users with **write** permission or above can use it (the `skip_ci` label itself must also be applied by a user with write access or higher).
- An eligible revert PR is one whose title is `[Revert] ...` (or GitHub's auto-generated `Revert "..."` form), carries the `skip_ci` label, and does not touch protected `.github/` paths — a verified waiver lets the PR merge without any CI run, but a failed `/ci nightly` still blocks it.
- The gate re-verifies every condition live before writing the `ci-gate` status: the command cannot grant a waiver the PR does not qualify for, and a later label removal or PR edit re-fails the gate on the next evaluation.
- `/ci skip revoke` removes the `skip_ci` label and re-evaluates the gate, which then shows the regular CI requirement: comment `/ci run` to test the latest commit.

### /image build & /image nightly

Run build-only Docker image verification on a pull request without pushing images. Both commands require the unified `image-build` label on the PR (adding the label alone does **not** trigger a build).

**Usage:**

| Syntax | Description |
|---|---|
| `/image build [all\|a2\|a3\|310p\|a5]` | Build-only verification of release Dockerfiles (default: `all`). Reports Commit Status `image-build`. |
| `/image nightly [all\|a2\|a3\|310p\|a5]` | Build-only verification of nightly Dockerfiles (default: `all`). Reports Commit Status `image-nightly`. |

**Examples:**

```text
# Build all release Dockerfiles
/image build

# Build only A2 and A3 release Dockerfiles
/image build a2 a3

# Build A3 nightly Dockerfile
/image nightly a3
```

### /review family

Users with Triage access or higher (triage+) apply the passive `ai-review` label to authorize AI review on a PR (adding or removing the label alone does **not** trigger a workflow). **All** `/review` commands require the `ai-review` label. See [AI Code Review](ai-review.md).

| Command | Effect |
|---|---|
| `/review [focus note]` (or `/review run [focus note]`) | Review the current PR and new thread replies. The preprocessor explains on the command what it scheduled or declined. |
| `/review waive F003 reason` or `/review waive all reason` | Immediately waive matching open findings (reason required), resolve their threads and update the summary without running AI. |
| `/review restart [focus note]` | Start a fresh review session from Round 1 with a new summary comment (triage+ only). |
| `/review clean` | Delete all AI review comments and threads on this PR (triage+ only). |
| `/review stop` | Stop AI review on this PR and remove the `ai-review` and `ai-review-passed` labels (triage+ only). |

Post commands as new PR comments. Reply to findings inside their review
threads. Each command receives status updates on the original comment.

### /issue wait-feedback

The only issue-comment command: label an issue that is waiting for the reporter's reply. PR comments do not trigger it.

**Usage:**

| Syntax | Description |
|---|---|
| `/issue wait-feedback` | Add the `wait-feedback` label to this issue (no arguments) |

**Example:**

```text
/issue wait-feedback
```

The label drives stale management (`schedule_stale_manage.yaml`): when the issue receives a new comment, the label is removed automatically; if no feedback arrives for 7 days the issue is marked `stale`, and stale issues are closed after 14 more days of inactivity.

**Permission:** a fixed allowlist of users maintained in the handler workflow, not repository roles — unauthorized users get a rejection reply.

## Behavior

The AI review family uses the feedback flow described above. Other commands
use the general dispatcher flow:

1. When you comment a slash command, a 👀 reaction is added to your comment to indicate it has been received.
2. The corresponding CI workflow is triggered asynchronously.
3. Upon completion, a 🎉 reaction and a summary comment are added.

## NPU runner priority

Use `--priority N` or `--priority=N` once per command to set the priority of all NPU runner jobs in that request. Higher numbers take precedence when runners are busy. The default is **5**.

```text
/ci run --priority 7
/ci e2e tests/e2e/pull_request/one_card/test_packed_clone_order.py --priority=8
/ci nightly gemma4 --priority 9
/ci weekly all --priority 10
```

For a manual Nightly or Weekly test run, enter the number in the `priority` field under **Run workflow** in GitHub Actions.

Choose an integer from 1 through the maximum for your repository role. The same limits apply to individual tests and full suites. CI rejects values above your limit. The usual command permissions and PR label requirements still apply.

| Repository role | Maximum priority |
|---|---|
| PR author without a higher role | 5 |
| Triage | 7 |
| Write | 8 |
| Maintain | 9 |
| Admin | 10 |

Only runners that allocate NPUs receive a priority label. CPU jobs and zero-card controllers use their pool label alone. Kubernetes LeaderWorkerSet (LWS) scheduling is unchanged. On branches that still trigger CI through the `ci-run` label, `/ci run` supports only the default priority.

## Scope

| Command | Required Label | PR comments | Issue comments |
|---|---|---|---|
| `/ci run` | `ready-precise` / `main2main` *(for NPU E2E)* | ✅ | ❌ |
| `/ci rerun` | — | ✅ | ❌ |
| `/ci cancel` | — | ✅ | ❌ |
| `/ci e2e` | `ready-precise` / `main2main` | ✅ | ❌ |
| `/ci nightly` | — | ✅ | ❌ |
| `/ci weekly` | — | ✅ | ❌ |
| `/ci presmoke` | — | ✅ | ❌ |
| `/ci download` | — | ✅ | ❌ |
| `/ci ignore-owner` / `/ci ignore-owner clear` | — | ✅ | ❌ |
| `/ci skip` / `/ci skip revoke` | `skip_ci` *(for skip)* | ✅ | ❌ |
| `/image build` | `image-build` | ✅ | ❌ |
| `/image nightly` | `image-build` | ✅ | ❌ |
| `/review` / `/review run` | `ai-review` | ✅ | ❌ |
| `/review waive` | `ai-review` | ✅ | ❌ |
| `/review restart` | `ai-review` | ✅ | ❌ |
| `/review clean` | `ai-review` | ✅ | ❌ |
| `/review stop` | `ai-review` | ✅ | ❌ |
| `/pr cherry-pick` | — | ✅ | ❌ |
| `/pr revert` | — | ✅ | ❌ |
| `/pr main2main` | — | ✅ | ❌ |
| `/issue wait-feedback` | — | ❌ | ✅ |

## Permission

| Command | Who can trigger |
|---|---|
| `/ci run` | PR author, or users with triage+ permission on the repository |
| `/ci rerun` | PR author, or users with triage+ permission on the repository |
| `/ci cancel` | PR author, or users with triage+ permission on the repository |
| `/ci e2e` | PR author, or users with triage+ permission (requires `ready-precise` / `main2main` label) |
| `/ci nightly` | Users with triage+ permission on the repository only |
| `/ci weekly` | Users with triage+ permission on the repository only |
| `/ci presmoke` | Users with triage+ permission on the repository only |
| `/ci download` | Users with triage+ permission on the repository only |
| `/ci ignore-owner` / `/ci ignore-owner clear` | Users with write+ permission on the repository only (no PR-author exception) |
| `/ci skip` / `/ci skip revoke` | Users with write+ permission on the repository only (no PR-author exception) |
| `/image build` / `/image nightly` | PR author, or users with triage+ permission (requires `image-build` label) |
| `/review` / `/review waive` | PR author, or users with triage+ permission (requires `ai-review` label) |
| `/review restart` / `/review clean` / `/review stop` | Users with triage+ permission only (requires `ai-review` label) |
| `/pr cherry-pick` | PR author, or users with triage+ permission on the repository |
| `/pr revert` | PR author, or users with triage+ permission on the repository |
| `/pr main2main` | Users listed in `MAIN2MAIN_OPERATORS` or users with triage+ permission on the repository (no PR-author exception) |
| `/issue wait-feedback` | Allowlisted users only (a fixed list in the handler workflow, not repository roles) |

Commands that require a repository role verify it via the GitHub API (`repos/{owner}/{repo}/collaborators/{user}/permission`).

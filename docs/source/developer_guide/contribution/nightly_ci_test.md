# Nightly and weekly CI tests

This document explains how the nightly and weekly CI system works and how to
trigger nightly hardware CI tests against your own PR code on the supported
Ascend CI platforms and resource pools (A2, A3, A3-560T, Atlas 300I Duo, and 950PR&950DT products), without
waiting for the scheduled nightly run. For how CI works in general, see
[How CI works](./ci.md).

## How the nightly system works

By default, nightly CI tests run on a fixed schedule using pre-built nightly images.
Contributors can self-service trigger these tests directly against their PR changes
by posting a `/ci nightly` command in the PR comments. No label is required.

!!! note

    The `schedule_nightly_test_*.yaml` workflows do not declare a GitHub Actions
    `schedule:` (cron) trigger; they are dispatched by external automation through
    `workflow_dispatch`. See
    [The schedule_ prefix](./ci.md#the-schedule_-prefix).

For the smaller set of cases run during the day, see
[How the daily subset runs](#how-the-daily-subset-runs).

### Test matrix data source

The set of nightly test cases (their names, runners, test paths, model configs) is
declared in a single data file:

```text
.github/workflows/configs/nightly_config.yaml
```

The file is organized into platform-specific top-level keys: `a2:`, `a3:`,
`a3-560t:`, `310p:`, and `a5:`. Under each platform, tests are grouped by execution
shape (single-node, multi-node, double-node, multi-card, accuracy), and each group
holds a `test_config` (or `nightly` / `pr_only` for accuracy) list whose entries
carry a `name` plus the fields consumed by the downstream reusable workflows
(`os`, `tests`, `config_file_path`, `size`, etc.).

The corresponding `Nightly-*` workflows dynamically read this file at run time —
there is no hardcoded test matrix in the workflow YAMLs. The
`/ci nightly <name>` slash command resolves names by walking the same file from the
PR branch, so newly added entries can be exercised on a PR before they land on
main.

### Differences between PR and scheduled runs

For single-node tests, the request ID determines whether the job replaces
vLLM Ascend in the test container. Reusing an image and reusing its source
checkout are separate decisions.

| Trigger | `request_id` | vLLM Ascend source | Test selection |
|---------|--------------|--------------------|----------------|
| Scheduled or ordinary manual run | Empty | From the test image | Regular suite or named cases |
| Daily subset | `daily-<run_id>-<run_attempt>` | Fresh checkout of `main` | [Daily selection](#how-the-daily-subset-runs) |
| PR comment | PR number | Fresh checkout of the PR head | `/ci nightly <names>` or `/ci nightly all` |

With a nonempty `request_id`, the single-node job checks out `vllm_ascend_ref`
and reinstalls vLLM Ascend. It keeps the image's vLLM by default. To override
vLLM, use `--vllm-ref` in a PR comment or the `vllm_ref` workflow input.

## Merge Blocking

A PR-triggered `/ci nightly` run is a pre-merge validation. Once one has been
requested on a PR, the `nightly-failure` label blocks merging until the newest
non-presmoke run of every triggered workflow succeeds:

| Newest non-presmoke run per triggered workflow | Effect |
|------------------------------------------------|--------|
| Any `failure`, `cancelled`, `timed_out`, or `startup_failure` (except a drain-cancelled run; superseded runs are not the newest) | Sets `nightly-failure`; `ci-gate` fails |
| All `success`, none in flight | Removes the label; `ci-gate` re-evaluated |
| In flight, no run yet, or another conclusion | Label state is unchanged |

The bot aggregates the newest run of each workflow (`Nightly-A2`, `Nightly-A3`,
`Nightly-A3-560T`, `Nightly-A5`, `Nightly-310P`) for the PR, so a later passing
run of one platform cannot erase a failure on another. The `ci-gate` check reads
the label live and fails with a message telling the author to fix the failure
and retry with the failed test names (see the notes below; a bare `/ci nightly`
dispatches nothing). Whenever the verdict is block or clear, the bot
dispatches `ci-gate-evaluate` so `ci-gate` is re-derived in place (on frozen
release branches it re-runs only the legacy `ci-gate` job) - never the NPU
jobs and never the whole run - so unrelated code or test failures stay red and
their results are not reset.

Notes:

- `/ci nightly ... --presmoke` runs are excluded: they neither set nor clear the
  label. They also use a separate concurrency group, so starting a presmoke run
  does not cancel a normal run (and vice versa).
- Scheduled nightly runs carry no PR and are not tracked. A manual
  `workflow_dispatch` is tracked only when it is given a PR number as
  `request_id`, exactly like the `/ci nightly` command does.
- `/ci weekly` runs are not part of this gate.
- A run cancelled by the scheduled drain (a scheduled run force-cancelling
  in-flight PR runs before its tests start; see
  [Scheduled runs and the PR-run drain](#scheduled-runs-and-the-pr-run-drain))
  carries no verdict: it keeps the current label state instead of blocking. The
  exemption is tied to the force-cancel step of a scheduled run - a step that
  Daily runs and manual dispatches skip, and that can run long after the
  scheduled run started - so a manual cancellation, even one overlapping a
  scheduled or Daily run, still blocks. A `/ci nightly` run cancelled by a newer
  `/ci nightly` run of the same workflow is superseded and ignored.
- Completions for a closed or merged PR are ignored: there is no merge gate
  left to protect, so the label is left as it is.
- The label check in `ci-gate` is unconditional: it also runs on a verified
  `skip_ci` revert PR, where repository CI is otherwise skipped - a failed
  `/ci nightly` on the PR still blocks the merge until a later run passes.
- The failure comment on the PR can lag behind an in-place `ci-gate` re-run
  (the comment bot refreshes on workflow-run completions). The required
  `ci-gate` check is the authoritative verdict.
- To retry, comment `/ci nightly <the failed test names>` or `/ci nightly all`
  (`/ci nightly all --a3-560t` for A3-560T); a bare `/ci nightly` dispatches nothing.
  A later passing run clears the label automatically. If you pushed a new
  commit, also comment `/ci run` (or ask a maintainer to add a CI label): pushing
  alone starts no E2E run, so the new head has no `ci-gate` check until one is
  requested.
- Removing the label by hand does not by itself re-evaluate an existing
  `ci-gate` commit status (no workflow triggers on `unlabeled`). Comment `/ci run`
  (or submit a review / trigger another gate evaluation) to refresh `ci-gate`.
  The next non-presmoke nightly completion re-applies the label if the failure
  persists.

## Trigger tests from your PR

### 1. Post a comment

Post one of the following comments in the PR to specify which tests to run:

| Comment | Effect |
|---------|--------|
| `/ci nightly all` | Run the regular nightly matrices on A2, A3, Atlas 300I Duo, and 950PR&950DT products. A3-560T is separate. |
| `/ci nightly all --a3-560t` | Run all A3-560T nightly tests |
| `/ci nightly test1 test2 ...` | Run only the **named** tests |
| `/ci nightly <tests> --a3-560t` | Run only the named A3-560T tests |
| `/ci nightly <tests> --aop_enabled` | Run named tests with AOP bisect / classify enabled |
| `/ci presmoke <chips>` | Build isolated runtime and test images from the PR for `a2`, `a3`, `310p`, `a5`, or `all` without running tests |
| `/ci presmoke <chips> --os ubuntu\|openeuler` | Build only the selected OS variant instead of both (`all`, the default) |
| `/ci presmoke <chips> --module <name>` | Append a module suffix to the published image tag, e.g. `nightly-ci-main-a2-cann`. `<name>` uses lowercase letters, digits, and hyphens only and must start with a letter or digit; omit the option to keep the standard tag. Names `openeuler` and `openeuler-*` are reserved for the openEuler variant |
| `/ci nightly <tests> --presmoke` | Run the tests on the images previously published by `/ci presmoke` instead of the standard nightly images |
| `/ci nightly <tests> --presmoke --module <name>` | Run the tests on the module-suffixed images published by `/ci presmoke --module` |

`/ci nightly` without arguments does not dispatch tests. Use `/ci nightly all` or
provide at least one test name.

For example, to verify a Dockerfile change before merging, comment
`/ci presmoke a2 --os ubuntu` on the PR. Wait for the image build to succeed,
then post `/ci nightly gemma4 --presmoke` on the same PR. Without
`--presmoke`, the test uses the standard nightly image.

Commonly used flags beyond the table above:

| Flag | Effect |
|------|--------|
| `--branch <branch>` | Test the named branch instead of `main` (primarily for issue comments) |
| `--vllm-ref <ref>` | Install the given vllm commit / tag / branch instead of the image-baked vllm |
| `--log-path <path>` | Upload a test file or directory as a downloadable artifact |
| `--profile` | Capture profiler traces during YAML-driven AISBench performance benchmarks; see [Profile from a PR comment](./ci_profiling.md) |

The complete flag list, including the AOP bisect tuning flags, is documented in
[Slash Commands](../../community/slash-commands.md).

!!! note

    Only repository **Contributors** (Triage role) and **Maintainers** (Write role) can
    trigger the `/ci nightly` command. If you do not have this permission, ask a maintainer
    to post the comment for you. You can find the list of maintainers and contributors in
    the project's [Governance](../../community/governance.md) page or by checking the
    [CODEOWNERS](https://github.com/vllm-project/vllm-ascend/blob/main/.github/CODEOWNERS)
    file.

### 2. Choose test names

The test matrix changes frequently, so this guide does not duplicate the full
list of test names. Before posting a command, inspect
[`nightly_config.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/configs/nightly_config.yaml)
and use the `name` field from the appropriate platform section. For an unmerged
PR, inspect the file on that PR branch because the command resolver reads the PR
branch rather than `main`.

- `/ci nightly <name>` resolves names under `a2`, `a3`, `310p`, and `a5`.
- `/ci nightly <name> --a3-560t` resolves names under `a3-560t`.
- Test names are case-sensitive and must match the configured `name` exactly.

For A2 accuracy tests, use the group name to run all models in that group. To run
one model, use `/ci nightly <group-name>/<model-name>` as the sole test selector;
do not combine this form with other test names. `<model-name>` must exactly match
an entry in that group's `model_list`. Entries under `a2.accuracy.pr_only` run
only when explicitly selected; `/ci nightly all` and scheduled runs skip them.

### 3. Wait for results

GitHub Actions will dispatch one or more matching workflows: `Nightly-A2`,
`Nightly-A3`, `Nightly-A3-560T`, `Nightly-310P`, or `Nightly-A5`. Only tests
matching the filter will be dispatched, which saves hardware resources. Once the
runs are dispatched, the bot replies to your comment with the workflow run links.

### Examples

Run the regular nightly matrices on A2, A3, Atlas 300I Duo, and 950PR&950DT products:

```text
/ci nightly all
```

Run all A3-560T nightly tests:

```text
/ci nightly all --a3-560t
```

Run one A2 test:

```text
/ci nightly qwen3-vl-32b-instruct-w8a8
```

Run two specific tests at once (one each on A2 and A3):

```text
/ci nightly qwen3-vl-32b-instruct-w8a8 GLM-5.3-W8A8C8-A3-ALL-COMBINED
```

Run three context-parallel tests on A3-560T:

```text
/ci nightly glm-5.2-W4A8C8-DSpark-PCP DeepSeek-V4.1-Flash-W8A8-DSpark-PCP glm-5.2-w4a8c8-sfa-dcp --a3-560t
```

Run a single accuracy group (with all of its models):

```text
/ci nightly accuracy-group-1
```

Run a single accuracy model (only that model from a group):

```text
/ci nightly accuracy-group-1/Qwen3-8B
```

After pushing a new commit, post the `/ci nightly` command again (with test names
or `all`) to test the new PR HEAD. An existing run keeps the PR commit captured
when its command was handled. Note that such a run does not create the
`ci-gate` check for the new head - see [Merge Blocking](#merge-blocking) for the
`/ci run` step that does.

### AOP hooks (bisect)

Add `--aop_enabled` after the test selector(s) in a `/ci nightly` command to enable
the AOP pipeline:

```text
/ci nightly all --aop_enabled
```

When enabled, the workflow will:

1. **Capture** the test result (pass / fail).
2. **Classify** the failure as environmental (network, infra) or code-related.
3. **Bisect** genuine code failures to pinpoint the offending commit.

This is useful for automated root-cause analysis of nightly regressions.

## Reading the results

YAML-driven nightly tests upload the complete AISBench `outputs/` directory to
the dispatched workflow run's **Artifacts** section, for all YAML-driven runs.
Look for `aisbench-outputs-<scene>-<job>-<run-id>-<attempt>`. It contains the experiments
from that test container, including configuration snapshots, logs, performance
details, and reports produced by AISBench. Multiple benchmark experiments retain
their original directory structure:

```text
# Single node
default/<experiment-timestamp>/...

# Multiple nodes
node-0/default/<experiment-timestamp>/...
```

Multi-node tests preserve outputs on shared storage after pytest finishes and
before AOP reruns or Pod deletion. Only nodes that produced outputs appear in the
artifact. Upload is attempted even when a benchmark or baseline check fails;
files already generated are retained. A cancelled job or lost runner/Pod may
prevent collection. These artifacts have a seven-day retention period and are
separate from benchmark summary JSON.

## Adding a new nightly test case

To add a new test case (no need to touch the workflow YAMLs):

1. Append an entry under the appropriate section in
   `.github/workflows/configs/nightly_config.yaml`. Each entry needs at least:
   - `name`: unique identifier used in `/ci nightly <name>` filters
   - `os` for single-node / multi-card entries; multi-node runners are inferred
   - one of `tests:` (pytest directory) or `config_file_path:` (YAML-driven model config)
   - `size` (multi-node / double-node only)
2. Add the actual test files under the repository path referenced by `tests` or
   `config_base_path`. The current matrix uses paths under `tests/e2e/nightly/...`
   and `tests/SIT/cases/...`.
3. Open a PR. Once CI is green, you can validate the new entry against real NPU
   hardware **without** merging the PR — trigger it from the PR as described in
   [Trigger tests from your PR](#trigger-tests-from-your-pr).

### Worked example

To add `my-new-test` to the A3-560T multi-card section:

1. Edit `.github/workflows/configs/nightly_config.yaml`, append under
   `a3-560t.multi_card.test_config`:

   ```yaml
     - name: my-new-test
       os: linux-aarch64-a3-800i-4
       tests: tests/SIT/cases/features/test_my_new.py
   ```

2. Commit the new pytest file (`test_my_new.py`) in the same PR.

3. Trigger from the PR:

   ```text
   /ci nightly my-new-test --a3-560t
   ```

The workflow will:

- `pr_nightly_command.yml` reads your PR's `nightly_config.yaml` and resolves
  `my-new-test` → dispatch A3-560T only.
- `Nightly-A3-560T` is dispatched at `main`, but `setup-vars` checks out your
  PR commit and reads the new entry from the matrix.
- `multi-card-tests` runs one matrix job for `my-new-test`, with
  `should_run=true`. The reusable workflow checks out your PR code (via
  `vllm_ascend_ref`) and runs your pytest.

## Troubleshooting

**The workflow didn't start after I posted the comment.**

- Check that the comment starts exactly with `/ci nightly` with no leading spaces or
  extra characters before the slash.
- Confirm you have at least Triage permission on the repository. Unauthorized
  comments receive a bot error and do not dispatch tests.
- After pushing a new commit, post the `/ci nightly` command again (with test
  names or `all`) so the new run captures the latest PR HEAD.

**My `/ci nightly` comment was blocked during the maintenance window.**

- If the repository variable `NIGHTLY_COMMAND_BLOCK_WINDOW` is set and the current
  Beijing time is inside the configured range, `/ci nightly`, `/ci weekly` and
  `/ci presmoke` are intentionally blocked to protect the third-party scheduling
  tests. The bot replies with the active window; retry after it ends. Users with
  write access or above can still run `/ci nightly` and `/ci presmoke` inside the
  window; `/ci weekly` stays blocked for everyone. See
  [For maintainers: scheduling and operations](#for-maintainers-scheduling-and-operations).

**Only some tests ran, not the ones I expected.**

- Test names are case-sensitive and must match the `name` field in
  `.github/workflows/configs/nightly_config.yaml` exactly.
- For a PR-triggered run, the matrix is loaded from your PR's
   `nightly_config.yaml`, not main. If a name isn't in your PR's file, it won't
  be recognized and the dispatch will be skipped.
- In the dispatched `Nightly-*` run, check the `parse-trigger` job output for the
  resolved `filter` value.

**The workflow ran with the pre-built nightly image, not my PR code.**

- Confirm the run was dispatched by `pr_nightly_command.yml` and that
  `vllm_ascend_ref` points to your PR SHA. The command handler receives
  `repository_dispatch` and starts the selected `Nightly-*` workflows through
  `workflow_dispatch`.

**A new test I added isn't being recognized.**

- Confirm the entry is well-formed YAML under
  `.github/workflows/configs/nightly_config.yaml`. The `name` field is required
  and must be unique within the platform's section.
- The matrix is loaded from your PR branch, so make sure the file is committed
  to the same branch the `/ci nightly` comment was posted on.

## For maintainers: scheduling and operations

### Rebuild images after a dependency change

Once the [dependency pins](./dependency_version_management.md#change-a-version)
have landed on the target branch, rebuild the runtime image first. Its
Dockerfile copies the repository into the image. The test image then installs
dependencies from that copy of `requirements-nightly.txt`. A change to this
file requires rebuilding **both images**, even if no runtime package changed.

The examples below use the GitHub CLI from a checkout of the upstream repository
with permission to dispatch workflows. In the Actions UI, select the same workflow
and choose **Run workflow**. Use `main` for the workflow definition (`--ref`) and
set `vllm_ascend_branch` to the branch whose code you want to build and test.
For a PR that has yet to merge, see [Trigger tests from your PR](#trigger-tests-from-your-pr).

1. **Build both images.** This example targets A2 on Ubuntu. Each chip and OS pair
   builds its runtime image before its test image. Omitting `chips` and `os`
   selects all supported pairs.

    ```bash
    gh workflow run schedule_nightly_image_build_with_base.yaml --ref main \
      -f vllm_ascend_branch=main -f chips='["a2"]' -f os=ubuntu
    ```

    If only the installation steps in `.github/workflows/dockerfiles/Dockerfile.nightly.a2`
    changed and the runtime image is current, add `-f skip_base=true` to rebuild
    just the test image for the selected pair.
    To publish runtime images for all platforms independently of the test
    images, [run the two builds separately](#build-runtime-and-test-images-separately).

2. **Verify the published image.** Wait for the build to finish in Actions.
   For A2 on Ubuntu, the runtime tag is `nightly-main` and the test image tag
   is `nightly-ci-main-a2`.
   Release branch tags replace `/` with `-`, and openEuler tags append
   `-openeuler`. Each build can overwrite the same tag. Pull the new test image,
   then [check the installed versions and source commits](#inspecting-image-build-versions).

3. **Run a test against that image.** Choose a case from the
   [test matrix](#test-matrix-data-source) for the same platform and branch.
   This dispatch reuses the published image.

    ```bash
    gh workflow run schedule_nightly_test_a2.yaml --ref main \
      -f vllm_ascend_branch=main -f test_cases=gemma4 -f skip_build_image=true
    ```

    Use comma-separated case names for a subset. The default `test_cases=all`
    runs the regular suite. On A2 it excludes the `pr_only` accuracy groups,
    which require explicit names. Omitting `skip_build_image` rebuilds the test
    image from the existing runtime. Leave `drain_pr_runs` disabled for manual
    runs to avoid cancelling active PR tests.

    To test a different upstream vLLM revision, append `-f vllm_ref=main` or
    replace `main` with a tag or full commit SHA. This installs vLLM in the
    test container and leaves the published image unchanged. Omit the override
    when verifying the vLLM version shipped in the image.

### Build runtime and test images separately

Use **Actions → Image Build and Push → Run workflow** to publish only the
runtime images. Select `main` under **Use workflow from** and choose the source
branch under `docker_ref`. This builds runtime images for all four platforms on Ubuntu and
openEuler. This workflow has no chip or OS filter.

Run the equivalent command for `main` from the repository root.

```bash
gh workflow run schedule_image_build_and_push.yaml --ref main -f docker_ref=main
```

Stop here if you only need runtime images. To refresh the Ubuntu arm64 test
images for all four chips, wait for the runtime images to be published, then
run **Nightly Image Build Schedule**.

```bash
gh workflow run nightly_image_build.yaml --ref main -f vllm_ascend_branch=main
```

For a release, choose a branch listed in both workflows. Their branch lists
can differ. Keep `--ref main` and enter the full branch name including the
slash. Run both commands in the same Bash session.

```bash
read -r -p 'Release branch (releases/...) ' branch
gh workflow run schedule_image_build_and_push.yaml --ref main -f docker_ref="$branch"
```

Wait until the runtime build succeeds before starting the test image build.

```bash
gh workflow run nightly_image_build.yaml --ref main -f vllm_ascend_branch="$branch"
```

For openEuler or a single chip, use the [combined workflow](#rebuild-images-after-a-dependency-change)
with `skip_base=true` after publishing the runtime images.

### How the daily subset runs

**Schedule Daily Tests** (`schedule_daily_test.yaml`) accepts a manual
`workflow_dispatch` or a `repository_dispatch` event of type
`daily-nightly-dispatch`. The [external scheduler](./ci.md#the-schedule_-prefix)
controls the timing. The workflow runs its regular test selection separately
from the nightly subset, so filtering the subset does not limit the entire run.

The `daily-select-tests` job resolves names for A2, A3, A3-560T, and 950PR&950DT products.
The `daily_test_cases` input determines how it selects cases.

- **Empty input** uses `.github/workflows/configs/daily_config.yaml` or the
  inline `daily_config_yaml` override. The resolver checks names against the
  union of all four platforms in `nightly_config.yaml`, then keeps the platform
  from the daily list. Verify each name under its intended platform. A name
  that exists only on another platform can pass this check.
- **Explicit names** bypass the daily list. A JSON mapping such as
  `{"a2":["gemma4"]}` checks the name under A2 only. A comma-separated list
  of names selects every supported platform where each name appears.
- **Platform shortcuts** also bypass the daily list. `daily-a2` expands to all
  A2 names and `daily-all` expands to all names across the four platforms.
  Both include A2's `pr_only` accuracy groups, which a regular A2 dispatch
  with `test_cases=all` skips.

Each `daily-dispatch-*` job with selected names starts a separate run marked
`(Daily)` in Actions. The parent sets both `vllm_ascend_branch` and `vllm_ascend_ref` to
`main`. It reuses the published image (`skip_build_image=true`), but the
[single-node job](#differences-between-pr-and-scheduled-runs) installs the
current vLLM Ascend source from `main` because the request ID is nonempty.

Preview the selection from the repository root with Python and PyYAML.
This prints the selected names and skipped entries without dispatching CI.

```bash
python3 .github/workflows/scripts/resolve_daily_tests.py \
  --daily-config .github/workflows/configs/daily_config.yaml \
  --nightly-config .github/workflows/configs/nightly_config.yaml
```

To check an explicit selection, append `--test-cases '{"a2":["gemma4"]}'`.
If a platform is missing, check the resolver warnings for renamed or removed
cases. A platform with no remaining matches has no downstream run.

### Match a test workflow to its image

The standard test workflows use Ubuntu images. These are the stable tags for
`main`. A3-560T has its own test workflow and shares the A3 images.

| Actions workflow | File under `.github/workflows/` | Runtime tag | Test tag |
|------------------|--------------------------------|-------------|----------|
| `Nightly-A2` | `schedule_nightly_test_a2.yaml` | `nightly-main` | `nightly-ci-main-a2` |
| `Nightly-A3` | `schedule_nightly_test_a3.yaml` | `nightly-main-a3` | `nightly-ci-main-a3` |
| `Nightly-A3-560T` | `schedule_nightly_test_a3_560t.yaml` | `nightly-main-a3` | `nightly-ci-main-a3` |
| `Nightly-310P` | `schedule_nightly_test_310p.yaml` | `nightly-main-310p` | `nightly-ci-main-310p` |
| `Nightly-A5` | `schedule_nightly_test_a5.yaml` | `nightly-main-a5` | `nightly-ci-main-a5` |

For standard builds on `swr.cn-north-12.myhuaweicloud.com`, runtime images
use `ascend/vllm-ascend`. The combined workflow publishes a full build for
each selected chip and OS. Its Ubuntu test images go to both
`base_image/ascend-ci/vllm-ascend` and `atlas_inference/vllm-ascend`.
The test workflows pull from the first repository. For openEuler, append
`-openeuler` to both tags and pull the test image from
`atlas_inference/vllm-ascend` only.

Full builds publish a second test image tag for each build. Use it to identify
an earlier image after the stable tag moves. The date is in UTC.

```text
nightly-ci-<branch>-<target>[-openeuler]-cann<cann_version>-<YYYYMMDD>-r<run_number>
```

The standalone `nightly_image_build.yaml` workflow uses the `release` build
type even on `main`. It publishes only the stable Ubuntu arm64 test image
tag in the CI repository.

### Troubleshoot nightly images

**An image pull fails with `manifest unknown`.**

Check the [repository and tag](#match-a-test-workflow-to-its-image) for the
branch, OS and architecture. If the test image build cannot pull the runtime,
rebuild both images. If only the test tag is missing, use `skip_base=true` in
the combined build after confirming the runtime image is current.

**A test still uses an old dependency or source revision.**

Compare the [image snapshot](#inspecting-image-build-versions) with the
[dependency pins](./dependency_version_management.md#where-each-pin-lives) on
the target branch. [Rebuild both images](#rebuild-images-after-a-dependency-change)
if the source, `requirements.txt` or `requirements-nightly.txt` in the runtime
is stale. Setting `skip_build_image=false` rebuilds only the test image.
For a PR or daily run, also check the checkout log for the actual commit.
The snapshot records the source at image build time.

**Where does the CANN version in a full build's history tag come from?**

`_nightly_image_build.yaml` reads the CANN tag from the `FROM` line in the
target chip's Dockerfiles. If the version cannot be read, check both the
Ubuntu and openEuler files. There is no CANN version input to the dispatch.

**A package is missing on Atlas 300I Duo.**

Check `Dockerfile.310p` or `Dockerfile.310p.openEuler` and the shared package
requirements separately. The Dockerfiles for Atlas 300I Duo omit the chip-specific FLA
installation used in the other runtime images. Check the installed versions of
`memcache-hybrid` and `memfabric-hybrid` in the snapshot before diagnosing a
missing shared dependency.

**An FLA wheel fails to install or a checksum check fails.**

Check the failing branch's Dockerfile for the chip-specific package and
`FLA_VERSION`. On `main`, pip installs the wheel from the Ascend package index.
If an older branch runs `sha256sum --check`, verify the release tag and compare
the downloaded wheel with the published checksum for that chip and CPU
architecture before updating the pinned digest.

### Maintenance window

Maintainers can pause PR-triggered commands during a maintenance window by setting
the repository variable `NIGHTLY_COMMAND_BLOCK_WINDOW`. The value is an optional
switch followed by an `HH:MM-HH:MM` range in Beijing time (UTC+8):

| Value | Behavior |
|-------|----------|
| `true 22:00-08:00` | Gate enabled; block inside the window |
| `22:00-08:00` | Same as above (switch omitted) |
| `false 22:00-08:00` | Gate explicitly disabled |
| unset / invalid | Gate disabled (fail-open) |

Switch aliases are `true/1/yes/on` and `false/0/no/off` (case-insensitive); a space
or comma may separate the switch from the range. Cross-midnight ranges are
supported. While the gate is enabled and the current Beijing time falls inside the
range, `/ci nightly`, `/ci weekly` and `/ci presmoke` comments do not dispatch tests;
the bot replies with the active window instead. Users with write access or above
bypass the gate for `/ci nightly` and `/ci presmoke` (incident handling); `/ci weekly`
is blocked for everyone.

### Scheduled runs and the PR-run drain

Scheduled nightly and weekly runs are dispatched by the external scheduler through
`workflow_dispatch` with `request_id` empty and `-f drain_pr_runs=true`; before the
tests start, the `setup-vars` job force-cancels in-flight PR runs of the same
workflow. The drain is opt-in: a manual dispatch from the Actions UI (where
`request_id` is also empty) does not cancel PR runs. The full mechanics — the
`npu-scheduler` FIFO queue, branch-scoped concurrency, and the job/testcase
timeouts — are described in
[Multi-node CI tests](./multi_node_test.md#scheduling-and-timeouts).

### Inspecting image build versions

The Base and Nightly Dockerfiles save the installed versions in the image and
print the same snapshot in the build log. With access to the CI registry,
you can inspect the A2 example without starting vLLM or attaching an NPU.
Use a host that supports the image architecture.

```bash
image=swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a2
docker pull "$image"
docker run --rm --entrypoint cat "$image" /usr/share/vllm-ascend/build-info.json
```

The snapshot includes CANN, PyTorch, TorchNPU (`framework_pt_adapter`), vLLM,
vLLM Ascend, Triton Ascend, Mooncake, memfabric, memcache, and FLA NPU. The
snapshot also reports the `flash_attn_npu` version for all platforms except
Atlas 300I Duo. vLLM and vLLM
Ascend include their source commit SHA alongside the installed version.
Nightly images include the same fields for AISBench. Each architecture reports
its own installed versions. Individual fields show their values directly,
with `not found` for missing data and `unknown` for other probe failures.

Probe definitions and maintenance instructions are in `tools/image_versions/`.

# Nightly and weekly CI tests

This document explains how the nightly and weekly CI system works and how to
trigger nightly hardware CI tests against your own PR code on the supported
Ascend CI platforms and resource pools (A2, A3, A3-560T, 310P, and A5), without
waiting for the scheduled nightly run. For how CI works in general, see
[How CI works](./ci.md).

## How the nightly system works

By default, nightly CI tests run on a fixed schedule using pre-built nightly images.
Contributors can self-service trigger these tests directly against their PR changes
by posting a `/nightly` command in the PR comments. No label is required.

!!! note

    The `schedule_nightly_test_*.yaml` workflows do not declare a GitHub Actions
    `schedule:` (cron) trigger; they are dispatched by external automation through
    `workflow_dispatch`. See
    [The schedule_ prefix](./ci.md#the-schedule_-prefix).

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
`/nightly <name>` slash command resolves names by walking the same file from the
PR branch, so newly added entries can be exercised on a PR before they land on
main.

### Differences between PR and scheduled runs

| | Scheduled / Manual Dispatch | PR-triggered |
|---|----------------------------|---|
| Trigger | External scheduler or manual `workflow_dispatch` | `/nightly` comment |
| Code tested | Pre-built nightly image | Your PR's HEAD commit (source installed fresh) |
| Test scope | Scheduled: all; manual: defaults to all and can filter | Configurable via `/nightly <names>` |
| vLLM + vllm-ascend | From image | Checked out and installed from source |
| Test matrix | From main branch's matrix YAML | From PR branch's matrix YAML |

When a PR run is detected (`is_pr_test: true`), the workflow additionally:

1. Uninstalls any existing vllm packages in the container.
2. Checks out the specific vllm version and your PR's vllm-ascend commit from source.
3. Installs all dependencies from source.
4. Installs the `aisbench` benchmark suite.

## Trigger tests from your PR

### 1. Post a comment

Post one of the following comments in the PR to specify which tests to run:

| Comment | Effect |
|---------|--------|
| `/nightly all` | Run the regular nightly matrices on A2, A3, 310P, and A5. A3-560T is separate. |
| `/nightly all --a3-560t` | Run all A3-560T nightly tests |
| `/nightly test1 test2 ...` | Run only the **named** tests |
| `/nightly <tests> --a3-560t` | Run only the named A3-560T tests |
| `/nightly <tests> --aop_enabled` | Run named tests with AOP bisect / classify enabled |
| `/presmoke <chips>` | Build only the nightly images for `a2`, `a3`, `310p`, `a5`, or `all`; no tests are run |
| `/presmoke <chips> --os ubuntu\|openeuler` | Build only the selected OS variant instead of both (`all`, the default) |
| `/presmoke <chips> --module <name>` | Append a module suffix to the published image tag, e.g. `nightly-ci-main-a2-cann`. `<name>` uses lowercase letters, digits, and hyphens only and must start with a letter or digit; omit the option to keep the standard tag. Names `openeuler` and `openeuler-*` are reserved for the openEuler variant |
| `/nightly <tests> --presmoke` | Run the tests on the images previously published by `/presmoke` instead of the standard nightly images |
| `/nightly <tests> --presmoke --module <name>` | Run the tests on the module-suffixed images published by `/presmoke --module` |

`/nightly` without arguments does not dispatch tests. Use `/nightly all` or
provide at least one test name.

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
    trigger the `/nightly` command. If you do not have this permission, ask a maintainer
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

- `/nightly <name>` resolves names under `a2`, `a3`, `310p`, and `a5`.
- `/nightly <name> --a3-560t` resolves names under `a3-560t`.
- Test names are case-sensitive and must match the configured `name` exactly.

For A2 accuracy tests, use the group name to run all models in that group. To run
one model, use `/nightly <group-name>/<model-name>` as the sole test selector;
do not combine this form with other test names. `<model-name>` must exactly match
an entry in that group's `model_list`. Entries under `a2.accuracy.pr_only` run
only when explicitly selected; `/nightly all` and scheduled runs skip them.

### 3. Wait for results

GitHub Actions will dispatch one or more matching workflows: `Nightly-A2`,
`Nightly-A3`, `Nightly-A3-560T`, `Nightly-310P`, or `Nightly-A5`. Only tests
matching the filter will be dispatched, which saves hardware resources. Once the
runs are dispatched, the bot replies to your comment with the workflow run links.

### Examples

Run the regular nightly matrices on A2, A3, 310P, and A5:

```text
/nightly all
```

Run all A3-560T nightly tests:

```text
/nightly all --a3-560t
```

Run one A2 test:

```text
/nightly qwen3-vl-32b-instruct-w8a8
```

Run two specific tests at once (one each on A2 and A3):

```text
/nightly qwen3-vl-32b-instruct-w8a8 GLM-5.3-W8A8C8-A3-ALL-COMBINED
```

Run three context-parallel tests on A3-560T:

```text
/nightly glm-5.2-W4A8C8-DSpark-PCP DeepSeek-V4.1-Flash-W8A8-DSpark-PCP glm-5.2-w4a8c8-sfa-dcp --a3-560t
```

Run a single accuracy group (with all of its models):

```text
/nightly accuracy-group-1
```

Run a single accuracy model (only that model from a group):

```text
/nightly accuracy-group-1/Qwen3-8B
```

After pushing a new commit, post the `/nightly` command again to test the new PR
HEAD. An existing run keeps the PR commit captured when its command was handled.

### AOP hooks (bisect)

Add `--aop_enabled` after the test selector(s) in a `/nightly` command to enable
the AOP pipeline:

```text
/nightly all --aop_enabled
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
   - `name`: unique identifier used in `/nightly <name>` filters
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
   /nightly my-new-test --a3-560t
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

- Check that the comment starts exactly with `/nightly` with no leading spaces or
  extra characters before the slash.
- Confirm you have at least Triage permission on the repository. Unauthorized
  comments receive a bot error and do not dispatch tests.
- After pushing a new commit, post the `/nightly` command again so the new run
  captures the latest PR HEAD.

**My `/nightly` comment was blocked during the maintenance window.**

- If the repository variable `NIGHTLY_COMMAND_BLOCK_WINDOW` is set and the current
  Beijing time is inside the configured range, `/nightly` and `/weekly` are
  intentionally blocked to protect the third-party scheduling tests. The bot replies
  with the active window; retry after it ends. See
  [For maintainers: scheduling and operations](#for-maintainers-scheduling-and-operations).

**Only some tests ran, not the ones I expected.**

- Test names are case-sensitive and must match the `name` field in
  `.github/workflows/configs/nightly_config.yaml` exactly.
- For a PR-triggered run, the matrix is loaded from your PR's
   `nightly_config.yaml`, not main. If a name isn't in your PR's file, it won't
  be recognized and the dispatch will be skipped.
- In the dispatched `Nightly-*` run, check the `parse-trigger` job output for the
  resolved `filter` value.

**The workflow ran with the scheduled image, not my PR code.**

- Confirm the run was dispatched by `pr_nightly_command.yml` and that
  `vllm_ascend_ref` points to your PR SHA. The command handler receives
  `repository_dispatch` and starts the selected `Nightly-*` workflows through
  `workflow_dispatch`.

**A new test I added isn't being recognized.**

- Confirm the entry is well-formed YAML under
  `.github/workflows/configs/nightly_config.yaml`. The `name` field is required
  and must be unique within the platform's section.
- The matrix is loaded from your PR branch, so make sure the file is committed
  to the same branch the `/nightly` comment was posted on.

## For maintainers: scheduling and operations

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
range, `/nightly` and `/weekly` comments do not dispatch tests; the bot replies with
the active window instead.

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
print the same snapshot in the build log. Read the saved snapshot without
starting vLLM or attaching an NPU:

```bash
docker run --rm --entrypoint cat <image> /usr/share/vllm-ascend/build-info.json
```

The snapshot includes CANN, PyTorch, TorchNPU (FrameworkPTAdapter), vLLM,
vLLM Ascend, Triton Ascend, Mooncake, memfabric, memcache, and FLA NPU. A2,
A3, and A5 images also report the `flash_attn_npu` version. vLLM and vLLM
Ascend include their source commit SHA alongside the installed version.
Nightly images include the same fields for AISBench. Each architecture reports
its own installed versions. Individual fields show their values directly,
with `not found` for missing data and `unknown` for other probe failures.

Probe definitions and maintenance instructions are in `tools/image_versions/`.

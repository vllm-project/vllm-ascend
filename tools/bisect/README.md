# Nightly/Weekly Auto-Bisect

Automatically locates the **first bad commit** (and its PR) when a scheduled E2E
case fails, by binary-searching the `vllm-ascend` history between the last
known-good commit and the failing commit. It reuses the existing nightly launch
entries so the bisect reproduces the real nightly environment.

> 中文使用指南见 [`USAGE_zh.md`](./USAGE_zh.md)。

## How it works

```text
trigger (case FAIL)
  -> resolve range: bad = current commit, good = latest success row in the status table
  -> candidate list = git log --first-parent good..bad   (commit-atomic)
  -> verify endpoints (good must PASS, bad must FAIL)
  -> binary search:
       for each midpoint commit:
         checkout  (+ uv pip install -e . ONLY if that commit touched native/cpp files)
         run the WHOLE yaml (all test_cases) via the nightly entry
         verdict from pytest rc + benchmark_results/*.json
         print [PASS]/[FAIL]/[SKIP] <PR/commit>
         shrink window
  -> report first bad commit + PR
```

* **Commit-atomic**: each candidate is one mainline commit; the PR number is
  parsed from the `(#NNNN)` subject trailer for display.
* **Whole-YAML granularity**: nightly cannot select a single case, so each trial
  runs the entire `CONFIG_YAML_PATH` file; FAIL if any case fails.
* **Compile only on C++ changes**: by default (`--native-check per-commit`) a
  rebuild happens only when that commit's own diff touches
  `*.cpp/*.cc/*.cu/*.h/*.hpp/*.cuh`, `csrc/**`, `CMakeLists.txt`, or `setup.py`.
  Pure `.py`/yaml changes are picked up live by the editable install.
  `--native-check since-build` widens the check to all changes since the last
  build (safer across bisect jumps).
* **SKIP semantics**: a flaky/unconfirmed FAIL, a build failure, or a collection
  error (pytest rc 2/3/4/5, e.g. a conftest ImportError) becomes `SKIP` instead
  of a misleading FAIL — like `git bisect skip`.
* **Shallow-clone safe deploy**: each commanded commit is resolved before
  checkout. A multi-node worker (or any node whose repo is a nightly
  `--depth 1` clone) recovers the ancestor commit from origin via
  unshallow/fetch, exactly like the master does when resolving the endpoints;
  the worker additionally unshallows once at agent startup so the slow fetch
  stays out of the first barrier window.
* **Abort on missing workers**: if a multi-node barrier times out and no worker
  node has ever signalled ready (any round), the bisect aborts with exit code 2
  instead of SKIP-scanning the whole range at the full barrier timeout per
  round. A worker that merely joined late keeps the per-round SKIP. Known
  limitation: this is a "has ever joined" check, not liveness -- a worker that
  dies mid-run keeps its markers and the remaining rounds degrade to per-round
  SKIPs (liveness/heartbeat detection is future work).
* **Dependency adaptation**: the tool reads vLLM from
  `.github/vllm-release-tag.commit`, torch-npu from `requirements.txt` (with
  `pyproject.toml` as fallback). If the good and bad endpoints declare the same
  vLLM and torch-npu versions AND the installed environment matches that common pin, no version
  checks run. Otherwise -- endpoint versions differ, or the installed
  environment drifts from the pin (nightly images carry their own build) --
  every candidate is adapted before pytest: vLLM is checked
  out from the configured vLLM source directory (default
  `/vllm-workspace/vllm`) and torch-npu is reinstalled with pip.
  vLLM installs use the PyTorch CPU extra index, as in the Dockerfile.
  torch-npu installs use the Huawei Cloud PyPI mirror because the Dockerfile's
  standalone torch-npu install is disabled. Existing `PIP_INDEX_URL` and
  `PIP_EXTRA_INDEX_URL` settings take precedence.
  The hardware-specific dependency inputs and build order are recorded in
  [`BUILD_RECIPE.md`](./BUILD_RECIPE.md). The adapter replays package and nightly
  requirements changes, switches AISBench tags, and checks the vLLM source
  checkout. Changed CANN images or unsupported Docker build steps become SKIP.

## Status tables (good source, read-only)

The good commit is read from the frequency-specific CSV produced by the
pipeline:

```csv
name,yaml/path,link,status,vLLM Git information,vLLM-Ascend Git information,soc,scene,time
```

Nightly and weekly do not share baselines:

```text
/root/.cache/vllm-ascend/<branch>/nightly/good_table.csv
/root/.cache/vllm-ascend/<branch>/weekly/good_table.csv
```

For the requested case, all supplied dimensions (`--name`, `--config-yaml`,
`--soc`, and `--scene`) are matched. The good commit is the
`vLLM-Ascend Git information` of the most recent successful row. Legacy
seven-column rows remain readable during migration.

## CI triggers

After opening a PR, an authorized contributor can comment:

```text
/nightly all --aop_enabled
/nightly qwen_3_6_27b_w8a8_A3 --a3-560t --bisect-only
/weekly all --aop_enabled
/weekly <case-name> --aop_enabled
```

`--bisect-only` skips the initial Nightly pytest and failure classification for
named YAML cases. Single-node and multi-node jobs still prepare the test
environment and run the bisect endpoint checks by default. The good endpoint
comes from the case's good table or `--good-commit`. The bad endpoint defaults
to the checked-out PR commit and can be set with `--bad-commit`.

The slash-command dispatcher starts the corresponding workflow on `main` and
passes the PR SHA for the tested code. Consequently, workflow-file changes in a
PR take effect only after they are merged; the PR's test configuration and code
are still checked out at the PR SHA.

Weekly workflows are triggered through `workflow_dispatch` by an external
scheduler. They keep the existing trigger semantics: the caller supplies the
branch, `request_id`, test scope and `aop_enabled`; the workflows only add the
good-table dimensions (`test_frequency: weekly` and `soc_version`) so read and
write paths stay consistent. The A2 accuracy-model workflow uses a different
runner and is not bisect-capable. Nightly workflows also expose
`workflow_dispatch` and are started by the existing external/manual dispatch
path.

## Usage

Single-node:

```bash
python -m tools.bisect.auto_bisect \
    --scene single_node \
    --config-yaml DeepSeek-R1-0528-W8A8.yaml \
    --name DeepSeek-R1-0528-W8A8 \
    --soc a2 \
    --bad-commit HEAD \
    --good-table /path/to/nightly_status.csv
```

Multi-node — run on **every** node (master + workers) pointing at a shared
`--coord-dir`. The master (`LWS_WORKER_INDEX=0`) drives the search; other nodes
auto-enter the worker loop:

```bash
python -m tools.bisect.auto_bisect \
    --scene multi_node \
    --config-yaml Qwen3-VL-235B-disagg-pd.yaml \
    --soc a3 \
    --bad-commit "$VLLM_ASCEND_REF" \
    --num-nodes 2 \
    --coord-dir /shared/nightly_bisect/coord
```

In AOP nightly CI, coordination is run-scoped, including when `COORD_DIR` is
set: it becomes the parent of a subdirectory named after the current LWS run.
Manual `--coord-dir` usage is unchanged. AOP worker release waits are capped at
300 seconds; log backup commands at 120 seconds each (plus a 5-second kill grace).
The AOP log follower retries state queries and recovers the original container's
completion from previous logs after one restart. A replaced pod or missing
original result fails explicitly. Non-AOP execution is unchanged.

Common flags: `--good-commit` (skip the table), `--soc` (required hardware
generation for the good-table key),
`--config-base-path`
(internal/external DP configs), `--native-check {per-commit,since-build}`,
`--force-initial-build`, `--fail-confirm-retries`, `--no-verify-good`,
`--no-verify-bad`, `--trial-timeout-s`. Full reference: see `USAGE_zh.md` §9.

## Outputs

Per run, under `$BISECT_WORK_DIR/<scene>__<config_yaml>/`:

* `logs/round<N>_<sha>.log` — build + pytest output per trial (`tail -f` for
  live progress; the build step is silent on the console)
* `state.json` — resumable search window + cached verdicts (rerun the same
  command to resume)
* `report.json` — final result (first bad commit/PR + full trial history)

Exit code: `0` first-bad found; `2` not found (endpoint check failed / invalid
range / environment error) or aborted (e.g. no multi-node worker ever joined).

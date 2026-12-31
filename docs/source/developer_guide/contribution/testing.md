# Write and run tests

Where a test lives decides when CI runs it and on which hardware. Put a new test in the directory that matches the kind of test it is.

| Kind | Directory | Runs on | Runs when |
| --- | --- | --- | --- |
| Unit test | `tests/ut/` | CPU | On every pull request. The recommended tests, or the whole suite when build inputs change. |
| PR E2E test | `tests/e2e/pull_request/<module>/` | NPU runners: A2, A3, A5, 310P | When the pull request has a test label, or when you comment `/ci e2e`. |
| Nightly test | `tests/e2e/nightly/` and `tests/SIT/` | NPU machines and multi-node clusters | Nightly and weekly schedules, or when you comment `/ci nightly`. |

You cannot run an E2E test without an NPU. When you have no hardware, run the unit tests, state in the pull request which E2E tests should cover the change, and let CI produce the hardware evidence. A CPU mock does not establish NPU correctness.

[Set up a development environment](./setup.md) describes the containers to run tests in.

## Unit tests

### Run unit tests

=== "No NPU"

    Inside the CANN container, from the repository root:

    ```bash
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/$(uname -m)-linux/devlib
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut

    # Run one file.
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/config/test_ascend_config.py
    ```

    When no NPU is present, `tests/ut/conftest.py` installs mocks for device APIs. If a test fails on CPU, check where it fails:

    - **During collection**: Check the vLLM revision and install `requirements-dev.txt` from your checkout. If you started from a nightly image, [check the image and test dependencies](./setup.md#check-a-nightly-image-before-running-unit-tests).
    - **During execution**: Rerun the failing test with its pytest node ID and the same `TORCH_DEVICE_BACKEND_AUTOLOAD=0` setting. If the traceback shows a call to a real NPU API, mock that call in the test. Keep hardware validation in [E2E tests](#end-to-end-tests).

=== "With NPUs"

    ```bash
    cd /vllm-workspace/vllm-ascend/

    # Run all unit tests.
    pytest -sv tests/ut

    # Run one file.
    pytest -sv tests/ut/config/test_ascend_config.py
    ```

### Write a unit test

- Mirror the path of the source file and prefix the name with `test_`: `vllm_ascend/worker/device_metadata.py` is tested by `tests/ut/worker/test_device_metadata.py`.
- Write the test with the `unittest` framework. `tests/ut/config/test_ascend_config.py` is a small example.
- Every unit test must pass on a machine without an NPU. Mock the device functions on the host instead of skipping the test.
- 310P-specific tests live in `tests/ut/_310p/` and also run on CPU through the mocks.

A new file under `tests/ut/` needs no registration. CI picks it up from the test tree.

## End-to-end tests

### Run E2E tests locally

The PR E2E tests are the files under `tests/e2e/pull_request/`. Run them with `pytest` on an NPU machine:

=== "Single card"

    ```bash
    cd /vllm-workspace/vllm-ascend/
    # Run a certain test script
    VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/attention/test_mla_precision.py

    # Run a certain case in test script
    VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/worker/v2/test_qwen3_0_6B_basic.py::test_qwen3_dense_graph_mode
    ```

=== "Multiple cards"

    ```bash
    cd /vllm-workspace/vllm-ascend/
    # Run a certain test script
    VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/distributed/eplb/test_qwen3_moe_eplb.py

    # Run a certain case in test script
    VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/distributed/eplb/test_qwen3_moe_eplb.py::test_qwen3_moe_w8a8_distributed_tp2_ep_eplb
    ```

A feature directory can mix single-card and multi-card tests: routing is per
file, declared in `.github/workflows/configs/e2e_runners.yaml`. Running a whole
directory on one host only works when every file in it matches that host's
card count, so prefer explicit files or check the manifest first.

For an offline inference example, see `tests/e2e/pull_request/worker/v2/test_qwen3_0_6B_basic.py`.

PR CI does not schedule the operator tests under `tests/e2e/pull_request/ops/`. Run them manually on the required hardware.

```bash
cd /vllm-workspace/vllm-ascend/
# Single-card operator tests.
VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/ops/singlecard_ops/

# Multi-card operator tests on A3.
VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/ops/multicard_ops_a3/
```

A nightly model test is driven by a YAML case file. Set the two variables and run the shared entry point:

```bash
export CONFIG_BASE_PATH=tests/SIT/cases/models/configs/Qwen
export CONFIG_YAML_PATH=Qwen3-32B.yaml
VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/common/single_node/test_single_node.py
```

To run a nightly multi-node model test locally, follow [Multi-node CI tests](./multi_node_test.md#run-multi-node-tests-locally).

### Add a test to the PR suite

Place the file in the directory that mirrors the `vllm_ascend/` module it covers
and name it `test_*.py`. CI picks it up from the test tree.

Then register it in the CI metadata, in the same pull request:

- **Every new test file under `tests/e2e/pull_request/`** must be listed in the
  matching partition block of `.github/workflows/configs/e2e_runners.yaml`,
  such as `a2-1`, `a3-2`, `a3-2-gemma4`, `a3-2-ops`, `a3-4`, `a5-1`, `a5-2`,
  `a5-4`, `310p-1`, `310p-2` or `310p-4`. Without an entry (or with the file listed in two blocks) the `select-tests` job fails its configuration check.
- **Every new test file under `tests/e2e/pull_request/`** also needs one line under `estimated_times:` (the `a3-2-ops` operator partition is exempt) in [`.github/workflows/configs/estimated_times.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/configs/estimated_times.yaml). The value is the run time in seconds. A rough estimate is enough: CI divides the tests of each runner into balanced groups by this value, and a daily workflow replaces it with the measured time. A PR E2E test file without an entry fails the configuration check in the `select-tests` job.
- **A test that runs only on A5 (Ascend 950)** declares the [A5 partition](./ci.md#which-runner-a-test-runs-on) matching its card count (`a5-1`, `a5-2` or `a5-4`) in the manifest. To also include it in the curated A5 suite, append its file path to `curated_tests.a5` in [`.github/workflows/configs/test_config.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/configs/test_config.yaml).
- Do not add entries for files under `tests/ut/`. They run on CPU and are not divided by time.
- Leave the entries of other test files alone. The daily workflow owns their measured values.

- **Manual-only operator tests** staged by upstream #28292 (`ops/singlecard_ops/`, `ops/multicard_ops_a3/`) are listed under `unscheduled:` in the manifest: PR CI does not schedule them and they need no estimate. Run them manually on the required hardware; promote one to PR CI by moving its path from `unscheduled:` into a partition block.

To preview which runner a set of tests is routed to:

```bash
python3 .github/workflows/scripts/select_tests.py \
  --explicit-e2e-tests tests/e2e/pull_request/worker/v2/test_qwen3_0_6B_basic.py

# Full suite routing, as in the main2main full-suite mode.
python3 .github/workflows/scripts/select_tests.py --all-tests
```

The partition-to-runner mapping is listed in
[Run E2E tests on a PR](./e2e_ci_test.md#runner-routing).

### Use a reduced-layer model

CI resources are limited. To keep a test small, build a copy of the model with fewer layers and random weights:

1. Fork the original model repository on ModelScope. Keep every file except the weights.
2. Set `num_hidden_layers` to the number of layers you want, for example `{"num_hidden_layers": 2,}`.
3. Save the following script as `generate_random_weight.py`. Set `MODEL_LOCAL_PATH`, `DIST_DTYPE` and `DIST_MODEL_PATH` for your model.

    ```python
    import torch
    from transformers import AutoConfig
    from modeling_deepseek import DeepseekV3ForCausalLM
    from modelscope import snapshot_download

    MODEL_LOCAL_PATH = "~/.cache/modelscope/models/vllm-ascend/DeepSeek-V3-Pruning"
    DIST_DTYPE = torch.bfloat16
    DIST_MODEL_PATH = "./random_deepseek_v3_with_2_hidden_layer"

    config = AutoConfig.from_pretrained(MODEL_LOCAL_PATH, trust_remote_code=True)
    model = DeepseekV3ForCausalLM(config)
    model = model.to(DIST_DTYPE)
    model.save_pretrained(DIST_MODEL_PATH)
    ```

## Run doctest

Doctests validate fixed, marked Quick Start and Installation code blocks, not every code block in the documentation. Quick Start covers A2 and 310P (Atlas 300I Duo), running offline and online examples sequentially. Installation covers `pip`, `uv`, and `source` on A2, followed by offline inference verification. Both support Ubuntu and openEuler.

Run one of these commands from the repository root in a prepared NPU environment:

```bash
./tests/e2e/doctests/scripts/run_doctests.sh quickstart a2
./tests/e2e/doctests/scripts/run_doctests.sh quickstart 310p

./tests/e2e/doctests/scripts/run_doctests.sh installation pip
./tests/e2e/doctests/scripts/run_doctests.sh installation uv
./tests/e2e/doctests/scripts/run_doctests.sh installation source
```

The entrypoint does not create a container. Use a matching vLLM Ascend image for Quick Start or a disposable CANN container for Installation, which changes system and Python packages. Prepare the examples' model cache in advance; the workers enable Hugging Face offline mode.

In CI, `.github/workflows/schedule_doc_getting_started_test.yaml` appears as **Doc Test**. Relevant PR changes targeting `main` or `releases/v*` select affected cases automatically. External automation can dispatch it on a schedule, or you can run it manually with comma-separated `quickstart_devices` and/or `installation_methods`; leave an input empty to skip that test type. Each selected case runs on both operating systems.

For block extraction, plan preview, and selection rules, see the usage notes and function comments in `tests/e2e/doctests/scripts/doctest_helper.py` on the corresponding branch.

## Check documentation links

The **Docs link check** workflow checks changed Markdown files under `docs/source/` on pull requests. Changes to the checker, its dependencies, the workflow or `.github/lychee.toml` trigger a full scan, as do scheduled and manual runs. Changing only `mkdocs.yml` does not trigger the workflow.

To list links locally without contacting the target sites, run these commands from the repository root in a Python 3.11+ virtual environment.

```bash
python -m pip install -r docs/requirements-linkcheck.txt
python .github/workflows/scripts/check_md_links.py --extract-only docs/source/user_guide/release_notes.md
```

For a network check, install [Lychee v0.24.2](https://github.com/lycheeverse/lychee/releases/tag/lychee-v0.24.2) on your `PATH`. Run the three steps below for a file or replace its path with `docs/source` for a full scan.

```bash
python .github/workflows/scripts/check_md_links.py --prepare docs/source/user_guide/release_notes.md
lychee_status=0
lychee --config .github/lychee.toml --format json --output docs/_build/linkcheck/lychee.json \
  docs/_build/linkcheck/targets.html || lychee_status=$?
python .github/workflows/scripts/check_md_links.py --check-results \
  --lychee-exit-code "$lychee_status" --lychee-outcome success
```

The checker extracts HTTP(S) links and images from rendered Markdown. It skips code examples, `docs/source/zh`, relative links and remote anchors. The report records exclusions for example URLs, DeepWiki, the ImageNet download page and GitHub profiles linked only from the historical contributors page.

For standard vLLM Ascend issue and pull request links, the checker queries GitHub once for the latest issue or pull request number. It accepts positive numbers up to that number without verifying existence or type. Zero fails. Higher numbers require a successful network check. A failed GitHub query blocks the check. You can use `GITHUB_TOKEN` to authenticate the query.

Lychee checks the remaining targets with a 20-second timeout per request. CI skips Lychee when there are no targets. Request timeouts and HTTP 429, 500, 502, 503 and 504 responses produce warnings in the log and report. GitHub references above the latest number still require a successful check. Missing results, access restrictions, invalid reports and tool failures block the check.

Inspect `docs/_build/linkcheck/output.json` for results, source files and errors. CI uploads this file as an artifact. The `targets.html` and `lychee.json` files are intermediate results.

## Test the native build cache

For changes to native build inputs or the cache adapter, run the cache engine, concurrency, and snapshot-key tests before requesting an NPU build:

```bash
pytest -q --confcutdir=tests/ut/_tools \
  tests/ut/_tools/test_build_cache.py \
  tests/ut/_tools/test_build_cache_concurrency.py \
  tests/ut/_tools/test_prepare_csrc_l1_restore.py
```

On CI, a successful restore step only proves that an outer L1 snapshot was available. Check the inner cache telemetry for action HIT/MISS/BYPASS to establish whether a source build actually reused compiled work. See the [persistent csrc build cache design](../Design_Documents/persistent_csrc_build_cache.md) for the identity and failure contracts.

## Choose coverage for your change

Run the affected tests and required repository checks. Expand coverage when the change affects shared behavior, failures expose additional risks, or reviewers need more evidence. A full local test-suite run is not required for every change.

| Change | Expected coverage |
| --- | --- |
| New behavior | Unit tests for the happy path, failure modes, and relevant boundary cases, such as empty input, single-element input, sequence-length limits, or overflow. |
| Bug fix | A regression test that reproduces the original failure and passes with the fix. |
| Integration behavior | Relevant E2E tests for the affected models, configuration, or distributed execution paths. |
| NPU performance path | Realistic hardware benchmarks and performance regression coverage, including memory use when affected. Add nightly coverage where appropriate. |
| Documentation or metadata | Focused checks such as Markdown linting, link validation, or parsing changed configuration. Add runtime tests when the change affects runtime behavior. |

Tests must assert real behavior. A test that is written only to satisfy CI does not help the next reader.

## Hardware and performance evidence

NPU-specific behavior requires validation on actual hardware before merge. Record the affected hardware, relevant software versions, model, configuration, commands, and results so reviewers can assess and reproduce the validation.

If local hardware or dependencies are unavailable, continue preparing the pull request with the checks that can run. Identify the remaining hardware checks for CI or reviewers.

For performance changes, compare the baseline and the changed implementation under the same workload and environment. Include throughput or latency results and, when affected, memory use, fragmentation, and CPU-NPU synchronization behavior.

Report all of this under **How was this patch tested?** in the pull request. [Write the PR description](./pull_requests.md#write-the-pr-description) shows the format.

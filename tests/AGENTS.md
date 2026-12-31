# Testing

Run the commands below from the repository root.

Run tests appropriate to the change and complete required checks. Broaden or repeat testing when new changes, failures, or unresolved risks justify it.

When preparing or reviewing a PR, read the [Choose coverage for your change](../docs/source/developer_guide/contribution/testing.md#choose-coverage-for-your-change) and [Write the PR description](../docs/source/developer_guide/contribution/pull_requests.md#write-the-pr-description) for coverage, hardware evidence, and validation reporting. Use the other sections of the same guide for environment setup and test commands as needed.

**What you can verify without NPU hardware:**

- Unit tests run on CPU: `TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut` (commands and mocking conventions in the [Unit tests](../docs/source/developer_guide/contribution/testing.md#unit-tests) section)
- Format and lint checks: `bash format.sh ci`
- When docs change, follow [Check documentation links](../docs/source/developer_guide/contribution/testing.md#check-documentation-links) to prepare targets, run Lychee and check the results.
- New test files are registered as described below

**Adding a test file — update the CI metadata in the same PR:**

- Every new test file under `tests/e2e/pull_request/` must be listed in the matching partition block (`a2-1`, `a3-2`, `a3-2-gemma4`, `a3-2-ops`, `a3-4`, `a5-1`, `a5-2`, `a5-4`, `310p-1`, `310p-2`, `310p-4`) of [`.github/workflows/configs/e2e_runners.yaml`](../.github/workflows/configs/e2e_runners.yaml). The test tree mirrors the `vllm_ascend/` source layout, so the runner (chip type + card count) is declared by the block a file is listed in, not derived from the path. Without an entry (or with the file listed in two blocks), the `select-tests` job fails. Only `test_*.py` files belong in the manifest; helpers, `conftest.py` and assets must not be added.
- Every new test file under `tests/e2e/pull_request/` needs one line under `estimated_times:` (the `a3-2-ops` operator partition is exempt) in [`.github/workflows/configs/estimated_times.yaml`](../.github/workflows/configs/estimated_times.yaml). The value is seconds and a rough estimate is fine: CI replaces it with the measured time. Without the entry, the `select-tests` job fails its configuration check.
- A test that only runs on A5 (Ascend 950) declares the [A5 partition](../docs/source/developer_guide/contribution/ci.md#which-runner-a-test-runs-on) matching its card count (`a5-1`, `a5-2` or `a5-4`) in the manifest. To also include it in the curated A5 suite, append its file path to `curated_tests.a5` in [`.github/workflows/configs/test_config.yaml`](../.github/workflows/configs/test_config.yaml).
- The upstream-staged manual operator tree (`ops/singlecard_ops/`, `ops/multicard_ops_a3/`) is registered under `unscheduled:` in the manifest: PR CI does not schedule it and it needs no estimate. Run it manually on the required hardware; promote a file to PR CI by moving its path from `unscheduled:` into a partition block.
- A new file under `tests/ut/` needs no entry anywhere.
- Leave the entries of other test files alone; the daily workflow owns their measured values.

**Writing a unit test:** mirror the source path (`vllm_ascend/worker/x.py` → `tests/ut/worker/test_x.py`), use the `unittest` style, and mock the device functions so the test passes on a machine without an NPU.

**Do not over-write unit tests.** The suite already carries 10k+ test functions, and bulk-generated tests have made it drift toward redundancy. Reviewers reject tests that add volume without adding information. Rules:

- **Every test must assert a behavior that would catch a real regression.** Do not write tests that can never fail or that restate the source: asserting a constant equals its own literal, asserting `isinstance(x, MagicMock)` on an attribute of a mock, asserting an attribute `is not None` as the only check, or asserting a code path the code does not have (e.g. setting a flag the module under test never reads).
- **Do not duplicate coverage.** Before adding a test, check whether an existing test already pins the behavior — same file, sibling feature files, or a previous PR for the same module. One behavior is pinned once; new inputs for the same behavior go into an existing `subTest`/`parametrize` table, not a new test function.
- **Merge copy-paste, don't grow it.** Tests that repeat an identical `@patch` stack and differ only in literal values must be written as one table-driven test (a `subTest` loop in `unittest` classes — `pytest.mark.parametrize` does not work there — or `@pytest.mark.parametrize` in pytest-style tests), keeping every case and assertion.
- **Reuse fixtures and helpers.** `tests/ut/conftest.py` already mocks the device module graph; per-directory helpers (`tests/ut/kvpp_utils.py`, `distributed/ascend_store/cache_config_helpers.py`, `distributed/kv_transfer/kv_connector_utils.py`) exist. Extract a file-local helper when several tests share a fixture block instead of copying it again.
- **Prefer behavior over wiring.** Do not build tests whose only substance is `mock.assert_called_once_with(...)` on everything the method touches; assert the observable result first, and keep call-order/call-target assertions only where the order or the target is the actual contract.
- **Match the scale of the change.** A bug fix or small feature gets a few targeted tests. Writing a test class per attribute, per config field, or per review round is a review finding, not thoroughness.

E2E, multi-card, and performance tests require real NPU hardware. Do not attempt them in a CPU-only environment; delegate that coverage to CI and say so in the PR.

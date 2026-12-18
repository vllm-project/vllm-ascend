#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for select_tests.py: output safety and device-need packing."""

import json

import pytest
import select_tests  # noqa: E402  (path set in conftest.py)
from select_tests import NpuType, PartitionInfo, RunnerInfo  # noqa: E402

# A file that really exists in the repo; _load_device_needs checks existence.
_REAL_E2E_FILE = "tests/e2e/pull_request/one_card/test_flash_attn_precision.py"


@pytest.fixture(autouse=True)
def _quiet_summary(monkeypatch):
    # The guard under test runs inside _write_output, before the human
    # summary; stub the summary so tests exercise only the guard + emit.
    monkeypatch.setattr(select_tests, "_print_summary", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def _clean_device_needs():
    select_tests._DEVICE_NEEDS = {}
    yield
    select_tests._DEVICE_NEEDS = {}


def _a5_fixtures():
    """Minimal a5-4 routing fixtures for validation tests."""
    runners = {"linux-aarch64-a5-fed-4": RunnerInfo(num_npus=4, npu_type=NpuType.A5, label="linux-aarch64-a5-fed-4")}
    partition_config = {"a5-4": PartitionInfo(runner_label="linux-aarch64-a5-fed-4", count=1)}
    return runners, partition_config


class TestAssertOutputSafe:
    def test_accepts_conventional_test_paths(self):
        select_tests._assert_output_safe(
            [{"tests": ["tests/e2e/pull_request/quantization/test_a.py::TestB::test_c"], "runner": "a2"}]
        )

    def test_rejects_double_quote(self):
        with pytest.raises(SystemExit):
            select_tests._assert_output_safe([{"tests": ['tests/e2e/x/test_a.py"; rm -rf /']}])

    def test_rejects_dollar_and_backtick(self):
        for path in ["tests/e2e/x/$(id).py", "tests/e2e/x/`id`.py"]:
            with pytest.raises(SystemExit):
                select_tests._assert_output_safe([{"tests": [path]}])

    def test_rejects_newline(self):
        # A newline inside the value would break the GITHUB_OUTPUT line
        # format in anything that bypasses the JSON encoding.
        with pytest.raises(SystemExit):
            select_tests._assert_output_safe([{"tests": ["tests/e2e/x/a.py\nEVIL=1"]}])

    def test_rejects_leading_dash(self):
        with pytest.raises(SystemExit):
            select_tests._assert_output_safe([{"tests": ["--some-option"]}])

    def test_walks_nested_structures(self):
        with pytest.raises(SystemExit):
            select_tests._assert_output_safe({"groups": [["ok", {"inner": ["a&b"]}]]})


class TestWriteOutput:
    def test_hostile_path_fails_the_job_without_writing(self, tmp_path, monkeypatch):
        out = tmp_path / "github_output.txt"
        monkeypatch.setenv("GITHUB_OUTPUT", str(out))
        with pytest.raises(SystemExit):
            select_tests._write_output([{"tests": ["tests/e2e/x/a'; b"], "runner": "a2"}], [])
        assert not out.exists()

    def test_benign_paths_are_written_as_json(self, tmp_path, monkeypatch):
        out = tmp_path / "github_output.txt"
        monkeypatch.setenv("GITHUB_OUTPUT", str(out))
        groups = [{"tests": ["tests/e2e/pull_request/x/test_a.py"], "runner": "a2"}]
        select_tests._write_output(groups, ["vllm_ascend.quant"], ut_groups=[{"partition_name": "cpu-ut"}])
        content = out.read_text(encoding="utf-8")
        written = dict(line.split("=", 1) for line in content.splitlines())
        assert json.loads(written["test_groups"]) == groups
        assert json.loads(written["ut_test_groups"])
        assert written["has_tests"] == "true"
        assert written["has_ut"] == "true"


class TestLoadDeviceNeeds:
    def test_loads_valid_entries(self):
        select_tests._load_device_needs({"device_needs": {_REAL_E2E_FILE: 1}})
        assert select_tests._DEVICE_NEEDS == {_REAL_E2E_FILE: 1}

    def test_resets_previous_state(self):
        select_tests._DEVICE_NEEDS = {"tests/e2e/stale.py": 2}
        select_tests._load_device_needs({})
        assert select_tests._DEVICE_NEEDS == {}

    def test_missing_config_section_is_empty(self):
        select_tests._load_device_needs({"curated_tests": {}})
        assert select_tests._DEVICE_NEEDS == {}

    def test_rejects_non_mapping(self):
        with pytest.raises(ValueError, match="mapping"):
            select_tests._load_device_needs({"device_needs": [_REAL_E2E_FILE]})

    def test_rejects_non_integer_value(self):
        with pytest.raises(ValueError, match="positive integer"):
            select_tests._load_device_needs({"device_needs": {_REAL_E2E_FILE: "1"}})

    def test_rejects_bool_value(self):
        with pytest.raises(ValueError, match="positive integer"):
            select_tests._load_device_needs({"device_needs": {_REAL_E2E_FILE: True}})

    def test_rejects_zero_and_negative(self):
        for value in (0, -1):
            with pytest.raises(ValueError, match="positive integer"):
                select_tests._load_device_needs({"device_needs": {_REAL_E2E_FILE: value}})

    def test_rejects_nonexistent_file(self):
        with pytest.raises(ValueError, match="non-existent"):
            select_tests._load_device_needs({"device_needs": {"tests/e2e/pull_request/x/test_gone.py": 1}})


class TestPackDeviceShards:
    def test_no_packing_on_single_npu_runner(self):
        select_tests._DEVICE_NEEDS = {"tests/e2e/x/a.py": 1}
        assert select_tests._pack_device_shards(["tests/e2e/x/a.py"], 1, {}) is None

    def test_no_packing_when_every_test_needs_the_whole_runner(self):
        tests = ["tests/e2e/x/a.py", "tests/e2e/x/b.py"]
        assert select_tests._pack_device_shards(tests, 4, {}) is None

    def test_single_device_tests_share_one_wave(self):
        tests = [f"tests/e2e/x/test_{name}.py" for name in ("a", "b", "c", "d")]
        for test in tests:
            select_tests._DEVICE_NEEDS[test] = 1
        waves = select_tests._pack_device_shards(tests, 4, {})
        assert len(waves) == 1
        shard_devices = sorted(tuple(sorted(int(d) for d in shard["devices"].split(","))) for shard in waves[0])
        assert shard_devices == [(0,), (1,), (2,), (3,)]
        flat = [test for shard in waves[0] for test in shard["tests"]]
        assert sorted(flat) == tests

    def test_tp2_shard_coexists_with_single_device_shards(self):
        tp2 = "tests/e2e/x/test_step5.py"
        singles = [f"tests/e2e/x/test_{name}.py" for name in ("a", "b")]
        select_tests._DEVICE_NEEDS[tp2] = 2
        for test in singles:
            select_tests._DEVICE_NEEDS[test] = 1
        waves = select_tests._pack_device_shards([tp2, *singles], 4, {})
        assert len(waves) == 1
        by_device = {shard["devices"]: shard["tests"] for shard in waves[0]}
        assert by_device["0,1"] == [tp2]
        assert sorted(by_device) == ["0,1", "2", "3"]
        assert sum(len(shard["tests"]) for shard in waves[0]) == 3

    def test_overflow_creates_more_waves(self):
        tests = [f"tests/e2e/x/test_{index}.py" for index in range(6)]
        for test in tests:
            select_tests._DEVICE_NEEDS[test] = 1
        waves = select_tests._pack_device_shards(tests, 4, {})
        assert len(waves) == 2
        assert sum(len(shards) for shards in waves) == 6

    def test_single_device_tests_take_distinct_devices(self):
        tests = [f"tests/e2e/x/test_{name}.py" for name in ("a", "b")]
        for test in tests:
            select_tests._DEVICE_NEEDS[test] = 1
        waves = select_tests._pack_device_shards(tests, 4, {})
        assert len(waves) == 1
        # Two concurrent shards on distinct devices, never sharing one card.
        assert sorted(shard["devices"] for shard in waves[0]) == ["0", "1"]
        assert sum(len(shard["tests"]) for shard in waves[0]) == 2

    def test_degenerate_schedule_returns_none(self):
        # One full-machine test plus one single-device test: every wave hosts
        # exactly one shard, which is a serial run in disguise.
        full = "tests/e2e/x/test_pd.py"
        single = "tests/e2e/x/test_a.py"
        select_tests._DEVICE_NEEDS[single] = 1
        assert select_tests._pack_device_shards([full, single], 4, {}) is None

    def test_full_machine_tests_get_exclusive_waves(self):
        full = "tests/e2e/x/test_pd.py"
        singles = ["tests/e2e/x/test_a.py", "tests/e2e/x/test_b.py"]
        for test in singles:
            select_tests._DEVICE_NEEDS[test] = 1
        waves = select_tests._pack_device_shards([full, *singles], 4, {})
        assert len(waves) == 2
        assert waves[0][0]["devices"] == "0,1,2,3" and waves[0][0]["tests"] == [full]
        assert len(waves[1]) == 2
        assert {shard["devices"] for shard in waves[1]} == {"0", "1"}

    def test_balances_by_estimated_time(self):
        tests = [f"tests/e2e/x/test_{name}.py" for name in ("big", "small")]
        for test in tests:
            select_tests._DEVICE_NEEDS[test] = 1
        estimates = {"tests/e2e/x/test_big.py": 300.0, "tests/e2e/x/test_small.py": 10.0}
        waves = select_tests._pack_device_shards(tests, 4, estimates)
        assert len(waves) == 1
        # The big test is placed first and claims device 0.
        assert waves[0][0]["tests"] == ["tests/e2e/x/test_big.py"]

    def test_is_deterministic(self):
        tests = [f"tests/e2e/x/test_{name}.py" for name in ("a", "b", "c", "d", "e")]
        for test in tests:
            select_tests._DEVICE_NEEDS[test] = 1
        first = select_tests._pack_device_shards(tests, 4, {})
        second = select_tests._pack_device_shards(list(reversed(tests)), 4, {})
        assert first == second


class TestValidateDeviceNeeds:
    def _validate(self, monkeypatch, needs_value=1, path=_REAL_E2E_FILE):
        runners, partition_config = _a5_fixtures()
        pattern = "tests/e2e/pull_request/one_card/test_flash_attn_precision\\.py$"
        monkeypatch.setattr(select_tests, "_RUNNER_MAPPING", [(select_tests.re.compile(pattern), {"default": "a5-4"})])
        select_tests._DEVICE_NEEDS = {path: needs_value}
        select_tests._validate_runner_config(runners, partition_config)

    def test_valid_entry_passes(self, monkeypatch):
        self._validate(monkeypatch)

    def test_rejects_value_above_runner_card_count(self, monkeypatch):
        with pytest.raises(ValueError, match="NPU count"):
            self._validate(monkeypatch, needs_value=5)

    def test_rejects_unroutable_path(self, monkeypatch):
        with pytest.raises(ValueError, match="runner_mapping"):
            self._validate(monkeypatch, path="tests/e2e/pull_request/x/test_unrouted.py")

    def test_rejects_operator_partition_entries(self, monkeypatch):
        runners, partition_config = _a5_fixtures()
        # The operator partition must exist so validation reaches the
        # device_needs check instead of failing earlier on the routing audit.
        runners["linux-aarch64-a3-2"] = RunnerInfo(num_npus=2, npu_type=NpuType.A3, label="linux-aarch64-a3-2")
        partition_config["a3-2-ops"] = PartitionInfo(runner_label="linux-aarch64-a3-2", count=1)
        pattern = "tests/e2e/pull_request/two_card/ops/test_x\\.py$"
        monkeypatch.setattr(
            select_tests, "_RUNNER_MAPPING", [(select_tests.re.compile(pattern), {"default": "a3-2-ops"})]
        )
        select_tests._DEVICE_NEEDS = {"tests/e2e/pull_request/two_card/ops/test_x.py": 1}
        with pytest.raises(ValueError, match="operator partition"):
            select_tests._validate_runner_config(runners, partition_config)


class TestBuildGroupWithShards:
    def test_group_carries_shards_and_flat_union(self):
        runner = RunnerInfo(num_npus=4, npu_type=NpuType.A5, label="linux-aarch64-a5-fed-4")
        shards = [[{"devices": "0,1", "tests": ["tests/e2e/x/a.py"]}, {"devices": "2", "tests": ["tests/e2e/x/b.py"]}]]
        group = select_tests._build_test_group(runner, ["tests/e2e/x/b.py", "tests/e2e/x/a.py"], "a5-4", "1-1", shards)
        assert group["shards"] == shards
        assert group["tests"] == "tests/e2e/x/a.py tests/e2e/x/b.py"

    def test_group_omits_shards_when_none(self):
        runner = RunnerInfo(num_npus=1, npu_type=NpuType.A2, label="a2")
        group = select_tests._build_test_group(runner, ["tests/e2e/x/a.py"], "a2-1", "1-1", None)
        assert "shards" not in group

    def test_shards_pass_the_output_safety_guard(self):
        shards = [[{"devices": "0,1", "tests": ["tests/e2e/x/a.py"]}]]
        select_tests._assert_output_safe([{"shards": shards, "tests": ["tests/e2e/x/a.py"]}])

# SPDX-License-Identifier: Apache-2.0
"""A3 runner routing in select_tests.py.

CPU-only: the generic ``linux-aarch64-a3-N`` labels are mixed 560T/752T pools
and must stay the default for PR E2E, so non-accuracy selections can land on
either machine class. Only a selection that contains an accuracy test is
rerouted as a whole to the dedicated 560T labels (``linux-aarch64-a3-800i-N``).
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / ".github/workflows/scripts"
CONFIG_PATH = SCRIPTS_DIR / "test_config.yaml"

SPEC = importlib.util.spec_from_file_location("select_tests", SCRIPTS_DIR / "select_tests.py")
assert SPEC is not None and SPEC.loader is not None
select_tests = importlib.util.module_from_spec(SPEC)
# Enum classes resolve their defining module through sys.modules.
sys.modules[SPEC.name] = select_tests
SPEC.loader.exec_module(select_tests)


def _load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("partition_key", "generic_label"),
    [
        ("a3-2", "linux-aarch64-a3-2"),
        ("a3-4", "linux-aarch64-a3-4"),
    ],
)
def test_a3_partitions_default_to_mixed_pool(partition_key: str, generic_label: str) -> None:
    """Static routing must use the mixed pool, otherwise the 560T reroute is a no-op."""
    meta = _load_config()

    assert meta["partition"][partition_key]["runner_label"] == generic_label


def test_reroute_moves_every_a3_partition_to_560t() -> None:
    """One accuracy test reroutes all A3 partitions, keeping their group counts."""
    meta = _load_config()
    partition_config = {k: select_tests.PartitionInfo(**v) for k, v in meta["partition"].items()}

    updated = select_tests._prefer_560t_partitions(partition_config)

    assert updated["a3-2"] == select_tests.PartitionInfo(
        runner_label="linux-aarch64-a3-800i-2", count=partition_config["a3-2"].count
    )
    assert updated["a3-4"] == select_tests.PartitionInfo(
        runner_label="linux-aarch64-a3-800i-4", count=partition_config["a3-4"].count
    )
    # Non-A3 partitions are untouched.
    for key in ("cpu-0", "a2-1", "a5-4"):
        assert updated[key] == partition_config[key]


def test_accuracy_detection_triggers_on_listed_file() -> None:
    """Accuracy detection matches file paths, with or without a ``::nodeid`` suffix."""
    accuracy_tests = set(_load_config()["accuracy_tests"])

    assert accuracy_tests, "accuracy_tests must not be empty"
    accuracy_file = sorted(accuracy_tests)[0]
    plain = "tests/e2e/pull_request/two_card/test_something_else.py"

    assert select_tests._has_accuracy_tests({"a3-2": [plain]}, accuracy_tests) is False
    assert select_tests._has_accuracy_tests({"a3-4": [accuracy_file]}, accuracy_tests) is True
    assert (
        select_tests._has_accuracy_tests({"a3-2": [plain], "a3-4": [f"{accuracy_file}::test_x"]}, accuracy_tests)
        is True
    )

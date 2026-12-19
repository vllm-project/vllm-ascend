# SPDX-License-Identifier: Apache-2.0
"""A3 runner routing in select_tests.py.

CPU-only: the generic ``linux-aarch64-a3-N`` labels are mixed 560T/752T pools
and must stay the default for PR E2E, so non-accuracy selections can land on
either machine class. Only a selection that contains an accuracy test is
rerouted as a whole to the dedicated 560T labels (``linux-aarch64-a3-800i-N``).
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / ".github/workflows/scripts"
CONFIG_PATH = REPO_ROOT / ".github/workflows/configs" / "test_config.yaml"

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

    # Every partition scheduled on a generic mixed-pool A3 label moves to its
    # dedicated 560T label; every other partition is untouched. Deriving the
    # two sets from the config keeps this test valid when partitions are
    # added, removed or renamed.
    rerouted = 0
    for key, info in partition_config.items():
        if key == select_tests._A3_OPS_PARTITION:
            # The operator partition is a deliberate carve-out: accuracy runs
            # keep it on the generic pool.
            assert updated[key] == info
            continue
        target_label = select_tests._A3_560T_LABEL_MAP.get(info.runner_label)
        if target_label is not None:
            assert updated[key] == select_tests.PartitionInfo(runner_label=target_label, count=info.count)
            rerouted += 1
        else:
            assert updated[key] == info
    assert rerouted >= 2, "a3-2 and a3-4 must both schedule on generic A3 labels"


def _select_groups(*args: str) -> list[dict]:
    """Run select_tests.py and return the resolved test_groups JSON."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "select_tests.py"), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    outputs = {}
    for line in proc.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            outputs[key] = value
    return json.loads(outputs["test_groups"])


def test_plain_two_card_selection_lands_on_generic_pool() -> None:
    """End-to-end: a plain two_card file selects the mixed-pool label, not 800i.

    This pins the selection output rather than the yaml text, so a future
    ``runner_mapping`` or pinned-route change that re-pins ``a3-2`` to 800i
    fails here.
    """
    groups = _select_groups("--explicit-e2e-tests", "tests/e2e/pull_request/two_card/test_activation.py")

    assert groups, "the plain two_card file must select one group"
    assert {group["runner"] for group in groups} == {"linux-aarch64-a3-2"}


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

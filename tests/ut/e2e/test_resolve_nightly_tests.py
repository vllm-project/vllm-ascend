# SPDX-License-Identifier: Apache-2.0
"""PR-derived nightly matrix validation in resolve_nightly_tests.py.

CPU-only: cmd_matrix() must validate any ./pr/-derived MATRIX_FILE against
the base checkout (unknown runner labels and shell metacharacters are
dropped) and must leave the trusted base config untouched, so normal nightly
runs cannot silently lose coverage. Runner-label families come from the
shared configs/allowed_runner_patterns.yaml in the base checkout; the ./pr/
copy is never trusted.
"""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / ".github/workflows/scripts/resolve_nightly_tests.py"
SPEC = importlib.util.spec_from_file_location("resolve_nightly_tests", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
resolver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(resolver)

BASE_CONFIG = """\
a2:
  single_node:
    test_config:
      - name: known-runner
        os: linux-aarch64-a2b3-8
        tests: tests/e2e/test_a.py
"""

PR_CONFIG = """\
a2:
  single_node:
    test_config:
      - name: known-runner
        os: linux-aarch64-a2b3-8
        tests: tests/e2e/test_a.py
      - name: unknown-runner
        os: linux-aarch64-not-in-base
        tests: tests/e2e/test_b.py
      - name: unsafe-value
        os: linux-aarch64-a2b3-8
        tests: 'tests/x.py"; rm -rf /'
"""

LOOP_PATTERNS = "allowed_runner_patterns:\n  - '^linux-aarch64-a2-loop-[0-9]+$'\n"
A5_ONLY_PATTERNS = "allowed_runner_patterns:\n  - '^linux-aarch64-a5-[1-9][0-9]*$'\n"


def _write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _write_shared(tmp_path: Path, body: str, root: str = "") -> None:
    _write_yaml(tmp_path / root / ".github/workflows/configs/allowed_runner_patterns.yaml", body)


def _write_repo(tmp_path: Path, base_body: str, pr_body: str, shared_body: str = LOOP_PATTERNS) -> None:
    _write_yaml(tmp_path / ".github/workflows/configs/nightly_config.yaml", base_body)
    _write_yaml(tmp_path / "pr/.github/workflows/configs/nightly_config.yaml", pr_body)
    _write_shared(tmp_path, shared_body)


def _run_matrix(tmp_path: Path, monkeypatch, matrix_file: str, allowlist_file: str | None = None) -> dict[str, list]:
    """Run cmd_matrix in a fake repo layout and parse its GITHUB_OUTPUT."""
    output = tmp_path / "github_output.txt"
    monkeypatch.setenv("MATRIX_FILE", matrix_file)
    monkeypatch.setenv("MATRIX_OUTPUTS", json.dumps({"single_node": "a2.single_node.test_config"}))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    if allowlist_file is None:
        monkeypatch.delenv("MATRIX_ALLOWLIST_FILE", raising=False)
    else:
        monkeypatch.setenv("MATRIX_ALLOWLIST_FILE", allowlist_file)
    monkeypatch.chdir(tmp_path)

    resolver.cmd_matrix(None)

    parsed = {}
    for line in output.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        parsed[name] = json.loads(value)
    return parsed


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _write_repo(tmp_path, BASE_CONFIG, PR_CONFIG)
    return tmp_path


def test_pr_derived_matrix_is_validated(repo: Path, monkeypatch, capsys):
    parsed = _run_matrix(repo, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")

    # The entry matching the base config survives; the unknown runner label
    # and the shell-metacharacter value are dropped.
    assert parsed["single_node"] == [
        {"name": "known-runner", "os": "linux-aarch64-a2b3-8", "tests": "tests/e2e/test_a.py"}
    ]
    notices = capsys.readouterr().out
    assert "unknown runner label" in notices
    assert "unsafe characters" in notices


def test_base_config_is_never_filtered(tmp_path: Path, monkeypatch):
    # A value outside _SAFE_VALUE_CHARS must survive on the trusted base
    # config instead of silently shrinking nightly coverage. Scheduled runs
    # do not validate, so the shared allowlist is not even required.
    _write_yaml(
        tmp_path / ".github/workflows/configs/nightly_config.yaml",
        BASE_CONFIG.replace("tests/e2e/test_a.py", "cases/Model(1).yaml"),
    )
    parsed = _run_matrix(tmp_path, monkeypatch, ".github/workflows/configs/nightly_config.yaml")

    assert parsed["single_node"] == [
        {"name": "known-runner", "os": "linux-aarch64-a2b3-8", "tests": "cases/Model(1).yaml"}
    ]


def test_explicit_allowlist_equal_to_matrix_file_skips_validation(tmp_path: Path, monkeypatch):
    _write_yaml(
        tmp_path / ".github/workflows/configs/nightly_config.yaml",
        BASE_CONFIG.replace("tests/e2e/test_a.py", "cases/Model(1).yaml"),
    )
    parsed = _run_matrix(
        tmp_path,
        monkeypatch,
        ".github/workflows/configs/nightly_config.yaml",
        allowlist_file=".github/workflows/configs/nightly_config.yaml",
    )

    assert parsed["single_node"][0]["tests"] == "cases/Model(1).yaml"


def test_explicit_allowlist_override_validates_pr_config(repo: Path, monkeypatch):
    parsed = _run_matrix(
        repo,
        monkeypatch,
        "./pr/.github/workflows/configs/nightly_config.yaml",
        allowlist_file=".github/workflows/configs/nightly_config.yaml",
    )

    assert [entry["name"] for entry in parsed["single_node"]] == ["known-runner"]


def test_resolve_allowlist_file_derivation(monkeypatch):
    monkeypatch.delenv("MATRIX_ALLOWLIST_FILE", raising=False)
    assert resolver._resolve_allowlist_file(".github/workflows/configs/nightly_config.yaml") == ""
    assert resolver._resolve_allowlist_file("./pr/.github/workflows/configs/nightly_config.yaml") == (
        ".github/workflows/configs/nightly_config.yaml"
    )

    monkeypatch.setenv("MATRIX_ALLOWLIST_FILE", "explicit.yaml")
    assert resolver._resolve_allowlist_file("./pr/.github/workflows/configs/nightly_config.yaml") == "explicit.yaml"


def test_pr_config_without_base_counterpart_fails(tmp_path: Path, monkeypatch):
    # A PR cannot invent a config the base branch does not have: the derived
    # allowlist is missing and the resolver must fail loudly, not pass the
    # unvalidated matrix through.
    _write_yaml(tmp_path / "pr/.github/workflows/configs/nightly_config.yaml", PR_CONFIG)
    with pytest.raises(FileNotFoundError):
        _run_matrix(tmp_path, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")


def test_pr_runner_matching_shared_pattern_is_kept(repo: Path, monkeypatch, capsys):
    # A label family in the shared base-branch allowlist unlocks the same
    # family in the PR config without the exact label being used on base.
    pr_body = BASE_CONFIG + (
        "      - name: loop-runner\n        os: linux-aarch64-a2-loop-16\n        tests: tests/e2e/test_loop.py\n"
    )
    _write_repo(repo, BASE_CONFIG, pr_body)
    parsed = _run_matrix(repo, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")

    assert [entry["name"] for entry in parsed["single_node"]] == ["known-runner", "loop-runner"]
    assert "unknown runner label" not in capsys.readouterr().out


def test_trusted_runner_pattern_requires_full_match(repo: Path, monkeypatch, capsys):
    # fullmatch, not substring: labels that merely extend or deviate from the
    # family stay unknown and are dropped.
    pr_body = BASE_CONFIG + (
        "      - name: loop-runner-partial\n"
        "        os: linux-aarch64-a2-loop-16-extra\n"
        "        tests: tests/e2e/test_loop.py\n"
        "      - name: loop-runner-nonnumeric\n"
        "        os: linux-aarch64-a2-loop-abc\n"
        "        tests: tests/e2e/test_loop.py\n"
    )
    _write_repo(repo, BASE_CONFIG, pr_body)
    parsed = _run_matrix(repo, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")

    assert [entry["name"] for entry in parsed["single_node"]] == ["known-runner"]
    notices = capsys.readouterr().out
    assert "unknown runner label" in notices
    assert "loop-runner-partial" in notices
    assert "loop-runner-nonnumeric" in notices


def test_pr_checkout_allowlist_is_never_read(repo: Path, monkeypatch):
    # The PR may ship a permissive allowlist at the same relative path; only
    # the base checkout's file counts.
    pr_body = BASE_CONFIG + (
        "      - name: self-allowed-runner\n"
        "        os: linux-aarch64-a2-loop-16\n"
        "        tests: tests/e2e/test_loop.py\n"
    )
    _write_repo(repo, BASE_CONFIG, pr_body, shared_body=A5_ONLY_PATTERNS)
    _write_shared(repo, LOOP_PATTERNS, root="pr")

    parsed = _run_matrix(repo, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")

    assert [entry["name"] for entry in parsed["single_node"]] == ["known-runner"]


def test_pr_matrix_file_cannot_widen_allowlist(repo: Path, monkeypatch):
    # Declaring allowed_runner_patterns in the PR's matrix file itself must
    # not unlock its own entries; the key only counts in the shared file.
    pr_body = (
        BASE_CONFIG
        + (
            "      - name: self-allowed-runner\n"
            "        os: linux-aarch64-a2-loop-16\n"
            "        tests: tests/e2e/test_loop.py\n"
        )
        + LOOP_PATTERNS
    )
    _write_repo(repo, BASE_CONFIG, pr_body, shared_body=A5_ONLY_PATTERNS)

    parsed = _run_matrix(repo, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")

    assert [entry["name"] for entry in parsed["single_node"]] == ["known-runner"]


def test_missing_shared_allowlist_fails_loudly(tmp_path: Path, monkeypatch):
    # Validating a PR config without the shared allowlist must fail instead of
    # passing the matrix through unvalidated.
    _write_yaml(tmp_path / ".github/workflows/configs/nightly_config.yaml", BASE_CONFIG)
    _write_yaml(tmp_path / "pr/.github/workflows/configs/nightly_config.yaml", PR_CONFIG)
    with pytest.raises(SystemExit, match="allowed_runner_patterns.yaml"):
        _run_matrix(tmp_path, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")


@pytest.mark.parametrize(
    "body",
    [
        "",
        "allowed_runner_patterns: '^linux-.*$'\n",
        "other_key: []\n",
        "allowed_runner_patterns:\n  - [\n",
    ],
)
def test_malformed_shared_allowlist_fails_loudly(tmp_path: Path, monkeypatch, body: str):
    # Empty file, wrong shape (a string instead of a list), a missing key and
    # unparsable YAML must all fail the run instead of silently ignoring the
    # declaration.
    _write_repo(tmp_path, BASE_CONFIG, PR_CONFIG)
    _write_shared(tmp_path, body)
    with pytest.raises(SystemExit):
        _run_matrix(tmp_path, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")


def test_non_string_shared_runner_pattern_fails_loudly(tmp_path: Path, monkeypatch):
    # A non-string entry must fail the run instead of being skipped silently.
    _write_repo(tmp_path, BASE_CONFIG, PR_CONFIG)
    _write_shared(tmp_path, "allowed_runner_patterns:\n  - 123\n")
    with pytest.raises(SystemExit):
        _run_matrix(tmp_path, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")


def test_invalid_shared_runner_pattern_fails_loudly(tmp_path: Path, monkeypatch):
    # A broken pattern in the trusted file must fail the run instead of
    # silently allowing or denying labels.
    _write_repo(tmp_path, BASE_CONFIG, PR_CONFIG)
    _write_shared(tmp_path, "allowed_runner_patterns:\n  - '['\n")
    with pytest.raises(SystemExit):
        _run_matrix(tmp_path, monkeypatch, "./pr/.github/workflows/configs/nightly_config.yaml")


def _load_real_config(config_name: str) -> dict:
    path = REPO_ROOT / ".github/workflows/configs" / config_name
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def test_real_shared_allowlist_compiles(monkeypatch):
    # Scheduled runs never compile the patterns (validation is PR-only), so a
    # typo in the shared file would only surface on the next PR-triggered run;
    # catch it here instead.
    monkeypatch.chdir(REPO_ROOT)
    assert resolver._load_runner_patterns()


@pytest.mark.parametrize("config_name", ["nightly_config.yaml", "weekly_config.yaml"])
def test_real_configs_do_not_duplicate_runner_patterns(config_name: str):
    # The shared file is the single source of truth; a copy in either matrix
    # config would silently drift from it.
    assert "allowed_runner_patterns" not in _load_real_config(config_name)


def test_real_shared_allowlist_keeps_dispatch_boxes_out_of_pr_reach(monkeypatch):
    # Policy lock: family patterns must not let a PR-derived entry schedule
    # work onto the -0 dispatch boxes or CPU pools, while every shared family
    # and the pools registered in the matrix configs stay reachable.
    monkeypatch.chdir(REPO_ROOT)
    labels: set[str] = set()
    for config_name in ("nightly_config.yaml", "weekly_config.yaml"):
        resolver._collect_runner_labels(_load_real_config(config_name), labels)
    patterns = resolver._load_runner_patterns()

    def allowed(label: str) -> bool:
        return label in labels or any(pattern.fullmatch(label) for pattern in patterns)

    # One representative label per shared family. Assert against the patterns
    # directly: several labels (notably the a2b3 nightly-fed pool) also appear
    # verbatim in the matrix configs, so `allowed()` would still pass if the
    # shared family were deleted.
    for label in (
        "linux-aarch64-a2b3-16",
        "linux-aarch64-a2b3-loop-16",
        "linux-aarch64-310p-8",
        "linux-aarch64-a3-16",
        "linux-aarch64-a3-800i-16",
        "linux-aarch64-a3-800t-16",
        "linux-aarch64-a3-loop-16",
        "linux-aarch64-a5-8",
        "linux-aarch64-a2b3-karc-fed-8",
        "linux-aarch64-a3-800i-karc-fed-8",
        "linux-aarch64-a2b3-nightly-fed-8",
        "linux-aarch64-a5-wlcb002-8",
        "linux-aarch64-a5-950pr-fed-8",
        "linux-aarch64-a5-950dt-fed-8",
        "linux-aarch64-a5-fed-8",
    ):
        assert any(pattern.fullmatch(label) for pattern in patterns), label
    for label in ("linux-aarch64-a2b3-0", "linux-aarch64-a3-800t-0", "linux-aarch64-a5-0"):
        assert not allowed(label)
    assert not allowed("linux-amd64-cpu-4")

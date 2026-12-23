import argparse
import base64
import json
import os
import string
from pathlib import Path

import yaml


def _collect_names(node, names):
    """Recursively collect `name` fields from list-of-dict entries."""
    if isinstance(node, dict):
        for v in node.values():
            _collect_names(v, names)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.add(item["name"])
            elif isinstance(item, (dict, list)):
                _collect_names(item, names)


def parse_nightly_matrix(b64_content, soc):
    """Read base64-encoded matrix YAML and return a set of all `name` strings under `soc`."""
    if not b64_content:
        return set()
    try:
        parsed = yaml.safe_load(base64.b64decode(b64_content).decode())
        names = set()
        soc_block = parsed.get(soc, {})
        if isinstance(soc_block, dict):
            _collect_names(soc_block, names)
        return names
    except Exception:
        return set()


def _walk(matrix, path):
    """Walk a dot-separated path in the matrix; return the node at the end, or {} if missing."""
    node = matrix
    for key in path.split("."):
        if isinstance(node, dict):
            node = node.get(key, {})
        else:
            return {}
    return node


# Values coming from a PR-derived config are interpolated into downstream
# matrices (runner labels, test paths); restrict them to shell-safe
# characters and require runner labels to be declared in the trusted
# base-checkout .github/actionlint.yaml.
_SAFE_VALUE_CHARS = frozenset(string.ascii_letters + string.digits + "_./:@+, -")


def _collect_runner_labels(node, labels):
    """Recursively collect runner labels (`os` / `runner` fields)."""
    if isinstance(node, dict):
        for key in ("os", "runner"):
            value = node.get(key)
            if isinstance(value, str):
                labels.add(value)
        for value in node.values():
            _collect_runner_labels(value, labels)
    elif isinstance(node, list):
        for item in node:
            _collect_runner_labels(item, labels)


def _values_are_safe(node):
    """True when every string leaf matches the shell-safe charset."""
    if isinstance(node, str):
        return bool(node) and not (set(node) - _SAFE_VALUE_CHARS)
    if isinstance(node, dict):
        return all(_values_are_safe(value) for value in node.values())
    if isinstance(node, list):
        return all(_values_are_safe(item) for item in node)
    return True


# Runner labels a matrix may use come from a checkout's
# .github/actionlint.yaml (`self-hosted-runner.labels`). A trusted
# base-checkout matrix resolves its own checkout's copy; a PR-derived
# ./pr/... matrix resolves the base-checkout copy and never trusts the PR's.
_ACTIONLINT_SECTION = "self-hosted-runner"
_ACTIONLINT_LABELS_KEY = "labels"
_PR_CHECKOUT_PREFIX = "./pr/"
_DISPATCH_BOX_SUFFIX = "-0"
_CPU_RUNNER_LABEL_PART = "cpu"


def _find_actionlint_config(matrix_file):
    """Locate the .github/actionlint.yaml belonging to the matrix checkout."""
    config_path = Path(matrix_file).resolve()
    for parent in config_path.parents:
        candidate = parent / ".github" / "actionlint.yaml"
        if candidate.is_file():
            return candidate
    raise SystemExit(f"Cannot find .github/actionlint.yaml for allowlist lookup from {matrix_file}")


def _load_actionlint_labels(config_path):
    """Load the self-hosted runner labels from actionlint.yaml."""
    try:
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    except OSError as exc:
        raise SystemExit(f"Cannot read actionlint config {config_path}: {exc}") from exc
    section = data.get(_ACTIONLINT_SECTION) if isinstance(data, dict) else None
    raw = section.get(_ACTIONLINT_LABELS_KEY) if isinstance(section, dict) else None
    if not isinstance(raw, list) or not raw:
        raise SystemExit(
            f"{config_path} must define {_ACTIONLINT_SECTION}.{_ACTIONLINT_LABELS_KEY} as a non-empty list"
        )
    allowed = set()
    for item in raw:
        if not isinstance(item, str) or not item or item.strip() != item:
            raise SystemExit(f"Invalid runner label {item!r} in {config_path}")
        allowed.add(item)
    return allowed


def _resolve_trusted_matrix_file(matrix_file):
    """Return the base-checkout matrix path that validates a PR-derived one.

    Workflows check PR code out under ./pr/; the same relative path in the
    default checkout is the trusted base-branch copy. MATRIX_ALLOWLIST_FILE
    overrides that lookup. Returns "" for a trusted base matrix.
    """
    explicit = os.environ.get("MATRIX_ALLOWLIST_FILE", "")
    if explicit:
        return explicit
    if matrix_file.startswith(_PR_CHECKOUT_PREFIX):
        return matrix_file[len(_PR_CHECKOUT_PREFIX) :]
    return ""


def _label_allowed_for_pr(label):
    """False for dispatch boxes (-0) and CPU/build-pool runner labels."""
    if label.endswith(_DISPATCH_BOX_SUFFIX):
        return False
    return _CPU_RUNNER_LABEL_PART not in label.split("-")


def _entry_name_suffix(entry):
    """Render the entry name for drop notices; repr() keeps the log command-safe."""
    name = entry.get("name")
    return f" {name!r}" if isinstance(name, str) else ""


def _validate_entries(entries, allowed_runners, actionlint_path, *, pr_derived=False):
    """Validate matrix entries against the runner allowlist.

    Fails loudly when a runner label is not declared in actionlint.yaml so a
    new runner cannot be used before it is added to the allowlist. PR-derived
    entries additionally may not target dispatch boxes or CPU/build pools.
    Entries with unsafe shell characters are dropped.
    """
    validated = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        labels = set()
        _collect_runner_labels(entry, labels)
        unknown = sorted(label for label in labels if label not in allowed_runners)
        if unknown:
            raise SystemExit(
                f"Runner label(s) {unknown} from matrix entry{_entry_name_suffix(entry)} "
                f"are not declared in {actionlint_path}"
            )
        if pr_derived:
            restricted = sorted(label for label in labels if not _label_allowed_for_pr(label))
            if restricted:
                raise SystemExit(
                    f"Runner label(s) {restricted} from PR-derived matrix entry{_entry_name_suffix(entry)} "
                    "are not allowed: dispatch boxes and CPU/build pools are excluded"
                )
        if not _values_are_safe(entry):
            print(f"::notice::Dropped matrix entry{_entry_name_suffix(entry)} with unsafe characters in values")
            continue
        validated.append(entry)
    return validated


def cmd_dispatch(_args):
    """Resolve /nightly <name> tokens and emit dispatch flags.

    Reads NIGHTLY_MATRIX (base64-encoded nightly_config.yaml) and TEST_CASES
    (comma-separated tokens from the /nightly comment).     Writes to GITHUB_OUTPUT:
      - dispatch_a2=true|false
      - dispatch_a3=true|false
      - dispatch_a3_560t=true|false
      - dispatch_310p=true|false
      - dispatch_a5=true|false
      - test_cases=<group,model>  (only when a /<model> token matched an accuracy group)
    """
    # Prefer NIGHTLY_MATRIX for backward compatibility; fall back to WEEKLY_MATRIX
    # so the same script can resolve test names from either config family.
    matrix_b64 = os.environ.get("NIGHTLY_MATRIX", "") or os.environ.get("WEEKLY_MATRIX", "")
    a2_names = parse_nightly_matrix(matrix_b64, "a2")
    a3_names = parse_nightly_matrix(matrix_b64, "a3")
    a3_560t_names = parse_nightly_matrix(matrix_b64, "a3-560t")
    _310p_names = parse_nightly_matrix(matrix_b64, "310p")
    a5_names = parse_nightly_matrix(matrix_b64, "a5")

    is_a3_560t = os.environ.get("IS_A3_560T", "") == "true"

    raw = os.environ.get("TEST_CASES", "")
    test_cases = [tc.strip() for tc in raw.split(",") if tc.strip()]

    da2, da3, da3_560t, d310p, da5 = False, False, False, False, False
    transformed = None
    for tc in test_cases:
        if "/" in tc:
            g, m = tc.split("/", 1)
            if g in a2_names:
                da2 = True
                transformed = f"{g},{m}"
            break
        elif tc == "accuracy-group":
            da2 = True
        else:
            if is_a3_560t:
                if tc in a3_560t_names:
                    da3_560t = True
            else:
                if tc in a2_names:
                    da2 = True
                if tc in a3_names:
                    da3 = True
                if tc in _310p_names:
                    d310p = True
                if tc in a5_names:
                    da5 = True

    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        if transformed:
            f.write(f"test_cases={transformed}\n")
        f.write(f"dispatch_a2={str(da2).lower()}\n")
        f.write(f"dispatch_a3={str(da3).lower()}\n")
        f.write(f"dispatch_a3_560t={str(da3_560t).lower()}\n")
        f.write(f"dispatch_310p={str(d310p).lower()}\n")
        f.write(f"dispatch_a5={str(da5).lower()}\n")


def cmd_matrix(_args):
    """Extract matrix sections per MATRIX_OUTPUTS spec.

    Reads MATRIX_FILE (path to nightly_config.yaml) and MATRIX_OUTPUTS
    (JSON object {output_name: "dot.path.in.yaml"}). Writes to GITHUB_OUTPUT:
      - <output_name>=<json array>  (one entry per spec item)

    A trusted base-checkout matrix is validated against the
    .github/actionlint.yaml of its own checkout. A PR-derived matrix
    (MATRIX_FILE under ./pr/) is validated against the trusted base-checkout
    .github/actionlint.yaml instead, and dispatch-box (-0) or CPU/build-pool
    labels are rejected in addition. Runner labels missing from the allowlist
    fail the run; entries with unsafe shell metacharacters are dropped.
    """
    matrix_file = os.environ.get("MATRIX_FILE", "")
    if not matrix_file:
        raise SystemExit("MATRIX_FILE env var is required for --mode=matrix")
    spec = json.loads(os.environ.get("MATRIX_OUTPUTS", "{}"))

    with open(matrix_file) as f:
        matrix = yaml.safe_load(f) or {}

    trusted_file = _resolve_trusted_matrix_file(matrix_file)
    actionlint_path = _find_actionlint_config(trusted_file or matrix_file)
    allowed_runners = _load_actionlint_labels(actionlint_path)
    pr_derived = bool(trusted_file)

    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        for name, path in spec.items():
            node = _walk(matrix, path)
            cfg = node if isinstance(node, list) else []
            cfg = _validate_entries(cfg, allowed_runners, actionlint_path, pr_derived=pr_derived)
            f.write(f"{name}={json.dumps(cfg)}\n")


_MODES = {
    "dispatch": cmd_dispatch,
    "matrix": cmd_matrix,
}


def main():
    parser = argparse.ArgumentParser(
        description="Nightly matrix config helper (used by /nightly dispatcher and A2/A3 workflows).",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(_MODES.keys()),
        default="dispatch",
        help="Operation mode. 'dispatch' resolves /nightly names into A2/A3 dispatch flags "
        "(used by pr_nightly_command.yml). 'matrix' extracts matrix sections per a JSON "
        "spec (used by A2/A3 generate-* jobs). Default: dispatch.",
    )
    args = parser.parse_args()
    _MODES[args.mode](args)


if __name__ == "__main__":
    main()

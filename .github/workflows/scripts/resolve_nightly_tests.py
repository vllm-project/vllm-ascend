import argparse
import base64
import json
import os
import subprocess

try:
    import yaml
except ImportError:
    subprocess.check_call(["pip3", "install", "pyyaml", "-q"])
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


def parse_nightly_matrix(b64_content, soc, *, bisect_only=False):
    """Read base64-encoded matrix YAML and return a set of all `name` strings under `soc`."""
    if not b64_content:
        return set()
    try:
        parsed = yaml.safe_load(base64.b64decode(b64_content).decode())
        names = set()
        soc_block = parsed.get(soc, {})
        if bisect_only:
            for group in ("single_node", "multi_node", "double_node", "multi_card"):
                for case in _walk(soc_block, f"{group}.test_config") or ():
                    if isinstance(case, dict) and case.get("config_file_path") and isinstance(case.get("name"), str):
                        names.add(case["name"])
        elif isinstance(soc_block, dict):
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


def cmd_dispatch(args):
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
    is_a3_560t = os.environ.get("IS_A3_560T", "") == "true"
    raw = os.environ.get("TEST_CASES", "")
    test_cases = [tc.strip() for tc in raw.split(",") if tc.strip()]

    a2_names, a3_names, a3_560t_names, _310p_names, a5_names = (
        parse_nightly_matrix(matrix_b64, soc, bisect_only=args.bisect_only)
        for soc in ("a2", "a3", "a3-560t", "310p", "a5")
    )
    if args.bisect_only:
        supported = a3_560t_names if is_a3_560t else a2_names | a3_names | _310p_names | a5_names
        if not test_cases:
            raise SystemExit("--bisect-only requires named Nightly YAML cases")
        unsupported = sorted(set(test_cases) - supported)
        if unsupported:
            raise SystemExit(f"--bisect-only requires Nightly YAML cases: {', '.join(unsupported)}")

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
    """
    matrix_file = os.environ.get("MATRIX_FILE", "")
    if not matrix_file:
        raise SystemExit("MATRIX_FILE env var is required for --mode=matrix")
    spec = json.loads(os.environ.get("MATRIX_OUTPUTS", "{}"))

    with open(matrix_file) as f:
        matrix = yaml.safe_load(f) or {}

    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        for name, path in spec.items():
            node = _walk(matrix, path)
            cfg = node if isinstance(node, list) else []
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
    parser.add_argument("--bisect-only", action="store_true", help="Resolve named YAML cases for direct bisect.")
    args = parser.parse_args()
    _MODES[args.mode](args)


if __name__ == "__main__":
    main()

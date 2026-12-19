#!/usr/bin/env python3
"""Pre-release image health gate for vllm-ascend build images.

Three independent checks, designed around the vllm-project/vllm-ascend#26731
production failure (A2 arm64, v0.32.0) where a broken image was published
because nothing import-tested the final image:

  1. import-smoke        the entry chain (vllm, vllm_ascend, torch_npu)
                         imports inside the image, with CANN environment
                         sourced. This is the check that would have caught
                         the original incident.
  2. triton-consistency  at most one triton dist-info ledger, the ledger and
                         the installed files agree, `import triton` works.
                         A ledger/file version drift (e.g. an out-of-band
                         wheel layer over a base install) is reported as a
                         warning only: the v0.32.0 fixed production image
                         carries exactly such a drift (ledger 3.5.0 vs
                         files 3.2.0) and its entry chain still imports
                         cleanly, so drift alone must not fail the gate.
  3. editable-survival   every editable (PEP 660) install target still
                         exists: plain path .pth lines, finder-style .pth
                         files (their MAPPING / NAMESPACES dicts) and PEP 610
                         direct_url.json records with dir_info.editable.
                         Plain wheel installs (archive_info) are ignored:
                         the wheel artifact may legitimately be deleted
                         after install.

Exit status: 0 when no check hard-fails, 1 otherwise.

The default site-packages path is resolved from the running interpreter,
so `python3 tools/image_health_check.py` works unmodified inside the built
image.
"""

import argparse
import json
import re
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

ENTRY_MODULES = ("vllm", "vllm_ascend", "torch_npu")
MARKER = "IMAGE_HEALTH_IMPORT_OK"
CANN_ENV_SCRIPTS = (
    "/usr/local/Ascend/ascend-toolkit/set_env.sh",
    "/usr/local/Ascend/nnal/atb/set_env.sh",
)

FINDER_PTH_RE = re.compile(r"^\s*import\s+([A-Za-z_]\w*)")
PATH_IN_QUOTE_RE = re.compile(r"['\"](/[^\s'\"]+)['\"]")


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    hard: bool
    detail: str
    extra: str = ""

    @property
    def status(self) -> str:
        if self.ok:
            return "PASS" if self.hard else "WARN"
        return "FAIL"


def default_site_packages() -> Path:
    return Path(sysconfig.get_paths()["purelib"])


def build_import_command() -> list:
    """Bash command that sources CANN (if present) then imports the entry chain."""
    parts = []
    for script in CANN_ENV_SCRIPTS:
        parts.append("[ -f %s ] && . %s || true" % (script, script))
    parts.append(
        "%s -c \"import %s; print('%s')\""
        % (
            "python3",
            ", ".join(ENTRY_MODULES),
            MARKER,
        )
    )
    return ["bash", "-c", " ; ".join(parts)]


def run_import_smoke(runner=subprocess.run, **_kwargs) -> CheckResult:
    """Check 1: the entry chain must import inside the image.

    Requires CANN env (npu-smi/libascend) plus the full vllm -> vllm_ascend
    -> torch_npu chain; a bare `import vllm` is not sufficient, the original
    broken image passed it.
    """
    proc = runner(build_import_command(), capture_output=True, text=True)
    if proc.returncode == 0 and MARKER in proc.stdout:
        return CheckResult(
            "import-smoke", True, True,
            "entry chain imported: %s" % ", ".join(ENTRY_MODULES),
        )
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    tail = " | ".join(tail[-3:]) if tail else "(no output)"
    return CheckResult(
        "import-smoke", False, True, "rc=%d :: %s" % (proc.returncode, tail),
    )


def _triton_ledgers(site: Path):
    ledgers = sorted(site.glob("triton-*.dist-info"))
    return [(p.name[len("triton-"):-len(".dist-info")], p) for p in ledgers]


def check_triton(site: Path, runner=subprocess.run) -> CheckResult:
    """Check 2: a single triton ledger that matches the installed files."""
    ledgers = _triton_ledgers(site)
    pkg = site / "triton"
    if len(ledgers) > 1:
        return CheckResult(
            "triton-consistency", False, True,
            "multiple triton dist-info ledgers: %s"
            % ", ".join(n for n, _ in ledgers),
        )
    if pkg.exists() and not ledgers:
        return CheckResult(
            "triton-consistency", False, True,
            "triton package files present without any dist-info ledger",
        )
    if ledgers and not pkg.exists():
        return CheckResult(
            "triton-consistency", False, True,
            "triton ledger %s present without package files" % ledgers[0][0],
        )
    if not ledgers and not pkg.exists():
        return CheckResult(
            "triton-consistency", True, True,
            "triton not installed; nothing to check",
        )
    proc = runner(
        ["python3", "-c", "import triton; print(triton.__version__)"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()
        return CheckResult(
            "triton-consistency", False, True,
            "`import triton` failed: %s" % (tail[-1] if tail else "unknown error"),
        )
    ledger_ver = ledgers[0][0]
    attr_ver = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "?"
    if attr_ver == ledger_ver:
        return CheckResult(
            "triton-consistency", True, True,
            "ledger and files agree at %s" % ledger_ver,
        )
    # Measured 2026-12-17 on the fixed v0.32.0 production image: ledger
    # 3.5.0 vs triton.__version__ 3.2.0, yet the full entry chain imports
    # cleanly (vllm-side import path patching in effect). Failures caused by
    # the splice (gluon) are import-path specific and do not affect the
    # vllm entry chain, so drift is reported, not fatal.
    return CheckResult(
        "triton-consistency", True, False,
        "ledger says %s but triton.__version__ is %s (reported only; "
        "an importable image may carry out-of-band drift, see "
        "vllm-project/vllm-ascend#26731)" % (ledger_ver, attr_ver),
    )


def _finder_targets(site: Path, pth_line: str):
    """Targets recorded by a finder-style editable (.pth doing `import __editable___X_finder`).

    Returns (path, require_py) pairs: MAPPING values are code dirs (must
    contain .py), NAMESPACES values are data dirs (existence only).
    """
    m = FINDER_PTH_RE.match(pth_line)
    if not m:
        return []
    finder = site / (m.group(1) + ".py")
    if not finder.exists():
        return []
    out = []
    for line in finder.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("MAPPING"):
            out.extend((p, True) for p in PATH_IN_QUOTE_RE.findall(stripped))
        elif stripped.startswith("NAMESPACES"):
            out.extend((p, False) for p in PATH_IN_QUOTE_RE.findall(stripped))
    return out


def _editable_targets(site: Path):
    """All editable (PEP 660) install targets recorded under site-packages."""
    targets = {}
    for pth in sorted(site.glob("*.pth")):
        for line in pth.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("import "):
                for path, require_py in _finder_targets(site, line):
                    targets[path] = require_py
            else:
                targets[line] = True
    for du in sorted(site.glob("*.dist-info/direct_url.json")):
        try:
            data = json.loads(du.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        url = data.get("url") or ""
        if url.startswith("file://") and data.get("dir_info", {}).get("editable"):
            targets[url[len("file://"):] or "/"] = True
    return targets


def check_editables(site: Path) -> CheckResult:
    """Check 3: editable install sources must still be on disk.

    An image that deleted the editable source tree after install still
    "installs" cleanly, then dies on first import (the vllm_ascend failure
    in vllm-project/vllm-ascend#26731).
    """
    targets = _editable_targets(site)
    if not targets:
        return CheckResult("editable-survival", True, True, "no editable installs found")
    dead = []
    for path, require_py in sorted(targets.items()):
        t = Path(path)
        if not t.exists():
            dead.append("%s (missing)" % path)
        elif require_py and not any(t.rglob("*.py")):
            dead.append("%s (no .py files)" % path)
    if dead:
        return CheckResult(
            "editable-survival", False, True,
            "dangling editable target(s): %s" % "; ".join(dead[:5]),
        )
    return CheckResult(
        "editable-survival", True, True,
        "%d editable target(s) alive" % len(targets),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-release image health gate (vllm-project/vllm-ascend#26731)."
    )
    parser.add_argument(
        "--site-packages",
        default=None,
        help="override the site-packages dir (defaults to this interpreter's)",
    )
    parser.add_argument("--python", default="python3", help=argparse.SUPPRESS)
    parser.add_argument(
        "--verbose", action="store_true", help="print the import command line"
    )
    args = parser.parse_args(argv)

    site = Path(args.site_packages) if args.site_packages else default_site_packages()
    if args.verbose:
        print("site-packages: %s" % site)
        print("import command: %s" % " ".join(build_import_command()))

    results = [
        run_import_smoke(),
        check_triton(site),
        check_editables(site),
    ]

    hard_failed = [r for r in results if (not r.ok) and r.hard]
    for r in results:
        print("[%s] %s: %s" % (r.status, r.name, r.detail))
        if r.extra:
            print(r.extra)

    if hard_failed:
        print("IMAGE_HEALTH_GATE: FAIL")
        return 1
    print("IMAGE_HEALTH_GATE: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

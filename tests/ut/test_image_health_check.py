"""Unit tests for tools/image_health_check.py.

Fixture-based: fake site-packages trees are built in tmpdir and every
subprocess call is injected, so the suite needs no NPU, no network and
no vllm/triton install. Run with:

    python3 -m pytest tests/ut/test_image_health_check.py -v
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "image_health_check.py"


def _load():
    spec = importlib.util.spec_from_file_location("image_health_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["image_health_check"] = mod
    spec.loader.exec_module(mod)
    return mod


ihc = _load()


def _triton_runner(version="3.5.0", vrc=0, backend_rc=0, backend_err=""):
    def runner(cmd, **kwargs):
        if cmd[0] == "bash":
            stdout = ihc.BACKEND_MARKER + "\n" if backend_rc == 0 else ""
            return subprocess.CompletedProcess(cmd, backend_rc, stdout=stdout, stderr=backend_err)
        if version is None:
            return subprocess.CompletedProcess(cmd, vrc, stdout="", stderr=backend_err or "import failed")
        return subprocess.CompletedProcess(cmd, vrc, stdout=version + "\n", stderr="")

    return runner


def _sitepackages(tmp_path, ledgers=(), pkg_version=None):
    sp = tmp_path / "site-packages"
    sp.mkdir()
    for name in ledgers:
        ledger = sp / name
        ledger.mkdir()
        (ledger / "METADATA").write_text("Name: triton\n")
    if pkg_version is not None:
        pkg = sp / "triton"
        pkg.mkdir()
        (pkg / "__init__.py").write_text('__version__ = "%s"\n' % pkg_version)
    return sp


def _add_ascend_ledger(sp, record_lines=()):
    ledger = sp / "triton_ascend-3.2.2.dist-info"
    ledger.mkdir()
    (ledger / "METADATA").write_text("Name: triton-ascend\n")
    if record_lines:
        (ledger / "RECORD").write_text("\n".join(record_lines) + "\n")


def _finder_editable(sp, target):
    """PEP 660 finder-style editable: pth does `import __editable___X_finder`."""
    mod = "__editable___demo_1_0_finder"
    (sp / ("__editable__.demo-1.0.pth")).write_text(
        "import %s; %s.install()\n" % (mod, mod)
    )
    (sp / (mod + ".py")).write_text(
        "MAPPING: dict[str, str] = {'demo': '%s'}\n" % target
    )


# ---- check 2: triton consistency -------------------------------------------


def test_triton_consistent_passes(tmp_path):
    # Fixture A: self-consistent (ledger 3.5.0, files 3.5.0, single ledger)
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), "3.5.0")
    r = ihc.check_triton(sp, runner=_triton_runner("3.5.0"))
    assert r.ok and r.hard
    assert r.status == "PASS"
    assert "agree at 3.5.0" in r.detail


def test_triton_splice_is_reported_not_fatal(tmp_path):
    # Fixture B: spliced (ledger 3.5.0, files 3.2.0). Measured 2026-12-17:
    # the production-fixed image carries exactly this drift and still
    # imports cleanly, so the gate reports the drift instead of failing.
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), "3.2.0")
    r = ihc.check_triton(sp, runner=_triton_runner("3.2.0"))
    assert r.ok and not r.hard
    assert r.status == "WARN"
    assert "3.5.0" in r.detail and "3.2.0" in r.detail


def test_triton_multiple_ledgers_fail(tmp_path):
    sp = _sitepackages(
        tmp_path, ("triton-3.2.0.dist-info", "triton-3.5.0.dist-info"), "3.2.0"
    )
    r = ihc.check_triton(sp, runner=_triton_runner("3.2.0"))
    assert not r.ok and r.hard
    assert "multiple" in r.detail


def test_triton_pkg_without_ledger_fails(tmp_path):
    sp = _sitepackages(tmp_path, (), "3.2.0")
    r = ihc.check_triton(sp, runner=_triton_runner("3.2.0"))
    assert not r.ok and r.hard
    assert "without any dist-info ledger" in r.detail


def test_triton_ledger_without_pkg_fails(tmp_path):
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), None)
    r = ihc.check_triton(sp, runner=_triton_runner("3.5.0"))
    assert not r.ok and r.hard
    assert "without package files" in r.detail


def test_triton_import_failure_fails(tmp_path):
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), "3.5.0")
    r = ihc.check_triton(sp, runner=_triton_runner(None, vrc=1))
    assert not r.ok and r.hard
    assert "`import triton` failed" in r.detail


def test_triton_absent_is_neutral(tmp_path):
    sp = _sitepackages(tmp_path)
    r = ihc.check_triton(sp, runner=_triton_runner("3.5.0"))
    assert r.ok and r.hard
    assert "not installed" in r.detail


def test_triton_ascend_backend_failure_fails(tmp_path):
    # The image declares the Ascend backend (triton_ascend ledger present);
    # the backend import must then work.
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), "3.5.0")
    _add_ascend_ledger(sp)
    r = ihc.check_triton(sp, runner=_triton_runner("3.5.0", backend_rc=1,
                                                  backend_err="ImportError: no ascend"))
    assert not r.ok and r.hard
    assert "triton.backends.ascend" in r.detail


def test_triton_ascend_backend_pass(tmp_path):
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), "3.5.0")
    _add_ascend_ledger(sp)
    r = ihc.check_triton(sp, runner=_triton_runner("3.5.0"))
    assert r.ok and r.hard
    assert "ascend backend imports" in r.detail


def test_triton_record_overlap_reported(tmp_path):
    # Both distributions claim the same triton/ files: reported, not fatal
    # (the fixed production image carries exactly this overlap).
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), "3.5.0")
    (sp / "triton-3.5.0.dist-info" / "RECORD").write_text(
        "triton/__init__.py,,\ntriton/core.py,,\n")
    _add_ascend_ledger(sp, record_lines=("triton/__init__.py,,", "triton_ascend/__init__.py,,"))
    r = ihc.check_triton(sp, runner=_triton_runner("3.5.0"))
    assert r.ok and r.hard
    assert "claimed by both" in r.detail
    assert "1 triton/ file(s)" in r.detail


# ---- check 3: editable survival --------------------------------------------


def test_editables_dangling_missing_fails(tmp_path):
    sp = _sitepackages(tmp_path)
    (sp / "__editable__.demo-1.0.pth").write_text("/nonexistent/demo-src\n")
    r = ihc.check_editables(sp)
    assert not r.ok and r.hard
    assert "(missing)" in r.detail


def test_editables_empty_dir_fails(tmp_path):
    sp = _sitepackages(tmp_path)
    target = tmp_path / "empty-src"
    target.mkdir()
    (sp / "__editable__.demo-1.0.pth").write_text(str(target) + "\n")
    r = ihc.check_editables(sp)
    assert not r.ok and r.hard
    assert "(no .py files)" in r.detail


def test_editables_relative_pth_resolves_against_site(tmp_path):
    # Relative .pth entries are relative to site-packages, not the CWD.
    sp = _sitepackages(tmp_path)
    src = sp / "demo-src"
    src.mkdir()
    (src / "demo.py").write_text("X = 1\n")
    (sp / "__editable__.demo-1.0.pth").write_text("demo-src\n")
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "1 editable target(s) alive" in r.detail


def test_editables_finder_alive_passes(tmp_path):
    # The vllm/vllm_ascend editables in the real images are finder-style.
    sp = _sitepackages(tmp_path)
    src = tmp_path / "demo-src"
    src.mkdir()
    (src / "demo.py").write_text("X = 1\n")
    _finder_editable(sp, str(src))
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "1 editable target(s) alive" in r.detail


def test_editables_finder_missing_fails(tmp_path):
    sp = _sitepackages(tmp_path)
    _finder_editable(sp, str(tmp_path / "src"))
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "demo.py").write_text("X = 1\n")
    (sp / "__editable___demo_1_0_finder.py").unlink()
    r = ihc.check_editables(sp)
    assert not r.ok and r.hard
    assert "(finder module missing)" in r.detail


def test_editables_wheel_install_ignored(tmp_path):
    # Plain wheel install (archive_info, no dir_info): the wheel artifact is
    # deleted after install by design and must not be flagged.
    sp = _sitepackages(tmp_path)
    di = sp / "pkg-2.0.dist-info"
    di.mkdir()
    (di / "direct_url.json").write_text(
        '{"url": "file:///tmp/pkg-2.0-py3-none-any.whl", '
        '"archive_info": {"hash": "sha256=abc"}}\n'
    )
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "no editable installs found" in r.detail


def test_editables_single_file_module_alive(tmp_path):
    sp = _sitepackages(tmp_path)
    mod = tmp_path / "solo.py"
    mod.write_text("X = 1\n")
    (sp / "__editable__.demo-1.0.pth").write_text(str(mod) + "\n")
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "1 editable target(s) alive" in r.detail


def test_editables_single_file_non_py_fails(tmp_path):
    sp = _sitepackages(tmp_path)
    mod = tmp_path / "solo.txt"
    mod.write_text("not python\n")
    (sp / "__editable__.demo-1.0.pth").write_text(str(mod) + "\n")
    r = ihc.check_editables(sp)
    assert not r.ok and r.hard
    assert "(not a .py file)" in r.detail


def test_editables_alive_passes(tmp_path):
    sp = _sitepackages(tmp_path)
    t1 = tmp_path / "src1"
    t1.mkdir()
    (t1 / "a.py").write_text("X = 1\n")
    (sp / "__editable__.demo-1.0.pth").write_text(str(t1) + "\n")
    t2 = tmp_path / "sp ace"
    t2.mkdir()
    (t2 / "b.py").write_text("Y = 2\n")
    di = sp / "other-2.0.dist-info"
    di.mkdir()
    (di / "direct_url.json").write_text(
        '{"url": "file://%s", "dir_info": {"editable": true}}\n'
        % str(t2).replace(" ", "%20")
    )
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "2 editable target(s) alive" in r.detail


def test_editables_none_passes(tmp_path):
    sp = _sitepackages(tmp_path)
    r = ihc.check_editables(sp)
    assert r.ok and r.hard
    assert "no editable installs found" in r.detail


# ---- check 1: import smoke ---------------------------------------------------


def test_import_command_shape():
    cmd = ihc.build_import_command()
    assert cmd[0] == "bash"
    body = cmd[2]
    for module in ihc.ENTRY_MODULES:
        assert module in body
    assert ihc.MARKER in body
    assert "set_env.sh" in body


def test_import_smoke_passes():
    def runner(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=ihc.MARKER + "\n", stderr="")

    r = ihc.run_import_smoke(runner=runner)
    assert r.ok and r.hard
    assert r.status == "PASS"


def test_import_smoke_fails_with_tail():
    def runner(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="",
            stderr="ModuleNotFoundError: No module named 'vllm_ascend'\n",
        )

    r = ihc.run_import_smoke(runner=runner)
    assert not r.ok and r.hard
    assert "rc=1" in r.detail
    assert "vllm_ascend" in r.detail


# ---- main(): exit code + report text ----------------------------------------


def test_main_green_exit0(tmp_path, monkeypatch, capsys):
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), "3.5.0")
    t = tmp_path / "src"
    t.mkdir()
    (t / "a.py").write_text("X = 1\n")
    (sp / "__editable__.demo-1.0.pth").write_text(str(t) + "\n")
    monkeypatch.setattr(ihc, "run_import_smoke",
                       lambda **kw: ihc.CheckResult("import-smoke", True, True, "ok"))
    monkeypatch.setattr(ihc, "check_triton",
                       lambda sp_, **kw: ihc.CheckResult("triton-consistency", True, True, "ok"))
    rc = ihc.main(["--site-packages", str(sp)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "IMAGE_HEALTH_GATE: PASS" in out
    assert "[PASS] editable-survival" in out


def test_main_red_exit1(tmp_path, monkeypatch, capsys):
    sp = _sitepackages(tmp_path, ("triton-3.5.0.dist-info",), "3.5.0")
    (sp / "__editable__.demo-1.0.pth").write_text("/nonexistent/demo-src\n")
    monkeypatch.setattr(ihc, "run_import_smoke",
                       lambda **kw: ihc.CheckResult("import-smoke", True, True, "ok"))
    monkeypatch.setattr(ihc, "check_triton",
                       lambda sp_, **kw: ihc.CheckResult("triton-consistency", True, True, "ok"))
    rc = ihc.main(["--site-packages", str(sp)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "IMAGE_HEALTH_GATE: FAIL" in out
    assert "[FAIL] editable-survival" in out


def test_main_missing_site_fails(tmp_path, capsys):
    rc = ihc.main(["--site-packages", str(tmp_path / "does-not-exist")])
    out = capsys.readouterr().out
    assert rc == 1
    assert "does not exist" in out
    assert "IMAGE_HEALTH_GATE: FAIL" in out

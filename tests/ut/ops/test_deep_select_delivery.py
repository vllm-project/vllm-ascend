# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the DeepSelect build helper and portability patch."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load_build_module():
    path = ROOT / "tools/deep_select/build.py"
    spec = importlib.util.spec_from_file_location("deep_select_build", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_source(tmp_path, setup_text='x = "aarch64-linux"\n', api_text="std::format\n"):
    source = tmp_path / "source"
    source.mkdir()
    (source / "setup.py").write_text(setup_text)
    (source / "LICENSE").write_text("license\n")
    (source / "csrc").mkdir()
    (source / "csrc" / "api.cpp").write_text(api_text)
    return source


def test_build_env_defaults(monkeypatch):
    module = load_build_module()
    monkeypatch.delenv("DEEP_SELECT_BUILD_TARGET_PLATFORM", raising=False)
    monkeypatch.delenv("ASCEND_NPU_ARCH", raising=False)
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    env = module._build_env()
    assert env["DEEP_SELECT_BUILD_TARGET_PLATFORM"] == "ASCEND"
    assert env["ASCEND_NPU_ARCH"] == "dav-3510"
    assert env["ASCEND_HOME_PATH"] == "/usr/local/Ascend/ascend-toolkit/latest"


def test_copy_source_skips_git(tmp_path):
    module = load_build_module()
    source = make_source(tmp_path)
    (source / ".git").mkdir()
    (source / ".git" / "HEAD").write_text("ref")
    destination = tmp_path / "copy"
    module._copy_source(source, destination)
    assert (destination / "setup.py").is_file()
    assert not (destination / ".git").exists()


def test_copy_source_reports_missing_source(tmp_path):
    module = load_build_module()
    with pytest.raises(RuntimeError, match="source directory not found"):
        module._copy_source(tmp_path / "missing", tmp_path / "copy")


def test_validate_source_reports_missing_setup(tmp_path):
    module = load_build_module()
    source = tmp_path / "source"
    source.mkdir()
    (source / "LICENSE").write_text("license\n")
    with pytest.raises(RuntimeError, match="setup.py"):
        module._validate_source(source)


def test_copy_source_rejects_recursive_copy(tmp_path):
    module = load_build_module()
    source = make_source(tmp_path)
    with pytest.raises(RuntimeError, match="own source tree"):
        module._copy_source(source, source / "build")


def test_apply_patch_skips_portable_source(tmp_path):
    module = load_build_module()
    source = make_source(
        tmp_path,
        setup_text='import platform\nx = f"{platform.machine()}-linux"\n',
        api_text="# already portable\n",
    )
    module._apply_patch(source)
    assert "platform.machine()" in (source / "setup.py").read_text()


def test_apply_patch_applies_to_copy(tmp_path, monkeypatch):
    module = load_build_module()
    source = make_source(tmp_path)
    patch_file = tmp_path / "fixture.patch"
    patch_file.write_text(
        "diff --git a/setup.py b/setup.py\n"
        "--- a/setup.py\n"
        "+++ b/setup.py\n"
        "@@ -1,1 +1,2 @@\n"
        ' x = "aarch64-linux"\n'
        "+patched = True\n"
    )
    monkeypatch.setattr(module, "_PATCH", patch_file)
    module._apply_patch(source)
    assert "patched = True" in (source / "setup.py").read_text()


def test_apply_patch_reports_missing_patch(tmp_path, monkeypatch):
    module = load_build_module()
    source = make_source(tmp_path)
    monkeypatch.setattr(module, "_PATCH", tmp_path / "missing.patch")
    with pytest.raises(RuntimeError, match="not found"):
        module._apply_patch(source)


def test_apply_patch_works_inside_git_repo(tmp_path, monkeypatch):
    module = load_build_module()
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    source = make_source(repo)
    patch_file = tmp_path / "fixture.patch"
    patch_file.write_text(
        "diff --git a/setup.py b/setup.py\n"
        "--- a/setup.py\n"
        "+++ b/setup.py\n"
        "@@ -1,1 +1,2 @@\n"
        ' x = "aarch64-linux"\n'
        "+patched = True\n"
    )
    monkeypatch.setattr(module, "_PATCH", patch_file)
    module._apply_patch(source)
    assert "patched = True" in (source / "setup.py").read_text()


def test_apply_patch_requires_git(tmp_path, monkeypatch):
    module = load_build_module()
    source = make_source(tmp_path)
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="git"):
        module._apply_patch(source)


def test_apply_patch_reports_context_drift(tmp_path, monkeypatch):
    module = load_build_module()
    source = make_source(tmp_path)
    patch_file = tmp_path / "bad.patch"
    patch_file.write_text(
        "diff --git a/setup.py b/setup.py\n"
        "--- a/setup.py\n"
        "+++ b/setup.py\n"
        "@@ -1,1 +1,2 @@\n"
        " this context does not match\n"
        "+patched = True\n"
    )
    monkeypatch.setattr(module, "_PATCH", patch_file)
    with pytest.raises(RuntimeError, match="could not be applied"):
        module._apply_patch(source)


def test_portability_patch_targets_both_files():
    text = (ROOT / "tools/deep_select/0001-portability.patch").read_text()
    assert "setup.py" in text
    assert "csrc/api.cpp" in text
    assert "std::format" in text


def test_ensure_ascend_toolkit_returns_home(tmp_path):
    module = load_build_module()
    cann = tmp_path / "cann"
    cann.mkdir()
    assert module._ensure_ascend_toolkit({"ASCEND_HOME_PATH": str(cann)}) == cann


def test_ensure_ascend_toolkit_reports_missing(tmp_path):
    module = load_build_module()
    with pytest.raises(RuntimeError, match="Ascend toolkit not found"):
        module._ensure_ascend_toolkit({"ASCEND_HOME_PATH": str(tmp_path / "missing")})


def test_ensure_bisheng_accepts_path_lookup(monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/bisheng")
    env = {"PATH": "/usr/bin"}
    module._ensure_bisheng(env, Path("/nonexistent"))
    assert env["PATH"] == "/usr/bin"


def test_ensure_bisheng_adds_cann_compiler(tmp_path, monkeypatch):
    module = load_build_module()
    candidate = tmp_path / "compiler" / "bin" / "bisheng"
    candidate.parent.mkdir(parents=True)
    candidate.touch()
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    env = {"PATH": "/usr/bin"}
    module._ensure_bisheng(env, tmp_path)
    assert env["PATH"] == f"{candidate.parent}:/usr/bin"


def test_ensure_bisheng_reports_missing(tmp_path, monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="bisheng"):
        module._ensure_bisheng({"PATH": "/usr/bin"}, tmp_path)


def test_ensure_build_modules_reports_missing(monkeypatch):
    module = load_build_module()

    def fake_find_spec(name):
        return None if name == "torch_npu" else object()

    monkeypatch.setattr(module.importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(RuntimeError, match="torch_npu.*no-build-isolation"):
        module._ensure_build_modules()


def test_run_setup_build_wraps_failure(tmp_path, monkeypatch):
    module = load_build_module()

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(module.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="exit code 1.*Command"):
        module._run_setup_build(tmp_path / "source", tmp_path / "build", tmp_path / "python", {})


def test_verify_build_reports_missing_package(tmp_path):
    module = load_build_module()
    with pytest.raises(RuntimeError, match="no Python package"):
        module._verify_build(tmp_path / "python")


def test_verify_build_reports_missing_extension(tmp_path):
    module = load_build_module()
    package = tmp_path / "python" / "deep_select"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    with pytest.raises(RuntimeError, match="deep_select_npu"):
        module._verify_build(tmp_path / "python")


def test_verify_build_returns_extension(tmp_path):
    module = load_build_module()
    package = tmp_path / "python" / "deep_select"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    extension = package / "deep_select_npu.cpython-312-x86_64-linux-gnu.so"
    extension.touch()
    assert module._verify_build(tmp_path / "python") == extension


def test_main_requires_two_arguments():
    module = load_build_module()
    assert module.main([]) == 2

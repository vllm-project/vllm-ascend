# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the DeepSelect build helper."""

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


def make_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "setup.py").write_text("x = 1\n")
    (source / "LICENSE").write_text("license\n")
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


def test_ensure_format_support_accepts_bisheng_default(monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module, "_bisheng_supports_format", lambda env, extra_flags=(): True)
    env = {"CXXFLAGS": "-O2"}
    module._ensure_format_support(env)
    assert env["CXXFLAGS"] == "-O2"


def test_ensure_format_support_uses_gcc_toolchain(tmp_path, monkeypatch):
    module = load_build_module()
    toolchain = tmp_path / "gcc-14"
    monkeypatch.setattr(module, "_bisheng_supports_format", lambda env, extra_flags=(): bool(extra_flags))
    monkeypatch.setattr(module, "_gcc_toolchain_roots", lambda env: [toolchain])
    env = {"CXXFLAGS": "-O2", "LDFLAGS": "-Wl,-x"}
    module._ensure_format_support(env)
    flag = f"--gcc-toolchain={toolchain}"
    assert env["CXXFLAGS"] == f"-O2 {flag}"
    assert env["LDFLAGS"] == f"-Wl,-x {flag}"


def test_ensure_format_support_reports_missing(monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module, "_bisheng_supports_format", lambda env, extra_flags=(): False)
    monkeypatch.setattr(module, "_gcc_toolchain_roots", lambda env: [])
    with pytest.raises(RuntimeError, match="GCC 13\\+"):
        module._ensure_format_support({})


def test_install_build_deps_script_targets_format_toolchain():
    text = (ROOT / "tools/deep_select/install_build_deps.sh").read_text()
    assert "g++-13" in text
    assert "gcc-toolset-14" in text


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

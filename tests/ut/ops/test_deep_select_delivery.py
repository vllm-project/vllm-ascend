# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the DeepSelect custom host/device builder."""

import importlib.util
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
    (source / "LICENSE").write_text("license\n")
    package = source / "deep_select"
    package.mkdir()
    for name in ("__init__.py", "__version__.py", "interface.py"):
        (package / name).write_text("")
    (source / "csrc").mkdir()
    (source / "csrc" / "api.cpp").write_text("// host\n")
    bf16 = source / "csrc" / "ascend_kernels" / "bf16"
    fp32 = source / "csrc" / "ascend_kernels" / "fp32"
    bf16.mkdir(parents=True)
    fp32.mkdir(parents=True)
    (bf16 / "kernel.asc").write_text("// bf16\n")
    (fp32 / "kernel.asc").write_text("// fp32\n")
    return source


def test_build_env_defaults(monkeypatch):
    module = load_build_module()
    monkeypatch.delenv("ASCEND_NPU_ARCH", raising=False)
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    env = module._build_env()
    assert env["ASCEND_NPU_ARCH"] == "dav-3510"
    assert env["ASCEND_HOME_PATH"] == "/usr/local/Ascend/ascend-toolkit/latest"


def test_validate_source_accepts_complete_tree(tmp_path):
    module = load_build_module()
    module._validate_source(make_source(tmp_path))


def test_validate_source_reports_missing_host(tmp_path):
    module = load_build_module()
    source = make_source(tmp_path)
    (source / "csrc" / "api.cpp").unlink()
    with pytest.raises(RuntimeError, match="csrc/api.cpp"):
        module._validate_source(source)


def test_validate_source_reports_missing_package_file(tmp_path):
    module = load_build_module()
    source = make_source(tmp_path)
    (source / "deep_select" / "interface.py").unlink()
    with pytest.raises(RuntimeError, match="interface.py"):
        module._validate_source(source)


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
    monkeypatch.setattr(module.shutil, "which", lambda name, path=None: "/usr/bin/bisheng")
    env = {"PATH": "/usr/bin"}
    module._ensure_bisheng(env, Path("/nonexistent"))
    assert env["PATH"] == "/usr/bin"


def test_ensure_bisheng_adds_cann_bin(tmp_path, monkeypatch):
    module = load_build_module()
    candidate = tmp_path / "bin" / "bisheng"
    candidate.parent.mkdir(parents=True)
    candidate.touch()
    monkeypatch.setattr(module.shutil, "which", lambda name, path=None: None)
    env = {"PATH": "/usr/bin"}
    module._ensure_bisheng(env, tmp_path)
    assert env["PATH"] == f"{candidate.parent}:/usr/bin"


def test_ensure_bisheng_reports_missing(tmp_path, monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module.shutil, "which", lambda name, path=None: None)
    with pytest.raises(RuntimeError, match="bisheng"):
        module._ensure_bisheng({"PATH": "/usr/bin"}, tmp_path)


def test_ensure_build_modules_reports_missing(monkeypatch):
    module = load_build_module()

    def fake_find_spec(name):
        return None if name == "torch_npu" else object()

    monkeypatch.setattr(module.importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(RuntimeError, match="torch_npu.*no-build-isolation"):
        module._ensure_build_modules()


def test_host_compiler_prefers_gcc14(monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module.shutil, "which", lambda name, path=None: f"/usr/bin/{name}")
    monkeypatch.setattr(module, "_compiler_supports_format", lambda compiler, env: True)
    assert module._host_compiler({"PATH": "/usr/bin"}) == "/usr/bin/g++-14"


def test_host_compiler_skips_unsupported(monkeypatch):
    module = load_build_module()

    def which(name, path=None):
        return f"/usr/bin/{name}" if name in ("g++-14", "g++-13") else None

    monkeypatch.setattr(module.shutil, "which", which)
    monkeypatch.setattr(
        module,
        "_compiler_supports_format",
        lambda compiler, env: compiler.endswith("g++-13"),
    )
    assert module._host_compiler({"PATH": "/usr/bin"}) == "/usr/bin/g++-13"


def test_install_build_deps_script_targets_host_gcc():
    text = (ROOT / "tools/deep_select/install_build_deps.sh").read_text()
    assert "g++-13" in text
    assert "gcc-toolset-14" in text


def test_host_compiler_reports_missing(monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module.shutil, "which", lambda name, path=None: "/usr/bin/g++")
    monkeypatch.setattr(module, "_compiler_supports_format", lambda compiler, env: False)
    with pytest.raises(RuntimeError, match="g\\+\\+-13"):
        module._host_compiler({"PATH": "/usr/bin"})


def test_include_dirs_contains_torch_cann_and_package_paths(tmp_path, monkeypatch):
    module = load_build_module()
    source = make_source(tmp_path)
    cann = tmp_path / "cann"
    torch_npu = tmp_path / "torch_npu"
    monkeypatch.setattr(module, "_torch_include_paths", lambda: ["/torch/include"])
    dirs = module._include_dirs(source, cann, torch_npu)
    assert source / "csrc" in dirs
    assert source / "csrc" / "3rdparty" / "kerutils" / "include" in dirs
    assert Path("/torch/include") in dirs
    assert torch_npu / "include" in dirs
    assert cann / "include" in dirs
    assert cann / f"{platform.machine()}-linux" / "asc" / "include" in dirs


def test_host_flags_mark_extension_and_abi(monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module, "_cxx11_abi", lambda: 1)
    flags = module._host_flags(["-isystem", "/include"])
    assert "-DTORCH_EXTENSION_NAME=deep_select_npu" in flags
    assert "-DTORCH_API_INCLUDE_EXTENSION_H" in flags
    assert "-DDEEP_SELECT_IS_BUILD_ON_ASCEND" in flags
    assert "-D_GLIBCXX_USE_CXX11_ABI=1" in flags


def test_device_flags_disable_concepts(monkeypatch):
    module = load_build_module()
    monkeypatch.setattr(module, "_cxx11_abi", lambda: 1)
    flags = module._device_flags({"ASCEND_NPU_ARCH": "dav-3510"}, [])
    assert "--npu-arch=dav-3510" in flags
    assert "-U__cpp_concepts" in flags
    assert "-U__cpp_lib_concepts" in flags
    assert "-DDEEP_SELECT_IS_BUILD_ON_ASCEND" in flags


def test_link_flags_include_ascend_runtime_and_torch_libs(tmp_path):
    module = load_build_module()
    flags = module._link_flags(tmp_path / "cann", tmp_path / "torch", tmp_path / "torch_npu")
    assert any(flag.endswith("libascendc_runtime.a") for flag in flags)
    assert "-ltorch_npu" in flags
    assert "-lascendcl" in flags
    assert "-ltorch_python" in flags


def test_compile_one_builds_command(tmp_path, monkeypatch):
    module = load_build_module()
    run = Mock()
    monkeypatch.setattr(module, "_run", run)
    source = tmp_path / "source.cpp"
    output = tmp_path / "obj" / "source.o"
    module._compile_one("g++-13", ["-O2"], source, output, tmp_path, {})
    command = run.call_args.args[0]
    assert command[:2] == ["g++-13", "-O2"]
    assert "-c" in command and str(source) in command
    assert "-o" in command and str(output) in command
    assert output.parent.is_dir()


def test_run_wraps_failure(tmp_path, monkeypatch):
    module = load_build_module()

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(module.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="exit code 1"):
        module._run(["false"], tmp_path, {})


def test_stage_package_copies_python_and_license(tmp_path):
    module = load_build_module()
    source = make_source(tmp_path)
    package = module._stage_package(source, tmp_path / "build")
    for name in ("__init__.py", "__version__.py", "interface.py", "LICENSE"):
        assert (package / name).is_file()


def test_extension_filename_is_importable_suffix():
    module = load_build_module()
    name = module._extension_filename()
    assert name.startswith("deep_select_npu")
    assert name.endswith(".so")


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


def test_build_compiles_host_and_device_then_links(tmp_path, monkeypatch):
    module = load_build_module()
    source = make_source(tmp_path)
    build_dir = tmp_path / "build"
    torch_home = tmp_path / "torch"
    torch_npu_home = tmp_path / "torch_npu"
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__file__=str(torch_home / "__init__.py")))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__file__=str(torch_npu_home / "__init__.py")))
    monkeypatch.setattr(module, "_validate_source", lambda _: None)
    monkeypatch.setattr(module, "_build_env", lambda: {"ASCEND_NPU_ARCH": "dav-3510"})
    monkeypatch.setattr(module, "_ensure_ascend_toolkit", lambda env: tmp_path / "cann")
    monkeypatch.setattr(module, "_ensure_bisheng", lambda env, cann: None)
    monkeypatch.setattr(module, "_host_compiler", lambda env: "g++-13")
    monkeypatch.setattr(module, "_ensure_build_modules", lambda: None)
    monkeypatch.setattr(module, "_include_dirs", lambda *args: [])
    monkeypatch.setattr(module, "_host_flags", lambda include_flags: [])
    monkeypatch.setattr(module, "_device_flags", lambda env, include_flags: [])
    monkeypatch.setattr(module, "_link_flags", lambda *args: [])
    monkeypatch.setattr(module, "_extension_filename", lambda: "deep_select_npu.so")
    monkeypatch.setattr(module.shutil, "which", lambda name, path=None: "/usr/bin/bisheng")
    compile_one = Mock()
    run = Mock()
    monkeypatch.setattr(module, "_compile_one", compile_one)
    monkeypatch.setattr(module, "_run", run)
    extension = build_dir / "python" / "deep_select" / "deep_select_npu.so"
    monkeypatch.setattr(module, "_verify_build", lambda python_dir: extension)

    module.build(source, build_dir)

    assert compile_one.call_count == 3
    assert run.call_count == 1
    link_command = run.call_args.args[0]
    assert link_command[0] == "g++-13"
    assert str(extension) in link_command


def test_main_requires_two_arguments():
    module = load_build_module()
    assert module.main([]) == 2

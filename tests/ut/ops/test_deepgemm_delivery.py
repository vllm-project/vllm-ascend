# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for native-package selection and the build toolchain."""

import importlib.util
import os
import subprocess
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from shlex import split
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def loader(tmp_path, monkeypatch):
    module = load_file("test_loader", ROOT / "vllm_ascend/third_party/deepgemm.py")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=SimpleNamespace(VLLM_CACHE_ROOT=str(tmp_path))))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "deep_gemm", raising=False)
    monkeypatch.delenv("DG_JIT_CACHE_DIR", raising=False)
    monkeypatch.delenv("DJ_JIT_CACHE_DIR", raising=False)
    return module


def npu_module():
    return SimpleNamespace(
        get_npu_arch=lambda: 950,
        fp8_fp4_mega_moe=lambda: None,
        transform_weights_for_mega_moe=lambda: None,
        SymmBuffer=lambda base=None: None,
        __version__="test",
        __file__="test-npu.so",
    )


@pytest.mark.parametrize(
    "has_vendor,has_tilelang,expected",
    [(False, True, False), (True, False, False), (True, True, True)],
)
def test_runtime_availability_checks_specs_without_importing(loader, has_vendor, has_tilelang, expected):
    packages = {loader._BUNDLED: has_vendor, "tilelang": has_tilelang}
    with (
        patch.object(
            loader.importlib.util, "find_spec", side_effect=lambda name: object() if packages[name] else None
        ) as find_spec,
        patch.object(loader.importlib, "import_module") as imported,
    ):
        assert loader.has_bundled_deepgemm() is expected
    imported.assert_not_called()
    assert [call.args[0] for call in find_spec.call_args_list] == (
        [loader._BUNDLED, "tilelang"] if has_vendor else [loader._BUNDLED]
    )


def test_selection_and_cache(loader, monkeypatch, tmp_path):
    # An installed external package must never affect the bundled backend.
    (tmp_path / "deep_gemm.py").write_text("raise AssertionError('external import')")
    monkeypatch.syspath_prepend(str(tmp_path))
    with patch.object(loader.importlib, "import_module", return_value=npu_module()) as imported:
        assert loader.load_deepgemm() is loader.load_deepgemm()
        imported.assert_called_once_with(loader._BUNDLED)
    cache_dir = tmp_path / "deep_gemm" / "ascend"
    assert os.environ["DG_JIT_CACHE_DIR"] == str(cache_dir)
    assert cache_dir.is_dir()


def test_native_failure_does_not_load_second_extension(loader):
    with (
        patch.object(
            loader.importlib, "import_module", side_effect=RuntimeError("native registration failed")
        ) as imported,
        pytest.raises(RuntimeError, match="native registration failed"),
    ):
        loader.load_deepgemm()
    imported.assert_called_once_with(loader._BUNDLED)


def test_missing_bundled_build_is_actionable(loader):
    with (
        patch.object(loader.importlib, "import_module", side_effect=ModuleNotFoundError(name=loader._BUNDLED)),
        pytest.raises(RuntimeError, match="was not built"),
    ):
        loader.load_deepgemm()


def test_missing_tilelang_names_the_runtime_extra(loader):
    with (
        patch.object(loader.importlib, "import_module", side_effect=ModuleNotFoundError(name="tilelang")),
        pytest.raises(RuntimeError, match=r"vllm-ascend\[deepgemm\]") as error,
    ):
        loader.load_deepgemm()
    assert isinstance(error.value.__cause__, ModuleNotFoundError)


def test_missing_transitive_dependency_preserves_cause(loader):
    with (
        patch.object(loader.importlib, "import_module", side_effect=ModuleNotFoundError(name="missing_dependency")),
        pytest.raises(ModuleNotFoundError) as error,
    ):
        loader.load_deepgemm()
    assert error.value.name == "missing_dependency"


def test_already_loaded_extension_is_not_loaded_twice(loader, monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_gemm", npu_module())
    with (
        patch.object(loader.importlib, "import_module") as imported,
        pytest.raises(RuntimeError, match="already loaded"),
    ):
        loader.load_deepgemm()
    imported.assert_not_called()


def test_default_cache_preserves_existing_setting(loader, monkeypatch):
    monkeypatch.setenv("DG_JIT_CACHE_DIR", "/existing/cache")
    with (
        patch.object(loader.importlib, "import_module", return_value=npu_module()),
    ):
        loader.load_deepgemm()
    assert os.environ["DG_JIT_CACHE_DIR"] == "/existing/cache"


def test_default_cache_preserves_the_shared_deepjit_path(loader, monkeypatch):
    shared_cache = "/existing/writable:/existing/warmup"
    monkeypatch.setenv("DJ_JIT_CACHE_DIR", shared_cache)
    with patch.object(loader.importlib, "import_module", return_value=npu_module()):
        loader.load_deepgemm()
    assert os.environ["DJ_JIT_CACHE_DIR"] == shared_cache
    assert "DG_JIT_CACHE_DIR" not in os.environ


def test_sdk_toolchain_is_scoped_to_build_and_recordable(tmp_path, monkeypatch):
    builder = load_file("test_builder_env", ROOT / "tools/deepgemm/build.py")
    compiler = tmp_path / "tools/hcc/bin/aarch64-target-linux-gnu-g++"
    compiler.parent.mkdir(parents=True)
    compiler.touch()
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setenv("CFLAGS", "-g1")
    monkeypatch.setenv("DG_JIT_CACHE_DIR", "/build-cache")
    monkeypatch.setattr(builder.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(builder.shutil, "which", lambda name: None)
    monkeypatch.setattr(builder.Path, "is_file", lambda path: path == compiler)
    env = builder.native_build_env()
    assert env["CXX"] == str(compiler)
    compat = ROOT / "cmake/deepgemm/gemm_syrk_compat.h"
    assert split(env["CFLAGS"]) == ["-g1", "-idirafter", "/usr/include", "-include", str(compat)]
    assert "-static-libstdc++" in env["LDFLAGS"]
    assert "DG_JIT_CACHE_DIR" not in env
    assert "CXX" not in os.environ
    assert os.environ["DG_JIT_CACHE_DIR"] == "/build-cache"


def test_explicit_native_toolchain_is_preserved(monkeypatch):
    builder = load_file("test_builder_env", ROOT / "tools/deepgemm/build.py")
    monkeypatch.setenv("CXX", "/custom/bin/clang++")
    monkeypatch.setenv("CFLAGS", "-O2")
    monkeypatch.setenv("LDFLAGS", "-Wl,--as-needed")
    env = builder.native_build_env()
    assert env["CXX"] == "/custom/bin/clang++"
    compat = ROOT / "cmake/deepgemm/gemm_syrk_compat.h"
    assert split(env["CFLAGS"]) == ["-O2", "-include", str(compat)]
    assert env["LDFLAGS"] == "-Wl,--as-needed"


def test_native_rebuild_replaces_package_only_after_success(tmp_path, monkeypatch):
    builder = load_file("test_builder", ROOT / "tools/deepgemm/build.py")
    source = tmp_path / "source"
    source.mkdir()
    (source / "LICENSE").write_text("test license")
    build_dir = tmp_path / "build"
    installed = build_dir / "python" / "deep_gemm"
    installed.mkdir(parents=True)
    extension = f"_C{builder.EXTENSION_SUFFIXES[0]}"
    (installed / extension).write_text("old extension")
    (installed / "old_header.hpp").touch()
    monkeypatch.setenv("DG_SKIP_BUILD", "1")

    def fake_build(args, *, cwd, env, check):
        assert cwd == source and check
        assert "DG_SKIP_BUILD" not in env
        package = Path(args[args.index("--build-lib") + 1]) / "deep_gemm"
        assert not package.exists()
        package.mkdir(parents=True)
        return package

    with (
        patch.object(builder.subprocess, "run", side_effect=fake_build),
        pytest.raises(RuntimeError, match="did not produce its native extension"),
    ):
        builder.build(source, build_dir)
    assert (installed / extension).read_text() == "old extension"

    def build_extension(*args, **kwargs):
        (fake_build(*args, **kwargs) / extension).write_text("new extension")

    with patch.object(builder.subprocess, "run", side_effect=build_extension):
        builder.build(source, build_dir)
    assert (installed / extension).read_text() == "new extension"
    assert (installed / "LICENSE").is_file()
    assert not (installed / "old_header.hpp").exists()


@pytest.mark.parametrize("missing", [None, "native extension", "JIT header"])
@pytest.mark.parametrize("source", ["directory", "wheel"])
def test_verify_artifacts_without_runtime(tmp_path, missing, source):
    for kind, filename in (
        ("native extension", f"_C{EXTENSION_SUFFIXES[0]}"),
        ("JIT header", "include/deep_gemm/mega_mhc.hpp"),
        ("", "include/deep_gemm/fp8_gemm.hpp"),
    ):
        if kind != missing:
            artifact = tmp_path / filename
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.touch()

    if source == "wheel":
        package_path = "vllm_ascend/third_party/deep_gemm"
        artifact = tmp_path / "test.whl"
        with ZipFile(artifact, "w") as wheel:
            for file in tmp_path.rglob("*"):
                if file.is_file() and file != artifact:
                    wheel.write(file, f"{package_path}/{file.relative_to(tmp_path).as_posix()}")
        mode = "--wheel"
    else:
        artifact = tmp_path
        mode = "--artifacts-only"

    result = subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "tools/deepgemm/verify_install.py"), mode, str(artifact)],
        capture_output=True,
        text=True,
    )
    if missing is None:
        result.check_returncode()
        assert "Verified bundled DeepGEMM files" in result.stdout
    else:
        assert result.returncode != 0
        assert missing in result.stderr

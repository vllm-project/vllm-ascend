# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the bundled DeepSelect Ascend extension for CMake.

DeepSelect has one host translation unit and two AscendC ``.asc`` translation
units. The host side is compiled with a C++20 host compiler (GCC 13+ for
``std::format``), while the AscendC side must be compiled by ``bisheng`` with
the ``-U__cpp_concepts`` workaround for its device frontend. The objects are
linked into the Python extension and staged as the ``deep_select`` package.
"""

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

_HOST_SOURCE = "csrc/api.cpp"
_DEVICE_SOURCES = (
    "csrc/ascend_kernels/bf16/kernel.asc",
    "csrc/ascend_kernels/fp32/kernel.asc",
)
_PACKAGE_FILES = ("__init__.py", "__version__.py", "interface.py")
_DEFAULT_ASCEND_HOME = "/usr/local/Ascend/ascend-toolkit/latest"
_BUILD_MODULES = ("torch", "torch_npu")
_FORMAT_PROBE_SOURCE = '#include <format>\nint main() { return std::format("{}", 1).empty(); }\n'


def _validate_source(source: Path) -> None:
    if not source.is_dir():
        raise RuntimeError(f"DeepSelect source directory not found: {source}")
    required = [
        "LICENSE",
        _HOST_SOURCE,
        *_DEVICE_SOURCES,
        *(f"deep_select/{name}" for name in _PACKAGE_FILES),
    ]
    for name in required:
        if not (source / name).is_file():
            raise RuntimeError(f"DeepSelect source is missing {name}: {source}")


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("ASCEND_NPU_ARCH", "dav-3510")
    env.setdefault("ASCEND_HOME_PATH", _DEFAULT_ASCEND_HOME)
    return env


def _ensure_ascend_toolkit(env: dict[str, str]) -> Path:
    cann_home = Path(env["ASCEND_HOME_PATH"])
    if not cann_home.is_dir():
        raise RuntimeError(
            f"Ascend toolkit not found at '{cann_home}'. Set ASCEND_HOME_PATH to the CANN "
            "installation root (for example by sourcing the CANN set_env.sh) and retry."
        )
    return cann_home


def _ensure_bisheng(env: dict[str, str], cann_home: Path) -> None:
    if shutil.which("bisheng", path=env.get("PATH")) is not None:
        return
    # DeepSelect's AscendC sources require bisheng. CANN installations commonly
    # put it under compiler/bin or tools/bisheng_compiler/bin.
    for candidate in (
        cann_home / "bin" / "bisheng",
        cann_home / "compiler" / "bin" / "bisheng",
        cann_home / "tools" / "bisheng_compiler" / "bin" / "bisheng",
    ):
        if candidate.is_file():
            env["PATH"] = f"{candidate.parent}{os.pathsep}{env.get('PATH', '')}"
            print(f"bisheng was not on PATH; using {candidate} for this build.")
            return
    raise RuntimeError(
        "`bisheng` was not found. DeepSelect's AscendC kernels require bisheng; source the "
        "CANN set_env.sh (CANN >= 9.2 ships bisheng) or add its directory to PATH."
    )


def _compiler_supports_format(compiler: str, env: dict[str, str]) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "format_probe.cpp"
        probe.write_text(_FORMAT_PROBE_SOURCE, encoding="utf-8")
        result = subprocess.run(
            [compiler, "-std=c++20", "-fsyntax-only", str(probe)],
            capture_output=True,
            text=True,
            env=env,
        )
    return result.returncode == 0


def _host_compiler(env: dict[str, str]) -> str:
    candidates = [
        shutil.which(name, path=env.get("PATH")) for name in ("g++-14", "g++-13", "g++")
    ]
    candidates.extend(
        str(path)
        for path in (
            Path("/opt/openEuler/gcc-toolset-14/root/usr/bin/g++"),
            Path("/opt/rh/gcc-toolset-14/root/usr/bin/g++"),
        )
        if path.is_file()
    )
    for compiler in candidates:
        if compiler is not None and _compiler_supports_format(compiler, env):
            return compiler
    raise RuntimeError(
        "DeepSelect host build requires a C++20 compiler with std::format support "
        "(g++-13 or newer). Install g++-13, or set PATH to a newer GCC toolchain."
    )


def _ensure_build_modules() -> None:
    missing = [name for name in _BUILD_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"DeepSelect build requires {', '.join(missing)} in the build interpreter. "
            "Build with `pip install -e . --no-build-isolation`; an isolated build "
            "installs its own torch/torch_npu and may not match the runtime."
        )


def _torch_include_paths() -> list[str]:
    from torch.utils.cpp_extension import include_paths

    return include_paths()


def _include_dirs(source: Path, cann_home: Path, torch_npu_home: Path) -> list[Path]:
    arch = platform.machine()
    candidates = [
        source / "csrc",
        source / "csrc" / "ascend_kernels" / "bf16",
        source / "csrc" / "ascend_kernels" / "fp32",
        source / "csrc" / "3rdparty" / "kerutils" / "include",
        *(Path(path) for path in _torch_include_paths()),
        Path(sysconfig.get_paths()["include"]),
        torch_npu_home / "include",
        torch_npu_home / "include" / "third_party" / "acl" / "inc",
        cann_home / "include",
        cann_home / f"{arch}-linux" / "asc" / "include",
    ]
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        path = path.resolve()
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def _include_flags(directories: list[Path]) -> list[str]:
    flags: list[str] = []
    for directory in directories:
        flags.extend(("-isystem", str(directory)))
    return flags


def _cxx11_abi() -> int:
    import torch

    return int(torch.compiled_with_cxx11_abi())


def _host_flags(include_flags: list[str]) -> list[str]:
    return [
        "-O2",
        "-std=c++20",
        "-fPIC",
        "-DNDEBUG",
        "-DDEEP_SELECT_IS_BUILD_ON_ASCEND",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        "-DTORCH_EXTENSION_NAME=deep_select_npu",
        f"-D_GLIBCXX_USE_CXX11_ABI={_cxx11_abi()}",
        "-Wno-deprecated-declarations",
        *include_flags,
    ]


def _device_flags(env: dict[str, str], include_flags: list[str]) -> list[str]:
    return [
        "-O2",
        "-std=c++20",
        "-fPIC",
        "-DNDEBUG",
        "-DDEEP_SELECT_IS_BUILD_ON_ASCEND",
        f"--npu-arch={env['ASCEND_NPU_ARCH']}",
        f"-D_GLIBCXX_USE_CXX11_ABI={_cxx11_abi()}",
        "-U__cpp_concepts",
        "-U__cpp_lib_concepts",
        "-Wno-deprecated-declarations",
        "-mllvm",
        "-cce-aicore-dcpreload-args=false",
        *include_flags,
    ]


def _link_flags(cann_home: Path, torch_home: Path, torch_npu_home: Path) -> list[str]:
    arch = platform.machine()
    cann_arch = cann_home / f"{arch}-linux"
    python_libdir = sysconfig.get_config_var("LIBDIR")
    flags = [
        "-shared",
        "-Wl,-Bsymbolic-functions",
        str(cann_arch / "lib64" / "libascendc_runtime.a"),
        f"-L{torch_home / 'lib'}",
        f"-L{torch_npu_home / 'lib'}",
        f"-L{cann_home / 'lib64'}",
        f"-L{cann_arch / 'lib64'}",
    ]
    if python_libdir:
        flags.append(f"-L{python_libdir}")
    flags.extend(
        (
            "-ltorch_npu",
            "-lascendcl",
            "-lc10",
            "-ltorch_cpu",
            "-ltorch",
            "-ltorch_python",
        )
    )
    return flags


def _run(command: list[str], cwd: Path, env: dict[str, str]) -> None:
    try:
        subprocess.run(command, cwd=cwd, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"DeepSelect build command failed with exit code {exc.returncode}: "
            f"{' '.join(command)}"
        ) from exc


def _compile_one(
    compiler: str,
    flags: list[str],
    source_path: Path,
    output_path: Path,
    build_dir: Path,
    env: dict[str, str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run([compiler, *flags, "-c", str(source_path), "-o", str(output_path)], cwd=build_dir, env=env)


def _stage_package(source: Path, build_dir: Path) -> Path:
    package_dir = build_dir / "python" / "deep_select"
    package_dir.mkdir(parents=True, exist_ok=True)
    for name in _PACKAGE_FILES:
        shutil.copy2(source / "deep_select" / name, package_dir / name)
    shutil.copy2(source / "LICENSE", package_dir / "LICENSE")
    return package_dir


def _extension_filename() -> str:
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return f"deep_select_npu{suffix}"


def _verify_build(python_dir: Path) -> Path:
    package_dir = python_dir / "deep_select"
    if not (package_dir / "__init__.py").is_file():
        raise RuntimeError(f"DeepSelect build produced no Python package at {package_dir}")
    extension = next(package_dir.glob("deep_select_npu*.so"), None)
    if extension is None:
        raise RuntimeError(f"DeepSelect build produced no deep_select_npu*.so in {package_dir}")
    return extension


def build(source: Path, build_dir: Path) -> None:
    source = source.resolve()
    build_dir = build_dir.resolve()
    _validate_source(source)
    env = _build_env()
    cann_home = _ensure_ascend_toolkit(env)
    _ensure_bisheng(env, cann_home)
    host_compiler = _host_compiler(env)
    _ensure_build_modules()

    import torch
    import torch_npu

    torch_home = Path(torch.__file__).resolve().parent
    torch_npu_home = Path(torch_npu.__file__).resolve().parent
    include_flags = _include_flags(_include_dirs(source, cann_home, torch_npu_home))

    package_dir = _stage_package(source, build_dir)
    obj_dir = build_dir / "obj"
    host_object = obj_dir / Path(_HOST_SOURCE).with_suffix(".o")
    device_objects = [obj_dir / Path(name).with_suffix(".o") for name in _DEVICE_SOURCES]

    print(f"Compiling DeepSelect host source with {host_compiler}")
    _compile_one(host_compiler, _host_flags(include_flags), source / _HOST_SOURCE, host_object, build_dir, env)

    print("Compiling DeepSelect AscendC kernels with bisheng")
    bisheng = shutil.which("bisheng", path=env.get("PATH"))
    assert bisheng is not None  # _ensure_bisheng guaranteed it.
    for name, output in zip(_DEVICE_SOURCES, device_objects):
        _compile_one(bisheng, _device_flags(env, include_flags), source / name, output, build_dir, env)

    extension = package_dir / _extension_filename()
    link_command = [
        host_compiler,
        *(str(path) for path in (host_object, *device_objects)),
        *_link_flags(cann_home, torch_home, torch_npu_home),
        "-o",
        str(extension),
    ]
    print(f"Linking {extension}")
    _run(link_command, cwd=build_dir, env=env)
    built = _verify_build(build_dir / "python")
    print(f"Built {built}")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {Path(__file__).name} <DeepSelect source dir> <build dir>", file=sys.stderr)
        return 2
    build(*(Path(arg).resolve() for arg in argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

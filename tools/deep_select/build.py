# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the bundled DeepSelect Ascend extension for CMake.

DeepSelect ships its own setuptools build. This script copies the source tree
to the CMake build directory and runs DeepSelect's ``setup.py build`` with the
Ascend toolchain, keeping the user's source checkout clean.

The checks below turn the common environment mistakes (missing CANN toolkit,
``bisheng``, C++20 ``<format>`` support, or build modules) into actionable
errors before the upstream build starts.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_COPY_IGNORE = shutil.ignore_patterns(".git", "__pycache__", "*.pyc")
_DEFAULT_ASCEND_HOME = "/usr/local/Ascend/ascend-toolkit/latest"
# Imported by DeepSelect's setup.py (directly or through tests.kernelkit).
_BUILD_MODULES = ("torch", "torch_npu", "triton")
_FORMAT_PROBE_SOURCE = '#include <format>\nint main() { return std::format("{}", 1).empty(); }\n'


def _validate_source(source: Path) -> None:
    if not source.is_dir():
        raise RuntimeError(f"DeepSelect source directory not found: {source}")
    for name in ("setup.py", "LICENSE"):
        if not (source / name).is_file():
            raise RuntimeError(f"DeepSelect source is missing {name}: {source}")


def _copy_source(source: Path, destination: Path) -> None:
    _validate_source(source)
    source = source.resolve()
    destination = destination.resolve()
    if destination == source or source in destination.parents:
        raise RuntimeError(f"Refusing to copy DeepSelect into its own source tree: {destination}")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination, ignore=_COPY_IGNORE, symlinks=True)


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DEEP_SELECT_BUILD_TARGET_PLATFORM"] = "ASCEND"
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
    if shutil.which("bisheng") is not None:
        return
    # DeepSelect's setup.py forces CXX/CC to the *name* ``bisheng``, so the
    # compiler must be reachable through PATH. CANN installations commonly put
    # it under compiler/bin without adding that directory to PATH.
    for candidate in (
        cann_home / "compiler" / "bin" / "bisheng",
        cann_home / "tools" / "bisheng_compiler" / "bin" / "bisheng",
    ):
        if candidate.is_file():
            env["PATH"] = f"{candidate.parent}{os.pathsep}{env.get('PATH', '')}"
            print(f"bisheng was not on PATH; using {candidate} for this build.")
            return
    raise RuntimeError(
        "`bisheng` was not found. DeepSelect's setup.py forces CXX=bisheng; source the "
        "CANN set_env.sh (CANN >= 9.2 ships bisheng) or add its directory to PATH."
    )


def _bisheng_supports_format(env: dict[str, str], extra_flags: tuple[str, ...] = ()) -> bool:
    bisheng = shutil.which("bisheng", path=env.get("PATH"))
    if bisheng is None:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "format_probe.cpp"
        probe.write_text(_FORMAT_PROBE_SOURCE, encoding="utf-8")
        result = subprocess.run(
            [bisheng, "-std=c++20", *extra_flags, "-fsyntax-only", str(probe)],
            capture_output=True,
            text=True,
        )
    return result.returncode == 0


def _gcc_toolchain_roots(env: dict[str, str]) -> list[Path]:
    roots: list[Path] = []
    configured = env.get("GCC_TOOLCHAIN")
    if configured:
        roots.append(Path(configured))
    for name in ("g++-14", "g++-13"):
        compiler = shutil.which(name, path=env.get("PATH"))
        if compiler is not None:
            roots.append(Path(compiler).resolve().parents[1])
    roots.extend(
        (
            Path("/opt/openEuler/gcc-toolset-14/root/usr"),
            Path("/opt/rh/gcc-toolset-14/root/usr"),
            Path("/usr"),
        )
    )
    unique_roots: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        root = root.resolve()
        if root in seen:
            continue
        seen.add(root)
        # GCC 13.1 is the first libstdc++ release with C++20 <format>.
        if any(root.glob("include/c++/1[3-9]*")):
            unique_roots.append(root)
    return unique_roots


def _ensure_format_support(env: dict[str, str]) -> None:
    if _bisheng_supports_format(env):
        return
    for root in _gcc_toolchain_roots(env):
        flag = f"--gcc-toolchain={root}"
        if not _bisheng_supports_format(env, (flag,)):
            continue
        for key in ("CXXFLAGS", "LDFLAGS"):
            flags = env.get(key, "")
            if flag not in flags.split():
                env[key] = f"{flags} {flag}".strip()
        print(f"Using GCC toolchain at {root} for DeepSelect C++20 <format> support.")
        return
    raise RuntimeError(
        "DeepSelect requires a C++20 <format> capable libstdc++ (GCC 13+), but "
        "bisheng cannot compile std::format. Install g++-13 (Ubuntu) or "
        "gcc-toolset-14 (openEuler), run tools/deep_select/install_build_deps.sh, "
        "or set GCC_TOOLCHAIN to a GCC 13+ installation."
    )


def _ensure_build_modules() -> None:
    missing = [name for name in _BUILD_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"DeepSelect build requires {', '.join(missing)} in the build interpreter. "
            "Build with `pip install -e . --no-build-isolation`; an isolated build "
            "installs its own torch/torch_npu/triton and may not match the runtime."
        )


def _validate_build_environment(env: dict[str, str]) -> None:
    cann_home = _ensure_ascend_toolkit(env)
    _ensure_bisheng(env, cann_home)
    _ensure_format_support(env)
    _ensure_build_modules()


def _run_setup_build(source_copy: Path, build_dir: Path, python_dir: Path, env: dict[str, str]) -> None:
    command = [
        sys.executable,
        "setup.py",
        "build",
        "--build-base",
        str(build_dir / "build"),
        "--build-lib",
        str(python_dir),
    ]
    try:
        subprocess.run(command, cwd=source_copy, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"DeepSelect build failed with exit code {exc.returncode}. "
            f"Command: {' '.join(command)}. Check ASCEND_HOME_PATH, the bisheng toolchain, "
            "and that torch/torch_npu/triton are importable in this interpreter."
        ) from exc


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
    _validate_build_environment(env)

    source_copy = build_dir / "source"
    python_dir = build_dir / "python"
    print(f"Copying DeepSelect sources from {source} to {source_copy}")
    _copy_source(source, source_copy)
    print(f"Building DeepSelect in {source_copy}")
    _run_setup_build(source_copy, build_dir, python_dir, env)
    extension = _verify_build(python_dir)
    shutil.copy2(source / "LICENSE", python_dir / "deep_select" / "LICENSE")
    print(f"Built {extension}")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {Path(__file__).name} <DeepSelect source dir> <build dir>", file=sys.stderr)
        return 2
    build(*(Path(arg).resolve() for arg in argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

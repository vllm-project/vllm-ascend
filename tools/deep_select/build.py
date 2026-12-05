# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the bundled DeepSelect Ascend extension for CMake.

DeepSelect ships its own setuptools build. To keep the user's source checkout
clean and to make the x86_64/aarch64 CANN path layout portable, this script
copies the source tree to the CMake build directory, applies the local patch
there, and runs DeepSelect's ``setup.py build`` with the Ascend toolchain.

The checks below turn the common environment mistakes (missing CANN toolkit,
``bisheng`` absent from PATH, a source revision whose patch no longer applies)
into actionable errors before the upstream build starts.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

_PATCH = Path(__file__).with_name("0001-portability.patch")
_COPY_IGNORE = shutil.ignore_patterns(".git", "__pycache__", "*.pyc")
_DEFAULT_ASCEND_HOME = "/usr/local/Ascend/ascend-toolkit/latest"
# Imported by DeepSelect's setup.py (directly or through tests.kernelkit).
_BUILD_MODULES = ("torch", "torch_npu", "triton")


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


def _apply_patch(source_copy: Path) -> None:
    setup_py = source_copy / "setup.py"
    api_cpp = source_copy / "csrc" / "api.cpp"
    setup_text = setup_py.read_text(encoding="utf-8")
    api_text = api_cpp.read_text(encoding="utf-8") if api_cpp.is_file() else ""
    if "aarch64-linux" not in setup_text and "std::format" not in api_text:
        print("DeepSelect source is already portable; skipping 0001-portability.patch.")
        return

    if not _PATCH.is_file():
        raise RuntimeError(f"DeepSelect portability patch not found: {_PATCH}")
    git = shutil.which("git")
    if git is None:
        raise RuntimeError(
            "`git` is required to apply tools/deep_select/0001-portability.patch; "
            "install git in the build environment."
        )
    # The CMake build tree may live inside the vllm-ascend checkout. Without a
    # ceiling, `git apply` discovers that repository and silently skips the
    # (untracked/ignored) copied source files. Stop discovery at the copy.
    git_env = os.environ.copy()
    git_env["GIT_CEILING_DIRECTORIES"] = str(source_copy.parent.resolve())
    try:
        subprocess.run([git, "apply", "--check", str(_PATCH)], cwd=source_copy, env=git_env, check=True)
        subprocess.run([git, "apply", "--verbose", str(_PATCH)], cwd=source_copy, env=git_env, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "tools/deep_select/0001-portability.patch could not be applied to this "
            "DeepSelect revision. The upstream source layout changed; rebase the patch "
            "on the new revision (or keep the pinned revision)."
        ) from exc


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
    _apply_patch(source_copy)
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

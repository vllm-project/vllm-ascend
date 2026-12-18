# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the native Ascend extension, Python modules and JIT headers for CMake."""

import os
import platform
import shutil
import subprocess
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from tempfile import TemporaryDirectory

INPUTS = Path(__file__).resolve().parent


def native_build_env():
    """Select a C++20 toolchain for this extension, not the serving process."""
    env = os.environ.copy()
    toolset = Path("/opt/openEuler/gcc-toolset-14/root/usr/bin")
    cann = Path(env.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    sdk_compiler = cann / "tools/hcc/bin/aarch64-target-linux-gnu-g++"
    if not env.get("CXX"):
        if (toolset / "g++").is_file():
            env["CXX"] = str(toolset / "g++")
        elif compiler := shutil.which("g++-14") or shutil.which("g++-13"):
            env["CXX"] = compiler
        elif platform.machine() == "aarch64" and sdk_compiler.is_file():
            env["CXX"] = str(sdk_compiler)
        else:
            # The manylinux toolset exposes its native GCC as plain g++.
            env["CXX"] = "g++"
    if Path(env["CXX"]).resolve() == sdk_compiler.resolve():
        # Use the host elfutils headers and keep HCC's libstdc++ private.
        env["CFLAGS"] = f"{env.get('CFLAGS', '')} -idirafter /usr/include".strip()
        flags = "-static-libstdc++ -Wl,--exclude-libs,libstdc++.a"
        env["LDFLAGS"] = f"{env.get('LDFLAGS', '')} {flags}".strip()
    env.pop("DG_SKIP_BUILD", None)
    env["DG_USE_LOCAL_VERSION"] = "0"
    return env


def prepare_source(source, destination):
    """Apply the reviewed W8A8 extension without modifying the fetched checkout."""
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git", "build", "__pycache__", "*.so"))
    patch_file = INPUTS / "w8a8.patch"
    # Builds nested inside the outer checkout must not skip patch hunks.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(destination.parent))
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    for options in (("--check",), ()):
        subprocess.run(["git", "apply", *options, str(patch_file)], cwd=destination, check=True, env=env)
    shutil.copy2(INPUTS / "bindings.cpp", destination / "csrc/python_api.cpp")
    return destination


def build(source, build_dir):
    # CMake owns the incremental check. Start with fresh objects and package
    # files whenever it invokes this builder.
    build_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=build_dir) as temp_dir:
        prepared = prepare_source(source, Path(temp_dir) / "source")
        staging = Path(temp_dir) / "python"
        subprocess.run(
            [
                sys.executable,
                "setup.py",
                "build_ext",
                "--build-temp",
                str(Path(temp_dir) / "obj"),
                "--build-lib",
                str(staging),
            ],
            cwd=prepared,
            env=native_build_env(),
            check=True,
        )
        package = staging / "deep_gemm"
        if not any((package / f"_C{suffix}").is_file() for suffix in EXTENSION_SUFFIXES):
            raise RuntimeError(f"DeepGEMM build did not produce its native extension in {package}")

        # build_ext avoids upstream's unrelated TileLang operators and stub
        # generator. The device JIT still needs the patched headers at runtime.
        shutil.copy2(INPUTS / "__init__.py", package / "__init__.py")
        for subdir in ("mega", "include"):
            shutil.copytree(prepared / "deep_gemm" / subdir, package / subdir)
        shutil.copy2(source / "LICENSE", package / "LICENSE")
        licenses = package / "licenses"
        licenses.mkdir(exist_ok=True)
        for name in ("deep-jit", "magic_enum"):
            for license_file in (source / "third-party" / name).glob("LICENSE*"):
                shutil.copy2(license_file, licenses / f"{name}-{license_file.name}")

        destination = build_dir / "python"
        if destination.exists():
            shutil.rmtree(destination)
        staging.rename(destination)


if __name__ == "__main__":
    build(*(Path(arg).resolve() for arg in sys.argv[1:]))

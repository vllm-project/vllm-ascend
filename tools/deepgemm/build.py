# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the native Ascend extension, Python modules and JIT headers for CMake."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from tempfile import TemporaryDirectory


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
        # HCC is a cross toolchain: add host elfutils after its standard
        # headers and hide its statically linked libstdc++ from Torch.
        multiarch = sysconfig.get_config_var("MULTIARCH")
        multiarch_lib = Path("/usr/lib") / (multiarch or "")
        host_lib = multiarch_lib if (multiarch_lib / "libdw.so").is_file() else Path("/usr/lib64")
        for key, flags in (
            ("CFLAGS", "-idirafter /usr/include"),
            ("LDFLAGS", f"-L{host_lib} -static-libstdc++ -Wl,--exclude-libs,libstdc++.a"),
        ):
            env[key] = f"{env.get(key, '')} {flags}".strip()
    for key in tuple(env):
        if key.startswith("DG_JIT_"):
            del env[key]
    env.pop("DG_SKIP_BUILD", None)
    # Supply the old SYRK call shape on SDKs that added a precision argument.
    # This include applies only to this extension's native build.
    compat_header = Path(__file__).resolve().parents[2] / "cmake/external_projects/deepgemm/gemm_syrk_compat.h"
    env["CFLAGS"] = f'{env.get("CFLAGS", "")} -include "{compat_header}"'.strip()
    return env


def build(source, build_dir):
    # CMake owns the incremental check. Start with fresh objects and package
    # files whenever it invokes this builder.
    build_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=build_dir) as temp_dir:
        staging = Path(temp_dir) / "python"
        subprocess.run(
            [sys.executable, "setup.py", "build", "--build-base", temp_dir, "--build-lib", str(staging)],
            cwd=source,
            env=native_build_env(),
            check=True,
        )
        package = staging / "deep_gemm"
        if not any((package / f"_C{suffix}").is_file() for suffix in EXTENSION_SUFFIXES):
            raise RuntimeError(f"DeepGEMM build did not produce its native extension in {package}")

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

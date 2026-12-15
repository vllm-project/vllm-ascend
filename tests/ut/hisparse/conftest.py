# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build ``libgather_row_cpu.so`` for the CPU gather_row tests when needed.

The CPU CI job installs vllm-ascend with ``COMPILE_CUSTOM_KERNELS=0``, so the
CMake target that produces the library never runs there and every gather_row test
would skip. Compile ``csrc/attention/gather_row/native.cpp`` into a session-scoped
temporary directory instead and point the loader at that file through the public
``configure_library`` hook. The flags mirror the CMake target, including OpenMP, so
the tests exercise the threaded path production uses. Without a C++ compiler the
whole module skips with the command to build it by hand.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[3] / "csrc/attention/gather_row/native.cpp"
_FLAGS = ("-O2", "-std=c++17", "-fPIC", "-shared", "-pthread", "-fopenmp", "-DGATHER_ROW_HAVE_OPENMP=1")
_BUILD_HINT = (
    "libgather_row_cpu.so is not built and no C++ compiler was found; build it with "
    "`g++ -O3 -DNDEBUG -fPIC -shared -fopenmp -DGATHER_ROW_HAVE_OPENMP=1 -std=c++17 -pthread "
    f"{_SOURCE} -o vllm_ascend/libgather_row_cpu.so`"
)


@pytest.fixture(scope="session", autouse=True)
def _gather_row_library(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Make ``vllm_ascend.hisparse.gather_row`` usable, or skip the module."""
    from vllm_ascend.hisparse import gather_row

    packaged = Path(gather_row.__file__).resolve().parents[1] / "libgather_row_cpu.so"
    if packaged.is_file():
        return
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None or not _SOURCE.is_file():
        # No toolchain: there is nothing to test, and the reason is actionable.
        pytest.skip(_BUILD_HINT)
    output = tmp_path_factory.mktemp("gather_row_cpu") / "libgather_row_cpu.so"
    command = [compiler, *_FLAGS, str(_SOURCE), "-o", str(output)]
    completed = subprocess.run(command, capture_output=True, check=False, text=True)
    if completed.returncode != 0 or not output.is_file():
        # A compiler exists, so this is a broken source file, not a missing tool:
        # fail with the compiler output instead of turning the module green.
        pytest.fail(f"could not build {_SOURCE}\n{completed.stderr.strip()}", pytrace=False)
    gather_row.configure_library(output)

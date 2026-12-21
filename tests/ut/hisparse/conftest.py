# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the decode HostTask work-builder wrapper for CPU tests.

The HostTask library links libascendcl and is only built on NPU stacks. These
tests exercise the same C++ work builder directly, so compile the small
``decode_work_api.cpp`` wrapper into a session-scoped temporary library. No
CANN or torch headers are needed. Without a C++ compiler the decode work tests
skip with the command to build it by hand.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[3] / "csrc/attention/gather_row/decode_work_api.cpp"
_FLAGS = ("-O2", "-std=c++17", "-fPIC", "-shared", "-pthread")
_BUILD_HINT = (
    "decode_work_api.cpp could not be built and no C++ compiler was found; build it with "
    "`g++ -O2 -DNDEBUG -fPIC -shared -std=c++17 -pthread "
    f"{_SOURCE} -o /tmp/libgather_row_decode_work.so`"
)
_LIBRARY: Path | None = None


@pytest.fixture(scope="session")
def decode_work_library_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Path of the compiled decode work-builder wrapper."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None or not _SOURCE.is_file():
        pytest.skip(_BUILD_HINT)
    assert compiler is not None
    output = tmp_path_factory.mktemp("gather_row_decode_work") / "libgather_row_decode_work.so"
    command = [compiler, *_FLAGS, str(_SOURCE), "-o", str(output)]
    completed = subprocess.run(command, capture_output=True, check=False, text=True)
    if completed.returncode != 0 or not output.is_file():
        pytest.fail(f"could not build {_SOURCE}\n{completed.stderr.strip()}", pytrace=False)
    _LIBRARY = output
    return output

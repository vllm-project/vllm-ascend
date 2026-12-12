# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Bootstrap a bisect controller that survives replacement of the model Python."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from tools.bisect.config import DEFAULT_WORK_DIR, REPO_ROOT

_ANALYZER_REQUIREMENTS = Path(__file__).parent / "build_analyzer" / "requirements.txt"
_TOOL_REQUIREMENTS = Path(__file__).with_name("requirements.txt")
_PIP_INDEX_URL = "https://mirrors.huaweicloud.com/repository/pypi/simple"
_LOADER_VARIABLES = ("LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT")
_CHECK_CONTROLLER = """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from tools.bisect.tool_env import _validate_runtime

_validate_runtime(Path(sys.argv[2]))
"""
_ENTER_CONTROLLER = """
import json
import os
import runpy
import sys

repo, loader_env, *args = sys.argv[1:]
os.environ.pop("LD_LIBRARY_PATH", None)
os.environ.update(json.loads(loader_env))
sys.path.insert(0, repo)
sys.argv = [sys.argv[0], *args]
runpy.run_module("tools.bisect.auto_bisect", run_name="__main__", alter_sys=True)
"""


def _loaded_libpython() -> Path | None:
    """Read the actual library path, including when Python was itself relocated."""
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            path = Path(fields[5])
            if path.name.startswith("libpython") and ".so" in path.name:
                return path
    return None


def _controller_env(runtime: Path) -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if name not in _LOADER_VARIABLES}
    env["LD_LIBRARY_PATH"] = str(runtime / "lib")
    return env


def _validate_runtime(runtime: Path) -> None:
    paths = sysconfig.get_paths()
    libpython = _loaded_libpython()
    if (
        not sys.flags.isolated
        or Path(sys.base_prefix).resolve() != runtime
        or any(not Path(paths[name]).resolve().is_relative_to(runtime) for name in ("stdlib", "purelib", "platlib"))
        or (libpython is not None and not libpython.is_relative_to(runtime))
    ):
        raise RuntimeError(f"bisect controller Python did not start in its private runtime: {runtime}")


def _create_runtime(runtime: Path, executable: Path, stdlib: Path, libpython: Path | None) -> None:
    runtime.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete installation. Concurrent launches build in separate directories.
    with tempfile.TemporaryDirectory(prefix=".bootstrap-", dir=runtime.parent) as staging:
        stage = Path(staging)
        python = stage / "bin" / "python"
        python.parent.mkdir()
        shutil.copy2(executable, python)
        shutil.copytree(
            stdlib,
            stage / sys.platlibdir / stdlib.name,
            ignore=shutil.ignore_patterns("site-packages", "dist-packages", "__pycache__"),
        )
        if libpython is not None:
            library_dir = stage / "lib"
            library_dir.mkdir(exist_ok=True)
            soname = sysconfig.get_config_var("INSTSONAME") or libpython.name
            shutil.copy2(libpython, library_dir / soname)

        env = _controller_env(stage)
        print(f"[bisect] preparing independent controller Python: {runtime}", flush=True)
        subprocess.run(
            [str(python), "-I", "-c", _CHECK_CONTROLLER, str(REPO_ROOT), str(stage)],
            check=True,
            env=env,
        )
        subprocess.run([str(python), "-I", "-m", "ensurepip"], check=True, env=env)
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "pip",
                "--isolated",
                "install",
                "--index-url",
                os.environ.get("PIP_INDEX_URL", _PIP_INDEX_URL),
                "-r",
                str(_TOOL_REQUIREMENTS),
            ],
            check=True,
            env={**env, "PIP_CONFIG_FILE": os.devnull},
        )
        try:
            stage.rename(runtime)
        except OSError:
            if not (runtime / "bin" / "python").is_file():
                raise


def ensure_tool_environment() -> None:
    """Re-exec under a private Python executable, standard library and packages."""
    if sys.platform != "linux":
        return
    cache = (Path(DEFAULT_WORK_DIR).expanduser().resolve().parent / "tool_runtimes").resolve()
    executable = Path(sys.executable).resolve()
    if executable.is_relative_to(cache):
        _validate_runtime(executable.parent.parent)
        return

    libpython = _loaded_libpython()
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    fingerprint = hashlib.sha256(b"bisect-runtime-v1\n")
    for requirements in (_ANALYZER_REQUIREMENTS, _TOOL_REQUIREMENTS):
        fingerprint.update(requirements.read_bytes())
    fingerprint.update(str(stdlib).encode())
    for binary in (executable, libpython):
        if binary is not None:
            with binary.open("rb") as stream:
                fingerprint.update(hashlib.file_digest(stream, "sha256").digest())
    runtime = cache / fingerprint.hexdigest()
    python = runtime / "bin" / "python"
    if not python.is_file():
        _create_runtime(runtime, executable, stdlib, libpython)
    print(f"[bisect] using independent controller Python: {python}", flush=True)
    # The controller's loader has already consumed its private path when this restores the
    # original values. Build and test subprocesses still find the trial Python through PATH.
    loader_env = json.dumps({name: os.environ[name] for name in _LOADER_VARIABLES if name in os.environ})
    os.execve(
        python,
        [str(python), "-I", "-c", _ENTER_CONTROLLER, str(REPO_ROOT), loader_env, *sys.argv[1:]],
        _controller_env(runtime),
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the Ascend DeepSelect wheel and stage its Python package for CMake."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def stage_wheel(wheel: Path, package: Path) -> None:
    with ZipFile(wheel) as archive:
        files = [name for name in archive.namelist() if name.startswith("deep_select/") and not name.endswith("/")]
        required = {"deep_select/__init__.py", "deep_select/__version__.py", "deep_select/interface.py"}
        if not required.issubset(files) or not any(
            PurePosixPath(name).name.startswith("deep_select_npu.") and name.endswith(".so") for name in files
        ):
            raise RuntimeError(f"DeepSelect wheel is missing its Ascend Python package or native extension: {wheel}")
        package.mkdir(parents=True, exist_ok=False)
        for name in files:
            # The pinned wheel installs a flat Python package and its native module.
            path = PurePosixPath(name)
            if len(path.parts) != 2 or path.name in (".", ".."):
                raise RuntimeError(f"Unexpected DeepSelect wheel member: {name}")
            (package / path.name).write_bytes(archive.read(name))


def build(source: Path, output: Path) -> None:
    env = dict(os.environ, DEEP_SELECT_BUILD_TARGET_PLATFORM="ASCEND")
    with tempfile.TemporaryDirectory(prefix="vllm-deepselect-") as work:
        work = Path(work)
        checkout = work / "source"
        shutil.copytree(source, checkout, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info"))
        patch = Path(__file__).with_name("deepselect_host_compat.patch").resolve()
        subprocess.run(["git", "apply", str(patch)], cwd=checkout, check=True)
        wheelhouse = work / "wheels"
        # This DeepSelect revision timestamps its version on every setup.py run.
        # Build the wheel in one invocation so its filename and metadata agree.
        subprocess.run(
            [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(wheelhouse)],
            cwd=checkout,
            env=env,
            check=True,
        )
        (wheel,) = wheelhouse.glob("deep_select-*.whl")
        package = work / "deep_select"
        stage_wheel(wheel, package)
        shutil.copy2(source / "LICENSE", package / "LICENSE")
        installed = output / "deep_select"
        if installed.exists():
            shutil.rmtree(installed)
        shutil.copytree(package, installed)


if __name__ == "__main__":
    build(*(Path(arg).resolve() for arg in sys.argv[1:]))

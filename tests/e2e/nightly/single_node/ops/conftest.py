import atexit
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path


# Per-process build dir, set before torch import: the karc nightly shares
# ~/.cache/torch_extensions over NFSv3, where flock is host-local.
def _private_torch_extensions_dir() -> str:
    parent = os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()
    try:
        path = tempfile.mkdtemp(prefix="torch-extensions-", dir=parent)
    except OSError:
        path = tempfile.mkdtemp(prefix="torch-extensions-")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


if not os.environ.get("TORCH_EXTENSIONS_DIR"):
    os.environ["TORCH_EXTENSIONS_DIR"] = _private_torch_extensions_dir()

import pytest  # noqa: E402
import torch  # noqa: E402

from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402

init_device_properties_triton()
enable_custom_op()
DURATION_THRESHOLD = 120
SLOW_COUNT_LIMIT = 5


_per_file_slow_cases = {}
_current_file = None


@pytest.fixture(autouse=True)
def restore_singlecard_default_device(request):
    if not request.node.path.is_relative_to(Path(__file__).with_name("singlecard_ops")):
        yield
        return

    device = torch.get_default_device()
    try:
        yield
    finally:
        try:
            if torch.npu.is_initialized():
                torch.npu.synchronize()
        finally:
            # None also removes the default-device dispatch mode when restoring CPU.
            torch.set_default_device(None if device.type == "cpu" else device)


def pytest_runtest_setup(item):
    item.start_time = time.time()


def pytest_runtest_teardown(item, nextitem):
    global _current_file

    file_path = item.fspath
    if not hasattr(item, "start_time"):
        return

    duration = time.time() - item.start_time

    if file_path not in _per_file_slow_cases:
        _per_file_slow_cases[file_path] = 0

    if duration > DURATION_THRESHOLD:
        _per_file_slow_cases[file_path] += 1
        cnt = _per_file_slow_cases[file_path]
        print(f" Detected that the test case took too long, ({cnt}/{SLOW_COUNT_LIMIT}):{duration:.2f}s")

        if cnt >= SLOW_COUNT_LIMIT:
            print(f"\n The number of timeout test cases  {file_path}   ≥{SLOW_COUNT_LIMIT}\n")
            _current_file = file_path


def pytest_runtest_call(item):
    if _current_file == item.fspath:
        print(f"CASE SKIP:{item.nodeid}")
        pytest.skip("The use case takes too long.")


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Hook to add timestamp to test reports"""
    start_time = datetime.now().strftime("[%H:%M:%S]")

    outcome = yield

    report = outcome.get_result()

    if report.when == "call":
        print(f"{start_time}")

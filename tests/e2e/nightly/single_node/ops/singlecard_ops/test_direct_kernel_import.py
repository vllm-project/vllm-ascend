# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="The direct kernel library is built on A2 and A3",
)
@pytest.mark.parametrize("fail_query", [False, True], ids=["available", "unavailable"])
def test_extension_import_with_direct_kernels(tmp_path, fail_query):
    source = tmp_path / "soc_failure.c"
    source.write_text(
        """
#define _GNU_SOURCE
#include <dlfcn.h>

static int fail_query;

void fail_soc_query(void) {
    fail_query = 1;
}

const char *aclrtGetSocName(void) {
    if (fail_query) {
        return 0;
    }
    const char *(*get_soc_name)(void) = dlsym(RTLD_NEXT, "aclrtGetSocName");
    return get_soc_name ? get_soc_name() : 0;
}
""",
        encoding="utf-8",
    )
    shim = tmp_path / "soc_failure.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(shim), "-ldl"], check=True)

    env = os.environ.copy()
    env["LD_PRELOAD"] = " ".join(filter(None, (str(shim), env.get("LD_PRELOAD"))))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import ctypes
import resource
import sys

import torch
import torch_npu

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
fail_query = sys.argv[1] == "fail"
if fail_query:
    ctypes.CDLL(None).fail_soc_query()
try:
    import vllm_ascend.vllm_ascend_C
except ImportError as exc:
    if not fail_query:
        raise
    assert "aclrtGetSocName returned no SoC name" in str(exc), str(exc)
else:
    assert not fail_query, "extension import should fail when the SoC name is unavailable"
""",
            "fail" if fail_query else "control",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

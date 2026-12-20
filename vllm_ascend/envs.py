#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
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
#

import math
import os
from collections.abc import Callable
from typing import Any


def _bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable as ``1`` or ``0``.

    Only ``1`` and ``0`` are accepted (surrounding whitespace is ignored).
    Unset or empty values fall back to ``default``, which keeps
    ``export VAR=`` from crashing. Any other value raises ValueError naming the
    variable, instead of failing inside ``int()`` with an opaque message.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip()
    if value == "1":
        return True
    if value == "0":
        return False
    raise ValueError(f"Invalid value for environment variable {name}: {raw!r}. Expected '0' or '1'.")


def _float_env(name: str, default: float) -> float:
    """Parse a float environment variable that holds a share from 0 to 1.

    Unset or empty values fall back to ``default``. A value that is not a
    finite non-negative number raises ValueError naming the variable.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"Invalid value for environment variable {name}: {raw!r}. Expected a number.") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid value for environment variable {name}: {raw!r}. Expected a non-negative number.")
    return value


def _int_env(name: str, default: int, minimum: int = 0) -> int:
    """Parse an int environment variable with a lower bound.

    Unset or empty values fall back to ``default``. A value below ``minimum``
    (0 by default, i.e. a non-negative count) or a value that is not an integer
    raises ValueError naming the variable. ``minimum=-1`` admits the -1 sentinel
    that IMPORT_HOT_PAGES uses for "keep Core's rule".
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"Invalid value for environment variable {name}: {raw!r}. Expected an integer.") from None
    if value < minimum:
        bound = "a non-negative integer" if minimum == 0 else f"an integer >= {minimum}"
        raise ValueError(f"Invalid value for environment variable {name}: {raw!r}. Expected {bound}.")
    return value


# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.

# begin-env-vars-definition


env_variables: dict[str, Callable[[], Any]] = {
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: _bool_env("COMPILE_CUSTOM_KERNELS", True),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: _bool_env("VERBOSE", False),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    # HiSparse Decode: copy the pages of an imported request on the Host writer
    # through the mapped Host memory instead of issuing one DMA descriptor per
    # page and layer. "1" uses the mapped copy (default), "0" keeps the
    # descriptor path. Followers always use the mapped copy. Not sensitive.
    "VLLM_ASCEND_HISPARSE_MAPPED_RESTORE_ON_HOST_WRITER": lambda: _bool_env(
        "VLLM_ASCEND_HISPARSE_MAPPED_RESTORE_ON_HOST_WRITER", True
    ),
    # HiSparse Decode: admit an imported request only when the free pages also
    # cover the transition watermark and the pages that live requests still
    # have resident. "1" applies the hold (default), "0" uses Core's admission,
    # which counts the resident pages of live requests as free. Not sensitive.
    "VLLM_ASCEND_HISPARSE_ADMISSION_HOLD": lambda: _bool_env("VLLM_ASCEND_HISPARSE_ADMISSION_HOLD", True),
    # HiSparse Decode: share of the KV cache block pool, as a fraction from 0
    # to 1, that stays free for restoring imported pages (transition
    # watermark). The default is 0.03; Core fixes the share at one tenth. The
    # watermark never drops below the hot-region cost of one request, and
    # "0.1" reproduces Core's rule. Not sensitive.
    "VLLM_ASCEND_HISPARSE_TRANSITION_WATERMARK": lambda: _float_env("VLLM_ASCEND_HISPARSE_TRANSITION_WATERMARK", 0.03),
    # HiSparse Decode: share of the KV cache block pool, as a fraction from 0
    # to 1, below which a request that can read from the Host releases its
    # resident pages (pin watermark). While the pool holds this many free
    # blocks, the pages stay pinned and the request reads from the device.
    # The default is 0.01, below the transition watermark, so that a completed
    # import still leaves the pool above this line; "0" releases every clean
    # page on each step, as Core does. The same line holds for the pages of a
    # completed restore: while the pool has room they stay pinned instead of
    # returning to the free queue, from where the next import would take them.
    # Not sensitive.
    "VLLM_ASCEND_HISPARSE_PIN_WATERMARK": lambda: _float_env("VLLM_ASCEND_HISPARSE_PIN_WATERMARK", 0.01),
    # Minimum number of bulk pages (every page before the tail page) of an
    # imported request for vLLM Ascend to restore the pages on a side stream
    # while the request already decodes from the Host rows. 0 (the default)
    # restores every page before the first decode step, as vLLM Core does.
    # Experimental: the performance gain of the deferred restore is still
    # being measured; 8 was checked for correctness on 14 prompts.
    "VLLM_ASCEND_HISPARSE_DEFERRED_RESTORE": lambda: _int_env("VLLM_ASCEND_HISPARSE_DEFERRED_RESTORE", 0),
    # HiSparse Decode: cap on the bulk pages (every page before the writable
    # tail page) that an import promotes to the device at arrival. -1 (the
    # default) keeps Core's rule and restores as many pages as the pool has
    # spare above the transition watermark; 0 keeps only the writable tail page
    # on the device and reads the cold prefix from Host rows; a positive N caps
    # the promotion at N pages. Capping the cold prefix avoids spending the
    # free pool on pages a short-lived request never re-reads. Not sensitive.
    "VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES": lambda: _int_env("VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES", -1, minimum=-1),
    # HiSparse Decode: heal a request whose import was truncated to the writable
    # tail page (or to a small bulk) once the pool frees up. "1" runs one healing
    # pass per scheduler step: it picks the Host-readable request with the most
    # pages still on Host and, only when the spare pool can make its whole
    # remaining context resident, restores those pages. "0" (the default) keeps
    # Core's rule, which promotes pages once at import and never revisits them.
    # Requires the pin watermark to be positive so healing does not reuse pages
    # the residency policy unpinned. Not sensitive.
    "VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL": lambda: _bool_env("VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL", False),
    # HiSparse Decode: per-step cap on the pages a healing pass restores for one
    # request, bounding the copy issued in a single scheduler step. The default
    # is 4096 pages; the full-residency gate still applies, so a request is only
    # healed when its whole remaining context fits. Not sensitive.
    "VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL_MAX_PAGES": lambda: _int_env(
        "VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL_MAX_PAGES", 4096
    ),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())

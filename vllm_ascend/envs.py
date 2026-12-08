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
    # Debug only: output directory for the routing diagnostic probe. When unset the
    # probe is disabled and costs one os.getenv per worker. Not sensitive.
    "VLLM_ASCEND_ROUTE_PROBE_DIR": lambda: os.getenv("VLLM_ASCEND_ROUTE_PROBE_DIR", None),
    # Debug only: tokens dumped per layer by the routing probe. Not sensitive.
    "VLLM_ASCEND_ROUTE_PROBE_TOKENS": lambda: int(os.getenv("VLLM_ASCEND_ROUTE_PROBE_TOKENS") or 64),
    # Debug only: forward steps recorded per layer by the routing probe. Not sensitive.
    "VLLM_ASCEND_ROUTE_PROBE_STEPS": lambda: int(os.getenv("VLLM_ASCEND_ROUTE_PROBE_STEPS") or 2),
    # Debug only: comma-separated model layer indices the routing probe records
    # (default: every MoE layer). Not sensitive.
    "VLLM_ASCEND_ROUTE_PROBE_LAYERS": lambda: os.getenv("VLLM_ASCEND_ROUTE_PROBE_LAYERS", ""),
    # Debug only: when 1, the routing probe logs per-slot expert weight statistics once
    # per layer on every rank. Not sensitive.
    "VLLM_ASCEND_ROUTE_PROBE_SLOT_CHECK": lambda: int(os.getenv("VLLM_ASCEND_ROUTE_PROBE_SLOT_CHECK") or 0),
    # Debug/measurement only: path to a route-override JSON config. When set, every MoE
    # layer rewrites a configured share of tokens' first top-k slot to a scripted hot
    # expert (rotating every period_steps forward steps) to build synthetic hotspot
    # workloads for load-balancer measurements. Hot-reloaded on mtime change (checked
    # at most once per second). Not sensitive. Default: unset (disabled).
    "VLLM_ASCEND_ROUTE_OVERRIDE": lambda: os.getenv("VLLM_ASCEND_ROUTE_OVERRIDE", None),
    # LPLB relief solver: maximum replicas per expert group the relief split will
    # cover (the NPU kernel hard cap is 8). Groups with more replicas stay on
    # static binding. Integer clamped to [2, 8]; default 4. Not sensitive.
    "VLLM_ASCEND_LPLB_RELIEF_MAX_DUP": lambda: int(
        os.getenv("VLLM_ASCEND_LPLB_RELIEF_MAX_DUP") or 4
    ),
    # LPLB native route: which solver the unified-route operator uses when the
    # optional lplb_npu extension is loaded. "gj" (default) or "relief";
    # anything else is rejected at planner construction. Not sensitive.
    "VLLM_ASCEND_LPLB_ROUTE_SOLVER": lambda: os.getenv(
        "VLLM_ASCEND_LPLB_ROUTE_SOLVER", "gj"
    ),
    # LPLB native route: relaxation passes per relief route call when
    # VLLM_ASCEND_LPLB_ROUTE_SOLVER=relief. Positive integer; default 1.
    # Not sensitive.
    "VLLM_ASCEND_LPLB_RELIEF_PASSES": lambda: int(
        os.getenv("VLLM_ASCEND_LPLB_RELIEF_PASSES") or 1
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

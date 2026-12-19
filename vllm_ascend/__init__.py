#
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
#

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from types import ModuleType

_triton_available = importlib.util.find_spec("triton") is not None

try:
    import triton.experimental.gluon  # type: ignore[import-untyped]  # noqa: F401
except (ImportError, ModuleNotFoundError):
    # fallback: create stubs for old triton-ascend
    if "triton.experimental" not in sys.modules:
        _experimental = ModuleType("triton.experimental")
        _experimental.__path__ = []
        sys.modules["triton.experimental"] = _experimental
    for _gluon_stub in (
        "triton.experimental.gluon",
        "triton.experimental.gluon.language",
    ):
        if _gluon_stub not in sys.modules:
            sys.modules[_gluon_stub] = ModuleType(_gluon_stub)

# main2main compat: `_aggregate` was added to triton.language.core in
# vllm main post-0.26.0. Stub it here so vllm.triton_utils can import it
# without breaking on triton-ascend 3.2.1. Skip if triton is not
# installed at all (e.g. 310P or CPU-UT environments).
if _triton_available:
    try:
        import triton.language.core as _tl_core  # type: ignore[import-untyped]
    except Exception:
        pass
    else:
        if not hasattr(_tl_core, "_aggregate"):
            _tl_core._aggregate = lambda *a, **kw: None

_GLOBAL_PATCH_APPLIED = False


def _ensure_global_patch():
    """Apply process-wide vLLM patches before engine-core initialization.

    vLLM loads general plugins in engine-core subprocesses. E2E test
    conftest hooks do not run there, so global patches that affect scheduler
    and engine code must also be applied through these plugin entry points.
    """
    global _GLOBAL_PATCH_APPLIED
    if _GLOBAL_PATCH_APPLIED:
        return

    from vllm_ascend.utils import adapt_patch

    adapt_patch(is_global_patch=True)
    _GLOBAL_PATCH_APPLIED = True


_REQUIRED_GENERAL_PLUGINS = ("ascend_model",)


def _warn_incomplete_vllm_plugins(env_value: str | None = None) -> list[str]:
    """Warn when VLLM_PLUGINS enables 'ascend' while omitting Ascend general plugins."""
    raw = os.environ.get("VLLM_PLUGINS") if env_value is None else env_value
    if raw is None:
        return []
    # Match vLLM's exact plugin-name parsing (envs.VLLM_PLUGINS splits on ","
    # without stripping whitespace, so "ascend, ascend_model" skips ascend_model).
    allowed = set(raw.split(","))
    if "ascend" not in allowed:
        return []
    missing = [name for name in _REQUIRED_GENERAL_PLUGINS if name not in allowed]
    if missing:
        logging.getLogger("vllm_ascend").warning(
            "VLLM_PLUGINS=%r selects the 'ascend' platform plugin but omits required "
            "vllm.general_plugins %s. Ascend-registered model architectures and global "
            "patches will not be loaded, which can cause unsupported-architecture errors "
            "or fallback to unpatched CUDA model classes. Unset VLLM_PLUGINS or include "
            "'ascend_model,ascend_kv_connector,ascend_model_loader,ascend_service_profiling'.",
            raw,
            missing,
        )
    return missing


def register():
    """Register the NPU platform."""
    _warn_incomplete_vllm_plugins()
    return "vllm_ascend.platform.NPUPlatform"


def register_connector():
    _ensure_global_patch()

    from vllm_ascend.distributed.ec_transfer import (
        register_connector as register_ec_connector,
    )
    from vllm_ascend.distributed.kv_transfer import (
        register_connector as register_kv_connector,
    )
    from vllm_ascend.distributed.weight_transfer import register_engine

    register_kv_connector()
    register_ec_connector()
    register_engine()


def register_model_loader():
    _ensure_global_patch()

    from .model_loader.bigtensorloader import register_bigtensor_loader
    from .model_loader.netloader import register_netloader
    from .model_loader.rfork import register_rforkloader

    register_bigtensor_loader()
    register_netloader()
    register_rforkloader()


def register_service_profiling():
    _ensure_global_patch()

    from .profiling_config import generate_service_profiling_config

    generate_service_profiling_config()


def register_model():
    from .models import register_model

    register_model()


import vllm_ascend.logger  # noqa: E402, F401

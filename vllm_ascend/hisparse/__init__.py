# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse cache operations, layouts and Core backend integration."""

from importlib import import_module as _import_module
from typing import Any

from vllm_ascend.utils import vllm_version_is

# Main renamed the HiSparse resident tier to the device tier. Main2main keeps
# the old aliases and layer suffix so caches planned before the rename still
# import, and keep their existing names, on the new vLLM lane.
if not vllm_version_is("0.34.0"):
    try:
        _vllm_hisparse_layout: Any = _import_module("vllm.v1.hisparse.layout")
        _vllm_kv_managers: Any = _import_module("vllm.v1.core.single_type_kv_cache_manager")
    except ImportError:
        pass
    else:
        if not hasattr(_vllm_hisparse_layout, "HISPARSE_RESIDENT_SUFFIX"):
            _resident_suffix = ".hisparse_resident"
            _vllm_hisparse_layout.HISPARSE_DEVICE_SUFFIX = _resident_suffix
            _vllm_hisparse_layout.HISPARSE_RESIDENT_SUFFIX = _resident_suffix
            try:
                _vllm_hisparse_binding: Any = _import_module("vllm.v1.hisparse.binding")
            except ImportError:
                pass
            else:
                # The binding module copied the suffix at import time.
                _vllm_hisparse_binding.HISPARSE_DEVICE_SUFFIX = _resident_suffix
        if not hasattr(_vllm_kv_managers, "HiSparseResidentManager"):
            _vllm_kv_managers.HiSparseResidentManager = _vllm_kv_managers.HiSparseDeviceManager
        if not hasattr(_vllm_kv_managers, "HiSparseSourceManager"):
            _vllm_kv_managers.HiSparseSourceManager = _vllm_kv_managers.HiSparseHostManager

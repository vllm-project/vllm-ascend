# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse cache operations, layouts and Core backend integration."""

from vllm_ascend.utils import vllm_version_is

# main2main compat: vLLM main renamed HISPARSE_RESIDENT_SUFFIX to
# HISPARSE_DEVICE_SUFFIX. Keep the old name alive for the layout that main
# contributes so its page suffix still matches Core's ".hisparse_device" one.
if not vllm_version_is("0.34.0"):
    from vllm.v1.hisparse import layout as _vllm_hisparse_layout

    if not hasattr(_vllm_hisparse_layout, "HISPARSE_RESIDENT_SUFFIX"):
        _vllm_hisparse_layout.__dict__["HISPARSE_RESIDENT_SUFFIX"] = _vllm_hisparse_layout.HISPARSE_DEVICE_SUFFIX

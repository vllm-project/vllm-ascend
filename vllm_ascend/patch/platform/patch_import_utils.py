# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Treat a dotted optional module with a missing parent package as not installed.

Upstream ``vllm.utils.import_utils._has_module`` uses
``importlib.util.find_spec`` as a fast pre-check. For a dotted name,
``find_spec`` imports the parent package first and raises
``ModuleNotFoundError`` instead of returning ``None`` when the parent is
absent (e.g. ``torchcodec`` is not part of the Ascend image). vLLM 0.35 then
logs a false "Module torchcodec.decoders was found but failed to import"
warning with a full traceback at startup, which nightly CI triages as a
startup failure although image decoding correctly falls back to Pillow.

This patch probes the top-level parent up front: a missing parent means the
optional module is simply not installed (silent ``False``), while an
installed-but-broken optional module still goes through the upstream probe
and keeps warning. The applied behavior matches upstream
vllm-project/vllm#71398 + #71645/#74217.
"""

import functools
import importlib.util

import vllm.utils.import_utils as import_utils_module


def _apply_patch() -> None:
    original = import_utils_module._has_module
    if getattr(original, "_ascend_missing_parent_guard", False):
        return

    @functools.wraps(original)
    def _has_module(module_name: str) -> bool:
        # find_spec() imports the parent package of a dotted name first and
        # raises instead of returning None when that parent is not installed.
        # Probing the top-level parent up front distinguishes "absent" from
        # "installed but broken" without duplicating the upstream probe.
        parent = module_name.partition(".")[0]
        try:
            if importlib.util.find_spec(parent) is None:
                return False
        except (ImportError, OSError):
            # The parent itself cannot be probed; let the upstream probe
            # report it.
            pass
        return original(module_name)

    _has_module._ascend_missing_parent_guard = True  # type: ignore[attr-defined]
    import_utils_module._has_module = _has_module


_apply_patch()

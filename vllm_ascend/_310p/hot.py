# SPDX-License-Identifier: Apache-2.0
"""Reload a Python module when its source changes (310P bring-up helper).

Eager-mode workers keep the loaded weights resident while the Torch mirrors
under ``vllm_ascend/_310p`` are edited, so a code change takes effect on the
next forward without restarting the engine. Enabled with QSA_HOT_RELOAD=1.
"""
from __future__ import annotations

import importlib
import os
import sys

_ENABLED = os.environ.get("QSA_HOT_RELOAD", "0") == "1"
_STAMP: dict[str, int | None] = {}


def hot(name: str):
    """Return ``name``'s module, reloading it when its file was modified."""
    if not _ENABLED:
        return sys.modules.get(name) or importlib.import_module(name)
    mod = sys.modules.get(name)
    if mod is None:
        mod = importlib.import_module(name)
    path = getattr(mod, "__file__", None)
    stamp = None
    if path:
        try:
            stamp = os.stat(path).st_mtime_ns
        except OSError:
            stamp = None
    if name in _STAMP:
        if stamp is not None and stamp != _STAMP[name]:
            mod = importlib.reload(mod)
    _STAMP[name] = stamp
    return mod

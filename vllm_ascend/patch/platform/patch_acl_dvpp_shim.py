# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compatibility shim for CANN 9.3.0 / Ascend960 ``acl`` DVPP placeholders.

On Ascend960, CANN 9.3.0's ``acl/__init__.py`` installs ``_DvppNotAvailable``
placeholder modules into ``sys.modules["acl.media"]`` and
``sys.modules["acl.himpi"]``. Their ``__getattr__`` raises ``RuntimeError`` for
every attribute lookup, including dunder attributes, which breaks generic module
introspection such as ``hasattr(module, "__file__")`` during
``torch_npu._inductor`` import.

This shim converts dunder lookups on those placeholder modules to
``AttributeError`` so ``hasattr``/``dir`` work as expected, while preserving the
original ``RuntimeError`` for actual DVPP attribute access.
"""

from __future__ import annotations

import contextlib
import sys
import types

_FAKE_MODULES = ("acl.media", "acl.himpi")


def apply() -> None:
    """Apply the dunder-safe shim idempotently when ``acl`` is importable."""
    try:
        import acl  # noqa: F401
    except Exception:
        return

    for name in _FAKE_MODULES:
        mod = sys.modules.get(name)
        if mod is None or not isinstance(mod, types.ModuleType):
            continue
        cls = type(mod)
        if cls.__name__ != "_DvppNotAvailable" or getattr(cls, "_a6_shimmed", False):
            continue

        original = cls.__getattr__

        def _shimmed_getattr(self, attr, _original=original):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return _original(self, attr)

        cls.__getattr__ = _shimmed_getattr
        cls._a6_shimmed = True

        # Pre-populate common introspection attributes in __dict__.
        for attr, value in (("__file__", None), ("__path__", []), ("__all__", [])):
            with contextlib.suppress(Exception):
                mod.__dict__[attr] = value

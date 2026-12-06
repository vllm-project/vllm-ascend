# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import functools
from typing import Any

_ORIGINAL_XGRAMMAR_COMPILE_JSON_ATTR = "_vllm_ascend_original_xgrammar_compile_json_schema"


def _patch_xgrammar_disable_any_whitespace() -> None:
    """Ignore xgrammar's ``separators`` argument on both supported vLLM lanes.

    vLLM #58067 passes ``separators=(",", ":")`` to
    ``GrammarCompiler.compile_json_schema`` when
    ``disable_any_whitespace`` is set. The xgrammar releases shipped with
    Ascend (0.2.7/0.2.8) mishandle it: the resulting grammar lets small models
    loop on ``","`` until ``max_tokens`` and emit truncated, invalid JSON
    (e.g. ``test_guided_decoding.py::test_guided_json_completion_xgrammar``).
    Force the legacy grammar on both supported lanes until
    xgrammar >= 0.2.9 is pinned.
    """
    try:
        from xgrammar import GrammarCompiler
    except ImportError:
        return

    if getattr(GrammarCompiler, _ORIGINAL_XGRAMMAR_COMPILE_JSON_ATTR, None) is not None:
        return

    original_compile_json_schema = GrammarCompiler.compile_json_schema
    setattr(
        GrammarCompiler,
        _ORIGINAL_XGRAMMAR_COMPILE_JSON_ATTR,
        original_compile_json_schema,
    )

    @functools.wraps(original_compile_json_schema)
    def compile_json_schema(self: Any, schema: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs["separators"] = None
        return original_compile_json_schema(self, schema, *args, **kwargs)

    GrammarCompiler.compile_json_schema = compile_json_schema


# vLLM #58067 is present in all supported vLLM versions.
_patch_xgrammar_disable_any_whitespace()

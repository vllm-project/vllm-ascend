# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Ascend KV cache dtype registration for byte-backed payloads."""

import torch
from vllm.config.cache import KV_CACHE_DTYPES
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.kv_cache_interface import KVQuantMode

from vllm_ascend.core.kv_cache_dtype_handlers import Hif8AscendHandler, Mxfp4AscendHandler


def test_mxfp4_kv_cache_uses_packed_uint8_storage():
    assert "mxfp4" in KV_CACHE_DTYPES
    assert STR_DTYPE_TO_TORCH_DTYPE["mxfp4"] is torch.uint8
    assert Mxfp4AscendHandler().quant_mode() == KVQuantMode.CUSTOM


def test_hif8_kv_cache_dtype_resolves_to_uint8_storage():
    assert "hif8" in KV_CACHE_DTYPES
    assert STR_DTYPE_TO_TORCH_DTYPE["hif8"] is torch.uint8


def test_hif8_handler_reports_custom_quant_mode():
    # CUSTOM keeps the Ascend backend in full control of kernel dispatch:
    # no upstream generic fp8/per-token-head kernel path may claim it.
    handler = Hif8AscendHandler()
    assert handler.name == "hif8"
    assert handler.torch_dtype() is torch.uint8
    assert handler.quant_mode() == KVQuantMode.CUSTOM

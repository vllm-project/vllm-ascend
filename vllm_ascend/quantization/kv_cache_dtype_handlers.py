# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register Ascend payload storage with vLLM before cache config validation."""

import torch
from vllm.config.cache import register_kv_cache_dtype
from vllm.v1.kv_cache_interface import KVQuantMode


class _AscendCacheDType:
    dtype: torch.dtype

    def torch_dtype(self) -> torch.dtype:
        return self.dtype

    def quant_mode(self) -> KVQuantMode:
        return KVQuantMode.CUSTOM


@register_kv_cache_dtype("fp8")
class Fp8AscendHandler(_AscendCacheDType):
    # Ascend MLA kernels consume native FP8 instead of raw bytes.
    name = "fp8"
    dtype = torch.float8_e4m3fn


INT8_SWA_BF16 = "int8_swa_bf16"


@register_kv_cache_dtype("int8")
class Int8AscendHandler(_AscendCacheDType):
    name = "int8"
    dtype = torch.int8


@register_kv_cache_dtype(INT8_SWA_BF16)
class Int8SwaBf16AscendHandler(Int8AscendHandler):
    """V4.1 stores long KV in INT8 and resolves sliding-window layers to BF16."""

    name = INT8_SWA_BF16


@register_kv_cache_dtype("mxfp8")
class Mxfp8AscendHandler(Fp8AscendHandler):
    # The backend owns the separate E8M0 scales.
    name = "mxfp8"


@register_kv_cache_dtype("mxfp4")
class Mxfp4AscendHandler(_AscendCacheDType):
    name = "mxfp4"
    dtype = torch.uint8


@register_kv_cache_dtype("hif8")
class Hif8AscendHandler(_AscendCacheDType):
    name = "hif8"
    dtype = torch.uint8

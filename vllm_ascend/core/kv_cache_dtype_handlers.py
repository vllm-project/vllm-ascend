# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend KV-cache dtype handlers registered via vLLM's
``register_kv_cache_dtype`` mechanism (vLLM >= releases/v0.33.0).

Importing this module eagerly decorates the handlers, which appends each name
to ``KV_CACHE_DTYPES``, injects the torch dtype into
``STR_DTYPE_TO_TORCH_DTYPE`` in place, and stores the handler for later
``quant_mode()`` / ``is_quantized()`` queries. The in-place dict mutation means
that once this module is imported (which happens in every process that builds a
VllmConfig, via the platform's quant-config registration), the upstream
``kv_cache_dtype_str_to_dtype`` lookup resolves ``"fp8"`` to
``torch.float8_e4m3fn`` rather than the upstream ``torch.uint8``.
"""

import inspect

import torch
from vllm.config.cache import register_kv_cache_dtype
from vllm.v1.kv_cache_interface import KVQuantMode

INT8_SWA_BF16 = "int8_swa_bf16"


@register_kv_cache_dtype("fp8")
class Fp8AscendHandler:
    """fp8 KV cache stored as ``torch.float8_e4m3fn`` on Ascend.

    The upstream builtin ``"fp8"`` maps to ``torch.uint8`` (raw fp8 bytes
    consumed by NVIDIA cutlass kernels). Ascend's MLA/DSA kernels operate
    on native ``torch.float8_e4m3fn`` directly, so re-registering ``"fp8"``
    here flips that mapping to ``float8_e4m3fn``. The decorator logs an
    ``already exists and will be overwritten`` warning; this is expected
    and intentional on the Ascend platform.

    No per-token scale: ``quant_mode`` returns ``KVQuantMode.CUSTOM`` so
    the Ascend backend fully self-manages kernel dispatch rather than
    reusing an upstream generic fp8/per-token-head kernel path.
    """

    name = "fp8"

    def torch_dtype(self) -> torch.dtype:
        return torch.float8_e4m3fn

    def quant_mode(self):
        return KVQuantMode.CUSTOM


@register_kv_cache_dtype("int8")
class Int8AscendHandler:
    """int8 KV cache stored as ``torch.int8`` on Ascend."""

    name = "int8"

    def torch_dtype(self) -> torch.dtype:
        return torch.int8

    def quant_mode(self):
        return KVQuantMode.CUSTOM


@register_kv_cache_dtype(INT8_SWA_BF16)
class Int8SwaBf16AscendHandler(Int8AscendHandler):
    """V4.1 stores long KV in INT8 and resolves sliding-window layers to BF16."""

    name = INT8_SWA_BF16


@register_kv_cache_dtype("mxfp8")
class Mxfp8AscendHandler:
    """C8-MXFP KV cache payload stored as ``torch.float8_e4m3fn``.

    The C8 backend swaps in its own cache class and owns the E8M0 scale
    layout, so the generic dtype/quant-mode tables only need to expose the
    fp8 payload storage that the cache constructor resolves first.
    """

    name = "mxfp8"

    def torch_dtype(self) -> torch.dtype:
        return torch.float8_e4m3fn

    def quant_mode(self):
        return KVQuantMode.CUSTOM


@register_kv_cache_dtype("mxfp4")
class Mxfp4AscendHandler:
    """QSA E2M1 K/V caches store two values in each uint8 payload element."""

    name = "mxfp4"

    def torch_dtype(self) -> torch.dtype:
        return torch.uint8

    def quant_mode(self):
        return KVQuantMode.CUSTOM


@register_kv_cache_dtype("hif8")
class Hif8AscendHandler:
    """HIF8 latent payload stored as raw uint8 bytes in the MLA page layout."""

    name = "hif8"

    def torch_dtype(self) -> torch.dtype:
        return torch.uint8

    def quant_mode(self):
        return KVQuantMode.CUSTOM


@register_kv_cache_dtype("fp4")
class Fp4AscendHandler:

    name = "fp4"

    def torch_dtype(self) -> torch.dtype:
        return torch.uint8

    def quant_mode(self):
        return KVQuantMode.CUSTOM


def _patch_fp4_mla_page_size() -> None:
    """Report the packed FP4 row size to upstream block alignment.

    ``Platform._align_hybrid_block_size`` sizes a one-token MLA page as
    ``head_size * dtype_size``, so an upstream probe spec that still carries the
    logical latent width with ``uint8`` storage overstates a packed FP4 page.
    Only that temporary spec reaches here: the real Ascend spec sets
    ``cache_sparse_sfa_fp4`` and already publishes the packed row as its head
    size, so it keeps the unpatched geometry.
    """
    try:
        from vllm.v1.kv_cache_interface import MLAAttentionSpec
    except ImportError:  # pragma: no cover - depends on the vllm build
        return

    descriptor = inspect.getattr_static(MLAAttentionSpec, "page_size_bytes")
    original = descriptor.fget if isinstance(descriptor, property) else descriptor
    if getattr(original, "_ascend_fp4", False):
        return

    def page_size_bytes(self):
        if (
            getattr(self, "cache_dtype_str", None) == "fp4"
            # The Ascend spec marks itself and already reports the packed row.
            and not getattr(self, "cache_sparse_sfa_fp4", False)
            and getattr(self, "page_size_padded", None) is None
            and getattr(self, "scale_dim", 0) == 0
            and getattr(self, "head_size", 0) > 0
        ):
            # Rescale the logical latent width to the packed row width instead
            # of assuming a fixed kv_lora_rank or a fixed packing ratio.
            from vllm_ascend.attention.utils import get_sfa_fp4_packed_head_dim

            packed_head_size = get_sfa_fp4_packed_head_dim(self.head_size)
            if packed_head_size != self.head_size:
                return original(self) // self.head_size * packed_head_size
        return original(self)

    page_size_bytes._ascend_fp4 = True  # type: ignore[attr-defined]
    if isinstance(descriptor, property):
        MLAAttentionSpec.page_size_bytes = property(page_size_bytes)
    else:
        MLAAttentionSpec.page_size_bytes = page_size_bytes


_patch_fp4_mla_page_size()

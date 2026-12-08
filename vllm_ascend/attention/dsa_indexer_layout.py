# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 indexer cache layouts shared by the model and attention backends.

The indexer K cache is a paged ``[data | scale]`` row per compressed position.
Its element format is selected once, from ``attention_config.indexer_kv_dtype``
and the device, and then consumed by four places that must agree:

* the cache spec (row geometry and page size),
* the key-cache writer (how many bytes one row occupies),
* the query quantizer (which element format the query uses),
* the lightning-indexer dispatch (``quant_mode`` and scale tensor shapes).

Keeping that decision in one immutable object avoids the alternative, where the
model, the device adaptor and the metadata builder each re-derive the format
and silently disagree after a new format is added.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import torch
from vllm.config import VllmConfig

# The DeepSeek V4 indexer head width. MXFP4 needs two 4-bit values per byte and
# one E8M0 scale per 32 values, so 128 maps to 64 data bytes + 4 scale bytes.
INDEX_HEAD_DIM = 128
MXFP4_BLOCK_SIZE = 32
# E8M0 packing the lightning indexer expects on the scale's last two axes:
# (head_dim / 64, 2) for one 128-wide head.
MX_E8M0_SCALE_PACK = 2

# ``quant_mode`` values of the ASC (csrc) lightning-indexer V2 operator. The
# packaged DSL operator numbers MXFP4 as 1 instead; never mix the two tables.
QUANT_MODE_FP8 = 1
QUANT_MODE_INT8 = 2
QUANT_MODE_MXFP4 = 5


@cache
def _dtype_size(dtype: torch.dtype) -> int:
    """Itemsize of a torch dtype without allocating a device tensor."""
    return torch.empty((), dtype=dtype).element_size()


@dataclass(frozen=True)
class DSAIndexerLayout:
    """Storage and compute format of one DeepSeek V4 indexer cache."""

    name: str
    data_dtype: torch.dtype
    scale_dtype: torch.dtype
    scale_dim: int
    data_head_size: int
    quant_mode: int
    # Two 4-bit values share one byte, so the query/key operand dtype differs
    # from the byte storage dtype and every consumer needs the packed view.
    mxfp4: bool = False

    @property
    def row_bytes(self) -> int:
        return self.data_head_size * _dtype_size(self.data_dtype) + self.scale_dim * _dtype_size(self.scale_dtype)

    @property
    def scale_op_dtype(self) -> torch.dtype:
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is None:
            raise RuntimeError("MXFP4 indexer scales require torch.float8_e8m0fnu")
        return e8m0

    def data_view(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reinterpret the byte storage as the operand dtype the operator expects."""
        if not self.mxfp4:
            return tensor
        # ``torch_npu.float4_e2m1fn_x2`` is the operator package's integer type
        # code, not a torch dtype: the packed format is ``torch.float4_e2m1fn_x2``
        # (one byte holds two 4-bit values, so the shape is unchanged).
        return tensor.view(torch.float4_e2m1fn_x2)

    def query_scale_view(self, scale: torch.Tensor) -> torch.Tensor:
        """Reshape one query scale row into the operator's (D/64, 2) pair."""
        if not self.mxfp4:
            return scale
        if tuple(scale.shape[-2:]) != (MX_E8M0_SCALE_PACK, MX_E8M0_SCALE_PACK):
            # The CANN MX quantizer already returns the (2, 2) pair layout;
            # the Triton packer hands back the flat four bytes.
            scale = scale.unflatten(-1, (MX_E8M0_SCALE_PACK, MX_E8M0_SCALE_PACK))
        return scale.view(self.scale_op_dtype)

    def key_scale_view(self, scale: torch.Tensor) -> torch.Tensor:
        """Reshape one key scale row into the operator's last two axes.

        The A5 MXFP4 operator requires the E8M0 dtype for both scales even
        though the cache stores them as raw bytes.
        """
        if not self.mxfp4:
            return scale
        return scale.unflatten(-1, (MX_E8M0_SCALE_PACK, MX_E8M0_SCALE_PACK)).view(self.scale_op_dtype)


FP8_INDEXER_LAYOUT = DSAIndexerLayout(
    name="fp8",
    data_dtype=torch.float8_e4m3fn,
    scale_dtype=torch.float32,
    scale_dim=1,
    data_head_size=INDEX_HEAD_DIM,
    quant_mode=QUANT_MODE_FP8,
)
INT8_INDEXER_LAYOUT = DSAIndexerLayout(
    name="int8",
    data_dtype=torch.int8,
    scale_dtype=torch.float16,
    scale_dim=1,
    data_head_size=INDEX_HEAD_DIM,
    quant_mode=QUANT_MODE_INT8,
)
MXFP4_INDEXER_LAYOUT = DSAIndexerLayout(
    name="mxfp4",
    data_dtype=torch.uint8,
    scale_dtype=torch.uint8,
    scale_dim=INDEX_HEAD_DIM // MXFP4_BLOCK_SIZE,
    data_head_size=INDEX_HEAD_DIM // 2,
    quant_mode=QUANT_MODE_MXFP4,
    mxfp4=True,
)

# Layouts each Ascend family implements today. "auto" resolves to the first
# entry, so adding a format never changes an existing deployment's default.
_A5_LAYOUTS = {"fp8": FP8_INDEXER_LAYOUT, "mxfp4": MXFP4_INDEXER_LAYOUT}
_A3_LAYOUTS = {"int8": INT8_INDEXER_LAYOUT}


def resolve_dsa_indexer_layout(vllm_config: VllmConfig, *, supports_a5: bool | None = None) -> DSAIndexerLayout:
    """Resolve ``indexer_kv_dtype`` against the formats this device implements.

    ``supports_a5`` lets the model layer pass the hardware answer it already
    computed; ``None`` asks the hardware profile here. Any request the device
    cannot serve (including ``mxfp4`` on A3) fails at model construction with
    the supported values, instead of surfacing later as an ACLNN dtype error.
    """
    if supports_a5 is None:
        from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

        supports_a5 = get_current_hardware_profile().supports(HardwareCapability.DSV4_COMPRESSED_CACHE)
    layouts = _A5_LAYOUTS if supports_a5 else _A3_LAYOUTS
    default_name = next(iter(layouts))
    requested = vllm_config.attention_config.resolve_indexer_kv_dtype(default_name)
    layout = layouts.get(requested)
    if layout is None:
        raise ValueError(
            f"indexer_kv_dtype={requested!r} is not supported by the DeepSeek V4 "
            f"indexer on this platform (expected one of {tuple(layouts)})."
        )
    return layout


def layout_from_indexer_spec(spec: object) -> DSAIndexerLayout:
    """Recover the layout from a bound indexer cache spec.

    Metadata builders see the cache spec, not the model config; deriving the
    operator mode here keeps the producer and the consumer of the QLI metadata
    on the same quantization contract.
    """
    dtype = getattr(spec, "dtype", None)
    scale_dtype = getattr(spec, "scale_dtype", None)
    scale_dim = getattr(spec, "scale_dim", 0)
    head_size = getattr(spec, "head_size", 0)
    if dtype == MXFP4_INDEXER_LAYOUT.data_dtype and scale_dtype == MXFP4_INDEXER_LAYOUT.scale_dtype:
        if scale_dim != MXFP4_INDEXER_LAYOUT.scale_dim or head_size != MXFP4_INDEXER_LAYOUT.data_head_size:
            raise ValueError(
                "MXFP4 indexer cache spec must have "
                f"{MXFP4_INDEXER_LAYOUT.data_head_size} data bytes and {MXFP4_INDEXER_LAYOUT.scale_dim} "
                f"scale bytes per row, got {head_size} and {scale_dim}"
            )
        return MXFP4_INDEXER_LAYOUT
    for layout in (FP8_INDEXER_LAYOUT, INT8_INDEXER_LAYOUT):
        if dtype == layout.data_dtype and scale_dtype == layout.scale_dtype and scale_dim == layout.scale_dim:
            return layout
    raise ValueError(
        "Unsupported DeepSeek V4 indexer cache spec for quantization: "
        f"dtype={dtype}, scale_dtype={scale_dtype}, scale_dim={scale_dim}"
    )

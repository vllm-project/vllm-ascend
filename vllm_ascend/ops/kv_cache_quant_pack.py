# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pack selected KV rows on Ascend A2 without changing the attention cache."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@lru_cache(maxsize=1)
def _load_packer():
    if get_ascend_device_type() != AscendDeviceType.A2:
        raise RuntimeError("MX KV export requires Ascend A2")
    library = Path(__file__).resolve().parents[1] / "libkv_cache_quant_pack.so"
    if not library.is_file():
        raise RuntimeError("MX KV packer is unavailable. Build the Ascend A2 custom operators with bisheng.")
    torch.ops.load_library(str(library))
    return torch.ops._C_ascend.quantize_and_pack_kv_cache.default


def quantize_and_pack_kv_cache(
    src: torch.Tensor,
    *,
    layout: Literal["mxfp4_g16_bf16", "mxfp8_g32_bf16", "mxfp4_g32_e8m0"],
    offsets: list[int],
    rows: list[int],
    scale_offsets: list[int] | None = None,
) -> torch.Tensor:
    """Quantize KV spans in software on A2 and return a new flat uint8 tensor.

    Pass a contiguous 1-D uint8 view of the cache. All offsets are byte
    offsets from the start of this view. Each offsets[i] selects rows[i]
    consecutive rows (1 to 128). Spans are packed in the requested order.
    Keep the source stable until the current NPU stream finishes reading it.
    Use eager execution with finite values and scales.

    The layout specifies the output format, group size and scale encoding.
    For 512 BF16 values per row, omit scale_offsets. Scales follow the codes
    in each row. Both layouts round to nearest, ties to even. Full pages
    (128 rows, also 64 for G16) must start at a 32-byte aligned address.

    * mxfp4_g16_bf16 uses E2M1 with 32 BF16 scales (320 bytes per row).
      Group peaks below 2**-124 produce a zero scale.
    * mxfp8_g32_bf16 uses E4M3 with 16 BF16 scales (544 bytes per row).
      The minimum scale is 2**-22.

    For mxfp4_g32_e8m0, each row holds 128 INT8 keys and one FP16 scale
    in a separate plane. Supply one scale_offsets entry per span. Both
    addresses must be 2-byte aligned. Restored keys round to BF16 before
    requantization. E2M1 ties select the smaller magnitude. Each span stores
    all code rows (64 bytes each), then all E8M0 scale rows (4 bytes each).

    In each E2M1 pair the first value occupies the low nibble.
    """
    return _load_packer()(
        src, layout=layout, offsets=offsets, rows=rows, scale_offsets=[] if scale_offsets is None else scale_offsets
    )

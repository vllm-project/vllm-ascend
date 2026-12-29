# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pack selected KV rows on Ascend A2 without changing the attention cache."""

from functools import lru_cache
from pathlib import Path

import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@lru_cache(maxsize=1)
def _load_packer():
    if get_ascend_device_type() != AscendDeviceType.A2:
        raise RuntimeError("MX KV export requires Ascend A2")
    library = Path(__file__).resolve().parents[1] / "liba2_mx_kv_ops.so"
    if not library.is_file():
        raise RuntimeError("MX KV packer is unavailable. Build the Ascend A2 custom operators with bisheng.")
    torch.ops.load_library(str(library))
    return torch.ops._C_ascend.a2_mx_kv_pack.default


def pack_mx_kv(
    src: torch.Tensor,
    kind: str,
    offsets: list[int],
    rows: list[int],
    scale_offsets: list[int],
) -> torch.Tensor:
    """Pack 1 to 128 valid rows per span from a contiguous 1-D uint8 storage view.

    All offsets are bytes relative to the start of the view. Spans may be
    discontiguous and are concatenated in the requested order. Values and
    scales must be finite. The caller must keep the source stable until the
    current NPU stream finishes reading it. Use eager execution.

    For "long" and "swa", each input row holds 512 BF16 values. Pass an empty
    scale_offsets list. Full pages (128 rows, also 64 for long) require
    32-byte alignment. Each packed row ends with its BF16 scales. Long uses
    E2M1 in groups of 16 (320 bytes per row), SWA E4M3 in groups of 32 (544).
    Long stores a zero scale for group peaks below 2**-124. SWA clamps its
    scale to at least 2**-22. Both use round-to-nearest, ties-to-even.

    For "index", each span has 128 INT8 keys per row and one FP16 scale per
    row in a separate plane. Restored keys round to BF16 before quantization.
    E2M1 ties select the smaller magnitude. Supply a scale offset per span.
    Both offsets must address 2-byte aligned data. Each packed span contains all E2M1
    rows (64 bytes each), then all E8M0 scale rows (4 bytes each, group 32).

    Returns a new flat uint8 tensor on the source device. In each E2M1 pair
    the first value occupies the low nibble.
    """
    return _load_packer()(src, kind, offsets, rows, scale_offsets)

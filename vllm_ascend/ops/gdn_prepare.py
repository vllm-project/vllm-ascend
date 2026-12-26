# SPDX-License-Identifier: Apache-2.0
"""Select the optional Ascend 950 GDN input kernel at layer initialization."""

from functools import cache
from pathlib import Path

import torch


@cache
def load_prepare():
    library = Path(__file__).resolve().parents[1] / "libgdn_prepare.so"
    if not library.is_file():
        raise RuntimeError("Build the Ascend 950 GDN preparation library before enabling enable_gdn_ascendc_prepare")
    torch.ops.load_library(str(library))
    return torch.ops.vllm_ascend.gdn_ascendc_prepare.default


def use_ascendc_prepare(layer, enabled: bool) -> bool:
    if not enabled or layer.gqa_interleaved_layout or layer.head_k_dim != 128 or layer.head_v_dim != 128:
        return False
    hk, hv = layer.num_k_heads, layer.num_v_heads
    if not (0 < hk <= hv <= 48 * layer.tp_size and hk % layer.tp_size == 0 and hv % hk == 0):
        return False
    load_prepare()
    return True

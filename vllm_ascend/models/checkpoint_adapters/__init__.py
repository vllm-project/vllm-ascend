# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Model-owned checkpoint naming contracts used by quantization loaders."""

from .minimax import minimax_quant_prefix_candidates

_QUANT_PREFIX_ADAPTERS = {
    "minimax": minimax_quant_prefix_candidates,
    "minimax_m2": minimax_quant_prefix_candidates,
}


def get_quant_prefix_candidates(model_type: str, prefix: str, *, is_moe: bool) -> tuple[str, ...]:
    adapter = _QUANT_PREFIX_ADAPTERS.get(model_type)
    if adapter is None:
        return (prefix,)
    return adapter(prefix, is_moe=is_moe)

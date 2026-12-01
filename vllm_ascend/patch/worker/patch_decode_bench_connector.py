# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Use in-place zeroing for packed uint8 KV caches in DecodeBenchConnector.

Upstream ``DecodeBenchConnectorWorker._fill_tensor`` fills non-floating-point
caches (such as packed ``torch.uint8`` FP4 KV caches) via ``view.fill_(0)``.
On Ascend, ``aclnnInplaceFillScalar`` for ``uint8`` falls back to ``AI_CPU``
(~50 ms per 1.65 GiB layer on Ascend 950DT), whereas ``view.zero_()`` runs on
``AI_VECTOR_CORE`` (~0.57 ms, ~89x faster) and matches FP8 fill latency.
"""

from __future__ import annotations

from functools import wraps

import torch
from vllm.logger import logger


def _patch_decode_bench_connector() -> None:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnectorWorker
    except ImportError:
        return

    original_fill = getattr(DecodeBenchConnectorWorker, "_fill_tensor", None)
    if original_fill is None or getattr(original_fill, "_ascend_uint8_zero_patched", False):
        return

    @wraps(original_fill)
    def _fill_tensor(
        self,
        kv_cache: torch.Tensor,
        fill_mean: float,
        fill_std: float,
        fill_dtype: torch.dtype,
    ) -> None:
        if fill_dtype != torch.uint8:
            original_fill(self, kv_cache, fill_mean, fill_std, fill_dtype)
            return
        if fill_mean or fill_std:
            logger.warning_once(
                "DecodeBenchConnector: %s KV caches do not hold plain floating-point values; filling them with zeros.",
                fill_dtype,
            )
        view = kv_cache.view(fill_dtype)
        if view.numel() > 0:
            view.zero_()

    _fill_tensor._ascend_uint8_zero_patched = True  # type: ignore[attr-defined]
    DecodeBenchConnectorWorker._fill_tensor = _fill_tensor  # type: ignore[method-assign]


_patch_decode_bench_connector()

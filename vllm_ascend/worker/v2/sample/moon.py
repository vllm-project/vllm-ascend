# SPDX-License-Identifier: Apache-2.0

import torch

from vllm_ascend.worker.v2.sample.moon_dispatch import SMALL_MAX_K, is_moon_tracing, supports_moon_inputs

_DMA_ALIGNMENT_BYTES = 32
_STATUS_WORDS = _DMA_ALIGNMENT_BYTES // 4


def moon_or_stock(logits, k, p, stock, *, batch_invariant: bool, mask_value=float("-inf"), has_topp_only_rows=True):
    """Retry the full batch on original logits on the enabled NPU route.

    Pass the registered apply_top_k_top_p as stock. The private NPU helper
    lacks the mask_value argument required for custom fills.
    """

    def fallback():
        return stock(logits, k, p, mask_value=mask_value, has_topp_only_rows=has_topp_only_rows)

    if (
        batch_invariant
        or mask_value != float("-inf")
        or torch.compiler.is_compiling()
        or is_moon_tracing(logits, k, p)
        or logits.device.type != "npu"
        or logits.ndim != 2
        or not supports_moon_inputs(logits, k, p, logits.device, logits.shape[0])
    ):
        return fallback()
    op = getattr(torch.ops._C_ascend, "_try_moon", None)
    capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    with torch.npu.device(logits.device):
        if op is None or capturing is None or capturing():
            return fallback()
        output, state = op(logits, k, p)
        flags = state[: _STATUS_WORDS * logits.shape[0]].view(-1, _STATUS_WORDS).cpu().tolist()
        if all(1 <= row[0] <= SMALL_MAX_K and row == [row[0]] * _STATUS_WORDS for row in flags):
            return output
        return fallback()

# SPDX-License-Identifier: Apache-2.0
"""Experimental eager small-K filter. The caller supplies the original NPU route."""

import torch

_DMA_ALIGNMENT_BYTES = 32
_STATUS_WORDS = _DMA_ALIGNMENT_BYTES // 4  # One block of int32 per row, before scratch.
_MAX_COUNT = 31  # The final shortlist slot is reserved for a lower witness.


def moon_or_stock(logits, k, p, stock, *, batch_invariant: bool, mask_value=float("-inf"), has_topp_only_rows=True):
    """Retry the full batch on original logits on the enabled NPU route.

    Pass the registered apply_top_k_top_p as stock. The private NPU helper
    lacks the mask_value argument required for custom fills.
    """

    def fallback():
        return stock(logits, k, p, mask_value=mask_value, has_topp_only_rows=has_topp_only_rows)

    if (
        batch_invariant
        or k is None
        or mask_value != float("-inf")
        or torch.compiler.is_compiling()
        or logits.device.type != "npu"
        or logits.requires_grad
        or logits.ndim != 2
        or logits.shape[1] != 248320
        or not 1 <= logits.shape[0] <= 128
        or logits.dtype != torch.float32
        or k.dtype != torch.int32
        or k.shape != (logits.shape[0],)
        or (p is not None and (p.dtype != torch.float32 or p.shape != k.shape))
        or any(
            t.device != logits.device or not t.is_contiguous() or t.data_ptr() % _DMA_ALIGNMENT_BYTES
            for t in (logits, k, p)
            if t is not None
        )
    ):
        return fallback()
    op = getattr(torch.ops._C_ascend, "_try_moon", None)
    capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    with torch.npu.device(logits.device):
        if op is None or capturing is None or capturing():
            return fallback()
        output, state = op(logits, k, p)
        # One eager host wait per batch. Do not copy scratch or inspect logits on the host.
        flags = state[: _STATUS_WORDS * logits.shape[0]].view(-1, _STATUS_WORDS).cpu().tolist()
        if all(1 <= row[0] <= _MAX_COUNT and row == [row[0]] * _STATUS_WORDS for row in flags):
            return output
        return fallback()

# SPDX-License-Identifier: Apache-2.0
"""Test only. Trace the metadata inputs before asynchronous submission."""

import logging

import torch

log = logging.getLogger("vllm.ascend.ckpt")


def install():
    ns = torch.ops._C_ascend
    op = ns.npu_quant_lightning_indexer_v2_metadata
    calls = 0

    def wrapper(*args, **kwargs):
        nonlocal calls
        if torch.npu.is_current_stream_capturing() or calls >= 12:
            return op(*args, **kwargs)
        calls += 1
        torch.npu.synchronize()
        traced = {}
        for key, val in kwargs.items():
            if isinstance(val, torch.Tensor):
                traced[key] = (hex(val.data_ptr()), val.cpu().flatten()[:10].tolist())
            else:
                traced[key] = val
        log.warning("QLI inputs %d %s", calls, traced)
        output = op(*args, **kwargs)
        torch.npu.synchronize()
        log.warning("QLI result %d %s", calls, output.cpu()[:12].tolist())
        return output

    ns.npu_quant_lightning_indexer_v2_metadata = wrapper

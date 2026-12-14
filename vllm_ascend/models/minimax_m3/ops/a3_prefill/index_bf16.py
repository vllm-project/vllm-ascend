# SPDX-License-Identifier: Apache-2.0
"""BF16 pagewise P score. Reuse the C8 queue ABI, keep the normal BF16 attention path."""

import ctypes
from pathlib import Path

import torch

from vllm_ascend.models.minimax_m3.ops.a3_prefill.index import END, WORKSPACE, B, N, W, _table, _valid

_library = Path(__file__).with_name("bf25.so")
_bf16 = ctypes.CDLL(str(_library))


def msa_bf16(ptrs, chunks):
    from vllm_ascend.models.minimax_m3.ops.a3_prefill.queue import P, q

    q.submit_m(_bf16.launch_msa, torch.npu.current_stream().npu_stream, (P * 11)(*ptrs), chunks)


def try_bf16_score(p, iq, kv, mask):
    if iq.device.type != "npu" or iq.device.index != torch.npu.current_device():
        return None
    import torch_npu

    return _run(p, iq, kv, mask, msa_bf16, torch_npu.get_npu_format)


def _run(p, iq, kv, mask, enqueue, fmt):
    dev = iq.device
    if mask is None or mask.device != dev or mask.dtype != torch.int8 or mask.shape != (2048, 2048):
        return None
    if isinstance(kv, (tuple, list)):
        if len(kv) != 1:
            return None
        kv = kv[0]
    if kv.ndim != 3 or not END <= kv.shape[0] < 2**31 // (B * B):
        return None
    k = kv.unsqueeze(2)
    table, cu, lengths, first = p.pages
    specs = (
        (iq, torch.bfloat16, (N, 1, B)),
        (k, torch.bfloat16, (k.shape[0], B, 1, B)),
        (table, torch.int32, (B, W)),
        (cu, torch.int32, (B + 1,)),
        (lengths, torch.int32, (B,)),
        (first, torch.int32, (B,)),
    )
    if not all(_valid(t, dev, dtype, shape, fmt) for t, dtype, shape in specs):
        return None
    table = _table(p, k.shape[0])
    if table is None or not _valid(table, dev, torch.int32, (B, W), fmt):
        return None
    scores = torch.empty((N, W), dtype=torch.float32, device=dev)
    ids = torch.empty((1, N, 16), dtype=torch.int32, device=dev)
    scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device=dev)
    if any(t.data_ptr() % 32 or fmt(t) not in (0, 2) for t in (scores, ids, scratch)):
        return None
    # No scale reads in BF16. The two unused slots mirror the verified probe.
    inputs = (iq, k, iq, k, table, cu, lengths, first, scores, ids, scratch)
    enqueue([t.data_ptr() for t in inputs], 2)
    return ids, scratch[-4 * N :].view(torch.int32).view(1, N)

# SPDX-License-Identifier: Apache-2.0
"""C8 local PP4 prefill, with the A3 PA_BBND padded-stride build only."""

import torch

from vllm_ascend.models.minimax_m3.ops.a3_prefill.queue import gbsa

_N = 16384
_WIDTH = 1040


class _FullPrefill(dict):
    """Batch-local GBSA schedule cache. A plain dict always uses the native op."""

    def __init__(self, batch, counts):
        super().__init__()
        self.batch = batch
        self.counts = counts


def _a3():
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_current_hardware_profile, get_hardware_profile

    return get_current_hardware_profile() is get_hardware_profile(AscendDeviceType.A3)


def prefill_cache(config, prefill, query_lens_cpu, kv_lens_cpu):
    """Call only in no-decode, full-count builder after c8_full_counts is created."""
    pc = config.parallel_config
    counts = prefill.c8_full_counts
    if (
        pc.tensor_parallel_size != 4
        or pc.pipeline_parallel_size != 4
        or config.kv_transfer_config is not None
        or not config.model_config.enforce_eager
        or counts is None
        or counts.shape != (1, _N)
        or query_lens_cpu.device.type != "cpu"
        or kv_lens_cpu.device.type != "cpu"
        or query_lens_cpu.ndim != 1
        or query_lens_cpu.numel() not in (2, 3)
        or kv_lens_cpu.shape != query_lens_cpu.shape
        or not _a3()
    ):
        return {}
    # Existing host copies from the metadata builder, never read device values.
    qlens, ends = query_lens_cpu.tolist(), kv_lens_cpu.tolist()
    if sum(qlens) != _N or min(qlens) <= 0 or max(ends) != 131072:
        return {}
    if any(end - q < 16 * 128 for q, end in zip(qlens, ends, strict=True)):
        return {}
    return _FullPrefill(len(qlens), counts)


def try_prefill(
    cache,
    q,
    key,
    value,
    indices,
    counts,
    meta,
    cu,
    seq,
    table,
    qs,
    ks,
    vs,
    ps,
    *,
    full_count_prefill,
    indices_are_sorted,
    sm_scale,
    block_size,
    num_kv_heads,
    quant_mode,
    softmax_precision,
):
    """Return BF16 output on a match, None to continue through existing CANN call."""
    if (
        type(cache) is not _FullPrefill
        or not full_count_prefill
        or not indices_are_sorted
        or counts is not cache.counts
        or q.device.type != "npu"
        or type(sm_scale) is not float
        or sm_scale != 128**-0.5
        or (block_size, num_kv_heads, quant_mode, softmax_precision) != (128, 1, 7, 0)
        or key.ndim != 4
    ):
        return None
    b = cache.batch
    pages = key.shape[0]
    specs = (
        (q, torch.int8, (_N, 16, 128)),
        (key, torch.int8, (pages, 128, 1, 128)),
        (value, torch.int8, (pages, 128, 1, 128)),
        (indices, torch.int32, (1, _N, 16)),
        (counts, torch.int32, (1, _N)),
        (meta, torch.int32, (1024,)),
        (cu, torch.int64, (b + 1,)),
        (seq, torch.int32, (b,)),
        (table, torch.int32, (b, _WIDTH)),
        (qs, torch.float32, (_N, 16)),
        (ks, torch.float32, (pages, 1, 128)),
        (vs, torch.float32, (1, 128)),
        (ps, torch.float32, (1,)),
    )
    ptrs = []
    for i, (x, dtype, shape) in enumerate(specs):
        if x is None or x.shape != shape or x.dtype != dtype or x.device != q.device:
            return None
        if i not in (1, 2, 10) and not x.is_contiguous():
            return None
        ptrs.append(x.data_ptr())
    if (
        pages < 1024
        or key.stride() != (33280, 128, 128, 1)
        or value.stride() != (33280, 128, 128, 1)
        or ks.stride(0) != 8320
        or ks.stride(2) != 1
        or ptrs[2] - ptrs[1] != 16384
        or ptrs[10] - ptrs[1] != 32768
        or any(p % 32 for p in ptrs)
    ):
        return None
    output = q.new_empty(q.shape, dtype=torch.bfloat16)
    workspace = q.new_empty((16 << 20,), dtype=torch.uint8)
    ptrs[9:9] = [output.data_ptr(), workspace.data_ptr()]
    # Both schedule construction and GBSA omit is_consistent_topk.
    # The CANN 9.3.0.P253 Python wrapper defaults it to False.
    gbsa(ptrs, b, _WIDTH, 0)
    return output

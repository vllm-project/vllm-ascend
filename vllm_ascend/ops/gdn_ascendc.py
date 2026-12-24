# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend 950 GDN decode. The operator validates packed pages on the host."""

from functools import cache
from pathlib import Path

import torch
from vllm.utils.torch_utils import async_tensor_h2d


@cache
def load_append():
    library = Path(__file__).resolve().parents[1] / "libgdn_replay.so"
    if not library.is_file():
        raise RuntimeError("Build csrc/attention/recurrent_gdn_leapquant for Ascend 950 before selecting ascendc")
    torch.ops.load_library(str(library))
    return torch.ops.vllm_ascend.gdn_ascendc_append.default


def _metadata(x):
    if x.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer GDN metadata")
    return x.int().contiguous()


@cache
def _packed_op():
    load_append()
    return torch.ops.vllm_ascend.gdn_ascendc_packed.default


def packed_append(pool, indices, lengths, block_size, qkv, a, b, output, log_a, bias, positions, ring):
    """Append raw BF16 gate projections and FLA QKV without a Python split."""
    return _packed_op()(
        pool, _metadata(indices), _metadata(lengths), block_size, qkv, a, b, output, log_a, bias, positions, *ring
    )


def project_and_append(
    pool,
    indices,
    lengths,
    block_size,
    q,
    k,
    v,
    g,
    beta,
    a_log=None,
    dt_bias=None,
    positions=None,
    *,
    output=None,
    ring,
):
    """Append one token per live page. MRV2 may supply immutable known positions.

    Omit positions for cold or unknown rows. Active slots must be unique.
    Flush all marked rows before reuse. No host reads of device metadata.
    """
    if output is None:
        output = v.new_empty(v.shape[1:])
    q, k, v = (x if x.stride()[-2:] == (128, 1) else x.contiguous() for x in (q, k, v))
    if a_log is None and beta.dtype == torch.bfloat16:
        beta = beta.float()
    append = torch.ops.vllm_ascend.gdn_ascendc_append.default if torch.compiler.is_compiling() else load_append()
    due = append(
        pool,
        _metadata(indices),
        _metadata(lengths),
        block_size,
        q,
        k,
        v,
        g.contiguous(),
        beta.contiguous(),
        output,
        a_log,
        dt_bias,
        positions,
        *ring,
    )
    return output.unsqueeze(0), due


def refit(pending, rows=None, *, known_due=False):
    """Commit a group of independent ReplaySSM layers."""
    if not torch.compiler.is_compiling():
        load_append()
    layout = pending[0][0]
    if any(item[0] != layout for item in pending):
        raise ValueError("Expected a common GDN layout for checkpoint fitting")
    masks = [item[4].contiguous() for item in pending]
    torch.ops.vllm_ascend.gdn_ascendc_refit.default(
        [item[2] for item in pending],
        [_metadata(item[3]) for item in pending],
        masks,
        [item[1] for item in pending],
        layout.key_heads,
        layout.value_heads,
        rows,
        known_due,
        [item[5] for item in pending],
        pending[0][6],
    )


def direct_prefill(pool, indices, basis, meta, q, k, v, g, beta, initial):
    """Run A5 FLA chunk32 and write compact checkpoints without a dense final tensor."""
    # This descriptor is shared by all GDN layers. Keep original segment IDs:
    # the epilogue skips empty sequences without changing their checkpoints.
    if meta.direct_cu_seqlens is None:
        # A blocking host copy here can drain the previous prefill chunk.
        # Enqueue the copy on the same stream as the first FLA consumer.
        meta.direct_cu_seqlens = async_tensor_h2d(list(meta.cu_seqlens_host), device=pool.device, dtype=torch.int64)
    return torch.ops.vllm_ascend.gdn_ascendc_prefill.default(
        pool,
        _metadata(indices),
        basis,
        meta.direct_cu_seqlens,
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        g.transpose(1, 2).float().contiguous(),
        beta.transpose(1, 2).to(v.dtype).contiguous(),
        initial.contiguous(),
        k.shape[-1] ** -0.5,
    )

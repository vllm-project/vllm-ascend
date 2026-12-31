# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Dispatch the A3 mixed-core kernel for packed C8 attention without RoPE.

The kernel requires 16 BF16 query heads of width 512 and 128-token cache
pages. The native binding checks tensor layouts and the supported ranges
(1 <= T <= 1024, 1 <= k_cols <= 4096) before allocating launch workspace.
"""

from functools import partial
from importlib.resources import files

import torch
import torch_npu
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend import envs as ascend_envs
from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc
from vllm_ascend.utils import enable_custom_op

_BLOCK_SIZE = 128
_READY_OPS = {}


def _is_stream_capturing() -> bool:
    try:
        if is_forward_context_available() and getattr(get_forward_context(), "capturing", False):
            return True
        return torch_npu.npu.is_current_stream_capturing()
    except Exception:
        # Unknown capture state must not trigger library loading.
        return True


def preload_sfa_nope512_a3(device: torch.device) -> bool:
    """Resolve the op and core limits. Native capture also requires one eager launch."""
    if not ascend_envs.VLLM_ASCEND_SFA_NOPE512 or device.type != "npu":
        return False
    if device.index is None:
        device = torch.device("npu", torch_npu.npu.current_device())
    if device.index in _READY_OPS:
        return True
    with torch_npu.npu.device(device):
        if _is_stream_capturing():
            return False
        try:
            device_type = device_type_from_runtime_soc(int(torch_npu.npu.get_soc_version()))
        except RuntimeError:
            return False
        if device_type != AscendDeviceType.A3 or not enable_custom_op():
            return False
        try:
            torch.ops.load_library(str(files("vllm_ascend") / "libglm5next_sfa_nope512_ops.so"))
        except OSError:
            return False
        ops = torch.ops._C_ascend
        forward = getattr(ops, "glm5next_sfa_nope512_forward", None)
        warmup = getattr(ops, "glm5next_sfa_nope512_warmup_device", None)
        if forward is None or warmup is None or not warmup(device.index):
            return False

    _READY_OPS[device.index] = forward
    return True


def try_sfa_nope512_a3(
    query, kv, sparse_indices, block_table, seq_q, seq_kv, scale, sparse_mode
) -> torch.Tensor | None:
    if query.device.type != "npu" or torch.compiler.is_compiling():
        return None
    op = _READY_OPS.get(query.device.index)
    if op is None:
        return None
    return op(query, kv, sparse_indices, block_table, seq_q, seq_kv, scale, sparse_mode)


def _execute_sfa(
    stock,
    impl,
    query,
    query_rope,
    kv_cache,
    topk_indices,
    metadata,
    seq_q,
    seq_kv,
    *,
    block_table=None,
    sparse_mode=3,
    return_lse=False,
):
    if not return_lse:
        out = try_sfa_nope512_a3(
            query,
            kv_cache[0],
            topk_indices,
            metadata.block_table if block_table is None else block_table,
            seq_q,
            seq_kv,
            impl.scale,
            sparse_mode,
        )
        if out is not None:
            return out

    return stock(
        impl,
        query,
        query_rope,
        kv_cache,
        topk_indices,
        metadata,
        seq_q,
        seq_kv,
        block_table=block_table,
        sparse_mode=sparse_mode,
        return_lse=return_lse,
    )


def _store_parallel_kv(
    stock,
    store,
    k_pe,
    k_nope,
    knope_scale,
    fused_kv_no_split,
    kv_ag_handles,
    kv_cache,
    slot_mapping_sfa,
    attn_metadata,
    full_gather_o_proj_enabled,
):
    if k_nope.device.index in _READY_OPS and store(k_nope, knope_scale, slot_mapping_sfa, kv_cache[0]):
        return k_pe, k_nope
    return stock(
        k_pe,
        k_nope,
        knope_scale,
        fused_kv_no_split,
        kv_ag_handles,
        kv_cache,
        slot_mapping_sfa,
        attn_metadata,
        full_gather_o_proj_enabled,
    )


def bind_sfa_nope512_a3(impl) -> None:
    """Select fast dispatch once for an opted-in packed NoPE attention layer."""
    if not _READY_OPS or impl.sfa_qsfa_tile_size != _BLOCK_SIZE:
        return

    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    impl._call_sfa_kernel = partial(_execute_sfa, impl._call_sfa_kernel)
    name = "_store_dcp_local_kv" if hasattr(impl, "_store_dcp_local_kv") else "_store_parallel_kv"
    stock = getattr(impl, name)
    # DSA-CP already stores packed rows from the gather.
    if stock.__func__ is AscendSFAImpl._store_parallel_kv:
        from vllm_ascend.attention.glm53_nope_cache_store import try_store_nope_packed_c8

        setattr(impl, name, partial(_store_parallel_kv, stock, try_store_nope_packed_c8))

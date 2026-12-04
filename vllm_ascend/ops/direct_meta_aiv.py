# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Pure vector-core Ascend 910C decode metadata preparation kernel bridge.

Opt-in via VLLM_ASCEND_DIRECT_META_AIV ("0" default, "1" enabled).
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from importlib.resources import files
from typing import Any

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available

import vllm_ascend.envs as ascend_envs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc
from vllm_ascend.utils import enable_custom_op

_DEFAULT_GET_FORWARD_CONTEXT = get_forward_context

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only unit test environments
    torch_npu = None  # type: ignore[assignment]

_MAX_GDN_GROUPS = 4
_OVERFLOW_FLOATS = 16
_MAX_FUSED_SLOT_MAPPING_TOKENS = 32768

_INIT_LOCK = threading.Lock()
_READY_DEVICES: set[int] = set()
_IS_A3_CACHE: dict[int, bool] = {}
_OVERFLOW_BUFS: dict[tuple[int, int], torch.Tensor] = {}


def is_direct_meta_aiv_enabled() -> bool:
    return bool(ascend_envs.VLLM_ASCEND_DIRECT_META_AIV)


def _get_native_op(name: str, *, capturing: bool = False) -> Any | None:
    ns = getattr(torch.ops, "_C_ascend", None)
    op = getattr(ns, name, None) if ns is not None else None
    if op is not None:
        return op
    if capturing or not is_direct_meta_aiv_enabled() or not enable_custom_op():
        return None
    try:
        torch.ops.load_library(str(files("vllm_ascend") / "libglm5next_direct_meta_aiv_ops.so"))
    except OSError:
        return None
    ns = getattr(torch.ops, "_C_ascend", None)
    return getattr(ns, name, None) if ns is not None else None


def _is_a3_device(dev_idx: int, *, capturing: bool) -> bool:
    cached = _IS_A3_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if capturing or torch_npu is None:
        return False
    try:
        if get_ascend_device_type() != AscendDeviceType.A3:
            _IS_A3_CACHE[dev_idx] = False
            return False
    except Exception:
        pass
    try:
        runtime_soc = int(torch_npu.npu.get_soc_version())
    except Exception:
        return False
    try:
        is_a3 = device_type_from_runtime_soc(runtime_soc) == AscendDeviceType.A3
    except RuntimeError:
        is_a3 = False
    _IS_A3_CACHE[dev_idx] = is_a3
    return is_a3


def _is_capturing(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "npu":
        return False
    try:
        if get_forward_context is not _DEFAULT_GET_FORWARD_CONTEXT or is_forward_context_available():
            fwd_ctx = get_forward_context()
            if getattr(fwd_ctx, "capturing", False):
                return True
    except (AssertionError, ImportError):
        pass
    except Exception:
        return True
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        return False
    dev_idx = device.index if (device is not None and device.type == "npu") else None
    if dev_idx is None or dev_idx not in _READY_DEVICES:
        is_init = getattr(npu_mod, "is_initialized", None)
        if callable(is_init):
            try:
                if not is_init():
                    return False
            except Exception:
                return True
    cap_fn = getattr(npu_mod, "is_current_stream_capturing", None)
    if not callable(cap_fn):
        return False
    try:
        if device is not None and device.type == "npu":
            cur_dev = npu_mod.current_device()
            target_dev = dev_idx if dev_idx is not None else cur_dev
            if target_dev != cur_dev:
                with npu_mod.device(target_dev):
                    return bool(cap_fn())
        return bool(cap_fn())
    except Exception:
        # Fail closed: if capture state cannot be queried safely, treat as capturing.
        return True


def _ensure_ready(dev: torch.device, *, capturing: bool | None = None) -> torch.Tensor | None:
    if dev.type != "npu" or torch_npu is None or torch.compiler.is_compiling():
        return None
    dev_idx = dev.index
    if capturing is False and dev_idx is not None and dev_idx in _READY_DEVICES and _IS_A3_CACHE.get(dev_idx):
        get_cur_stream = getattr(getattr(torch_npu, "_C", None), "_npu_getCurrentStream", None)
        if callable(get_cur_stream):
            stream_id, stream_dev_idx, _ = get_cur_stream(dev_idx)
            ovf = _OVERFLOW_BUFS.get((int(stream_dev_idx), int(stream_id)))
            if ovf is not None:
                return ovf
    dev_idx = int(dev_idx if dev_idx is not None else torch.npu.current_device())
    if capturing is None:
        capturing = _is_capturing(dev)
    if not _is_a3_device(dev_idx, capturing=capturing):
        return None
    if capturing:
        if dev_idx not in _READY_DEVICES:
            return None
        with torch.inference_mode(False), torch.no_grad():
            ovf = torch.empty(_OVERFLOW_FLOATS, dtype=torch.float32, device=dev)
        return ovf if (ovf.data_ptr() & 63) == 0 else None
    # Warm/allocate overflow scratch BEFORE ensure_op(dev_idx) so the target
    # device's ACL runtime context is initialized even in a fresh process.
    get_cur_stream = getattr(getattr(torch_npu, "_C", None), "_npu_getCurrentStream", None)
    if callable(get_cur_stream):
        stream_id, stream_dev_idx, _ = get_cur_stream(dev_idx)
        key = (int(stream_dev_idx), int(stream_id))
    else:
        stream = torch.npu.current_stream(dev)
        key = (int(stream.device_index), int(stream.stream_id))
    ovf = _OVERFLOW_BUFS.get(key)
    if ovf is None:
        with _INIT_LOCK:
            ovf = _OVERFLOW_BUFS.get(key)
            if ovf is None:
                with torch.inference_mode(False), torch.no_grad():
                    cand = torch.empty(_OVERFLOW_FLOATS, dtype=torch.float32, device=dev)
                if (cand.data_ptr() & 63) != 0:
                    return None
                _OVERFLOW_BUFS[key] = cand
                ovf = cand
    if dev_idx not in _READY_DEVICES:
        ensure_op = _get_native_op("glm5next_direct_meta_ensure_device_ready", capturing=False)
        if ensure_op is None:
            return None
        with _INIT_LOCK:
            if dev_idx not in _READY_DEVICES:
                if not bool(ensure_op(dev_idx)):
                    return None
                _READY_DEVICES.add(dev_idx)
    return ovf


def prepare_direct_meta_aiv_ready(device: torch.device | None) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    if device is None or device.type != "npu" or _is_capturing(device):
        return False
    return _ensure_ready(device, capturing=False) is not None


def is_direct_prepare_inputs_fused_available(device: torch.device | None) -> bool:
    if not is_direct_meta_aiv_enabled() or device is None or device.type != "npu":
        return False
    capturing = _is_capturing(device)
    if _get_native_op("glm5next_direct_meta_prepare_inputs_fused_v2", capturing=capturing) is None:
        return False
    return _ensure_ready(device, capturing=capturing) is not None


def try_direct_keypool_meta(
    raw_query: torch.Tensor,
    raw_lengths: torch.Tensor,
    raw_positions: torch.Tensor,
    raw_slots: torch.Tensor,
    pos_out: torch.Tensor,
    slot_out: torch.Tensor,
    seq_out: torch.Tensor,
    raw_out: torch.Tensor,
    query_out: torch.Tensor,
    ends_out: torch.Tensor,
    starts_out: torch.Tensor,
    tails_out: torch.Tensor,
    offsets_out: torch.Tensor,
    compact_out: torch.Tensor,
    *,
    n: int,
    tokens: int,
    source: int,
    actual: int,
    pooled_rows: int,
    logical: int,
    ratio: int,
) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = raw_query.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op = _get_native_op("glm5next_direct_meta_keypool_meta", capturing=capturing)
    if op is None:
        return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    return bool(
        op(
            raw_query,
            raw_lengths,
            raw_positions,
            raw_slots,
            pos_out,
            slot_out,
            seq_out,
            raw_out,
            query_out,
            ends_out,
            starts_out,
            tails_out,
            offsets_out,
            compact_out,
            ovf,
            int(n),
            int(tokens),
            int(source),
            int(actual),
            int(pooled_rows),
            int(logical),
            int(ratio),
        )
    )


def try_direct_keypool_tail(
    raw_query: torch.Tensor,
    raw_lengths: torch.Tensor,
    raw_positions: torch.Tensor,
    raw_slots: torch.Tensor,
    pages: torch.Tensor,
    history_out: torch.Tensor,
    writes_out: torch.Tensor,
    state_out: torch.Tensor,
    retained_out: torch.Tensor | None,
    *,
    n: int,
    actual: int,
    pool: int,
    capacity: int,
    page_rows: int,
    width: int,
    speculative: bool,
) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = raw_query.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op = _get_native_op("glm5next_direct_meta_keypool_tail", capturing=capturing)
    if op is None:
        return False
    if speculative and retained_out is None:
        return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    return bool(
        op(
            raw_query,
            raw_lengths,
            raw_positions,
            raw_slots,
            pages,
            history_out,
            writes_out,
            ovf if speculative else state_out,
            retained_out if speculative else ovf,
            ovf,
            int(n),
            int(actual),
            int(pool),
            int(capacity),
            int(page_rows),
            int(width),
            bool(speculative),
        )
    )


def try_direct_gdn_spec_meta(
    qsl_in: torch.Tensor,
    seq_lens: torch.Tensor,
    nat_in: torch.Tensor,
    block_tables: Sequence[torch.Tensor],
    out_qsl: torch.Tensor,
    out_asl: torch.Tensor,
    out_nat: torch.Tensor,
    out_mask: torch.Tensor,
    out_tok_idx: torch.Tensor,
    out_state_indices: Sequence[torch.Tensor],
    *,
    actual_reqs: int,
    graph_reqs: int,
    spec_token_size: int,
    state_width: int,
    block_size: int,
    broadcast_single_col: bool,
    pad_slot_id: int,
    dummy_accepted: int,
    max_seq_len: int | None = None,
) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = qsl_in.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op = _get_native_op("glm5next_direct_meta_gdn_spec_meta", capturing=capturing)
    if op is None:
        return False
    num_groups = len(block_tables)
    if (
        not (1 <= num_groups <= _MAX_GDN_GROUPS)
        or num_groups != len(out_state_indices)
        or block_size < 1
        or max_seq_len is None
        or max_seq_len < 1
    ):
        return False
    max_start_col = (int(max_seq_len) - 1) // block_size
    min_bt_cols = max_start_col + (1 if broadcast_single_col else state_width)
    for bt in block_tables:
        if bt.ndim != 2 or bt.shape[1] < min_bt_cols:
            return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    bt0 = block_tables[0]
    bt1 = block_tables[1] if num_groups > 1 else block_tables[-1]
    bt2 = block_tables[2] if num_groups > 2 else block_tables[-1]
    bt3 = block_tables[3] if num_groups > 3 else block_tables[-1]
    os0 = out_state_indices[0]
    os1 = out_state_indices[1] if num_groups > 1 else out_state_indices[-1]
    os2 = out_state_indices[2] if num_groups > 2 else out_state_indices[-1]
    os3 = out_state_indices[3] if num_groups > 3 else out_state_indices[-1]
    return bool(
        op(
            qsl_in,
            seq_lens,
            nat_in,
            bt0,
            bt1,
            bt2,
            bt3,
            out_qsl,
            out_asl,
            out_nat,
            out_mask,
            out_tok_idx,
            os0,
            os1,
            os2,
            os3,
            ovf,
            int(num_groups),
            int(actual_reqs),
            int(graph_reqs),
            int(spec_token_size),
            int(state_width),
            int(block_size),
            bool(broadcast_single_col),
            int(pad_slot_id),
            int(dummy_accepted),
        )
    )


def try_direct_slot_mapping_groups(
    num_reqs: int,
    num_tokens: int,
    max_num_tokens: int,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    block_tables: Sequence[torch.Tensor],
    slot_mappings: Sequence[torch.Tensor],
    block_sizes: Sequence[int],
    circular: Sequence[int],
    *,
    pad_id: int,
) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = query_start_loc.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op = _get_native_op("glm5next_direct_meta_slot_mapping_groups_v2", capturing=capturing)
    if op is None:
        return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    return bool(
        op(
            query_start_loc,
            positions,
            block_tables,
            slot_mappings,
            block_sizes,
            circular,
            ovf,
            num_reqs,
            num_tokens,
            max_num_tokens,
            pad_id,
        )
    )


def try_direct_prepare_inputs_fused(
    num_computed_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    prev_positions: torch.Tensor,
    valid_sampled_token_count: torch.Tensor,
    prev_num_draft_tokens: torch.Tensor,
    cpu_num_computed_tokens: torch.Tensor,
    req_indices: torch.Tensor,
    query_pos: torch.Tensor,
    num_scheduled_tokens: torch.Tensor,
    positions_out: torch.Tensor,
    seq_lens_out: torch.Tensor,
    *,
    num_reqs: int,
    num_tokens: int,
    max_num_tokens: int,
    pad_id: int,
    mamba_post_out: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    block_tables: Sequence[torch.Tensor] = (),
    slot_mappings: Sequence[torch.Tensor] = (),
    block_sizes: Sequence[int] = (),
    circular: Sequence[int] = (),
) -> bool:
    """Dispatch OP5, with optional slot mappings declared as writable tensors."""
    group_count = len(block_tables)
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = num_computed_tokens.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op_name = "glm5next_direct_meta_prepare_inputs_fused_v2"
    op = _get_native_op(op_name, capturing=capturing)
    if op is None:
        return False
    defer_mamba = mamba_post_out is not None
    if group_count > 0 and query_start_loc is None:
        return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    args = (
        num_computed_tokens,
        num_accepted_tokens,
        prev_positions,
        valid_sampled_token_count,
        prev_num_draft_tokens,
        cpu_num_computed_tokens,
        mamba_post_out if mamba_post_out is not None else ovf,
        req_indices,
        query_pos,
        num_scheduled_tokens,
        positions_out,
        seq_lens_out,
        query_start_loc if group_count else ovf,
    )
    return bool(
        op(
            *args,
            block_tables,
            slot_mappings,
            block_sizes,
            circular,
            ovf,
            num_reqs,
            num_tokens,
            max_num_tokens,
            pad_id,
            defer_mamba,
        )
    )

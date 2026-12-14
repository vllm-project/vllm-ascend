# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import os

import numpy as np
import torch
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.distributed import get_pcp_group
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    PAD_SLOT_ID,
    mamba_get_block_table_tensor,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin
from vllm_ascend.ops.triton.fla.utils import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
    prepare_final_chunk_indices,
    prepare_update_chunk_offsets,
)
from vllm_ascend.ops.triton.mamba.gdn_prepare import prepare_gdn
from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is
from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
    tree_snapshot_branches,
)
from vllm_ascend.ops.triton.spec_decode.tree.visit_order import (
    RECOVERSSM_VISIT_ORDER,
    _tree_visit_order_kernel,
)

# Cross-builder dedupe state for the visit-order refresh: (device, slots) ->
# (shared-metadata creation stamp, the order buffer, the branch-index buffer).
_TREE_ORDER_REFRESH_STATE: dict = {}


class _StepOrderStamp:
    """Step-scoped dedupe stamp for builds without a shared tree.

    Mixed prefill+decode steps never get a ``SharedGDNTreeMetadata`` (it
    requires a complete uniform speculative batch), yet every cache group's
    builder still refreshes the same visit order from the same per-step
    parent table.  The per-step model-specific attention metadata carries one
    of these stamps and hands it to every group's ``build()`` via
    ``get_extra_attn_kwargs``, so it is shared across the groups of a step
    and distinct from every integer tree stamp — the first group launches,
    the rest copy its buffers.  It must not be attached to per-group builder
    metadata: ``build_attn_metadata`` replaces the common metadata per
    attention group, so anything stored there is group-local.
    """

    __slots__ = ("seq",)

    def __init__(self) -> None:
        self.seq = self

from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
    TreeRecoverBuffers,
    TreeRecoverTables,
)

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
        SharedGDNTreeMetadata,
        TreeVerifyPlan,
        TreeVerifyPlanBuffers,
    )

_GDN_CHUNK_SIZE = 64
_GDN_CHUNK32_SIZE = 32
# Keep this aligned with solve_tril.LARGE_BLOCK_T in ops/triton/fla/solve_tril.py.
_GDN_SOLVE_TRIL_LARGE_BLOCK_SIZE = 608 * 2
_GDN_CUMSUM_WORKING_SET = 2**18
# Accepted-token counts are one-based. The zero-length query segment makes
# graph-padding rows no-ops, while 1 keeps their count valid for GDN kernels.
_GDN_GRAPH_DUMMY_ACCEPTED_TOKEN_COUNT = 1

# Per-step shared spec-split bookkeeping; see _get_shared_spec_setup.
_SHARED_SPEC_SETUP: tuple | None = None


def _get_shared_spec_setup(
    query_start_loc_cpu: torch.Tensor,
    num_decode_draft_tokens_cpu: torch.Tensor,
    num_reqs: int,
) -> dict:
    """Host-side speculative-decode split, computed once per step from CPU inputs."""
    global _SHARED_SPEC_SETUP
    qsl_np = query_start_loc_cpu.numpy()
    draft_np = num_decode_draft_tokens_cpu.numpy()
    key = (qsl_np.tobytes(), draft_np.tobytes())
    cached = _SHARED_SPEC_SETUP
    if cached is not None and cached[0] == key:
        return cached[1]
    # Requests that carry at least one draft token take the speculative path.
    # A batch whose active rows all carry zero drafts keeps the plain
    # prefill/decode split (mirrors the previous ge/sum/item semantics).
    mask_np = draft_np >= 0 if np.any(draft_np > 0) else np.zeros(num_reqs, dtype=bool)
    num_spec_decodes = int(mask_np.sum())
    query_lens_np = np.diff(qsl_np)
    non_spec_lens_np = query_lens_np[~mask_np]
    setup = {
        "mask_np": mask_np,
        "num_spec_decodes": num_spec_decodes,
        "num_zero_len": int((non_spec_lens_np == 0).sum()),
        "spec_indices_np": np.nonzero(mask_np)[0].astype(np.int64) if num_spec_decodes else None,
        "non_spec_indices_np": np.nonzero(~mask_np)[0].astype(np.int64) if num_spec_decodes else None,
    }
    _SHARED_SPEC_SETUP = (key, setup)
    return setup


def _stable_argsort_for_npu(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.bool:
        # Boolean mask values are exactly representable in float32. Integer
        # argsort falls back to AiCPU on Ascend; keep this stable partition on
        # AiCore without changing the ordering of tokens within either group.
        tensor = tensor.to(torch.float32)
    return torch.argsort(tensor, stable=True)


def _remove_spec_graph_padding_queries(
    common_attn_metadata: CommonAttentionMetadata,
    num_decode_draft_tokens_cpu: torch.Tensor | None,
    *,
    num_actual_reqs: int | None = None,
) -> CommonAttentionMetadata:
    """Remove inactive FIA graph rows from the GDN-local query view.

    FIA represents every padded graph request with a full K+1 query span.
    Those rows must be zero-length for the target's recurrent GDN state update.
    The shared MLA metadata remains unchanged.
    """
    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
    if seq_lens is None or num_decode_draft_tokens_cpu is None:
        return common_attn_metadata
    num_reqs = common_attn_metadata.num_reqs
    draft_tokens = num_decode_draft_tokens_cpu[:num_reqs]
    if draft_tokens.numel() != num_reqs or not torch.any(draft_tokens >= 0).item():
        return common_attn_metadata
    inactive = (seq_lens[:num_reqs] == 0) & (draft_tokens < 0)
    if not torch.any(inactive).item():
        return common_attn_metadata
    first_inactive = int(torch.nonzero(inactive, as_tuple=True)[0][0])
    if not torch.all(inactive[first_inactive:]).item():
        raise ValueError("GDN speculative graph padding must be a request suffix")
    query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu.clone()
    query_start_loc_cpu[first_inactive + 1 :] = query_start_loc_cpu[first_inactive]
    # Adaptive verification can redistribute the CPU's even split on device.
    # Remove only padding; copying CPU boundaries would undo that allocation.
    query_start_loc = common_attn_metadata.query_start_loc
    if num_actual_reqs != first_inactive:
        query_start_loc = query_start_loc.clone()
        query_start_loc[first_inactive + 1 :] = query_start_loc[first_inactive]
    return common_attn_metadata.replace(
        query_start_loc_cpu=query_start_loc_cpu,
        query_start_loc=query_start_loc,
        num_actual_tokens=int(query_start_loc_cpu[-1]),
    )


def _treat_single_token_prefills_with_state_as_decodes(
    common_attn_metadata: CommonAttentionMetadata,
) -> CommonAttentionMetadata:
    """Use decode metadata for one-token stateful prompt chunks.

    A final one-token prompt chunk can replay the same fixed graph as an
    ordinary decode. Once recurrent state exists, both paths must construct
    identical GDN metadata so the graph consumes the current state indices.
    First-token prefills remain on the prefill path because they have no state
    to update.
    """
    is_prefilling = common_attn_metadata.is_prefilling
    seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
    if is_prefilling is None or seq_lens_cpu is None:
        return common_attn_metadata

    query_lens_cpu = torch.diff(common_attn_metadata.query_start_loc_cpu)
    prefill_to_decode = is_prefilling & (query_lens_cpu == 1) & (seq_lens_cpu > 1)
    if not torch.any(prefill_to_decode).item():
        return common_attn_metadata

    is_prefilling = is_prefilling.clone()
    is_prefilling[prefill_to_decode] = False
    return common_attn_metadata.replace(is_prefilling=is_prefilling)


@dataclass
class GDNChunkedPrefillMetadata:
    cu_seqlens_host: tuple[int, ...]
    chunk_indices_chunk64_host: tuple[int, ...]
    chunk_indices_chunk64: torch.Tensor | None
    chunk_offsets_chunk64: torch.Tensor | None
    update_chunk_offsets_chunk64: torch.Tensor | None
    final_chunk_indices_chunk64: torch.Tensor | None
    chunk_indices_large_block: torch.Tensor | None
    block_indices_cumsum: torch.Tensor | None
    num_decodes: int = 0
    cu_seqlens_kern: tuple[int, ...] | None = None
    keep_meta: torch.Tensor | None = None
    head_sharded_pcp: bool = False
    # A5 chunk32 uses the compacted kernel sequence IDs; shared across layers.
    chunk_indices_chunk32_host: tuple[int, ...] | None = None


@dataclass
class GDNCausalConv1dMetadata:
    query_start_loc: torch.Tensor
    cache_indices: torch.Tensor
    initial_state_mode: torch.Tensor | None
    output_buffer: torch.Tensor | None = None


@dataclass
class GDNSpecCausalConv1dMetadata:
    query_start_loc: torch.Tensor
    cache_indices: torch.Tensor
    num_accepted_tokens: torch.Tensor
    output_buffer: torch.Tensor | None = None


@dataclass
class GDNPrefillMetadata:
    causal_conv1d: GDNCausalConv1dMetadata
    chunk: GDNChunkedPrefillMetadata


@dataclass
class GDNDecodeMetadata:
    causal_conv1d: GDNCausalConv1dMetadata
    actual_seq_lengths: torch.Tensor


def _tree_conv_width(kv_cache_spec: AttentionSpec, mamba_type, state_columns: int) -> int | None:
    """Short-conv kernel width of a GDN state spec (``None`` when not GDN).

    ``state_columns`` is the number of speculative state columns the conv-state
    shape carries: ``num_speculative_tokens`` while the spec still has the
    linear-chain layout, ``slots`` once ``attn_utils`` widened it to the
    draft-tree width.
    """
    shapes = getattr(kv_cache_spec, "shapes", None)
    if not shapes:
        return None
    # Lazy import: the tree spec-decode package imports this module.
    from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import tree_conv_width

    return tree_conv_width(mamba_type, tuple(shapes[0]), state_columns)


def _pack_tree_rows_to_tokens(
    table: torch.Tensor,
    row_widths: torch.Tensor,
    slots: int,
) -> torch.Tensor:
    """Pack a ``[rows, slots]`` tree table into token-major order.

    The recurrent kernel reads ``ssm_state_indices`` and ``init_state_indices``
    by global token offset (``ssmStateIndicesGm_.GetValue(seq_i)`` in
    ``csrc/attention/recurrent_gated_delta_rule``), while the tree tables are
    indexed as ``[row, node]``. Every row normally verifies the full
    ``1 + budget = slots`` tokens, but the scheduler truncates the draft of a
    request near ``max_model_len`` and the tree search can run out of candidates,
    so the rows have to be laid out back to back: token ``p`` of the step takes
    node ``p - start(row)`` of its row. The result keeps the ``[rows, slots]``
    shape because the op receives ``reshape(-1)``, and only the slots past the
    packed tokens hold ``NULL_BLOCK_ID`` -- the kernel never reaches them.
    """
    rows = table.shape[0]
    widths = row_widths.to(device=table.device, dtype=torch.long).reshape(-1)
    if widths.numel() != rows:
        raise ValueError(f"got {widths.numel()} row widths for {rows} tree rows.")
    starts = torch.cumsum(widths, dim=0) - widths
    ends = starts + widths
    positions = torch.arange(rows * slots, device=table.device)
    token_rows = (positions.unsqueeze(1) >= ends.unsqueeze(0)).sum(dim=1).clamp(max=rows - 1)
    token_cols = (positions - starts[token_rows]).clamp(max=slots - 1)
    packed = table.reshape(-1).index_select(0, token_rows * slots + token_cols)
    packed = packed.masked_fill(positions >= ends[-1], NULL_BLOCK_ID)
    return packed.view(rows, slots)


@dataclass
class GDNSpecDecodeMetadata:
    spec_causal_conv1d: GDNSpecCausalConv1dMetadata
    # Native common GDN consumes these lengths. Adaptive GDN uses query_start_loc
    # directly; 310P derives lengths in its recurrent wrapper.
    actual_seq_lengths: torch.Tensor | None
    # Adaptive graphs must retain the state-table row stride independently
    # of the current query length, including accepted_prev > query_len.
    use_upstream_recurrent: bool = False
    # Adaptive FULL graphs retain padded token tensors as query lengths vary.
    use_upstream_conv: bool = False
    # V2 keeps the same full-table layout during capture and short-query replay.
    use_native_2d_state_indices: bool = False
    # Draft-tree only: per-token state page the recurrent kernel loads its
    # initial state from, see spec_decode/tree/state_rollback.py. ``None`` keeps
    # the linear-chain behaviour of the kernel.
    init_state_indices: torch.Tensor | None = None
    # Draft-tree only: conv tap rows and committed-history source columns.
    conv_window_rows: torch.Tensor | None = None
    conv_prefix_src: torch.Tensor | None = None
    # Draft-tree only: indexed verification over fixed-width token rows.
    verify_plan: "TreeVerifyPlan | None" = None
    # Draft-tree only: opt-in RecoverSSM record-based verification.
    tree_recoverssm: bool = False
    # RecoverSSM: graph-stable per-step tree tables (pages, local parent
    # slots, accepted-cursor root pages, live rows) and the cumulative query
    # offsets consumed by the verify kernel.
    tree_state_pages: torch.Tensor | None = None
    tree_root_state_indices: torch.Tensor | None = None
    tree_parent_slots: torch.Tensor | None = None
    # RecoverSSM: parent-grouped slot visitation order for the verify scan.
    tree_visit_order: torch.Tensor | None = None
    # RecoverSSM: compact branch-point table (slot -> snapshot rank, -1 = none)
    # refreshed by the same visit-order launch; consumed by the verify
    # kernel's branch-snapshot jumps.
    tree_branch_index: torch.Tensor | None = None
    tree_query_start_loc: torch.Tensor | None = None
    tree_row_mask: torch.Tensor | None = None
    # Filled by the GDN forward: per-layer FP32 packed replay records.
    tree_replay_cache: torch.Tensor | None = None
    # Per-layer commit callbacks fired by the model state at commit time.
    tree_recover_committers: list | None = None
    # RecoverSSM: upper bound on request rows (max_num_seqs).  The GDN
    # forward sizes its shared replay cache once to this bound instead of
    # accumulating one FP32 cache per captured row count.
    tree_recover_row_capacity: int = 0


def _build_actual_seq_lengths(
    query_start_loc: torch.Tensor,
    num_sequences: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    actual_seq_lengths = (
        torch.empty_like(query_start_loc[: num_sequences + 1]) if out is None else out[: num_sequences + 1]
    )
    actual_seq_lengths[:1].copy_(query_start_loc[:1])
    torch.sub(
        query_start_loc[1 : num_sequences + 1],
        query_start_loc[:num_sequences],
        out=actual_seq_lengths[1:],
    )
    return actual_seq_lengths


def _materialize_graph_request_tensor(
    buffer: torch.Tensor,
    values: torch.Tensor,
    actual_request_count: int,
    graph_request_count: int,
    padding_value: int | bool,
) -> torch.Tensor:
    """Write request-level values into a stable full-graph buffer."""
    if actual_request_count > graph_request_count:
        raise ValueError(
            f"actual_request_count ({actual_request_count}) exceeds graph_request_count ({graph_request_count})"
        )
    if graph_request_count > buffer.size(0):
        raise ValueError(f"graph_request_count ({graph_request_count}) exceeds buffer capacity ({buffer.size(0)})")
    if actual_request_count > values.size(0):
        raise ValueError(f"actual_request_count ({actual_request_count}) exceeds source rows ({values.size(0)})")

    materialized = buffer[:graph_request_count]
    materialized[:actual_request_count].copy_(
        values[:actual_request_count],
        non_blocking=True,
    )
    materialized[actual_request_count:].fill_(padding_value)
    return materialized


def _materialize_graph_query_start_loc(
    buffer: torch.Tensor,
    query_start_loc: torch.Tensor,
    actual_request_count: int,
    graph_request_count: int,
) -> torch.Tensor:
    """Pad request boundaries with zero-length dummy request segments."""
    if actual_request_count > graph_request_count:
        raise ValueError(
            f"actual_request_count ({actual_request_count}) exceeds graph_request_count ({graph_request_count})"
        )
    if graph_request_count + 1 > buffer.size(0):
        raise ValueError(
            f"graph request boundaries ({graph_request_count + 1}) exceed buffer capacity ({buffer.size(0)})"
        )
    if actual_request_count + 1 > query_start_loc.size(0):
        raise ValueError(
            f"actual request boundaries ({actual_request_count + 1}) exceed source rows ({query_start_loc.size(0)})"
        )
    materialized = buffer[: graph_request_count + 1]
    materialized[: actual_request_count + 1].copy_(
        query_start_loc[: actual_request_count + 1],
        non_blocking=True,
    )
    padding = materialized[actual_request_count + 1 :]
    if padding.numel() > 0:
        padding.copy_(
            materialized[actual_request_count : actual_request_count + 1].expand_as(padding),
            non_blocking=True,
        )
    return materialized


def _compact_empty_segments(cu_seqlens_host, initial_state, device=None):
    """Drop zero-length segments so AscendC fwd_h/fwd_o indexing lines up.

    Returns ``(cu_seqlens_kern, initial_state_kern, keep_meta)``:
    cu_seqlens / initial_state with empty segments removed, plus a bool
    mask (None when nothing was removed).  The compacted ``final_state``
    must be scattered back via ``keep_meta`` (empty segments keep their
    initial state).

    When *device* is given, ``keep_meta`` is moved to that device so that
    callers can index NPU tensors without an extra host→device sync.
    """
    if cu_seqlens_host is None:
        return None, initial_state, None
    cu = torch.tensor(cu_seqlens_host, dtype=torch.int64)
    keep = (cu[1:] - cu[:-1]) > 0
    if bool(keep.all()):
        return cu_seqlens_host, initial_state, None
    # Compute compact cu_seqlens while keep is still on CPU (cu is CPU-only).
    cu_kern = torch.cat([cu[:1], cu[1:][keep]]).tolist()
    # Move keep to device only for indexing device-side tensors.
    if device is not None:
        keep = keep.to(device)
    st_kern = initial_state[keep] if initial_state is not None else None
    return cu_kern, st_kern, keep


def _build_non_spec_chunked_prefill_metadata(
    builder,
    cu_seqlens_cpu: torch.Tensor,
    device: torch.device,
    build_device_metadata: bool = True,
) -> GDNChunkedPrefillMetadata:
    chunk_indices_chunk64 = prepare_chunk_indices(cu_seqlens_cpu, _GDN_CHUNK_SIZE)
    head_sharded_pcp = isinstance(builder, AscendGDNPCPMetadataBuilder)
    if build_device_metadata:
        parallel = builder.vllm_config.parallel_config
        head_shards = parallel.tensor_parallel_size
        if head_sharded_pcp:
            from vllm_ascend.ops.head_parallel import get_head_parallel_size

            head_shards = get_head_parallel_size(parallel)
        hf_text_config = getattr(builder.vllm_config.model_config, "hf_text_config", None)
        linear_attn_config = getattr(hf_text_config, "linear_attn_config", None)
        if isinstance(linear_attn_config, dict) and linear_attn_config.get("num_heads") is not None:
            gdn_num_heads = linear_attn_config["num_heads"] // head_shards
        elif hf_text_config is not None and hasattr(hf_text_config, "linear_num_value_heads"):
            gdn_num_heads = hf_text_config.linear_num_value_heads // head_shards
        else:
            gdn_num_heads = builder.vllm_config.model_config.get_num_attention_heads(
                builder.vllm_config.parallel_config
            )
        cumsum_chunks = max(1, _GDN_CUMSUM_WORKING_SET // (gdn_num_heads * _GDN_CHUNK_SIZE))
        cumsum_chunk_size = 1 if cumsum_chunks <= 1 else 1 << (cumsum_chunks - 1).bit_length()
        chunk_offsets_chunk64 = prepare_chunk_offsets(cu_seqlens_cpu, _GDN_CHUNK_SIZE)
        update_chunk_offsets_chunk64 = prepare_update_chunk_offsets(cu_seqlens_cpu, _GDN_CHUNK_SIZE)
        final_chunk_indices_chunk64 = prepare_final_chunk_indices(cu_seqlens_cpu, _GDN_CHUNK_SIZE)
        chunk_indices_large_block = prepare_chunk_indices(
            cu_seqlens_cpu,
            _GDN_SOLVE_TRIL_LARGE_BLOCK_SIZE,
        )
        block_indices_cumsum = prepare_chunk_indices(cu_seqlens_cpu, cumsum_chunk_size)

    cu_seqlens_host = tuple(cu_seqlens_cpu.to(torch.int64).reshape(-1).tolist())
    # Pre-compute compact cu_seqlens for AscendC kernels so each layer
    # can reuse them instead of calling _compact_empty_segments again.
    cu_seqlens_kern, _, keep_meta = _compact_empty_segments(cu_seqlens_host, None, device=device)
    if keep_meta is None:
        cu_seqlens_kern = None
    else:
        cu_seqlens_kern = tuple(cu_seqlens_kern)

    # Use the same index builder as chunk64, with the compacted sequence IDs
    # passed to the A5 kernel. Every GDN layer reuses this metadata instance.
    chunk_indices_chunk32_host = None
    if get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32):
        chunk_cu_seqlens_cpu = cu_seqlens_cpu if cu_seqlens_kern is None else cu_seqlens_cpu.new_tensor(cu_seqlens_kern)
        if chunk_cu_seqlens_cpu.numel() > 1:
            chunk_indices_chunk32 = prepare_chunk_indices(chunk_cu_seqlens_cpu, _GDN_CHUNK32_SIZE)
            chunk_indices_chunk32_host = tuple(chunk_indices_chunk32.to(torch.int64).reshape(-1).tolist())
        else:
            # With no nonempty sequences, prepare_chunk_indices would call torch.cat([]).
            chunk_indices_chunk32_host = ()

    if build_device_metadata:
        device_chunk_metadata = {
            "chunk_indices_chunk64": chunk_indices_chunk64.to(device=device, non_blocking=True),
            "chunk_offsets_chunk64": chunk_offsets_chunk64.to(device=device, non_blocking=True),
            "update_chunk_offsets_chunk64": update_chunk_offsets_chunk64.to(device=device, non_blocking=True),
            "final_chunk_indices_chunk64": final_chunk_indices_chunk64.to(device=device, non_blocking=True),
            "chunk_indices_large_block": chunk_indices_large_block.to(device=device, non_blocking=True),
            "block_indices_cumsum": block_indices_cumsum.to(device=device, non_blocking=True),
        }
    else:
        device_chunk_metadata = {
            "chunk_indices_chunk64": None,
            "chunk_offsets_chunk64": None,
            "update_chunk_offsets_chunk64": None,
            "final_chunk_indices_chunk64": None,
            "chunk_indices_large_block": None,
            "block_indices_cumsum": None,
        }

    return GDNChunkedPrefillMetadata(
        cu_seqlens_host=cu_seqlens_host,
        chunk_indices_chunk64_host=tuple(chunk_indices_chunk64.to(torch.int64).reshape(-1).tolist()),
        chunk_indices_chunk32_host=chunk_indices_chunk32_host,
        **device_chunk_metadata,
        cu_seqlens_kern=cu_seqlens_kern,
        keep_meta=keep_meta,
        head_sharded_pcp=head_sharded_pcp,
    )


def _split_gdn_batch(
    m: CommonAttentionMetadata,
    spec_mask: torch.Tensor | None,
    num_spec: int,
) -> tuple[int, int, int, int, int, torch.Tensor | None]:
    if m.num_reqs == 0:
        # Empty align batches still go through the builder; keep the split
        # explicit instead of calling split_decodes_and_prefills on no rows.
        return 0, 0, 0, 0, 0, m.query_start_loc_cpu
    if spec_mask is None:
        return (
            *split_decodes_and_prefills(m, decode_threshold=1, treat_short_extends_as_decodes=False),
            0,
            m.query_start_loc_cpu,
        )
    if num_spec == m.num_reqs:
        return 0, 0, 0, 0, m.num_actual_tokens, None
    lengths = torch.diff(m.query_start_loc_cpu)[~spec_mask]
    # Ordinary decode rows share the non-spec prefill branch when drafts exist.
    num_prefills, num_prefill_tokens = int((lengths > 0).sum()), int(lengths.sum())
    query = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).to(torch.int32)
    return 0, num_prefills, 0, num_prefill_tokens, m.num_actual_tokens - num_prefill_tokens, query


class AscendGDNAttentionMetadataBuilder(GDNAttentionMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    build_device_chunk_metadata = True
    batch_follower_finalize = False

    def _supports_block_table_update(self) -> bool:
        # Derived builders can own additional per-group state (e.g. RecoverSSM).
        # Require them to opt in explicitly.
        return type(self) in (AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder)

    def _get_mamba_block_table(
        self, block_table: torch.Tensor, seq_lens: torch.Tensor, cache_mode: str
    ) -> torch.Tensor:
        return mamba_get_block_table_tensor(
            block_table, seq_lens, self.kv_cache_spec, cache_mode == "align", self.num_speculative_blocks
        )

    @classmethod
    def get_varlen_cudagraph_max_query_len(cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec) -> int | None:
        # Only adaptive verification advertises variable-length graph replay.
        # Long fixed queries can share the strided recurrent kernel while
        # retaining uniform graph dispatch.
        spec_config = vllm_config.speculative_config
        if spec_config is None or not spec_config.enable_adaptive_verification:
            return None
        return 1 + vllm_config.num_spec_tokens_for_verification

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        context = getattr(vllm_config.compilation_config, "static_forward_context", {}) or {}
        self._ascend_gdn_checkpoints = self.checkpoint_alignment is not None
        if self._ascend_gdn_checkpoints and (
            not layer_names
            or not all(getattr(context.get(name), "_ascend_internal_checkpoint_enabled", False) for name in layer_names)
        ):
            raise ValueError("Internal GDN checkpoint specs require Ascend-owned checkpoint-capable layers")
        self.supports_update_block_table = (
            self._supports_block_table_update()
            # Checkpoint offsets are masked against each group's actual state pages.
            and not self._ascend_gdn_checkpoints
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        )
        # One layout only: a fallback build may overwrite the graph inputs.
        self._decode_layout_key: tuple | None = None
        self._decode_layout_metadata: GDNAttentionMetadata | None = None
        self._spec_state_view: torch.Tensor | None = None
        self._spec_conv_indices: torch.Tensor | None = None
        self._spec_conv_indices_view: torch.Tensor | None = None
        self._spec_state_first_column: torch.Tensor | None = None
        if self.supports_update_block_table:
            self.mamba_aligned_state_indices: torch.Tensor | None = None
            # Lazy load for MRV2 graph-state updates.
            from vllm_ascend.ops.triton.mamba.graph_state import GDNGraphStateUpdater

            self.graph_state_updater = GDNGraphStateUpdater()
        # Draft-tree state layout, filled in by _resize_spec_buffers_for_tree;
        # ``None`` means the linear MTP chain (default).
        self.spec_tree_slots: int | None = None
        self.spec_init_state_indices: torch.Tensor | None = None
        self.spec_conv_width: int | None = None
        self.spec_conv_window_rows: torch.Tensor | None = None
        self.spec_conv_prefix_src: torch.Tensor | None = None
        # Stable tensors for the indexed Tree verifier under FULL replay.
        self.spec_verify_plan_buffers: TreeVerifyPlanBuffers | None = None
        self._spec_verify_plan_views: TreeVerifyPlan | None = None
        # Opt-in tree RecoverSSM record-based verification path; the baseline
        # MegaTree verify path is untouched when the flag is off.
        from vllm_ascend.ascend_config import gdn_tree_recoverssm_enabled

        self.tree_recover_buffers: TreeRecoverBuffers | None = None
        self.tree_recoverssm = gdn_tree_recoverssm_enabled(vllm_config)
        # Filled with per-layer committer callbacks by the GDN forward pass.
        self.tree_recover_committers: list | None = None
        # Upper bound (exclusive) of rows that may hold True in the row
        # mask; lets the FULL refresh clear stale tails lazily.

        self._tree_row_mask_true_extent = 0
        self._resize_spec_buffers_for_tree(device)
        sequence_index_capacity = max(
            self.vllm_config.scheduler_config.max_num_seqs,
            self.decode_cudagraph_max_bs,
        )

        self.spec_sequence_masks: torch.Tensor = torch.empty(
            (sequence_index_capacity,), dtype=torch.bool, device=device
        )

        self.spec_sequence_masks_cpu: torch.Tensor = torch.empty(
            (sequence_index_capacity,),
            dtype=torch.bool,
            device="cpu",
            pin_memory=device.type != "cpu",
        )

        self.spec_sequence_indices_cpu: torch.Tensor = torch.empty(
            (sequence_index_capacity,),
            dtype=torch.int64,
            device="cpu",
            pin_memory=device.type != "cpu",
        )
        self.non_spec_sequence_indices_cpu: torch.Tensor = torch.empty(
            (sequence_index_capacity,),
            dtype=torch.int64,
            device="cpu",
            pin_memory=device.type != "cpu",
        )
        self.spec_sequence_indices: torch.Tensor = torch.empty(
            (sequence_index_capacity,),
            dtype=torch.int64,
            device=device,
        )
        self.non_spec_sequence_indices: torch.Tensor = torch.empty(
            (sequence_index_capacity,),
            dtype=torch.int64,
            device=device,
        )
        self.spec_actual_seq_lengths: torch.Tensor | None = None
        self.non_spec_actual_seq_lengths: torch.Tensor | None = None
        if self._USE_COMMON_KERNEL_METADATA:
            self.spec_actual_seq_lengths = torch.empty((sequence_index_capacity + 1,), dtype=torch.int32, device=device)
            self.non_spec_actual_seq_lengths = torch.empty(
                (sequence_index_capacity + 1,), dtype=torch.int32, device=device
            )

        if context and get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
            # Model loading (including PCP head sharding) has finished before
            # the runner constructs builders in its active KV-cache registry
            # window. Register only this attention group's final layer layouts.
            from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

            from vllm_ascend.ops.triton.fla.fused_gdn_prepare import (
                GdnPrepareWarmupDescriptor,
                register_gdn_prepare_warmup,
            )

            for name in layer_names:
                layer = context.get(name)
                if not isinstance(layer, QwenGatedDeltaNetAttention):
                    continue
                # Match the packed, TP-local projection path selected at runtime.
                if (
                    hasattr(layer, "in_proj_qkv")
                    or layer.gqa_interleaved_layout
                    or (getattr(layer, "disable_tp_for_ba_proj", False) and layer.tp_size > 1)
                ):
                    continue

                config = layer.vllm_config
                pcp = getattr(layer.out_proj, "pcp_group", None)
                maximum = max(
                    config.scheduler_config.max_num_batched_tokens,
                    max(getattr(config.compilation_config, "cudagraph_capture_sizes", None) or [], default=0),
                )
                if pcp is not None:
                    maximum *= pcp.world_size
                dtype = config.model_config.dtype
                descriptor = GdnPrepareWarmupDescriptor(
                    width=(2 * layer.key_dim + layer.value_dim) // layer.tp_size,
                    heads=layer.num_v_heads // layer.tp_size,
                    dim=layer.head_v_dim,
                    dtype=dtype,
                    ba_dtype=getattr(layer.in_proj_ba, "params_dtype", dtype),
                    max_tokens=maximum,
                )
                if getattr(layer, "use_packed_gdn", False):
                    from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare import register_packed_gdn_prepare_warmup

                    register_packed_gdn_prepare_warmup(descriptor)
                else:
                    register_gdn_prepare_warmup(descriptor)

    def _resize_spec_buffers_for_tree(self, device: torch.device) -> None:
        """Follow the draft-tree state width in the spec-sized buffers.

        ``GDNAttentionMetadataBuilder.__init__`` sizes every spec-sized buffer
        with ``1 + num_speculative_tokens``, the number of queries of a linear
        draft chain, but a draft tree verifies ``1 + budget`` tokens per request
        and caches one state per node. ``MambaSpec`` is widened as needed by
        ``attn_utils.get_kv_cache_spec``. The tensors allocated below mirror the
        upstream constructor and have to stay in sync with it.
        """
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            tree_state_slot_count,
            validate_tree_state_slots,
        )

        slots = tree_state_slot_count(self.vllm_config)
        if slots is None:
            return
        mamba_type = getattr(self.kv_cache_spec, "mamba_type", None)
        if mamba_type is not None:
            validate_tree_state_slots(slots, mamba_type)
        self.spec_tree_slots = slots
        self.spec_init_state_indices = torch.empty(
            (self.decode_cudagraph_max_bs, slots), dtype=torch.int32, device=device
        )
        # ``attn_utils.get_kv_cache_spec`` widens the conv-state shape from the
        # linear-chain ``num_spec`` state columns to the tree's ``slots`` ones as
        # soon as the tree is wider than the chain, so the kernel width has to be
        # recovered with the column count the shape actually carries.
        state_columns = max(self.num_spec, slots)
        conv_width = _tree_conv_width(self.kv_cache_spec, mamba_type, state_columns)
        self.spec_conv_width = conv_width
        if conv_width is not None:
            # Row tables of the tree short conv, indexed by the spec-sized batch
            # and, for the windows, by its tokens; see _build_tree_conv_rows.
            self.spec_conv_window_rows = torch.empty(
                (self.decode_cudagraph_max_bs * slots, conv_width), dtype=torch.int32, device=device
            )
            self.spec_conv_prefix_src = torch.empty(
                (self.decode_cudagraph_max_bs, conv_width - 1), dtype=torch.int32, device=device
            )
        if slots == self.num_spec + 1:
            # The tree is exactly as wide as the draft chain, so the buffers the
            # upstream constructor allocated already carry its width. The verify
            # may still outgrow one op call, hence the chunk buffers first.
            self._allocate_tree_verify_plan_buffers(device, slots)
            self._allocate_tree_recover_buffers(device, slots)
            return

        self.num_spec = slots - 1
        self.decode_cudagraph_max_bs = self.vllm_config.scheduler_config.max_num_seqs * slots
        max_capture_size = self.compilation_config.max_cudagraph_capture_size
        if max_capture_size is not None:
            self.decode_cudagraph_max_bs = min(self.decode_cudagraph_max_bs, max_capture_size)

        max_bs = self.decode_cudagraph_max_bs
        self.spec_state_indices_tensor = torch.empty((max_bs, slots), dtype=torch.int32, device=device)
        self.non_spec_state_indices_tensor = torch.empty((max_bs,), dtype=torch.int32, device=device)
        self.spec_token_indx = torch.empty((max_bs * slots,), dtype=torch.int32, device=device)
        self.non_spec_token_indx = torch.empty((max_bs * slots,), dtype=torch.int32, device=device)
        self.spec_query_start_loc = torch.empty((max_bs + 1,), dtype=torch.int32, device=device)
        self.non_spec_query_start_loc = torch.empty((max_bs + 1,), dtype=torch.int32, device=device)
        self.num_accepted_tokens = torch.empty((max_bs,), dtype=torch.int32, device=device)
        if self.use_spec_decode and self.reorder_batch_threshold != 1:
            # The threshold counts the queries of one verification batch, and a
            # tree verification always runs the root plus every node.
            self.reorder_batch_threshold = slots

        self._allocate_tree_verify_plan_buffers(device, slots)
        self._allocate_tree_recover_buffers(device, slots)

    def _allocate_tree_recover_buffers(self, device: torch.device, slots: int) -> None:
        """Allocate graph-stable RecoverSSM metadata buffers.

        Tree rows are padded to the captured graph batch size.  The actual
        state-page and parent values are copied into the leading rows before
        each replay, while inactive rows retain safe no-op values.
        """
        if not self.tree_recoverssm:
            return

        capacity = max(
            self.decode_cudagraph_max_bs,
            self.vllm_config.scheduler_config.max_num_seqs,
            1,
        )
        self.tree_recover_buffers = TreeRecoverBuffers(
            state_pages=torch.zeros((capacity, slots), dtype=torch.int32, device=device),
            parent_slots=torch.full(
                (capacity, slots), -1, dtype=torch.int32, device=device
            ),
            # Visitation order for the record kernel's slot scan: rows start
            # as the identity permutation; padded/-1 parent rows fold back to
            # identity inside the order kernel.
            visit_order=torch.arange(
                slots, dtype=torch.int32, device=device
            ).repeat(capacity, 1),
            # Scratch for the visit-order kernel: the first_child/next_sibling
            # tables it rebuilds each refresh, one [slots] block each per row.
            visit_scratch=torch.empty(
                (capacity, 2 * slots), dtype=torch.int32, device=device
            ),
            # Compact branch-point table (same launch as the visit order):
            # slot id -> snapshot rank for nodes with >=2 live children, -1
            # otherwise.
            branch_index=torch.full(
                (capacity, slots), -1, dtype=torch.int32, device=device
            ),
            root_state_indices=torch.zeros((capacity,), dtype=torch.int32, device=device),
            row_mask=torch.zeros((capacity,), dtype=torch.bool, device=device),
        )

    def _allocate_tree_verify_plan_buffers(self, device: torch.device, slots: int) -> None:
        """Allocate stable indexed-plan tensors for wide-tree graph replay.

        Graphs retain these addresses while each step updates their values.
        Eager verification can allocate a fresh plan instead.
        """
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            GDN_TREE_DIRECT_VERIFY_MAX_SLOTS,
            allocate_tree_verify_plan_buffers,
        )

        if slots <= GDN_TREE_DIRECT_VERIFY_MAX_SLOTS or not self.use_full_cuda_graph:
            return
        self.spec_verify_plan_buffers = allocate_tree_verify_plan_buffers(slots, self.decode_cudagraph_max_bs, device)

    def _build_tree_verify_plan(
        self,
        row_widths: torch.Tensor,
        state_indices: torch.Tensor,
        init_state_indices: torch.Tensor | None,
        scratch_base: int,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
    ) -> "TreeVerifyPlan | None":
        """Build the indexed plan for trees above the direct-path threshold.

        ``None`` keeps direct verification for small trees. Wider trees use one
        whole-tree Triton call with token indirection and stable state tables.

        A full graph reads its plan tensors by address, so the live data is
        copied into the builder's stable buffers before replay.
        ``row_widths`` has one entry per op row, i.e. including the padded rows of
        a graph batch (they have length 0 and the kernel skips them).

        Both tables have to be in the packed token-major order of the step
        (``_pack_tree_rows_to_tokens``), where ``table.reshape(-1)[p]`` is token
        ``p`` of the step; the caller only builds a plan when that packing ran.
        """
        if init_state_indices is None or self.spec_tree_slots is None:
            return None
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            GDN_TREE_DIRECT_VERIFY_MAX_SLOTS,
            compute_tree_verify_plan,
        )

        if state_indices.shape[1] <= GDN_TREE_DIRECT_VERIFY_MAX_SLOTS:
            return None
        plan = (
            shared_gdn_tree.bind_plan(state_indices, init_state_indices)
            if shared_gdn_tree is not None
            else compute_tree_verify_plan(row_widths, state_indices, init_state_indices, scratch_base)
        )
        if not self.use_full_cuda_graph:
            return plan
        if self.spec_verify_plan_buffers is None:
            raise RuntimeError("FULL graph replay requires stable buffers for indexed GDN Tree verification.")

        graph_plan = self._spec_verify_plan_views
        if graph_plan is None or (graph_plan.rows, graph_plan.slots) != (plan.rows, plan.slots):
            graph_plan = self.spec_verify_plan_buffers.views(plan.rows, plan.slots)
            self._spec_verify_plan_views = graph_plan
        plan.copy_into(graph_plan)
        return graph_plan

    def _build_tree_init_state_indices(
        self,
        state_indices: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor,
        query_lens_cpu: torch.Tensor,
        spec_sequence_masks_cpu: torch.Tensor,
        tree_parents: torch.Tensor | None,
        tree_num_nodes: torch.Tensor | None,
        spec_sequence_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        """Per-token state page each draft-tree node starts from.

        The result keeps the ``[rows, slots]`` shape but is packed token-major,
        because the recurrent kernel indexes the table by global token offset.
        Returns ``None`` for the linear MTP chain, where the recurrent kernel
        carries the state of the previous token in registers.
        """
        if self.spec_tree_slots is None or state_indices is None:
            return None
        if tree_parents is None or tree_num_nodes is None:
            raise RuntimeError(
                "draft-tree GDN state rollback needs the tree layout; "
                "tree_parents/tree_num_nodes were not passed to build()."
            )
        slots = self.spec_tree_slots
        # A row may verify fewer than ``1 + budget`` tokens: the scheduler
        # truncates the draft of a request near ``max_model_len`` and the tree
        # search can run out of candidates. The tables are packed token-major
        # below, so only the per-row bounds matter here.
        spec_query_lens_cpu = query_lens_cpu[spec_sequence_masks_cpu]
        if bool(((spec_query_lens_cpu < 1) | (spec_query_lens_cpu > slots)).any()):
            raise ValueError(
                "draft-tree GDN state rollback needs 1 <= verified tokens <= "
                f"1 + budget = {slots} per speculative request, got "
                f"{spec_query_lens_cpu.tolist()}."
            )
        # Lazy import: the tree spec-decode package imports this module.
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            compute_tree_init_state_indices,
        )

        init_state_indices = compute_tree_init_state_indices(
            state_indices,
            num_accepted_tokens,
            torch.index_select(tree_parents, 0, spec_sequence_indices),
            torch.index_select(tree_num_nodes, 0, spec_sequence_indices),
        )
        return _pack_tree_rows_to_tokens(init_state_indices, spec_query_lens_cpu, slots)

    def _select_spec_state_indices(
        self,
        block_table_tensor: torch.Tensor,
        spec_sequence_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Select the per-request GDN state pages for speculative rows.

        The chain path keeps its original ``num_spec + 1`` pages.  A tree
        verify owns one page per verified node, so its table must use the
        widened ``1 + budget`` capacity allocated by ``attn_utils``.  Using
        the chain width here silently aliases tree nodes and corrupts the
        recurrent state after the first branch.

        The RecoverSSM record path allocates a small state-block ring instead
        of one block per tree node; see ``_map_state_page_columns``.
        """
        if self.spec_tree_slots is None:
            return torch.index_select(
                block_table_tensor[:, : self.num_spec + 1],
                0,
                spec_sequence_indices,
            )
        selected = torch.index_select(
            block_table_tensor[:, : self.spec_tree_slots],
            0,
            spec_sequence_indices,
        )
        return self._map_state_page_columns(selected)

    def _map_state_page_columns(self, table: torch.Tensor) -> torch.Tensor:
        """Map mamba block-table columns onto the RecoverSSM state ring.

        The record path allocates a small ring of state blocks per request
        (``RECOVERSSM_STATE_RING_BLOCKS`` in ``state_rollback``) while the
        kernels keep the wide ``[rows, slots]`` page-table shape.  Expand the
        row-selected mamba block table back to that shape by repeating the
        ring cyclically: kernel column ``j`` addresses block ``j % ring``.
        The mechanism's page invariants survive the mapping — verify reads
        only the previous commit's destination column (``cursor - 1``) and
        commit writes only this step's destination column, and those are the
        same column one step apart, so a committed state is always reunited
        with its next-step reader.  Column 0 stays block 0, which the tree
        conv kernel reads as the row's whole conv page; the SSM and conv
        caches are separate tensors, so the SSM rotation never disturbs it.
        The baseline path keeps one block per node and returns ``table``
        unchanged.
        """
        if not self.tree_recoverssm or self.spec_tree_slots is None:
            return table
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            RECOVERSSM_STATE_RING_BLOCKS,
        )

        ring = min(RECOVERSSM_STATE_RING_BLOCKS, table.shape[1])
        repeats = -(-self.spec_tree_slots // ring)
        return (
            table[:, :ring].repeat(1, repeats)[:, : self.spec_tree_slots].contiguous()
        )

    def _build_tree_conv_rows(
        self,
        num_accepted_tokens: torch.Tensor,
        tree_parents: torch.Tensor | None,
        tree_num_nodes: torch.Tensor | None,
        spec_sequence_indices: torch.Tensor,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        row_widths: torch.Tensor | None = None,
        conv_op_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Conv tap table of every draft-tree node and the committed history.

        ``window_rows`` indexes ``cat([committed history, this step's
        activations])`` and ``prefix_src`` names the conv-state columns of the
        history the next step resumes from, both consumed by
        ``tree_causal_conv1d_triton``. ``(None, None)`` keeps the
        sliding-window custom operator of the linear MTP chain.

        ``conv_op_rows`` is the number of speculative rows the conv operator
        will run with, which is the logical batch unless a FULL graph replay
        pads it. The kernel reserves ``conv_op_rows * (width - 1)`` committed
        history rows ahead of the activations, so the table has to be anchored
        on that same count; anchoring it on the logical row count makes every
        tap of a padded replay resolve to the wrong source row.
        """
        if self.spec_tree_slots is None or self.spec_conv_window_rows is None:
            return None, None
        if tree_parents is None or tree_num_nodes is None:
            raise RuntimeError(
                "draft-tree GDN state rollback needs the tree layout; "
                "tree_parents/tree_num_nodes were not passed to build()."
            )
        if prev_path_node_ids is None or prev_num_sampled is None:
            raise RuntimeError(
                "draft-tree GDN short conv needs the accepted path of the previous step; it was not passed to build()."
            )
        rows = num_accepted_tokens.shape[0]
        assert self.spec_conv_width is not None
        # Lazy import: the tree spec-decode package imports this module.
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            compute_tree_conv_rows,
            compute_tree_prefix_source,
        )

        window_rows = compute_tree_conv_rows(
            torch.index_select(tree_parents, 0, spec_sequence_indices),
            torch.index_select(tree_num_nodes, 0, spec_sequence_indices),
            self.spec_conv_width,
            # The committed history comes first, then this step's
            # request-major activations; ``conv_op_rows`` includes the graph
            # padding rows the kernel reserves history for.
            (conv_op_rows if conv_op_rows is not None else rows) * (self.spec_conv_width - 1),
            row_widths=row_widths,
        )
        prefix_src = compute_tree_prefix_source(
            torch.index_select(prev_path_node_ids, 0, spec_sequence_indices),
            torch.index_select(prev_num_sampled, 0, spec_sequence_indices),
            self.spec_conv_width,
        )
        return window_rows, prefix_src

    def _init_reorder_batch_threshold(
        self,
        reorder_batch_threshold: int | None = 1,
        supports_spec_as_decode: bool = False,
        supports_dcp_with_varlen: bool = False,
    ) -> None:
        super()._init_reorder_batch_threshold(
            reorder_batch_threshold,
            supports_spec_as_decode,
            True,
        )
        if self.reorder_batch_threshold != 1:  # type: ignore
            speculative_config = self.vllm_config.speculative_config
            method = getattr(speculative_config, "method", None)
            num_spec = getattr(speculative_config, "num_speculative_tokens", None)
            if num_spec is not None and method in ("dflash", "dspark"):
                # The target-model verification query always contains the
                # base token plus N speculative tokens. DSpark's
                # sample_from_anchor only makes the draft-model forward use N
                # queries; it must not change target batch reordering.
                num_spec = self.vllm_config.num_spec_tokens_for_verification
                self.reorder_batch_threshold = 1 + num_spec

    def _copy_sequence_indices_to_device(
        self,
        spec_sequence_masks_cpu: torch.Tensor,
        num_spec_decodes: int,
        spec_indices_np: np.ndarray | None = None,
        non_spec_indices_np: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_reqs = spec_sequence_masks_cpu.numel()
        num_non_spec_decodes = num_reqs - num_spec_decodes

        spec_indices_cpu = self.spec_sequence_indices_cpu[:num_spec_decodes]
        if spec_indices_np is not None:
            # Shared per-step numpy result (see _get_shared_spec_setup).
            spec_indices_cpu.numpy()[:] = spec_indices_np
        else:
            spec_indices_cpu.copy_(
                torch.nonzero(spec_sequence_masks_cpu, as_tuple=True)[0],
            )
        spec_indices = self.spec_sequence_indices[:num_spec_decodes]
        spec_indices.copy_(spec_indices_cpu, non_blocking=True)

        non_spec_indices_cpu = self.non_spec_sequence_indices_cpu[:num_non_spec_decodes]
        if non_spec_indices_np is not None:
            non_spec_indices_cpu.numpy()[:] = non_spec_indices_np
        else:
            non_spec_indices_cpu.copy_(
                torch.nonzero(~spec_sequence_masks_cpu, as_tuple=True)[0],
            )
        non_spec_indices = self.non_spec_sequence_indices[:num_non_spec_decodes]
        non_spec_indices.copy_(non_spec_indices_cpu, non_blocking=True)

        return spec_indices, non_spec_indices

    def _reset_spec_decode_graph_inputs(self, graph_batch_size: int) -> None:
        """Make a captured speculative branch a no-op for this replay."""
        self.spec_state_indices_tensor[:graph_batch_size].fill_(PAD_SLOT_ID)
        self.spec_query_start_loc[: graph_batch_size + 1].zero_()
        self.num_accepted_tokens[:graph_batch_size].zero_()
        if self.spec_actual_seq_lengths is not None:
            self.spec_actual_seq_lengths[: graph_batch_size + 1].zero_()
        if self.spec_init_state_indices is not None:
            self.spec_init_state_indices[:graph_batch_size].fill_(NULL_BLOCK_ID)
        if self.tree_recover_buffers is not None:
            buffers = self.tree_recover_buffers
            buffers.state_pages[:graph_batch_size].zero_()
            buffers.parent_slots[:graph_batch_size].fill_(-1)
            slots = buffers.visit_order.shape[1]
            buffers.visit_order[:graph_batch_size].copy_(
                torch.arange(slots, dtype=torch.int32, device=buffers.visit_order.device)
            )
            buffers.root_state_indices[:graph_batch_size].zero_()
            buffers.row_mask[:graph_batch_size].zero_()
        if self.spec_verify_plan_buffers is not None:
            self.spec_verify_plan_buffers.zero_lengths()

    def _materialize_tree_recover_buffers(
        self,
        tree_state_pages: torch.Tensor | None,
        tree_parent_slots: torch.Tensor | None,
        tree_root_state_indices: torch.Tensor | None,
        tree_row_mask: torch.Tensor | None,
        row_count: int,
        tree: "SharedGDNTreeMetadata | None" = None,
    ) -> TreeRecoverTables | None:
        """Copy dynamic tree metadata into graph-stable tensors.

        ``row_count`` is taken from the final speculative query offsets, so it
        includes graph padding when a full decode graph is being replayed.
        Padded rows use a valid root page and an empty query span, and the row
        mask prevents the commit kernel from touching them.
        """
        if self.tree_recover_buffers is None:
            return None
        if row_count < 0 or row_count > self.tree_recover_buffers.state_pages.shape[0]:
            raise ValueError(
                f"tree metadata rows ({row_count}) exceed graph buffer capacity "
                f"({self.tree_recover_buffers.state_pages.shape[0]})"
            )

        buffers = self.tree_recover_buffers
        buffers.state_pages[:row_count].zero_()
        buffers.parent_slots[:row_count].fill_(-1)
        buffers.root_state_indices[:row_count].zero_()
        buffers.row_mask[:row_count].zero_()

        if tree_state_pages is None:
            # The zeroed prefix cannot hold True; only an older, wider build's
            # rows beyond row_count survive.
            extent = self._tree_row_mask_true_extent
            self._tree_row_mask_true_extent = extent if extent > row_count else 0
            return None
        if (
            tree_parent_slots is None
            or tree_root_state_indices is None
            or tree_row_mask is None
        ):
            raise RuntimeError("RecoverSSM tree metadata must provide all state and row tensors")
        actual_rows = tree_state_pages.shape[0]
        if actual_rows > row_count:
            raise ValueError(
                f"tree metadata rows ({actual_rows}) exceed query rows ({row_count})"
            )
        if (
            tree_state_pages.ndim != 2
            or tree_parent_slots.shape != tree_state_pages.shape
            or tree_root_state_indices.shape != (actual_rows,)
            or tree_row_mask.shape != (actual_rows,)
        ):
            raise ValueError("RecoverSSM tree metadata shapes do not agree")

        buffers.state_pages[:actual_rows].copy_(tree_state_pages, non_blocking=True)
        buffers.parent_slots[:actual_rows].copy_(tree_parent_slots, non_blocking=True)
        buffers.root_state_indices[:actual_rows].copy_(tree_root_state_indices, non_blocking=True)
        buffers.row_mask[:actual_rows].copy_(tree_row_mask, non_blocking=True)
        extent = self._tree_row_mask_true_extent
        self._tree_row_mask_true_extent = max(
            actual_rows, extent if extent > row_count else 0
        )
        # ``tree`` carries the shared metadata's creation stamp: the first
        # group to materialize launches the order kernel, later groups with
        # the same stamp copy its buffer.
        visit_order = self._refresh_tree_visit_order(row_count, tree=tree)
        return TreeRecoverTables(
            state_pages=buffers.state_pages[:row_count],
            parent_slots=buffers.parent_slots[:row_count],
            visit_order=visit_order,
            branch_index=buffers.branch_index[:row_count],
            root_state_indices=buffers.root_state_indices[:row_count],
            row_mask=buffers.row_mask[:row_count],
        )

    def _refresh_tree_visit_order(
        self, row_count: int, tree: "SharedGDNTreeMetadata | None" = None
    ) -> torch.Tensor:
        """Recompute the chain-first (preorder DFS) visitation order in place.

        The record kernel's slot scan pays an ancestor walk whenever the next
        slot's parent is neither the previous slot (register carry) nor the
        cached walk parent.  A preorder DFS maximizes carries — it follows
        parent-child chains to the leaf before moving to the next sibling
        subtree, so the few remaining jumps land on shallow branch points.

        One launch against the graph-stable order/scratch buffers (grid = one
        program per row); the eager launch feeds FULL-graph inputs exactly
        like the parent-table refresh it runs next to.  See
        ``visit_order.py`` for the kernel's construction.
        ``RECOVERSSM_VISIT_ORDER=0`` falls back to plain slot order.
        """
        if not RECOVERSSM_VISIT_ORDER:
            return self.tree_recover_buffers.visit_order[:row_count]
        # Cache groups share one order computation per creation stamp: the
        # first builder launches, the rest copy; stampless (mixed prefill)
        # builds invalidate the entry.
        seq = getattr(tree, "seq", None)
        key = (
            self.tree_recover_buffers.parent_slots.device.index,
            self.tree_recover_buffers.parent_slots.shape[1],
        )
        entry = _TREE_ORDER_REFRESH_STATE.get(key)
        if (
            entry is not None
            and seq is not None
            and entry[0] == seq
            and entry[1] is not self.tree_recover_buffers.visit_order
        ):
            self.tree_recover_buffers.visit_order[:row_count].copy_(entry[1][:row_count])
            self.tree_recover_buffers.branch_index[:row_count].copy_(entry[2][:row_count])
            return self.tree_recover_buffers.visit_order[:row_count]
        parent_slots_buffer = self.tree_recover_buffers.parent_slots
        slots = parent_slots_buffer.shape[1]
        _tree_visit_order_kernel[(row_count,)](
            parent_slots_buffer,
            self.tree_recover_buffers.visit_order,
            self.tree_recover_buffers.branch_index,
            self.tree_recover_buffers.visit_scratch,
            parent_slots_buffer.stride(0),
            self.tree_recover_buffers.visit_order.stride(0),
            self.tree_recover_buffers.branch_index.stride(0),
            self.tree_recover_buffers.visit_scratch.stride(0),
            tree_snapshot_branches(),
            S=slots,
            BS=1 << max(0, (slots - 1).bit_length()),
            num_warps=1,
        )
        if seq is not None:
            _TREE_ORDER_REFRESH_STATE[key] = (
                seq,
                self.tree_recover_buffers.visit_order,
                self.tree_recover_buffers.branch_index,
            )
        else:
            _TREE_ORDER_REFRESH_STATE.pop(key, None)
        return self.tree_recover_buffers.visit_order[:row_count]

    def _attach_non_spec_prefill_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        chunk_metadata: GDNChunkedPrefillMetadata | None,
        non_spec_cache_indices: torch.Tensor | None,
    ) -> GDNAttentionMetadata:
        attn_metadata.non_spec_prefill_metadata = None
        if not self._USE_COMMON_KERNEL_METADATA or attn_metadata.num_prefills <= 0:
            return attn_metadata

        if attn_metadata.non_spec_query_start_loc is None:
            raise RuntimeError("Expected attn_metadata.non_spec_query_start_loc for Ascend GDN non-spec prefill path.")
        if attn_metadata.prefill_query_start_loc is None:
            raise RuntimeError("Expected attn_metadata.prefill_query_start_loc for Ascend GDN non-spec prefill path.")
        if chunk_metadata is None:
            raise RuntimeError("Expected chunk metadata for Ascend GDN non-spec prefill path.")

        initial_state_mode = attn_metadata.has_initial_state
        if non_spec_cache_indices is None:
            raise RuntimeError("Expected non_spec_cache_indices for Ascend GDN prefill conv1d path.")
        prefill_num_rows = attn_metadata.non_spec_query_start_loc.size(0) - 1
        # MRV2 builds complete request metadata for recurrent attention.
        # Fresh requests must ignore reused convolution state on every rank.
        attn_metadata.non_spec_prefill_metadata = GDNPrefillMetadata(
            causal_conv1d=GDNCausalConv1dMetadata(
                query_start_loc=attn_metadata.non_spec_query_start_loc,
                cache_indices=non_spec_cache_indices[:prefill_num_rows],
                initial_state_mode=initial_state_mode,
            ),
            chunk=chunk_metadata,
        )
        return attn_metadata

    def _attach_spec_decode_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        actual_seq_lengths: torch.Tensor | None = None,
        cache_indices: torch.Tensor | None = None,
        init_state_indices: torch.Tensor | None = None,
        conv_window_rows: torch.Tensor | None = None,
        conv_prefix_src: torch.Tensor | None = None,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
        tree_state_pages: torch.Tensor | None = None,
        tree_parent_slots: torch.Tensor | None = None,
        tree_visit_order: torch.Tensor | None = None,
        tree_branch_index: torch.Tensor | None = None,
        tree_root_state_indices: torch.Tensor | None = None,
        tree_row_mask: torch.Tensor | None = None,
    ) -> GDNAttentionMetadata:
        attn_metadata.spec_decode_metadata = None
        if attn_metadata.spec_sequence_masks is None:
            return attn_metadata

        if attn_metadata.spec_query_start_loc is None:
            raise RuntimeError("Expected attn_metadata.spec_query_start_loc for Ascend GDN speculative path.")
        if attn_metadata.spec_state_indices_tensor is None:
            raise RuntimeError("Expected spec_state_indices_tensor for Ascend GDN speculative conv1d path.")
        if attn_metadata.num_accepted_tokens is None:
            raise RuntimeError("Expected num_accepted_tokens for Ascend GDN speculative conv1d path.")

        num_sequences = attn_metadata.num_spec_decodes
        actual_seq_lengths_buffer = None
        if self.use_full_cuda_graph and attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
            num_sequences = attn_metadata.spec_query_start_loc.size(0) - 1
            actual_seq_lengths_buffer = self.spec_actual_seq_lengths
        spec_num_rows = attn_metadata.spec_query_start_loc.size(0) - 1
        if self.tree_recoverssm and num_sequences == 1:
            # BS1 tree replay already has the exact [base, length] shape the
            # recurrent metadata expects. Reuse its graph-stable view instead
            # of issuing one device copy per GDN layer.
            actual_seq_lengths = attn_metadata.spec_query_start_loc[:2]
        elif conv_window_rows is not None and actual_seq_lengths is None:
            actual_seq_lengths = _build_actual_seq_lengths(
                attn_metadata.spec_query_start_loc,
                num_sequences,
                actual_seq_lengths_buffer,
            )
        # The indexed plan reads packed state tables. Tree packing runs when
        # the convolution has tree rows. Padding has query length zero.
        verify_plan = None
        if conv_window_rows is not None:
            verify_plan = self._build_tree_verify_plan(
                actual_seq_lengths[1:],
                attn_metadata.spec_state_indices_tensor[:spec_num_rows],
                None if init_state_indices is None else init_state_indices[:spec_num_rows],
                attn_metadata.num_actual_tokens,
                shared_gdn_tree,
            )

        if tree_state_pages is not None and self.tree_recover_committers is None:
            # One builder-owned callback list: each GDN layer appends its own
            # committer on its first RecoverSSM forward.
            self.tree_recover_committers = []
            if self.tree_recoverssm and not torch.npu.is_current_stream_capturing():
                # Pre-allocate the snapshot pool before the first compiled forward
                # (an fx-compiled first allocation would hold the compiler lock);
                # geometry from the GDN registry, lazy fallback for empty/in-capture.
                from vllm_ascend.attention.gdn import _TREE_RECOVER_GEOMETRY
                from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
                    get_tree_snapshot_state,
                )

                snapshot_capacity = (
                    self.vllm_config.scheduler_config.max_num_seqs
                )
                for hv, dv, dk in tuple(_TREE_RECOVER_GEOMETRY):
                    get_tree_snapshot_state(
                        snapshot_capacity, hv, dv, dk, tree_state_pages.device
                    )
        use_upstream_recurrent = False
        if self._USE_COMMON_KERNEL_METADATA and self.speculative_config:
            if getattr(self.speculative_config, "enable_adaptive_verification", False):
                # Variable query lengths must retain the previous accepted
                # state offset on every supported adaptive backend.
                use_upstream_recurrent = True
            else:
                # Retain the existing hardware-specific numerical workaround.
                fallback_min_query_len = get_current_hardware_profile().gdn_fixed_spec_recurrent_fallback_min_query_len
                use_upstream_recurrent = (
                    fallback_min_query_len is not None and self.num_spec + 1 >= fallback_min_query_len
                )
        # Select the index layout only after the existing recurrent route is
        # decided. Current FLA supports full 2-D checkpoint rows; use the same
        # layout for uniform graph capture and short-query replay.
        use_native_2d_state_indices = bool(
            self._USE_COMMON_KERNEL_METADATA and self.speculative_config and not use_upstream_recurrent
        )
        attn_metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
            use_upstream_recurrent=use_upstream_recurrent,
            use_native_2d_state_indices=use_native_2d_state_indices,
            use_upstream_conv=bool(
                self._USE_COMMON_KERNEL_METADATA
                and self.speculative_config
                and getattr(self.speculative_config, "enable_adaptive_verification", False)
            ),
            spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                query_start_loc=attn_metadata.spec_query_start_loc,
                cache_indices=(attn_metadata.spec_state_indices_tensor if cache_indices is None else cache_indices)[
                    :spec_num_rows
                ],
                num_accepted_tokens=attn_metadata.num_accepted_tokens[:spec_num_rows],
            ),
            actual_seq_lengths=(
                (
                    actual_seq_lengths[: num_sequences + 1]
                    if actual_seq_lengths is not None
                    else _build_actual_seq_lengths(
                        attn_metadata.spec_query_start_loc,
                        num_sequences,
                        actual_seq_lengths_buffer,
                    )
                )
                if self._USE_COMMON_KERNEL_METADATA and (init_state_indices is not None or not use_upstream_recurrent)
                else None
            ),
            init_state_indices=init_state_indices,
            conv_window_rows=conv_window_rows,
            conv_prefix_src=conv_prefix_src,
            verify_plan=verify_plan,
            tree_recoverssm=bool(tree_state_pages is not None and self.tree_recoverssm),
            tree_state_pages=tree_state_pages,
            tree_root_state_indices=tree_root_state_indices,
            tree_parent_slots=tree_parent_slots,
            tree_visit_order=tree_visit_order,
            tree_branch_index=tree_branch_index,
            tree_query_start_loc=(
                attn_metadata.spec_query_start_loc
                if tree_state_pages is not None and self.tree_recoverssm
                else None
            ),
            tree_row_mask=tree_row_mask,
            tree_replay_cache=None,
            tree_recover_committers=(
                self.tree_recover_committers
                if tree_state_pages is not None
                else None
            ),
            tree_recover_row_capacity=(
                # Request-row bound (NOT the buffer's token-row capacity):
                # tree tables carry one row per scheduled request, and the
                # scheduler never exceeds max_num_seqs of them.
                self.vllm_config.scheduler_config.max_num_seqs
                if tree_state_pages is not None
                else 0
            ),
        )
        return attn_metadata

    def _attach_non_spec_decode_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        non_spec_cache_indices: torch.Tensor | None,
        actual_seq_lengths: torch.Tensor | None = None,
    ) -> GDNAttentionMetadata:
        attn_metadata.non_spec_decode_metadata = None
        if not self._USE_COMMON_KERNEL_METADATA:
            return attn_metadata
        if attn_metadata.num_decodes <= 0:
            return attn_metadata

        if attn_metadata.non_spec_query_start_loc is None:
            raise RuntimeError("Expected non-spec query_start_loc for Ascend GDN non-spec decode path.")
        if non_spec_cache_indices is None:
            raise RuntimeError("Expected non_spec_cache_indices for Ascend GDN decode conv1d path.")

        num_sequences = attn_metadata.num_decodes
        non_spec_num_rows = attn_metadata.non_spec_query_start_loc.size(0) - 1
        actual_seq_lengths_buffer = None
        if self.use_full_cuda_graph and attn_metadata.num_prefills == 0 and attn_metadata.num_spec_decodes == 0:
            num_sequences = attn_metadata.non_spec_query_start_loc.size(0) - 1
            actual_seq_lengths_buffer = self.non_spec_actual_seq_lengths

        attn_metadata.non_spec_decode_metadata = GDNDecodeMetadata(
            causal_conv1d=GDNCausalConv1dMetadata(
                query_start_loc=attn_metadata.non_spec_query_start_loc,
                cache_indices=non_spec_cache_indices[:non_spec_num_rows],
                initial_state_mode=None,
            ),
            actual_seq_lengths=(
                actual_seq_lengths[: num_sequences + 1]
                if actual_seq_lengths is not None
                else _build_actual_seq_lengths(
                    attn_metadata.non_spec_query_start_loc, num_sequences, actual_seq_lengths_buffer
                )
            ),
        )
        return attn_metadata

    _SPEC_GRAPH_PAD_SLOT_ID = NULL_BLOCK_ID
    # Common GDN/KDA kernels consume prebuilt chunks and recurrent lengths.
    # 310P consumes top-level fields and only shares the spec conv wrapper.
    _USE_COMMON_KERNEL_METADATA = True

    def _can_pad_spec_decode(self, graph_request_count: int, num_spec_decode_tokens: int) -> bool:
        return (
            graph_request_count <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_bs
        )

    def _pad_spec_decode_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        graph_request_count: int,
    ) -> None:
        """Materialize speculative decode metadata at graph request granularity."""
        actual_request_count = attn_metadata.num_spec_decodes
        spec_state_indices = attn_metadata.spec_state_indices_tensor
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_query_start_loc = attn_metadata.spec_query_start_loc
        num_accepted_tokens = attn_metadata.num_accepted_tokens
        assert spec_state_indices is not None
        assert spec_sequence_masks is not None
        assert spec_query_start_loc is not None
        assert num_accepted_tokens is not None

        # Request and token buffers have different capacities under MTP.
        # Check token indices separately before modifying any captured inputs.
        assert attn_metadata.non_spec_token_indx is not None
        assert attn_metadata.spec_token_indx is not None
        if attn_metadata.spec_token_indx.numel() > self.spec_token_indx.numel():
            raise ValueError("Spec token indices exceed the graph token buffer capacity")
        if attn_metadata.non_spec_token_indx.numel() > self.non_spec_token_indx.numel():
            raise ValueError("Non-spec token indices exceed the graph token buffer capacity")

        attn_metadata.spec_state_indices_tensor = _materialize_graph_request_tensor(
            self.spec_state_indices_tensor,
            spec_state_indices,
            actual_request_count,
            graph_request_count,
            self._SPEC_GRAPH_PAD_SLOT_ID,
        )
        attn_metadata.spec_sequence_masks = _materialize_graph_request_tensor(
            self.spec_sequence_masks,
            spec_sequence_masks,
            actual_request_count,
            graph_request_count,
            False,
        )

        non_spec_token_count = attn_metadata.non_spec_token_indx.size(0)
        spec_token_count = attn_metadata.spec_token_indx.size(0)
        self.non_spec_token_indx[:non_spec_token_count].copy_(
            attn_metadata.non_spec_token_indx,
            non_blocking=True,
        )
        self.spec_token_indx[:spec_token_count].copy_(
            attn_metadata.spec_token_indx,
            non_blocking=True,
        )
        attn_metadata.non_spec_token_indx = self.non_spec_token_indx[:non_spec_token_count]
        attn_metadata.spec_token_indx = self.spec_token_indx[:spec_token_count]

        attn_metadata.spec_query_start_loc = _materialize_graph_query_start_loc(
            self.spec_query_start_loc,
            spec_query_start_loc,
            actual_request_count,
            graph_request_count,
        )
        attn_metadata.num_accepted_tokens = _materialize_graph_request_tensor(
            self.num_accepted_tokens,
            num_accepted_tokens,
            actual_request_count,
            graph_request_count,
            _GDN_GRAPH_DUMMY_ACCEPTED_TOKEN_COUNT,
        )

    def _materialize_cached_spec_decode(self, metadata: GDNAttentionMetadata, graph_request_count: int) -> None:
        """Refresh graph-owned pure decode buffers in one NPU launch."""
        from vllm_ascend.ops.triton.mamba.cached_decode import materialize_cached_gdn_decode

        assert self.spec_actual_seq_lengths is not None
        actual_request_count = metadata.num_spec_decodes
        token_count = metadata.spec_token_indx.numel()
        assert metadata.non_spec_token_indx.numel() == 0
        materialize_cached_gdn_decode(
            self._map_state_page_columns(metadata.spec_state_indices_tensor),
            metadata.spec_query_start_loc,
            metadata.num_accepted_tokens,
            metadata.spec_token_indx,
            self.spec_state_indices_tensor,
            self.spec_query_start_loc,
            self.num_accepted_tokens,
            self.spec_token_indx,
            self.spec_sequence_masks,
            self.spec_actual_seq_lengths,
            actual_request_count,
            graph_request_count,
        )
        metadata.spec_state_indices_tensor = self.spec_state_indices_tensor[:graph_request_count]
        metadata.spec_query_start_loc = self.spec_query_start_loc[: graph_request_count + 1]
        metadata.num_accepted_tokens = self.num_accepted_tokens[:graph_request_count]
        metadata.spec_sequence_masks = self.spec_sequence_masks[:graph_request_count]
        metadata.spec_token_indx = self.spec_token_indx[:token_count]
        metadata.non_spec_token_indx = self.non_spec_token_indx[:0]
        if metadata.spec_decode_metadata is None:
            metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
                spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                    query_start_loc=metadata.spec_query_start_loc,
                    cache_indices=metadata.spec_state_indices_tensor,
                    num_accepted_tokens=metadata.num_accepted_tokens,
                ),
                actual_seq_lengths=self.spec_actual_seq_lengths[: graph_request_count + 1],
            )
        else:
            # Keep the descriptor's adaptive policy fields and the
            # actual_seq_lengths=None contract; only the refreshed buffers move.
            spec = metadata.spec_decode_metadata
            metadata.spec_decode_metadata = replace(
                spec,
                spec_causal_conv1d=replace(
                    spec.spec_causal_conv1d,
                    query_start_loc=metadata.spec_query_start_loc,
                    cache_indices=metadata.spec_state_indices_tensor,
                    num_accepted_tokens=metadata.num_accepted_tokens,
                ),
            )

    def _pad_decode_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        graph_request_count: int,
    ) -> None:
        """Materialize non-speculative decode metadata at request granularity."""
        # Ordinary decode has one token per live request. Zero-length graph
        # rows (including idle DP batches) must not copy stale state indices.
        actual_request_count = attn_metadata.num_decode_tokens
        state_indices = attn_metadata.non_spec_state_indices_tensor
        query_start_loc = attn_metadata.non_spec_query_start_loc
        assert state_indices is not None
        assert query_start_loc is not None

        attn_metadata.non_spec_state_indices_tensor = _materialize_graph_request_tensor(
            self.non_spec_state_indices_tensor,
            state_indices,
            actual_request_count,
            graph_request_count,
            NULL_BLOCK_ID,
        )
        attn_metadata.non_spec_query_start_loc = _materialize_graph_query_start_loc(
            self.non_spec_query_start_loc,
            query_start_loc,
            actual_request_count,
            graph_request_count,
        )

    def _build_fused_metadata(
        self,
        m: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None,
        spec_sequence_masks_cpu: torch.Tensor | None,
        num_spec_decodes: int,
        graph_request_count: int,
        batch: tuple[int, int, int, int, int, torch.Tensor | None],
    ) -> GDNAttentionMetadata | None:
        return None

    def _get_decode_layout_key(
        self,
        common: CommonAttentionMetadata,
        draft_tokens: torch.Tensor | None,
        accepted_tokens: torch.Tensor | None,
        num_actual_reqs: int | None,
    ) -> tuple | None:
        """Identify a pure MRV2 linear decode layout using host metadata only."""
        # A shape match does not imply a tree match. The linear cache does
        # not refresh parent-state pages or convolution history for each step.
        if self.spec_tree_slots is not None:
            return None
        if not (self.supports_update_block_table and self.use_full_cuda_graph and self.use_spec_decode):
            return None
        if draft_tokens is None or accepted_tokens is None or draft_tokens.device.type != "cpu":
            return None
        graph_reqs = common.num_reqs
        actual_reqs = graph_reqs if num_actual_reqs is None else num_actual_reqs
        if not 0 < actual_reqs <= graph_reqs or draft_tokens.numel() < graph_reqs:
            return None
        prefilling = common.is_prefilling
        if prefilling is not None:
            if prefilling.device.type != "cpu" or any(prefilling[:actual_reqs].tolist()):
                return None
        drafts = tuple(draft_tokens[:graph_reqs].tolist())
        if any(count < 0 for count in drafts[:actual_reqs]):
            return None
        queries = tuple(common.query_start_loc_cpu[: graph_reqs + 1].tolist())
        if len(queries) != graph_reqs + 1 or any(
            not 0 < queries[i + 1] - queries[i] <= self.num_spec + 1 for i in range(actual_reqs)
        ):
            return None
        host_lengths = common.seq_lens_cpu_upper_bound
        # Padding normalization depends on zero host lengths, not their values.
        padding = None if host_lengths is None else tuple(length == 0 for length in host_lengths[:graph_reqs].tolist())
        return (graph_reqs, actual_reqs, queries, drafts, padding, common.num_actual_tokens)

    @property
    def _num_mamba_speculative_blocks(self) -> int:
        return self.num_speculative_blocks

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
        tree_parents: torch.Tensor | None = None,
        tree_num_nodes: torch.Tensor | None = None,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
        tree_order_stamp: "_StepOrderStamp | None" = None,
    ) -> GDNAttentionMetadata:
        runtime_batch = num_actual_reqs is not None
        # Normalize FIA's full-width dummy queries before slicing requests:
        # its common token count may still include those inactive rows.
        layout_key = self._get_decode_layout_key(
            common_attn_metadata, num_decode_draft_tokens_cpu, num_accepted_tokens, num_actual_reqs
        )
        # Preserve padding normalization and its current query Tensor before
        # reusing a host layout. Captured inputs can be overwritten by other
        # executions even when the next batch has the same host shape.
        if self.use_full_cuda_graph and self.use_spec_decode:
            common_attn_metadata = _remove_spec_graph_padding_queries(
                common_attn_metadata,
                num_decode_draft_tokens_cpu,
                num_actual_reqs=num_actual_reqs,
            )
        if layout_key is not None and layout_key == self._decode_layout_key:
            assert self._decode_layout_metadata is not None
            assert num_accepted_tokens is not None
            # Ascend descriptors are attached dynamically on older vLLM
            # releases, so dataclasses.replace would discard those fields.
            metadata = copy(self._decode_layout_metadata)
            num_reqs = metadata.gdn_num_reqs
            metadata.gdn_seq_lens = common_attn_metadata.seq_lens[:num_reqs]
            metadata.spec_query_start_loc = common_attn_metadata.query_start_loc[: num_reqs + 1]
            # A cached pure decode layout has an identity speculative row map.
            # Keep current accepted counts in the graph-owned buffer below.
            metadata.num_accepted_tokens = num_accepted_tokens[:num_reqs]
            aligned = self.mamba_aligned_state_indices
            block_table = (
                aligned[:num_reqs]
                if aligned is not None
                else self._get_mamba_block_table(
                    common_attn_metadata.block_table_tensor[:num_reqs],
                    metadata.gdn_seq_lens,
                    get_mamba_cache_mode(self.vllm_config.cache_config),
                )
            )
            metadata.spec_state_indices_tensor = block_table[:, : self.num_spec + 1]
            if (
                self._USE_COMMON_KERNEL_METADATA
                and metadata.spec_state_indices_tensor.device.type == "npu"
                and all(
                    value.dtype == torch.int32
                    for value in (
                        metadata.spec_state_indices_tensor,
                        metadata.spec_query_start_loc,
                        metadata.num_accepted_tokens,
                        metadata.spec_token_indx,
                    )
                )
            ):
                self._materialize_cached_spec_decode(metadata, common_attn_metadata.num_reqs)
            else:
                self._pad_spec_decode_metadata(metadata, common_attn_metadata.num_reqs)
                self._attach_spec_decode_metadata(metadata)
            # Re-attaching the descriptors above drops the host-only bindings
            # (dedicated 1-D convolution indices and the shared output buffer),
            # so the cache-hit path must finalize like the full build does.
            return self._finalize_metadata(metadata)
        self._decode_layout_key = None
        self._decode_layout_metadata = None
        m = common_attn_metadata
        # Common metadata follows the padded graph shape. Build request-phase
        # metadata from the logical batch, then materialize graph-sized buffers.
        graph_request_count = m.num_reqs
        if num_actual_reqs is None:
            num_actual_reqs = graph_request_count
        elif not 0 <= num_actual_reqs <= graph_request_count:
            raise ValueError(
                f"num_actual_reqs ({num_actual_reqs}) must be between 0 and graph_request_count ({graph_request_count})"
            )

        if num_actual_reqs < graph_request_count:
            m = m.unpadded(m.num_actual_tokens, num_actual_reqs)
            if num_accepted_tokens is not None:
                num_accepted_tokens = num_accepted_tokens[:num_actual_reqs]
            if num_decode_draft_tokens_cpu is not None:
                num_decode_draft_tokens_cpu = num_decode_draft_tokens_cpu[:num_actual_reqs]
        m = _treat_single_token_prefills_with_state_as_decodes(m)

        spec_sequence_masks_cpu: torch.Tensor | None = None
        spec_sequence_indices: torch.Tensor | None = None
        non_spec_sequence_indices: torch.Tensor | None = None
        spec_setup = None
        if not self.use_spec_decode or num_decode_draft_tokens_cpu is None:
            spec_sequence_masks = None
            num_spec_decodes = 0
        elif self.spec_tree_slots is None:
            num_reqs = num_decode_draft_tokens_cpu.numel()
            spec_sequence_masks_cpu = self.spec_sequence_masks_cpu[:num_reqs]
            # Zero-draft decode rows still need the previous accepted state.
            torch.ge(num_decode_draft_tokens_cpu, 0, out=spec_sequence_masks_cpu)
            adaptive = bool(
                self.speculative_config and getattr(self.speculative_config, "enable_adaptive_verification", False)
            )
            if (
                not self._USE_COMMON_KERNEL_METADATA
                and not adaptive
                and not runtime_batch
                and not torch.any(num_decode_draft_tokens_cpu > 0).item()
            ):
                # Preserve the legacy 310P capture route. Common-kernel
                # backends must retain the speculative route even at length 1.
                spec_sequence_masks_cpu.zero_()
            num_spec_decodes = int(spec_sequence_masks_cpu.sum())
            if num_spec_decodes == 0:
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
            else:
                spec_sequence_masks = self.spec_sequence_masks[:num_reqs]

        else:
            num_reqs = num_decode_draft_tokens_cpu.numel()
            # One shared numpy pass per step instead of an aten dispatch
            # chain (ge/sum/item/nonzero) per cache group.
            spec_setup = _get_shared_spec_setup(
                m.query_start_loc_cpu,
                num_decode_draft_tokens_cpu,
                num_reqs,
            )
            spec_sequence_masks_cpu = self.spec_sequence_masks_cpu[:num_reqs]
            mask_np = spec_setup["mask_np"]
            if bool(mask_np.any()):
                spec_sequence_masks_cpu.numpy()[:] = mask_np
            else:
                # Dynamic speculative decoding can be enabled while this batch
                # carries no draft tokens. Keep the normal prefill/decode split.
                spec_sequence_masks_cpu.numpy()[:].fill(False)
            num_spec_decodes = spec_setup["num_spec_decodes"]
            if num_spec_decodes == 0:
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
            else:
                spec_sequence_masks = self.spec_sequence_masks[:num_reqs]
                spec_sequence_masks.copy_(spec_sequence_masks_cpu, non_blocking=True)
                spec_sequence_indices, non_spec_sequence_indices = self._copy_sequence_indices_to_device(
                    spec_sequence_masks_cpu,
                    num_spec_decodes,
                    spec_setup["spec_indices_np"],
                    spec_setup["non_spec_indices_np"],
                )

        batch = _split_gdn_batch(m, spec_sequence_masks_cpu, num_spec_decodes)
        (
            num_decodes,
            num_prefills,
            num_decode_tokens,
            num_prefill_tokens,
            num_spec_decode_tokens,
            non_spec_query_start_loc_cpu,
        ) = batch
        pad_spec_decode = (
            self.use_full_cuda_graph
            and num_spec_decodes > 0
            and num_prefills == 0
            and num_decodes == 0
            and self._can_pad_spec_decode(graph_request_count, num_spec_decode_tokens)
        )
        if (
            self.spec_tree_slots is None
            and runtime_batch
            and num_actual_reqs > 0
            and not (self._ascend_gdn_checkpoints and num_prefills)
        ):
            fused = self._build_fused_metadata(
                m, num_accepted_tokens, spec_sequence_masks_cpu, num_spec_decodes, graph_request_count, batch
            )
            if fused is not None:
                # This path returns before the request-level fields below are
                # attached, but ``update_block_table`` still needs them when a
                # later cache group reuses this metadata.
                fused.gdn_num_reqs = m.num_reqs
                fused.gdn_graph_rows = graph_request_count
                fused.gdn_seq_lens = m.seq_lens
                # Pure speculative rows already form a prefix. Only a mixed
                # batch needs row indices to rebind the next group's table.
                if spec_sequence_masks_cpu is not None and (num_prefills or num_decodes):
                    spec_sequence_indices, non_spec_sequence_indices = self._copy_sequence_indices_to_device(
                        spec_sequence_masks_cpu, num_spec_decodes
                    )
                fused.spec_sequence_indices = spec_sequence_indices
                fused.non_spec_sequence_indices = non_spec_sequence_indices
                return fused

        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        mamba_cache_mode = get_mamba_cache_mode(self.vllm_config.cache_config)
        mamba_block_table = m.block_table_tensor
        # Restrict recurrent state lookup to real request rows.
        if mamba_cache_mode != "none" and mamba_block_table.shape[0] != m.seq_lens.shape[0]:
            mamba_block_table = mamba_block_table[: m.seq_lens.shape[0]]
        aligned_indices = getattr(self, "mamba_aligned_state_indices", None)
        if aligned_indices is not None:
            block_table_tensor = aligned_indices[: m.num_reqs]
        elif m.num_reqs == 0 and mamba_cache_mode == "align":
            # Match the helper's (0, state_slots) shape without device work.
            block_table_tensor = mamba_block_table[:0, : 1 + self._num_mamba_speculative_blocks]
        else:
            block_table_tensor = self._get_mamba_block_table(mamba_block_table, m.seq_lens, mamba_cache_mode)

        non_spec_conv1d_cache_indices: torch.Tensor | None = None
        if spec_sequence_masks is not None and self.spec_tree_slots is None:
            assert spec_sequence_masks_cpu is not None
            spec_sequence_masks.copy_(spec_sequence_masks_cpu, non_blocking=True)

        spec_init_state_indices: torch.Tensor | None = None
        spec_conv_window_rows: torch.Tensor | None = None
        spec_conv_prefix_src: torch.Tensor | None = None
        tree_recover_state_pages: torch.Tensor | None = None
        tree_recover_parent_slots: torch.Tensor | None = None
        tree_recover_root_pages: torch.Tensor | None = None
        tree_recover_rows: torch.Tensor | None = None
        if spec_sequence_masks is None:
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = None
            non_spec_state_indices_tensor = block_table_tensor[:, 0]
            non_spec_conv1d_cache_indices = block_table_tensor
            spec_query_start_loc = None
            non_spec_query_start_loc = query_start_loc
            num_accepted_tokens = None
        else:
            assert spec_sequence_masks_cpu is not None
            total_tokens = m.num_actual_tokens if spec_setup is not None else query_start_loc_cpu[-1].item()

            if num_prefills == 0 and num_decodes == 0:
                spec_token_size = min(
                    num_spec_decodes * (self.num_spec + 1),
                    total_tokens,
                )
                if spec_setup is None:
                    spec_token_indx = torch.arange(spec_token_size, dtype=torch.int32, device=query_start_loc.device)
                else:
                    # Share only tree metadata; width and device distinguish
                    # builders that happen to see the same CPU request layout.
                    arange_key = (self.num_spec, query_start_loc.device)
                    ranges = spec_setup.setdefault("spec_token_aranges", {})
                    if arange_key not in ranges:
                        ranges[arange_key] = torch.arange(
                            num_spec_decodes * (self.num_spec + 1),
                            dtype=torch.int32,
                            device=query_start_loc.device,
                        )
                    spec_token_indx = ranges[arange_key][:spec_token_size]
                non_spec_token_indx = torch.empty(
                    0,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                if self.spec_tree_slots is None:
                    spec_state_indices_tensor = block_table_tensor[:num_spec_decodes, : self.num_spec + 1]
                else:
                    spec_state_indices_tensor = self._select_spec_state_indices(
                        block_table_tensor, spec_sequence_indices
                    )
                non_spec_state_indices_tensor = None
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
            else:
                if spec_setup is None:
                    spec_sequence_indices, non_spec_sequence_indices = self._copy_sequence_indices_to_device(
                        spec_sequence_masks_cpu, num_spec_decodes
                    )
                query_lens = query_start_loc[1:] - query_start_loc[:-1]
                spec_token_masks = torch.repeat_interleave(
                    spec_sequence_masks,
                    query_lens,
                    output_size=total_tokens,
                )
                index = _stable_argsort_for_npu(spec_token_masks)
                num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
                non_spec_token_indx = index[:num_non_spec_tokens]
                spec_token_indx = index[num_non_spec_tokens:]

                spec_state_indices_tensor = self._select_spec_state_indices(
                    block_table_tensor,
                    spec_sequence_indices,
                )
                non_spec_state_indices_tensor = torch.index_select(
                    block_table_tensor[:, 0],
                    0,
                    non_spec_sequence_indices,
                )
                non_spec_conv1d_cache_indices = non_spec_state_indices_tensor
                spec_query_lens = torch.index_select(
                    query_lens,
                    0,
                    spec_sequence_indices,
                )
                non_spec_query_lens = torch.index_select(
                    query_lens,
                    0,
                    non_spec_sequence_indices,
                )

                spec_query_start_loc = torch.zeros(
                    num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    spec_query_lens,
                    dim=0,
                    out=spec_query_start_loc[1:],
                )
                non_spec_query_start_loc = torch.zeros(
                    query_lens.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    non_spec_query_lens,
                    dim=0,
                    out=non_spec_query_start_loc[1:],
                )

            assert num_accepted_tokens is not None
            if num_prefills == 0 and num_decodes == 0 and (spec_setup is None or spec_setup["num_zero_len"] == 0):
                # Every row is a speculative row, so the spec selection is the
                # identity: the leading rows already are the spec rows. A view
                # keeps the current step's values (the accepted counts change
                # every step) without a dispatch.
                num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
            else:
                num_accepted_tokens = torch.index_select(
                    num_accepted_tokens,
                    0,
                    spec_sequence_indices,
                )
            if self.spec_tree_slots is not None:
                query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
                # Tokens each speculative request verifies; a row may be shorter
                # than the tree width, see _build_tree_init_state_indices.
                spec_row_widths = query_lens_cpu[spec_sequence_masks_cpu]
                if self.tree_recoverssm and spec_state_indices_tensor.ndim == 2:
                    # RecoverSSM tree tables from the unpacked state-page
                    # table: pages, root column and live-row mask.

                    tree_recover_state_pages = spec_state_indices_tensor
                    selected_parents = torch.index_select(
                        tree_parents.to(spec_sequence_indices.device, non_blocking=True),
                        0,
                        spec_sequence_indices,
                    )
                    selected_nodes = torch.index_select(
                        tree_num_nodes.to(spec_sequence_indices.device, non_blocking=True),
                        0,
                        spec_sequence_indices,
                    )
                    tree_recover_parent_slots = torch.full(
                        (selected_parents.shape[0], self.spec_tree_slots),
                        -1,
                        dtype=torch.int32,
                        device=selected_parents.device,
                    )
                    tree_recover_parent_slots[:, 1:] = selected_parents[
                        :, : self.spec_tree_slots - 1
                    ].to(torch.int32)
                    chain = torch.arange(
                        self.spec_tree_slots - 1,
                        device=selected_parents.device,
                        dtype=torch.int32,
                    ).unsqueeze(0).expand_as(tree_recover_parent_slots[:, 1:])
                    tree_recover_parent_slots[:, 1:] = torch.where(
                        selected_nodes[:, None] > 0,
                        tree_recover_parent_slots[:, 1:],
                        chain,
                    )
                    # The committed checkpoint page is the previous step's
                    # accepted cursor, not necessarily column zero.
                    tree_recover_root_pages = (
                        torch.gather(
                            tree_recover_state_pages,
                            1,
                            (num_accepted_tokens - 1)
                            .clamp_min(0)
                            .to(torch.long)
                            .unsqueeze(1),
                        )
                        .squeeze(1)
                        .contiguous()
                    )
                    tree_recover_rows = (selected_nodes > 0).to(torch.bool)
                if shared_gdn_tree is not None:
                    # Complete uniform rows already have token-major order.
                    # Share logical columns/windows and bind this group's pages.
                    if (
                        self.spec_tree_slots != shared_gdn_tree.slots
                        or self.spec_conv_width != shared_gdn_tree.conv_width
                        or graph_request_count != shared_gdn_tree.rows
                        or num_spec_decodes != shared_gdn_tree.rows
                        or num_prefills != 0
                        or num_decodes != 0
                        or not (spec_row_widths.numpy() == shared_gdn_tree.slots).all()
                    ):
                        raise ValueError("shared GDN tree metadata requires complete speculative tree rows")
                    spec_init_state_indices = shared_gdn_tree.bind_init_state_indices(spec_state_indices_tensor)
                    spec_conv_window_rows = shared_gdn_tree.conv_window_rows
                    spec_conv_prefix_src = shared_gdn_tree.conv_prefix_src
                else:
                    spec_init_state_indices = self._build_tree_init_state_indices(
                        spec_state_indices_tensor,
                        num_accepted_tokens,
                        query_lens_cpu,
                        spec_sequence_masks_cpu,
                        tree_parents,
                        tree_num_nodes,
                        spec_sequence_indices,
                    )
                    spec_conv_window_rows, spec_conv_prefix_src = self._build_tree_conv_rows(
                        num_accepted_tokens,
                        tree_parents,
                        tree_num_nodes,
                        spec_sequence_indices,
                        prev_path_node_ids,
                        prev_num_sampled,
                        row_widths=spec_row_widths,
                        conv_op_rows=graph_request_count if pad_spec_decode else num_spec_decodes,
                    )
                    if spec_init_state_indices is not None and self.spec_conv_window_rows is not None:
                        # Same token-offset packing for the state pages; the conv path
                        # keeps reading the table per row at each token start.
                        spec_state_indices_tensor = _pack_tree_rows_to_tokens(
                            spec_state_indices_tensor,
                            spec_row_widths,
                            spec_state_indices_tensor.shape[1],
                        )
        # A FULL graph retains captured speculative conv/recurrent tasks. Clear
        # their stable inputs on every no-spec replay so an idle or prefill
        # batch cannot mutate state belonging to the preceding request.
        if self.use_full_cuda_graph and self.use_spec_decode and num_spec_decodes == 0:
            self._reset_spec_decode_graph_inputs(graph_request_count)

        chunk_indices: torch.Tensor | None = None
        chunk_offsets: torch.Tensor | None = None
        prefill_query_start_loc: torch.Tensor | None = None
        prefill_query_start_loc_cpu: torch.Tensor | None = None
        prefill_state_indices: torch.Tensor | None = None
        prefill_has_initial_state: torch.Tensor | None = None
        checkpoint = None
        active_prefill_rows = None
        non_spec_chunked_prefill_metadata: GDNChunkedPrefillMetadata | None = None
        if num_prefills > 0:
            if spec_sequence_masks is None and num_decodes > 0:
                assert non_spec_query_start_loc is not None
                assert non_spec_query_start_loc_cpu is not None
                assert non_spec_state_indices_tensor is not None
                prefill_query_start_loc = non_spec_query_start_loc[num_decodes:] - num_decode_tokens
                prefill_query_start_loc_cpu = non_spec_query_start_loc_cpu[num_decodes:] - num_decode_tokens
                prefill_state_indices = non_spec_state_indices_tensor[num_decodes:]
            else:
                prefill_query_start_loc = non_spec_query_start_loc
                prefill_query_start_loc_cpu = non_spec_query_start_loc_cpu
                prefill_state_indices = non_spec_state_indices_tensor

            assert prefill_query_start_loc_cpu is not None
            if self._ascend_gdn_checkpoints:
                assert prefill_state_indices is not None
                if spec_sequence_masks_cpu is None:
                    prefill_rows = list(range(num_decodes, m.num_reqs))
                else:
                    non_spec_rows = [i for i, is_spec in enumerate(spec_sequence_masks_cpu.tolist()) if not is_spec]
                    prefill_rows = non_spec_rows[num_decodes:]
                # Chunk indices use compact row numbers. Keep the planner and
                # recurrence aligned when padded requests have no tokens.
                live_rows = prefill_query_start_loc_cpu.diff() > 0
                if not live_rows.all():
                    active_rows_cpu = live_rows.nonzero(as_tuple=True)[0]
                    active_prefill_rows = active_rows_cpu.to(query_start_loc.device, non_blocking=True)
                    prefill_state_indices = prefill_state_indices.index_select(0, active_prefill_rows)
                    prefill_rows = [prefill_rows[row] for row in active_rows_cpu.tolist()]
                    prefill_query_start_loc_cpu = torch.cat(
                        (prefill_query_start_loc_cpu[:1], prefill_query_start_loc_cpu[1:][live_rows])
                    )
                    prefill_query_start_loc = prefill_query_start_loc_cpu.to(query_start_loc.device, non_blocking=True)
                checkpoint = self.checkpoint_builder.build(m, prefill_rows)
                if checkpoint is not None:
                    # Do not round at a boundary without a reserved cache page.
                    valid_state_mask = checkpoint.state_indices != NULL_BLOCK_ID
                    checkpoint.checkpoint_offsets.masked_fill_(~valid_state_mask, 0)
                    checkpoint.valid_state_mask = valid_state_mask
            if self._USE_COMMON_KERNEL_METADATA:
                non_spec_chunked_prefill_metadata = _build_non_spec_chunked_prefill_metadata(
                    self,
                    prefill_query_start_loc_cpu,
                    query_start_loc.device,
                    build_device_metadata=self.build_device_chunk_metadata or self._ascend_gdn_checkpoints,
                )
                # Common GDN/KDA callers also consume the upstream chunk fields.
                chunk_indices = non_spec_chunked_prefill_metadata.chunk_indices_chunk64
                chunk_offsets = non_spec_chunked_prefill_metadata.chunk_offsets_chunk64

        if num_prefills > 0:
            has_initial_state = self._build_prefill_has_initial_state(
                context_lens_tensor=m.compute_num_computed_tokens(),
                non_spec_sequence_indices=non_spec_sequence_indices,
            )
            if spec_sequence_masks is None and num_decodes > 0:
                prefill_has_initial_state = has_initial_state[num_decodes:]
            else:
                prefill_has_initial_state = has_initial_state
            if active_prefill_rows is not None:
                prefill_has_initial_state = prefill_has_initial_state.index_select(0, active_prefill_rows)
        else:
            has_initial_state = None

        assert not (num_decodes > 0 and num_spec_decodes > 0), (
            f"num_decodes: {num_decodes}, num_spec_decodes: {num_spec_decodes}"
        )

        attn_metadata = GDNAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            has_initial_state=has_initial_state,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            prefill_query_start_loc=prefill_query_start_loc,
            prefill_state_indices=prefill_state_indices,
            prefill_has_initial_state=prefill_has_initial_state,
            spec_query_start_loc=spec_query_start_loc,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            spec_sequence_masks=spec_sequence_masks,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            checkpoint=checkpoint,
        )
        if pad_spec_decode:
            self._pad_spec_decode_metadata(attn_metadata, graph_request_count)
            if spec_init_state_indices is not None:
                assert self.spec_init_state_indices is not None
                self.spec_init_state_indices[:num_spec_decodes].copy_(spec_init_state_indices, non_blocking=True)
                spec_init_state_indices = self.spec_init_state_indices[:graph_request_count]
                spec_init_state_indices[num_spec_decodes:].fill_(NULL_BLOCK_ID)
            if spec_conv_window_rows is not None:
                assert spec_conv_prefix_src is not None
                assert self.spec_conv_window_rows is not None and self.spec_conv_prefix_src is not None
                self.spec_conv_window_rows[: spec_conv_window_rows.size(0)].copy_(
                    spec_conv_window_rows, non_blocking=True
                )
                self.spec_conv_prefix_src[: spec_conv_prefix_src.size(0)].copy_(spec_conv_prefix_src, non_blocking=True)
                spec_conv_window_rows = self.spec_conv_window_rows[: graph_request_count * self.spec_tree_slots]
                spec_conv_prefix_src = self.spec_conv_prefix_src[:graph_request_count]
        elif (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_spec_decodes == 0
            and graph_request_count <= self.decode_cudagraph_max_bs
        ):
            self._pad_decode_metadata(attn_metadata, graph_request_count)
            non_spec_conv1d_cache_indices = attn_metadata.non_spec_state_indices_tensor
        # Attach once, using the final graph-stable Tensor references.
        tree_row_count = (
            0
            if attn_metadata.spec_query_start_loc is None
            else attn_metadata.spec_query_start_loc.size(0) - 1
        )
        tree_recover = self._materialize_tree_recover_buffers(
            tree_recover_state_pages,
            tree_recover_parent_slots,
            tree_recover_root_pages,
            tree_recover_rows,
            tree_row_count,
            tree=(
                shared_gdn_tree
                if shared_gdn_tree is not None
                else tree_order_stamp
            ),
        )
        self._attach_non_spec_prefill_metadata(
            attn_metadata, non_spec_chunked_prefill_metadata, non_spec_conv1d_cache_indices
        )
        self._attach_spec_decode_metadata(
            attn_metadata,
            init_state_indices=spec_init_state_indices,
            conv_window_rows=spec_conv_window_rows,
            conv_prefix_src=spec_conv_prefix_src,
            shared_gdn_tree=shared_gdn_tree,
            tree_state_pages=None if tree_recover is None else tree_recover.state_pages,
            tree_parent_slots=None if tree_recover is None else tree_recover.parent_slots,
            tree_visit_order=None if tree_recover is None else tree_recover.visit_order,
            tree_branch_index=None if tree_recover is None else tree_recover.branch_index,
            tree_root_state_indices=(
                None if tree_recover is None else tree_recover.root_state_indices
            ),
            tree_row_mask=None if tree_recover is None else tree_recover.row_mask,
        )
        self._attach_non_spec_decode_metadata(attn_metadata, non_spec_conv1d_cache_indices)
        # NPU gathers must use device indices, avoiding host-mask transfers on
        # every cache group. These request-level results remain shared on update.
        attn_metadata.gdn_num_reqs = m.num_reqs
        attn_metadata.gdn_graph_rows = graph_request_count
        attn_metadata.gdn_seq_lens = m.seq_lens
        attn_metadata.spec_sequence_indices = spec_sequence_indices
        attn_metadata.non_spec_sequence_indices = non_spec_sequence_indices
        if (
            layout_key is not None
            and num_spec_decodes == num_actual_reqs
            and num_prefills == 0
            and num_decodes == 0
            and self._can_pad_spec_decode(graph_request_count, num_spec_decode_tokens)
            and getattr(attn_metadata, "checkpoint", None) is None
        ):
            self._decode_layout_key = layout_key
            # The template owns immutable layout sources, not captured inputs.
            # Every hit copies them back into the current graph buffers.
            template = copy(attn_metadata)
            for name in (
                "spec_sequence_masks",
                "spec_token_indx",
                "non_spec_token_indx",
                "spec_sequence_indices",
                "non_spec_sequence_indices",
            ):
                layout_source = getattr(attn_metadata, name)
                setattr(template, name, None if layout_source is None else layout_source.clone())
            self._decode_layout_metadata = template
        return self._finalize_metadata(attn_metadata)

    def _finalize_metadata(
        self,
        metadata: GDNAttentionMetadata,
        fused: bool = False,
        *,
        zero_output_buffer: bool = True,
    ) -> GDNAttentionMetadata:
        return metadata

    def _requires_post_update_finalize(self, metadata: GDNAttentionMetadata) -> bool:
        """Whether update_block_table() must rebuild caller-visible descriptors."""
        return False

    def _finalize_updated_metadata(self, metadata: GDNAttentionMetadata) -> GDNAttentionMetadata:
        if self._requires_post_update_finalize(metadata):
            return self._finalize_metadata(metadata)
        return metadata

    def _queue_spec_conv_indices(self, graph_state_updates: list, conv_index_updates: list, rows: int) -> torch.Tensor:
        """Read column zero after the batched state writes, including padding and resets."""
        assert self._spec_conv_indices is not None
        column = self._spec_state_first_column
        if column is None or column.data_ptr() != self.spec_state_indices_tensor.data_ptr():
            column = self._spec_state_first_column = self.spec_state_indices_tensor[:, 0]
        view = self._spec_conv_indices_view
        if view is None or view.size(0) != rows or view.data_ptr() != self._spec_conv_indices.data_ptr():
            view = self._spec_conv_indices_view = self._spec_conv_indices[:rows]
        if not conv_index_updates:
            # The leader owns the state writer. Reuse the first follower's idle
            # writer so both pointer tables stay cached across steps.
            graph_state_updates.append(partial(self.graph_state_updater.apply, conv_index_updates))
        conv_index_updates.append((column, self._spec_conv_indices, rows, rows, NULL_BLOCK_ID, None))
        return view

    def update_block_table(
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor | None = None,
        graph_state_updates: list | None = None,
        conv_index_updates: list | None = None,
        *,
        defer_finalize: bool = False,
    ) -> GDNAttentionMetadata:
        """Follow upstream's update contract: replace only group-local inputs.

        Request tensors, graph buffers, chunks and recurrent lengths stay shared
        with the first group. Ascend's conv descriptors must rebind cache IDs.
        Followers of one leader can share conv_index_updates for this step
        to batch the refresh after graph_state_updates writes the state IDs.
        With defer_finalize, the caller owns finalization after graph writes.
        GDN does not consume slot_mapping.
        """
        assert self.supports_update_block_table
        m = metadata
        cache_mode = get_mamba_cache_mode(self.vllm_config.cache_config)
        if (
            graph_state_updates is not None
            and self.use_full_cuda_graph
            and m.num_prefills == 0
            and m.num_decodes == 0
            and m.num_spec_decodes > 0
            and getattr(m, "checkpoint", None) is None
            and self._can_pad_spec_decode(m.spec_query_start_loc.size(0) - 1, m.num_spec_decode_tokens)
        ):
            # The batched writer already bounds live rows and state columns.
            # Pass the full current table instead of rebuilding prefix views
            # for every cache group, and reuse only the captured output view.
            source = blk_table
            if cache_mode == "align":
                source = self.mamba_aligned_state_indices
                if source is None:
                    # vLLM #58737 asserts block_table rows match seq_lens rows.
                    source = self._get_mamba_block_table(
                        blk_table[: m.gdn_seq_lens.shape[0]], m.gdn_seq_lens, cache_mode
                    )
            graph_rows = m.spec_query_start_loc.size(0) - 1
            view = self._spec_state_view
            if (
                view is None
                or view.size(0) != graph_rows
                or view.data_ptr() != self.spec_state_indices_tensor.data_ptr()
            ):
                view = self.spec_state_indices_tensor[:graph_rows]
                self._spec_state_view = view
            graph_state_updates.append(
                (
                    source,
                    self.spec_state_indices_tensor,
                    m.num_spec_decodes,
                    graph_rows,
                    self._SPEC_GRAPH_PAD_SLOT_ID,
                    None,
                )
            )
            result = copy(m)
            result.spec_state_indices_tensor = view
            result.non_spec_state_indices_tensor = result.prefill_state_indices = None
            if m.spec_decode_metadata is not None:
                spec = m.spec_decode_metadata
                conv_indices = view
                if self._spec_conv_indices is not None and conv_index_updates is not None:
                    conv_indices = self._queue_spec_conv_indices(graph_state_updates, conv_index_updates, graph_rows)
                # Preserve the adaptive/fixed-length policy flags and the
                # actual_seq_lengths contract; only the state view changes.
                result.spec_decode_metadata = replace(
                    spec,
                    spec_causal_conv1d=replace(spec.spec_causal_conv1d, cache_indices=conv_indices),
                )
            if not defer_finalize and self._requires_post_update_finalize(result):
                # Indices must be refreshed only after the batched state writes
                # below reach the captured destination buffer.
                graph_state_updates.append(lambda result=result: self._finalize_updated_metadata(result))
            return result
        block_table = blk_table[: m.gdn_num_reqs]
        # vLLM #58737 derives num_reqs from the block table and asserts that
        # seq_lens has the same number of rows. Ascend's unpadded() keeps the
        # padded block-table rows, so on vLLM main pass only the real request
        # rows (same rule as build()).
        if cache_mode != "none" and block_table.shape[0] != m.gdn_seq_lens.shape[0]:
            block_table = block_table[: m.gdn_seq_lens.shape[0]]
        if cache_mode == "align":
            aligned = self.mamba_aligned_state_indices
            if aligned is not None:
                block_table = aligned[: m.gdn_num_reqs]
            elif m.gdn_num_reqs == 0:
                block_table = block_table[:, : 1 + self._num_mamba_speculative_blocks]
            else:
                block_table = self._get_mamba_block_table(block_table, m.gdn_seq_lens, cache_mode)
        spec_indices = non_spec_indices = prefill_indices = conv_cache_indices = None
        if m.spec_sequence_masks is None:
            non_spec_indices = block_table[:, 0]
            conv_cache_indices = block_table
            if m.num_prefills > 0:
                prefill_indices = non_spec_indices[m.num_decodes :]
        elif m.num_prefills == 0:
            # Like upstream, pure decode rows form a prefix before graph padding.
            spec_indices = block_table[: m.num_spec_decodes, : self.num_spec + 1]
        else:
            spec_indices = torch.index_select(block_table[:, : self.num_spec + 1], 0, m.spec_sequence_indices)
            non_spec_indices = torch.index_select(block_table[:, 0], 0, m.non_spec_sequence_indices)
            prefill_indices = conv_cache_indices = non_spec_indices

        clear_spec = self.use_full_cuda_graph and self.use_spec_decode and m.num_spec_decodes == 0
        spec_state_to_clear = self.spec_state_indices_tensor if clear_spec else None
        spec_conv_to_clear = self._spec_conv_indices if clear_spec else None
        if (
            self.use_full_cuda_graph
            and m.num_prefills == 0
            and m.num_decodes == 0
            and m.num_spec_decodes > 0
            and self._can_pad_spec_decode(m.spec_query_start_loc.size(0) - 1, m.num_spec_decode_tokens)
        ):
            graph_rows = m.spec_query_start_loc.size(0) - 1
            if graph_state_updates is None:
                spec_indices = _materialize_graph_request_tensor(
                    self.spec_state_indices_tensor,
                    spec_indices,
                    m.num_spec_decodes,
                    graph_rows,
                    self._SPEC_GRAPH_PAD_SLOT_ID,
                )
            else:
                graph_state_updates.append(
                    (
                        spec_indices,
                        self.spec_state_indices_tensor,
                        m.num_spec_decodes,
                        graph_rows,
                        self._SPEC_GRAPH_PAD_SLOT_ID,
                        None,
                    )
                )
                spec_indices = self.spec_state_indices_tensor[:graph_rows]
        elif (
            self.use_full_cuda_graph
            and m.num_prefills == 0
            and m.num_spec_decodes == 0
            and m.gdn_graph_rows <= self.decode_cudagraph_max_bs
        ):
            graph_rows = m.gdn_graph_rows
            if graph_state_updates is None:
                non_spec_indices = _materialize_graph_request_tensor(
                    self.non_spec_state_indices_tensor,
                    non_spec_indices,
                    m.num_decode_tokens,
                    graph_rows,
                    NULL_BLOCK_ID,
                )
            else:
                graph_state_updates.append(
                    (
                        non_spec_indices,
                        self.non_spec_state_indices_tensor,
                        m.num_decode_tokens,
                        graph_rows,
                        NULL_BLOCK_ID,
                        spec_state_to_clear,
                    )
                )
                spec_state_to_clear = None
                if spec_conv_to_clear is not None and conv_index_updates is not None:
                    self._queue_spec_conv_indices(graph_state_updates, conv_index_updates, graph_rows)
                    spec_conv_to_clear = None
                non_spec_indices = self.non_spec_state_indices_tensor[:graph_rows]
            conv_cache_indices = non_spec_indices
        # Clear any buffers not handled by the batched updates.
        if spec_state_to_clear is not None:
            spec_state_to_clear[: m.gdn_graph_rows].fill_(PAD_SLOT_ID)
        if spec_conv_to_clear is not None:
            spec_conv_to_clear[: m.gdn_graph_rows].fill_(PAD_SLOT_ID)
        # A shallow copy preserves declared fields and dynamically attached
        # Ascend metadata (e.g. pcp_context, gdn_num_reqs) without the vars()
        # walk that dataclasses.replace() needs. Rebind only the group-local
        # state inputs; nested descriptors are replaced below so this group
        # does not mutate the cached template.
        result = copy(m)
        result.spec_state_indices_tensor = spec_indices
        result.non_spec_state_indices_tensor = non_spec_indices
        result.prefill_state_indices = prefill_indices
        result.non_spec_prefill_metadata = m.non_spec_prefill_metadata
        if m.non_spec_prefill_metadata is not None:
            assert conv_cache_indices is not None, "Prefill metadata requires cache indices"
            prefill = m.non_spec_prefill_metadata
            result.non_spec_prefill_metadata = replace(
                prefill,
                causal_conv1d=replace(
                    prefill.causal_conv1d, cache_indices=conv_cache_indices[: m.non_spec_query_start_loc.size(0) - 1]
                ),
            )
        result.spec_decode_metadata = m.spec_decode_metadata
        if m.spec_decode_metadata is not None:
            assert spec_indices is not None, "Speculative metadata requires state indices"
            spec = m.spec_decode_metadata
            result.spec_decode_metadata = replace(
                spec,
                spec_causal_conv1d=replace(
                    spec.spec_causal_conv1d, cache_indices=spec_indices[: m.spec_query_start_loc.size(0) - 1]
                ),
            )
        result.non_spec_decode_metadata = m.non_spec_decode_metadata
        if m.non_spec_decode_metadata is not None:
            assert conv_cache_indices is not None, "Decode metadata requires cache indices"
            decode = m.non_spec_decode_metadata
            result.non_spec_decode_metadata = replace(
                decode,
                causal_conv1d=replace(
                    decode.causal_conv1d, cache_indices=conv_cache_indices[: m.non_spec_query_start_loc.size(0) - 1]
                ),
            )
        if graph_state_updates is not None:
            if not defer_finalize and self._requires_post_update_finalize(result):
                graph_state_updates.append(lambda result=result: self._finalize_updated_metadata(result))
            return result
        return self._finalize_updated_metadata(result)

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> GDNAttentionMetadata:
        if self.spec_tree_slots is None:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        m = common_attn_metadata
        device = m.query_start_loc.device
        tree_parents = torch.zeros((m.num_reqs, self.spec_tree_slots - 1), dtype=torch.int32, device=device)
        tree_num_nodes = torch.zeros((m.num_reqs,), dtype=torch.int32, device=device)
        prev_path_node_ids = torch.zeros_like(tree_parents)
        prev_num_sampled = torch.zeros((m.num_reqs,), dtype=torch.int32, device=device)
        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = (num_accepted_tokens - 1).cpu()
        return self.build(
            0,
            m,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            tree_parents=tree_parents,
            tree_num_nodes=tree_num_nodes,
            prev_path_node_ids=prev_path_node_ids,
            prev_num_sampled=prev_num_sampled,
        )

    def _build_prefill_has_initial_state(
        self,
        *,
        context_lens_tensor: torch.Tensor,
        non_spec_sequence_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        has_initial_state = context_lens_tensor > 0
        if non_spec_sequence_indices is not None:
            has_initial_state = torch.index_select(
                has_initial_state,
                0,
                non_spec_sequence_indices,
            )
        return has_initial_state


class AscendGDNAttentionBackend(GDNAttentionBackend):
    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        # Decode kernels consume device boundaries; CPU lengths only size
        # the batch and classify request phases during adaptive verification.
        return True

    @staticmethod
    def get_builder_cls() -> type[AscendGDNAttentionMetadataBuilder]:
        return AscendGDNAttentionMetadataBuilder

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class AscendGDNPCPMetadataBuilder(PCPRecurrentMetadataBuilderMixin, AscendGDNAttentionMetadataBuilder):
    pass


class AscendGDNPCPBackend(AscendGDNAttentionBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type[AscendGDNPCPMetadataBuilder]:
        return AscendGDNPCPMetadataBuilder


class AscendGDNHostMetadataBuilder(AscendGDNAttentionMetadataBuilder):
    """Build only the descriptors consumed by AscendC host-metadata paths."""

    build_device_chunk_metadata = False

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._full_tree_metadata: GDNAttentionMetadata | None = None
        self._full_tree_request_id: str | tuple[str, ...] | None = None
        self._using_full_tree_inputs = False
        self._tree_input_layouts = None
        self._conv_layer_name = layer_names[0] if layer_names else None
        self._non_spec_conv_indices: torch.Tensor | None = None
        self._conv_output_buffer: torch.Tensor | None = None
        self._fused_layout_cpu: torch.Tensor | None = None
        self._fused_layout: torch.Tensor | None = None

    def _ensure_conv_output_buffer(self) -> None:
        if self._conv_output_buffer is not None:
            return
        layers = getattr(self.compilation_config, "static_forward_context", {})
        layer = layers.get(self._conv_layer_name)
        if layer is None or not getattr(layer, "use_shared_conv_output", False):
            return
        # Decode needs at most K+1 tokens per request; prefill does not use this
        # buffer. Include graph padding without reserving the prefill token budget.
        token_capacity = max(
            self.vllm_config.scheduler_config.max_num_seqs * (self.num_spec + 1),
            self.decode_cudagraph_max_bs,
        )
        self._conv_output_buffer = torch.empty(
            (token_capacity, 3 * layer.local_projection_size),
            dtype=self.vllm_config.model_config.dtype,
            device=self.spec_sequence_masks.device,
        )

    def _ensure_conv_index_buffers(self) -> None:
        if self._spec_conv_indices is not None:
            return
        # Resolve the group's representative layer when building metadata.
        # Only opted-in models allocate the additional convolution buffers.
        layers = getattr(self.compilation_config, "static_forward_context", {})
        if not getattr(layers.get(self._conv_layer_name), "use_contiguous_conv_indices", False):
            return
        # Each group owns its buffers, with fixed addresses for graph replay.
        device = self.spec_sequence_masks.device
        self._spec_conv_indices = torch.empty(self.spec_sequence_masks.numel(), dtype=torch.int32, device=device)
        self._non_spec_conv_indices = torch.empty_like(self._spec_conv_indices)

    @staticmethod
    def _prepare_conv_indices(indices: torch.Tensor, buffer: torch.Tensor) -> torch.Tensor:
        # Mixed batches and ordinary graph decode already provide a contiguous
        # vector. Matrix sources are prepared once, including single-row MTP.
        if indices.ndim == 1 and indices.is_contiguous():
            return indices
        column = indices[:, 0] if indices.ndim == 2 else indices
        requests = column.numel()
        if requests > buffer.numel():
            raise ValueError("Convolution index count exceeds the cache-group buffer capacity")
        prepared = buffer[:requests]
        prepared.copy_(column, non_blocking=True)
        return prepared

    def _reset_spec_decode_graph_inputs(self, graph_batch_size: int) -> None:
        super()._reset_spec_decode_graph_inputs(graph_batch_size)
        if self._spec_conv_indices is not None:
            self._spec_conv_indices[:graph_batch_size].fill_(PAD_SLOT_ID)

    def _build_fused_metadata(
        self,
        m: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None,
        spec_sequence_masks_cpu: torch.Tensor | None,
        num_spec_decodes: int,
        graph_request_count: int,
        batch: tuple[int, int, int, int, int, torch.Tensor | None],
    ) -> GDNAttentionMetadata | None:
        # Request validation and phase classification have already run in build.
        if (
            self._spec_conv_indices is None
            or get_mamba_cache_mode(self.vllm_config.cache_config) != "align"
            or (num_spec_decodes > 0 and self._num_mamba_speculative_blocks < self.num_spec)
        ):
            return None

        mixed_spec = 0 < num_spec_decodes < m.num_reqs
        if (
            mixed_spec
            and self.speculative_config
            and getattr(self.speculative_config, "enable_adaptive_verification", False)
        ):
            # The fused mixed layout uses CPU group offsets. Adaptive drafts
            # can redistribute lengths on device; the generic path builds
            # group boundaries and token partitions from those device lengths.
            return None
        assert not num_spec_decodes or num_accepted_tokens is not None
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens, num_spec_tokens, non_spec_query_cpu = batch
        spec_rows = num_spec_decodes
        non_spec_rows = m.num_reqs - num_spec_decodes
        if self.use_full_cuda_graph and num_prefills == 0:
            if num_spec_decodes and self._can_pad_spec_decode(graph_request_count, num_spec_tokens):
                spec_rows = graph_request_count
            elif not num_spec_decodes and graph_request_count <= self.decode_cudagraph_max_bs:
                non_spec_rows = graph_request_count
        if self.use_full_cuda_graph and self.use_spec_decode and not num_spec_decodes:
            self._reset_spec_decode_graph_inputs(graph_request_count)

        # Reuse captured addresses; larger eager batches need only fresh views.
        def buffer_view(buffer: torch.Tensor, rows: int) -> torch.Tensor:
            return buffer[:rows] if rows <= buffer.shape[0] else buffer.new_empty((rows, *buffer.shape[1:]))

        spec_states = buffer_view(self.spec_state_indices_tensor, spec_rows)
        non_spec_states = buffer_view(self.non_spec_state_indices_tensor, non_spec_rows)
        spec_query = buffer_view(self.spec_query_start_loc, spec_rows + 1)
        non_spec_query = buffer_view(self.non_spec_query_start_loc, non_spec_rows + 1)
        assert self.spec_actual_seq_lengths is not None and self.non_spec_actual_seq_lengths is not None
        spec_lengths = self.spec_actual_seq_lengths[: spec_rows + 1]
        non_spec_lengths = self.non_spec_actual_seq_lengths[: non_spec_rows + 1]
        accepted = buffer_view(self.num_accepted_tokens, spec_rows)
        has_initial_state = m.seq_lens.new_empty(non_spec_rows, dtype=torch.bool) if num_prefills else None
        prefill_query = non_spec_query.new_empty(non_spec_rows - num_decodes + 1) if num_prefills else None
        spec_tokens = buffer_view(self.spec_token_indx, num_spec_tokens)
        non_spec_tokens = self.non_spec_token_indx[:0]
        layout = None
        if mixed_spec:
            # One compact transfer replaces the mask and two sequence-index copies.
            # The kernel uses this stable CPU partition for both requests and tokens.
            if self._fused_layout_cpu is None:
                self._fused_layout_cpu = torch.empty(
                    (self.spec_sequence_masks.numel(), 2),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=m.seq_lens.device.type != "cpu",
                )
                self._fused_layout = torch.empty_like(self._fused_layout_cpu, device=m.seq_lens.device)
            assert self._fused_layout is not None and spec_sequence_masks_cpu is not None
            plan = self._fused_layout_cpu[: m.num_reqs]
            mask = spec_sequence_masks_cpu
            assert non_spec_query_cpu is not None
            query_lens_cpu = torch.diff(m.query_start_loc_cpu)
            plan[mask, 0] = torch.arange(num_spec_decodes, dtype=torch.int32)
            plan[~mask, 0] = -torch.arange(non_spec_rows, dtype=torch.int32) - 1
            spec_query_cpu = torch.cat((query_lens_cpu.new_zeros(1), query_lens_cpu[mask].cumsum(0)))
            plan[mask, 1] = spec_query_cpu[:-1].to(torch.int32)
            plan[~mask, 1] = non_spec_query_cpu[:-1].to(torch.int32)
            layout = self._fused_layout[: m.num_reqs]
            layout.copy_(plan, non_blocking=True)
            # Match the generic stable partition's token-index dtype.
            spec_tokens = m.seq_lens.new_empty(num_spec_tokens, dtype=torch.int64)
            non_spec_tokens = m.seq_lens.new_empty(num_prefill_tokens, dtype=torch.int64)

        prepare_gdn(
            m.block_table_tensor,
            m.seq_lens,
            m.query_start_loc,
            num_accepted_tokens,
            layout,
            spec_states,
            non_spec_states,
            self._spec_conv_indices,
            self.spec_sequence_masks,
            spec_query,
            non_spec_query,
            spec_lengths,
            non_spec_lengths,
            accepted,
            spec_tokens,
            non_spec_tokens,
            has_initial_state,
            prefill_query,
            self._conv_output_buffer,
            num_reqs=m.num_reqs,
            num_spec_decodes=num_spec_decodes,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            has_prefill=num_prefills > 0,
            spec_width=self.num_spec + 1,
            mixed_spec=mixed_spec,
            block_size=self.kv_cache_spec.block_size,
            pad_block_id=self._SPEC_GRAPH_PAD_SLOT_ID,
        )
        metadata = GDNAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_tokens,
            num_actual_tokens=m.num_actual_tokens,
            has_initial_state=has_initial_state,
            prefill_query_start_loc=prefill_query,
            prefill_state_indices=non_spec_states[num_decodes:] if num_prefills else None,
            prefill_has_initial_state=has_initial_state[num_decodes:] if has_initial_state is not None else None,
            spec_state_indices_tensor=spec_states if num_spec_decodes else None,
            spec_sequence_masks=self.spec_sequence_masks[: max(m.num_reqs, spec_rows)] if num_spec_decodes else None,
            spec_query_start_loc=spec_query if num_spec_decodes else None,
            num_accepted_tokens=accepted if num_spec_decodes else None,
            spec_token_indx=spec_tokens if num_spec_decodes else None,
            non_spec_token_indx=non_spec_tokens if num_spec_decodes else None,
            non_spec_state_indices_tensor=non_spec_states if non_spec_rows else None,
            non_spec_query_start_loc=non_spec_query if non_spec_rows else None,
        )
        chunk = None
        if num_prefills:
            assert non_spec_query_cpu is not None
            chunk = _build_non_spec_chunked_prefill_metadata(
                self,
                non_spec_query_cpu[num_decodes:] - num_decode_tokens,
                m.seq_lens.device,
                build_device_metadata=False,
            )
        self._attach_non_spec_prefill_metadata(metadata, chunk, non_spec_states)
        self._attach_spec_decode_metadata(metadata, spec_lengths, self._spec_conv_indices)
        self._attach_non_spec_decode_metadata(metadata, non_spec_states, non_spec_lengths)
        return self._finalize_metadata(metadata, fused=True)

    def _can_reuse_full_tree_metadata(
        self,
        common: CommonAttentionMetadata,
        tree: "SharedGDNTreeMetadata",
        num_accepted_tokens: torch.Tensor | None,
        draft_widths_cpu: torch.Tensor | None,
        num_actual_reqs: int | None,
    ) -> bool:
        # The producer supplies shared topology only for complete uniform FULL
        # decode. Other users of build(), including capture, may call it directly.
        return (
            self.use_full_cuda_graph
            and self.use_spec_decode
            and self.vllm_config.parallel_config.pipeline_parallel_size == 1
            and (not self.vllm_config.scheduler_config.async_scheduling or tree.request_id is not None)
            and not getattr(self.speculative_config, "enable_adaptive_verification", False)
            and not getattr(common, "for_cudagraph_capture", False)
            and getattr(common, "pcp_context", None) is None
            and self.spec_tree_slots == tree.slots
            and self.spec_conv_width == tree.conv_width
            and num_actual_reqs == common.num_reqs == tree.rows
            and common.num_actual_tokens == tree.rows * tree.slots
            and common.max_query_len == tree.slots
            and common.query_start_loc_cpu.shape == (tree.rows + 1,)
            and common.query_start_loc_cpu.numpy()[0] == 0
            and (np.diff(common.query_start_loc_cpu.numpy()) == tree.slots).all()
            and draft_widths_cpu is not None
            and draft_widths_cpu.device.type == "cpu"
            and draft_widths_cpu.shape == (tree.rows,)
            and (draft_widths_cpu.numpy() == tree.slots - 1).all()
            and num_accepted_tokens is not None
            and num_accepted_tokens.shape == (tree.rows,)
            and common.block_table_tensor.shape[0] == common.seq_lens.shape[0] == tree.rows
        )

    def select_full_tree_inputs(self, active: bool, common_buffers: dict) -> None:
        """Bind stable destinations before capture or replay of the uniform BS1 descriptor."""
        if self._using_full_tree_inputs == active or self.spec_verify_plan_buffers is None:
            return
        if self._tree_input_layouts is None:
            original = (
                self.num_accepted_tokens,
                self.spec_conv_prefix_src,
                self.spec_conv_window_rows,
                self.spec_verify_plan_buffers,
            )
            if any(t is None for t in original) or self.spec_init_state_indices is None:
                return
            key = (
                self.spec_tree_slots,
                self.spec_conv_width,
                tuple((t.shape, t.stride(), t.device, t.dtype) for t in original[:3]),
            )
            if key not in common_buffers:
                common_buffers[key] = tuple(torch.empty_like(t) for t in original[:3])
            # One complete row already has the plan's exact packed token order.
            # Every group keeps its own two physical page tables.
            plan = replace(
                self.spec_verify_plan_buffers,
                state_indices=self.spec_state_indices_tensor[0],
                init_state_indices=self.spec_init_state_indices[0],
            )
            self._tree_input_layouts = original, (*common_buffers[key], plan)
        (
            self.num_accepted_tokens,
            self.spec_conv_prefix_src,
            self.spec_conv_window_rows,
            self.spec_verify_plan_buffers,
        ) = self._tree_input_layouts[int(active)]
        self._using_full_tree_inputs = active
        self._spec_verify_plan_views = None
        self._full_tree_metadata = None

    def try_refresh_tree_group(
        self,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        tree: "SharedGDNTreeMetadata",
        accepted: torch.Tensor,
    ) -> GDNAttentionMetadata | None:
        """Refresh this group's warm descriptor for a prevalidated full row."""
        if (
            self._full_tree_metadata is None
            or not self._using_full_tree_inputs
            or self._full_tree_request_id != tree.request_id
            or self.spec_tree_slots != tree.slots
            or self.spec_conv_width != tree.conv_width
            or block_table.shape[0] != 1
            or seq_lens.shape[0] != 1
        ):
            return None
        return self._refresh_full_tree_metadata(self._full_tree_metadata, block_table, seq_lens, tree, accepted)

    def _refresh_full_tree_metadata(
        self,
        metadata: GDNAttentionMetadata,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        tree: "SharedGDNTreeMetadata",
        accepted: torch.Tensor,
    ) -> GDNAttentionMetadata:
        # All shape-only fields are still valid in the builder's capture
        # buffers. Refresh every data-dependent field from this group's pages.
        spec = metadata.spec_decode_metadata
        table = self._get_mamba_block_table(
            block_table,
            seq_lens,
            get_mamba_cache_mode(self.vllm_config.cache_config),
        )
        # The ring shrink leaves this path's block table ``ring`` blocks wide,
        # while every consumer below slices ``slots`` columns.  Expand it the
        # same way the generic build path does through
        # ``_select_spec_state_indices``.
        table = self._map_state_page_columns(table)
        pool = id(self.num_accepted_tokens)
        if not self._using_full_tree_inputs or pool not in tree._written_graph_inputs:
            metadata.num_accepted_tokens.copy_(accepted)
            spec.conv_window_rows.copy_(tree.conv_window_rows)
            spec.conv_prefix_src.copy_(tree.conv_prefix_src)
            if self._using_full_tree_inputs:
                tree._written_graph_inputs.add(pool)
        spec.spec_causal_conv1d.cache_indices = metadata.spec_state_indices_tensor
        if (
            self.tree_recoverssm
            and self.tree_recover_buffers.state_pages is not None
            and tree.rows <= self.tree_recover_buffers.state_pages.shape[0]
            and tree.slots == self.tree_recover_buffers.state_pages.shape[1]
        ):
            # Captured kernels read the graph-stable tree buffers, so every
            # replay rebinds the page table, root column and row mask before
            # the graph runs (same discipline as the generic build path).
            recover_pages = table[: tree.rows, : tree.slots]
            columns = tree.init_state_columns
            self.tree_recover_buffers.state_pages[: tree.rows].copy_(recover_pages)
            self.tree_recover_buffers.root_state_indices[: tree.rows].copy_(
                recover_pages.gather(1, columns[:, :1]).reshape(-1)
            )
            recover_parent_slots = self.tree_recover_buffers.parent_slots[: tree.rows]
            recover_parent_slots[:, 0].fill_(-1)
            recover_parent_slots[:, 1:].copy_(columns[:, 1:])
            self._refresh_tree_visit_order(tree.rows, tree=tree)
            if tree.row_mask is not None:
                self.tree_recover_buffers.row_mask[: tree.rows].copy_(tree.row_mask)
            # The commit kernel's only padded-row guard is the row mask;
            # the extent tracks the highest row that may hold True, so the
            # clear fires only when the live row count shrank.
            extent = self._tree_row_mask_true_extent
            if tree.rows < extent:
                self.tree_recover_buffers.row_mask[tree.rows : extent].fill_(False)
            self._tree_row_mask_true_extent = tree.rows
        if (
            self._using_full_tree_inputs
            and tree.page_batch is not None
            and tree.page_batch.add(tree.init_state_columns, table, self, metadata)
        ):
            return metadata
        pages = table[: tree.rows, : tree.slots]
        init_pages = tree.bind_init_state_indices(pages)
        metadata.spec_state_indices_tensor.copy_(pages)
        spec.init_state_indices.copy_(init_pages)
        if not self._using_full_tree_inputs:
            page_grid = spec.verify_plan.state_indices.view(tree.rows, tree.slots)
            page_grid.copy_(pages)
            spec.verify_plan.init_state_indices.copy_(init_pages.reshape(-1))
        return self._finalize_metadata(metadata)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
        tree_parents: torch.Tensor | None = None,
        tree_num_nodes: torch.Tensor | None = None,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
        tree_order_stamp: "_StepOrderStamp | None" = None,
    ) -> GDNAttentionMetadata:
        self._ensure_conv_index_buffers()
        self._ensure_conv_output_buffer()
        complete = (
            common_prefix_len == 0
            and shared_gdn_tree is not None
            and self._can_reuse_full_tree_metadata(
                common_attn_metadata, shared_gdn_tree, num_accepted_tokens, num_decode_draft_tokens_cpu, num_actual_reqs
            )
        )
        # Worker dispatch enqueues the previous target, tree publication and
        # these dynamic writes in order on the same compute stream, including
        # when the scheduler has already queued the next 33-slot descriptor.
        if (
            complete
            and self._full_tree_metadata is not None
            and self._full_tree_request_id == shared_gdn_tree.request_id
        ):
            return self._refresh_full_tree_metadata(
                self._full_tree_metadata,
                common_attn_metadata.block_table_tensor,
                common_attn_metadata.seq_lens,
                shared_gdn_tree,
                num_accepted_tokens,
            )
        if self._full_tree_metadata is not None:
            # Other graph shapes can overwrite the stable Tree buffers.
            self._full_tree_metadata = None
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
            num_actual_reqs=num_actual_reqs,
            tree_parents=tree_parents,
            tree_num_nodes=tree_num_nodes,
            prev_path_node_ids=prev_path_node_ids,
            prev_num_sampled=prev_num_sampled,
            shared_gdn_tree=shared_gdn_tree,
            tree_order_stamp=tree_order_stamp,
        )
        metadata.pcp_context = getattr(common_attn_metadata, "pcp_context", None)
        if complete and metadata.spec_decode_metadata is not None:
            spec = metadata.spec_decode_metadata
            plan = spec.verify_plan
            if (
                metadata.num_spec_decodes == shared_gdn_tree.rows
                and metadata.num_prefills == metadata.num_decodes == 0
                and metadata.spec_state_indices_tensor.shape == (shared_gdn_tree.rows, shared_gdn_tree.slots)
                and spec.init_state_indices is not None
                and spec.conv_window_rows is not None
                and spec.conv_prefix_src is not None
                and plan is not None
                and plan.rows == shared_gdn_tree.rows
                and plan.slots == shared_gdn_tree.slots
            ):
                self._full_tree_metadata = metadata
                self._full_tree_request_id = shared_gdn_tree.request_id
        return metadata

    def _requires_post_update_finalize(self, metadata: GDNAttentionMetadata) -> bool:
        has_output_buffer = self._conv_output_buffer is not None
        if self._spec_conv_indices is None:
            return has_output_buffer
        if has_output_buffer or metadata.num_prefills:
            return True

        spec = metadata.spec_decode_metadata
        if spec is not None:
            indices = spec.spec_causal_conv1d.cache_indices
            # The queued view is already contiguous. Equivalent views can use the layout check below.
            if indices is self._spec_conv_indices_view:
                return False
        elif (decode := metadata.non_spec_decode_metadata) is not None:
            indices = decode.causal_conv1d.cache_indices
        else:
            return False

        return indices.ndim != 1 or not indices.is_contiguous()

    def update_block_table(
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor | None = None,
        graph_state_updates: list | None = None,
        conv_index_updates: list | None = None,
        *,
        defer_finalize: bool = False,
    ) -> GDNAttentionMetadata:
        # Reused groups reach update_block_table() without a local build, so
        # allocate the opt-in convolution buffers before finalizing the result.
        self._ensure_conv_index_buffers()
        self._ensure_conv_output_buffer()
        return super().update_block_table(
            metadata, blk_table, slot_mapping, graph_state_updates, conv_index_updates, defer_finalize=defer_finalize
        )

    def _finalize_metadata(
        self,
        metadata: GDNAttentionMetadata,
        fused: bool = False,
        *,
        zero_output_buffer: bool = True,
    ) -> GDNAttentionMetadata:
        if self._conv_output_buffer is not None:
            # Layers in this group consume the same decode rows in sequence.
            # Clear once per step, including inactive captured branches: rows
            # that were active on the previous replay can now be padding.
            if not fused and zero_output_buffer:
                self._conv_output_buffer.zero_()
            if metadata.spec_decode_metadata is not None:
                metadata.spec_decode_metadata.spec_causal_conv1d.output_buffer = self._conv_output_buffer
            if metadata.non_spec_decode_metadata is not None:
                metadata.non_spec_decode_metadata.causal_conv1d.output_buffer = self._conv_output_buffer
        if fused or self._spec_conv_indices is None:
            return metadata
        self._prepare_conv_metadata_indices(metadata)
        return metadata

    def _prepare_conv_metadata_indices(self, metadata: GDNAttentionMetadata) -> None:
        assert self._spec_conv_indices is not None
        assert self._non_spec_conv_indices is not None
        # Parent build has finalized request counts and graph padding. Keep
        # recurrent indices intact and only replace the convolution view.
        if metadata.spec_decode_metadata is not None:
            conv = metadata.spec_decode_metadata.spec_causal_conv1d
            conv.cache_indices = self._prepare_conv_indices(conv.cache_indices, self._spec_conv_indices)
        non_spec_phases = (metadata.non_spec_prefill_metadata, metadata.non_spec_decode_metadata)
        conv_metadata = [phase.causal_conv1d for phase in non_spec_phases if phase is not None]
        if conv_metadata:
            # Both phases reference prefixes of the same non-spec index table.
            source = max(conv_metadata, key=lambda conv: conv.cache_indices.shape[0])
            prepared = self._prepare_conv_indices(source.cache_indices, self._non_spec_conv_indices)
            for conv in conv_metadata:
                conv.cache_indices = prepared[: conv.cache_indices.shape[0]]


class AscendGDNHostMetadataBackend(AscendGDNAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[GDNAttentionMetadataBuilder]:
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.model_config.hf_text_config.model_type in (
            "glm5_next",
            "glm5_next_text",
        ):
            # The RecoverSSM builder imports these host descriptors. Resolve it
            # lazily. Selection only reads the opt-in validated at config init.
            from vllm_ascend.models.glm5next.recoverssm_config import use_glm_recoverssm

            if use_glm_recoverssm(vllm_config):
                from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder

                return Glm5NextRecoverSSMMetadataBuilder
        return AscendGDNHostMetadataBuilder


class AscendGDNFusedAttentionBackend(AscendGDNAttentionBackend):
    """Select host-only metadata when Qwen can use a fused prefill op."""

    @staticmethod
    def get_builder_cls() -> type[AscendGDNAttentionMetadataBuilder]:
        # Import lazily to avoid the gdn <-> builder import cycle at module
        # initialization.  The probe result is cached by the attention class.
        from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention

        if get_pcp_group().world_size == 1 and AscendGatedDeltaNetAttention._supports_host_metadata_prefill():
            return AscendGDNHostMetadataBuilder
        return AscendGDNAttentionMetadataBuilder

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

import torch
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.distributed import get_pcp_group
from vllm.logger import logger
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
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

from vllm_ascend.ascend_config import get_ascend_config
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

_GDN_CHUNK_SIZE = 64
_GDN_CHUNK32_SIZE = 32
# Keep this aligned with solve_tril.LARGE_BLOCK_T in ops/triton/fla/solve_tril.py.
_GDN_SOLVE_TRIL_LARGE_BLOCK_SIZE = 608 * 2
_GDN_CUMSUM_WORKING_SET = 2**18
# Accepted-token counts are one-based. The zero-length query segment makes
# graph-padding rows no-ops, while 1 keeps their count valid for GDN kernels.
_GDN_GRAPH_DUMMY_ACCEPTED_TOKEN_COUNT = 1


# --- decode steady-state GDN attention metadata cache ----------------------
# ``build()`` is invoked once per GDN KV-cache group for every decode step.
# All host inputs of a pure-decode step only change when a sequence advances
# into a new KV block or when the set of requests changes, so the built
# ``GDNAttentionMetadata`` can be reused and only the accepted-token counts
# (which advance every step) are refreshed.
_GDN_META_CACHE_HITS = 0
_GDN_META_CACHE_MISSES = 0
_GDN_META_CACHE_BT_CHECKS = 0
_GDN_META_CACHE_BT_MISMATCHES = 0
_current_batch_req_ids: tuple[object, ...] | None = None


def set_current_batch_req_ids(req_ids) -> None:
    """Record the request identity of the batch being prepared."""
    global _current_batch_req_ids
    _current_batch_req_ids = tuple(req_ids) if req_ids is not None else None


def gdn_meta_key(m, num_actual_reqs, num_decode_draft_tokens_cpu, block_size):
    """Signature of every host input ``build()`` reads (None => no caching).

    ``seq_lens`` itself advances by the accepted-token count every step and is
    deliberately not part of the key; only the facts derived from it are
    consumed: zero-length graph-padding rows, "sequence has state" and the KV
    block index each sequence currently lives in.
    """
    n = m.num_reqs
    if n <= 0 or _current_batch_req_ids is None:
        return None
    seq_lens_ub = m.seq_lens_cpu_upper_bound
    if seq_lens_ub is None:
        return None
    seq_lens = seq_lens_ub[:n].tolist()
    is_prefilling = m.is_prefilling
    prefilling = None if is_prefilling is None else tuple(is_prefilling[:n].tolist())
    draft = None if num_decode_draft_tokens_cpu is None else tuple(num_decode_draft_tokens_cpu[:n].tolist())
    # The host value is an upper bound: with speculative decoding the device
    # length can be smaller by the admitted draft tokens. Cache only when every
    # fact derived from the length (block index, "has state", padding row) is
    # identical across that window; otherwise a hit could keep state indices
    # from the previous KV block.
    for index, upper in enumerate(seq_lens):
        if upper == 0:
            # Graph-padding row: the length is fixed regardless of drafts.
            continue
        draft_count = 0 if draft is None else int(draft[index])
        if draft_count < 0:
            # Unknown draft admission for a live row: the device length cannot
            # be bounded, so refuse to cache instead of guessing.
            return None
        lower = max(upper - draft_count, 0)
        if lower == upper:
            continue
        if (max(lower, 1) - 1) // block_size != (max(upper, 1) - 1) // block_size:
            return None
        if (lower == 0) != (upper == 0) or (lower > 1) != (upper > 1):
            return None
    return (
        _current_batch_req_ids,
        n,
        int(m.num_actual_tokens),
        num_actual_reqs,
        int(m.max_query_len),
        tuple(m.query_start_loc_cpu[: n + 1].tolist()),
        tuple(v == 0 for v in seq_lens),
        tuple(v > 1 for v in seq_lens),
        tuple((v - 1) // block_size for v in seq_lens),
        prefilling,
        draft,
    )


def _gdn_meta_cache_switches(vllm_config) -> tuple[bool, bool]:
    """Return (enabled, stats_enabled) from the validated AscendConfig.

    ``AscendConfig`` coerces strings such as ``"false"`` to ``False``, so the
    validated fields must be used instead of ``bool(additional_config[key])``.
    Unit tests construct the builder without initializing the global config;
    in that case fall back to a strict parse of the raw additional config.
    """
    try:
        ascend_config = get_ascend_config()
    except RuntimeError:
        additional_config = getattr(vllm_config, "additional_config", None)
        if not isinstance(additional_config, dict):
            additional_config = {}
        return (
            _as_bool(additional_config.get("enable_gdn_meta_cache"), True),
            _as_bool(additional_config.get("enable_gdn_meta_cache_stats"), False),
        )
    return ascend_config.enable_gdn_meta_cache, ascend_config.enable_gdn_meta_cache_stats


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _gdn_meta_cache_stat(hit: bool, stats_enabled: bool) -> None:
    global _GDN_META_CACHE_HITS, _GDN_META_CACHE_MISSES
    if hit:
        _GDN_META_CACHE_HITS += 1
    else:
        _GDN_META_CACHE_MISSES += 1
    total = _GDN_META_CACHE_HITS + _GDN_META_CACHE_MISSES
    if total % 256 == 0 and stats_enabled:
        logger.info(
            "GDN attention metadata cache: hits=%d misses=%d hit_rate=%.3f",
            _GDN_META_CACHE_HITS,
            _GDN_META_CACHE_MISSES,
            _GDN_META_CACHE_HITS / total,
        )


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

    def _get_mamba_block_table(
        self, block_table: torch.Tensor, seq_lens: torch.Tensor, cache_mode: str
    ) -> torch.Tensor:
        if vllm_version_is("0.34.0"):
            return mamba_get_block_table_tensor(block_table, seq_lens, self.kv_cache_spec, cache_mode)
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
        if vllm_version_is("0.34.0"):
            return 1 + spec_config.num_speculative_tokens
        return 1 + vllm_config.num_spec_tokens_for_verification

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        (
            self._gdn_meta_cache_enabled,
            self._gdn_meta_cache_stats_enabled,
        ) = _gdn_meta_cache_switches(vllm_config)
        self._gdn_meta_cache: tuple | None = None
        context = getattr(vllm_config.compilation_config, "static_forward_context", {}) or {}
        self._ascend_gdn_checkpoints = (
            bool(layer_names)
            and all(getattr(context.get(name), "_ascend_internal_checkpoint_enabled", False) for name in layer_names)
            and bool(getattr(kv_cache_spec, "num_prefill_checkpoint_blocks", 0))
        )
        if getattr(kv_cache_spec, "num_prefill_checkpoint_blocks", 0) and not self._ascend_gdn_checkpoints:
            raise ValueError("Internal GDN checkpoint specs require Ascend-owned checkpoint-capable layers")
        self.supports_update_block_table = (
            type(self) in (AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder)
            # Checkpoint offsets are masked against each group's actual state pages.
            and not self._ascend_gdn_checkpoints
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        )
        # One layout only: a fallback build may overwrite the graph inputs.
        self._decode_layout_key: tuple | None = None
        self._decode_layout_metadata: GDNAttentionMetadata | None = None
        self._spec_state_view: torch.Tensor | None = None
        if self.supports_update_block_table:
            self.mamba_aligned_state_indices: torch.Tensor | None = None
            # Lazy load for MRV2 graph-state updates.
            from vllm_ascend.ops.triton.mamba.graph_state import GDNGraphStateUpdater

            self.graph_state_updater = GDNGraphStateUpdater()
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
                register_gdn_prepare_warmup(descriptor)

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
                if not vllm_version_is("0.34.0"):
                    num_spec = self.vllm_config.num_spec_tokens_for_verification
                self.reorder_batch_threshold = 1 + num_spec

    def _copy_sequence_indices_to_device(
        self,
        spec_sequence_masks_cpu: torch.Tensor,
        num_spec_decodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_reqs = spec_sequence_masks_cpu.numel()
        num_non_spec_decodes = num_reqs - num_spec_decodes

        spec_indices_cpu = self.spec_sequence_indices_cpu[:num_spec_decodes]
        spec_indices_cpu.copy_(
            torch.nonzero(spec_sequence_masks_cpu, as_tuple=True)[0],
        )
        spec_indices = self.spec_sequence_indices[:num_spec_decodes]
        spec_indices.copy_(spec_indices_cpu, non_blocking=True)

        non_spec_indices_cpu = self.non_spec_sequence_indices_cpu[:num_non_spec_decodes]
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
                if self._USE_COMMON_KERNEL_METADATA and not use_upstream_recurrent
                else None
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
            metadata.spec_state_indices_tensor,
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
        """Identify a pure MRV2 decode layout using host metadata only."""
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
        if vllm_version_is("0.34.0"):
            return self.kv_cache_spec.num_speculative_blocks
        return self.num_speculative_blocks

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
    ) -> GDNAttentionMetadata:
        cache_key = None
        cache_spec_indices = None
        if self._gdn_meta_cache_enabled:
            cache_key = gdn_meta_key(
                common_attn_metadata,
                num_actual_reqs,
                num_decode_draft_tokens_cpu,
                getattr(self.kv_cache_spec, "block_size", 0) or 1,
            )
            if cache_key is None:
                self._gdn_meta_cache = None
            cached = self._gdn_meta_cache_lookup(cache_key, num_accepted_tokens)
            if cached is not None:
                _gdn_meta_cache_stat(True, self._gdn_meta_cache_stats_enabled)
                if self._gdn_meta_cache_stats_enabled and not self._gdn_meta_cache_block_table_matches(
                    common_attn_metadata, num_actual_reqs
                ):
                    # The cached state/convolution indices came from a stale
                    # block-table mapping: drop the entry and rebuild normally
                    # instead of serving metadata derived from the old mapping.
                    self._gdn_meta_cache = None
                    cached = None
                if cached is not None:
                    return cached
            # A miss means this build is not the cached one. The entry's tensors
            # may alias graph buffers that a different batch overwrites, and
            # some build paths return before storing a replacement, so drop the
            # entry here instead of leaving it for a later hit.
            self._gdn_meta_cache = None
            _gdn_meta_cache_stat(False, self._gdn_meta_cache_stats_enabled)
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
        if not self.use_spec_decode or num_decode_draft_tokens_cpu is None:
            spec_sequence_masks = None
            num_spec_decodes = 0
        else:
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

        batch = _split_gdn_batch(m, spec_sequence_masks_cpu, num_spec_decodes)
        (
            num_decodes,
            num_prefills,
            num_decode_tokens,
            num_prefill_tokens,
            num_spec_decode_tokens,
            non_spec_query_start_loc_cpu,
        ) = batch
        if runtime_batch and num_actual_reqs > 0 and not (self._ascend_gdn_checkpoints and num_prefills):
            fused = self._build_fused_metadata(
                m, num_accepted_tokens, spec_sequence_masks_cpu, num_spec_decodes, graph_request_count, batch
            )
            if fused is not None:
                # This path returns before the request-level fields below are
                # attached, but ``update_block_table`` still needs them when a
                # later cache group reuses this metadata.
                fused.gdn_num_reqs = m.num_reqs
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
        if spec_sequence_masks is not None:
            assert spec_sequence_masks_cpu is not None
            spec_sequence_masks.copy_(spec_sequence_masks_cpu, non_blocking=True)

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
            query_lens = query_start_loc[1:] - query_start_loc[:-1]
            assert spec_sequence_masks_cpu is not None

            if num_prefills == 0 and num_decodes == 0:
                spec_token_size = min(
                    num_spec_decodes * (self.num_spec + 1),
                    query_start_loc_cpu[-1].item(),
                )
                spec_token_indx = torch.arange(
                    spec_token_size,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                non_spec_token_indx = torch.empty(
                    0,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                # Reuse vLLM's pure-spec path: real requests precede padding,
                # so neither device sequence indices nor a gather are needed.
                spec_state_indices_tensor = block_table_tensor[:num_spec_decodes, : self.num_spec + 1]
                non_spec_state_indices_tensor = None
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
            else:
                spec_sequence_indices, non_spec_sequence_indices = self._copy_sequence_indices_to_device(
                    spec_sequence_masks_cpu,
                    num_spec_decodes,
                )
                # Mixed batches reorder speculative rows; keep the exact
                # indices so a cache hit can refresh accepted counts the same
                # way. Pure-spec batches stay None (identity order).
                cache_spec_indices = spec_sequence_indices
                spec_token_masks = torch.repeat_interleave(
                    spec_sequence_masks,
                    query_lens,
                    output_size=query_start_loc_cpu[-1].item(),
                )
                index = _stable_argsort_for_npu(spec_token_masks)
                num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
                non_spec_token_indx = index[:num_non_spec_tokens]
                spec_token_indx = index[num_non_spec_tokens:]

                spec_state_indices_tensor = torch.index_select(
                    block_table_tensor[:, : self.num_spec + 1],
                    0,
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
            if num_prefills == 0 and num_decodes == 0:
                num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
            else:
                num_accepted_tokens = torch.index_select(num_accepted_tokens, 0, spec_sequence_indices)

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
                    checkpoint.checkpoint_offsets.masked_fill_(checkpoint.state_indices == NULL_BLOCK_ID, 0)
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
        # Entries backed by the full-graph buffers must be refreshed through
        # _materialize_graph_request_tensor(); unpadded batches keep their own
        # tensors and are refreshed directly.
        padded_graph_buffers = False
        if (
            self.use_full_cuda_graph
            and num_spec_decodes > 0
            and num_prefills == 0
            and num_decodes == 0
            and num_spec_decodes > 0
            and self._can_pad_spec_decode(graph_request_count, num_spec_decode_tokens)
        ):
            self._pad_spec_decode_metadata(attn_metadata, graph_request_count)
            padded_graph_buffers = True
        elif (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_spec_decodes == 0
            and graph_request_count <= self.decode_cudagraph_max_bs
        ):
            self._pad_decode_metadata(attn_metadata, graph_request_count)
            padded_graph_buffers = True
            non_spec_conv1d_cache_indices = attn_metadata.non_spec_state_indices_tensor
        # Attach once, using the final graph-stable Tensor references.
        self._attach_non_spec_prefill_metadata(
            attn_metadata, non_spec_chunked_prefill_metadata, non_spec_conv1d_cache_indices
        )
        self._attach_spec_decode_metadata(attn_metadata)
        self._attach_non_spec_decode_metadata(attn_metadata, non_spec_conv1d_cache_indices)
        # NPU gathers must use device indices, avoiding host-mask transfers on
        # every cache group. These request-level results remain shared on update.
        attn_metadata.gdn_num_reqs = m.num_reqs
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

        attn_metadata = self._finalize_metadata(attn_metadata)
        if cache_key is not None:
            self._gdn_meta_cache_store(
                cache_key,
                attn_metadata,
                block_table_tensor,
                cache_spec_indices,
                padded_graph_buffers,
            )
        return attn_metadata

    def _finalize_metadata(self, metadata: GDNAttentionMetadata, fused: bool = False) -> GDNAttentionMetadata:
        return metadata

    def _requires_post_update_finalize(self) -> bool:
        """Whether update_block_table() must rebuild caller-visible descriptors."""
        return False

    def _finalize_updated_metadata(self, metadata: GDNAttentionMetadata) -> GDNAttentionMetadata:
        if self._requires_post_update_finalize():
            return self._finalize_metadata(metadata)
        return metadata

    def update_block_table(
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor | None = None,
        graph_state_updates: list | None = None,
    ) -> GDNAttentionMetadata:
        """Follow upstream's update contract: replace only group-local inputs.

        Request tensors, graph buffers, chunks and recurrent lengths stay shared
        with the first group. Ascend's conv descriptors must rebind cache IDs.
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
                # Preserve the adaptive/fixed-length policy flags and the
                # actual_seq_lengths contract; only the state view changes.
                result.spec_decode_metadata = replace(
                    spec,
                    spec_causal_conv1d=replace(spec.spec_causal_conv1d, cache_indices=view),
                )
            if self._requires_post_update_finalize():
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
        if clear_spec and (graph_state_updates is None or m.num_prefills > 0):
            # The first build already clears shared query/accepted/length inputs.
            # Each group's captured physical state input still needs clearing.
            self.spec_state_indices_tensor[: m.non_spec_query_start_loc.size(0) - 1].fill_(PAD_SLOT_ID)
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
            and m.non_spec_query_start_loc.size(0) - 1 <= self.decode_cudagraph_max_bs
        ):
            graph_rows = m.non_spec_query_start_loc.size(0) - 1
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
                        self.spec_state_indices_tensor if clear_spec else None,
                    )
                )
                non_spec_indices = self.non_spec_state_indices_tensor[:graph_rows]
            conv_cache_indices = non_spec_indices
        elif clear_spec and graph_state_updates is not None and m.num_prefills == 0:
            self.spec_state_indices_tensor[: m.non_spec_query_start_loc.size(0) - 1].fill_(PAD_SLOT_ID)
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
            if self._requires_post_update_finalize():
                graph_state_updates.append(lambda result=result: self._finalize_updated_metadata(result))
            return result
        return self._finalize_updated_metadata(result)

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

    def _gdn_meta_cache_lookup(self, key, num_accepted_tokens):
        """Return the cached metadata with accepted counts refreshed, or None."""
        cached = getattr(self, "_gdn_meta_cache", None)
        if cached is None or key is None or cached[0] != key:
            return None
        attn_metadata, num_spec_decodes = cached[1], cached[2]
        padded_graph_buffers = cached[5] if len(cached) > 5 else True
        if attn_metadata.num_accepted_tokens is not None and num_accepted_tokens is not None:
            spec_indices = cached[4] if len(cached) > 4 else None
            if spec_indices is None:
                # Pure speculative batches keep the native request order (real
                # requests precede graph padding), so accepted counts are a
                # plain prefix - never the shared spec_sequence_indices buffer,
                # which the all-spec path does not refresh.
                selected = num_accepted_tokens[:num_spec_decodes]
            else:
                selected = torch.index_select(num_accepted_tokens, 0, spec_indices[:num_spec_decodes])
            if padded_graph_buffers:
                # The cached object points at the stable full-graph buffer; the
                # buffer capacity bounds the graph request count.
                attn_metadata.num_accepted_tokens = _materialize_graph_request_tensor(
                    self.num_accepted_tokens,
                    selected,
                    num_spec_decodes,
                    key[1],
                    _GDN_GRAPH_DUMMY_ACCEPTED_TOKEN_COUNT,
                )
            else:
                # Unpadded batches (graph request count above the captured batch
                # size) own their tensors; assign the refreshed prefix directly
                # instead of writing past the graph buffer capacity.
                attn_metadata.num_accepted_tokens = selected
            # _attach_spec_decode_metadata() published a slice of the tensor
            # that existed when the object was built. Re-point it at the
            # freshly materialized buffer view so the nested reference cannot
            # outlive the accepted-token values it was created from.
            spec_decode_metadata = getattr(attn_metadata, "spec_decode_metadata", None)
            if spec_decode_metadata is not None:
                spec_conv1d = spec_decode_metadata.spec_causal_conv1d
                if spec_conv1d is not None and spec_conv1d.num_accepted_tokens is not None:
                    spec_conv1d.num_accepted_tokens = attn_metadata.num_accepted_tokens[
                        : spec_conv1d.num_accepted_tokens.size(0)
                    ]
        return attn_metadata

    def _gdn_meta_cache_store(
        self,
        key,
        attn_metadata,
        block_table_tensor,
        spec_indices,
        padded_graph_buffers: bool = True,
    ) -> None:
        """Cache a pure-decode metadata object, dropping it on prefill steps.

        The block-table tensor is kept only so the diagnostics check below can
        verify that the mapping feeding the cached metadata did not change.
        """
        if attn_metadata.num_prefills:
            self._gdn_meta_cache = None
            return
        if attn_metadata.num_spec_decodes:
            count = attn_metadata.num_spec_decodes
        elif attn_metadata.num_decode_tokens:
            count = attn_metadata.num_decode_tokens
        else:
            self._gdn_meta_cache = None
            return
        # Diagnostics compare against an independent snapshot: with
        # mamba_cache_mode="none" the block-table tensor is the live input
        # buffer, so keeping a reference would always compare equal.
        stats_enabled = getattr(self, "_gdn_meta_cache_stats_enabled", False)
        block_table_snapshot = block_table_tensor.clone() if stats_enabled else block_table_tensor
        self._gdn_meta_cache = (
            key,
            attn_metadata,
            count,
            block_table_snapshot,
            spec_indices,
            padded_graph_buffers,
        )

    def _gdn_meta_cache_block_table_matches(self, m, num_actual_reqs: int | None = None) -> bool:
        """Diagnostics: verify the block-table mapping behind a cache hit.

        Returns ``False`` when the live mapping differs from the snapshot stored
        with the cached metadata. The caller then drops the cached entry and
        rebuilds, so a validation run never serves state/convolution indices
        derived from a stale mapping.
        """
        global _GDN_META_CACHE_BT_CHECKS, _GDN_META_CACHE_BT_MISMATCHES
        cached = getattr(self, "_gdn_meta_cache", None)
        stored = cached[3] if cached is not None and len(cached) > 3 else None
        # Mirror build(): drop the graph padding rows the store snapshot was
        # taken from, then resolve the mapping the same way.
        graph_request_count = m.num_reqs
        actual_reqs = graph_request_count if num_actual_reqs is None else num_actual_reqs
        if actual_reqs < graph_request_count:
            m = m.unpadded(m.num_actual_tokens, actual_reqs)
        mamba_cache_mode = get_mamba_cache_mode(self.vllm_config.cache_config)
        aligned_indices = getattr(self, "mamba_aligned_state_indices", None)
        if aligned_indices is not None:
            current = aligned_indices[: m.num_reqs]
        else:
            mamba_block_table = m.block_table_tensor
            if mamba_cache_mode != "none" and mamba_block_table.shape[0] != m.seq_lens.shape[0]:
                mamba_block_table = mamba_block_table[: m.seq_lens.shape[0]]
            if m.num_reqs == 0 and mamba_cache_mode == "align":
                speculative_blocks = (
                    self.kv_cache_spec.num_speculative_blocks
                    if vllm_version_is("0.34.0")
                    else self.num_speculative_blocks
                )
                current = mamba_block_table[:0, : 1 + speculative_blocks]
            else:
                current = self._get_mamba_block_table(mamba_block_table, m.seq_lens, mamba_cache_mode)
        matched = stored is not None and stored.shape == current.shape and torch.equal(stored, current)
        _GDN_META_CACHE_BT_CHECKS += 1
        if not matched:
            _GDN_META_CACHE_BT_MISMATCHES += 1
        if _GDN_META_CACHE_BT_CHECKS % 256 == 0:
            logger.info(
                "GDN metadata cache block-table checks=%d mismatches=%d",
                _GDN_META_CACHE_BT_CHECKS,
                _GDN_META_CACHE_BT_MISMATCHES,
            )
        return matched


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
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._conv_layer_name = layer_names[0] if layer_names else None
        self._spec_conv_indices: torch.Tensor | None = None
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

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
    ) -> GDNAttentionMetadata:
        self._ensure_conv_index_buffers()
        self._ensure_conv_output_buffer()
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
            num_actual_reqs=num_actual_reqs,
        )
        metadata.pcp_context = getattr(common_attn_metadata, "pcp_context", None)
        return metadata

    def _requires_post_update_finalize(self) -> bool:
        return self._conv_output_buffer is not None or self._spec_conv_indices is not None

    def update_block_table(
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor | None = None,
        graph_state_updates: list | None = None,
    ) -> GDNAttentionMetadata:
        # Reused groups reach update_block_table() without a local build, so
        # allocate the opt-in convolution buffers before finalizing the result.
        self._ensure_conv_index_buffers()
        self._ensure_conv_output_buffer()
        return super().update_block_table(metadata, blk_table, slot_mapping, graph_state_updates)

    def _finalize_metadata(self, metadata: GDNAttentionMetadata, fused: bool = False) -> GDNAttentionMetadata:
        if self._conv_output_buffer is not None:
            # Layers in this group consume the same decode rows in sequence.
            # Clear once per step, including inactive captured branches: rows
            # that were active on the previous replay can now be padding.
            if not fused:
                self._conv_output_buffer.zero_()
            if metadata.spec_decode_metadata is not None:
                metadata.spec_decode_metadata.spec_causal_conv1d.output_buffer = self._conv_output_buffer
            if metadata.non_spec_decode_metadata is not None:
                metadata.non_spec_decode_metadata.causal_conv1d.output_buffer = self._conv_output_buffer
        if fused or self._spec_conv_indices is None:
            return metadata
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
        return metadata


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

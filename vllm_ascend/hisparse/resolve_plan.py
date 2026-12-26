# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-resident fused planning for Ascend 950 HiSparse decode."""

import contextlib

import torch
from vllm.triton_utils import tl, triton

_TOPK = 2048
_PAGE_SIZE = 128
_MAX_HOT_SLOTS = 16384
_MAX_TOKEN = 1 << 20
_INT32_MAX = (1 << 31) - 1
_FALLBACK_WORDS_PER_BLOCK = 32768
_SYNC_REQ_TILE = 256
_SYNC_SLOT_TILE = 128
_SYNC_PAGE_TILE = 32
_SHARED_EXCHANGE_BUFFERS: dict[torch.device, torch.Tensor] = {}


@triton.jit
def _sync_cached_tokens_kernel(
    dgi_ptr,
    cached_ptr,
    states_ptr,
    source_ptr,
    source_stride,
    num_requests,
    num_states,
    src_cols,
    hot_size,
    REQ_TILE: tl.constexpr,
    SLOT_TILE: tl.constexpr,
    PAGE_TILE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    pid_req = tl.program_id(0)
    pid_tile = tl.program_id(1)
    st = tl.load(states_ptr + pid_req)
    valid = (st >= 0) & (st < num_states)
    is_latest = valid
    if valid:
        for r_base in range(0, num_requests, REQ_TILE):
            r_offs = r_base + tl.arange(0, REQ_TILE)
            in_r = r_offs < num_requests
            other_st = tl.load(states_ptr + r_offs, mask=in_r, other=-1)
            later_dup = (r_offs > pid_req) & in_r & (other_st == st)
            is_latest = is_latest & (tl.sum(later_dup.to(tl.int32), axis=0) == 0)

    if is_latest:
        slots = pid_tile * SLOT_TILE + tl.arange(0, SLOT_TILE)
        in_slot = slots < hot_size
        row_off = st.to(tl.int64) * hot_size + slots
        tags = tl.load(dgi_ptr + row_off, mask=in_slot, other=-1)
        cur_tok = tl.load(cached_ptr + row_off, mask=in_slot, other=-1)

        has_tag = in_slot & (tags >= PAGE_SIZE)
        want_blk = tags // PAGE_SIZE
        offset = tags % PAGE_SIZE
        req_src_base = source_ptr + pid_req.to(tl.int64) * source_stride

        cur_page = cur_tok // PAGE_SIZE
        can_keep = has_tag & (cur_tok >= 0) & (cur_page < src_cols) & ((cur_tok % PAGE_SIZE) == offset)
        cur_blk = tl.load(req_src_base + cur_page, mask=can_keep, other=-1)
        keep_hit = can_keep & (cur_blk == want_blk)
        already_ok = (~has_tag & (cur_tok == -1)) | keep_hit

        if tl.sum((in_slot & ~already_ok).to(tl.int32), axis=0) > 0:
            reconstructed = tl.where(keep_hit, cur_tok, -1)
            need_search = has_tag & ~keep_hit
            if tl.sum(need_search.to(tl.int32), axis=0) > 0:
                p_base = 0
                while (p_base < src_cols) & (tl.sum(need_search.to(tl.int32), axis=0) > 0):
                    p_offs = p_base + tl.arange(0, PAGE_TILE)
                    p_valid = p_offs < src_cols
                    blks = tl.load(req_src_base + p_offs, mask=p_valid, other=-1)
                    eq = need_search[:, None] & p_valid[None, :] & (want_blk[:, None] == blks[None, :])
                    first_p = tl.min(tl.where(eq, p_offs[None, :], src_cols), axis=1)
                    any_eq = first_p < src_cols
                    reconstructed = tl.where(any_eq, first_p * PAGE_SIZE + offset, reconstructed)
                    need_search = need_search & ~any_eq
                    p_base += PAGE_TILE
            tl.store(cached_ptr + row_off, reconstructed, mask=in_slot)


def _is_contig(t, device, dtypes=(torch.int32,), *, ndim=None, shape=None, min_len=0) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype in dtypes
        and t.is_contiguous()
        and (ndim is None or t.ndim == ndim)
        and (shape is None or tuple(t.shape) == shape)
        and t.numel() >= min_len
    )


def _is_row_matrix(t, device, *, rows=None, cols=None, min_rows=1, min_cols=1) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype == torch.int32
        and t.ndim == 2
        and (rows is None or t.size(0) == rows)
        and (cols is None or t.size(1) == cols)
        and t.size(0) >= min_rows
        and t.size(1) >= min_cols
        and t.stride(1) == 1
        and t.stride(0) >= t.size(1)
    )


def _get_shared_exchange(device: torch.device, requests: int, vector_cores: int) -> torch.Tensor:
    """Share one stateless peer-summary and fallback scratch buffer across index groups on a device."""
    max_blocks = max(requests * 2, min(requests * 4, vector_cores))
    needed = max_blocks * (16 + 2 * (_MAX_HOT_SLOTS // 32)) + vector_cores * _FALLBACK_WORDS_PER_BLOCK
    buf = _SHARED_EXCHANGE_BUFFERS.get(device)
    if buf is None or buf.numel() < needed:
        with torch.inference_mode(False):
            buf = torch.empty(needed, dtype=torch.int32, device=device)
        _SHARED_EXCHANGE_BUFFERS[device] = buf
    return buf


def supports_resolve_plan(runtime, config, topk: int) -> bool:
    """Match the limits of the paged Ascend 950 fused residency planner."""
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_hot_stride

    stride = get_hot_stride(runtime)
    return (
        is_950()
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and not getattr(config.parallel_config, "enable_dbo", False)
        and config.cache_config.block_size == _PAGE_SIZE
        and config.model_config.max_model_len <= _MAX_TOKEN
        and topk == _TOPK
        and _TOPK <= runtime.max_union_rows <= stride <= _MAX_HOT_SLOTS
        and stride >= 4096
        and stride % _TOPK == 0
    )


def build_plan_inputs(cache, metadata):
    """Return decode-only resolve-plan inputs when microbatch offsets are zero."""
    from vllm_ascend.utils import vllm_version_is

    if metadata.num_prefills:
        return None
    if not vllm_version_is("0.35.0") and (cache.forward.request_offset != 0 or cache.forward.token_offset != 0):
        return None
    seq_lens, slot_mapping = metadata.seq_lens, cache.slot_mapping
    if seq_lens is None or slot_mapping is None:
        seq_lens = slot_mapping = None
    return (metadata.query_start_loc, seq_lens, slot_mapping)


class ResolvePlan:
    """Track the logical token in each Hot slot across layers of an index group."""

    def __init__(self, requests: int, capacity: int, device: torch.device):
        self.cached_tokens = torch.full((requests, capacity), -1, dtype=torch.int32, device=device)
        self.vector_cores = int(torch.npu.get_device_properties(device).vector_core_num)
        self.peer_summaries = _get_shared_exchange(device, requests, self.vector_cores)
        self.resolve_op = getattr(torch.ops._C_ascend, "hisparse_resolve_plan", None)

    def bind_shared_dgi(self, dgi: torch.Tensor) -> torch.Tensor:
        """Share `cached_tokens` across index groups that alias one `device_global_indices` table."""
        shared = getattr(dgi, "_ascend_resolve_plan_cached_tokens", None)
        if (
            isinstance(shared, torch.Tensor)
            and shared.device == dgi.device
            and shared.shape == dgi.shape
            and shared.dtype == torch.int32
        ):
            self.cached_tokens = shared
        else:
            with contextlib.suppress(AttributeError):
                dgi._ascend_resolve_plan_cached_tokens = self.cached_tokens
        return self.cached_tokens

    def cores_per_request(self, requests: int) -> int:
        """Use four vector cores per request when the batch fits in one wave."""
        return 4 if requests * 4 <= self.vector_cores else 2

    def _validate_optional_outputs(self, args, device: torch.device, rows: int, host_rows: int, errors) -> bool:
        attn = args.get("attention_indices")
        if attn is not None and not _is_row_matrix(attn, device, rows=rows, cols=_TOPK):
            return False
        sw_h, sw_d, sw_c = (
            args.get("swap_host_physical_rows"),
            args.get("swap_device_physical_rows"),
            args.get("swap_counts"),
        )
        has_sw = sw_h is not None
        if has_sw != (sw_d is not None) or has_sw != (sw_c is not None):
            return False
        if has_sw and not (
            _is_contig(sw_h, device, shape=(rows, _TOPK))
            and _is_contig(sw_d, device, shape=(rows, _TOPK))
            and _is_contig(sw_c, device, shape=(rows,))
        ):
            return False
        stats = args.get("stats")
        if stats is not None and not _is_contig(stats, device, (torch.int64,), shape=(2,)):
            return False
        if errors is not None and not (
            _is_contig(errors, device, ndim=2) and errors.size(0) >= rows and errors.size(1) == 8
        ):
            return False
        plan = args.get("overlap_plan")
        return plan is None or (
            attn is not None and host_rows <= _INT32_MAX - 1 and _is_contig(plan, device, shape=(rows, _TOPK + 8))
        )

    def can_resolve(self, args, query_start_loc, seq_lens, slot_mapping, attention_stride=None, errors=None) -> bool:
        """Return False so callers fall back cleanly whenever runtime inputs violate kernel constraints."""
        if self.resolve_op is None:
            self.resolve_op = getattr(torch.ops._C_ascend, "hisparse_resolve_plan", None)
            if self.resolve_op is None:
                return False
        dev = self.cached_tokens.device
        num_states, cap = self.cached_tokens.shape
        logical, hot_cache, host_cache = args.get("global_indices"), args.get("hot_cache"), args.get("host_cache")
        if (
            not _is_row_matrix(logical, dev, cols=_TOPK)
            or not _is_contig(query_start_loc, dev, ndim=1, min_len=2)
            or args.get("valid_counts") is not None
            or args.get("source_block_size") != _PAGE_SIZE
            or args.get("resident_block_size") != _PAGE_SIZE
            or not (
                isinstance(hot_cache, torch.Tensor)
                and hot_cache.device == dev
                and hot_cache.ndim >= 2
                and hot_cache.size(0) >= 1
                and hot_cache.size(1) == _PAGE_SIZE
            )
            or not (isinstance(host_cache, torch.Tensor) and host_cache.ndim >= 1 and host_cache.size(0) >= 1)
            or not (4096 <= cap <= _MAX_HOT_SLOTS and cap % _TOPK == 0)
            or not (_TOPK <= args.get("max_union_rows", 0) <= cap)
        ):
            return False
        rows = logical.size(0)
        reqs = min(query_start_loc.numel() - 1, num_states, rows)
        hot_rows = hot_cache.size(0) * _PAGE_SIZE
        stride = (args.get("attention_block_stride") if attention_stride is None else attention_stride) or _PAGE_SIZE
        if (
            reqs <= 0
            or rows < reqs
            or rows > _INT32_MAX // _TOPK
            or not (_PAGE_SIZE <= hot_rows <= _INT32_MAX and _PAGE_SIZE <= stride <= _INT32_MAX)
            or (hot_rows // _PAGE_SIZE - 1) * stride + (_PAGE_SIZE - 1) > _INT32_MAX
            or not _is_row_matrix(args.get("source_block_table"), dev, min_rows=reqs)
            or not _is_row_matrix(args.get("resident_block_table"), dev, min_rows=num_states)
            or not _is_row_matrix(args.get("hot_block_table"), dev, min_rows=reqs, min_cols=cap // _PAGE_SIZE)
            or not _is_contig(args.get("request_state_indices"), dev, ndim=1, min_len=reqs)
            or not _is_contig(args.get("request_ids"), dev, ndim=1, min_len=rows)
            or not (_is_contig(args.get("num_valid_rows"), dev, min_len=1) and args["num_valid_rows"].numel() == 1)
            or not _is_contig(args.get("device_global_indices"), dev, shape=(num_states, cap))
            or not _is_contig(args.get("lru_slots"), dev, (torch.int16,), shape=(num_states, cap))
            or not _is_contig(args.get("hot_indices"), dev, shape=(rows, _TOPK))
            or not self._validate_optional_outputs(args, dev, rows, host_cache.size(0), errors)
            or (seq_lens is None) != (slot_mapping is None)
        ):
            return False
        return slot_mapping is None or (
            _is_contig(seq_lens, dev, ndim=1, min_len=reqs)
            and _is_contig(slot_mapping, dev, (torch.int32, torch.int64), ndim=1, min_len=rows)
        )

    def try_resolve(self, args, attention_stride, errors, query_start_loc, seq_lens, slot_mapping) -> bool:
        if not self.can_resolve(args, query_start_loc, seq_lens, slot_mapping, attention_stride, errors):
            return False
        dgi = args["device_global_indices"]
        cached = self.bind_shared_dgi(dgi)
        logical = args["global_indices"]
        rows = logical.size(0)
        requests = min(query_start_loc.numel() - 1, cached.size(0), rows)
        team = self.cores_per_request(requests)
        needed = requests * team * (16 + 2 * (cached.size(1) // 32)) + self.vector_cores * _FALLBACK_WORDS_PER_BLOCK
        if self.peer_summaries.numel() < needed:
            if torch.npu.is_current_stream_capturing():
                return False
            self.peer_summaries = _get_shared_exchange(logical.device, requests, self.vector_cores)
        eff_attn_stride = (
            args["attention_block_stride"] if attention_stride is None else attention_stride
        ) or _PAGE_SIZE
        self.resolve_op(
            logical,
            query_start_loc,
            args["request_state_indices"],
            args["source_block_table"],
            args["resident_block_table"],
            args["hot_block_table"],
            args["num_valid_rows"],
            seq_lens,
            slot_mapping,
            args["request_ids"],
            dgi,
            cached,
            args["lru_slots"],
            args["hot_indices"],
            args["attention_indices"],
            args["swap_host_physical_rows"],
            args["swap_device_physical_rows"],
            args["swap_counts"],
            args["stats"],
            args["host_cache"].size(0),
            args["hot_cache"].size(0) * _PAGE_SIZE,
            eff_attn_stride,
            requests,
            self.peer_summaries,
            team,
            args.get("overlap_plan"),
            errors[:rows] if errors is not None else None,
            args["max_union_rows"],
            args["resident_null_block"],
        )
        return True

    def sync_after_fallback(self, args) -> None:
        """Deterministically synchronize `cached_tokens` in place after a fallback step."""
        dgi = args.get("device_global_indices")
        dev = self.cached_tokens.device
        cached = (
            self.bind_shared_dgi(dgi)
            if isinstance(dgi, torch.Tensor) and dgi.shape == self.cached_tokens.shape and dgi.device == dev
            else self.cached_tokens
        )
        states, source = args.get("request_state_indices"), args.get("source_block_table")
        if (
            args.get("source_block_size") != _PAGE_SIZE
            or not _is_contig(dgi, dev, shape=cached.shape)
            or not _is_contig(states, dev, ndim=1, min_len=1)
            or not _is_row_matrix(source, dev)
        ):
            return
        if self.resolve_op is None:
            self.resolve_op = getattr(torch.ops._C_ascend, "hisparse_resolve_plan", None)
            if self.resolve_op is None:
                return
        requests = min(states.numel(), source.size(0))
        num_states, hot_size = cached.shape
        grid = (requests, triton.cdiv(hot_size, _SYNC_SLOT_TILE))
        _sync_cached_tokens_kernel[grid](
            dgi,
            cached,
            states,
            source,
            source.stride(0),
            requests,
            num_states,
            source.size(1),
            hot_size,
            REQ_TILE=_SYNC_REQ_TILE,
            SLOT_TILE=_SYNC_SLOT_TILE,
            PAGE_TILE=_SYNC_PAGE_TILE,
            PAGE_SIZE=_PAGE_SIZE,
        )

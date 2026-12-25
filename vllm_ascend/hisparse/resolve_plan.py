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


def _is_contig_tensor(
    tensor,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
    min_len: int = 0,
) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype in dtypes
        and tensor.is_contiguous()
        and (ndim is None or tensor.ndim == ndim)
        and (shape is None or tuple(tensor.shape) == shape)
        and tensor.numel() >= min_len
    )


def _is_row_contig_matrix(
    tensor,
    device: torch.device,
    *,
    rows: int | None = None,
    cols: int | None = None,
    min_rows: int = 1,
    min_cols: int = 1,
) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == torch.int32
        and tensor.ndim == 2
        and (rows is None or tensor.size(0) == rows)
        and (cols is None or tensor.size(1) == cols)
        and tensor.size(0) >= min_rows
        and tensor.size(1) >= min_cols
        and tensor.stride(1) == 1
        and tensor.stride(0) >= tensor.size(1)
    )


def _get_shared_exchange(device: torch.device, requests: int, vector_cores: int) -> torch.Tensor:
    """Share one stateless peer-summary and fallback scratch buffer across index groups on a device.

    All HiSparse index-group leaders resolve sequentially on the main compute
    stream. Sizing up front for `_MAX_HOT_SLOTS` keeps the buffer address stable
    across groups and ACLGraph captures while avoiding per-group HBM duplication.
    """
    max_blocks = max(requests * 2, min(requests * 4, vector_cores))
    max_words_per_block = 16 + 2 * (_MAX_HOT_SLOTS // 32)
    needed = max_blocks * max_words_per_block + vector_cores * _FALLBACK_WORDS_PER_BLOCK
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


def _sync_cached_tokens_cpu(
    cached_tokens: torch.Tensor,
    dgi: torch.Tensor,
    states: torch.Tensor,
    source: torch.Tensor,
    requests: int,
) -> None:
    """Deterministic single-writer CPU reference matching `_sync_cached_tokens_kernel`."""
    num_states = cached_tokens.size(0)
    src_cols = source.size(1)
    req_states = states[:requests].tolist()
    last_req_for_state: dict[int, int] = {}
    for req, st in enumerate(req_states):
        if 0 <= st < num_states:
            last_req_for_state[st] = req
    for st, req in last_req_for_state.items():
        src_row = source[req].tolist()
        page_to_logical: dict[int, int] = {}
        for p, blk in enumerate(src_row):
            if blk >= 1 and blk not in page_to_logical:
                page_to_logical[blk] = p
        tags = dgi[st]
        cur_row = cached_tokens[st].tolist()
        out = torch.full_like(tags, -1)
        for slot, tag in enumerate(tags.tolist()):
            if tag >= _PAGE_SIZE:
                want_blk, off = divmod(tag, _PAGE_SIZE)
                cur_tok = cur_row[slot]
                if cur_tok >= 0:
                    cur_pg, cur_off = divmod(cur_tok, _PAGE_SIZE)
                    if cur_pg < src_cols and cur_off == off and src_row[cur_pg] == want_blk:
                        out[slot] = cur_tok
                        continue
                lp = page_to_logical.get(want_blk)
                if lp is not None:
                    out[slot] = lp * _PAGE_SIZE + off
        cached_tokens[st].copy_(out)


class ResolvePlan:
    """Track the logical token in each Hot slot across layers of an index group."""

    def __init__(self, requests: int, capacity: int, device: torch.device):
        self.cached_tokens = torch.full((requests, capacity), -1, dtype=torch.int32, device=device)
        self._shared_box: list = [self.cached_tokens, False]
        self.vector_cores = int(torch.npu.get_device_properties(device).vector_core_num)
        self.peer_summaries = _get_shared_exchange(device, requests, self.vector_cores)
        self.resolve_op = getattr(torch.ops._C_ascend, "hisparse_resolve_plan", None)

    def _ensure_shared_box(self) -> list:
        box = self.__dict__.get("_shared_box")
        if box is None:
            box = [self.cached_tokens, True]
            self._shared_box = box
        return box

    @property
    def has_fused_state(self) -> bool:
        return bool(self._ensure_shared_box()[1])

    @has_fused_state.setter
    def has_fused_state(self, value: bool) -> None:
        self._ensure_shared_box()[1] = bool(value)

    def bind_shared_dgi(self, dgi: torch.Tensor) -> torch.Tensor:
        """Share `cached_tokens` across index groups that alias one `device_global_indices` table."""
        own_box = self._ensure_shared_box()
        box = getattr(dgi, "_ascend_resolve_plan_box", None)
        if (
            isinstance(box, list)
            and len(box) == 2
            and isinstance(box[0], torch.Tensor)
            and box[0].device == dgi.device
            and box[0].shape == dgi.shape
        ):
            if box is not own_box:
                box[1] = bool(box[1] or own_box[1])
                self._shared_box = box
                self.cached_tokens = box[0]
        else:
            own_box[0] = self.cached_tokens
            with contextlib.suppress(AttributeError):
                dgi._ascend_resolve_plan_box = own_box
        return self.cached_tokens

    def cores_per_request(self, requests: int) -> int:
        """Use four vector cores per request when the batch fits in one wave."""
        return 4 if requests * 4 <= self.vector_cores else 2

    def _validate_optional_outputs(self, args, device: torch.device, rows: int, host_rows: int, errors) -> bool:
        attn = args.get("attention_indices")
        if attn is not None and not _is_row_contig_matrix(attn, device, rows=rows, cols=_TOPK):
            return False
        sw_h = args.get("swap_host_physical_rows")
        sw_d = args.get("swap_device_physical_rows")
        sw_c = args.get("swap_counts")
        has_sw = sw_h is not None
        if (has_sw != (sw_d is not None)) or (has_sw != (sw_c is not None)):
            return False
        if has_sw and not (
            _is_contig_tensor(sw_h, device, (torch.int32,), shape=(rows, _TOPK))
            and _is_contig_tensor(sw_d, device, (torch.int32,), shape=(rows, _TOPK))
            and _is_contig_tensor(sw_c, device, (torch.int32,), shape=(rows,))
        ):
            return False
        stats = args.get("stats")
        if stats is not None and not _is_contig_tensor(stats, device, (torch.int64,), shape=(2,)):
            return False
        if errors is not None and not (
            _is_contig_tensor(errors, device, (torch.int32,), ndim=2) and errors.size(0) >= rows and errors.size(1) == 8
        ):
            return False
        plan = args.get("overlap_plan")
        return plan is None or (
            attn is not None
            and host_rows <= _INT32_MAX - 1
            and _is_contig_tensor(plan, device, (torch.int32,), shape=(rows, _TOPK + 8))
        )

    def can_resolve(
        self,
        args,
        query_start_loc,
        seq_lens,
        slot_mapping,
        attention_stride: int | None = None,
        errors=None,
    ) -> bool:
        """Return False so callers fall back cleanly whenever runtime inputs violate kernel constraints."""
        if self.resolve_op is None:
            self.resolve_op = getattr(torch.ops._C_ascend, "hisparse_resolve_plan", None)
            if self.resolve_op is None:
                return False
        device = self.cached_tokens.device
        num_states, cap = self.cached_tokens.shape
        logical = args.get("global_indices")
        hot_cache = args.get("hot_cache")
        host_cache = args.get("host_cache")
        if (
            not _is_row_contig_matrix(logical, device, cols=_TOPK)
            or not _is_contig_tensor(query_start_loc, device, (torch.int32,), ndim=1, min_len=2)
            or args.get("valid_counts") is not None
            or args.get("source_block_size") != _PAGE_SIZE
            or args.get("resident_block_size") != _PAGE_SIZE
            or not isinstance(hot_cache, torch.Tensor)
            or hot_cache.device != device
            or hot_cache.ndim < 2
            or hot_cache.size(0) < 1
            or hot_cache.size(1) != _PAGE_SIZE
            or not isinstance(host_cache, torch.Tensor)
            or host_cache.ndim < 1
            or host_cache.size(0) < 1
            or not (4096 <= cap <= _MAX_HOT_SLOTS and cap % _TOPK == 0)
            or not (_TOPK <= args.get("max_union_rows", 0) <= cap)
        ):
            return False
        rows = logical.size(0)
        requests = min(query_start_loc.numel() - 1, num_states, rows)
        hot_rows = hot_cache.size(0) * _PAGE_SIZE
        eff_attn_stride = (args.get("attention_block_stride") if attention_stride is None else attention_stride) or (
            _PAGE_SIZE
        )
        if (
            requests <= 0
            or rows < requests
            or rows > _INT32_MAX // _TOPK
            or not (_PAGE_SIZE <= hot_rows <= _INT32_MAX)
            or not (_PAGE_SIZE <= eff_attn_stride <= _INT32_MAX)
            or (hot_rows // _PAGE_SIZE - 1) * eff_attn_stride + (_PAGE_SIZE - 1) > _INT32_MAX
            or not _is_row_contig_matrix(args.get("source_block_table"), device, min_rows=requests, min_cols=1)
            or not _is_row_contig_matrix(args.get("resident_block_table"), device, min_rows=num_states, min_cols=1)
            or not _is_row_contig_matrix(args.get("hot_block_table"), device, min_rows=requests, min_cols=cap // 128)
            or not _is_contig_tensor(
                args.get("request_state_indices"), device, (torch.int32,), ndim=1, min_len=requests
            )
            or not _is_contig_tensor(args.get("request_ids"), device, (torch.int32,), ndim=1, min_len=rows)
            or not _is_contig_tensor(args.get("num_valid_rows"), device, (torch.int32,), min_len=1)
            or args["num_valid_rows"].numel() != 1
            or not _is_contig_tensor(args.get("device_global_indices"), device, (torch.int32,), shape=(num_states, cap))
            or not _is_contig_tensor(args.get("lru_slots"), device, (torch.int16,), shape=(num_states, cap))
            or not _is_contig_tensor(args.get("hot_indices"), device, (torch.int32,), shape=(rows, _TOPK))
            or not self._validate_optional_outputs(args, device, rows, host_cache.size(0), errors)
        ):
            return False
        if (seq_lens is None) != (slot_mapping is None):
            return False
        return slot_mapping is None or (
            _is_contig_tensor(seq_lens, device, (torch.int32,), ndim=1, min_len=requests)
            and _is_contig_tensor(slot_mapping, device, (torch.int32, torch.int64), ndim=1, min_len=rows)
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
        self.has_fused_state = True
        return True

    def sync_after_fallback(self, args) -> None:
        """Deterministically synchronize `cached_tokens` in place after a fallback step."""
        dgi = args.get("device_global_indices")
        if (
            isinstance(dgi, torch.Tensor)
            and dgi.shape == self.cached_tokens.shape
            and dgi.device == self.cached_tokens.device
        ):
            cached = self.bind_shared_dgi(dgi)
        else:
            cached = self.cached_tokens
        if not self.has_fused_state:
            return
        states = args.get("request_state_indices")
        source = args.get("source_block_table")
        if (
            not isinstance(dgi, torch.Tensor)
            or not isinstance(states, torch.Tensor)
            or not isinstance(source, torch.Tensor)
            or dgi.device != cached.device
            or states.device != dgi.device
            or source.device != dgi.device
            or dgi.dtype != torch.int32
            or states.dtype != torch.int32
            or source.dtype != torch.int32
            or args.get("source_block_size") != _PAGE_SIZE
            or source.ndim != 2
            or source.stride(1) != 1
            or source.size(1) == 0
            or states.ndim != 1
            or not states.is_contiguous()
            or not dgi.is_contiguous()
            or dgi.shape != cached.shape
        ):
            return
        if dgi.device.type == "npu" and self.resolve_op is None:
            self.resolve_op = getattr(torch.ops._C_ascend, "hisparse_resolve_plan", None)
            if self.resolve_op is None:
                return
        requests = min(states.numel(), source.size(0))
        if requests <= 0:
            return
        if dgi.device.type == "cpu":
            _sync_cached_tokens_cpu(cached, dgi, states, source, requests)
            return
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 8-rank fused GLM KDA mega-operator binding (DynamicMxQuant -> AG -> in_proj -> A2A -> Verify -> o_proj)."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from threading import Lock
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX

if TYPE_CHECKING:
    from .kda import Glm5NextLinearAttention

_EXPECTED_WORLD_SIZE = 8
_EXPECTED_HIDDEN = 7168
_EXPECTED_IN_PROJ_N = 4876
_ALIGNED_IN_PROJ_N = 4880
_EXPECTED_HEADS = 96
_EXPECTED_HEAD_DIM = 128
_MAX_BATCH = 80
_MAX_CAPACITY = 640
_MAX_CAPACITY_BF16 = 1360
_MAX_STEP_WINDOW = 8
_MAX_STEP_WINDOW_BF16 = 17
_MAX_FOLD_LEN = 20
_MAX_FOLD_LEN_BF16 = 32
_MAX_RECORD_WINDOW = 24
_MAX_RECORD_WINDOW_BF16 = 32
_DEFAULT_COMMIT_WATERMARK = 15

_COMM_CTX_LOCK = Lock()
_SHARED_COMM_CTX: dict[tuple[int, int, int], Any] = {}
_OWNED_STANDARD_SHMEM = False


def _is_bf16_ckpt_dtype(checkpoint_dtype: torch.dtype | str | None) -> bool:
    return checkpoint_dtype in (torch.bfloat16, "bfloat16", "bf16")


def _max_fold_len_for_dtype(checkpoint_dtype: torch.dtype | str | None = None) -> int:
    return _MAX_FOLD_LEN_BF16 if _is_bf16_ckpt_dtype(checkpoint_dtype) else _MAX_FOLD_LEN


def _max_record_window_for_dtype(checkpoint_dtype: torch.dtype | str | None = None) -> int:
    return _MAX_RECORD_WINDOW_BF16 if _is_bf16_ckpt_dtype(checkpoint_dtype) else _MAX_RECORD_WINDOW


def _max_step_window_for_dtype(checkpoint_dtype: torch.dtype | str | None = None) -> int:
    return _MAX_STEP_WINDOW_BF16 if _is_bf16_ckpt_dtype(checkpoint_dtype) else _MAX_STEP_WINDOW


def _max_capacity_for_dtype(checkpoint_dtype: torch.dtype | str | None = None) -> int:
    return _MAX_CAPACITY_BF16 if _is_bf16_ckpt_dtype(checkpoint_dtype) else _MAX_CAPACITY


def _resolve_config_checkpoint_dtype(vllm_config: Any) -> torch.dtype:
    cache_cfg = getattr(vllm_config, "cache_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    ssm_dt = getattr(cache_cfg, "mamba_ssm_cache_dtype", None) if cache_cfg is not None else None
    mamba_dt = getattr(cache_cfg, "mamba_cache_dtype", None) if cache_cfg is not None else None
    if _is_bf16_ckpt_dtype(ssm_dt):
        return torch.bfloat16
    if ssm_dt in (torch.float32, "float32", "float", "fp32"):
        return torch.float32
    if _is_bf16_ckpt_dtype(mamba_dt):
        return torch.bfloat16
    if mamba_dt in (torch.float32, "float32", "float", "fp32"):
        return torch.float32
    if model_cfg is not None and cache_cfg is not None and (ssm_dt is not None or mamba_dt is not None):
        try:
            from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

            _, ckpt_dt = MambaStateDtypeCalculator.kda_state_dtype(
                model_cfg.dtype,
                getattr(cache_cfg, "mamba_cache_dtype", "auto"),
                getattr(cache_cfg, "mamba_ssm_cache_dtype", "auto"),
            )
            if isinstance(ckpt_dt, torch.dtype):
                return ckpt_dt
        except Exception:
            pass
    return torch.float32


def clamp_watermark(
    num_spec: int,
    requested_wm: int,
    *,
    record_window: int | None = None,
    checkpoint_dtype: torch.dtype | str | None = None,
) -> int:
    """Clamp requested commit_watermark to the hardware-safe ceiling for ``num_spec`` and ``record_window``.

    A lazy request can hold at most ``wm - 1`` accumulated records before Verify appends up to
    ``step_window = num_spec + 1`` candidate tokens. Pre-Fold folds up to ``20`` records for FP32
    checkpoint and ``32`` records for BF16 checkpoint, so ``(wm - 1) + step_window <= min(record_window, max_fold)``
    must hold to prevent record overrun or silent token drop.
    """
    step_window = int(num_spec) + 1
    max_fold = _max_fold_len_for_dtype(checkpoint_dtype)
    max_wm = min(16, max_fold - step_window + 1)
    if record_window is not None:
        max_wm = min(max_wm, int(record_window) - step_window + 1)
    return max(1, min(int(requested_wm), max(1, max_wm)))


def _check_megakdn_deferred_preconditions(vllm_config: Any, *, min_watermark: int) -> bool:
    try:
        ascend_cfg = get_ascend_config()
    except Exception:
        return False
    if not getattr(ascend_cfg, "enable_megakdn", False):
        return False
    requested_wm = int(getattr(ascend_cfg, "megakdn_commit_watermark", 1))
    if requested_wm < min_watermark:
        return False

    comp_cfg = getattr(vllm_config, "compilation_config", None)
    cg_mode = getattr(comp_cfg, "cudagraph_mode", None)
    if cg_mode is None or not callable(getattr(cg_mode, "has_full_cudagraphs", None)) or not cg_mode.has_full_cudagraphs():
        return False

    cache_cfg = getattr(vllm_config, "cache_config", None)
    if cache_cfg is None or not getattr(cache_cfg, "use_replayssm", False):
        return False

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if spec_cfg is None:
        return False
    num_spec = getattr(spec_cfg, "num_speculative_tokens", None)
    ckpt_dt = _resolve_config_checkpoint_dtype(vllm_config)
    max_num_spec = _max_step_window_for_dtype(ckpt_dt) - 1
    if num_spec is None or not (1 <= int(num_spec) <= max_num_spec):
        return False
    if getattr(spec_cfg, "enable_adaptive_verification", False):
        return False

    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    if parallel_cfg is not None:
        if int(getattr(parallel_cfg, "prefill_context_parallel_size", 1)) != 1:
            return False
        if int(getattr(parallel_cfg, "pipeline_parallel_size", 1)) != 1:
            return False
        if int(getattr(parallel_cfg, "decode_context_parallel_size", 1)) != 1:
            return False

    if getattr(vllm_config, "lora_config", None) is not None:
        return False

    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer is not None:
        # KV producers export kv_cache externally; never leave un-folded lazy records on producer ranks.
        kv_role = getattr(kv_transfer, "kv_role", None)
        if getattr(kv_transfer, "is_kv_producer", False) or kv_role in ("kv_producer", "kv_both"):
            return False
        # KV-consumer align pre-copy (layerwise or after-kv-load) may race with prepare_attn flushes.
        if getattr(cache_cfg, "enable_prefix_caching", False):
            return False

    return clamp_watermark(int(num_spec), requested_wm, checkpoint_dtype=ckpt_dt) >= min_watermark


def can_use_watermark_lazy_commit(vllm_config: Any) -> bool:
    """Return True when multi-step watermark lazy commit (wm > 1) is statically safe for this worker config."""
    return _check_megakdn_deferred_preconditions(vllm_config, min_watermark=2)


def can_use_megakdn_deferred_commit(vllm_config: Any) -> bool:
    """Return True when in-kernel megakdn Pre-Fold deferred commit (including wm >= 1 self-fold) is safe."""
    return _check_megakdn_deferred_preconditions(vllm_config, min_watermark=1)


def compute_may_cross_boundary(
    seq_lens_cpu: torch.Tensor | None,
    num_spec_decodes: int,
    mamba_block_size: int | None,
    spec_query_len: int,
    request_indices_cpu: torch.Tensor | None = None,
    max_concurrent_batches: int | None = None,
) -> bool:
    """Pure CPU check for whether any speculative request may cross a Mamba block boundary.

    Accounts for async scheduling lag (``M = max_concurrent_batches``): any device boundary
    crossing implies ``max(0, n - M * Q) < m * bs <= n``. Conservatively returns ``True``
    whenever inputs are missing or invalid so align mode flushes safely before the step.
    """
    if mamba_block_size is None or int(mamba_block_size) <= 0:
        return False
    if seq_lens_cpu is None or int(num_spec_decodes) <= 0:
        return True
    if max_concurrent_batches is None or isinstance(max_concurrent_batches, bool) or int(max_concurrent_batches) <= 0:
        return True
    if seq_lens_cpu.device.type != "cpu":
        return True
    if request_indices_cpu is not None and request_indices_cpu.device.type != "cpu":
        return True

    bs = int(mamba_block_size)
    q = max(1, int(spec_query_len))
    lower_margin = int(max_concurrent_batches) * q
    count = int(num_spec_decodes)
    seq_list = seq_lens_cpu.tolist()

    if request_indices_cpu is not None:
        if request_indices_cpu.numel() < count:
            return True
        indices = [int(i) for i in request_indices_cpu[:count].tolist()]
    else:
        if len(seq_list) < count:
            return True
        indices = list(range(count))

    for i in indices:
        if i < 0 or i >= len(seq_list):
            return True
        n = int(seq_list[i])
        if n <= 0:
            return True
        low = max(0, n - lower_margin)
        next_b = (low // bs + 1) * bs
        if n >= next_b:
            return True
    return False


def compute_watermark_record_window(
    num_spec: int,
    commit_watermark: int = _DEFAULT_COMMIT_WATERMARK,
    *,
    checkpoint_dtype: torch.dtype | str | None = None,
) -> int:
    """Compute required RecoverSSM record window W_buf for per-request watermark lazy commit.

    A request with up to ``commit_watermark - 1`` accumulated lazy tokens appends up to
    ``num_spec + 1`` candidate tokens during Verify, requiring ``(commit_watermark - 1) + (num_spec + 1)``
    slots (padded to a multiple of 4 and capped at ``24`` for FP32 or ``32`` for BF16).
    """
    step_window = int(num_spec) + 1
    wm = int(commit_watermark)
    if wm <= 1:
        return step_window
    needed = (wm - 1) + step_window
    aligned = ((needed + 3) // 4) * 4
    max_rw = _max_record_window_for_dtype(checkpoint_dtype)
    return min(max_rw, max(step_window, aligned))


def _apply_lazy_flush_plan(
    recurrent_state: torch.Tensor,
    correction: torch.Tensor,
    decay_cache: torch.Tensor,
    normalized_key_cache: torch.Tensor,
    plan: list[tuple[int, int, int, int]],
    *,
    conv_state: torch.Tensor | None = None,
    channel_first: bool = False,
) -> int:
    """Execute a pre-decoded CPU flush plan ``[(pg, rec, plen, acc_val), ...]`` on one layer."""
    conv_hist_len = (
        (int(conv_state.size(2)) if channel_first else int(conv_state.size(1)))
        if conv_state is not None
        else 0
    )
    window = int(correction.size(2))
    max_fold = _max_fold_len_for_dtype(recurrent_state.dtype)
    flushed = 0
    for pg, rec, raw_plen, acc_val in plan:
        if pg <= 0 or pg >= recurrent_state.size(0) or rec < 0 or rec >= correction.size(0):
            continue
        plen = min(window, max_fold, raw_plen)
        if plen > 0:
            state = recurrent_state[pg].float()
            d_old = decay_cache[rec, :, :plen].float()
            k_old = normalized_key_cache[rec, :, :plen].float()
            u_old = correction[rec, :, :plen].float()
            for j in range(plen):
                state = state * d_old[:, j, None, :] + u_old[:, j, :, None] * k_old[:, j, None, :]
            recurrent_state[pg].copy_(state)
            flushed += 1
        if conv_state is not None and acc_val > 1 and pg < conv_state.size(0) and conv_hist_len >= 3:
            sel = min(acc_val - 1, conv_hist_len - 3)
            if sel > 0:
                if channel_first:
                    conv_state[pg, :, :3].copy_(conv_state[pg, :, sel : sel + 3].clone())
                else:
                    conv_state[pg, :3, :].copy_(conv_state[pg, sel : sel + 3, :].clone())
    return flushed


def flush_lazy_records(
    recurrent_state: torch.Tensor,
    correction: torch.Tensor,
    decay_cache: torch.Tensor,
    normalized_key_cache: torch.Tensor,
    state_indices: torch.Tensor,
    record_rows: torch.Tensor,
    pending: torch.Tensor,
    *,
    min_pending: int = 1,
    clear_pending: bool = True,
    conv_state: torch.Tensor | None = None,
    last_accepted: torch.Tensor | None = None,
    channel_first: bool = False,
    live_slots: set[int] | None = None,
) -> int:
    """Fold un-committed lazy RecoverSSM records [0:plen) into FP32 recurrent_state[page] in-place.

    When ``conv_state`` and ``last_accepted`` are provided, also compacts any uncompacted
    causal-conv history window ``[acc - 1 : acc + 2]`` back to ``[0 : 3]``.
    Used when transitioning from watermark-lazy mega-operator steps to non-mega fallback steps
    (e.g. mixed prefill+decode batches, eager fallback, align boundaries, or request preemption).
    """
    batch = min(int(state_indices.numel()), int(record_rows.numel()))
    if batch <= 0:
        return 0
    max_rec = min(
        int(correction.size(0)),
        int(decay_cache.size(0)),
        int(normalized_key_cache.size(0)),
        int(pending.numel()),
    )
    pages_cpu = state_indices[:batch].detach().to("cpu").tolist()
    recs_cpu = record_rows[:batch].detach().to("cpu").tolist()
    pend_cpu = pending.detach().to("cpu").tolist()
    acc_cpu = (
        last_accepted.detach().to("cpu").tolist()
        if (conv_state is not None and last_accepted is not None)
        else None
    )
    plan: list[tuple[int, int, int, int]] = []
    flushed_recs: list[int] = []
    compacted_recs: list[int] = []
    for page, raw_rec in zip(pages_cpu, recs_cpu):
        rec = int(raw_rec)
        pg = int(page)
        if not (0 <= rec < max_rec):
            continue
        if live_slots is not None and rec not in live_slots:
            if int(pend_cpu[rec]) > 0:
                flushed_recs.append(rec)
            if acc_cpu is not None and rec < len(acc_cpu) and int(acc_cpu[rec]) > 1:
                compacted_recs.append(rec)
            continue
        if pg <= 0 or pg >= recurrent_state.size(0):
            continue
        raw_plen = int(pend_cpu[rec])
        plen = raw_plen if raw_plen >= min_pending and raw_plen > 0 else 0
        acc_val = int(acc_cpu[rec]) if (acc_cpu is not None and rec < len(acc_cpu)) else 1
        if plen > 0 or acc_val > 1:
            plan.append((pg, rec, plen, acc_val))
            if plen > 0:
                flushed_recs.append(rec)
            if acc_val > 1:
                compacted_recs.append(rec)
    flushed = _apply_lazy_flush_plan(
        recurrent_state,
        correction,
        decay_cache,
        normalized_key_cache,
        plan,
        conv_state=conv_state,
        channel_first=channel_first,
    )
    if clear_pending:
        if flushed_recs:
            idx = torch.tensor(flushed_recs, dtype=torch.long, device=pending.device)
            pending.index_fill_(0, idx, 0)
        if compacted_recs and last_accepted is not None:
            idx_c = torch.tensor(compacted_recs, dtype=torch.long, device=last_accepted.device)
            last_accepted.index_fill_(0, idx_c, 1)
    return flushed


class WatermarkPendingTracker:
    """ACLGraph-safe device-side tracker for per-request cumulative pending counts and conv offsets."""

    _STAGGER_PHASES = 8

    def __init__(
        self,
        max_records: int,
        device: torch.device | str,
        *,
        commit_watermark: int = _DEFAULT_COMMIT_WATERMARK,
        per_slot_watermark: bool = False,
    ) -> None:
        if not (1 <= int(commit_watermark) <= 16):
            raise ValueError(f"commit_watermark must be in [1, 16], got {commit_watermark}")
        self.max_records = int(max_records)
        self.device = torch.device(device)
        self.watermark_value = int(commit_watermark)
        # Allocate +1 sink slot at index max_records so masked/padded device scatters never alias real slots.
        self._pending_buf = torch.zeros((self.max_records + 1,), dtype=torch.int32, device=self.device)
        self.pending = self._pending_buf[: self.max_records]
        self._last_accepted_buf = torch.ones((self.max_records + 1,), dtype=torch.int32, device=self.device)
        self.last_accepted = self._last_accepted_buf[: self.max_records]
        self._slot_page_buf = torch.zeros((self.max_records + 1,), dtype=torch.int32, device=self.device)
        self.slot_page = self._slot_page_buf[: self.max_records]
        self._scalar_watermark = torch.tensor([self.watermark_value], dtype=torch.int32, device=self.device)
        self._init_wm_template = torch.full(
            (self.max_records + 1,), self.watermark_value, dtype=torch.int32, device=self.device
        )
        self._watermark_buf = torch.full(
            (self.max_records + 1,), self.watermark_value, dtype=torch.int32, device=self.device
        )
        self._per_slot_watermark = False
        self._rebuild_stagger_template()
        if per_slot_watermark:
            self.enable_per_slot_watermark()
        else:
            self.commit_watermark = self._scalar_watermark
        # Fixed-address per-step staging buffers for ACLGraph capture & replay (-1 sentinel = inactive row).
        self.step_record_rows = torch.full((self.max_records,), -1, dtype=torch.int32, device=self.device)
        self.step_conv_accepted = torch.ones((self.max_records,), dtype=torch.int32, device=self.device)
        self._has_unflushed = False

    @property
    def per_slot_watermark(self) -> bool:
        return self._per_slot_watermark

    def _rebuild_stagger_template(self) -> None:
        """Build 8-phase one-shot initial watermark schedule [wm, wm/8, 2wm/8, ..., 7wm/8] across slots."""
        wm = self.watermark_value
        self._init_wm_template.fill_(wm)
        if wm >= 4 and self.max_records > 0:
            n_ph = self._STAGGER_PHASES
            order = (n_ph, *range(1, n_ph))
            phases = [max(1, min(wm, (k * wm + (n_ph // 2)) // n_ph)) for k in order]
            vals = [phases[i % n_ph] for i in range(self.max_records)] + [wm]
            self._init_wm_template.copy_(torch.tensor(vals, dtype=torch.int32, device=self.device))

    def enable_per_slot_watermark(self) -> None:
        """Switch to fixed-address per-slot one-shot staggered watermark tensor [max_records]."""
        self._rebuild_stagger_template()
        if not self._per_slot_watermark:
            self._per_slot_watermark = True
            self._watermark_buf.copy_(self._init_wm_template)
        self.commit_watermark = self._watermark_buf[: self.max_records]

    def disable_per_slot_watermark(self) -> None:
        """Switch back to 1-element scalar watermark tensor [1]."""
        self._per_slot_watermark = False
        self._scalar_watermark.fill_(self.watermark_value)
        self.commit_watermark = self._scalar_watermark

    def set_watermark(self, commit_watermark: int) -> None:
        """Update the effective device-side watermark in-place (preserving buffer address)."""
        wm = max(1, min(16, int(commit_watermark)))
        self.watermark_value = wm
        self._scalar_watermark.fill_(wm)
        self._rebuild_stagger_template()
        if self._per_slot_watermark:
            self._watermark_buf.copy_(self._init_wm_template)

    def reset_slots(self, record_rows: torch.Tensor | Sequence[int]) -> None:
        """Zero cumulative pending counts and conv offsets and restore initial stagger for reset slots."""
        if isinstance(record_rows, torch.Tensor):
            if record_rows.numel() == 0:
                return
            recs = record_rows.to(device=self.device, dtype=torch.long)
            valid = (recs >= 0) & (recs < self.max_records)
            sink = torch.full_like(recs, self.max_records)
            safe_recs = torch.where(valid, recs, sink)
            self._pending_buf.index_fill_(0, safe_recs, 0)
            self._last_accepted_buf.index_fill_(0, safe_recs, 1)
            self._slot_page_buf.index_fill_(0, safe_recs, 0)
            if self._per_slot_watermark:
                self._watermark_buf.index_copy_(0, safe_recs, self._init_wm_template.index_select(0, safe_recs))
        else:
            rows = [int(r) for r in record_rows if 0 <= int(r) < self.max_records]
            if rows:
                idx = torch.tensor(rows, dtype=torch.long, device=self.device)
                self._pending_buf.index_fill_(0, idx, 0)
                self._last_accepted_buf.index_fill_(0, idx, 1)
                self._slot_page_buf.index_fill_(0, idx, 0)
                if self._per_slot_watermark:
                    self._watermark_buf.index_copy_(0, idx, self._init_wm_template.index_select(0, idx))

    def prepare_capture(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage fixed-address inactive (-1) record_rows & unit conv_num_accepted for capture/dummy replay."""
        bs = min(max(0, int(batch_size)), self.max_records)
        if bs > 0:
            self.step_record_rows[:bs].fill_(-1)
            self.step_conv_accepted[:bs].fill_(1)
        return self.step_record_rows[:bs], self.step_conv_accepted[:bs]

    def prepare_step(
        self,
        record_rows: torch.Tensor,
        state_indices: torch.Tensor,
        *,
        padded_batch_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage fixed-address record_rows & conv_num_accepted for live replay without host sync.

        Padded tail rows beyond ``record_rows`` are filled with ``-1`` (inactive) and ``1`` (conv offset 0).
        Any live slot whose bound state page changed automatically resets ``pending[rec] = 0`` and
        ``last_accepted[rec] = 1`` on-device.
        """
        n_live = min(int(record_rows.numel()), int(state_indices.numel()))
        out_bs = min(self.max_records, n_live if padded_batch_size is None else int(padded_batch_size))
        if out_bs <= 0:
            return self.step_record_rows[:0], self.step_conv_accepted[:0]
        self.step_record_rows[:out_bs].fill_(-1)
        self.step_conv_accepted[:out_bs].fill_(1)
        n_copy = min(n_live, out_bs)
        if n_copy > 0:
            recs_i32 = record_rows[:n_copy].to(device=self.device, dtype=torch.int32)
            pages_i32 = state_indices[:n_copy].to(device=self.device, dtype=torch.int32)
            recs = recs_i32.to(dtype=torch.long)
            valid = (recs >= 0) & (recs < self.max_records) & (pages_i32 > 0)
            sink = torch.full_like(recs, self.max_records)
            safe_recs = torch.where(valid, recs, sink)
            prev_pages = self._slot_page_buf.index_select(0, safe_recs)
            page_changed = prev_pages != pages_i32
            cur_pend = self._pending_buf.index_select(0, safe_recs)
            cur_acc = self._last_accepted_buf.index_select(0, safe_recs)
            new_pend = torch.where(page_changed, torch.zeros_like(cur_pend), cur_pend)
            new_acc = torch.where(page_changed, torch.ones_like(cur_acc), cur_acc)
            self._pending_buf.index_copy_(0, safe_recs, new_pend)
            self._last_accepted_buf.index_copy_(0, safe_recs, new_acc)
            self._slot_page_buf.index_copy_(0, safe_recs, pages_i32)
            if self._per_slot_watermark:
                cur_wm = self._watermark_buf.index_select(0, safe_recs)
                tpl_wm = self._init_wm_template.index_select(0, safe_recs)
                self._watermark_buf.index_copy_(0, safe_recs, torch.where(page_changed, tpl_wm, cur_wm))
            minus_one = torch.full_like(recs_i32, -1)
            self.step_record_rows[:n_copy].copy_(torch.where(valid, recs_i32, minus_one))
            self.step_conv_accepted[:n_copy].copy_(torch.where(valid, new_acc, torch.ones_like(new_acc)))
        return self.step_record_rows[:out_bs], self.step_conv_accepted[:out_bs]

    def advance(
        self,
        record_rows: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor | None = None,
        *,
        query_start_loc: torch.Tensor | None = None,
        request_indices: torch.Tensor | None = None,
        max_step_window: int | None = None,
        watermark: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Update cumulative pending counts and conv offsets after rejection sampling without host sync.

        Requests that met or exceeded ``watermark`` in the just-completed Verify step already folded
        their historical records into ``checkpoint`` and wrote new records at ``[0:L)``, so their
        next pending count resets to ``accepted``; lazy requests accumulate ``prev_pending + accepted``.
        """
        acc_source = num_accepted_tokens
        if request_indices is not None:
            req_idx = request_indices.to(device=acc_source.device, dtype=torch.long)
            acc_source = acc_source.index_select(0, req_idx)
        batch = min(int(record_rows.numel()), int(acc_source.numel()))
        if state_indices is not None:
            batch = min(batch, int(state_indices.numel()))
        if query_start_loc is not None:
            batch = min(batch, max(0, int(query_start_loc.numel()) - 1))
        if batch <= 0:
            return self.pending
        recs = record_rows[:batch].to(device=self.device, dtype=torch.long)
        acc = acc_source[:batch].to(device=self.device, dtype=torch.int32)
        valid = (recs >= 0) & (recs < self.max_records)
        if state_indices is not None:
            pages = state_indices[:batch].to(device=self.device, dtype=torch.int32)
            valid = valid & (pages > 0)
        else:
            pages = None
        if query_start_loc is not None:
            q_starts = query_start_loc[: batch + 1].to(device=self.device, dtype=torch.int32)
            q_lens = q_starts[1:] - q_starts[:-1]
            valid = valid & (q_lens > 0)
            acc = torch.minimum(torch.clamp(acc, min=0), q_lens)
        else:
            acc = torch.clamp(acc, min=0)
        if max_step_window is not None:
            acc = torch.clamp(acc, max=int(max_step_window))
        valid = valid & (acc > 0)
        sink = torch.full_like(recs, self.max_records)
        safe_recs = torch.where(valid, recs, sink)
        prev = self._pending_buf.index_select(0, safe_recs)
        if watermark is not None:
            flushed = prev >= watermark
        elif self._per_slot_watermark:
            slot_wm = self._watermark_buf.index_select(0, safe_recs)
            flushed = prev >= slot_wm
            upgraded_wm = torch.where(flushed, torch.full_like(slot_wm, self.watermark_value), slot_wm)
            self._watermark_buf.index_copy_(0, safe_recs, upgraded_wm)
        else:
            flushed = prev >= self._scalar_watermark
        base = torch.where(flushed, torch.zeros_like(prev), prev)
        updated = base + acc
        clamped_acc = torch.clamp(acc, min=1)
        self._pending_buf.index_copy_(0, safe_recs, updated)
        self._last_accepted_buf.index_copy_(0, safe_recs, clamped_acc)
        if pages is not None:
            self._slot_page_buf.index_copy_(0, safe_recs, pages)
        self._has_unflushed = True
        return self.pending

    def flush_all(
        self,
        layers: Sequence[Any],
        state_indices: torch.Tensor,
        record_rows: torch.Tensor,
        *,
        live_slots: set[int] | None = None,
    ) -> int:
        """Flush un-committed lazy records and conv offsets across all group KDA layers with one host sync."""
        batch = min(int(state_indices.numel()), int(record_rows.numel()))
        if batch <= 0 or not layers:
            return 0
        pages_cpu = state_indices[:batch].detach().to("cpu").tolist()
        recs_cpu = record_rows[:batch].detach().to("cpu").tolist()
        pend_cpu = self.pending.detach().to("cpu").tolist()
        acc_cpu = self.last_accepted.detach().to("cpu").tolist()
        plan: list[tuple[int, int, int, int]] = []
        clear_recs: list[int] = []
        for page, raw_rec in zip(pages_cpu, recs_cpu):
            rec = int(raw_rec)
            pg = int(page)
            if not (0 <= rec < self.max_records):
                continue
            plen = int(pend_cpu[rec])
            acc_val = int(acc_cpu[rec])
            if live_slots is not None and rec not in live_slots:
                if plen > 0 or acc_val > 1:
                    clear_recs.append(rec)
                continue
            if pg <= 0:
                continue
            if plen > 0 or acc_val > 1:
                plan.append((pg, rec, plen, acc_val))
                clear_recs.append(rec)

        flushed = 0
        if plan:
            for layer in layers:
                records = getattr(layer, "recoverssm_records", None)
                kv_cache = getattr(layer, "kv_cache", None)
                if records is None or not isinstance(kv_cache, (tuple, list)) or len(kv_cache) < 2:
                    continue
                flushed = _apply_lazy_flush_plan(
                    kv_cache[1],
                    records.correction,
                    records.decay_cache,
                    records.normalized_key_cache,
                    plan,
                    conv_state=kv_cache[0],
                    channel_first=bool(getattr(layer, "_conv_state_dim_first", False)),
                )
        if clear_recs:
            idx = torch.tensor(clear_recs, dtype=torch.long, device=self.device)
            self._pending_buf.index_fill_(0, idx, 0)
            self._last_accepted_buf.index_fill_(0, idx, 1)
            if self._per_slot_watermark:
                self._watermark_buf.index_copy_(0, idx, self._init_wm_template.index_select(0, idx))
            if live_slots is not None:
                dead = [r for r in clear_recs if r not in live_slots]
                if dead:
                    self._slot_page_buf.index_fill_(0, torch.tensor(dead, dtype=torch.long, device=self.device), 0)
        return flushed

    def flush_active(
        self,
        layers: Sequence[Any],
        *,
        live_slots: set[int] | None = None,
    ) -> int:
        """Flush every live slot with un-committed lazy records/conv offsets across this group's layers."""
        if not self._has_unflushed:
            return 0
        all_recs = torch.arange(self.max_records, dtype=torch.int32, device=self.device)
        flushed = self.flush_all(layers, self.slot_page, all_recs, live_slots=live_slots)
        self._pending_buf.zero_()
        self._last_accepted_buf.fill_(1)
        if self._per_slot_watermark:
            self._watermark_buf.copy_(self._init_wm_template)
        if live_slots is not None:
            dead = [r for r in range(self.max_records) if r not in live_slots]
            if dead:
                self._slot_page_buf.index_fill_(0, torch.tensor(dead, dtype=torch.long, device=self.device), 0)
        self._has_unflushed = False
        return flushed


def _to_nd(weight: torch.Tensor) -> torch.Tensor:
    """Convert NZ NPU weights back to physical row-major ND without discarding FP8 bits."""
    if weight.device.type != "npu":
        return weight
    try:
        import torch_npu
    except ImportError:
        return weight
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    fmt_cast = getattr(torch_npu, "npu_format_cast", None)
    if not callable(get_fmt) or not callable(fmt_cast):
        return weight
    # ACL_FORMAT_ND (2) and NCHW (0) are already physical row-major.
    if int(get_fmt(weight)) in (0, 2):
        return weight
    opts: dict[str, Any] = {"customize_dtype": torch.float8_e4m3fn} if weight.element_size() == 1 else {}
    return fmt_cast(weight, 2, **opts)


def _get_or_create_comm_ctx(comm_ctx_cls: Any, rank: int, world_size: int, device_id: int) -> Any:
    """Share one symmetric SHMEM workspace across all KDA layers on this rank."""
    key = (int(rank), int(world_size), int(device_id))
    with _COMM_CTX_LOCK:
        ctx = _SHARED_COMM_CTX.get(key)
        if ctx is None:
            ctx = comm_ctx_cls(rank=rank, world_size=world_size, device_id=device_id)
            _SHARED_COMM_CTX[key] = ctx
        return ctx


def _extract_mxfp8_weight_and_scale(
    linear: Any,
    expected_n: int,
    expected_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Extract row-major uint8 MXFP8 weight [N, K], raw scale [N, K//32], and optional shared packed scale.

    Handles NZ-formatted weights, transposed [K, N] layouts, and pre-packed (K//64, N, 2) scales.
    """
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    scale = None
    for attr in ("weight_scale", "weight_scale_inv", "weight_scale_mxfp8"):
        candidate = getattr(linear, attr, None)
        if isinstance(candidate, torch.Tensor):
            scale = candidate
            break
    if scale is None:
        return None
    if weight.element_size() != 1 or scale.element_size() != 1:
        return None
    w = _to_nd(weight.detach())
    if tuple(w.shape) == (expected_k, expected_n):
        w = w.t()
    if tuple(w.shape) != (expected_n, expected_k):
        return None
    scale = scale.detach()
    packed_scale: torch.Tensor | None = None
    if tuple(scale.shape) == (expected_k // 64, expected_n, 2):
        # Layer already owns the exact hardware RowMajorMxScaleB layout; share it when N is unpadded.
        packed_scale = scale.contiguous().view(torch.uint8)
        raw_scale = packed_scale.transpose(0, 1).reshape(expected_n, expected_k // 32).contiguous()
    elif tuple(scale.shape) == (expected_n, expected_k // 32):
        raw_scale = scale.view(torch.uint8).contiguous()
    elif tuple(scale.shape) == (expected_n, expected_k // 64, 2):
        raw_scale = scale.view(torch.uint8).reshape(expected_n, expected_k // 32).contiguous()
    else:
        return None
    return w.contiguous().view(torch.uint8), raw_scale, packed_scale


def _extract_bf16_linear_weight(linear: Any, expected_n: int, expected_k: int) -> torch.Tensor | None:
    """Extract contiguous BF16 [N, K] weight from f_b_proj / g_b_proj (handling NZ and transposed ND)."""
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
        return None
    w = _to_nd(weight.detach())
    if tuple(w.shape) == (expected_k, expected_n):
        w = w.t()
    if tuple(w.shape) != (expected_n, expected_k):
        return None
    return w.contiguous()


def _pack_projection(
    pack_fn: Any,
    linear: Any,
    expected_n: int,
    expected_k: int,
    *,
    padded_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    extracted = _extract_mxfp8_weight_and_scale(linear, expected_n, expected_k)
    if extracted is None:
        return None
    w_u8, raw_s_u8, packed_s_u8 = extracted
    w_nz, s_packed = pack_fn(w_u8, raw_s_u8)
    target_n = expected_n if padded_n is None else padded_n
    if packed_s_u8 is not None and tuple(s_packed.shape) == tuple(packed_s_u8.shape) and target_n == expected_n:
        return w_nz, packed_s_u8
    return w_nz, s_packed


def _op_accepts_commit_watermark(op: Any) -> bool:
    if bool(getattr(op, "supports_commit_watermark", False)):
        return True
    try:
        sig = inspect.signature(op)
    except (TypeError, ValueError):
        return False
    return "commit_watermark" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _op_supports_per_slot_watermark(op: Any) -> bool:
    return bool(getattr(op, "supports_per_slot_watermark", False))


def _op_supported_checkpoint_dtypes(op: Any) -> tuple[torch.dtype, ...]:
    dtypes = getattr(op, "supported_checkpoint_dtypes", None)
    if dtypes:
        return tuple(dtypes)
    return (torch.float32,)


def _resolve_layer_checkpoint_dtype(layer: Any) -> torch.dtype:
    kv_cache = getattr(layer, "kv_cache", None)
    if isinstance(kv_cache, (tuple, list)) and len(kv_cache) >= 2 and isinstance(kv_cache[1], torch.Tensor):
        return kv_cache[1].dtype
    get_state_dtype = getattr(layer, "get_state_dtype", None)
    if callable(get_state_dtype):
        try:
            dtypes = get_state_dtype()
            if isinstance(dtypes, (tuple, list)) and len(dtypes) >= 2 and isinstance(dtypes[1], torch.dtype):
                return dtypes[1]
        except Exception:
            pass
    return torch.float32


def _warmup_runner(
    runner: Any,
    comm_ctx: Any,
    *,
    channel_first: bool,
    checkpoint_dtype: torch.dtype = torch.float32,
    max_step_window: int | None = None,
) -> None:
    warmup_fn = getattr(runner, "warmup", None)
    if not callable(warmup_fn):
        return
    accepts_ckpt_dtype = False
    accepts_max_step = False
    try:
        sig = inspect.signature(warmup_fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        accepts_ckpt_dtype = "checkpoint_dtype" in sig.parameters or has_varkw
        accepts_max_step = "max_step_window" in sig.parameters or has_varkw
    except (TypeError, ValueError):
        accepts_ckpt_dtype = False
        accepts_max_step = False
    if accepts_ckpt_dtype:
        kwargs: dict[str, Any] = {"channel_first": channel_first, "checkpoint_dtype": checkpoint_dtype}
        if accepts_max_step and max_step_window is not None:
            kwargs["max_step_window"] = int(max_step_window)
        warmup_fn(comm_ctx, **kwargs)
    elif checkpoint_dtype == torch.float32:
        warmup_fn(comm_ctx, channel_first=channel_first)
    else:
        logger.warning_once(
            "flashinfer.glm.megakdn runner.warmup does not accept checkpoint_dtype=%s; "
            "skipping BF16 warmup and falling back if unsupported.",
            checkpoint_dtype,
        )


def _resolve_verify_metadata(attn_metadata: Any) -> tuple[Any, bool]:
    """Return (verify_meta, is_kda_verify_obj) supporting both GLM-CSA kda_verify and GDNAttentionMetadata."""
    kda_verify = getattr(attn_metadata, "kda_verify", None)
    if kda_verify is not None:
        return kda_verify, True
    if hasattr(attn_metadata, "cache_indices") and hasattr(attn_metadata, "query_start_loc"):
        return attn_metadata, True
    return attn_metadata, False


def _resolve_configured_watermark(layer: Any) -> int:
    layer_wm = getattr(layer, "_kda_commit_watermark", None)
    if layer_wm is not None:
        return max(1, min(16, int(layer_wm)))
    try:
        cfg = get_ascend_config()
        val = getattr(cfg, "megakdn_commit_watermark", _DEFAULT_COMMIT_WATERMARK)
        return max(1, min(16, int(val)))
    except Exception:
        return _DEFAULT_COMMIT_WATERMARK


def _bootstrap_megakdn_shmem(group: Any, rank: int, world_size: int) -> bool:
    """Initialize TP8 UDMA SHMEM via N26-isolated ``glm_kda_shmem`` or standard ``cann-shmem`` (``shmem``)."""
    global _OWNED_STANDARD_SHMEM
    try:
        import glm_kda_shmem as iso_shm

        if callable(getattr(iso_shm, "init", None)):
            iso_shm.init(rank, lambda uid: group.broadcast_object(uid, src=0))
        return True
    except ImportError:
        pass

    try:
        import shmem as std_shm
    except ImportError:
        # Caller or mocked unit-test op may supply its own comm_context_cls without shmem installed.
        return True

    if callable(getattr(std_shm, "init", None)):
        std_shm.init(rank, lambda uid: group.broadcast_object(uid, src=0))
        return True

    npu_ready = hasattr(torch, "npu") and torch.npu.is_available()
    if not npu_ready and getattr(std_shm, "__file__", None) is not None:
        # Pure-CPU unit test on a host where native cann-shmem is installed; skip NPU UDMA init.
        return True

    status_fn = getattr(std_shm, "aclshmemx_init_status", None)
    status_cls = getattr(std_shm, "InitStatus", None)
    if callable(status_fn) and status_cls is not None:
        cur_status = status_fn()
        if cur_status in (
            getattr(status_cls, "INITIALIZED", None),
            getattr(status_cls, "SHM_CREATED", None),
        ):
            return True

    required_attrs = (
        "aclshmem_get_unique_id",
        "InitAttr",
        "UniqueId",
        "aclshmemx_set_attr_uniqueid_args",
        "aclshmemx_set_qp_num",
        "OpEngineType",
        "ConfigState",
        "aclshmemx_init_attr",
        "InitMode",
    )
    if not all(hasattr(std_shm, a) for a in required_attrs):
        return True

    set_tls = getattr(std_shm, "set_conf_store_tls", None)
    if callable(set_tls):
        set_tls(False, "")
    raw_uid = bytes(std_shm.aclshmem_get_unique_id()) if rank == 0 else b""
    uid_bytes = bytes(group.broadcast_object(raw_uid, src=0))
    attr = std_shm.InitAttr()
    uobj = std_shm.UniqueId.from_bytes(uid_bytes)
    rc_args = std_shm.aclshmemx_set_attr_uniqueid_args(rank, world_size, 512 << 20, uobj, attr)
    rc_qp = std_shm.aclshmemx_set_qp_num(std_shm.OpEngineType.UDMA, 1)
    attr.runtime_config.udma_shared_jetty = std_shm.ConfigState.DISABLED
    attr.option_attr.data_op_engine_type = std_shm.OpEngineType.UDMA
    rc_init = std_shm.aclshmemx_init_attr(std_shm.InitMode.UNIQUEID, attr)
    if rc_args != 0 or rc_qp != 0 or rc_init != 0:
        logger.warning_once(
            "Failed to initialize standard cann-shmem UDMA context for megakdn "
            "(rc_args=%s, rc_qp=%s, rc_init=%s); falling back to standard KDA path.",
            rc_args,
            rc_qp,
            rc_init,
        )
        return False
    _OWNED_STANDARD_SHMEM = True
    return True


def initialize_prepared(model: torch.nn.Module) -> Any | None:
    """Initialize shared TP8 SHMEM workspace, warm up kernels, and bind all eligible KDA layers.

    Must be invoked after weight loading / quant postprocessing (and N26 init, if enabled) and
    before any ACLGraph capture.
    """
    layers = [m for m in model.modules() if getattr(m, "_use_megakdn", False)]
    if not layers:
        return None

    try:
        from flashinfer.glm import megakdn as mega_op
    except Exception as exc:
        logger.warning_once(
            "enable_megakdn requested but flashinfer.glm.megakdn "
            "is unavailable (%s); falling back to standard KDA path.",
            exc,
        )
        return None

    layer0 = layers[0]
    proj_tp = getattr(layer0, "projection_tp", None)
    if proj_tp is None or proj_tp.group is None or proj_tp.size != _EXPECTED_WORLD_SIZE:
        return None
    group = proj_tp.group
    rank = int(group.rank_in_group)
    device_id = int(torch.npu.current_device()) if hasattr(torch, "npu") and torch.npu.is_available() else 0

    comm_ctx_cls = getattr(mega_op, "comm_context_cls", None)
    if comm_ctx_cls is None:
        return None
    try:
        if not _bootstrap_megakdn_shmem(group, rank, int(proj_tp.size)):
            return None
        ctx = _get_or_create_comm_ctx(comm_ctx_cls, rank, proj_tp.size, device_id)
    except Exception as exc:
        logger.warning_once(
            "Failed to initialize SHMEM MegaKdnCommContext in initialize_prepared (%s); "
            "falling back to standard KDA path.",
            exc,
        )
        return None

    runner_fn = getattr(mega_op, "get_runner", None)
    if callable(runner_fn):
        runner = runner_fn()
        supported_ckpt = _op_supported_checkpoint_dtypes(mega_op)
        warmup_specs = {
            (
                bool(getattr(m, "_conv_state_dim_first", False)),
                _resolve_layer_checkpoint_dtype(m),
                int(getattr(m, "num_spec", 5)) + 1,
            )
            for m in layers
        }
        for layout, ckpt_dtype, max_sw in warmup_specs:
            if ckpt_dtype in supported_ckpt:
                _warmup_runner(
                    runner,
                    ctx,
                    channel_first=layout,
                    checkpoint_dtype=ckpt_dtype,
                    max_step_window=max_sw,
                )

    bound = 0
    eff_wm = 1
    for m in layers:
        if getattr(m, "projection_tp", None) is None or m.projection_tp.group is not group:
            raise RuntimeError("MegaKDN requires a common QKV TP8 group across all eligible layers")
        binding = MegaKdnBinding.prepare(m, comm_ctx=ctx, warmup=False)
        if binding is not None:
            m._megakdn = binding
            eff_wm = binding.effective_commit_watermark
            bound += 1

    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    if callable(getattr(group, "barrier", None)):
        group.barrier()
    logger.info(
        "MEGAKDN_READY rank=%d layers=%d/%d FP32-replay CEIL P0-prefetch watermark=%d",
        rank,
        bound,
        len(layers),
        eff_wm,
    )
    return ctx


def shutdown_prepared(comm_ctx: Any | None) -> None:
    """Release shared MegaKDN SHMEM workspace cleanly before tearing down N26/process groups."""
    global _OWNED_STANDARD_SHMEM
    if comm_ctx is None:
        return
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    if callable(getattr(comm_ctx, "free", None)):
        comm_ctx.free()
    with _COMM_CTX_LOCK:
        stale_keys = [k for k, v in _SHARED_COMM_CTX.items() if v is comm_ctx]
        for k in stale_keys:
            _SHARED_COMM_CTX.pop(k, None)
    try:
        import glm_kda_shmem as shm

        if callable(getattr(shm, "close", None)):
            shm.close()
        return
    except ImportError:
        pass
    if _OWNED_STANDARD_SHMEM:
        _OWNED_STANDARD_SHMEM = False
        try:
            import shmem as std_shm

            if callable(getattr(std_shm, "aclshmem_finalize", None)):
                std_shm.aclshmem_finalize()
        except ImportError:
            pass


class MegaKdnBinding:
    """Per-layer binding for ``flashinfer.glm.megakdn`` on Ascend 950."""

    def __init__(
        self,
        *,
        op: Any,
        comm_ctx: Any,
        w_in_nz: torch.Tensor,
        s_in: torch.Tensor,
        w_fb: torch.Tensor,
        w_gb: torch.Tensor,
        w_o_nz: torch.Tensor,
        s_o: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        channel_first: bool,
        effective_commit_watermark: int = 1,
    ) -> None:
        self.op = op
        self.comm_ctx = comm_ctx
        self.w_in_nz = w_in_nz
        self.s_in = s_in
        self.w_fb = w_fb
        self.w_gb = w_gb
        self.w_o_nz = w_o_nz
        self.s_o = s_o
        self.a_log = a_log
        self.dt_bias = dt_bias
        self.norm_weight = norm_weight
        self.norm_eps = float(norm_eps)
        self.channel_first = channel_first
        self.effective_commit_watermark = int(effective_commit_watermark)
        self._pass_commit_watermark = _op_accepts_commit_watermark(op)
        self.supports_per_slot_watermark = _op_supports_per_slot_watermark(op)
        self._supported_checkpoint_dtypes = _op_supported_checkpoint_dtypes(op)
        device = w_fb.device
        self.commit_watermark = torch.tensor(
            [self.effective_commit_watermark], dtype=torch.int32, device=device
        )
        # Pre-allocated static fallback buffers for eager RecoverSSM steps (pending == 0).
        self._eager_record_rows = torch.arange(_MAX_BATCH, dtype=torch.int32, device=device)
        self._eager_pending = torch.zeros(_MAX_BATCH, dtype=torch.int32, device=device)
        self._captured_shapes: set[tuple[int, int]] = set()

    def has_captured_shape(self, batch: int, capacity: int) -> bool:
        """Return True if ``(batch, capacity)`` was captured into an ACLGraph via ``MegaKdnBinding.run``."""
        return (int(batch), int(capacity)) in self._captured_shapes

    @classmethod
    def prepare(
        cls,
        layer: Glm5NextLinearAttention,
        *,
        comm_ctx: Any | None = None,
        warmup: bool = True,
        commit_watermark: int | None = None,
    ) -> MegaKdnBinding | None:
        """Bind flashinfer.glm.megakdn and pack 4880-aligned MXFP8 weights once after loading."""
        projection_tp = getattr(layer, "projection_tp", None)
        if projection_tp is None or projection_tp.group is None or projection_tp.size != _EXPECTED_WORLD_SIZE:
            return None
        try:
            from flashinfer.glm import megakdn as mega_op
        except Exception as exc:
            logger.warning_once(
                "enable_megakdn requested but flashinfer.glm.megakdn "
                "is unavailable (%s); falling back to standard KDA path.",
                exc,
            )
            return None

        base_pack_fn = getattr(mega_op, "pack_mxfp8_weight_nz", None)
        in_pack_fn = getattr(mega_op, "prepare_in_proj_weights", None) or base_pack_fn
        o_pack_fn = getattr(mega_op, "prepare_o_proj_weights", None) or base_pack_fn
        comm_ctx_cls = getattr(mega_op, "comm_context_cls", None)
        if in_pack_fn is None or o_pack_fn is None or comm_ctx_cls is None:
            logger.warning_once(
                "flashinfer.glm.megakdn missing weight packers or comm_context_cls; "
                "falling back to standard KDA path."
            )
            return None

        uses_aligned_in = getattr(mega_op, "prepare_in_proj_weights", None) is not None
        in_packed = _pack_projection(
            in_pack_fn,
            layer.in_proj_qkvbfg_a,
            _EXPECTED_IN_PROJ_N,
            _EXPECTED_HIDDEN,
            padded_n=_ALIGNED_IN_PROJ_N if uses_aligned_in else _EXPECTED_IN_PROJ_N,
        )
        o_packed = _pack_projection(
            o_pack_fn,
            layer.o_proj,
            _EXPECTED_HIDDEN,
            _EXPECTED_HEADS * _EXPECTED_HEAD_DIM,
        )
        w_fb = _extract_bf16_linear_weight(layer.f_b_proj, _EXPECTED_HEADS * _EXPECTED_HEAD_DIM, _EXPECTED_HEAD_DIM)
        w_gb = _extract_bf16_linear_weight(layer.g_b_proj, _EXPECTED_HEADS * _EXPECTED_HEAD_DIM, _EXPECTED_HEAD_DIM)
        if in_packed is None or o_packed is None or w_fb is None or w_gb is None:
            logger.warning_once(
                "enable_megakdn requires MXFP8 in_proj/o_proj [4876,7168]/[7168,12288] "
                "and BF16 f_b_proj/g_b_proj [12288,128]; falling back to standard KDA path."
            )
            return None

        records = getattr(layer, "recoverssm_records", None)
        if records is None or any(
            getattr(records, attr, None) is None or getattr(records, attr).dtype != torch.float32
            for attr in ("correction", "decay_cache", "normalized_key_cache")
        ):
            logger.warning_once(
                "enable_megakdn requires FP32 correction/decay_cache/normalized_key_cache; "
                "falling back to standard KDA path."
            )
            return None

        ckpt_dtype = _resolve_layer_checkpoint_dtype(layer)
        max_rw = _max_record_window_for_dtype(ckpt_dtype)
        max_sw = _max_step_window_for_dtype(ckpt_dtype)
        max_fold = _max_fold_len_for_dtype(ckpt_dtype)
        record_window = int(records.correction.shape[2])
        if not (1 <= record_window <= max_rw):
            logger.warning_once(
                "enable_megakdn requires record window in [1, %d], got %d; "
                "falling back to standard KDA path.",
                max_rw,
                record_window,
            )
            return None

        step_window = int(getattr(layer, "num_spec", min(record_window, max_sw) - 1)) + 1
        configured_wm = _resolve_configured_watermark(layer) if commit_watermark is None else int(commit_watermark)
        if not _op_accepts_commit_watermark(mega_op):
            effective_wm = 1
        else:
            effective_wm = clamp_watermark(
                step_window - 1, configured_wm, record_window=record_window, checkpoint_dtype=ckpt_dtype
            )
        if configured_wm > effective_wm:
            logger.warning_once(
                "Clamping megakdn_commit_watermark from %d to safe ceiling %d "
                "(step_window=%d, record_window=%d, max_fold_len=%d).",
                configured_wm,
                effective_wm,
                step_window,
                record_window,
                max_fold,
            )

        w_in_nz, s_in = in_packed
        w_o_nz, s_o = o_packed
        device = w_fb.device
        device_id = device.index if device.index is not None else 0
        rank = int(projection_tp.group.rank_in_group)
        try:
            if comm_ctx is None:
                comm_ctx = _get_or_create_comm_ctx(comm_ctx_cls, rank, projection_tp.size, device_id)
            if warmup:
                runner_fn = getattr(mega_op, "get_runner", None)
                if callable(runner_fn):
                    if ckpt_dtype in _op_supported_checkpoint_dtypes(mega_op):
                        _warmup_runner(
                            runner_fn(),
                            comm_ctx,
                            channel_first=bool(getattr(layer, "_conv_state_dim_first", False)),
                            checkpoint_dtype=ckpt_dtype,
                            max_step_window=step_window,
                        )
        except Exception as exc:
            logger.warning_once(
                "Failed to initialize SHMEM MegaKdnCommContext for megakdn (%s); "
                "falling back to standard KDA path.",
                exc,
            )
            return None

        # Detach leaf nn.Parameters before DLPack export (views keep requires_grad even under inference_mode).
        a_log = layer.A_log.detach().reshape(-1).to(torch.float32).contiguous()
        dt_bias = layer.dt_bias.detach().reshape(-1).to(torch.float32).contiguous()
        norm_weight = layer.o_norm.weight.detach().to(torch.float32).contiguous()
        return cls(
            op=mega_op,
            comm_ctx=comm_ctx,
            w_in_nz=w_in_nz,
            s_in=s_in,
            w_fb=w_fb,
            w_gb=w_gb,
            w_o_nz=w_o_nz,
            s_o=s_o,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            norm_eps=float(getattr(layer.o_norm, "eps", 1e-6)),
            channel_first=bool(getattr(layer, "_conv_state_dim_first", False)),
            effective_commit_watermark=effective_wm,
        )

    @staticmethod
    def _effective_capacity(layer: Any, hidden_states: torch.Tensor) -> int:
        proj_tp = getattr(layer, "projection_tp", None)
        input_cap_fn = getattr(proj_tp, "input_capacity", None)
        if callable(input_cap_fn):
            return int(input_cap_fn(hidden_states.size(0)))
        local_tokens = int(hidden_states.shape[0])
        dp_tokens = _EXTRA_CTX.max_tokens_across_dp
        return max(local_tokens, int(dp_tokens)) if dp_tokens is not None else local_tokens

    def maybe_flush_before_fallback(
        self,
        layer: Glm5NextLinearAttention,
        attn_metadata: Any,
    ) -> int:
        """Fold any accumulated multi-step lazy records and conv offsets before standard KDA fallback."""
        if attn_metadata is None or self.effective_commit_watermark < 1:
            return 0
        if getattr(attn_metadata, "_megakdn_deferred_commit", False):
            attn_metadata._megakdn_deferred_commit = False
        tracker = getattr(attn_metadata, "_megakdn_tracker", None)
        group_layers = getattr(attn_metadata, "_megakdn_group_layers", None)
        target_layers: Sequence[Any] = group_layers if group_layers else (layer,)
        if tracker is not None:
            return tracker.flush_active(target_layers)
        md, is_kda_verify = _resolve_verify_metadata(attn_metadata)
        pending = getattr(md, "pending", None)
        record_rows = getattr(md, "record_rows", None)
        if pending is None or record_rows is None:
            return 0
        if is_kda_verify:
            state_indices = getattr(md, "cache_indices", None)
        else:
            spec_pages = getattr(md, "spec_state_indices_tensor", None)
            num_spec_decodes = int(getattr(md, "num_spec_decodes", 0) or 0)
            if spec_pages is None or num_spec_decodes <= 0:
                return 0
            state_indices = spec_pages[:num_spec_decodes, 0] if spec_pages.ndim == 2 else spec_pages[:num_spec_decodes]
        if state_indices is None or state_indices.numel() == 0:
            return 0
        step_window = int(getattr(layer, "num_spec", 5)) + 1
        # Standard deferred TileLang fallback only supports single-step pending <= step_window;
        # upstream eager fallback requires pending == 0. Flush when caller requests flush or accumulated > step_window.
        clear_on_flush = bool(getattr(md, "flush_lazy_on_fallback", not is_kda_verify))
        min_pend = 1 if clear_on_flush else (step_window + 1)
        last_accepted = getattr(md, "last_accepted", None)
        flushed = 0
        n_layers = len(target_layers)
        for idx, target in enumerate(target_layers):
            records = getattr(target, "recoverssm_records", None)
            kv_cache = getattr(target, "kv_cache", None)
            if records is None or not isinstance(kv_cache, (tuple, list)) or len(kv_cache) < 2:
                continue
            flushed = flush_lazy_records(
                kv_cache[1],
                records.correction,
                records.decay_cache,
                records.normalized_key_cache,
                state_indices,
                record_rows,
                pending,
                min_pending=min_pend,
                clear_pending=(clear_on_flush and idx == n_layers - 1),
                conv_state=kv_cache[0],
                last_accepted=last_accepted,
                channel_first=bool(getattr(target, "_conv_state_dim_first", False)),
            )
        return flushed

    def can_run(
        self,
        layer: Glm5NextLinearAttention,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
    ) -> bool:
        """Check whether the current forward step satisfies the mega-operator ABI contract."""
        # Only capture uniform speculative steps to guarantee every DP rank enters the same collective path.
        if not bool(getattr(_EXTRA_CTX, "capturing", False)):
            return False
        if attn_metadata is None or hidden_states.ndim != 2:
            return False
        if hidden_states.dtype != torch.bfloat16 or hidden_states.shape[1] != _EXPECTED_HIDDEN:
            return False
        if not hidden_states.is_contiguous():
            return False
        capacity = self._effective_capacity(layer, hidden_states)
        if not (1 <= capacity <= _MAX_CAPACITY_BF16):
            return False

        md, is_kda_verify = _resolve_verify_metadata(attn_metadata)
        if is_kda_verify:
            if getattr(md, "pending", None) is None or getattr(md, "record_rows", None) is None:
                return False
            spec_pages = getattr(md, "cache_indices", None)
            spec_starts = getattr(md, "query_start_loc", None)
            accepted = getattr(md, "num_accepted_tokens", None)
            if spec_pages is None or spec_starts is None or accepted is None:
                return False
            num_spec_decodes = int(spec_pages.numel())
            if not (1 <= num_spec_decodes <= _MAX_BATCH):
                return False
            if spec_starts.numel() != num_spec_decodes + 1 or accepted.numel() != num_spec_decodes:
                return False
            if spec_starts.dtype != torch.int32 or spec_pages.dtype != torch.int32 or accepted.dtype != torch.int32:
                return False
        else:
            # Upstream GDNAttentionMetadata: pure speculative-decode verify step only.
            num_spec_decodes = int(getattr(md, "num_spec_decodes", 0) or 0)
            num_prefills = int(getattr(md, "num_prefills", 0) or 0)
            num_decodes = int(getattr(md, "num_decodes", 0) or 0)
            if num_spec_decodes <= 0 or num_prefills > 0 or num_decodes > 0:
                return False
            non_spec_token_indx = getattr(md, "non_spec_token_indx", None)
            if non_spec_token_indx is not None and non_spec_token_indx.numel() > 0:
                return False
            if not (1 <= num_spec_decodes <= _MAX_BATCH):
                return False
            spec_starts = getattr(md, "spec_query_start_loc", None)
            spec_pages = getattr(md, "spec_state_indices_tensor", None)
            spec_meta = getattr(md, "spec_decode_metadata", None)
            conv_meta = getattr(spec_meta, "spec_causal_conv1d", None) if spec_meta is not None else None
            accepted = (
                getattr(conv_meta, "num_accepted_tokens", None)
                if conv_meta is not None
                else getattr(md, "num_accepted_tokens", None)
            )
            if spec_starts is None or spec_pages is None or accepted is None:
                return False
            if spec_starts.dtype != torch.int32 or spec_pages.dtype != torch.int32 or accepted.dtype != torch.int32:
                return False
            if spec_pages.ndim < 1 or spec_pages.shape[0] < num_spec_decodes:
                return False
            record_rows = getattr(md, "record_rows", None)
            pending = getattr(md, "pending", None)
            if (record_rows is None) != (pending is None):
                return False

        md_wm = getattr(md, "commit_watermark", None)
        if md_wm is not None:
            if (
                not isinstance(md_wm, torch.Tensor)
                or md_wm.dtype != torch.int32
                or md_wm.ndim != 1
                or md_wm.numel() < 1
            ):
                return False
            if md_wm.numel() > 1 and not self.supports_per_slot_watermark:
                return False

        records = getattr(layer, "recoverssm_records", None)
        if records is None:
            return False
        for attr in ("correction", "key_gate", "decay_cache", "normalized_key_cache"):
            if getattr(records, attr, None) is None:
                return False
        conv_state, recurrent_state = layer.kv_cache
        if conv_state.dtype != torch.bfloat16 or recurrent_state.dtype not in self._supported_checkpoint_dtypes:
            return False
        ckpt_dt = recurrent_state.dtype
        max_cap = _max_capacity_for_dtype(ckpt_dt)
        ctx_cap = getattr(self.comm_ctx, "max_capacity", None)
        if isinstance(ctx_cap, int) and ctx_cap > 0:
            max_cap = min(max_cap, ctx_cap)
        if not (1 <= capacity <= max_cap):
            return False
        max_sw = _max_step_window_for_dtype(ckpt_dt)
        max_rw = _max_record_window_for_dtype(ckpt_dt)
        record_window = int(records.correction.shape[2])
        step_window = int(getattr(layer, "num_spec", min(record_window, max_sw) - 1)) + 1
        if not (1 <= step_window <= max_sw) or not (step_window <= record_window <= max_rw):
            return False
        if records.correction.dtype != torch.float32 or records.key_gate.dtype != torch.bfloat16:
            return False
        if records.decay_cache.dtype != torch.float32 or records.normalized_key_cache.dtype != torch.float32:
            return False
        if recurrent_state.ndim != 4 or tuple(recurrent_state.shape[1:]) != (
            _EXPECTED_HEADS,
            _EXPECTED_HEAD_DIM,
            _EXPECTED_HEAD_DIM,
        ):
            return False
        if layer._merged_conv_weight is None or tuple(layer._merged_conv_weight.shape) != (
            4,
            3 * _EXPECTED_HEADS * _EXPECTED_HEAD_DIM,
        ):
            return False
        return True

    def run(
        self,
        layer: Glm5NextLinearAttention,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        output_buffer: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Execute single-launch 8-rank fused KDA AG + Verify + o_proj."""
        local_num_tokens = int(hidden_states.shape[0])
        capacity = self._effective_capacity(layer, hidden_states)
        padded_hidden = (
            F.pad(hidden_states, (0, 0, 0, capacity - local_num_tokens))
            if capacity > local_num_tokens
            else hidden_states
        )

        md, is_kda_verify = _resolve_verify_metadata(attn_metadata)
        if is_kda_verify:
            state_indices = md.cache_indices
            num_spec_decodes = int(state_indices.numel())
            query_start_loc = md.query_start_loc
            conv_num_accepted = md.num_accepted_tokens
            record_rows = md.record_rows[:num_spec_decodes]
            pending = md.pending
        else:
            num_spec_decodes = int(md.num_spec_decodes)
            query_start_loc = md.spec_query_start_loc[: num_spec_decodes + 1].contiguous()
            spec_pages = md.spec_state_indices_tensor
            state_indices = spec_pages[:num_spec_decodes, 0] if spec_pages.ndim == 2 else spec_pages[:num_spec_decodes]
            spec_meta = getattr(md, "spec_decode_metadata", None)
            conv_meta = getattr(spec_meta, "spec_causal_conv1d", None) if spec_meta is not None else None
            raw_acc = (
                conv_meta.num_accepted_tokens
                if conv_meta is not None and getattr(conv_meta, "num_accepted_tokens", None) is not None
                else md.num_accepted_tokens
            )
            conv_num_accepted = raw_acc[:num_spec_decodes].contiguous()
            record_rows = getattr(md, "record_rows", None)
            pending = getattr(md, "pending", None)
            if record_rows is None:
                record_rows = self._eager_record_rows[:num_spec_decodes]
                pending = self._eager_pending[:num_spec_decodes]
            else:
                record_rows = record_rows[:num_spec_decodes]

        wm_tensor = getattr(md, "commit_watermark", None)
        if wm_tensor is None:
            wm_tensor = self.commit_watermark

        logger.info_once(
            "MEGAKDN_CAPTURE rows=%d batch=%d watermark=%d",
            padded_hidden.shape[0],
            num_spec_decodes,
            self.effective_commit_watermark,
        )
        if bool(getattr(_EXTRA_CTX, "capturing", False)):
            self._captured_shapes.add((num_spec_decodes, int(local_num_tokens)))
            self._captured_shapes.add((num_spec_decodes, int(padded_hidden.shape[0])))

        conv_state, recurrent_state = layer.kv_cache
        if layer._conv_state_dim_first:
            conv_state = conv_state.transpose(-1, -2)

        records = layer.recoverssm_records
        assert records is not None
        assert layer._merged_conv_weight is not None

        direct_out = (
            output_buffer
            if (
                output_buffer is not None
                and output_buffer.is_contiguous()
                and tuple(output_buffer.shape) == (capacity, _EXPECTED_HIDDEN)
                and output_buffer.dtype == torch.bfloat16
            )
            else None
        )
        op_kwargs: dict[str, Any] = {
            "comm_ctx": self.comm_ctx,
            "lower_bound": float(layer.kda_lower_bound),
            "norm_eps": self.norm_eps,
            "out": direct_out,
        }
        if self._pass_commit_watermark:
            op_kwargs["commit_watermark"] = wm_tensor

        out = self.op(
            padded_hidden,
            self.w_in_nz,
            self.s_in,
            self.w_fb,
            self.w_gb,
            self.w_o_nz,
            self.s_o,
            layer._merged_conv_weight.detach(),
            conv_state,
            self.a_log,
            self.dt_bias,
            self.norm_weight,
            recurrent_state,
            query_start_loc,
            state_indices,
            conv_num_accepted,
            record_rows,
            pending,
            records.correction,
            records.key_gate,
            records.decay_cache,
            records.normalized_key_cache,
            **op_kwargs,
        )
        if direct_out is not None:
            return None
        sliced = out[:local_num_tokens] if capacity > local_num_tokens else out
        if output_buffer is None:
            return sliced
        output_buffer.copy_(sliced)
        return None

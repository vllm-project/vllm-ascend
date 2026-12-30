# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi TileLang RecoverSSM verify and its deferred-replay plan."""

# Evaluate PrimFunc annotations in factory scope so dynamic buffer extents
# remain available to TileLang; postponed annotations lose those local names.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

import torch
from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext, defer_gate_open
from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify as _fallback_verify

BETA_ALIGNMENT = 16  # BF16 MTE rows start on a 32-byte UB boundary.
HEAD_DIM = 128
PROBE_ROWS = 16
# Verify needs at least one draft plus the target token, with one Q and one K row per token.
SUPPORTED_VERIFY_WINDOWS = range(2, PROBE_ROWS // 2 + 1)
SIMT_THREADS = 128
# Only the fused replay runs its helpers with 256 threads; the stock kernel keeps the upstream count.
REPLAY_SIMT_THREADS = 256
# The checkpoint streams GM->UB->GM in FOLD_ROWS-row windows; two task slots (four buffers) rotate.
FOLD_ROWS = HEAD_DIM // 4
# A row whose pending window is shorter folds through one of these smaller bodies instead.
FOLD_SHORT_WINDOWS = (2, 4)
# Probe rows per P reload in the push; it bounds the live vector registers.
PUSH_ROWS = 3
# Largest whole-batch beta table (bf16 staging and fp32 sigmoid) kept in UB.
BETA_TABLE_BYTES = 32 * 1024

VERIFY_SLOTS = 2
VERIFY_SUBCORES = 2
VERIFY_QKV_PROJECTIONS = 3
MAX_VERIFY_HEADS = 128  # Bound the beta staging buffers for the model-specific fast path.
MAX_INDEX = torch.iinfo(torch.int32).max
VERIFY_OWNER_ATTRIBUTE = "_ascend_tilelang_kda_verify"
# The reverse map stores record slots, where 0 is valid; NULL_BLOCK_ID is 0 upstream, so it cannot mark empty.
NO_REPLAY_SLOT = -1


def _gram_strides(window_size: int) -> tuple[int, int]:
    """Row pitch of the half-Gram pair tables and of the diagonal tables."""
    pairs = window_size * (window_size - 1) // 2
    return max(32, (pairs + 7) // 8 * 8), max(8, (window_size + 7) // 8 * 8)


@dataclass(frozen=True)
class VerifyLayout:
    """Code-generation layout; checkpoint capacity is a runtime extent."""

    device: torch.device
    heads: int
    window: int
    state_row_stride: int
    cube_cores: int


@dataclass(frozen=True)
class VerifyCompileKey:
    """Only modes, strides and dtypes that change the generated program belong here."""

    packed: bool
    index_stride: int
    gate_stride: int
    bounded: bool
    record_dtype: torch.dtype
    replay: bool = False
    # The fused kernel sizes its UB tables per batch; the stock kernel is shared.
    batch: int | None = None
    # The fused kernel indexes records by slot, so the record capacity is compile-time too.
    capacity: int | None = None


class VerifyKernel(AscendTileLangJitKernel[VerifyCompileKey]):
    """Immutable compiled executors shared only within one NPU worker/layout."""

    def __init__(self, layout: VerifyLayout):
        super().__init__()
        self.layout = layout

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        # PrimFunc compilation needs descriptors only, with no device allocation.
        return {}

    def compile(self, key: VerifyCompileKey) -> None:
        if key in self._compiled_cache:
            return
        import tilelang

        layout = self.layout
        with torch.npu.device(layout.device):
            self._check_device()
            primitive = _make_kda_verify_kernel(
                window_size=layout.window,
                num_heads=layout.heads,
                state_row_stride=layout.state_row_stride,
                use_lower_bound=key.bounded,
                num_cube_cores=layout.cube_cores,
                packed_qkv=key.packed,
                index_stride=key.index_stride,
                gate_token_stride=key.gate_stride,
                fp32_records=key.record_dtype == torch.float32,
                use_replay=key.replay,
                record_capacity=key.capacity or 0,
                batch_size=key.batch,
            )
            self._compiled_cache[key] = tilelang.compile(
                primitive,
                target="ascend",
                execution_backend="tvm_ffi",
                pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
            )

    def executor(self, key: VerifyCompileKey):
        # This explicit PrimFunc path bypasses the base launch() method;
        # cached executors still belong to exactly one worker device.
        self._check_device()
        # A missing specialization must never compile while ACL is capturing.
        if key not in self._compiled_cache and torch.npu.is_current_stream_capturing():
            return None
        return self._get_or_compile(key)


class KDAParallelVerify:
    """Use worker scratch for ordered Verify launches in one execution slot.

    Probes and projections are temporary within a kernel, unlike the per-layer
    records read by Commit. WorkspaceManager separates ubatches and lanes;
    layers on the model execution stream can reuse its two scratch views.
    Fetch the persistent resource for every launch to select the current slot.
    Its storage is independent of other operators' growable worker scratch.
    """

    def __init__(self, capacity: int, heads: int, window: int, device: torch.device):
        self.capacity, self.heads, self.window = capacity, heads, window
        self.device = device
        self.cube_cores = int(torch.npu.get_device_properties(self.device).cube_core_num)
        self.kernel: VerifyKernel | None = None
        # Reserve the full worker bound before memory profiling/graph capture.
        # All head counts and request capacities can share this allocation.
        self._workspace()
        self._output_buffer()

    def _output_buffer(self) -> torch.Tensor:
        return current_workspace_manager().get_persistent_resource(
            ("ascend_kda_verify_output", self.device, self.capacity, self.heads, self.window),
            lambda: torch.empty(
                (1, self.capacity * self.window, self.heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
            ),
        )

    def output(self, value: torch.Tensor) -> torch.Tensor | None:
        """Borrow output storage until the next Verify in this execution slot.

        Kimi consumes the result on the model stream before the next layer.
        Workspace lanes and ubatches retain separate addresses for replay.
        """
        if (
            value.ndim != 4
            or value.shape[0] != 1
            or value.shape[2:] != (self.heads, HEAD_DIM)
            or not 0 < value.shape[1] <= self.capacity * self.window
            or value.device != self.device
            or value.dtype != torch.bfloat16
        ):
            return None
        return self._output_buffer()[:, : value.shape[1]]

    def _workspace(self) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (self.cube_cores * VERIFY_SUBCORES, VERIFY_SLOTS, PROBE_ROWS, HEAD_DIM)

        def allocate():
            probes = torch.empty(shape, dtype=torch.float32, device=self.device)
            return probes, torch.empty_like(probes)

        return current_workspace_manager().get_persistent_resource(
            ("ascend_kda_verify", self.device, self.cube_cores, PROBE_ROWS), allocate
        )

    def layout(self, state: torch.Tensor) -> VerifyLayout | None:
        if (
            state.device != self.device
            or state.dtype != torch.float32
            or state.ndim != 4
            or state.shape[0] == 0
            or state.shape[1:] != (self.heads, HEAD_DIM, HEAD_DIM)
            or state.stride()[1:] != (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
            or state.stride(0) < self.heads * HEAD_DIM * HEAD_DIM
            or state.stride(0) % HEAD_DIM
        ):
            return None
        rows = (state.shape[0] - 1) * state.stride(0) // HEAD_DIM + self.heads * HEAD_DIM
        # The reference's scalar row arithmetic uses signed 32-bit indices.
        if rows > MAX_INDEX:
            return None
        return VerifyLayout(self.device, self.heads, self.window, state.stride(0) // HEAD_DIM, self.cube_cores)

    def bind(self, state: torch.Tensor, kernels: dict[VerifyLayout, VerifyKernel]) -> None:
        layout = self.layout(state)
        if layout is None:
            self.kernel = None
            return
        if layout not in kernels:
            kernels[layout] = VerifyKernel(layout)
        self.kernel = kernels[layout]

    def register_warmup(self, bounded: bool, record_dtype: torch.dtype) -> None:
        if self.kernel is None:
            return
        # Kimi conv1d produces packed QKV; staged state rows have one column.
        # The window-strided view also covers eager/spec metadata variants.
        keys = [
            VerifyCompileKey(True, stride, self.heads * HEAD_DIM, bounded, record_dtype) for stride in (1, self.window)
        ]
        # Outside the defer gate the fused kernel can never launch, so it is not worth compiling.
        if defer_gate_open(self.window, self.capacity * self.heads):
            keys += [
                VerifyCompileKey(True, stride, self.heads * HEAD_DIM, bounded, record_dtype, True, batch, self.capacity)
                for batch in range(1, self.capacity + 1)
                for stride in (1, self.window)
            ]
        self.kernel.register_warmup(tuple(keys))

    def __call__(
        self,
        q,
        k,
        v,
        raw_g,
        beta,
        a_log,
        bias,
        lower_bound,
        state,
        correction,
        kg,
        starts,
        indices,
        out,
        decay,
        normalized_key,
        record_indices=None,
        replay_commit_lens=None,
    ):
        layout = self.layout(state)
        if layout is None or not self._eligible(
            q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key
        ):
            return None
        kernel = self.kernel
        if kernel is None or kernel.layout != layout:
            if torch.npu.is_current_stream_capturing():
                return None
            self.kernel = kernel = VerifyKernel(layout)
        batch, tokens = indices.shape[0], q.shape[1]
        packed = q.stride(1) == VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM
        replay = record_indices is not None and replay_commit_lens is not None
        if replay and (
            record_indices.shape != (batch,)
            or replay_commit_lens.shape != (batch,)
            or record_indices.dtype != torch.int32
            or replay_commit_lens.dtype != torch.int32
            or record_indices.device != self.device
            or replay_commit_lens.device != self.device
        ):
            return None
        key = VerifyCompileKey(
            packed,
            indices.stride(0),
            raw_g.stride(1),
            lower_bound is not None,
            decay.dtype,
            replay,
            batch if replay else None,
            self.capacity if replay else None,
        )
        executor = kernel.executor(key)
        if executor is None:
            return None
        if packed:
            q = q.as_strided(
                (1, tokens, VERIFY_QKV_PROJECTIONS * self.heads, HEAD_DIM),
                (
                    tokens * VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM,
                    VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM,
                    HEAD_DIM,
                    1,
                ),
            )
            k = v = q
        total_rows = (state.shape[0] - 1) * layout.state_row_stride + self.heads * HEAD_DIM
        state_flat = state.as_strided((total_rows, HEAD_DIM), (HEAD_DIM, 1))
        cores = min(self.cube_cores, (batch * self.heads + 1) // VERIFY_SUBCORES)
        probes, projected = self._workspace()
        # batch_size binds to the first record tensor, so the stock kernel must see exactly batch rows as the base does.
        if not replay:
            correction, kg, decay, normalized_key = (
                correction[:batch],
                kg[:batch],
                decay[:batch],
                normalized_key[:batch],
            )
        arguments = [
            q,
            k,
            v,
            raw_g,
            beta,
            a_log,
            bias.view(self.heads, HEAD_DIM),
            state_flat,
            correction,
            kg,
            out,
            decay,
            normalized_key,
            starts,
            indices,
            probes[: cores * VERIFY_SUBCORES],
            projected[: cores * VERIFY_SUBCORES],
        ]
        if replay:
            arguments += [record_indices[:batch], replay_commit_lens[:batch]]
        executor(*arguments, lower_bound or 0.0, NULL_BLOCK_ID)
        return out

    def _eligible(self, q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key):
        # Keep layout checks needed for safe kernel addressing and fallback.
        if q.ndim != 4 or q.shape[0] != 1 or indices.ndim != 1 or starts.ndim != 1:
            return False
        batch, heads, window = indices.shape[0], self.heads, self.window
        if (
            not 0 < batch <= self.capacity
            or heads != q.shape[2]
            or q.shape[-1] != HEAD_DIM
            or k.shape != q.shape
            or v.shape != q.shape
            or raw_g.shape != q.shape
            or beta.shape != (1, q.shape[1], heads)
            or beta.stride(2) != 1
            or beta.stride(1) < heads
            or (q.shape[1] - 1) * beta.stride(1) + heads > MAX_INDEX
            or starts.shape[0] != batch + 1
            or not 0 < q.shape[1] <= batch * window
            or a_log.shape != (heads,)
            or bias.numel() != heads * HEAD_DIM
            or correction.shape != (self.capacity, heads, window, HEAD_DIM)
            or kg.shape != (self.capacity, heads, window, 2 * HEAD_DIM)
            or out.shape != v.shape
        ):
            return False
        tensors = (q, k, v, raw_g, beta, kg, out)
        if any(t is None or t.device != self.device or t.dtype != torch.bfloat16 for t in tensors):
            return False
        if not _supported_records(decay, normalized_key, self.device):
            return False
        if any(t.device != self.device or t.dtype != torch.float32 for t in (a_log, bias, correction)):
            return False
        if starts.device != self.device or indices.device != self.device:
            return False
        if any(t.stride()[2:] != (HEAD_DIM, 1) for t in (q, k, v, raw_g)):
            return False
        if starts.dtype != torch.int32 or starts.stride(0) != 1 or indices.dtype != torch.int32:
            return False
        if not all(t.is_contiguous() for t in (a_log, bias, correction, kg, out, decay, normalized_key)):
            return False
        if decay.shape != correction.shape or normalized_key.shape != correction.shape:
            return False
        token_stride = heads * HEAD_DIM
        if q.stride(1) == token_stride:
            return k.stride(1) == v.stride(1) == token_stride
        if (
            q.stride(1) != VERIFY_QKV_PROJECTIONS * token_stride
            or k.stride(1) != q.stride(1)
            or v.stride(1) != q.stride(1)
        ):
            return False
        storage = q.untyped_storage().data_ptr()
        return (
            k.untyped_storage().data_ptr() == storage == v.untyped_storage().data_ptr()
            and k.data_ptr() - q.data_ptr() == token_stride * q.element_size()
            and v.data_ptr() - q.data_ptr() == 2 * token_stride * q.element_size()
        )


def _supported_records(decay: torch.Tensor | None, normalized_key: torch.Tensor | None, device: torch.device) -> bool:
    return (
        decay is not None
        and normalized_key is not None
        and decay.device == normalized_key.device == device
        and decay.dtype == normalized_key.dtype
        and decay.dtype in (torch.bfloat16, torch.float32)
    )


def _launch_kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    out: torch.Tensor,
    decay_cache: torch.Tensor | None = None,
    normalized_key_cache: torch.Tensor | None = None,
    record_indices: torch.Tensor | None = None,
    replay_commit_lens: torch.Tensor | None = None,
    *,
    owner: KDAParallelVerify,
) -> torch.Tensor | None:
    """Launch TileLang Verify, or return None for the Kimi caller to fall back.

    Unsupported inputs and capture-time specialization misses leave the
    checkpoint and per-layer records untouched. Scratch belongs to the worker.
    """
    if owner.window != spec_query_len:
        return None
    return owner(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        correction_cache,
        kg_cache,
        query_start_loc,
        state_indices,
        out,
        decay_cache,
        normalized_key_cache,
        record_indices,
        replay_commit_lens,
    )


def prepare_kda_verify(layers: Sequence[object]) -> None:
    """Reserve scratch/output for selected KDA layers before memory profiling.

    The correction tensor owns the prepared object for its lifetime. Runtime
    only reads this private attribute; tensor values and layout are unchanged.
    """
    if not (HAS_TILELANG and is_950() and find_spec("tilelang.ascend") is not None):
        return
    for layer in layers:
        records = getattr(layer, "recoverssm_records", None)
        if records is None:
            continue
        correction = records.correction
        capacity, heads, window, dim = correction.shape
        if (
            correction.dtype != torch.float32
            or records.key_gate.dtype != torch.bfloat16
            or not _supported_records(records.decay_cache, records.normalized_key_cache, correction.device)
            or dim != HEAD_DIM
            or not 0 < heads <= MAX_VERIFY_HEADS
            or window not in SUPPORTED_VERIFY_WINDOWS
        ):
            continue
        if getattr(correction, VERIFY_OWNER_ATTRIBUTE, None) is None:
            setattr(correction, VERIFY_OWNER_ATTRIBUTE, KDAParallelVerify(capacity, heads, window, correction.device))


def register_kda_verify(layers: Mapping[str, Any], *, warmup: bool = True) -> None:
    """Bind final KV layouts and register keys in the worker's active window."""
    kernels: dict[VerifyLayout, VerifyKernel] = {}
    for layer in layers.values():
        correction = getattr(getattr(layer, "recoverssm_records", None), "correction", None)
        owner = getattr(correction, VERIFY_OWNER_ATTRIBUTE, None)
        if owner is None:
            continue
        cache = getattr(layer, "kv_cache", None)
        if not isinstance(cache, (tuple, list)) or len(cache) != 2:
            raise RuntimeError("TileLang KDA Verify requires KV binding before registration.")
        owner.bind(cache[1], kernels)
        if owner.kernel is None:
            logger.warning_once("TileLang KDA Verify checkpoint layout is unsupported; using the existing verifier.")
        elif warmup:
            owner.register_warmup(layer.gate_lower_bound is not None, layer.recoverssm_records.decay_cache.dtype)


class KDADeferredReplay:
    """The plan the fused verify folds in place; a departing request takes its pending count with it."""

    def __init__(self, context: KDARecoverSSMCommitContext):
        self.context = context
        max_num_reqs = context.commit_lens.shape[0]
        device = context.commit_lens.device
        self.pending = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # Drops counts a departed request left on a reused slot.
        self.owner = torch.full((max_num_reqs,), NULL_BLOCK_ID, dtype=torch.int32, device=device)
        # Record slot holding the pending count, keyed by checkpoint slot so a batch-row change keeps it.
        self.owner_slot = torch.full(
            (context.checkpoints[0].shape[0],), NO_REPLAY_SLOT, dtype=torch.int32, device=device
        )
        self.rows = torch.arange(max_num_reqs, dtype=torch.int32, device=device)
        self.lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.eager = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.row_ids = torch.arange(max_num_reqs, dtype=torch.int32, device=device)
        self.staged = False
        # Host mirror of "a slot may still hold a pending count"; consumption is device-side, so it only turns on.
        self.pending_possible = False

    @property
    def ready(self) -> bool:
        """Whether every bound layer's fused verify can fold a staged plan."""
        if not (HAS_TILELANG and is_950()):
            return False
        return all(
            getattr(getattr(correction, VERIFY_OWNER_ATTRIBUTE, None), "kernel", None) is not None
            for correction in self.context.correction_caches
        )

    def stage(
        self,
        num_spec_decodes: int,
        request_indices: torch.Tensor | None,
        state_indices: torch.Tensor,
        eager: torch.Tensor | None,
    ) -> None:
        """Stage the record slots and lens the next verify folds; ``eager`` is 1 for rows that fold now, 0 to defer."""
        if request_indices is None:
            request_indices = self.row_ids
        self.rows.fill_(-1)
        self.lens.zero_()
        if num_spec_decodes > 0:
            states = state_indices[:num_spec_decodes].to(torch.int64)
            slots = self.owner_slot[states].to(torch.int64)
            valid = slots != NO_REPLAY_SLOT
            safe_slots = slots.clamp(min=0)
            owner_ok = valid & (self.owner[safe_slots].to(torch.int64) == states)
            # Rows without a pending replay write records to their own slot.
            fallback = request_indices[:num_spec_decodes].to(torch.int64)
            self.rows[:num_spec_decodes] = torch.where(owner_ok, safe_slots, fallback).to(torch.int32)
            self.lens[:num_spec_decodes] = torch.where(
                owner_ok, self.pending[safe_slots], torch.zeros_like(self.lens[:num_spec_decodes])
            )
            # Consumed by this step's verify.
            self.pending[safe_slots[owner_ok]] = 0
            self.owner_slot[states] = NO_REPLAY_SLOT
            if eager is None or not eager.is_cpu:
                self.pending_possible = True
            else:
                self.pending_possible = self.pending_possible or bool((eager[:num_spec_decodes] == 0).any())
        self.eager.zero_()
        if eager is not None:
            self.eager[:num_spec_decodes].copy_(eager, non_blocking=True)
        self.staged = True

    def pending_plan(self, state_indices: torch.Tensor, keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lens and record slots of the pending windows on ``state_indices``; a zero ``keep`` drops its row's."""
        states = state_indices.to(torch.int64)
        slots = self.owner_slot[states].to(torch.int64)
        safe_slots = slots.clamp(min=0)
        owner_ok = (slots != NO_REPLAY_SLOT) & (self.owner[safe_slots] == states) & (keep != 0)
        lens = torch.where(owner_ok, self.pending[safe_slots], torch.zeros_like(self.pending[safe_slots]))
        return lens, safe_slots.to(torch.int32)

    def clear_request_slots(self, state_indices: torch.Tensor) -> None:
        """Drop the pending counts of checkpoints that prefill again, keyed by checkpoint slot."""
        states = state_indices.to(torch.int64).clamp(min=0)
        record_slots = self.owner_slot[states].to(torch.int64)
        valid = record_slots != NO_REPLAY_SLOT
        safe_slots = record_slots.clamp(min=0)
        self.pending[safe_slots[valid]] = 0
        self.owner[safe_slots[valid]] = NULL_BLOCK_ID
        self.owner_slot[states] = NO_REPLAY_SLOT

    def gate_commit(
        self,
        batch: int,
        state_indices: torch.Tensor,
        align_mode: bool,
    ) -> None:
        """Book accepted tokens as pending and mask the deferred rows' commit lens (the convolution ran first)."""
        context = self.context
        # Eager rows keep the commit path: the fused replay writes no boundary snapshot.
        deferred = self.eager[:batch] == 0
        # Keyed by the staged row the verify wrote this step's records to.
        slots = self.rows[:batch].to(torch.int64)
        states = state_indices[:batch].to(torch.int64)
        self.pending[slots] = torch.where(
            deferred, context.commit_lens[:batch], torch.zeros_like(context.commit_lens[:batch])
        )
        self.owner[slots] = state_indices[:batch]
        self.owner_slot[states] = torch.where(
            deferred,
            slots.to(torch.int32),
            torch.full_like(slots.to(torch.int32), NO_REPLAY_SLOT),
        )
        if align_mode:
            context.state_commit_lens[:batch].masked_fill_(deferred, 0)
            context.boundary_commit_lens[:batch].masked_fill_(deferred, 0)
        else:
            context.commit_lens[:batch].masked_fill_(deferred, 0)


def kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    *,
    out: torch.Tensor | None = None,
    decay_cache: torch.Tensor,
    normalized_key_cache: torch.Tensor,
) -> torch.Tensor:
    """Verify with the prepared worker backend or the Triton fallback.

    Worker setup attaches private Python metadata to the correction tensor;
    no addresses or process-global registry are used. Views/clones without
    this binding use the existing verifier. A default output is borrowed
    until the next Verify in this workspace execution slot.
    A staged replay never takes the fallback: only this kernel folds the pending rows.
    """
    arguments = (
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        correction_cache,
        kg_cache,
        query_start_loc,
        state_indices,
        spec_query_len,
    )
    owner = getattr(correction_cache, VERIFY_OWNER_ATTRIBUTE, None)
    context = KDARecoverSSMCommitContext.find_for_checkpoint(checkpoint_state)
    replay = context.deferred_replay if context is not None else None
    staged = replay is not None and replay.staged
    if owner is not None:
        if out is None:
            out = owner.output(v)
        if out is not None:
            # The context sizes its plan for the request capacity.
            batch = state_indices.shape[0]
            result = _launch_kda_recoverssm_verify(
                *arguments,
                out=out,
                decay_cache=decay_cache,
                normalized_key_cache=normalized_key_cache,
                record_indices=replay.rows[:batch] if staged else None,
                replay_commit_lens=replay.lens[:batch] if staged else None,
                owner=owner,
            )
            if result is not None:
                return result
    if staged:
        raise RuntimeError(
            "KDA RecoverSSM replay is staged but this layer has no usable TileLang "
            "fused verify; the Triton fallback cannot fold the pending rows."
        )
    return _fallback_verify(
        *arguments,
        out=out,
        decay_cache=decay_cache,
        normalized_key_cache=normalized_key_cache,
    )


def _make_record_pack_source(window_size: int) -> str:
    lines = [
        "{",
        "  __ubuf__ bfloat16_t* kp = (__ubuf__ bfloat16_t*)k_bf.data();",
        "  __ubuf__ bfloat16_t* kop = (__ubuf__ bfloat16_t*)k_out_bf.data();",
        "  __VEC_SCOPE__ {",
        "    auto pg16 = pset_b16(PAT_ALL);",
        "    pto::RegTensor<bfloat16_t> vk;",
    ]
    for t in range(window_size):
        lines.append(f"    vlds(vk, kp, {t * 128}, NORM);")
        lines.append(f"    vsts(vk, kop, {t * 128}, NORM_B16, pg16);")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_preprocess_source(window_size: int, use_lower_bound: bool) -> str:
    """Zero-V2S fused Q/K L2-norm + dt_bias + Gate + step decay d_t + cumprod expG + P_ub.
    Store per-token decay in G_ub and normalized keys in k_hat. Gram and
    FP32 record writes both use these values directly.
    """
    # Normalize all tokens before Cube consumes their decayed Q/K probes.
    lines = [
        "{",
        "  __ubuf__ float* sap = (__ubuf__ float*)s_args.data();",
        "  float neg_a_val = -sap[0];",
    ]
    if use_lower_bound:
        lines.append("  float lb_val = sap[1];")
    lines.extend(
        [
            "  __ubuf__ float* qfp = (__ubuf__ float*)q_f.data();",
            "  __ubuf__ float* kfp = (__ubuf__ float*)k_f.data();",
            "  __ubuf__ float* qhp = (__ubuf__ float*)q_hat.data();",
            "  __ubuf__ float* khp = (__ubuf__ float*)k_hat.data();",
            "  __ubuf__ float* grp = (__ubuf__ float*)g_raw.data();",
            "  __ubuf__ float* dtp = (__ubuf__ float*)dt_ub.data();",
            "  __ubuf__ float* dp = (__ubuf__ float*)G_ub.data();",
            "  __ubuf__ float* Pp = (__ubuf__ float*)P_ub.data();",
            "  __VEC_SCOPE__ {",
            "    auto pg32 = pset_b32(PAT_ALL);",
            "    uint32_t one = 1;",
            "    auto pg1 = pto::CreatePredicate<float>(one);",
            "    pto::RegTensor<float> vdt0, vdt1, vexpG0, vexpG1, vone, vscale;",
            "    pto::RegTensor<float> vq0, vq1, vk0, vk1, vt0, vt1, vrq, vrk, vsq, vsk;",
            "    pto::RegTensor<float> vg0, vg1, va0, va1, vd0, vd1;",
        ]
    )
    if use_lower_bound:
        lines.append("    pto::RegTensor<float> vlb;")
        lines.append("    vdup(vlb, lb_val, pg32, MODE_ZEROING);")
    else:
        lines.append("    pto::RegTensor<float> vr0, vr1;")
    lines.extend(
        [
            "    vdup(vone, 1.0f, pg1, MODE_ZEROING);",
            "    vdup(vscale, 0.08838834764831845f, pg1, MODE_ZEROING);",
            "    vlds(vdt0, dtp, 0, NORM);",
            "    vlds(vdt1, dtp, 64, NORM);",
        ]
    )
    for t in range(window_size):
        off0 = t * 128
        off1 = off0 + 64
        pq0 = (window_size + t) * 128
        pq1 = pq0 + 64
        lines.append(f"    vlds(vq0, qfp, {off0}, NORM);")
        lines.append(f"    vlds(vq1, qfp, {off1}, NORM);")
        lines.append(f"    vlds(vk0, kfp, {off0}, NORM);")
        lines.append(f"    vlds(vk1, kfp, {off1}, NORM);")
        lines.append("    vmul(vt0, vq0, vq0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vq1, vq1, pg32, MODE_ZEROING);")
        lines.append("    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vcadd(vrq, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt0, vk0, vk0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vk1, vk1, pg32, MODE_ZEROING);")
        lines.append("    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vcadd(vrk, vt0, pg32, MODE_ZEROING);")
        if t == 0:
            lines.append("    vector_bool zero_q, zero_k;")
        # Clamp the fp32 sum of squares before vsqrt/vdiv so rounding cannot feed NaN/Inf downstream.
        lines.append("    vmaxs(vrq, vrq, 0.0f, pg32, MODE_ZEROING);")
        lines.append("    vmaxs(vrk, vrk, 0.0f, pg32, MODE_ZEROING);")
        lines.append("    vcmps_eq(zero_q, vrq, 0.0f, pg1);")
        lines.append("    vcmps_eq(zero_k, vrk, 0.0f, pg1);")
        lines.append("    vsel(vrq, vone, vrq, zero_q);")
        lines.append("    vsel(vrk, vone, vrk, zero_k);")
        lines.append("    vmaxs(vrq, vrq, 1e-12f, pg32, MODE_ZEROING);")
        lines.append("    vmaxs(vrk, vrk, 1e-12f, pg32, MODE_ZEROING);")
        lines.append("    vsqrt(vsq, vrq, pg1, MODE_ZEROING);")
        lines.append("    vsqrt(vsk, vrk, pg1, MODE_ZEROING);")
        lines.append("    vdiv(vrq, vscale, vsq, pg1);")
        lines.append("    vdiv(vrk, vone, vsk, pg1);")
        lines.append("    vdup(vt0, vrq, pg32, POS_LOWEST, MODE_ZEROING);")
        lines.append("    vdup(vt1, vrk, pg32, POS_LOWEST, MODE_ZEROING);")
        lines.append("    vmul(vq0, vq0, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vq1, vq1, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vk0, vk0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vmul(vk1, vk1, vt1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vq0, qhp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vq1, qhp, {off1}, NORM_B32, pg32);")
        lines.append(f"    vsts(vk0, khp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vk1, khp, {off1}, NORM_B32, pg32);")
        lines.append(f"    vlds(vg0, grp, {off0}, NORM);")
        lines.append(f"    vlds(vg1, grp, {off1}, NORM);")
        lines.append("    vadd(vg0, vg0, vdt0, pg32, MODE_ZEROING);")
        lines.append("    vadd(vg1, vg1, vdt1, pg32, MODE_ZEROING);")
        if use_lower_bound:
            lines.append("    vmuls(va0, vg0, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, vg1, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vexp(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vexp(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vadds(va0, va0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vadds(va1, va1, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vdiv(va0, vlb, va0, pg32, MODE_ZEROING);")
            lines.append("    vdiv(va1, vlb, va1, pg32, MODE_ZEROING);")
        else:
            lines.append("    vabs(va0, vg0, pg32);")
            lines.append("    vabs(va1, vg1, pg32);")
            lines.append("    vmuls(va0, va0, -1.0f, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, va1, -1.0f, pg32, MODE_ZEROING);")
            lines.append("    vexp(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vexp(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vadds(va0, va0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vadds(va1, va1, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vln(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vln(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vmaxs(vr0, vg0, 0.0f, pg32, MODE_ZEROING);")
            lines.append("    vmaxs(vr1, vg1, 0.0f, pg32, MODE_ZEROING);")
            lines.append("    vadd(va0, vr0, va0, pg32, MODE_ZEROING);")
            lines.append("    vadd(va1, vr1, va1, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va0, va0, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, va1, neg_a_val, pg32, MODE_ZEROING);")
        lines.append("    vexp(vd0, va0, pg32, MODE_ZEROING);")
        lines.append("    vexp(vd1, va1, pg32, MODE_ZEROING);")
        # Store decay[t] = exp(gate[t]) for ALL t=0..T-1 (t=0 needed for decay_cache!)
        lines.append(f"    vsts(vd0, dp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vd1, dp, {off1}, NORM_B32, pg32);")
        if t == 0:
            lines.append("    vmuls(vexpG0, vd0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vmuls(vexpG1, vd1, 1.0f, pg32, MODE_ZEROING);")
        else:
            lines.append("    vmul(vexpG0, vexpG0, vd0, pg32, MODE_ZEROING);")
            lines.append("    vmul(vexpG1, vexpG1, vd1, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt0, vk0, vexpG0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vk1, vexpG1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vt0, Pp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vt1, Pp, {off1}, NORM_B32, pg32);")
        lines.append("    vmul(vt0, vq0, vexpG0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vq1, vexpG1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vt0, Pp, {pq0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vt1, Pp, {pq1}, NORM_B32, pg32);")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_gram_source(window_size: int) -> str:
    """Zero-vexp register-resident intra-window Gram via backward step-decay products."""
    pair_stride, diag_stride = _gram_strides(window_size)
    lines = [
        "{",
        "  __ubuf__ float* dp = (__ubuf__ float*)G_ub.data();",
        "  __ubuf__ float* khp = (__ubuf__ float*)k_hat.data();",
        "  __ubuf__ float* qhp = (__ubuf__ float*)q_hat.data();",
        "  __ubuf__ float* akkp = (__ubuf__ float*)akk.data();",
        "  __ubuf__ float* aqkp = (__ubuf__ float*)aqk.data();",
        "  __ubuf__ float* dqp = (__ubuf__ float*)diag.data();",
    ]
    for half_idx, h_off in enumerate((0, 64)):
        pair_base = half_idx * pair_stride
        diag_base = half_idx * diag_stride
        lines.append("  __VEC_SCOPE__ {")
        lines.append("    auto pg32 = pset_b32(PAT_ALL);")
        lines.append("    uint32_t one = 1;")
        lines.append("    auto pg1 = pto::CreatePredicate<float>(one);")
        d_decls = ", ".join(f"vd{t}" for t in range(1, window_size))
        k_decls = ", ".join(f"vk{t}" for t in range(window_size))
        lines.append(f"    pto::RegTensor<float> {d_decls};")
        lines.append(f"    pto::RegTensor<float> {k_decls};")
        lines.append("    pto::RegTensor<float> vqt, vdec, vksd, vkk, vqk, vr1, vr2;")
        for t in range(1, window_size):
            lines.append(f"    vlds(vd{t}, dp, {t * 128 + h_off}, NORM);")
        for t in range(window_size):
            lines.append(f"    vlds(vk{t}, khp, {t * 128 + h_off}, NORM);")
        for t in range(window_size):
            lines.append(f"    vlds(vqt, qhp, {t * 128 + h_off}, NORM);")
            lines.append(f"    vmul(vqk, vqt, vk{t}, pg32, MODE_ZEROING);")
            lines.append("    vcadd(vr1, vqk, pg32, MODE_ZEROING);")
            lines.append(f"    vsts(vr1, dqp, {diag_base + t}, ONEPT_B32, pg1);")
            base_t = t * (t - 1) // 2
            for s in range(t - 1, -1, -1):
                idx = base_t + s
                if s == t - 1:
                    lines.append(f"    vmul(vksd, vk{s}, vd{t}, pg32, MODE_ZEROING);")
                    if t > 1:
                        lines.append(f"    vmuls(vdec, vd{t}, 1.0f, pg32, MODE_ZEROING);")
                else:
                    lines.append(f"    vmul(vdec, vdec, vd{s + 1}, pg32, MODE_ZEROING);")
                    lines.append(f"    vmul(vksd, vk{s}, vdec, pg32, MODE_ZEROING);")
                lines.append(f"    vmul(vkk, vk{t}, vksd, pg32, MODE_ZEROING);")
                lines.append("    vmul(vqk, vqt, vksd, pg32, MODE_ZEROING);")
                lines.append("    vcadd(vr1, vkk, pg32, MODE_ZEROING);")
                lines.append("    vcadd(vr2, vqk, pg32, MODE_ZEROING);")
                lines.append(f"    vsts(vr1, akkp, {pair_base + idx}, ONEPT_B32, pg1);")
                lines.append(f"    vsts(vr2, aqkp, {pair_base + idx}, ONEPT_B32, pg1);")
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_correction_solve_source(window_size: int) -> str:
    """Solve vc[t] = beta[t] * (v[t] - Y_k[t] + sum_{s<t} akk[t][s] * vc[s]) and produce o[t] for one task."""
    n_pairs = window_size * (window_size - 1) // 2
    pair_stride, diag_stride = _gram_strides(window_size)
    beta_names = ", ".join(f"beta{t}" for t in range(window_size))
    lines = [
        "{",
        "  __ubuf__ float* akkp = (__ubuf__ float*)akk.data();",
        "  __ubuf__ float* aqkp = (__ubuf__ float*)aqk.data();",
        "  __ubuf__ float* dqp = (__ubuf__ float*)diag.data();",
        f"  float akk_s[{n_pairs}], aqk_s[{n_pairs}], dq_s[{window_size}], b_s[{window_size}];",
        f"  const float beta_v[{window_size}] = {{{beta_names}}};",
        "#pragma unroll",
        f"  for (int i = 0; i < {n_pairs}; ++i) {{ "
        f"akk_s[i] = -(akkp[i] + akkp[{pair_stride} + i]); aqk_s[i] = aqkp[i] + aqkp[{pair_stride} + i]; }}",
        "#pragma unroll",
        f"  for (int t = 0; t < {window_size}; ++t) {{ "
        f"dq_s[t] = dqp[t] + dqp[{diag_stride} + t]; b_s[t] = beta_v[t]; }}",
        "  __ubuf__ float* vfp = (__ubuf__ float*)v_f.data();",
        "  __ubuf__ float* yp = (__ubuf__ float*)Y_ub.data();",
        "  __ubuf__ float* cp = (__ubuf__ float*)c_ub.data();",
        "  __ubuf__ float* op = (__ubuf__ float*)o_ub.data();",
    ]
    c_decls = ", ".join(f"vc{t}" for t in range(window_size))
    for h_off in (0, 64):
        lines.append("  __VEC_SCOPE__ {")
        lines.append("    auto pg32 = pset_b32(PAT_ALL);")
        lines.append(f"    pto::RegTensor<float> {c_decls};")
        lines.append("    pto::RegTensor<float> vv, vp, vo;")
        base = 0
        for t in range(window_size):
            off = t * 128 + h_off
            y_q_off = (window_size + t) * 128 + h_off
            lines.append(f"    vlds(vv, vfp, {off}, NORM);")
            lines.append(f"    vlds(vp, yp, {off}, NORM);")
            lines.append(f"    vsub(vc{t}, vv, vp, pg32, MODE_ZEROING);")
            for s in range(t):
                lines.append(f"    vaxpy(vc{t}, vc{s}, akk_s[{base + s}], pg32);")
            lines.append(f"    vmuls(vc{t}, vc{t}, b_s[{t}], pg32, MODE_ZEROING);")
            lines.append(f"    vsts(vc{t}, cp, {off}, NORM_B32, pg32);")
            lines.append(f"    vlds(vo, yp, {y_q_off}, NORM);")
            for s in range(t):
                lines.append(f"    vaxpy(vo, vc{s}, aqk_s[{base + s}], pg32);")
            lines.append(f"    vaxpy(vo, vc{t}, dq_s[{t}], pg32);")
            lines.append(f"    vsts(vo, op, {off}, NORM_B32, pg32);")
            base += t
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_fold_source(window_size: int) -> str:
    """Fold one FOLD_ROWS-row state window: S <- S * D + sum_p c[p] outer n[p]."""
    lines = [
        "{",
        "  __ubuf__ float* sp = (__ubuf__ float*)state_fold.data();",
        "  __ubuf__ float* dp = (__ubuf__ float*)push_D.data();",
        "  __ubuf__ float* np = (__ubuf__ float*)key_fold.data();",
        "  __ubuf__ float* cp = (__ubuf__ float*)correction_fold.data();",
        "  __ubuf__ int32_t* mp = (__ubuf__ int32_t*)fold_meta.data();",
        "  __ubuf__ float* zp = (__ubuf__ float*)fold_zero.data();",
        "  int fold_len = mp[0];",
        "  int row_base = mp[1];",
    ]
    for pos in range(window_size):
        key_base = f"np + {pos * HEAD_DIM}" if pos else "np"
        corr_base = f"cp + {pos * HEAD_DIM} + row_base" if pos else "cp + row_base"
        # Dead positions read the zero buffer so the row loop stays branch-free.
        lines.extend(
            [
                f"  __ubuf__ float* kb{pos} = (fold_len > {pos}) ? ({key_base}) : zp;",
                f"  __ubuf__ float* cb{pos} = (fold_len > {pos}) ? ({corr_base}) : zp;",
            ]
        )
    # The per-position keys and correction rows stay in registers across the row loop.
    lines.extend(
        [
            "__VEC_SCOPE__ {",
            "    auto pg32 = pset_b32(PAT_ALL);",
            "    pto::RegTensor<float> vs0, vs1, vd0, vd1;",
            "    pto::RegTensor<float> " + ", ".join(f"vn{pos}{h}" for pos in range(window_size) for h in (0, 1)) + ";",
            "    pto::RegTensor<float> " + ", ".join(f"vc{pos}" for pos in range(window_size)) + ";",
            "    vector_u32 vidx, vspu;",
            "    vlds(vd0, dp, 0, NORM);",
            "    vlds(vd1, dp, 64, NORM);",
        ]
    )
    for pos in range(window_size):
        lines.extend(
            [
                f"    vlds(vn{pos}0, kb{pos}, 0, NORM);",
                f"    vlds(vn{pos}1, kb{pos}, 64, NORM);",
                f"    vlds(vc{pos}, cb{pos}, 0, NORM);",
            ]
        )
    lines.append(f"    for (uint16_t r = 0; r < {FOLD_ROWS}; ++r) {{")
    off = f"r * {HEAD_DIM}"
    lines.extend(
        [
            f"      vlds(vs0, sp, {off}, NORM);",
            f"      vlds(vs1, sp, {off} + 64, NORM);",
            "      vmul(vs0, vs0, vd0, pg32, MODE_ZEROING);",
            "      vmul(vs1, vs1, vd1, pg32, MODE_ZEROING);",
            "      vdup(vidx, (uint32_t)r, pg32, MODE_ZEROING);",
        ]
    )
    for pos in range(window_size):
        # vselr has no f32 variant: gather through the uint32 view and read it back as f32.
        lines.extend(
            [
                "      {",
                f"        vselr(vspu, (vector_u32&)vc{pos}, vidx);",
                f"        vmula(vs0, (vector_f32&)vspu, vn{pos}0, pg32, MODE_ZEROING);",
                f"        vmula(vs1, (vector_f32&)vspu, vn{pos}1, pg32, MODE_ZEROING);",
                "      }",
            ]
        )
    lines.extend(
        [
            f"      vsts(vs0, sp, {off}, NORM_B32, pg32);",
            f"      vsts(vs1, sp, {off} + 64, NORM_B32, pg32);",
            "    }",
            "}",
        ]
    )
    lines.extend(
        [
            "}",
        ]
    )
    return "\n".join(lines)


def _make_push_source(window_size: int) -> str:
    """Push the fold through the probe GEMM: P[i].S_folded = (P[i]*D).S + sum_p (P[i].n[p]) c[p], scaling P by D."""
    # Only the live probe rows take part; the GEMM's zero padding must stay zero.
    probe_rows = 2 * window_size
    # Rows are padded to 32 bytes so the apply's per-row vector load of the transposed table stays aligned.
    t1_row = (window_size + 7) // 8 * 8
    lines = [
        "{",
        "  __ubuf__ float* Pp = (__ubuf__ float*)P_ub.data();",
        "  __ubuf__ float* dp = (__ubuf__ float*)decay_fold.data();",
        "  __ubuf__ float* np = (__ubuf__ float*)key_fold.data();",
        "  __ubuf__ float* Dp = (__ubuf__ float*)push_D.data();",
        "  __ubuf__ float* tp = (__ubuf__ float*)t1.data();",
        "  __ubuf__ int32_t* mp = (__ubuf__ int32_t*)push_meta.data();",
        "  int fold_len = mp[0];",
        "__VEC_SCOPE__ {",
        "  auto pg32 = pset_b32(PAT_ALL);",
        "  pto::RegTensor<float> vd0, vd1, vn0, vn1, vr0, vr1;",
        "  vdup(vr0, 1.0f, pg32, MODE_ZEROING);",
        "  vdup(vr1, 1.0f, pg32, MODE_ZEROING);",
    ]
    # n[p] <- n[p] * prod_{q>p} d[q]; the running product ends at D.
    for pos in reversed(range(window_size)):
        off = pos * HEAD_DIM
        lines.extend(
            [
                f"  if (fold_len > {pos}) {{",
                f"    vlds(vd0, dp, {off}, NORM);",
                f"    vlds(vd1, dp, {off + 64}, NORM);",
                f"    vlds(vn0, np, {off}, NORM);",
                f"    vlds(vn1, np, {off + 64}, NORM);",
                "    vmul(vn0, vn0, vr0, pg32, MODE_ZEROING);",
                "    vmul(vn1, vn1, vr1, pg32, MODE_ZEROING);",
                f"    vsts(vn0, np, {off}, NORM_B32, pg32);",
                f"    vsts(vn1, np, {off + 64}, NORM_B32, pg32);",
                "    vmul(vr0, vr0, vd0, pg32, MODE_ZEROING);",
                "    vmul(vr1, vr1, vd1, pg32, MODE_ZEROING);",
                "  }",
            ]
        )
    lines.extend(
        [
            "  vsts(vr0, Dp, 0, NORM_B32, pg32);",
            "  vsts(vr1, Dp, 64, NORM_B32, pg32);",
            "}",
            "__VEC_SCOPE__ {",
            "  auto pg32 = pset_b32(PAT_ALL);",
            "  uint32_t one = 1;",
            "  auto pg1 = pto::CreatePredicate<float>(one);",
            "  pto::RegTensor<float> vn0, vn1;",
            f"  pto::RegTensor<float> vp0[{PUSH_ROWS}], vp1[{PUSH_ROWS}], vt0[{PUSH_ROWS}],"
            f" vt1[{PUSH_ROWS}], vs[{PUSH_ROWS}];",
            # Dead positions get a zero column: apply multiplies each t1 slot by its correction, and 0 * NaN is not 0.
            "  pto::RegTensor<float> vz;",
            "  vdup(vz, 0.0f, pg32, MODE_ZEROING);",
        ]
    )

    # Each group of PUSH_ROWS probe rows loads its P rows once and reuses them over every position.
    for base in range(0, probe_rows, PUSH_ROWS):
        rows = range(base, min(base + PUSH_ROWS, probe_rows))
        for r in rows:
            lines.extend(
                [
                    f"  vlds(vp0[{r - base}], Pp, {r * HEAD_DIM}, NORM);",
                    f"  vlds(vp1[{r - base}], Pp, {r * HEAD_DIM} + 64, NORM);",
                ]
            )
        for pos in range(window_size):
            off = pos * HEAD_DIM
            lines.extend(
                [
                    f"  if (fold_len > {pos}) {{",
                    f"    vlds(vn0, np, {off}, NORM);",
                    f"    vlds(vn1, np, {off + 64}, NORM);",
                ]
            )
            for r in rows:
                k = r - base
                lines.extend(
                    [
                        f"    vmul(vt0[{k}], vp0[{k}], vn0, pg32, MODE_ZEROING);",
                        f"    vmul(vt1[{k}], vp1[{k}], vn1, pg32, MODE_ZEROING);",
                        # Add the half products lane-wise; a Scalar loop over them serialized on UB->Scalar latency.
                        f"    vadd(vt0[{k}], vt0[{k}], vt1[{k}], pg32, MODE_ZEROING);",
                        f"    vcadd(vs[{k}], vt0[{k}], pg32, MODE_ZEROING);",
                        f"    vsts(vs[{k}], tp, {r * t1_row} + {pos}, ONEPT_B32, pg1);",
                    ]
                )
            lines.append("  } else {")
            lines.extend(f"    vsts(vz, tp, {r * t1_row + pos}, ONEPT_B32, pg1);" for r in rows)
            lines.append("  }")
    lines.extend(
        [
            "}",
            "__VEC_SCOPE__ {",
            "  auto pg32 = pset_b32(PAT_ALL);",
            "  pto::RegTensor<float> vd0, vd1, vp0, vp1;",
            "  vlds(vd0, Dp, 0, NORM);",
            "  vlds(vd1, Dp, 64, NORM);",
        ]
    )
    for r in range(2 * window_size):
        prow = r * HEAD_DIM
        lines.extend(
            [
                f"  vlds(vp0, Pp, {prow}, NORM);",
                f"  vlds(vp1, Pp, {prow + 64}, NORM);",
                "  vmul(vp0, vp0, vd0, pg32, MODE_ZEROING);",
                "  vmul(vp1, vp1, vd1, pg32, MODE_ZEROING);",
                f"  vsts(vp0, Pp, {prow}, NORM_B32, pg32);",
                f"  vsts(vp1, Pp, {prow + 64}, NORM_B32, pg32);",
            ]
        )
    lines.extend(["}", "}"])
    return "\n".join(lines)


def _make_apply_source(window_size: int) -> str:
    """Add the pushed correction to one task's GEMM output: Y[i] += sum_p t1[p][i]*c[p]."""
    t1_row = (window_size + 7) // 8 * 8
    lines = [
        "{",
        "  __ubuf__ float* yp = (__ubuf__ float*)Y_ub.data();",
        "  __ubuf__ float* cp = (__ubuf__ float*)correction_fold.data();",
        "  __ubuf__ float* tp = (__ubuf__ float*)t1.data();",
        "  __ubuf__ float* zp = (__ubuf__ float*)zero.data();",
        "  __ubuf__ int32_t* mp = (__ubuf__ int32_t*)push_meta.data();",
        "  int fold_len = mp[0];",
        "  __VEC_SCOPE__ {",
        "    auto pg32 = pset_b32(PAT_ALL);",
        "    pto::RegTensor<float> vya, vyb, vta, vtb, " + ", ".join(f"vc{j}" for j in range(window_size)) + ";",
        "    vector_u32 vtua, vtub, vspua, vspub, " + ", ".join(f"vidx{j}" for j in range(window_size)) + ";",
        "    vector_f32 vspa, vspb;",
        "    for (uint16_t h = 0; h < 2; ++h) {",
        "      int h_off = h * 64;",
    ]
    for p in range(window_size):
        lines.extend(
            [
                f"      __ubuf__ float* cb{p} = (fold_len > {p}) ? (cp + {p * HEAD_DIM}) : zp;",
                f"      vlds(vc{p}, cb{p}, h_off, NORM);",
                f"      vdup(vidx{p}, (uint32_t){p}, pg32, MODE_ZEROING);",
            ]
        )
    lines.append(f"      for (uint16_t r = 0; r < {2 * window_size}; r += 2) {{")
    lines.extend(
        [
            f"        vlds(vta, tp, r * {t1_row}, NORM);",
            f"        vlds(vtb, tp, (r + 1) * {t1_row}, NORM);",
            "        vtua = *(vector_u32*)(&vta);",
            "        vtub = *(vector_u32*)(&vtb);",
            f"        vlds(vya, yp, r * {HEAD_DIM} + h_off, NORM);",
            f"        vlds(vyb, yp, (r + 1) * {HEAD_DIM} + h_off, NORM);",
        ]
    )
    for p in range(window_size):
        lines.extend(
            [
                f"        vselr(vspua, vtua, vidx{p});",
                "        vspa = *(vector_f32*)(&vspua);",
                f"        vmula(vya, vspa, vc{p}, pg32, MODE_ZEROING);",
                f"        vselr(vspub, vtub, vidx{p});",
                "        vspb = *(vector_f32*)(&vspub);",
                f"        vmula(vyb, vspb, vc{p}, pg32, MODE_ZEROING);",
            ]
        )
    lines.extend(
        [
            f"        vsts(vya, yp, r * {HEAD_DIM} + h_off, NORM_B32, pg32);",
            f"        vsts(vyb, yp, (r + 1) * {HEAD_DIM} + h_off, NORM_B32, pg32);",
            "      }",
        ]
    )
    lines.extend(["    }", "  }", "}"])
    return "\n".join(lines)


def _source_function(name, code, parameters):
    native = (
        code.replace(".data()", "")
        .replace("pto::RegTensor<float>", "vector_f32")
        .replace("pto::RegTensor<bfloat16_t>", "vector_bf16")
        .replace("pto::CreatePredicate<float>(one)", "pset_b32(PAT_VL1)")
    )
    args = ", ".join("__ubuf__ " + p[1] + "* " + p[0] if len(p) == 2 else p[1] + " " + p[0] for p in parameters)
    return "__aicore__ inline void " + name + "(" + args + ") {\n" + native + "\n}\n"


def _make_kda_verify_kernel(
    window_size: int,
    num_heads: int,
    state_row_stride: int,
    use_lower_bound: bool,
    num_cube_cores: int,
    fp32_records: bool,
    packed_qkv: bool = False,
    index_stride: int = 1,
    gate_token_stride: int = 0,
    use_replay: bool = False,
    record_capacity: int = 0,
    batch_size: int | None = None,
):
    import tilelang.ascend.language as T

    record_dtype = "float32" if fp32_records else "bfloat16"

    @T.macro
    def _store_record(src, dst, request, head, length):
        if length == window_size:
            T.copy(src, dst[request, head, 0:window_size, 0:HEAD_DIM])
        else:
            for t in T.serial(window_size):
                if t < length:
                    T.copy(src[t, 0:HEAD_DIM], dst[request, head, t, 0:HEAD_DIM])

    probe_rows = PROBE_ROWS
    pair_stride, diag_stride = _gram_strides(window_size)
    simt_threads = REPLAY_SIMT_THREADS if use_replay else SIMT_THREADS
    fold_short = [w for w in FOLD_SHORT_WINDOWS if w < window_size]
    fold_first = fold_short[0] if fold_short else None
    fold_second = fold_short[1] if len(fold_short) > 1 else None

    @T.macro
    def _cast(dst, src, count):
        dst_flat = T.reshape(dst, (count,))
        src_flat = T.reshape(src, (count,))
        with T.SimtVF(threads=simt_threads):
            for i in T.Parallel(count):
                dst_flat[i] = T.Cast(dst.dtype, src_flat[i])

    @T.macro
    def _fill(dst, value):
        count = 1
        for dim in dst.shape:
            count *= dim
        flat = T.reshape(dst, (count,))
        with T.SimtVF(threads=simt_threads):
            for i in T.Parallel(count):
                flat[i] = T.Cast(dst.dtype, value)

    @T.macro
    def _exp(dst, src):
        with T.SimtVF(threads=simt_threads):
            for i in T.Parallel(src.shape[0]):
                dst[i] = T.exp(src[i])

    @T.macro
    def _sigmoid(dst, src):
        count = src.shape[0] * src.shape[1]
        dst_flat = T.reshape(dst, (count,))
        src_flat = T.reshape(src, (count,))
        with T.SimtVF(threads=simt_threads):
            for i in T.Parallel(count):
                dst_flat[i] = 1 / (1 + T.exp(-src_flat[i]))

    @T.macro
    def _prefetch_state(src, indices, tid, tile, heads, row_stride, null_id):
        page = indices[tid // heads]
        # The Cube GEMMs the unfolded checkpoint with decay-scaled probes, so it never waits for the Vector's fold.
        if page > null_id:
            row = page * row_stride + tid % heads * HEAD_DIM
            T.copy(src[row : row + HEAD_DIM, 0:HEAD_DIM], tile)

    @T.macro
    def _fold_load(src, state_row, buf, buf_flag, base):
        # The buffer's MTE3->MTE2 flag makes a load wait, on the MTE2 pipe only, for the writeback that last used it.
        T.ascend_wait_flag("MTE3_MTE2", buf_flag)
        T.copy(src[state_row + base : state_row + base + FOLD_ROWS, 0:HEAD_DIM], buf)
        T.ascend_set_flag("MTE2_V", 6)

    @T.macro
    def _fold_body(name, buf, push_d, keys, corr, meta, zero):
        T.evaluate(
            T.call_extern(
                "handle",
                name,
                T.access_ptr(buf, "rw"),
                T.access_ptr(push_d, "rw"),
                T.access_ptr(keys, "rw"),
                T.access_ptr(corr, "rw"),
                T.access_ptr(meta, "rw"),
                T.access_ptr(zero, "r"),
            )
        )

    @T.macro
    def _fold_run(src, state_row, buf, buf_flag, row_base, corr, meta, push_d, keys, zero, fold_len):
        T.ascend_wait_flag("MTE2_V", 6)
        meta[0] = fold_len
        meta[1] = row_base
        if fold_first is None:
            _fold_body("kda_fold", buf, push_d, keys, corr, meta, zero)
        elif fold_len <= fold_first:
            _fold_body(f"kda_fold_w{fold_first}", buf, push_d, keys, corr, meta, zero)
        elif fold_second is not None and fold_len <= fold_second:
            _fold_body(f"kda_fold_w{fold_second}", buf, push_d, keys, corr, meta, zero)
        else:
            _fold_body("kda_fold", buf, push_d, keys, corr, meta, zero)
        T.ascend_set_flag("V_MTE3", 8)
        T.ascend_wait_flag("V_MTE3", 8)
        T.copy(
            buf,
            src[state_row + row_base : state_row + row_base + FOLD_ROWS, 0:HEAD_DIM],
        )
        T.ascend_set_flag("MTE3_MTE2", buf_flag)

    @T.macro
    def _fold_task(src, row, first, second, flag0, flag1, corr, meta, push_d, keys, zero, fold_len):
        _fold_load(src, row, first, flag0, 0)
        _fold_load(src, row, second, flag1, FOLD_ROWS)
        _fold_run(src, row, first, flag0, 0, corr, meta, push_d, keys, zero, fold_len)
        # Each load follows the writeback freeing its buffer, so MTE2 fills it while the V pipe folds the other window.
        _fold_load(src, row, first, flag0, 2 * FOLD_ROWS)
        _fold_run(src, row, second, flag1, FOLD_ROWS, corr, meta, push_d, keys, zero, fold_len)
        _fold_load(src, row, second, flag1, 3 * FOLD_ROWS)
        _fold_run(src, row, first, flag0, 2 * FOLD_ROWS, corr, meta, push_d, keys, zero, fold_len)
        _fold_run(src, row, second, flag1, 3 * FOLD_ROWS, corr, meta, push_d, keys, zero, fold_len)

    @T.macro
    def _push_task(
        probe,
        decay,
        keys,
        corr_gm,
        corr_ub,
        record,
        head,
        decay_fold,
        key_fold,
        decay_f32,
        key_f32,
        push_d,
        t1,
        meta,
        fold_len,
    ):
        T.copy(decay[record, head, 0:window_size, 0:HEAD_DIM], decay_fold)
        T.copy(keys[record, head, 0:window_size, 0:HEAD_DIM], key_fold)
        T.copy(corr_gm[record, head, 0:window_size, 0:HEAD_DIM], corr_ub)
        # The Scalar reads the correction and the V pipe casts both records.
        T.ascend_set_flag("MTE2_V", 5)
        T.ascend_set_flag("MTE2_S", 5)
        T.ascend_wait_flag("MTE2_V", 5)
        T.ascend_wait_flag("MTE2_S", 5)
        _cast(decay_f32, decay_fold, window_size * HEAD_DIM)
        _cast(key_f32, key_fold, window_size * HEAD_DIM)
        meta[0] = fold_len
        T.evaluate(
            T.call_extern(
                "handle",
                "kda_push_prepare",
                T.access_ptr(probe, "rw"),
                T.access_ptr(decay_f32, "rw"),
                T.access_ptr(key_f32, "rw"),
                T.access_ptr(push_d, "rw"),
                T.access_ptr(t1, "rw"),
                T.access_ptr(meta, "rw"),
            )
        )

    assert window_size in SUPPORTED_VERIFY_WINDOWS and num_heads > 0 and state_row_stride >= num_heads * HEAD_DIM
    # The fused kernel sizes its UB tables per batch.
    assert not use_replay or (batch_size is not None and record_capacity > 0)
    # Beta is dense after token selection or a view of the fused BFG projection.
    beta_token_stride = T.dynamic("beta_token_stride")
    state_total_rows = T.dynamic("state_total_rows")
    if batch_size is None:
        batch_size = T.dynamic("batch_size")
    total_tasks = batch_size * num_heads
    pairs_total = (total_tasks + 1) // 2
    # Launch only nonempty cores because each core prefetches its first pair.
    # With fewer pairs than cores the quotient is zero and each active core
    # gets one remainder pair. Keep both divisions by the static core count.
    actual_aic = num_cube_cores if num_heads >= 2 * num_cube_cores else T.min(num_cube_cores, pairs_total)
    base_pairs = pairs_total // num_cube_cores
    rem_pairs = pairs_total % num_cube_cores
    # Odd head counts require a runtime tail guard for odd batches.
    even_tasks = num_heads % 2 == 0
    scalar_pitch = (num_heads + BETA_ALIGNMENT - 1) // BETA_ALIGNMENT * BETA_ALIGNMENT
    # A 2D MTE copy needs 32-byte-aligned row strides, so only a 16-head multiple copies beta as a block.
    BETA_BLOCK_COPY = num_heads % BETA_ALIGNMENT == 0
    # Batches whose whole beta table fits UB keep every request's sigmoid there instead of reloading it per layer.
    BETA_TABLE = use_replay and batch_size * window_size * num_heads * 6 <= BETA_TABLE_BYTES
    qkv_heads = 3 * num_heads if packed_qkv else num_heads
    k_head_off = num_heads if packed_qkv else 0
    v_head_off = 2 * num_heads if packed_qkv else 0
    PACK_SOURCE = _make_record_pack_source(window_size)
    PREPROCESS_SOURCE = _make_preprocess_source(window_size, use_lower_bound)
    GRAM_SOURCE = _make_gram_source(window_size)
    SOLVE_SOURCE = _make_correction_solve_source(window_size)
    FOLD_SOURCE = _make_fold_source(window_size)
    PUSH_SOURCE = _make_push_source(window_size)
    APPLY_SOURCE = _make_apply_source(window_size)
    source = ""
    gate_token_stride = gate_token_stride or num_heads * HEAD_DIM
    source = source + _source_function(
        "kda_pack_records",
        PACK_SOURCE,
        [("k_bf", "bfloat16_t"), ("k_out_bf", "bfloat16_t")],
    )
    source = source + _source_function(
        "kda_preprocess",
        PREPROCESS_SOURCE,
        [
            ("s_args", "float"),
            ("q_f", "float"),
            ("k_f", "float"),
            ("q_hat", "float"),
            ("k_hat", "float"),
            ("g_raw", "float"),
            ("dt_ub", "float"),
            ("G_ub", "float"),
            ("P_ub", "float"),
        ],
    )
    source = source + _source_function(
        "kda_gram",
        GRAM_SOURCE,
        [
            ("G_ub", "float"),
            ("k_hat", "float"),
            ("q_hat", "float"),
            ("akk", "float"),
            ("aqk", "float"),
            ("diag", "float"),
        ],
    )
    source = source + _source_function(
        "kda_solve",
        SOLVE_SOURCE,
        [
            ("akk", "float"),
            ("aqk", "float"),
            ("diag", "float"),
            *[(f"beta{t}", "float", True) for t in range(window_size)],
            ("v_f", "float"),
            ("Y_ub", "float"),
            ("c_ub", "float"),
            ("o_ub", "float"),
        ],
    )
    FOLD_PARAMS = [
        ("state_fold", "float"),
        ("push_D", "float"),
        ("key_fold", "float"),
        ("correction_fold", "float"),
        ("fold_meta", "int32_t"),
        ("fold_zero", "float"),
    ]
    source = source + _source_function("kda_fold", FOLD_SOURCE, FOLD_PARAMS)
    for short_window in fold_short:
        source = source + _source_function(f"kda_fold_w{short_window}", _make_fold_source(short_window), FOLD_PARAMS)
    source = source + _source_function(
        "kda_push_prepare",
        PUSH_SOURCE,
        [
            ("P_ub", "float"),
            ("decay_fold", "float"),
            ("key_fold", "float"),
            ("push_D", "float"),
            ("t1", "float"),
            ("push_meta", "int32_t"),
        ],
    )
    source = source + _source_function(
        "kda_apply_correction",
        APPLY_SOURCE,
        [
            ("Y_ub", "float"),
            ("correction_fold", "float"),
            ("t1", "float"),
            ("zero", "float"),
            ("push_meta", "int32_t"),
        ],
    )
    total_tokens = T.dynamic("total_tokens")
    record_rows = record_capacity if use_replay else batch_size

    # One body behind two signatures: the stock variant keeps the base ABI, so its launch marshals no replay slots.
    @T.macro
    def _verify_body(
        q_ptr,
        k_ptr,
        v_ptr,
        raw_gate_ptr,
        raw_beta_ptr,
        a_log_ptr,
        dt_bias_ptr,
        checkpoint_ptr,
        correction_ptr,
        key_gate_ptr,
        out_ptr,
        decay_ptr,
        normalized_key_ptr,
        query_start_ptr,
        state_indices_ptr,
        probe_workspace_ptr,
        projection_workspace_ptr,
        replay_rows_ptr,
        replay_lens_ptr,
        lower_bound,
        null_block_id,
    ):
        with T.Kernel(actual_aic) as cube_id:
            # Four L1 checkpoints prefetch two pairs ahead; two slots carry P/Y.
            T.import_source(source)
            P_l1_0 = T.alloc_l1((probe_rows, HEAD_DIM), "float32")
            P_l1_1 = T.alloc_l1((probe_rows, HEAD_DIM), "float32")
            S_l1_0 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_1 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_2 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_3 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            Y_l0_0 = T.alloc_l0c((probe_rows, HEAD_DIM), "float32")
            Y_l0_1 = T.alloc_l0c((probe_rows, HEAD_DIM), "float32")
            a_all_ub = T.alloc_shared((scalar_pitch,), "float32")
            a_exp_all_ub = T.alloc_shared((scalar_pitch,), "float32")
            beta_b_bf = T.alloc_shared((window_size, scalar_pitch), "bfloat16")
            beta_b_f = T.alloc_shared((window_size, scalar_pitch), "float32")
            beta_b_sig = T.alloc_shared((window_size, scalar_pitch), "float32")
            q_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            k_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            v_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            g_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            dt_ub_0 = T.alloc_shared((1, HEAD_DIM), "float32")
            q_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            k_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            v_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            g_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            dt_ub_1 = T.alloc_shared((1, HEAD_DIM), "float32")
            k_out_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            o_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            zero_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            q_f = T.alloc_shared((window_size, HEAD_DIM), "float32")
            k_f = T.alloc_shared((window_size, HEAD_DIM), "float32")
            q_hat = T.alloc_shared((window_size, HEAD_DIM), "float32")
            k_hat = T.alloc_shared((window_size, HEAD_DIM), "float32")
            v_f_0 = T.alloc_shared((window_size, HEAD_DIM), "float32")
            v_f_1 = T.alloc_shared((window_size, HEAD_DIM), "float32")
            g_raw = T.alloc_shared((window_size, HEAD_DIM), "float32")
            G_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            P_ub = T.alloc_shared((probe_rows, HEAD_DIM), "float32")
            Y_ub = T.alloc_shared((probe_rows, HEAD_DIM), "float32")
            c_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            o_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            akk_0 = T.alloc_shared((2 * pair_stride,), "float32")
            aqk_0 = T.alloc_shared((2 * pair_stride,), "float32")
            diag_0 = T.alloc_shared((2 * diag_stride,), "float32")
            akk_1 = T.alloc_shared((2 * pair_stride,), "float32")
            aqk_1 = T.alloc_shared((2 * pair_stride,), "float32")
            diag_1 = T.alloc_shared((2 * diag_stride,), "float32")
            if BETA_TABLE:
                beta_tokens_bf = T.alloc_shared((batch_size * window_size, num_heads), "bfloat16")
                beta_tokens_sig = T.alloc_shared((batch_size * window_size, num_heads), "float32")
            decay_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            key_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            if use_replay:
                replay_rows_ub = T.alloc_shared((batch_size,), "int32")
                replay_lens_ub = T.alloc_shared((batch_size,), "int32")
                # Two task slots of two windows rotate; folded rows go straight back to GM for the Cube's unfolded GEMM.
                state_fold_0 = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
                state_fold_1 = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
                state_fold_2 = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
                state_fold_3 = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
                # The pending record lives per slot: pair p-1's solve applies its correction while pair p loads its own.
                correction_fold_0 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                correction_fold_1 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                decay_fold = T.alloc_shared((window_size, HEAD_DIM), record_dtype)
                normalized_key_fold = T.alloc_shared((window_size, HEAD_DIM), record_dtype)
                decay_fold_f32 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                key_fold_f32 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                push_D = T.alloc_shared((HEAD_DIM,), "float32")
                # apply gathers one 64-lane vector per probe row, so t1 is padded to full vectors plus one tail vector.
                t1_row = (window_size + 7) // 8 * 8
                t1_0 = T.alloc_shared((2 * window_size * t1_row + 64,), "float32")
                t1_1 = T.alloc_shared((2 * window_size * t1_row + 64,), "float32")
                fold_meta = T.alloc_shared((4,), "int32")
                push_meta_0 = T.alloc_shared((4,), "int32")
                push_meta_1 = T.alloc_shared((4,), "int32")
                # Zero key rows for the positions a short fold does not use.
                fold_zero = T.alloc_shared((HEAD_DIM,), "float32")
            s_args = T.alloc_shared((16,), "float32")
            s_meta = T.alloc_shared((16,), "int32")
            my_pairs = base_pairs + T.if_then_else(cube_id < rem_pairs, 1, 0)
            # Stripe pairs across cores so a short active prefix in a padded graph
            # uses all available cores. Cube and Vector must walk the same stripe.
            pair_start, pair_step = cube_id, num_cube_cores
            with T.Cube():
                # FIX completion releases each accumulator before the next GEMM.
                T.ascend_set_flag("FIX_M", 0)
                T.ascend_set_flag("FIX_M", 1)
                t0 = 2 * pair_start
                pt0_0 = t0
                _prefetch_state(
                    checkpoint_ptr,
                    state_indices_ptr,
                    pt0_0,
                    S_l1_0,
                    num_heads,
                    state_row_stride,
                    null_block_id,
                )
                pt1_0 = t0 + 1
                if even_tasks or pt1_0 < total_tasks:
                    _prefetch_state(
                        checkpoint_ptr,
                        state_indices_ptr,
                        pt1_0,
                        S_l1_1,
                        num_heads,
                        state_row_stride,
                        null_block_id,
                    )
                if use_replay:
                    # The fold's GM writeback waits on MTE2, so this token means "both tiles landed".
                    T.ascend_cross_core_set_flag(2, "PIPE_MTE2", 6)
                if my_pairs > 1:
                    t1 = t0 + 2 * pair_step
                    pt0_1 = t1
                    _prefetch_state(
                        checkpoint_ptr,
                        state_indices_ptr,
                        pt0_1,
                        S_l1_2,
                        num_heads,
                        state_row_stride,
                        null_block_id,
                    )
                    pt1_1 = t1 + 1
                    if even_tasks or pt1_1 < total_tasks:
                        _prefetch_state(
                            checkpoint_ptr,
                            state_indices_ptr,
                            pt1_1,
                            S_l1_3,
                            num_heads,
                            state_row_stride,
                            null_block_id,
                        )
                    if use_replay:
                        T.ascend_cross_core_set_flag(2, "PIPE_MTE2", 6)
                for p in T.serial(my_pairs):
                    buffer_slot = p % 2
                    t0 = 2 * (pair_start + pair_step * p)
                    tid0 = t0
                    tid1 = t0 + 1
                    s0 = state_indices_ptr[tid0 // num_heads]
                    valid0 = s0 > null_block_id
                    valid1 = (
                        state_indices_ptr[tid1 // num_heads] > null_block_id
                        if even_tasks
                        else T.if_then_else(
                            tid1 < total_tasks,
                            state_indices_ptr[T.min(tid1, total_tasks - 1) // num_heads] > null_block_id,
                            False,
                        )
                    )
                    if buffer_slot == 0:
                        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 0)
                    else:
                        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 1)
                    if valid0:
                        T.copy(probe_workspace_ptr[cube_id * 2, buffer_slot, 0:probe_rows, 0:HEAD_DIM], P_l1_0)
                        T.ascend_set_flag("MTE2_MTE1", 0)
                    if valid1:
                        T.copy(probe_workspace_ptr[cube_id * 2 + 1, buffer_slot, 0:probe_rows, 0:HEAD_DIM], P_l1_1)
                        T.ascend_set_flag("MTE2_MTE1", 1)
                    if valid0:
                        T.ascend_wait_flag("MTE2_MTE1", 0)
                        T.ascend_wait_flag("FIX_M", 0)
                        if buffer_slot == 0:
                            T.gemm(P_l1_0, S_l1_0, Y_l0_0, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(P_l1_0, S_l1_2, Y_l0_0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("MTE1_MTE2", 0)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                    # The tile this GEMM just released is refilled for pair p+2.
                    if p + 2 < my_pairs:
                        ntid0 = t0 + 4 * pair_step
                        if buffer_slot == 0:
                            _prefetch_state(
                                checkpoint_ptr,
                                state_indices_ptr,
                                ntid0,
                                S_l1_0,
                                num_heads,
                                state_row_stride,
                                null_block_id,
                            )
                        else:
                            _prefetch_state(
                                checkpoint_ptr,
                                state_indices_ptr,
                                ntid0,
                                S_l1_2,
                                num_heads,
                                state_row_stride,
                                null_block_id,
                            )
                    if valid0:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(Y_l0_0, projection_workspace_ptr[cube_id * 2, buffer_slot, 0:probe_rows, 0:HEAD_DIM])
                        T.ascend_set_flag("FIX_M", 0)
                    if valid1:
                        T.ascend_wait_flag("MTE2_MTE1", 1)
                        T.ascend_wait_flag("FIX_M", 1)
                        if buffer_slot == 0:
                            T.gemm(P_l1_1, S_l1_1, Y_l0_1, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(P_l1_1, S_l1_3, Y_l0_1, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("MTE1_MTE2", 1)
                        T.ascend_set_flag("M_FIX", 1)
                        T.ascend_wait_flag("MTE1_MTE2", 1)
                    if p + 2 < my_pairs:
                        ntid1 = t0 + 4 * pair_step + 1
                        if even_tasks or ntid1 < total_tasks:
                            if buffer_slot == 0:
                                _prefetch_state(
                                    checkpoint_ptr,
                                    state_indices_ptr,
                                    ntid1,
                                    S_l1_1,
                                    num_heads,
                                    state_row_stride,
                                    null_block_id,
                                )
                            else:
                                _prefetch_state(
                                    checkpoint_ptr,
                                    state_indices_ptr,
                                    ntid1,
                                    S_l1_3,
                                    num_heads,
                                    state_row_stride,
                                    null_block_id,
                                )
                        # One token per pair even without its second task: each AIV consumes one per iteration.
                        if use_replay:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE2", 6)
                    if valid1:
                        T.ascend_wait_flag("M_FIX", 1)
                        T.copy(Y_l0_1, projection_workspace_ptr[cube_id * 2 + 1, buffer_slot, 0:probe_rows, 0:HEAD_DIM])
                        T.ascend_set_flag("FIX_M", 1)
                    if buffer_slot == 0:
                        T.ascend_cross_core_set_flag(2, "PIPE_FIX", 2)
                    else:
                        T.ascend_cross_core_set_flag(2, "PIPE_FIX", 3)
                T.ascend_wait_flag("FIX_M", 0)
                T.ascend_wait_flag("FIX_M", 1)
            with T.Vector(2) as vector_id:
                # Keep per-layer UB state independent on the two physical AIVs.
                q_hat[0, 0] = T.float32(0.0)
                k_hat[0, 0] = T.float32(0.0)
                G_ub[0, 0] = T.float32(0.0)
                akk_0[0] = T.float32(0.0)
                aqk_0[0] = T.float32(0.0)
                diag_0[0] = T.float32(0.0)
                akk_1[0] = T.float32(0.0)
                aqk_1[0] = T.float32(0.0)
                diag_1[0] = T.float32(0.0)
                if use_lower_bound:
                    s_args[1] = lower_bound
                else:
                    s_args[1] = T.float32(0.0)
                s_meta[0] = T.int32(-1)
                s_meta[1] = T.int32(0)
                s_meta[2] = T.int32(0)
                if scalar_pitch != num_heads:
                    _fill(a_all_ub, 0)
                    _fill(beta_b_bf, 0)
                    T.ascend_set_flag("V_MTE2", 5)
                    T.ascend_wait_flag("V_MTE2", 5)
                T.copy(a_log_ptr[0:num_heads], a_all_ub[0:num_heads])
                T.ascend_set_flag("MTE2_V", 3)
                if 2 * window_size < probe_rows:
                    _fill(P_ub, T.float32(0.0))
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("V_MTE2", 2)
                T.ascend_set_flag("V_MTE2", 1)
                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_set_flag("MTE3_V", 1)
                T.ascend_set_flag("MTE3_V", 2)
                T.ascend_set_flag("MTE3_V", 3)
                T.ascend_set_flag("S_V", 3)
                T.ascend_set_flag("S_V", 4)
                tid_init = 2 * cube_id + vector_id
                if even_tasks or tid_init < total_tasks:
                    b_init = tid_init // num_heads
                    h_init = tid_init % num_heads
                    s_init = state_indices_ptr[b_init]
                    if s_init > null_block_id:
                        bos_init = query_start_ptr[b_init]
                        qlen_init = query_start_ptr[b_init + 1] - bos_init
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.copy(dt_bias_ptr[h_init : h_init + 1, 0:HEAD_DIM], dt_ub_0)
                        if qlen_init == window_size:
                            T.copy(q_ptr[0, bos_init : bos_init + window_size, h_init, 0:HEAD_DIM], q_bf_0)
                            T.copy(k_ptr[0, bos_init : bos_init + window_size, h_init + k_head_off, 0:HEAD_DIM], k_bf_0)
                            T.copy(v_ptr[0, bos_init : bos_init + window_size, h_init + v_head_off, 0:HEAD_DIM], v_bf_0)
                            T.copy(raw_gate_ptr[0, bos_init : bos_init + window_size, h_init, 0:HEAD_DIM], g_bf_0)
                        else:
                            _fill(q_bf_0, 0)
                            _fill(k_bf_0, 0)
                            _fill(v_bf_0, 0)
                            _fill(g_bf_0, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            for t in T.serial(window_size):
                                if t < qlen_init:
                                    T.copy(q_ptr[0, bos_init + t, h_init, 0:HEAD_DIM], q_bf_0[t, 0:HEAD_DIM])
                                    T.copy(
                                        k_ptr[0, bos_init + t, h_init + k_head_off, 0:HEAD_DIM], k_bf_0[t, 0:HEAD_DIM]
                                    )
                                    T.copy(
                                        v_ptr[0, bos_init + t, h_init + v_head_off, 0:HEAD_DIM], v_bf_0[t, 0:HEAD_DIM]
                                    )
                                    T.copy(raw_gate_ptr[0, bos_init + t, h_init, 0:HEAD_DIM], g_bf_0[t, 0:HEAD_DIM])
                        T.ascend_set_flag("MTE2_V", 0)
                        if BETA_BLOCK_COPY and qlen_init == window_size:
                            T.copy(
                                raw_beta_ptr[0, bos_init : bos_init + window_size, 0:num_heads],
                                beta_b_bf[:, 0:num_heads],
                            )
                        else:
                            _fill(beta_b_bf, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            with T.SimtVF(threads=simt_threads):
                                for i in T.Parallel(window_size * num_heads):
                                    t, h = i // num_heads, i % num_heads
                                    beta_b_bf[t, h] = T.if_then_else(
                                        t < qlen_init,
                                        T.Cast("bfloat16", raw_beta_ptr[0, bos_init + t, h]),
                                        T.Cast("bfloat16", 0.0),
                                    )
                        T.ascend_set_flag("MTE2_V", 4)
                        s_meta[0] = b_init
                        if not BETA_TABLE:
                            s_meta[2] = T.int32(1)
                T.ascend_wait_flag("MTE2_V", 3)
                _exp(a_exp_all_ub, a_all_ub)
                T.ascend_set_flag("V_S", 0)
                T.ascend_wait_flag("V_S", 0)
                if use_replay:
                    T.copy(replay_rows_ptr[0:batch_size], replay_rows_ub[0:batch_size])
                    T.copy(replay_lens_ptr[0:batch_size], replay_lens_ub[0:batch_size])
                    # The Scalar reads these buffers per task, so it waits on MTE2_S too.
                    T.ascend_set_flag("MTE2_V", 7)
                    T.ascend_set_flag("MTE2_S", 7)
                    T.ascend_wait_flag("MTE2_V", 7)
                    T.ascend_wait_flag("MTE2_S", 7)
                    if BETA_TABLE:
                        beta_tokens = query_start_ptr[batch_size]
                        if BETA_BLOCK_COPY:
                            T.copy(
                                raw_beta_ptr[0, 0:beta_tokens, 0:num_heads],
                                beta_tokens_bf[0:beta_tokens, 0:num_heads],
                            )
                        else:
                            # A strided 2D copy needs 32-byte rows; gather instead.
                            _fill(beta_tokens_bf, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            with T.SimtVF(threads=simt_threads):
                                for i in T.Parallel(batch_size * window_size * num_heads):
                                    tok, h = i // num_heads, i % num_heads
                                    beta_tokens_bf[tok, h] = T.if_then_else(
                                        tok < beta_tokens,
                                        T.Cast("bfloat16", raw_beta_ptr[0, tok, h]),
                                        T.Cast("bfloat16", 0.0),
                                    )
                        T.ascend_set_flag("MTE2_V", 8)
                        T.ascend_wait_flag("MTE2_V", 8)
                        _cast(beta_tokens_sig, beta_tokens_bf, batch_size * window_size * num_heads)
                        _sigmoid(beta_tokens_sig, beta_tokens_sig)
                        # Drain the VF: a sync only orders it when it follows the call directly.
                        T.ascend_pipe_barrier("PIPE_ALL")
                    # Prime every checkpoint stream flag so the first loads never wait.
                    T.ascend_set_flag("MTE3_MTE2", 0)
                    T.ascend_set_flag("MTE3_MTE2", 1)
                    T.ascend_set_flag("MTE3_MTE2", 2)
                    T.ascend_set_flag("MTE3_MTE2", 3)
                    _fill(fold_zero, T.float32(0.0))
                # Ids 2/3 belong to the Cube-to-Vector projection barrier; the checkpoint tokens take 6.
                for step in T.serial(my_pairs + 1):
                    # The push reloads record buffers the previous step's correction apply read on the V pipe.
                    if step > 0:
                        T.ascend_wait_flag("V_MTE2", 3)
                    if step < my_pairs:
                        cur_slot = step % 2
                        cur_tid = 2 * (pair_start + pair_step * step) + vector_id
                        cur_in_bounds = True if even_tasks else cur_tid < total_tasks
                        if cur_in_bounds:
                            current_request = cur_tid // num_heads
                            current_head = cur_tid % num_heads
                            current_page = state_indices_ptr[current_request]
                            current_start = query_start_ptr[current_request]
                            current_length = query_start_ptr[current_request + 1] - current_start
                            if current_page > null_block_id:
                                s_args[0] = a_exp_all_ub[current_head]
                                if cur_slot == 0:
                                    T.ascend_wait_flag("MTE2_V", 0)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_pack_records",
                                            T.access_ptr(k_bf_0, "rw"),
                                            T.access_ptr(k_out_bf, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_0, window_size * HEAD_DIM)
                                    _cast(k_f, k_bf_0, window_size * HEAD_DIM)
                                    T.ascend_wait_flag("S_V", 3)
                                    _cast(v_f_0, v_bf_0, window_size * HEAD_DIM)
                                    _cast(g_raw, g_bf_0, window_size * HEAD_DIM)
                                else:
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_pack_records",
                                            T.access_ptr(k_bf_1, "rw"),
                                            T.access_ptr(k_out_bf, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_1, window_size * HEAD_DIM)
                                    _cast(k_f, k_bf_1, window_size * HEAD_DIM)
                                    T.ascend_wait_flag("S_V", 4)
                                    _cast(v_f_1, v_bf_1, window_size * HEAD_DIM)
                                    _cast(g_raw, g_bf_1, window_size * HEAD_DIM)
                                T.ascend_wait_flag("V_MTE3", 0)
                                if current_length == window_size:
                                    T.copy(
                                        k_out_bf,
                                        key_gate_ptr[
                                            replay_rows_ub[current_request] if use_replay else current_request,
                                            current_head,
                                            0:window_size,
                                            0:HEAD_DIM,
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < current_length:
                                            T.copy(
                                                k_out_bf[t, 0:HEAD_DIM],
                                                key_gate_ptr[
                                                    replay_rows_ub[current_request] if use_replay else current_request,
                                                    current_head,
                                                    t,
                                                    0:HEAD_DIM,
                                                ],
                                            )
                                T.ascend_set_flag("MTE3_V", 0)
                        if step + 1 < my_pairs:
                            next_tid = 2 * (pair_start + pair_step * (step + 1)) + vector_id
                            if even_tasks or next_tid < total_tasks:
                                next_request = next_tid // num_heads
                                next_head = next_tid % num_heads
                                next_page = state_indices_ptr[next_request]
                                if next_page > null_block_id:
                                    next_start = query_start_ptr[next_request]
                                    next_length = query_start_ptr[next_request + 1] - next_start
                                    if cur_slot == 0:
                                        T.ascend_wait_flag("V_MTE2", 2)
                                        T.copy(dt_bias_ptr[next_head : next_head + 1, 0:HEAD_DIM], dt_ub_1)
                                        if next_length == window_size:
                                            T.copy(
                                                q_ptr[0, next_start : next_start + window_size, next_head, 0:HEAD_DIM],
                                                q_bf_1,
                                            )
                                            T.copy(
                                                k_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + k_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                k_bf_1,
                                            )
                                            T.copy(
                                                v_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + v_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                v_bf_1,
                                            )
                                            T.copy(
                                                raw_gate_ptr[
                                                    0, next_start : next_start + window_size, next_head, 0:HEAD_DIM
                                                ],
                                                g_bf_1,
                                            )
                                        else:
                                            _fill(q_bf_1, 0)
                                            _fill(k_bf_1, 0)
                                            _fill(v_bf_1, 0)
                                            _fill(g_bf_1, 0)
                                            T.ascend_set_flag("V_MTE2", 5)
                                            T.ascend_wait_flag("V_MTE2", 5)
                                            for t in T.serial(window_size):
                                                if t < next_length:
                                                    T.copy(
                                                        q_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        q_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        k_ptr[0, next_start + t, next_head + k_head_off, 0:HEAD_DIM],
                                                        k_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        v_ptr[0, next_start + t, next_head + v_head_off, 0:HEAD_DIM],
                                                        v_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        raw_gate_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        g_bf_1[t, 0:HEAD_DIM],
                                                    )
                                        T.ascend_set_flag("MTE2_V", 2)
                                    else:
                                        T.ascend_wait_flag("V_MTE2", 0)
                                        T.copy(dt_bias_ptr[next_head : next_head + 1, 0:HEAD_DIM], dt_ub_0)
                                        if next_length == window_size:
                                            T.copy(
                                                q_ptr[0, next_start : next_start + window_size, next_head, 0:HEAD_DIM],
                                                q_bf_0,
                                            )
                                            T.copy(
                                                k_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + k_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                k_bf_0,
                                            )
                                            T.copy(
                                                v_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + v_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                v_bf_0,
                                            )
                                            T.copy(
                                                raw_gate_ptr[
                                                    0, next_start : next_start + window_size, next_head, 0:HEAD_DIM
                                                ],
                                                g_bf_0,
                                            )
                                        else:
                                            _fill(q_bf_0, 0)
                                            _fill(k_bf_0, 0)
                                            _fill(v_bf_0, 0)
                                            _fill(g_bf_0, 0)
                                            T.ascend_set_flag("V_MTE2", 5)
                                            T.ascend_wait_flag("V_MTE2", 5)
                                            for t in T.serial(window_size):
                                                if t < next_length:
                                                    T.copy(
                                                        q_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        q_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        k_ptr[0, next_start + t, next_head + k_head_off, 0:HEAD_DIM],
                                                        k_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        v_ptr[0, next_start + t, next_head + v_head_off, 0:HEAD_DIM],
                                                        v_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        raw_gate_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        g_bf_0[t, 0:HEAD_DIM],
                                                    )
                                        T.ascend_set_flag("MTE2_V", 0)
                        if cur_in_bounds:
                            current_request = cur_tid // num_heads
                            current_head = cur_tid % num_heads
                            current_page = state_indices_ptr[current_request]
                            current_start = query_start_ptr[current_request]
                            current_length = query_start_ptr[current_request + 1] - current_start
                            if use_replay:
                                # Defined in the consuming block: a sibling block's variable is outside this TIR frame.
                                fold_record = replay_rows_ub[current_request]
                                fold_len = T.min(replay_lens_ub[current_request], window_size)
                                has_replay = (fold_record >= 0) & (fold_len > 0) & (current_page > null_block_id)
                            if current_page > null_block_id:
                                T.ascend_wait_flag("MTE3_V", 1)
                                T.ascend_wait_flag("MTE3_V", 3)
                                if cur_slot == 0:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_preprocess",
                                            T.access_ptr(s_args, "rw"),
                                            T.access_ptr(q_f, "rw"),
                                            T.access_ptr(k_f, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(g_raw, "rw"),
                                            T.access_ptr(dt_ub_0, "rw"),
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(P_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE2", 0)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_preprocess",
                                            T.access_ptr(s_args, "rw"),
                                            T.access_ptr(q_f, "rw"),
                                            T.access_ptr(k_f, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(g_raw, "rw"),
                                            T.access_ptr(dt_ub_1, "rw"),
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(P_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE2", 2)
                                if use_replay:
                                    if has_replay:
                                        # Scale the probes by the fold's total decay; record its low-rank term.
                                        if cur_slot == 0:
                                            _push_task(
                                                P_ub,
                                                decay_ptr,
                                                normalized_key_ptr,
                                                correction_ptr,
                                                correction_fold_0,
                                                fold_record,
                                                current_head,
                                                decay_fold,
                                                normalized_key_fold,
                                                decay_fold_f32,
                                                key_fold_f32,
                                                push_D,
                                                t1_0,
                                                push_meta_0,
                                                fold_len,
                                            )
                                        else:
                                            _push_task(
                                                P_ub,
                                                decay_ptr,
                                                normalized_key_ptr,
                                                correction_ptr,
                                                correction_fold_1,
                                                fold_record,
                                                current_head,
                                                decay_fold,
                                                normalized_key_fold,
                                                decay_fold_f32,
                                                key_fold_f32,
                                                push_D,
                                                t1_1,
                                                push_meta_1,
                                                fold_len,
                                            )
                                T.ascend_set_flag("V_MTE3", 1)
                                T.ascend_wait_flag("V_MTE3", 1)
                                T.copy(
                                    P_ub,
                                    probe_workspace_ptr[cube_id * 2 + vector_id, cur_slot, 0:probe_rows, 0:HEAD_DIM],
                                )
                                T.ascend_set_flag("MTE3_V", 1)
                                if cur_slot == 0:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                else:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                # V_MTE3 1 covers all preprocessing outputs. MTE3_V 3 protects
                                # the source buffers until the next request can overwrite them.
                                record_row = replay_rows_ub[current_request] if use_replay else current_request
                                if fp32_records:
                                    _store_record(G_ub, decay_ptr, record_row, current_head, current_length)
                                    _store_record(k_hat, normalized_key_ptr, record_row, current_head, current_length)
                                else:
                                    _cast(decay_bf, G_ub, window_size * HEAD_DIM)
                                    T.ascend_set_flag("V_MTE3", 6)
                                    T.ascend_wait_flag("V_MTE3", 6)
                                    _store_record(decay_bf, decay_ptr, record_row, current_head, current_length)
                                    _cast(key_bf, k_hat, window_size * HEAD_DIM)
                                    T.ascend_set_flag("V_MTE3", 6)
                                    T.ascend_wait_flag("V_MTE3", 6)
                                    _store_record(key_bf, normalized_key_ptr, record_row, current_head, current_length)
                                T.ascend_set_flag("MTE3_V", 3)
                            else:
                                if cur_slot == 0:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                else:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                if s_meta[1] == T.int32(0):
                                    _fill(zero_bf, 0)
                                    T.ascend_set_flag("V_MTE3", 4)
                                    T.ascend_wait_flag("V_MTE3", 4)
                                    s_meta[1] = T.int32(1)
                                if current_length == window_size:
                                    T.copy(
                                        zero_bf,
                                        out_ptr[
                                            0, current_start : current_start + window_size, current_head, 0:HEAD_DIM
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < current_length:
                                            T.copy(
                                                zero_bf[t, 0:HEAD_DIM],
                                                out_ptr[0, current_start + t, current_head, 0:HEAD_DIM],
                                            )
                        elif cur_slot == 0:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                        else:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                    if step == 0:
                        if s_meta[2] == T.int32(1):
                            T.ascend_wait_flag("MTE2_V", 4)
                            _cast(beta_b_f, beta_b_bf, window_size * scalar_pitch)
                            _sigmoid(beta_b_sig, beta_b_f)
                    if step > 0:
                        prev_p = step - 1
                        prev_slot = prev_p % 2
                        prev_tid = 2 * (pair_start + pair_step * prev_p) + vector_id
                        if prev_slot == 0:
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 2)
                        else:
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 3)
                        if even_tasks or prev_tid < total_tasks:
                            previous_request = prev_tid // num_heads
                            previous_head = prev_tid % num_heads
                            previous_page = state_indices_ptr[previous_request]
                            if previous_page > null_block_id:
                                previous_start = query_start_ptr[previous_request]
                                previous_length = query_start_ptr[previous_request + 1] - previous_start
                                previous_record = previous_request
                                if use_replay:
                                    previous_record = replay_rows_ub[previous_request]
                                T.ascend_wait_flag("V_MTE2", 1)
                                T.copy(
                                    projection_workspace_ptr[
                                        cube_id * 2 + vector_id, prev_slot, 0:probe_rows, 0:HEAD_DIM
                                    ],
                                    Y_ub,
                                )
                                T.ascend_set_flag("MTE2_V", 1)
                                T.ascend_wait_flag("MTE2_V", 1)
                                T.ascend_wait_flag("MTE3_V", 2)
                                if prev_slot == 0:
                                    T.ascend_wait_flag("V_S", 3)
                                else:
                                    T.ascend_wait_flag("V_S", 4)
                                if use_replay:
                                    # Add the pushed rank-len term before the solve; V_MTE3 above drained its writer.
                                    prev_len = T.min(replay_lens_ub[previous_request], window_size)
                                    if (replay_rows_ub[previous_request] >= 0) & (prev_len > 0):
                                        if prev_slot == 0:
                                            T.evaluate(
                                                T.call_extern(
                                                    "handle",
                                                    "kda_apply_correction",
                                                    T.access_ptr(Y_ub, "rw"),
                                                    T.access_ptr(correction_fold_0, "rw"),
                                                    T.access_ptr(t1_0, "rw"),
                                                    T.access_ptr(fold_zero, "r"),
                                                    T.access_ptr(push_meta_0, "rw"),
                                                )
                                            )
                                        else:
                                            T.evaluate(
                                                T.call_extern(
                                                    "handle",
                                                    "kda_apply_correction",
                                                    T.access_ptr(Y_ub, "rw"),
                                                    T.access_ptr(correction_fold_1, "rw"),
                                                    T.access_ptr(t1_1, "rw"),
                                                    T.access_ptr(fold_zero, "r"),
                                                    T.access_ptr(push_meta_1, "rw"),
                                                )
                                            )
                                if not BETA_TABLE and s_meta[0] != previous_request:
                                    T.ascend_set_flag("V_MTE2", 4)
                                    T.ascend_wait_flag("V_MTE2", 4)
                                    if BETA_BLOCK_COPY and previous_length == window_size:
                                        T.copy(
                                            raw_beta_ptr[0, previous_start : previous_start + window_size, 0:num_heads],
                                            beta_b_bf[:, 0:num_heads],
                                        )
                                    else:
                                        _fill(beta_b_bf, 0)
                                        T.ascend_set_flag("V_MTE2", 5)
                                        T.ascend_wait_flag("V_MTE2", 5)
                                        with T.SimtVF(threads=simt_threads):
                                            for i in T.Parallel(window_size * num_heads):
                                                t, h = i // num_heads, i % num_heads
                                                beta_b_bf[t, h] = T.if_then_else(
                                                    t < previous_length,
                                                    T.Cast("bfloat16", raw_beta_ptr[0, previous_start + t, h]),
                                                    T.Cast("bfloat16", 0.0),
                                                )
                                    T.ascend_set_flag("MTE2_V", 4)
                                    T.ascend_wait_flag("MTE2_V", 4)
                                    _cast(beta_b_f, beta_b_bf, window_size * scalar_pitch)
                                    _sigmoid(beta_b_sig, beta_b_f)
                                    T.ascend_set_flag("V_S", 0)
                                    T.ascend_wait_flag("V_S", 0)
                                    s_meta[0] = previous_request
                                # By value: the Scalar-written beta_cur buffer raced the solve's read of it.
                                beta_args = [
                                    T.if_then_else(
                                        t < previous_length,
                                        beta_tokens_sig[
                                            T.min(previous_start + t, batch_size * window_size - 1), previous_head
                                        ]
                                        if BETA_TABLE
                                        else beta_b_sig[t, previous_head],
                                        T.float32(0.0),
                                    )
                                    for t in range(window_size)
                                ]
                                if prev_slot == 0:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_solve",
                                            T.access_ptr(akk_0, "rw"),
                                            T.access_ptr(aqk_0, "rw"),
                                            T.access_ptr(diag_0, "rw"),
                                            *beta_args,
                                            T.access_ptr(v_f_0, "rw"),
                                            T.access_ptr(Y_ub, "rw"),
                                            T.access_ptr(c_ub, "rw"),
                                            T.access_ptr(o_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("S_V", 3)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_solve",
                                            T.access_ptr(akk_1, "rw"),
                                            T.access_ptr(aqk_1, "rw"),
                                            T.access_ptr(diag_1, "rw"),
                                            *beta_args,
                                            T.access_ptr(v_f_1, "rw"),
                                            T.access_ptr(Y_ub, "rw"),
                                            T.access_ptr(c_ub, "rw"),
                                            T.access_ptr(o_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("S_V", 4)
                                T.ascend_set_flag("V_MTE2", 1)
                                T.ascend_set_flag("V_MTE3", 2)
                                _cast(o_bf, o_ub, window_size * HEAD_DIM)
                                T.ascend_set_flag("V_MTE3", 3)
                                T.ascend_wait_flag("V_MTE3", 2)
                                if previous_length == window_size:
                                    T.copy(
                                        c_ub, correction_ptr[previous_record, previous_head, 0:window_size, 0:HEAD_DIM]
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < previous_length:
                                            T.copy(
                                                c_ub[t, 0:HEAD_DIM],
                                                correction_ptr[previous_record, previous_head, t, 0:HEAD_DIM],
                                            )
                                T.ascend_wait_flag("V_MTE3", 3)
                                if previous_length == window_size:
                                    T.copy(
                                        o_bf,
                                        out_ptr[
                                            0, previous_start : previous_start + window_size, previous_head, 0:HEAD_DIM
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < previous_length:
                                            T.copy(
                                                o_bf[t, 0:HEAD_DIM],
                                                out_ptr[0, previous_start + t, previous_head, 0:HEAD_DIM],
                                            )
                                T.ascend_set_flag("MTE3_V", 2)
                    T.ascend_set_flag("V_MTE2", 3)
                    if step < my_pairs:
                        cur_slot_g = step % 2
                        cur_tid_g = 2 * (pair_start + pair_step * step) + vector_id
                        if use_replay:
                            # One Cube token per pair: its GM read landed, so the fold's writeback cannot overwrite it.
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE3", 6)
                        if even_tasks or cur_tid_g < total_tasks:
                            if state_indices_ptr[cur_tid_g // num_heads] > null_block_id:
                                if cur_slot_g == 0:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_gram",
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(akk_0, "rw"),
                                            T.access_ptr(aqk_0, "rw"),
                                            T.access_ptr(diag_0, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_S", 3)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_gram",
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(akk_1, "rw"),
                                            T.access_ptr(aqk_1, "rw"),
                                            T.access_ptr(diag_1, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_S", 4)
                            if use_replay:
                                # Recompute: values assigned inside an earlier `if` region are immutable outside it.
                                fold_request_g = cur_tid_g // num_heads
                                fold_head_g = cur_tid_g % num_heads
                                fold_page_g = state_indices_ptr[fold_request_g]
                                fold_len_g = T.min(replay_lens_ub[fold_request_g], window_size)
                                has_replay_g = (
                                    (replay_rows_ub[fold_request_g] >= 0)
                                    & (fold_len_g > 0)
                                    & (fold_page_g > null_block_id)
                                )
                                if has_replay_g:
                                    # Loads issued before _push_task hang the kernel on 950DT, so they stay here.
                                    fold_state_row_g = fold_page_g * state_row_stride + fold_head_g * HEAD_DIM
                                    fold_case = step % 2
                                    if fold_case == 0:
                                        if cur_slot_g == 0:
                                            _fold_task(
                                                checkpoint_ptr,
                                                fold_state_row_g,
                                                state_fold_0,
                                                state_fold_1,
                                                0,
                                                1,
                                                correction_fold_0,
                                                fold_meta,
                                                push_D,
                                                key_fold_f32,
                                                fold_zero,
                                                fold_len_g,
                                            )
                                        else:
                                            _fold_task(
                                                checkpoint_ptr,
                                                fold_state_row_g,
                                                state_fold_0,
                                                state_fold_1,
                                                0,
                                                1,
                                                correction_fold_1,
                                                fold_meta,
                                                push_D,
                                                key_fold_f32,
                                                fold_zero,
                                                fold_len_g,
                                            )
                                    elif fold_case == 1:
                                        if cur_slot_g == 0:
                                            _fold_task(
                                                checkpoint_ptr,
                                                fold_state_row_g,
                                                state_fold_2,
                                                state_fold_3,
                                                2,
                                                3,
                                                correction_fold_0,
                                                fold_meta,
                                                push_D,
                                                key_fold_f32,
                                                fold_zero,
                                                fold_len_g,
                                            )
                                        else:
                                            _fold_task(
                                                checkpoint_ptr,
                                                fold_state_row_g,
                                                state_fold_2,
                                                state_fold_3,
                                                2,
                                                3,
                                                correction_fold_1,
                                                fold_meta,
                                                push_D,
                                                key_fold_f32,
                                                fold_zero,
                                                fold_len_g,
                                            )
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("V_MTE2", 2)
                T.ascend_wait_flag("V_MTE2", 1)
                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("S_V", 3)
                T.ascend_wait_flag("S_V", 4)

    @T.prim_func
    def kda_recoverssm_verify_cube(
        q_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        k_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        v_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        raw_gate_ptr: T.StridedTensor(  # type: ignore[valid-type]
            (1, total_tokens, num_heads, HEAD_DIM),
            (total_tokens * gate_token_stride, gate_token_stride, HEAD_DIM, 1),
            "bfloat16",
        ),
        raw_beta_ptr: T.StridedTensor(  # type: ignore[valid-type]
            (1, total_tokens, num_heads), (total_tokens * beta_token_stride, beta_token_stride, 1), "bfloat16"
        ),
        a_log_ptr: T.Tensor((num_heads,), "float32"),  # type: ignore[valid-type]
        dt_bias_ptr: T.Tensor((num_heads, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        checkpoint_ptr: T.Tensor((state_total_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        correction_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        key_gate_ptr: T.Tensor((batch_size, num_heads, window_size, 2 * HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        out_ptr: T.Tensor((1, total_tokens, num_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        decay_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), record_dtype),  # type: ignore[valid-type]
        normalized_key_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), record_dtype),  # type: ignore[valid-type]
        query_start_ptr: T.Tensor((batch_size + 1,), "int32"),  # type: ignore[valid-type]
        state_indices_ptr: T.StridedTensor((batch_size,), (index_stride,), "int32"),  # type: ignore[valid-type]
        probe_workspace_ptr: T.Tensor((actual_aic * 2, 2, probe_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        projection_workspace_ptr: T.Tensor((actual_aic * 2, 2, probe_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        lower_bound: T.float32,
        null_block_id: T.int32,
    ):
        # The replay slots are never read without replay; any int32 row tensor satisfies the body's unused parameters.
        _verify_body(
            q_ptr,
            k_ptr,
            v_ptr,
            raw_gate_ptr,
            raw_beta_ptr,
            a_log_ptr,
            dt_bias_ptr,
            checkpoint_ptr,
            correction_ptr,
            key_gate_ptr,
            out_ptr,
            decay_ptr,
            normalized_key_ptr,
            query_start_ptr,
            state_indices_ptr,
            probe_workspace_ptr,
            projection_workspace_ptr,
            state_indices_ptr,
            state_indices_ptr,
            lower_bound,
            null_block_id,
        )

    if not use_replay:
        return kda_recoverssm_verify_cube

    @T.prim_func
    def kda_recoverssm_verify_cube_replay(
        q_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        k_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        v_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        raw_gate_ptr: T.StridedTensor(  # type: ignore[valid-type]
            (1, total_tokens, num_heads, HEAD_DIM),
            (total_tokens * gate_token_stride, gate_token_stride, HEAD_DIM, 1),
            "bfloat16",
        ),
        raw_beta_ptr: T.StridedTensor(  # type: ignore[valid-type]
            (1, total_tokens, num_heads), (total_tokens * beta_token_stride, beta_token_stride, 1), "bfloat16"
        ),
        a_log_ptr: T.Tensor((num_heads,), "float32"),  # type: ignore[valid-type]
        dt_bias_ptr: T.Tensor((num_heads, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        checkpoint_ptr: T.Tensor((state_total_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        correction_ptr: T.Tensor((record_rows, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        key_gate_ptr: T.Tensor((record_rows, num_heads, window_size, 2 * HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        out_ptr: T.Tensor((1, total_tokens, num_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        decay_ptr: T.Tensor((record_rows, num_heads, window_size, HEAD_DIM), record_dtype),  # type: ignore[valid-type]
        normalized_key_ptr: T.Tensor((record_rows, num_heads, window_size, HEAD_DIM), record_dtype),  # type: ignore[valid-type]
        query_start_ptr: T.Tensor((batch_size + 1,), "int32"),  # type: ignore[valid-type]
        state_indices_ptr: T.StridedTensor((batch_size,), (index_stride,), "int32"),  # type: ignore[valid-type]
        probe_workspace_ptr: T.Tensor((actual_aic * 2, 2, probe_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        projection_workspace_ptr: T.Tensor((actual_aic * 2, 2, probe_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        replay_rows_ptr: T.StridedTensor((batch_size,), (1,), "int32"),  # type: ignore[valid-type]
        replay_lens_ptr: T.StridedTensor((batch_size,), (1,), "int32"),  # type: ignore[valid-type]
        lower_bound: T.float32,
        null_block_id: T.int32,
    ):
        _verify_body(
            q_ptr,
            k_ptr,
            v_ptr,
            raw_gate_ptr,
            raw_beta_ptr,
            a_log_ptr,
            dt_bias_ptr,
            checkpoint_ptr,
            correction_ptr,
            key_gate_ptr,
            out_ptr,
            decay_ptr,
            normalized_key_ptr,
            query_start_ptr,
            state_indices_ptr,
            probe_workspace_ptr,
            projection_workspace_ptr,
            replay_rows_ptr,
            replay_lens_ptr,
            lower_bound,
            null_block_id,
        )

    return kda_recoverssm_verify_cube_replay

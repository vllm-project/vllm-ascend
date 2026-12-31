# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM KDA accepted-prefix recovery on Ascend 950."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.tilelang.gdn_recoverssm import PLAN_BOUNDARY_PAGE, PLAN_BOUNDARY_STEP, PLAN_FINAL_PAGE, PLAN_ROWS
from vllm_ascend.ops.tilelang.gdn_recoverssm._jit import dtype_name, flatten_strided
from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import PlanJitKernel, PlanKey, plan_grid_blocks
from vllm_ascend.ops.tilelang.gdn_recoverssm.compact import CompactJitKernel, CompactKey
from vllm_ascend.ops.tilelang.kda import HEAD_DIM, supports_kda

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext

# Three states and two record sets occupy 192 + 3 * window KiB of UB.
MAX_COMMIT_WINDOW = 8
DMA_SLOTS = 3
RECORD_SLOTS = 2
PARTIAL_ROWS = 4
FULL_ROWS = 1
LANES = 64
INDEX_DTYPES = ("int32", "int64")


@dataclass(frozen=True)
class CommitLayout:
    heads: int
    cores: int
    capacity: int
    window: int


class CommitKernel(AscendTileLangJitKernel[str]):
    """Recover final and optional boundary checkpoints across all layers."""

    def __init__(self, layout: CommitLayout):
        super().__init__()
        self._jit_impl = None
        self.layout = layout

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        return {"key": compile_key}

    def _make_kernel(self):
        import tilelang

        layout = self.layout

        @tilelang.jit(
            target="ascend",
            execution_backend="tvm_ffi",
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
        )
        def commit(index_dtype):
            return _make_commit(layout, index_dtype)

        return commit

    def kernel(self):
        if self._jit_impl is None:
            self._jit_impl = self._make_kernel()
        return self._jit_impl

    @kernel_launcher
    def __call__(self, key: str):
        return (), (key,)

    def executor(self, index_dtype: str):
        self._check_device()
        if torch.npu.is_current_stream_capturing() and (
            self._jit_impl is None or not self.is_jit_cached(self._jit_impl, (index_dtype,))
        ):
            return None
        return self(index_dtype)


class CommitKernels:
    """Register group geometry before KV allocation. Page counts and addresses bind later."""

    @classmethod
    def prepare(
        cls,
        *,
        device: torch.device,
        heads: int,
        layers: int,
        capacity: int,
        window: int,
        conv_dtype: torch.dtype,
        state_dtype: torch.dtype,
        block_size: int | None,
        warmup: bool = True,
    ) -> "CommitKernels | None":
        if (
            not 1 <= window <= MAX_COMMIT_WINDOW
            or (block_size is not None and block_size < window)
            or conv_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            logger.debug_once(
                "TileLang KDA Commit skipped for window %d, block size %s and history dtype %s.",
                window,
                block_size,
                conv_dtype,
            )
            return None
        if not supports_kda(device, state_dtype):
            return None
        cores = int(torch.npu.get_device_properties(device).vector_core_num)
        kernels = cls(CommitLayout(heads, cores, capacity, window), layers, conv_dtype, block_size)
        if warmup:
            kernels.plan.register_warmup(tuple(kernels.plan_keys.values()))
            kernels.compact.register_warmup(tuple(kernels.compact_keys.values()))
            kernels.state.register_warmup(INDEX_DTYPES)
        return kernels

    def __init__(self, layout: CommitLayout, layers: int, conv_dtype: torch.dtype, block_size: int | None):
        self.state = CommitKernel(layout)
        self.plan = PlanJitKernel()
        self.compact = CompactJitKernel()
        capacity, window = layout.capacity, layout.window
        self.block_size = block_size
        self.plan_keys = {
            (dtype, mapped): PlanKey(
                dtypes=(dtype,) * 6,
                strides=((1,),) * 5,
                table_col_stride=1,
                capacity=capacity,
                window=window,
                block_size=block_size or 1,
                mapped=mapped,
                align=block_size is not None,
                grid_blocks=plan_grid_blocks(capacity, layout.cores),
            )
            for dtype in INDEX_DTYPES
            for mapped in (False, True)
        }
        self.compact_keys = {
            dtype: CompactKey(
                layers=layers,
                hv=layout.heads,
                window=window,
                channels=3 * layout.heads * HEAD_DIM,
                hist=3,
                capacity=capacity,
                index_stride=(1,),
                index_dtype=dtype,
                conv_dtype=dtype_name(conv_dtype),
                align=block_size is not None,
                block_cap=layout.cores,
                shared_dim_stride=None,
            )
            for dtype in INDEX_DTYPES
        }

    def bind(self, context: "KDARecoverSSMCommitContext") -> "BoundCommit | None":
        layout, key = self.state.layout, self.compact_keys["int32"]
        state, conv = context.checkpoints[0], context.conv_states[0]
        pages = state.shape[0]
        # Context creation has checked common inner layouts, record sizes and devices.
        if (
            not pages
            or len(context.checkpoints) != key.layers
            or state.dtype != torch.float32
            or state.shape[1:] != (layout.heads, HEAD_DIM, HEAD_DIM)
            or state.stride()[1:] != (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
            or any(s.stride(0) < layout.heads * HEAD_DIM * HEAD_DIM for s in context.checkpoints)
            or context.decay_caches[0].dtype != torch.float32
            or context.spec_query_len != layout.window
            or context.commit_lens.numel() != layout.capacity
            or not all(t.is_contiguous() for t in context.correction_caches)
            or dtype_name(conv.dtype) != key.conv_dtype
            or conv.shape[1:] != (key.channels, key.hist + key.window - 1)
        ):
            logger.debug_once("TileLang KDA Commit skipped due to incompatible checkpoint, history or record layout.")
            return None
        return BoundCommit(self, context)


class BoundCommit:
    def __init__(self, kernels: CommitKernels, context: "KDARecoverSSMCommitContext"):
        self.kernels = kernels
        self.pages = context.checkpoints[0].shape[0]
        self.plan = context.commit_lens.new_empty(PLAN_ROWS * kernels.state.layout.capacity)
        self.conv_table = torch.cat(
            (
                context.conv_state_base_addrs,
                context.conv_state_block_strides,
                context.conv_state_dim_strides,
                context.conv_state_token_strides,
            )
        )
        self.state_table = torch.cat(
            (
                context.state_base_addrs,
                context.state_block_strides,
                context.correction_cache_base_addrs,
                context.correction_cache_block_strides,
            )
        )
        self.addresses = (
            context.state_base_addrs,
            context.state_block_strides,
            context.correction_cache_base_addrs,
            context.decay_base_addrs,
            context.normalized_key_base_addrs,
        )

    def try_commit(
        self,
        num_accepted_tokens,
        state_indices,
        query_start_loc,
        request_indices=None,
        block_table=None,
        num_computed_tokens=None,
        mamba_block_size=None,
    ) -> bool:
        kernels = self.kernels
        batch = state_indices.numel()
        if not batch:
            return True
        if (
            batch > kernels.state.layout.capacity
            or query_start_loc.shape != (batch + 1,)
            or state_indices.ndim != 1
            or num_accepted_tokens.ndim != 1
            or (request_indices is not None and (request_indices.ndim != 1 or request_indices.numel() < batch))
            or mamba_block_size != kernels.block_size
            or (block_table is None) != (mamba_block_size is None)
            or (num_computed_tokens is None) != (block_table is None)
        ):
            logger.debug_once("TileLang KDA Commit skipped due to batch shape or incomplete page metadata.")
            return False
        width = stride = col_stride = 1
        requests = num_accepted_tokens.numel()
        if block_table is not None:
            assert num_computed_tokens is not None
            if block_table.ndim != 2 or not block_table.shape[1] or num_computed_tokens.ndim != 1:
                logger.debug_once("TileLang KDA Commit requires a block table and a vector of computed lengths.")
                return False
            width = block_table.shape[1]
            stride, col_stride = block_table.stride()
            requests = min(requests, block_table.shape[0], num_computed_tokens.numel())
        if not requests or (request_indices is None and requests < batch):
            logger.debug_once("TileLang KDA Commit skipped because sampler metadata does not cover the batch.")
            return False
        args = (num_accepted_tokens, state_indices, query_start_loc, request_indices, block_table, num_computed_tokens)
        if any(
            t.dtype not in (torch.int32, torch.int64) or t.device != self.plan.device for t in args if t is not None
        ):
            logger.debug_once("TileLang KDA Commit requires INT32 or INT64 metadata on the plan device.")
            return False

        index_dtype = dtype_name(state_indices.dtype)
        executor = kernels.state.executor(index_dtype)
        if executor is None:
            logger.debug_once("TileLang KDA Commit state kernel was not warmed before graph capture.")
            return False
        ids = state_indices.contiguous()
        inputs = (
            num_accepted_tokens.contiguous(),
            ids,
            query_start_loc.contiguous(),
            request_indices.contiguous() if request_indices is not None else ids,
            flatten_strided(block_table) if block_table is not None else ids,
            num_computed_tokens.contiguous() if num_computed_tokens is not None else ids,
            self.plan,
        )
        plan_key = kernels.plan_keys[index_dtype, request_indices is not None]
        if col_stride != 1 or any(t.dtype != ids.dtype for t in inputs[:-1]):
            plan_key = replace(
                plan_key, dtypes=tuple(dtype_name(t.dtype) for t in inputs[:-1]), table_col_stride=col_stride
            )
        compact_key = kernels.compact_keys[index_dtype]
        plan_args = (batch, width, stride, requests, self.pages)
        compact_args = (self.state_table, self.conv_table, ids, self.plan, batch, self.pages)
        # A capture miss must select the full fallback before either cache is modified.
        if torch.npu.is_current_stream_capturing() and (
            not kernels.plan.is_jit_cached(kernels.plan.kernel(), (*inputs, *plan_args), {"key": plan_key})
            or not kernels.compact.is_jit_cached(kernels.compact.kernel(), compact_args, {"key": compact_key})
        ):
            logger.debug_once("TileLang KDA Commit plan or compaction kernel was not warmed before graph capture.")
            return False
        kernels.plan(plan_key, inputs, *plan_args)
        kernels.compact(compact_key, *compact_args)
        executor(*self.addresses, ids, self.plan, self.pages)
        return True


def _make_commit(layout: CommitLayout, index_dtype: str):
    import tilelang.ascend.language as T

    heads, cores = layout.heads, layout.cores
    capacity, window = layout.capacity, layout.window
    layers = T.dynamic("layers")
    batch = T.dynamic("batch")
    tasks = layers * batch * heads
    # A singleton leading request dimension is folded into a slice by the MTE planner.
    record_shape = (capacity * heads, window, HEAD_DIM)

    @T.macro
    def recover(state_ub, corrections, decays, keys, slot, output_slot, record_slot, count, rows):
        with T.SimdVF():
            # A correction at t is multiplied by the decays strictly after t.
            weighted = T.simd.alloc_local((window, 2), "float32")
            product = T.simd.alloc_local((2,), "float32")
            for half in T.unroll(2, explicit=True):
                product[half] = T.simd.vdup(1.0, "float32")
            for step in T.unroll(window, explicit=True):
                if step < count:
                    for half in T.unroll(2, explicit=True):
                        k = T.simd.vld(keys[record_slot, count - 1 - step, half * LANES])
                        d = T.simd.vld(decays[record_slot, count - 1 - step, half * LANES])
                        weighted[step, half] = T.simd.vmul(k, product[half])
                        product[half] = T.simd.vmul(product[half], d)
            for group in T.serial(HEAD_DIM // rows):
                updates = T.simd.alloc_local((rows, 2), "float32")
                for r in T.unroll(rows, explicit=True):
                    first = T.simd.vld(corrections[record_slot, count - 1, group * rows + r], dist="BRC_B32")
                    for half in T.unroll(2, explicit=True):
                        updates[r, half] = T.simd.vmul(first, weighted[0, half])
                for step in T.unroll(1, window, explicit=True):
                    if step < count:
                        for r in T.unroll(rows, explicit=True):
                            delta = T.simd.vld(
                                corrections[record_slot, count - 1 - step, group * rows + r], dist="BRC_B32"
                            )
                            for half in T.unroll(2, explicit=True):
                                T.simd.vmula(updates[r, half], delta, weighted[step, half])
                for r in T.unroll(rows, explicit=True):
                    for half in T.unroll(2, explicit=True):
                        old = T.simd.vld(state_ub[slot, group * rows + r, half * LANES])
                        result = T.simd.vadd(T.simd.vmul(old, product[half]), updates[r, half])
                        T.simd.vsts(state_ub[output_slot, group * rows + r, half * LANES], result)

    @T.prim_func
    def commit_kda(
        states: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        strides: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        corrections: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        decays: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        keys: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        indices: T.Tensor((batch,), index_dtype),  # type: ignore[valid-type]
        plan: T.Tensor((PLAN_ROWS * capacity,), "int32"),  # type: ignore[valid-type]
        pages: T.int32,
    ):
        with T.Kernel(cores) as core:
            state_ub = T.alloc_shared((DMA_SLOTS, HEAD_DIM, HEAD_DIM), "float32")
            correction_ub = T.alloc_shared((RECORD_SLOTS, window, HEAD_DIM), "float32")
            decay_ub = T.alloc_shared((RECORD_SLOTS, window, HEAD_DIM), "float32")
            key_ub = T.alloc_shared((RECORD_SLOTS, window, HEAD_DIM), "float32")
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_set_flag("MTE3_MTE2", slot)
            for slot in T.unroll(RECORD_SLOTS):
                T.ascend_set_flag("V_MTE2", slot)
            for wave in T.serial((tasks + cores - 1) // cores):
                task = wave * cores + core
                if task < tasks:
                    row = (task // heads) % batch
                    layer = task // heads // batch
                    head = task % heads
                    count = plan[row]
                    if count > 0 and count <= window:
                        src = T.cast(indices[row], "int64")
                        dst = T.cast(plan[PLAN_FINAL_PAGE * capacity + row], "int64")
                        if src > NULL_BLOCK_ID and src < pages and dst > NULL_BLOCK_ID and dst < pages:
                            state = T.make_tensor_from_addr(
                                states[layer],
                                (pages, heads, HEAD_DIM, HEAD_DIM),
                                "float32",
                                strides=(strides[layer], HEAD_DIM * HEAD_DIM, HEAD_DIM, 1),
                            )
                            correction = T.make_tensor_from_addr(corrections[layer], record_shape, "float32")
                            decay = T.make_tensor_from_addr(decays[layer], record_shape, "float32")
                            key = T.make_tensor_from_addr(keys[layer], record_shape, "float32")
                            record = row * heads + head
                            slot = wave % DMA_SLOTS
                            boundary = T.cast(plan[PLAN_BOUNDARY_PAGE * capacity + row], "int64")
                            prefix = plan[PLAN_BOUNDARY_STEP * capacity + row]
                            snapshot = boundary > NULL_BLOCK_ID and boundary != dst and prefix > 0 and prefix < count
                            # Borrow the next DMA slot only when two distinct pages need a write.
                            extra = (wave + 1) % DMA_SLOTS
                            if snapshot:
                                T.ascend_wait_flag("MTE3_MTE2", extra)
                            T.ascend_wait_flag("MTE3_MTE2", slot)
                            T.copy(state[src, head, :, :], state_ub[slot, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                            record_slot = wave % RECORD_SLOTS
                            T.ascend_wait_flag("V_MTE2", record_slot)
                            T.copy(correction[record, 0:count, :], correction_ub[record_slot, 0:count, :])
                            T.copy(decay[record, 0:count, :], decay_ub[record_slot, 0:count, :])
                            T.copy(key[record, 0:count, :], key_ub[record_slot, 0:count, :])
                            T.ascend_set_flag("MTE2_V", slot)
                            T.ascend_wait_flag("MTE2_V", slot)
                            if snapshot:
                                recover(
                                    state_ub,
                                    correction_ub,
                                    decay_ub,
                                    key_ub,
                                    slot,
                                    extra,
                                    record_slot,
                                    prefix,
                                    PARTIAL_ROWS,
                                )
                            # A full prefix keeps two key vectors per token live. Limit row accumulators.
                            if count == window:
                                recover(
                                    state_ub,
                                    correction_ub,
                                    decay_ub,
                                    key_ub,
                                    slot,
                                    slot,
                                    record_slot,
                                    window,
                                    FULL_ROWS,
                                )
                            else:
                                recover(
                                    state_ub,
                                    correction_ub,
                                    decay_ub,
                                    key_ub,
                                    slot,
                                    slot,
                                    record_slot,
                                    count,
                                    PARTIAL_ROWS,
                                )
                            T.ascend_set_flag("V_MTE2", record_slot)
                            T.ascend_set_flag("V_MTE3", slot)
                            T.ascend_wait_flag("V_MTE3", slot)
                            if snapshot:
                                T.copy(state_ub[extra, :, :], state[boundary, head, :, :], l2_cache_ctrl="NOTALLOC_PW")
                                T.ascend_set_flag("MTE3_MTE2", extra)
                            T.copy(state_ub[slot, :, :], state[dst, head, :, :], l2_cache_ctrl="NOTALLOC_PW")
                            T.ascend_set_flag("MTE3_MTE2", slot)
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_wait_flag("MTE3_MTE2", slot)
            for slot in T.unroll(RECORD_SLOTS):
                T.ascend_wait_flag("V_MTE2", slot)

    return commit_kda

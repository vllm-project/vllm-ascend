# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM KDA accepted-prefix recovery on Ascend 950."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext

HEAD_DIM = 128
WINDOW = 6
# Three states and two record sets occupy 210 KiB of UB.
DMA_SLOTS = 3
RECORD_SLOTS = 2
PARTIAL_ROWS = 4
FULL_ROWS = 1
LANES = 64


@dataclass(frozen=True)
class CommitLayout:
    heads: int
    cores: int
    capacity: int
    pages: int


class CommitKernel(AscendTileLangJitKernel[int]):
    """Recover ordinary accepted prefixes for all GLM layers in one launch."""

    def __init__(self, layout: CommitLayout):
        super().__init__()
        self.layout = layout

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        return {}

    def compile(self, key: int) -> None:
        if key in self._compiled_cache:
            return
        import tilelang

        self._check_device()
        self._compiled_cache[key] = tilelang.compile(
            _make_commit(self.layout, key),
            target="ascend",
            execution_backend="tvm_ffi",
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
        )

    def supports(
        self, states: Sequence[torch.Tensor], corrections: Sequence[torch.Tensor], record_dtype: torch.dtype
    ) -> bool:
        layout = self.layout
        state = states[0]
        return (
            state.dtype == record_dtype == torch.float32
            and state.shape == (layout.pages, layout.heads, HEAD_DIM, HEAD_DIM)
            and state.stride()[1:] == (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
            and all(s.stride(0) >= layout.heads * HEAD_DIM * HEAD_DIM for s in states)
            and corrections[0].shape == (layout.capacity, layout.heads, WINDOW, HEAD_DIM)
            and all(t.is_contiguous() for t in corrections)
        )

    def __call__(self, context: "KDARecoverSSMCommitContext", indices: torch.Tensor, lengths: torch.Tensor) -> bool:
        if indices.dtype != torch.int32 or indices.ndim != 1 or indices.stride(0) not in (1, WINDOW):
            return False
        self._check_device()
        stride = indices.stride(0)
        if stride not in self._compiled_cache and torch.npu.is_current_stream_capturing():
            return False
        executor = self._get_or_compile(stride)
        batch = indices.shape[0]
        executor(
            context.state_base_addrs,
            context.state_block_strides,
            context.correction_cache_base_addrs,
            context.decay_base_addrs,
            context.normalized_key_base_addrs,
            indices,
            lengths[:batch],
            context.final_state_indices[:batch],
        )
        return True


def _make_commit(layout: CommitLayout, index_stride: int):
    import tilelang.ascend.language as T

    heads, cores = layout.heads, layout.cores
    pages, capacity = layout.pages, layout.capacity
    layers = T.dynamic("layers")
    batch = T.dynamic("batch")
    tasks = layers * batch * heads
    # A singleton leading request dimension is folded into a slice by the MTE planner.
    record_shape = (capacity * heads, WINDOW, HEAD_DIM)

    @T.macro
    def recover(state_ub, corrections, decays, keys, slot, record_slot, count, rows):
        with T.SimdVF():
            # A correction at t is multiplied by the decays strictly after t.
            weighted = T.simd.alloc_local((WINDOW, 2), "float32")
            product = T.simd.alloc_local((2,), "float32")
            for half in T.unroll(2, explicit=True):
                product[half] = T.simd.vdup(1.0, "float32")
            for step in T.unroll(WINDOW, explicit=True):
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
                for step in T.unroll(1, WINDOW, explicit=True):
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
                        T.simd.vsts(state_ub[slot, group * rows + r, half * LANES], result)

    @T.prim_func
    def commit_kda(
        states: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        strides: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        corrections: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        decays: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        keys: T.Tensor((layers,), "int64"),  # type: ignore[valid-type]
        indices: T.StridedTensor((batch,), (index_stride,), "int32"),  # type: ignore[valid-type]
        lengths: T.Tensor((batch,), "int32"),  # type: ignore[valid-type]
        final: T.Tensor((batch,), "int32"),  # type: ignore[valid-type]
    ):
        with T.Kernel(cores) as core:
            state_ub = T.alloc_shared((DMA_SLOTS, HEAD_DIM, HEAD_DIM), "float32")
            correction_ub = T.alloc_shared((RECORD_SLOTS, WINDOW, HEAD_DIM), "float32")
            decay_ub = T.alloc_shared((RECORD_SLOTS, WINDOW, HEAD_DIM), "float32")
            key_ub = T.alloc_shared((RECORD_SLOTS, WINDOW, HEAD_DIM), "float32")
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
                    count = lengths[row]
                    if count > 0 and count <= WINDOW:
                        src = T.cast(indices[row], "int64")
                        dst = T.cast(final[row], "int64")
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
                            T.ascend_wait_flag("MTE3_MTE2", slot)
                            T.copy(state[src, head, :, :], state_ub[slot, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                            record_slot = wave % RECORD_SLOTS
                            T.ascend_wait_flag("V_MTE2", record_slot)
                            T.copy(correction[record, 0:count, :], correction_ub[record_slot, 0:count, :])
                            T.copy(decay[record, 0:count, :], decay_ub[record_slot, 0:count, :])
                            T.copy(key[record, 0:count, :], key_ub[record_slot, 0:count, :])
                            T.ascend_set_flag("MTE2_V", slot)
                            T.ascend_wait_flag("MTE2_V", slot)
                            # The unrolled six-token update keeps all twelve key vectors live.
                            # Limit its row accumulators to avoid register spills.
                            if count == WINDOW:
                                recover(state_ub, correction_ub, decay_ub, key_ub, slot, record_slot, WINDOW, FULL_ROWS)
                            else:
                                recover(
                                    state_ub, correction_ub, decay_ub, key_ub, slot, record_slot, count, PARTIAL_ROWS
                                )
                            T.ascend_set_flag("V_MTE2", record_slot)
                            T.ascend_set_flag("V_MTE3", slot)
                            T.ascend_wait_flag("V_MTE3", slot)
                            T.copy(state_ub[slot, :, :], state[dst, head, :, :], l2_cache_ctrl="NOTALLOC_PW")
                            T.ascend_set_flag("MTE3_MTE2", slot)
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_wait_flag("MTE3_MTE2", slot)
            for slot in T.unroll(RECORD_SLOTS):
                T.ascend_wait_flag("V_MTE2", slot)

    return commit_kda

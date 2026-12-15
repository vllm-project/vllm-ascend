# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
"""Microbatching (DBO) helpers for the Ascend V2 model runner."""

import inspect
import threading
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_dcp_group
from vllm.forward_context import (
    DPMetadata,
    ForwardContext,
    create_forward_context,
    override_forward_context,
)
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.ubatch_utils import (
    UBatchRunner,
    UBatchState,
    _slice_input_batch,
    create_ubatch_slices,
    merge_ubatch_outputs,
)
from vllm.v1.worker.ubatch_utils import (
    UBatchSlice,
    UBatchSlices,
    create_sm_control_context,
)
from vllm.v1.worker.ubatching import UBatchContext
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.worker.v2.attn_utils import build_attn_state

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.dp_utils import DPSyncState


class NPUUBatchContext(UBatchContext):
    """NPU version of UBatchContext that uses torch.npu Stream/Event APIs."""

    def update_stream(self, stream):
        self.current_stream = stream
        torch.npu.set_stream(self.current_stream)

    def _signal_comm_done(self):
        self.gpu_comm_done_event.record(self.comm_stream)

    def _signal_compute_done(self):
        self.gpu_compute_done_event.record(self.compute_stream)

    def _wait_compute_done(self):
        self.comm_stream.wait_event(self.gpu_compute_done_event)

    def _wait_comm_done(self):
        self.compute_stream.wait_event(self.gpu_comm_done_event)


def _make_npu_ubatch_contexts(
    num_micro_batches: int,
    compute_stream: Any,
    comm_stream: Any,
    forward_contexts: list[ForwardContext],
    ready_barrier: threading.Barrier,
    schedule: str | None = "default",
    token_offsets: list[int] | None = None,
    request_offsets: list[int] | None = None,
) -> list[NPUUBatchContext]:
    """Create NPUUBatchContext instances mirroring make_ubatch_contexts."""
    import vllm.v1.worker.ubatching as _ubatching_mod

    assert num_micro_batches > 1, "num_micro_batches must be greater than 1"

    _ubatching_mod._NUM_UBATCHES = num_micro_batches
    if hasattr(_ubatching_mod, "_SCHEDULE"):
        _ubatching_mod._SCHEDULE = schedule
    if len(_ubatching_mod._CURRENT_CONTEXTS) < num_micro_batches:
        _ubatching_mod._CURRENT_CONTEXTS.extend([None] * (num_micro_batches - len(_ubatching_mod._CURRENT_CONTEXTS)))

    cpu_events = [threading.Event() for _ in range(num_micro_batches)]
    gpu_comm_done_events = [torch.npu.Event() for _ in range(num_micro_batches)]
    gpu_compute_done_events = [torch.npu.Event() for _ in range(num_micro_batches)]

    supports_request_offset = "request_offset" in inspect.signature(UBatchContext.__init__).parameters
    ctxs: list[NPUUBatchContext] = []
    for i in range(num_micro_batches):
        ctx_kwargs: dict[str, Any] = {
            "id": i,
            "compute_stream": compute_stream,
            "comm_stream": comm_stream,
            "forward_context": forward_contexts[i],
            "ready_barrier": ready_barrier,
            "cpu_wait_event": cpu_events[i],
            "cpu_signal_event": cpu_events[(i + 1) % num_micro_batches],
            "gpu_comm_done_event": gpu_comm_done_events[i],
            "gpu_compute_done_event": gpu_compute_done_events[i],
            "schedule": schedule,
            "token_offset": token_offsets[i] if token_offsets else 0,
        }
        if supports_request_offset:
            ctx_kwargs["request_offset"] = request_offsets[i] if request_offsets else 0
        ctx = NPUUBatchContext(**ctx_kwargs)
        ctxs.append(ctx)

    return ctxs


def _slice_model_inputs(model_inputs: dict[str, Any], token_slice: slice) -> dict[str, Any]:
    """Narrow per-token model inputs to one microbatch, tolerating None positions."""
    sliced = dict(model_inputs)
    for key in ("input_ids", "inputs_embeds"):
        value = model_inputs.get(key)
        if value is not None:
            sliced[key] = value[token_slice]

    positions = model_inputs.get("positions")
    if positions is not None:
        sliced["positions"] = positions[:, token_slice] if positions.ndim == 2 else positions[token_slice]

    intermediate_tensors = model_inputs.get("intermediate_tensors")
    if intermediate_tensors is not None:
        sliced["intermediate_tensors"] = intermediate_tensors[token_slice]
    return sliced


def _slice_ascend_input_batch(
    input_batch: InputBatch,
    ubatch_slice: UBatchSlice,
    query_start_loc_buf: torch.Tensor,
    seq_lens_buf: torch.Tensor,
    dcp_local_seq_lens_buf: torch.Tensor | None = None,
    *,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    cp_interleave: int = 1,
    vllm_config: VllmConfig | None = None,
    kv_cache_config: KVCacheConfig | None = None,
) -> InputBatch:
    """Slice an InputBatch/AscendInputBatch for one microbatch.

    Delegates base slicing to upstream ``_slice_input_batch`` and additionally
    slices Ascend-specific fields (``seq_lens_np`` and ``attn_state``) so
    Ascend attention metadata builders see consistent per-microbatch state.
    """
    ubatch = _slice_input_batch(
        input_batch,
        ubatch_slice,
        query_start_loc_buf,
        seq_lens_buf,
        dcp_local_seq_lens_buf,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        cp_interleave=cp_interleave,
    )
    extra_updates: dict[str, Any] = {}
    req_start = ubatch_slice.request_slice.start
    req_stop = ubatch_slice.request_slice.stop
    tok_stop = ubatch_slice.token_slice.stop

    seq_lens_np = getattr(input_batch, "seq_lens_np", None)
    if seq_lens_np is not None:
        ubatch_seq_lens_np = seq_lens_np[req_start:req_stop].copy()
        tokens_truncated = max(0, int(input_batch.query_start_loc_np[req_stop]) - tok_stop)
        if tokens_truncated and len(ubatch_seq_lens_np) > 0:
            ubatch_seq_lens_np[-1] -= tokens_truncated
        extra_updates["seq_lens_np"] = ubatch_seq_lens_np
        if (
            getattr(input_batch, "attn_state", None) is not None
            and not getattr(input_batch, "is_dummy", False)
            and vllm_config is not None
            and ubatch.num_reqs > 0
        ):
            extra_updates["attn_state"] = build_attn_state(
                vllm_config,
                ubatch_seq_lens_np,
                ubatch.num_reqs,
                ubatch.num_scheduled_tokens,
                ubatch.num_scheduled_tokens,
                kv_cache_config,
            )

    if extra_updates:
        ubatch = replace(ubatch, **extra_updates)
    return ubatch


class NPUUBatchRunner(UBatchRunner):
    """Ascend NPU adaptation of V2 UBatchRunner.

    Replaces CUDA stream/event/cuBLAS calls with NPU equivalents, slices
    AscendInputBatch fields per microbatch, and populates Ascend's V2
    ``additional_kwargs`` on each microbatch's ForwardContext.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        model_state: ModelState,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_num_reqs: int,
    ):
        self.vllm_config = vllm_config
        self.parallel_config = vllm_config.parallel_config
        self.num_ubatches = self.parallel_config.num_ubatches
        max_dcp_size = getattr(self.parallel_config, "max_dcp_size", None)
        self.dcp_size = (
            max_dcp_size if isinstance(max_dcp_size, int) else self.parallel_config.decode_context_parallel_size
        )
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_size > 1 else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
        self.device = device
        self.model_state = model_state
        self.attn_groups = attn_groups
        self.kv_cache_config = kv_cache_config
        self.ubatch_query_start_loc = [
            torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=device) for _ in range(self.num_ubatches)
        ]
        self.ubatch_seq_lens = [
            torch.zeros(max_num_reqs, dtype=torch.int32, device=device) for _ in range(self.num_ubatches)
        ]
        self.ubatch_dcp_local_seq_lens = [
            torch.zeros(max_num_reqs, dtype=torch.int32, device=device) if self.dcp_size > 1 else None
            for _ in range(self.num_ubatches)
        ]
        self.comm_stream = torch.npu.Stream(device=device)
        self.capture_stream = torch.npu.Stream(device=device)
        self.ready_barrier = threading.Barrier(self.num_ubatches + 1)
        self._pending_finish: Callable[[], Any] | None = None
        self.sm_control = create_sm_control_context(self.parallel_config)

    def prepare(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        batch_desc: "BatchExecutionDescriptor",
        dp_sync_state: "DPSyncState | None" = None,
        for_capture: bool = False,
    ) -> UBatchState:
        """Split the batch into microbatches and build per-microbatch state."""
        cg_mode = batch_desc.cg_mode
        uniform_token_count = (
            batch_desc.uniform_token_count
            if cg_mode == CUDAGraphMode.FULL or dp_sync_state is None
            else dp_sync_state.uniform_token_count
        )
        ubatch_slices = create_ubatch_slices(input_batch, self.num_ubatches, uniform_token_count)

        attn_metadata = []
        slot_mappings_by_layer = []
        is_padding = []
        for i, ubatch_slice in enumerate(ubatch_slices):
            ubatch = _slice_ascend_input_batch(
                input_batch,
                ubatch_slice,
                self.ubatch_query_start_loc[i],
                self.ubatch_seq_lens[i],
                self.ubatch_dcp_local_seq_lens[i],
                dcp_size=self.dcp_size,
                dcp_rank=self.dcp_rank,
                cp_interleave=self.cp_interleave,
                vllm_config=self.vllm_config,
                kv_cache_config=self.kv_cache_config,
            )
            ubatch_slot_mappings = slot_mappings[:, ubatch_slice.token_slice]
            ubatch_block_tables = tuple(block_table[ubatch_slice.request_slice] for block_table in block_tables)
            with self.sm_control:
                attn_metadata.append(
                    self.model_state.prepare_attn(
                        ubatch,
                        cg_mode,
                        ubatch_block_tables,
                        ubatch_slot_mappings,
                        self.attn_groups,
                        self.kv_cache_config,
                        ubatch_idx=i,
                        for_capture=for_capture,
                    )
                )
            slot_mappings_by_layer.append(build_slot_mappings_by_layer(ubatch_slot_mappings, self.kv_cache_config))
            is_padding.append(ubatch.is_padding)

        return UBatchState(
            slices=ubatch_slices,
            forward_contexts=self._make_forward_contexts(
                ubatch_slices, attn_metadata, slot_mappings_by_layer, is_padding
            ),
        )

    def _make_forward_contexts(
        self,
        ubatch_slices: UBatchSlices,
        attn_metadata: list[dict[str, Any]],
        slot_mappings_by_layer: list[dict[str, torch.Tensor]],
        is_padding: list[torch.Tensor | None],
    ) -> list[ForwardContext]:
        """Build one forward context per microbatch with Ascend additional_kwargs."""
        dp_size = self.parallel_config.data_parallel_size
        forward_contexts = []
        for i, ubatch_slice in enumerate(ubatch_slices):
            num_tokens = ubatch_slice.num_tokens
            num_tokens_across_dp = torch.full((dp_size,), num_tokens, dtype=torch.int32, device="cpu")
            dp_metadata = (
                DPMetadata.make(self.parallel_config, num_tokens, num_tokens_across_dp) if dp_size > 1 else None
            )
            additional_kwargs = current_platform.set_additional_forward_context(
                attn_metadata=attn_metadata[i],
                vllm_config=self.vllm_config,
                dp_metadata=dp_metadata,
                num_tokens=num_tokens,
                num_tokens_across_dp=num_tokens_across_dp if dp_size > 1 else None,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=None,
                ubatch_slices=ubatch_slices,
            )
            if additional_kwargs and additional_kwargs.get("mc2_mask") is not None:
                # Clone the shared reserved mc2_mask buffer per microbatch so
                # later microbatches do not overwrite earlier microbatch masks.
                additional_kwargs = dict(additional_kwargs)
                additional_kwargs["mc2_mask"] = additional_kwargs["mc2_mask"].clone()
            forward_contexts.append(
                create_forward_context(
                    attn_metadata[i],
                    self.vllm_config,
                    dp_metadata=dp_metadata,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    ubatch_slices=ubatch_slices,
                    slot_mapping=slot_mappings_by_layer[i],
                    additional_kwargs=additional_kwargs,
                    is_padding=is_padding[i],
                )
            )
        return forward_contexts

    def begin_capturable_run(
        self,
        model: Any,
        model_inputs: dict[str, Any],
        ubatch_state: UBatchState,
        for_capture: bool = False,
    ) -> Callable[[], Any]:
        """Start microbatch threads on NPU streams and return a join callback."""
        ubatch_slices = ubatch_state.slices
        assert len(ubatch_slices) == len(ubatch_state.forward_contexts)
        assert len(ubatch_slices) == self.num_ubatches

        compute_stream = self.capture_stream if for_capture else torch.npu.current_stream()
        schedule = getattr(self.parallel_config, "dbo_schedule", "default")
        ubatch_contexts = _make_npu_ubatch_contexts(
            num_micro_batches=self.num_ubatches,
            comm_stream=self.comm_stream,
            compute_stream=compute_stream,
            forward_contexts=ubatch_state.forward_contexts,
            ready_barrier=self.ready_barrier,
            schedule=schedule,
            token_offsets=[s.token_slice.start for s in ubatch_slices],
            request_offsets=[s.request_slice.start for s in ubatch_slices],
        )

        outputs: dict[int, Any] = {}
        errors: dict[int, BaseException] = {}

        @torch.inference_mode()
        def run_ubatch(ubatch_context: NPUUBatchContext, inputs: dict[str, Any]) -> None:
            try:
                if self.device.index is not None:
                    torch.npu.set_device(self.device)
                with ubatch_context:
                    outputs[ubatch_context.id] = model(**inputs)
            except BaseException as e:  # noqa: BLE001
                errors[ubatch_context.id] = e
                logger.exception("Microbatch %d failed", ubatch_context.id)

        stack = ExitStack()
        stack.enter_context(override_forward_context(None))
        stack.enter_context(self.sm_control)

        threads = []
        for ubatch_context, ubatch_slice in zip(ubatch_contexts, ubatch_slices):
            thread = threading.Thread(
                target=run_ubatch,
                args=(
                    ubatch_context,
                    _slice_model_inputs(model_inputs, ubatch_slice.token_slice),
                ),
            )
            threads.append(thread)
            thread.start()

        self.ready_barrier.wait()

        def finish() -> Any:
            try:
                ubatch_contexts[0].cpu_wait_event.set()
                for thread in threads:
                    thread.join()
            finally:
                self._pending_finish = None
                stack.close()

            if errors:
                failed = next(iter(errors))
                raise RuntimeError(f"Microbatch {failed} of {self.num_ubatches} failed") from errors[failed]
            return merge_ubatch_outputs([outputs[i] for i in range(self.num_ubatches)])

        self._pending_finish = finish
        return finish

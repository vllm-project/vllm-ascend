# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/model_states/default.py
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
#

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.distributed as dist
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dp_group
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata, ModelState
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.utils import apply_prefill_as_decode_mask
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.utils import embedding_tp_enable, should_skip_allreduce_across_dp_group
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.input_batch import AscendInputBatch

_SLOT_MAPPING_ROW_CACHE_SIZE = 32


class _IdleDPAttnMetadata(ModelSpecificAttnMetadata):
    """Add the idle DP marker for builders that consume it."""

    def __init__(self, base: ModelSpecificAttnMetadata | None):
        self.base = base

    def get_extra_common_attn_kwargs(self, cache_group_idx: int, num_reqs: int) -> dict[str, Any]:
        if self.base is not None:
            return self.base.get_extra_common_attn_kwargs(cache_group_idx, num_reqs)
        return {}

    def get_extra_attn_kwargs(self, attn_metadata_builder: Any, num_reqs: int) -> dict[str, Any]:
        kwargs = self.base.get_extra_attn_kwargs(attn_metadata_builder, num_reqs) if self.base is not None else {}
        if getattr(attn_metadata_builder, "supports_idle_dp_metadata", False):
            return {**kwargs, "is_runtime_idle_dp": True}
        return kwargs


class ReplayAttnMetadata(ModelSpecificAttnMetadata):
    """Pass V4.1 replay boundaries to the SWA metadata builder."""

    def __init__(self, replay_start: torch.Tensor):
        self.replay_start = replay_start

    def get_extra_common_attn_kwargs(self, cache_group_idx: int, num_reqs: int) -> dict[str, Any]:
        del cache_group_idx
        return {"replay_start": self.replay_start[:num_reqs]}


if TYPE_CHECKING:
    from vllm_ascend.ascend_config import XliteGraphConfig
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata, AscendDSAV41MetadataBuilder
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.models.deepseek_v41.calibration import C2Calibration
    from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
    from vllm_ascend.worker.device_metadata import TargetDeviceMetadata
    from vllm_ascend.worker.v2.kvpp import KVPPRuntime
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext, AscendPCPManager


class AscendModelState(DefaultModelState):
    """Model state for Ascend NPUs."""

    pcp_manager: "AscendPCPManager | None" = None
    pcp_context: "AscendPCPAttentionContext | None" = None
    kvpp_runtime: "KVPPRuntime | None" = None
    kvpp_is_dummy_run: bool = False
    is_runtime_idle_dp_run: bool = False
    force_draft: bool = False
    # TODO(vllm-project/vllm): Remove with C2Calibration once upstream supports isolated
    # non-zero calibration state pages and excludes oversized calibration batches.
    c2_calibration: "C2Calibration | None" = None
    device_metadata: "TargetDeviceMetadata | None" = None
    _slot_mapping_rows: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] | None = None
    # Annotated locally because mypy (``--follow-imports skip``) may analyze
    # earlier methods before prepare_attn() or skip upstream DefaultModelState.
    attn_metadata: dict[str, Any]
    block_tables: tuple[torch.Tensor, ...]
    slot_mappings: torch.Tensor

    def finish_execution(self, *, failed: bool) -> None:
        """Join auxiliary metadata work even if input preparation failed."""
        if self.device_metadata is not None:
            self.device_metadata.finish()

    # TODO(vllm-project/vllm#74277): Remove local slot-mapping row caching
    # (_SLOT_MAPPING_ROW_CACHE_SIZE / _slot_mapping_rows / _get_slot_mapping_rows)
    # and inherit DefaultModelState._get_slot_mapping_rows once the upstream vLLM PR is merged.
    def _get_slot_mapping_rows(self, slot_mappings: torch.Tensor) -> tuple[torch.Tensor, ...]:
        cache = self._slot_mapping_rows
        if cache is None:
            cache = {}
            self._slot_mapping_rows = cache
        slot_id = id(slot_mappings)
        entry = cache.get(slot_id)
        if entry is not None and entry[0] is slot_mappings:
            return entry[1]
        if len(cache) >= _SLOT_MAPPING_ROW_CACHE_SIZE:
            cache.pop(next(iter(cache)))
        rows = tuple(slot_mappings[i] for i in range(slot_mappings.shape[0]))
        cache[slot_id] = (slot_mappings, rows)
        return rows

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._initialize_decoder_replay()

    def _initialize_decoder_replay(self) -> None:
        self.decoder_replay: AscendDecoderReplayLayers | None = getattr(self.model, "decoder_replay_layers", None)
        if self.decoder_replay is None:
            return
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        max_capture = self.vllm_config.compilation_config.max_cudagraph_capture_size or 0
        capacity = max(self.max_num_tokens, max_capture)
        capacity = ((capacity + tp_size - 1) // tp_size) * tp_size
        self._decoder_replay_rows = torch.empty(capacity, dtype=torch.int64, device=self.device)
        self._decoder_replay_positions = torch.empty_like(self._decoder_replay_rows)
        self._decoder_replay_offsets = CpuGpuBuffer(
            self.max_num_reqs + 1, dtype=torch.int32, device=self.device, pin_memory=is_pin_memory_available()
        )
        self._decoder_replay_dropped_before = CpuGpuBuffer(
            self.max_num_reqs + 1, dtype=torch.int32, device=self.device, pin_memory=is_pin_memory_available()
        )
        self._decoder_replay_start = torch.empty(self.max_num_reqs, dtype=torch.int32, device=self.device)
        self._decoder_replay_zero_start = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device)
        self._decoder_replay_slot_mappings: torch.Tensor | None = None
        self._decoder_replay_source_slot_mappings: torch.Tensor | None = None
        self._decoder_replay_builders: list[tuple[int, list[str], AscendDSAV41MetadataBuilder]] = []
        self._decoder_replay_common_metadata: dict[int, AscendCommonAttentionMetadata] = {}
        self._decoder_replay_metadata: dict[str, AscendDSAV41Metadata] | None = None
        self._decoder_replay_num_tokens = 0
        self._decoder_replay_num_actual_tokens = 0
        self._decoder_replay_counts: torch.Tensor | None = None
        self._decoder_replay_counts_device: torch.Tensor | None = None
        self.prompt_logprobs_worker = None

    def _initialize_decoder_replay_metadata(self, attn_groups, kv_cache_config) -> None:
        from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

        assert self.decoder_replay is not None
        self._decoder_replay_slot_mappings = torch.empty(
            (len(kv_cache_config.kv_cache_groups), self._decoder_replay_rows.numel()),
            dtype=torch.int64,
            device=self.device,
        )
        self._decoder_replay_source_slot_mappings = torch.empty_like(self._decoder_replay_slot_mappings)
        self._decoder_replay_builders.clear()
        for group_id, groups in enumerate(attn_groups):
            if issubclass(kv_cache_config.kv_cache_groups[group_id].manager_cls, CircularBufferManager):
                continue
            for group in groups:
                builder_cls = group.backend.get_builder_cls()
                if issubclass(builder_cls, AscendDSAV41MetadataBuilder):
                    builder = builder_cls(group.kv_cache_spec, group.layer_names, self.vllm_config, self.device)
                    self._decoder_replay_builders.append((group_id, group.layer_names, builder))
        from vllm_ascend.ops.triton.decoder_replay import gather_replay_batch

        gather_replay_batch(
            self._decoder_replay_offsets.gpu,
            self._decoder_replay_dropped_before.gpu,
            torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device),
            self._decoder_replay_zero_start,
            torch.zeros(self._decoder_replay_rows.numel(), dtype=torch.int64, device=self.device),
            self._decoder_replay_source_slot_mappings,
            self._decoder_replay_rows,
            self._decoder_replay_offsets.gpu,
            self._decoder_replay_positions,
            self._decoder_replay_slot_mappings,
            self._decoder_replay_start,
            self._decoder_replay_rows.numel(),
            self.decoder_replay.window,
            warmup=True,
        )

    def _prepare_decoder_replay(self, input_batch, cudagraph_mode, attn_groups, kv_cache_config) -> None:
        layers = self.decoder_replay
        if layers is None:
            return
        layers.rows = layers.context_factory = None
        if self.vllm_config.parallel_config.data_parallel_size > 1 and should_skip_allreduce_across_dp_group(
            self.vllm_config
        ):
            return
        if not self._decoder_replay_builders:
            self._initialize_decoder_replay_metadata(attn_groups, kv_cache_config)
        if cudagraph_mode != CUDAGraphMode.NONE or getattr(input_batch, "is_dummy", False):
            return

        common_by_group = self._decoder_replay_common_metadata
        real_batch = input_batch.num_reqs > 0 and bool(common_by_group)
        trims = False
        kept_lens: npt.NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self._decoder_replay_num_actual_tokens = input_batch.num_tokens
        if real_batch:
            num_reqs = input_batch.num_reqs
            offsets = input_batch.query_start_loc_np[: num_reqs + 1]
            query_lens = np.diff(offsets)
            worker = self.prompt_logprobs_worker
            keep_rows = np.zeros(num_reqs, dtype=bool)
            if worker is not None:
                keep_rows = worker.uses_prompt_logprobs[input_batch.idx_mapping_np[:num_reqs]]
            prefills = input_batch.is_prefilling_np[:num_reqs]
            kept_lens = np.where(prefills & ~keep_rows, np.minimum(query_lens, layers.window), query_lens)
            trims = bool((kept_lens < query_lens).any())
            self._decoder_replay_num_actual_tokens = int(kept_lens.sum())
            kept_offsets = self._decoder_replay_offsets.np[: num_reqs + 1]
            kept_offsets[0] = 0
            np.cumsum(kept_lens, out=kept_offsets[1:])
            self._decoder_replay_dropped_before.np[: num_reqs + 1] = offsets - kept_offsets

        self._decoder_replay_num_tokens = self._decoder_replay_num_actual_tokens
        self._decoder_replay_counts = None
        self._decoder_replay_counts_device = None
        dp_size = self.vllm_config.parallel_config.data_parallel_size
        if dp_size > 1:
            dp = get_dp_group()
            agreed = torch.zeros((2, dp_size), dtype=torch.int32)
            agreed[:, dp.rank_in_group] = torch.tensor([trims, self._decoder_replay_num_tokens], dtype=torch.int32)
            with skip_dp_coordination() if should_skip_allreduce_across_dp_group(self.vllm_config) else nullcontext():
                if not should_skip_allreduce_across_dp_group(self.vllm_config):
                    dist.all_reduce(agreed, group=dp.cpu_group)
            trims = bool(agreed[0].any())
            self._decoder_replay_counts = agreed[1]
            self._decoder_replay_counts_device = agreed[1].to(self.device, non_blocking=True)
        if not trims:
            return
        if real_batch:
            self._decoder_replay_metadata = self._build_decoder_replay_metadata(input_batch, kept_lens)
        else:
            num_tokens = input_batch.num_tokens_after_padding
            torch.arange(num_tokens, out=self._decoder_replay_rows[:num_tokens])
            self._decoder_replay_rows[num_tokens : self._decoder_replay_num_tokens].zero_()
            self._decoder_replay_metadata = self.attn_metadata
        layers.rows = self._decoder_replay_rows[: self._decoder_replay_num_tokens]
        layers.num_actual_rows = self._decoder_replay_num_actual_tokens
        layers.context_factory = self._decoder_replay_context

    def _build_decoder_replay_metadata(self, input_batch, kept_lens):
        from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa
        from vllm_ascend.ops.triton.decoder_replay import gather_replay_batch

        assert self.decoder_replay is not None
        assert self._decoder_replay_source_slot_mappings is not None
        assert self._decoder_replay_slot_mappings is not None
        num_reqs = len(kept_lens)
        num_tokens = self._decoder_replay_num_tokens
        self._decoder_replay_dropped_before.copy_to_gpu(num_reqs + 1)
        source_slots = self._decoder_replay_source_slot_mappings[:, : input_batch.num_tokens]
        for group_id in range(len(self.block_tables)):
            source_slots[group_id].copy_(self.slot_mappings[group_id][: input_batch.num_tokens])
        slots = self._decoder_replay_slot_mappings[:, :num_tokens]
        original = next(iter(self._decoder_replay_common_metadata.values()))
        gather_replay_batch(
            original.query_start_loc[: num_reqs + 1],
            self._decoder_replay_dropped_before.gpu[: num_reqs + 1],
            original.seq_lens[:num_reqs],
            original.replay_start if original.replay_start is not None else self._decoder_replay_zero_start[:num_reqs],
            original.positions,
            source_slots,
            self._decoder_replay_rows,
            self._decoder_replay_offsets.gpu,
            self._decoder_replay_positions,
            slots,
            self._decoder_replay_start,
            num_tokens,
            self.decoder_replay.window,
        )
        common = original.replace(
            query_start_loc=self._decoder_replay_offsets.gpu[: num_reqs + 1],
            query_start_loc_cpu=self._decoder_replay_offsets.cpu[: num_reqs + 1],
            seq_lens=original.seq_lens[:num_reqs],
            num_reqs=num_reqs,
            num_actual_tokens=self._decoder_replay_num_actual_tokens,
            num_input_tokens=num_tokens,
            positions=self._decoder_replay_positions[:num_tokens],
            positions_cpu=None,
            max_query_len=int(kept_lens.max()),
            is_prefilling=original.is_prefilling[:num_reqs],
            actual_seq_lengths_q=self._decoder_replay_offsets.np[1 : num_reqs + 1].tolist(),
        )
        rope = get_cos_and_sin_dsa(common.positions, use_cache=False)
        metadata = {}
        batch_shared: dict[str, Any] = {}
        group_shared: dict[int, dict[str, Any]] = {}
        for group_id, layer_names, builder in self._decoder_replay_builders:
            group_common = common.replace(
                block_table_tensor=self.block_tables[group_id][:num_reqs],
                slot_mapping=slots[group_id],
            )
            value = builder.build(
                0,
                group_common,
                num_actual_reqs=num_reqs,
                common_v41_batch_metadata=batch_shared,
                common_v41_metadata=group_shared.setdefault(group_id, {}),
                rope_views=rope,
                replay_start=self._decoder_replay_start[:num_reqs],
                replay_seq_lens=original.seq_lens[:num_reqs],
                replay_max_seq_len=int(kept_lens.max()) + self.decoder_replay.window - 1,
            )
            metadata.update({name: value for name in layer_names})
        return metadata

    @contextmanager
    def _decoder_replay_context(self):
        outer = get_forward_context()
        assert self._decoder_replay_slot_mappings is not None
        slot_mapping = {
            name: self._decoder_replay_slot_mappings[group_id, : self._decoder_replay_num_tokens]
            for group_id, names, _ in self._decoder_replay_builders
            for name in names
        }
        with set_forward_context(
            self._decoder_replay_metadata,
            self.vllm_config,
            num_tokens=self._decoder_replay_num_tokens,
            num_tokens_across_dp=self._decoder_replay_counts_device,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            slot_mapping=slot_mapping,
            is_padding=outer.is_padding,
        ):
            # Carry the MoE layer cursor into the new replay context.
            inner = get_forward_context()
            inner.moe_layer_index = outer.moe_layer_index
            yield

    def _get_engram_device_inputs(self, input_batch: AscendInputBatch) -> dict[str, torch.Tensor]:
        """Device request coordinates for upstream NgramHashState."""
        layer_name = getattr(self.model, "engram_cache_layer_name", None)
        kv_cache_config = getattr(self, "kv_cache_config", None)
        if layer_name is None or kv_cache_config is None:
            return {}
        if getattr(input_batch, "is_dummy", False) or self.kvpp_is_dummy_run:
            return {}
        group_id = next(
            (
                group_id
                for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
                if layer_name in group.layer_names
            ),
            None,
        )
        if group_id is None:
            return {}
        block_tables: tuple[torch.Tensor, ...] | None
        slot_mappings: torch.Tensor | None
        if self.pcp_context is not None:
            batch = self.pcp_context.global_batch
            block_tables = self.pcp_context.global_block_tables
            slot_mappings = self.pcp_context.global_slot_mappings
        else:
            batch = input_batch
            block_tables = getattr(self, "block_tables", None)
            slot_mappings = getattr(self, "slot_mappings", None)
        if block_tables is None or slot_mappings is None or group_id >= len(block_tables):
            return {}
        return {
            "query_start_loc": batch.query_start_loc,
            "slot_mapping": slot_mappings[group_id],
            "block_table": block_tables[group_id][: batch.num_reqs],
        }

    def dummy_inputs_embeds(self, num_tokens: int, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        if input_ids is not None:
            return super().dummy_inputs_embeds(num_tokens, input_ids)

        if embedding_tp_enable():
            if not hasattr(self, "_embedding_tp_dummy_join"):
                from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding, VocabParallelMode

                self._embedding_tp_dummy_join = None
                for module in self.model.modules():
                    if (
                        isinstance(module, AscendVocabParallelEmbedding)
                        and module.parallel_mode == VocabParallelMode.FINE_GRAINED
                        and module.token_exchange_group is not None
                    ):
                        capacity = module.embedding_tp_capacity
                        assert capacity is not None
                        token_ids = torch.zeros(capacity, dtype=torch.int32, device=self.device)
                        self._embedding_tp_dummy_join = (module, token_ids)
                        break
            if self._embedding_tp_dummy_join is not None:
                module, token_ids = self._embedding_tp_dummy_join
                module(token_ids)

        return super().dummy_inputs_embeds(num_tokens)

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states) -> torch.Tensor:
        # MRV2 prepares MM embeddings before entering ForwardContext. Upstream
        # slices input_ids to valid local rows to match the image mask, leaving
        # different input lengths on PCP ranks. Publish the common padded length
        # (including graph padding) before that slice, and overwrite it each batch.
        set_embedding_num_tokens_padded = getattr(self.model, "set_embedding_num_tokens_padded", None)
        if set_embedding_num_tokens_padded is not None:
            set_embedding_num_tokens_padded(input_batch.num_tokens_after_padding)
        if (
            set_embedding_num_tokens_padded is not None or getattr(self, "supports_mm_inputs", False)
        ) and input_batch.num_tokens == 0:
            # vLLM #64435 skips embedding lookup for empty local PCP batches.
            # Ascend must still join the padded token exchange with busy peers.
            empty_ids = input_batch.input_ids[:0]
            if self.supports_mm_inputs:
                self.execute_mm_encoder(scheduled_encoder_inputs)
                mm_embeds, is_mm_embed = ModelState.gather_mm_embeddings(self, input_batch)
                inputs_embeds = self.encoder_runner.get_inputs_embeds(empty_ids, mm_embeds, is_mm_embed)
            else:
                self.model.embed_input_ids(empty_ids)
                inputs_embeds = self.inputs_embeds
            return inputs_embeds[: input_batch.num_tokens_after_padding].zero_()
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)

    def preprocess_state(
        self,
        input_batch: AscendInputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        super().preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens)
        # Real-batch row order and padding are final before eager/full replay.
        expert_offload.prepare_inputs(self.model, input_batch)

    def prepare_inputs(self, input_batch, req_states) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        model_inputs.update(self.prepare_engram_inputs(input_batch, req_states))
        return model_inputs

    def prepare_engram_inputs(self, input_batch, req_states) -> dict[str, Any]:
        """Model-specific history providers override this single preparation hook."""
        prepare_engram_inputs = getattr(self.model, "prepare_engram_inputs", None)
        if prepare_engram_inputs is None:
            return {}
        num_tokens = input_batch.num_tokens_after_padding
        return prepare_engram_inputs(
            input_batch.input_ids[:num_tokens],
            input_batch.positions[:num_tokens],
            num_tokens,
            **self._get_engram_device_inputs(input_batch),
        )

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        model_inputs.update(self.prepare_engram_dummy_inputs(num_reqs, num_tokens))
        return model_inputs

    def prepare_engram_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        prepare_engram_graph_inputs = getattr(self.model, "prepare_engram_graph_inputs", None)
        if prepare_engram_graph_inputs is not None:
            return prepare_engram_graph_inputs(num_tokens)
        return {}

    def with_idle_dp_attn_metadata(
        self, metadata: ModelSpecificAttnMetadata | None = None
    ) -> ModelSpecificAttnMetadata | None:
        if getattr(self, "is_runtime_idle_dp_run", False):
            return _IdleDPAttnMetadata(metadata)
        return metadata

    def _check_finegrained_tp_idle_graph_step(self, cudagraph_mode: CUDAGraphMode) -> None:
        if (
            getattr(self, "is_runtime_idle_dp_run", False)
            and cudagraph_mode == CUDAGraphMode.NONE
            and get_ascend_config().finegrained_tp_config.requires_graph(self.vllm_config)
        ):
            raise RuntimeError("Fine-grained projection / MLP TP require every DP rank on a captured graph.")

    def prepare_attn(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        """Override prepare_attn method because `build_attn_metadata` is different from vllm."""
        self._check_finegrained_tp_idle_graph_step(cudagraph_mode)
        if for_capture:
            expert_offload.prepare_capture(self.model, input_batch)
        # vLLM #50945 adds this contract; Ascend still disables DBO.
        assert ubatch_idx == 0, "DBO is not supported on Ascend"
        if cudagraph_mode == CUDAGraphMode.FULL:
            # Use padded sizes - padding is handled by model_runner.prepare_attn.
            num_reqs = input_batch.num_reqs_after_padding
        else:
            # Piecewise cudagraphs and eager use the actual request count.
            num_reqs = input_batch.num_reqs

        # A draft-only forward uses the restored batch even when it shares
        # the target's PCP manager. Resolve its layout once, as in hybrid attention.
        pcp_context = None
        if self.pcp_manager is not None and self.pcp_manager.is_target_attn_groups(attn_groups):
            pcp_context = self.pcp_manager.build_attention_context(input_batch, block_tables, slot_mappings)

        # TODO: Remove the PIECEWISE dummy condition once the common metadata
        # path handles padded attention inputs separately from logical queries.
        if (
            cudagraph_mode == CUDAGraphMode.FULL
            or pcp_context is not None
            or (cudagraph_mode == CUDAGraphMode.PIECEWISE and input_batch.is_dummy)
        ):
            # Token-shaped metadata must match the padded model inputs.
            num_input_tokens = input_batch.num_tokens_after_padding
        else:
            num_input_tokens = input_batch.num_tokens

        num_actual_reqs = input_batch.num_reqs
        num_actual_tokens = input_batch.num_tokens
        if self.kvpp_runtime is not None and self.kvpp_runtime.scheduler is not None:
            # PCP-local offsets include earlier chunks of this same forward.
            # Use prior-forward history shared by every PCP x TP group member.
            history_batch = (
                self.pcp_manager.global_batch
                if self.pcp_manager is not None and not self.kvpp_is_dummy_run
                else input_batch
            )
            self.kvpp_runtime.prepare_forward(
                not self.kvpp_is_dummy_run
                and bool(np.any(history_batch.num_computed_tokens_np[: history_batch.num_reqs] > 0))
            )
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        is_prefilling = torch.from_numpy(
            apply_prefill_as_decode_mask(input_batch.is_prefilling_np, input_batch.prefill_runs_as_decode_np)
        )
        # Varlen graphs capture one-token dummy requests but may replay wider
        # verification rows. Preserve the descriptor's promised bound for C2
        # compressor launch grids and attention/indexer tiling.
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        # FULL dummy replays also set for_capture. Only the profiling loop
        # installs C2 calibration state, never capture or runtime dummy runs.
        if self.c2_calibration is not None and input_batch.is_dummy and not self.is_runtime_idle_dp_run:
            self.c2_calibration.prepare(block_tables, num_actual_reqs)
        # Retain this forward's inputs for UpdatableGraph task resolution.
        self.block_tables = block_tables
        self.slot_mappings = slot_mappings
        self.kv_cache_config = kv_cache_config
        self.pcp_context = pcp_context
        build_metadata: Callable[..., Any] = build_attn_metadata
        if self.device_metadata is not None:
            build_metadata = partial(self.device_metadata.run_build, build_attn_metadata)
        self._decoder_replay_common_metadata = {}
        xlite_cfg: XliteGraphConfig | None = getattr(get_ascend_config(), "xlite_graph_config", None)
        slot_mapping_rows = (
            self._get_slot_mapping_rows(slot_mappings)
            if cudagraph_mode == CUDAGraphMode.FULL
            and not for_capture
            and pcp_context is None
            and isinstance(slot_mappings, torch.Tensor)
            else None
        )
        self.attn_metadata = build_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_actual_reqs=num_actual_reqs,
            num_tokens=num_input_tokens,
            num_actual_tokens=num_actual_tokens,
            num_input_tokens=num_input_tokens,
            is_prefilling=is_prefilling,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            slot_mapping_rows=slot_mapping_rows,
            kv_cache_config=kv_cache_config,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            parallel_config=self.vllm_config.parallel_config,
            # extra attributes for ascend npus.
            seq_lens_np=input_batch.seq_lens_np,
            positions=input_batch.positions,
            attn_state=input_batch.attn_state,
            pcp_context=pcp_context,
            for_cudagraph_capture=for_capture,
            # Same wiring as model_runner_v1
            full_graph_mode=cudagraph_mode == CUDAGraphMode.FULL,
            model_specific_attn_metadata=self.with_idle_dp_attn_metadata(model_specific_attn_metadata),
            common_metadata_callback=(
                lambda group_id, common: self._decoder_replay_common_metadata.__setitem__(group_id, common)
            )
            if self.decoder_replay is not None or (xlite_cfg is not None and xlite_cfg.enabled)
            else None,
        )
        self._prepare_decoder_replay(input_batch, cudagraph_mode, attn_groups, kv_cache_config)
        return self.attn_metadata

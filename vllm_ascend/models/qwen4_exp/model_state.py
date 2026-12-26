# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend V2 model-runner state for Qwen4Exp."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.models.qwen4_exp.cache_config import is_qsa_hisparse_enabled
from vllm_ascend.models.qwen4_exp.input_adapter import (
    Qwen4ExpPreparedInputAdapter,
)
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
    AscendMambaHybridModelState,
)

_HISTORY_BLOCK_SIZE = 64


@triton.jit(do_not_specialize=["num_reqs", "rows", "token_stride", "request_stride", "eos"])
def _ngram_history_kernel(
    token_ids,
    committed,
    requests,
    context,
    num_reqs,
    rows,
    token_stride,
    request_stride,
    eos,
    HISTORY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offset // HISTORY
    active = row < num_reqs
    safe_row = tl.where(active, row, 0)
    slot = tl.load(requests + safe_row * request_stride, active, other=0).to(tl.int64)
    start = tl.load(committed + slot, active, other=0).to(tl.int64)
    position = start + offset % HISTORY - HISTORY
    token = tl.load(
        token_ids + slot * token_stride + tl.maximum(position, 0),
        active & (position >= 0),
        other=eos,
    )
    tl.store(context + offset, token, row < rows)


class AscendQwen4ExpModelState(Qwen4ExpModelState, AscendMambaHybridModelState):
    """Qwen4Exp state with Ascend attention metadata construction.

    Method resolution order keeps the upstream PLE n-gram buffers and input
    preparation from :class:`Qwen4ExpModelState`, while ``prepare_attn``
    resolves to :class:`AscendMambaHybridModelState`, which builds Ascend
    attention metadata and stores it on the state for FULL aclgraph replay
    (UpdatableGraph task resolution reads model_state.attn_metadata).
    """

    _skip_spec_cpu_length_sync: bool
    ngram_context: torch.Tensor
    ple_query_start_loc: torch.Tensor
    recoverssm: Any

    def __init__(
        self, vllm_config: VllmConfig, model: nn.Module, encoder_cache: EncoderCache | None, device: torch.device
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        if self.uses_ngram_embedding:
            # MRV2 constructs model state inside the discardable weights pool.
            # Expose immutable PLE offsets to the worker's level-2 buffer backup.
            model.register_buffer("_qwen4_exp_ngram_context_offsets", self.ngram_context_offsets, persistent=False)
        from vllm.config import get_layers_from_vllm_config

        from .qsa import AscendQwen4ExpQSAAttention

        layers = get_layers_from_vllm_config(vllm_config, AscendQwen4ExpQSAAttention)
        max_capture = vllm_config.compilation_config.max_cudagraph_capture_size or 0
        rope_capacity = round_up(
            max(self.max_num_tokens, max_capture), vllm_config.parallel_config.tensor_parallel_size
        )
        self.qsa_prepared_input_adapter = Qwen4ExpPreparedInputAdapter(layers.values(), max_num_tokens=rope_capacity)
        self._use_triton_indexer_metadata = (
            any(layer.hisparse_cache is not None for layer in layers.values())
            and (vllm_config.speculative_config is None or vllm_config.speculative_config.method == "mtp")
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        )
        if self.uses_ngram_embedding and vllm_config.parallel_config.prefill_context_parallel_size > 1:
            # DualChunkSwap can put two segments of each request on one rank.
            capacity = 2 * self.max_num_reqs
            self.ngram_context = self.ngram_context.new_full(
                (capacity, self.ngram_context_len), self.ngram_eos_token_id
            )
            self.ple_query_start_loc = self.ple_query_start_loc.new_zeros(capacity + 1)
        self._remote_ple_layers = []
        from .ple_embedding import AscendPLEHostEmbedding, shared_ple_config

        shared = shared_ple_config(vllm_config)
        if shared is not None and shared.backend != "a3":
            for layer in model.modules():
                embedding = getattr(layer, "ngram_embedding", None)
                if isinstance(embedding, AscendPLEHostEmbedding):
                    embedding.bind_preparation()
                    self._remote_ple_layers.append(layer)

    def prepare_inputs(self, input_batch: Any, req_states: Any) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        # Qwen4Exp expands text positions to three MRoPE axes. Prepare the
        # same positions passed to forward to avoid a replay-unsafe QSA gather.
        positions = model_inputs.get("positions", input_batch.positions)
        self.qsa_prepared_input_adapter.prepare_positions(positions, input_batch.num_tokens_after_padding)
        if getattr(self, "_remote_ple_layers", ()):
            from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids

            for layer in self._remote_ple_layers:
                if input_batch.num_reqs == 0:
                    layer.ngram_embedding.clear_prepared_rows()
                    continue
                ids = ple_ngram_ids(
                    input_ids=input_batch.input_ids,
                    query_start_loc=model_inputs["query_start_loc"],
                    ngram_context=model_inputs["ngram_context"],
                    layer_multipliers=layer.layer_multipliers,
                    ngram_heads_vocab_sizes=layer.ngram_heads_vocab_sizes,
                    ngram_heads_offsets=layer.ngram_heads_offsets,
                    eos_token_id=layer.eos_token_id,
                    heads_per_ngram=layer.heads_per_ngram,
                )
                layer.ngram_embedding.prepare_rows(ids)
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        positions = model_inputs.get("positions")
        if positions is not None:
            self.qsa_prepared_input_adapter.prepare_positions(positions, num_tokens)
        for layer in self._remote_ple_layers:
            layer.ngram_embedding.clear_prepared_rows()
        return model_inputs

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig, block_tables: BlockTables) -> None:
        if is_qsa_hisparse_enabled(self.vllm_config):
            from .hisparse import bind_qsa_hisparse_kv_caches

            layer_names = (name for group in kv_cache_config.kv_cache_groups for name in group.layer_names)
            bind_qsa_hisparse_kv_caches(self.vllm_config.compilation_config.static_forward_context, layer_names)
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if self.recoverssm is not None:
            from vllm_ascend.attention.recoverssm_gdn import prepare_gdn_recoverssm

            # The V2 runner keeps the registry active across the entire upstream
            # initialization. Mamba cache views now have their final strides.
            prepare_gdn_recoverssm(self.vllm_config, kv_cache_config)

    def _should_use_triton_indexer(self, batch: AscendInputBatch, mode: CUDAGraphMode, for_capture: bool) -> bool:
        if not self._use_triton_indexer_metadata:
            return False
        # Idle DP ranks prepare metadata as dummy captures. The Indexer
        # builder checks uniformity and masks padded rows on every rank.
        if mode == CUDAGraphMode.FULL and self.vllm_config.parallel_config.data_parallel_size > 1:
            return True
        if for_capture or batch.is_dummy:
            return False
        return mode == CUDAGraphMode.NONE or (
            mode == CUDAGraphMode.FULL and batch.num_tokens == batch.num_tokens_after_padding
        )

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
        from .qsa import qsa_metadata_build_scope

        full_graph = (cudagraph_mode == CUDAGraphMode.FULL) or bool(for_capture)
        use_triton_indexer = self._should_use_triton_indexer(input_batch, cudagraph_mode, for_capture)
        with qsa_metadata_build_scope(full_graph=full_graph, use_triton_indexer=use_triton_indexer):
            metadata = super().prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
        self.qsa_prepared_input_adapter.prepare_attention_metadata(metadata, full_graph=full_graph)
        return metadata

    def _uses_global_mamba_pcp(self) -> bool:
        return True

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        # History depends on the previous step's committed tokens, never on
        # the current embedding TP reduction. Keep the graph buffer address.
        if (
            self.uses_ngram_embedding
            and not scheduled_encoder_inputs
            and input_batch.pcp is None
            and not getattr(input_batch, "is_dummy", False)
            and not input_batch.has_prefill
            and input_batch.num_reqs > 0
            and not torch.npu.is_current_stream_capturing()
        ):
            assert getattr(self, "_pending_history", None) is None
            stream = getattr(self, "_history_stream", None)
            if stream is None:
                stream = self._history_stream = torch.npu.Stream()
            main = torch.npu.current_stream()
            stream.wait_stream(main)
            try:
                with torch.npu.stream(stream):
                    result = self._build_history(input_batch, req_states)
                self._pending_history = (input_batch, req_states, result)
                return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
            except BaseException:
                main.wait_stream(stream)
                self._pending_history = None
                raise
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)

    def _prepare_ngram_context(self, input_batch, req_states):
        pending = getattr(self, "_pending_history", None)
        if pending is not None:
            self._pending_history = None
            torch.npu.current_stream().wait_stream(self._history_stream)
            if pending[0] is input_batch and pending[1] is req_states:
                return pending[2]
        return self._build_history(input_batch, req_states)

    def finish_execution(self, *, failed: bool) -> None:
        try:
            if failed:
                self._pending_history = None
                stream = getattr(self, "_history_stream", None)
                if stream is not None:
                    # A failed step may reuse pinned token history on the CPU.
                    stream.synchronize()
        finally:
            super().finish_execution(failed=failed)

    def _build_history(self, input_batch, req_states):
        use_pcp = input_batch.pcp is not None and not getattr(input_batch, "is_dummy", False)
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        if use_pcp:
            context = context[: input_batch.num_reqs_after_padding]
        if num_reqs == 0:
            context.fill_(self.ngram_eos_token_id)
            return context

        if not use_pcp and context.device.type == "npu":
            token_ids = req_states.all_token_ids.gpu
            _ngram_history_kernel[(triton.cdiv(context.numel(), _HISTORY_BLOCK_SIZE),)](
                token_ids,
                req_states.num_computed_tokens.gpu,
                input_batch.idx_mapping,
                context,
                num_reqs,
                context.shape[0],
                token_ids.stride(0),
                input_batch.idx_mapping.stride(0),
                self.ngram_eos_token_id,
                context.shape[1],
                _HISTORY_BLOCK_SIZE,
            )
            return context

        context.fill_(self.ngram_eos_token_id)

        requests = input_batch.idx_mapping[:num_reqs].long()
        if use_pcp:
            # Each local segment starts at its own position in the request.
            starts = input_batch.seq_lens[:num_reqs] - input_batch.query_start_loc[: num_reqs + 1].diff()
        else:
            starts = req_states.num_computed_tokens.gpu.index_select(0, requests)

        indices = starts.long().unsqueeze(1) + self.ngram_context_offsets
        token_ids = req_states.all_token_ids.gpu
        # On Ascend, two-dimensional advanced indexing can return -1 for
        # valid entries in the NPU view of pinned host token history.
        # `all_token_ids.gpu` is a fixed contiguous 2D buffer and
        # `ngram_context_offsets <= 0` keeps flattened indices within each row.
        flat_indices = requests.unsqueeze(1) * token_ids.shape[1] + indices.clamp_min(0)
        history = token_ids.view(-1).index_select(0, flat_indices.flatten()).view_as(indices)
        active_context = context[:num_reqs]
        torch.where(indices >= 0, history, active_context, out=active_context)
        return context

    def initialize_spec_cpu_length_sync(self, runner: Any) -> None:
        """Bind length consumers once, after target and draft KV initialization."""
        from vllm_ascend.models.qwen4_exp.cpu_length_sync import can_skip_qwen_cpu_length_sync

        drafter = getattr(runner, "speculator", None) or getattr(runner, "drafter", None)
        draft_model = getattr(drafter, "model", None)
        if isinstance(draft_model, nn.Module):
            from .qsa import AscendQwen4ExpQSAAttention

            layers = (layer for layer in draft_model.modules() if isinstance(layer, AscendQwen4ExpQSAAttention))
            self.qsa_prepared_input_adapter.register_layers(layers, is_draft=True)
        self._skip_spec_cpu_length_sync = False
        if not can_skip_qwen_cpu_length_sync(runner):
            return
        stream = getattr(runner, "num_computed_tokens_stream", None)
        if stream is None or not callable(getattr(stream, "synchronize", None)):
            return
        # Retire any profiling/previous-initialization copy before dropping
        # both its producer and consumer. This runs once, never per token.
        stream.synchronize()
        self._skip_spec_cpu_length_sync = True

    def can_skip_spec_cpu_length_sync(self) -> bool:
        """Keep the D2H producer and consumer on the same stable decision."""
        return getattr(self, "_skip_spec_cpu_length_sync", False) is True


__all__ = ["AscendQwen4ExpModelState"]

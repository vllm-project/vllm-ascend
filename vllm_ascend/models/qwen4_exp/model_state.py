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
from vllm_ascend.ops.triton.qwen4_exp import qsa_metadata
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
    AscendMambaHybridModelState,
)


class AscendQwen4ExpModelState(Qwen4ExpModelState, AscendMambaHybridModelState):
    """Qwen4Exp state with Ascend attention metadata construction.

    Method resolution order keeps the upstream PLE n-gram buffers and input
    preparation from :class:`Qwen4ExpModelState`, while ``prepare_attn``
    resolves to :class:`AscendMambaHybridModelState`, which builds Ascend
    attention metadata and stores it on the state for FULL aclgraph replay
    (UpdatableGraph task resolution reads model_state.attn_metadata).
    """

    # Eager reference support; performance and graph support require separate validation.
    supports_mtp_tree = True
    # A development capability gate; device/APC correctness is validated separately.
    supports_mtp_tree_prefix_caching = True
    # The method-specific QSA backend is checked before constructing this state.
    supports_dflash_tree = True
    supports_dflash_tree_prefix_caching = True
    supports_qsa_chain_segments = True
    supports_qsa_canonical_no_journal = True
    supports_fused_tree_gdn = True
    supports_fused_tree_ple = True
    supports_strided_tree_qsa_rows = True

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
        self.tree = None
        from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config

        tree_config = get_tree_spec_config(vllm_config)
        if tree_config is not None:
            self._initialize_qwen4_tree(vllm_config, model, device, tree_config)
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
        # Memory/idle dummy forwards may skip prepare_attn entirely, so no
        # tree step has been recorded (or the previous real step is stale).
        # Preserve upstream dummy PLE shapes; fixed tree buffers were already
        # allocated in __init__. Eager real forwards still use tree ancestry.
        if not input_batch.is_dummy and self.tree is not None and input_batch.spec_tree_parents is not None:
            self._prepare_tree_ngram_inputs(input_batch, model_inputs)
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
        if self.tree is not None and self.tree.prefix_caching:
            self.tree.gdn_metadata = metadata
            accepted = self.tree.spec_accepted_before
            if accepted is not None and accepted.numel():
                for transaction in self.tree.ple_transactions:
                    entry = metadata.get(transaction.layer_prefix)
                    if entry is not None and entry.spec_sequence_masks is not None:
                        if entry.num_spec_decodes != accepted.numel():
                            raise ValueError("PLE speculative metadata does not match tree request ordering")
                        if (
                            entry.spec_state_indices_tensor is None
                            or entry.spec_state_indices_tensor.shape[0] < accepted.numel()
                        ):
                            raise ValueError("PLE speculative metadata is missing request state slots")
                        entry.num_accepted_tokens = accepted
        return metadata

    def _uses_global_mamba_pcp(self) -> bool:
        return True

    def _prepare_ngram_context(self, input_batch, req_states):
        is_dummy = getattr(input_batch, "is_dummy", False)
        use_pcp = not is_dummy and input_batch.pcp is not None
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        if use_pcp:
            context = context[: input_batch.num_reqs_after_padding]

        if not is_dummy and context.device.type == "npu" and qsa_metadata.HAS_TRITON:
            return qsa_metadata.prepare_ple_ngram_context_ascend(
                context,
                input_batch.idx_mapping,
                req_states.all_token_ids.gpu,
                num_reqs=num_reqs,
                eos_token_id=self.ngram_eos_token_id,
                num_computed_tokens=None if use_pcp else req_states.num_computed_tokens.gpu,
                seq_lens=input_batch.seq_lens if use_pcp else None,
                query_start_loc=input_batch.query_start_loc if use_pcp else None,
            )

        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            return context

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
        context[:num_reqs].copy_(torch.where(indices >= 0, history, self.ngram_eos_token_id))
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

    def _initialize_qwen4_tree(self, config, model, device, tree_config):
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
        from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer

        from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention

        from .ple import AscendPLELayer
        from .qsa import AscendQwen4ExpQSAAttention
        from .tree_ple_state import Qwen4PLETreeTransaction
        from .tree_state import Qwen4TreeState

        if not config.model_config.enforce_eager:
            raise ValueError("Qwen4 tree reference verification requires enforce_eager=True")
        method = config.speculative_config.method
        if method not in ("mtp", "dflash"):
            raise ValueError("Qwen4 tree verification requires MTP or DFlash")
        # Only MTP binds static topology. DFlash keeps the live GPU parents.
        depth = config.speculative_config.num_speculative_tokens
        slots = config.num_speculative_tokens + 1
        if depth < 1 or depth >= slots:
            raise ValueError("invalid Qwen4 tree draft depth or node budget")
        qsa = [layer for layer in model.modules() if isinstance(layer, AscendQwen4ExpQSAAttention)]
        capability = "supports_mtp_tree" if method == "mtp" else "supports_dflash_tree"
        if any(not getattr(layer, capability, False) for layer in qsa):
            raise ValueError(f"Qwen4 QSA {method} tree cache transactions are not available")
        self.tree = Qwen4TreeState(config, device, slots, depth)
        self._mtp_tree_topology_bound = False
        self.tree.qsa_layers = qsa
        for layer in qsa:
            layer.tree_state = self.tree
        for layer in model.modules():
            if isinstance(layer, Qwen4ExpPLELayer) and not isinstance(layer, AscendPLELayer):
                raise ValueError("Qwen4 tree verification requires the Ascend PLE transaction backend")
            if isinstance(layer, (AscendGatedDeltaNetAttention, QwenGatedDeltaNetAttention)):
                # The standard worker patches methods onto the upstream Qwen
                # class; its instances do not become Ascend subclass instances.
                # Require both known ancestry and the actual Ascend methods.
                if (
                    type(layer)._forward_core is not AscendGatedDeltaNetAttention._forward_core
                    or type(layer).get_attn_backend is not AscendGatedDeltaNetAttention.get_attn_backend
                ):
                    raise ValueError("Qwen4 tree GDN requires the Ascend patched core and attention backend")
                if any(existing.prefix == layer.prefix for existing in self.tree.gdn_layers):
                    raise ValueError("Qwen4 tree GDN layer prefixes must be unique")
                layer.tree_state = self.tree
                self.tree.gdn_layers.append(layer)
            elif isinstance(layer, AscendPLELayer):
                if tree_config.ple_fused_convolution:
                    taps = layer.conv1d.weight.shape[-1]
                    dilation = layer.short_conv_dilation
                    if not 2 <= taps <= 4 or type(dilation) is not int or not 1 <= dilation <= 3:
                        raise ValueError("Fused tree PLE requires kernel2..4 and dilation1..3")
                transaction = Qwen4PLETreeTransaction(
                    self.tree,
                    use_fused_convolution=tree_config.ple_fused_convolution,
                )
                transaction.layer_prefix = layer.prefix
                layer.tree_transaction = transaction
                self.tree.ple_transactions.append(transaction)
        if not self.tree.gdn_layers:
            raise ValueError("Qwen4 tree verification requires registered Ascend GDN target layers")
        if self.uses_ngram_embedding:
            self._tree_ngram_context = self.ngram_context.new_empty((self.max_num_tokens, self.ngram_context_len))
            self._tree_ple_query_start_loc = torch.arange(
                self.max_num_tokens + 1, device=device, dtype=self.ple_query_start_loc.dtype
            )

    def bind_mtp_tree_topology(self, parents, depths):
        if self.tree is None or self.tree.mode != "mtp":
            raise ValueError("static MTP topology cannot be bound to a dynamic DFlash tree")
        if len(parents) != self.tree.slots or len(depths) != self.tree.slots:
            raise ValueError("MTP topology must match the allocated Qwen4 tree budget")
        self.tree.parents_host = tuple(parents)
        self.tree.depths_host = tuple(depths)
        self.tree.max_depth = max(depths)
        self._mtp_tree_topology_bound = True

    def bind_dflash_tree_depth(self, depth):
        """Optionally bound QSA journals using the actual draft's step count.

        Target config num_speculative_tokens is B after target_config, so it
        must never be treated as the original draft depth K. The speculator
        may pass its real K; otherwise slots-1 remains a safe upper bound.
        """
        if self.tree is None or self.tree.mode != "dflash":
            raise ValueError("DFlash depth requires a dynamic DFlash tree state")
        if type(depth) is not int or not 1 <= depth < self.tree.slots:
            raise ValueError("DFlash depth must fit the allocated tree budget")
        self.tree.max_depth = depth

    def record_tree_step(self, batch, prefill, num_reqs, capture, slots):
        if self.tree is None:
            raise ValueError("Qwen4 tree state has not been initialized")
        if self.tree.mode == "mtp" and not getattr(self, "_mtp_tree_topology_bound", False) and not batch.is_dummy:
            raise ValueError("Qwen4 MTP tree topology must be bound before verification")
        if self.tree.prefix_caching:
            # The pre-copy may have reset acceptance to the neutral offset.
            mapping = batch.idx_mapping[: batch.num_reqs].long()
            accepted = self.num_accepted_tokens_gpu.index_select(0, mapping)
            self.tree.history[mapping] = accepted[:, None] - 1 + self.tree.initial
        result = self.tree.record(batch, prefill, num_reqs, capture, slots)
        if self.tree.prefix_caching:
            from .tree_apc import gather_tree_accepted

            self.tree.accepted_before, self.tree.spec_accepted_before = gather_tree_accepted(
                self.num_accepted_tokens_gpu, batch.idx_mapping, self.tree.counts_host
            )
        return result

    def commit_tree_step(self, input_batch, num_sampled):
        if self.tree is not None:
            self.tree.commit(input_batch, num_sampled)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        if self.tree is not None:
            self.tree.history[req_index].copy_(self.tree.initial)

    def _prepare_tree_ngram_inputs(self, batch, model_inputs):
        if not self.uses_ngram_embedding:
            return
        from .tree_metadata import fill_tree_ngram_context

        n = batch.num_tokens_after_padding
        out = self._tree_ngram_context[:n]
        out.fill_(self.ngram_eos_token_id)
        prefix = model_inputs["ngram_context"]
        starts = batch.query_start_loc_np
        for row in range(batch.num_reqs):
            start, stop = int(starts[row]), int(starts[row + 1])
            count = stop - start
            if not count:
                continue
            if self.tree.counts_host[row] >= 0:
                parents = batch.spec_tree_parents[row : row + 1, :count]
            else:
                parents = torch.arange(-1, count - 1, device=out.device, dtype=torch.int32).unsqueeze(0)
            fill_tree_ngram_context(
                batch.input_ids[start:stop].unsqueeze(0),
                parents,
                prefix[row : row + 1],
                out[start:stop].unsqueeze(0),
            )
        model_inputs["ngram_context"] = out
        # Singleton n-grams consume the explicitly prepared parent history.
        model_inputs["query_start_loc"] = self._tree_ple_query_start_loc[: n + 1]


__all__ = ["AscendQwen4ExpModelState"]

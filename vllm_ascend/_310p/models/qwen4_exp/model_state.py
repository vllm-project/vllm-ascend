# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.worker.v2.model_state import Ascend310PMambaHybridModelState
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState

from .ple_history import PLEHistory
from .qsa import use_native_qsa, use_native_qsa_decode
from .qsa_state import QSAPageState


class AscendQwen4Exp310ModelState(QSAPageState, PLEHistory, AscendQwen4ExpModelState, Ascend310PMambaHybridModelState):
    """Prepare stable Decode inputs before ACLGraph replay."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        layers = self.qsa_prepared_input_adapter._layers
        if self.rope_state is not None and layers:
            self.rope_state.position_limit = min(
                module.rotary_emb.cos_sin_cache.shape[0] for layer in layers for module in (layer, layer.indexer)
            )
        self._allow_native_qsa = use_native_qsa(vllm_config)
        self._decode_graph = not vllm_config.model_config.enforce_eager
        if not self._decode_graph:
            return
        self._use_native_qsa_decode = use_native_qsa_decode(vllm_config)
        budget = vllm_config.model_config.hf_text_config.indexer_budget
        self._graph_arange = torch.arange(budget, device=device, dtype=torch.int64)
        max_requests = vllm_config.scheduler_config.max_num_seqs
        self._graph_query_len = vllm_config.num_speculative_tokens + 1
        capacity = max_requests * self._graph_query_len
        self._graph_qsa_capacity = capacity
        self._visible_kv = None
        self._uses_sparse_qsa_graph = self._use_native_qsa_decode or vllm_config.model_config.max_model_len > budget
        self._qsa_compress_ratio = vllm_config.model_config.hf_text_config.indexer_compress_ratio
        self._graph_ple = {}
        self._ple_template = (
            torch.zeros(max_requests, device=device, dtype=torch.int64),
            torch.zeros(max_requests, device=device, dtype=torch.bool),
            torch.zeros(max_requests, device=device, dtype=torch.int64),
        )
        self._graph_qsa_layers = tuple(
            layer for layer in self.qsa_prepared_input_adapter._layers if not layer.layer_name.startswith("mtp.")
        )
        self._ple_capacity = capacity
        self._graph_ple_layers = []
        from .ple_embedding import Ascend310PPLEHostEmbedding

        for layer in model.modules():
            embedding = getattr(layer, "ngram_embedding", None)
            if isinstance(embedding, Ascend310PPLEHostEmbedding):
                embedding.init_310p_graph_rows(capacity, layer.ngram_heads, device)
                self._graph_ple_layers.append(layer)

    _allow_native_qsa = False
    _graph_ple_layers = ()
    _use_native_qsa_decode = False
    _qsa_rows = None
    _native_decode_cache = None

    @property
    def uses_captured_rotary_inputs(self):
        return self._native_decode_cache is not None

    def add_request(self, req_index, new_req_data):
        # Raw index keys are request-private. A cache hit must never need
        # tokens from an incomplete group stored in another request's ring.
        if self.mamba_prefix_caching:
            hit = new_req_data.num_computed_tokens
            text = self.vllm_config.model_config.hf_text_config
            width = getattr(self.cache_config, "mamba_block_size", None) or self.cache_config.block_size
            if hit % width or hit % text.indexer_compress_ratio:
                raise ValueError("310P Qwen4 prefix hits must align to the cache block and compression group")
        super().add_request(req_index, new_req_data)

    def preprocess_state(self, input_batch, block_tables, kv_cache_config, num_computed_tokens):
        super().preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens)
        if not self.vllm_config.num_speculative_tokens:
            return

        request_indices = input_batch.idx_mapping_np
        offsets = self._num_accepted_tokens_cpu[request_indices] - 1
        rows = np.flatnonzero((offsets > 0) & (input_batch.num_scheduled_tokens == 1) & ~input_batch.is_prefilling_np)
        if not rows.size:
            return

        assert input_batch.block_tables_np is not None
        layers = self.vllm_config.compilation_config.static_forward_context
        # All GDN layers in a cache group use the same physical slots. Each row
        # can accept a different prefix of the speculative window.
        if np.any(offsets[rows] > self.vllm_config.num_speculative_tokens):
            raise ValueError("310P Qwen4 GDN state commit exceeds the draft capacity")
        columns = self._mamba_state_idx_cpu[request_indices[rows]] if self.mamba_prefix_caching else 0
        for group, host_table in zip(kv_cache_config.kv_cache_groups, input_batch.block_tables_np, strict=True):
            slots = None
            for name in group.layer_names:
                layer = layers[name]
                if not isinstance(layer, AscendGatedDeltaNetAttention310):
                    continue
                conv_state, ssm_state = layer.kv_cache
                history = layer.conv_kernel_size - 1
                if slots is None:
                    slots = torch.as_tensor(
                        np.stack((host_table[rows, columns], host_table[rows, columns + offsets[rows]])),
                        device=conv_state.device,
                        dtype=torch.long,
                    )
                base, accepted = slots.unbind()
                # Gather before writing to avoid overlapping rolling windows.
                windows = conv_state.index_select(0, base)
                shifts = torch.as_tensor(offsets[rows], device=windows.device, dtype=torch.long)
                positions = shifts[:, None] + torch.arange(history, device=windows.device)
                indices = positions.unsqueeze(-1).expand(-1, -1, windows.shape[-1])
                windows[:, :history].copy_(windows.gather(1, indices))
                conv_state.index_copy_(0, base, windows)
                ssm_state.index_copy_(0, base, ssm_state.index_select(0, accepted))

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
    ):
        # Cache hits bypass the parent, so enforce its DBO contract here too.
        assert ubatch_idx == 0, "DBO is not supported on Ascend"
        batch = input_batch
        if not for_capture and not getattr(batch, "is_dummy", False) and kv_cache_config is not None:
            self._validate_qsa_pages(batch, kv_cache_config)
        active = self._decode_graph and (for_capture or cudagraph_mode == CUDAGraphMode.FULL)
        replay = active and not for_capture
        if active:
            self._validate_shared_qsa_cache_groups(kv_cache_config)
        groups, tables = self._decode_tables(batch, attn_groups, replay, for_capture)
        snapshot = self._decode_snapshot(batch, kv_cache_config, groups) if replay and tables is not None else None
        previous, self._native_decode_cache = self._native_decode_cache, None
        if snapshot is not None and previous is not None and snapshot.follows(previous[0]):
            self._refresh_capture_seq_lens(batch.seq_lens)
            layer = self._graph_qsa_layers[0]
            self._stage_native_rows(batch, tables, layer)
            metadata = previous[1]
            metadata[layer.layer_name].qsa_310_decode_inputs.schedules.clear()
        else:
            metadata = super().prepare_attn(
                batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
            )
            self._prepare_step_metadata(batch, metadata, active, for_capture, tables)
        if snapshot is not None:
            self._native_decode_cache = (snapshot, metadata)
        return metadata

    def _prepare_step_metadata(self, batch, metadata, active, capture, tables):
        from .ple import prepare_ple_decode_offsets, prepare_ple_graph_inputs

        if self._graph_ple_layers:
            stage = active or (
                self._can_stage_decode_ple(batch) and batch.num_tokens_after_padding <= self._ple_capacity
            )
            for layer in self._graph_ple_layers:
                layer.ngram_embedding.use_310p_graph_rows = stage

        if not active and tables is None:
            # A one-token chunked prefill can be counted as a decode by the indexer.
            phases = getattr(batch, "is_prefilling_np", None)
            for layer in self.qsa_prepared_input_adapter._layers:
                if layer.layer_name not in metadata:
                    continue
                main = metadata[layer.layer_name]
                main.qsa_310_is_prefilling = phases
                # Draft passes can change boundaries in place.
                main.qsa_310_allow_prefill = not self.vllm_config.num_speculative_tokens and not layer.is_mtp_qsa
                main.qsa_310_allow_native_decode = self._allow_native_qsa
                if main.qsa_310_allow_prefill:
                    raw = metadata[layer.indexer.raw_key_cache.prefix]
                    raw.qsa_310_host_layout = None
            if not capture and self.vllm_config.num_speculative_tokens:
                accepted = self._num_accepted_tokens_cpu[batch.idx_mapping_np]
                prepare_ple_decode_offsets(metadata, accepted, batch.num_scheduled_tokens)
            return
        inputs = self._prepare_qsa_inputs(batch, metadata, capture, tables)
        for layer in self._graph_qsa_layers:
            metadata[layer.layer_name].qsa_310_decode_inputs = inputs
        if active:
            padding_base = getattr(self, "_padding_base", None)
            if isinstance(self._graph_ple, dict):
                from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata

                for name, item in metadata.items():
                    if isinstance(item, PleShortConvAttentionMetadata) and name not in self._graph_ple:
                        self._graph_ple[name] = tuple(torch.zeros_like(t) for t in self._ple_template)
            prepare_ple_graph_inputs(metadata, batch, self._graph_ple, self._graph_query_len, capture, padding_base)

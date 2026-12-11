# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.worker.v2.model_state import Ascend310PMambaHybridModelState
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState


class AscendQwen4Exp310ModelState(AscendQwen4ExpModelState, Ascend310PMambaHybridModelState):
    """Prepare stable Decode inputs before ACLGraph replay."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._decode_graph = not vllm_config.model_config.enforce_eager
        if not self._decode_graph:
            return
        budget = vllm_config.model_config.hf_text_config.indexer_budget
        self._graph_arange = torch.arange(budget, device=device, dtype=torch.int64)
        max_requests = vllm_config.scheduler_config.max_num_seqs
        self._graph_query_len = vllm_config.num_speculative_tokens + 1
        capacity = max_requests * self._graph_query_len
        self._graph_qsa = (
            torch.zeros(capacity, device=device, dtype=torch.int64),
            torch.zeros((capacity, budget), device=device, dtype=torch.int64),
            torch.ones((capacity, budget), device=device, dtype=torch.bool),
        )
        max_len = vllm_config.model_config.max_model_len
        self._graph_long_qsa = None
        if max_len > budget:
            if capacity != 1:
                raise ValueError("310P long QSA graph requires one request and one query")
            self._graph_long_qsa = (
                torch.zeros(1, device=device, dtype=torch.long),
                torch.zeros(1, device=device, dtype=torch.long),
                torch.zeros(1, device=device, dtype=torch.long),
                torch.zeros(max_len, device=device, dtype=torch.long),
                torch.zeros(max_len // 4, device=device, dtype=torch.long),
            )
            self._graph_main_columns = torch.arange(max_len, device=device, dtype=torch.long)
            self._graph_group_columns = torch.arange(max_len // 4, device=device, dtype=torch.long)
        self._graph_ple = (
            torch.zeros(max_requests, device=device, dtype=torch.int64),
            torch.zeros(max_requests, device=device, dtype=torch.bool),
            torch.zeros(max_requests, device=device, dtype=torch.int64),
        )
        self._graph_qsa_layers = tuple(
            layer for layer in self.qsa_prepared_input_adapter._layers if not layer.layer_name.startswith("mtp.")
        )
        self._graph_ple_layers = []
        from vllm_ascend.models.qwen4_exp.ple_embedding import AscendPLEHostEmbedding

        for layer in model.modules():
            embedding = getattr(layer, "ngram_embedding", None)
            if isinstance(embedding, AscendPLEHostEmbedding):
                embedding.init_310p_graph_rows(capacity, layer.ngram_heads, device)
                self._graph_ple_layers.append(layer)

    def prepare_attn(self, *args, **kwargs):
        metadata = super().prepare_attn(*args, **kwargs)
        batch = args[0] if args else kwargs["input_batch"]
        capture = kwargs.get("for_capture", args[6] if len(args) > 6 else False)
        mode = kwargs.get("cudagraph_mode", args[1] if len(args) > 1 else None)
        active = self._decode_graph and (mode == CUDAGraphMode.FULL or capture)
        for layer in getattr(self, "_graph_ple_layers", ()):
            layer.ngram_embedding.use_310p_graph_rows = active
        from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata

        if not active:
            if not capture and self.vllm_config.num_speculative_tokens:
                accepted = self._num_accepted_tokens_cpu[batch.idx_mapping_np]
                scheduled = batch.num_scheduled_tokens
                # A width-one row is not a verify row on this runner. The
                # upstream PLE builder preserves their relative request order.
                offsets = [int(count) - 1 for count in accepted[scheduled == 1]]
                if any(offsets):
                    for item in metadata.values():
                        if isinstance(item, PleShortConvAttentionMetadata) and item.num_decodes:
                            item.ple_310_decode_offsets = offsets[: item.num_decodes]
            return metadata
        tokens = batch.num_tokens_after_padding
        if tokens > self._graph_qsa[0].numel():
            raise ValueError("310P Qwen4 Decode ACLGraph exceeds its configured capacity")
        qsa_inputs = tuple(t[:tokens] for t in self._graph_qsa)
        slot, indices, visible = qsa_inputs
        live = 0 if capture else batch.num_tokens
        if live < tokens:
            slot[live:].zero_()
            indices[live:].zero_()
            visible[live:].zero_()
            visible[live:, 0] = True
        long_inputs = self._graph_long_qsa
        if long_inputs is not None and live and self._graph_qsa_layers:
            layer = self._graph_qsa_layers[0]
            main = metadata[layer.layer_name]
            side = metadata[layer.indexer.raw_key_cache.prefix]
            compressed = metadata[layer.indexer.compressed_key_cache.prefix]
            pos, raw_page, main_slot, kv_rows, group_rows = long_inputs
            pos.copy_(side.logical_positions[:1])
            raw_page.copy_(side.block_table[0, :1])
            main_slot.copy_(main.slot_mapping[:1])
            page = layer.kv_cache[0].shape[1]
            group_cache = layer.indexer.compressed_key_cache.kv_cache
            group_page = group_cache.shape[2] if group_cache.shape[1] == 1 else group_cache.shape[1]
            main_columns = torch.minimum(self._graph_main_columns, pos)
            group_columns = torch.minimum(self._graph_group_columns, ((pos + 1) // 4 - 1).clamp_min(0))
            kv_rows.copy_(main.block_table[0].index_select(0, main_columns // page) * page + main_columns % page)
            group_rows.copy_(
                compressed.block_table[0].index_select(0, group_columns // group_page) * group_page
                + group_columns % group_page
            )
        elif live and self._graph_qsa_layers:
            layer = self._graph_qsa_layers[0]
            main = metadata[layer.layer_name]
            side = metadata[layer.indexer.raw_key_cache.prefix]
            page = layer.kv_cache[0].shape[1]
            if int(batch.seq_lens_np[: batch.num_reqs].max()) > self._graph_arange.numel():
                raise ValueError("310P Qwen4 Decode ACLGraph exceeds the dense QSA budget")
            pos = side.logical_positions[:live].long().unsqueeze(1)
            req = side.token_to_req[:live].long()
            visible[:live].copy_(self._graph_arange <= pos)
            col = torch.minimum(self._graph_arange, pos)
            pages = main.block_table.index_select(0, req).gather(1, col // page)
            indices[:live].copy_(pages * page + col % page)
            slot[:live].copy_(main.slot_mapping[:live])
        for layer in self._graph_qsa_layers:
            if long_inputs is None:
                metadata[layer.layer_name].qsa_310_graph_inputs = qsa_inputs
            else:
                metadata[layer.layer_name].qsa_310_long_graph_inputs = long_inputs
        rows = batch.num_reqs_after_padding
        if rows == 0 or tokens % rows or not 1 <= tokens // rows <= self._graph_query_len:
            raise ValueError("310P Qwen4 Decode ACLGraph requires uniform query widths")
        ple_inputs = tuple(t[:rows] for t in self._graph_ple)
        conv_slot, initial, accepted_offset = ple_inputs
        for item in metadata.values():
            if not isinstance(item, PleShortConvAttentionMetadata):
                continue
            conv_slot.zero_()
            initial.zero_()
            accepted_offset.zero_()
            if not capture:
                if item.spec_state_indices_tensor is not None:
                    states = item.spec_state_indices_tensor[:rows].reshape(-1)
                    accepted = item.num_accepted_tokens[:rows]
                    accepted_offset[: accepted.numel()].copy_((accepted - 1).clamp(0, self._graph_query_len - 1))
                    initial[: states.numel()].fill_(True)
                else:
                    states = item.state_indices_tensor[:rows].reshape(-1)
                    flags = item.has_initial_states_d
                    if flags is None:
                        initial[: states.numel()].fill_(True)
                    else:
                        initial[: min(rows, flags.numel())].copy_(flags[:rows])
                conv_slot[: states.numel()].copy_(states.clamp_min(0))
                initial.logical_and_(conv_slot > 0)
            item.ple_310_graph_inputs = ple_inputs
        return metadata

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        for layer in getattr(self, "_graph_ple_layers", ()):
            embedding = layer.ngram_embedding
            if embedding.use_310p_graph_rows:
                from .ple import ple_ngram_ids

                ids = ple_ngram_ids(
                    input_batch.input_ids[: input_batch.num_tokens_after_padding],
                    inputs["query_start_loc"],
                    inputs["ngram_context"],
                    layer.layer_multipliers,
                    layer.ngram_heads_vocab_sizes,
                    layer.ngram_heads_offsets,
                    layer.eos_token_id,
                    layer.heads_per_ngram,
                    return_cpu=True,
                )
                embedding.stage_310p_graph_rows(ids)
        return inputs

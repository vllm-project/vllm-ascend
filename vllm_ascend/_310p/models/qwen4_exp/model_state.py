# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.worker.v2.model_state import Ascend310PMambaHybridModelState
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState


def _native_single_ids(token, history, constants, eos, heads):
    """Hash one host token with the same signed wraparound as torch.int64."""
    multipliers, sizes, offsets = constants
    value = int(token) * multipliers[0]
    crossed = False
    ids = []
    for shift, prev in enumerate(reversed(history), 1):
        crossed |= prev == eos
        value ^= (eos if crossed else prev) * multipliers[shift]
        signed = ((value + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)
        start = (shift - 1) * heads
        ids.extend(signed % sizes[i] + offsets[i] for i in range(start, min(start + heads, len(sizes))))
    assert len(ids) == len(sizes)
    return torch.tensor([ids], dtype=torch.int64, device="cpu")


class AscendQwen4Exp310ModelState(AscendQwen4ExpModelState, Ascend310PMambaHybridModelState):
    """Prepare stable Decode inputs before ACLGraph replay."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._decode_graph = not vllm_config.model_config.enforce_eager
        if not self._decode_graph:
            return
        self._native_single_replay = (
            vllm_config.scheduler_config.max_num_seqs == 1
            and not vllm_config.num_speculative_tokens
            and get_ascend_config().enable_native_sparse_attention
        )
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
        self._graph_long_qsa = None
        self._qsa_compress_ratio = vllm_config.model_config.hf_text_config.indexer_compress_ratio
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
        self._ple_hash_constants_cpu = {}

    def _init_long_qsa_graph_inputs(self) -> None:
        # vLLM may reduce max_model_len after measuring KV cache capacity.
        # Use that final value at graph capture and keep the buffers for replay.
        max_len = self.vllm_config.model_config.max_model_len
        if max_len <= self._graph_arange.numel():
            return
        if self._graph_qsa[0].numel() != 1:
            raise ValueError("310P long QSA graph requires one request and one query")
        group_count = max_len // self._qsa_compress_ratio
        device = self._graph_arange.device
        sizes = (1, 1, 1, max_len, group_count)
        self._graph_qsa_storage = torch.zeros(sum(sizes), device=device, dtype=torch.long)
        self._graph_long_qsa = self._graph_qsa_storage.split(sizes)
        self._host_columns = np.arange(max_len, dtype=np.int64)
        self._graph_main_columns = torch.arange(max_len, device=device, dtype=torch.long)
        self._graph_group_columns = torch.arange(group_count, device=device, dtype=torch.long)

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
        for group, host_table in zip(kv_cache_config.kv_cache_groups, input_batch.block_tables_np, strict=True):
            for name in group.layer_names:
                layer = layers[name]
                if not isinstance(layer, AscendGatedDeltaNetAttention310):
                    continue
                conv_state, ssm_state = layer.kv_cache
                history = layer.conv_kernel_size - 1
                for row in rows:
                    offset = int(offsets[row])
                    column = int(self._mamba_state_idx_cpu[request_indices[row]]) if self.mamba_prefix_caching else 0
                    base_slot = int(host_table[row, column])
                    accepted_slot = int(host_table[row, column + offset])
                    # A width-one step uses the base SSM slot and the first
                    # history window. PLE still needs the original accept count.
                    conv = conv_state[base_slot]
                    conv[:history].copy_(conv[offset : offset + history].clone())
                    ssm_state[base_slot].copy_(ssm_state[accepted_slot])

    def _stage_native_rows(self, batch, layout, layer):
        # Reuse the runner's current gathered CPU page tables, including remaps.
        main_idx, raw_idx, compressed_idx = layout
        tables = batch.block_tables_np
        pos = int(batch.seq_lens_np[0]) - 1
        width = layer.kv_cache[0].shape[1]
        groups = layer.indexer.compressed_key_cache.kv_cache
        group_width = groups.shape[2] if groups.shape[1] == 1 else groups.shape[1]
        staging = torch.empty(
            self._graph_qsa_storage.shape,
            dtype=torch.int64,
            device="cpu",
            pin_memory=self._graph_qsa_storage.device.type == "npu",
        )
        rows = staging.numpy()
        split = 3 + self._host_columns.size

        def address(dst, table, page_size, last):
            # Expand live pages only. Padding must repeat the last physical row.
            n = last + 1
            whole, rest = divmod(n, page_size)
            columns = self._host_columns[:page_size]
            if whole:
                bases = table[0, :whole].astype(np.int64) * page_size
                np.add(bases[:, None], columns, out=dst[: whole * page_size].reshape(whole, page_size))
            if rest:
                dst[whole * page_size : n] = np.int64(table[0, whole]) * page_size + columns[:rest]
            dst[n:] = dst[last]

        address(rows[3:split], tables[main_idx], width, pos)
        address(rows[split:], tables[compressed_idx], group_width, max((pos + 1) // self._qsa_compress_ratio - 1, 0))
        rows[:3] = pos, tables[raw_idx][0, 0], rows[3 + pos]
        self._graph_qsa_storage.copy_(staging, non_blocking=True)

    def _native_replay_layout(self, groups):
        """Cache group indices only. Block tables can change on every replay."""
        cached = getattr(self, "_native_qsa_layout", None)
        if cached is not None and cached[0] is groups:
            return cached[1]

        raw = {layer.indexer.raw_key_cache.prefix for layer in self._graph_qsa_layers}
        compressed = {layer.indexer.compressed_key_cache.prefix for layer in self._graph_qsa_layers}
        indexers = raw | compressed
        indices = {}
        filtered = []
        for idx, items in enumerate(groups):
            kept = []
            for group in items:
                names = set(group.layer_names)
                if not names or not names.issubset(indexers):
                    kept.append(group)
                    continue
                for name in names:
                    if name in indices:
                        return None
                    indices[name] = idx
            filtered.append(kept)
        if indices.keys() != indexers:
            return None
        raw_ids = {indices[name] for name in raw}
        compressed_ids = {indices[name] for name in compressed}
        if len(raw_ids) != 1 or len(compressed_ids) != 1:
            return None
        main_name = self._graph_qsa_layers[0].layer_name
        main_ids = [i for i, items in enumerate(groups) for group in items if main_name in group.layer_names]
        if len(main_ids) != 1:
            return None
        layout = (filtered, main_ids[0], raw_ids.pop(), compressed_ids.pop())
        self._native_qsa_layout = (groups, layout)
        return layout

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
        batch = input_batch
        capture = for_capture
        active = self._decode_graph and (cudagraph_mode == CUDAGraphMode.FULL or capture)
        replay_tables = None
        # Single-query native FULL replay reads the captured long QSA buffers.
        # Keep normal indexer metadata for capture, eager, and mixed batches.
        if (
            active
            and not capture
            and get_ascend_config().enable_native_sparse_attention
            and self._graph_long_qsa is not None
            and self._graph_qsa_layers
            and batch.num_reqs == batch.num_tokens == batch.num_tokens_after_padding == 1
            and not batch.is_prefilling_np.any()
            and batch.pcp is None
            and not self.vllm_config.num_speculative_tokens
        ):
            layout = self._native_replay_layout(attn_groups) if batch.block_tables_np is not None else None
            if layout is not None:
                attn_groups, *replay_tables = layout

        # Only fixed-shape native replay consumes these captured state slots.
        # Snapshot the runner's mutable page tables. Any intervening capture,
        # prefill, remap or nonconsecutive step must rebuild the metadata.
        previous = getattr(self, "_native_decode_cache", None)
        self._native_decode_cache = None
        replay_key = None
        if (
            replay_tables is not None
            and ubatch_idx == 0
            and not getattr(batch, "is_dummy", False)
            and not self.mamba_prefix_caching
            and not getattr(self, "prefix_caching", False)
            and all(table is not None for table in batch.block_tables_np)
            and getattr(self, "recoverssm", None) is None
            and batch.num_reqs_after_padding == 1
            and int(batch.seq_lens_np[0]) > 1
        ):
            seq = int(batch.seq_lens_np[0])
            replay_key = (
                batch.req_ids[0],
                int(batch.idx_mapping_np[0]),
                id(kv_cache_config),
                id(attn_groups),
                tuple(table[0].tobytes() for table in batch.block_tables_np),
            )
            if previous is not None and previous[:2] == (replay_key, seq - 1):
                self._refresh_capture_seq_lens(batch.seq_lens)
                self._stage_native_rows(batch, replay_tables, self._graph_qsa_layers[0])
                self._native_decode_cache = (replay_key, seq, previous[2])
                return previous[2]

        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
        )
        for layer in getattr(self, "_graph_ple_layers", ()):
            layer.ngram_embedding.use_310p_graph_rows = active
        from vllm.v1.attention.backends.short_conv_attn import (
            PleShortConvAttentionMetadata,
        )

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
        if self._graph_long_qsa is None:
            self._init_long_qsa_graph_inputs()
        long_inputs = self._graph_long_qsa
        if long_inputs is not None and live and self._graph_qsa_layers:
            layer = self._graph_qsa_layers[0]
            if replay_tables is not None:
                self._stage_native_rows(batch, replay_tables, layer)
            else:
                main = metadata[layer.layer_name]
                pos, raw_page, main_slot, kv_rows, group_rows = long_inputs
                side = metadata[layer.indexer.raw_key_cache.prefix]
                compressed_table = metadata[layer.indexer.compressed_key_cache.prefix].block_table
                pos.copy_(side.logical_positions[:1])
                raw_page.copy_(side.block_table[0, :1])
                main_slot.copy_(main.slot_mapping[:1])
                page = layer.kv_cache[0].shape[1]
                group_cache = layer.indexer.compressed_key_cache.kv_cache
                group_page = group_cache.shape[2] if group_cache.shape[1] == 1 else group_cache.shape[1]
                main_columns = torch.minimum(self._graph_main_columns, pos)
                group_columns = torch.minimum(
                    self._graph_group_columns,
                    ((pos + 1) // self._qsa_compress_ratio - 1).clamp_min(0),
                )
                kv_rows.copy_(main.block_table[0].index_select(0, main_columns // page) * page + main_columns % page)
                group_rows.copy_(
                    compressed_table[0].index_select(0, group_columns // group_page) * group_page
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
        # Share device-produced metadata only within this forward/capture.
        if long_inputs is not None and get_ascend_config().enable_native_sparse_attention:
            long_inputs = (*long_inputs, {})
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
        if replay_key is not None:
            self._native_decode_cache = (replay_key, seq, metadata)
        return metadata

    def _prepare_ngram_context(self, input_batch, req_states):
        if input_batch.pcp is not None:
            return super()._prepare_ngram_context(input_batch, req_states)

        context = self.ngram_context
        num_reqs = input_batch.num_reqs
        self._ple_history_cpu = None
        context[num_reqs:].fill_(self.ngram_eos_token_id)
        if not num_reqs:
            return context

        # The 310P runner advances lengths and accepted token history on the
        # host. Read the same snapshot as input preparation, before replay.
        requests = input_batch.idx_mapping_np[:num_reqs]
        starts = input_batch.num_computed_tokens_np[:num_reqs]
        if (
            num_reqs == 1
            and getattr(self, "_native_decode_cache", None) is not None
            and starts[0] >= self.ngram_context_len
        ):
            end = int(starts[0])
            history = req_states.all_token_ids.cpu[int(requests[0]), end - self.ngram_context_len : end].view(1, -1)
            self._ple_history_cpu = history
            snapshot = torch.empty_like(history, device="cpu", pin_memory=context.device.type == "npu")
            snapshot.copy_(history)
            context[:1].copy_(snapshot, non_blocking=context.device.type == "npu")
            return context
        offsets = np.arange(-self.ngram_context_len, 0)
        indices = starts[:, None] + offsets
        history = req_states.all_token_ids.cpu[requests[:, None], np.maximum(indices, 0)]
        history.masked_fill_(torch.from_numpy(indices < 0), self.ngram_eos_token_id)
        self._ple_history_cpu = history
        if getattr(self, "_native_decode_cache", None) is not None and context.device.type == "npu":
            context[:num_reqs].copy_(history.pin_memory(), non_blocking=True)
        else:
            context[:num_reqs].copy_(history)
        return context

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        hash_inputs = (
            input_batch.input_ids[: input_batch.num_tokens_after_padding],
            inputs.get("query_start_loc"),
            inputs.get("ngram_context"),
        )
        for layer in getattr(self, "_graph_ple_layers", ()):
            embedding = layer.ngram_embedding
            if embedding.use_310p_graph_rows:
                from .ple import ple_ngram_ids

                if layer not in self._ple_hash_constants_cpu:
                    # These checkpoint buffers are immutable during inference.
                    self._ple_hash_constants_cpu[layer] = tuple(
                        value.to("cpu", copy=True)
                        for value in (layer.layer_multipliers, layer.ngram_heads_vocab_sizes, layer.ngram_heads_offsets)
                    )
                if (
                    getattr(self, "_native_decode_cache", None) is not None
                    and self._ple_history_cpu is not None
                    and input_batch.num_reqs == input_batch.num_tokens == input_batch.num_tokens_after_padding == 1
                    and not input_batch.is_prefilling_np.any()
                    and not getattr(input_batch, "is_dummy", False)
                ):
                    if not hasattr(self, "_native_constants"):
                        self._native_constants = {}
                    if layer not in self._native_constants:
                        self._native_constants[layer] = tuple(x.tolist() for x in self._ple_hash_constants_cpu[layer])
                    constants = self._native_constants[layer]
                    ids = _native_single_ids(
                        req_states.last_sampled_tokens_cpu[int(input_batch.idx_mapping_np[0]), 0].item(),
                        self._ple_history_cpu[0].tolist(),
                        constants,
                        layer.eos_token_id,
                        layer.heads_per_ngram,
                    )
                    embedding.stage_310p_graph_rows(ids, non_blocking=True)
                    continue
                if (
                    input_batch.pcp is None
                    and not getattr(input_batch, "is_dummy", False)
                    and not self.vllm_config.num_speculative_tokens
                    and input_batch.num_reqs == input_batch.num_tokens
                    and not input_batch.is_prefilling_np.any()
                    and self._ple_history_cpu is not None
                ):
                    # The sampler has already committed these IDs to the CPU
                    # request state. Device input preparation uses the same IDs.
                    tokens = torch.zeros(input_batch.num_tokens_after_padding, dtype=torch.int64)
                    tokens[: input_batch.num_reqs] = req_states.last_sampled_tokens_cpu[
                        input_batch.idx_mapping_np[: input_batch.num_reqs], 0
                    ]
                    history = self._ple_history_cpu
                    padding = self.ngram_context.shape[0] - history.shape[0]
                    if padding:
                        history = torch.nn.functional.pad(history, (0, 0, 0, padding), value=layer.eos_token_id)
                    hash_inputs = (tokens, torch.from_numpy(input_batch.query_start_loc_np), history)
                ids = ple_ngram_ids(
                    *hash_inputs,
                    *self._ple_hash_constants_cpu[layer],
                    layer.eos_token_id,
                    layer.heads_per_ngram,
                    return_cpu=True,
                )
                if getattr(self, "_native_decode_cache", None) is not None:
                    embedding.stage_310p_graph_rows(ids, non_blocking=True)
                else:
                    embedding.stage_310p_graph_rows(ids)
        return inputs

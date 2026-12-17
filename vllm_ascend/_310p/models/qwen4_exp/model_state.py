# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.worker.v2.model_state import Ascend310PMambaHybridModelState
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState

from .native_decode_schedule import GBSA_PAGE
from .qsa import use_native_qsa_decode
from .qsa_cache import _page_major_index_cache, _supports_direct_group_pages, _supports_direct_main_pages
from .qsa_inputs import DenseDecodeInputs, SparseDecodeBatch, SparseDecodeInputs


class AscendQwen4Exp310ModelState(AscendQwen4ExpModelState, Ascend310PMambaHybridModelState):
    """Prepare stable Decode inputs before ACLGraph replay."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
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
        self._graph_qsa = None
        self._graph_long_qsa = None
        self._uses_sparse_qsa_graph = self._use_native_qsa_decode or vllm_config.model_config.max_model_len > budget
        self._qsa_compress_ratio = vllm_config.model_config.hf_text_config.indexer_compress_ratio
        self._graph_ple = (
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
        self._ple_hash_constants_cpu = {}

    supports_decode_input_reuse = True

    @property
    def uses_sparse_qsa_graph(self) -> bool:
        return getattr(self, "_uses_sparse_qsa_graph", False)

    qsa_padding_capacity = 0

    def configure_qsa_padding(self, sizes, num_blocks):
        # The smallest compatible bucket follows the previous exact size.
        # Reserve one private page per missing row, shared across graph sizes.
        buckets = sorted({0, *(min(n, self._graph_qsa_capacity) for n in sizes if n > 0)})
        self.qsa_padding_capacity = max((b - a - 1 for a, b in zip(buckets, buckets[1:])), default=0)
        self._padding_base = num_blocks

    def _fill_padding_rows(self, rows, width, group_width):
        if len(rows) > self.qsa_padding_capacity:
            raise ValueError("QSA padding exceeds reserved cache pages")
        pages = np.arange(self._padding_base, self._padding_base + len(rows), dtype=np.int64)
        # A dummy query sees only its own position zero. Never pass PAD_SLOT_ID
        # to index_copy_, or rely on concurrent writes to the same null page.
        split = 3 + self._graph_main_columns.numel()
        rows[:, 0] = 0
        rows[:, 1] = pages
        rows[:, 2] = pages * width
        rows[:, 3:split] = (pages if self._compact_main_pages else rows[:, 2])[:, None]
        rows[:, split:] = (pages if self._group_page_size is not None else pages * group_width)[:, None]

    def _init_long_qsa_graph_inputs(self) -> None:
        # vLLM may reduce max_model_len after measuring KV cache capacity.
        # Use that final value at graph capture and keep the buffers for replay.
        max_len = self.vllm_config.model_config.max_model_len
        if max_len <= self._graph_arange.numel():
            if not getattr(self, "_use_native_qsa_decode", False):
                return
            # Keep a full TopK input extent for the native operator at short lengths.
            max_len = self._graph_arange.numel()
        capacity = self._graph_qsa_capacity
        if getattr(self, "_graph_query_len", 1) != 1:
            raise ValueError("310P long QSA graph requires one query per request")
        group_count = max_len // self._qsa_compress_ratio
        device = self._graph_arange.device
        layers = getattr(self, "_graph_qsa_layers", ())
        self._compact_main_pages = (
            getattr(self, "_use_native_qsa_decode", False)
            and bool(layers)
            and all(_supports_direct_main_pages(layer.kv_cache, GBSA_PAGE) for layer in layers)
            and len({layer.kv_cache[0].shape[1] for layer in layers}) == 1
        )
        self._qsa_context_capacity = max_len
        main_width = max_len
        if self._compact_main_pages:
            page_size = layers[0].kv_cache[0].shape[1]
            main_width = (max_len + page_size - 1) // page_size
        self._group_page_size = None
        if getattr(self, "_use_native_qsa_decode", False) and layers:
            groups = [_page_major_index_cache(layer.indexer.compressed_key_cache.kv_cache) for layer in layers]
            if all(_supports_direct_group_pages(g) and g.shape[1] == groups[0].shape[1] for g in groups):
                self._group_page_size = groups[0].shape[1]
                group_count = (group_count + self._group_page_size - 1) // self._group_page_size
        sizes = (1, 1, 1, main_width, group_count)
        self._graph_qsa_storage = torch.zeros(capacity * sum(sizes), device=device, dtype=torch.long)
        self._long_rows = tuple(row.split(sizes) for row in self._graph_qsa_storage.view(capacity, -1))
        self._graph_long_qsa = self._long_rows[0]
        self._host_columns = np.empty(0, dtype=np.int64)
        self._graph_main_columns = torch.arange(main_width, device=device, dtype=torch.long)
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
        count = getattr(batch, "num_reqs", 1)
        width = layer.kv_cache[0].shape[1]
        groups = layer.indexer.compressed_key_cache.kv_cache
        group_width = groups.shape[2] if groups.shape[1] == 1 else groups.shape[1]
        compact_main = getattr(self, "_compact_main_pages", False)
        compact_groups = getattr(self, "_group_page_size", None) is not None
        max_width = max(0 if compact_groups else group_width, 0 if compact_main else width)
        if self._host_columns.size < max_width:
            self._host_columns = np.arange(max_width, dtype=np.int64)
        main_width = self._graph_main_columns.numel()
        staging = torch.empty(
            (getattr(batch, "num_tokens_after_padding", count), 3 + main_width + self._graph_group_columns.numel()),
            dtype=torch.int64,
            device="cpu",
            pin_memory=self._graph_qsa_storage.device.type == "npu",
        )
        rows = staging.numpy()
        split = 3 + main_width

        def address(dst, table, page_size, last):
            # Expand live pages only. Padding must repeat the last physical row.
            n = last + 1
            whole, rest = divmod(n, page_size)
            columns = self._host_columns[:page_size]
            if whole:
                bases = table[:whole].astype(np.int64) * page_size
                np.add(bases[:, None], columns, out=dst[: whole * page_size].reshape(whole, page_size))
            if rest:
                dst[whole * page_size : n] = np.int64(table[whole]) * page_size + columns[:rest]
            dst[n:] = dst[last]

        def pages(dst, table, last_page):
            dst[: last_page + 1] = table[: last_page + 1]
            dst[last_page + 1 :] = dst[last_page]

        if count < len(rows):
            self._fill_padding_rows(rows[count:], width, group_width)
        for row, dst in enumerate(rows[:count]):
            pos = int(batch.seq_lens_np[row]) - 1
            if compact_main:
                pages(dst[3:split], tables[main_idx][row], pos // width)
                main_slot = int(dst[3 + pos // width]) * width + pos % width
            else:
                address(dst[3:split], tables[main_idx][row], width, pos)
                main_slot = dst[3 + pos]
            last_group = max((pos + 1) // self._qsa_compress_ratio - 1, 0)
            if compact_groups:
                pages(dst[split:], tables[compressed_idx][row], last_group // group_width)
            else:
                address(dst[split:], tables[compressed_idx][row], group_width, last_group)
            dst[:3] = pos, tables[raw_idx][row, 0], main_slot
        self._graph_qsa_storage[: staging.numel()].copy_(staging.flatten(), non_blocking=True)

    def _validate_shared_qsa_cache_groups(self, kv_cache_config) -> None:
        """Check the page-table sharing contract before capturing or replaying."""
        layers = self._graph_qsa_layers
        if len(layers) < 2 or getattr(self, "_validated_qsa_cache_config", None) is kv_cache_config:
            return
        roles = (
            {layer.layer_name for layer in layers},
            {layer.indexer.raw_key_cache.prefix for layer in layers},
            {layer.indexer.compressed_key_cache.prefix for layer in layers},
        )
        for role, names in zip(("main", "raw", "compressed"), roles, strict=True):
            matches = [
                matched
                for group in kv_cache_config.kv_cache_groups
                if (matched := names.intersection(group.layer_names))
            ]
            if matches != [names]:
                raise ValueError(f"310P Qwen4 Decode ACLGraph requires one shared {role} QSA cache group")
        self._validated_qsa_cache_config = kv_cache_config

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
        main_names = {layer.layer_name for layer in self._graph_qsa_layers}
        if len(main_ids) != 1 or not main_names.issubset(
            name for group in groups[main_ids[0]] for name in group.layer_names
        ):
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
        if active:
            self._validate_shared_qsa_cache_groups(kv_cache_config)
        # Dummy runs bypass the runner's input builder. They can use the
        # captured page layout, but must never publish real request history.
        replay = active and not capture
        dummy = getattr(batch, "is_dummy", False)
        exact_decode = replay and not dummy and getattr(batch, "is_exact_full_decode", False)
        padded_decode = (
            replay
            and not dummy
            and getattr(batch, "is_single_token_decode", False)
            and batch.num_reqs == batch.num_tokens < batch.num_tokens_after_padding == batch.num_reqs_after_padding
        )
        # A graph miss still has one real row per request. Reuse the batched
        # native kernel, but keep ordinary metadata for the Python forward.
        native_decode = (
            not dummy
            and getattr(self, "_use_native_qsa_decode", False)
            and getattr(batch, "is_single_token_decode", False)
            and batch.num_reqs == batch.num_tokens_after_padding
            and batch.num_reqs == batch.num_reqs_after_padding
        )
        use_replay_layout = exact_decode or padded_decode or native_decode
        if replay and dummy and getattr(batch, "block_tables_np", None) is not None:
            use_replay_layout = (
                not self.vllm_config.num_speculative_tokens
                and batch.pcp is None
                and 0 < batch.num_reqs == batch.num_reqs_after_padding
                and batch.num_reqs == batch.num_tokens == batch.num_tokens_after_padding
                and not batch.is_prefilling_np.any()
            )
        single_step = (
            (exact_decode or padded_decode)
            and ubatch_idx == 0
            and not self.mamba_prefix_caching
            and getattr(self, "recoverssm", None) is None
        )
        replay_tables = None
        # Single-query native FULL replay reads the captured long QSA buffers.
        # Keep normal indexer metadata for capture, eager, and mixed batches.
        if (
            use_replay_layout
            and get_ascend_config().enable_native_sparse_attention
            and self._graph_long_qsa is not None
            and self._graph_qsa_layers
            and getattr(batch, "block_tables_np", None) is not None
        ):
            layout = self._native_replay_layout(attn_groups)
            if layout is not None and all(batch.block_tables_np[i] is not None for i in layout[1:]):
                filtered_groups, *replay_tables = layout
                if replay:
                    attn_groups = filtered_groups

        # Only fixed-shape native replay consumes these captured state slots.
        # Snapshot the runner's mutable page tables. Any intervening capture,
        # prefill, remap or nonconsecutive step must rebuild the metadata.
        previous = getattr(self, "_native_decode_cache", None)
        self._native_decode_cache = None
        replay_key = None
        if (
            replay_tables is not None
            and single_step
            and all(table is not None for table in batch.block_tables_np)
            and np.all(batch.seq_lens_np[: batch.num_reqs] > 1)
        ):
            n = batch.num_reqs
            seq = tuple(map(int, batch.seq_lens_np[:n]))
            prev_seq = tuple(x - 1 for x in seq)
            # The block-table owner changes the generation on any gather miss.
            # Other callers may supply mutable NumPy views without an owner.
            generation = getattr(batch, "block_table_generation", None)
            if generation is None:
                generation = tuple(table[:n].tobytes() for table in batch.block_tables_np)
            replay_key = (
                batch.num_tokens_after_padding,
                tuple(batch.req_ids[:n]),
                tuple(map(int, batch.idx_mapping_np[:n])),
                id(kv_cache_config),
                id(attn_groups),
                generation,
            )
            if previous is not None and previous[:2] == (replay_key, prev_seq):
                self._refresh_capture_seq_lens(batch.seq_lens)
                self._stage_native_rows(batch, replay_tables, self._graph_qsa_layers[0])
                metadata = previous[2]
                # Reuse fixed input buffers, but discard tensors derived by a Python forward.
                decode_inputs = metadata[self._graph_qsa_layers[0].layer_name].qsa_310_decode_inputs
                decode_inputs.schedules.clear()
                self._native_decode_cache = (replay_key, seq, metadata)
                return metadata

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
        # An uncaptured Decode can consume the same staged local rows as FULL.
        pending = getattr(self, "_pending_decode_ple", None)
        staged = pending is not None and pending[0] is batch
        for layer in getattr(self, "_graph_ple_layers", ()):
            layer.ngram_embedding.use_310p_graph_rows = active or staged
        from vllm.v1.attention.backends.short_conv_attn import (
            PleShortConvAttentionMetadata,
        )

        if not active and replay_tables is None:
            # A one-token chunked prefill can be counted as a decode by the indexer.
            phases = getattr(batch, "is_prefilling_np", None)
            if phases is not None:
                for layer in self.qsa_prepared_input_adapter._layers:
                    if layer.layer_name in metadata:
                        metadata[layer.layer_name].qsa_310_is_prefilling = phases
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
        if tokens > self._graph_qsa_capacity:
            raise ValueError("310P Qwen4 Decode ACLGraph exceeds its configured capacity")
        live = 0 if capture else batch.num_tokens
        if self._graph_long_qsa is None:
            self._init_long_qsa_graph_inputs()
        long_inputs = self._graph_long_qsa
        multi = long_inputs is not None and self._graph_qsa_capacity > 1
        if multi:
            if (
                live
                and live != tokens
                and not (
                    live == batch.num_reqs
                    and tokens == batch.num_reqs_after_padding
                    and 0 < tokens - live <= self.qsa_padding_capacity
                )
            ):
                raise ValueError("Invalid padded QSA Decode layout")
            long_inputs = self._long_rows[:tokens]
        if long_inputs is not None and live and self._graph_qsa_layers:
            layer = self._graph_qsa_layers[0]
            if replay_tables is not None:
                self._stage_native_rows(batch, replay_tables, layer)
            else:
                main = metadata[layer.layer_name]
                side = metadata[layer.indexer.raw_key_cache.prefix]
                compressed_table = metadata[layer.indexer.compressed_key_cache.prefix].block_table
                if live < tokens:
                    groups = layer.indexer.compressed_key_cache.kv_cache
                    group_width = groups.shape[2] if groups.shape[1] == 1 else groups.shape[1]
                    storage = self._graph_qsa_storage.view(self._graph_qsa_capacity, -1)[live:tokens]
                    tail = torch.empty_like(storage, device="cpu")
                    self._fill_padding_rows(tail.numpy(), layer.kv_cache[0].shape[1], group_width)
                    storage.copy_(tail)
                for row, buffers in enumerate(long_inputs[:live] if multi else (long_inputs,)):
                    pos, raw_page, main_slot, kv_rows, group_rows = buffers
                    pos.copy_(side.logical_positions[row : row + 1])
                    raw_page.copy_(side.block_table[row, :1])
                    main_slot.copy_(main.slot_mapping[row : row + 1])
                    page = layer.kv_cache[0].shape[1]
                    group_cache = layer.indexer.compressed_key_cache.kv_cache
                    group_page = group_cache.shape[2] if group_cache.shape[1] == 1 else group_cache.shape[1]
                    compact_main = getattr(self, "_compact_main_pages", False)
                    main_columns = torch.minimum(self._graph_main_columns, pos // page if compact_main else pos)
                    last_group = ((pos + 1) // self._qsa_compress_ratio - 1).clamp_min(0)
                    compact_groups = getattr(self, "_group_page_size", None) is not None
                    group_columns = torch.minimum(
                        self._graph_group_columns, last_group // group_page if compact_groups else last_group
                    )
                    if compact_main:
                        kv_rows.copy_(main.block_table[row].index_select(0, main_columns))
                    else:
                        kv_rows.copy_(
                            main.block_table[row].index_select(0, main_columns // page) * page + main_columns % page
                        )
                    if compact_groups:
                        group_rows.copy_(compressed_table[row].index_select(0, group_columns))
                    else:
                        group_rows.copy_(
                            compressed_table[row].index_select(0, group_columns // group_page) * group_page
                            + group_columns % group_page
                        )
        if long_inputs is None:
            if self._graph_qsa is None:
                device = self._graph_arange.device
                capacity = self._graph_qsa_capacity
                budget = self._graph_arange.numel()
                self._graph_qsa = (
                    torch.zeros(capacity, device=device, dtype=torch.int64),
                    torch.zeros((capacity, budget), device=device, dtype=torch.int64),
                    torch.ones((capacity, budget), device=device, dtype=torch.bool),
                )
            slot, indices, visible = (tensor[:tokens] for tensor in self._graph_qsa)
            if live < tokens:
                slot[live:].zero_()
                indices[live:].zero_()
                visible[live:].zero_()
                visible[live:, 0] = True
            if live and self._graph_qsa_layers:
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
            decode_inputs = DenseDecodeInputs(slot, indices, visible)
        else:
            rows = long_inputs if multi else (long_inputs,)
            decode_inputs = SparseDecodeBatch(
                tuple(
                    SparseDecodeInputs(
                        *row,
                        main_page_table=getattr(self, "_compact_main_pages", False),
                        context_capacity=getattr(self, "_qsa_context_capacity", None),
                        group_page_size=getattr(self, "_group_page_size", None),
                    )
                    for row in rows
                ),
                use_native=get_ascend_config().enable_native_sparse_attention,
            )
        for layer in self._graph_qsa_layers:
            metadata[layer.layer_name].qsa_310_decode_inputs = decode_inputs
        if not active:
            return metadata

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
                if long_inputs is not None and batch.num_reqs < rows:
                    initial[batch.num_reqs :].zero_()
                    torch.arange(
                        self._padding_base, self._padding_base + rows - batch.num_reqs, out=conv_slot[batch.num_reqs :]
                    )
            item.ple_310_graph_inputs = ple_inputs
        if replay_key is not None:
            self._native_decode_cache = (replay_key, seq, metadata)
        return metadata

    def flush_sampled_history(self, states):
        self._flush_host_sample(states)

    def defer_sampled_history(self, batch, sampled_ids, num_sampled, states):
        """Stage sampler output with one host-known valid length per request."""
        if not self.uses_ngram_embedding or getattr(batch, "is_dummy", False):
            return False

        counts = np.asarray(num_sampled, dtype=np.int64)
        if (
            sampled_ids.ndim != 2
            or sampled_ids.shape[0] != batch.num_reqs
            or counts.shape != (batch.num_reqs,)
            or np.any(counts < 0)
            or np.any(counts > sampled_ids.shape[1])
        ):
            return False
        valid_rows = np.flatnonzero(counts)
        if not valid_rows.size:
            return False
        slots = batch.idx_mapping_np[valid_rows]
        if np.any(slots < 0):
            return False

        self.flush_sampled_history(states)
        ids = sampled_ids.detach()
        staging = getattr(self, "_host_sample_staging", None)
        width = ids.shape[1]
        if staging is None or staging.dtype != ids.dtype or staging.shape[1] < width:
            capacity = self.vllm_config.scheduler_config.max_num_seqs
            staging = torch.empty((capacity, width), dtype=ids.dtype, device="cpu", pin_memory=True)
            self._host_sample_staging = staging
        host = staging[: ids.shape[0], :width]
        host.copy_(ids, non_blocking=True)
        ready = torch.npu.Event()
        ready.record()
        ends = states.total_len.np[slots].copy()
        valid_counts = counts[valid_rows]
        self._pending_host_sample = (ready, host, valid_rows, slots, ends, valid_counts)
        # The next device step reads the last sampled IDs from device state.
        for slot, end, count in zip(slots, ends, valid_counts, strict=True):
            states.total_len.stage_write_elem(int(slot), int(end + count))
        return True

    def finish_sampled_history(self, scheduler_output, states):
        pending = getattr(self, "_pending_host_sample", None)
        if pending is None:
            return
        if (
            scheduler_output.finished_req_ids
            or scheduler_output.scheduled_new_reqs
            or scheduler_output.preempted_req_ids
        ):
            self.flush_sampled_history(states)

    def _flush_host_sample(self, states):
        pending = getattr(self, "_pending_host_sample", None)
        if pending is None:
            return
        ready, host, rows, slots, ends, counts = pending
        ready.synchronize()
        values = host.numpy()
        history = states.all_token_ids.cpu.numpy()
        if host.shape[1] == 1:
            history[slots, ends] = values[rows, 0]
        else:
            for row, slot, end, count in zip(rows, slots, ends, counts, strict=True):
                history[slot, end : end + count] = values[row, :count]
        states.last_sampled_tokens_cpu.numpy()[slots, 0] = values[rows, counts - 1]
        self._pending_host_sample = None

    def prefetch_decode_ple(self, batch, states):
        """Overlap local lookup with attention preparation, independently of QSA replay."""
        if getattr(self, "_pending_host_sample", None) is not None:
            return
        layers = getattr(self, "_graph_ple_layers", ())
        if (
            not getattr(batch, "is_single_token_decode", False)
            or getattr(batch, "is_dummy", False)
            or not layers
            or batch.num_tokens_after_padding > self._ple_capacity
            or len(self._ple_hash_constants_cpu) != len(layers)
        ):
            return
        idx = batch.idx_mapping_np[: batch.num_reqs]
        history = self._snapshot_history(batch, states)
        tokens = states.last_sampled_tokens_cpu[idx, 0]
        # Only uniform padded rows have one query per dummy request.
        padding = batch.num_tokens_after_padding - batch.num_reqs
        if padding:
            if batch.num_reqs_after_padding != batch.num_tokens_after_padding:
                return
            tokens = torch.nn.functional.pad(tokens, (0, padding))
            history = torch.nn.functional.pad(history, (0, 0, 0, padding), value=self.ngram_eos_token_id)
        if not hasattr(self, "_decode_ple_pool"):
            from concurrent.futures import ThreadPoolExecutor

            self._decode_ple_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen4-ple")
        self._pending_decode_ple = (batch, self._decode_ple_pool.submit(self._lookup_decode_ple, tokens, history))

    @torch.inference_mode()
    def _lookup_decode_ple(self, tokens, history):
        from .ple import ple_decode_ngram_ids

        rows = []
        for layer in self._graph_ple_layers:
            ids = ple_decode_ngram_ids(
                tokens,
                history,
                *self._ple_hash_constants_cpu[layer],
                layer.eos_token_id,
                layer.heads_per_ngram,
            )
            embedding = layer.ngram_embedding
            shard = embedding.shard_indices
            rows.append(
                embedding._cpu_checkpoint.lookup_native_batch(
                    ids, shard.org_vocab_start_index, shard.org_vocab_end_index, embedding._cpu_lookup_dtype
                )
            )
        # Pin each layer in the worker while the runner prepares attention.
        if self.ngram_context.device.type != "npu":
            return rows
        return [row.pin_memory() for row in rows]

    def _snapshot_history(self, batch, states):
        """Snapshot mutable request rows before dispatching any background work."""
        slots = batch.idx_mapping_np[: batch.num_reqs]
        ends = batch.num_computed_tokens_np[: batch.num_reqs]
        indices = ends[:, None] + np.arange(-self.ngram_context_len, 0)
        history = states.all_token_ids.cpu[slots[:, None], np.maximum(indices, 0)]
        if np.any(indices < 0):
            history.masked_fill_(torch.from_numpy(indices < 0), self.ngram_eos_token_id)
        return history

    def _prepare_ngram_context(self, input_batch, req_states):
        if input_batch.pcp is not None:
            return super()._prepare_ngram_context(input_batch, req_states)

        context = self.ngram_context
        num_reqs = input_batch.num_reqs
        self._ple_history_cpu = None
        pending = getattr(self, "_pending_decode_ple", None)
        if (
            pending is not None
            and pending[0] is input_batch
            and not getattr(self, "_remote_ple_layers", ())
            and all(layer.ngram_embedding.use_310p_graph_rows for layer in self._graph_ple_layers)
        ):
            # Every local consumer reads staged embeddings directly.
            return context
        context[num_reqs:].fill_(self.ngram_eos_token_id)
        if not num_reqs:
            return context

        # The 310P runner advances lengths and accepted token history on the
        # host. Read the same snapshot as input preparation, before replay.
        history = self._snapshot_history(input_batch, req_states)
        self._ple_history_cpu = history
        if context.device.type == "npu" and self.uses_sparse_qsa_graph:
            context[:num_reqs].copy_(history.pin_memory(), non_blocking=True)
        else:
            context[:num_reqs].copy_(history)
        return context

    def prepare_inputs(self, input_batch, req_states):
        if getattr(self, "_pending_host_sample", None) is not None:
            self._flush_host_sample(req_states)
            self.prefetch_decode_ple(input_batch, req_states)
        inputs = super().prepare_inputs(input_batch, req_states)
        pending = getattr(self, "_pending_decode_ple", None)
        if pending is not None:
            self._pending_decode_ple = None
            rows = pending[1].result()
            if pending[0] is input_batch and all(
                layer.ngram_embedding.use_310p_graph_rows for layer in self._graph_ple_layers
            ):
                for layer, values in zip(self._graph_ple_layers, rows, strict=True):
                    target = layer.ngram_embedding.graph_rows_310p[: values.shape[0]]
                    target.copy_(values, non_blocking=True)
                return inputs
        hash_inputs = (
            input_batch.input_ids[: input_batch.num_tokens_after_padding],
            inputs.get("query_start_loc"),
            inputs.get("ngram_context"),
        )
        for layer in getattr(self, "_graph_ple_layers", ()):
            embedding = layer.ngram_embedding
            if embedding.use_310p_graph_rows:
                from .ple import ple_decode_ngram_ids, ple_ngram_ids

                if layer not in self._ple_hash_constants_cpu:
                    # These checkpoint buffers are immutable during inference.
                    self._ple_hash_constants_cpu[layer] = tuple(
                        value.to("cpu", copy=True)
                        for value in (layer.layer_multipliers, layer.ngram_heads_vocab_sizes, layer.ngram_heads_offsets)
                    )
                if getattr(input_batch, "is_exact_full_decode", False) and self._ple_history_cpu is not None:
                    slots = input_batch.idx_mapping_np[: input_batch.num_reqs]
                    ids = ple_decode_ngram_ids(
                        req_states.last_sampled_tokens_cpu[slots, 0],
                        self._ple_history_cpu,
                        *self._ple_hash_constants_cpu[layer],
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
                    and not input_batch.has_prefill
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
                if getattr(self, "_native_decode_cache", None) is not None or (
                    self.uses_sparse_qsa_graph and ids.device.type == "cpu" and ids.shape[0] > 1
                ):
                    embedding.stage_310p_graph_rows(ids, non_blocking=True)
                else:
                    embedding.stage_310p_graph_rows(ids)
        return inputs

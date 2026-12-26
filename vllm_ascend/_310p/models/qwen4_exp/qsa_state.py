# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import numpy as np
import torch

from .native_decode_schedule import GBSA_PAGE, MAX_NATIVE_CONTEXT
from .qsa_cache import _page_major_index_cache, _supports_direct_main_pages
from .qsa_inputs import DecodeSnapshot, QSADecodeBatch, QSADecodeRow, TorchKVSelection, stage_device_rows


class QSAPageState:
    """Own graph page buffers and their per-step address updates."""

    @property
    def uses_sparse_qsa_graph(self) -> bool:
        return getattr(self, "_uses_sparse_qsa_graph", False)

    @property
    def supports_graph_padding(self) -> bool:
        return self._decode_graph

    graph_padding_capacity = 0

    def _record_capture_seq_lens(self, seq_lens: torch.Tensor) -> None:
        super()._record_capture_seq_lens(seq_lens)
        if self.uses_sparse_qsa_graph:
            # A physical buffer can be shared by multiple capture sizes.
            if not hasattr(self, "_qsa_seq_lens_by_size"):
                self._qsa_seq_lens_by_size = {}
            self._qsa_seq_lens_by_size.setdefault(seq_lens.numel(), {})[seq_lens.data_ptr()] = seq_lens

    def _refresh_capture_seq_lens(self, runtime_seq_lens: torch.Tensor) -> None:
        targets = getattr(self, "_qsa_seq_lens_by_size", {}).get(runtime_seq_lens.numel())
        if targets is None:
            super()._refresh_capture_seq_lens(runtime_seq_lens)
        else:
            self._copy_capture_seq_lens(runtime_seq_lens, targets)

    def _validate_qsa_pages(self, batch, config):
        """Check manager IDs before local repacking (where zero is a legal page)."""
        if getattr(self, "_page_config", None) is not config:
            ids = {name: i for i, group in enumerate(config.kv_cache_groups) for name in group.layer_names}
            layout = set()
            for layer in self.qsa_prepared_input_adapter._layers:
                if layer.layer_name not in ids:
                    continue
                main_capacity = min(cache.shape[0] for cache in layer.kv_cache)
                layout.add((ids[layer.layer_name], layer.kv_cache[0].shape[1], 1, main_capacity))
                if layer._needs_indexer_cache:
                    indexer = layer.indexer
                    layout.add((ids[indexer.raw_key_cache.prefix], 0, 1, indexer.raw_key_cache.key_cache.shape[0]))
                    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
                    layout.add(
                        (
                            ids[indexer.compressed_key_cache.prefix],
                            groups.shape[1],
                            indexer.compress_ratio,
                            groups.shape[0],
                        )
                    )
            self._page_layout = layout
            self._page_config = config
        for idx, width, ratio, capacity in self._page_layout:
            limit = min(config.num_blocks, capacity)
            table = batch.block_tables_np[idx]
            for row in range(batch.num_reqs):
                if not batch.num_scheduled_tokens[row]:
                    continue
                length = int(batch.seq_lens_np[row])
                pages = 1 if not width else max(1, (length // ratio + width - 1) // width)
                live = table[row, :pages]
                if length <= 0 or live.size != pages or live.min() <= 0 or live.max() >= limit:
                    raise ValueError(f"Invalid live QSA manager page in group {idx}, request {row}")

    def configure_graph_padding(self, sizes, num_blocks):
        # The smallest compatible bucket follows the previous exact size.
        # Reserve one private page per missing row, shared across graph sizes.
        buckets = sorted({0, *(min(n, self._graph_qsa_capacity) for n in sizes if n > 0)})
        self.graph_padding_capacity = max((b - a - 1 for a, b in zip(buckets, buckets[1:])), default=0)
        self._padding_base = num_blocks

    def _fill_padding_rows(self, rows, width, group_width):
        if len(rows) > self.graph_padding_capacity:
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

    def _init_qsa_graph_inputs(self) -> None:
        # vLLM may reduce max_model_len after measuring KV cache capacity.
        # Use that final value at graph capture and keep the buffers for replay.
        max_len = self.vllm_config.model_config.max_model_len
        capacity = self._graph_qsa_capacity
        device = self._graph_arange.device
        budget = self._graph_arange.numel()
        if max_len <= budget and not self._use_native_qsa_decode:
            self._visible_kv = TorchKVSelection(
                torch.zeros(capacity, device=device, dtype=torch.int64),
                torch.zeros((capacity, budget), device=device, dtype=torch.int64),
                torch.ones((capacity, budget), device=device, dtype=torch.bool),
            )
            return
        # Native LI needs a full TopK extent even for short contexts.
        max_len = max(max_len, budget)
        if self._use_native_qsa_decode and getattr(self, "_graph_query_len", 1) != 1:
            raise ValueError("310P long QSA graph requires one query per request")
        if self._use_native_qsa_decode and max_len > MAX_NATIVE_CONTEXT:
            raise ValueError("310P native QSA context exceeds 65537 tokens")
        group_count = max_len // self._qsa_compress_ratio
        layers = getattr(self, "_graph_qsa_layers", ())
        self._compact_main_pages = (
            self._use_native_qsa_decode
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
        if self._use_native_qsa_decode and layers:
            groups = [_page_major_index_cache(layer.indexer.compressed_key_cache.kv_cache) for layer in layers]
            if all(g.shape[1] == groups[0].shape[1] for g in groups):
                self._group_page_size = groups[0].shape[1]
                group_count = (group_count + self._group_page_size - 1) // self._group_page_size
        sizes = (1, 1, 1, main_width, group_count)
        self._graph_qsa_storage = torch.zeros(capacity * sum(sizes), device=device, dtype=torch.long)
        self._qsa_rows = tuple(row.split(sizes) for row in self._graph_qsa_storage.view(capacity, -1))
        self._host_columns = np.empty(0, dtype=np.int64)
        self._graph_main_columns = torch.arange(main_width, device=device, dtype=torch.long)
        self._graph_group_columns = torch.arange(group_count, device=device, dtype=torch.long)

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

    def _decode_tables(self, batch, groups, replay, capture):
        """Only replay can skip indexer metadata. An eager graph miss still runs Python."""
        tables = getattr(batch, "block_tables_np", None)
        if (
            capture
            or not self._use_native_qsa_decode
            or self._qsa_rows is None
            or not self._graph_qsa_layers
            or tables is None
        ):
            return groups, None
        if getattr(batch, "is_dummy", False):
            # Dummy batches bypass the runner's single-token classification.
            eligible = replay and batch.pcp is None and not batch.is_prefilling_np.any()
        else:
            eligible = getattr(batch, "is_single_token_decode", False)
        if not eligible or not (
            0 < batch.num_reqs == batch.num_tokens <= batch.num_tokens_after_padding == batch.num_reqs_after_padding
        ):
            return groups, None
        if not replay and batch.num_tokens != batch.num_tokens_after_padding:
            return groups, None
        layout = self._native_replay_layout(groups)
        if layout is None or any(tables[i] is None for i in layout[1:]):
            return groups, None
        return (layout[0] if replay else groups), layout[1:]

    def _decode_snapshot(self, batch, config, groups):
        if (
            getattr(batch, "is_dummy", False)
            or self.mamba_prefix_caching
            or getattr(self, "recoverssm", None) is not None
            or any(table is None for table in batch.block_tables_np)
            or np.any(batch.seq_lens_np[: batch.num_reqs] <= 1)
        ):
            return None
        return DecodeSnapshot.from_batch(batch, config, groups)

    def _prepare_qsa_inputs(self, batch, metadata, capture, tables):
        tokens = batch.num_tokens_after_padding
        if tokens > self._graph_qsa_capacity:
            raise ValueError("310P Qwen4 Decode ACLGraph exceeds its configured capacity")
        live = 0 if capture else batch.num_tokens

        if self._qsa_rows is None and self._visible_kv is None:
            self._init_qsa_graph_inputs()
        if self._qsa_rows is None:
            return QSADecodeBatch(selection=self._stage_visible_kv(batch, metadata, tokens, live))
        if (
            live
            and live != tokens
            and not (
                live == batch.num_reqs
                and tokens == batch.num_reqs_after_padding
                and 0 < tokens - live <= self.graph_padding_capacity
            )
        ):
            raise ValueError("Invalid padded QSA Decode layout")
        rows = self._qsa_rows[:tokens]
        if live and self._graph_qsa_layers:
            layer = self._graph_qsa_layers[0]
            if tables is not None:
                self._stage_native_rows(batch, tables, layer)
            else:
                if live < tokens:
                    groups = layer.indexer.compressed_key_cache.kv_cache
                    group_width = groups.shape[2] if groups.shape[1] == 1 else groups.shape[1]
                    storage = self._graph_qsa_storage.view(self._graph_qsa_capacity, -1)[live:tokens]
                    tail = torch.empty_like(storage, device="cpu")
                    self._fill_padding_rows(tail.numpy(), layer.kv_cache[0].shape[1], group_width)
                    storage.copy_(tail)

                stage_device_rows(
                    rows[:live],
                    layer,
                    metadata,
                    self._graph_main_columns,
                    self._graph_group_columns,
                    self._qsa_compress_ratio,
                    self._compact_main_pages,
                    self._group_page_size is not None,
                    multi_query=live > batch.num_reqs,
                )
        return QSADecodeBatch(
            tuple(
                QSADecodeRow(
                    *row,
                    main_page_table=getattr(self, "_compact_main_pages", False),
                    context_capacity=getattr(self, "_qsa_context_capacity", None),
                    group_page_size=getattr(self, "_group_page_size", None),
                )
                for row in rows
            ),
            use_native=self._use_native_qsa_decode,
        )

    def _stage_visible_kv(self, batch, metadata, tokens, live):
        """Short Torch contexts, including multi-query MTP, need only main KV."""
        buffers = self._visible_kv
        slot = buffers.slots[:tokens]
        indices = buffers.indices[:tokens]
        visible = buffers.visible[:tokens]
        if live < tokens:
            if live:
                if tokens - live > self.graph_padding_capacity:
                    raise ValueError("QSA padding exceeds reserved cache pages")
                width = self._graph_qsa_layers[0].kv_cache[0].shape[1]
                torch.arange(self._padding_base, self._padding_base + tokens - live, out=slot[live:])
                slot[live:].mul_(width)
                indices[live:].copy_(slot[live:, None])
            else:
                slot.zero_()
                indices.zero_()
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
        return TorchKVSelection(slot, indices, visible)

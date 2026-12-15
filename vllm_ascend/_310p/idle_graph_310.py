# SPDX-License-Identifier: Apache-2.0
"""Move DSpark's device preparation into its existing decode graph."""
import os
import ctypes
from pathlib import Path
import torch

ENABLED = os.getenv('VLLM_ASCEND_DSPARK_IDLE_310', '0') == '1'
GDN_ENABLED = ENABLED and os.getenv('VLLM_ASCEND_IDLE_GDN_GRAPH_310', '1') == '1'


_NATIVE_LOADED = False

def load_native():
    global _NATIVE_LOADED
    if not _NATIVE_LOADED:
        directory = Path(os.getenv('IDLE_NATIVE_LIBRARY_DIR', str(Path(__file__).parent / 'ops/_idle_ops_lib')))
        ctypes.CDLL(str(directory / 'libidle_device.so'), mode=ctypes.RTLD_GLOBAL)
        torch.ops.load_library(str(directory / 'idle_ops310.so'))
        _NATIVE_LOADED = True


def refresh_signature(context):
    metadata = getattr(context, 'attn_metadata', None)
    if not isinstance(metadata, dict):
        return ()
    seen, rows = set(), []
    for meta in metadata.values():
        tensors = getattr(meta, '_idle_gdn_refresh', None)
        if tensors is None or id(meta) in seen:
            continue
        seen.add(id(meta))
        rows.append(tuple((t.data_ptr(), tuple(t.shape), tuple(t.stride())) for t in tensors))
    rope = getattr(context, '_idle_mrope', None)
    if rope is not None:
        rows.append(tuple((t.data_ptr(), tuple(t.shape), tuple(t.stride())) for t in rope[:2]))
    return tuple(sorted(rows))


def refresh_gdn_metadata(context):
    rope = getattr(context, '_idle_mrope', None)
    if rope is not None:
        from vllm_ascend._310p.ops.rotary_embedding import set_mrope_apply_rotary_slices
        cache, positions, sections, interleaved, capacity = rope
        set_mrope_apply_rotary_slices(cache, positions, mrope_section=sections,
                                    mrope_interleaved=interleaved, capacity_tokens=capacity)
    metadata = getattr(context, 'attn_metadata', None)
    if not isinstance(metadata, dict):
        return
    seen, masks = set(), {}
    for meta in metadata.values():
        tensors = getattr(meta, '_idle_gdn_refresh', None)
        if tensors is None or id(meta) in seen:
            continue
        seen.add(id(meta))
        source_indices, source_accepted, query_starts, indices, accepted = tensors
        key = (query_starts.data_ptr(), query_starts.numel())
        if key not in masks:
            masks[key] = query_starts[1:] <= query_starts[:-1]
        inactive = masks[key]
        indices.copy_(source_indices)
        indices.masked_fill_(inactive[:, None], -1)
        accepted.copy_(source_accepted)
        accepted.masked_fill_(inactive, 0)


class DSparkDevicePreparation310:
    """Static graph inputs; each replay only needs bounded staging copies."""
    def __init__(self, graph, values):
        p = graph.proposer
        self.graph, self.proposer = graph, p
        self.batch = graph.batch_size
        self.stride = p.num_speculative_tokens + 1
        self.query = p.num_query_per_req
        self.context = self.batch * self.stride
        self.active_count = torch.empty(1, dtype=torch.int32, device=p.device)
        self.active_mask = torch.empty(self.batch, dtype=torch.bool, device=p.device)
        self.context_mask = torch.empty(self.context, dtype=torch.bool, device=p.device)
        self.counts = torch.zeros(self.batch, dtype=values['counts'].dtype, device=p.device)
        self.seeds = torch.zeros(self.batch, dtype=values['seeds'].dtype, device=p.device)
        self.seq_lens = torch.zeros(self.batch, dtype=values['seq_lens'].dtype, device=p.device)
        self.target_positions = torch.zeros(self.context, dtype=values['positions'].dtype, device=p.device)
        self.hidden = [x.new_zeros((self.context, x.shape[-1])) for x in values['hidden']]
        self.context_slots = {
            group.kv_cache_group_id: p._per_group_context_slot_mapping_buffers[group.kv_cache_group_id].new_full((self.context,), -1)
            for group in p.draft_attn_groups
        }
        self.rows = torch.arange(self.batch, device=p.device, dtype=torch.int32)
        self.query_offsets = torch.arange(self.query, device=p.device, dtype=torch.int32)
        self.context_offsets = torch.arange(self.context, device=p.device, dtype=torch.int32)
        self.ends = (self.rows + 1) * self.stride
        for group in p.draft_attn_groups:
            gid = group.kv_cache_group_id
            meta = graph.group_metadata[gid]
            if meta.seq_lens.untyped_storage().nbytes() < 32:
                meta.seq_lens = torch.empty(8, dtype=meta.seq_lens.dtype, device=p.device)[:self.batch]
            padded = (self.context + 7) // 8 * 8
            if p._per_group_context_slot_mapping_buffers[gid].numel() < padded:
                p._per_group_context_slot_mapping_buffers[gid] = torch.empty(padded, dtype=torch.int32, device=p.device)
        if p._context_positions_buffer.dtype == torch.int32 and p._context_positions_buffer.numel() < (self.context + 7) // 8 * 8:
            p._context_positions_buffer = torch.empty((self.context + 7) // 8 * 8, dtype=torch.int32, device=p.device)
        self.stage(values)

    def stage(self, values):
        p = self.proposer
        n, total = values['batch'], values['batch'] * self.stride
        self.active_count.fill_(n)
        if self.counts.device.type != 'npu':
            self.active_mask.fill_(False)
            self.active_mask[:n].fill_(True)
            self.context_mask.fill_(False)
            self.context_mask[:total].fill_(True)
        self.counts[:n].copy_(values['counts'][:n])
        self.seeds[:n].copy_(values['seeds'][:n])
        self.seq_lens[:n].copy_(values['seq_lens'][:n])
        positions = values['positions']
        if positions.ndim == 2:
            positions = positions[0]
        self.target_positions[:total].copy_(positions[:total])
        for destination, source in zip(self.hidden, values['hidden']):
            destination[:total].copy_(source[:total])
        for group in p.draft_attn_groups:
            gid = group.kv_cache_group_id
            self.context_slots[gid][:total].copy_(p._per_group_slot_mappings[gid][:total])
            self.graph.group_metadata[gid].block_tables[:n].copy_(p._per_group_block_tables[gid][:n])

    def run(self):
        p = self.proposer
        if self.counts.device.type == 'npu':
            load_native()
            combined = p.model.combine_hidden_states(torch.cat(self.hidden, dim=-1))
            p._dflash_hidden_states[:self.context].copy_(combined)
            for group in p.draft_attn_groups:
                gid = group.kv_cache_group_id
                meta = self.graph.group_metadata[gid]
                torch.ops.idle_ops310.prepare(
                    self.counts, self.seeds, self.target_positions, self.seq_lens,
                    self.context_slots[gid], meta.block_tables, self.active_count,
                    p.input_ids, p._dspark_seed_buffer, p.positions, p._context_positions_buffer,
                    p._per_group_context_slot_mapping_buffers[gid],
                    p._per_group_query_slot_mapping_buffers[gid], meta.seq_lens,
                    p._dflash_hidden_states, self.batch, p._per_group_kernel_block_sizes[gid],
                    p.parallel_drafting_token_id,
                )
            return
        active = self.active_mask
        context_active = self.context_mask
        rejected = torch.where(active, self.stride - self.counts, 0)
        ends = self.ends - rejected
        lengths = torch.where(active, self.seq_lens - rejected, 0)
        last_positions = self.target_positions.index_select(0, (ends - 1).long())
        positions = last_positions[:, None] + self.query_offsets[None, :] + 1
        positions = torch.where(active[:, None], positions, 0)
        p.positions[:self.batch * self.query].copy_(positions.flatten())
        p._context_positions_buffer[:self.context].copy_(torch.where(context_active, self.target_positions, 0))
        seeds = torch.where(active, self.seeds, 0)
        p._dspark_seed_buffer[:self.batch].copy_(seeds)
        ids = p.input_ids[:self.batch * self.query].view(self.batch, self.query)
        ids.copy_(torch.where(active[:, None] & (self.query_offsets[None, :] == 0), seeds[:, None], p.parallel_drafting_token_id))
        combined = p.model.combine_hidden_states(torch.cat(self.hidden, dim=-1))
        p._dflash_hidden_states[:self.context].copy_(torch.where(context_active[:, None], combined, 0))
        cache_positions = lengths[:, None] + self.query_offsets[None, :]
        for group in p.draft_attn_groups:
            gid = group.kv_cache_group_id
            meta = self.graph.group_metadata[gid]
            meta.block_tables.masked_fill_(~active[:, None], 0)
            meta.seq_lens.copy_(torch.where(active, lengths + self.query, self.query))
            block_size = p._per_group_kernel_block_sizes[gid]
            blocks = meta.block_tables.gather(1, torch.div(cache_positions, block_size, rounding_mode='floor').long())
            slots = blocks * block_size + cache_positions.remainder(block_size)
            slots = torch.where(active[:, None], slots, -1)
            p._per_group_query_slot_mapping_buffers[gid][:self.batch * self.query].copy_(slots.flatten())
            p._per_group_context_slot_mapping_buffers[gid][:self.context].copy_(torch.where(context_active, self.context_slots[gid], -1))


def try_uniform_draft(runner, sampled_ids, seeds, counts, spec_meta, common, aux, hidden, scheduled):
    p = runner.drafter
    pool = getattr(p, '_dspark_graph_310', None)
    if not ENABLED or pool is None or spec_meta is None or runner.use_dcp:
        return None
    n = runner.input_batch.num_reqs
    if (runner.num_discarded_requests or not n or scheduled != n * (p.num_speculative_tokens + 1)
            or spec_meta.num_draft_tokens != [p.num_speculative_tokens] * n
            or not isinstance(sampled_ids, torch.Tensor)):
        return None
    graph = pool._select({'num_input_tokens': n * p.num_query_per_req})
    if graph is None or graph.batch_size not in (4, 8) or p.num_query_per_req != 8 or p.num_speculative_tokens != 8:
        return None
    values = dict(batch=n, seeds=seeds, counts=counts, seq_lens=common.seq_lens,
                  positions=runner._get_positions(scheduled),
                  hidden=aux if runner.use_aux_hidden_state_outputs else [hidden])
    graph._idle_pending = values
    if graph.graph is None:
        return None
    preparation = getattr(graph, '_idle_preparation', None)
    if preparation is None:
        graph._idle_pending = None
        return None
    preparation.stage(values)
    graph.graph.replay()
    graph._idle_pending = None
    return graph.output[:n]

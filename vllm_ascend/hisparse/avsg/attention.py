from vllm.forward_context import get_forward_context
from vllm.v1.hisparse.runtime import ResolvedHiSparseConfig
import torch
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, needs_pcp_kv_gather
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse.host_pool import install as install_host_pool

from .runner import DirectLayer, run, write_target


class AVSGImpl(AscendHiSparseImpl):
    forward = AscendSFAImpl.forward

    def _bind_index_group(self, builder, row_width):
        install_host_pool()
        self.index_group, self.index_group_index = builder.register_layer(self.has_indexer and not self.skip_topk)
        indices = self.index_group.logical_topk_indices
        page = self.vllm_config.cache_config.block_size
        cfg = ResolvedHiSparseConfig.from_vllm_config(self.vllm_config, indices.shape[-1], page)
        self.avsg_layer = DirectLayer(self.index_group, self.index_group_index == 0,
            self.vllm_config.scheduler_config.max_num_seqs, cfg.device_buffer_size,
            row_width, self.c8_cache_dtype, indices.device, page)

    def _sfa_preprocess_prolog_v3(self, hidden_states, kv_cache, cos, sin, slot_mapping, *, attn_metadata=None):
        if attn_metadata is None:
            raise ValueError("HiSparse Prolog requires current row-validity metadata")
        rows = hidden_states.shape[0]
        if self.pcp_enabled and needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded):
            raise ValueError("AVSG direct Host writes do not support PCP")
        destination, mapping = write_target(self, attn_metadata, rows, layout_cache=self._avsg_layout_cache())
        return AscendSFAImpl._sfa_preprocess_prolog_v3(self,
            hidden_states,
            (destination.unsqueeze(2),),
            cos,
            sin,
            self._prolog_slot_mapping(mapping, rows),
            attn_metadata=attn_metadata,
        )

    def _attention_hot_pages(self, q, rope, hot, indices, meta, ends, group):
        n = ends.numel()
        return DeviceOperator.execute_sparse_flash_attention_process(
            self, q, rope, (hot.unsqueeze(2),), indices, meta, ends, group.hot_lengths[:n],
            block_table=group.table[:n], sparse_mode=0,
        )

    def _attention_host_pages(self, q, rope, source, topk, meta, ends, lengths):
        rows = meta.num_actual_tokens
        n = meta.num_reqs
        output = AscendSFAImpl._execute_sparse_flash_attention_process(self,
            q[:rows], rope[:rows] if rope is not None else None, (source.unsqueeze(2),),
            topk[:rows], meta, ends[:n], lengths[:n],
            block_table=self.avsg_layer.source_block_table[:n],
        )
        if output.shape[0] < q.shape[0]:
            output = torch.cat((output, torch.zeros_like(q[output.shape[0]:])), dim=0)
        return output

    @staticmethod
    def _avsg_layout_cache():
        context = get_forward_context()
        if not hasattr(context, "_avsg_query_layouts"):
            context._avsg_query_layouts = {}
        return context._avsg_query_layouts.setdefault(torch.npu.current_stream().npu_stream, {})

    def _execute_sparse_flash_attention_process(
        self, ql_nope, q_pe, kv_cache, topk_indices, attn_metadata,
        actual_seq_lengths_query, actual_seq_lengths_key, block_table=None,
    ):
        return run(self, ql_nope, q_pe, topk_indices, attn_metadata,
                   actual_seq_lengths_query, actual_seq_lengths_key, layout_cache=self._avsg_layout_cache())

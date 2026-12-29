# SPDX-License-Identifier: Apache-2.0

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.models.glm54 import attention


class TestGlm54PcpWindow(unittest.TestCase):
    def setUp(self):
        self.impl = impl = attention.Glm54SFAImpl.__new__(attention.Glm54SFAImpl)
        impl.enable_sparse_sfa_turboquant = impl.enable_sparse_sfa_c8 = False
        impl.is_pcp_decode_sharded = True
        impl.local_num_heads, impl.v_head_dim, impl.qk_rope_head_dim = 1, 2, 2
        impl._parallel_o_proj = Mock()
        impl._parallel_o_proj.batch.return_value = nullcontext()
        impl._parallel_o_proj.forward.side_effect = lambda value, dst: dst.copy_(value)
        self.source = SimpleNamespace(impl=impl, layer_name="anchor", kv_cache=(torch.empty(1),))
        self.layer = attention.LoopAttentionImpl(self.source, 128)
        self.cache = (torch.empty(1), torch.empty(1))
        self.hidden = torch.arange(8).float().view(4, 2)
        slots = torch.tensor([126, 127, 132, -1, 128, 129, 130, 131], dtype=torch.int32)
        self.metadata = SimpleNamespace(
            pcp_partitioned=True,
            pcp_has_global_prefill=True,
            pcp_slot_mapping=slots,
            slot_mapping=slots[:4],
            num_actual_tokens=3,
            num_input_tokens=4,
            num_decode_tokens=0,
            positions=torch.tensor([126, 127, 132, 0]),
            cum_query_lens=torch.tensor([3]),
            seq_lens=torch.tensor([133]),
            cos=torch.ones(4, 2),
            sin=torch.zeros(4, 2),
        )

    def run_window(self):
        context = SimpleNamespace(attn_metadata={"anchor": self.metadata})
        with patch.object(attention, "get_forward_context", return_value=context):
            return self.layer.forward("window", self.hidden, self.cache, self.metadata, torch.empty_like(self.hidden))

    def test_native_gathers_padded_kv_but_attends_only_live_queries(self):
        impl = self.impl
        impl.preprocess_type = PreprocessType.NATIVE
        impl._project_native_qkv = impl._q_proj_and_k_up_proj = lambda hidden: (hidden, hidden)
        impl.rope_single = lambda query, cos, sin: query
        impl._exec_kv_local = Mock(return_value=(None, None))
        impl._v_up_proj = lambda latent: latent.flatten(1)
        saved = torch.tensor([[126, -1, 127], [128, 5, 6], [132, -1, 0], [99, 99, 99]], dtype=torch.int32)
        impl.topk_indices_buffer = saved.clone()
        group = SimpleNamespace(world_size=2)
        result = self.hidden[:3].unsqueeze(1)
        with (
            patch.object(sfa_v1, "get_pcp_group", return_value=group),
            patch.object(sfa_v1, "all_gather_async", side_effect=lambda x, group: (torch.cat((x, x + 8)), None)),
            patch.object(attention, "DeviceOperator") as device,
            patch.object(attention, "_merge_banks", return_value=result),
        ):
            output = self.run_window()
        kv, cos, sin, cache, slots, _ = impl._exec_kv_local.call_args.args
        self.assertIs(cache, self.cache)
        torch.testing.assert_close(slots, self.metadata.pcp_slot_mapping)
        torch.testing.assert_close(kv, torch.cat((self.hidden, self.hidden + 8)))
        self.assertEqual(cos.shape[0], 8)
        self.assertEqual(sin.shape[0], 8)
        main, window = device.execute_sparse_flash_attention_process.call_args_list
        self.assertIs(main.args[3], self.source.kv_cache)
        self.assertIs(window.args[3], self.cache)
        self.assertEqual(main.args[4][:, 0, :3].tolist(), [[126, -1, -1], [5, 6, -1], [132, 0, -1]])
        self.assertEqual(window.args[4][2, 0].tolist(), list(range(5, 133)))
        torch.testing.assert_close(impl.topk_indices_buffer, saved)
        impl._parallel_o_proj.batch.assert_called_once_with(needs_global_metadata=True, has_prefill=True)
        torch.testing.assert_close(output[:3], self.hidden[:3])
        torch.testing.assert_close(output[3], torch.zeros(2))

    def test_packed_native_deduplicates_replicated_decode_slot(self):
        impl, metadata = self.impl, self.metadata
        impl.preprocess_type = PreprocessType.NATIVE
        impl.is_pcp_decode_sharded = False
        impl.enable_sparse_sfa_c8 = True
        impl.sfa_qsfa_packed_kv_head_dim = 3
        impl._project_native_qkv = impl._q_proj_and_k_up_proj = lambda hidden: (hidden, hidden)
        impl.rope_single = lambda query, cos, sin: query
        impl._exec_kv_local = lambda kv, *_: (kv[:, 1:], kv[:, :1], torch.ones_like(kv[:, :1]))
        metadata.num_decode_tokens = 1
        metadata.num_prefills = 1
        metadata.pcp_slot_mapping[4] = -1
        with (
            patch.object(sfa_v1, "get_pcp_group", return_value=SimpleNamespace(world_size=2)),
            patch.object(sfa_v1, "all_gather_async", side_effect=lambda x, group: (torch.cat((x, x + 8)), None)),
            patch.object(sfa_v1, "_write_paged_cache") as write,
        ):
            impl._preprocess_window(self.hidden, self.cache, metadata)
        cache, updates, slots = write.call_args.args
        self.assertIs(cache, self.cache[0])
        self.assertEqual(slots.tolist(), [126, 127, 132, -1, 129, 130, 131])
        torch.testing.assert_close(updates[:, :2], torch.cat((self.hidden, self.hidden[1:] + 8)))

    def test_idle_prolog_rank_exchanges_window_kv_and_joins_projection(self):
        impl, metadata = self.impl, self.metadata
        impl.enable_sparse_sfa_c8 = True
        impl.preprocess_type = PreprocessType.PROLOG_V3
        impl._sfa_preprocess_prolog_v3 = Mock(return_value=(None, self.hidden, self.hidden, None))
        impl._sync_pcp_kv_cache = Mock()
        metadata.num_actual_tokens = 0
        metadata.cum_query_lens = torch.empty(0, dtype=torch.int32)
        metadata.pcp_slot_mapping[4:].fill_(-1)
        metadata.pcp_prolog_local_slots = metadata.pcp_slot_mapping[4:]
        with patch.object(attention, "DeviceOperator") as device:
            output = self.run_window()
        args, kwargs = impl._sfa_preprocess_prolog_v3.call_args
        torch.testing.assert_close(args[0], self.hidden)
        torch.testing.assert_close(args[4], metadata.pcp_prolog_local_slots)
        self.assertFalse(kwargs["use_indexer"])
        impl._sync_pcp_kv_cache.assert_called_once_with(self.cache, metadata)
        device.execute_sparse_flash_attention_process.assert_not_called()
        impl._parallel_o_proj.batch.assert_called_once_with(needs_global_metadata=True, has_prefill=True)
        impl._parallel_o_proj.all_gather_weights.assert_called_once_with()
        self.assertEqual(impl._parallel_o_proj.forward.call_args.args[0].shape, self.hidden.shape)
        torch.testing.assert_close(output, torch.zeros_like(output))

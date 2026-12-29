# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check PCP2 dispatch and the INT8 QFA forward contract with CPU tensors."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
from vllm.compilation.backends import set_model_tag
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention import attention_int8_gqa, attention_v1, qfa_pcp
from vllm_ascend.attention.attention_int8_gqa import AscendQFA3Int8Impl


class TestPCP2QFA(TestCase):
    def test_selects_only_opted_in_pcp2_target(self):
        for size, enabled, tag, expected in (
            (2, True, "target", qfa_pcp.PCP2QFAInt8Impl),
            (2, False, "target", AscendQFA3Int8Impl),
            (4, True, "target", AscendQFA3Int8Impl),
            (2, True, "dflash_head", AscendQFA3Int8Impl),
        ):
            config = SimpleNamespace(
                parallel_config=SimpleNamespace(prefill_context_parallel_size=size),
                cache_config=SimpleNamespace(cache_dtype="int8"),
                quant_config=SimpleNamespace(enable_qfa_int8_quant=True),
            )
            ascend = SimpleNamespace(enable_qfa_pcp2_fusion=enabled)
            with (
                self.subTest(size=size, enabled=enabled, tag=tag),
                set_model_tag(tag),
                patch.object(attention_v1, "get_current_vllm_config_or_none", return_value=config),
                patch("vllm_ascend.ascend_config.get_ascend_config", return_value=ascend),
            ):
                self.assertIs(attention_v1.AscendAttentionBackend.get_impl_cls(), expected)

    def _forward(self, tokens=3, consumer=False):
        # Bypass device-bound initialization, keeping the real QFA metadata and read path.
        impl = object.__new__(qfa_pcp.PCP2QFAInt8Impl)
        impl.sliding_window = None
        impl.attn_type = AttentionType.DECODER
        impl.kv_sharing_target_layer_name = "writer" if consumer else None
        impl.num_heads, impl.num_kv_heads, impl.head_size = 4, 2, 256
        impl.scale = 0.0625
        impl._p_scale = None
        impl._direct_out = False
        impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))

        # Both ranks contribute four padded rows even when one has no queries.
        layer = SimpleNamespace(v_cache_scale=torch.ones(2))
        query = torch.zeros(4, 4, 256)
        key, value = torch.zeros(2, 4, 2, 256).unbind()
        nz = torch.empty(1, 2, 8, 128, 32, dtype=torch.int8)
        cache = (nz, torch.empty(1, 2, 128, 1), torch.empty_like(nz))
        metadata = SimpleNamespace(
            pcp_partitioned=True,
            pcp_local_num_input_tokens=4,
            num_actual_tokens=tokens,
            max_query_len=tokens,
            query_start_loc_gpu=torch.tensor([0, tokens]),
            seq_lens_gpu=torch.tensor([8]),
            block_tables=torch.tensor([[0]]),
        )
        self.q8 = torch.ones(tokens, 4, 256, dtype=torch.int8)
        self.qs = torch.arange(4 * tokens, dtype=torch.float32).view(4, tokens)
        self.prepare = impl._prepare_pcp = MagicMock(return_value=(self.q8, self.qs))
        self.scatter = impl.reshape_and_cache = MagicMock()
        self.quant = MagicMock(return_value=(self.q8, self.qs.t().contiguous()))
        self.qfa = MagicMock(return_value=(torch.ones_like(query[:tokens]), None))
        flashinfer = MagicMock(quant_flash_attn=self.qfa)
        with (
            patch.dict("sys.modules", flashinfer=flashinfer),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
            patch.object(attention_int8_gqa.torch_npu, "npu_dynamic_quant", self.quant, create=True),
            patch.object(attention_int8_gqa, "attention_transfer_window") as window,
        ):
            output = impl.forward(layer, query, key, value, cache, metadata, output=torch.zeros_like(query))
        window.return_value.__enter__.assert_called_once()
        window.return_value.__exit__.assert_called_once()
        self.scatter.assert_not_called()
        self.assertTrue(torch.equal(output[:tokens], torch.ones_like(query[:tokens])))
        self.assertTrue(torch.equal(output[tokens:], torch.zeros_like(query[tokens:])))

    def test_writer_reuses_prepared_query_and_nt_descale(self):
        self._forward()
        self.prepare.assert_called_once()
        self.quant.assert_not_called()
        self.qfa.assert_called_once()
        self.assertIs(self.qfa.call_args.args[0], self.q8)
        self.assertIs(self.qfa.call_args.args[3], self.qs)
        self.assertEqual(self.qfa.call_args.kwargs["layout_q_descale"], "NT")

    def test_shared_cache_consumer_only_quantizes_query(self):
        self._forward(consumer=True)
        self.prepare.assert_not_called()
        self.quant.assert_called_once()
        self.assertEqual(self.quant.call_args.args[0].shape[0], 3)
        self.assertTrue(torch.equal(self.qfa.call_args.args[3], self.qs))

    def test_empty_query_rank_still_participates_in_cache_write(self):
        self._forward(tokens=0)
        self.prepare.assert_called_once()
        self.assertEqual(self.prepare.call_args.args[2].shape[0], 4)
        self.quant.assert_not_called()
        self.qfa.assert_not_called()

    @staticmethod
    def _writer(group):
        impl = object.__new__(qfa_pcp.PCP2QFAInt8Impl)
        impl.num_kv_heads = 2
        impl._group = group
        impl._published = torch.zeros(1, dtype=torch.int32)
        impl._kv_programs = 48
        impl._cache = MagicMock()
        impl._cache.bind.return_value = torch.tensor([1000, 2000])
        impl._collective_prepare = MagicMock()
        return impl

    @staticmethod
    def _inputs():
        layer = SimpleNamespace(v_cache_scale=torch.ones(2))
        query = torch.empty(4, 32, 256, dtype=torch.bfloat16)
        key, value = torch.empty(2, 4, 2, 256, dtype=torch.bfloat16).unbind()
        nz = torch.empty(1, 2, 8, 128, 32, dtype=torch.int8)
        cache = (nz, torch.empty(1, 2, 128, 1), torch.empty_like(nz))
        return layer, query, key, value, cache

    def test_sender_uses_each_receivers_slots_and_fences_every_layer(self):
        # Rank 0 has no queries. Rank 1's three KV rows map to different slots on each receiver.
        tables = torch.tensor([[-1, -1, -1, -1, 11, 12, 13, -1], [-1, -1, -1, -1, 91, 92, 93, -1]], dtype=torch.int32)
        for rank, tokens in ((0, 0), (1, 3)):
            group = SimpleNamespace(rank_in_group=rank, device_group=object(), all_gather=MagicMock())
            group.all_gather.return_value = tables.flatten()
            metadata = attention_v1.AscendMetadata(
                num_actual_tokens=tokens,
                pcp_local_num_input_tokens=4,
                pcp_partitioned=True,
                pcp_prefill_only=True,
                slot_mapping=tables[rank].long(),
            )
            events = MagicMock()
            q8 = torch.empty(tokens, 32, 256, dtype=torch.int8)
            scale = torch.arange(tokens * 32, dtype=torch.float32).reshape(tokens, 32)
            events.prepare_qfa_pcp.return_value = (None, None)
            events.quantize.return_value = q8, scale
            with (
                self.subTest(rank=rank),
                patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
                patch.dict("sys.modules", {"vllm_ascend.ops.triton.qfa_pcp_prepare": events}),
                patch.object(qfa_pcp.dist, "all_reduce", events.fence),
                patch.object(qfa_pcp, "notify_kv_cache_written", events.notify),
                patch.object(qfa_pcp.torch_npu, "npu_dynamic_quant", events.quantize, create=True),
            ):
                # Distinct layers share only this step's metadata and PCP group.
                for _ in range(2):
                    impl = self._writer(group)
                    inputs = self._inputs()
                    result = impl._prepare_pcp(*inputs, metadata)
                    self.assertEqual(events.prepare_qfa_pcp.call_args.kwargs, {"programs": (0, 48)})
                    if tokens:
                        self.assertIs(result[0], q8)
                        self.assertTrue(result[1].is_contiguous())
                        torch.testing.assert_close(result[1], scale.t())
                        quantized = events.quantize.call_args.args[0]
                        self.assertEqual(quantized.size(0), tokens)
                        self.assertEqual(quantized.data_ptr(), inputs[1].data_ptr())
                        self.assertEqual(events.quantize.call_args.kwargs, {"dst_type": torch.int8})
                    else:
                        self.assertEqual(result, (None, None))
                        events.quantize.assert_not_called()
                    impl._collective_prepare.assert_not_called()
                    args = events.prepare_qfa_pcp.call_args.args
                    self.assertEqual((args[0].size(0), args[1].size(0), args[6]), (tokens, 4, rank))
                    torch.testing.assert_close(args[5], tables[:, rank * 4 : rank * 4 + 4])
                    self.assertIs(events.fence.call_args.kwargs["group"], group.device_group)
                group.all_gather.assert_called_once()
                torch.testing.assert_close(group.all_gather.call_args.args[0], tables[rank])
                expected = ["prepare_qfa_pcp", "fence", "notify"]
                if tokens:
                    expected.append("quantize")
                self.assertEqual([c[0] for c in events.mock_calls], expected * 2)

    def test_failed_binding_and_mixed_batches_only_use_collective_writer(self):
        for prefill in (True, False):
            group = MagicMock()
            impl = self._writer(group)
            if prefill:
                impl._cache.bind.return_value = None
            metadata = attention_v1.AscendMetadata(
                num_actual_tokens=3,
                pcp_partitioned=True,
                pcp_prefill_only=prefill,
                pcp_local_num_input_tokens=4,
                slot_mapping=torch.arange(8),
            )
            kernel = MagicMock()
            with (
                self.subTest(prefill=prefill),
                patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
                patch.dict("sys.modules", {"vllm_ascend.ops.triton.qfa_pcp_prepare": kernel}),
            ):
                result = impl._prepare_pcp(*self._inputs(), metadata)
                self.assertIs(result, impl._collective_prepare.return_value)
                impl._collective_prepare.assert_called_once()
                self.assertEqual(impl._cache.bind.call_count, int(prefill))
                group.all_gather.assert_not_called()
                kernel.prepare_qfa_pcp.assert_not_called()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl


class TestHY4HiSparseSink(TestCase):
    def test_physical_attention_applies_sink_per_chunk_and_clears_empty_rows(self):
        impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
        impl.enable_sparse_sfa_c8 = False
        impl.kv_lora_rank, impl.qk_rope_head_dim = 2, 0
        impl.scale = 1.0
        impl.learnable_sink_param = torch.tensor([0.0, 0.0])
        latent = torch.empty(2, 128, 2)
        rope = torch.empty(2, 128, 0)
        table = torch.zeros(2, 1, dtype=torch.int32)
        indices = torch.arange(128, dtype=torch.int32)
        ends = torch.arange(1, 3, dtype=torch.int32)
        topk = torch.full((3, 128), -1, dtype=torch.int32)
        topk[0, :2] = torch.tensor([3, 4])
        topk[2, :1] = 5
        query = torch.ones(3, 2, 2)

        def attention(**kwargs):
            self.assertTrue(kwargs["return_softmax_lse"])
            rows = kwargs["query"].shape[0]
            return torch.ones(rows, 2, 2), torch.zeros(1, rows, 2), torch.ones(1, rows, 2)

        with (
            patch("vllm_ascend.attention.sfa_hisparse._ATTENTION_CHUNK_ROWS", 2),
            patch.object(impl, "_workspace", return_value=(latent, rope, table, indices, ends)),
            patch("vllm_ascend.hisparse.cache_ops.pack_attention_rows"),
            patch.object(torch.ops._C_ascend, "npu_sparse_flash_attention", attention, create=True),
        ):
            actual = impl._attention_physical(query, None, torch.empty(1), topk)
        expected = torch.full_like(query, 0.5)
        expected[1].zero_()
        torch.testing.assert_close(actual, expected)

    def test_dfly_rejected_suffix_never_scatters_over_target_or_submits_mirror(self):
        from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

        impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
        impl.dfly_query_width = 4
        impl.enable_sparse_sfa_c8 = False
        impl.kv_lora_rank, impl.qk_rope_head_dim = 2, 1
        impl.kv_a_layernorm = Mock()
        # Target verified 124..127. Rejecting two starts DFly at 126,
        # crossing a page. Its inherited target slots still point at 124..127.
        target_slots = torch.arange(124, 128)
        impl.hisparse_cache = Mock()
        impl.hisparse_cache.write_target.return_value = (torch.empty(2, 128, 3), target_slots, 4)
        metadata = SimpleNamespace(query_start_loc=torch.tensor([0, 4]))
        local = (torch.empty(4, 2, dtype=torch.bfloat16), torch.empty(4, 1, dtype=torch.bfloat16), torch.arange(4))
        values = torch.arange(12).view(4, 3).bfloat16()

        def preprocess(x, cos, sin, caches, slots, metadata):
            caches[0].copy_(x[:, :2])
            caches[1].copy_(x[:, 2:])

        with (
            patch.object(impl, "_kv_workspace", return_value=local),
            patch.object(AscendSFAImpl, "_exec_kv_local", side_effect=preprocess),
            patch("vllm_ascend.hisparse.cache_ops.scatter_packed_kv") as scatter,
        ):
            rope, latent = impl._exec_kv_local(values, None, None, (), torch.arange(126, 130), metadata)
        torch.testing.assert_close(torch.cat([latent, rope], dim=-1), values)
        impl.hisparse_cache.write_target.assert_not_called()
        impl.hisparse_cache.finish_kv_update.assert_not_called()
        scatter.assert_not_called()

    def test_dfly_resolves_only_history_and_appends_causal_kv_across_chunks(self):
        impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
        impl.dfly_query_width = 2
        impl.kv_lora_rank, impl.qk_rope_head_dim = 2, 1
        impl.learnable_sink_param = None
        impl.enable_sparse_sfa_c8 = False
        impl.scale = 1.0
        impl.index_group_index, impl.index_group = 0, Mock()
        impl.hisparse_cache = Mock()
        impl.hisparse_cache.runtime.cache_ops.attention_capacity = 0
        metadata = SimpleNamespace(
            req_id_per_token=torch.zeros(2, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2]),
            positions=torch.tensor([127, 128]),
            num_decode_tokens=2,
            num_prefills=0,
            num_reqs=1,
            block_size=128,
        )
        logical = torch.full((2, 128), -1, dtype=torch.int32)
        logical[0, :2] = torch.tensor([126, 127])
        logical[1, :3] = torch.tensor([126, 127, 128])
        local = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.bfloat16)
        private = (local[:, :2], local[:, 2:], torch.arange(2))
        workspace = (
            torch.empty(1, 128, 2, dtype=torch.bfloat16),
            torch.empty(1, 128, 1, dtype=torch.bfloat16),
            torch.zeros(1, 1, dtype=torch.int32),
            torch.arange(128, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
        )
        impl.hisparse_cache.swap_in.return_value = logical.masked_fill(logical >= 127, -1)
        observed = []

        def pack(cache, physical, latent, rope, rank):
            self.assertEqual(physical[0, 0].item(), 126)
            latent[0, 0], rope[0, 0] = 3, 4

        def attention(**kwargs):
            n = int(kwargs["actual_seq_lengths_kv"][0])
            self.assertEqual(kwargs["sparse_indices"][0, 0, : n + 1].tolist(), [*range(n), -1])
            kv = torch.cat((kwargs["key"], kwargs["key_rope"]), dim=-1)
            observed.append(kv[0, :n, 0].tolist())
            return kwargs["query"]

        query = torch.ones(2, 1, 2, dtype=torch.bfloat16)
        with (
            patch("vllm_ascend.attention.sfa_hisparse.vllm_version_is", return_value=True),
            patch("vllm_ascend.attention.sfa_hisparse._ATTENTION_CHUNK_ROWS", 1),
            patch.object(impl, "_kv_workspace", return_value=private),
            patch.object(impl, "_workspace", return_value=workspace),
            patch("vllm_ascend.hisparse.cache_ops.pack_attention_rows", side_effect=pack),
            patch.object(torch.ops._C_ascend, "npu_sparse_flash_attention", attention, create=True),
        ):
            impl._execute_sparse_flash_attention_process(query, query[..., :1], (), logical, metadata, None, None)
        history = impl.hisparse_cache.swap_in.call_args.kwargs["logical_topk_indices"]
        self.assertEqual(history[:, 0].tolist(), [126, 126])
        self.assertTrue(history[:, 1:].eq(-1).all())
        self.assertEqual(observed, [[[3, 3, 4], [11, 12, 13]], [[3, 3, 4], [11, 12, 13], [21, 22, 23]]])
        self.assertEqual(logical[1, :3].tolist(), [126, 127, 128])

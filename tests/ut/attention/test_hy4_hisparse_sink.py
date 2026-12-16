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

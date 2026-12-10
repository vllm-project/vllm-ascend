# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.attention.fa_v1 import AscendFlashAttentionMetadata, AscendFlashAttentionMetadataBuilder
from vllm_ascend.core.kv_cache_interface import AscendDraftRingSpec


class TestDraftRingMetadata(TestCase):
    def test_wrap_rejection_and_padded_rows_keep_absolute_positions(self):
        spec = AscendDraftRingSpec(
            block_size=128,
            ring_capacity=2304,
            window_size=2048,
            num_kv_heads=8,
            head_size=256,
            dtype=torch.bfloat16,
        )
        config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=3),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        )
        layer = SimpleNamespace(impl=SimpleNamespace(num_heads=16, sliding_window=2048, use_bnsd_kv_cache=False))
        with (
            patch("vllm_ascend.attention.fa_v1.AscendAttentionMetadataBuilder.__init__", return_value=None),
            patch("vllm_ascend.attention.fa_v1.get_layers_from_vllm_config", return_value={"draft": layer}),
        ):
            builder = AscendFlashAttentionMetadataBuilder(spec, ["draft"], config, torch.device("cpu"))
        owners = [2, 5, 0]
        source = torch.tensor([[owner * 18 + i for i in range(18)] for owner in owners], dtype=torch.int32)
        absolute = torch.zeros(3, dtype=torch.int32)
        metadata = AscendFlashAttentionMetadata(
            num_actual_tokens=12,
            max_query_len=6,
            causal=False,
            query_start_loc_gpu=torch.tensor([0, 6, 12, -1], dtype=torch.int32),
            seq_lens_gpu=absolute,
            block_tables=builder.ring_table,
            ring_source_table=source,
        )
        table_ptr = metadata.block_tables.data_ptr()
        ops = SimpleNamespace(flash_attn_metadata=Mock(return_value=torch.empty(16)))
        with patch.dict(sys.modules, {"cann_ops_transformer.ops": ops}):
            # Includes partial pages, wrap, very long prompts, and a shorter
            # rejection-adjusted proposal immediately after a longer one.
            for end in (6, 2048, 2304, 2305, 4610, 131078, 131075):
                with self.subTest(end=end):
                    absolute.copy_(torch.tensor([end, end - 2 if end > 6 else end, 0]))
                    expected_absolute = absolute.clone()
                    builder.update_draft_decode_metadata(metadata)
                    lengths = ops.flash_attn_metadata.call_args.kwargs["seqused_kv"]
                    for row, owner in enumerate(owners):
                        length = max(1, int(absolute[row]))
                        queries = 6 if row < 2 else 0
                        first = max(0, length - queries - 2047) // 128
                        expected = [owner * 18 + ((first + i) % 18) for i in range(18)]
                        self.assertEqual(metadata.block_tables[row].tolist(), expected)
                        self.assertEqual(int(lengths[row]), length - first * 128)
                        self.assertLessEqual(int(lengths[row]), 2304)
                    torch.testing.assert_close(absolute, expected_absolute, rtol=0, atol=0)
                    self.assertEqual(metadata.block_tables.data_ptr(), table_ptr)

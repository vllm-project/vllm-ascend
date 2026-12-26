# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.attention import gdn_agmm


class TestGdnAgmmDispatch(unittest.TestCase):
    def setUp(self):
        self.meta = NS(num_prefills=1, num_decodes=0, num_spec_decodes=0)
        self.group = Mock(world_size=2, rank_in_group=0)
        context = NS(attn_metadata={"gdn": self.meta})
        for cm in (
            patch.object(gdn_agmm, "get_tp_group", return_value=self.group),
            patch.object(gdn_agmm, "is_forward_context_available", return_value=True),
            patch.object(gdn_agmm, "get_forward_context", return_value=context),
        ):
            cm.start()
            self.addCleanup(cm.stop)

    def test_missing_positions_and_capture_skip_group_lookup(self):
        with patch.object(gdn_agmm, "get_tp_group") as lookup:
            self.assertIsNone(gdn_agmm.select_group(None, torch.empty(0), None))
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                self.assertIsNone(gdn_agmm.select_group(None, torch.empty(0), torch.arange(1)))
            lookup.assert_not_called()

    @torch.no_grad()
    def test_dispatch_uses_active_group_and_local_dimensions(self):
        device = NS(type="npu")
        for size, width in ((2, 4096), (4, 3072), (8, 2048)):
            with self.subTest(size=size, width=width):
                layer = torch.nn.Module()
                layer.prefix = "gdn"
                layer.tp_size = size
                layer.in_proj_qkvz = NS(
                    quant_method=Mock(spec=UnquantizedLinearMethod),
                    bias=None,
                    tp_size=size,
                    tp_rank=0,
                    output_size_per_partition=4,
                    _forward_hooks={},
                    _forward_pre_hooks={},
                )
                self.group.world_size = size
                shard = NS(shape=(2048, width), ndim=2, dtype=torch.bfloat16, device=device)
                layer.in_proj_qkvz.weight = Mock(
                    dtype=shard.dtype, device=device, shape=(4, width), is_contiguous=Mock(return_value=True)
                )
                rows = 2048 * size
                positions = torch.arange(rows)
                self.assertIs(gdn_agmm.select_group(layer, shard, positions), self.group)
                for attr in ("num_decodes", "num_spec_decodes"):
                    with patch.object(self.meta, attr, 1):
                        self.assertIsNone(gdn_agmm.select_group(layer, shard, positions))
                with patch.object(self.group, "rank_in_group", 1):
                    self.assertIsNone(gdn_agmm.select_group(layer, shard, positions))
                with patch.object(layer.in_proj_qkvz, "quant_method", object()):
                    self.assertIsNone(gdn_agmm.select_group(layer, shard, positions))
                with layer.register_forward_hook(lambda *args: None):
                    self.assertIsNone(gdn_agmm.select_group(layer, shard, positions))
                for count in (1, rows - 1, rows + 1):
                    self.assertIsNone(gdn_agmm.select_group(layer, shard, torch.arange(count)))

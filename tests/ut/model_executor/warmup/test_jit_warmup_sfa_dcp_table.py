# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from unittest.mock import patch

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.dcp import sfa_dcp_table


class TestReplicatedTableWarmup(unittest.TestCase):
    def test_registered_keys_match_runtime_geometry(self):
        registry = make_registry()
        owner = sfa_dcp_table._OWNER
        device = torch.device("npu")
        with patch.object(sfa_dcp_table, "get_current_hardware_profile") as profile:
            profile.return_value.supports.return_value = True
            with patch.object(owner, "register_warmup", wraps=owner.register_warmup) as register:
                with registry.activate():
                    sfa_dcp_table.register_replicated_table_warmup(device, 8, 6)
                self.assertEqual(len(registry), 1)
                keys = register.call_args.args[0]
        table = TritonWarmupTensor(torch.int32)
        self.assertEqual(len(keys), 2)
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                key = owner.key_from_launch(
                    table,
                    TritonWarmupTensor(dtype),
                    table,
                    table,
                    1104,
                    138,
                    1104,
                    DCP_SIZE=8,
                    SUB_BLOCKS=6,
                    TILE=128,
                )
                self.assertIn(key, keys)

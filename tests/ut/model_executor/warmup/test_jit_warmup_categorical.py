# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup coverage for the A2 fused greedy categorical sampler."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.ops.triton.sample import categorical_sample as categorical


class TestCategoricalWarmup(unittest.TestCase):
    def test_keys_cover_runtime_specializations(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(get_vocab_size=lambda: 151936),
            speculative_config=SimpleNamespace(draft_model_config=None),
        )
        keys = categorical._FUSED_GREEDY_CATEGORICAL_KERNEL.get_warmup_keys(config)
        actual = {
            (key.num_blocks, key.apply_temperature, key.is_drafting, key.cache_kind, key.mapping_dtype, key.pos_dtype)
            for key in keys
        }
        expected = set(
            product(
                (32,),
                (False, True),
                (False, True),
                ("none", "cache", "scalar", "vector"),
                (torch.int32, torch.int64),
                (torch.int32, torch.int64),
            )
        )
        self.assertEqual(actual, expected)

        config.speculative_config = None
        non_spec_keys = categorical._FUSED_GREEDY_CATEGORICAL_KERNEL.get_warmup_keys(config)
        self.assertEqual(set(non_spec_keys), {key for key in keys if not key.is_drafting and key.cache_kind == "none"})

    def test_registration_requires_active_window_and_capability(self):
        config = SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: 151936))
        registry = JitWarmupRegistry(config)
        with patch.object(categorical, "get_current_hardware_profile") as profile:
            profile.return_value.supports.return_value = True
            categorical.register_fused_greedy_categorical_warmup(config)
            self.assertEqual(len(registry), 0)
            with registry.activate():
                categorical.register_fused_greedy_categorical_warmup(config)
            self.assertEqual(len(registry), 1)
            profile.return_value.supports.return_value = False
            other_registry = JitWarmupRegistry(config)
            with other_registry.activate():
                categorical.register_fused_greedy_categorical_warmup(config)
            self.assertEqual(len(other_registry), 0)

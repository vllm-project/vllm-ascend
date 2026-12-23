# SPDX-License-Identifier: Apache-2.0

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.patch.worker import patch_qwen3vl as qwen


class TestQwen3NormRope(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(qwen, "HAS_TRITON", True))
        stack.enter_context(patch.object(qwen, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False)))
        config = stack.enter_context(patch.object(qwen, "get_ascend_config")).return_value
        self.config = config.ascend_compilation_config
        self.config.fuse_qknorm_rope = True
        self.profile = stack.enter_context(patch.object(qwen, "get_current_hardware_profile")).return_value
        self.profile.device_adaptor_family = qwen.DeviceAdaptorFamily.STANDARD

        def module(cls):
            obj = object.__new__(cls)
            torch.nn.Module.__init__(obj)
            return obj

        attn = self.attn = module(qwen.Qwen3Attention)
        attn.num_heads, attn.num_kv_heads, attn.head_dim = 8, 4, 128
        attn.q_size, attn.kv_size = 1024, 512
        attn.q_norm, attn.k_norm = module(qwen.AscendRMSNorm), module(qwen.AscendRMSNorm)
        for norm in (attn.q_norm, attn.k_norm):
            norm.weight = torch.ones(128, dtype=torch.bfloat16)
            norm.variance_epsilon = 1e-6
            norm.bias_loaded = False
        attn.rotary_emb = module(qwen.AscendRotaryEmbedding)
        attn.rotary_emb.is_neox_style = True
        attn.rotary_emb.use_mtp = False
        attn.rotary_emb.rotary_dim = 128
        attn.rotary_emb.cos_sin_cache = torch.zeros(32, 128, dtype=torch.bfloat16)
        self.qkv = torch.randn(3, 2048, dtype=torch.bfloat16)
        self.positions = torch.tensor([7, 0, 2])
        attn.qkv_proj = attn.o_proj = lambda x: (x, None)
        attn.attn = lambda q, k, v: torch.cat((q, k, v), dim=-1)

    def test_forward_respects_local_split_and_disabled_norm(self):
        def fused(**kw):
            q, k, v = kw["input"].split([kw["q_hidden_size"], kw["kv_hidden_size"], kw["kv_hidden_size"]], -1)
            return q + kw["positions"][:, None], k.neg(), v

        with patch.object(qwen.DeviceOperator, "split_qkv_rmsnorm_rope", side_effect=fused):
            out = self.attn(self.positions, self.qkv)
            q, k, v = self.qkv.split([1024, 512, 512], -1)
            torch.testing.assert_close(out, torch.cat((q + self.positions[:, None], k.neg(), v), dim=-1))
            self.attn.qk_norm = False
            self.attn.rotary_emb.forward = lambda pos, q, k: (q, k)
            torch.testing.assert_close(self.attn(self.positions, self.qkv), self.qkv)

    def test_incompatible_inputs_fall_back(self):
        attn = self.attn
        for obj, name, value in (
            (attn.rotary_emb, "is_neox_style", False),
            (attn.rotary_emb, "rotary_dim", 64),
            (attn.rotary_emb, "use_mtp", True),
            (attn.rotary_emb, "cos_sin_cache", attn.rotary_emb.cos_sin_cache.float()),
            (attn.k_norm, "variance_epsilon", 1e-5),
            (attn.q_norm, "bias_loaded", True),
            (attn.k_norm, "weight", attn.k_norm.weight.float()),
            (self.config, "fuse_qknorm_rope", False),
            (self.profile, "device_adaptor_family", qwen.DeviceAdaptorFamily.FP8_OPTIMIZED),
            (qwen.envs, "VLLM_BATCH_INVARIANT", True),
            (qwen, "HAS_TRITON", False),
            (self, "positions", torch.arange(6)[::2]),
            (self, "positions", self.positions[None, :]),
            (self, "qkv", self.qkv.float()),
            (self, "qkv", torch.empty(3, 4096, dtype=torch.bfloat16)[:, ::2]),
        ):
            with self.subTest(field=name), patch.object(obj, name, value):
                self.assertFalse(qwen._can_fuse_qk_norm_rope(attn, self.positions, self.qkv))

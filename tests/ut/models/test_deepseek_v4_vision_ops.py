# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the DeepSeek-V4 vision tower building blocks.

The e2e suites need real NPU checkpoints; these tests pin the RoPE cache
contract, the rotary/norm numerics and the aligner spatial-merge ordering
against independently constructed references on CPU tensors.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from vllm_ascend.models.deepseek_v4 import vision
from vllm_ascend.models.deepseek_v4.vision import (
    DeepseekV4Aligner,
    DeepseekV4PatchEmbed,
    DeepseekV4RMSNorm,
    DeepseekV4ViT,
    DeepseekV4VisionAttention,
    DeepseekV4VisionBlock,
    DeepseekV4VisionMLP,
    apply_rotary,
    get_vision_cos_sin,
)


def _config(**overrides):
    base = dict(
        vision_patch_size=2,
        vision_dim=16,
        vision_n_heads=2,
        vision_inter_dim=32,
        vision_n_layers=2,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=2,
        hidden_size=32,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestGetVisionCosSin(unittest.TestCase):
    def test_output_shapes_and_unit_circle(self):
        cos, sin = get_vision_cos_sin(3, 4, 4, 10000.0)
        # One row per (h, w) position; each row mixes both axis frequencies.
        self.assertEqual(cos.shape, (12, 1, 4))
        self.assertEqual(sin.shape, (12, 1, 4))
        self.assertTrue(torch.allclose(cos.square() + sin.square(), torch.ones(12, 1, 4), atol=1e-6))

    def test_inv_freq_matches_reference_formula(self):
        dim, theta = 4, 100.0
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        # Position (h=2, w=3): row = [2*i0, 2*i1, 3*i0, 3*i1].
        cos, sin = get_vision_cos_sin(4, 4, dim, theta)
        row = 2 * 4 + 3
        expected_cos = torch.stack(
            [
                torch.cos(2 * inv_freq[0]),
                torch.cos(2 * inv_freq[1]),
                torch.cos(3 * inv_freq[0]),
                torch.cos(3 * inv_freq[1]),
            ]
        )
        expected_sin = torch.stack(
            [
                torch.sin(2 * inv_freq[0]),
                torch.sin(2 * inv_freq[1]),
                torch.sin(3 * inv_freq[0]),
                torch.sin(3 * inv_freq[1]),
            ]
        )
        self.assertTrue(torch.allclose(cos[row, 0], expected_cos, atol=1e-6))
        self.assertTrue(torch.allclose(sin[row, 0], expected_sin, atol=1e-6))

    def test_origin_position_is_identity_rotation(self):
        cos, sin = get_vision_cos_sin(2, 2, 4, 10000.0)
        # h=0, w=0 gives zero frequencies: cos == 1 and sin == 0 everywhere.
        self.assertTrue(torch.allclose(cos[0, 0], torch.ones(4), atol=1e-6))
        self.assertTrue(torch.allclose(sin[0, 0], torch.zeros(4), atol=1e-6))

    def test_lru_cache_reuses_identical_arguments(self):
        first = get_vision_cos_sin(2, 2, 4, 10000.0)
        second = get_vision_cos_sin(2, 2, 4, 10000.0)
        self.assertIs(first[0], second[0])
        self.assertIs(first[1], second[1])
        # A different theta must not hit the cached entry.
        other = get_vision_cos_sin(2, 2, 4, 500.0)
        self.assertIsNot(first[0], other[0])


class TestApplyRotary(unittest.TestCase):
    def test_matches_half_rotation_reference(self):
        torch.manual_seed(0)
        # head_dim=8: each rotary half carries 4 frequency channels.
        x = torch.randn(3, 2, 8)
        cos, sin = get_vision_cos_sin(3, 1, 4, 10000.0)
        cos = cos.expand(-1, 2, -1)
        sin = sin.expand(-1, 2, -1)
        x1, x2 = x.float().chunk(2, dim=-1)
        expected = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        self.assertTrue(torch.allclose(apply_rotary(x, cos, sin), expected, atol=1e-6))

    def test_preserves_input_dtype(self):
        x = torch.randn(2, 1, 8, dtype=torch.float16)
        cos, sin = get_vision_cos_sin(2, 1, 4, 10000.0)
        self.assertEqual(apply_rotary(x, cos, sin).dtype, torch.float16)


class TestDeepseekV4RMSNorm(unittest.TestCase):
    def test_matches_manual_reference_with_unit_weight(self):
        torch.manual_seed(1)
        x = torch.randn(5, 8)
        out = DeepseekV4RMSNorm(8, eps=1e-6)(x)
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

    def test_weight_scales_channels_and_dtype_is_preserved(self):
        norm = DeepseekV4RMSNorm(8)
        with torch.no_grad():
            norm.weight.fill_(2.0)
        x = torch.randn(4, 8, dtype=torch.float16)
        out = norm(x)
        self.assertEqual(out.dtype, torch.float16)
        ref = (2.0 * x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).half()
        self.assertTrue(torch.allclose(out, ref, atol=1e-3))

    def test_large_eps_shrinks_unit_variance_input(self):
        # For x with unit mean square, a big eps dominates the denominator.
        x = torch.ones(1, 4)
        out = DeepseekV4RMSNorm(4, eps=100.0)(x)
        self.assertTrue(torch.allclose(out, torch.full((1, 4), 1 / 10.0), atol=1e-4))


class TestPatchEmbedAndMLP(unittest.TestCase):
    def test_patch_embed_flattens_patch_and_projects(self):
        cfg = _config()
        torch.manual_seed(2)
        embed = DeepseekV4PatchEmbed(cfg)
        x = torch.randn(6, 3, 2, 2)
        out = embed(x)
        self.assertEqual(out.shape, (6, cfg.vision_dim))
        self.assertTrue(torch.allclose(out, F.linear(x.flatten(1), embed.proj.weight, embed.proj.bias), atol=1e-6))

    def test_mlp_applies_silu_gated_projection(self):
        cfg = _config()
        torch.manual_seed(3)
        mlp = DeepseekV4VisionMLP(cfg)
        x = torch.randn(6, cfg.vision_dim)
        out = mlp(x)
        self.assertEqual(out.shape, (6, cfg.vision_dim))
        gate, up = mlp.w1(x).chunk(2, dim=-1)
        expected = mlp.w2(F.silu(gate) * up)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))


class TestVisionAttention(unittest.TestCase):
    def test_forward_shape_and_matches_manual_attention(self):
        cfg = _config()
        torch.manual_seed(4)
        attn = DeepseekV4VisionAttention(cfg)
        n = 6
        x = torch.randn(n, cfg.vision_dim)
        cos, sin = get_vision_cos_sin(2, 3, attn.head_dim // 2, cfg.vision_rope_theta)
        out = attn(x, cos, sin)
        self.assertEqual(out.shape, (n, cfg.vision_dim))
        # Independent reference: manual qkv split, rotary and scaled dot product.
        q, k, v = (t.view(n, cfg.vision_n_heads, -1) for t in attn.wqkv(x).chunk(3, dim=-1))
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        ref = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        ref = attn.wo(ref.transpose(0, 1).reshape(n, -1))
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))


class TestVisionBlockAndViT(unittest.TestCase):
    def test_block_is_residual_around_attention_and_mlp(self):
        cfg = _config()
        torch.manual_seed(5)
        block = DeepseekV4VisionBlock(cfg)
        n = 4
        x = torch.randn(n, cfg.vision_dim)
        cos, sin = get_vision_cos_sin(2, 2, cfg.vision_dim // cfg.vision_n_heads // 2, cfg.vision_rope_theta)
        out = block(x, cos, sin)
        expected = x + block.attn(block.norm1(x), cos, sin)
        expected = expected + block.mlp(block.norm2(expected))
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

    def test_vit_forward_shapes_and_final_norm(self):
        cfg = _config()
        torch.manual_seed(6)
        vit = DeepseekV4ViT(cfg)
        n_h, n_w = 2, 2
        patches = torch.randn(n_h * n_w, 3 * cfg.vision_patch_size**2)
        out = vit(patches, n_h, n_w)
        self.assertEqual(out.shape, (n_h * n_w, cfg.vision_dim))
        # The terminal RMSNorm with unit weights normalizes every row.
        self.assertTrue(torch.allclose(out.float().square().mean(-1), torch.full((4,), 1.0), atol=1e-3))

    def test_vit_uses_cached_cos_sin_without_recomputation(self):
        cfg = _config(vision_n_layers=1)
        vit = DeepseekV4ViT(cfg)
        rope_dim = cfg.vision_dim // cfg.vision_n_heads // 2
        spy = Mock(wraps=vision.get_vision_cos_sin)
        with patch.object(vision, "get_vision_cos_sin", spy):
            vit(torch.randn(4, 12), 2, 2)
        spy.assert_called_once_with(2, 2, rope_dim, cfg.vision_rope_theta)


class TestAligner(unittest.TestCase):
    def test_spatial_merge_preserves_block_order(self):
        cfg = _config()
        torch.manual_seed(7)
        aligner = DeepseekV4Aligner(cfg)
        n_h = n_w = 4
        x = torch.randn(n_h * n_w, cfg.vision_dim)
        out = aligner(x, n_h, n_w)
        # 4x4 grid with ratio 2 -> (4/2)^2 = 4 merged tokens.
        self.assertEqual(out.shape, (4, cfg.hidden_size))
        grid = x.view(n_h, n_w, cfg.vision_dim)
        # Reference blocks built by direct indexing in (channel, kh, kw) order.
        for bh in range(2):
            for bw in range(2):
                block = grid[bh * 2 : bh * 2 + 2, bw * 2 : bw * 2 + 2].permute(2, 0, 1).flatten()
                row = bh * 2 + bw
                expected = aligner.w2(F.gelu(aligner.w1(block)))
                self.assertTrue(torch.allclose(out[row], expected, atol=1e-6))

    def test_pads_odd_grids_with_zeros(self):
        cfg = _config()
        torch.manual_seed(8)
        aligner = DeepseekV4Aligner(cfg)
        n_h = n_w = 3
        x = torch.randn(n_h * n_w, cfg.vision_dim)
        out = aligner(x, n_h, n_w)
        # Padded to 4x4: still (4/2)^2 = 4 output tokens.
        self.assertEqual(out.shape, (4, cfg.hidden_size))
        grid = x.view(n_h, n_w, cfg.vision_dim)
        padded = F.pad(grid.permute(2, 0, 1), (0, 1, 0, 1))
        # Bottom-right block only contains the real (2, 2) pixel plus padding.
        block = padded[:, 2:4, 2:4].flatten()
        expected = aligner.w2(F.gelu(aligner.w1(block)))
        self.assertTrue(torch.allclose(out[3], expected, atol=1e-6))

    def test_downsample_ratio_one_is_identity_layout(self):
        cfg = _config(vision_downsample_ratio=1)
        aligner = DeepseekV4Aligner(cfg)
        x = torch.arange(6 * cfg.vision_dim, dtype=torch.float32).reshape(6, cfg.vision_dim)
        out = aligner(x, 2, 3)
        self.assertEqual(out.shape, (6, cfg.hidden_size))
        # Ratio 1: each token maps to itself in row-major grid order.
        for i in range(6):
            expected = aligner.w2(F.gelu(aligner.w1(x[i])))
            self.assertTrue(torch.allclose(out[i], expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
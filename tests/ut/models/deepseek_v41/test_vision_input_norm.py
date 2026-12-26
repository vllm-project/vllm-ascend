# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.models.deepseek_v41 import vl_model
from vllm_ascend.models.deepseek_v41.vision import DeepseekV41InputNorm, DeepseekV41ViT

Model = vl_model.AscendDeepseekV41ForCausalLM


class TestVisionInputNorm(TestCase):
    def test_device_norm_matches_cpu_bf16_for_all_pixels(self):
        tower = SimpleNamespace(patch_embed=SimpleNamespace())
        DeepseekV41ViT.enable_mm_device_normalize(tower)
        norm = tower.patch_embed.input_norm
        self.assertEqual(norm.input_dtype, torch.uint8)
        pixels = torch.arange(256, dtype=torch.int32).to(torch.uint8).repeat(3).reshape(1, -1)
        expected = ((pixels.float() / 255 - 0.5) / 0.5).to(torch.bfloat16)
        actual = norm(pixels, torch.bfloat16)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    def test_padding_and_pre_normalized_patches(self):
        norm = DeepseekV41InputNorm()
        padding = torch.full((2, 3 * 14 * 14), 127, dtype=torch.uint8)
        expected = ((padding.float() / 255 - 0.5) / 0.5).to(torch.bfloat16)
        self.assertTrue(torch.equal(norm(padding, torch.bfloat16), expected))
        self.assertTrue(torch.equal(norm(expected.float(), torch.bfloat16), expected))

    def test_processor_and_tower_use_same_mode(self):
        self.assertTrue(Model.supports_mm_device_do_normalize)
        for enabled, limit in ((True, 1), (False, 1), (True, 0)):
            with self.subTest(enabled=enabled, limit=limit):
                mm = SimpleNamespace(mm_device_do_normalize=enabled, get_limit_per_prompt=Mock(return_value=limit))
                hf = SimpleNamespace(vision_n_layers=1, hidden_size=4)
                config = SimpleNamespace(hf_config=hf, multimodal_config=mm, dtype=torch.bfloat16)
                with (
                    patch.object(Model, "_mark_tower_model", return_value=nullcontext()),
                    patch.object(Model, "_mark_language_model", return_value=nullcontext()),
                    patch.object(Model, "language_model_cls"),
                    patch.object(vl_model, "DeepseekV41ViT") as vision,
                    patch.object(vl_model, "DeepseekV41Aligner"),
                ):
                    Model(vllm_config=SimpleNamespace(model_config=config))
                    if not limit:
                        vision.assert_not_called()
                    elif enabled:
                        vision.return_value.enable_mm_device_normalize.assert_called_once_with()
                    else:
                        vision.return_value.enable_mm_device_normalize.assert_not_called()

    def test_single_and_packed_patch_dtype(self):
        for n in (1, 2):
            for dtype in (torch.uint8, torch.bfloat16):
                with self.subTest(images=n, dtype=dtype):
                    model = Mock()
                    model.aligner.downsample_ratio = 1
                    model.aligner.w1.weight.dtype = torch.bfloat16
                    model.encoder_eager_forward.return_value = torch.zeros(n, 4)
                    grid = torch.ones(n, 2, dtype=torch.long)
                    pixels = torch.full((n, 3, 2, 2), 127, dtype=dtype)
                    types = torch.zeros(n * 4, dtype=torch.long)
                    outputs = Model._process_image_input(model, pixels, grid, grid, types)
                    self.assertEqual(len(outputs), n)
                    if n == 1:
                        actual = model._encode_image.call_args.args[0]
                    else:
                        actual = model.encoder_eager_forward.call_args.args[0]["patches"]
                    self.assertEqual(actual.dtype, dtype)
                    self.assertTrue(torch.equal(actual, pixels))

    def test_mismatched_grids_fail_before_encoding(self):
        model = Mock()
        grid = torch.ones(1, 2, dtype=torch.long)
        with self.assertRaises(ValueError):
            Model._process_image_input(model, torch.empty(0), grid, grid[:0], torch.empty(0))
        model._encode_image.assert_not_called()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.patch.worker import patch_uva


@patch.dict(sys.modules, {"vllm_ascend.vllm_ascend_C": ModuleType("vllm_ascend.vllm_ascend_C")})
@patch.object(patch_uva, "async_tensor_h2d")
@patch.object(torch.ops._C_ascend, "get_npu_view_from_cpu_tensor", create=True)
class TestPromptEmbedsUva(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(use_uva=True, device=torch.device("cpu"))

    def test_pinned_embeddings_use_mapped_address(self, map_view, h2d):
        embeds = torch.arange(8, dtype=torch.float32).reshape(4, 2)[1:]
        map_view.return_value = embeds.clone()
        with (
            patch.object(patch_uva, "is_uva_available", return_value=True),
            patch.object(embeds, "is_pinned", return_value=True),
        ):
            result = patch_uva._prompt_embeds_device_readable(self.state, embeds, embeds.dtype)

        self.assertIs(result, map_view.return_value)
        self.assertIs(map_view.call_args.args[0], embeds)
        h2d.assert_not_called()

    def test_mask_staged_before_mapping(self, map_view, h2d):
        mask = torch.tensor([True, False, False, True])[::2]
        staged = torch.empty(mask.shape, dtype=torch.uint8)
        map_view.return_value = staged.view_as(staged)
        with (
            patch.object(patch_uva, "is_uva_available", return_value=True),
            patch.object(torch, "empty", return_value=staged) as allocate,
        ):
            result = patch_uva._prompt_embeds_device_readable(self.state, mask, torch.uint8)

        allocate.assert_called_once_with(mask.shape, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.assertIs(map_view.call_args.args[0], staged)
        self.assertIs(result, map_view.return_value)
        torch.testing.assert_close(result, torch.tensor([1, 0], dtype=torch.uint8))
        h2d.assert_not_called()

    def test_h2d_fallback(self, map_view, h2d):
        embeds = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        map_view.return_value = None
        h2d.return_value = embeds.t().contiguous().t()
        for use_uva, available in [(False, True), (True, False), (True, True)]:
            with self.subTest(use_uva=use_uva, available=available):
                self.state.use_uva = use_uva
                map_view.reset_mock()
                h2d.reset_mock()
                with (
                    patch.object(patch_uva, "is_uva_available", return_value=available),
                    patch.object(embeds, "is_pinned", return_value=True),
                ):
                    result = patch_uva._prompt_embeds_device_readable(self.state, embeds, embeds.dtype)

                self.assertEqual(map_view.called, use_uva and available)
                h2d.assert_called_once_with(embeds, device=self.state.device, dtype=embeds.dtype)
                self.assertTrue(result.is_contiguous())
                torch.testing.assert_close(result, embeds)

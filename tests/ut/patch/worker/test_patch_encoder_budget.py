#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import unittest
from unittest.mock import patch

from vllm.multimodal.encoder_budget import MultiModalBudget

from vllm_ascend.patch.worker import patch_encoder_budget


class TestPatchEncoderBudget(unittest.TestCase):
    def test_apply_patch_installs_once_and_is_idempotent(self):
        self.assertIs(MultiModalBudget.__init__, patch_encoder_budget._patched_mm_budget_init)
        original = patch_encoder_budget._original_mm_budget_init
        patch_encoder_budget._apply_patch()
        self.assertIs(MultiModalBudget.__init__, patch_encoder_budget._patched_mm_budget_init)
        self.assertIs(patch_encoder_budget._original_mm_budget_init, original)

    def test_sorts_modality_mappings_deterministically(self):
        cases = [
            (
                "video_before_image",
                {"video": 2048, "image": 512},
                {"video": 1, "image": 4},
                {"video": 2, "image": 8},
                ["image", "video"],
            ),
            (
                "image_before_video",
                {"image": 512, "video": 2048},
                {"image": 4, "video": 1},
                {"image": 8, "video": 2},
                ["image", "video"],
            ),
            (
                "three_modalities_unsorted",
                {"video": 2048, "audio": 256, "image": 512},
                {"video": 1, "audio": 3, "image": 4},
                {"video": 2, "audio": 6, "image": 8},
                ["audio", "image", "video"],
            ),
            (
                "empty_modalities",
                {},
                {},
                {},
                [],
            ),
        ]

        for name, max_toks, max_prompt, max_batch, expected_keys in cases:
            with self.subTest(case=name):

                def _fake_init(
                    instance,
                    _toks=max_toks,
                    _prompt=max_prompt,
                    _batch=max_batch,
                ):
                    instance.mm_max_toks_per_item = dict(_toks)
                    instance.mm_max_items_per_prompt = dict(_prompt)
                    instance.mm_max_items_per_batch = dict(_batch)

                with patch.object(patch_encoder_budget, "_original_mm_budget_init", _fake_init):
                    budget = MultiModalBudget.__new__(MultiModalBudget)
                    budget.__init__()  # type: ignore[call-arg]

                self.assertEqual(list(budget.mm_max_toks_per_item.keys()), expected_keys)
                self.assertEqual(list(budget.mm_max_items_per_prompt.keys()), expected_keys)
                self.assertEqual(list(budget.mm_max_items_per_batch.keys()), expected_keys)
                self.assertEqual(budget.mm_max_toks_per_item, max_toks)
                self.assertEqual(budget.mm_max_items_per_prompt, max_prompt)
                self.assertEqual(budget.mm_max_items_per_batch, max_batch)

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
"""CPU unit tests for the ViT INT8 C8 QFA patch.

Covered behaviour:

* the TP-aware ``fa_v.scale`` / ``fa_v.offset`` weight loader, including the
  data-parallel case where every rank already holds all heads;
* the arming gate in ``process_weights_after_loading`` — a module whose
  ``fa_v.scale`` never reached it must stay on the upstream BF16 path instead
  of being armed with the zero-filled placeholder;
* ``apply_patch`` stays idempotent when the module is imported twice.
"""

from unittest import TestCase, mock

import torch
import vllm  # noqa: F401 - Initialize vLLM before Ascend adaptors.

import vllm_ascend.ops  # noqa: F401 - Break the device_op import cycle.
from vllm_ascend.patch.worker import patch_vit_int8_qfa as patch_module


def _scale_param(num_heads):
    return torch.nn.Parameter(torch.zeros(num_heads, 1, dtype=torch.float32), requires_grad=False)


class TestFaVWeightLoader(TestCase):
    """``_fa_v_weight_loader`` must match the checkpoint layout to the rank."""

    def test_full_shape_weights_are_copied_without_sharding(self):
        """Data-parallel encoder mode: the rank already holds every head."""
        param = _scale_param(4)
        loaded = torch.arange(1.0, 5.0).reshape(4, 1)

        patch_module._fa_v_weight_loader(param, loaded)

        torch.testing.assert_close(param, loaded)

    def test_weights_are_narrowed_to_the_tp_rank(self):
        """Tensor-parallel mode: each rank keeps only its own head slice."""
        param = _scale_param(2)
        loaded = torch.arange(1.0, 5.0).reshape(4, 1)

        with (
            mock.patch.object(patch_module, "get_tensor_model_parallel_rank", return_value=1),
            mock.patch.object(patch_module, "get_tensor_model_parallel_world_size", return_value=2),
        ):
            patch_module._fa_v_weight_loader(param, loaded)

        torch.testing.assert_close(param, torch.tensor([[3.0], [4.0]]))

    def test_scalar_weights_fill_the_parameter(self):
        param = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)
        loaded = torch.tensor(7.0)

        patch_module._fa_v_weight_loader(param, loaded)

        self.assertEqual(param.item(), 7.0)


class _RecordingAttn(torch.nn.Module):
    layer_name = "visual.blocks.0.attn.attn"

    def __init__(self):
        super().__init__()
        self.armed: tuple[torch.Tensor, float] | None = None

    def enable_int8_qfa(self, v_descale, p_scale=127.0):
        self.armed = (v_descale, p_scale)


class _FakeVisionAttention(torch.nn.Module):
    """Minimal stand-in exposing what the patched hook reads."""

    def __init__(self, loaded):
        super().__init__()
        self.attn = _RecordingAttn()
        self.fa_v = torch.nn.Module()
        self.fa_v.register_parameter("scale", _scale_param(2))
        self.fa_v.register_parameter(
            "offset",
            torch.nn.Parameter(torch.zeros(2, 1, dtype=torch.int8), requires_grad=False),
        )
        self.fa_v._fa_v_loaded = loaded


class TestArmingGate(TestCase):
    """The INT8 path is armed only after the checkpoint scale actually loaded."""

    def test_skips_arming_when_scale_never_loaded(self):
        """Regression: a zero-filled placeholder must not arm the INT8 path.

        The placeholder has the same shape as a real scale, so a shape-based
        check cannot tell them apart; only the loader flag can.
        """
        module = _FakeVisionAttention(loaded={"scale": False, "offset": False})

        with mock.patch.object(patch_module, "_VIT_INT8_QFA_ENABLED", True):
            patch_module._patched_process_weights_after_loading(module)

        self.assertIsNone(module.attn.armed)

    def test_arms_with_the_loaded_scale(self):
        module = _FakeVisionAttention(loaded={"scale": True, "offset": True})

        with mock.patch.object(patch_module, "_VIT_INT8_QFA_ENABLED", True):
            patch_module._patched_process_weights_after_loading(module)

        armed = module.attn.armed
        self.assertIsNotNone(armed)
        assert armed is not None
        v_descale, p_scale = armed
        self.assertEqual(tuple(v_descale.shape), (2,))
        self.assertEqual(p_scale, 127.0)


class TestDisabledIsInert(TestCase):
    """With the flag off the patch must leave the upstream module alone."""

    def test_init_adds_no_parameter_when_disabled(self):
        """Regression: no fa_v parameter may appear while the feature is off.

        DefaultModelLoader's strict tracking runs before
        process_weights_after_loading, so a stray fa_v parameter would make an
        ordinary BF16 Qwen2.5-VL / Qwen3-VL fail at startup with the feature
        disabled.
        """
        module = _FakeVisionAttention(loaded={"scale": False, "offset": False})
        upstream_attn = module.attn

        with (
            mock.patch.object(
                patch_module, "_original_vision_attention_init", lambda self, *a, **k: None
            ),
            mock.patch.object(patch_module, "_VIT_INT8_QFA_ENABLED", False),
        ):
            patch_module._patched_vision_attention_init(module)

        self.assertIs(module.attn, upstream_attn)
        self.assertFalse(hasattr(module, "fa_v"))


class TestApplyPatch(TestCase):
    def test_apply_patch_is_idempotent(self):
        """A second import must not wrap __init__ again (that would recurse)."""
        from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionAttention

        self.assertEqual(Qwen2_5_VisionAttention.__init__, patch_module._patched_vision_attention_init)
        patched_init = Qwen2_5_VisionAttention.__init__

        patch_module.apply_patch()

        self.assertIs(Qwen2_5_VisionAttention.__init__, patched_init)

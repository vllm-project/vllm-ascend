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
# This file is a part of the vllm-ascend project.
#

import builtins
import json
import math
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch_npu

from tests.ut.base import TestBase
from vllm_ascend import ascend_forward_context, utils
from vllm_ascend.ascend_config import FinegrainedTPConfig
from vllm_ascend.core.decoder_append_prefill_scheduler import AsyncDecoderAppendPrefillRecomputeScheduler
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe.moe_comm_method import MoECommType


@pytest.mark.parametrize("device_type", list(AscendDeviceType))
def test_register_customop_selects_gdn_before_import(device_type):
    from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310

    if device_type == AscendDeviceType._310P:
        expected_gdn = AscendGatedDeltaNetAttention310
    else:
        from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention

        expected_gdn = AscendGatedDeltaNetAttention

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        # Guard the importers too, since cached modules won't import fla_npu again.
        if device_type == AscendDeviceType._310P and (
            name in ("vllm_ascend.attention.gdn", "vllm_ascend.ops.bailing_moe_v3_kda", "fla_npu")
            or name.startswith("fla_npu.")
        ):
            raise ModuleNotFoundError(f"Unexpected 310P dependency: {name}", name=name)
        return original_import(name, *args, **kwargs)

    with (
        mock.patch.object(utils, "_ASCEND_CUSTOMOP_IS_REIGISTERED", False),
        mock.patch.object(utils, "REGISTERED_ASCEND_OPS", {}),
        mock.patch.object(utils, "get_current_hardware_profile", return_value=get_hardware_profile(device_type)),
        mock.patch("vllm.model_executor.custom_op.CustomOp.register_oot") as register,
        mock.patch("builtins.__import__", side_effect=guarded_import),
    ):
        utils.register_ascend_customop()
        assert utils.REGISTERED_ASCEND_OPS["GatedDeltaNetAttention"] is expected_gdn
        supports_bailing = device_type != AscendDeviceType._310P and not utils.vllm_version_is("0.36.0")
        assert ("BailingMoeV3KimiDeltaAttention" in utils.REGISTERED_ASCEND_OPS) == supports_bailing
        register.assert_any_call(_decorated_op_cls=expected_gdn, name="GatedDeltaNetAttention")
        assert register.call_count == len(utils.REGISTERED_ASCEND_OPS)
        utils.register_ascend_customop()
        assert register.call_count == len(utils.REGISTERED_ASCEND_OPS)


def test_cp_decode_stream_is_cached_and_separate_from_chunked_prefill():
    decode_stream, prefill_stream = object(), object()
    with (
        mock.patch.object(utils, "_CP_DECODE_COMM_STREAM", None),
        mock.patch.object(utils, "_CP_CHUNKEDPREFILL_COMM_STREAM", None),
        mock.patch.object(utils.torch_npu.npu, "Stream", side_effect=[decode_stream, prefill_stream]),
    ):
        assert utils.cp_decode_comm_stream() is decode_stream
        assert utils.cp_decode_comm_stream() is decode_stream
        assert utils.cp_chunkedprefill_comm_stream() is prefill_stream
        assert utils.cp_chunkedprefill_comm_stream() is prefill_stream


class TestUtils(TestBase):
    def setUp(self):
        import importlib

        from vllm_ascend import platform

        importlib.reload(platform)
        utils.enable_pcp_o_proj_weight_sharding.cache_clear()

    def test_nd_to_nz_2d(self):
        # can be divided by 16
        input_tensor = torch.randn(32, 64)
        output = utils.nd_to_nz_2d(input_tensor)
        self.assertEqual(output.shape[0], 1)
        self.assertEqual(output.shape[1], 64 // 16)
        self.assertEqual(output.shape[2], 32)
        self.assertEqual(output.shape[3], 16)

        # cannot be divided by 16
        input_tensor = torch.randn(30, 62)
        output = utils.nd_to_nz_2d(input_tensor)
        self.assertEqual(output.shape[0], 1)
        self.assertEqual(output.shape[1], math.ceil(62 / 16))
        self.assertEqual(output.shape[2], 32)
        self.assertEqual(output.shape[3], 16)

        # pad to 16
        input_tensor = torch.randn(8, 12)
        output = utils.nd_to_nz_2d(input_tensor)
        self.assertEqual(output.shape[0], 1)
        self.assertEqual(output.shape[1], 1)  # 12->16, 16//16=1
        self.assertEqual(output.shape[2], 16)  # 8->16
        self.assertEqual(output.shape[3], 16)

        # check if the output is contiguous
        input_tensor = torch.randn(32, 64)
        output = utils.nd_to_nz_2d(input_tensor)
        self.assertTrue(output.is_contiguous())

        # check if the output values are preserved
        input_tensor = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        output = utils.nd_to_nz_2d(input_tensor)
        expected = torch.tensor(
            [
                [
                    [
                        [1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    ]
                ]
            ]
        )
        self.assertTrue(torch.allclose(output, expected))

    def test_aligned_16(self):
        # align to 16
        input_tensor = torch.randn(15, 64)
        output_tensor = utils.aligned_16(input_tensor)
        self.assertEqual(output_tensor.shape[0], 16)

        # align to 16
        input_tensor = torch.randn(16, 64)
        output_tensor = utils.aligned_16(input_tensor)
        self.assertEqual(output_tensor.shape[0], 16)
        self.assertTrue(torch.equal(input_tensor, output_tensor))

        # align to 32
        input_tensor = torch.randn(17, 64)
        output_tensor = utils.aligned_16(input_tensor)
        self.assertEqual(output_tensor.shape[0], 32)

    def test_find_hccl_library(self):
        with mock.patch.dict(os.environ, {"HCCL_SO_PATH": "/path/to/hccl/libhccl.so"}):
            self.assertEqual(utils.find_hccl_library(), "/path/to/hccl/libhccl.so")
        with mock.patch("torch.version.cann", None):
            self.assertRaises(ValueError, utils.find_hccl_library)
        with mock.patch("torch.version.cann", "Ascend910"):
            self.assertEqual(utils.find_hccl_library(), "libhccl.so")

    def test_current_stream(self):
        utils._CURRENT_STREAM = None
        mock_stream = mock.MagicMock(name="npu_stream")
        with mock.patch("vllm_ascend.utils.torch.npu.current_stream", return_value=mock_stream) as mock_current_stream:
            self.assertIs(utils.current_stream(), mock_stream)
            # Second call must hit the cached stream, not torch.npu.current_stream again.
            self.assertIs(utils.current_stream(), mock_stream)
            mock_current_stream.assert_called_once()

    def test_enable_sp_uses_upstream_parallel_config(self):
        # Stop any leaked patch("vllm_ascend.utils.enable_sp") from other TestCases.
        mock.patch.stopall()
        sequence_parallel_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                use_sequence_parallel_moe=True,
                enable_expert_parallel=False,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
            ),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text")),
            additional_config={},
        )
        self.assertTrue(utils.enable_sp(sequence_parallel_config))

        shared_expert_dp_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                use_sequence_parallel_moe=False,
                enable_expert_parallel=True,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
            ),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text")),
            additional_config={},
        )
        self.assertFalse(utils.enable_sp(shared_expert_dp_config))

        no_sequence_parallel_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                use_sequence_parallel_moe=False,
                enable_expert_parallel=False,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
            ),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text")),
            additional_config={},
        )
        self.assertFalse(utils.enable_sp(no_sequence_parallel_config))

    def test_pad_num_tokens_aligns_tp_shared_rows(self):
        config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=4))
        with mock.patch("vllm_ascend.utils.enable_sp", return_value=True):
            self.assertEqual(utils.pad_num_tokens(5, config), 8)
            self.assertEqual(utils.pad_num_tokens(8, config), 8)
        with mock.patch("vllm_ascend.utils.enable_sp", return_value=False):
            self.assertEqual(utils.pad_num_tokens(5, config), 5)
            self.assertEqual(utils.pad_num_tokens(5, config, True), 8)
        config.parallel_config.tensor_parallel_size = 1
        with mock.patch("vllm_ascend.utils.enable_sp", return_value=True):
            self.assertEqual(utils.pad_num_tokens(5, config), 5)

    def test_pad_sequence_parallel_tokens_pads_unconditionally(self):
        with mock.patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=4):
            padded = utils.pad_sequence_parallel_tokens(torch.zeros(6, 3))
        self.assertEqual(padded.shape, (8, 3))

        aligned = torch.zeros(8, 3)
        with (
            mock.patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=4),
            mock.patch("torch.nn.functional.pad", wraps=torch.nn.functional.pad) as mock_pad,
        ):
            padded = utils.pad_sequence_parallel_tokens(aligned)

        # An aligned tracing input must still record the pad, otherwise the
        # replayed graph drops padding for non-aligned token counts.
        mock_pad.assert_called_once_with(aligned, (0, 0, 0, 0))
        self.assertEqual(padded.shape, (8, 3))

    def test_enable_pcp_o_proj_weight_sharding_reads_validated_ascend_config(self):
        ascend_config = SimpleNamespace(enable_pcp_o_proj_weight_sharding=True)

        with mock.patch("vllm_ascend.ascend_config.get_ascend_config", return_value=ascend_config):
            self.assertTrue(utils.enable_pcp_o_proj_weight_sharding())

    def test_vllm_version_is(self):
        with mock.patch.dict(os.environ, {"VLLM_VERSION": "1.0.0"}):
            with mock.patch("vllm.__version__", "1.0.0"):
                self.assertTrue(utils.vllm_version_is.__wrapped__("1.0.0"))
                self.assertFalse(utils.vllm_version_is.__wrapped__("2.0.0"))
            with mock.patch("vllm.__version__", "2.0.0"):
                self.assertTrue(utils.vllm_version_is.__wrapped__("1.0.0"))
                self.assertFalse(utils.vllm_version_is.__wrapped__("2.0.0"))
        with mock.patch("vllm.__version__", "1.0.0"):
            self.assertTrue(utils.vllm_version_is.__wrapped__("1.0.0"))
            self.assertFalse(utils.vllm_version_is.__wrapped__("2.0.0"))
        with mock.patch("vllm.__version__", "2.0.0"):
            self.assertTrue(utils.vllm_version_is.__wrapped__("2.0.0"))
            self.assertFalse(utils.vllm_version_is.__wrapped__("1.0.0"))
        for installed in ("0.29.0", "0.29.0+empty"):
            with mock.patch("vllm.__version__", installed):
                self.assertTrue(utils.vllm_version_is.__wrapped__("0.29.0"))
                self.assertFalse(utils.vllm_version_is.__wrapped__("0.28.0"))
        for installed in ("0.1.dev1+g84030bbe3d.empty", "0.29.0rc1"):
            with mock.patch("vllm.__version__", installed):
                self.assertFalse(utils.vllm_version_is.__wrapped__("0.29.0"))
        # Test caching takes effect without leaving a polluted process cache.
        utils.vllm_version_is.cache_clear()
        with mock.patch.dict(os.environ, {"VLLM_VERSION": "1.0.0"}):
            utils.vllm_version_is("1.0.0")
            misses = utils.vllm_version_is.cache_info().misses
            hits = utils.vllm_version_is.cache_info().hits
            self.assertEqual(misses, 1)
            self.assertEqual(hits, 0)
            utils.vllm_version_is("1.0.0")
            hits = utils.vllm_version_is.cache_info().hits
            self.assertEqual(hits, 1)
        # Later dual-lane UTs must re-read the installed vllm version.
        utils.vllm_version_is.cache_clear()

    def test_get_max_hidden_layers(self):
        from transformers import PretrainedConfig

        class SimpleConfig(PretrainedConfig):
            def __init__(self, num_hidden_layers=12):
                self.num_hidden_layers = num_hidden_layers

            def to_dict(self):
                return {"num_hidden_layers": self.num_hidden_layers}

        self.assertEqual(utils.get_max_hidden_layers(SimpleConfig()), 12)
        self.assertEqual(utils.get_max_hidden_layers(SimpleConfig(24)), 24)

        class NestedConfig(PretrainedConfig):
            def to_dict(self):
                return {
                    "model": {"encoder": {"num_hidden_layers": 8}, "decoder": {"num_hidden_layers": 12}},
                    "other_setting": True,
                }

        self.assertEqual(utils.get_max_hidden_layers(NestedConfig()), 12)

        class MultiValueConfig(PretrainedConfig):
            def to_dict(self):
                return {
                    "num_hidden_layers": 6,
                    "submodule": {"num_hidden_layers": 18, "subsub": {"num_hidden_layers": 9}},
                }

        self.assertEqual(utils.get_max_hidden_layers(MultiValueConfig()), 18)

        class NoLayerConfig(PretrainedConfig):
            def to_dict(self):
                return {"attention_heads": 8}

        with self.assertRaises(ValueError) as context:
            utils.get_max_hidden_layers(NoLayerConfig())
        self.assertIn("num_hidden_layers", str(context.exception))

    def test_is_drafter_moe_model_extract_hidden_states_is_never_moe(self):
        """The extract_hidden_states drafter is a cache-only attention layer
        with no MoE layers, but its hf_config copies the (possibly MoE) target
        hf_config. The expert-key scan must not misclassify it as MoE,
        otherwise _sync_metadata_across_dp(is_draft_model=True) performs a DP
        all_reduce that idle DP ranks never match (DP deadlock)."""
        vllm_config = mock.MagicMock()
        vllm_config.speculative_config.method = "extract_hidden_states"
        # Inherited MoE keys from the target model (e.g. MiniMax-M2)
        vllm_config.speculative_config.draft_model_config.hf_text_config.to_dict.return_value = {
            "num_local_experts": 256,
            "num_experts_per_tok": 8,
        }

        with mock.patch("vllm_ascend.utils._IS_DRAFTER_MOE_MODEL", None):
            self.assertFalse(utils.is_drafter_moe_model(vllm_config))

    def test_is_drafter_moe_model_eagle_moe_drafter_detected(self):
        """Non-extract_hidden_states drafters keep the expert-key detection."""
        vllm_config = mock.MagicMock()
        vllm_config.speculative_config.method = "eagle3"
        vllm_config.speculative_config.draft_model_config.hf_text_config.to_dict.return_value = {
            "num_experts_per_tok": 8,
        }

        with mock.patch("vllm_ascend.utils._IS_DRAFTER_MOE_MODEL", None):
            self.assertTrue(utils.is_drafter_moe_model(vllm_config))

    @mock.patch("torch_npu.npu_format_cast")
    def test_maybe_trans_nz(self, mock_npu_format_cast):
        from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

        mock_npu_format_cast.side_effect = lambda weight, fmt, **kwargs: weight

        # One row per observable decision of ``maybe_trans_nz``:
        # 310P converts any non-fp32 weight even at NZ=0; elsewhere NZ>=1
        # converts non-fp32 weights; fp32 and singleton dims never convert;
        # extra kwargs are forwarded verbatim to ``npu_format_cast``.
        cases = [
            # (name, nz_mode, device, dtype, shape, call_kwargs, expect_cast, expected_kwargs)
            ("nz0_a2_fp16_no_cast", 0, AscendDeviceType.A2, torch.float16, (32, 64), {}, False, None),
            ("nz0_310p_fp16_casts", 0, AscendDeviceType._310P, torch.float16, (32, 64), {}, True, {}),
            ("fp32_310p_never_casts", 1, AscendDeviceType._310P, torch.float32, (32, 64), {}, False, None),
            ("nz1_a2_fp16_no_cast", 1, AscendDeviceType.A2, torch.float16, (32, 64), {}, False, None),
            ("nz2_a2_fp16_casts", 2, AscendDeviceType.A2, torch.float16, (32, 64), {}, True, {}),
            ("nz2_a2_bf16_casts", 2, AscendDeviceType.A2, torch.bfloat16, (32, 64), {}, True, {}),
            ("nz1_a2_int8_quantized_casts", 1, AscendDeviceType.A2, torch.int8, (32, 64), {}, True, {}),
            ("k1_skipped_on_a2", 2, AscendDeviceType.A2, torch.float16, (32, 1), {}, False, None),
            ("n1_skipped_on_a2", 2, AscendDeviceType.A2, torch.float16, (1, 64), {}, False, None),
            ("k1_3d_skipped_on_a2", 2, AscendDeviceType.A2, torch.float16, (2, 32, 1), {}, False, None),
            ("k1_skipped_on_310p", 2, AscendDeviceType._310P, torch.float16, (32, 1), {}, False, None),
            ("n1_skipped_on_310p", 2, AscendDeviceType._310P, torch.float16, (1, 64), {}, False, None),
            ("n1_3d_skipped_on_310p", 2, AscendDeviceType._310P, torch.float16, (2, 32, 1), {}, False, None),
            (
                "customize_dtype_forwarded",
                2,
                AscendDeviceType.A2,
                torch.float8_e4m3fn,
                (32, 64),
                {"customize_dtype": torch.float8_e4m3fn},
                True,
                {"customize_dtype": torch.float8_e4m3fn},
            ),
            (
                "input_dtype_forwarded",
                2,
                AscendDeviceType.A2,
                torch.float8_e4m3fn,
                (32, 64),
                {"input_dtype": torch_npu.float4_e2m1fn_x2},
                True,
                {"input_dtype": torch_npu.float4_e2m1fn_x2},
            ),
            (
                "both_dtypes_forwarded",
                2,
                AscendDeviceType.A2,
                torch.float8_e4m3fn,
                (32, 64),
                {"customize_dtype": torch.float8_e4m3fn, "input_dtype": torch_npu.float4_e2m1fn_x2},
                True,
                {"customize_dtype": torch.float8_e4m3fn, "input_dtype": torch_npu.float4_e2m1fn_x2},
            ),
            (
                "nz0_skips_even_with_customize_dtype",
                0,
                AscendDeviceType.A2,
                torch.float16,
                (32, 64),
                {"customize_dtype": torch.float8_e4m3fn},
                False,
                None,
            ),
        ]
        for name, nz_mode, device, dtype, shape, call_kwargs, expect_cast, expected_kwargs in cases:
            with self.subTest(case=name):
                mock_npu_format_cast.reset_mock()
                mock_config = mock.MagicMock()
                mock_config.weight_nz_mode = nz_mode
                with (
                    mock.patch("vllm_ascend.utils.get_ascend_config", return_value=mock_config),
                    mock.patch(
                        "vllm_ascend.utils.get_current_hardware_profile",
                        return_value=get_hardware_profile(device),
                    ),
                ):
                    # randn has no kernel for quantized/float8 dtypes;
                    # those rows only exercise shape/dtype dispatch.
                    if dtype in (torch.int8, torch.float8_e4m3fn):
                        weight = torch.zeros(*shape, dtype=dtype)
                    else:
                        weight = torch.randn(*shape, dtype=dtype)
                    result = utils.maybe_trans_nz(weight, **call_kwargs)
                self.assertIs(result, weight)
                if expect_cast:
                    mock_npu_format_cast.assert_called_once()
                    args, kwargs = mock_npu_format_cast.call_args
                    self.assertIs(args[0], weight)
                    self.assertEqual(args[1], ACL_FORMAT_FRACTAL_NZ)
                    self.assertEqual(kwargs, expected_kwargs)
                else:
                    mock_npu_format_cast.assert_not_called()

    @mock.patch("torch_npu.npu_format_cast")
    def test_maybe_trans_nz_with_scale(self, mock_npu_format_cast):
        from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, maybe_trans_nz_with_scale

        mock_npu_format_cast.side_effect = lambda weight, fmt, **kwargs: weight

        def run(nz_mode):
            mock_config = mock.MagicMock()
            mock_config.weight_nz_mode = nz_mode
            with (
                mock.patch("vllm_ascend.utils.get_ascend_config", return_value=mock_config),
                mock.patch(
                    "vllm_ascend.utils.get_current_hardware_profile",
                    return_value=get_hardware_profile(AscendDeviceType.A2),
                ),
            ):
                weight = torch.randn(4, 8, dtype=torch.float16)
                scale = torch.randn(4, 4, 2, dtype=torch.float16)
                return maybe_trans_nz_with_scale(
                    weight,
                    scale,
                    transpose_dims=(0, 1),
                    customize_dtype=torch.float8_e4m3fn,
                    input_dtype=torch_npu.float4_e2m1fn_x2,
                )

        # NZ disabled: keep non-contiguous layout, no cast.
        w, s = run(0)
        self.assertEqual(w.shape, (8, 4))
        self.assertFalse(w.is_contiguous())
        self.assertFalse(s.is_contiguous())
        mock_npu_format_cast.assert_not_called()

        # NZ enabled: contiguous + cast with dtype hints.
        mock_npu_format_cast.reset_mock()
        w, s = run(2)
        self.assertTrue(w.is_contiguous())
        self.assertTrue(s.is_contiguous())
        mock_npu_format_cast.assert_called_once()
        args, kwargs = mock_npu_format_cast.call_args
        self.assertEqual(args[1], ACL_FORMAT_FRACTAL_NZ)
        self.assertEqual(kwargs["customize_dtype"], torch.float8_e4m3fn)
        self.assertEqual(kwargs["input_dtype"], torch_npu.float4_e2m1fn_x2)


def test_is_pd_decode_recompute_scheduler_enabled_without_config():
    assert utils.is_pd_decode_recompute_scheduler_enabled() is False


@pytest.mark.parametrize(
    ("is_kv_consumer", "is_kv_producer", "recompute_enabled", "expected"),
    [
        # The producer side never schedules the PD-decode recompute path.
        (False, True, True, False),
        (True, False, True, True),
        (True, False, False, False),
    ],
)
def test_is_pd_decode_recompute_scheduler_requires_decode_consumer(
    is_kv_consumer, is_kv_producer, recompute_enabled, expected
):
    vllm_config = mock.MagicMock()
    vllm_config.kv_transfer_config = mock.MagicMock()
    vllm_config.kv_transfer_config.is_kv_consumer = is_kv_consumer
    vllm_config.kv_transfer_config.is_kv_producer = is_kv_producer
    ascend_config = mock.MagicMock()
    ascend_config.scheduler_config.recompute_scheduler_enable = recompute_enabled
    with mock.patch("vllm_ascend.utils.get_ascend_config", return_value=ascend_config):
        assert utils.is_pd_decode_recompute_scheduler_enabled(vllm_config) is expected


def test_is_rc_device_returns_false_on_non_310p():
    utils._IS_RC_DEVICE = None
    with mock.patch(
        "vllm_ascend.utils.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A2)
    ):
        assert utils.is_rc_device() is False


def test_is_rc_device_detects_ep_from_lspci():
    utils._IS_RC_DEVICE = None
    with (
        mock.patch(
            "vllm_ascend.utils.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType._310P)
        ),
        mock.patch("subprocess.run") as mock_run,
    ):
        mock_run.return_value.stdout = "00:00.0 accelerators: Huawei Technologies Co., Ltd."
        assert utils.is_rc_device() is False


def test_is_rc_device_detects_rc_from_lspci():
    utils._IS_RC_DEVICE = None
    with (
        mock.patch(
            "vllm_ascend.utils.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType._310P)
        ),
        mock.patch("subprocess.run") as mock_run,
    ):
        mock_run.return_value.stdout = "00:00.0 PCI bridge: Huawei Technologies Co., Ltd."
        assert utils.is_rc_device() is True


def test_is_rc_device_defaults_to_ep_when_lspci_unavailable():
    utils._IS_RC_DEVICE = None
    with (
        mock.patch(
            "vllm_ascend.utils.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType._310P)
        ),
        mock.patch("subprocess.run", side_effect=FileNotFoundError),
    ):
        assert utils.is_rc_device() is False


def test_should_reuse_topk_keeps_frequency_logic():
    config = SimpleNamespace(index_topk_freq=4, index_skip_topk_offset=3)

    assert not utils.should_reuse_topk(config, 2)
    assert utils.should_reuse_topk(config, 3)


def test_check_gdn_layer_supports_kimi_linear_config_property():
    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                text_config=KimiLinearConfig(
                    linear_attn_config={
                        "kda_layers": [2],
                        "full_attn_layers": [1],
                    }
                )
            )
        )
    )

    assert utils.check_gdn_layer(vllm_config) is True


def test_check_gdn_layer_supports_nested_layer_types():
    hf_config = SimpleNamespace(text_config=SimpleNamespace(layer_types=["linear_attention"]))
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))

    assert utils.check_gdn_layer(vllm_config) is True


def test_check_gdn_layer_supports_qwen3_next_config():
    from transformers import Qwen3NextConfig

    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=Qwen3NextConfig()))

    assert utils.check_gdn_layer(vllm_config) is True


def test_check_gdn_layer_returns_false_without_linear_attention():
    from transformers import Qwen3Config

    # Dense Qwen3 configs, including Qwen3-8B, expose only full-attention
    # layer types and must not be classified as hybrid GDN models.
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=Qwen3Config()))

    assert utils.check_gdn_layer(vllm_config) is False


class TestIsMtpLayer(TestBase):
    """``utils.is_mtp_layer`` backs the SFA indexer-ownership decision."""

    def test_backbone_layer_is_not_mtp(self):
        config = SimpleNamespace(num_hidden_layers=80)
        self.assertFalse(utils.is_mtp_layer(config, "model.layers.2.self_attn.attn"))

    def test_last_backbone_layer_is_not_mtp(self):
        config = SimpleNamespace(num_hidden_layers=80)
        self.assertFalse(utils.is_mtp_layer(config, "model.layers.79.self_attn.attn"))

    def test_layer_at_or_past_backbone_is_mtp(self):
        config = SimpleNamespace(num_hidden_layers=80)
        self.assertTrue(utils.is_mtp_layer(config, "model.layers.80.self_attn.attn"))
        self.assertTrue(utils.is_mtp_layer(config, "model.layers.81.self_attn.attn"))

    def test_explicit_mtp_segment_is_mtp(self):
        config = SimpleNamespace(num_hidden_layers=80)
        self.assertTrue(utils.is_mtp_layer(config, "mtp.0.self_attn.attn"))

    def test_missing_layer_info_is_not_mtp(self):
        config = SimpleNamespace(num_hidden_layers=80)
        self.assertFalse(utils.is_mtp_layer(config, "unknown"))
        self.assertFalse(utils.is_mtp_layer(config, None))
        self.assertFalse(utils.is_mtp_layer(SimpleNamespace(), "model.layers.0.self_attn.attn"))

    def test_non_integer_num_hidden_layers_is_not_mtp(self):
        # Mocked/partial hf_configs must not be classified as MTP layers.
        config = SimpleNamespace(num_hidden_layers="80")
        self.assertFalse(utils.is_mtp_layer(config, "model.layers.80.self_attn.attn"))


def test_has_layer_idx_is_checked_per_model_instance():
    target = SimpleNamespace(model=SimpleNamespace(start_layer=0))
    draft = SimpleNamespace(model=SimpleNamespace())

    assert utils.has_layer_idx(target)
    assert not utils.has_layer_idx(draft)
    assert utils.has_layer_idx(target)
    assert not utils.has_layer_idx(None)


class TestIsRlWeightUpdateEnabled(TestBase):
    """RL weight updates arrive through either deployment switch.

    Both the Ascend RL defaults and the upstream weight transfer service must
    be recognized on their own: missing either one makes weight owners keep or
    release the wrong parameters (see ``utils.dispose_layer`` call sites).
    """

    @staticmethod
    def _ascend_config(rl_enabled: bool) -> SimpleNamespace:
        return SimpleNamespace(rl_config=SimpleNamespace(enabled=rl_enabled))

    @staticmethod
    def _vllm_config(weight_transfer_config: object) -> SimpleNamespace:
        return SimpleNamespace(weight_transfer_config=weight_transfer_config)

    def test_disabled_without_any_switch(self):
        with mock.patch("vllm_ascend.utils.get_ascend_config", return_value=self._ascend_config(False)):
            self.assertFalse(utils.is_rl_weight_update_enabled(self._vllm_config(None)))

    def test_enabled_by_rl_config(self):
        with mock.patch("vllm_ascend.utils.get_ascend_config", return_value=self._ascend_config(True)):
            self.assertTrue(utils.is_rl_weight_update_enabled(self._vllm_config(None)))

    def test_enabled_by_weight_transfer_config(self):
        """`--weight-transfer-config` alone marks a weight update deployment."""
        with mock.patch("vllm_ascend.utils.get_ascend_config", return_value=self._ascend_config(False)):
            self.assertTrue(utils.is_rl_weight_update_enabled(self._vllm_config(SimpleNamespace(backend="hccl"))))

    def test_enabled_by_both_switches(self):
        with mock.patch("vllm_ascend.utils.get_ascend_config", return_value=self._ascend_config(True)):
            self.assertTrue(utils.is_rl_weight_update_enabled(self._vllm_config(SimpleNamespace(backend="npu_ipc"))))


@pytest.fixture
def physical_device_lookup():
    with mock.patch("vllm.platforms.current_platform") as platform:
        yield platform.visible_device_id_to_physical_device_id


@pytest.mark.parametrize(
    "visible_devices,user_device_id,physical_device_id",
    [(None, 1, 1), ("4,5", 1, 5), ("2", 0, 5)],
)
def test_endpoint_uses_platform_physical_id(
    tmp_path, monkeypatch, physical_device_lookup, visible_devices, user_device_id, physical_device_id
):
    # The platform mapping owns runtime/container conversion. The helper must
    # not derive the host physical ID from ASCEND_RT_VISIBLE_DEVICES itself.
    if visible_devices is None:
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible_devices)
    monkeypatch.setenv("ASCEND_LOCAL_COMM_RES", "previous")
    expected = {"endpoint": f"physical-{physical_device_id}"}
    (tmp_path / f"ub_endpoint_npu_{physical_device_id}.json").write_text(json.dumps(expected))
    config = SimpleNamespace(kv_connector_extra_config={"ascend_local_comm_res_path": str(tmp_path)})
    physical_device_lookup.return_value = physical_device_id

    utils.setup_ascend_local_comm_res(user_device_id, config)

    physical_device_lookup.assert_called_once_with(user_device_id)
    assert json.loads(utils.os.environ["ASCEND_LOCAL_COMM_RES"]) == expected


def test_endpoint_mapping_failure_does_not_fall_back(tmp_path, monkeypatch, physical_device_lookup):
    monkeypatch.setenv("ASCEND_LOCAL_COMM_RES", "previous")
    (tmp_path / "ub_endpoint_npu_0.json").write_text('{"wrong": true}')
    config = SimpleNamespace(kv_connector_extra_config={"ascend_local_comm_res_path": str(tmp_path)})
    physical_device_lookup.side_effect = RuntimeError("aclrtGetPhyDevIdByUserDevId failed")

    with pytest.raises(RuntimeError, match="aclrtGetPhyDevIdByUserDevId failed"):
        utils.setup_ascend_local_comm_res(0, config)

    assert utils.os.environ["ASCEND_LOCAL_COMM_RES"] == "previous"


@pytest.mark.parametrize("config", [None, SimpleNamespace(kv_connector_extra_config={})])
def test_no_endpoint_path_does_not_resolve_device(config, physical_device_lookup):
    utils.setup_ascend_local_comm_res(0, config)
    physical_device_lookup.assert_not_called()


@pytest.mark.parametrize("size,enabled", [(0, False), (1, False), (2, True), (8, True)])
def test_oproj_tp_enable_requires_weight_sharding(size, enabled):
    config = SimpleNamespace(finegrained_tp_config=SimpleNamespace(oproj_tensor_parallel_size=size))
    with mock.patch("vllm_ascend.utils.get_ascend_config", return_value=config):
        assert utils.oproj_tp_enable() is enabled


@pytest.mark.parametrize("size,enabled", [(0, False), (1, False), (2, True), (8, True)])
@pytest.mark.parametrize(
    "knob,enable_fn",
    [
        ("lmhead_tensor_parallel_size", "lmhead_tp_enable"),
        ("embedding_tensor_parallel_size", "embedding_tp_enable"),
        ("mlp_tensor_parallel_size", "mlp_tp_enable"),
    ],
)
def test_finegrained_tp_enable_requires_weight_sharding(knob, enable_fn, size, enabled):
    """All four knobs share one convention: 0 and 1 both mean disabled."""
    config = SimpleNamespace(finegrained_tp_config=SimpleNamespace(**{knob: size}))
    with mock.patch("vllm_ascend.utils.get_ascend_config", return_value=config):
        assert getattr(utils, enable_fn)() is enabled


@pytest.mark.parametrize("qkv_size,shared_size", [(1, 1), (2, 1), (4, 1), (1, 8)])
@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize(
    "comm_alg, comm_type",
    [("fullmesh", MoECommType.MC2), ("fullmesh", MoECommType.FUSED_MC2), ("hierarchy", MoECommType.FUSED_MC2)],
)
@pytest.mark.parametrize("ft_enabled", [False, True])
@pytest.mark.parametrize("failure_policy", ["abort", "recompute"])
@pytest.mark.parametrize("is_moe", [False, True])
def test_projection_tp_dp_coordination_for_moe_target_and_draft(
    monkeypatch, qkv_size, shared_size, is_draft, comm_alg, comm_type, ft_enabled, failure_policy, is_moe
):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_fault_tolerance=ft_enabled,
            fault_tolerance_config=SimpleNamespace(request_failure_policy=failure_policy),
        ),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(separate_routine=lambda: False)),
    )
    ascend = SimpleNamespace(
        get_mc2_comm_alg=lambda: comm_alg,
        scheduler_config=SimpleNamespace(recompute_scheduler_enable=True),
        finegrained_tp_config=FinegrainedTPConfig(
            qkv_iproj_tensor_parallel_size=qkv_size, shared_expert_tensor_parallel_size=shared_size
        ),
    )
    monkeypatch.setattr(utils, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(utils, "is_moe_model", lambda _: is_moe)
    monkeypatch.setattr(utils, "is_drafter_moe_model", lambda _: is_moe)
    monkeypatch.setattr(utils, "get_potential_max_tokens", lambda: 128)
    monkeypatch.setattr(ascend_forward_context, "select_moe_comm_method", lambda *_: comm_type)
    monkeypatch.setattr(ascend_forward_context, "select_draft_moe_comm_routes", lambda *_: (comm_type, {}))
    expect_skip = comm_alg != "hierarchy" and (
        not is_moe or (not ft_enabled and qkv_size == 1 and (is_draft or shared_size == 1))
    )
    assert utils.should_skip_allreduce_across_dp_group(config, is_draft_model=is_draft) is expect_skip
    if is_moe and expect_skip:
        assert utils.should_skip_allreduce_across_dp_group(
            config, is_draft_model=is_draft, require_fused_mc2_for_decode=True
        ) is (comm_type == MoECommType.FUSED_MC2)


@pytest.mark.parametrize("layer_routes", [{}, {"fused": MoECommType.FUSED_MC2, "fallback": MoECommType.ALLTOALL}])
def test_moe_draft_keeps_dp_sync_for_non_mc2_route(monkeypatch, layer_routes):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(separate_routine=lambda: False)),
    )
    ascend = SimpleNamespace(
        get_mc2_comm_alg=lambda: "fullmesh",
        scheduler_config=SimpleNamespace(recompute_scheduler_enable=True),
        finegrained_tp_config=FinegrainedTPConfig(),
    )
    monkeypatch.setattr(utils, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(utils, "is_drafter_moe_model", lambda _: True)
    monkeypatch.setattr(utils, "get_potential_max_tokens", lambda: 128)
    monkeypatch.setattr(ascend_forward_context, "select_moe_comm_method", lambda *_: MoECommType.FUSED_MC2)
    monkeypatch.setattr(
        ascend_forward_context, "select_draft_moe_comm_routes", lambda *_: (MoECommType.ALLTOALL, layer_routes)
    )
    assert not utils.should_skip_allreduce_across_dp_group(config, is_draft_model=True)


@pytest.fixture
def recompute_dp_config(monkeypatch):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096, scheduler_cls=None),
        compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(separate_routine=lambda: True)),
    )
    ascend = SimpleNamespace(
        get_mc2_comm_alg=lambda: "fullmesh",
        scheduler_config=SimpleNamespace(recompute_scheduler_enable=True, decoder_append_prefill_enable=False),
        finegrained_tp_config=FinegrainedTPConfig(),
    )
    monkeypatch.setattr(utils, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(utils, "is_moe_model", lambda _: True)
    monkeypatch.setattr(utils, "get_potential_max_tokens", lambda: 8)
    return config, ascend.scheduler_config


@pytest.mark.parametrize(
    "device, requires_sync",
    [
        (AscendDeviceType.A2, True),
        (AscendDeviceType.A3, True),
        (AscendDeviceType.A5, False),
    ],
)
@pytest.mark.parametrize(
    "enable_fused_mc2, megamoe, shared_fusion",
    [
        (1, True, True),
        (1, True, False),
        (1, False, False),
        (0, True, False),
    ],
)
def test_megamoe_dp_sync(
    monkeypatch, recompute_dp_config, device, requires_sync, enable_fused_mc2, megamoe, shared_fusion
):
    config, _ = recompute_dp_config
    config.parallel_config = SimpleNamespace(
        data_parallel_size=16, enable_expert_parallel=True, decode_context_parallel_size=1
    )
    ascend = utils.get_ascend_config()
    ascend.enable_fused_mc2 = enable_fused_mc2
    ascend.megamoe_shared_expert_fusion = shared_fusion
    monkeypatch.setattr("vllm_ascend.ascend_config._MEGA_MOE_SUPPORTED", megamoe)
    monkeypatch.setattr(utils, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(utils, "is_drafter_moe_model", lambda _: True)
    monkeypatch.setattr(ascend_forward_context, "select_moe_comm_method", lambda *_: MoECommType.FUSED_MC2)
    monkeypatch.setattr(ascend_forward_context, "select_draft_moe_comm_routes", lambda *_: (MoECommType.FUSED_MC2, {}))

    # Active MegaMoE on A2/A3 must keep DP sync; downgraded/disabled fused MC2 and A5 can skip.
    expected_skip = not (requires_sync and bool(enable_fused_mc2) and megamoe)
    assert utils.should_skip_allreduce_across_dp_group(config) is expected_skip
    assert utils.should_skip_allreduce_across_dp_group(config, is_draft_model=True) is expected_skip
    assert utils.should_skip_allreduce_across_dp_group(config, require_fused_mc2_for_decode=True) is expected_skip

    # A dense drafter also observes the worker-wide active MegaMoE guard.
    monkeypatch.setattr(utils, "is_drafter_moe_model", lambda _: False)
    assert utils.should_skip_allreduce_across_dp_group(config, is_draft_model=True) is expected_skip


@pytest.mark.parametrize(
    "recompute, producer, decode_route, expected",
    [
        (False, False, MoECommType.FUSED_MC2, False),
        (True, False, MoECommType.FUSED_MC2, True),
        (True, True, MoECommType.FUSED_MC2, False),
        (True, False, MoECommType.ALLTOALL, False),
    ],
)
def test_recompute_skips_dp_sync_on_decode_mc2_only(
    monkeypatch, recompute_dp_config, recompute, producer, decode_route, expected
):
    config, scheduler = recompute_dp_config
    config.kv_transfer_config.is_kv_consumer = not producer
    scheduler.recompute_scheduler_enable = recompute
    monkeypatch.setattr(
        ascend_forward_context, "select_moe_comm_method", lambda n, _: decode_route if n == 8 else MoECommType.ALLTOALL
    )
    assert utils.should_skip_allreduce_across_dp_group(config) is expected


@pytest.mark.parametrize(
    "append_enabled, scheduler_cls, prefill_route, separate_graphs, expected",
    [
        (True, None, MoECommType.ALLTOALL, True, False),
        (True, None, MoECommType.MC2, True, False),
        (True, None, MoECommType.MC2, False, True),
        (
            False,
            "vllm_ascend.core.decoder_append_prefill_scheduler.DecoderAppendPrefillRecomputeScheduler",
            MoECommType.ALLTOALL,
            False,
            False,
        ),
        (False, AsyncDecoderAppendPrefillRecomputeScheduler, MoECommType.ALLTOALL, True, False),
    ],
)
def test_recompute_append_prefill_requires_compatible_dp_routes(
    monkeypatch, recompute_dp_config, append_enabled, scheduler_cls, prefill_route, separate_graphs, expected
):
    config, scheduler = recompute_dp_config
    scheduler.decoder_append_prefill_enable = append_enabled
    config.scheduler_config.scheduler_cls = scheduler_cls
    config.compilation_config.cudagraph_mode.separate_routine = lambda: separate_graphs
    monkeypatch.setattr(
        ascend_forward_context, "select_moe_comm_method", lambda n, _: MoECommType.MC2 if n == 8 else prefill_route
    )
    assert utils.should_skip_allreduce_across_dp_group(config) is expected


@pytest.mark.parametrize("lmhead", [False, True])
@pytest.mark.parametrize("dcp", [1, 2])
def test_requires_lmhead_dp_sync_is_scoped_to_v2_reduced_padding(monkeypatch, lmhead, dcp):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    monkeypatch.setattr(utils, "lmhead_tp_enable", lambda: lmhead)
    assert utils.requires_lmhead_dp_sync(config) is (lmhead and dcp == 1)


def test_is_hif8_c8_kv_quant_tolerates_missing_cache_config():
    # The check runs in partially constructed contexts (SimpleNamespace mocks,
    # config-derivation passes before cache_config is attached): a missing
    # cache_config means the hif8 KV cache dtype is not enabled, not a crash.
    assert not utils.is_hif8_c8_kv_quant(SimpleNamespace())
    assert not utils.is_hif8_c8_kv_quant(SimpleNamespace(cache_config=None))


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8", "mxfp8", "C8"])
def test_is_hif8_c8_kv_quant_selects_only_the_hif8_dtype(cache_dtype):
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype=cache_dtype))
    assert not utils.is_hif8_c8_kv_quant(config)


def test_is_hif8_c8_kv_quant_accepts_the_hif8_dtype():
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype=utils.HIF8_C8_KV_CACHE_DTYPE))
    assert utils.is_hif8_c8_kv_quant(config)


@pytest.mark.parametrize("knob", ["qkv_iproj", "gproj", "oproj", "mlp", "shared_expert"])
@pytest.mark.parametrize("draft", [False, True])
def test_projection_dp_sync_does_not_change_dense_drafter(monkeypatch, knob, draft):
    config = SimpleNamespace(finegrained_tp_config=FinegrainedTPConfig(**{f"{knob}_tensor_parallel_size": 8}))
    config.get_mc2_comm_alg = lambda: "fullmesh"
    monkeypatch.setattr(utils, "get_ascend_config", lambda: config)
    monkeypatch.setattr(utils, "is_moe_model", lambda _: True)
    monkeypatch.setattr(utils, "is_drafter_moe_model", lambda _: False)
    assert utils.should_skip_allreduce_across_dp_group(SimpleNamespace(), is_draft_model=draft) is draft


def test_update_cudagraph_capture_sizes_adopts_largest_candidate():
    for max_size in (None, 512):
        compilation = SimpleNamespace(
            max_cudagraph_capture_size=max_size,
            cudagraph_capture_sizes=None,
            post_init_cudagraph_sizes=mock.Mock(),
        )
        utils.update_cudagraph_capture_sizes(SimpleNamespace(compilation_config=compilation), [1, 128, 512])
        assert compilation.max_cudagraph_capture_size == 512
        assert compilation.cudagraph_capture_sizes == [1, 128, 512]
        compilation.post_init_cudagraph_sizes.assert_called_once_with()

    # An empty candidate list clamps the bound to zero instead of failing.
    compilation = SimpleNamespace(
        max_cudagraph_capture_size=None, cudagraph_capture_sizes=None, post_init_cudagraph_sizes=mock.Mock()
    )
    utils.update_cudagraph_capture_sizes(SimpleNamespace(compilation_config=compilation), [])
    assert compilation.max_cudagraph_capture_size == 0


def test_update_cudagraph_capture_sizes_rejects_conflicting_user_bound():
    compilation = SimpleNamespace(
        max_cudagraph_capture_size=256,
        cudagraph_capture_sizes=[1, 256],
        post_init_cudagraph_sizes=mock.Mock(),
    )
    with pytest.raises(ValueError, match="should be consistent with the max value"):
        utils.update_cudagraph_capture_sizes(SimpleNamespace(compilation_config=compilation), [1, 128])
    # The failed update must leave the user bound untouched.
    assert compilation.max_cudagraph_capture_size == 256
    compilation.post_init_cudagraph_sizes.assert_not_called()


def test_update_cudagraph_capture_sizes_truncates_unlisted_user_bound():
    compilation = SimpleNamespace(
        max_cudagraph_capture_size=256,
        cudagraph_capture_sizes=None,
        post_init_cudagraph_sizes=mock.Mock(),
    )
    with mock.patch.object(utils.logger, "warning") as warning:
        utils.update_cudagraph_capture_sizes(SimpleNamespace(compilation_config=compilation), [1, 128])
    assert compilation.max_cudagraph_capture_size == 128
    assert any("Truncating" in call.args[0] for call in warning.call_args_list)


def test_update_cudagraph_capture_sizes_overrides_longer_configured_list():
    compilation = SimpleNamespace(
        max_cudagraph_capture_size=None,
        cudagraph_capture_sizes=[1, 128, 256, 512],
        post_init_cudagraph_sizes=mock.Mock(),
    )
    with mock.patch.object(utils.logger, "warning") as warning:
        utils.update_cudagraph_capture_sizes(SimpleNamespace(compilation_config=compilation), [1, 256])
    assert compilation.cudagraph_capture_sizes == [1, 256]
    assert compilation.max_cudagraph_capture_size == 256
    assert any("overridden" in call.args[0] for call in warning.call_args_list)


def _kv_parallel_config(producer: bool, consumer: bool, extra: dict | None = None):
    extra = extra or {}
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=producer,
            is_kv_consumer=consumer,
            get_from_extra_config=lambda name, default: extra.get(name, default),
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2, data_parallel_size=1),
    )


def test_check_kv_extra_config_rejects_conflicting_parallel_sizes():
    # A producer-only conflict on tensor parallel size.
    with pytest.raises(ValueError, match="prefill.*conflicting tensor parallel size"):
        utils.check_kv_extra_config(_kv_parallel_config(True, False, {"prefill": {"tp_size": 4}}))
    # A consumer-only conflict on data parallel size.
    with pytest.raises(ValueError, match="decode.*conflicting data parallel size"):
        utils.check_kv_extra_config(_kv_parallel_config(False, True, {"decode": {"dp_size": 2}}))
    # Both roles check their own sections.
    with pytest.raises(ValueError, match="conflicting tensor parallel size"):
        config = _kv_parallel_config(True, True, {"prefill": {"tp_size": 8}, "decode": {"tp_size": 2}})
        utils.check_kv_extra_config(config)


def test_check_kv_extra_config_accepts_matching_or_absent_sections():
    # Sections matching the runtime parallel sizes pass.
    utils.check_kv_extra_config(
        _kv_parallel_config(True, True, {"prefill": {"tp_size": 2, "dp_size": 1}, "decode": {"tp_size": 2}})
    )
    # Sections without tp/dp keys never consult the runtime sizes.
    utils.check_kv_extra_config(_kv_parallel_config(True, True, {"prefill": {"batching": "tag"}, "decode": {}}))

    # A config that is neither producer nor consumer skips every check.
    observed: list[str] = []

    def _get(name, default):
        observed.append(name)
        return default

    config = _kv_parallel_config(False, False)
    config.kv_transfer_config.get_from_extra_config = _get
    utils.check_kv_extra_config(config)
    assert observed == []


def _rope_dim_config(use_mla: bool, text_config: SimpleNamespace, head_size: int = 128):
    return SimpleNamespace(
        model_config=SimpleNamespace(use_mla=use_mla, hf_text_config=text_config, get_head_size=lambda: head_size)
    )


def test_get_rope_dim_follows_mla_partial_and_explicit_rotary_dims():
    # MLA reads the rope head dim directly.
    assert utils.get_rope_dim(_rope_config(True, SimpleNamespace(qk_rope_head_dim=64))) == 64
    # Partial rope scales the full head size and takes precedence over rotary_dim.
    assert utils.get_rope_dim(_rope_config(False, SimpleNamespace(partial_rotary_factor=0.5, rotary_dim=32))) == 64
    # An explicit rotary dim is used as-is.
    assert utils.get_rope_dim(_rope_config(False, SimpleNamespace(rotary_dim=32))) == 32
    # Models without partial-rope metadata keep the full head size.
    assert utils.get_rope_dim(_rope_config(False, SimpleNamespace())) == 128


def test_is_deepseek_v41_identifies_released_v41_shapes():
    # Raw dicts, including the multimodal text_config nesting.
    assert utils.is_deepseek_v41({"model_type": "deepseek_v41"})
    assert utils.is_deepseek_v41({"model_type": "deepseek_v41_text"})
    assert utils.is_deepseek_v41({"text_config": {"model_type": "deepseek_v41"}})
    assert not utils.is_deepseek_v41({"model_type": "deepseek_v3"})
    assert not utils.is_deepseek_v41({"text_config": None})

    # Instance-level model_type (e.g. overwritten by SpeculativeConfig for DSpark).
    assert utils.is_deepseek_v41(SimpleNamespace(model_type="deepseek_v41"))

    # Class-level model_type on the flattened config class.
    class _V41Config:
        model_type = "deepseek_v41"

    assert utils.is_deepseek_v41(_V41Config())

    # Nested text_config objects recurse.
    assert utils.is_deepseek_v41(SimpleNamespace(text_config=SimpleNamespace(model_type="deepseek_v41_text")))
    assert not utils.is_deepseek_v41(SimpleNamespace(text_config=SimpleNamespace(model_type="deepseek_v3")))
    # Unrelated configs are rejected.
    assert not utils.is_deepseek_v41(SimpleNamespace())


@pytest.mark.parametrize(
    ("heads", "dense", "expected"),
    [
        (3, False, False),
        (4, False, True),
        (5, False, False),
        (32, False, True),
        (36, False, False),
        (4, True, True),
        (36, True, True),
        (64, True, True),
        (68, True, False),
    ],
)
def test_supports_mqa_heads(heads, dense, expected):
    assert utils.supports_mqa_heads(heads, dense=dense) is expected

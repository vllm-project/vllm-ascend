from unittest.mock import MagicMock, patch

import torch

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.quantization.methods import AscendW8A8PDMixLinearMethod


class TestAscendW8A8PDMixLinearScheme(TestBase):
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8LinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8DynamicLinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.get_current_vllm_config")
    def test_supports_shared_expert_a8_int_fusion(self, mock_vllm_config, mock_dynamic_cls, _mock_static_cls):
        mock_vllm_config.return_value = create_mock_vllm_config(kv_transfer_config=None)
        scheme = AscendW8A8PDMixLinearMethod()
        supports_fusion = mock_dynamic_cls.return_value.supports_shared_expert_a8_int_fusion
        layer = torch.nn.Module()
        layer.is_kv_consumer = True
        self.assertFalse(scheme.supports_shared_expert_a8_int_fusion(layer))
        supports_fusion.assert_not_called()

        layer.is_kv_consumer = False
        for supported in (True, False):
            with self.subTest(supported=supported):
                supports_fusion.reset_mock()
                supports_fusion.return_value = supported
                self.assertIs(scheme.supports_shared_expert_a8_int_fusion(layer), supported)
                supports_fusion.assert_called_once_with(layer)

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8LinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8DynamicLinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.get_current_vllm_config")
    def test_get_weight_delegates_to_static(self, mock_vllm_config, mock_dynamic_cls, mock_static_cls):
        mock_vllm_config.return_value = create_mock_vllm_config(kv_transfer_config=None)
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance
        mock_static_instance = MagicMock()
        mock_static_instance.get_weight.return_value = {"weight": torch.empty(128, 256, dtype=torch.int8)}
        mock_static_cls.return_value = mock_static_instance
        scheme = AscendW8A8PDMixLinearMethod()
        for input_size, output_size in [(64, 128), (256, 512), (1024, 2048)]:
            scheme.get_weight(input_size, output_size, torch.bfloat16)
            mock_static_instance.get_weight.assert_called_with(input_size, output_size, torch.bfloat16)
            mock_dynamic_instance.get_weight.assert_not_called()

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8LinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8DynamicLinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.get_current_vllm_config")
    def test_get_pertensor_param_delegates_to_static(self, mock_vllm_config, mock_dynamic_cls, mock_static_cls):
        mock_vllm_config.return_value = create_mock_vllm_config(kv_transfer_config=None)
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance
        mock_static_instance = MagicMock()
        mock_static_instance.get_pertensor_param.return_value = {}
        mock_static_cls.return_value = mock_static_instance
        scheme = AscendW8A8PDMixLinearMethod()
        scheme.get_pertensor_param(torch.bfloat16)
        mock_static_instance.get_pertensor_param.assert_called_once_with(torch.bfloat16)
        mock_dynamic_instance.get_pertensor_param.assert_not_called()

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8LinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8DynamicLinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.get_current_vllm_config")
    def test_get_perchannel_param_delegates_to_static(self, mock_vllm_config, mock_dynamic_cls, mock_static_cls):
        mock_vllm_config.return_value = create_mock_vllm_config(kv_transfer_config=None)
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance
        mock_static_instance = MagicMock()
        mock_static_instance.get_perchannel_param.return_value = {}
        mock_static_cls.return_value = mock_static_instance
        scheme = AscendW8A8PDMixLinearMethod()
        scheme.get_perchannel_param(128, torch.bfloat16)
        mock_static_instance.get_perchannel_param.assert_called_once_with(128, torch.bfloat16)
        mock_dynamic_instance.get_perchannel_param.assert_not_called()

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8LinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8DynamicLinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.get_current_vllm_config")
    def test_apply_uses_static_for_kv_consumer(self, mock_vllm_config, mock_dynamic_cls, mock_static_cls):
        mock_vllm_config.return_value = create_mock_vllm_config(kv_transfer_config=None)
        mock_static_instance = MagicMock()
        mock_static_instance.apply.return_value = torch.randn(4, 128)
        mock_static_cls.return_value = mock_static_instance
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance
        scheme = AscendW8A8PDMixLinearMethod()
        layer = MagicMock()
        layer.is_kv_consumer = True
        x = torch.randn(4, 256)
        scheme.apply(layer, x)
        mock_static_instance.apply.assert_called_once()
        mock_dynamic_instance.apply.assert_not_called()

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8LinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8DynamicLinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.get_current_vllm_config")
    def test_apply_uses_dynamic_for_non_kv_consumer(self, mock_vllm_config, mock_dynamic_cls, mock_static_cls):
        mock_vllm_config.return_value = create_mock_vllm_config(kv_transfer_config=None)
        mock_dynamic_instance = MagicMock()
        mock_dynamic_instance.apply.return_value = torch.randn(4, 128)
        mock_dynamic_cls.return_value = mock_dynamic_instance
        mock_static_instance = MagicMock()
        mock_static_cls.return_value = mock_static_instance
        scheme = AscendW8A8PDMixLinearMethod()
        layer = MagicMock()
        layer.is_kv_consumer = False
        x = torch.randn(4, 256)
        scheme.apply(layer, x)
        mock_dynamic_instance.apply.assert_called_once()
        mock_static_instance.apply.assert_not_called()

    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8LinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.AscendW8A8DynamicLinearMethod")
    @patch("vllm_ascend.quantization.methods.w8a8.w8a8_pdmix.get_current_vllm_config")
    def test_process_weights_after_loading_sets_is_kv_consumer(
        self, mock_vllm_config, mock_dynamic_cls, mock_static_cls
    ):
        mock_vllm_config.return_value = create_mock_vllm_config(kv_transfer_config=None)
        mock_static_instance = MagicMock()
        mock_static_cls.return_value = mock_static_instance
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance
        scheme = AscendW8A8PDMixLinearMethod()
        layer = MagicMock()
        layer.weight_scale = MagicMock(data=torch.randn(128, 1, dtype=torch.bfloat16))
        scheme.process_weights_after_loading(layer)
        mock_static_instance.process_weights_after_loading.assert_called_once_with(layer)
        mock_dynamic_instance.process_weights_after_loading.assert_not_called()
        self.assertFalse(layer.is_kv_consumer)

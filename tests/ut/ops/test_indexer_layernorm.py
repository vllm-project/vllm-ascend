# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import LayerNorm

from vllm_ascend.ops.indexer_layernorm import normalize_indexer_key


def _norm():
    with set_current_vllm_config(VllmConfig()):
        return LayerNorm(128, eps=1e-6, dtype=torch.float32)


@pytest.mark.parametrize(
    "rows,pitch,dtype",
    [
        (0, 160, torch.bfloat16),
        (1, 160, torch.bfloat16),
        (127, 160, torch.bfloat16),
        (128, 128, torch.bfloat16),
        (1328, 160, torch.float16),
        (2048, 160, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_cpu_and_unsupported_inputs_keep_module_call(rows, pitch, dtype):
    norm = _norm()
    x = torch.randn(rows, pitch, dtype=dtype)[:, :128]
    expected = norm(x)
    with patch("vllm_ascend.ops.indexer_layernorm.layer_norm_fwd_npu") as kernel:
        actual = normalize_indexer_key(x, norm)
    kernel.assert_not_called()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_forward_hook_is_preserved():
    norm = _norm()
    x = torch.randn(128, 160, dtype=torch.bfloat16)[:, :128]
    expected = norm(x) + 1
    hook = norm.register_forward_hook(lambda _module, _args, result: result + 1)
    try:
        torch.testing.assert_close(normalize_indexer_key(x, norm), expected, rtol=0, atol=0)
    finally:
        hook.remove()


@torch.inference_mode()
def test_custom_module_is_preserved():
    norm = torch.nn.Identity()
    x = torch.randn(128, 160, dtype=torch.bfloat16)[:, :128]
    assert normalize_indexer_key(x, norm) is x


@torch.inference_mode()
def test_supported_metadata_passes_original_view_to_kernel():
    # No NPU execution here: verify dispatch preserves the view, dtype and affine
    # tensor identities; the hardware test checks the actual strided reduction.
    norm = _norm()
    x = Mock()
    x.device = torch.device("npu")
    x.dtype = torch.bfloat16
    x.ndim = 2
    x.shape = (1328, 128)
    x.stride.return_value = (160, 1)
    weight = Mock(dtype=torch.float32, device=x.device, shape=(128,))
    weight.is_contiguous.return_value = True
    # Replace only parameter lookup, without assigning mocks as nn.Parameters.
    with (
        patch.object(type(norm), "weight", weight, create=True),
        patch.object(type(norm), "bias", None, create=True),
        patch("vllm_ascend.ops.indexer_layernorm.torch.is_autocast_enabled", return_value=False),
        patch("vllm_ascend.ops.indexer_layernorm.torch_npu.get_npu_format", return_value=2, create=True),
        patch("vllm_ascend.ops.indexer_layernorm.layer_norm_fwd_npu") as kernel,
    ):
        output = object()
        kernel.return_value = (output, None, None)
        assert normalize_indexer_key(x, norm) is output
        kernel.assert_called_once_with(x, weight, None, 1e-6)


@pytest.mark.parametrize("case", ["small", "width", "pitch", "dtype", "eps", "weight_dtype", "nz", "autocast"])
@torch.inference_mode()
def test_unsupported_npu_metadata_falls_back(case):
    class NormDouble(torch.nn.Module):
        normalized_shape = (128,)
        eps = 1e-6

        def forward_native(self, value):
            return value

        forward_oot = forward_native
        forward = forward_native

    norm = NormDouble()
    norm._forward_method = norm.forward_native
    x = Mock(device=torch.device("npu"), dtype=torch.bfloat16, ndim=2, shape=(1328, 128))
    x.stride.return_value = (160, 1)
    norm.weight = Mock(dtype=torch.float32, device=x.device, shape=(128,))
    norm.weight.is_contiguous.return_value = True
    norm.bias = None
    if case == "small":
        x.shape = (127, 128)
    elif case == "width":
        x.shape = (1328, 64)
    elif case == "pitch":
        x.stride.return_value = (128, 1)
    elif case == "dtype":
        x.dtype = torch.float16
    elif case == "eps":
        norm.eps = 1e-5
    elif case == "weight_dtype":
        norm.weight.dtype = torch.bfloat16
    with (
        patch("vllm_ascend.ops.indexer_layernorm.maybe_get_oot_by_class", return_value=NormDouble),
        patch("vllm_ascend.ops.indexer_layernorm.torch.is_autocast_enabled", return_value=case == "autocast"),
        patch(
            "vllm_ascend.ops.indexer_layernorm.torch_npu.get_npu_format",
            return_value=29 if case == "nz" else 2,
            create=True,
        ),
        patch("vllm_ascend.ops.indexer_layernorm.layer_norm_fwd_npu") as kernel,
    ):
        assert normalize_indexer_key(x, norm) is x
        kernel.assert_not_called()

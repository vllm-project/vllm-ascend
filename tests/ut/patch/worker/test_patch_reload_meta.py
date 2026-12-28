# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.model_executor.model_loader.reload import layerwise, meta
from vllm.model_executor.model_loader.reload.types import LayerReloadingInfo

from vllm_ascend.patch.worker import patch_reload_meta


class _ScaleParameter(torch.nn.Parameter):
    pass


class _ZeroCalls(TorchDispatchMode):
    """Observe the operator after torch.device has resolved the destination."""

    def __init__(self, *, reject_e8m0=False):
        super().__init__()
        self.reject_e8m0 = reject_e8m0
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.zero_.default:
            tensor = args[0]
            if self.reject_e8m0 and tensor.dtype == torch.float8_e8m0fnu:
                raise RuntimeError("aclnnInplaceZero EZ1001")
            self.calls.append((tensor.device.type, tensor.dtype))
        return func(*args, **(kwargs or {}))


class TestReloadMeta(unittest.TestCase):
    def test_layerwise_e8m0_materialization(self):
        layer = torch.nn.Module()
        scale = _ScaleParameter(
            torch.empty_strided((2, 3), (1, 2), dtype=torch.float8_e8m0fnu, device="meta"), requires_grad=False
        )
        scale.weight_loader = layer.load_state_dict
        scale.weight_loader_numel = 5
        layer.scale = scale
        info = LayerReloadingInfo(restore_metadata=({}, {}), restore_device=torch.device("cpu"))

        # Keep real CPU storage and strides while simulating the NPU operator restriction.
        with (
            patch.object(torch, "get_default_device", return_value=SimpleNamespace(type="npu")),
            _ZeroCalls(reject_e8m0=True) as zeros,
        ):
            layerwise.materialize_layer(layer, info)

        result = layer.scale
        self.assertEqual(zeros.calls, [("cpu", torch.uint8)])
        self.assertIs(type(result), _ScaleParameter)
        self.assertEqual((result.size(), result.stride()), (scale.size(), scale.stride()))
        self.assertEqual(result.dtype, scale.dtype)
        self.assertFalse(result.requires_grad)
        self.assertIsNot(result.__dict__, scale.__dict__)
        self.assertIs(result.weight_loader, scale.weight_loader)
        self.assertEqual(result.weight_loader_numel, 5)
        self.assertTrue(torch.equal(result.view(torch.uint8), torch.zeros_like(result, dtype=torch.uint8)))

    def test_reinstall_and_delegate(self):
        installed = meta.materialize_meta_tensor
        patch_reload_meta.install()
        self.assertIs(meta.materialize_meta_tensor, installed)

        layer = torch.nn.Module()
        layer.register_buffer("scale", torch.empty(0, dtype=torch.float8_e8m0fnu, device="meta"))
        info = LayerReloadingInfo(restore_metadata=({}, {}), restore_device=torch.device("meta"), stage_on_cpu=True)
        with _ZeroCalls() as zeros:
            with torch.device("meta"):
                layerwise.materialize_layer(layer, info)
            with patch.object(torch, "get_default_device", return_value=SimpleNamespace(type="npu")):
                weight = meta.materialize_meta_tensor(torch.empty(2, device="meta", dtype=torch.bfloat16))

        self.assertEqual(zeros.calls, [("cpu", torch.float8_e8m0fnu), ("cpu", torch.bfloat16)])
        self.assertTrue(torch.equal(weight, torch.zeros_like(weight)))

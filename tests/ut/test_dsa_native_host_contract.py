"""Host-only adapter tests: no Triton kernel, device context, or weights required."""

import importlib
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch


class Tensor:
    device = SimpleNamespace(type="npu")
    float: Mock

    def __init__(self, shape, dtype=torch.bfloat16):
        self.shape, self.dtype, self.ndim = shape, dtype, len(shape)

    def stride(self, dim):
        return 1

    def new_empty(self, shape, dtype=None):
        return torch.empty(shape, dtype=dtype or self.dtype)


class Contract(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "vllm_ascend/ops/triton"
        with patch.object(sys, "path", [str(path), *sys.path]):
            self.api = importlib.import_module("batch_invariant.dsa")
        self.meta = dict(
            block_table=Tensor((1, 1), torch.int32),
            actual_seq_lengths_query=Tensor((1,), torch.int32),
            layout_query="TND",
        )

    def test_indexer(self):
        native = Mock()
        with patch.dict(sys.modules, torch_npu=native), patch.object(self.api, "indexer") as kernel:
            args = Tensor((1, 16, 128)), Tensor((1, 128, 1, 128)), Tensor((1, 16))
            kwargs = dict(**self.meta, actual_seq_lengths_key=Tensor((1,), torch.int32), layout_key="PA_BSND")
            indices, values = self.api.npu_lightning_indexer(*args, **kwargs)
            self.assertIs(indices, kernel.return_value)
            self.assertEqual((values.shape, values.dtype), ((0,), torch.bfloat16))
            self.assertIs(
                self.api.npu_lightning_indexer(*args, **kwargs, return_value=True),
                native.npu_lightning_indexer.return_value,
            )
            self.assertTrue(native.npu_lightning_indexer.call_args.kwargs["return_value"])
            self.assertIs(
                self.api.npu_lightning_indexer(*args, **kwargs, sparse_count=1024),
                native.npu_lightning_indexer.return_value,
            )
            self.assertEqual(native.npu_lightning_indexer.call_args.kwargs["sparse_count"], 1024)
            kernel.assert_called_once()

    def test_registration_needs_no_worker_config(self):
        profile = Mock()
        capability = SimpleNamespace(TRITON_BI_DSA=object())
        npu = Mock()
        vllm = Mock()
        config = SimpleNamespace(weight_nz_mode=1)
        modules = {
            "vllm": vllm,
            "vllm.envs": vllm.envs,
            "vllm.logger": Mock(),
            "vllm.triton_utils": SimpleNamespace(HAS_TRITON=True),
            "vllm_ascend.ascend_config": SimpleNamespace(get_ascend_config=lambda: config),
            "vllm_ascend.ops.triton.batch_invariant.matmul": Mock(),
            "vllm_ascend.ops.triton.batch_invariant.mean": Mock(),
            "vllm_ascend.ops.triton.batch_invariant.softmax": Mock(),
            "torch_npu": npu,
            "batch_invariant_ops": None,
            "vllm_ascend.device.hardware_profile": SimpleNamespace(
                HardwareCapability=capability, get_current_hardware_profile=lambda: profile
            ),
            "vllm_ascend.ops.triton.batch_invariant": SimpleNamespace(dsa=self.api),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch.ops, "_C_ascend") as ops,
            patch.object(torch.library, "Library"),
            patch.dict(os.environ),
        ):
            path = Path(__file__).resolve().parents[2] / "vllm_ascend/batch_invariant.py"
            bi = runpy.run_path(str(path))
            vllm.envs.VLLM_BATCH_INVARIANT = False
            li, sfa = npu.npu_lightning_indexer, ops.npu_sparse_flash_attention
            bi["init_batch_invariance"]()
            self.assertIs(npu.npu_lightning_indexer, li)
            self.assertIs(ops.npu_sparse_flash_attention, sfa)
            self.assertEqual(config.weight_nz_mode, 1)
            vllm.envs.VLLM_BATCH_INVARIANT = True
            for supported in (False, True):
                profile.supports.return_value = supported
                li = npu.npu_lightning_indexer = Mock()
                sfa = ops.npu_sparse_flash_attention = Mock()
                bi["init_batch_invariance"]()
                self.assertIs(npu.npu_add_rms_norm, bi["add_rms_norm"])
                first = ops.npu_sparse_flash_attention
                bi["_register_dsa_backend"]()
                self.assertIs(first, ops.npu_sparse_flash_attention)
                profile.supports.assert_called_with(capability.TRITON_BI_DSA)
                if not supported:
                    self.assertIs(first, sfa)
                    self.assertIs(npu.npu_lightning_indexer, li)
                    continue
                self.assertIs(first.native, sfa)
                self.assertIs(npu.npu_lightning_indexer.native, li)
                self.assertIs(first.default, sfa.default)
                self.assertIs(first.out, sfa.out)
                self.assertIs(first(special=True), sfa.return_value)
                sfa.assert_called_once_with(special=True)
                self.assertIs(npu.npu_lightning_indexer(None, None, None, return_value=True), li.return_value)
                li.assert_called_once()

    def test_unsupported_metadata_uses_native_ops(self):
        q, k, w = Tensor((1, 64, 128)), Tensor((1, 128, 1, 128)), Tensor((1, 64))
        kv = Tensor((1, 128, 1, 512))
        indices = Tensor((1, 1, 2048), torch.int32)
        meta = dict(self.meta, actual_seq_lengths_query=Tensor((1, 1), torch.int32))
        with patch.dict(sys.modules, torch_npu=Mock()) as modules, patch.object(self.api, "indexer") as li:
            actual = self.api.npu_lightning_indexer(
                q, k, w, **meta, layout_key="PA_BSND", actual_seq_lengths_key=Tensor((1,), torch.int32)
            )
            self.assertIs(actual, modules["torch_npu"].npu_lightning_indexer.return_value)
            li.assert_not_called()
        with patch.object(torch.ops, "_C_ascend") as native, patch.object(self.api, "attention") as sfa:
            actual = self.api.npu_sparse_flash_attention(
                Tensor((1, 16, 512)),
                kv,
                kv,
                indices,
                0.125,
                **meta,
                layout_kv="PA_BSND",
                actual_seq_lengths_kv=Tensor((1,), torch.int32),
                key_rope=Tensor((1, 128, 1, 64)),
                query_rope=Tensor((1, 16, 64)),
            )
            self.assertIs(actual, native.npu_sparse_flash_attention.return_value)
            sfa.assert_not_called()

    def test_indexer_uses_fp32_weights_for_all_head_counts(self):
        paged = Mock()
        module = SimpleNamespace(paged_indexer=paged)
        with patch.dict(sys.modules, {"batch_invariant.dsa.indexer_kernel": module}):
            for heads in (16, 32, 64):
                with self.subTest(heads=heads):
                    q, k = Tensor((1, heads, 128)), Tensor((1, 128, 1, 128))
                    weights = Tensor((1, heads))
                    weights.float = Mock(return_value=torch.ones(weights.shape))
                    out, aux = self.api.npu_lightning_indexer(
                        q,
                        k,
                        weights,
                        **self.meta,
                        actual_seq_lengths_key=Tensor((1,), torch.int32),
                        layout_key="PA_BSND",
                    )
                    self.assertIs(out, paged.return_value)
                    self.assertEqual((aux.shape, aux.dtype), ((0,), torch.bfloat16))
                    self.assertIs(paged.call_args.args[2], weights.float.return_value)
                    self.assertEqual(paged.call_args.args[-1], 2048)
                    weights.float.assert_called_once_with()

    def test_attention(self):
        kv = Tensor((1, 128, 1, 512))
        args = Tensor((1, 16, 512)), kv, kv, Tensor((1, 1, 2048), torch.int32), 0.125
        kwargs = dict(
            **self.meta,
            actual_seq_lengths_kv=Tensor((1,), torch.int32),
            layout_kv="PA_BSND",
            key_rope=Tensor((1, 128, 1, 64)),
            query_rope=Tensor((1, 16, 64)),
        )
        with patch.object(self.api, "attention") as kernel, patch.object(torch.ops, "_C_ascend") as native:
            out, maximum, total = self.api.npu_sparse_flash_attention(*args, **kwargs)
            self.assertIs(out, kernel.return_value)
            for aux in (maximum, total):
                self.assertEqual((aux.shape, aux.dtype), ((0,), torch.float32))
            self.assertIs(
                self.api.npu_sparse_flash_attention(*args, **kwargs, return_softmax_lse=True), kernel.return_value
            )
            self.assertTrue(kernel.call_args.kwargs["return_softmax_lse"])
            native.npu_sparse_flash_attention.assert_not_called()


if __name__ == "__main__":
    unittest.main()

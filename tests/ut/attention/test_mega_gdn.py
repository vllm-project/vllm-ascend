# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from importlib import import_module
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class RecordOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func)
        return func(*args, **(kwargs or {}))


class TestMegaGDNDecode(unittest.TestCase):
    def test_non_speculative_and_mixed_batches_use_native_gdn(self):
        with patch.dict(sys.modules, {"flashinfer": Mock(), "flashinfer.qwen": Mock()}):
            gdn = import_module("vllm_ascend.attention.mega_gdn")

        x = torch.randn(4, 4)
        out = torch.empty_like(x)
        for prefill, ordinary, spec in [(1, 0, 0), (0, 1, 0), (1, 0, 1), (0, 1, 1), (0, 0, 0)]:
            layer = NS(prefix="gdn", _forward_native=Mock(return_value=out))
            meta = NS(num_prefills=prefill, num_decodes=ordinary, num_spec_decodes=spec)
            with (
                patch.object(gdn, "get_forward_context", return_value=NS(attn_metadata={"gdn": meta})),
                patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
                patch.object(gdn, "mega_gdn_decode") as decode,
            ):
                self.assertIs(gdn.forward_mega_gdn(layer, x, out), out)
                layer._forward_native.assert_called_once_with(x, out)
                decode.assert_not_called()

    def test_decode_only_wheel(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from vllm_ascend.ops.mega_gdn_aot import preload_mega_gdn_packages

        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "op_packages" / "decode"
            directory.mkdir(parents=True)
            resources = Mock()
            resources.data_root.return_value = Path(tmp)
            packages = Mock()
            modules = {"flashinfer._resources": resources, "flashinfer.jit.op_package": packages}
            with patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(RuntimeError, "mega_gdn_decode"):
                    preload_mega_gdn_packages()
                packages.load_op_packages.assert_not_called()
                kernel = "ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C"
                (directory / "op-package.json").write_text(json.dumps({"recipe": {"kernel_id": kernel}}))
                preload_mega_gdn_packages()
                packages.load_op_packages.assert_called_once_with([directory], target_soc="Ascend910C")

    def test_rank_local_weights(self):
        with patch.dict(sys.modules, {"flashinfer": Mock(), "flashinfer.qwen": Mock()}):
            gdn = import_module("vllm_ascend.attention.mega_gdn")

        for tp in (1, 2, 4):
            with self.subTest(tp=tp), patch.object(gdn.torch_npu, "get_npu_format", return_value=2):
                v = 32 // tp
                c, z = 8192 // tp, 4096 // tp
                out = torch.zeros(2048, z, dtype=torch.bfloat16)
                out[1, 0] = 3
                layer = NS(
                    tp_size=tp,
                    hidden_size=2048,
                    num_k_heads=16,
                    num_v_heads=32,
                    head_k_dim=128,
                    head_v_dim=128,
                    gqa_interleaved_layout=False,
                    in_proj_qkvz=NS(weight=torch.zeros(2048, c + z, dtype=torch.int8), weight_scale=torch.ones(c + z)),
                    in_proj_ba=NS(weight=torch.ones(2048, 2 * v, dtype=torch.int8), weight_scale=torch.ones(2 * v)),
                    out_proj=NS(weight=out),
                    conv1d=NS(weight=torch.zeros(c, 1, 4)),
                    A_log=torch.zeros(v),
                    dt_bias=torch.zeros(v),
                    norm=NS(weight=torch.ones(128)),
                )
                params = gdn.prepare_weights(layer)
                self.assertIs(gdn.prepare_weights(layer), params)
                q, ba, o, conv, a_log, dt_bias, _ = params
                self.assertEqual(q[0].shape, ((c + z) // 32, 128, 16, 32))
                self.assertEqual(q[1].numel(), c + z)
                self.assertEqual(ba[0].shape, ((2 * v + 31) // 32, 128, 16, 32))
                self.assertEqual(ba[1].numel(), 2 * v)
                self.assertEqual(ba[0].sum().item(), 2048 * 2 * v)
                torch.testing.assert_close(o[0], out)
                self.assertEqual(conv.shape, (4, c))
                self.assertEqual((a_log.numel(), dt_bias.numel()), (v, v))

    def test_decode_output_storage(self):
        # FlashInfer is optional on CPU. Exercise the real framework dispatch.
        with patch.dict(sys.modules, {"flashinfer": Mock(), "flashinfer.qwen": Mock()}):
            gdn = import_module("vllm_ascend.attention.mega_gdn")

        projection = (None, None)
        layer = NS(
            prefix="gdn",
            tp_size=1,
            use_gdn_recoverssm=True,
            _mega_gdn_weights=(projection, projection, projection, None, None, None, None),
            kv_cache=(None, None, None),
            layer_norm_epsilon=1e-6,
        )
        meta = NS(
            num_prefills=0,
            num_decodes=0,
            num_spec_decodes=1,
            num_prefill_tokens=0,
            num_decode_tokens=0,
            num_spec_decode_tokens=4,
            checkpoint=None,
            mega_decode_page_ids=torch.tensor([1]),
            spec_decode_metadata=NS(spec_causal_conv1d=NS(query_start_loc=torch.tensor([0, 4]))),
            spec_token_indx=torch.tensor([2, 0, 3, 1]),
        )

        def decode(x, *args, **kwargs):
            self.assertNotIn("out", kwargs)
            return x + 1

        context = NS(attn_metadata={layer.prefix: meta})
        with (
            patch.object(gdn, "get_forward_context", return_value=context),
            patch.object(gdn, "wait_for_kv_layer_from_connector"),
            patch.object(gdn, "maybe_save_kv_layer_to_connector"),
            patch.object(gdn, "mega_gdn_decode", side_effect=decode) as op,
            patch.object(gdn.torch_npu, "get_npu_format", return_value=2),
        ):
            for case in ("direct", "capture", "alias", "strided", "indexed", "no_output"):
                with (
                    self.subTest(case=case),
                    patch.object(torch.npu, "is_current_stream_capturing", return_value=case == "capture"),
                ):
                    meta.mega_decode_tokens_contiguous = case not in ("indexed", "capture")
                    x = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
                    expected = x + 1
                    output = torch.empty_like(x)
                    if case == "alias":
                        output = x.view_as(x)
                    elif case == "strided":
                        output = output.t()
                    elif case in ("capture", "no_output"):
                        output = None

                    with RecordOps() as trace:
                        result = gdn.forward_mega_gdn(layer, x, output)
                    if output is None:
                        self.assertEqual(trace.ops, [torch.ops.aten.slice.Tensor, torch.ops.aten.add.Tensor])
                    else:
                        self.assertIn(torch.ops.aten.copy_.default, trace.ops)
                    torch.testing.assert_close(result, expected)
                    if output is not None:
                        torch.testing.assert_close(output, expected)

            for tp, reduce_results in ((2, True), (4, True), (4, False)):
                layer.tp_size = tp
                layer.out_proj = NS(reduce_results=reduce_results)
                for case in ("direct", "capture", "indexed"):
                    with (
                        self.subTest(tp=tp, reduce_results=reduce_results, case=case),
                        patch.object(torch.npu, "is_current_stream_capturing", return_value=case == "capture"),
                        patch.object(gdn, "tensor_model_parallel_all_reduce", side_effect=lambda t: t * tp) as reduce,
                    ):
                        meta.mega_decode_tokens_contiguous = case == "direct"
                        output = torch.empty_like(x)
                        result = gdn.forward_mega_gdn(layer, x, output)
                        self.assertEqual(reduce.call_count, int(reduce_results))
                        expected = (x + 1) * (tp if reduce_results else 1)
                        torch.testing.assert_close(result, expected)
                        torch.testing.assert_close(output, expected)

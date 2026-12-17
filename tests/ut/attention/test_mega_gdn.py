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
        with patch.dict(sys.modules, {"flashinfer": Mock(), "flashinfer.attention": Mock()}):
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
                kernel = "ascendc/attention/mega_gdn_decode/catlass/op_package/Ascend910C"
                (directory / "op-package.json").write_text(json.dumps({"recipe": {"kernel_id": kernel}}))
                preload_mega_gdn_packages()
                packages.load_op_packages.assert_called_once_with([directory], target_soc="Ascend910C")

    def test_decode_output_storage(self):
        # FlashInfer is optional on CPU. Exercise the real framework dispatch.
        with patch.dict(sys.modules, {"flashinfer": Mock(), "flashinfer.attention": Mock()}):
            gdn = import_module("vllm_ascend.attention.mega_gdn")

        projection = (None, None)
        layer = NS(
            prefix="gdn",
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

        def decode(x, *args, out=None, **kwargs):
            return torch.add(x, 1, out=out)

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
                    elif case == "no_output":
                        output = None

                    if case in ("direct", "capture"):
                        with RecordOps() as trace:
                            result = gdn.forward_mega_gdn(layer, x, output)
                        self.assertIs(result, output)
                        # Only the query offset view and the stand-in for the fused kernel.
                        self.assertEqual(trace.ops, [torch.ops.aten.slice.Tensor, torch.ops.aten.add.out])
                    else:
                        result = gdn.forward_mega_gdn(layer, x, output)
                        self.assertIsNone(op.call_args.kwargs.get("out"))
                    torch.testing.assert_close(result, expected)
                    if output is not None:
                        torch.testing.assert_close(output, expected)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests: no torch, vLLM or NPU import is needed."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

_PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/fused_moe/indexed_prefill.py"
_SPEC = importlib.util.spec_from_file_location("indexed_prefill_cpu", _PATH)
module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(module)


def metadata(**updates):
    values = dict(num_prefills=2, num_decode_tokens=0, num_prefill_tokens=12, num_actual_tokens=12)
    return types.SimpleNamespace(**(values | updates))


class TestPrefillAuthority(unittest.TestCase):
    def test_nested_exact_rows_and_cycles(self):
        tree = {"layer": metadata()}
        tree["self"] = tree
        self.assertTrue(module.has_exact_prefill_rows(tree, 12))
        for item in (
            None,
            {},
            metadata(num_decode_tokens=1),
            metadata(num_actual_tokens=16),
            metadata(num_prefills=0),
            metadata(num_prefills=True),
            [metadata(), metadata(num_prefills=1)],
        ):
            self.assertFalse(module.has_exact_prefill_rows(item, 12), repr(item))

    def test_topology_fallback(self):
        values = dict(
            tensor_parallel_size=4,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
        )
        self.assertTrue(module.supports_topology(types.SimpleNamespace(**values), True, 4))
        for key, value in (
            ("tensor_parallel_size", 2),
            ("data_parallel_size", 2),
            ("pipeline_parallel_size", 2),
            ("prefill_context_parallel_size", 2),
            ("decode_context_parallel_size", 2),
            ("enable_expert_parallel", False),
            ("enable_eplb", True),
        ):
            self.assertFalse(module.supports_topology(types.SimpleNamespace(**(values | {key: value})), True, 4))
        self.assertFalse(module.supports_topology(types.SimpleNamespace(**values), False, 4))

    def test_overlap_order_native_maps_and_exception_cleanup(self):
        self._check_dispatch(False)
        self._check_dispatch(True)

    def _check_dispatch(self, fail_exchange):
        order = []
        fake_torch = types.ModuleType("torch")
        fake_dist = types.ModuleType("torch.distributed")
        fake_torch.distributed = fake_dist
        fake_torch.float32, fake_torch.int32 = "fp32", "int32"
        carrier = MagicMock()
        fake_torch.arange = MagicMock(return_value=carrier)
        carrier.reshape.return_value.expand.return_value.contiguous.return_value = carrier
        gathered = object()
        x = types.SimpleNamespace(shape=(3, 64), device="npu", new_empty=lambda shape: gathered)
        gather = types.SimpleNamespace(wait=lambda: order.append("gather_wait"))

        def start_gather(*args, **kwargs):
            order.append("gather_start")
            self.assertTrue(kwargs["async_op"])
            return gather

        fake_dist.all_gather_into_tensor = start_gather
        fake_torch.embedding = lambda source, indices: order.append("embedding") or "packed"
        ids, weights = object(), object()
        dispatch_input = types.SimpleNamespace(
            hidden_states=x, topk_ids=ids, topk_weights=weights, quant=types.SimpleNamespace(get_dst_type="unused")
        )
        cached = object()

        def preprocess(value):
            self.assertIs(value, ids)
            order.append("metadata")
            return cached

        def dispatch_preprocess(*args, **kwargs):
            self.assertIs(kwargs["metadata"], cached)
            order.append("permute_ids")
            return "permuted", "reverse_local", "counts", "send", "receive", "labels", None, None

        sorted_ids = MagicMock()

        def exchange(*args):
            order.append("exchange")
            if fail_exchange:
                raise RuntimeError("injected failure")
            return None, "received", types.SimpleNamespace(wait=lambda: order.append("exchange_wait"))

        dispatcher = types.SimpleNamespace(
            ep_size=4,
            ep_rank=1,
            ep_group="group",
            _preprocess=preprocess,
            _dispatch_preprocess=dispatch_preprocess,
            _dispatch_postprocess=lambda *args: (sorted_ids, None, "reverse_global"),
        )
        classes = types.ModuleType("vllm_ascend.ops.fused_moe.dataclass.token_dispatcher")
        classes.MoEAllToAllCombineMetadata = classes.MoETokenDispatchOutput = types.SimpleNamespace
        utils = types.ModuleType("vllm_ascend.ops.fused_moe.moe_utils")
        utils.async_all_to_all = exchange
        with patch.dict(
            sys.modules,
            {"torch": fake_torch, "torch.distributed": fake_dist, classes.__name__: classes, utils.__name__: utils},
        ):
            if fail_exchange:
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    module.dispatch_indexed_prefill(dispatcher, dispatch_input)
                self.assertEqual(order[-1], "gather_wait")
            else:
                result = module.dispatch_indexed_prefill(dispatcher, dispatch_input)
                self.assertEqual(
                    order,
                    [
                        "metadata",
                        "gather_start",
                        "permute_ids",
                        "exchange",
                        "exchange_wait",
                        "gather_wait",
                        "embedding",
                    ],
                )
                self.assertEqual(result.hidden_states, "packed")
                self.assertIs(result.combine_metadata.topk_weights, weights)
                self.assertEqual(result.combine_metadata.hidden_shape, x.shape)
                self.assertEqual(result.combine_metadata.reversed_local_input_permutation_mapping, "reverse_local")
                self.assertEqual(result.combine_metadata.reversed_global_input_permutation_mapping, "reverse_global")


if __name__ == "__main__":
    unittest.main()

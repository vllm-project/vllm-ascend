# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C2 branch coverage and shared warmup/runtime argument binding."""

import ast
import inspect
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from tests.ut.ops.test_indexer_k_fusion import _load_launcher


class TestC2PoolWarmup(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_launcher("vllm_ascend/ops/triton/compressor/compressor_triton.py")

    def setUp(self):
        self.owner = self.module.C2PoolKernel()

    def test_keys_cover_pcp_norm_and_weight_signatures(self):
        keys = self.owner.get_warmup_keys(head_dim=512)
        self.assertEqual(len(keys), 28)
        self.assertEqual(len(set(keys)), 28)
        self.assertEqual({(key.kv_stride, key.score_stride) for key in keys}, {(512, 512), (1024, 1024)})
        self.assertEqual(
            {(key.has_prev_rows, key.fuse_token_norm) for key in keys},
            {(pcp, norm) for pcp in (False, True) for norm in (False, True)},
        )
        for key in keys:
            inputs = self.owner.warmup_inputs(key)
            self.assertEqual(inputs["prev_rows"] is not None, key.has_prev_rows)
            self.assertEqual(inputs["prev_row_indices"] is not None, key.has_prev_rows)
            self.assertEqual(inputs["kv"].stride(0), key.kv_stride)
            self.assertEqual(inputs["score"].stride(0), key.score_stride)
            self.assertEqual(inputs["norm_w"].dtype, key.norm_dtype)
            self.assertEqual(inputs["norm_b"] is None, key.bias_dtype is None)
            if key.bias_dtype is not None:
                self.assertTrue(key.fuse_token_norm)
                self.assertEqual(inputs["norm_b"].dtype, key.bias_dtype)
            if not key.fuse_token_norm:
                self.assertEqual(key.norm_dtype, torch.bfloat16)
                self.assertIsNone(key.bias_dtype)
            self.assertEqual(self.owner.compile_key(vars(key)), key)

    def test_compile_binds_every_argument_without_execution(self):
        raw_kernel = type(self.owner).kernel
        kernel = MagicMock(arg_names=raw_kernel.arg_names)
        keys = self.owner.get_warmup_keys(head_dim=512)
        with patch.object(self.owner, "kernel", kernel):
            for key in keys:
                self.owner.compile(key)
                kwargs = dict(kernel.warmup.call_args.kwargs)
                self.assertEqual(kwargs.pop("grid"), (1,))
                bound = inspect.signature(raw_kernel).bind(**kwargs).arguments
                self.assertEqual(bound["HEAD_DIM"], 512)
                self.assertEqual(bound["KV_STRIDE"], key.kv_stride)
                self.assertEqual(bound["SCORE_STRIDE"], key.score_stride)
                self.assertEqual(bound["HAS_PREV_ROWS"], key.has_prev_rows)
                self.assertEqual(bound["FUSE_TOKEN_NORM"], key.fuse_token_norm)
                self.assertEqual(bound["norm_w_ptr"].dtype, key.norm_dtype)
                self.assertEqual(bound["HAS_TOKEN_NORM_BIAS"], key.bias_dtype is not None)
                self.assertEqual(bound["norm_b_ptr"] is None, key.bias_dtype is None)
                if key.bias_dtype is not None:
                    self.assertEqual(bound["norm_b_ptr"].dtype, key.bias_dtype)
                self.assertEqual(bound["prev_rows_ptr"] is not None, key.has_prev_rows)
                self.assertIsInstance(bound["rms_eps"], float)
                self.assertEqual(bound["EPS"], 0.0)
                self.assertTrue(bound["TOKEN_ALIGNED"])
                self.assertEqual(bound["RATIO"], 2)
        self.assertEqual(kernel.warmup.call_count, len(keys))
        kernel.__getitem__.assert_not_called()
        self.assertFalse(self.owner._warming)

    def test_registration_window_and_deduplication(self):
        registry = make_registry()
        self.owner.register_warmup(head_dim=512)
        self.assertEqual(len(registry), 0)
        with registry.activate():
            self.owner.register_warmup(head_dim=512)
            self.owner.register_warmup(head_dim=512)
        self.assertEqual(len(registry), 1)
        with (
            patch.object(self.owner, "compile") as compile_key,
            patch("vllm.distributed.is_global_first_rank", return_value=False),
        ):
            registry.warmup()
        self.assertEqual(compile_key.call_count, 28)

    def test_runtime_uses_actual_grid_and_dynamic_request_bounds(self):
        key = self.owner.get_warmup_keys(head_dim=512)[-1]
        inputs = self.owner.warmup_inputs(key)
        inputs.update(total_group_slots=51, group_slots_per_batch=3, num_batch=17, num_cache_blocks=65537, grid_size=8)
        kernel = MagicMock(arg_names=self.owner.kernel.arg_names)
        with patch.object(self.owner, "kernel", kernel):
            self.owner(**inputs)
        kernel.__getitem__.assert_called_once_with((8,))
        kwargs = kernel.__getitem__.return_value.call_args.kwargs
        self.assertEqual(kwargs["total_group_slots"], 51)
        self.assertEqual(kwargs["group_slots_per_batch"], 3)
        self.assertEqual(kwargs["num_batch"], 17)
        self.assertEqual(kwargs["num_cache_blocks"], 65537)
        self.assertEqual(kwargs["KV_STRIDE"], key.kv_stride)
        self.assertEqual(kwargs["SCORE_STRIDE"], key.score_stride)
        kernel.warmup.assert_not_called()

    def test_fused_expression_uses_runtime_epsilon_not_legacy_constant(self):
        # Evaluate the actual fused expression with scalar stand-ins. This
        # catches the rebased kernel's stale `eps` name without emulating NPU
        # arithmetic or replacing the production expression with a reference.
        tree = ast.parse(inspect.getsource(type(self.owner).kernel))
        expressions = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "pooled" for target in node.targets)
            and any(isinstance(call, ast.Attribute) and call.attr == "rsqrt" for call in ast.walk(node.value))
        ]
        self.assertEqual(len(expressions), 1)
        expression = compile(ast.Expression(expressions[0]), "<fused-c2-rmsnorm>", "eval")
        for epsilon in (0.25, 1.0, 4.0):
            values = dict(pooled_bf16=2.0, mean_square=4.0, norm_w=3.0, rms_eps=epsilon, EPS=0.0)
            actual = eval(expression, {"tl": SimpleNamespace(rsqrt=lambda value: 1.0 / math.sqrt(value))}, values)
            self.assertAlmostEqual(actual, 6.0 / math.sqrt(4.0 + epsilon))

    def test_public_entry_preserves_pool_before_ring_write_and_pcp_ownership(self):
        device = SimpleNamespace(type="npu")

        def tensor(shape, dtype, row_stride=None):
            strides = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
            if row_stride is not None:
                strides = (row_stride, *strides[1:])
            result = MagicMock(shape=shape, ndim=len(shape), dtype=dtype, device=device)
            result.stride.side_effect = lambda axis=None: strides if axis is None else strides[axis]
            result.is_contiguous.return_value = row_stride is None or row_stride == shape[-1]
            return result

        for key in self.owner.get_warmup_keys(head_dim=512):
            with self.subTest(key=key):
                events = []
                out = tensor((17, 512), torch.bfloat16)
                out.zero_.side_effect = lambda events=events: events.append("zero")
                out.copy_.side_effect = lambda value, events=events: events.append("bias")
                metadata = tensor((5, 3), torch.int32)
                norm = tensor((512,), key.norm_dtype) if key.fuse_token_norm else None
                bias = tensor((512,), key.bias_dtype) if key.bias_dtype is not None else None
                pool = MagicMock(arg_names=self.owner.kernel.arg_names)
                pool.__getitem__.return_value.side_effect = lambda events=events, **kwargs: events.append("pool")
                write = MagicMock()
                write.__getitem__.return_value.side_effect = lambda *args, events=events, **kwargs: events.append(
                    "write"
                )
                owner = self.module._C2_POOL_KERNEL
                with patch.object(owner, "kernel", pool), patch.object(self.module, "_cache_update_kernel", write):
                    result = self.module.compressor_from_projected(
                        tensor((17, 512), torch.float32, key.kv_stride),
                        tensor((17, 512), torch.float32, key.score_stride),
                        tensor((8, 32, 1024), torch.float32),
                        metadata,
                        out,
                        max_query_len=17,
                        num_cores=8,
                        prev_rows=tensor((3, 1024), torch.float32) if key.has_prev_rows else None,
                        prev_row_indices=tensor((3,), torch.int64) if key.has_prev_rows else None,
                        norm_w=norm,
                        norm_b=bias,
                        rms_eps=1e-6,
                    )
                self.assertIs(result, out)
                initialize = "zero" if bias is None else "bias"
                self.assertEqual(events, [initialize, "pool"] if key.has_prev_rows else [initialize, "pool", "write"])
                if bias is not None:
                    out.copy_.assert_called_once_with(bias)
                kwargs = pool.__getitem__.return_value.call_args.kwargs
                self.assertIs(kwargs["norm_w_ptr"], norm if norm is not None else out)
                self.assertIs(kwargs["norm_b_ptr"], bias)
                self.assertEqual(kwargs["HAS_TOKEN_NORM_BIAS"], bias is not None)
                self.assertIs(kwargs["block_table_ptr"], metadata[4])
                self.assertEqual(kwargs["HAS_PREV_ROWS"], key.has_prev_rows)
                self.assertEqual(kwargs["FUSE_TOKEN_NORM"], key.fuse_token_norm)
                self.assertEqual(kwargs["EPS"], 0.0)
                self.assertEqual(kwargs["rms_eps"], 1e-6)
                self.assertEqual(kwargs["KV_STRIDE"], key.kv_stride)
                self.assertEqual(kwargs["SCORE_STRIDE"], key.score_stride)
                if not key.has_prev_rows:
                    write_kwargs = write.__getitem__.return_value.call_args.kwargs
                    self.assertEqual(write_kwargs["KV_STRIDE"], key.kv_stride)
                    self.assertEqual(write_kwargs["SCORE_STRIDE"], key.score_stride)

# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
from itertools import product
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.device.device_config import AscendDeviceType
from vllm_ascend.ops.triton.dcp import dcp_a2a


class TestDCPExchange(TestCase):
    def test_deferred_exchange_keeps_all_packed_sources(self):
        # Each source has a distinct payload, including its packed LSE lane.
        for tp, pcp in ((1, 1), (2, 1), (1, 2), (2, 2)):
            with self.subTest(tp=tp, pcp=pcp):
                send = torch.arange(tp * 30).view(tp, 2, 3, 5).float()
                scatter_group = object()

                def scatter(dst, src, *, group, expected=scatter_group):
                    self.assertIs(group, expected)
                    self.assertGreater(src.shape[0], 1)
                    dst.copy_(src.flip(0))

                def gather(value, dim):
                    return torch.cat((value, value + 100), dim=dim)

                with (
                    patch.object(dcp_a2a, "pack_dcp_output_lse", return_value=send),
                    patch.object(dcp_a2a.dist, "all_to_all_single", scatter),
                ):
                    result = dcp_a2a.dcp_a2a_fused_combine(
                        torch.empty(3, 2 * tp, 4),
                        torch.empty(3, 2 * tp, 1),
                        tp,
                        1,
                        scatter_group,
                        SimpleNamespace(all_gather=gather) if pcp > 1 else None,
                        defer_combine=True,
                    )
                expected = send.flip(0)
                if pcp > 1:
                    expected = torch.cat((expected, expected + 100))
                torch.testing.assert_close(result, expected)
                if tp == pcp == 1:
                    self.assertIs(result, send)

    def test_invalid_exchange_modes_and_groups_fail_before_communication(self):
        out = torch.empty(2, 4, 8, dtype=torch.bfloat16)
        lse = torch.empty(2, 4, 1)
        groups = {"tp": lambda: SimpleNamespace(world_size=2, device_group=object()), "stale": lambda: None}
        with patch.object(dcp_a2a, "_groups", groups):
            for size, group, extra, error, reason in (
                (2, "tp", {"return_lse": True, "defer_combine": True}, ValueError, "mutually exclusive"),
                (2, "tp", {"return_lse": True}, TypeError, "FP32"),
                (2, "missing", {}, RuntimeError, "not registered"),
                (2, "stale", {}, RuntimeError, "unavailable"),
                (4, "tp", {}, RuntimeError, "group size"),
                (2, "tp", {"pcp_group_name": "stale"}, RuntimeError, "unavailable"),
            ):
                with self.subTest(size=size, group=group, extra=extra), self.assertRaisesRegex(error, reason):
                    dcp_a2a.dcp_a2a_fused(out, lse, size, 1, group, **extra)

    def test_invalid_pack_inputs_fail_before_launch(self):
        with FakeTensorMode():
            out = torch.empty(3, 4, 8, dtype=torch.bfloat16, device="npu:0")
            lse = torch.empty(3, 4, 1, device="npu:0")
            for size, dim, stats, extra, error, reason in (
                (0, 1, lse, {}, ValueError, "positive integer"),
                (True, 1, lse, {}, ValueError, "positive integer"),
                (2, 2, lse, {}, ValueError, "scatter_dim"),
                (2, 0, lse, {}, RuntimeError, "divisible"),
                (3, 1, lse, {}, RuntimeError, "divisible"),
                (2, 1, out, {}, RuntimeError, "matching output"),
                (2, 1, torch.empty_like(lse, dtype=torch.float16), {}, TypeError, "float32 LSE"),
                (2, 1, lse, {"softmax_sum": out}, ValueError, "softmax_sum"),
                (2, 1, lse, {"output_mask": lse}, ValueError, "output mask"),
            ):
                with self.subTest(size=size, dim=dim, reason=reason), self.assertRaisesRegex(error, reason):
                    dcp_a2a.pack_dcp_output_lse(out, stats, size, dim, **extra)

    def test_receive_layout_and_local_pair_must_agree(self):
        with FakeTensorMode():
            recv = torch.empty(2, 2, 3, 12, dtype=torch.bfloat16, device="npu:0")
            out = torch.empty(3, 2, 8, dtype=torch.bfloat16, device="npu:0")
            lse = torch.empty(3, 2, 1, device="npu:0")
            mask = torch.empty(3, dtype=torch.bool, device="npu:0")
            for width, dim, extra, error, reason in (
                (8, 1, {"return_lse": True}, TypeError, "FP32"),
                (7, 1, {}, RuntimeError, "packed dimension"),
                (8, 1, {"local_output": out}, ValueError, "together"),
                (8, 1, {"local_lse": lse}, ValueError, "together"),
                (8, 1, {"local_output_mask": mask}, ValueError, "requires local"),
                (8, 0, {"local_output": out, "local_lse": lse}, RuntimeError, "post-scatter"),
            ):
                with self.subTest(reason=reason, args=list(extra)), self.assertRaisesRegex(error, reason):
                    dcp_a2a.fused_dcp_lse_combine(recv, width, dim, **extra)


class TestDCPDispatch(TestCase):
    def setUp(self):
        # Only intercept hardware discovery and the final Triton launch.
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.device = AscendDeviceType.A3
        self.launches: list[tuple[object, tuple[int, ...], dict[str, Any]]] = []

        def launch(kernel, grid, *args, **kwargs):
            self.launches.append((kernel, grid, kwargs))
            self.launch_args = args

        stack.enter_context(
            patch.multiple(
                dcp_a2a.triton,
                create=True,
                next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
                cdiv=lambda n, d: (n + d - 1) // d,
            )
        )
        stack.enter_context(
            patch.multiple(
                dcp_a2a,
                is_950=lambda: self.device == AscendDeviceType.A5,
                get_ascend_device_type=lambda: self.device,
                init_device_properties_triton=lambda: None,
                get_vectorcore_num=lambda: 48,
                _launch_kernel=launch,
                _A3_STATIC_SIGNATURES=frozenset(),
                _A3_RECORDED=set(),
                _A3_WARMING=False,
                _A3_WARMING_SHAPES=frozenset(),
                _UNWARMED_LOGGED=set(),
            )
        )
        stack.enter_context(FakeTensorMode())

    def test_deferred_layout_matches_execution_for_both_scatter_axes(self):
        # The compiled shape must match the real pack and exchange, including
        # the extra PCP sources and the dtype-specific LSE lanes.
        scatter = SimpleNamespace(world_size=2, device_group=object())
        pcp = SimpleNamespace(world_size=2, device_group=object(), all_gather=lambda x, dim: torch.cat([x, x], dim=dim))
        groups = {"dcp": lambda: scatter, "tp": lambda: scatter, "pcp": lambda: pcp}
        topologies = (("dcp", None, 2), ("tp", "pcp", 4))
        layouts = (
            (8, 0, torch.float32, 1, None),
            (8, 1, torch.float32, 1, None),
            (8, 0, torch.bfloat16, 4, None),
            (8, 1, torch.bfloat16, 4, None),
            (32, 1, torch.bfloat16, 4, 8),
            (128, 1, torch.bfloat16, 4, 32),
        )
        for (group, pcp_group, sources), (tokens, axis, dtype, extra, rows) in product(topologies, layouts):
            with (
                self.subTest(group=group, tokens=tokens, axis=axis, dtype=dtype),
                patch.object(dcp_a2a, "_groups", groups),
                patch.object(dcp_a2a.dist, "all_to_all_single", lambda dst, src, group: None),
            ):
                output = torch.empty(tokens, 12, 512, dtype=dtype, device="npu:0")
                lse = torch.empty(tokens, 12, 1, device="npu:0")
                mask = torch.empty(tokens, dtype=torch.bool, device="npu:0")
                args = (output, lse, 2, axis, group, pcp_group)
                self.launches.clear()
                actual = dcp_a2a.dcp_a2a_fused(*args, defer_combine=True, softmax_sum=lse, output_mask=mask)
                traced = dcp_a2a.dcp_a2a_fused_fake(*args, defer_combine=True)
                expected = (sources, output.shape[axis] // 2, output.shape[1 - axis], 512 + extra)
                for result in (actual, traced):
                    self.assertEqual((result.shape, result.dtype), (expected, dtype))
                ((_, _, options),) = self.launches
                self.assertIs(options["output_mask_ptr"], mask)
                self.assertTrue(options["FROM_STATS"])
                self.assertEqual(options.get("BLOCK_ROWS"), rows)

    def combine(self, ranks, tokens, expected, *, heads=4, width=512, stride=1, masked=False):
        recv = torch.empty(ranks, heads, tokens, width + 4, dtype=torch.bfloat16, device="npu:0")
        local = torch.empty_strided(
            (tokens, heads, width),
            (heads * width * stride, width * stride, stride),
            dtype=torch.bfloat16,
            device="npu:0",
        )
        lse = torch.empty(tokens, heads, 1, device="npu:0")
        mask = torch.empty(tokens, dtype=torch.bool, device="npu:0") if masked else None
        self.launches.clear()
        result = dcp_a2a.fused_dcp_lse_combine(
            recv, width, 1, local_output=local, local_lse=lse, local_output_mask=mask
        )
        self.assertEqual((result.shape, result.dtype), (local.shape, local.dtype))
        ((kernel, grid, options),) = self.launches
        self.assertIs(kernel, expected)
        self.assertLessEqual(grid[0], 48)
        if expected is dcp_a2a._fused_dcp_lse_combine_rank_tiled_static_kernel:
            self.assertEqual((options["NUM_TOKENS"], options["NUM_HEADS"], options["BLOCK_D"]), (tokens, heads, 512))
        if expected is dcp_a2a._fused_dcp_lse_combine_rank_tiled_kernel:
            self.assertLessEqual(options["BLOCK_R"] * options["BLOCK_D"], 8192)
            self.assertLessEqual(options["BLOCK_D"], 512)
        if masked:
            self.assertTrue(options["HAS_LOCAL_OUTPUT_MASK"])
            self.assertIs(options["local_output_mask_ptr"], mask)

    def test_rank_tile_and_fallbacks(self):
        for self.device in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
            for ranks, width, tokens, heads, stride, eligible in (
                (2, 512, 16, 4, 1, False),
                (4, 96, 1, 4, 1, False),
                (4, 96, 16, 4, 1, False),
                (8, 256, 4, 4, 1, False),
                (8, 256, 16, 4, 1, False),
                (8, 256, 256, 4, 1, False),
                (12, 160, 16, 4, 1, False),
                (16, 512, 1, 4, 1, False),
                (16, 512, 4, 4, 1, True),
                (16, 512, 16, 1, 1, True),
                (16, 512, 256, 4, 1, True),
                (16, 1024, 4, 4, 1, True),
                (32, 512, 4, 4, 1, False),
                (33, 512, 16, 4, 1, False),
                (16, 512, 16, 4, 2, False),
                (16, 64, 4, 4, 1, False),
                (32, 2048, 16, 4, 1, False),
                (8, 512, 2, 4, 1, False),
                (8, 512, 3, 4, 1, True),
                (8, 512, 4, 4, 1, True),
                (8, 512, 16, 4, 1, True),
                (8, 512, 41, 12, 1, True),
                (16, 512, 16, 4, 1, True),
                (16, 512, 2, 4, 1, False),
                (16, 512, 13, 4, 1, True),
                (16, 512, 191, 4, 1, True),
            ):
                with self.subTest(
                    device=self.device, ranks=ranks, width=width, tokens=tokens, heads=heads, stride=stride
                ):
                    if eligible and self.device == AscendDeviceType.A5:
                        kernel = dcp_a2a._fused_dcp_lse_combine_rank_tiled_kernel
                    elif width <= 512 and stride == 1:
                        kernel = dcp_a2a._fused_dcp_lse_combine_head_scatter_kernel
                    else:
                        kernel = dcp_a2a._fused_dcp_lse_combine_kernel
                    self.combine(ranks, tokens, kernel, heads=heads, width=width, stride=stride)

    def test_return_lse_keeps_scalar_path_even_for_warm_shapes(self):
        # The public API rejects BF16 with return_lse. Exercise this launch guard directly.
        recv = torch.empty(16, 4, 16, 516, dtype=torch.bfloat16, device="meta")
        local = torch.empty(16, 4, 512, dtype=torch.bfloat16, device="meta")
        lse = torch.empty(16, 4, 1, device="meta")
        output = torch.empty(16, 4, 513, dtype=torch.bfloat16, device="meta")
        for self.device in (AscendDeviceType.A3, AscendDeviceType.A5):
            with self.subTest(device=self.device):
                self.launches.clear()
                dcp_a2a.begin_a3_static_warmup({(4, 16, 512, 16)})
                try:
                    dcp_a2a._launch_fused_dcp_lse_combine(
                        recv, output, 512, 1, True, local, lse, 48, dcp_a2a._launch_kernel
                    )
                finally:
                    dcp_a2a.end_a3_static_warmup()
                self.assertEqual([item[0] for item in self.launches], [dcp_a2a._fused_dcp_lse_combine_kernel])

    def test_a3_warmup_accumulates_only_launched_signatures(self):
        static = dcp_a2a._fused_dcp_lse_combine_rank_tiled_static_kernel
        fallback = dcp_a2a._fused_dcp_lse_combine_head_scatter_kernel
        self.combine(16, 16, fallback)
        for ranks, tokens in ((16, 16), (16, 32), (8, 16), (8, 4), (16, 4), (16, 13), (16, 191), (16, 2)):
            with self.subTest(ranks=ranks, tokens=tokens):
                expected = fallback if tokens == 2 else static
                for masked in (False, True):
                    if masked:
                        self.combine(ranks, tokens, fallback, masked=True)
                    dcp_a2a.begin_a3_static_warmup({(4, tokens, 512, ranks), (4, 64, 512, 16)})
                    try:
                        self.combine(ranks, tokens, expected, masked=masked)
                    finally:
                        dcp_a2a.end_a3_static_warmup()
                    self.combine(ranks, tokens, expected, masked=masked)
        self.combine(16, 16, static)
        self.combine(16, 64, fallback)

    def test_head_scatter_preserves_local_strides(self):
        for tokens, heads, width, ranks, layout in (
            (5, 1, 512, 8, "contiguous"),
            (41, 7, 128, 3, "contiguous"),
            (20, 8, 64, 4, "absent"),
            (41, 12, 512, 8, "head_major"),
        ):
            with self.subTest(tokens=tokens, heads=heads, layout=layout):
                recv = torch.empty(ranks, heads, tokens, width + 4, dtype=torch.bfloat16, device="npu:0")
                local = lse = None
                if layout != "absent":
                    strides = (width, tokens * width, 1) if layout == "head_major" else (heads * width, width, 1)
                    local = torch.empty_strided((tokens, heads, width), strides, dtype=recv.dtype, device=recv.device)
                    lse = torch.empty(tokens, heads, 1, device=recv.device)
                self.launches.clear()
                output = dcp_a2a.fused_dcp_lse_combine(recv, width, 1, local_output=local, local_lse=lse)
                self.assertEqual(output.shape, (tokens, heads, width))
                ((kernel, grid, _),) = self.launches
                self.assertIs(kernel, dcp_a2a._fused_dcp_lse_combine_head_scatter_kernel)
                self.assertEqual(grid, (min(tokens * heads, 48),))
                self.assertEqual(self.launch_args[4:7], local.stride() if local is not None else (0, 0, 0))

    def test_scalar_modes_preserve_output_layout(self):
        tokens, heads = 41, 8
        for dtype, axis, width, return_lse, stride in (
            (torch.float32, 1, 256, False, 1),
            (torch.float16, 1, 256, False, 1),
            (torch.bfloat16, 0, 256, False, 1),
            (torch.bfloat16, 1, 513, False, 1),
            (torch.bfloat16, 1, 256, False, 2),
            (torch.float32, 1, 256, True, 1),
        ):
            with self.subTest(dtype=dtype, axis=axis, width=width, return_lse=return_lse, stride=stride):
                packed = width + (1 if dtype == torch.float32 else 4)
                shape = (2, heads, tokens, packed) if axis else (2, tokens, heads, packed)
                recv = torch.empty(shape, dtype=dtype, device="npu:0")
                local = torch.empty_strided(
                    (tokens, heads, width),
                    (heads * width * stride, width * stride, stride),
                    dtype=dtype,
                    device=recv.device,
                )
                lse = torch.empty(tokens, heads, 1, device=recv.device)
                self.launches.clear()
                result = dcp_a2a.fused_dcp_lse_combine(recv, width, axis, return_lse, local, lse)
                self.assertEqual(result.shape, (tokens, heads, width + int(return_lse)))
                self.assertEqual(result.dtype, dtype)
                self.assertEqual([item[0] for item in self.launches], [dcp_a2a._fused_dcp_lse_combine_kernel])

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mocked CPU routing and multi-rank checks for the A5 MXFP8 wrapper."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import torch
import torch_npu

from vllm_ascend.ascend_config import QuantizedAllReduceConfig
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.device_communicators import mxfp8_all_reduce as mx
from vllm_ascend.distributed.device_communicators import npu_communicator as comm_module


def _make(world_size=2, min_numel=1, device_type=AscendDeviceType.A5, quantize=None, dequantize=None):
    with (
        patch.object(mx, "get_ascend_device_type", return_value=device_type),
        patch.object(mx.dist, "get_world_size", return_value=world_size),
        patch.object(torch_npu, "npu_dynamic_mx_quant", quantize or MagicMock(), create=True),
        patch.object(torch_npu, "npu_anti_mx_quant", dequantize or MagicMock(), create=True),
    ):
        return mx.Mxfp8AllReduce(MagicMock(), min_numel=min_numel, group_name="tp:0")


def _decode(values, scales):
    rows, hidden = values.shape
    mantissas = values.float().reshape(rows, hidden // 32, 32)
    powers = torch.exp2(scales.float().reshape(rows, hidden // 32, 1) - 127)
    return (mantissas * powers).reshape(rows, hidden)


class TestMxfp8AllReduce(unittest.TestCase):
    def test_requires_a5_and_available_operators(self):
        for device in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType._310P):
            with self.subTest(device=device), self.assertRaisesRegex(RuntimeError, "requires Atlas A5"):
                _make(device_type=device)
        with (
            patch.object(mx, "get_ascend_device_type", return_value=AscendDeviceType.A5),
            patch.object(mx.dist, "get_world_size", return_value=2),
            patch.object(torch_npu, "npu_dynamic_mx_quant", None, create=True),
            patch.object(torch_npu, "npu_anti_mx_quant", None, create=True),
            self.assertRaisesRegex(RuntimeError, "requires npu_dynamic_mx_quant and npu_anti_mx_quant"),
        ):
            mx.Mxfp8AllReduce(MagicMock(), min_numel=1)

    def test_requires_public_anti_quant_entry_even_when_raw_op_is_registered(self):
        registered_op = MagicMock()
        with (
            patch.object(mx, "get_ascend_device_type", return_value=AscendDeviceType.A5),
            patch.object(mx.dist, "get_world_size", return_value=2),
            patch.object(torch_npu, "npu_dynamic_mx_quant", MagicMock(), create=True),
            patch.object(torch_npu, "npu_anti_mx_quant", None, create=True),
            patch.object(torch.ops.npu, "npu_anti_mx_quant", registered_op, create=True),
            self.assertRaisesRegex(RuntimeError, "requires npu_dynamic_mx_quant and npu_anti_mx_quant"),
        ):
            mx.Mxfp8AllReduce(MagicMock(), min_numel=1)

    def test_fallbacks_use_only_ordinary_all_reduce(self):
        cases = (
            (2, 513, torch.ones(4, 128, dtype=torch.bfloat16), "below_threshold"),
            (2, 1, torch.ones(4, 128, dtype=torch.float16), "dtype"),
            (2, 1, torch.ones(512, dtype=torch.bfloat16), "degenerate_shape"),
            (2, 1, torch.ones(16, 32, dtype=torch.bfloat16), "degenerate_shape"),
            (2, 1, torch.ones(4, 96, dtype=torch.bfloat16), "hidden_alignment"),
            (2, 1, torch.ones(3, 128, dtype=torch.bfloat16), "row_sharding"),
            (2, 1, torch.empty(0, 128, dtype=torch.bfloat16), "below_threshold"),
            (16, 1, torch.ones(16, 128, dtype=torch.bfloat16), "unsupported_group"),
        )
        for size, min_numel, source, reason in cases:
            with self.subTest(size=size, shape=tuple(source.shape), reason=reason):
                wrapper = _make(world_size=size, min_numel=min_numel)
                self.assertEqual(wrapper._skip_reason(source), reason)
                with (
                    patch.object(mx.dist, "all_reduce") as plain,
                    patch.object(mx.dist, "all_to_all_single") as exchange,
                    patch.object(mx.dist, "all_gather_into_tensor") as gather,
                ):
                    result = wrapper.all_reduce(source)
                self.assertIsNot(result, source)
                if source.numel():
                    self.assertNotEqual(result.data_ptr(), source.data_ptr())
                torch.testing.assert_close(result, source)
                plain.assert_called_once_with(result, group=wrapper.group)
                exchange.assert_not_called()
                gather.assert_not_called()
                wrapper.quantize_op.assert_not_called()

    def test_threshold_boundary_and_non_contiguous_layout(self):
        wrapper = _make(min_numel=512)
        source = torch.ones(128, 4, dtype=torch.bfloat16).t()
        self.assertFalse(source.is_contiguous())
        self.assertIsNone(wrapper._skip_reason(source))

    def test_incompatible_quantization_result_fails_before_payload_exchange(self):
        source = torch.ones(4, 128, dtype=torch.bfloat16)
        quantize = MagicMock(return_value=(source, torch.zeros(4, 2, 2, dtype=torch.uint8)))
        wrapper = _make(quantize=quantize)
        with (
            patch.object(mx.dist, "all_to_all_single") as exchange,
            self.assertRaisesRegex(RuntimeError, "Unexpected MXFP8 quantization"),
        ):
            wrapper.all_reduce(source)
        exchange.assert_not_called()

    def test_distinct_rank_scales_and_out_of_place_result_on_tp2_tp4_tp8(self):
        for size in (2, 4, 8):
            with self.subTest(world_size=size):
                self._run_ranks(size)

    def _run_ranks(self, size):
        rows, hidden = 2 * size, 128
        raw_values = [torch.full((rows, hidden), 0x38 + rank, dtype=torch.uint8) for rank in range(size)]
        scale_indices = torch.arange(rows * hidden // 32).reshape(rows, hidden // 64, 2)
        raw_scales = [((scale_indices + rank) % 7 + 124).to(torch.uint8) for rank in range(size)]
        decoded = [_decode(values.view(torch.float8_e4m3fn), scales) for values, scales in zip(raw_values, raw_scales)]
        expected = torch.stack(decoded).sum(0).to(torch.bfloat16).reshape(2, size, hidden)
        state = threading.local()
        exchange_slots: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * size
        gather_slots: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * size

        def complete_exchange():
            # The barrier action runs after every rank has filled its slot.
            slots = cast(list[tuple[torch.Tensor, torch.Tensor]], exchange_slots)
            sends = [send.clone() for _, send in slots]
            for owner, (received, _) in enumerate(slots):
                received.copy_(torch.cat([send.chunk(size, dim=0)[owner] for send in sends]))

        def complete_gather():
            slots = cast(list[tuple[torch.Tensor, torch.Tensor]], gather_slots)
            result = torch.cat([partial.clone() for _, partial in slots])
            for output, _ in slots:
                output.copy_(result)

        exchange_barrier = threading.Barrier(size, action=complete_exchange, timeout=20)
        gather_barrier = threading.Barrier(size, action=complete_gather, timeout=20)

        def quantize(source, **kwargs):
            self.assertEqual(source.dtype, torch.bfloat16)
            self.assertEqual(tuple(source.shape), (rows, hidden))
            self.assertEqual(kwargs["dst_type"], torch.float8_e4m3fn)
            self.assertEqual(kwargs["block_size"], 32)
            self.assertEqual(kwargs.get("scale_alg"), 1)
            return raw_values[state.rank].view(torch.float8_e4m3fn), raw_scales[state.rank]

        def dequantize(values, scales, **kwargs):
            self.assertEqual(kwargs["dst_type"], 15)
            self.assertEqual(kwargs["src_type"], 292)
            return _decode(values, scales).to(torch.bfloat16)

        wrappers = [_make(world_size=size, quantize=quantize, dequantize=dequantize) for _ in range(size)]

        def exchange(received, send, group=None):
            self.assertIs(group, wrappers[state.rank].group)
            self.assertEqual(send.dtype, torch.uint8)
            exchange_slots[state.rank] = (received, send)
            exchange_barrier.wait()

        def gather(output, partial, group=None):
            self.assertIs(group, wrappers[state.rank].group)
            self.assertEqual(partial.dtype, torch.bfloat16)
            gather_slots[state.rank] = (output, partial)
            gather_barrier.wait()

        def worker(rank):
            state.rank = rank
            source = decoded[rank].to(torch.bfloat16).reshape(2, size, hidden)
            original = source.clone()
            output = wrappers[rank].all_reduce(source)
            self.assertIsNot(output, source)
            torch.testing.assert_close(source, original, rtol=0, atol=0)
            torch.testing.assert_close(output, expected, rtol=2**-7, atol=1e-6)

        with (
            patch.object(mx.dist, "all_reduce", side_effect=AssertionError("Unexpected ordinary all-reduce")),
            patch.object(mx.dist, "all_to_all_single", side_effect=exchange),
            patch.object(mx.dist, "all_gather_into_tensor", side_effect=gather),
            ThreadPoolExecutor(max_workers=size) as pool,
        ):
            list(pool.map(worker, range(size)))


class TestNPUCommunicatorAllReduce(unittest.TestCase):
    def _make_communicator(self, group_name, enabled=True, quantized_config=None):
        def initialize(comm, cpu_group, device, device_group, unique_name, **kwargs):
            comm.device_group = device_group
            comm.unique_name = unique_name
            comm.world_size = 4

        config = SimpleNamespace(
            enable_tp_gather_reduce=enabled,
            quantized_all_reduce_config=quantized_config or SimpleNamespace(enable=False),
        )
        with (
            patch.object(comm_module.DeviceCommunicatorBase, "__init__", initialize),
            patch.object(comm_module, "get_ascend_config", return_value=config),
            patch.object(comm_module.dist, "get_world_size", return_value=4),
            patch.object(torch.npu, "current_device", return_value=0, create=True),
        ):
            return comm_module.NPUCommunicator(MagicMock(), device_group=MagicMock(), unique_name=group_name)

    def test_tp_gather_reduce_accumulates_before_rounding(self):
        comm = self._make_communicator("tp:1")
        source = torch.arange(30, dtype=torch.bfloat16).view(5, 6)[:, ::2]
        original = source.clone()
        sizes = []

        def gather(output, block, group):
            self.assertIs(group, comm.device_group)
            self.assertTrue(block.is_contiguous())
            sizes.append(block.shape[0])
            contributions = [block, torch.full_like(block, 8192), torch.ones_like(block), torch.full_like(block, -8192)]
            output.copy_(torch.cat(contributions))

        with (
            patch.object(comm_module, "_TP_GATHER_MAX_ELEMENTS", 24),
            patch.object(comm_module.dist, "all_gather_into_tensor", side_effect=gather),
        ):
            result = comm.all_reduce(source)
        self.assertEqual(sizes, [2, 2, 1])
        torch.testing.assert_close(result, original + 1, rtol=0, atol=0)
        torch.testing.assert_close(source, original)
        self.assertNotEqual(result.data_ptr(), source.data_ptr())

    def test_tp_gather_reduce_keeps_native_fallback(self):
        for group, enabled, shape, dtype in (
            ("tp:0", False, (3, 7), torch.bfloat16),
            ("etp:0", True, (3, 7), torch.bfloat16),
            ("tp:0", True, (3, 7), torch.float32),
            ("tp:0", True, (3, 0), torch.bfloat16),
            ("tp:0", True, (7,), torch.bfloat16),
        ):
            with self.subTest(group=group, enabled=enabled, shape=shape, dtype=dtype):
                comm = self._make_communicator(group, enabled)
                source = torch.ones(shape, dtype=dtype)
                with patch.object(comm_module.dist, "all_reduce", side_effect=lambda tensor, group: tensor.mul_(4)):
                    result = comm.all_reduce(source)
                torch.testing.assert_close(result, torch.full_like(source, 4))
                torch.testing.assert_close(source, torch.ones_like(source))

    def test_plain_all_reduce_preserves_input(self):
        comm = comm_module.NPUCommunicator.__new__(comm_module.NPUCommunicator)
        comm._tp_gather_reduce = False
        comm.world_size = 2
        comm.quantized_ar = None
        comm.device_group = MagicMock()
        source = torch.ones(4, 128)

        def reduce_in_place(tensor, group):
            self.assertIs(group, comm.device_group)
            tensor.mul_(2)

        with patch.object(torch.distributed, "all_reduce", side_effect=reduce_in_place):
            result = comm.all_reduce(source)

        torch.testing.assert_close(source, torch.ones_like(source))
        torch.testing.assert_close(result, torch.full_like(source, 2))

    def test_single_rank_all_reduce_bypasses_clone(self):
        comm = comm_module.NPUCommunicator.__new__(comm_module.NPUCommunicator)
        comm.world_size = 1
        comm.quantized_ar = None
        comm.device_group = MagicMock()
        source = torch.ones(4, 128)

        with patch.object(torch.distributed, "all_reduce") as mock_ar:
            result = comm.all_reduce(source)

        self.assertIs(result, source)
        mock_ar.assert_not_called()

    def test_int8_and_mxfp8_select_separate_backends(self):
        cases: tuple[tuple[bool, dict[str, Any], str], ...] = (
            (False, {}, "int8"),
            (True, {}, "mxfp8"),
            (False, {"quant_dtype": "int8"}, "int8"),
            (True, {"quant_dtype": "int8"}, "int8"),
            (True, {"quant_dtype": "mxfp8"}, "mxfp8"),
        )
        for is_a5, options, dtype in cases:
            with (
                self.subTest(is_a5=is_a5, options=options),
                patch("vllm_ascend.ascend_config.is_950", return_value=is_a5),
            ):
                config = QuantizedAllReduceConfig(enable=True, min_numel=512, **options)
                wrapper = SimpleNamespace(
                    supported=True,
                    min_numel=512,
                    max_q=63,
                    all_reduce=MagicMock(),
                )
                with (
                    patch.object(comm_module, "QuantizedAllReduce", return_value=wrapper) as int8,
                    patch.object(comm_module, "Mxfp8AllReduce", return_value=wrapper) as mxfp8,
                ):
                    comm = self._make_communicator("tp:0", enabled=False, quantized_config=config)
                    source = torch.ones(4, 128, dtype=torch.bfloat16)
                    comm.all_reduce(source)
                selected, other = (int8, mxfp8) if dtype == "int8" else (mxfp8, int8)
                selected.assert_called_once_with(comm.device_group, min_numel=512, group_name="tp:0")
                other.assert_not_called()
                wrapper.all_reduce.assert_called_once_with(source)


if __name__ == "__main__":
    unittest.main()

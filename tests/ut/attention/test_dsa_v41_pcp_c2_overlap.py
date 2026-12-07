# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU integration checks for the actual PCP C2 entry and compressor wrapper."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention.context_parallel import dsa_v41_cp as cp
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.ops.triton.compressor import compressor_triton


class _Streams:
    def __init__(self, trace):
        self.trace = trace
        self.main = SimpleNamespace(wait_stream=lambda other: trace.append("join"))
        self.pool = SimpleNamespace(wait_stream=lambda other: trace.append("fork"))
        self.current = self.main

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, selected):
        previous = self.current
        self.current = selected
        try:
            yield
        finally:
            self.current = previous


class TestPCPC2Entry(unittest.TestCase):
    def _run_case(self, *, enabled, rows=3, inactive=False):
        trace = []
        streams = _Streams(trace)
        width = 8
        hidden = torch.arange(rows * width, dtype=torch.float32).reshape(rows, width)
        indices = torch.tensor([0, 2, 10], dtype=torch.int64)
        c2 = SimpleNamespace(
            send_token_indices=indices,
            send_valid_mask=torch.tensor([not inactive, not inactive, False]),
            prev_token_row_indices=torch.tensor([-1], dtype=torch.int64),
            ring_source_row_indices=torch.tensor([0], dtype=torch.int64),
            ring_request_indices=torch.tensor([0], dtype=torch.int64),
            ring_token_offsets=torch.tensor([0], dtype=torch.int64),
        )
        local_state = SimpleNamespace(
            c2_ring_metadata=torch.zeros(5, 1, dtype=torch.int32), c2_metadata_group_id=11, max_query_len=rows,
        )
        global_state = SimpleNamespace(
            c2_ring_metadata=torch.zeros(5, 1, dtype=torch.int32), c2_metadata_group_id=21,
        )
        local = SimpleNamespace(swa=SimpleNamespace(c2_metadata=c2), compressor=SimpleNamespace(state=local_state))
        global_meta = SimpleNamespace(compressor=SimpleNamespace(state=global_state))
        latent = torch.full((rows, width), 7, dtype=torch.bfloat16)
        compressor = SimpleNamespace(
            width=width,
            wkv=lambda value: value,
            wgate=lambda value: value * 0.5,
            _pcp_c2_pool_stream=streams.pool,
            _ring_pooled=torch.zeros(rows, width, dtype=torch.bfloat16),
            state_cache=SimpleNamespace(kv_cache=torch.zeros(2, 32, 1, 2 * width)),
        )
        sends, gathered_results = [], []

        def gather(send, dim):
            self.assertEqual(dim, 0)
            self.assertIs(streams.current, streams.main)
            trace.append("gather")
            sends.append(send.clone())
            result = send.repeat(4, 1)
            gathered_results.append(result)
            return result

        def pool(kv, scores, state, *, prev_rows, prev_row_indices, pool_phase=0):
            self.assertIs(state, local_state)
            self.assertIs(prev_row_indices, c2.prev_token_row_indices)
            self.assertEqual(kv.dtype, torch.float32)
            self.assertEqual(scores.dtype, torch.float32)
            trace.append(f"pool{pool_phase}")
            self.assertIs(streams.current, streams.pool if pool_phase == 1 else streams.main)
            if pool_phase != 1:
                self.assertIs(prev_rows, gathered_results[-1])
            return latent

        def write(gathered, ring, controls, source, requests, offsets):
            trace.append("ring")
            self.assertIs(gathered, gathered_results[-1])
            self.assertEqual(gathered.dtype, torch.float32)
            self.assertEqual(ring.dtype, torch.float32)
            self.assertIs(controls, global_state.c2_ring_metadata)
            self.assertIs(source, c2.ring_source_row_indices)
            self.assertIs(requests, c2.ring_request_indices)
            self.assertIs(offsets, c2.ring_token_offsets)

        compressor.pool_projected = Mock(side_effect=pool)
        group = SimpleNamespace(all_gather=Mock(side_effect=gather))
        impl = object.__new__(cp.AscendDSAV41PCPImpl)
        impl._experimental_c2_overlap = enabled
        with (
            patch.object(cp, "get_pcp_group", return_value=group),
            patch.object(
                cp, "wait_for_device_metadata", side_effect=lambda stage, group_id: trace.append(f"meta{group_id}")
            ),
            patch.object(compressor_triton, "write_pcp_ring_rows", side_effect=write) as writer,
            patch.object(torch, "npu", streams, create=True),
            patch.object(torch.Tensor, "record_stream", lambda tensor, stream: None),
        ):
            result = impl._compress_local_c2(SimpleNamespace(compressor=compressor), hidden, local, global_meta)
        writer.assert_called_once()
        group.all_gather.assert_called_once()
        return SimpleNamespace(result=result, latent=latent, trace=trace, sends=sends, pool=compressor.pool_projected)

    def test_enabled_entry_waits_metadata_before_fork_and_writes_ring_last(self):
        case = self._run_case(enabled=True)
        self.assertIs(case.result, case.latent)
        self.assertEqual(case.trace, ["meta11", "fork", "pool1", "gather", "join", "pool2", "meta21", "ring"])
        hidden = torch.arange(24, dtype=torch.float32).reshape(3, 8)
        expected = torch.zeros(3, 16)
        expected[:2] = torch.cat((hidden, hidden * 0.5), dim=-1)[[0, 2]]
        torch.testing.assert_close(case.sends[0], expected, rtol=0, atol=0)

    def test_disabled_entry_retains_one_pool_and_original_collective_order(self):
        case = self._run_case(enabled=False)
        self.assertEqual(case.trace, ["gather", "meta11", "pool0", "meta21", "ring"])
        case.pool.assert_called_once()

    def test_empty_rank_still_gathers_and_updates_global_ring(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                case = self._run_case(enabled=enabled, rows=0)
                self.assertEqual(case.result.shape, (0, 8))
                self.assertEqual(case.result.dtype, torch.bfloat16)
                self.assertEqual(case.trace, ["gather", "meta21", "ring"])
                self.assertEqual(torch.count_nonzero(case.sends[0]).item(), 0)
                case.pool.assert_not_called()

    def test_nonempty_physical_padding_keeps_fixed_schedule_and_zero_send(self):
        case = self._run_case(enabled=True, inactive=True)
        self.assertEqual(torch.count_nonzero(case.sends[0]).item(), 0)
        self.assertEqual(case.pool.call_count, 2)


class TestProjectedC2Wrapper(unittest.TestCase):
    def test_split_reuses_output_and_normalizes_only_after_second_phase(self):
        kv = torch.zeros(2, 8)
        output = torch.empty_like(kv, dtype=torch.bfloat16)
        controls = torch.zeros(5, 1, dtype=torch.int32)
        metadata = SimpleNamespace(c2_ring_metadata=controls, max_query_len=10)
        norm = Mock(side_effect=lambda value: value + 1)
        compressor = SimpleNamespace(
            state_cache=SimpleNamespace(kv_cache=torch.empty(2, 32, 1, 16)),
            _ring_pooled=output, _ring_num_cores=1, norm=norm,
        )
        previous, indices = torch.zeros(1, 16), torch.tensor([-1], dtype=torch.int64)
        pointers = []

        def launch(k, scores, ring, controls_arg, out, **kwargs):
            self.assertIs(controls_arg, controls)
            self.assertEqual(kwargs["max_query_len"], 2)
            pointers.append(out.data_ptr())
            out.fill_(kwargs["pool_phase"])
            return out

        with patch.object(compressor_triton, "compressor_from_projected", side_effect=launch):
            first = DeepseekV41Compressor.pool_projected(
                compressor, kv, kv, metadata, prev_rows=previous, prev_row_indices=indices, pool_phase=1,
            )
            norm.assert_not_called()
            self.assertEqual(first.data_ptr(), output.data_ptr())
            second = DeepseekV41Compressor.pool_projected(
                compressor, kv, kv, metadata, prev_rows=previous, prev_row_indices=indices, pool_phase=2,
            )
        norm.assert_called_once()
        self.assertEqual(pointers, [output.data_ptr(), output.data_ptr()])
        torch.testing.assert_close(second, torch.full_like(second, 3), rtol=0, atol=0)
        self.assertEqual(metadata.max_query_len, 10)

    def test_prepared_stream_is_bound_before_capture(self):
        compressor = SimpleNamespace()
        stream = object()
        with (
            patch.object(compressor_triton, "_cube_core_num", return_value=8),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
        ):
            DeepseekV41Compressor.prepare_ring_compressor(compressor, 16, "cpu", pool_stream=stream)
        self.assertIs(compressor._pcp_c2_pool_stream, stream)
        self.assertEqual(compressor._ring_num_cores, 8)

    def test_stream_preparation_inside_capture_is_rejected(self):
        with (
            patch.object(compressor_triton, "_cube_core_num", return_value=8),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=True),
            self.assertRaisesRegex(RuntimeError, "before graph capture"),
        ):
            DeepseekV41Compressor.prepare_ring_compressor(SimpleNamespace(), 16, "cpu", pool_stream=object())

    def test_invalid_phase_and_missing_gather_controls_fail_before_launch(self):
        kv = torch.zeros(2, 8)
        output = torch.full_like(kv, 17, dtype=torch.bfloat16)
        state = torch.zeros(2, 32, 16)
        metadata = torch.zeros(5, 1, dtype=torch.int32)
        for phase, message in ((3, "pool_phase"), (1, "gathered-row controls")):
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, message):
                compressor_triton.compressor_from_projected(
                    kv, kv, state, metadata, output, max_query_len=2, num_cores=1,
                    prev_rows=None, prev_row_indices=None, pool_phase=phase,
                )
        torch.testing.assert_close(output, torch.full_like(output, 17), rtol=0, atol=0)

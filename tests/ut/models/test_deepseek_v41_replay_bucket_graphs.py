# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real ACL-graph coverage for the shared replay buffers.

The ordinary unit tests only check buffer addresses, gathers and padding
clearing. This case captures actual NPU graphs for several buckets, alternates
them with fresh deterministic data and compares every replay with an eager
reference; it also runs an inner replay graph from an outer graph's break.
All graphs are captured before any replay, as at engine startup. It runs only
where a real NPU is available.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor

from vllm_ascend.models.deepseek_v41 import decoder_replay_aclgraph as acl_mod

pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires real NPU ACL graph capture")

SIZES = [128, 256, 512]
HC, HIDDEN = 2, 4


def _run_layers(hidden_states, pre_mix, positions, input_ids):
    # Elementwise per row, so padding rows cannot change the kept rows.
    positions_f = positions.to(hidden_states.dtype).view(-1, 1, 1)
    ids_f = input_ids.to(pre_mix.dtype).view(-1, 1)
    return hidden_states * 2.0 + positions_f, pre_mix + ids_f


def _manager(vllm_config, device):
    layers = SimpleNamespace(run_layers=_run_layers)
    return acl_mod.DecoderReplayAclGraphManager(vllm_config, device, layers, SIZES, ids_dtype=torch.int32)


class _ForwardContext:
    def __init__(self):
        self.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
        self.batch_descriptor = None


@contextlib.contextmanager
def _graph_capture(device, stream=None):
    # NPU graphs have to be captured on a non-default stream.
    torch.npu.synchronize()
    previous = torch.npu.current_stream()
    stream = stream or torch.npu.Stream(device=device)
    torch.npu.set_stream(stream)
    try:
        yield SimpleNamespace(stream=stream)
    finally:
        torch.npu.synchronize()
        torch.npu.set_stream(previous)


def _config():
    hf = SimpleNamespace(hc_mult=HC, hidden_size=HIDDEN)
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf, dtype=torch.float32),
        compilation_config=SimpleNamespace(),
        use_cumem_cudagraph_pool=False,
    )


def _inputs(device, total, step):
    hidden = torch.arange(total * HC * HIDDEN, dtype=torch.float32, device=device)
    hidden = hidden.reshape(total, HC, HIDDEN) / 1000.0 * (step + 1)
    pre_mix = torch.arange(total * HC, dtype=torch.float32, device=device).reshape(total, HC) / 100.0 + step
    positions = torch.arange(total, dtype=torch.int64, device=device) + step
    input_ids = (torch.arange(total, dtype=torch.int32, device=device) + step) % 97
    return hidden, pre_mix, positions, input_ids


def _mock_breakable(monkeypatch, forward_context):
    import vllm.compilation.breakable_cudagraph as breakable_mod
    import vllm.distributed.parallel_state as parallel_state

    import vllm_ascend.compilation.breakable_aclgraph as acl_breakable

    monkeypatch.setattr(breakable_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(breakable_mod, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(acl_breakable, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(
        acl_breakable,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False)),
    )
    monkeypatch.setattr(parallel_state, "graph_capture", _graph_capture)


def test_bucket_graphs_on_real_npu(monkeypatch):
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )

    from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
    from vllm_ascend.worker.v2.utils import torch_cuda_wrapper

    device = torch.device("npu")
    forward_context = _ForwardContext()
    _mock_breakable(monkeypatch, forward_context)

    with torch_cuda_wrapper():
        buckets = _manager(_config(), device)
        inner = _manager(_config(), device)
        holder = {"run": None}
        break_outputs = {}

        @eager_break_during_capture
        def break_call(hidden_states, pre_mix, positions, input_ids):
            run = holder["run"]
            if run is None:
                outputs = _run_layers(hidden_states, pre_mix, positions, input_ids)
            else:
                rows = torch.arange(hidden_states.shape[0], dtype=torch.int64, device=hidden_states.device)
                bucket = acl_mod.replay_bucket(SIZES, hidden_states.shape[0])
                forward_context.batch_descriptor = BatchDescriptor(num_tokens=bucket)
                outputs = run(rows, hidden_states, pre_mix, positions, input_ids, bucket=bucket)
            if "buffers" not in break_outputs:
                break_outputs["buffers"] = [torch.empty_like(out) for out in outputs]
            return tuple(buf[: out.shape[0]].copy_(out) for buf, out in zip(break_outputs["buffers"], outputs))

        def outer_layers(hidden_states, pre_mix, positions, input_ids):
            return break_call(hidden_states * 1.5, pre_mix + 1.0, positions, input_ids)

        def prepare(bucket):
            forward_context.batch_descriptor = BatchDescriptor(num_tokens=bucket)
            return contextlib.nullcontext()

        # Capture phase: every graph is captured before any replay.
        buckets.capture(prepare)
        outer = BreakableACLGraphWrapper(outer_layers, _config())
        forward_context.batch_descriptor = BatchDescriptor(num_tokens=512)
        outer_hidden = torch.empty(512, HC, HIDDEN, dtype=torch.float32, device=device)
        outer_pre_mix = torch.empty(512, HC, dtype=torch.float32, device=device)
        outer_positions = torch.empty(512, dtype=torch.int64, device=device)
        outer_input_ids = torch.empty(512, dtype=torch.int32, device=device)

        def load(step):
            hidden, pre_mix, positions, input_ids = _inputs(device, 512, step)
            outer_hidden.copy_(hidden)
            outer_pre_mix.copy_(pre_mix)
            outer_positions.copy_(positions)
            outer_input_ids.copy_(input_ids)
            return hidden, pre_mix, positions, input_ids

        load(0)
        with _graph_capture(device):
            outer(outer_hidden, outer_pre_mix, outer_positions, outer_input_ids)
        torch.npu.synchronize()

        inner.capture(prepare)
        holder["run"] = inner.run

        # Replay phase: 512 -> 128 -> 256 -> 128 -> 512, fresh data each step.
        for step, num_rows in enumerate((512, 100, 256, 64, 400)):
            bucket = acl_mod.replay_bucket(SIZES, num_rows)
            hidden, pre_mix, positions, input_ids = _inputs(device, 512, step)
            rows = (torch.arange(num_rows, dtype=torch.int64, device=device) * 7 + step) % 512
            forward_context.batch_descriptor = BatchDescriptor(num_tokens=bucket)

            out_hidden, out_pre_mix = buckets.run(rows, hidden, pre_mix, positions, input_ids, bucket=bucket)

            torch.npu.synchronize()
            torch.testing.assert_close(
                out_hidden,
                hidden[rows] * 2.0 + positions[rows].to(torch.float32).view(-1, 1, 1),
            )
            torch.testing.assert_close(
                out_pre_mix,
                pre_mix[rows] + input_ids[rows].to(torch.float32).view(-1, 1),
            )

        # Nested replay: outer graph segment -> break callback -> inner graph.
        for step in (1, 2):
            hidden, pre_mix, positions, input_ids = load(step)
            forward_context.batch_descriptor = BatchDescriptor(num_tokens=512)
            out_hidden, out_pre_mix = outer(outer_hidden, outer_pre_mix, outer_positions, outer_input_ids)
            torch.npu.synchronize()
            scaled_hidden = hidden * 1.5
            scaled_pre_mix = pre_mix + 1.0
            torch.testing.assert_close(
                out_hidden,
                scaled_hidden * 2.0 + positions.to(torch.float32).view(-1, 1, 1),
            )
            torch.testing.assert_close(out_pre_mix, scaled_pre_mix + input_ids.to(torch.float32).view(-1, 1))

        outer.clear_graphs()
        inner.breakable.clear_graphs()
        buckets.breakable.clear_graphs()
        torch.npu.synchronize()
        BreakableCUDAGraphCapture._tls.active = None

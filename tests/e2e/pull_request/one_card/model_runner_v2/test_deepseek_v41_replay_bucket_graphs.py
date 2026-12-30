# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real ACL-graph coverage for the shared replay buffers.

The ordinary unit tests only check buffer addresses and gathers. This case uses
the real breakable replay layers and graph manager on an NPU: one 2048-row outer
graph breaks out to inner graphs of 128/256/512/128 rows, the segment after the
break consumes the fixed break buffers, and every replay is compared with an
eager reference. All graphs are captured before any replay, as at engine
startup. It runs only where a real NPU is available.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.forward_context import BatchDescriptor

from vllm_ascend.models.deepseek_v41 import decoder_replay_aclgraph as acl_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers

pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires real NPU ACL graph capture")

SIZES = [128, 256, 512]
HC, HIDDEN = 2, 4
OUTER_ROWS = 2048


def _run_layers(hidden_states, pre_mix, positions, input_ids):
    # Elementwise per row, so padding rows cannot change the kept rows.
    positions_f = positions.to(hidden_states.dtype).view(-1, 1, 1)
    ids_f = input_ids.to(pre_mix.dtype).view(-1, 1)
    return hidden_states * 2.0 + positions_f, pre_mix + ids_f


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
        model_config=SimpleNamespace(hf_config=hf, dtype=torch.float32, max_model_len=8192),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            use_breakable_cudagraph=True,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        use_cumem_cudagraph_pool=False,
    )


def _inputs(device, total, step):
    hidden = torch.arange(total * HC * HIDDEN, dtype=torch.float32, device=device)
    hidden = hidden.reshape(total, HC, HIDDEN) / 1000.0 * (step + 1)
    pre_mix = torch.arange(total * HC, dtype=torch.float32, device=device).reshape(total, HC) / 100.0 + step
    positions = torch.arange(total, dtype=torch.int64, device=device) + step
    input_ids = (torch.arange(total, dtype=torch.int32, device=device) + step) % 97
    return hidden, pre_mix, positions, input_ids


def _wrap_cuda_to_npu(monkeypatch):
    # The runner enters torch_cuda_wrapper() for the whole process; a shared
    # test process must restore the patched torch.cuda globals afterwards.
    import vllm.compilation.breakable_cudagraph as breakable_mod

    from vllm_ascend.compilation.updatable_graph import UpdatableGraph
    from vllm_ascend.utils import weak_ref_tensor, weak_ref_tensors
    from vllm_ascend.worker.v2.utils import torch_npu_graph_wrapper

    for name in (
        "Event",
        "Stream",
        "stream",
        "default_stream",
        "current_stream",
        "graph_pool_handle",
        "synchronize",
        "set_stream",
        "current_device",
        "mem_get_info",
        "is_current_stream_capturing",
    ):
        monkeypatch.setattr(torch.cuda, name, getattr(torch.npu, name))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", UpdatableGraph)
    monkeypatch.setattr(torch.cuda, "graph", torch_npu_graph_wrapper)
    monkeypatch.setattr(breakable_mod, "weak_ref_tensor", weak_ref_tensor)
    monkeypatch.setattr(breakable_mod, "weak_ref_tensors", weak_ref_tensors)


def _mock_breakable(monkeypatch, forward_context):
    import vllm.compilation.breakable_cudagraph as breakable_mod
    import vllm.v1.worker.gpu.cudagraph_utils as cudagraph_utils

    import vllm_ascend.compilation.breakable_aclgraph as acl_breakable
    import vllm_ascend.models.deepseek_v41.decoder_replay_layers as replay_mod
    import vllm_ascend.worker.v2.aclgraph_utils as aclgraph_utils

    monkeypatch.setattr(breakable_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(breakable_mod, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(acl_breakable, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(replay_mod, "in_piecewise_cudagraph", lambda: True)
    monkeypatch.setattr(
        acl_breakable,
        "get_ascend_config",
        lambda: SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(
                enable_super_kernel=False,
                enable_static_kernel=False,
                enable_npugraph_ex=False,
            )
        ),
    )
    monkeypatch.setattr(aclgraph_utils, "get_ascend_config", acl_breakable.get_ascend_config)
    monkeypatch.setattr(cudagraph_utils, "graph_capture", _graph_capture)
    monkeypatch.setattr(
        cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )


def test_bucket_graphs_on_real_npu(monkeypatch):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper

    device = torch.device("npu")
    forward_context = _ForwardContext()
    _mock_breakable(monkeypatch, forward_context)
    _wrap_cuda_to_npu(monkeypatch)

    try:
        layers = AscendDecoderReplayLayers(2, _run_layers, [], has_early_aux=lambda: True)
        layers.trim_threshold = 256
        manager = acl_mod.DecoderReplayAclGraphManager(_config(), device, layers, SIZES, ids_dtype=torch.int32)

        def outer_layers(hidden_states, pre_mix, positions, input_ids):
            # This tensor is produced before the break and must stay live while
            # the inner graphs are captured and replayed.
            early_aux = hidden_states.mean(dim=1)
            broken_hidden, broken_pre_mix = layers(hidden_states * 1.5, pre_mix + 1.0, positions, input_ids)
            # A graph segment after the break consumes the fixed break buffers.
            positions_f = positions.to(hidden_states.dtype).view(-1, 1, 1)
            return broken_hidden * 0.5 + positions_f, broken_pre_mix * 3.0, early_aux

        def prepare(bucket):
            forward_context.batch_descriptor = BatchDescriptor(num_tokens=bucket)

            @contextlib.contextmanager
            def context(mode):
                previous = forward_context.cudagraph_runtime_mode
                forward_context.cudagraph_runtime_mode = mode
                try:
                    yield
                finally:
                    forward_context.cudagraph_runtime_mode = previous

            return context

        # Capture phase: the outer model graph first, then the inner graphs,
        # as at engine startup; every graph is captured before any replay.
        outer = BreakableACLGraphWrapper(outer_layers, _config())
        forward_context.batch_descriptor = BatchDescriptor(num_tokens=OUTER_ROWS)
        outer_hidden = torch.empty(OUTER_ROWS, HC, HIDDEN, dtype=torch.float32, device=device)
        outer_pre_mix = torch.empty(OUTER_ROWS, HC, dtype=torch.float32, device=device)
        outer_positions = torch.empty(OUTER_ROWS, dtype=torch.int64, device=device)
        outer_input_ids = torch.empty(OUTER_ROWS, dtype=torch.int32, device=device)

        def load(step):
            hidden, pre_mix, positions, input_ids = _inputs(device, OUTER_ROWS, step)
            outer_hidden.copy_(hidden)
            outer_pre_mix.copy_(pre_mix)
            outer_positions.copy_(positions)
            outer_input_ids.copy_(input_ids)
            return hidden, pre_mix, positions, input_ids

        @contextlib.contextmanager
        def replay_context():
            previous = forward_context.batch_descriptor
            forward_context.batch_descriptor = BatchDescriptor(num_tokens=layers.num_padded_rows)
            try:
                yield
            finally:
                forward_context.batch_descriptor = previous

        load(0)
        outer_stream = torch.npu.Stream(device=device)
        with _graph_capture(device, outer_stream):
            outer(outer_hidden, outer_pre_mix, outer_positions, outer_input_ids)
        torch.npu.synchronize()

        manager.capture_replay_graphs(prepare, outer_stream)
        assert manager.capture_stream is not outer_stream
        layers.context_factory = replay_context
        graph_calls = []

        def run_graph(rows, hidden, pre_mix, positions, input_ids, *, bucket=None):
            graph_calls.append(bucket)
            return manager.run(rows, hidden, pre_mix, positions, input_ids, bucket=bucket)

        layers.run_graph = run_graph

        # Replay phase: the outer graph breaks out to the prepared inner buckets
        # 128 -> 256 -> 512 -> 128. Kept rows and bucket width differ for some
        # steps: the prepared metadata width must win over the kept row count.
        for step, (kept, bucket) in enumerate(((128, 128), (100, 256), (400, 512), (64, 128)), start=1):
            hidden, pre_mix, positions, input_ids = load(step)
            rows = torch.arange(OUTER_ROWS - kept, OUTER_ROWS, dtype=torch.int64, device=device)
            layers.rows = rows
            layers.num_actual_rows = kept
            layers.num_padded_rows = bucket
            forward_context.batch_descriptor = BatchDescriptor(num_tokens=OUTER_ROWS)

            out_hidden, out_pre_mix, out_early_aux = outer(
                outer_hidden, outer_pre_mix, outer_positions, outer_input_ids
            )
            torch.npu.synchronize()
            assert graph_calls[-1] == bucket
            torch.testing.assert_close(out_early_aux, hidden.mean(dim=1))

            scaled_hidden = hidden * 1.5
            scaled_pre_mix = pre_mix + 1.0
            kept_hidden, kept_pre_mix = _run_layers(
                scaled_hidden[rows], scaled_pre_mix[rows], positions[rows], input_ids[rows]
            )
            trimmed_hidden = torch.zeros(OUTER_ROWS, HC, HIDDEN, dtype=torch.float32, device=device)
            trimmed_pre_mix = torch.zeros(OUTER_ROWS, HC, dtype=torch.float32, device=device)
            trimmed_hidden[rows] = kept_hidden
            trimmed_pre_mix[rows] = kept_pre_mix
            positions_f = positions.to(torch.float32).view(-1, 1, 1)
            torch.testing.assert_close(out_hidden, trimmed_hidden * 0.5 + positions_f)
            torch.testing.assert_close(out_pre_mix, trimmed_pre_mix * 3.0)

        outer.clear_graphs()
        manager.breakable_cg_runner.clear_graphs()
        torch.npu.synchronize()
    finally:
        BreakableCUDAGraphCapture._tls.active = None

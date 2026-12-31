# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real ACL-graph coverage for the shared replay buffers.

The ordinary unit tests only check selected State branches and buffer contracts.
This case uses the real DecoderReplayState preparation, replay layers and graph
manager on an NPU: one 2048-row outer graph breaks out to inner replay graphs of
128/256/512/128 rows, the segment after the break consumes the fixed break
buffers, and every replay is compared with an independently computed eager
reference. All graphs are captured before any replay, as at engine startup. It
runs only where a real NPU is available.
"""

import contextlib
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.forward_context import BatchDescriptor, ForwardContext, override_forward_context

from vllm_ascend.models.deepseek_v41 import decoder_replay_aclgraph as acl_mod
from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
from vllm_ascend.models.deepseek_v41.decoder_replay_state import DecoderReplayInputs, DecoderReplayState
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers

pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires real NPU ACL graph capture")

WINDOW = 128
TRIM_THRESHOLD = 256
SIZES = [128, 256, 512]
HC, HIDDEN = 2, 4
OUTER_ROWS = 2048
MAX_REQS = 16
MAX_MODEL_LEN = 8192
OVERSIZE = MAX_REQS * MAX_MODEL_LEN + 1
BUFFER_NAMES = ("hidden_states", "pre_mix", "positions", "input_ids")


def _run_layers(hidden_states, pre_mix, positions, input_ids):
    # Per-row outputs plus a hidden-row sum so padding markers expose graph width.
    positions_f = positions.to(hidden_states.dtype).view(-1, 1, 1)
    ids_f = input_ids.to(pre_mix.dtype).view(-1, 1)
    return hidden_states * 2.0 + positions_f + hidden_states.sum(dim=0, keepdim=True), pre_mix + ids_f


def _graph_context(num_tokens, mode=CUDAGraphMode.PIECEWISE):
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        cudagraph_runtime_mode=mode,
        batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
    )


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
        model_config=SimpleNamespace(hf_config=hf, dtype=torch.float32, max_model_len=MAX_MODEL_LEN),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            use_breakable_cudagraph=True,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=MAX_REQS, max_num_batched_tokens=4096),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            use_sequence_parallel_moe=False,
            is_moe_model=False,
        ),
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


def _replay_batch(input_buffers, query_lens, device, *, padded_rows=OUTER_ROWS):
    """Build a non-dummy prefill batch with CPU/device query metadata."""
    num_tokens = sum(query_lens)
    batch = AscendInputBatch.make_dummy(
        len(query_lens),
        num_tokens,
        input_buffers,
        is_padding=False,
        is_prefill=True,
    )
    query_start_loc_np = np.array([0, *np.cumsum(query_lens)], dtype=np.int32)
    seq_lens_np = np.array(query_lens, dtype=np.int32)
    batch.is_dummy = False
    batch.num_tokens_after_padding = padded_rows
    batch.query_start_loc_np = query_start_loc_np
    batch.query_start_loc = torch.from_numpy(query_start_loc_np).to(device)
    batch.seq_lens = torch.from_numpy(seq_lens_np).to(device)
    batch.seq_lens_np = seq_lens_np
    batch.positions = torch.cat([torch.arange(length, dtype=torch.int64, device=device) for length in query_lens])
    batch.is_prefilling_np = np.ones(len(query_lens), dtype=np.bool_)
    batch.max_query_len = max(query_lens)
    return batch


def _expected_replay(query_lens, *, keeps_rows=False):
    """Compute retained lengths and source rows without calling the State."""
    kept_lens = [length if keeps_rows else min(length, WINDOW) for length in query_lens]
    rows = []
    start = 0
    for length, kept in zip(query_lens, kept_lens):
        rows.extend(range(start + length - kept, start + length))
        start += length
    return kept_lens, rows


def _expected_bucket(num_rows):
    return next((size for size in SIZES if size >= num_rows), None)


def _assert_outputs_match_eager(outputs, hidden, pre_mix, positions, input_ids, expected_rows):
    out_hidden, out_pre_mix, out_early_aux = outputs
    torch.testing.assert_close(out_early_aux, hidden.mean(dim=1))
    scaled_hidden = hidden * 1.5
    scaled_pre_mix = pre_mix + 1.0
    if expected_rows is None:
        rows = torch.arange(hidden.shape[0], dtype=torch.int64, device=hidden.device)
    else:
        rows = torch.tensor(expected_rows, dtype=torch.int64, device=hidden.device)
    reference_hidden = torch.zeros_like(scaled_hidden)
    reference_pre_mix = torch.zeros_like(scaled_pre_mix)
    reference_hidden[rows], reference_pre_mix[rows] = _run_layers(
        scaled_hidden[rows], scaled_pre_mix[rows], positions[rows], input_ids[rows]
    )
    positions_f = positions.to(scaled_hidden.dtype).view(-1, 1, 1)
    torch.testing.assert_close(out_hidden, reference_hidden * 0.5 + positions_f)
    torch.testing.assert_close(out_pre_mix, reference_pre_mix * 3.0)


def _assert_state_prepared(
    state,
    recorder,
    run_graph,
    *,
    metadata_before,
    expected_bucket,
    expected_rows,
    kept_lens,
):
    if expected_bucket is None:
        assert state.layers.rows is None
        assert state.layers.run_graph is None
        assert state.layers.num_padded_rows is None
        assert len(recorder.calls) == metadata_before
        return

    assert state.layers.rows is not None
    assert state.layers.rows.cpu().tolist() == expected_rows
    assert state.layers.run_graph is run_graph
    assert state.layers.num_padded_rows == expected_bucket
    kept_total = sum(kept_lens)
    assert (state.num_actual_tokens, state.num_tokens) == (kept_total, expected_bucket)
    expected_offsets = [0]
    for kept in kept_lens:
        expected_offsets.append(expected_offsets[-1] + kept)
    assert recorder.calls[-1] == (kept_total, expected_bucket, tuple(expected_offsets))


def _assert_manager_bucket_widths(manager, layers, device):
    rows = torch.tensor([4, 5, 0], dtype=torch.int64, device=device)
    hidden = torch.arange(6 * HC * HIDDEN, dtype=torch.float32, device=device).reshape(6, HC, HIDDEN)
    pre_mix = torch.arange(6 * HC, dtype=torch.float32, device=device).reshape(6, HC)
    positions = torch.arange(6, dtype=torch.int64, device=device)
    input_ids = torch.arange(100, 106, dtype=torch.int32, device=device)
    reference_hidden, reference_pre_mix = _run_layers(hidden[rows], pre_mix[rows], positions[rows], input_ids[rows])

    original_runner = manager.breakable_cg_runner
    captured_entries = {key: entry.capture for key, entry in original_runner.entries.items()}
    required_descriptors = (BatchDescriptor(num_tokens=128), BatchDescriptor(num_tokens=256))
    assert all(captured_entries.get(descriptor) is not None for descriptor in required_descriptors)

    replay_calls = []
    original_replay = original_runner._replay

    def replay_spy(entry, args, kwargs):
        replay_calls.append(entry.batch_descriptor)
        return original_replay(entry, args, kwargs)

    original_runner._replay = replay_spy
    original_layers = (
        layers.rows,
        layers.num_actual_rows,
        layers.num_padded_rows,
        layers.run_graph,
        layers.context_factory,
    )
    padding_marker = None
    graph_bucket = None

    def run_graph_runner(*inputs):
        assert graph_bucket is not None
        assert [tensor.shape[0] for tensor in inputs] == [graph_bucket] * 4
        if padding_marker is not None:
            num_rows, marker = padding_marker
            padding = inputs[0][num_rows:]
            assert not padding.count_nonzero()
            padding.fill_(marker)
        return original_runner(*inputs)

    manager.breakable_cg_runner = run_graph_runner
    try:
        for requested_bucket, executed_bucket in ((None, _expected_bucket(rows.numel())), (256, 256)):
            marker = 7.0
            padding_marker = (rows.numel(), marker)
            graph_bucket = executed_bucket
            replay_calls.clear()
            layers.rows = rows
            layers.num_actual_rows = rows.numel()
            layers.num_padded_rows = requested_bucket
            layers.run_graph = manager.run
            layers.context_factory = lambda bucket=executed_bucket: override_forward_context(_graph_context(bucket))
            outputs = layers._run_replay((hidden, pre_mix, positions, input_ids))

            extra = (executed_bucket - rows.numel()) * marker
            expected_hidden = torch.zeros_like(hidden)
            expected_hidden[rows] = reference_hidden + extra
            expected_pre_mix = torch.zeros_like(pre_mix)
            expected_pre_mix[rows] = reference_pre_mix
            torch.testing.assert_close(outputs[0], expected_hidden)
            torch.testing.assert_close(outputs[1], expected_pre_mix)
            assert replay_calls == [BatchDescriptor(num_tokens=executed_bucket)]
        assert {key: entry.capture for key, entry in original_runner.entries.items()} == captured_entries
    finally:
        padding_marker = None
        graph_bucket = None
        manager.breakable_cg_runner = original_runner
        original_runner._replay = original_replay
        manager.largest_buffer.clear_padding(rows.numel())
        assert not manager.largest_buffer.hidden_states[rows.numel() :].count_nonzero()
        (
            layers.rows,
            layers.num_actual_rows,
            layers.num_padded_rows,
            layers.run_graph,
            layers.context_factory,
        ) = original_layers


def _make_validated_manager(config, layers, device):
    compilation = config.compilation_config
    original_compilation = (
        deepcopy(compilation.cudagraph_capture_sizes),
        compilation.max_cudagraph_capture_size,
        deepcopy(compilation.prefill_cudagraph_capture_token_sizes),
    )

    filtered = acl_mod.DecoderReplayAclGraphManager(config, device, layers, [*SIZES, OVERSIZE], ids_dtype=torch.int32)
    assert filtered.sizes == SIZES
    assert filtered.vllm_config.compilation_config is not compilation
    no_valid = acl_mod.DecoderReplayAclGraphManager(config, device, layers, [OVERSIZE], ids_dtype=torch.int32)
    assert no_valid.sizes == []
    assert no_valid.buffers == {}

    manager = acl_mod.DecoderReplayAclGraphManager(config, device, layers, SIZES, ids_dtype=torch.int32)
    assert manager.sizes == SIZES
    assert manager.vllm_config.compilation_config is not compilation
    assert (
        compilation.cudagraph_capture_sizes,
        compilation.max_cudagraph_capture_size,
        compilation.prefill_cudagraph_capture_token_sizes,
    ) == original_compilation
    for bucket in SIZES:
        buffers = manager.buffers[bucket]
        for name in BUFFER_NAMES:
            assert getattr(buffers, name).data_ptr() == getattr(manager.largest_buffer, name).data_ptr()
    return manager


class _MetadataRecorder:
    """Minimal attention backend that records the metadata width contract."""

    def __init__(self):
        self.calls = []

    def build(self, _layer_idx, common, **_kwargs):
        self.calls.append(
            (
                common.num_actual_tokens,
                common.num_input_tokens,
                tuple(common.query_start_loc_cpu.tolist()),
            )
        )
        return object()

    def take_device_metadata_tasks(self):
        return []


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


def _mock_breakable(monkeypatch):
    import vllm.v1.worker.gpu.cudagraph_utils as cudagraph_utils

    import vllm_ascend.compilation.breakable_aclgraph as acl_breakable
    import vllm_ascend.worker.v2.aclgraph_utils as aclgraph_utils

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
    _mock_breakable(monkeypatch)
    _wrap_cuda_to_npu(monkeypatch)
    # The replay layers do not execute attention or RoPE. Stub only the
    # synthetic RoPE kernel; the real metadata builder still records its widths.
    monkeypatch.setattr(replay_mod, "get_cos_and_sin_dsa", lambda *args, **kwargs: None)

    try:
        config = _config()
        layers = AscendDecoderReplayLayers(WINDOW, _run_layers, [], has_early_aux=lambda: True)
        layers.trim_threshold = TRIM_THRESHOLD
        input_buffers = AscendInputBuffers(MAX_REQS, OUTER_ROWS, device)
        block_table = torch.zeros((MAX_REQS, 1), dtype=torch.int32, device=device)

        state = DecoderReplayState(config, layers, device)
        recorder = _MetadataRecorder()
        state.builders = [(0, ["decoder.swa_cache"], recorder)]

        def replay_inputs(batch, num_tokens):
            return DecoderReplayInputs(
                batch,
                (block_table,),
                torch.zeros((1, num_tokens), dtype=torch.int64, device=device),
                [],
                torch.zeros(batch.num_reqs, dtype=torch.int32, device=device),
            )

        # Manager initialization and adapter-contract checks.
        manager = _make_validated_manager(config, layers, device)

        def outer_layers(hidden_states, pre_mix, positions, input_ids):
            # This tensor is produced before the break and must stay live while
            # the inner graphs are captured and replayed.
            early_aux = hidden_states.mean(dim=1)
            broken_hidden, broken_pre_mix = layers(hidden_states * 1.5, pre_mix + 1.0, positions, input_ids)
            # A graph segment after the break consumes the fixed break buffers.
            positions_f = positions.to(hidden_states.dtype).view(-1, 1, 1)
            return broken_hidden * 0.5 + positions_f, broken_pre_mix * 3.0, early_aux

        # Capture phase: the outer model graph first, as at engine startup;
        # every graph is captured before any replay.
        outer = BreakableACLGraphWrapper(outer_layers, config)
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

        load(0)
        outer_stream = torch.npu.Stream(device=device)
        with (
            override_forward_context(_graph_context(OUTER_ROWS)),
            _graph_capture(device, outer_stream),
        ):
            outer(outer_hidden, outer_pre_mix, outer_positions, outer_input_ids)
        torch.npu.synchronize()

        prepared_buckets = []

        def prepare(bucket):
            prepared_buckets.append(bucket)
            batch = AscendInputBatch.make_dummy(min(bucket, MAX_REQS), bucket, input_buffers)
            state.prepare_capture(replay_inputs(batch, bucket), bucket)
            assert batch.is_dummy
            assert (state.num_actual_tokens, state.num_tokens) == (bucket, bucket)
            assert state.layers.rows is not None and state.layers.rows.numel() == bucket
            assert state.layers.num_padded_rows == bucket
            assert state.layers.context_factory is not None
            assert recorder.calls[-1][:2] == (bucket, bucket)
            return lambda mode: state.forward_context(cudagraph_runtime_mode=mode)

        try:
            manager.capture_replay_graphs(prepare, outer_stream)
        finally:
            # Match EngramModelState.capture_inner_cudagraphs cleanup.
            layers.rows = None
            layers.context_factory = None
            layers.num_padded_rows = None
        assert manager.capture_stream is not outer_stream
        assert set(prepared_buckets) == set(SIZES)

        # Runtime setup: route the real State through the Manager and observe
        # which explicit bucket each replayed step requests.
        original_run = manager.run
        run_calls = []

        def run_graph(rows, hidden, pre_mix, positions, input_ids, *, bucket=None):
            run_calls.append(bucket)
            return original_run(rows, hidden, pre_mix, positions, input_ids, bucket=bucket)

        monkeypatch.setattr(manager, "run", run_graph)
        state.graphs = manager

        def run_outer(step):
            hidden, pre_mix, positions, input_ids = load(step)
            with override_forward_context(_graph_context(OUTER_ROWS)):
                outputs = outer(outer_hidden, outer_pre_mix, outer_positions, outer_input_ids)
            torch.npu.synchronize()
            return hidden, pre_mix, positions, input_ids, outputs

        # Replay and output validation. Each case computes its own rows, bucket
        # and metadata width; a None query list is the dummy PIECEWISE case.
        scenarios = [
            ([480], False, False),
            ([480, 100], False, False),
            ([480, 480, 150, 50], False, False),
            ([480], False, False),
            ([100], True, False),
            ([600], True, False),
            (None, None, True),
        ]
        for step, (query_lens, keeps_rows, is_dummy) in enumerate(scenarios, start=1):
            if is_dummy:
                batch = AscendInputBatch.make_dummy(MAX_REQS, OUTER_ROWS, input_buffers)
                kept_lens, expected_rows, expected_bucket = [], None, None
            else:
                kept_lens, expected_rows = _expected_replay(query_lens, keeps_rows=keeps_rows)
                expected_bucket = _expected_bucket(sum(kept_lens))
                batch = _replay_batch(input_buffers, query_lens, device)
            kept_total = sum(kept_lens)
            state.keeps_rows.fill(False)
            if keeps_rows:
                state.keeps_rows[: len(query_lens)] = True
            run_calls.clear()
            metadata_before = len(recorder.calls)

            state.prepare(replay_inputs(batch, OUTER_ROWS), CUDAGraphMode.PIECEWISE)
            _assert_state_prepared(
                state,
                recorder,
                run_graph,
                metadata_before=metadata_before,
                expected_bucket=expected_bucket,
                expected_rows=expected_rows,
                kept_lens=kept_lens,
            )
            assert run_calls == []

            hidden, pre_mix, positions, input_ids, outputs = run_outer(step)
            assert run_calls == ([] if expected_bucket is None else [expected_bucket])
            reference_rows = None if expected_bucket is None else expected_rows
            _assert_outputs_match_eager(outputs, hidden, pre_mix, positions, input_ids, reference_rows)

            if expected_bucket is not None:
                buffers = manager.buffers[expected_bucket]
                for name in BUFFER_NAMES:
                    assert not getattr(buffers, name)[kept_total:].count_nonzero()

        # Reuse the captured buckets through the real replay-layer entry point.
        _assert_manager_bucket_widths(manager, layers, device)

        # Statistics cover five graph hits, one eager fallback, and no hit for
        # the dummy step.
        assert state.replay_stats["break_hit"] == 5
        assert state.replay_stats["fallback"] == 1

        # Cleanup every graph owned by the outer wrapper and replay Manager.
        outer.clear_graphs()
        manager.breakable_cg_runner.clear_graphs()
        torch.npu.synchronize()
    finally:
        BreakableCUDAGraphCapture._tls.active = None

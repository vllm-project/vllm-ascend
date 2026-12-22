# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph import (
    replay_bucket,
    replay_capture_sizes,
)


def _sizes(**overrides):
    kwargs = dict(
        window=128,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        max_cudagraph_capture_size=8192,
    )
    kwargs.update(overrides)
    return replay_capture_sizes(**kwargs)


def test_default_buckets_step_by_window_and_include_short_prompts():
    sizes = _sizes()

    # A replay batch holds at least one window per request, so the widest bucket
    # is capped by the sequences the scheduler can run. Short prompts replay
    # fewer rows than a window, so the sub-window buckets are powers of two.
    assert sizes[-1] == 32 * 128
    assert 128 in sizes and 256 in sizes and 512 in sizes
    assert sizes == sorted(sizes)
    assert [s for s in sizes if s < 128] == [1, 2, 4, 8, 16, 32, 64]

    # A step schedules at most max_num_batched_tokens tokens, so wider buckets
    # can never be selected.
    limited = _sizes(max_num_seqs=32, max_num_batched_tokens=2048, max_cudagraph_capture_size=8192)
    assert limited[-1] == 2048

    # Shared expert DP / sequence-parallel MoE need TP-multiple widths.
    aligned = _sizes(tp_pad=8)
    assert aligned[0] == 8
    assert all(size % 8 == 0 for size in aligned)


def test_explicit_sizes_win_and_are_validated():
    assert _sizes(configured=[512, 256, 256]) == [256, 512]
    assert _sizes(configured=[8, 16], tp_pad=8) == [8, 16]

    with pytest.raises(ValueError, match="must not exceed max_num_batched_tokens"):
        _sizes(configured=[16384])
    with pytest.raises(ValueError, match="must be positive"):
        _sizes(configured=[0])
    with pytest.raises(ValueError, match="must be multiples of 8"):
        _sizes(configured=[4, 8], tp_pad=8)


def test_bucket_picks_the_smallest_size_that_holds_the_rows():
    sizes = [128, 256, 384, 512]

    assert replay_bucket(sizes, 1) == 128
    assert replay_bucket(sizes, 128) == 128
    assert replay_bucket(sizes, 129) == 256
    assert replay_bucket(sizes, 384) == 384
    assert replay_bucket(sizes, 513) is None


def _buffers(bucket=8, hc=2, hidden=4):
    import torch

    from vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph import ReplayInputBuffers

    return ReplayInputBuffers(
        bucket,
        hc=hc,
        hidden=hidden,
        dtype=torch.float32,
        ids_dtype=torch.int32,
        device=torch.device("cpu"),
    )


def test_gather_copies_the_selected_rows_into_the_bucket():
    import torch

    buffers = _buffers()
    hidden = torch.arange(5 * 2 * 4, dtype=torch.float32).reshape(5, 2, 4)
    pre_mix = torch.arange(5 * 2, dtype=torch.float32).reshape(5, 2)
    positions = torch.arange(5, dtype=torch.int64)
    input_ids = torch.arange(100, 105, dtype=torch.int32)
    rows = torch.tensor([3, 1])

    views = buffers.gather(rows, hidden, pre_mix, positions, input_ids)

    torch.testing.assert_close(views[0], hidden[rows])
    torch.testing.assert_close(views[1], pre_mix[rows])
    torch.testing.assert_close(views[2], positions[rows])
    torch.testing.assert_close(views[3], input_ids[rows])
    # The views alias the persistent buffers: the graph reads those addresses.
    assert views[0].data_ptr() == buffers.hidden_states.data_ptr()

    # A later step with fewer rows leaves the previous tail behind; clearing it
    # keeps the graph from reading a previous step's padding rows.
    buffers.gather(torch.tensor([0]), hidden, pre_mix, positions, input_ids)
    buffers.clear_padding(1)
    torch.testing.assert_close(buffers.hidden_states[0], hidden[0])
    assert not buffers.hidden_states[1:].count_nonzero()
    assert not buffers.pre_mix[1:].count_nonzero()
    assert not buffers.positions[1:].count_nonzero()
    assert not buffers.input_ids[1:].count_nonzero()


def test_gather_rejects_more_rows_than_the_bucket():
    import pytest
    import torch

    buffers = _buffers(bucket=4)
    hidden = torch.zeros(5, 2, 4)
    pre_mix = torch.zeros(5, 2)

    with pytest.raises(ValueError, match="exceeds its 4-row graph bucket"):
        buffers.gather(torch.arange(5), hidden, pre_mix, torch.zeros(5, dtype=torch.int64), None)


def _manager_config(dtype=None):
    from types import SimpleNamespace

    import torch

    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(hc_mult=2, hidden_size=3),
            dtype=dtype or torch.float32,
        )
    )


def test_graph_manager_capture_prepares_and_records_each_bucket(monkeypatch):
    import contextlib
    from types import SimpleNamespace

    import torch
    import vllm.distributed.parallel_state as parallel_state

    import vllm_ascend.compilation.breakable_aclgraph as breakable_mod
    from vllm_ascend.models.deepseek_v41 import decoder_replay_aclgraph as acl_mod

    calls = []

    class FakeWrapper:
        def __init__(self, runnable, vllm_config):
            pass

        def __call__(self, *inputs):
            calls.append([t.shape[0] for t in inputs])

    @contextlib.contextmanager
    def fake_graph_capture(device, stream=None):
        yield SimpleNamespace(stream=None)

    monkeypatch.setattr(breakable_mod, "BreakableACLGraphWrapper", FakeWrapper)
    monkeypatch.setattr(parallel_state, "graph_capture", fake_graph_capture)
    layers = SimpleNamespace(window=2, run_layers=lambda *states: states)
    manager = acl_mod.DecoderReplayAclGraphManager(
        _manager_config(), torch.device("cpu"), layers, [4, 8], ids_dtype=torch.int32
    )
    prepared = []

    @contextlib.contextmanager
    def prepare(bucket):
        prepared.append(bucket)
        yield

    manager.capture(prepare)

    assert prepared == [4, 8]
    assert calls == [[4, 4, 4, 4], [8, 8, 8, 8]]


def test_slices_share_the_largest_buffers_storage():
    import torch

    from vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph import ReplayInputBuffers

    large = _buffers(bucket=8)
    small = ReplayInputBuffers.slices_of(large, 4)

    assert small.bucket == 4
    assert small.hidden_states.shape[0] == 4
    assert small.hidden_states.data_ptr() == large.hidden_states.data_ptr()
    assert small.positions.data_ptr() == large.positions.data_ptr()

    hidden = torch.ones(4, 2, 4)
    views = small.gather(torch.arange(4), hidden, torch.ones(4, 2), torch.arange(4, dtype=torch.int64), None)
    assert views[0].shape[0] == 4
    torch.testing.assert_close(large.hidden_states[:4], hidden)

    with pytest.raises(ValueError, match="exceeds the shared"):
        ReplayInputBuffers.slices_of(large, 16)


def test_graph_manager_run_uses_the_prepared_bucket_width(monkeypatch):
    from types import SimpleNamespace

    import torch

    import vllm_ascend.compilation.breakable_aclgraph as breakable_mod
    from vllm_ascend.models.deepseek_v41 import decoder_replay_aclgraph as acl_mod

    calls = []

    class FakeWrapper:
        def __init__(self, runnable, vllm_config):
            pass

        def __call__(self, *inputs):
            calls.append([t.shape[0] for t in inputs])
            return inputs[0].clone(), inputs[1].clone()

    monkeypatch.setattr(breakable_mod, "BreakableACLGraphWrapper", FakeWrapper)
    layers = SimpleNamespace(window=2, run_layers=lambda *states: states)
    manager = acl_mod.DecoderReplayAclGraphManager(
        _manager_config(), torch.device("cpu"), layers, [4, 8], ids_dtype=torch.int32
    )

    hidden = torch.arange(6 * 2 * 3, dtype=torch.float32).reshape(6, 2, 3)
    pre_mix = torch.arange(6 * 2, dtype=torch.float32).reshape(6, 2)
    positions = torch.arange(6, dtype=torch.int64)
    input_ids = torch.arange(100, 106, dtype=torch.int32)
    rows = torch.tensor([4, 5, 0])

    # Without an explicit bucket the graph is picked from the kept row count.
    outputs = manager.run(rows, hidden, pre_mix, positions, input_ids)
    assert calls == [[4, 4, 4, 4]]
    assert [out.shape[0] for out in outputs] == [3, 3]
    assert not manager.buffers[4].hidden_states[3:].count_nonzero()

    # The metadata was built for the prepared bucket, so the graph must replay
    # at that width even though the step has fewer kept rows.
    calls.clear()
    outputs = manager.run(rows, hidden, pre_mix, positions, input_ids, bucket=8)
    assert calls == [[8, 8, 8, 8]]
    assert [out.shape[0] for out in outputs] == [3, 3]
    assert not manager.buffers[8].hidden_states[3:].count_nonzero()

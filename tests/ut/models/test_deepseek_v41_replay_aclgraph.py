# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph import (
    ReplayInputBuffers,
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


def test_replay_capture_sizes_defaults_and_explicit_validation():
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
    return ReplayInputBuffers(
        bucket,
        hc=hc,
        hidden=hidden,
        dtype=torch.float32,
        ids_dtype=torch.int32,
        device=torch.device("cpu"),
    )


def test_replay_buffers_reject_invalid_bucket_widths():
    buffers = _buffers(bucket=4)
    hidden = torch.zeros(5, 2, 4)
    pre_mix = torch.zeros(5, 2)

    with pytest.raises(ValueError, match="exceeds its 4-row graph bucket"):
        buffers.gather(torch.arange(5), hidden, pre_mix, torch.zeros(5, dtype=torch.int64), None)

    large = _buffers(bucket=8)
    with pytest.raises(ValueError, match="exceeds the shared 8-row buffer"):
        ReplayInputBuffers.slices_of(large, 16)

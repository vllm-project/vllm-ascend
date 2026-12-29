# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@pytest.mark.parametrize("cached_ids", [["b", "a"], ["a", "b"]])
def test_rejection_snapshot_reorders_and_preserves_inactive_rows(cached_ids):
    counts = np.array([7, 8, 9], dtype=np.int32)
    runner = NS(
        speculator=object(),
        speculative_config=NS(method="dflash", enable_adaptive_verification=False),
        parallel_config=NS(pipeline_parallel_size=1),
        _can_skip_spec_cpu_length_sync=lambda: False,
        _sync_num_computed_tokens=Mock(),
        num_computed_tokens_cpu=torch.tensor([13, 25, 37], dtype=torch.int32),
        req_states=NS(req_id_to_index={"a": 0, "b": 2, "c": 1}, num_computed_tokens_np=counts),
        input_buffers=NS(seq_lens_np=np.zeros(2, dtype=np.int32)),
    )
    scheduler = NS(scheduled_cached_reqs=NS(req_ids=cached_ids), num_scheduled_tokens={"a": 6, "b": 3})
    batch = NS(req_ids=["b", "a"], idx_mapping_np=np.array([2, 0]), num_scheduled_tokens=np.array([3, 6]))
    assert NPUModelRunner._update_seq_lens_cpu(runner, scheduler, batch)
    runner._sync_num_computed_tokens.assert_called_once()
    assert counts.tolist() == [13, 8, 37]
    assert runner.input_buffers.seq_lens_np.tolist() == [40, 19]
    # The same number of cached requests need not cover the current batch.
    scheduler.scheduled_cached_reqs.req_ids = ["b", "c"]
    runner.num_computed_tokens_cpu[0] = 99
    assert not NPUModelRunner._update_seq_lens_cpu(runner, scheduler, batch)
    assert counts.tolist() == [13, 25, 37]
    assert runner.input_buffers.seq_lens_np.tolist() == [40, 19]
    scheduler.scheduled_cached_reqs.req_ids = ["b"]
    assert not NPUModelRunner._update_seq_lens_cpu(runner, scheduler, batch)
    scheduler.scheduled_cached_reqs.req_ids = ["a", "b"]
    runner._can_skip_spec_cpu_length_sync = lambda: True
    assert not NPUModelRunner._update_seq_lens_cpu(runner, scheduler, batch)


def test_verifier_snapshot_is_local_to_current_batch():
    read = AscendAttentionMetadataBuilder._host_lengths
    builder = NS()
    common = NS(
        encoder_seq_lens=None,
        seq_lens=torch.tensor([10]),
        exact_decode_lengths=[10],
    )
    assert read(builder, common, common.seq_lens) == [10]
    assert builder._verified_snapshot
    common.exact_decode_lengths = [14]
    common.seq_lens[0] = 14
    assert read(builder, common, common.seq_lens) == [14]
    assert read(builder, common, torch.tensor([18])) == [18]
    common.exact_decode_lengths = None
    common.seq_lens[0] = 19
    assert read(builder, common, common.seq_lens) == [19]
    common.exact_decode_lengths = [14, 0]
    assert read(builder, common, common.seq_lens) == [19]
    common.exact_decode_lengths = [14]
    common.encoder_seq_lens = torch.tensor([5])
    assert read(builder, common, common.seq_lens) == [19]
    common.encoder_seq_lens = None
    mismatch = NS()
    assert read(mismatch, common, common.seq_lens) == [19]
    assert mismatch._verified_snapshot is False
    common.seq_lens[0] = 21
    assert read(mismatch, common, common.seq_lens) == [21]


@pytest.mark.parametrize("rows, graph_rows", [(32, 32), (32, 33), (34, 36), (35, 36), (1, 64), (63, 64)])
def test_verified_snapshot_avoids_device_readback(rows, graph_rows):
    values = torch.arange(1, graph_rows + 1, dtype=torch.int32)
    values[rows:] = 0
    device = Mock()
    device.__len__ = Mock(return_value=graph_rows)
    device.tolist.side_effect = AssertionError("unexpected sequence length readback")
    common = NS(encoder_seq_lens=None, seq_lens=device, exact_decode_lengths=values.tolist())
    result = AscendAttentionMetadataBuilder._host_lengths(NS(_verified_snapshot=True), common, device)
    assert result is common.exact_decode_lengths
    device.tolist.assert_not_called()

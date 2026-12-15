# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from vllm_ascend.worker.v2.dflash_lengths import _can_reuse_dflash_lengths, _refresh_dflash_lengths


def test_only_complete_cached_drafts():
    output = SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(req_ids=["a", "b"]),
        num_scheduled_tokens={"a": 8, "b": 8},
        scheduled_spec_decode_tokens={"a": [1] * 7, "b": [2] * 7},
    )
    assert _can_reuse_dflash_lengths(["b", "a"], output, 7)
    assert not _can_reuse_dflash_lengths(["a"], output, 7)
    assert not _can_reuse_dflash_lengths(["a", "b"], output, 3)
    output.scheduled_spec_decode_tokens["a"].pop()
    assert not _can_reuse_dflash_lengths(["a", "b"], output, 7)


def test_snapshot_waits_before_reading_and_uses_current_order():
    snapshot = torch.zeros(3, dtype=torch.int32)
    event = Mock()
    event.synchronize.side_effect = lambda: snapshot.copy_(torch.tensor([9, 10, 21]))
    states = SimpleNamespace(req_id_to_index={"a": 0, "b": 2}, num_computed_tokens_np=np.zeros(3, dtype=np.int32))
    buffers = SimpleNamespace(seq_lens_np=np.zeros(3, dtype=np.int32))
    runner = SimpleNamespace(
        req_states=states, input_buffers=buffers, num_computed_tokens_cpu=snapshot, num_computed_tokens_event=event
    )
    _refresh_dflash_lengths(runner, ["b", "a"], np.array([8, 8]))
    event.synchronize.assert_called_once_with()
    assert buffers.seq_lens_np.tolist() == [29, 17, 0]
    assert states.num_computed_tokens_np.tolist() == [9, 0, 21]

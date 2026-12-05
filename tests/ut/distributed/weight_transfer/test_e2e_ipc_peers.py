# SPDX-License-Identifier: Apache-2.0
"""TP4 has three trainer peers, which need not finish at the same time."""

from unittest.mock import Mock, patch

import pytest

from tests.e2e.common.rlhf.weight_transfer import npu_ipc


def test_wait_reaps_all_peers_instead_of_treating_first_exit_as_timeout():
    peer = Mock()
    peer.join.side_effect = [False, False, True]
    npu_ipc.wait_for_trainer_peers(peer, timeout=10)
    assert peer.join.call_count == 3


def test_wait_keeps_a_single_deadline_across_partial_joins():
    peer = Mock()
    peer.join.return_value = False
    with (
        patch.object(npu_ipc.time, "monotonic", side_effect=[0.0, 0.0, 11.0]),
        pytest.raises(TimeoutError, match="IPC trainer peers"),
    ):
        npu_ipc.wait_for_trainer_peers(peer, timeout=10)
    peer.join.assert_called_once_with(timeout=10.0)


def test_wait_propagates_child_failure():
    peer = Mock()
    peer.join.side_effect = RuntimeError("trainer process failed")
    with pytest.raises(RuntimeError, match="trainer process failed"):
        npu_ipc.wait_for_trainer_peers(peer, timeout=10)

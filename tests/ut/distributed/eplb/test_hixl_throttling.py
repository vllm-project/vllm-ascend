# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest

from vllm_ascend.distributed.eplb.hixl_throttling import (
    FabricArbiterPolicy,
    HixlTransferPacer,
    slice_transfer_descriptors,
)


def test_fabric_arbiter_policy_validation_and_admission():
    policy = FabricArbiterPolicy(
        qos_priority=1,
        max_transfers_per_rank_per_wave=2,
        chunk_bytes_cap=2 * 1024 * 1024,
        burst_layers=8,
    )
    assert policy.enabled is True
    assert policy.is_wave_admitted(moe_quiesce=0, p1_queue_depth=0, p2_queue_depth=0) is True
    assert policy.is_wave_admitted(moe_quiesce=1, p1_queue_depth=0, p2_queue_depth=0) is False
    assert policy.is_wave_admitted(moe_quiesce=0, p1_queue_depth=1, p2_queue_depth=0) is False

    with pytest.raises(ValueError, match="qos_priority"):
        FabricArbiterPolicy(qos_priority=9)
    with pytest.raises(ValueError, match="max_transfers_per_rank_per_wave"):
        FabricArbiterPolicy(max_transfers_per_rank_per_wave=0)
    with pytest.raises(ValueError, match="chunk_bytes_cap"):
        FabricArbiterPolicy(chunk_bytes_cap=0)


def test_slice_transfer_descriptors_preserves_addresses_and_caps_waves():
    reads = {
        1: [(0x1000, 0x2000, 5000)],
        2: [(0x5000, 0x6000, 2000)],
    }
    pacer = HixlTransferPacer(
        FabricArbiterPolicy(
            chunk_bytes_cap=2000,
            max_transfers_per_rank_per_wave=2,
        )
    )
    waves = pacer.iter_waves(reads)

    # Rank 1 splits into 3 chunks (2000, 2000, 1000), rank 2 stays 1 chunk (2000) -> 4 chunks across 2 waves.
    assert len(waves) == 2
    assert waves[0] == {1: [(0x1000, 0x2000, 2000), (0x1000 + 2000, 0x2000 + 2000, 2000)]}
    assert waves[1] == {1: [(0x1000 + 4000, 0x2000 + 4000, 1000)], 2: [(0x5000, 0x6000, 2000)]}

    # Default unthrottled policy passes descriptors through unchanged in one wave.
    assert slice_transfer_descriptors(reads) == [reads]

# SPDX-License-Identifier: Apache-2.0
"""Check each V1 handshake port against the legacy rank order."""

from itertools import product

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.endpoints import (
    layerwise_handshake_port,
    layerwise_scheduler_base_port,
    layerwise_worker_base_port,
    pull_base_port,
    pull_device_index,
    pull_handshake_port,
)

KV_PORT = 30000


@pytest.mark.parametrize("dp_index", [0, 1])
@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_pull_ports_follow_pp_pcp_tp_order(dp_index, tp_size, pp_size, pcp_size):
    # Enumerating ranks checks ordering and uniqueness without copying the index formula.
    ranks = list(product(range(pp_size), range(pcp_size), range(tp_size)))
    base = pull_base_port(kv_port=KV_PORT, dp_index=dp_index, tp_size=tp_size, pp_size=pp_size, pcp_size=pcp_size)
    assert base == KV_PORT + dp_index * len(ranks)
    for index, (pp, pcp, tp) in enumerate(ranks):
        rank = dict(pp_rank=pp, pcp_size=pcp_size, pcp_rank=pcp, tp_size=tp_size, tp_rank=tp)
        assert pull_device_index(**rank) == index
        assert pull_handshake_port(base_port=base, **rank) == base + index


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_layerwise_ports_by_replica(tp_size, pcp_size):
    # The scheduler assumes one PCP rank. Prefill workers can have several.
    ranks = product(range(4), range(pcp_size), range(tp_size))
    for port, (dp_rank, pcp_rank, tp_rank) in enumerate(ranks, start=KV_PORT):
        replica = dict(kv_port=KV_PORT, dp_rank=dp_rank, tp_size=tp_size)
        base = layerwise_worker_base_port(**replica, pcp_size=pcp_size, pcp_rank=pcp_rank)
        if pcp_size == 1:
            assert layerwise_scheduler_base_port(**replica) == base
        assert layerwise_handshake_port(base_port=base, tp_rank=tp_rank) == port

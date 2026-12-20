# SPDX-License-Identifier: Apache-2.0
"""Handshake ports for the two V1 connectors.

Pull includes pipeline and context ranks. Layerwise D has one prefill
context rank, so only the worker accounts for PCP in its base port.
"""


def pull_base_port(*, kv_port: int, dp_index: int, tp_size: int, pp_size: int, pcp_size: int) -> int:
    return kv_port + dp_index * tp_size * pp_size * pcp_size


def pull_device_index(*, pp_rank: int, pcp_size: int, pcp_rank: int, tp_size: int, tp_rank: int) -> int:
    return (pp_rank * pcp_size + pcp_rank) * tp_size + tp_rank


def pull_handshake_port(
    *, base_port: int, pp_rank: int, pcp_size: int, pcp_rank: int, tp_size: int, tp_rank: int
) -> int:
    return base_port + pull_device_index(
        pp_rank=pp_rank, pcp_size=pcp_size, pcp_rank=pcp_rank, tp_size=tp_size, tp_rank=tp_rank
    )


def layerwise_scheduler_base_port(*, kv_port: int, dp_rank: int, tp_size: int) -> int:
    return kv_port + dp_rank * tp_size


def layerwise_worker_base_port(*, kv_port: int, dp_rank: int, pcp_size: int, tp_size: int, pcp_rank: int) -> int:
    return kv_port + dp_rank * pcp_size * tp_size + pcp_rank * tp_size


def layerwise_handshake_port(*, base_port: int, tp_rank: int) -> int:
    return base_port + tp_rank


__all__ = [
    "layerwise_handshake_port",
    "layerwise_scheduler_base_port",
    "layerwise_worker_base_port",
    "pull_base_port",
    "pull_device_index",
    "pull_handshake_port",
]

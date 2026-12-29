# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Activation transport for a pair of PP ranks sharing one loop stage."""

from typing import TYPE_CHECKING

from vllm.distributed.parallel_state import GroupCoordinator, get_pcp_group
from vllm.distributed.pp_transport import PPTransport
from vllm.sequence import IntermediateTensors

from vllm_ascend.distributed.pp_transport import AsyncIntermediateTensors

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager


class LoopStageTransport(PPTransport):
    """Keep the PP control plane, but share one activation stream across PCP lanes."""

    def __init__(self, transport: PPTransport, manager: "AscendPCPManager", persistent: IntermediateTensors):
        self.transport = transport
        self.manager = manager
        self.buffer = persistent["hidden_states"]
        self.group = get_pcp_group()

    def wait_sends(self) -> None:
        self.transport.wait_sends()

    def recv(self, pp_group: GroupCoordinator) -> IntermediateTensors:
        # The left worker receives from the prelude. Defer fan-out until MRv2
        # has partitioned this step (including mixed prefill and decode).
        incoming = self.transport.recv(pp_group) if self.group.is_first_rank else None
        tensors = {}

        def partition() -> None:
            n = self.manager.global_batch.num_tokens
            hidden = incoming["hidden_states"] if incoming is not None else self.buffer[:n]
            self.group.broadcast(hidden, src=0)
            tensors["hidden_states"] = self.manager.partition_pp_input(hidden)

        return AsyncIntermediateTensors(tensors, comm_postprocess=[partition])

    def send(self, tensors: dict, pp_group: GroupCoordinator) -> None:
        # Both workers must gather even if one had no queries. Only the right
        # worker has the coda as its physical PP neighbor.
        hidden = self.manager.restore_pp_output(tensors["hidden_states"])
        if self.group.is_last_rank:
            self.transport.send({"hidden_states": hidden}, pp_group)

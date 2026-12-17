# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend pipeline-parallel communication backend."""

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import GroupCoordinator, Handle, get_tp_group
from vllm.sequence import IntermediateTensors

from vllm_ascend.utils import enable_sp, vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors  # type: ignore[attr-defined]

    _TransportBase = object
else:
    from vllm.distributed.pp_transport import AsyncIntermediateTensors
    from vllm.distributed.pp_transport import PPTransport as _TransportBase


class HcclTransport(_TransportBase):
    """PP transport preserving Ascend's tensor-dictionary communication policy."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        self.send_work: list[Handle] = []

    def wait_sends(self) -> None:
        for handle in self.send_work:
            handle.wait()
        self.send_work = []

    def send(self, tensors: dict, pp_group: GroupCoordinator) -> None:
        all_gather_group = None if enable_sp(self.vllm_config) else get_tp_group()
        self.send_work = pp_group.isend_tensor_dict(tensors, all_gather_group=all_gather_group)

    def recv(self, pp_group: GroupCoordinator) -> IntermediateTensors:
        all_gather_group = None if enable_sp(self.vllm_config) else get_tp_group()
        tensors, handles, postprocess = pp_group.irecv_tensor_dict(all_gather_group=all_gather_group)
        assert tensors is not None
        return AsyncIntermediateTensors(tensors, comm_handles=handles, comm_postprocess=postprocess)


def create_pp_transport(vllm_config: VllmConfig) -> HcclTransport | None:
    if vllm_config.parallel_config.pipeline_parallel_size == 1:
        return None
    return HcclTransport(vllm_config)

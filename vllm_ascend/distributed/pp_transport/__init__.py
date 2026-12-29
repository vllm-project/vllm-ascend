# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend pipeline-parallel communication backend."""

from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import GroupCoordinator, Handle, get_tp_group
from vllm.sequence import IntermediateTensors

from vllm_ascend.utils import enable_sp, vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.pp_utils import PPHandler

# TODO: Remove this compatibility branch once .github/vllm-release-tag.commit
# pins a release with upstream NcclTransport (vllm-project/vllm#71947).
if vllm_version_is("0.35.0"):
    from vllm.distributed.pp_transport import PPTransport
    from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors  # type: ignore[attr-defined]

    class HcclTransport(PPTransport):
        """vLLM 0.35 lacks per-tensor SP metadata, so SP disables TP all-gather for the entire payload."""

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

    def _create_hccl_transport(
        vllm_config: VllmConfig,
        persistent: IntermediateTensors | None,
        pp_handler: "PPHandler | None" = None,
    ) -> HcclTransport | None:
        if vllm_config.parallel_config.pipeline_parallel_size == 1:
            return None
        return HcclTransport(vllm_config)

    create_pp_transport = _create_hccl_transport
else:
    from vllm import envs
    from vllm.distributed import parallel_state, pp_transport

    class AscendNcclTransport(pp_transport.NcclTransport):
        def send(self, tensors: dict, pp_group: GroupCoordinator) -> None:
            pp_transport.check_intermediate_tensors(tensors, self.send_specs)
            handles = pp_group.isend_tensor_dict(
                tensors,
                all_gather_group=parallel_state.get_tp_group(),
                all_gather_tensors=self.send_all_gather,
            )
            # An empty PCP shard has no device send to guard the Gloo buffers.
            # TODO: Remove this subclass and factory once supported vLLM versions
            # wait for metadata-only sends before reaping them (vllm-project/vllm#75201).
            self.send_work = handles[1:] if len(handles) > 1 else handles

    def _create_ascend_pp_transport(
        vllm_config: VllmConfig,
        persistent: IntermediateTensors | None,
        pp_handler: "PPHandler | None" = None,
    ) -> pp_transport.PPTransport | None:
        # On Ascend, auto falls back to the group transport because upstream
        # copy engines require CUDA or ROCm. Delegate other explicit backends.
        if envs.VLLM_PP_TRANSPORT not in ("auto", "nccl"):
            return pp_transport.create_pp_transport(vllm_config, persistent, pp_handler)

        pp_group = parallel_state.get_pp_group()
        if pp_group.world_size == 1:
            return None

        specs = pp_transport.intermediate_tensor_specs(
            persistent, getattr(pp_handler, "sequence_parallel", frozenset())
        )
        return AscendNcclTransport(pp_group, specs)

    create_pp_transport = _create_ascend_pp_transport

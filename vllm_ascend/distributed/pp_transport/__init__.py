# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend pipeline-parallel communication backend."""

from typing import TYPE_CHECKING, Any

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
    from vllm.distributed import pp_transport

    create_pp_transport = pp_transport.create_pp_transport


class PostedAtOnce:
    """A broadcast of sampled tokens whose receives are posted as soon as they are reserved.

    Everything else is the broadcast's own.
    """

    def __init__(self, broadcast: Any) -> None:
        self._broadcast = broadcast

    def can_defer_recv(self) -> bool:
        return False

    def __getattr__(self, name) -> Any:
        return getattr(self._broadcast, name)


def post_sampled_receives_at_once(handler: "PPHandler", pp_size: int) -> None:
    """Keeps a pipeline of more than two stages from stalling at the end of its warm-up.

    On every stage but the last, vLLM reserves one receive of the last stage's sampled tokens per
    step and posts it ``pp_size`` steps later, so that a forward never waits on it. The warm-up
    runs a few steps and then synchronizes the device: the last stage has broadcast once per
    step, the other stages have posted the first receive or two, and a broadcast without its
    receiver never completes on HCCL. Two stages leave nothing unposted; deeper, the receives
    are posted as soon as they are reserved, as they are on CPU and XPU.

    TODO: Remove this once vLLM's handler posts what is left before a synchronization, or lets
    the platform say whether to defer; it is an upstream limitation of the sampled-token ring.
    """
    if pp_size <= 2 or vllm_version_is("0.35.0"):  # 0.35 has no deferred receive
        return
    sampled = handler.broadcasts["sampled"]
    if callable(getattr(sampled, "can_defer_recv", None)):
        handler.broadcasts["sampled"] = PostedAtOnce(sampled)

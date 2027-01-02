# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCCL transport for upstream sparse weight transfer engines."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch

if TYPE_CHECKING:
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

from vllm.distributed.weight_transfer.base import (
    VLLMWeightSyncClient,
    WeightSource,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import (
    SparseNCCLTrainerInitInfo,
    SparseNCCLTrainerWeightTransferEngine,
    SparseNCCLWeightTransferEngine,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import (
    SparseNCCLWeightTransferUpdateInfo as SparseHCCLWeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.sparse_nccl_engine import (
    SparseWeightPatch as SparseWeightPatch,
)

from vllm_ascend.distributed.weight_transfer import hccl_common
from vllm_ascend.distributed.weight_transfer.hccl_common import HCCLWeightTransferInitInfo

__all__ = [
    "SparseWeightPatch",
    "SparseHCCLTrainerInitInfo",
    "SparseHCCLWeightTransferUpdateInfo",
    "SparseHCCLWeightTransferEngine",
    "SparseHCCLTrainerWeightTransferEngine",
]


def _checkpoint_loader_layers(model: torch.nn.Module) -> Iterator[torch.nn.Module]:
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    for layer in model.modules():
        if isinstance(getattr(layer, "quant_method", None), AscendUnquantizedFusedMoEMethod):
            yield layer


def _validate_checkpoint_weight_loader_view(layer: torch.nn.Module) -> None:
    import torch_npu

    parameters = [getattr(layer, name, None) for name in ("w13_weight", "w2_weight")]
    if any(parameter is None for parameter in parameters):
        raise NotImplementedError("Checkpoint sparse updates require unsplit ND expert weights")
    if any(torch_npu.get_npu_format(parameter) not in (0, 2) for parameter in parameters):
        raise NotImplementedError("Checkpoint sparse updates require ND expert weights")


@contextmanager
def _checkpoint_weight_loader_view(layer: torch.nn.Module) -> Iterator[None]:
    """Expose [expert, output, input] views over Ascend's transposed storage.

    Restore inference views even if loading fails; written values are not rolled back.
    """
    _validate_checkpoint_weight_loader_view(layer)
    parameters = [layer.w13_weight, layer.w2_weight]
    originals = [parameter.data for parameter in parameters]
    try:
        for parameter, original in zip(parameters, originals):
            parameter.data = original.transpose(1, 2)
        yield
    finally:
        for parameter, original in zip(parameters, originals):
            parameter.data = original


@contextmanager
def checkpoint_loader_views(model: torch.nn.Module) -> Iterator[None]:
    """Expose loader layouts while preserving the inference tensor storage."""
    with ExitStack() as stack:
        for layer in _checkpoint_loader_layers(model):
            stack.enter_context(_checkpoint_weight_loader_view(layer))
        yield


def _reject_engram_parameters(model: torch.nn.Module) -> None:
    """Sparse HCCL cannot carry an Engram table update.

    Sparse patches apply in place with NaN masks, which cannot express an Engram row
    update and would leave the table on the checkpoint's values while every dense
    weight came from the trainer.
    """
    for parameter in model.parameters():
        if getattr(parameter, "engram_vocab_start", None) is not None:
            raise NotImplementedError(
                "Sparse HCCL does not support Engram weight updates; use the dense HCCL or NPU IPC backend"
            )


@dataclass
class SparseHCCLTrainerInitInfo(SparseNCCLTrainerInitInfo):
    backend: ClassVar[str] = "sparse_hccl"


class SparseHCCLWeightTransferEngine(SparseNCCLWeightTransferEngine):
    init_info_cls = HCCLWeightTransferInitInfo
    update_info_cls = SparseHCCLWeightTransferUpdateInfo
    model_update_group: "PyHcclCommunicator | None"

    def init_transfer_engine(self, init_info: HCCLWeightTransferInitInfo) -> None:
        self._validate_model_support()
        self.shutdown()
        with torch.npu.device(self.device):
            self.model_update_group = hccl_common.worker_init_process_group(
                init_info, self.parallel_config, torch.accelerator.current_device_index()
            )
        if init_info.use_load_plan:
            self.shutdown()
            raise NotImplementedError("Sparse HCCL does not support use_load_plan")

    def _validate_model_support(self) -> None:
        if self.parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError("Sparse HCCL does not support pipeline parallelism")
        if self.parallel_config.enable_eplb:
            raise NotImplementedError("Sparse HCCL does not support EPLB")
        if self.model_config.quantization is not None:
            raise NotImplementedError("Sparse HCCL requires unquantized floating-point weights")
        for layer in _checkpoint_loader_layers(self.model):
            _validate_checkpoint_weight_loader_view(layer)
        _reject_engram_parameters(self.model)
        for parameter in self.model.parameters():
            if parameter.device.type == "npu":
                import torch_npu

                if torch_npu.get_npu_format(parameter) not in (0, 2):
                    raise NotImplementedError("Sparse HCCL requires ND model weights (weight_nz_mode=0)")

    def update_weights(self, update_info: dict[str, Any]) -> None:
        # NOTE: Ascend transposes MoE weights for inference; temporarily expose the checkpoint loader layout
        # so upstream loading updates the existing storage correctly, then restore the inference views.
        with checkpoint_loader_views(self.model):
            # WARNING: The upstream receiver passes int32 indices to the checkpoint loader, whose bounds check
            # can reject valid indices for tensors with 2**31 elements. Pending an upstream bounds-check fix.
            super().update_weights(update_info)

    def shutdown(self) -> None:
        if self.model_update_group is not None:
            # NOTE: Upstream sparse engines only clear the communicator reference; explicitly destroy
            # the HCCL communicator here to release native resources before dropping the reference.
            self.model_update_group.close()
            self.model_update_group = None


class SparseHCCLTrainerWeightTransferEngine(SparseNCCLTrainerWeightTransferEngine):
    init_info_cls = SparseHCCLTrainerInitInfo
    model_update_group: "PyHcclCommunicator | None"

    @classmethod
    def trainer_init(
        cls,
        init_info: SparseNCCLTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> "SparseHCCLTrainerWeightTransferEngine":
        # Only newer upstream sparse trainers expose the load-plan option.
        if getattr(init_info, "use_load_plan", False):
            if not init_info.metadata:
                raise ValueError("Sparse HCCL use_load_plan requires metadata")
            raise NotImplementedError("Sparse HCCL does not support use_load_plan")

        return super().trainer_init(init_info, client=client, source=source)

    @staticmethod
    def _open_trainer_endpoint(init_info: SparseNCCLTrainerInitInfo) -> "PyHcclCommunicator":
        return hccl_common.trainer_init(init_info, rank=init_info.rank)

    def _broadcast_chunk(self, patches: list[SparseWeightPatch]) -> None:
        from vllm_ascend.worker.v2.utils import torch_cuda_wrapper

        # The HCCL receiver skips zero-length collectives.
        patches = [patch for patch in patches if patch.indices.numel()]
        if not patches:
            return
        # NOTE: Map the upstream torch.cuda.current_stream() call to NPU explicitly,
        # so standalone trainers do not depend on worker initialization.
        with torch_cuda_wrapper():
            super()._broadcast_chunk(patches)

    def _post_send_sync(self) -> None:
        if torch.npu.is_available():
            torch.npu.current_stream().synchronize()

    def shutdown(self) -> None:
        if self.model_update_group is not None:
            # NOTE: Upstream sparse engines only clear the communicator reference; explicitly destroy
            # the HCCL communicator here to release native resources before dropping the reference.
            self.model_update_group.close()
            self.model_update_group = None

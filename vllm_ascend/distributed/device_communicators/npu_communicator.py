#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import torch
import torch.distributed as dist
from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.device_communicators.int8_all_reduce import (
    QuantizedAllReduce,
)
from vllm_ascend.distributed.device_communicators.mxfp8_all_reduce import Mxfp8AllReduce


class _NpuAll2AllManager:
    """All2All-manager adapter for MC2 and MegaMoe fault tolerance.

    MC2 encodes the dead ranks in ``elastic_info``. MegaMoe keeps the original
    rank order and uses a mask in each captured symmetric buffer.
    """

    # MC2 kernels do not detect faults themselves; the mask is written
    # host-side by FT recovery, so a per-step query can never observe one.
    support_fault_tolerance = False

    def __init__(self, ep_world_size: int, device: torch.device | None = None) -> None:
        self._ep_world_size = ep_world_size
        self._device = device
        self._dead: set[int] = set()
        self._num_local_experts: int = 0
        self._mega_moe_buffers: list = []

        # elastic_info layout: [is_scaling_down, dense ep world size,
        #  shared_expert_rank_num, num_physical_experts] + table1(orig->dense)
        #  + table2(dense->orig). num_physical_experts is derived from the
        #  dead set and num_local_experts on every rebuild.
        if device is not None:
            size = 4 + 2 * ep_world_size
            self._elastic_info_host = torch.zeros(size, dtype=torch.int32)
            self._elastic_info = torch.zeros(size, dtype=torch.int32, device=device)

    @property
    def has_mega_moe_buffer(self) -> bool:
        return bool(self._mega_moe_buffers)

    @torch.inference_mode()
    def bind_mega_moe_buffer(self, buffer) -> None:
        """Initialize the mask before a graph captures the buffer's address."""
        if any(bound is buffer for bound in self._mega_moe_buffers):
            return
        if buffer.ep_world_size != self._ep_world_size:
            raise ValueError("[FT] MegaMoe and EP group sizes must match.")
        if not all(
            callable(getattr(buffer, method, None))
            for method in ("clean_mask_buffer", "update_mask_buffer", "get_local_buffer_tensor")
        ):
            raise RuntimeError("[FT] MegaMoe requires a cann_ops_transformer build with rank-mask support.")
        buffer.clean_mask_buffer()
        for rank in sorted(self._dead):
            buffer.update_mask_buffer(rank, True)
        self._mega_moe_buffers.append(buffer)

    @torch.inference_mode()
    def update_mask(self, rank: int, masked: bool = True) -> None:
        """Update the live-rank state and the backend's captured mask in place."""
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < self._ep_world_size:
            raise ValueError(f"EP rank must be in [0, {self._ep_world_size}), got {rank}.")
        if masked:
            self._dead.add(rank)
        else:
            self._dead.discard(rank)
        if self.has_mega_moe_buffer:
            for buffer in self._mega_moe_buffers:
                buffer.update_mask_buffer(rank, masked)
        else:
            self._rebuild_elastic_info()

    def query_active_mask(self) -> torch.Tensor:
        """Per-EP-rank mask (1=dead, 0=live) as a CPU tensor, matching the
        upstream mask-buffer convention.

        Built on CPU on purpose: this is called while a fault is being
        probed, when the NPU may be hung — any device op would fail.
        """
        mask = torch.zeros(self._ep_world_size, dtype=torch.int32)
        for rank in self._dead:
            mask[rank] = 1
        return mask

    def destroy(self) -> None:
        # The captured symmetric buffers belong to the MoE layers.
        self._mega_moe_buffers.clear()

    def query_fault(self) -> torch.Tensor:
        # MC2 has no in-kernel fault detection; faults surface as aborted ops.
        return torch.tensor(False)

    @torch.inference_mode()
    def clean_buffers(self) -> None:
        """Clear MegaMoe windows before the upstream retry replays dead ranks."""
        if self.has_mega_moe_buffer:
            for buffer in self._mega_moe_buffers:
                buffer.get_local_buffer_tensor(torch.uint8).zero_()
                buffer.clean_mask_buffer()
            self._dead.clear()

    def get_elastic_info(self) -> torch.Tensor:
        """The device elastic_info tensor for the next MC2 dispatch/combine."""
        return self._elastic_info

    def set_num_local_physical_experts(self, num_local_experts: int) -> None:
        """Record the physical expert slots per EP rank."""
        self._num_local_experts = num_local_experts

    def orig_to_dense_rank_table(self) -> torch.Tensor:
        """Map each original EP rank to its densified rank (-1 for dead ranks)."""
        table = torch.full((self._ep_world_size,), -1, dtype=torch.int32)
        alive = sorted(set(range(self._ep_world_size)) - self._dead)
        table[alive] = torch.arange(len(alive), dtype=torch.int32)
        return table

    def _rebuild_elastic_info(self) -> None:
        """Rebuild elastic_info from the dead set into the existing device
        tensor (never reallocates, so captured graphs stay valid)."""

        world_size = self._ep_world_size
        alive = sorted(set(range(world_size)) - self._dead)
        num_physical_experts = len(alive) * self._num_local_experts
        table1 = self.orig_to_dense_rank_table()
        table2 = torch.full((world_size,), -1, dtype=torch.int32)
        table2[: len(alive)] = torch.tensor(alive, dtype=torch.int32)
        self._elastic_info_host.copy_(
            torch.cat([torch.tensor([1, len(alive), 0, num_physical_experts], dtype=torch.int32), table1, table2])
        )
        self._elastic_info.copy_(self._elastic_info_host, non_blocking=True)


class NPUCommunicator(DeviceCommunicatorBase):
    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        device: torch.device | None = None,
        device_group: dist.ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        use_all2all: bool = False,
        tcp_store_group=None,
    ):
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
            use_all2all=use_all2all,
        )
        # TODO(hz): Refer to CudaCommunicator's implementation to integrate PyHcclCommunicator
        # init device according to rank
        # NOTE: keep the legacy behavior (bare device index) when no device
        # is passed by the regular (non-stateless) GroupCoordinator path.
        # StatelessGroupCoordinator passes a proper torch.device("npu:N").
        if device is None:
            self.device = torch.npu.current_device()
        # `tcp_store_group` is accepted for signature compatibility with
        # CudaCommunicator (StatelessGroupCoordinator passes it when
        # building standby DP/EP groups for elastic EP); HCCL P2P goes
        # through the device_group directly, so it is not stored.

        self.ca_comm = None
        # vLLM #53576 reads this CUDA-only communicator during graph capture.
        # Keep the shared coordinator protocol available without enabling the
        # FlashInfer PCIe IPC backend on NPU.
        self.fi_pcie_ipc_ar_comm = None
        # Only the EP group's instance is ever looked up (via the upstream
        # get_ep_all2all_manager()); the rest stay dormant.
        self.all2all_manager: _NpuAll2AllManager | None = _NpuAll2AllManager(dist.get_world_size(cpu_group), device)
        # Select the configured backend; defaults are MXFP8 on A5, INT8 on A2.
        # Both wrappers use payload/shape gates and the existing process group.
        try:
            quantized_cfg = get_ascend_config().quantized_all_reduce_config
        except RuntimeError:
            quantized_cfg = None
        self.quantized_ar: QuantizedAllReduce | Mxfp8AllReduce | None = None
        if quantized_cfg is not None and quantized_cfg.enable:
            if quantized_cfg.quant_dtype == "int8":
                self.quantized_ar = QuantizedAllReduce(
                    self.device_group, min_numel=quantized_cfg.min_numel, group_name=self.unique_name
                )
                if self.quantized_ar.supported:
                    logger.info_once(
                        "INT8 quantized all-reduce enabled (group=%s, min_numel=%d, max_q=%d).",
                        self.unique_name,
                        self.quantized_ar.min_numel,
                        self.quantized_ar.max_q,
                    )
            else:
                self.quantized_ar = Mxfp8AllReduce(
                    self.device_group,
                    min_numel=quantized_cfg.min_numel,
                    group_name=self.unique_name,
                )
                if self.quantized_ar.supported:
                    logger.info_once(
                        "MXFP8 AllToAll quantized all-reduce enabled "
                        "(group=%s, min_numel=%d, dequant_dtype=bf16, sum_output_dtype=bf16).",
                        self.unique_name,
                        self.quantized_ar.min_numel,
                    )

    def retire_device_collectives(self) -> DeviceCommunicatorBase:
        # vLLM #68132 retires DP, EP and optionally EPLB after redistribution.
        # Only EP owns a live MC2/MegaMoe mask. Its transport uses a separate
        # MC2 group, so the mask survives retirement of the EP device group.
        manager = self.all2all_manager
        if isinstance(manager, _NpuAll2AllManager):
            if self.is_ep_communicator:
                # Advertise recovery only at handoff, not at runner init where
                # this flag would enable per-step hardware fault polling.
                manager.support_fault_tolerance = True
            else:
                self.all2all_manager = None
        return super().retire_device_collectives()

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        if self.quantized_ar is not None and self.world_size > 1:
            return self.quantized_ar.all_reduce(input_)
        # vLLM registers all_reduce as an out-of-place custom op.
        return super().all_reduce(input_.clone())

    def _hccl_backend(self):
        """Return the ProcessGroupHCCL backend of the device group.

        vLLM's stateless groups are registered in torch.distributed by
        name only (not in ``_world.pg_group_ranks``), so
        ``torch.distributed.send/recv/broadcast/isend/irecv`` would raise
        "Group ... is not registered" -- and would also misinterpret
        group-local ranks as global ranks. Calling the backend directly
        bypasses both, mirroring how CudaCommunicator routes P2P and
        broadcast through pynccl.
        """
        if self.device_group is None:
            raise ValueError("No HCCL device group found")
        return self.device_group._get_backend(torch.device("npu"))

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way"""
        """NOTE: `dst` is the local rank of the destination rank."""
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        # pg bind signature: send(tensors: Sequence[Tensor], dst, tag)
        self._hccl_backend().send([tensor], dst, 0).wait()

    def recv(self, size: torch.Size, dtype: torch.dtype, src: int | None = None) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size
        tensor = torch.empty(size, dtype=dtype, device=self.device)
        self._hccl_backend().recv([tensor], src, 0).wait()
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast a tensor from source rank to all ranks."""
        if self.world_size == 1:
            return tensor
        # pg bind overload: broadcast(tensor: Tensor, root) -> Work
        self._hccl_backend().broadcast(tensor, src).wait()
        return tensor

    def batch_isend_irecv(self, p2p_ops: list):
        """Batch point-to-point ops over the (possibly stateless) HCCL group.

        Delegates to ProcessGroupHCCL's native
        ``batch_isend_irecv(op_types, tensors, remote_ranks)``. Manually
        looping async ``send``/``recv`` calls does NOT work: each op lazily
        creates its own HCCL comm via rootInfo exchange, and with more than
        one op in flight (any bidirectional pattern, or a ring exchange)
        that per-op comm creation fails with EI0015 (rootInfo detect
        timeout) or EI0005 (inconsistent arguments) -- verified on
        910 with the netloader-style stateless groups, where single
        unidirectional send/recv pairs work but manual batches never do.
        The native batch API creates one comm for the whole batch, which
        is the HCCL equivalent of ncclGroupStart/End batching used by
        CudaCommunicator.batch_isend_irecv.

        Ops carry group-local peer ranks (``op.group_peer``), matching the
        native API's rank semantics; stateless groups are not in
        torch.distributed's ``_world`` registry, so
        torch.distributed.batch_isend_irecv would raise "Group ... is not
        registered" anyway.
        """
        backend = self._hccl_backend()
        op_types: list[str] = []
        tensors: list[torch.Tensor] = []
        remote_ranks: list[int] = []
        for op in p2p_ops:
            if op.op is torch.distributed.isend:
                op_types.append("isend")
                # HCCL reads the send buffer as-is; hand it contiguous
                # memory (no-op for already-contiguous tensors).
                tensors.append(op.tensor.contiguous())
            elif op.op is torch.distributed.irecv:
                op_types.append("irecv")
                # Never copy recv buffers: data must land in op.tensor.
                assert op.tensor.is_contiguous(), "Recv buffer must be contiguous"
                tensors.append(op.tensor)
            else:
                raise ValueError(f"Unsupported p2p op: {op.op}")
            remote_ranks.append(op.group_peer)
        backend.batch_isend_irecv(op_types, tensors, remote_ranks).wait()

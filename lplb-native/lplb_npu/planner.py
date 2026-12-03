# SPDX-License-Identifier: MIT
# This file is part of the LPLB NPU port; see the LICENSE file in the repository root.

"""Single-machine compatibility adapter of ``lplb.Planner``.

The adapter keeps the call contract of the CUDA implementation
(``lplb/planner.py``, LPLB commit 0490f79) but replaces the NVRTC-compiled
``CompiledSolver`` with the two direct-launch kernels of this package:

* :meth:`Planner.count_workload` -> :func:`lplb_npu.count_idx`
* :meth:`Planner.weighted_select_target` -> :func:`lplb_npu.map_idx`
* :meth:`Planner.solve_probs` -> :func:`lplb_npu.solve`

Deliberate differences from the CUDA class, all implied by the confirmed
single-machine constraint:

* No ``torch.distributed`` process group is accepted at construction time:
  ``ep_size`` is required and no workload all-reduce is performed.
* The redundancy topology (``r2o``/``o2r``/``phy2log``) is kept as CPU
  ``int32`` tensors.  Single-machine Phase 1 always builds it from
  ``redundant_to_original`` without a workload history, so no device copy is
  needed at construction time; the kernel arguments are materialised on the
  device of the input indices on first use and cached there.
* The block size passed to the kernels is the fixed ``BLOCK_DIM = 256`` of the
  reference implementation (also the default ``block_dim`` of the operators).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Optional

import torch


#: Alignment granularity of the kernel segment split (CUDA ``blockDim.x``).
BLOCK_DIM = 256
#: ``n_sms`` used when the caller omits it (single Ascend910_9382, 24 AI cores).
DEFAULT_N_SMS = 24

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REFERENCE_EPLB_PATH = _REPO_ROOT / 'lplb' / 'eplb.py'
_REFERENCE_EPLB_MODULE = '_lplb_npu_adapter_reference_eplb'


def _reference_eplb() -> ModuleType:
    """Load the read-only ``lplb/eplb.py`` by path.

    ``import lplb.eplb`` is not usable here because ``lplb/__init__.py``
    imports the CUDA extension ``lplb._cpp``, which does not exist on this
    machine.  Bytecode writing stays disabled so the target repository is not
    modified by running the adapter.
    """
    module = sys.modules.get(_REFERENCE_EPLB_MODULE)
    if module is not None:
        return module
    if not _REFERENCE_EPLB_PATH.is_file():
        raise RuntimeError(
            f'rebalance_experts reference not found at {_REFERENCE_EPLB_PATH}; '
            'the workload-driven remapping is only available from a source tree'
        )
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(_REFERENCE_EPLB_MODULE, _REFERENCE_EPLB_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f'cannot load reference module {_REFERENCE_EPLB_PATH}')
        module = importlib.util.module_from_spec(spec)
        sys.modules[_REFERENCE_EPLB_MODULE] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def _resolve_n_sms(n_sms: Optional[int]) -> int:
    """Return the effective ``n_sms`` (``None`` means :data:`DEFAULT_N_SMS`)."""
    if n_sms is None:
        return DEFAULT_N_SMS
    value = int(n_sms)
    if value <= 0:
        raise ValueError(f'n_sms must be positive, got {value}')
    return value


class Planner:
    """Single-machine stand-in for ``lplb.Planner`` (count/map/solve)."""

    def __init__(
        self,
        redundant_to_original: torch.Tensor,
        n_routed_experts: int,
        n_logical_routed_experts: int,
        ep_size: Optional[int] = None,
        group: Optional[object] = None,
    ) -> None:
        """Build the adapter and the default redundancy topology.

        Args:
            redundant_to_original: ``[group_size, num_redundants]`` mapping from
                redundant experts to their original indices (CPU or NPU).
            n_routed_experts: Number of physical routed experts (with redundants).
            n_logical_routed_experts: Number of logical routed experts.
            ep_size: Number of EP ranks; required on a single machine.
            group: Ignored, kept for signature compatibility with the CUDA
                class.  ``torch.distributed`` is not used by this port.
        """
        if ep_size is None:
            raise ValueError(
                'ep_size must be provided: the NPU adapter is single-machine and does '
                'not infer it from a torch.distributed process group'
            )
        del group

        self.r2o = redundant_to_original.detach().to(dtype=torch.int32, device='cpu').contiguous()
        if self.r2o.dim() != 2:
            raise ValueError(
                f'redundant_to_original must be 2-D, got shape {tuple(self.r2o.shape)}'
            )
        self.o2r = self.r2o.argsort(dim=0).int().contiguous()
        self.group_size, self.num_redundants = self.r2o.shape[0], self.r2o.shape[1]

        self.n_routed_experts = int(n_routed_experts)
        self.n_logical_routed_experts = int(n_logical_routed_experts)
        self.ep_size = int(ep_size)
        self.n_group = self.ep_size // self.group_size

        self.n_local_routed_experts = self.n_routed_experts // self.ep_size
        self.n_local_logical_routed_experts = self.n_logical_routed_experts // self.ep_size
        self.combined_redundant_experts = (
            self.n_local_routed_experts - self.n_local_logical_routed_experts
        ) // self.num_redundants

        self.phy2log: torch.Tensor
        self.log2phy: torch.Tensor
        self.logcnt: torch.Tensor
        self._device_topology: dict[
            tuple[str, Optional[int]], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._device_r2o: dict[tuple[str, Optional[int]], torch.Tensor] = {}
        self.update_redundancy_mapping()

    # ------------------------------------------------------------------
    # topology
    # ------------------------------------------------------------------
    def update_redundancy_mapping(
        self,
        workload: Optional[torch.Tensor] = None,
        num_nodes: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Port of ``Planner.update_redundancy_mapping`` (planner.py L115-182).

        Args:
            workload: Optional ``(n_logical_routed_experts,)`` workload history.
                ``None`` keeps the identity logical mapping used by Phase 1.
            num_nodes: Node count forwarded to ``rebalance_experts``; single
                machine defaults to 1.

        Returns:
            ``(phy2log, log2phy, logcnt)`` as CPU ``int32`` tensors.
        """
        workload_cpu: Optional[torch.Tensor] = None
        if workload is None:
            nored_phy2log = torch.arange(self.n_logical_routed_experts, dtype=torch.int32)
        else:
            workload_cpu = workload.detach().to(dtype=torch.float32, device='cpu').reshape(-1)
            if workload_cpu.numel() != self.n_logical_routed_experts:
                raise ValueError(
                    f'workload must have {self.n_logical_routed_experts} entries, '
                    f'got {workload_cpu.numel()}'
                )
            reference = _reference_eplb()
            nored_phy2log = (
                reference.rebalance_experts(  # type: ignore[attr-defined]
                    workload_cpu.reshape(1, -1),
                    self.n_logical_routed_experts,
                    self.n_group,
                    max(1, int(num_nodes)),
                    self.ep_size,
                )[0]
                .squeeze(0)
                .to(dtype=torch.int32)
                .cpu()
            )
        nored_phy2log = nored_phy2log.reshape(
            self.n_group,
            self.group_size,
            self.n_local_logical_routed_experts,
        )
        if workload_cpu is not None:
            order = workload_cpu[nored_phy2log.long()].argsort(dim=-1, descending=True)
            nored_phy2log = nored_phy2log.gather(dim=-1, index=order)

        tored_log_ori = nored_phy2log[
            :, :, : self.combined_redundant_experts * self.num_redundants
        ].reshape(
            self.n_group,
            self.group_size,
            self.combined_redundant_experts,
            self.num_redundants,
        )
        tored_log_dup = tored_log_ori.gather(
            dim=1,
            index=self.r2o.long().unsqueeze(1).expand_as(tored_log_ori),
        )
        phy2log = torch.cat([nored_phy2log, tored_log_dup.flatten(2)], dim=-1).flatten()
        if phy2log.numel() != self.n_routed_experts:
            raise ValueError(
                f'phy2log has {phy2log.numel()} entries, expected {self.n_routed_experts}'
            )

        log2phy: list[list[int]] = [[] for _ in range(self.n_logical_routed_experts)]
        # Transpose phy2log before inserting so that original experts precede copies.
        for phy_local, logs in enumerate(phy2log.reshape(self.ep_size, -1).T):
            for phy_ep_rank, log in enumerate(logs.tolist()):
                log2phy[int(log)].append(phy_ep_rank * self.n_local_routed_experts + phy_local)

        logcnt = torch.tensor([len(item) for item in log2phy], dtype=torch.int32)
        max_logcnt = int(logcnt.max())
        log2phy_tensor = torch.tensor(
            [item + [-1] * (max_logcnt - len(item)) for item in log2phy],
            dtype=torch.int32,
        )

        self.phy2log = phy2log
        self.log2phy = log2phy_tensor
        self.logcnt = logcnt
        self._device_topology.clear()
        self._device_r2o.clear()
        return self.phy2log, self.log2phy, self.logcnt

    def _topology_on(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(o2r, phy2log)`` as contiguous ``int32`` tensors on ``device``."""
        key = (device.type, device.index)
        cached = self._device_topology.get(key)
        if cached is None:
            cached = (
                self.o2r.to(device=device, dtype=torch.int32).contiguous(),
                self.phy2log.to(device=device, dtype=torch.int32).contiguous(),
            )
            self._device_topology[key] = cached
        return cached

    def _r2o_on(self, device: torch.device) -> torch.Tensor:
        """Return ``r2o`` as a contiguous ``int32`` tensor on ``device``."""
        key = (device.type, device.index)
        cached = self._device_r2o.get(key)
        if cached is None:
            cached = self.r2o.to(device=device, dtype=torch.int32).contiguous()
            self._device_r2o[key] = cached
        return cached

    # ------------------------------------------------------------------
    # operators (kernel-backed)
    # ------------------------------------------------------------------
    def count_workload(
        self,
        idx: torch.Tensor,
        n_sms: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Count logical experts; ``n_sms`` defaults to 24 on this machine."""
        return torch.ops.lplb_npu.count_idx(idx, _resolve_n_sms(n_sms), BLOCK_DIM)

    def solve_probs(
        self,
        workload: torch.Tensor,
        avail_counter: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Port of ``Planner.solve_probs`` (planner.py L196-217), single machine.

        The workload is viewed as ``(n_group, group_size, n_local_logical)``,
        exactly as the reference does; the ``ep_group`` all-reduce is skipped
        because the adapter is single machine (``ep_group`` is never set).

        Args:
            workload: ``int32`` workload statistics with ``n_logical`` elements.
            avail_counter: ``int32`` counter with one element, accumulated in
                place by the number of groups with an available solution.

        Returns:
            ``(probs, global_workload)`` from :func:`lplb_npu.solve`; ``probs``
            has shape ``(n_group, group_size, num_redundants)``.
        """
        workload = workload.view(
            self.n_group,
            self.group_size,
            self.n_local_logical_routed_experts,
        )
        return torch.ops.lplb_npu.solve(
            workload,
            self._r2o_on(workload.device),
            self._topology_on(workload.device)[1],
            avail_counter,
        )

    def weighted_select_target(
        self,
        idx: torch.Tensor,
        o_weight: torch.Tensor,
        local_workload_by_sm: torch.Tensor,
        n_sms: Optional[int] = None,
    ) -> torch.Tensor:
        """Map logical experts to physical experts; ``n_sms`` defaults to 24."""
        effective_n_sms = _resolve_n_sms(n_sms)
        o2r, phy2log = self._topology_on(idx.device)
        return torch.ops.lplb_npu.map_idx(
            idx,
            o_weight,
            local_workload_by_sm,
            o2r,
            phy2log,
            effective_n_sms,
            BLOCK_DIM,
        )

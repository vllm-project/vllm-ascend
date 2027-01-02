# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import wraps

from vllm.config import VllmConfig
from vllm.config.parallel import ParallelConfig
from vllm.logger import logger

from vllm_ascend.utils import enable_sfa


def _use_sequence_parallel_moe(self: ParallelConfig) -> bool:
    """Enable MoE sequence parallelism for TP/EP topologies, including DP=1."""
    return (
        self.all2all_backend
        in (
            "allgather_reducescatter",
            "deepep_high_throughput",
            "deepep_low_latency",
            "deepep_v2",
            "flashinfer_nvlink_one_sided",
            "mori_high_throughput",
            "mori_low_latency",
            "nixl_ep",
        )
        and self.enable_expert_parallel
        and self.tensor_parallel_size > 1
    )


# Upstream additionally requires data_parallel_size > 1. On Ascend, FlashComm
# supports the TP/EP, DP=1 topology and still needs SP's rank-local token layout.
ParallelConfig.use_sequence_parallel_moe = property(_use_sequence_parallel_moe)


_LEGACY_Q_TP = "_ascend_legacy_q_tp"

if hasattr(ParallelConfig, "apply_deprecated_dcp_q_replicate"):
    from vllm.config import ModelConfig, ParallelGroup

    # TODO(vllm-project/vllm#71466, vllm-project/vllm-ascend#29479): Drop this
    # wrapper and the platform cleanup when upstream removes the legacy options
    # or checks platform support before translating them. Only the full
    # VllmConfig tells us whether LoRA is enabled.
    _apply_deprecated_dcp_q_replicate = ParallelConfig.apply_deprecated_dcp_q_replicate

    @wraps(_apply_deprecated_dcp_q_replicate)
    def _track_legacy_q_proj(self: ParallelConfig, model: ModelConfig) -> None:
        groups = self.tensor_parallel_group_sizes
        had_q_proj = ParallelGroup.Q_PROJ in groups
        _apply_deprecated_dcp_q_replicate(self, model)
        q_tp = groups.get(ParallelGroup.Q_PROJ, self.tensor_parallel_size)
        if not had_q_proj and q_tp < self.tensor_parallel_size:
            self.__dict__[_LEGACY_Q_TP] = q_tp

    ParallelConfig.apply_deprecated_dcp_q_replicate = _track_legacy_q_proj


def resolve_legacy_dcp_q_replicate(vllm_config: VllmConfig) -> None:
    """Fall back before group creation, preserving explicit -tp.q_proj overrides."""
    parallel = vllm_config.parallel_config
    legacy_q_tp = parallel.__dict__.pop(_LEGACY_Q_TP, None)
    if legacy_q_tp is None or parallel.tensor_parallel_group_sizes.get(ParallelGroup.Q_PROJ) != legacy_q_tp:
        return
    if enable_sfa(vllm_config) or vllm_config.lora_config is not None:
        logger.warning_once("Ascend does not support legacy DCP Q replication with SFA or LoRA. Using regular TP.")
        # Full TP prevents model defaults from enabling replication again.
        parallel.tensor_parallel_group_sizes[ParallelGroup.Q_PROJ] = parallel.tensor_parallel_size

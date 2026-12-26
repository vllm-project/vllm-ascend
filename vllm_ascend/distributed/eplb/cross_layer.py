# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Opt-in cross-layer EPLB for V2 eager execution and full decode graphs."""

from typing import Any

import torch
from vllm.distributed import get_ep_group, get_eplb_group
from vllm.logger import logger

from vllm_ascend.distributed.eplb.eplb_state import _EPLB_CLOSE_TIMEOUT_SECONDS, AscendEplbState
from vllm_ascend.distributed.eplb.online import OnlineReplicas
from vllm_ascend.distributed.eplb.replica_budget import WarmupBudget


class CrossLayerEplbState(AscendEplbState):
    """Balance shared slots and optionally exchange primaries between ranks."""

    def __init__(
        self,
        parallel_config: Any,
        device: torch.device,
        policy: Any,
        rows: list[list[int]],
        warmup: WarmupBudget,
        *,
        allow_primary_migration: bool = False,
    ):
        super().__init__(parallel_config, device, policy)
        # Ascend's dynamic model state also holds per-layer routing records.
        self._static_model_state_cls = self.model_state_cls
        self._online: OnlineReplicas | None = None
        self._rows = rows
        self.warmup_budget = warmup
        self.allow_primary_migration = allow_primary_migration

    def enable_online_replicas(self) -> None:
        """Collect the STAIR window on the same slots used for loading."""
        if self._online is not None:
            raise RuntimeError("Cross-layer EPLB is already active")
        if len(self.model_states) != 1:
            raise ValueError("Cross-layer EPLB requires exactly one target model")
        # Load statistics use the registered model's config hash as their key.
        self._target_key = next(iter(self.model_states))
        model_state = self.model_states[self._target_key]
        group = get_eplb_group()
        if group.world_size != get_ep_group().world_size or group.rank_in_group != get_ep_group().rank_in_group:
            raise ValueError("Online EPLB requires identical EP and EPLB rank order")
        self._online = OnlineReplicas(
            model_state,
            self._rows,
            group.cpu_group,
            warmup=self.warmup_budget,
            allow_primary_migration=self.allow_primary_migration,
        )
        self._online.install()
        self._online.start_async()
        self._rows = []
        config = self.parallel_config.eplb_config
        self.expert_rearrangement_step = 0
        self.expert_rearrangement_step_interval = config.step_interval
        self.expert_load_window_size = min(config.window_size, config.step_interval)
        self.expert_load_window_step = 0
        buffer = model_state.expert_load_pass
        model_state.expert_load_window = buffer.new_zeros((self.expert_load_window_size, *buffer.shape))
        model_state._allgather_physical_map = model_state.physical_to_logical_map.clone()
        self._initialize_load_stats_state(model_state)
        self._update_layer_should_record(log_stats=config.log_balancedness)
        logger.info(
            "Online cross-layer EPLB rank=%d budget=%d staging_slots=%d interval=%d window=%d",
            group.rank_in_group,
            self._online.budget,
            self._online.staging,
            config.step_interval,
            self.expert_load_window_size,
        )

    def step(self, is_dummy: bool = False, is_profile: bool = False, log_stats: bool = False) -> None:
        super().step(is_dummy=is_dummy, is_profile=is_profile, log_stats=log_stats)
        # Include dummy steps. Idle DP ranks must vote on the same iteration.
        online = self._online
        if not is_profile and not self._suspended and online is not None and online.pending is not None:
            if online.poll(get_ep_group().cpu_group):
                self._discard_samples_from_old_mapping()
                self._has_fresh_recorded_load = False

    def drain_async(self) -> None:
        if self._online is not None:
            self._online.drain(_EPLB_CLOSE_TIMEOUT_SECONDS)
        super().drain_async()

    def stop_async_loop(self) -> None:
        if self._online is not None:
            self._online.close(_EPLB_CLOSE_TIMEOUT_SECONDS)
        super().stop_async_loop()

    def rearrange(
        self,
        is_profile: bool = False,
        rank_mapping: dict[int, int] | None = None,
    ) -> torch.Tensor | None:
        if self._suspended or self._online is None or is_profile or rank_mapping is not None:
            return None
        if self._online.pending is not None or not self._has_global_fresh_recorded_load():
            return None

        stats = self.collect_global_load_stats()
        if stats is not None:
            sample = stats.get(self._target_key)
            if sample is None:
                # A missing target is unexpected. Allow a retry at the next interval.
                return None
            self._online.rebalance(sample.values, sample.sample_counts)
            self._discard_samples_from_old_mapping()
        # An empty window or a valid evaluation with no moves still consumes freshness.
        self._has_fresh_recorded_load = False
        return None

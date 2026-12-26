# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from vllm.distributed import get_ep_group
from vllm.distributed.eplb import eplb_state as _eplb_state
from vllm.distributed.eplb.policy import DefaultEplbPolicy
from vllm.logger import logger
from vllm.model_executor.models.interfaces import (
    SupportsMultiModal,
    get_mixture_of_experts_model,
    is_mixture_of_experts,
)
from vllm.v1.worker.gpu.eplb_utils import (
    EPLBController,
    draft_model_supports_eplb,
    eplb_draft_model_name,
)

from vllm_ascend.ascend_config import EplbConfig
from vllm_ascend.device.hardware_profile import MoECommPolicy, get_current_hardware_profile
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState, _get_pp_topology
from vllm_ascend.distributed.eplb.placement import (
    ACTIVE_STATIC_CONTROLLER,
    apply_static_rows_to_model,
    read_static_placement_snapshot,
    slice_static_role_rows,
    verify_static_draft_bound,
)
from vllm_ascend.distributed.eplb.policy.factory import create_eplb_policy
from vllm_ascend.patch.platform.patch_eplb import _clear_auto_selected, resolve_ascend_eplb_communicator
from vllm_ascend.utils import vllm_version_is


def is_eplb_load_collection_phase_matched(
    load_collection_phase: str,
    batch_has_prefill: bool,
) -> bool:
    """Return whether the batch belongs to the configured collection phase."""
    if load_collection_phase == "all":
        return True
    batch_phase = "prefill" if batch_has_prefill else "decode"
    return load_collection_phase == batch_phase


def _unwrap_moe(model: nn.Module) -> nn.Module:
    if not is_mixture_of_experts(model) and isinstance(model, SupportsMultiModal):
        return model.get_language_model()
    return model


class AscendEPLBController(EPLBController):
    """Construct Ascend state and apply phase-filtered or static EPLB placement."""

    # Initialized by the upstream constructor; mypy cannot see it because
    # the parent module is skipped, and both prepare_forward and suppress()
    # read it.
    suppressed: bool

    def __init__(
        self,
        parallel_config: Any,
        device: torch.device,
        ascend_eplb_config: EplbConfig | None = None,
    ) -> None:
        super().__init__(parallel_config, device)
        ascend_eplb_config = ascend_eplb_config or EplbConfig()
        self.load_collection_phase = ascend_eplb_config.load_collection_phase
        self.expert_placement_path = ascend_eplb_config.expert_placement_path
        self.mode = ascend_eplb_config.mode
        self.allow_primary_migration = ascend_eplb_config.allow_primary_migration
        self._joint_z_score = ascend_eplb_config.stair_config.z_score if self.allow_primary_migration else None
        # The communicator choice needs one binding class on every EPLB rank,
        # so reach a group consensus before the policy or state is built.
        self.eplb_policy = None
        if self.mode in ("static", "cross_layer"):
            _clear_auto_selected(parallel_config.eplb_config)
            if self.mode == "cross_layer":
                self.eplb_policy = create_eplb_policy("stair", ascend_eplb_config.stair_config)
        elif parallel_config.enable_eplb:
            stair_config = resolve_ascend_eplb_communicator(parallel_config, ascend_eplb_config)
            self.eplb_policy = create_eplb_policy(parallel_config.eplb_config.policy, stair_config)
        self._load_collection_phase_matched = True
        self._snapshot: dict[str, Any] | None = None
        self._spec_config: Any | None = None
        self._draft_bound = False
        self._idle_dummy_recording = False

    def prepare_load(self) -> None:
        self.state = None
        self._has_registered_models = False
        self._snapshot = None
        self._spec_config = None
        self._draft_bound = False
        enabled = self.parallel_config.enable_eplb
        ACTIVE_STATIC_CONTROLLER.set(self if enabled and self.mode in ("static", "cross_layer") else None)
        if enabled and self.mode == "cross_layer":
            # One addressable suffix per rank. Padding shares an existing weight until activated.
            self.parallel_config.eplb_config.num_redundant_experts = get_ep_group().world_size
        if enabled and self.mode == "dynamic":
            self.state = AscendEplbState(self.parallel_config, self.device, self.eplb_policy)
            if self.expert_placement_path is not None:
                self.state.enable_placement_export(self.expert_placement_path)

    def maybe_start_async_loop(
        self,
        eplb_models_added: bool,
        load_dummy_weights: bool = False,
    ) -> None:
        ACTIVE_STATIC_CONTROLLER.set(None)
        if self.mode == "cross_layer":
            from vllm_ascend.distributed.eplb.cross_layer import CrossLayerEplbState

            if not isinstance(self.state, CrossLayerEplbState):
                raise RuntimeError("Cross-layer EPLB requires a registered MoE model")
            self.state.enable_online_replicas()
            return
        if self.mode == "static":
            if not load_dummy_weights and self._snapshot is not None:
                _, pp_size, pp_cpu_group = _get_pp_topology()
                verify_static_draft_bound(
                    self._snapshot,
                    self._draft_bound,
                    get_ep_group().cpu_group,
                    pp_cpu_group if pp_size > 1 else None,
                )
                logger.info(
                    "Ascend static EPLB placement loaded: target_layers=%d draft_layers=%d",
                    len(self._snapshot["target"]["physical_to_logical_map"]),
                    len(self._snapshot["draft"]["physical_to_logical_map"]) if "draft" in self._snapshot else 0,
                )
            self._snapshot = None
            self._spec_config = None
            return
        if not load_dummy_weights and self.state is not None and self.expert_placement_path is not None:
            self.state.setup_pp_placement_export()
        super().maybe_start_async_loop(eplb_models_added, load_dummy_weights)

    def set_batch_phase(self, batch_has_prefill: bool) -> None:
        self._load_collection_phase_matched = is_eplb_load_collection_phase_matched(
            self.load_collection_phase,
            batch_has_prefill,
        )

    def bind_model_for_static_load(self, model: nn.Module, vllm_config: Any, model_config: Any) -> None:
        if self.mode == "dynamic" or not vllm_config.parallel_config.enable_eplb:
            return
        moe_model = get_mixture_of_experts_model(_unwrap_moe(model))
        has_layers = moe_model is not None and bool(getattr(moe_model, "moe_layers", ()))
        ep_group = get_ep_group()
        ubatches = int(getattr(self.parallel_config, "num_ubatches", 1) or 1)
        if getattr(vllm_config.load_config, "load_format", None) == "dummy":
            if has_layers:
                assert moe_model is not None
                initial = list(
                    _eplb_state.EplbState.build_initial_global_physical_to_logical_map(
                        moe_model.num_routed_experts,
                        moe_model.num_redundant_experts,
                        ep_group.world_size,
                    )
                )
                apply_static_rows_to_model(
                    moe_model,
                    [initial] * len(moe_model.moe_layers),
                    ep_group.world_size,
                    ep_group.rank_in_group,
                    self.device,
                    num_ubatches=ubatches,
                )
            return

        spec_config = getattr(vllm_config, "speculative_config", None) or self._spec_config
        is_draft = (
            spec_config is not None and model_config is getattr(spec_config, "draft_model_config", None)
        ) or getattr(model_config, "runner_type", None) == "draft"
        if self.mode == "cross_layer":
            # No draft or second target may reuse this checkpoint binding.
            ACTIVE_STATIC_CONTROLLER.set(None)
            if is_draft or not has_layers or moe_model.num_redundant_experts != ep_group.world_size:
                raise ValueError("Cross-layer EPLB requires one suffix per EP rank on the target MoE model")
            from vllm.config.compilation import CUDAGraphMode

            from vllm_ascend.distributed.eplb.cross_layer import CrossLayerEplbState
            from vllm_ascend.distributed.eplb.online import initial_online_layout
            from vllm_ascend.distributed.eplb.replica_budget import WarmupBudget
            from vllm_ascend.quantization.quant_type import QuantType

            schemes = {
                getattr(getattr(layer, "routed_experts", layer), "quant_type", None) for layer in moe_model.moe_layers
            }
            if not schemes.issubset({QuantType.W4A8, QuantType.W8A8}):
                raise ValueError("Cross-layer EPLB requires W4A8 or W8A8 expert weight lists")
            rows = initial_online_layout(len(moe_model.moe_layers), moe_model.num_logical_experts, ep_group.world_size)
            compilation = getattr(vllm_config, "compilation_config", None)
            warmup = WarmupBudget.for_model(
                vllm_config,
                model_config,
                self.load_collection_phase,
                ",".join(sorted(map(str, schemes))),
                len(rows),
                moe_model.num_logical_experts,
                ep_group.world_size,
                z_score=self._joint_z_score,
                graph=getattr(compilation, "cudagraph_mode", None) == CUDAGraphMode.FULL_DECODE_ONLY,
            )
            rows = warmup.bind_primaries(rows, ep_group.cpu_group)
            self.state = CrossLayerEplbState(
                self.parallel_config,
                self.device,
                self.eplb_policy,
                rows,
                warmup,
                allow_primary_migration=self.allow_primary_migration,
            )
            model_name: str | None = None
        elif is_draft:
            if not has_layers or (
                spec_config is not None
                and (
                    getattr(spec_config, "prefill_context_kv_only", False)
                    or not draft_model_supports_eplb(spec_config, moe_model)
                )
            ):
                return
            if self._snapshot is None:
                raise RuntimeError("Static EPLB draft model cannot load before the target snapshot")
            rows = slice_static_role_rows(self._snapshot, "draft", moe_model, ep_group.cpu_group)
            model_name = eplb_draft_model_name(model_config)
            self._draft_bound = True
        else:
            assert self.expert_placement_path is not None
            self._spec_config = spec_config
            pp_rank, pp_size, pp_cpu_group = _get_pp_topology()
            if pp_size > 1 and pp_cpu_group is None:
                raise RuntimeError("PP CPU group is required for multi-stage static EPLB.")
            pp_group = pp_cpu_group if pp_size > 1 else None
            self._snapshot = read_static_placement_snapshot(
                self.expert_placement_path, ep_group.cpu_group, pp_group, pp_rank
            )
            rows = slice_static_role_rows(self._snapshot, "target", moe_model, ep_group.cpu_group, pp_group, pp_rank)
            model_name = None
        if rows:
            if getattr(self.parallel_config.eplb_config, "log_balancedness", False) and self.state is None:
                # Main eagerly constructs a policy. Static logging only records load.
                policy = DefaultEplbPolicy()
                self.state = AscendEplbState(self.parallel_config, self.device, policy)
            apply_static_rows_to_model(
                moe_model,
                rows,
                ep_group.world_size,
                ep_group.rank_in_group,
                self.device,
                num_ubatches=ubatches,
                log_state=self.state,
                model_config=model_config,
                model_name=model_name,
                cross_layer=self.mode == "cross_layer",
            )
            if self.state is not None:
                self._has_registered_models = True

    def maybe_register_model(self, model: nn.Module, model_config: Any, *args: Any, **kwargs: Any) -> bool:
        if self.mode in ("static", "cross_layer"):
            return bool(self.state is not None and self._has_registered_models)
        return super().maybe_register_model(model, model_config, *args, **kwargs)

    def maybe_register_speculator(
        self,
        speculator: Any | None,
        speculative_config: Any | None,
        load_dummy_weights: bool,
    ) -> bool:
        if self.mode in ("static", "cross_layer"):
            if self.state is not None and self._draft_bound and speculator is not None and not load_dummy_weights:
                speculator.set_eplb_state(self.state)
                return True
            return False
        # The upstream controller checks target EPLB, which can differ from
        # the replicated draft's setting.
        if speculator is not None:
            draft_vllm_config = getattr(speculator, "draft_vllm_config", None)
            draft_parallel_config = (
                draft_vllm_config.parallel_config
                if draft_vllm_config is not None
                else speculator.vllm_config.parallel_config
            )
            if not draft_parallel_config.enable_eplb:
                return False
        return super().maybe_register_speculator(speculator, speculative_config, load_dummy_weights)

    def prepare_forward(
        self,
        model_config: Any,
        num_unpadded_tokens: int,
        ubatch_slices: list | None = None,
        has_prefill: bool = False,
    ) -> None:
        state = self.state
        if state is None or not self.parallel_config.enable_eplb:
            return
        if not vllm_version_is("0.35.0"):
            state.set_step_kind(has_prefill)
        supports_allgather = get_current_hardware_profile().moe_comm_policy is MoECommPolicy.CAPACITY_AND_WORLD_SIZE
        if not state.uses_custom_load_stats or supports_allgather:
            state.prepare_forward(model_config, num_unpadded_tokens, ubatch_slices)
            if not supports_allgather and self.mode == "dynamic" and self.expert_placement_path is None:
                return
        if supports_allgather:
            state._uses_phase_filter = self.mode != "static" and self.load_collection_phase != "all"
            if state.allgather_record_tensor is not None:
                state.allgather_record_tensor.fill_(-1)
        # AllGather needs source validity; other paths use operator counts.
        if state.should_record_tensor is not None:
            is_sampling = state._should_record_current_step(log_stats=self.parallel_config.eplb_config.log_balancedness)
            phase_matched = True if self.mode == "static" else self._load_collection_phase_matched
            should_record = not self.suppressed and is_sampling and phase_matched
            if not self.suppressed:
                state.should_record_tensor.fill_(should_record)
                state._should_record_value = should_record
            state._is_load_sampling_step = is_sampling
            state._should_collect_local_load = should_record
            if should_record and not supports_allgather:
                state._has_fresh_recorded_load = True

    @contextmanager
    def idle_dummy_recording(self) -> Iterator[None]:
        """Keep expert-load recording alive across an idle DP dummy forward.

        The lockstep dummy forward an idle DP rank runs still dispatches the
        tokens the other ranks sent, and the MoE operator counts them against
        the local experts. Upstream wraps that forward in ``suppress()``
        because the skip-EPLB branch must not step, but its gate clearing
        would drop exactly the load the rearrangement needs from the idle
        replicas. Marking the window lets ``suppress`` keep the record gate
        untouched while still holding off stepping.
        """
        was_recording = self._idle_dummy_recording
        self._idle_dummy_recording = True
        try:
            yield
        finally:
            self._idle_dummy_recording = was_recording

    @contextmanager
    def suppress(self) -> Iterator[None]:
        """Mirror the upstream suppression onto the host-side record gate.

        Upstream clears ``should_record_tensor`` for the suppressed forwards
        and restores it afterwards. Dummy forwards never pass through
        ``prepare_forward``, so ``step`` reads the host mirror instead of the
        device tensor to decide whether an idle DP rank's dummy counts were
        actually recorded; keeping the mirror in lockstep avoids a device
        read on the stepping hot path. An idle dummy forward opts out via
        ``idle_dummy_recording`` and keeps both gates, since its counts are
        the load it really executed.
        """
        state = self.state
        if state is None:
            # No record gate to mirror; upstream still holds off stepping.
            with super().suppress():
                yield
            return
        if self._idle_dummy_recording:
            # Hold off stepping without touching the gates: the forward
            # records with the gate left by the last step, and step() reads
            # the same value on the host mirror.
            was_suppressed = self.suppressed
            self.suppressed = True
            try:
                yield
            finally:
                self.suppressed = was_suppressed
            return
        was_recording = state._should_record_value
        state._should_record_value = False
        try:
            with super().suppress():
                yield
        finally:
            state._should_record_value = was_recording

    # The two supported upstream revisions intentionally expose different signatures.
    def setup_from_mapping(
        self,
        model_config: Any,
        expanded_physical_to_logical: torch.Tensor,
    ) -> None:
        # Elastic EP reuses the live state and communicator on verified main.
        super().setup_from_mapping(model_config, expanded_physical_to_logical)

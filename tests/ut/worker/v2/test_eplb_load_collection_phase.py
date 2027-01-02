# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.distributed.eplb.policy import DefaultEplbPolicy

from vllm_ascend.ascend_config import EplbConfig
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy
from vllm_ascend.worker.v2.eplb import (
    AscendEPLBController,
    is_eplb_load_collection_phase_matched,
)


class TestEplbLoadCollectionPhase(unittest.TestCase):
    def test_load_collection_phase_semantics(self):
        cases = [
            ("all", [True, False], True),
            ("all", [False, False], True),
            ("prefill", [True, False], True),
            ("decode", [True, False], False),
            ("prefill", [False, False], False),
            ("decode", [False, False], True),
        ]
        for load_collection_phase, is_prefilling, expected in cases:
            with self.subTest(
                load_collection_phase=load_collection_phase,
                is_prefilling=is_prefilling,
            ):
                self.assertIs(
                    is_eplb_load_collection_phase_matched(
                        load_collection_phase,
                        any(is_prefilling),
                    ),
                    expected,
                )

    @staticmethod
    def _make_controller(load_collection_phase="all", log_balancedness=False, policy="stair"):
        parallel_config = SimpleNamespace(
            enable_eplb=True,
            # Explicit communicator skips the group-wide consensus, which
            # needs a live EPLB group that unit tests do not have.
            eplb_config=SimpleNamespace(
                log_balancedness=log_balancedness,
                policy=policy,
                communicator="torch_gloo",
            ),
        )
        controller = AscendEPLBController(
            parallel_config,
            torch.device("cpu"),
            ascend_eplb_config=EplbConfig(
                load_collection_phase=load_collection_phase,
            ),
        )
        controller._has_registered_models = True
        return controller

    def test_prepare_load_constructs_ascend_state(self):
        controller = self._make_controller()

        with (
            patch("vllm.distributed.eplb.eplb_state.CpuGpuEvent"),
            patch("torch.accelerator.current_device_index", return_value=0),
        ):
            controller.prepare_load()

        self.assertIsInstance(controller.state, AscendEplbState)
        self.assertIs(controller.state.policy, controller.eplb_policy)

    def test_policy_selection_uses_upstream_config(self):
        default_controller = self._make_controller(policy="default")
        stair_controller = self._make_controller(policy="stair")

        self.assertIsInstance(default_controller.eplb_policy, DefaultEplbPolicy)
        self.assertIsInstance(stair_controller.eplb_policy, StairEplbPolicy)

    def test_setup_from_mapping_uses_current_upstream_contract(self):
        controller = self._make_controller()
        model_config = object()
        mapping = torch.zeros((1, 1), dtype=torch.int32)
        state = MagicMock()

        controller.state = state
        with patch.object(AscendEplbState, "from_mapping") as from_mapping:
            controller.setup_from_mapping(model_config, mapping)
        state.update_mapping.assert_called_once_with(model_config, mapping)
        from_mapping.assert_not_called()
        self.assertIs(controller.state, state)
        self.assertTrue(controller._has_registered_models)

    def test_setup_from_mapping_preserves_registered_state(self):
        controller = self._make_controller()
        state = MagicMock()
        controller.state = state
        controller._has_registered_models = True
        model_config = object()
        mapping = torch.zeros((1, 2), dtype=torch.int32)
        with patch.object(AscendEplbState, "from_mapping") as from_mapping:
            controller.setup_from_mapping(model_config, mapping)
        state.update_mapping.assert_called_once_with(model_config, mapping)
        from_mapping.assert_not_called()
        self.assertIs(controller.state, state)
        self.assertTrue(controller._has_registered_models)

    def test_prepare_forward_combines_window_and_phase_device_gates(self):
        for batch_has_prefill, expected_record in ((False, False), (True, True)):
            with self.subTest(batch_has_prefill=batch_has_prefill):
                controller = self._make_controller(load_collection_phase="prefill")
                state = MagicMock()
                state.should_record_tensor = torch.tensor(True)
                state._has_fresh_recorded_load = False
                state._should_record_current_step.return_value = True
                controller.state = state
                controller.set_batch_phase(batch_has_prefill=batch_has_prefill)

                controller.prepare_forward(object(), 7)

                state.prepare_forward.assert_not_called()
                state._should_record_current_step.assert_called_once_with(log_stats=False)
                self.assertIs(bool(state.should_record_tensor), expected_record)
                self.assertTrue(state._is_load_sampling_step)
                self.assertIs(state._should_collect_local_load, expected_record)
                self.assertIs(state._has_fresh_recorded_load, expected_record)


class TestAscendEplbFreshLoadGate(unittest.TestCase):
    def test_a3_default_prefill_reaches_runtime_rearrangement(self):
        for is_async in (False, True):
            with self.subTest(is_async=is_async):
                controller = TestEplbLoadCollectionPhase._make_controller(
                    load_collection_phase="prefill", policy="default"
                )
                controller.set_batch_phase(batch_has_prefill=True)
                state = self._make_state()
                state.policy = DefaultEplbPolicy()
                state.is_async = is_async
                state.should_record_tensor = torch.zeros((), dtype=torch.bool)
                state._should_record_value = False
                state.prepare_forward = MagicMock()
                controller.state = state
                model_config = SimpleNamespace()

                with (
                    patch(
                        "vllm_ascend.worker.v2.eplb.get_current_hardware_profile",
                        return_value=get_hardware_profile(AscendDeviceType.A3),
                    ),
                    patch(
                        "vllm.distributed.eplb.eplb_state.get_ep_group",
                        return_value=self._ep_group(),
                    ),
                    patch.object(
                        state,
                        "_has_global_fresh_recorded_load",
                        side_effect=lambda state=state: state._has_fresh_recorded_load,
                    ),
                    patch("vllm.distributed.eplb.eplb_state.EplbState.rearrange") as rearrange,
                ):
                    controller.prepare_forward(model_config, 8192)
                    state.step()

                state.prepare_forward.assert_called_once_with(model_config, 8192, None)
                rearrange.assert_called_once_with(is_profile=False, rank_mapping=None)
                self.assertFalse(state._has_fresh_recorded_load)

    @staticmethod
    def _make_state(*, rearrangement_step=1):
        state = object.__new__(AscendEplbState)
        state._hixl_session = None
        state._close_error = None
        state._suspended = False
        state.parallel_config = SimpleNamespace(
            enable_elastic_ep=False,
            eplb_config=SimpleNamespace(log_balancedness_interval=1),
        )
        state.device = torch.device("cpu")
        state.model_states = {}
        state.is_async = False
        state.expert_rearrangement_step = rearrangement_step
        state.expert_rearrangement_step_interval = 2
        state.expert_load_window_step = 0
        state.expert_load_window_size = 2
        state.should_record_tensor = None
        state._should_record_value = None
        state._has_fresh_recorded_load = False
        return state

    @staticmethod
    def _ep_group():
        return SimpleNamespace(device_group=MagicMock())

    def test_dummy_period_skips_rearrange_but_resets_clock(self):
        state = self._make_state()

        with (
            patch(
                "vllm.distributed.eplb.eplb_state.get_ep_group",
                return_value=self._ep_group(),
            ),
            patch.object(
                state,
                "_has_global_fresh_recorded_load",
                return_value=False,
            ) as sync_fresh_load,
            patch("vllm.distributed.eplb.eplb_state.EplbState.rearrange") as upstream_rearrange,
        ):
            state.step(is_dummy=True)

        self.assertEqual(state.expert_rearrangement_step, 0)
        sync_fresh_load.assert_called_once_with()
        upstream_rearrange.assert_not_called()

    def test_fresh_recorded_load_runs_rearrange_and_is_consumed(self):
        for is_async in (False, True):
            with self.subTest(is_async=is_async):
                state = self._make_state()
                state.is_async = is_async

                with (
                    patch(
                        "vllm.distributed.eplb.eplb_state.get_ep_group",
                        return_value=self._ep_group(),
                    ),
                    patch.object(
                        state,
                        "_has_global_fresh_recorded_load",
                        return_value=True,
                    ) as sync_fresh_load,
                    patch("vllm.distributed.eplb.eplb_state.EplbState.rearrange") as upstream_rearrange,
                ):
                    state.step()

                self.assertEqual(state.expert_rearrangement_step, 0)
                self.assertFalse(state._has_fresh_recorded_load)
                sync_fresh_load.assert_called_once_with()
                upstream_rearrange.assert_called_once_with(
                    is_profile=False,
                    rank_mapping=None,
                )

    def test_remote_fresh_load_enables_all_ranks(self):
        state = self._make_state()
        cpu_group = MagicMock()
        cpu_group.size.return_value = 2
        ep_group = SimpleNamespace(cpu_group=cpu_group)

        def set_remote_fresh_load(flag, **_kwargs):
            flag.fill_(1)

        with (
            patch(
                "vllm_ascend.distributed.eplb.eplb_state.get_ep_group",
                return_value=ep_group,
            ),
            patch(
                "vllm_ascend.distributed.eplb.eplb_state.all_reduce",
                side_effect=set_remote_fresh_load,
            ) as sync_fresh_load,
        ):
            self.assertTrue(state._has_global_fresh_recorded_load())

        sync_fresh_load.assert_called_once()
        self.assertIs(sync_fresh_load.call_args.kwargs["group"], cpu_group)

    def test_profile_and_elastic_rearranges_bypass_gate(self):
        for is_profile, enable_elastic_ep in ((True, False), (False, True)):
            with self.subTest(
                is_profile=is_profile,
                enable_elastic_ep=enable_elastic_ep,
            ):
                state = self._make_state()
                state.parallel_config.enable_elastic_ep = enable_elastic_ep
                state._has_fresh_recorded_load = True

                with (
                    patch.object(
                        state,
                        "_has_global_fresh_recorded_load",
                    ) as sync_fresh_load,
                    patch("vllm.distributed.eplb.eplb_state.EplbState.rearrange") as upstream_rearrange,
                ):
                    state.rearrange(is_profile=is_profile)

                sync_fresh_load.assert_not_called()
                upstream_rearrange.assert_called_once_with(
                    is_profile=is_profile,
                    rank_mapping=None,
                )
                self.assertIs(
                    state._has_fresh_recorded_load,
                    is_profile,
                )


def test_suppress_mirrors_onto_the_host_record_gate():
    # step() reads the host mirror instead of the device tensor on the
    # stepping hot path; suppression must keep it in lockstep with upstream's
    # should_record_tensor clearing, including through nested scopes.
    controller = TestEplbLoadCollectionPhase._make_controller()
    state = MagicMock()
    state._should_record_value = True
    controller.state = state

    with controller.suppress():
        assert state._should_record_value is False
        with controller.suppress():
            assert state._should_record_value is False
        assert state._should_record_value is False
    assert state._should_record_value is True


def test_suppress_clears_the_device_record_gate_for_synthetic_forwards():
    # Warmup and capture forwards route synthetic tokens: upstream clears the
    # device gate for the window, and the host mirror follows it.
    controller = TestEplbLoadCollectionPhase._make_controller()
    state = MagicMock()
    state._should_record_value = True
    controller.state = state

    with controller.suppress():
        state.should_record_tensor.fill_.assert_called_once_with(False)
        assert controller.suppressed is True
    assert controller.suppressed is False
    assert state._should_record_value is True


def test_idle_dummy_recording_keeps_both_record_gates():
    # An idle DP dummy forward executes the tokens the other ranks sent; the
    # suppression window must hold off stepping without clearing either the
    # device gate (the kernels record under it) or the host mirror (step()
    # reads it to keep those counts).
    controller = TestEplbLoadCollectionPhase._make_controller()
    state = MagicMock()
    state._should_record_value = True
    controller.state = state

    with controller.idle_dummy_recording():
        with controller.suppress():
            state.should_record_tensor.fill_.assert_not_called()
            assert state._should_record_value is True
            assert controller.suppressed is True
        assert controller.suppressed is False
    assert state._should_record_value is True


def test_suppress_without_a_state_is_a_passthrough():
    controller = TestEplbLoadCollectionPhase._make_controller()
    controller.state = None

    with controller.suppress():
        assert controller.suppressed is True
    assert controller.suppressed is False

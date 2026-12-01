# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from vllm.model_executor.models.interfaces import SupportsMultiModal

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.worker.v2.eplb import AscendEPLBController, _unwrap_moe


class TestAscendEPLBController(unittest.TestCase):
    def test_a5_default_policy_prepares_unpadded_count_and_sampling(self):
        controller = self._make_controller(policy="default")
        state = MagicMock()
        state.uses_custom_load_stats = False
        state.should_record_tensor = torch.tensor(False)
        state.allgather_record_tensor = torch.tensor(1)
        state._should_record_current_step.return_value = True
        controller.state = state
        config = SimpleNamespace()
        with patch(
            "vllm_ascend.worker.v2.eplb.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ):
            controller.prepare_forward(config, 3)
        state.prepare_forward.assert_called_once_with(config, 3, None)
        assert state.should_record_tensor.item()
        assert state.allgather_record_tensor.item() == -1
        assert state._is_load_sampling_step

    @staticmethod
    def _make_controller(*, enable_eplb=True, log_balancedness=False, policy="stair"):
        parallel_config = SimpleNamespace(
            enable_eplb=enable_eplb,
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
        )
        controller._has_registered_models = True
        return controller

    def test_prepare_load_resets_state_when_eplb_is_disabled(self):
        controller = self._make_controller(enable_eplb=False)
        controller.state = MagicMock()

        with patch("vllm_ascend.worker.v2.eplb.AscendEplbState") as ascend_state:
            controller.prepare_load()

        self.assertIsNone(controller.state)
        self.assertFalse(controller._has_registered_models)
        ascend_state.assert_not_called()

    def test_prepare_load_constructs_ascend_state(self):
        controller = self._make_controller()
        state = MagicMock()

        with patch(
            "vllm_ascend.worker.v2.eplb.AscendEplbState",
            return_value=state,
        ) as ascend_state:
            controller.prepare_load()

        self.assertIs(controller.state, state)
        self.assertFalse(controller._has_registered_models)
        ascend_state.assert_called_once_with(
            controller.parallel_config,
            controller.device,
            controller.eplb_policy,
        )

    def test_set_batch_phase_updates_match(self):
        controller = self._make_controller()
        controller.state = MagicMock()
        controller.load_collection_phase = "prefill"

        controller.set_batch_phase(batch_has_prefill=True)
        self.assertTrue(controller._load_collection_phase_matched)

        controller.set_batch_phase(batch_has_prefill=False)
        self.assertFalse(controller._load_collection_phase_matched)

    def test_draft_eplb_controls_registration_without_disabling_target(self):
        for enabled in (True, False):
            with self.subTest(draft_eplb=enabled):
                controller = self._make_controller()
                controller.parallel_config.enable_elastic_ep = False
                controller._has_registered_models = False
                controller.state = MagicMock()
                speculator = SimpleNamespace(
                    vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=enabled)),
                    model=nn.Linear(2, 2),
                    set_eplb_state=MagicMock(),
                )
                draft_config = SimpleNamespace(model="draft")
                with patch("vllm.v1.worker.gpu.eplb_utils.get_mixture_of_experts_model", return_value=speculator.model):
                    added = controller.maybe_register_speculator(
                        speculator, SimpleNamespace(draft_model_config=draft_config), False
                    )
                self.assertEqual(added, enabled)
                self.assertEqual(controller._has_registered_models, enabled)
                if enabled:
                    # vLLM main names the draft entry for the EPLB step log.
                    controller.state.add_model.assert_called_once_with(
                        speculator.model, draft_config, model_name="draft (draft)"
                    )
                    speculator.set_eplb_state.assert_called_once_with(controller.state)
                else:
                    controller.state.add_model.assert_not_called()
                    speculator.set_eplb_state.assert_not_called()

                    target = nn.Linear(2, 2)
                    model_config = SimpleNamespace(model="target")
                    with patch("vllm.v1.worker.gpu.eplb_utils.get_mixture_of_experts_model", return_value=target):
                        added = controller.maybe_register_model(target, model_config)
                    controller.state.add_model.assert_called_once_with(target, model_config)
                    self.assertTrue(added)
                    controller.maybe_start_async_loop(added)
                    controller.state.start_async_loop.assert_called_once()

    def test_placement_export_enables_state_and_pp_setup(self):
        controller = self._make_controller()
        controller.expert_placement_path = "/tmp/placement.json"
        with patch("vllm_ascend.worker.v2.eplb.AscendEplbState") as state_cls:
            state = MagicMock()
            state.is_async = True
            state_cls.return_value = state
            controller.prepare_load()
            state.enable_placement_export.assert_called_once_with("/tmp/placement.json")

            controller.maybe_start_async_loop(eplb_models_added=False, load_dummy_weights=False)
            state.setup_pp_placement_export.assert_called_once_with()
            state.start_async_loop.assert_not_called()

    def test_step_early_return_conditions(self):
        for condition in (
            "disabled",
            "suppressed",
            "missing_state",
            "unregistered",
        ):
            with self.subTest(condition=condition):
                controller = self._make_controller()
                state = MagicMock()
                controller.state = state

                if condition == "disabled":
                    controller.parallel_config.enable_eplb = False
                elif condition == "suppressed":
                    controller.suppressed = True
                elif condition == "missing_state":
                    controller.state = None
                else:
                    controller._has_registered_models = False

                controller.step()

                state._should_record_current_step.assert_not_called()
                state.step.assert_not_called()

    def test_dummy_and_profile_steps_skip_window_check(self):
        for is_dummy, is_profile in ((True, False), (False, True)):
            with self.subTest(is_dummy=is_dummy, is_profile=is_profile):
                controller = self._make_controller(log_balancedness=True)
                state = MagicMock()
                controller.state = state

                controller.step(is_dummy=is_dummy, is_profile=is_profile)

                state._should_record_current_step.assert_not_called()
                state.step.assert_called_once_with(
                    is_dummy,
                    is_profile,
                    log_stats=True,
                )

    @staticmethod
    def _sampling_state():
        state = MagicMock()
        state.should_record_tensor = torch.zeros((), dtype=torch.bool)
        state._should_record_current_step.return_value = True
        return state

    def test_prepare_forward_records_matching_phase(self):
        controller = self._make_controller(log_balancedness=True)
        controller.load_collection_phase = "prefill"
        controller.state = state = self._sampling_state()
        controller.set_batch_phase(batch_has_prefill=True)
        model_config = SimpleNamespace()
        ubatch_slices = [slice(0, 4)]

        controller.prepare_forward(model_config, 4, ubatch_slices)

        state.prepare_forward.assert_not_called()
        state._should_record_current_step.assert_called_once_with(
            log_stats=True,
        )
        self.assertTrue(state.should_record_tensor.item())
        self.assertTrue(state._is_load_sampling_step)
        self.assertTrue(state._load_collection_phase_matched)

    def test_suppress_gates_the_allgather_source_record(self):
        # Warmup and graph-capture forwards hold dummy counts: neither the
        # shared gate nor the per-source AllGather gate may record, and no
        # window slot may be booked for them.
        controller = self._make_controller()
        controller.state = state = self._sampling_state()
        state.allgather_source_record_tensor = torch.tensor(True)
        model_config = SimpleNamespace()

        with patch(
            "vllm_ascend.worker.v2.eplb.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ):
            with controller.suppress():
                controller.prepare_forward(model_config, 3)
                self.assertFalse(state.should_record_tensor.item())
                self.assertFalse(state.allgather_source_record_tensor.item())
                self.assertFalse(state._is_load_sampling_step)
            # The saved source gate comes back once suppression ends.
            self.assertTrue(state.allgather_source_record_tensor.item())
            controller.prepare_forward(model_config, 3)
            self.assertTrue(state.should_record_tensor.item())
            self.assertTrue(state._is_load_sampling_step)

    def test_nested_suppress_restores_the_source_gate_in_order(self):
        controller = self._make_controller()
        controller.state = state = self._sampling_state()
        state.allgather_source_record_tensor = torch.tensor(True)
        model_config = SimpleNamespace()

        with patch(
            "vllm_ascend.worker.v2.eplb.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ):
            with controller.suppress():
                self.assertFalse(state.allgather_source_record_tensor.item())
                with controller.suppress():
                    controller.prepare_forward(model_config, 3)
                    self.assertFalse(state.allgather_source_record_tensor.item())
                # The inner block restores the value it saw at entry: still
                # cleared by the outer block.
                self.assertFalse(state.allgather_source_record_tensor.item())
            self.assertTrue(state.allgather_source_record_tensor.item())

    def test_prepare_forward_records_nonmatching_phase_for_the_slot_flags(self):
        controller = self._make_controller(log_balancedness=True)
        controller.load_collection_phase = "prefill"
        controller.state = state = self._sampling_state()
        controller.set_batch_phase(batch_has_prefill=False)

        controller.prepare_forward(SimpleNamespace(), 4)

        state._should_record_current_step.assert_called_once_with(
            log_stats=True,
        )
        # This rank's experts may execute tokens of a rank inside the phase.
        self.assertTrue(state.should_record_tensor.item())
        self.assertFalse(state._load_collection_phase_matched)

    def test_non_allgather_default_policy_publishes_sampling(self):
        # `default` on A2/A3 never reached the sampling bookkeeping and so never
        # rearranged; it must share it with the other policies.
        controller = self._make_controller(policy="default")
        controller.load_collection_phase = "decode"
        controller.state = state = self._sampling_state()
        state.uses_custom_load_stats = False
        controller.set_batch_phase(batch_has_prefill=True)

        with patch(
            "vllm_ascend.worker.v2.eplb.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A3),
        ):
            controller.prepare_forward(SimpleNamespace(), 4)

        self.assertTrue(state.should_record_tensor.item())
        self.assertTrue(state._is_load_sampling_step)
        # The collection phase has no effect on `default`.
        self.assertTrue(state._load_collection_phase_matched)

    def test_allgather_sources_keep_their_own_phase_filter(self):
        controller = self._make_controller()
        controller.load_collection_phase = "decode"
        controller.state = state = self._sampling_state()
        state.allgather_source_record_tensor = torch.ones((), dtype=torch.bool)
        state.allgather_record_tensor = torch.ones((), dtype=torch.int32)
        controller.set_batch_phase(batch_has_prefill=True)

        with patch(
            "vllm_ascend.worker.v2.eplb.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ):
            controller.prepare_forward(SimpleNamespace(), 3)

        # Operator-counted layers record; AllGather layers exclude this source.
        self.assertTrue(state.should_record_tensor.item())
        self.assertFalse(state.allgather_source_record_tensor.item())
        self.assertEqual(state.allgather_record_tensor.item(), -1)

    def test_prepare_forward_closes_recording_outside_the_sampling_window(self):
        controller = self._make_controller()
        state = self._sampling_state()
        state.should_record_tensor = torch.ones((), dtype=torch.bool)
        state._should_record_current_step.return_value = False
        controller.state = state

        controller.prepare_forward(SimpleNamespace(), 4)

        state._should_record_current_step.assert_called_once_with(
            log_stats=False,
        )
        self.assertFalse(state.should_record_tensor.item())
        self.assertFalse(state._is_load_sampling_step)

    def test_setup_from_mapping_updates_registered_state(self):
        controller = self._make_controller()
        state = MagicMock()
        controller.state = state
        controller._has_registered_models = True
        model_config = SimpleNamespace()
        mapping = torch.tensor([[0, 1]], dtype=torch.int32)
        with patch("vllm_ascend.worker.v2.eplb.AscendEplbState.from_mapping") as from_mapping:
            controller.setup_from_mapping(model_config, mapping)
        state.update_mapping.assert_called_once_with(model_config, mapping)
        from_mapping.assert_not_called()
        self.assertIs(controller.state, state)
        self.assertTrue(controller._has_registered_models)

    def test_setup_from_mapping_requires_initialized_state(self):
        controller = self._make_controller()
        controller.state = None
        with self.assertRaises(AssertionError):
            controller.setup_from_mapping(SimpleNamespace(), torch.tensor([0]))

    def test_setup_from_mapping_preserves_live_state_and_communicator(self):
        controller = self._make_controller()
        state = MagicMock()
        controller.state = state
        model_config = SimpleNamespace()
        mapping = torch.tensor([[0, 1]], dtype=torch.int32)
        with patch("vllm_ascend.worker.v2.eplb.AscendEplbState.from_mapping") as from_mapping:
            controller.setup_from_mapping(model_config, mapping)
        state.update_mapping.assert_called_once_with(model_config, mapping)
        from_mapping.assert_not_called()
        self.assertIs(controller.state, state)

    def test_dynamic_mtp_draft_is_not_pinned_to_a_static_placement(self):
        controller = self._make_controller()
        controller.mode = "dynamic"
        controller.parallel_config.enable_elastic_ep = False
        controller._has_registered_models = False
        controller.state = MagicMock()
        speculator = SimpleNamespace(
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True)),
            model=nn.Linear(2, 2),
            set_eplb_state=MagicMock(),
        )
        draft_config = SimpleNamespace(model="draft", compute_hash=lambda: "draft")

        with patch(
            "vllm.v1.worker.gpu.eplb_utils.get_mixture_of_experts_model",
            return_value=speculator.model,
        ):
            added = controller.maybe_register_speculator(
                speculator,
                SimpleNamespace(draft_model_config=draft_config, method="mtp"),
                False,
            )

        self.assertTrue(added)
        controller.state.model_states.get.assert_not_called()


class TestUnwrapMoe(unittest.TestCase):
    def test_unwraps_multimodal_non_moe_model(self):
        model = MagicMock(spec=SupportsMultiModal)
        language_model = nn.Linear(2, 2)
        model.get_language_model.return_value = language_model

        with patch(
            "vllm_ascend.worker.v2.eplb.is_mixture_of_experts",
            return_value=False,
        ):
            result = _unwrap_moe(model)

        self.assertIs(result, language_model)
        model.get_language_model.assert_called_once_with()

    def test_keeps_top_level_moe_model(self):
        model = MagicMock(spec=SupportsMultiModal)

        with patch(
            "vllm_ascend.worker.v2.eplb.is_mixture_of_experts",
            return_value=True,
        ):
            result = _unwrap_moe(model)

        self.assertIs(result, model)
        model.get_language_model.assert_not_called()

    def test_keeps_non_multimodal_model(self):
        model = nn.Linear(2, 2)

        with patch(
            "vllm_ascend.worker.v2.eplb.is_mixture_of_experts",
            return_value=False,
        ):
            result = _unwrap_moe(model)

        self.assertIs(result, model)


if __name__ == "__main__":
    unittest.main()

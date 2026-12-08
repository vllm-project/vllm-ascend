# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from vllm.config.utils import hash_config_cached
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator

from tests.ut.worker.v2.test_eplb_load_collection_phase import _LoadRecordingMoE, _registered_default_policy_model
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.eplb import AscendEPLBController, _unwrap_moe
from vllm_ascend.worker.v2.spec_decode.standalone_ar.speculator import AscendStandaloneARSpeculator


class TestAscendEPLBController(unittest.TestCase):
    def test_a5_default_policy_prepares_unpadded_count_and_sampling(self):
        controller = self._make_controller(policy="default")
        state = MagicMock()
        state.uses_custom_load_stats = False
        state.should_record_tensor = torch.tensor(False)
        state.allgather_record_tensor = torch.tensor(1)
        state._has_fresh_recorded_load = False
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
        assert not state._has_fresh_recorded_load

    def test_non_allgather_default_policy_marks_fresh_load_when_sampling(self):
        for device_type, log_balancedness, record_value in product(
            (AscendDeviceType.A2, AscendDeviceType.A3), (False, True), (True, False, None)
        ):
            with (
                self.subTest(device_type=device_type, log_balancedness=log_balancedness, record_value=record_value),
                _registered_default_policy_model(device_type, is_async=False) as registered,
            ):
                controller, _, config, _ = registered
                state = controller.state
                controller.parallel_config.eplb_config.log_balancedness = log_balancedness
                controller.parallel_config.eplb_config.log_balancedness_interval = 1
                state.expert_rearrangement_step = 2
                state._should_record_value = record_value
                record_tensor = state.should_record_tensor
                record_tensor.fill_(record_value is True)
                ubatch_slices = [SimpleNamespace(token_slice=slice(0, 4))]

                with (
                    patch.object(record_tensor, "fill_", wraps=record_tensor.fill_) as fill,
                    patch.object(state, "prepare_forward", wraps=state.prepare_forward) as prepare,
                ):
                    controller.prepare_forward(config, 4, ubatch_slices)

                prepare.assert_called_once_with(config, 4, ubatch_slices)
                assert state._has_fresh_recorded_load is True
                assert state._fresh_load_records == {hash_config_cached(config): (0, 0, 0)}
                assert state._should_record_value is True
                assert record_tensor.item() is True
                if record_value is True:
                    fill.assert_not_called()
                else:
                    fill.assert_called_once_with(True)

    def test_non_allgather_default_policy_skips_fresh_load_when_ineligible(self):
        cases = (
            ("closed_window_initialized", False, False),
            ("closed_window_first_forward", None, False),
            ("suppressed", None, True),
            ("idle_dummy_first_forward", None, True),
            ("missing_record_gate", None, True),
            ("empty_forward", None, True),
        )
        for device_type in (AscendDeviceType.A2, AscendDeviceType.A3):
            for case, record_value, is_sampling in cases:
                with (
                    self.subTest(device_type=device_type, case=case),
                    _registered_default_policy_model(device_type, is_async=False) as registered,
                ):
                    controller, _, config, _ = registered
                    state = controller.state
                    controller.suppressed = case == "suppressed"
                    state.expert_rearrangement_step = 2 if is_sampling else 0
                    state._should_record_value = record_value
                    record_tensor = state.should_record_tensor
                    record_tensor.fill_(record_value is not False)
                    if case == "missing_record_gate":
                        state.should_record_tensor = None
                    num_tokens = 0 if case == "empty_forward" else 4

                    with (
                        patch.object(record_tensor, "fill_", wraps=record_tensor.fill_) as fill,
                        patch.object(state, "prepare_forward", wraps=state.prepare_forward) as prepare,
                    ):
                        if case == "idle_dummy_first_forward":
                            with controller.idle_dummy_recording(), controller.suppress():
                                controller.prepare_forward(config, num_tokens)
                        else:
                            controller.prepare_forward(config, num_tokens)

                    prepare.assert_called_once_with(config, num_tokens, None)
                    assert state._has_fresh_recorded_load is False
                    assert state._fresh_load_records is None
                    if case in ("suppressed", "missing_record_gate"):
                        assert state._should_record_value is None
                        fill.assert_not_called()
                    else:
                        assert state._should_record_value is is_sampling
                        assert record_tensor.item() is is_sampling
                        if record_value is None:
                            fill.assert_called_once_with(is_sampling)
                        else:
                            fill.assert_not_called()

    def test_310p_default_policy_skips_sampling_and_fresh_load(self):
        with _registered_default_policy_model(AscendDeviceType._310P, is_async=False) as registered:
            controller, _, config, _ = registered
            state = controller.state
            state.expert_rearrangement_step = 2
            record_tensor = state.should_record_tensor
            with (
                patch.object(record_tensor, "fill_", wraps=record_tensor.fill_) as fill,
                patch.object(state, "prepare_forward", wraps=state.prepare_forward) as prepare,
            ):
                controller.prepare_forward(config, 4)

            prepare.assert_called_once_with(config, 4, None)
            fill.assert_not_called()
            assert state._should_record_value is None
            assert state._has_fresh_recorded_load is False
            assert state._fresh_load_records is None

    def test_non_allgather_default_policy_ignores_load_collection_phase(self):
        for device_type in (AscendDeviceType.A2, AscendDeviceType.A3):
            with (
                self.subTest(device_type=device_type),
                _registered_default_policy_model(device_type, is_async=False) as registered,
            ):
                controller, _, config, _ = registered
                controller.load_collection_phase = "prefill"
                controller.set_batch_phase(batch_has_prefill=False)
                state = controller.state
                state.expert_rearrangement_step = 2

                controller.prepare_forward(config, 4)

                assert state._has_fresh_recorded_load is True
                assert state._fresh_load_records == {hash_config_cached(config): (0, 0, 0)}

    def test_standalone_ar_proposal_marks_fresh_load_only_for_real_forwards(self):
        for draft_eplb, options in product(
            (True, False, None), ({"dummy_run": False, "is_profile": False}, {"dummy_run": True}, {"is_profile": True})
        ):
            with (
                self.subTest(draft_eplb=draft_eplb, **options),
                patch("vllm.config.utils._config_hash_cache", {}, create=True),
                _registered_default_policy_model(AscendDeviceType.A2, is_async=False) as registered,
            ):
                controller, _, _, _ = registered
                state = controller.state
                draft_config = SimpleNamespace(
                    model="draft", compute_hash=lambda: "draft", compile_factors=lambda: {"identity": "draft"}
                )
                state.add_model(_LoadRecordingMoE(), draft_config, model_name="draft")
                state.expert_rearrangement_step = 2
                speculator = AscendStandaloneARSpeculator.__new__(AscendStandaloneARSpeculator)
                speculator.speculative_config = SimpleNamespace(draft_model_config=draft_config)
                if draft_eplb is not None:
                    speculator._draft_vllm_config = SimpleNamespace(
                        parallel_config=SimpleNamespace(enable_eplb=draft_eplb)
                    )
                speculator.set_eplb_state(state)
                token = torch.tensor([1])
                args = dict(
                    input_batch=SimpleNamespace(num_tokens=4),
                    attn_metadata={},
                    slot_mappings={},
                    last_hidden_states=token,
                    aux_hidden_states=None,
                    num_sampled=token,
                    num_rejected=token,
                    last_sampled=token,
                    next_prefill_tokens=token,
                    temperature=token,
                    seeds=token,
                    **options,
                )

                with patch.object(StandaloneARSpeculator, "propose", return_value=token) as propose:
                    assert speculator.propose(**args) is token

                propose.assert_called_once_with(**args)
                should_record = draft_eplb is not False and not any(options.values())
                key = hash_config_cached(draft_config)
                assert state._has_fresh_recorded_load is should_record
                assert state._fresh_load_records == ({key: (0, 0, 0)} if should_record else None)
                assert state.model_states[key].num_unpadded_tokens_tensors[0].item() == (4 if should_record else 0)

    def test_standalone_ar_registration_uses_draft_eplb_config(self):
        controller = self._make_controller(policy="default")
        speculator = AscendStandaloneARSpeculator.__new__(AscendStandaloneARSpeculator)
        speculator.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True))
        speculator._draft_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=False))
        speculative_config = SimpleNamespace()

        with patch(
            "vllm.v1.worker.gpu.eplb_utils.EPLBController.maybe_register_speculator", return_value=True
        ) as register:
            assert not controller.maybe_register_speculator(speculator, speculative_config, False)
            register.assert_not_called()
            speculator._draft_vllm_config.parallel_config.enable_eplb = True
            assert controller.maybe_register_speculator(speculator, speculative_config, False)
            register.assert_called_once_with(speculator, speculative_config, False)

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
        controller = self._make_controller(enable_eplb=False, policy=None)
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
                draft_config = SimpleNamespace(model="draft", is_moe=True)
                speculative_config = SimpleNamespace(draft_model_config=draft_config)
                if not vllm_version_is("0.34.0"):
                    from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig

                    speculative_config.speculator_config = object.__new__(EagleSpeculatorConfig)
                with patch("vllm.v1.worker.gpu.eplb_utils.get_mixture_of_experts_model", return_value=speculator.model):
                    added = controller.maybe_register_speculator(speculator, speculative_config, False)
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

    def test_prepare_forward_records_matching_phase(self):
        controller = self._make_controller(log_balancedness=True)
        controller.load_collection_phase = "prefill"
        controller.set_batch_phase(batch_has_prefill=True)
        state = MagicMock()
        state.should_record_tensor = torch.zeros((), dtype=torch.bool)
        state._should_record_current_step.return_value = True
        state._has_fresh_recorded_load = False
        controller.state = state
        model_config = SimpleNamespace()
        ubatch_slices = [slice(0, 4)]

        controller.prepare_forward(model_config, 4, ubatch_slices)

        state.prepare_forward.assert_not_called()
        state._should_record_current_step.assert_called_once_with(
            log_stats=True,
        )
        self.assertTrue(state.should_record_tensor.item())
        self.assertTrue(state._has_fresh_recorded_load)

    def test_prepare_forward_disables_nonmatching_phase(self):
        controller = self._make_controller(log_balancedness=True)
        controller.load_collection_phase = "prefill"
        controller.set_batch_phase(batch_has_prefill=False)
        state = MagicMock()
        state.should_record_tensor = torch.ones((), dtype=torch.bool)
        state._should_record_current_step.return_value = True
        state._has_fresh_recorded_load = False
        controller.state = state

        controller.prepare_forward(SimpleNamespace(), 4)

        state._should_record_current_step.assert_called_once_with(
            log_stats=True,
        )
        self.assertFalse(state.should_record_tensor.item())
        self.assertFalse(state._has_fresh_recorded_load)

    def test_prepare_forward_disables_closed_window(self):
        controller = self._make_controller()
        state = MagicMock()
        state.should_record_tensor = torch.ones((), dtype=torch.bool)
        state._should_record_current_step.return_value = False
        state._has_fresh_recorded_load = False
        controller.state = state

        controller.prepare_forward(SimpleNamespace(), 4)

        state._should_record_current_step.assert_called_once_with(
            log_stats=False,
        )
        self.assertFalse(state.should_record_tensor.item())
        self.assertFalse(state._has_fresh_recorded_load)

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
        draft_config = SimpleNamespace(model="draft", compute_hash=lambda: "draft", is_moe=True)
        speculative_config = SimpleNamespace(draft_model_config=draft_config, method="mtp")
        if not vllm_version_is("0.34.0"):
            from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

            speculative_config.speculator_config = object.__new__(MTPSpeculatorConfig)

        with patch(
            "vllm.v1.worker.gpu.eplb_utils.get_mixture_of_experts_model",
            return_value=speculator.model,
        ):
            added = controller.maybe_register_speculator(
                speculator,
                speculative_config,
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

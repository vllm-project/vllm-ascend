# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
import vllm.distributed.eplb.eplb_state as upstream_eplb_state

from vllm_ascend.ascend_config import EplbConfig
from vllm_ascend.distributed.eplb.cross_layer import CrossLayerEplbState
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.distributed.eplb.placement import (
    ACTIVE_STATIC_CONTROLLER,
    apply_static_rows_to_model,
    read_static_placement_snapshot,
    slice_static_role_rows,
)
from vllm_ascend.ops.fused_moe.eplb import record_expert_tokens
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.v2.eplb import AscendEPLBController


class _FakeCpuGroup:
    def __init__(self, rank: int = 0, world_size: int = 2) -> None:
        self._rank, self._size = rank, world_size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _FakeMoELayer(nn.Module):
    def __init__(self, num_logical: int = 4, num_redundant: int = 2, ep_rank: int = 0, ep_size: int = 2) -> None:
        super().__init__()
        num_phys = num_logical + num_redundant
        self.eplb_state = AscendEplbLayerState()
        self.router = AscendGroupedTopKRouter(
            top_k=2, global_num_experts=num_phys, num_expert_group=None, topk_group=None, eplb_state=self.eplb_state
        )
        routed = AscendRoutedExperts.__new__(AscendRoutedExperts)
        nn.Module.__init__(routed)
        routed.moe_config = SimpleNamespace(
            num_logical_experts=num_logical, num_experts=num_phys, ep_rank=ep_rank, ep_size=ep_size
        )
        routed.expert_map_manager = SimpleNamespace(map_global_to_local=lambda gid: 99 if gid == num_phys else -1)
        self.routed_experts = routed

    def set_eplb_state(self, moe_layer_idx, expert_load_view, logical_to_physical_map, logical_replica_count) -> None:
        self.eplb_state.set_layer_state(moe_layer_idx, expert_load_view, logical_to_physical_map, logical_replica_count)


class _FakeMoEModel(nn.Module):
    def __init__(self, num_layers: int, num_logical: int = 4, num_redundant: int = 2, ep_rank: int = 0) -> None:
        super().__init__()
        self.moe_layers = nn.ModuleList(
            [_FakeMoELayer(num_logical, num_redundant, ep_rank=ep_rank) for _ in range(num_layers)]
        )
        self.num_routed_experts = self.num_logical_experts = num_logical
        self.num_redundant_experts = num_redundant
        self.num_physical_experts = num_logical + num_redundant


def _payload(*, with_draft: bool = True) -> dict:
    data: dict = {
        "version": 1,
        "ep_size": 2,
        "target": {
            "num_logical_experts": 4,
            "num_redundant_experts": 2,
            "physical_to_logical_map": [[3, 0, 1, 0, 2, 1], [1, 2, 0, 3, 1, 0]],
        },
    }
    if with_draft:
        data["draft"] = {
            "num_logical_experts": 2,
            "num_redundant_experts": 2,
            "physical_to_logical_map": [[1, 0, 0, 1]],
        }
    return data


def _make_controller(
    path: str | None, *, log_balancedness: bool = False, mode="static", allow_primary_migration=False
) -> AscendEPLBController:
    parallel_cfg = SimpleNamespace(
        enable_eplb=True,
        enable_elastic_ep=False,
        num_ubatches=1,
        eplb_config=SimpleNamespace(
            policy="stair",
            log_balancedness=log_balancedness,
            log_balancedness_interval=2,
            step_interval=10,
            rebalance=True,
            window_size=2,
            _vllm_ascend_eplb_auto_selected=True,
        ),
    )
    ctrl = AscendEPLBController(
        parallel_cfg,
        torch.device("cpu"),
        EplbConfig(
            mode=mode,
            allow_primary_migration=allow_primary_migration,
            expert_placement_path=path,
            load_collection_phase="decode",
        ),
    )
    assert not hasattr(parallel_cfg.eplb_config, "_vllm_ascend_eplb_auto_selected")
    return ctrl


def test_static_snapshot_and_routed_experts(tmp_path):
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    ep_group = SimpleNamespace(world_size=2, rank_in_group=1, cpu_group=_FakeCpuGroup(0, 2))
    with (
        patch("vllm_ascend.distributed.eplb.eplb_state.get_ep_group", return_value=ep_group),
        patch("torch.distributed.get_global_rank", return_value=0),
        patch("torch.distributed.broadcast_object_list"),
    ):
        snap = read_static_placement_snapshot(str(path), ep_group.cpu_group)
        model = _FakeMoEModel(2, ep_rank=1)
        rows = slice_static_role_rows(snap, "target", model, ep_group.cpu_group)
        apply_static_rows_to_model(model, rows, 2, 1, torch.device("cpu"), num_ubatches=2)
        assert not hasattr(model.moe_layers[0], "_static_logical_to_local_slot")
        assert len(model.moe_layers[0].eplb_state.num_unpadded_tokens_tensors) == 2
        routed = model.moe_layers[0].routed_experts
        assert not hasattr(routed, "_cross_layer_padding")
        routed._cross_layer_padding = 1
        apply_static_rows_to_model(model, rows, 2, 1, torch.device("cpu"), num_ubatches=2)
        assert not hasattr(routed, "_cross_layer_padding")
        assert [routed._map_global_expert_id_to_local_expert_id(i) for i in range(5)] == [0, 2, 1, -1, 99]
        for layer in model.moe_layers:
            layer.router._validate_eplb_state()
            assert layer.eplb_state.load_recording_enabled is False
            layer.eplb_state.record_load(None, 0, topk_ids=torch.zeros((1, 2), dtype=torch.int64), num_source_tokens=1)
        with pytest.raises(FileNotFoundError):
            read_static_placement_snapshot(str(tmp_path / "missing.json"), ep_group.cpu_group)
        with pytest.raises(ValueError, match="layer count mismatch"):
            slice_static_role_rows(snap, "target", _FakeMoEModel(1), ep_group.cpu_group)


def test_static_controller_modes_pp_and_log_balancedness(tmp_path):
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    dev_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    ep_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=_FakeCpuGroup(0, 2), device_group=dev_group)
    pp_group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=_FakeCpuGroup(0, 2))
    target_cfg = SimpleNamespace(model="t", compile_factors=lambda: {"model": "t"})
    draft_cfg = SimpleNamespace(model="d", compile_factors=lambda: {"model": "d"}, is_moe=True)
    spec_cfg = SimpleNamespace(draft_model_config=draft_cfg, method="mtp", prefill_context_kv_only=False)
    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

    spec_cfg.speculator_config = object.__new__(MTPSpeculatorConfig)
    vllm_cfg = SimpleNamespace(
        load_config=SimpleNamespace(load_format="safetensors"),
        parallel_config=SimpleNamespace(enable_eplb=True),
        speculative_config=spec_cfg,
    )

    def _fake_all_gather(out: list, obj: object, group: object = None) -> None:
        if isinstance(obj, bool):
            out[:] = [False, False]
        else:
            out[:] = [0, 2]

    with (
        patch("vllm_ascend.worker.v2.eplb.get_ep_group", return_value=ep_group),
        patch("vllm_ascend.distributed.eplb.eplb_state.get_ep_group", return_value=ep_group),
        patch.object(upstream_eplb_state, "get_ep_group", return_value=ep_group),
        patch.object(upstream_eplb_state, "CpuGpuEvent", MagicMock),
        patch.object(upstream_eplb_state, "all_reduce") as mock_all_reduce,
        patch.object(upstream_eplb_state.logger, "info") as mock_log_info,
        patch("torch.Event", side_effect=lambda *_, **__: SimpleNamespace(record=lambda *_: None, query=lambda: True)),
        patch("torch.ops.vllm.ascend_eplb_record_expert_tokens", side_effect=record_expert_tokens, create=True),
        patch("vllm_ascend.worker.v2.eplb.get_mixture_of_experts_model", side_effect=lambda m: m),
        patch("torch.distributed.get_global_rank", return_value=0),
        patch("torch.distributed.broadcast_object_list"),
    ):
        # 1. Default log_balancedness=False skips load recording completely
        ctrl = _make_controller(str(path), log_balancedness=False)
        assert ctrl.eplb_policy is None
        ctrl.prepare_load()
        assert ctrl.state is None and ACTIVE_STATIC_CONTROLLER.get() is ctrl
        target_m, draft_m = _FakeMoEModel(2), _FakeMoEModel(1, num_logical=2, num_redundant=2)
        ctrl.bind_model_for_static_load(target_m, vllm_cfg, target_cfg)
        ctrl.bind_model_for_static_load(draft_m, vllm_cfg, draft_cfg)
        assert target_m.moe_layers[0].routed_experts._static_logical_to_local_slot == {3: 0, 0: 1, 1: 2}
        assert draft_m.moe_layers[0].routed_experts._static_logical_to_local_slot == {1: 0, 0: 1}
        assert ctrl.maybe_register_speculator(MagicMock(), spec_cfg, False) is False
        assert ctrl.maybe_register_model(target_m, target_cfg) is False
        ctrl.maybe_start_async_loop(False, load_dummy_weights=False)
        assert ACTIVE_STATIC_CONTROLLER.get() is None

        # Standalone draft_vllm_config (speculative_config=None, runner_type="draft") honors target spec_config
        target_only = tmp_path / "target_only.json"
        target_only.write_text(json.dumps(_payload(with_draft=False)), encoding="utf-8")
        kv_only_ctrl = _make_controller(str(target_only), log_balancedness=False)
        kv_only_ctrl.prepare_load()
        kv_only_vllm = SimpleNamespace(
            load_config=vllm_cfg.load_config,
            parallel_config=vllm_cfg.parallel_config,
            speculative_config=SimpleNamespace(draft_model_config=draft_cfg, prefill_context_kv_only=True),
        )
        draft_only_vllm = SimpleNamespace(
            load_config=vllm_cfg.load_config, parallel_config=vllm_cfg.parallel_config, speculative_config=None
        )
        kv_only_ctrl.bind_model_for_static_load(_FakeMoEModel(2), kv_only_vllm, target_cfg)
        skipped_draft = _FakeMoEModel(1, num_logical=2, num_redundant=2)
        kv_only_ctrl.bind_model_for_static_load(
            skipped_draft, draft_only_vllm, SimpleNamespace(model="d", runner_type="draft")
        )
        assert not hasattr(skipped_draft.moe_layers[0].routed_experts, "_static_logical_to_local_slot")
        kv_only_ctrl.maybe_start_async_loop(False, load_dummy_weights=False)

        # 2. PP=2 dense stage 0 + missing registered draft error + dummy load
        with (
            patch("vllm_ascend.distributed.eplb.eplb_state.get_pp_group", return_value=pp_group),
            patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather),
        ):
            ctrl.prepare_load()
            ctrl.bind_model_for_static_load(_FakeMoEModel(0), vllm_cfg, target_cfg)
            with pytest.raises(ValueError, match="no EPLB draft model is registered"):
                ctrl.maybe_start_async_loop(False, load_dummy_weights=False)

        dummy_cfg = SimpleNamespace(
            load_config=SimpleNamespace(load_format="dummy"),
            parallel_config=SimpleNamespace(enable_eplb=True),
            speculative_config=None,
        )
        ep_group.rank_in_group = 1
        try:
            ctrl.prepare_load()
            dummy_m = _FakeMoEModel(1, num_logical=6, num_redundant=2, ep_rank=1)
            ctrl.bind_model_for_static_load(dummy_m, dummy_cfg, target_cfg)
            assert dummy_m.moe_layers[0].routed_experts._static_logical_to_local_slot == {3: 0, 4: 1, 5: 2, 0: 3}
            dummy_m.moe_layers[0].router._validate_eplb_state()
            ctrl.maybe_start_async_loop(False, load_dummy_weights=True)
        finally:
            ep_group.rank_in_group = 0

        # 3. log_balancedness=True records only on log_balancedness_interval=2 steps (heterogeneous target/draft)
        log_ctrl = _make_controller(str(path), log_balancedness=True)
        log_ctrl.prepare_load()
        assert log_ctrl.state is None
        t_log, d_log = _FakeMoEModel(2), _FakeMoEModel(1, num_logical=2, num_redundant=2)
        log_ctrl.bind_model_for_static_load(t_log, vllm_cfg, target_cfg)
        assert log_ctrl.state is not None and log_ctrl.state.static_mode is True
        assert not hasattr(log_ctrl.state, "warmup_budget") and not hasattr(log_ctrl.state, "_online")
        assert type(next(iter(log_ctrl.state.model_states.values()))) is upstream_eplb_state.EplbModelState
        log_ctrl.bind_model_for_static_load(d_log, vllm_cfg, draft_cfg)
        speculator = MagicMock()
        assert log_ctrl.maybe_register_speculator(speculator, spec_cfg, False) is True
        speculator.set_eplb_state.assert_called_once_with(log_ctrl.state)
        assert log_ctrl.maybe_register_model(t_log, target_cfg) is True
        log_ctrl.maybe_start_async_loop(True, load_dummy_weights=False)

        zeros_topk = torch.zeros((2, 2), dtype=torch.int64)
        with log_ctrl.suppress():
            log_ctrl.prepare_forward(target_cfg, 8)
            assert bool(log_ctrl.state.should_record_tensor.item()) is False
            assert log_ctrl.state._should_record_value is False
        assert bool(log_ctrl.state.should_record_tensor.item()) is False

        log_ctrl.set_batch_phase(batch_has_prefill=True)
        log_ctrl.prepare_forward(target_cfg, 8)
        assert bool(log_ctrl.state.should_record_tensor.item()) is True
        t_log.moe_layers[0].eplb_state.record_load(
            torch.tensor([6, 2, 4], dtype=torch.int32), 1, topk_ids=zeros_topk, num_source_tokens=2
        )
        d_log.moe_layers[0].eplb_state.record_load(
            torch.tensor([3, 1], dtype=torch.int32), 1, topk_ids=zeros_topk, num_source_tokens=2
        )
        log_ctrl.step()
        assert log_ctrl.state.expert_load_window_step == 0
        assert mock_all_reduce.call_count == 2 and bool(log_ctrl.state.should_record_tensor.item()) is False

        # Step 1 (1 % 2 != 0): skips recording, flushes step 0 balancedness log
        log_ctrl.prepare_forward(target_cfg, 8)
        assert bool(log_ctrl.state.should_record_tensor.item()) is False
        t_log.moe_layers[0].eplb_state.record_load(
            torch.tensor([9, 9, 9], dtype=torch.int32), 1, topk_ids=zeros_topk, num_source_tokens=2
        )
        assert all(int(ms.expert_load_pass.sum().item()) == 0 for ms in log_ctrl.state.model_states.values())
        log_ctrl.step()
        assert mock_all_reduce.call_count == 2
        logged = [call.args[0] % call.args[1:] for call in mock_log_info.call_args_list]
        assert any("for model t:" in m for m in logged) and any("for model d (draft):" in m for m in logged)

        assert bool(log_ctrl.state.should_record_tensor.item()) is True
        with log_ctrl.suppress():
            assert bool(log_ctrl.state.should_record_tensor.item()) is False
            log_ctrl.prepare_forward(target_cfg, 0)
            assert bool(log_ctrl.state.should_record_tensor.item()) is False
            assert log_ctrl.state._should_collect_local_load is False
            assert log_ctrl.state._is_load_sampling_step is True
            log_ctrl.step()
        assert bool(log_ctrl.state.should_record_tensor.item()) is True
        log_ctrl.step(is_dummy=True, is_profile=True)
        assert log_ctrl.state.expert_rearrangement_step == 2


@pytest.mark.parametrize("mobile", [False, True])
def test_cross_layer_collects_on_primary_slots(mobile):
    ep_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=_FakeCpuGroup(), device_group=_FakeCpuGroup())
    target = SimpleNamespace(model="target", compile_factors=lambda: {"model": "target"})
    with (
        patch("vllm_ascend.worker.v2.eplb.get_ep_group", return_value=ep_group),
        patch("vllm_ascend.distributed.eplb.eplb_state.get_ep_group", return_value=ep_group),
        patch("vllm_ascend.distributed.eplb.eplb_state.get_eplb_group", return_value=ep_group),
        patch("vllm_ascend.distributed.eplb.eplb_state.all_reduce"),
        patch.object(upstream_eplb_state, "get_ep_group", return_value=ep_group),
        patch.object(upstream_eplb_state, "CpuGpuEvent", MagicMock),
        patch("torch.Event", side_effect=lambda *_, **__: SimpleNamespace(record=lambda *_: None, query=lambda: True)),
        patch("vllm_ascend.worker.v2.eplb.get_mixture_of_experts_model", side_effect=lambda m: m),
        patch("torch.distributed.get_global_rank", return_value=0),
        patch("torch.distributed.broadcast_object_list"),
        patch("vllm_ascend.distributed.eplb.cross_layer.get_ep_group", return_value=ep_group),
        patch("vllm_ascend.distributed.eplb.cross_layer.get_eplb_group", return_value=ep_group),
        patch("vllm_ascend.distributed.eplb.cross_layer.OnlineReplicas") as replicas,
    ):
        ctrl = _make_controller(None, mode="cross_layer", allow_primary_migration=mobile)
        ctrl.parallel_config.eplb_config.window_size = 4
        ctrl.parallel_config.eplb_config.step_interval = 4
        cfg = SimpleNamespace(
            parallel_config=ctrl.parallel_config, load_config=SimpleNamespace(load_format="safetensors")
        )
        ctrl.prepare_load()
        assert ctrl.parallel_config.eplb_config.num_redundant_experts == 2
        model = _FakeMoEModel(2)
        model.num_moe_layers = 2
        for layer in model.moe_layers:
            layer.routed_experts.quant_method = SimpleNamespace(quant_method=SimpleNamespace(quant_type=QuantType.W4A8))
        ctrl.bind_model_for_static_load(model, cfg, target)
        assert ctrl.maybe_register_model(model, target)
        ctrl.maybe_start_async_loop(True)
        assert isinstance(ctrl.state, CrossLayerEplbState)
        replicas.return_value.start_async.assert_called_once_with()
        replicas.return_value.pending = None
        assert not ctrl.state.is_async
        primary = [0, 1, -1, 2, 3, -1]
        expected = [primary, primary]
        assert replicas.call_args.kwargs["allow_primary_migration"] is mobile
        assert replicas.call_args.args[1] == expected
        assert replicas.call_args.kwargs["warmup"] is ctrl.state.warmup_budget is not None
        for layer in model.moe_layers:
            assert layer.routed_experts._cross_layer_padding == 1
            assert -1 not in layer.routed_experts._static_logical_to_local_slot
        ctrl.step(is_dummy=True, is_profile=True)
        assert ctrl.state.expert_rearrangement_step == 0
        for _ in range(4):
            ctrl.prepare_forward(target, 5)
            for layer in model.moe_layers:
                layer.eplb_state.expert_load_view.copy_(torch.tensor([1, 2, 0, 0, 0, 0]))
            ctrl.step()
        replicas.return_value.rebalance.assert_called_once()
        counts = replicas.return_value.rebalance.call_args.args[0].sum(dim=0)
        assert counts.tolist() == [[4, 8, 0, 0], [4, 8, 0, 0]]

        # A missing target must not consume the load or use a different model's histogram.
        key = next(iter(ctrl.state.model_states))
        sample = SimpleNamespace(values=counts.unsqueeze(0), sample_counts=None)
        other = SimpleNamespace(values=torch.zeros_like(sample.values))
        replicas.return_value.rebalance.reset_mock()
        ctrl.state._has_fresh_recorded_load = True
        with patch.object(
            ctrl.state, "collect_global_load_stats", side_effect=[{"other": other}, {"other": other, key: sample}]
        ):
            ctrl.state.rearrange()
            replicas.return_value.rebalance.assert_not_called()
            assert ctrl.state._has_fresh_recorded_load
            # Retry without recording new load. A valid no-op consumes the sample.
            ctrl.state.rearrange()
            replicas.return_value.rebalance.assert_called_once_with(sample.values, sample.sample_counts)
            assert not ctrl.state._has_fresh_recorded_load

        # No eligible steps in the window. Wait for fresh load instead of polling an empty window.
        ctrl.state._has_fresh_recorded_load = True
        with patch.object(ctrl.state, "collect_global_load_stats", return_value=None) as collect:
            ctrl.state.rearrange()
            assert not ctrl.state._has_fresh_recorded_load
            ctrl.state.rearrange()
            collect.assert_called_once_with()
        ctrl.state._has_fresh_recorded_load = True
        replicas.return_value.pending = object()
        replicas.return_value.poll.return_value = False
        ctrl.step(is_dummy=True, is_profile=True)
        replicas.return_value.poll.assert_not_called()
        ctrl.step(is_dummy=True)
        replicas.return_value.poll.assert_called_once_with(ep_group.cpu_group)
        ctrl.state.rearrange()
        replicas.return_value.rebalance.assert_called_once()


def test_unsupported_cross_layer_model_releases_binding():
    group = SimpleNamespace(world_size=2, rank_in_group=0)
    model = _FakeMoEModel(2)
    for layer in model.moe_layers:
        layer.routed_experts.quant_method = SimpleNamespace(quant_method=None)
    with (
        patch("vllm_ascend.worker.v2.eplb.get_ep_group", return_value=group),
        patch("vllm_ascend.worker.v2.eplb.get_mixture_of_experts_model", return_value=model),
        patch("vllm_ascend.distributed.eplb.replica_budget.WarmupBudget.for_model") as warmup,
    ):
        ctrl = _make_controller(None, mode="cross_layer")
        cfg = SimpleNamespace(
            parallel_config=ctrl.parallel_config, load_config=SimpleNamespace(load_format="safetensors")
        )
        ctrl.prepare_load()
        with pytest.raises(ValueError, match="W4A8 or W8A8"):
            ctrl.bind_model_for_static_load(model, cfg, SimpleNamespace(model="unquantized"))
        assert ACTIVE_STATIC_CONTROLLER.get() is None and ctrl.state is None
        assert not hasattr(model.moe_layers[0].routed_experts, "_cross_layer_padding")
        warmup.assert_not_called()

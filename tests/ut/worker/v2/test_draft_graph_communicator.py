# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.compilation.acl_graph import (
    draft_graph_communicator,
    prepare_draft_graph_communicator,
)
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import (
    AutoRegressiveAclGraphManager,
    SpeculatorCudaGraphManager,
)

_MODULE = "vllm_ascend.compilation.acl_graph"


def _coordinator(device_group, quantized_group=None):
    communicator = SimpleNamespace(
        device_group=device_group,
        quantized_ar=SimpleNamespace(group=quantized_group),
    )
    return SimpleNamespace(device_communicator=communicator, device_group=device_group)


def test_prepare_creates_small_local_domain_once_per_descriptor():
    desc = object()
    groups: dict[object, object] = {}
    coordinator = _coordinator("default")
    coordinator.world_size = 2
    coordinator.cpu_group = object()
    process_group = object()
    options = object()

    with (
        patch("vllm_ascend.compilation.acl_graph.get_tp_group", return_value=coordinator),
        patch("torch.distributed.get_process_group_ranks", return_value=[2, 3]),
        patch("torch.distributed.new_group", return_value=process_group) as new_group,
        patch(f"{_MODULE}.create_hccl_pg_options", return_value=options) as create_options,
    ):
        prepare_draft_graph_communicator(desc, groups)
        prepare_draft_graph_communicator(desc, groups)

    assert groups == {desc: process_group}
    new_group.assert_called_once_with(ranks=[2, 3], backend="hccl", pg_options=options, use_local_synchronization=True)
    create_options.assert_called_once_with("draft_graph")


@pytest.mark.parametrize("world_size", [1, 2])
def test_prepare_skips_tp1_and_missing_communicator(world_size):
    coordinator = _coordinator("default")
    coordinator.world_size = world_size
    if world_size == 2:
        coordinator.device_communicator = None

    with (
        patch("vllm_ascend.compilation.acl_graph.get_tp_group", return_value=coordinator),
        patch("torch.distributed.new_group") as new_group,
    ):
        prepare_draft_graph_communicator(object(), {})
    new_group.assert_not_called()


def test_scope_restores_all_groups_after_exception():
    desc = object()
    private_group = object()
    coordinator = _coordinator("default", "default-quantized")
    coordinator.world_size = 2

    with (
        patch("vllm_ascend.compilation.acl_graph.get_tp_group", return_value=coordinator),
        pytest.raises(RuntimeError, match="capture failed"),
        draft_graph_communicator(desc, {desc: private_group}),
    ):
        assert coordinator.device_group is private_group
        assert coordinator.device_communicator.device_group is private_group
        assert coordinator.device_communicator.quantized_ar.group is private_group
        raise RuntimeError("capture failed")

    assert coordinator.device_group == "default"
    assert coordinator.device_communicator.device_group == "default"
    assert coordinator.device_communicator.quantized_ar.group == "default-quantized"


def test_scope_supports_nested_descriptors_and_restores_previous_groups():
    first, second = object(), object()
    first_group, second_group = object(), object()
    coordinator = _coordinator("default")
    coordinator.world_size = 2

    groups = {first: first_group, second: second_group}
    with (
        patch("vllm_ascend.compilation.acl_graph.get_tp_group", return_value=coordinator),
        draft_graph_communicator(first, groups),
        draft_graph_communicator(second, groups),
    ):
        assert coordinator.device_group is second_group
    assert coordinator.device_group == "default"


def test_scope_does_not_create_missing_group_at_replay():
    coordinator = _coordinator("default")
    coordinator.world_size = 2
    with (
        patch("vllm_ascend.compilation.acl_graph.get_tp_group", return_value=coordinator),
        patch("torch.distributed.new_group") as new_group,
        pytest.raises(KeyError),
        draft_graph_communicator(object(), {}),
    ):
        pass
    new_group.assert_not_called()


def test_scope_is_noop_without_multirank_communicator():
    coordinator = _coordinator("default")
    coordinator.world_size = 1
    with (
        patch("vllm_ascend.compilation.acl_graph.get_tp_group", return_value=coordinator),
        draft_graph_communicator(object(), {}) as result,
    ):
        assert result is None
    assert coordinator.device_group == "default"


def test_release_graphs_destroys_private_domains_and_clears_mapping():
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    groups = {object(): object(), object(): object()}
    manager._draft_graph_groups = groups.copy()

    with (
        patch.object(SpeculatorCudaGraphManager, "release_graphs") as parent_release,
        patch("torch.distributed.destroy_process_group") as destroy,
    ):
        manager.release_graphs()

    parent_release.assert_called_once_with()
    assert destroy.call_count == len(groups)
    assert {call.args[0] for call in destroy.call_args_list} == set(groups.values())
    assert manager._draft_graph_groups == {}


def test_release_graphs_is_safe_without_private_domains():
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager._draft_graph_groups = {}
    with (
        patch.object(SpeculatorCudaGraphManager, "release_graphs") as parent_release,
        patch("torch.distributed.destroy_process_group") as destroy,
    ):
        manager.release_graphs()
    parent_release.assert_called_once_with()
    destroy.assert_not_called()

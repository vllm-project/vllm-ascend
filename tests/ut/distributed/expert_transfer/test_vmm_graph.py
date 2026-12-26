# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import LocalExpertCopyPlan, TorchExpertTransfer


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_cached_local_copies_match_native_plan(expert_factory, manager_factory, native_runtime, monkeypatch, kind):
    layer, _ = expert_factory(kind, experts=71, slots=4)
    manager = manager_factory(layer)
    b = layer._expert_offload_binding
    weights = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    b.host_store.convert_to_native_layout(b.adapter, "cpu")
    plan = LocalExpertCopyPlan(b.host_store, b.resident)
    assert plan.matches(b.host_store, b.resident)
    assert not plan.matches(b.host_store, dict(b.resident))
    for ids in ((0, 1, 2, 3), (30, 31, 32, 33), (63, 64, 70, 0), (3, 5, 2, 6)):
        loads = tuple(zip(ids, range(4)))
        expected = TorchExpertTransfer._copy_parameters(b.host_store, b.resident, loads, None, ())
        assert plan.parameters(loads) == expected
    for bad in [((-1, 0),), ((71, 0),), ((0, -1),), ((0, 4),), ((1, 1), (3, 1))]:
        with pytest.raises(ValueError):
            plan.parameters(bad)
    monkeypatch.setattr(
        TorchExpertTransfer, "_copy_parameters", Mock(side_effect=AssertionError("resolved source twice"))
    )
    TorchExpertTransfer.copy_experts(b.adapter, b.host_store, b.resident, loads, "npu", copy_plan=plan)
    for name in b.resident:
        torch.testing.assert_close(b.resident[name].float(), weights[name][list(ids)].float())
    field = next(iter(b.host_store.prepared))
    b.host_store.prepared.pop(field)
    assert not plan.matches(b.host_store, b.resident)


def test_cached_local_copies_require_pinned_source(expert_factory, manager_factory, native_runtime, monkeypatch):
    layer, _ = expert_factory()
    manager_factory(layer)
    b = layer._expert_offload_binding
    b.host_store.convert_to_native_layout(b.adapter, "cpu")
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _: False)
    with pytest.raises(ValueError, match="pinned"):
        LocalExpertCopyPlan(b.host_store, b.resident)

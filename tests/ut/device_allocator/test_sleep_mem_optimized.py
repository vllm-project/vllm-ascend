#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

from vllm_ascend.device_allocator.sleep_mem_optimized import (
    AclGraphSleepWakeupManager,
    HcclSleepWakeupManager,
    SleepWakeupManager,
)
from vllm_ascend.utils import (
    SLEEP_LIFECYCLE_ANCHOR_BUFFER_SIZE,
    SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME,
    get_hccl_config_for_pg_options,
)


@pytest.fixture(autouse=True)
def _sleep_env(monkeypatch):
    """Patch the sleep-cycle environment: free-memory probe and config scope."""
    monkeypatch.setattr(
        "vllm_ascend.device_allocator.sleep_mem_optimized.torch.npu.mem_get_info",
        lambda: (10, 20),
    )
    monkeypatch.setattr(
        "vllm_ascend.device_allocator.sleep_mem_optimized.set_current_vllm_config",
        lambda _config: nullcontext(),
    )


def make_manager(aclgraph=True):
    """Build a SleepWakeupManager whose reset and HCCL hooks are mocked."""
    model_runner = MagicMock(use_aclgraph=aclgraph)
    if not aclgraph:
        model_runner.needs_cudagraph_capture = MagicMock(return_value=False)
    manager = SleepWakeupManager(MagicMock(), MagicMock(), lambda: model_runner)
    manager.acl_graph.reset_graph = MagicMock()
    manager.acl_graph.reset_graph_manager = MagicMock()
    manager.hccl.sleep = MagicMock()
    manager.hccl.wakeup = MagicMock()
    manager.hccl.release_lifecycle_anchor = MagicMock()
    return manager, model_runner


def test_sleep_wakeup_manager_skips_acl_sleep_when_aclgraph_disabled():
    manager, model_runner = make_manager(aclgraph=False)
    manager.acl_graph.sleep = MagicMock()

    manager.sleep()

    manager.acl_graph.sleep.assert_not_called()
    manager.hccl.sleep.assert_called_once_with()


def test_sleep_wakeup_manager_cleans_acl_before_hccl_when_aclgraph_enabled():
    manager, model_runner = make_manager(aclgraph=False)
    model_runner.use_aclgraph = True
    calls = []
    manager.acl_graph.sleep = MagicMock(side_effect=lambda: calls.append("acl"))
    manager.hccl.sleep = MagicMock(side_effect=lambda: calls.append("hccl"))

    manager.sleep()

    assert calls == ["acl", "hccl"]


def test_hccl_wakeup_restores_and_refreshes_moe_groups():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())

    with (
        patch("vllm_ascend.device_allocator.sleep_mem_optimized.set_current_vllm_config", return_value=nullcontext()),
        patch.object(manager, "restore_hccl", return_value=2) as mock_restore,
        patch.object(manager, "refresh_moe_hccl_groups") as mock_refresh,
    ):
        manager.wakeup()

    mock_restore.assert_called_once_with()
    mock_refresh.assert_called_once_with()


def test_hccl_lifecycle_anchor_uses_minimum_supported_buffer_size():
    assert get_hccl_config_for_pg_options(SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME) == {
        "hccl_buffer_size": SLEEP_LIFECYCLE_ANCHOR_BUFFER_SIZE
    }
    assert SLEEP_LIFECYCLE_ANCHOR_BUFFER_SIZE == 1


def test_hccl_lifecycle_anchor_is_physically_initialized_once_and_reused():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())
    device_group = object()
    anchor_group = SimpleNamespace(device_group=device_group)

    with (
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.get_world_size",
            return_value=4,
        ),
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.get_world_group",
            return_value=SimpleNamespace(local_rank=2),
        ),
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.init_model_parallel_group",
            return_value=anchor_group,
        ) as mock_init_group,
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.torch.npu.current_device",
            return_value=2,
        ),
        patch("vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.barrier") as mock_barrier,
    ):
        assert manager._ensure_lifecycle_anchor() is True
        assert manager._ensure_lifecycle_anchor() is True

    mock_init_group.assert_called_once_with(
        [[0, 1, 2, 3]],
        2,
        "hccl",
        use_device_communicator=False,
        group_name=SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME,
    )
    assert mock_barrier.call_count == 2
    mock_barrier.assert_called_with(group=device_group, device_ids=[2])


def test_hccl_lifecycle_anchor_skipped_for_single_rank():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())
    tp_group = MagicMock(group_name="tp")

    with (
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.get_world_size",
            return_value=1,
        ),
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.init_model_parallel_group",
        ) as mock_init_group,
        patch.object(manager, "iter_alive_group_coordinators", return_value=[tp_group]),
    ):
        assert manager._ensure_lifecycle_anchor() is False
        assert manager.destroy_hccl() == 0

    mock_init_group.assert_not_called()
    tp_group.destroy_hccl.assert_not_called()
    assert manager._lifecycle_anchor_group is None
    assert manager._skip_hccl_cleanup_for_cycle


def test_hccl_lifecycle_anchor_restores_existing_coordinator_for_next_cycle():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())
    device_group = object()
    anchor_group = SimpleNamespace(device_group=None)

    def restore_hccl():
        anchor_group.device_group = device_group
        return True

    anchor_group.restore_hccl = MagicMock(side_effect=restore_hccl)
    manager._lifecycle_anchor_group = anchor_group

    with (
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.get_world_size",
            return_value=4,
        ),
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.torch.npu.current_device",
            return_value=1,
        ),
        patch("vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.barrier") as mock_barrier,
    ):
        assert manager._ensure_lifecycle_anchor() is True

    anchor_group.restore_hccl.assert_called_once_with()
    mock_barrier.assert_called_once_with(group=device_group, device_ids=[1])


def test_hccl_lifecycle_anchor_released_after_recovery():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())
    device_group = object()
    anchor_group = MagicMock(device_group=device_group)
    anchor_group.destroy_hccl.return_value = True
    manager._lifecycle_anchor_group = anchor_group

    with (
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.torch.npu.current_device",
            return_value=3,
        ),
        patch("vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.barrier") as mock_barrier,
    ):
        assert manager.release_lifecycle_anchor() is True

    mock_barrier.assert_called_once_with(group=device_group, device_ids=[3])
    anchor_group.destroy_hccl.assert_called_once_with()


def test_hccl_lifecycle_anchor_initialization_failure_is_safe():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())

    with (
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.torch.distributed.get_world_size",
            return_value=4,
        ),
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.get_world_group",
            return_value=SimpleNamespace(local_rank=0),
        ),
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.init_model_parallel_group",
            side_effect=RuntimeError("new_group failed"),
        ),
        patch("vllm_ascend.device_allocator.sleep_mem_optimized.logger.exception") as mock_log,
    ):
        assert manager._ensure_lifecycle_anchor() is False

    assert manager._lifecycle_anchor_group is None
    mock_log.assert_called_once()


def test_hccl_sleep_preserves_anchor_and_manages_business_groups():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())
    anchor_group = MagicMock(group_name=SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME)
    tp_group = MagicMock(group_name="tp")
    ep_group = MagicMock(group_name="ep")
    manager._lifecycle_anchor_group = anchor_group
    tp_group.destroy_hccl.return_value = True
    ep_group.destroy_hccl.return_value = True
    tp_group.restore_hccl.return_value = True
    ep_group.restore_hccl.return_value = True
    groups = [anchor_group, tp_group, ep_group]

    with (
        patch.object(manager, "_ensure_lifecycle_anchor", return_value=True),
        patch.object(manager, "prepare_moe_hccl_teardown", return_value=True) as mock_prepare_moe,
        patch.object(manager, "iter_alive_group_coordinators", return_value=groups),
    ):
        assert manager.destroy_hccl() == 2
    with patch.object(manager, "iter_alive_group_coordinators", return_value=groups):
        assert manager.restore_hccl() == 2

    anchor_group.destroy_hccl.assert_not_called()
    anchor_group.restore_hccl.assert_not_called()
    mock_prepare_moe.assert_called_once_with()
    tp_group.destroy_hccl.assert_called_once_with()
    ep_group.destroy_hccl.assert_called_once_with()
    tp_group.restore_hccl.assert_called_once_with()
    ep_group.restore_hccl.assert_called_once_with()


def test_hccl_sleep_skips_teardown_when_anchor_initialization_fails():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())
    business_group = MagicMock(group_name="tp")

    with (
        patch.object(manager, "_ensure_lifecycle_anchor", return_value=False),
        patch.object(manager, "iter_alive_group_coordinators", return_value=[business_group]),
    ):
        assert manager.destroy_hccl() == 0
    with patch.object(manager, "iter_alive_group_coordinators", return_value=[business_group]):
        assert manager.restore_hccl() == 0

    business_group.destroy_hccl.assert_not_called()
    business_group.restore_hccl.assert_not_called()


def test_hccl_sleep_prepares_moe_state_before_business_group_teardown():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())
    business_group = MagicMock(group_name="mc2")
    business_group.destroy_hccl.return_value = True
    calls: list[str] = []

    def record_prepare() -> bool:
        calls.append("prepare")
        return True

    def record_destroy() -> bool:
        calls.append("destroy")
        return True

    with (
        patch.object(manager, "_ensure_lifecycle_anchor", return_value=True),
        patch.object(manager, "prepare_moe_hccl_teardown", side_effect=record_prepare),
        patch.object(manager, "iter_alive_group_coordinators", return_value=[business_group]),
    ):
        business_group.destroy_hccl.side_effect = record_destroy
        assert manager.destroy_hccl() == 1

    assert calls == ["prepare", "destroy"]


def test_hccl_wakeup_refreshes_dispatcher_then_moe_runtime_state():
    manager = HcclSleepWakeupManager(MagicMock(), MagicMock())
    calls: list[str] = []

    def record_restore() -> int:
        calls.append("restore")
        return 2

    def record_dispatcher() -> None:
        calls.append("dispatcher")

    def record_runtime() -> None:
        calls.append("runtime")

    with (
        patch.object(manager, "restore_hccl", side_effect=record_restore),
        patch.object(manager, "refresh_moe_hccl_groups", side_effect=record_dispatcher),
        patch.object(manager, "refresh_moe_hccl_runtime_state", side_effect=record_runtime),
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.set_current_vllm_config",
            return_value=nullcontext(),
        ),
    ):
        manager.wakeup()

    assert calls == ["restore", "dispatcher", "runtime"]


def test_sleep_wakeup_releases_anchor_after_aclgraph_recapture():
    model_runner = MagicMock(use_aclgraph=True)
    manager = SleepWakeupManager(MagicMock(), MagicMock(), lambda: model_runner)
    manager.acl_graph.reset_graph = MagicMock()
    manager.acl_graph.reset_graph_manager = MagicMock()
    calls: list[str] = []
    manager.hccl.sleep = MagicMock()
    manager.hccl.wakeup = MagicMock(side_effect=lambda: calls.append("hccl"))
    manager.hccl.release_lifecycle_anchor = MagicMock(side_effect=lambda: calls.append("release"))
    model_runner.capture_model = MagicMock(side_effect=lambda: calls.append("capture"))
    with (
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.torch.npu.mem_get_info",
            side_effect=[(10, 20), (12, 20)],
        ),
        patch(
            "vllm_ascend.device_allocator.sleep_mem_optimized.set_current_vllm_config",
            return_value=nullcontext(),
        ),
    ):
        manager.sleep()
        assert manager.wakeup() is True

    assert calls == ["hccl", "capture", "release"]
    assert manager._asleep is False
    assert manager._hccl_needs_restore is False


def test_reset_graph_manager_uses_release_graphs_and_clear_contracts():
    class StubEncoderGraphManager(EncoderCudaGraphManager):
        def __init__(self):
            self.graphs = {"budget": object()}
            self.cleared = False

        def clear(self):
            self.cleared = True
            self.graphs.clear()

    class LooksLikeManager:
        def __init__(self):
            self.graphs = {"keep": object()}

    target = MagicMock()
    spec_manager = MagicMock(spec=CudaGraphManager)
    encoder = StubEncoderGraphManager()
    looks_like = LooksLikeManager()
    plain_container = {"keep": object()}
    speculator = SimpleNamespace(cudagraph_manager=spec_manager, other=object())
    model_runner = SimpleNamespace(
        cudagraph_manager=target,
        prefill_cudagraph_manager=looks_like,
        decode_cudagraph_manager=plain_container,
        speculator=speculator,
        model_state=SimpleNamespace(encoder_runner=SimpleNamespace(cudagraph_manager=encoder)),
    )

    AclGraphSleepWakeupManager.reset_graph_manager(model_runner)

    target.release_graphs.assert_called_once_with()
    spec_manager.release_graphs.assert_called_once_with()
    assert encoder.cleared is True
    assert encoder.graphs == {}
    # Only EncoderCudaGraphManager may be released through clear(); an object
    # with just a `graphs` attribute or a plain dict is never touched.
    assert "keep" in looks_like.graphs
    assert "keep" in plain_container


def test_reset_graph_clears_wrapper_entries():
    wrapper = MagicMock()
    wrapper.concrete_aclgraph_entries = {"entry": object()}
    wrapper.first_run_finished = True
    with patch("vllm_ascend.compilation.acl_graph._acl_graph_wrappers", [wrapper]):
        AclGraphSleepWakeupManager.reset_graph()

    assert wrapper.concrete_aclgraph_entries == {}
    assert wrapper.first_run_finished is False


def test_wakeup_without_sleep_is_noop():
    model_runner = MagicMock()
    manager = AclGraphSleepWakeupManager(MagicMock(), lambda: model_runner)

    manager.wakeup()

    model_runner.capture_model.assert_not_called()
    assert manager._needs_recapture is False


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_wakeup_retries_after_recapture_failure(rollback_fails):
    model_runner = MagicMock()
    manager = AclGraphSleepWakeupManager(MagicMock(), lambda: model_runner)
    manager._needs_recapture = True
    manager._cleanup_done = True
    model_runner.capture_model.side_effect = [RuntimeError("capture failed"), None]
    manager.reset_graph = MagicMock()
    manager.reset_graph_manager = MagicMock(
        side_effect=[RuntimeError("rollback failed"), None] if rollback_fails else None
    )

    with pytest.raises(RuntimeError, match="rollback failed" if rollback_fails else "capture failed"):
        manager.wakeup()

    assert manager._needs_recapture is True
    if rollback_fails:
        # The rollback reset itself raised, so graph cleanup stays pending.
        assert manager._cleanup_done is False
    else:
        # Both resets succeeded: graphs are released again, so the next wake
        # may retry capture without redoing cleanup first.
        assert manager._cleanup_done is True
    manager.reset_graph.assert_called_once_with()
    manager.reset_graph_manager.assert_called_once_with(model_runner)

    manager.wakeup()

    assert manager._needs_recapture is False
    assert model_runner.capture_model.call_count == 2


@pytest.mark.parametrize(
    ("first_tag", "second_tag"),
    [("kv_cache", "weights"), ("weights", "kv_cache")],
)
def test_wakeup_waits_for_both_pools_in_either_order(first_tag, second_tag):
    manager, model_runner = make_manager()

    manager.sleep()
    assert manager.wakeup(tags=[first_tag]) is False
    # HCCL is restored on the first wake, but neither the anchor nor graph
    # recapture may run until both suspended pools are resident again.
    manager.hccl.wakeup.assert_called_once_with()
    manager.hccl.release_lifecycle_anchor.assert_not_called()
    model_runner.capture_model.assert_not_called()
    assert manager._asleep is True

    assert manager.wakeup(tags=[second_tag]) is True
    # The second wake still must not restore HCCL a second time.
    manager.hccl.wakeup.assert_called_once_with()
    model_runner.capture_model.assert_called_once_with()
    manager.hccl.release_lifecycle_anchor.assert_called_once_with()
    assert manager._asleep is False


def test_sleep_wakeup_manager_skips_duplicate_sleep():
    manager, model_runner = make_manager()

    manager.sleep()
    assert manager.acl_graph._needs_recapture is True
    assert manager.acl_graph._cleanup_done is True
    manager._weights_ready = True
    manager._kv_ready = True
    manager.sleep()

    manager.acl_graph.reset_graph.assert_called_once_with()
    manager.acl_graph.reset_graph_manager.assert_called_once_with(model_runner)
    manager.hccl.sleep.assert_called_once_with()
    assert manager._asleep is True
    assert manager._hccl_needs_restore is True
    assert manager._hccl_cleanup_done is True
    assert manager._weights_ready is False
    assert manager._kv_ready is False


def test_sleep_wakeup_manager_wakeup_without_sleep_is_noop():
    manager, model_runner = make_manager()
    manager.acl_graph.wakeup = MagicMock()

    assert manager.wakeup() is False

    manager.hccl.wakeup.assert_not_called()
    manager.acl_graph.wakeup.assert_not_called()


def test_sleep_wakeup_manager_weights_only_wake_then_sleep_tears_down_hccl_again():
    manager, model_runner = make_manager()

    manager.sleep()
    assert manager.wakeup(tags=["weights"]) is False
    model_runner.capture_model.assert_not_called()
    manager.sleep()
    assert manager.hccl.sleep.call_count == 2
    assert manager.acl_graph.reset_graph.call_count == 1

    # KV-first wake after the second sleep must still wait for weights;
    # stale weights readiness from the previous cycle must not trigger
    # capture_model() early.
    assert manager.wakeup(tags=["kv_cache"]) is False
    model_runner.capture_model.assert_not_called()
    assert manager.wakeup(tags=["weights"]) is True
    model_runner.capture_model.assert_called_once_with()
    manager.acl_graph.reset_graph_manager.assert_called_once_with(model_runner)
    assert manager.hccl.sleep.call_count == 2
    assert manager.hccl.wakeup.call_count == 2
    assert manager.acl_graph.reset_graph.call_count == 1
    assert manager._asleep is False


def test_sleep_wakeup_manager_partial_sleep_failure_is_recoverable():
    manager, model_runner = make_manager()
    # Real ACL graph sleep/wake lifecycle; only the resets and the capture
    # are mocked so flag bookkeeping cannot mask lifecycle regressions.
    manager.hccl.sleep = MagicMock(side_effect=RuntimeError("hccl teardown failed"))

    with pytest.raises(RuntimeError, match="hccl teardown failed"):
        manager.sleep()
    assert manager._asleep is True
    assert manager._hccl_needs_restore is True
    assert manager._hccl_cleanup_done is False
    assert manager.acl_graph._needs_recapture is True

    assert manager.wakeup() is True
    manager.hccl.wakeup.assert_called_once_with()
    model_runner.capture_model.assert_called_once_with()
    manager.hccl.release_lifecycle_anchor.assert_called_once_with()
    assert manager._asleep is False


def test_sleep_wakeup_manager_encoder_only_graph_cleanup():
    manager, model_runner = make_manager(aclgraph=False)
    model_runner.needs_cudagraph_capture = MagicMock(return_value=True)
    manager.acl_graph.sleep = MagicMock()
    manager.acl_graph.wakeup = MagicMock()

    manager.sleep()
    manager.acl_graph.sleep.assert_called_once_with()
    assert manager.wakeup() is True
    manager.acl_graph.wakeup.assert_called_once_with()


def test_acl_graph_wakeup_finishes_partial_cleanup_before_capture():
    model_runner = MagicMock()
    manager = AclGraphSleepWakeupManager(MagicMock(), lambda: model_runner)
    manager._needs_recapture = True
    manager._cleanup_done = False
    manager.reset_graph = MagicMock()
    manager.reset_graph_manager = MagicMock()

    with patch(
        "vllm_ascend.device_allocator.sleep_mem_optimized.set_current_vllm_config",
        return_value=nullcontext(),
    ):
        manager.wakeup()

    manager.reset_graph.assert_called_once_with()
    manager.reset_graph_manager.assert_called_once_with(model_runner)
    model_runner.capture_model.assert_called_once_with()
    assert manager._needs_recapture is False
    assert manager._cleanup_done is False


def test_sleep_retry_after_hccl_failure_tears_down_hccl_again():
    manager, model_runner = make_manager()
    manager.acl_graph.sleep = MagicMock()
    manager.hccl.sleep = MagicMock(side_effect=[RuntimeError("hccl teardown failed"), None])

    with pytest.raises(RuntimeError, match="hccl teardown failed"):
        manager.sleep()
    assert manager._hccl_needs_restore is True
    assert manager._hccl_cleanup_done is False
    manager.sleep()

    assert manager.hccl.sleep.call_count == 2
    assert manager._hccl_needs_restore is True
    assert manager._hccl_cleanup_done is True


def test_hccl_wakeup_failure_keeps_readiness_and_retries():
    manager, model_runner = make_manager()
    manager.hccl.wakeup = MagicMock(side_effect=[RuntimeError("hccl wake failed"), None])

    manager.sleep()
    with pytest.raises(RuntimeError, match="hccl wake failed"):
        manager.wakeup(tags=["weights"])
    assert manager._weights_ready is True
    assert manager._hccl_needs_restore is True
    assert manager._hccl_cleanup_done is False
    assert manager.wakeup(tags=["weights"]) is False
    assert manager._hccl_needs_restore is False
    assert manager.wakeup(tags=["kv_cache"]) is True

    model_runner.capture_model.assert_called_once_with()
    manager.hccl.release_lifecycle_anchor.assert_called_once_with()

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
"""NPUWorker.discard, the worker half of LLM.release_kv_cache_memory()."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch
from vllm.v1.worker import gpu_worker

from tests.ut.worker.mxfp_utils import make_mxfp_layer
from vllm_ascend.attention.attention_c8_mxfp import mxfp_paged_cache_views
from vllm_ascend.attention.mxfp_v_scale import MXFPScalePages, MXFPVScale
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers
from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.utils import MXFPVScaleBlockZeroer
from vllm_ascend.worker.worker import NPUWorker


@pytest.fixture
def calls():
    """One mock that records the device, connector and backend calls in order."""
    return MagicMock()


@pytest.fixture
def worker(monkeypatch, calls):
    for module in (gpu_worker, worker_module):
        monkeypatch.setattr(module, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(module, "get_kv_transfer_group", lambda: calls.connector)
    monkeypatch.setattr(torch.accelerator, "synchronize", calls.sync)
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (0, 1))
    monkeypatch.setattr(worker_module, "global_te", calls.global_te)
    monkeypatch.setattr(NPUWorker, "synchronize_device", lambda self: calls.synchronize_device())
    set_extra_cleanup(monkeypatch, enabled=False)

    worker = object.__new__(NPUWorker)
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enable_nccl_comm_suspend=False))
    allocator = SimpleNamespace(wake_up=calls.backend.resume)
    backend = worker_module.CaMemBackend(lambda: allocator)
    monkeypatch.setattr(backend, "suspend", calls.backend.suspend)
    monkeypatch.setattr(backend, "discard", calls.backend.discard)
    worker._sleep_mode_backend = backend
    worker._extra_cleanup_pending = False
    manager = worker_module.SleepWakeupManager(worker.vllm_config, worker, lambda: worker.model_runner)
    monkeypatch.setattr(manager, "sleep", calls.sleep_wakeup_manager.sleep)
    monkeypatch.setattr(manager, "wakeup", calls.sleep_wakeup_manager.wakeup)
    worker.sleep_wakeup_manager = manager
    model_runner = MagicMock(spec=NPUModelRunner)
    model_runner.kv_block_zeroer = None
    model_runner.extensible_kv_cache = None
    model_runner.model = Mock(named_buffers=Mock(return_value=[]))
    scale = Mock(spec=MXFPVScale, is_bound=True)
    scale.restore_cache.side_effect = calls.scale.restore_cache
    model_runner.compilation_config = SimpleNamespace(
        static_forward_context={"attn": SimpleNamespace(mxfp_v_scale=scale)}
    )
    worker.model_runner = model_runner
    return worker


def set_extra_cleanup(monkeypatch, enabled: bool, *, weight_nz_mode: int = 0) -> None:
    config = SimpleNamespace(
        weight_nz_mode=weight_nz_mode,
        rl_config=SimpleNamespace(enabled=enabled, sleep_mode_extra_cleanup=enabled),
    )
    monkeypatch.setattr(worker_module, "get_ascend_config", lambda: config)


def names(calls) -> list[str]:
    return [name for name, _, _ in calls.mock_calls]


def test_discard_without_connector_skips_registration(monkeypatch, worker, calls):
    for module in (gpu_worker, worker_module):
        monkeypatch.setattr(module, "has_kv_transfer_group", lambda: False)
    worker.discard(("kv_cache",))
    worker.wake_up(["kv_cache"])

    assert names(calls) == [
        "synchronize_device",
        "backend.discard",
        "backend.resume",
        "scale.restore_cache",
        "synchronize_device",
        "synchronize_device",
    ]


def test_discarding_other_tags_leaves_kv_registered(worker, calls):
    worker.discard(("weights",))

    assert names(calls) == ["backend.discard"]


def test_kv_wake_after_discard_skips_extra_cleanup(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=True)

    worker.discard(("kv_cache",))
    worker.wake_up(["kv_cache"])

    # A discard tears down no HCCL group and no ACL graph, so waking must not
    # restore groups or recapture graphs.
    calls.sleep_wakeup_manager.wakeup.assert_not_called()
    calls.backend.resume.assert_called_once_with(["kv_cache"])
    calls.connector.restore_kv_caches.assert_called_once_with()


def test_sleep_after_discard_runs_extra_cleanup_on_wake(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=True)

    worker.discard(("kv_cache",))
    worker.sleep(level=1)
    worker.wake_up()

    calls.sleep_wakeup_manager.sleep.assert_called_once_with()
    calls.sleep_wakeup_manager.wakeup.assert_called_once_with(None)


def test_kv_wake_recovers_a_discard_that_failed_part_way(worker, calls):
    calls.backend.discard.side_effect = RuntimeError("discard failed")

    with pytest.raises(RuntimeError, match="discard failed"):
        worker.discard(("kv_cache",))
    # The executor marks kv_cache asleep anyway; its wake-up remaps whatever
    # the allocator released and registers Mooncake again.
    worker.wake_up(["kv_cache"])

    calls.backend.resume.assert_called_once_with(["kv_cache"])
    calls.connector.restore_kv_caches.assert_called_once_with()


def test_extra_cleanup_stays_pending_when_the_teardown_raises(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=True)
    calls.sleep_wakeup_manager.sleep.side_effect = RuntimeError("HCCL teardown failed")

    with pytest.raises(RuntimeError, match="HCCL teardown failed"):
        worker.sleep(level=1)
    worker.wake_up()

    # Keep the worker-side pending flag set when teardown raises part-way so
    # a subsequent worker.wake_up() restores the destroyed groups.
    calls.sleep_wakeup_manager.wakeup.assert_called_once_with(None)


def test_weights_wake_leaves_the_restore_pending_for_the_kv_wake(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=True)

    worker.sleep(level=1)
    worker.wake_up(["weights"])
    assert worker._extra_cleanup_pending
    worker.wake_up(["kv_cache"])

    # The weights wake restores HCCL; graphs are recaptured on the KV wake.
    assert calls.sleep_wakeup_manager.wakeup.call_args_list == [call(["weights"]), call(["kv_cache"])]
    assert not worker._extra_cleanup_pending


def test_wake_without_a_sleep_skips_extra_cleanup(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=True)

    worker.wake_up()

    calls.sleep_wakeup_manager.wakeup.assert_not_called()
    calls.scale.restore_cache.assert_called_once_with()


@pytest.mark.parametrize("tags", [None, ["weights"], ["kv_cache"]])
@pytest.mark.parametrize("v2", [False, True])
def test_wake_only_clears_after_kv_restore(worker, calls, tags, v2):
    worker._extra_cleanup_pending = True
    if v2:
        worker.model_runner.kv_block_zeroer = Mock()
    else:
        worker.model_runner = Mock(compilation_config=None)
    worker.model_runner._zero_null_block.side_effect = calls.zero

    worker.wake_up(tags)

    expected = [call.backend.resume(tags)]
    if tags is None or "kv_cache" in tags:
        if v2:
            expected.append(call.scale.restore_cache())
        expected.append(call.connector.restore_kv_caches())
    expected.append(call.synchronize_device())
    if v2 and (tags is None or "kv_cache" in tags):
        expected.append(call.zero())
    assert calls.mock_calls == expected + [call.sleep_wakeup_manager.wakeup(tags), call.synchronize_device()]


@pytest.mark.parametrize("operation", ["sleep", "discard"])
def test_kv_hooks_surround_memory_remap(worker, calls, operation):
    if operation == "sleep":
        worker.sleep(level=1)
    else:
        worker.discard(("kv_cache",))

    if operation == "sleep":
        assert names(calls) == ["sync", "connector.unregister_kv_caches", "backend.suspend", "sync"]
    else:
        assert names(calls) == ["synchronize_device", "connector.unregister_kv_caches", "backend.discard"]
    calls.reset_mock()

    worker.wake_up(["weights"])
    calls.scale.restore_cache.assert_not_called()
    calls.connector.restore_kv_caches.assert_not_called()
    calls.global_te.reregister_buffer.assert_not_called()
    calls.reset_mock()

    worker.wake_up(["kv_cache"])
    assert names(calls) == [
        "backend.resume",
        "scale.restore_cache",
        "connector.restore_kv_caches",
        "synchronize_device",
        "synchronize_device",
    ]


def test_kv_only_release_and_wake_work_with_nz_enabled(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=False, weight_nz_mode=1)

    worker.discard(("kv_cache",))
    worker.wake_up(["kv_cache"])

    assert names(calls) == [
        "synchronize_device",
        "connector.unregister_kv_caches",
        "backend.discard",
        "backend.resume",
        "scale.restore_cache",
        "connector.restore_kv_caches",
        "synchronize_device",
        "synchronize_device",
    ]
    calls.backend.discard.assert_called_once_with(("kv_cache",))
    calls.backend.resume.assert_called_once_with(["kv_cache"])


def test_weights_discard_rejects_nz_before_changing_state(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=False, weight_nz_mode=1)

    with pytest.raises(ValueError, match="FRACTAL_NZ"):
        worker.discard(("weights", "kv_cache"))

    assert names(calls) == []


@pytest.mark.parametrize("tags", [None, ["weights"]])
def test_weights_wake_still_rejects_nz(monkeypatch, worker, calls, tags):
    set_extra_cleanup(monkeypatch, enabled=False, weight_nz_mode=1)

    with pytest.raises(ValueError, match="FRACTAL_NZ"):
        worker.wake_up(tags)

    assert names(calls) == []


def _make_c8_mxfp_runner():
    heads, block, k_dim, v_dim, num_pages = 2, 512, 64, 64, 2
    pitch = heads * block * (k_dim + v_dim + (k_dim + v_dim) // 32)
    raw = torch.zeros((num_pages * pitch,), dtype=torch.int8)
    views = mxfp_paged_cache_views(raw, num_pages, heads, k_dim, v_dim, block, page_stride_bytes=pitch)
    layer = make_mxfp_layer(heads, v_dim)
    runner = object.__new__(NPUModelRunner)
    runner.model = layer
    runner.kv_block_zeroer = None
    runner.get_draft_model = lambda: None
    runner.kv_cache_config = SimpleNamespace(num_blocks=num_pages)
    runner.compilation_config = SimpleNamespace(static_forward_context={"attn": layer})
    bind_kv_cache_to_layers({"attn": views}, runner.compilation_config.static_forward_context)
    return raw, layer, runner


def test_discard_and_wake_up_restores_c8_mxfp_v_scale_bytes(worker, calls):
    raw, _, runner = _make_c8_mxfp_runner()
    initial = raw.clone()

    calls.backend.discard.side_effect = lambda _tags: raw.zero_()
    worker.model_runner = runner

    worker.discard(("kv_cache",))
    assert not torch.equal(raw, initial)

    worker.wake_up(["kv_cache"])
    assert torch.equal(raw, initial)


def test_level2_sleep_and_full_wake_up_restores_c8_mxfp_v_scale_bytes(worker, calls):
    raw, layer, runner = _make_c8_mxfp_runner()
    initial = raw.clone()
    initial_scale = layer.v_cache_scale.clone()
    initial_reciprocal = torch.exp2(127 - initial_scale.float()).bfloat16()
    reciprocal = torch.nn.Parameter(initial_reciprocal.clone(), requires_grad=False)
    layer.v_cache_scale_float_reciprocal = reciprocal
    scale_ptr = layer.v_cache_scale.untyped_storage().data_ptr()

    def suspend(discardable):
        assert scale_ptr in discardable
        # Level-2 sleep discards both weights-pool parameters and KV pages.
        layer.v_cache_scale.data.zero_()
        reciprocal.zero_()
        raw.zero_()

    calls.backend.suspend.side_effect = suspend
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=[])
    worker.model_runner = runner

    worker.sleep(level=2)
    assert not torch.equal(raw, initial)

    worker.wake_up()
    assert torch.equal(raw, initial)
    assert torch.equal(layer.v_cache_scale, initial_scale)
    assert torch.equal(reciprocal, initial_reciprocal)


def test_partial_kv_wake_while_weights_asleep_restores_c8_mxfp_v_scale_bytes(worker, calls):
    raw, layer, runner = _make_c8_mxfp_runner()
    initial = raw.clone()
    delegate = Mock()
    delegate.zero_block_ids.side_effect = lambda ids: layer.kv_cache[3][0].zero_()
    runner.kv_block_zeroer = MXFPVScaleBlockZeroer(delegate, MXFPScalePages([layer], runner.kv_cache_config.num_blocks))

    def suspend(_discardable):
        # Any access to the live scale must fail while only the KV pool is mapped.
        del layer.v_cache_scale
        raw.zero_()

    calls.backend.suspend.side_effect = suspend
    worker.model_runner = runner

    worker.sleep(level=1)
    assert not torch.equal(raw, initial)

    registered = []
    calls.connector.restore_kv_caches.side_effect = lambda: registered.append(raw.clone())
    worker.wake_up(["kv_cache"])
    assert len(registered) == 1 and torch.equal(registered[0], initial)
    delegate.zero_block_ids.assert_called_once_with([0])
    assert torch.equal(raw, initial)


@pytest.mark.parametrize("operation", ["reload_weights", "finish_weight_update"])
def test_weight_update_rejects_changed_dense_v_scales_while_kv_resident(monkeypatch, worker, operation):
    _, layer, runner = _make_c8_mxfp_runner()
    worker.model_runner = runner
    monkeypatch.setattr(NPUWorker, "_refresh_recurrent_gate_biases", lambda self: None)
    layer.v_cache_scale.fill_(127)
    MXFPVScale.bind(layer, layer.kv_cache)

    updated_scale = layer.v_cache_scale.clone()

    def update(*_args):
        layer.v_cache_scale.copy_(updated_scale)

    target = runner if operation == "reload_weights" else gpu_worker.Worker
    monkeypatch.setattr(target, operation, update)
    getattr(worker, operation)()  # Unchanged scales are allowed.

    updated_scale[0] = 128
    with pytest.raises(RuntimeError, match="KV cache is resident"):
        getattr(worker, operation)()

    assert torch.all(layer.mxfp_v_scale.value_scale_cpu == 127)
    assert torch.all(layer.kv_cache[3] == 127)


@pytest.mark.parametrize("operation", ["reload_weights", "finish_weight_update"])
def test_weight_update_refreshes_c8_mxfp_v_scale_snapshot_for_next_kv_wake(monkeypatch, worker, calls, operation):
    raw, layer, runner = _make_c8_mxfp_runner()
    updated_scale = ((torch.arange(layer.v_cache_scale.numel(), dtype=torch.int32) + 29) % 250 + 1).to(torch.uint8)
    expected = torch.zeros_like(raw)
    expected_views = mxfp_paged_cache_views(
        expected,
        2,
        2,
        64,
        64,
        512,
        page_stride_bytes=2 * 512 * (64 + 64 + (64 + 64) // 32),
    )
    expected_views[3].copy_(updated_scale.view(2, 64 // 16, 1, 16, 1))

    def suspend(_discardable):
        layer.v_cache_scale.data.zero_()
        raw.zero_()

    calls.backend.suspend.side_effect = suspend
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=[])
    worker.model_runner = runner
    monkeypatch.setattr(NPUWorker, "_refresh_recurrent_gate_biases", lambda self: None)

    worker.sleep(level=2)
    worker.wake_up(["weights"])
    # The weight update must consult actual KV mappings after a partial wake.
    allocation = SimpleNamespace(tag="kv_cache", is_asleep=True)
    monkeypatch.setattr(worker_module.CaMemAllocator, "instance", SimpleNamespace(pointer_to_data={1: allocation}))

    def update_live_scale(*_args, **_kwargs):
        layer.v_cache_scale.data.copy_(updated_scale)

    if operation == "reload_weights":
        runner.reload_weights = update_live_scale
        worker.reload_weights()
    else:
        monkeypatch.setattr(gpu_worker.Worker, "finish_weight_update", update_live_scale)
        worker.finish_weight_update()

    # KV cache is still asleep until wake_up(["kv_cache"]); refresh must not touch it.
    assert torch.count_nonzero(raw) == 0

    worker.wake_up(["kv_cache"])
    assert torch.equal(raw, expected)


def test_wake_up_skips_c8_mxfp_restore_for_non_npu_model_runner(worker, calls):
    worker.model_runner = SimpleNamespace(model=Mock(named_buffers=Mock(return_value=[])))

    worker.wake_up()

    calls.backend.resume.assert_called_once_with(None)
    assert calls.synchronize_device.call_count == 2
    calls.scale.restore_cache.assert_not_called()


def test_failed_scale_restore_blocks_registration_and_allows_retry(worker, calls):
    worker._extra_cleanup_pending = True
    calls.scale.restore_cache.side_effect = [RuntimeError("refill failed"), None]

    with pytest.raises(RuntimeError, match="refill failed"):
        worker.wake_up(["kv_cache"])

    calls.connector.restore_kv_caches.assert_not_called()
    calls.sleep_wakeup_manager.wakeup.assert_not_called()
    assert worker._extra_cleanup_pending
    worker.wake_up(["kv_cache"])
    calls.connector.restore_kv_caches.assert_called_once_with()
    assert not worker._extra_cleanup_pending


def test_sleep_wake_delegates_loader_hooks(monkeypatch, worker, calls):
    calls.loader = Mock()
    monkeypatch.setattr(gpu_worker, "_bound_model_loader", lambda _: calls.loader)
    worker.sleep(level=1)
    worker.wake_up(["weights"])
    calls.loader.on_sleep.assert_called_once_with(1)
    assert calls.mock_calls[-3:] == [
        call.synchronize_device(),
        call.loader.on_wake_up(["weights"]),
        call.synchronize_device(),
    ]
    calls.connector.restore_kv_caches.assert_not_called()

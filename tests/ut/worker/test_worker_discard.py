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
    monkeypatch.setattr(gpu_worker, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(gpu_worker, "get_kv_transfer_group", lambda: calls.connector)
    monkeypatch.setattr(torch.accelerator, "synchronize", calls.sync)
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda: (0, 1))
    monkeypatch.setattr(NPUWorker, "synchronize_device", lambda self: calls.synchronize_device())
    set_extra_cleanup(monkeypatch, enabled=False)

    worker = object.__new__(NPUWorker)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_nccl_comm_suspend=False),
        load_config=SimpleNamespace(release_weight_page_cache=False),
    )
    worker._sleep_mode_backend = calls.backend
    worker._extra_cleanup_pending = False
    worker._kv_cache_reclaimable = False
    worker.sleep_wakeup_manager = calls.sleep_wakeup_manager
    model_runner = MagicMock(spec=NPUModelRunner)
    model_runner.kv_block_zeroer = None
    model_runner.extensible_kv_cache = None
    model_runner.model = Mock()
    scale = Mock(spec=MXFPVScale, is_bound=True)
    scale.restore_weights.side_effect = calls.scale.restore_weights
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
    monkeypatch.setattr(gpu_worker, "has_kv_transfer_group", lambda: False)
    worker.discard(("kv_cache",))
    worker.wake_up(["kv_cache"])

    calls.connector.unregister_kv_caches.assert_not_called()
    calls.connector.restore_kv_caches.assert_not_called()
    calls.backend.discard.assert_called_once_with(("kv_cache",))
    calls.backend.resume.assert_called_once_with(["kv_cache"])
    calls.scale.restore_cache.assert_called_once_with()


def test_discarding_other_tags_leaves_kv_registered(worker, calls):
    worker.discard(("weights",))

    assert not worker._kv_cache_suspended
    assert names(calls) == ["backend.discard"]


@pytest.mark.parametrize("tags", [None, ["kv_cache"]], ids=["full", "after_kv_discard"])
def test_wake_without_sleep_skips_extra_cleanup(monkeypatch, worker, calls, tags):
    set_extra_cleanup(monkeypatch, enabled=True)
    if tags is not None:
        worker.discard(tuple(tags))

    worker.wake_up(tags)

    calls.sleep_wakeup_manager.wakeup.assert_not_called()
    calls.backend.resume.assert_called_once_with(tags)
    calls.connector.restore_kv_caches.assert_called_once_with()
    calls.scale.restore_cache.assert_called_once_with()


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


@pytest.mark.parametrize("failure", ["sync", "teardown"])
def test_extra_cleanup_pending_on_sleep_failure(monkeypatch, worker, calls, failure):
    set_extra_cleanup(monkeypatch, enabled=True)
    step = calls.synchronize_device if failure == "sync" else calls.sleep_wakeup_manager.sleep
    step.side_effect = RuntimeError(f"{failure} failed")

    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        worker.sleep()

    if failure == "sync":
        assert calls.mock_calls == [call.synchronize_device()]
        assert not worker._extra_cleanup_pending
        return

    assert calls.mock_calls == [call.synchronize_device(), call.sleep_wakeup_manager.sleep()]
    assert worker._extra_cleanup_pending
    worker.wake_up()
    calls.sleep_wakeup_manager.wakeup.assert_called_once_with(None)


@pytest.mark.parametrize("first_tag", ["weights", "test_tag"])
def test_non_kv_wake_leaves_restore_pending_until_kv_wakes(monkeypatch, worker, calls, first_tag):
    set_extra_cleanup(monkeypatch, enabled=True)

    worker.sleep(level=1)
    worker.wake_up([first_tag])
    assert worker._extra_cleanup_pending
    worker.wake_up(["kv_cache"])

    expected = [call([first_tag]), call(["kv_cache"])]
    assert calls.backend.resume.call_args_list == expected
    assert calls.sleep_wakeup_manager.wakeup.call_args_list == expected
    assert not worker._extra_cleanup_pending


@pytest.mark.parametrize("tags", [None, ["weights"], ["kv_cache"]])
@pytest.mark.parametrize("v2", [False, True])
def test_wake_restores_scales_before_regular_null_block_clear(worker, calls, tags, v2):
    worker._extra_cleanup_pending = True
    if v2:
        worker.model_runner.kv_block_zeroer = Mock()
    else:
        worker.model_runner = SimpleNamespace(model=Mock(), _zero_null_block=Mock())
    worker.model_runner._zero_null_block.side_effect = calls.zero

    worker.wake_up(tags)

    expected = [call.backend.resume(tags)]
    wake_kv = tags is None or "kv_cache" in tags
    if wake_kv:
        expected.append(call.connector.restore_kv_caches())
    expected.append(call.synchronize_device())
    if v2 and (tags is None or "weights" in tags):
        expected.append(call.scale.restore_weights())
    if v2 and wake_kv:
        expected.append(call.scale.restore_cache())
        expected.append(call.zero())
    assert calls.mock_calls == expected + [call.sleep_wakeup_manager.wakeup(tags), call.synchronize_device()]


@pytest.mark.parametrize("operation", ["sleep", "discard"])
def test_kv_hooks_surround_memory_remap(worker, calls, operation):
    if operation == "sleep":
        worker.sleep(level=1)
    else:
        worker.discard(("kv_cache",))

    assert worker._kv_cache_suspended
    if operation == "sleep":
        assert names(calls) == ["sync", "connector.unregister_kv_caches", "backend.suspend", "sync"]
    else:
        assert names(calls) == ["synchronize_device", "connector.unregister_kv_caches", "backend.discard"]
    calls.reset_mock()

    worker.wake_up(["weights"])
    assert worker._kv_cache_suspended
    calls.scale.restore_cache.assert_not_called()
    calls.connector.restore_kv_caches.assert_not_called()
    calls.reset_mock()

    worker.wake_up(["kv_cache"])
    assert not worker._kv_cache_suspended
    assert names(calls) == [
        "backend.resume",
        "connector.restore_kv_caches",
        "synchronize_device",
        "scale.restore_cache",
        "synchronize_device",
    ]


def test_kv_only_release_and_wake_work_with_nz_enabled(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=False, weight_nz_mode=1)

    worker.discard(("kv_cache",))
    worker.wake_up(["kv_cache"])

    calls.connector.unregister_kv_caches.assert_called_once_with()
    calls.backend.discard.assert_called_once_with(("kv_cache",))
    calls.backend.resume.assert_called_once_with(["kv_cache"])
    calls.scale.restore_cache.assert_called_once_with()
    calls.connector.restore_kv_caches.assert_called_once_with()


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


def _attach_mxfp_zeroer(runner, layer):
    delegate = Mock()
    delegate.zero_block_ids.side_effect = lambda ids: layer.kv_cache[3][0].zero_()
    runner.kv_block_zeroer = MXFPVScaleBlockZeroer(delegate, MXFPScalePages([layer], runner.kv_cache_config.num_blocks))
    return delegate


def test_level2_sleep_and_full_wake_up_restores_c8_mxfp_v_scale_bytes(worker, calls):
    raw, layer, runner = _make_c8_mxfp_runner()
    delegate = _attach_mxfp_zeroer(runner, layer)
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
    assert not worker._kv_cache_suspended
    delegate.zero_block_ids.assert_called_once_with([0])
    assert torch.equal(raw, initial)
    assert torch.equal(layer.v_cache_scale, initial_scale)
    assert torch.equal(reciprocal, initial_reciprocal)


def test_partial_kv_wake_while_weights_asleep_restores_c8_mxfp_v_scale_bytes(worker, calls):
    raw, layer, runner = _make_c8_mxfp_runner()
    initial = raw.clone()
    delegate = _attach_mxfp_zeroer(runner, layer)

    def suspend(_discardable):
        # Any access to the live scale must fail while only the KV pool is mapped.
        del layer.v_cache_scale
        raw.zero_()

    calls.backend.suspend.side_effect = suspend
    worker.model_runner = runner

    worker.sleep(level=1)
    assert not torch.equal(raw, initial)

    worker.wake_up(["kv_cache"])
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

    def update_live_scale(*_args, **_kwargs):
        layer.v_cache_scale.data.copy_(updated_scale)

    target = runner if operation == "reload_weights" else gpu_worker.Worker
    monkeypatch.setattr(target, operation, update_live_scale)
    getattr(worker, operation)()

    # KV cache is still asleep until wake_up(["kv_cache"]); refresh must not touch it.
    assert torch.count_nonzero(raw) == 0

    worker.wake_up(["kv_cache"])
    assert torch.equal(raw, expected)


def test_failed_scale_restore_leaves_graph_recovery_pending_for_retry(monkeypatch, worker, calls):
    set_extra_cleanup(monkeypatch, enabled=True)
    worker.sleep()
    calls.scale.restore_cache.side_effect = [RuntimeError("refill failed"), None]

    with pytest.raises(RuntimeError, match="refill failed"):
        worker.wake_up(["kv_cache"])

    calls.connector.restore_kv_caches.assert_called_once_with()
    calls.sleep_wakeup_manager.wakeup.assert_not_called()
    assert worker._extra_cleanup_pending
    assert worker._kv_cache_suspended

    worker.wake_up(["kv_cache"])
    assert calls.scale.restore_cache.call_count == 2
    calls.sleep_wakeup_manager.wakeup.assert_called_once_with(["kv_cache"])
    assert not worker._extra_cleanup_pending
    assert not worker._kv_cache_suspended


def test_sleep_wake_delegates_loader_hooks(monkeypatch, worker, calls):
    calls.loader = Mock()
    monkeypatch.setattr(gpu_worker, "_bound_model_loader", lambda _: calls.loader)
    worker.sleep(level=1)
    worker.wake_up(["weights"])
    calls.loader.on_sleep.assert_called_once_with(1)
    assert calls.mock_calls[-4:] == [
        call.synchronize_device(),
        call.loader.on_wake_up(["weights"]),
        call.scale.restore_weights(),
        call.synchronize_device(),
    ]
    calls.connector.restore_kv_caches.assert_not_called()


@pytest.mark.parametrize(
    ("action", "tags", "resets"),
    [
        ("refresh", None, True),
        ("wake", None, True),
        ("wake", ["weights"], True),
        ("wake", ["kv_cache"], False),
    ],
)
def test_model_weight_caches_reset_on_weight_refresh(monkeypatch, worker, action, tags, resets):
    model = Mock()
    draft = Mock()
    if action == "refresh":
        worker.model_runner = SimpleNamespace(
            model=model,
            get_model=Mock(return_value=model),
            get_draft_model=Mock(return_value=draft),
            compilation_config=SimpleNamespace(static_forward_context={}),
        )
        worker._kv_cache_suspended = False
        monkeypatch.setattr(NPUWorker, "_refresh_recurrent_gate_biases", lambda self: None)
        worker._refresh_after_weight_update()
    else:
        worker.model_runner.model = model
        worker.model_runner.get_model = Mock(return_value=model)
        worker.model_runner.get_draft_model = Mock(return_value=draft)
        worker.wake_up(tags)

    if resets:
        model.reset_weight_dependent_caches.assert_called_once_with()
        draft.reset_weight_dependent_caches.assert_called_once_with()
    else:
        model.reset_weight_dependent_caches.assert_not_called()
        draft.reset_weight_dependent_caches.assert_not_called()


def test_weight_cache_refresh_reaches_the_model_through_the_registered_wrapper():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM

    # The registered target model wraps the LLM; the worker only sees the wrapper.
    wrapper = SimpleNamespace(language_model=Mock())
    AscendDeepseekV41ForCausalLM.reset_weight_dependent_caches(wrapper)
    wrapper.language_model.reset_weight_dependent_caches.assert_called_once_with()


def test_dspark_draft_weight_load_refreshes_weight_dependent_caches(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_ascend.models.deepseek_v41 import dspark

    reset = Mock()
    draft = SimpleNamespace(
        model=SimpleNamespace(
            get_expert_mapping=lambda: [],
            num_dspark_layers=0,
            layers={},
            vllm_config=SimpleNamespace(attention_config=SimpleNamespace(backend=None)),
        ),
        config=SimpleNamespace(num_attention_heads=64),
        rotation_path=None,
        named_parameters=lambda *args, **kwargs: iter(()),
        _remap_dspark_name=lambda name: None,
        reset_weight_dependent_caches=reset,
    )
    monkeypatch.setattr(dspark, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(dspark, "get_tensor_model_parallel_rank", lambda: 0)
    from vllm_ascend.models.deepseek_v41 import input_projections

    monkeypatch.setattr(input_projections, "prepare_flashmla_input_projections", lambda layers: None)
    assert dspark.DSparkDeepseekV41ForCausalLM.load_weights(draft, []) == set()
    reset.assert_called_once_with()

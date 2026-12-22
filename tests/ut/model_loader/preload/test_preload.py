# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest
import torch

from vllm_ascend.model_loader.preload import PRELOAD_REQUIREMENT, preload_supported

if not preload_supported():
    pytest.skip(f"Ascend preload requires {PRELOAD_REQUIREMENT}", allow_module_level=True)

from vllm.config.load import LoadConfig  # noqa: E402
from vllm.preload.protocol import WeightCacheState, WeightCacheUnavailableError  # noqa: E402
from vllm.preload.transport import SeedConfig  # noqa: E402

from vllm_ascend.model_loader.preload import config, npu_ipc  # noqa: E402
from vllm_ascend.model_loader.preload import daemon as ascend_daemon  # noqa: E402
from vllm_ascend.model_loader.preload import loader as ascend_loader  # noqa: E402


def _loader(fallback=True):
    extra = {"socket_path": "/tmp/ascend-preload.sock", "fallback": fallback}
    load_config = LoadConfig(load_format="ipc_cache", model_loader_extra_config=extra)
    return ascend_loader.AscendIpcWeightCacheLoader(load_config)


@pytest.mark.parametrize("name", ["torch_ipc", "npu_ipc"])
def test_default_and_npu_backends_select_npu_ipc(name):
    assert npu_ipc.resolve_npu_backend(name) == npu_ipc.NPU_IPC_BACKEND


def test_vmm_backend_is_rejected():
    with pytest.raises(ValueError, match="vmm_ipc"):
        npu_ipc.resolve_npu_backend("vmm_ipc")


def test_patch_registers_backend_daemon_and_platform_check(monkeypatch):
    from vllm.entrypoints.cli import preload as cli
    from vllm.platforms import current_platform
    from vllm.preload import daemon, protocol
    from vllm.preload.ipc_backends import IPC_BACKENDS

    from vllm_ascend.patch.platform.patch_preload import apply_preload_patch, check_ipc_platform_support

    apply_preload_patch()
    original = daemon._run_daemon_original
    apply_preload_patch()
    assert daemon._run_daemon_original is original
    assert IPC_BACKENDS[npu_ipc.NPU_IPC_BACKEND] is npu_ipc.NPUIPCBackend
    assert daemon.WeightCacheDaemon is ascend_daemon.AscendWeightCacheDaemon
    assert daemon._run_daemon is ascend_daemon.run_ascend_daemon
    assert protocol.check_ipc_platform_support is check_ipc_platform_support
    assert cli.check_ipc_platform_support is check_ipc_platform_support
    monkeypatch.setattr(current_platform, "device_type", "npu", raising=False)
    check_ipc_platform_support()


def test_registration_selects_ascend_loader(monkeypatch):
    from vllm.model_executor import model_loader
    from vllm.model_executor.model_loader.ipc_weight_cache_loader import IpcWeightCacheLoader

    from vllm_ascend.model_loader.preload import register_preload_loader

    monkeypatch.setitem(model_loader._LOAD_FORMAT_TO_MODEL_LOADER, "ipc_cache", IpcWeightCacheLoader)
    register_preload_loader()
    register_preload_loader()
    loader = model_loader.get_model_loader(LoadConfig(load_format="ipc_cache"))
    assert isinstance(loader, ascend_loader.AscendIpcWeightCacheLoader)


def test_cpu_storage_ships_by_value():
    storage = torch.arange(4, dtype=torch.uint8).untyped_storage()
    entry = npu_ipc.NPUIPCBackend().export_storage(npu_ipc.StorageRecord(owner=storage, storage=storage))
    assert entry.ipc_args is None
    record = entry.rebuild(device_index=3)
    assert bytes(record.storage) == bytes(storage)


def test_npu_storage_exports_handle_and_retargets_device(monkeypatch):
    buffer = Mock(device=SimpleNamespace(type="npu"))
    monkeypatch.setattr(npu_ipc, "storage_bytes", lambda _: buffer)
    reducer = Mock(return_value=(object(), tuple(range(12))))
    monkeypatch.setattr(torch.multiprocessing.reductions, "reduce_tensor", reducer)
    entry = npu_ipc.NPUStorageEntry.from_storage(Mock())
    reducer.assert_called_once_with(buffer)

    rebuilt = Mock(device=SimpleNamespace(type="npu"))
    rebuild = Mock(return_value=rebuilt)
    monkeypatch.setitem(
        sys.modules, "torch_npu.multiprocessing.reductions", SimpleNamespace(rebuild_npu_tensor=rebuild)
    )
    record = entry.rebuild(device_index=5)
    args = rebuild.call_args.args
    assert args[npu_ipc.IPC_DEVICE_INDEX] == 5
    assert args[:6] == tuple(range(6))
    assert record.owner is rebuilt


def test_nz_tensors_are_rejected_before_export(monkeypatch):
    nz_weight = Mock(device=SimpleNamespace(type="npu"))
    model = Mock(named_parameters=Mock(return_value=[("weight", nz_weight)]), named_buffers=Mock(return_value=[]))
    monkeypatch.setattr(npu_ipc.torch_npu, "get_npu_format", lambda tensor: 29 if tensor is nz_weight else 2)
    with pytest.raises(ValueError, match="ND tensors"):
        npu_ipc.check_nd_tensors(model)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"weight_cache_backend": "vmm_ipc"}, "vmm_ipc"),
        ({"seed_config": SeedConfig(source="/tmp/peer.sock", seed_weights=True)}, "seeding"),
        ({"warmup_cache_stores": ["mooncake"]}, "warmup-cache-stores"),
    ],
)
def test_daemon_rejects_unsupported_upstream_features(monkeypatch, kwargs, match):
    base_init = Mock()
    monkeypatch.setattr(ascend_daemon.AscendWeightCacheDaemon.__bases__[0], "__init__", base_init)
    with pytest.raises(ValueError, match=match):
        ascend_daemon.AscendWeightCacheDaemon(Mock(), 0, 0, "tcp://127.0.0.1:1", **kwargs)
    base_init.assert_not_called()


def test_daemon_maps_default_backend_to_npu_ipc(monkeypatch):
    base_init = Mock(return_value=None)
    monkeypatch.setattr(ascend_daemon.AscendWeightCacheDaemon.__bases__[0], "__init__", base_init)
    ascend_daemon.AscendWeightCacheDaemon(Mock(), 0, 0, "tcp://127.0.0.1:1", seed_config=SeedConfig())
    assert base_init.call_args.kwargs["weight_cache_backend"] == npu_ipc.NPU_IPC_BACKEND


def test_daemon_capture_checks_layout_and_clears_rope_first(monkeypatch):
    from vllm_ascend.ops import rotary_embedding as rope

    order = []
    instance = ascend_daemon.AscendWeightCacheDaemon.__new__(ascend_daemon.AscendWeightCacheDaemon)
    instance.model = torch.nn.Module()
    monkeypatch.setattr(ascend_daemon, "check_nd_tensors", lambda _: order.append("check ND"))
    monkeypatch.setattr(rope, "clear_rope_caches", lambda: order.append("clear rope"))
    monkeypatch.setattr(
        ascend_daemon.AscendWeightCacheDaemon.__bases__[0], "capture_state", lambda _: order.append("upstream capture")
    )
    monkeypatch.setattr(torch.npu, "empty_cache", lambda: order.append("empty cache"), raising=False)
    instance.capture_state()
    assert order == ["check ND", "clear rope", "upstream capture", "empty cache"]


def test_daemon_warmup_skips_flashinfer_caches():
    instance = ascend_daemon.AscendWeightCacheDaemon.__new__(ascend_daemon.AscendWeightCacheDaemon)
    instance.warmup_caches = [Mock()]
    instance.warmup()
    instance.warmup_caches[0].warmup.assert_not_called()


def test_spawn_target_installs_patches_before_plugins(monkeypatch):
    import vllm.plugins
    from vllm.preload import daemon

    import vllm_ascend
    from vllm_ascend.patch.platform import patch_preload

    order: list[str | tuple[str, tuple, dict]] = []
    monkeypatch.setattr(vllm_ascend, "_ensure_global_patch", lambda: order.append("global patches"))
    monkeypatch.setattr(patch_preload, "apply_preload_patch", lambda: order.append("device adapters"))
    monkeypatch.setattr(vllm.plugins, "load_general_plugins", lambda: order.append("plugins"))
    monkeypatch.setattr(daemon, "_run_daemon_original", lambda *a, **k: order.append(("daemon", a, k)), raising=False)
    ascend_daemon.run_ascend_daemon(1, weight_cache_backend="torch_ipc")
    assert order == [
        "global patches",
        "device adapters",
        "plugins",
        ("daemon", (1,), {"weight_cache_backend": "torch_ipc"}),
    ]


@pytest.fixture
def loader_setup(monkeypatch):
    from vllm.model_executor.model_loader import ipc_weight_cache_loader as upstream

    monkeypatch.setattr(ascend_loader, "validate_preload_config", Mock())
    monkeypatch.setattr(upstream, "check_weight_cache_loader_support", Mock())
    monkeypatch.setattr(ascend_loader, "model_construction_state", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    return upstream


@pytest.mark.parametrize(
    "error,recoverable",
    [
        (RuntimeError("acl::AclIpcOpenEventHandle(*handle, &event_), error code is 107017"), True),
        (RuntimeError("acl::AclrtIpcMemImportByKey(...), error code is 507899"), True),
        (torch.OutOfMemoryError("NPU out of memory"), False),
        (RuntimeError("acl::AclrtIpcMemImportByKey(...), error code is 207001"), False),
        (RuntimeError("unrelated operation, error code is 507899"), False),
    ],
)
def test_ipc_rebuild_failure_policy(monkeypatch, loader_setup, error, recoverable):
    upstream = loader_setup
    loader = _loader()
    entry = npu_ipc.NPUStorageEntry(ipc_args=tuple(range(15)))
    response = {"status": "ok", "gpu_uuid": "uuid", "backend": "torch_ipc", "storages": [entry]}
    monkeypatch.setattr(upstream, "build_weight_cache_key", Mock())
    monkeypatch.setattr(loader, "_connect", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(loader, "_check_gpu_uuid", Mock())
    monkeypatch.setattr(upstream, "send_msg", Mock())
    monkeypatch.setattr(upstream, "recv_msg", lambda _: response)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setitem(
        sys.modules, "torch_npu.multiprocessing.reductions", SimpleNamespace(rebuild_npu_tensor=Mock(side_effect=error))
    )
    disk_load = Mock(return_value=torch.nn.Module())
    monkeypatch.setattr(upstream.IpcWeightCacheLoader, "_fallback_load", disk_load)
    if recoverable:
        assert loader.load_model(SimpleNamespace(), SimpleNamespace()) is disk_load.return_value
        disk_load.assert_called_once()
    else:
        with pytest.raises(RuntimeError) as exc:
            loader.load_model(SimpleNamespace(), SimpleNamespace())
        assert exc.value is error
        disk_load.assert_not_called()


def test_zero_copy_load_marks_daemon_owned_weights(monkeypatch, loader_setup):
    from vllm_ascend.ops import rotary_embedding as rope

    upstream = loader_setup
    model = torch.nn.Module()
    loader = _loader(fallback=False)
    state = WeightCacheState(manifest={"tensors": {}}, storages=[], aliases={}, attrs={})
    monkeypatch.setattr(loader, "_fetch_state", Mock(return_value=state))
    monkeypatch.setattr(loader, "_watch_daemon", Mock())
    monkeypatch.setattr(upstream.IpcWeightCacheLoader, "_build_model", lambda *_: model)
    rebind = Mock()
    monkeypatch.setattr(rope, "rebind_rope_caches", rebind)
    assert loader.load_model(SimpleNamespace(), SimpleNamespace()) is model
    rebind.assert_called_once_with(model)
    with pytest.raises(ValueError, match="daemon-owned"):
        config.require_private_weights(model, "reset_weights")


def test_disk_fallback_keeps_private_weights(monkeypatch, loader_setup):
    upstream = loader_setup
    model = torch.nn.Module()
    loader = _loader(fallback=True)
    monkeypatch.setattr(loader, "_fetch_state", Mock(side_effect=WeightCacheUnavailableError("daemon down")))
    monkeypatch.setattr(upstream.IpcWeightCacheLoader, "_fallback_load", lambda *_: model)
    assert loader.load_model(SimpleNamespace(), SimpleNamespace()) is model
    config.require_private_weights(model, "reset_weights")


def test_failed_build_does_not_mark_weights(monkeypatch, loader_setup):
    from vllm_ascend.ops import rotary_embedding as rope

    upstream = loader_setup
    loader = _loader(fallback=False)
    state = WeightCacheState(manifest={"tensors": {}}, storages=[], aliases={}, attrs={})
    monkeypatch.setattr(loader, "_fetch_state", Mock(return_value=state))
    monkeypatch.setattr(upstream.IpcWeightCacheLoader, "_build_model", lambda *_: torch.nn.Module())
    monkeypatch.setattr(rope, "rebind_rope_caches", Mock(side_effect=RuntimeError("rebind failed")))
    with pytest.raises(RuntimeError, match="rebind failed"):
        loader.load_model(SimpleNamespace(), SimpleNamespace())
    assert not loader._imported_daemon_weights


def test_standalone_reload_stays_unsupported():
    with pytest.raises(NotImplementedError):
        _loader().load_weights(torch.nn.Module(), Mock())


def _vllm_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            quantization=None,
            hf_config=SimpleNamespace(),
            is_moe=False,
            use_mla=False,
            is_multimodal_model=False,
            runner_type="generate",
            enable_sleep_mode=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=None,
        lora_config=None,
        cache_config=SimpleNamespace(),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
    )


@pytest.fixture
def valid_config(monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    monkeypatch.setattr(config, "init_ascend_config", lambda _: SimpleNamespace(weight_nz_mode=0, enable_fused_mc2=0))
    monkeypatch.setattr(config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    return _vllm_config()


def test_preload_hardware_support_scope(valid_config, monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    for device_type in AscendDeviceType:
        monkeypatch.setattr(config, "get_current_hardware_profile", lambda d=device_type: get_hardware_profile(d))
        if device_type in (AscendDeviceType.A2, AscendDeviceType.A3):
            config.validate_preload_config(valid_config)
        else:
            with pytest.raises(ValueError, match="supported only on Atlas A2 and Atlas A3"):
                config.validate_preload_config(valid_config)


def test_preload_supports_tp_dense_and_pure_tp_moe(valid_config):
    valid_config.parallel_config.tensor_parallel_size = 2
    config.validate_preload_config(valid_config)
    valid_config.model_config.is_moe = True
    config.validate_preload_config(valid_config)


def test_preload_rejects_moe_with_fused_mc2(valid_config, monkeypatch):
    valid_config.model_config.is_moe = True
    monkeypatch.setattr(config, "init_ascend_config", lambda _: SimpleNamespace(weight_nz_mode=0, enable_fused_mc2=1))
    with pytest.raises(ValueError, match="enable_fused_mc2=0"):
        config.validate_preload_config(valid_config)


@pytest.mark.parametrize(
    "owner,field,value,message",
    [
        ("model_config", "dtype", torch.float32, "BF16"),
        ("model_config", "quantization", "ascend", "quantized"),
        ("model_config", "use_mla", True, "non-MLA text"),
        ("model_config", "is_multimodal_model", True, "non-MLA text"),
        ("model_config", "is_hybrid", True, "hybrid"),
        ("model_config", "is_attention_free", True, "attention-free"),
        ("model_config", "runner_type", "pooling", "generate"),
        ("model_config", "enable_sleep_mode", True, "sleep"),
        ("root", "speculative_config", object(), "speculative"),
        ("root", "lora_config", object(), "LoRA"),
        ("root", "weight_transfer_config", object(), "weight transfer"),
        ("root", "kv_transfer_config", object(), "cache transfer"),
        ("parallel_config", "pipeline_parallel_size", 2, "PP"),
        ("parallel_config", "data_parallel_size", 2, "DP"),
        ("parallel_config", "enable_expert_parallel", True, "EP"),
        ("parallel_config", "prefill_context_parallel_size", 2, "context"),
    ],
)
def test_invalid_config_fails_before_loading(valid_config, owner, field, value, message):
    setattr(valid_config if owner == "root" else getattr(valid_config, owner), field, value)
    with pytest.raises(ValueError, match=message):
        config.validate_preload_config(valid_config)


def test_nz_config_requires_explicit_nd(valid_config, monkeypatch):
    monkeypatch.setattr(config, "init_ascend_config", lambda _: SimpleNamespace(weight_nz_mode=2))
    with pytest.raises(ValueError, match="weight_nz_mode"):
        config.validate_preload_config(valid_config)


def test_finegrained_tp_is_rejected_but_default_is_supported(valid_config, monkeypatch):
    from vllm_ascend.ascend_config import FinegrainedTPConfig

    ascend = SimpleNamespace(weight_nz_mode=0, finegrained_tp_config=FinegrainedTPConfig())
    monkeypatch.setattr(config, "init_ascend_config", lambda _: ascend)
    config.validate_preload_config(valid_config)
    ascend.finegrained_tp_config = SimpleNamespace(mlp_tensor_parallel_size=2)
    with pytest.raises(ValueError, match="fine-grained"):
        config.validate_preload_config(valid_config)


def test_cpu_offload_rejected(valid_config):
    valid_config.offload_config.uva.cpu_offload_gb = 1
    with pytest.raises(ValueError, match="offloading"):
        config.validate_preload_config(valid_config)


@pytest.mark.parametrize("operation", ["sleep", "reload_weights", "update_weights", "reset_weights"])
def test_mutating_operations_reject_only_daemon_owned_weights(operation):
    private = torch.nn.Module()
    config.require_private_weights(private, operation)
    config.require_private_weights(None, operation)
    shared = torch.nn.Module()
    config.mark_daemon_owned_weights(shared)
    with pytest.raises(ValueError, match="daemon-owned"):
        config.require_private_weights(shared, operation)


def test_preprocessed_linear_does_not_transform_shared_weight(monkeypatch):
    from vllm.model_executor.utils import weights_already_processed

    from vllm_ascend.ops import linear

    layer = torch.nn.Linear(4, 4)
    weight = layer.weight
    transform = Mock(side_effect=AssertionError("shared weights must not be transformed"))
    monkeypatch.setattr(linear, "maybe_trans_nz", transform)
    with weights_already_processed():
        linear.AscendUnquantizedLinearMethod().process_weights_after_loading(layer)
    assert layer.weight is weight
    transform.assert_not_called()


@pytest.mark.parametrize("separate_storages", [False, True])
def test_rope_globals_bind_imported_buffers_and_preserve_fast_path(monkeypatch, separate_storages):
    from vllm_ascend.ops import rotary_embedding as rope

    model = object.__new__(rope.AscendRotaryEmbedding)
    torch.nn.Module.__init__(model)
    interleaved = torch.arange(48, dtype=torch.float32).reshape(6, 2, 4)
    cos, sin = interleaved[:, 0], interleaved[:, 1]
    model.register_buffer("cos_sin_cache", torch.ones(6, 8))
    model.register_buffer("_rope_derived_cos_cache", cos.clone() if separate_storages else cos)
    model.register_buffer("_rope_derived_sin_cache", sin.clone() if separate_storages else sin)
    for name in ("_cos_sin_cache", "_cos_cache", "_sin_cache", "_cos_sin_flat"):
        monkeypatch.setattr(rope, name, None)
    rope.rebind_rope_caches(model)
    assert rope._cos_sin_cache is model.cos_sin_cache
    torch.testing.assert_close(rope._cos_sin_flat, interleaved.flatten(0, 1))
    if separate_storages:
        assert rope._cos_sin_flat is model._rope_preload_interleaved_cache
        assert "_rope_preload_interleaved_cache" not in model.state_dict()
    else:
        assert rope._cos_sin_flat.data_ptr() == interleaved.data_ptr()
        assert not hasattr(model, "_rope_preload_interleaved_cache")


@pytest.mark.parametrize("rotary_class", ["AscendYaRNRotaryEmbedding", "AscendGemma4RotaryEmbedding"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rope_without_derived_buffers_rebinds_meta_cache(monkeypatch, rotary_class, dtype):
    from vllm_ascend.ops import rotary_embedding as rope

    model = object.__new__(getattr(rope, rotary_class))
    torch.nn.Module.__init__(model)
    model.register_buffer("cos_sin_cache", torch.empty(16, 8, dtype=dtype, device="meta"), persistent=False)
    for name in ("_cos_sin_cache", "_cos_cache", "_sin_cache", "_cos_sin_flat", "_cos_slice", "_sin_slice"):
        monkeypatch.setattr(rope, name, None)
    rope._record_cos_sin_cache(model.cos_sin_cache)
    cache = torch.arange(128, dtype=torch.float32).reshape(16, 8).to(dtype)
    # IPC binding replaces the meta buffer with the daemon's storage.
    model._buffers["cos_sin_cache"] = cache
    assert rope._cos_sin_cache.is_meta
    rope.rebind_rope_caches(model)
    assert rope._cos_sin_cache is cache
    assert rope._cos_cache is rope._sin_cache is rope._cos_sin_flat is None

    monkeypatch.setattr(rope, "_cos", torch.ones(1, 2, 1, 8, dtype=dtype))
    monkeypatch.setattr(rope, "_sin", torch.zeros(1, 2, 1, 8, dtype=dtype))
    positions = torch.tensor([1, 3])
    rope.update_cos_sin(positions)
    torch.testing.assert_close(rope._cos_slice, cache[positions, :4].repeat(1, 2).reshape(1, 2, 1, 8))
    torch.testing.assert_close(rope._sin_slice, cache[positions, 4:].repeat(1, 2).reshape(1, 2, 1, 8))


@pytest.mark.parametrize("failure_stage", ["construction", "rope_rebind"])
def test_failed_ipc_build_restores_rope_and_attention_registry(monkeypatch, failure_stage):
    from vllm.model_executor.layers import rotary_embedding as upstream_rope
    from vllm.model_executor.model_loader.ipc_weight_cache_loader import IpcWeightCacheLoader

    from vllm_ascend.ops import rotary_embedding as rope

    fields = ("_cos_sin_cache", "_cos_cache", "_sin_cache", "_cos_sin_flat")
    previous = {name: object() for name in fields}
    for name, value in previous.items():
        monkeypatch.setattr(rope, name, value)
    original_rope = {"existing": object()}
    instances = dict(original_rope)
    monkeypatch.setattr(upstream_rope, "_ROPE_DICT", instances)
    original_context = {"existing": object()}
    context = dict(original_context)
    cfg = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))

    def build_model(*args):
        assert not upstream_rope._ROPE_DICT
        assert all(getattr(rope, name) is None for name in fields)
        context["discarded"] = object()
        upstream_rope._ROPE_DICT["discarded"] = object()
        if failure_stage == "construction":
            raise RuntimeError("IPC build failure")
        return torch.nn.Module()

    def rebind(model):
        assert "discarded" in upstream_rope._ROPE_DICT
        rope._cos_sin_cache = object()
        raise RuntimeError("IPC build failure")

    monkeypatch.setattr(IpcWeightCacheLoader, "_build_model", build_model)
    monkeypatch.setattr(rope, "rebind_rope_caches", rebind)
    state = WeightCacheState(manifest={"tensors": {}}, storages=[], aliases={}, attrs={})
    loader = _loader()
    with pytest.raises(RuntimeError, match="IPC build failure"):
        loader._build_model(cfg, None, "", state)
    assert not loader._imported_daemon_weights
    assert context == original_context
    assert upstream_rope._ROPE_DICT is instances
    assert instances == original_rope
    assert all(getattr(rope, name) is value for name, value in previous.items())


def test_failed_constructor_removes_only_its_new_model_hooks(monkeypatch):
    import sys
    from collections import OrderedDict
    from types import ModuleType

    from torch.utils.hooks import RemovableHandle

    from vllm_ascend.model_loader.preload.utils import model_construction_state

    class HookedModel(torch.nn.Module):
        def __init__(self, hooks):
            super().__init__()
            self._bytecode_hook_handle = RemovableHandle(hooks)
            hooks[self._bytecode_hook_handle.id] = self.callback

        def callback(self):
            pass

    hooks: OrderedDict = OrderedDict()
    existing = HookedModel(hooks)
    dynamo = ModuleType("torch._dynamo.convert_frame")
    dynamo.__dict__["_bytecode_hooks"] = hooks
    monkeypatch.setitem(sys.modules, dynamo.__name__, dynamo)
    cfg = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    with pytest.raises(RuntimeError, match="discard"), model_construction_state(cfg):
        discarded = HookedModel(hooks)
        unrelated = RemovableHandle(hooks)
        hooks[unrelated.id] = lambda: None
        raise RuntimeError("discard")
    assert existing._bytecode_hook_handle.id in hooks
    assert unrelated.id in hooks
    assert discarded._bytecode_hook_handle.id not in hooks


@pytest.mark.parametrize("failure", ["unavailable", "mismatch"])
@pytest.mark.parametrize("fallback", [False, True])
def test_cache_failure_obeys_upstream_fallback_policy(monkeypatch, loader_setup, failure, fallback):
    from vllm.preload.protocol import CacheConfigMismatchError

    upstream = loader_setup
    loader = _loader(fallback=fallback)
    error = WeightCacheUnavailableError(failure) if failure == "unavailable" else CacheConfigMismatchError(failure)
    monkeypatch.setattr(loader, "_fetch_state", Mock(side_effect=error))
    disk_model = torch.nn.Module()
    disk_load = Mock(return_value=disk_model)
    monkeypatch.setattr(upstream.IpcWeightCacheLoader, "_fallback_load", disk_load)
    if fallback:
        assert loader.load_model(SimpleNamespace(), SimpleNamespace()) is disk_model
        disk_load.assert_called_once()
        config.require_private_weights(disk_model, "reset_weights")
    else:
        with pytest.raises(type(error)):
            loader.load_model(SimpleNamespace(), SimpleNamespace())
        disk_load.assert_not_called()


@pytest.mark.parametrize("nnodes", [1, 2])
def test_daemon_init_config_retains_its_rendezvous(nnodes):
    from vllm_ascend.model_loader.preload.utils import daemon_init_config

    cfg = _vllm_config()
    cfg.parallel_config.nnodes = nnodes
    cfg.parallel_config.master_addr = "engine-host"
    cfg.parallel_config.master_port = 29501
    init = daemon_init_config(cfg, "tcp://127.0.0.1:29601")
    if nnodes == 1:
        assert init is cfg
    else:
        assert init is not cfg
        assert (init.parallel_config.master_addr, init.parallel_config.master_port) == ("127.0.0.1", 29601)
    assert (cfg.parallel_config.master_addr, cfg.parallel_config.master_port) == ("engine-host", 29501)


@pytest.mark.parametrize("rendezvous", ["tcp://127.0.0.1", "file:///tmp/preload-rendezvous"])
def test_multinode_daemon_rejects_invalid_rendezvous(rendezvous):
    from vllm_ascend.model_loader.preload.utils import daemon_init_config

    cfg = _vllm_config()
    cfg.parallel_config.nnodes = 2
    with pytest.raises(ValueError, match="TCP rendezvous"):
        daemon_init_config(cfg, rendezvous)


def test_daemon_load_restores_config_after_failure(monkeypatch):
    from vllm.config import get_current_vllm_config_or_none

    monkeypatch.setattr(ascend_daemon, "prepare_daemon_process", Mock())
    instance = ascend_daemon.AscendWeightCacheDaemon.__new__(ascend_daemon.AscendWeightCacheDaemon)
    instance.vllm_config = _vllm_config()
    instance.vllm_config.parallel_config.nnodes = 1
    instance.model_config = SimpleNamespace(seed=0)
    instance.device_index = 0
    instance.distributed_init_method = "tcp://127.0.0.1:29601"
    previous_config = get_current_vllm_config_or_none()
    monkeypatch.setattr(
        ascend_daemon.AscendWeightCacheDaemon.__bases__[0], "load_model", Mock(side_effect=RuntimeError("load failed"))
    )
    with pytest.raises(RuntimeError, match="load failed"):
        instance.load_model()
    assert get_current_vllm_config_or_none() is previous_config


def test_device_uuid_is_a_protocol_string(monkeypatch):
    from vllm_ascend.platform import NPUPlatform

    class NativeUUID:
        def __str__(self):
            return "00cc0800-d000-0000-0000-fc1803570b75"

    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _: SimpleNamespace(uuid=NativeUUID()))
    assert NPUPlatform.get_device_uuid(0).encode() == b"00cc0800-d000-0000-0000-fc1803570b75"


class _SimulatedHBM:
    """Device-wide memory counters as MemorySnapshot reports them."""

    def __init__(self, total, other, producer):
        self.total = total
        self.other = other
        self.producer = producer
        self.worker_non_torch = 0
        self.torch = 0

    def snapshot(self, device=None):
        used = self.other + self.producer + self.worker_non_torch + self.torch
        return SimpleNamespace(
            total_memory=self.total,
            free_memory=self.total - used,
            cuda_memory=used,
            non_torch_memory=used - self.torch,
            device_=device,
        )


def _producer_process(status):
    if status == "denied":
        return Mock(is_running=Mock(side_effect=psutil.AccessDenied()))
    return Mock(is_running=Mock(return_value=status != "exited"), status=Mock(return_value=status))


@pytest.mark.parametrize(
    "failure,producer_status,release_at,released,worker_overhead,other,private_weights,expected_kv",
    [
        # A live daemon keeps its memory, so the overhead is measured directly.
        ("mismatch", "running", None, 0, 1, 20, 4, 33),
        # Only 31 remain after profiling. Reserve 2 for the next forward.
        ("mismatch", "running", None, 0, 1, 34, 4, 29),
        # A confirmed exit frees the fallen-back charge while loading or profiling.
        ("unavailable", "exited", "load", 8, 1, 20, 4, 33),
        ("unavailable", "zombie", "profile", 8, 1, 20, 4, 33),
        # Producer runtime memory beyond the charge cannot hide the init overhead.
        ("unavailable", "exited", "load", 10, 1, 20, 4, 33),
        # With smaller private weights the daemon runtime can offset the entire worker allocation.
        ("unavailable", "exited", "load", 10, 1, 20, 1, 36),
        ("unavailable", "zombie", "profile", 11, 1, 20, 1, 36),
        # A live producer cannot explain an unrelated release beyond the charge.
        ("mismatch", "running", "profile", 10, 1, 20, 1, None),
        # Another consumer keeps part of the storage alive: stay conservative.
        ("unavailable", "exited", "load", 5, 4, 20, 4, 30),
        # An unobservable producer falls back to the init overhead.
        ("unavailable", "denied", "profile", 8, 1, 20, 4, 33),
    ],
)
def test_zero_copy_fallback_keeps_worker_overhead(
    monkeypatch,
    loader_setup,
    failure,
    producer_status,
    release_at,
    released,
    worker_overhead,
    other,
    private_weights,
    expected_kv,
):
    from contextlib import contextmanager, nullcontext

    from vllm.preload import utils
    from vllm.preload.protocol import CacheConfigMismatchError

    from vllm_ascend.worker import worker

    upstream = loader_setup
    # Budget 40 = 80 * 0.5; the daemon holds an 8-byte charge plus at least 2 of runtime.
    charge, peak_activation, init_overhead = 8, 2, 1
    hbm = _SimulatedHBM(total=80, other=other, producer=max(10, released))
    socket_path = "/tmp/ascend-preload-test.sock"
    charges = utils.ExternalWeightCharges()
    with charges.track():
        utils.record_external_weight_charge(socket_path, charge)

    vllm_config = _vllm_config()
    loader = _loader()
    monkeypatch.setattr(loader, "_resolve_socket_path", lambda: socket_path)
    error = WeightCacheUnavailableError if failure == "unavailable" else CacheConfigMismatchError
    monkeypatch.setattr(loader, "_fetch_state", Mock(side_effect=error(failure)))

    model = torch.nn.Module()

    def release_producer(stage):
        if release_at == stage:
            if producer_status == "running":
                hbm.other -= released
            else:
                hbm.producer -= released

    def load_model():
        assert loader.load_model(vllm_config, vllm_config.model_config) is model

    def disk_load(*args):
        hbm.torch += private_weights
        release_producer("load")
        return model

    @contextmanager
    def profile(baseline, weights_memory):
        result = SimpleNamespace(weights_memory=weights_memory, before_profile=SimpleNamespace(torch_peak=0))
        yield result
        result.after_profile = hbm.snapshot()
        result.non_torch_increase = result.after_profile.non_torch_memory - baseline.non_torch_memory
        result.torch_peak_increase = peak_activation
        result.transient_peak_headroom = peak_activation

    monkeypatch.setattr(upstream.IpcWeightCacheLoader, "_fallback_load", disk_load)
    monkeypatch.setattr(worker, "MemorySnapshot", hbm.snapshot)
    # A second RPC would time out, which upstream's fallback wrapper reports
    # as zero external bytes. Reconciliation must not make that RPC.
    probe = Mock(return_value=SimpleNamespace(get_external_weight_memory=Mock(return_value=0)))
    monkeypatch.setattr(worker, "get_model_loader", probe)
    monkeypatch.setattr(worker, "shared_expert_tp_enable", lambda: False)
    monkeypatch.setattr(worker, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(worker, "maybe_apply_startup_plan", lambda _: None)
    monkeypatch.setattr(worker, "memory_profiling", profile)
    monkeypatch.setattr(
        torch.npu, "memory_stats", lambda *_: {"allocated_bytes.all.peak": peak_activation}, raising=False
    )

    instance = worker.NPUWorker.__new__(worker.NPUWorker)
    instance.device = torch.device("cpu")
    instance.worker_sentinel = None
    vllm_config.device_config = SimpleNamespace(device=instance.device)
    vllm_config.weight_transfer_config = None
    vllm_config.attention_config = SimpleNamespace(hisparse_config=None)
    vllm_config.kv_transfer_config = None
    vllm_config.cache_config.kv_cache_memory_bytes = None
    vllm_config.cache_config.gpu_memory_utilization = 0.5
    vllm_config.cache_config.resolved_gpu_memory_utilization = 0.5
    vllm_config.cache_config.enable_extensible_kv_cache = False
    instance.vllm_config = vllm_config
    instance.parallel_config = vllm_config.parallel_config
    instance.cache_config = vllm_config.cache_config
    instance.model_runner = SimpleNamespace(
        load_model=load_model,
        get_model=lambda: model,
        profile_run=Mock(side_effect=lambda **_: release_producer("profile")),
        model_memory_usage=private_weights,
    )
    instance._preload_external_weight_memory = charge
    instance._external_weight_charges = charges
    instance._preload_daemon_process = _producer_process(producer_status)
    instance._scale_kv_cache_memory_for_multi_group = lambda size: size
    instance._apply_kv_offload_decode_memory_constraints = lambda size: size
    instance._apply_kvpp_memory_budget = lambda size: size

    # Device initialization: snapshot with the daemon resident, then the
    # worker's own communication buffers before any weights load.
    instance.init_snapshot = init_snapshot = hbm.snapshot(instance.device)
    instance.requested_memory = worker.request_memory(init_snapshot, instance.cache_config, charge)
    hbm.worker_non_torch += init_overhead
    instance._record_preload_init_overhead(instance.device)

    instance.load_model()
    if expected_kv is None:
        with pytest.raises(AssertionError, match="Error in memory profiling"):
            instance.determine_available_memory()
        return
    kv_bytes = instance.determine_available_memory()

    assert instance._preload_disk_fallback
    assert instance.init_snapshot is init_snapshot
    # The whole budget returns to the engine, counted once, also on the
    # extensible-KV path that recomputes it from init_snapshot.
    assert instance.requested_memory == instance._resolve_requested_memory() == 40
    assert instance.non_torch_memory == worker_overhead
    assert kv_bytes == expected_kv
    probe.assert_not_called()
    assert charges.fallback_bytes == charge
    assert charges.current_bytes == 0

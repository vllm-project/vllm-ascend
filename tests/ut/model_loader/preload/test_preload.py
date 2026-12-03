# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import sys
import weakref
from collections import OrderedDict
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.weight_cache.protocol import TensorEntry, WeightCacheState
from vllm.model_executor.utils import weights_already_processed

from vllm_ascend.ascend_config import FinegrainedTPConfig
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.model_loader.preload import config, transport
from vllm_ascend.model_loader.preload.loader import AscendIpcModelLoader
from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod


def _config():
    return SimpleNamespace(
        use_v2_model_runner=True,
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
        kernel_config=SimpleNamespace(),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
    )


@pytest.fixture
def valid_config(monkeypatch):
    monkeypatch.setattr(config, "init_ascend_config", lambda _: SimpleNamespace(weight_nz_mode=0, enable_fused_mc2=0))
    monkeypatch.setattr(config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    return _config()


@pytest.mark.parametrize("mode", ["zero_copy", "copy"])
@pytest.mark.parametrize("device_type", list(AscendDeviceType))
def test_preload_hardware_support_scope(valid_config, monkeypatch, device_type, mode):
    monkeypatch.setattr(config, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    if device_type in (AscendDeviceType.A2, AscendDeviceType.A3):
        config.validate_preload_config(valid_config, mode=mode)
    else:
        with pytest.raises(ValueError, match="supported only on Atlas A2 and Atlas A3"):
            config.validate_preload_config(valid_config, mode=mode)


def test_supported_dense_config_retains_tp_placement(valid_config):
    valid_config.parallel_config.tensor_parallel_size = 2
    config.validate_preload_config(valid_config)


@pytest.mark.parametrize("mode", ["zero_copy", "copy"])
def test_preload_supports_pure_tp_moe(valid_config, mode):
    valid_config.model_config.is_moe = True
    valid_config.parallel_config.tensor_parallel_size = 2
    config.validate_preload_config(valid_config, mode=mode)


def test_preload_rejects_moe_with_fused_mc2(valid_config, monkeypatch):
    valid_config.model_config.is_moe = True
    monkeypatch.setattr(config, "init_ascend_config", lambda _: SimpleNamespace(weight_nz_mode=0, enable_fused_mc2=1))
    with pytest.raises(ValueError, match="enable_fused_mc2=0"):
        config.validate_preload_config(valid_config)


@pytest.mark.parametrize(
    "owner,field,value,message",
    [
        ("root", "use_v2_model_runner", False, "V2"),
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


def test_nonstandard_weight_sharding_is_rejected(valid_config, monkeypatch):
    ascend = SimpleNamespace(weight_nz_mode=0, finegrained_tp_config=SimpleNamespace(mlp_tensor_parallel_size=2))
    monkeypatch.setattr(config, "init_ascend_config", lambda _: ascend)
    with pytest.raises(ValueError, match="fine-grained"):
        config.validate_preload_config(valid_config)


def test_default_finegrained_tp_config_is_supported(valid_config, monkeypatch):
    ascend = SimpleNamespace(weight_nz_mode=0, finegrained_tp_config=FinegrainedTPConfig())
    monkeypatch.setattr(config, "init_ascend_config", lambda _: ascend)
    config.validate_preload_config(valid_config)


def test_cpu_offload_rejected(valid_config):
    valid_config.offload_config.uva.cpu_offload_gb = 1
    with pytest.raises(ValueError, match="offloading"):
        config.validate_preload_config(valid_config)


def test_cpu_entry_keeps_upstream_behavior():
    tensor = torch.arange(8)
    entry = transport.NPUTensorEntry.from_tensor(tensor, "buffer")
    assert type(entry) is TensorEntry
    torch.testing.assert_close(entry.rebuild(0), tensor)


def test_npu_entry_retargets_device_without_changing_original_args(monkeypatch):
    module = ModuleType("torch_npu.multiprocessing.reductions")
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu"))
    rebuild_npu_tensor = Mock(return_value=tensor)
    module.__dict__["rebuild_npu_tensor"] = rebuild_npu_tensor
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(transport.torch_npu, "get_npu_format", lambda _: transport.ND_FORMAT, raising=False)
    args = tuple(range(15))
    entry = transport.NPUTensorEntry("param", ipc_args=args)
    assert entry.rebuild(3) is tensor
    received = rebuild_npu_tensor.call_args.args
    assert received[transport.IPC_DEVICE_INDEX] == 3
    assert entry.ipc_args == args
    assert received[:6] == args[:6] and received[7:] == args[7:]


def test_nz_export_is_rejected_before_reduction(monkeypatch):
    reducer = Mock()
    monkeypatch.setattr(torch.multiprocessing.reductions, "reduce_tensor", reducer)
    monkeypatch.setattr(transport.torch_npu, "get_npu_format", lambda _: 29, raising=False)
    tensor = Mock(device=SimpleNamespace(type="npu"))
    tensor.detach.return_value = tensor
    with pytest.raises(ValueError, match="NZ IPC"):
        transport.NPUTensorEntry.from_tensor(tensor, "param")
    reducer.assert_not_called()


def test_external_bytes_deduplicates_storage_and_excludes_cpu():
    storage = SimpleNamespace(data_ptr=lambda: 123, nbytes=lambda: 4096)
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu"), untyped_storage=lambda: storage)
    cpu = torch.ones(100)
    model = SimpleNamespace(parameters=lambda: iter([tensor, tensor]), buffers=lambda: iter([tensor, cpu]))
    assert transport.exported_npu_weight_bytes(model) == 4096
    assert transport.exported_npu_weight_bytes(None) == 0


def _loader(mode="zero_copy"):
    return AscendIpcModelLoader(LoadConfig(load_format="ipc_cache", model_loader_extra_config={"mode": mode}))


@pytest.mark.parametrize("mode", ["zero_copy", "copy"])
def test_binding_preserves_tied_parameter_identity(mode):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty(4, device="meta"))
    model.tied = model.weight
    model.register_buffer("cache", torch.empty(2, device="meta"), persistent=False)
    source = torch.arange(4, dtype=torch.float32)
    state = WeightCacheState(
        entries={
            "weight": TensorEntry.from_tensor(source, "param"),
            "cache": TensorEntry.from_tensor(source[:2], "buffer"),
        },
        aliases={"tied": "weight"},
        attrs={},
    )
    _loader(mode)._apply_entries(model, state, 0)
    assert model.weight is model.tied
    torch.testing.assert_close(model.weight, source)
    assert (model.weight.data_ptr() == source.data_ptr()) == (mode == "zero_copy")


def test_missing_weight_is_not_materialized_empty():
    model = torch.nn.Linear(4, 4, device="meta")
    with pytest.raises(ValueError, match="missing"):
        _loader()._apply_entries(model, WeightCacheState({}, {}, {}), 0)
    assert model.weight.is_meta


def test_wrong_shape_is_rejected():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty(4, device="meta"))
    state = WeightCacheState({"weight": TensorEntry.from_tensor(torch.ones(8), "param")}, {}, {})
    with pytest.raises(ValueError, match="shape or dtype"):
        _loader()._apply_entries(model, state, 0)


@pytest.mark.parametrize("mode", ["zero_copy", "copy"])
@pytest.mark.parametrize(
    "invalid_weight,error",
    [
        (None, None),
        ("missing", "Missing pre-processed MoE weight w2_weight"),
        ("shape", "w2_weight has an incompatible shape or dtype"),
        ("dtype", "w2_weight has an incompatible shape or dtype"),
    ],
)
def test_moe_method_validates_preprocessed_weights_after_binding(mode, invalid_weight, error):
    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    model.experts.local_num_experts = 2
    model.experts.hidden_size = 3
    model.experts.intermediate_size_per_partition = 2
    model.experts.params_dtype = torch.bfloat16
    model.experts.moe_config = SimpleNamespace(is_act_and_mul=True)
    method = object.__new__(AscendUnquantizedFusedMoEMethod)
    torch.nn.Module.__init__(method)
    model.experts.quant_method = method
    source_weights = {
        "w13_weight": torch.arange(24).reshape(2, 3, 4).to(torch.bfloat16),
        "w2_weight": torch.arange(12).reshape(2, 2, 3).to(torch.bfloat16),
    }
    entries = {}
    for name, weight in source_weights.items():
        meta = torch.empty_like(weight.transpose(1, 2), device="meta")
        model.experts.register_parameter(name, torch.nn.Parameter(meta, requires_grad=False))
        entries[f"experts.{name}"] = TensorEntry.from_tensor(weight, "param")

    if invalid_weight == "missing":
        del entries["experts.w2_weight"]
    elif invalid_weight == "shape":
        entries["experts.w2_weight"] = TensorEntry.from_tensor(source_weights["w2_weight"].transpose(1, 2), "param")
    elif invalid_weight == "dtype":
        entries["experts.w2_weight"] = TensorEntry.from_tensor(source_weights["w2_weight"].float(), "param")

    _loader(mode)._apply_entries(model, WeightCacheState(entries, {}, {}), 0)
    if error is not None:
        with weights_already_processed(), pytest.raises(ValueError, match=error):
            method.process_weights_after_loading(model.experts)
        return

    storage_ptrs = {name: getattr(model.experts, name).data_ptr() for name in source_weights}
    with weights_already_processed():
        method.process_weights_after_loading(model.experts)

    for name, weight in source_weights.items():
        actual = getattr(model.experts, name)
        torch.testing.assert_close(actual, weight)
        assert actual.data_ptr() == storage_ptrs[name]
        assert (actual.data_ptr() == weight.data_ptr()) == (mode == "zero_copy")


def test_zero_copy_reload_does_not_write_shared_weights():
    with pytest.raises(ValueError, match="daemon-owned"):
        _loader().load_weights(torch.nn.Module(), Mock())


def test_patch_is_idempotent_and_updates_cli_binding(require_preload_daemon_api):
    from vllm.entrypoints.cli import preload
    from vllm.model_executor.model_loader.weight_cache import daemon

    from vllm_ascend.patch.platform.patch_preload import apply_preload_patch, check_ipc_platform_support

    apply_preload_patch()
    original = daemon._run_daemon_original
    apply_preload_patch()
    assert daemon._run_daemon_original is original
    assert preload.check_ipc_platform_support is check_ipc_platform_support


def test_registration_selects_ascend_loader(require_preload_daemon_api, monkeypatch):
    from vllm.model_executor import model_loader
    from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader

    from vllm_ascend.model_loader.preload import register_preload_loader

    # Restore the real loader registry after exercising the public registration
    # path, including when another test already registered the Ascend loader.
    monkeypatch.setitem(model_loader._LOAD_FORMAT_TO_MODEL_LOADER, "ipc_cache", IpcModelLoader)
    register_preload_loader()
    register_preload_loader()
    assert isinstance(model_loader.get_model_loader(LoadConfig(load_format="ipc_cache")), AscendIpcModelLoader)


def test_nd_export_uses_torch_npu_patched_reducer(monkeypatch):
    tensor = Mock(device=SimpleNamespace(type="npu"))
    tensor.detach.return_value = tensor
    reducer = Mock(return_value=(object(), tuple(range(15))))
    monkeypatch.setattr(torch.multiprocessing.reductions, "reduce_tensor", reducer)
    monkeypatch.setattr(transport.torch_npu, "get_npu_format", lambda _: transport.ND_FORMAT, raising=False)
    entry = transport.NPUTensorEntry.from_tensor(tensor, "param")
    assert entry.ipc_args == tuple(range(15))
    reducer.assert_called_once_with(tensor)


@pytest.mark.parametrize("failure_stage", ["construction", "rope_rebind"])
def test_failed_ipc_build_restores_rope_and_attention_registry(monkeypatch, failure_stage):
    from vllm.model_executor.layers import rotary_embedding as upstream_rope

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

    monkeypatch.setattr(AscendIpcModelLoader.__bases__[0], "_build_model", build_model)
    monkeypatch.setattr(rope, "rebind_rope_caches", rebind)
    with pytest.raises(RuntimeError, match="IPC build failure"):
        _loader()._build_model(cfg, None, "", WeightCacheState({}, {}, {}))
    assert context == original_context
    assert upstream_rope._ROPE_DICT is instances
    assert instances == original_rope
    assert all(getattr(rope, name) is value for name, value in previous.items())


def test_failed_constructor_removes_only_its_new_model_hooks(monkeypatch):
    from torch.utils.hooks import RemovableHandle

    from vllm_ascend.model_loader.preload.loader import _model_construction_state

    class HookedModel(torch.nn.Module):
        def __init__(self, hooks):
            super().__init__()
            self._bytecode_hook_handle = RemovableHandle(hooks)
            hooks[self._bytecode_hook_handle.id] = self.callback

        def callback(self):
            pass

    hooks: OrderedDict[int, Callable[..., object]] = OrderedDict()
    existing = HookedModel(hooks)
    dynamo = ModuleType("torch._dynamo.convert_frame")
    dynamo.__dict__["_bytecode_hooks"] = hooks
    monkeypatch.setitem(sys.modules, dynamo.__name__, dynamo)
    cfg = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    with pytest.raises(RuntimeError, match="discard"), _model_construction_state(cfg):
        discarded = HookedModel(hooks)
        unrelated = RemovableHandle(hooks)
        hooks[unrelated.id] = lambda: None
        raise RuntimeError("discard")
    assert existing._bytecode_hook_handle.id in hooks
    assert unrelated.id in hooks
    assert discarded._bytecode_hook_handle.id not in hooks


@pytest.mark.parametrize("failure", ["unavailable", "mismatch"])
@pytest.mark.parametrize("fallback", [False, True])
def test_cache_failure_obeys_upstream_fallback_policy(valid_config, monkeypatch, failure, fallback):
    from vllm.model_executor.model_loader.weight_cache import ipc_loader
    from vllm.model_executor.model_loader.weight_cache.protocol import (
        CacheConfigMismatchError,
        WeightCacheUnavailableError,
    )

    loader = _loader()
    loader.fallback = fallback
    # This CPU test exercises failure routing, not platform registration. Old
    # vLLM intentionally retains its CUDA-only gate when our adapter is disabled.
    monkeypatch.setattr(ipc_loader, "check_ipc_platform_support", lambda: None)
    # Newer vLLM records zero-copy fallback by socket path. Keep device UUID
    # discovery out of this CPU-only failure-routing test.
    monkeypatch.setattr(loader, "_resolve_socket_path", lambda: "/tmp/ascend-preload-test.sock")
    exception = (
        WeightCacheUnavailableError("unavailable") if failure == "unavailable" else CacheConfigMismatchError("mismatch")
    )
    monkeypatch.setattr(loader, "_fetch_entries", Mock(side_effect=exception))
    disk_model = object()
    disk_load = Mock(return_value=disk_model)
    monkeypatch.setattr(loader, "_fallback_load", disk_load)
    if fallback:
        assert loader.load_model(valid_config, valid_config.model_config) is disk_model
        disk_load.assert_called_once()
    else:
        with pytest.raises(type(exception)):
            loader.load_model(valid_config, valid_config.model_config)
        disk_load.assert_not_called()


def test_copy_has_no_external_weight_budget(valid_config, monkeypatch, require_daemon_memory_query):
    loader = _loader("copy")
    query = Mock(return_value=4096)
    monkeypatch.setattr(loader, "_daemon_memory", query)
    assert loader.get_external_weight_memory(valid_config) == 0
    assert loader.resident_cache_memory == 4096
    query.assert_called_once()


def test_zero_copy_counts_external_weights_once(valid_config, monkeypatch, require_daemon_memory_query):
    loader = _loader()
    query = Mock(return_value=4096)
    monkeypatch.setattr(loader, "_daemon_memory", query)
    assert loader.mode == "zero_copy"
    assert loader.get_external_weight_memory(valid_config) == 4096
    query.assert_called_once()


def test_external_memory_budget_avoids_false_startup_oom(require_external_weight_budget):
    from vllm.v1.worker.utils import request_memory

    snapshot = SimpleNamespace(total_memory=1000, free_memory=650, device_="npu:0")
    cache = SimpleNamespace(
        gpu_memory_utilization=0.9,
        resolved_gpu_memory_utilization=0.9,
        enable_extensible_kv_cache=False,
    )
    assert request_memory(snapshot, cache, external_weight_memory=300) == 600
    with pytest.raises(ValueError, match="Free memory"):
        request_memory(snapshot, cache)
    with pytest.raises(ValueError, match="exceed"):
        request_memory(snapshot, cache, external_weight_memory=900)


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


@pytest.mark.parametrize("operation", ["sleep", "reload_weights", "update_weights"])
def test_mutating_operations_reject_shared_weights(operation):
    with pytest.raises(ValueError, match="daemon-owned"):
        config.require_private_weights(_loader().load_config, operation)
    config.require_private_weights(_loader("copy").load_config, operation)


@pytest.mark.parametrize("copy", [False, True])
def test_rope_globals_bind_imported_buffers_and_preserve_fast_path(monkeypatch, copy):
    from vllm_ascend.ops import rotary_embedding as rope

    model = object.__new__(rope.AscendRotaryEmbedding)
    torch.nn.Module.__init__(model)
    interleaved = torch.arange(48, dtype=torch.float32).reshape(6, 2, 4)
    cos, sin = interleaved[:, 0], interleaved[:, 1]
    model.register_buffer("cos_sin_cache", torch.ones(6, 8))
    model.register_buffer("_rope_derived_cos_cache", cos.clone() if copy else cos)
    model.register_buffer("_rope_derived_sin_cache", sin.clone() if copy else sin)
    for name in ("_cos_sin_cache", "_cos_cache", "_sin_cache", "_cos_sin_flat"):
        monkeypatch.setattr(rope, name, None)
    rope.rebind_rope_caches(model)
    assert rope._cos_sin_cache is model.cos_sin_cache
    torch.testing.assert_close(rope._cos_sin_flat, interleaved.flatten(0, 1))
    if copy:
        assert rope._cos_sin_flat is model._rope_preload_interleaved_cache
        assert "_rope_preload_interleaved_cache" not in model.state_dict()
    else:
        assert rope._cos_sin_flat.data_ptr() == interleaved.data_ptr()


@pytest.mark.parametrize("rotary_class", ["AscendYaRNRotaryEmbedding", "AscendGemma4RotaryEmbedding"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["zero_copy", "copy"])
def test_rope_without_derived_buffers_rebinds_meta_cache(monkeypatch, rotary_class, dtype, mode):
    from vllm_ascend.ops import rotary_embedding as rope

    # Isolate the real class's buffer replacement contract from op dispatch.
    model = object.__new__(getattr(rope, rotary_class))
    torch.nn.Module.__init__(model)
    model.register_buffer("cos_sin_cache", torch.empty(16, 8, dtype=dtype, device="meta"), persistent=False)
    for name in ("_cos_sin_cache", "_cos_cache", "_sin_cache", "_cos_sin_flat", "_cos_slice", "_sin_slice"):
        monkeypatch.setattr(rope, name, None)
    rope._record_cos_sin_cache(model.cos_sin_cache)
    cache = torch.arange(128, dtype=torch.float32).reshape(16, 8).to(dtype)
    state = WeightCacheState({"cos_sin_cache": TensorEntry.from_tensor(cache, "buffer")}, {}, {})
    _loader(mode)._apply_entries(model, state, 0)
    assert rope._cos_sin_cache.is_meta
    rope.rebind_rope_caches(model)
    assert rope._cos_sin_cache is model.cos_sin_cache
    assert not rope._cos_sin_cache.is_meta
    assert rope._cos_cache is rope._sin_cache is rope._cos_sin_flat is None
    assert (model.cos_sin_cache.data_ptr() == cache.data_ptr()) == (mode == "zero_copy")

    monkeypatch.setattr(rope, "_cos", torch.ones(1, 2, 1, 8, dtype=dtype))
    monkeypatch.setattr(rope, "_sin", torch.zeros(1, 2, 1, 8, dtype=dtype))
    positions = torch.tensor([1, 3])
    rope.update_cos_sin(positions)
    expected_cos = cache[positions, :4].repeat(1, 2).reshape(1, 2, 1, 8)
    expected_sin = cache[positions, 4:].repeat(1, 2).reshape(1, 2, 1, 8)
    torch.testing.assert_close(rope._cos_slice, expected_cos)
    torch.testing.assert_close(rope._sin_slice, expected_sin)


def test_fp32_weight_reload_preserves_graph_storage(monkeypatch):
    from vllm_ascend.ops import linear

    layer = torch.nn.Linear(4, 4)
    layer.precast_fp32_weight = True
    layer.skip_weight_nz_conversion = True
    layer.prefix = "test"
    # Loaded inference weights are not trainable. vLLM 0.32 copies into the
    # existing parameter when preserving graph-captured storage.
    layer.weight_fp32 = torch.nn.Parameter(torch.zeros_like(layer.weight), requires_grad=False)
    previous = layer.weight_fp32
    monkeypatch.setattr(linear, "_should_keep_nd_for_compatibility_weight", lambda _: False)
    monkeypatch.setattr(linear, "_should_reshape_wo_a_to_3d", lambda *_: False)
    linear.AscendUnquantizedLinearMethod().process_weights_after_loading(layer)
    assert layer.weight_fp32 is previous
    torch.testing.assert_close(layer.weight_fp32, layer.weight)


@pytest.fixture
def daemon_loading_setup(monkeypatch):
    from vllm_ascend import ascend_forward_context, ops, utils
    from vllm_ascend.model_loader.preload import daemon

    # Isolate device/operator bootstrap; exercise the actual config scopes.
    monkeypatch.setattr(daemon, "validate_preload_config", Mock())
    monkeypatch.setattr(daemon.current_platform, "logical_device_id_to_visible_device_id", lambda rank: rank)
    monkeypatch.setattr(torch.npu, "set_device", Mock())
    monkeypatch.setattr(torch.npu, "config", SimpleNamespace(allow_internal_format=False))
    monkeypatch.setattr(ascend_forward_context, "sync_v2_extra_kwargs", Mock(), raising=False)
    monkeypatch.setattr(ops, "register_dummy_fusion_op", Mock(), raising=False)
    for name in ("adapt_patch", "register_ascend_customop", "register_ascend_fla_customop"):
        monkeypatch.setattr(utils, name, Mock(), raising=False)
    monkeypatch.setattr(daemon, "set_random_seed", Mock())
    return daemon


@pytest.mark.parametrize("nnodes", [1, 2])
def test_daemon_load_retains_its_rendezvous(monkeypatch, daemon_loading_setup, nnodes):
    from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none, set_current_vllm_config

    from vllm_ascend import utils

    daemon = daemon_loading_setup
    instance = daemon.AscendWeightCacheDaemon.__new__(daemon.AscendWeightCacheDaemon)
    instance.vllm_config = _config()
    instance.model_config = instance.vllm_config.model_config
    instance.model_config.seed = 0
    parallel = instance.vllm_config.parallel_config
    parallel.nnodes = nnodes
    parallel.master_addr = "engine-host"
    parallel.master_port = 29501
    instance.distributed_init_method = "tcp://127.0.0.1:29601"
    instance.local_rank = 0
    previous_config = get_current_vllm_config_or_none()

    def load_upstream(self):
        current = get_current_vllm_config()
        assert current.parallel_config.data_parallel_size == 1
        assert utils.get_hccl_config_for_pg_options("world") == utils.get_default_buffer_config()
        if nnodes > 1:
            assert current is not self.vllm_config
            assert current.parallel_config.master_addr == "127.0.0.1"
            assert current.parallel_config.master_port == 29601
        else:
            assert current is self.vllm_config
        # Upstream switches to the original config for model construction.
        with set_current_vllm_config(self.vllm_config):
            assert get_current_vllm_config() is self.vllm_config
        assert get_current_vllm_config() is current

    load_mock = Mock(side_effect=lambda: load_upstream(instance))
    # The platform patch rebinds upstream.WeightCacheDaemon to the subclass.
    monkeypatch.setattr(daemon.AscendWeightCacheDaemon.__bases__[0], "load_model", load_mock)
    instance.load_model()
    load_mock.assert_called_once()
    assert get_current_vllm_config_or_none() is previous_config
    assert parallel.master_addr == "engine-host"
    assert parallel.master_port == 29501


def test_daemon_load_restores_config_after_failure(monkeypatch, daemon_loading_setup):
    from vllm.config import get_current_vllm_config_or_none

    daemon = daemon_loading_setup
    instance = daemon.AscendWeightCacheDaemon.__new__(daemon.AscendWeightCacheDaemon)
    instance.vllm_config = _config()
    instance.vllm_config.parallel_config.nnodes = 1
    instance.model_config = instance.vllm_config.model_config
    instance.model_config.seed = 0
    instance.local_rank = 0
    previous_config = get_current_vllm_config_or_none()
    monkeypatch.setattr(
        daemon.AscendWeightCacheDaemon.__bases__[0], "load_model", Mock(side_effect=RuntimeError("load failed"))
    )
    with pytest.raises(RuntimeError, match="load failed"):
        instance.load_model()
    assert get_current_vllm_config_or_none() is previous_config


@pytest.mark.parametrize("rendezvous", ["tcp://127.0.0.1", "file:///tmp/preload-rendezvous"])
def test_multinode_daemon_rejects_invalid_rendezvous(rendezvous):
    from vllm_ascend.model_loader.preload import daemon

    instance = daemon.AscendWeightCacheDaemon.__new__(daemon.AscendWeightCacheDaemon)
    instance.vllm_config = _config()
    instance.vllm_config.parallel_config.nnodes = 2
    instance.distributed_init_method = rendezvous
    with pytest.raises(ValueError, match="TCP rendezvous"):
        instance._get_daemon_init_config()


def test_daemon_memory_logging_uses_native_npu_allocator(monkeypatch):
    import runpy
    from pathlib import Path

    native_memory_allocated = Mock()
    native_memory_stats = Mock()
    native_memory_reserved = Mock()
    native_reset_peak_memory_stats = Mock()
    native_mem_get_info = Mock()
    npu = SimpleNamespace(
        empty_cache=Mock(),
        memory_stats=native_memory_stats,
        memory_allocated=native_memory_allocated,
        memory_reserved=native_memory_reserved,
        reset_peak_memory_stats=native_reset_peak_memory_stats,
        mem_get_info=native_mem_get_info,
    )
    accelerator = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=npu, accelerator=accelerator))

    patch_file = Path(__file__).parents[4] / "vllm_ascend/patch/platform/patch_torch_accelerator.py"
    runpy.run_path(str(patch_file))

    assert accelerator.memory_allocated is native_memory_allocated


def test_device_uuid_is_a_protocol_string(monkeypatch):
    from vllm_ascend.platform import NPUPlatform

    class NativeUUID:
        def __str__(self):
            return "00cc0800-d000-0000-0000-fc1803570b75"

    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _: SimpleNamespace(uuid=NativeUUID()))
    assert NPUPlatform.get_device_uuid(0).encode() == b"00cc0800-d000-0000-0000-fc1803570b75"


@pytest.mark.parametrize("missing", ["exported_weight_bytes", "release_distributed"])
def test_registration_keeps_old_vllm_loaders_untouched(monkeypatch, missing):
    from vllm.model_executor import model_loader
    from vllm.model_executor.model_loader.weight_cache import daemon, ipc_loader, protocol

    from vllm_ascend.model_loader.preload import register_preload_loader
    from vllm_ascend.patch.platform.patch_preload import apply_preload_patch

    register = Mock()
    monkeypatch.setattr(model_loader, "register_model_loader", register)
    if missing == "exported_weight_bytes":
        monkeypatch.delattr(daemon, missing, raising=False)
    else:
        # release_distributed may be inherited by the already-patched class;
        # substitute the class rather than deleting an inherited attribute.
        monkeypatch.setattr(daemon, "WeightCacheDaemon", SimpleNamespace())
    bindings = (daemon._run_daemon, daemon.TensorEntry, protocol.check_ipc_platform_support)
    loaders = dict(model_loader._LOAD_FORMAT_TO_MODEL_LOADER)
    platform_check = ipc_loader.check_ipc_platform_support
    register_preload_loader()
    apply_preload_patch()
    register.assert_not_called()
    assert loaders == model_loader._LOAD_FORMAT_TO_MODEL_LOADER
    assert bindings == (daemon._run_daemon, daemon.TensorEntry, protocol.check_ipc_platform_support)
    assert ipc_loader.check_ipc_platform_support is platform_check


@pytest.mark.parametrize("plugin_failure", [False, True])
def test_spawn_entry_bootstraps_plugins_before_upstream_daemon(monkeypatch, plugin_failure):
    from vllm import plugins

    import vllm_ascend
    from vllm_ascend.model_loader.preload import daemon
    from vllm_ascend.patch.platform import patch_preload

    order = []
    monkeypatch.setattr(vllm_ascend, "_ensure_global_patch", lambda: order.append("global patches"))
    monkeypatch.setattr(patch_preload, "apply_preload_patch", lambda: order.append("device adapters"))

    def load_plugins():
        order.append("general plugins")
        if plugin_failure:
            raise RuntimeError("plugin initialization failed")

    monkeypatch.setattr(plugins, "load_general_plugins", load_plugins)
    run = Mock(side_effect=lambda *_, **__: order.append("upstream"))
    # This is an execution-boundary stub, not a fabricated upstream capability.
    monkeypatch.setattr(daemon.upstream, "_run_daemon_original", run, raising=False)
    if plugin_failure:
        with pytest.raises(RuntimeError, match="plugin initialization failed"):
            daemon.run_ascend_daemon(0, 0, "config", "rendezvous", "socket", "queue")
        assert order == ["global patches", "device adapters", "general plugins"]
        run.assert_not_called()
    else:
        daemon.run_ascend_daemon(0, 0, "config", "rendezvous", "socket", "queue")
        assert order == ["global patches", "device adapters", "general plugins", "upstream"]
        run.assert_called_once_with(0, 0, "config", "rendezvous", "socket", "queue")


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("rebind_fails", [False, True])
def test_copy_release_waits_for_rope_rebind(valid_config, monkeypatch, fallback, rebind_fails):
    from vllm.model_executor.model_loader.weight_cache import ipc_loader

    from vllm_ascend.ops import rotary_embedding as rope

    loader = _loader("copy")
    loader.fallback = fallback
    valid_config.device_config = SimpleNamespace(device="cpu:0")
    valid_config.compilation_config = SimpleNamespace(static_forward_context={})
    model = torch.nn.Module()
    disk_model = torch.nn.Module()
    order = []
    monkeypatch.setattr(ipc_loader, "check_ipc_platform_support", lambda: None)
    monkeypatch.setattr(loader, "_fetch_entries", Mock(return_value=WeightCacheState({}, {}, {})))
    monkeypatch.setattr(ipc_loader, "initialize_model", Mock(return_value=model))
    monkeypatch.setattr(ipc_loader, "check_ipc_quant_support", lambda _: None)
    monkeypatch.setattr(ipc_loader, "process_weights_after_loading", lambda *_: None)
    monkeypatch.setattr(ipc_loader, "_materialize_remaining_meta_tensors", lambda *_: None)
    release = Mock(side_effect=lambda: order.append("release"))
    monkeypatch.setattr(ipc_loader.IpcModelLoader, "_send_release", release)
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None)
    monkeypatch.setattr(torch.npu, "mem_get_info", Mock(side_effect=[(100, 1000), (300, 1000)]))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    def rebind(built_model):
        assert built_model is model
        release.assert_not_called()
        order.append("rebind")
        if rebind_fails:
            raise RuntimeError("injected RoPE rebind failure")

    def fallback_load(*_):
        order.append("disk fallback")
        return disk_model

    monkeypatch.setattr(rope, "rebind_rope_caches", rebind)
    monkeypatch.setattr(loader, "_fallback_load", fallback_load)
    # Exercise Core's actual build and failure routing, including its release
    # before disk fallback. Replacing _build_model would hide the regression.
    if rebind_fails and not fallback:
        with pytest.raises(RuntimeError, match="injected RoPE rebind failure"):
            loader.load_model(valid_config, valid_config.model_config)
        assert order == ["rebind"]
        release.assert_not_called()
    else:
        result = loader.load_model(valid_config, valid_config.model_config)
        assert result is (disk_model if rebind_fails else model)
        assert order == (["rebind", "release", "disk fallback"] if rebind_fails else ["rebind", "release"])
        release.assert_called_once_with()
        assert result._ascend_preload_released_cache_bytes == 200
    assert not loader._defer_copy_release


def test_copy_finishes_imported_storage_reads_before_release(monkeypatch):
    from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader

    order = []
    monkeypatch.setattr(torch.npu, "synchronize", lambda: order.append("complete copies"))
    monkeypatch.setattr(torch.npu, "mem_get_info", Mock(side_effect=[(100, 1000), (300, 1000)]))
    monkeypatch.setattr(IpcModelLoader, "_send_release", lambda _: order.append("release daemon weights"))
    loader = _loader("copy")
    loader._send_release()
    assert order == ["complete copies", "release daemon weights"]
    assert loader._released_cache_memory == 200


@pytest.mark.parametrize("resident,released", [(4096, 0), (4096, 2048), (4096, 8192), (0, 4096)])
def test_copy_release_is_not_counted_as_negative_engine_memory(monkeypatch, resident, released):
    from contextlib import nullcontext

    from vllm_ascend.worker import worker

    instance = worker.NPUWorker.__new__(worker.NPUWorker)
    instance.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=False), weight_transfer_config=None
    )
    model = torch.nn.Module()
    model._ascend_preload_released_cache_bytes = released
    instance.model_runner = Mock(get_model=Mock(return_value=model))
    instance._preload_copy_cache_memory = resident
    instance.init_snapshot = SimpleNamespace(free_memory=1000, cuda_memory=9000, non_torch_memory=8000)
    monkeypatch.setattr(worker, "set_current_vllm_config", lambda _: nullcontext())
    instance.load_model()
    correction = min(resident, released)
    assert instance.init_snapshot.free_memory == 1000 + correction
    assert instance.init_snapshot.cuda_memory == 9000 - correction
    assert instance.init_snapshot.non_torch_memory == 8000 - correction
    instance.load_model()
    assert instance.init_snapshot.free_memory == 1000 + correction


@pytest.mark.parametrize(
    "failure,producer_status,initial_free,observed_release,correction",
    [
        ("unavailable", "exited", 200, 300, 300),
        ("unavailable", "exited", 200, 500, 500),
        ("unavailable", "zombie", 600, 80, 80),
        ("unavailable", "exited", 600, 0, 0),
        ("mismatch", "running", 600, 0, 0),
        ("mismatch", "running", 400, 0, 0),
        ("mismatch", None, 600, 100, 0),
    ],
)
def test_zero_copy_fallback_drops_charge_and_rebases_observed_release(
    valid_config, monkeypatch, failure, producer_status, initial_free, observed_release, correction
):
    from contextlib import contextmanager, nullcontext

    from vllm.model_executor.model_loader.weight_cache import ipc_loader, utils
    from vllm.model_executor.model_loader.weight_cache.protocol import (
        CacheConfigMismatchError,
        WeightCacheUnavailableError,
    )

    from vllm_ascend.worker import worker

    external_bytes = 300
    socket_path = "/tmp/ascend-preload-test.sock"
    charges = utils.ExternalWeightCharges()
    with charges.track():
        utils.record_external_weight_charge(socket_path, False, external_bytes)

    loader = _loader()
    monkeypatch.setattr(ipc_loader, "check_ipc_platform_support", lambda: None)
    monkeypatch.setattr(loader, "_resolve_socket_path", lambda: socket_path)
    error = WeightCacheUnavailableError if failure == "unavailable" else CacheConfigMismatchError
    monkeypatch.setattr(loader, "_fetch_entries", Mock(side_effect=error(failure)))

    def load_model():
        assert loader.load_model(valid_config, valid_config.model_config) is model

    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "memory_stats", lambda _: {"allocated_bytes.all.peak": 135})

    model = torch.nn.Module()
    private_weights = 120
    runtime_memory = 10
    total_memory = 2000
    initial_non_torch = total_memory - initial_free
    after_disk_load = SimpleNamespace(non_torch_memory=initial_non_torch)

    def disk_load(*args):
        # No release at fallback entry. HBM changes while loading from disk.
        after_disk_load.non_torch_memory -= observed_release
        return model

    monkeypatch.setattr(ipc_loader.IpcModelLoader, "_fallback_load", disk_load)
    sample = Mock(return_value=after_disk_load)
    monkeypatch.setattr(worker, "MemorySnapshot", sample)
    # A second RPC would time out, which upstream's fallback wrapper reports
    # as zero external bytes. Reconciliation should not make that RPC.
    probe = Mock(return_value=SimpleNamespace(get_external_weight_memory=Mock(return_value=0)))
    monkeypatch.setattr(worker, "get_model_loader", probe)

    @contextmanager
    def profile(snapshot, weights_memory):
        yield SimpleNamespace(
            before_profile=SimpleNamespace(torch_peak=private_weights),
            after_profile=SimpleNamespace(
                free_memory=initial_free + observed_release - private_weights - runtime_memory
            ),
            non_torch_increase=after_disk_load.non_torch_memory + runtime_memory - snapshot.non_torch_memory,
            weights_memory=weights_memory,
        )

    instance = worker.NPUWorker.__new__(worker.NPUWorker)
    instance.device = torch.device("cpu")
    valid_config.device_config = SimpleNamespace(device=instance.device)
    valid_config.weight_transfer_config = None
    valid_config.attention_config = SimpleNamespace(hisparse_config=None)
    valid_config.kv_transfer_config = None
    valid_config.cache_config.kv_cache_memory_bytes = None
    valid_config.cache_config.gpu_memory_utilization = 0.225
    valid_config.cache_config.resolved_gpu_memory_utilization = 0.225
    valid_config.cache_config.enable_extensible_kv_cache = False
    instance.vllm_config = valid_config
    instance.parallel_config = valid_config.parallel_config
    instance.cache_config = valid_config.cache_config
    instance.model_runner = SimpleNamespace(
        load_model=load_model,
        get_model=lambda: model,
        profile_run=Mock(),
        model_memory_usage=private_weights,
    )
    instance._preload_external_weight_memory = external_bytes
    instance._external_weight_charges = charges
    instance._preload_daemon_process = None
    if producer_status is not None:
        instance._preload_daemon_process = Mock(
            is_running=Mock(return_value=producer_status != "exited"), status=Mock(return_value=producer_status)
        )
    instance.init_snapshot = SimpleNamespace(
        free_memory=initial_free,
        total_memory=total_memory,
        cuda_memory=initial_non_torch,
        non_torch_memory=initial_non_torch,
        device_=instance.device,
    )
    instance.requested_memory = worker.request_memory(instance.init_snapshot, instance.cache_config, external_bytes)
    instance._scale_kv_cache_memory_for_multi_group = lambda size: size
    instance._apply_kv_offload_decode_memory_constraints = lambda size: size
    instance._kvpp_cache_allocation_plan = None
    monkeypatch.setattr(worker, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(worker, "maybe_apply_startup_plan", lambda _: None)
    monkeypatch.setattr(worker, "memory_profiling", profile)

    disk_snapshot = SimpleNamespace(
        free_memory=initial_free + correction, total_memory=total_memory, device_=instance.device
    )
    if disk_snapshot.free_memory < 450:
        with pytest.raises(ValueError, match="Free memory"):
            worker.request_memory(disk_snapshot, instance.cache_config)
        with pytest.raises(ValueError, match="Free memory"):
            instance.load_model()
        instance.model_runner.profile_run.assert_not_called()
    else:
        disk_budget = worker.request_memory(disk_snapshot, instance.cache_config)
        instance.load_model()
        kv_bytes = instance.determine_available_memory()

        assert instance.init_snapshot.free_memory == disk_snapshot.free_memory
        assert instance.init_snapshot.cuda_memory == initial_non_torch - correction
        assert instance.init_snapshot.non_torch_memory == initial_non_torch - correction
        assert instance.requested_memory == disk_budget
        assert instance.non_torch_memory == max(0, runtime_memory - observed_release + correction)
        assert kv_bytes == disk_budget - private_weights - 15 - instance.non_torch_memory
    probe.assert_not_called()
    if producer_status in ("exited", "zombie"):
        sample.assert_called_once_with(device=instance.device)
    else:
        sample.assert_not_called()
    assert charges.fallback_bytes == external_bytes
    assert charges.current_bytes == 0


def test_daemon_copy_release_collects_cycles_and_hooks_before_acknowledging(monkeypatch):
    from torch.utils.hooks import RemovableHandle

    from vllm_ascend.model_loader.preload import daemon
    from vllm_ascend.ops import rotary_embedding as rope

    class CyclicModel(torch.nn.Module):
        def callback(self):
            pass

    model = CyclicModel()
    model.weight = torch.nn.Parameter(torch.ones(4))
    model.weight.weight_loader = model.callback
    hooks: OrderedDict[int, Callable[..., object]] = OrderedDict()
    model._bytecode_hook_handle = RemovableHandle(hooks)
    hooks[model._bytecode_hook_handle.id] = model.callback
    reference = weakref.ref(model)
    instance = daemon.AscendWeightCacheDaemon.__new__(daemon.AscendWeightCacheDaemon)
    instance.model = model
    context = {"layer": model}
    instance.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))
    del model
    order = []
    monkeypatch.setattr(rope, "clear_rope_caches", lambda: order.append("clear caches"))
    monkeypatch.setattr(torch.npu, "ipc_collect", lambda: order.append("collect IPC"))

    def acknowledge(self, connection):
        assert self.model is None and reference() is None
        assert not hooks and not context
        order.append("upstream release")

    monkeypatch.setattr(daemon.AscendWeightCacheDaemon.__bases__[0], "_handle_release", acknowledge)
    # The patched upstream name points to the Ascend subclass; patch its
    # actual upstream base so super() retains the production dispatch path.
    instance._handle_release(None)
    assert order == ["clear caches", "collect IPC", "upstream release"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU lifecycle/budget regression; does not prove NPU capture execution."""

import ast
import gc
import sys
import weakref
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from enum import IntEnum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.support.w2a8_loading_fixtures import load_is_w2a8_quant

ROOT = Path(__file__).resolve().parents[3]


class Mode(IntEnum):
    NONE = 0
    FULL_DECODE_ONLY = 1
    PIECEWISE = 2


def load_functions(path, scope):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.Assign))]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return NS(**scope)


@pytest.fixture
def forward_context():
    # Execute the production proxy, not a namespace with process-global flags.
    # MRV2 extras belong to the active forward's additional_kwargs. Startup
    # and graph teardown normally run without any active forward context.
    current = NS(value=None)

    def get_forward_context():
        assert current.value is not None, "Forward context is not set."
        return current.value

    @contextmanager
    def activate(**extras):
        previous = current.value
        current.value = NS(additional_kwargs=extras)
        try:
            yield current.value
        finally:
            current.value = previous

    path = ROOT / "vllm_ascend/ascend_forward_context.py"
    proxy_class = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "_ExtraForwardContextProxy"
    )
    scope = {"Any": Any, "get_forward_context": get_forward_context, "envs_vllm": NS(VLLM_USE_V2_MODEL_RUNNER=True)}
    exec(compile(ast.Module(body=[proxy_class], type_ignores=[]), str(path), "exec"), scope)
    return NS(proxy=scope["_ExtraForwardContextProxy"](), activate=activate, current=current)


@pytest.fixture(params=["0.34.0", "main"], ids=["release-specs", "main-layer-configs"])
def runtime(forward_context, request):
    class Platform:
        _global_graph_pool = object()
        graph_pool_handle = staticmethod(object)

    npu = NS(synchronize=Mock(), empty_cache=Mock(), reset_peak_memory_stats=Mock(), memory_stats=Mock())
    scope = {
        "gc": gc,
        "is_w2a8_quant": load_is_w2a8_quant(),
        "copy": copy,
        "contextmanager": contextmanager,
        "torch": NS(inference_mode=torch.inference_mode, npu=npu),
        "CompilationMode": Mode,
        "CUDAGraphMode": Mode,
        "breakable_cudagraph": NS(is_breakable_cudagraph_enabled=lambda: False),
        "compilation_counter": NS(num_cudagraph_captured=0, num_gpu_runner_capture_triggers=0),
        "current_platform": Platform(),
        "acl_graph": NS(_graph_params=None),
        "_EXTRA_CTX": forward_context.proxy,
        "forward_context": forward_context,
        "set_current_vllm_config": lambda config: nullcontext(),
        "MemorySnapshot": Mock(),
        "get_kv_cache_config_builder": Mock(
            return_value=NS(get_kv_cache_config_from_groups=Mock(return_value=NS(num_blocks=65)))
        ),
        "get_kv_cache_groups_from_builder": Mock(return_value=[object()]),
        "vllm_version_is": lambda version: version == request.param,
        "logger": Mock(),
    }
    return load_functions(ROOT / "vllm_ascend/worker/v2/graph_memory.py", scope)


class Registry:
    def __init__(self, config):
        self.config = config
        self.providers = []


@pytest.fixture
def runner(runtime):
    bank = NS(capture_owners=[], full_ffn_graph_captures=0, full_ffn_submissions=12)
    layer = NS(kv_cache=torch.empty(0), w2a8_weights=bank)
    model_config = NS(quantization="w2a8", hf_text_config=NS(model_type="deepseek_v4"), enforce_eager=False)
    compilation = NS(mode=Mode.NONE, cudagraph_mode=Mode.FULL_DECODE_ONLY, static_forward_context={"layer": layer})
    cache = NS(kv_cache_memory_bytes=None, num_gpu_blocks_override=None, num_gpu_blocks=None)
    config = NS(
        model_config=model_config,
        compilation_config=compilation,
        cache_config=cache,
        quant_config=NS(quant_description={"model_quant_type": "W2A8"}),
        aux_output_config=NS(enabled=False),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        parallel_config=NS(
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
        ),
    )
    weak_tensors = []
    kv_spec = object()
    kv_cache_layers = {"layer": kv_spec if runtime.vllm_version_is("0.34.0") else NS(spec=kv_spec)}

    class Runner:
        # Expose only the API of the selected upstream version. A runner
        # defining both methods would hide the 0.34 startup regression.
        if runtime.vllm_version_is("0.34.0"):

            def get_kv_cache_spec(self):
                return kv_cache_layers

        else:

            def get_kv_cache_layer_configs(self):
                return kv_cache_layers

        def initialize_kv_cache(self, config, *, is_profiling=False):
            self.initialization_modes.append(is_profiling)
            backing = torch.empty(100, dtype=torch.uint8)
            weak_tensors.append(weakref.ref(backing))
            self.kv_caches = [backing[:60], backing[60:]]
            self.kv_caches_by_layer = {"layer": backing}
            self.kv_cache_config = config
            self.model_state.attn_metadata = backing
            layer.kv_cache = backing
            self.jit_warmup_registry.providers.append(lambda: backing)
            self.cudagraph_manager = NS(runner=self)
            self.kv_connector = self.no_op_connector if is_profiling else object()
            if not is_profiling and self.vllm_config.aux_output_config.enabled:
                self.aux_output_connector.initialize_output_storage(config)
            if self.fail_initialize:
                raise RuntimeError("initialization failed")

        def capture_model(self, *, profile_only):
            assert profile_only
            assert self.model_state.vllm_config is self.vllm_config
            tensor = torch.empty(256)
            weak_tensors.append(weakref.ref(tensor))
            bank.capture_owners.append((tensor,))
            bank.full_ffn_graph_captures += 7
            bank.full_ffn_submissions += 7
            runtime.acl_graph._graph_params = NS(tensor=tensor)
            runtime.compilation_counter.num_cudagraph_captured += 7
            runtime.compilation_counter.num_gpu_runner_capture_triggers += 1
            # The upstream graph manager enters a forward context around the
            # model call; ModelWithContext writes capturing through the proxy.
            with runtime.forward_context.activate():
                assert runtime._EXTRA_CTX.capturing is None
                runtime._EXTRA_CTX.capturing = True
                assert runtime._EXTRA_CTX.capturing is True
                if self.fail_capture:
                    raise RuntimeError("capture failed")

    result = Runner()
    result.vllm_config, result.model_config = config, model_config
    result.compilation_config, result.cache_config = compilation, cache
    result.ascend_config = NS(
        sparse_kv_offload_config=NS(enabled=False),
        multistream_dsv4_dsa_overlap=False,
        dump_config_path=None,
        finegrained_tp_config=NS(
            lmhead_tensor_parallel_size=0, oproj_tensor_parallel_size=0, mlp_tensor_parallel_size=0
        ),
    )
    result.cudagraph_manager = None
    result.max_num_reqs, result.device = 64, "cpu"
    result.model_state = NS(vllm_config=config)
    result.model = NS(modules=lambda: [layer])
    result.jit_warmup_registry = Registry(config)
    result.expected_kv_cache_layers = kv_cache_layers
    result.fail_capture, result.weak_tensors = False, weak_tensors
    result.fail_initialize = False
    result.initialization_modes = []
    result.aux_output_connector = Mock()
    result.kv_connector, result.no_op_connector = object(), object()
    return result


@pytest.mark.parametrize(
    "path,value",
    [
        ("model_config.enforce_eager", True),
        ("vllm_config.quant_config.quant_description", {}),
        ("cache_config.kv_cache_memory_bytes", 16 << 30),
        ("vllm_config.speculative_config", NS(method="dspark")),
        ("vllm_config.speculative_config", NS(method="mtp")),
        ("compilation_config.mode", Mode.PIECEWISE),
        ("compilation_config.cudagraph_mode", Mode.NONE),
        ("vllm_config.kv_transfer_config", object()),
        ("vllm_config.lora_config", object()),
        ("vllm_config.parallel_config.data_parallel_size", 2),
        ("vllm_config.parallel_config.pipeline_parallel_size", 2),
        ("vllm_config.parallel_config.decode_context_parallel_size", 2),
        ("vllm_config.parallel_config.prefill_context_parallel_size", 2),
        ("vllm_config.parallel_config.enable_eplb", True),
        ("ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size", 4),
        ("ascend_config.sparse_kv_offload_config.enabled", True),
        ("ascend_config.multistream_dsv4_dsa_overlap", True),
    ],
)
def test_other_paths_do_not_add_capture(runtime, runner, path, value):
    assert runtime.supports_w2a8_graph_memory_profile(runner)
    *parents, field = path.split(".")
    obj = runner
    for part in parents:
        obj = getattr(obj, part)
    setattr(obj, field, value)
    reserve = runtime.profile_w2a8_graph_memory(runner)
    assert reserve == (
        runtime.estimate_w2a8_decode_graph_reserve(runner) if runtime.uses_w2a8_decode_graph_reserve(runner) else 0
    )
    runtime.MemorySnapshot.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("outer_capturing", ["no_context", "unset", False, True])
def test_probe_releases_graph_kv_and_restores_owners(runtime, runner, fail, outer_capturing):
    runner.fail_capture = fail
    layer = runner.compilation_config.static_forward_context["layer"]
    original_cache = layer.kv_cache
    original_pool = type(runtime.current_platform)._global_graph_pool
    runtime.MemorySnapshot.side_effect = [NS(torch_memory=1000, non_torch_memory=50), NS(non_torch_memory=80)]
    runtime.torch.npu.memory_stats.return_value = {"reserved_bytes.all.peak": 1800}
    extras = {"capturing": outer_capturing} if isinstance(outer_capturing, bool) else {}
    outer_scope = nullcontext() if outer_capturing == "no_context" else runtime.forward_context.activate(**extras)
    with outer_scope as outer:
        with pytest.raises(RuntimeError, match="capture failed") if fail else nullcontext():
            # Extra = 800 allocator bytes + 30 non-torch - 100 physical KV.
            assert runtime.profile_w2a8_graph_memory(runner) == 730
        assert runtime.forward_context.current.value is outer
        if outer is not None:
            assert outer.additional_kwargs == extras
    assert runtime.forward_context.current.value is None
    with pytest.raises(AssertionError, match="Forward context is not set"):
        _ = runtime._EXTRA_CTX.capturing
    gc.collect()
    assert all(ref() is None for ref in runner.weak_tensors)
    assert layer.kv_cache is original_cache
    assert layer.w2a8_weights.capture_owners == []
    assert layer.w2a8_weights.full_ffn_graph_captures == 0
    assert layer.w2a8_weights.full_ffn_submissions == 12
    assert runtime.acl_graph._graph_params is None
    assert type(runtime.current_platform)._global_graph_pool is original_pool
    assert runtime.compilation_counter.num_cudagraph_captured == 0
    assert runner.cudagraph_manager is None
    assert not hasattr(runner, "kv_caches")
    assert not hasattr(runner.model_state, "attn_metadata")
    assert runner.cache_config.num_gpu_blocks_override is None
    assert runner.cache_config.num_gpu_blocks is None
    assert runner.jit_warmup_registry.providers == []


def test_unique_kv_storage_counts_backing_once(runtime):
    backing = torch.empty(100, dtype=torch.uint8)
    other = torch.empty(20, dtype=torch.int32)
    assert runtime._unique_storage_bytes([backing[:30], backing[30:], other]) == 180


@pytest.mark.parametrize("failure", [None, "initialization", "capture"])
def test_probe_preserves_aux_output_until_formal_kv_initialization(runtime, runner, failure):
    runner.vllm_config.aux_output_config.enabled = True
    runner.fail_initialize = failure == "initialization"
    runner.fail_capture = failure == "capture"
    original_connector = runner.kv_connector
    aux_connector = runner.aux_output_connector
    runtime.MemorySnapshot.side_effect = [NS(torch_memory=1000, non_torch_memory=50), NS(non_torch_memory=80)]
    runtime.torch.npu.memory_stats.return_value = {"reserved_bytes.all.peak": 1800}

    assert runtime.supports_w2a8_graph_memory_profile(runner)
    with pytest.raises(RuntimeError, match=f"{failure} failed") if failure else nullcontext():
        assert runtime.profile_w2a8_graph_memory(runner) == 730

    assert runner.initialization_modes == [True]
    assert runner.kv_connector is original_connector
    assert runner.aux_output_connector is aux_connector
    aux_connector.initialize_output_storage.assert_not_called()
    aux_connector.close.assert_not_called()
    gc.collect()
    assert all(ref() is None for ref in runner.weak_tensors)
    assert runner.cudagraph_manager is None
    assert runner.jit_warmup_registry.providers == []

    # The data plane is constructed only once, against the final KV capacity.
    runner.fail_initialize = False
    final_config = NS(num_blocks=4096)
    runner.initialize_kv_cache(final_config)
    assert runner.initialization_modes == [True, False]
    aux_connector.initialize_output_storage.assert_called_once_with(final_config)


def test_temporary_kv_passes_versioned_layers_to_platform_planner(runtime, runner):
    is_release = runtime.vllm_version_is("0.34.0")
    assert hasattr(runner, "get_kv_cache_spec") is is_release
    assert hasattr(runner, "get_kv_cache_layer_configs") is not is_release

    config = runtime._minimal_kv_config(runner)
    builder = runtime.get_kv_cache_config_builder.return_value
    runtime.get_kv_cache_groups_from_builder.assert_called_once_with(
        builder, runner.vllm_config, runner.expected_kv_cache_layers
    )
    builder.get_kv_cache_config_from_groups.assert_called_once_with(
        runner.vllm_config, runtime.get_kv_cache_groups_from_builder.return_value, num_blocks=65
    )
    assert config is builder.get_kv_cache_config_from_groups.return_value


@pytest.mark.parametrize("is_profiling", [False, True])
def test_npu_kv_initialization_forwards_profile_mode_and_allocation_context(monkeypatch, is_profiling):
    """Execute both NPU wrappers; profiling has no published per-layer map."""
    path = ROOT / "vllm_ascend/worker/v2/model_runner.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    runner_class = next(
        node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner"
    )
    methods = [
        node
        for node in runner_class.body
        if isinstance(node, ast.FunctionDef) and node.name in {"initialize_kv_cache", "_initialize_kv_cache_upstream"}
    ]
    # Retain class compilation and zero-argument super(); only the upstream
    # allocation boundary and unrelated hardware hooks are substituted.
    tree = ast.parse("from __future__ import annotations\nclass NPUModelRunner(GPUModelRunner):\n    pass\n")
    tree.body[1].body = methods
    allocations = []

    class GPUModelRunner:
        def initialize_kv_cache(self, config, *, is_profiling=False, kv_cache_allocation_context=None):
            allocations.append((config, is_profiling, kv_cache_allocation_context))
            self.kv_cache_config = config
            self.attn_groups = []
            self.block_tables = NS(block_tables=[])
            if not is_profiling:
                self.kv_caches_by_layer = {}

    kda = ModuleType("vllm_ascend.ops.kda_state_copy_plan")
    kda.initialize_kda_state_copy = Mock()
    monkeypatch.setitem(sys.modules, kda.__name__, kda)
    scope = {
        "GPUModelRunner": GPUModelRunner,
        "deepcopy": deepcopy,
        "nullcontext": nullcontext,
        "configure_dspark_kv_transfer": Mock(),
        "get_resident_dspark_layer_names": lambda *args, **kwargs: set(),
        "get_layerwise_reuse_layout": lambda config: None,
        "is_hisparse_ascendstore_enabled": lambda *args: False,
        "graph_manager_wrapper": lambda runner: nullcontext(),
        "initialize_kernel_block_table_buffers": Mock(),
        "bind_dspark_context_receiver": Mock(),
        "_get_layer_kv_cache_specs": lambda config: {},
        "prepare_v41_source_rope": Mock(),
        "uses_a5_packed_cache": lambda: False,
        "KVPPRuntime": NS(create_from_kv_cache=Mock(return_value=None)),
    }
    exec(compile(tree, str(path), "exec"), scope)
    runner = scope["NPUModelRunner"]()
    runner.ascend_config = NS(sparse_kv_offload_config=NS(enabled=False))
    runner.compilation_config = NS(static_forward_context={})
    runner.vllm_config = NS(
        attention_config=NS(hisparse_config=None),
        compilation_config=runner.compilation_config,
        scheduler_config=NS(max_num_seqs=64),
    )
    runner.speculator = runner.pcp_manager = None
    runner.is_last_pp_rank = True
    runner.max_num_reqs = 64
    runner.model_state = NS()
    runner._has_target_flashmla_attention = Mock(return_value=False)
    runner.initialize_spec_cpu_length_sync = Mock()
    runner._fill_c8_mxfp_v_scale_caches = Mock()
    config = NS(num_blocks=65)
    allocation_context = object()
    kwargs = {"is_profiling": True} if is_profiling else {}
    runner.initialize_kv_cache(config, allocation_context, **kwargs)

    assert len(allocations) == 1
    allocated_config, forwarded_profiling, forwarded_context = allocations[0]
    assert allocated_config == config
    assert allocated_config is not config
    assert forwarded_profiling is is_profiling
    assert forwarded_context is allocation_context
    assert hasattr(runner, "kv_caches_by_layer") is not is_profiling
    kda.initialize_kda_state_copy.assert_called_once_with({}, 64)


@pytest.mark.parametrize("max_num_reqs", [64, 128, 256])
def test_temporary_kv_probe_scales_with_largest_decode_batch(runtime, runner, max_num_reqs):
    runner.max_num_reqs = max_num_reqs
    runtime._minimal_kv_config(runner)
    assert runner.cache_config.num_gpu_blocks_override == max_num_reqs + 1
    runtime.get_kv_cache_config_builder.return_value.get_kv_cache_config_from_groups.assert_called_once_with(
        runner.vllm_config, runtime.get_kv_cache_groups_from_builder.return_value, num_blocks=max_num_reqs + 1
    )


def test_worker_keeps_persistent_buffers_and_deducts_graph_reserve():
    path = ROOT / "vllm_ascend/worker/worker.py"
    cls = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "NPUWorker"
    )
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "determine_available_memory"
    )
    # Upstream reports 40 non-KV bytes, including 10 persistent bytes missing
    # from the old weights(20) + activation(8) + non-torch(2) formula.
    profile = NS(
        non_kv_cache_memory=40,
        torch_peak_increase=8,
        non_torch_increase=2,
        weights_memory=20,
        after_profile=NS(free_memory=60),
        before_profile=NS(torch_peak=0),
    )
    scope = {
        "torch": NS(
            inference_mode=torch.inference_mode, npu=NS(memory_stats=lambda _: {"allocated_bytes.all.peak": 8})
        ),
        "envs": NS(VLLM_RANDOMIZE_DP_DUMMY_INPUTS=False),
        "set_current_vllm_config": lambda _: nullcontext(),
        "GiB_bytes": 1 << 30,
        "logger": Mock(),
        "maybe_apply_startup_plan": lambda _: None,
        "memory_profiling": lambda *args, **kwargs: nullcontext(profile),
        "get_layerwise_reuse_config": lambda _: None,
        "is_w2a8_quant": load_is_w2a8_quant(),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)

    class Runner:
        model_memory_usage = 20
        profile_run = Mock()
        profile_graph_memory_for_kv_cache = Mock(return_value=15)

    worker = NS(
        model_runner=Runner(),
        init_snapshot=NS(free_memory=100),
        requested_memory=90,
        cache_config=NS(kv_cache_memory_bytes=None),
        vllm_config=NS(
            kv_transfer_config=None,
            attention_config=NS(hisparse_config=None),
            quant_config=NS(quant_description={"model_quant_type": "W2A8"}),
        ),
        model_config=NS(quantization="w2a8"),
        device="cpu",
        _scale_kv_cache_memory_for_multi_group=lambda size: size,
        _apply_kv_offload_decode_memory_constraints=lambda size: size,
        _apply_kvpp_memory_budget=lambda size: size,
    )
    assert scope["determine_available_memory"](worker) == 35
    assert profile.non_kv_cache_memory == 40
    assert worker.graph_memory_estimate == 15
    Runner.profile_graph_memory_for_kv_cache.assert_called_once_with(worker.model_runner)
    Runner.profile_graph_memory_for_kv_cache.reset_mock()
    worker.cache_config.kv_cache_memory_bytes = 16
    assert scope["determine_available_memory"](worker) == 16
    Runner.profile_graph_memory_for_kv_cache.assert_not_called()

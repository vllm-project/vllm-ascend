# SPDX-License-Identifier: Apache-2.0
"""Behavior checks for NPUWorker inheritance and derived Workers."""

import importlib
import inspect
import sys
from contextlib import nullcontext
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import ANY, MagicMock, Mock, call

import pytest

# Remove an entry and its NPUWorker stub together only after validating the
# inherited contract.
UNVERIFIED_GPU_WORKER_METHODS = (
    "checkpoint_prepare",
    "checkpoint_restore",
    "_compile_or_warm_up_model",
    "_maybe_activate_jit_monitor",
    "_get_cudagraph_capture_context",
    "annotate_profile",
    "save_sharded_state",
    "save_tensorized_model",
    "elastic_ep_execute",
)


@pytest.mark.parametrize("name", UNVERIFIED_GPU_WORKER_METHODS)
def test_unverified_interface_rejects_calls_without_worker_state(name):
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    from vllm_ascend.worker.worker import NPUWorker

    worker = object.__new__(NPUWorker)
    descriptor = inspect.getattr_static(NPUWorker, name)
    assert type(descriptor) is type(inspect.getattr_static(GPUWorker, name))
    if isinstance(descriptor, property):
        with pytest.raises(NotImplementedError, match=name):
            getattr(worker, name)
        return
    method = getattr(worker, name)
    required = [p for p in inspect.signature(method).parameters.values() if p.default is inspect.Parameter.empty]
    args = [object() for p in required if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    kwargs = {p.name: object() for p in required if p.kind is p.KEYWORD_ONLY}
    with pytest.raises(NotImplementedError, match=name):
        method(*args, **kwargs)


def test_shutdown_weight_transfer_engine_is_inherited():
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    from vllm_ascend.worker.worker import NPUWorker

    # Releasing the trainer connection needs no NPU state, so it is inherited.
    assert NPUWorker.shutdown_weight_transfer_engine is GPUWorker.shutdown_weight_transfer_engine


@pytest.mark.parametrize(
    "name",
    (
        "reset_mm_cache",
        "compute_weight_checksums",
        "update_max_model_len",
        "update_config",
        "synchronize_device",
        "randomize_dummy_inputs",
        "_scoped_allocator_max_split",
        "get_compilation_match_table",
    ),
)
def test_model_accessors_are_inherited(name):
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    from vllm_ascend._310p.worker_310p import NPUWorker310
    from vllm_ascend.worker.worker import NPUWorker

    # These worker RPCs and helpers need no Ascend override on either lane.
    expected = inspect.getattr_static(GPUWorker, name, None)
    if expected is None:
        from vllm.v1.worker.worker_base import WorkerBase

        expected = inspect.getattr_static(WorkerBase, name)
    assert inspect.getattr_static(NPUWorker, name) is expected
    assert inspect.getattr_static(NPUWorker310, name) is expected


def test_inherited_update_config_synchronizes_worker_and_runner():
    from vllm.config import LoadConfig

    from vllm_ascend.worker.worker import NPUWorker

    load_config = LoadConfig(load_format="auto")
    worker = object.__new__(NPUWorker)
    worker.vllm_config = SimpleNamespace(load_config=load_config)
    worker.load_config = load_config
    worker.model_runner = SimpleNamespace(load_config=load_config)

    worker.update_config({"load_config": {"load_format": "dummy"}})

    assert worker.vllm_config.load_config.load_format == "dummy"
    assert worker.load_config is worker.vllm_config.load_config
    assert worker.model_runner.load_config is worker.vllm_config.load_config

    with pytest.raises(ValueError, match="not supported"):
        worker.update_config({"cache_config": {"block_size": 32}})


@pytest.mark.parametrize("drafter", ["absent", "draft-model", "other-speculator"])
def test_get_draft_model_reports_the_runner_drafter(drafter):
    """This RPC used to raise on Ascend; it now reports the runner's drafter.

    Bind the real upstream runner implementation so both branches of its
    isinstance() gate run: a configured DraftModelSpeculator yields its draft
    module, while no drafter (or a non-draft speculator) yields None.
    """
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    from vllm_ascend.worker.worker import NPUWorker

    draft_model = torch.nn.Linear(2, 2) if drafter == "draft-model" else None
    # The runner only reads isinstance()/attribute state from this slot, so the
    # parameterization mixes a mock with plain objects on purpose. Annotate the
    # union up front so mypy does not pin it to the first MagicMock branch.
    speculator: object | None
    if drafter == "draft-model":
        mock_speculator = MagicMock(spec=DraftModelSpeculator)
        mock_speculator.model = draft_model
        speculator = mock_speculator
    elif drafter == "other-speculator":
        speculator = object()  # e.g. a speculator that carries no draft model
    else:
        speculator = None

    runner = SimpleNamespace(speculator=speculator)
    runner.get_draft_model = MethodType(GPUModelRunner.get_draft_model, runner)

    worker = object.__new__(NPUWorker)
    worker.model_runner = runner

    assert worker.get_draft_model() is draft_model


@pytest.mark.parametrize("has_encoder_runner", [False, True], ids=["text-only", "multimodal"])
def test_get_encoder_timing_stats_delegates_to_runner_and_drains_stats(monkeypatch, has_encoder_runner):
    """This RPC used to raise on Ascend; it now inherits GPUWorker's runner delegation.

    Exercise the real NPUWorker -> NPUModelRunner -> AscendModelState -> EncoderRunner
    chain so both branches run: a text-only AscendModelState leaves encoder_runner unset
    and yields {}, while a multimodal AscendModelState constructs the upstream
    EncoderRunner with enable_timing=True, records per-request stats through
    timed_encoder_operation(), returns them via NPUWorker, and clears the registry.
    """
    import torch
    from vllm.v1.worker.gpu.mm import encoder_runner as encoder_runner_module
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    from vllm_ascend._310p.worker_310p import NPUWorker310
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.model_states import default as ascend_model_state_module
    from vllm_ascend.worker.v2.model_states.default import AscendModelState
    from vllm_ascend.worker.worker import NPUWorker

    monkeypatch.setattr(
        ascend_model_state_module,
        "get_ascend_config",
        lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_inputs_embeds_size=lambda: 8,
            dtype=torch.float16,
            enforce_eager=True,
            max_model_len=16,
            enable_prompt_embeds=False,
            uses_mrope=False,
            uses_xdrope_dim=0,
            is_multimodal_model=has_encoder_runner,
            supports_multimodal_inputs=has_encoder_runner,
            is_mm_prefix_lm=False,
            multimodal_config=None,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(cudagraph_mm_encoder=False),
        observability_config=SimpleNamespace(enable_mm_processor_stats=True),
    )
    encoder_cache = SimpleNamespace(encoder_outputs={}) if has_encoder_runner else None
    model_state = AscendModelState(vllm_config, torch.nn.Linear(8, 8), encoder_cache, torch.device("cpu"))

    runner = object.__new__(NPUModelRunner)
    runner.model_state = model_state

    worker = object.__new__(NPUWorker)
    worker.model_runner = runner

    if not has_encoder_runner:
        assert not hasattr(model_state, "encoder_runner")
        assert worker.get_encoder_timing_stats() == {}
        assert NPUWorker.get_encoder_timing_stats is GPUWorker.get_encoder_timing_stats
        assert NPUWorker310.get_encoder_timing_stats is GPUWorker.get_encoder_timing_stats
        assert NPUModelRunner.get_encoder_timing_stats is GPUModelRunner.get_encoder_timing_stats
        return

    assert isinstance(model_state.encoder_runner, EncoderRunner)
    assert model_state.encoder_runner.enable_timing is True
    sync = Mock()
    monkeypatch.setattr(encoder_runner_module.torch.accelerator, "synchronize", sync)
    monkeypatch.setattr(encoder_runner_module.time, "perf_counter", Mock(side_effect=[10.0, 10.6]))

    with model_state.encoder_runner.timed_encoder_operation(["req-1", "req-2"]):
        pass

    stats = worker.get_encoder_timing_stats()
    assert NPUWorker.get_encoder_timing_stats is GPUWorker.get_encoder_timing_stats
    assert NPUWorker310.get_encoder_timing_stats is GPUWorker.get_encoder_timing_stats
    assert NPUModelRunner.get_encoder_timing_stats is GPUModelRunner.get_encoder_timing_stats
    assert sync.call_count == 2
    assert set(stats.keys()) == {"req-1", "req-2"}
    for req_stats in stats.values():
        assert req_stats["encoder_forward_secs"] == pytest.approx(0.3)
        assert req_stats["num_encoder_calls"] == 1
    # Reading timing stats drains the registry so subsequent polls return empty.
    assert worker.get_encoder_timing_stats() == {}


@pytest.mark.parametrize("configured", [False, True])
def test_shutdown_weight_transfer_engine_releases_trainer_connection(configured):
    from vllm_ascend.worker.worker import NPUWorker

    # Keep the engine in a local so the optional type narrows for mypy.
    engine = Mock() if configured else None
    worker = object.__new__(NPUWorker)
    worker._staging_future = None
    worker._weight_update_active = False
    worker.weight_transfer_engine = engine

    worker.shutdown_weight_transfer_engine()

    if engine is not None:
        engine.shutdown.assert_called_once_with()


def test_shutdown_weight_transfer_engine_rejects_active_update():
    from vllm_ascend.worker.worker import NPUWorker

    worker = object.__new__(NPUWorker)
    worker._weight_update_active = True
    worker.weight_transfer_engine = Mock()

    with pytest.raises(RuntimeError, match="during a weight update"):
        worker.shutdown_weight_transfer_engine()

    worker.weight_transfer_engine.shutdown.assert_not_called()


@pytest.fixture
def worker_constructor(monkeypatch):
    """Mock external setup while retaining both real Worker constructors."""
    import vllm.ir
    from vllm.model_executor.layers import linear
    from vllm.v1.worker import gpu_worker

    import vllm_ascend
    from vllm_ascend import logger as ascend_logger
    from vllm_ascend import utils
    from vllm_ascend.worker import worker as worker_module

    events = []

    def record(name):
        return Mock(side_effect=lambda *args, **kwargs: events.append(name))

    monkeypatch.setattr(utils, "_potential_max_tokens", None)
    monkeypatch.setattr(utils, "adapt_patch", record("patches"))
    monkeypatch.setattr(vllm_ascend, "ops", SimpleNamespace(register_dummy_fusion_op=record("ops")))
    monkeypatch.setattr(worker_module.envs_ascend, "COMPILE_CUSTOM_KERNELS", True)
    monkeypatch.setattr(
        worker_module, "get_current_hardware_profile", Mock(return_value=Mock(supports=lambda _: False))
    )
    for name in ("register_ascend_customop", "check_ascend_device_type"):
        monkeypatch.setattr(worker_module, name, record(name))
    ascend_log_config = SimpleNamespace(config_enabled=False)
    ascend_config = SimpleNamespace(
        ascend_log_path="/test/ascend/log",
        ascend_log_config=ascend_log_config,
    )

    def init_config(config):
        events.append("init_ascend_config")
        return ascend_config

    monkeypatch.setattr(worker_module, "init_ascend_config", Mock(side_effect=init_config))
    file_logging = record("logging")
    monkeypatch.setattr(ascend_logger, "configure_ascend_file_logging", file_logging)
    monkeypatch.setattr(
        worker_module,
        "get_ascend_config",
        Mock(
            return_value=SimpleNamespace(
                ascend_compilation_config=SimpleNamespace(
                    enable_npugraph_ex=False, enable_static_kernel=False, enable_super_kernel=False
                )
            )
        ),
    )
    sleep_manager = SimpleNamespace()

    def make_sleep_manager(config, worker, getter):
        events.append("sleep_manager")
        sleep_manager.worker = worker
        sleep_manager.get_runner = getter
        return sleep_manager

    monkeypatch.setattr(worker_module, "SleepWakeupManager", Mock(side_effect=make_sleep_manager))
    monkeypatch.setattr(linear, "WEIGHT_LOADER_V2_SUPPORTED", ["UnquantizedLinearMethod", "Other"])
    monkeypatch.setattr(vllm.ir, "set_default_torch_wrap", Mock())
    monkeypatch.setattr(gpu_worker.torch, "set_float32_matmul_precision", Mock())
    executor_module = ModuleType("vllm.distributed.elastic_ep.elastic_execute")
    executor_module.ElasticEPScalingExecutor = Mock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, executor_module.__name__, executor_module)
    original_parent_init = gpu_worker.Worker.__init__
    parent_calls = Mock()

    def parent_init(worker, *args, **kwargs):
        events.append("parent")
        parent_calls(worker, *args, **kwargs)
        original_parent_init(worker, *args, **kwargs)

    monkeypatch.setattr(gpu_worker.Worker, "__init__", parent_init)
    return SimpleNamespace(
        module=worker_module,
        parent_calls=parent_calls,
        events=events,
        ascend_config=ascend_config,
        file_logging=file_logging,
        sleep_manager=sleep_manager,
        executor_factory=executor_module.ElasticEPScalingExecutor,
    )


def construct_worker(setup, worker_class=None, cache_dtype="auto", *, is_mm_encoder_only=False, profiler="torch"):
    import torch

    config = SimpleNamespace(
        is_mm_encoder_only=is_mm_encoder_only,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        model_config=SimpleNamespace(dtype=torch.float16, enable_sleep_mode=False),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(
            enable_fault_tolerance=False,
            world_size=1,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
            dbo_schedule="",
        ),
        gpu_iteration_timing=False,
        kernel_config=SimpleNamespace(ir_op_priority=SimpleNamespace(set_default=Mock())),
        compilation_config=SimpleNamespace(ir_enable_torch_wrap=False, cudagraph_capture_sizes=[]),
        profiler_config=SimpleNamespace(profiler=profiler),
        quant_config=object(),
    )
    for name in (
        "lora_config",
        "load_config",
        "device_config",
        "speculative_config",
        "observability_config",
        "kv_transfer_config",
    ):
        setattr(config, name, None)
    worker_class = worker_class or setup.module.NPUWorker
    worker = worker_class(config, local_rank=2, rank=0, distributed_init_method="env://", is_driver_worker=True)
    setup.parent_calls.assert_called_once_with(
        worker,
        vllm_config=config,
        local_rank=2,
        rank=0,
        distributed_init_method="env://",
        is_driver_worker=True,
    )
    setup.executor_factory.assert_called_once_with(worker)
    setup.file_logging.assert_called_once_with(
        setup.ascend_config.ascend_log_config, setup.ascend_config.ascend_log_path
    )
    assert worker.vllm_config is config
    assert worker.model_config is config.model_config
    assert worker.parallel_config is config.parallel_config
    assert worker.rank == config.parallel_config.rank == 0
    assert worker.local_rank == 2
    assert worker.distributed_init_method == "env://"
    assert worker.is_driver_worker is True
    assert worker.weight_transfer_engine is None
    assert worker._weight_update_active is False
    assert worker._weight_update_is_draft is False
    assert worker.profiler is None
    assert worker._pp_send_work == []
    assert worker._sleep_mode_backend is None
    assert worker.worker_sentinel is None
    assert worker.profiler_config is config.profiler_config
    assert worker.device is None
    assert worker.model_runner is None
    assert worker.sleep_wakeup_manager is setup.sleep_manager
    assert setup.sleep_manager.worker is worker
    assert setup.sleep_manager.get_runner() is None
    assert worker.npugraph_memory_bytes == 0
    assert worker._kvpp_cache_allocation_plan is None
    assert setup.events == [
        "patches",
        "ops",
        "register_ascend_customop",
        "init_ascend_config",
        "logging",
        "check_ascend_device_type",
        "parent",
        "sleep_manager",
    ]
    return worker


@pytest.mark.parametrize("cache_dtype", ["auto", "float32"])
def test_real_npu_worker_constructor_initializes_parent_and_npu_state(worker_constructor, cache_dtype):
    import torch

    worker = construct_worker(worker_constructor, cache_dtype=cache_dtype)
    assert worker.cache_dtype == (torch.float16 if cache_dtype == "auto" else torch.float32)


def test_310p_parent_constructor_restores_triton_availability(worker_constructor, monkeypatch):
    """The 310P lanes run Model Runner V2 with Triton uninstalled."""
    from vllm.v1.worker import gpu_worker

    from vllm_ascend._310p.worker_310p import NPUWorker310

    monkeypatch.setattr(gpu_worker, "HAS_TRITON", False)
    construct_worker(worker_constructor, NPUWorker310)
    assert gpu_worker.HAS_TRITON is False


def test_parent_constructor_failure_restores_triton_availability(worker_constructor, monkeypatch):
    from vllm.v1.worker import gpu_worker

    monkeypatch.setattr(gpu_worker, "HAS_TRITON", False)

    with pytest.raises(ValueError, match="torch NPU profiler"):
        construct_worker(worker_constructor, profiler="cuda")

    assert gpu_worker.HAS_TRITON is False


def test_310p_freezes_heap_before_memory_snapshot(worker_constructor, monkeypatch):
    from vllm_ascend._310p import worker_310p

    worker = construct_worker(worker_constructor, worker_310p.NPUWorker310)
    worker.cache_config.gpu_memory_utilization = 0.5
    worker.parallel_config.data_parallel_size = 1
    worker.model_config.seed = 42
    monkeypatch.setattr(worker, "_init_worker_distributed_environment", Mock())
    monkeypatch.setattr(worker_310p, "set_random_seed", Mock())
    monkeypatch.setattr(worker_310p, "is_rc_device", lambda: False)
    monkeypatch.setattr(worker_310p.torch.npu, "set_device", Mock())

    startup = Mock()
    startup.snapshot.return_value = SimpleNamespace(total_memory=2000, free_memory=1000)
    monkeypatch.setattr(worker_310p, "freeze_gc_heap", startup.freeze)
    monkeypatch.setattr(worker_310p.torch.npu, "empty_cache", startup.empty_cache)
    monkeypatch.setattr(worker_310p, "MemorySnapshot", startup.snapshot)

    device = worker._init_device()

    assert startup.mock_calls == [call.freeze(), call.empty_cache(), call.snapshot(device=device)]


def test_310p_constructor_device_runner_and_export(worker_constructor, monkeypatch):
    from vllm_ascend._310p import worker_310p

    worker = construct_worker(worker_constructor, worker_310p.NPUWorker310)
    assert worker_310p.NPUWorker310.__bases__ == (worker_constructor.module.NPUWorker,)
    device, runner = object(), SimpleNamespace(model=object())
    init_device = Mock(return_value=device)
    monkeypatch.setattr(worker, "_init_device", init_device)
    workspace = Mock()
    monkeypatch.setattr(worker_310p, "init_workspace_manager", workspace)
    compile_mode = Mock()
    monkeypatch.setattr(worker_310p.torch_npu.npu, "set_compile_mode", compile_mode)
    runner_module = ModuleType("vllm_ascend._310p.worker.v2.model_runner")
    runner_module.NPUModelRunner310V2 = Mock(return_value=runner)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, runner_module.__name__, runner_module)
    worker.init_device()
    init_device.assert_called_once_with()
    compile_mode.assert_called_once_with(jit_compile=False)
    workspace.assert_called_once_with(device, num_ubatches=1)
    runner_module.NPUModelRunner310V2.assert_called_once_with(worker.vllm_config, device)
    assert worker.model_runner is runner

    loader_module = ModuleType("vllm_ascend._310p.sharded_state_loader_310p")
    loader_module.ShardedStateLoader310 = loader = Mock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, loader_module.__name__, loader_module)
    worker.save_sharded_state("output", pattern="part-{rank}", max_size=1024)
    loader.save_model.assert_called_once_with(runner.model, "output", pattern="part-{rank}", max_size=1024)
    loader.generate_quant_description.assert_called_once_with(runner.model, "output", worker.vllm_config.quant_config)


@pytest.fixture
def xlite_worker_module(monkeypatch):
    """Mock the optional native runner without leaking an imported Worker."""
    import vllm_ascend.xlite as package

    name = "vllm_ascend.xlite.xlite_worker"
    previous_module = sys.modules.get(name)
    previous_attribute = getattr(package, "xlite_worker", None)
    runner_module = ModuleType("vllm_ascend.xlite.xlite_model_runner")
    runner_module.XliteModelRunner = Mock(__name__="XliteModelRunner")  # type: ignore[attr-defined]
    with monkeypatch.context() as scoped:
        scoped.setitem(sys.modules, runner_module.__name__, runner_module)
        try:
            yield importlib.import_module(name)
        finally:
            if previous_module is None:
                sys.modules.pop(name, None)
                if previous_attribute is None:
                    if hasattr(package, "xlite_worker"):
                        delattr(package, "xlite_worker")
                else:
                    package.xlite_worker = previous_attribute


@pytest.mark.parametrize("xlite", [False, True], ids=["default", "xlite"])
def test_encoder_only_worker_token_capacity(worker_constructor, xlite_worker_module, xlite):
    from vllm_ascend import utils

    worker_constructor.ascend_config.xlite_graph_config = SimpleNamespace(enabled=xlite)
    worker_cls = xlite_worker_module.XliteWorker if xlite else None
    construct_worker(worker_constructor, worker_cls, is_mm_encoder_only=True)

    if xlite:
        assert utils.get_potential_max_tokens() == 4
    else:
        assert utils._potential_max_tokens is None


@pytest.mark.parametrize("xlite", [False, True], ids=["default", "xlite"])
def test_init_device_selects_runner_and_orders_registration(
    worker_constructor, monkeypatch, xlite_worker_module, xlite
):
    xlite_worker = xlite_worker_module
    device, runner = object(), object()
    worker = construct_worker(worker_constructor, xlite_worker.XliteWorker if xlite else None)
    if xlite:
        assert xlite_worker.XliteWorker.__bases__ == (worker_constructor.module.NPUWorker,)
        # Runner selection is the hook's job; the init_device skeleton stays inherited.
        assert "init_device" not in vars(xlite_worker.XliteWorker)
        assert "_make_model_runner" in vars(xlite_worker.XliteWorker)
        factory = Mock(return_value=runner, __name__="XliteModelRunner")
        monkeypatch.setattr(xlite_worker, "XliteModelRunner", factory)
    else:
        factory = Mock(return_value=runner, __name__="NPUModelRunner")
        runner_module = ModuleType("vllm_ascend.worker.v2.model_runner")
        runner_module.NPUModelRunner = factory  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, runner_module.__name__, runner_module)
    from vllm.v1.worker import gpu_worker

    init_device = Mock(return_value=device)
    fla, workspace, usage = Mock(), Mock(), Mock()
    ordered = Mock()
    for name, mock in (
        ("init_device", init_device),
        ("register_fla", fla),
        ("init_workspace", workspace),
        ("make_runner", factory),
        ("report_usage", usage),
    ):
        ordered.attach_mock(mock, name)
    monkeypatch.setattr(worker, "_init_device", init_device)
    monkeypatch.setattr(worker_constructor.module, "register_ascend_fla_customop", fla)
    monkeypatch.setattr(gpu_worker, "init_workspace_manager", workspace)
    monkeypatch.setattr(gpu_worker, "report_usage_stats", usage)
    worker.init_device()
    assert ordered.mock_calls == [
        call.init_device(),
        call.register_fla(),
        call.init_workspace(device, 1, 1, alloc_context=ANY),
        call.make_runner(worker.vllm_config, device),
        call.report_usage(worker.vllm_config),
    ]
    assert worker.model_runner is runner
    if xlite:
        assert worker.xlite_runner is runner


@pytest.mark.parametrize(
    ("enable_sleep_mode", "connector_pool"),
    [
        pytest.param(False, nullcontext(), id="connector-pool"),
        pytest.param(True, None, id="camem-fallback"),
    ],
)
def test_initialize_from_config_selects_kv_pool(worker_constructor, monkeypatch, enable_sleep_mode, connector_pool):
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker import gpu_worker

    worker = construct_worker(worker_constructor)
    worker.model_config.enable_sleep_mode = enable_sleep_mode
    worker.cache_config.enable_extensible_kv_cache = False
    worker.vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector="ExampleConnector", kv_connector_extra_config={}
    )
    worker.model_runner = Mock(speculator=None)
    connector = Mock()
    connector.get_mem_pool_context.return_value = connector_pool
    monkeypatch.setattr(gpu_worker, "ensure_kv_transfer_initialized", Mock())
    monkeypatch.setattr(gpu_worker, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(gpu_worker, "get_kv_transfer_group", lambda: connector)
    pools = {"kv_cache": nullcontext(), "runtime": nullcontext()}
    allocator = SimpleNamespace(use_memory_pool=lambda tag: pools[tag])
    monkeypatch.setattr(worker_constructor.module.CaMemAllocator, "get_instance", lambda: allocator)

    worker.initialize_from_config(KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=[]))

    connector.get_mem_pool_context.assert_called_once_with()
    selected = worker.model_runner.initialize_kv_cache.call_args.kwargs["kv_cache_allocation_context"]
    assert selected is (connector_pool if connector_pool is not None else pools["kv_cache"])


def test_node_shared_engram_rejects_reset_before_any_write(worker_constructor, monkeypatch):
    import torch
    from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    from vllm_ascend.ascend_config import SharedEngramConfig
    from vllm_ascend.model_loader.preload.config import mark_daemon_owned_weights

    worker = construct_worker(worker_constructor)
    config = worker_constructor.module.get_ascend_config()
    config.shared_engram = SharedEngramConfig(backend="a5", endpoints=["/run/owner.sock"])
    target = torch.nn.Embedding.from_pretrained(torch.ones(2, 2))
    worker.model_runner = Mock(spec=GPUModelRunner)
    worker.model_runner.model = target
    worker.model_runner.get_model.return_value = target
    monkeypatch.setattr(worker, "synchronize_device", lambda: None)

    with pytest.raises(RuntimeError, match="Node-shared Engram"):
        worker.reset_weights()
    if "model" in inspect.signature(GPUWorker.reset_weights).parameters:

        class ReadOnlyTable(torch.nn.Module, WeightReloadValidator):
            def validate_weight_reload(self):
                raise NotImplementedError("read-only draft table")

        draft = torch.nn.Embedding.from_pretrained(torch.ones(2, 2))
        worker.speculative_config = SimpleNamespace(draft_model_config=object(), prefill_context_kv_only=False)
        worker.model_runner.get_draft_model.return_value = torch.nn.Sequential(draft, ReadOnlyTable())
        with pytest.raises(RuntimeError, match="Node-shared Engram"):
            worker.reset_weights("target")
        with pytest.raises(RuntimeError, match="Node-shared Engram"):
            worker.reset_weights(model="both")
        with pytest.raises(NotImplementedError, match="read-only draft table"):
            worker.reset_weights("draft")
        assert torch.all(draft.weight == 1)
        worker.model_runner.get_draft_model.return_value = draft
        worker.reset_weights(model="draft")
        assert torch.all(draft.weight == 0)
    assert torch.all(target.weight == 1)

    config.shared_engram = SharedEngramConfig(backend="a5", endpoints=["host:29500"])
    worker.reset_weights()
    assert torch.all(target.weight == 0)

    config.shared_engram = None
    target.weight.fill_(1)
    mark_daemon_owned_weights(target)
    with pytest.raises(ValueError, match="zero_copy"):
        worker._start_weight_update()
    with pytest.raises(ValueError, match="zero_copy"):
        worker.reset_weights()
    assert torch.all(target.weight == 1)


@pytest.mark.parametrize("runner_fails", [False, True])
def test_static_kernel_release_requires_successful_runner_shutdown(monkeypatch, runner_fails):
    from vllm.v1.worker import gpu_worker

    from vllm_ascend.worker.worker import NPUWorker

    events = []

    def stop_runner():
        events.append("runner")
        if runner_fails:
            raise RuntimeError("runner shutdown failed")

    worker = object.__new__(NPUWorker)
    worker._static_kernel_runtime_initialized = True
    worker.profiler = None
    worker.elastic_ep_executor = Mock()
    worker.model_runner = SimpleNamespace(model=None, shutdown=stop_runner)
    monkeypatch.setattr(gpu_worker, "ensure_kv_transfer_shutdown", lambda: events.append("kv"))
    monkeypatch.setattr(gpu_worker, "ensure_ec_transfer_shutdown", lambda: events.append("ec"))
    monkeypatch.setattr(worker, "_release_static_kernel_runtime", lambda: events.append("static"))
    if runner_fails:
        with pytest.raises(RuntimeError, match="runner shutdown failed"):
            worker.shutdown()
        assert events == ["kv", "ec", "runner"]
    else:
        worker.shutdown()
        assert events == ["kv", "ec", "runner", "static"]

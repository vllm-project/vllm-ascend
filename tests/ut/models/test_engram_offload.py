# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import ctypes
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import ParallelConfig

from vllm_ascend.ascend_config import AscendConfig, EngramOffloadConfig, SparseKVOffloadConfig
from vllm_ascend.models.deepseek_v41.engram.embedding import AscendParallelEngramEmbedding
from vllm_ascend.models.deepseek_v41.engram.offload import EngramOffloadPool, make_offload_tables


def test_global_layout_independent_of_tp_and_zero_capacity_readers():
    tables, stride = make_offload_tables([19, 23], 2)
    assert [table.offset for table in tables] == [1, 11]
    assert stride == 23
    for table in tables:
        covered = [row for owner in range(2) for row in range(*table.owner_range(owner))]
        assert covered == list(range(table.rows))
    pool = object.__new__(EngramOffloadPool)
    pool.tables = tables
    pool.owner_index = None
    pool.storage = None
    pool.row_bytes, pool.weight_bytes = 72, 64
    pool.dtype, pool.scale_dtype = torch.int8, torch.float32
    assert pool.owner_range(0) == (0, 0)
    weight, scale = pool.weights(0)
    assert scale is not None
    assert weight.shape == (0, 64) and scale.shape == (0, 2)


@pytest.mark.parametrize(
    "overrides",
    [
        {"world_size": 0},
        {"timeout_seconds": 0},
        {"owner_ranks": [0]},
        {"rank_offset": 0},
        {"local_world_size": 2},
        {"store_url": "tcp://127.0.0.1:65536"},
        {"store_url": "etcd://127.0.0.1:8500"},
        {"lookup": "fused"},
        {"chunk_rows": 0},
        {"chunk_rows": 262145},
        {"segment_rows": 0},
        {"segment_rows": 8191},
        {"unknown": True},
    ],
)
def test_pool_config_rejects_invalid_topology(overrides):
    values = dict(store_url="tcp://127.0.0.1:8500", world_size=4, contribute=True)
    with pytest.raises(ValueError):
        EngramOffloadConfig(**(values | overrides))


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("mapping", ["mapped", "unsupported", "legacy"])
@pytest.mark.parametrize("owner_ranks", [(0, 1, 2, 3), (0, 2)])
@pytest.mark.parametrize("device_type", ["A2", "A3", "A5"])
def test_pool_routes_and_loads_owned_rows(monkeypatch, rank, mapping, owner_ranks, device_type):
    from vllm_ascend.models.deepseek_v41.engram import offload as implementation

    monkeypatch.setattr(
        implementation, "get_ascend_device_type", lambda: getattr(implementation.AscendDeviceType, device_type)
    )
    config = EngramOffloadConfig(
        store_url="tcp://127.0.0.1:8500",
        world_size=4,
        contribute=rank in owner_ranks,
    )
    native = Mock()
    mapped_base, rank_stride = (1 << 40, 1 << 34) if mapping == "mapped" else (0, 0)
    native.get_mapped_pool.return_value = (mapped_base, rank_stride)
    if mapping == "legacy":
        del native.get_mapped_pool
    native.initialize.return_value = native.register_entry_table.return_value = native.register_memory.return_value = 0
    native.uninitialize.return_value = 0
    backing = (ctypes.c_uint8 * 4096)()
    native.malloc.return_value = ctypes.addressof(backing)
    binding = SimpleNamespace(
        OffloadConfig=lambda: SimpleNamespace(flags=0, executor=0),
        Offload=Mock(return_value=native),
        Scene=SimpleNamespace(SHARED=0),
        Executor=SimpleNamespace(AICPU=1),
    )
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", SimpleNamespace(offload=binding))
    native.join.return_value = (rank, owner_ranks)
    monkeypatch.setattr(torch.npu, "Stream", lambda **kwargs: Mock())
    monkeypatch.setattr(torch.npu, "synchronize", lambda *args: None)
    pool = EngramOffloadPool(config, [19, 23], 64, torch.int8, torch.device("cpu"))
    try:
        native.join.assert_called_once_with(
            native.initialize.call_args.args[0], config.contribute, config.timeout_seconds
        )
        assert native.initialize.call_args.args[0].executor == (1 if device_type in ("A2", "A5") else 0)
        owners = owner_ranks
        assert pool.owners.tolist() == list(owners)
        owner_index = owners.index(rank) if rank in owners else None
        assert pool.owner_index == owner_index
        tables, stride = make_offload_tables([19, 23], len(owners))
        assert pool.tables == tables and pool.rows_per_slot == stride
        assert pool.owner_range(0) == ((0, 0) if owner_index is None else tables[0].owner_range(owner_index))
        if mapping == "mapped" and device_type == "A3":
            assert pool.lookup == pool._lookup_mapped
            assert not pool.buffers and not hasattr(pool, "stream")
            native.register_memory.assert_not_called()
            for bases, table in zip(pool.mapped_bases, tables):
                assert bases.tolist() == [mapped_base + owner * rank_stride + table.offset * 72 for owner in owners]
        else:
            assert pool.lookup == pool._lookup_native
            assert native.register_memory.call_count == len(tables)
            assert not pool.mapped_bases
        if device_type != "A3" and mapping != "legacy":
            native.get_mapped_pool.assert_not_called()
    finally:
        pool.close()
    assert not pool.mapped_bases
    assert pool.pool is None


@pytest.mark.parametrize("contribute", [False, True])
def test_shared_engram_selects_worker_pool_without_backend(contribute):
    from pydantic import TypeAdapter

    from vllm_ascend.ascend_config import SharedEngramConfig

    values = dict(store_url="tcp://127.0.0.1:8500", world_size=16, contribute=contribute)
    config = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), shared_engram=values)
    assert isinstance(config.shared_engram, EngramOffloadConfig)
    assert config.shared_engram.contribute == contribute
    assert config.shared_engram.chunk_rows == 49152
    adapter = TypeAdapter(EngramOffloadConfig)
    assert adapter.validate_json(adapter.dump_json(config.shared_engram)) == config.shared_engram
    with pytest.raises(ValueError):
        AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), shared_engram=values | {"backend": "a3"})
    legacy = AscendConfig(
        sparse_kv_offload_config=SparseKVOffloadConfig(), shared_engram={"backend": "a3", "endpoint": "owner:29500"}
    )
    assert isinstance(legacy.shared_engram, SharedEngramConfig)


@pytest.mark.parametrize(
    "backend", [{"local_vmm": True}, {"remote_reader": object()}, {"shared_pool_endpoint": "owner"}]
)
def test_memfabric_rejects_another_embedding_storage_backend(backend):
    with pytest.raises(ValueError, match="MemFabric Engram cannot be combined"):
        AscendParallelEngramEmbedding(19, 64, (9, 10), 0, offload_pool=object(), **backend)


@pytest.mark.parametrize("owner", [None, 0, 1])
def test_checkpoint_ownership_is_independent_of_head_partition(monkeypatch, tmp_path, owner):
    key = "layers.1.engram.embed.weight"
    scale_key = key.removesuffix(".weight") + ".scale"
    codes = torch.arange(19 * 64).reshape(19, 64).remainder(127).to(torch.int8)
    scales = torch.full((19, 2), 0.125).to(torch.float8_e8m0fnu)
    save_file({key: codes, scale_key: scales}, tmp_path / "weights.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "weights.safetensors", scale_key: "weights.safetensors"}})
    )
    pool = object.__new__(EngramOffloadPool)
    pool.tables, rows = make_offload_tables([19], 2)
    pool.row_bytes, pool.weight_bytes = 72, 64
    pool.dtype, pool.scale_dtype = torch.int8, torch.float32
    pool.owner_index = owner
    pool.storage = torch.zeros((rows, 72), dtype=torch.uint8) if owner is not None else None
    finish_load = Mock()
    monkeypatch.setattr(pool, "finish_load", finish_load)
    table = object.__new__(AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table._offload_pool, table.layer_hash_index = pool, 0
    table.vocab_start_idx, table.vocab_end_idx = 3, 6
    table.storage_start_idx, table.storage_end_idx = pool.owner_range(0)
    table.block_size = 32
    weight, scale = pool.weights(0)
    table.weight = torch.nn.Parameter(weight, requires_grad=False)
    table.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
    table.load_checkpoint(tmp_path, key, chunk_rows=3)
    finish_load.assert_called_once_with(0, None)
    start, end = pool.owner_range(0)
    torch.testing.assert_close(table.weight, codes[start:end])
    torch.testing.assert_close(table.weight_scale_inv, scales[start:end].float())
    if owner is not None:
        assert pool.storage is not None
        assert not pool.storage[0].any()


def test_load_readiness_propagates_native_failure():
    pool = object.__new__(EngramOffloadPool)
    pool.pool = Mock()
    pool.pool.synchronize.side_effect = [-1, 0]
    with pytest.raises(RuntimeError, match="table load synchronization"):
        pool.finish_load(0, "checkpoint read failed")
    pool.finish_load(0, None)
    assert [call.args for call in pool.pool.synchronize.call_args_list] == [
        ("table/0", "checkpoint read failed"),
        ("table/0", ""),
    ]


@pytest.mark.parametrize("rows", [1, 65535, 65536, 65537])
def test_lookup_bounds_each_chunk(monkeypatch, rows):
    from vllm_ascend.models.deepseek_v41.engram import offload as implementation

    encode, decode = Mock(), Mock()
    monkeypatch.setattr(implementation, "encode_engram_offload", encode)
    monkeypatch.setattr(implementation, "decode_engram_offload", decode)
    caller = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: caller)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    pool = object.__new__(EngramOffloadPool)
    pool.device, pool.stream = torch.device("cpu"), Mock()
    pool.tables, pool.rows_per_slot = make_offload_tables([rows], 2)
    pool.dim, pool.weight_bytes, pool.dtype, pool.scale_dtype = 64, 64, torch.int8, torch.float32
    pool.owners = torch.tensor([0, 1])
    staging = torch.empty((65536, 72), dtype=torch.uint8)
    pool.buffers = [(torch.empty(65536, dtype=torch.int64), torch.zeros(1, dtype=torch.int32), staging)]
    pool.pool = Mock()
    pool.pool.entry_gather.return_value = 0
    pool._lookup_native(0, torch.zeros((rows, 1), dtype=torch.int64), torch.empty((rows, 1, 64)), 0, 1, 0, rows)
    chunks = [min(65536, rows - offset) for offset in range(0, rows, 65536)]
    assert [(call.args[4], call.args[5]) for call in encode.call_args_list] == [
        (size, offset) for size, offset in zip(chunks, range(0, rows, 65536))
    ]
    assert [(call.args[0].shape[0], call.args[4]) for call in decode.call_args_list] == [
        (size, offset) for size, offset in zip(chunks, range(0, rows, 65536))
    ]
    assert len(pool.pool.entry_gather.call_args_list) == len(chunks)
    for call, size in zip(pool.pool.entry_gather.call_args_list, chunks):
        assert call.args[0].shape == (size, 72)
        assert call.args[0].data_ptr() + call.args[0].numel() == staging.data_ptr() + staging.numel()
        assert not call.kwargs
    caller.wait_stream.assert_called_once_with(pool.stream)


@pytest.mark.parametrize("close_fails", [False, True])
def test_model_owns_pool_teardown_and_preserves_aliases_if_close_fails(close_fails):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/model.py"
    model = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "AscendDeepseekV41LLMForCausalLM"
    )
    close = next(
        node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "close_shared_engram"
    )
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module(body=[close], type_ignores=[]), str(path), "exec"), namespace)
    pool = Mock()
    table = SimpleNamespace(_offload_pool=pool, weight=object(), weight_scale_inv=object())
    backbone = SimpleNamespace(
        engram_offload_pool=pool,
        local_engram_layer_ids=(0,),
        layers=[SimpleNamespace(engram=SimpleNamespace(embed_tokens=table))],
    )

    def close_pool():
        assert table._offload_pool is pool and table.weight is not None and table.weight_scale_inv is not None
        if close_fails:
            raise RuntimeError("synchronize failed")

    pool.close.side_effect = close_pool
    close_language_model = namespace["close_shared_engram"]
    language_model = SimpleNamespace(model=backbone)
    language_model.close_shared_engram = lambda: close_language_model(language_model)
    wrapper_path = path.with_name("vl_model.py")
    wrapper = next(node for node in ast.parse(wrapper_path.read_text()).body if isinstance(node, ast.ClassDef))
    forward_close = next(
        node for node in wrapper.body if isinstance(node, ast.FunctionDef) and node.name == "close_shared_engram"
    )
    exec(compile(ast.Module(body=[forward_close], type_ignores=[]), str(wrapper_path), "exec"), namespace)
    outer = SimpleNamespace(language_model=language_model)
    if close_fails:
        with pytest.raises(RuntimeError, match="synchronize failed"):
            namespace["close_shared_engram"](outer)
        assert backbone.engram_offload_pool is pool and table._offload_pool is pool
        return
    namespace["close_shared_engram"](outer)
    assert backbone.engram_offload_pool is None
    assert table._offload_pool is table.weight is table.weight_scale_inv is None
    namespace["close_shared_engram"](outer)
    pool.close.assert_called_once()


@pytest.mark.parametrize(
    "stage", ["join", "initialize", "malloc", "register_entry_table", "register_memory", "get_mapped_pool"]
)
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_pool_constructor_preserves_initial_failure(monkeypatch, stage, cleanup_fails):
    from vllm_ascend.models.deepseek_v41.engram import offload as implementation

    native = Mock()
    native.initialize.return_value = native.register_entry_table.return_value = native.register_memory.return_value = 0
    native.uninitialize.return_value = None
    native.get_mapped_pool.return_value = (0, 0)
    backing = (ctypes.c_uint8 * 4096)()
    native.malloc.return_value = ctypes.addressof(backing)
    failure = KeyboardInterrupt(stage) if stage == "initialize" else RuntimeError(stage)
    getattr(native, stage).side_effect = failure
    binding = SimpleNamespace(OffloadConfig=SimpleNamespace, Offload=lambda: native, Scene=SimpleNamespace(SHARED=0))
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", SimpleNamespace(offload=binding))
    monkeypatch.setattr(implementation, "get_ascend_device_type", lambda: implementation.AscendDeviceType.A3)
    native.join.return_value = (0, (0,))
    monkeypatch.setattr(torch.npu, "Stream", lambda **kwargs: Mock())
    synchronize = Mock(side_effect=RuntimeError("cleanup") if cleanup_fails else None)
    monkeypatch.setattr(torch.npu, "synchronize", synchronize)
    register = Mock()
    monkeypatch.setattr(implementation.atexit, "register", register)
    config = EngramOffloadConfig(store_url="tcp://127.0.0.1:8500", world_size=2, contribute=False)
    with pytest.raises(type(failure), match=stage) as raised:
        EngramOffloadPool(config, [19], 64, torch.int8, torch.device("cpu"))
    assert raised.value is failure
    register.assert_not_called()
    assert native.uninitialize.call_count == (0 if cleanup_fails else 1)


@pytest.mark.parametrize(
    "filename,classname,path",
    [
        ("model.py", "DeepseekV41Model", ()),
        ("model.py", "AscendDeepseekV41LLMForCausalLM", ("model",)),
        ("vl_model.py", "AscendDeepseekV41ForCausalLM", ("language_model", "model")),
    ],
)
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_model_constructor_rolls_back_pool_at_every_wrapper(filename, classname, path, cleanup_fails):
    from vllm_ascend.models.deepseek_v41.engram_lifecycle import close_engram_on_init_failure

    root = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41"
    module = ast.parse((root / filename).read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == classname)
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    expression = ast.Expression(init.decorator_list[0])
    decorate = eval(
        compile(expression, filename, "eval"), {"close_engram_on_init_failure": close_engram_on_init_failure}
    )
    reader, pool = Mock(), Mock()
    if cleanup_fails:
        reader.close.side_effect = pool.close.side_effect = RuntimeError("cleanup")
    model = SimpleNamespace(_engram_remote_reader=reader, engram_offload_pool=pool)
    for name in reversed(path):
        model = SimpleNamespace(**{name: model})
    failure = KeyboardInterrupt("outer init")

    @decorate
    def initialize(self):
        raise failure

    with pytest.raises(KeyboardInterrupt) as raised:
        initialize(model)
    assert raised.value is failure
    reader.close.assert_called_once()
    pool.close.assert_called_once()


@pytest.fixture
def offload_config_check():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ascend_config.py"
    module = ast.parse(source.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "AscendConfig")
    derive = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "derive_and_validate")
    check = next(
        n for n in derive.body if isinstance(n, ast.If) and ast.unparse(n.test) == "offload_config is not None"
    )
    return compile(ast.Module(body=[check], type_ignores=[]), str(source), "exec")


@pytest.mark.parametrize(
    "load_format,strategy",
    [
        ("auto", None),
        ("auto", "lazy"),
        ("safetensors", "lazy"),
        ("pt", "lazy"),
        ("auto", "eager"),
        ("dummy", None),
        ("dummy", "eager"),
    ],
)
@pytest.mark.parametrize("sleep", [False, True])
def test_memfabric_validates_sleep_and_checkpoint_loading_before_allocation(
    offload_config_check, load_format, strategy, sleep
):
    vc = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=sleep),
        load_config=SimpleNamespace(load_format=load_format, safetensors_load_strategy=strategy),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            tensor_parallel_size=2,
            prefill_context_parallel_size=1,
            world_size=2,
            data_parallel_size=1,
        ),
    )
    namespace = dict(
        vc=vc,
        engram_config=SimpleNamespace(cpu_offload=True),
        offload_config=SimpleNamespace(world_size=2, lookup="auto"),
    )
    if sleep or (load_format != "dummy" and (load_format == "pt" or strategy == "eager")):
        with pytest.raises(ValueError, match="sleep mode" if sleep else "lazy safetensors"):
            exec(offload_config_check, namespace)
    else:
        exec(offload_config_check, namespace)


@pytest.mark.parametrize("backend", ["mp", "external_launcher"])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_memfabric_pool_counts_workers_once(offload_config_check, monkeypatch, backend, pcp_size):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        data_parallel_size=2,
        prefill_context_parallel_size=pcp_size,
        distributed_executor_backend=backend,
    )
    pool = SimpleNamespace(world_size=8 * pcp_size, lookup="auto")
    namespace = dict(
        vc=SimpleNamespace(
            model_config=SimpleNamespace(enable_sleep_mode=False),
            load_config=SimpleNamespace(load_format="auto", safetensors_load_strategy="lazy"),
            parallel_config=parallel_config,
        ),
        engram_config=SimpleNamespace(cpu_offload=True),
        offload_config=pool,
    )
    exec(offload_config_check, namespace)
    pool.world_size -= 1
    with pytest.raises(ValueError, match="engine worker count exceeds the pool world size"):
        exec(offload_config_check, namespace)


def test_loader_finalization_uses_ascend_storage_lifecycle_without_upstream_peers():
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    table = object.__new__(AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table._offload_pool = Mock()
    table.weight = torch.nn.Parameter(torch.ones((1, 64), dtype=torch.int8), requires_grad=False)
    finalize_model_weights(table, torch.device("cpu"))
    assert torch.all(table.weight == 1)
    table._offload_pool.finish_load.assert_not_called()


@pytest.mark.parametrize(
    "a5, eager, mode, reason",
    [
        (False, False, "fused_a5", "Ascend A5"),
        (False, True, "verify_a5", "Ascend A5"),
        (True, False, "verify_a5", "enforce_eager"),
        (True, False, "fused_a5", None),
        (True, True, "verify_a5", None),
    ],
)
def test_fused_a5_requires_supported_execution(offload_config_check, a5, eager, mode, reason):
    namespace = dict(
        vc=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=eager, enable_sleep_mode=False),
            load_config=SimpleNamespace(load_format="safetensors", safetensors_load_strategy="lazy"),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1, tensor_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=8
            ),
        ),
        is_950=lambda: a5,
        engram_config=SimpleNamespace(cpu_offload=True),
        offload_config=SimpleNamespace(lookup=mode, world_size=8),
    )
    with pytest.raises(ValueError, match=reason) if reason else nullcontext():
        exec(offload_config_check, namespace)


@pytest.mark.parametrize("mode", ["auto", "fused_a5", "verify_a5"])
@pytest.mark.parametrize("world_size, rank, owners", [(1, 0, [0]), (4, 3, [1, 3]), (4, 0, [1, 3])])
def test_a5_uses_native_pool_and_only_required_staging(monkeypatch, mode, world_size, rank, owners):
    from vllm_ascend.models.deepseek_v41.engram import offload as implementation

    native = Mock()
    native.join.return_value = (rank, owners)
    native.synchronize.return_value = 0
    native.initialize.return_value = native.register_entry_table.return_value = native.register_memory.return_value = 0
    native.uninitialize.return_value = 0
    backing = (ctypes.c_uint8 * (288 * 20))()
    native.malloc.return_value = ctypes.addressof(backing)
    binding = SimpleNamespace(
        OffloadConfig=SimpleNamespace,
        Offload=lambda: native,
        Scene=SimpleNamespace(SHARED=0),
        Executor=SimpleNamespace(AICPU=1),
    )
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", SimpleNamespace(offload=binding))
    monkeypatch.setattr(implementation, "get_ascend_device_type", lambda: implementation.AscendDeviceType.A5)
    monkeypatch.setattr(torch.npu, "Stream", lambda **kwargs: Mock())
    monkeypatch.setattr(torch.npu, "synchronize", lambda *args: None)
    config = EngramOffloadConfig(
        store_url="tcp://127.0.0.1:65535", world_size=world_size, contribute=rank in owners, lookup=mode
    )
    pool = EngramOffloadPool(config, [19], 256, torch.int8, torch.device("cpu"))
    try:
        cfg = native.initialize.call_args.args[0]
        native.join.assert_called_once_with(cfg, config.contribute, config.timeout_seconds)
        assert (cfg.scene, cfg.executor) == (binding.Scene.SHARED, binding.Executor.AICPU)
        assert cfg.store_url == config.store_url and not hasattr(cfg, "rank_id")
        assert pool.rank == rank and pool.owner_ranks == tuple(owners)
        assert cfg.alloc_size == (pool.slot_bytes if config.contribute else 0)
        if not config.contribute:
            native.malloc.assert_not_called()
        native.register_entry_table.assert_called_once_with(288, 20 if world_size == 1 else 11)
        assert len(pool.buffers) == (0 if mode == "fused_a5" else 1)
        pool.finish_load(0, None)
        native.synchronize.assert_called_once_with("table/0", "")
    finally:
        pool.close()


@pytest.mark.parametrize("verify, tp", [(False, 1), (False, 2), (True, 2)])
def test_a5_fused_model_routes_global_slots_before_tp_and_masks_padding(monkeypatch, verify, tp):
    from vllm_ascend.models.deepseek_v41.engram import offload_a5
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model

    caller, stream = Mock(), Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda *args: caller)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    monkeypatch.setattr(offload_a5, "tensor_model_parallel_all_gather", lambda x, dim: torch.cat((x + 10, x), dim))
    native = Mock()
    native.prepare_engram_gather_a5.side_effect = lambda **kw: SimpleNamespace(
        tile_rows=kw["tile_tokens"] * kw["local_heads"], **kw
    )
    tables, _ = make_offload_tables([19, 23], 2)
    pool = SimpleNamespace(
        pool=native,
        tables=tables,
        owner_ranks=(2, 5),
        rank=0,
        device=torch.device("cpu"),
        config=SimpleNamespace(lookup="verify_a5" if verify else "fused_a5", chunk_rows=12288, segment_rows=4000),
        plans=[],
        stream=stream,
        _check=Mock(),
    )
    state = Mock(
        use_slot_cache=False,
        token_map=torch.arange(16, dtype=torch.int32),
        pad_id=0,
        multipliers=torch.tensor([[1, 3, 5], [7, 9, 11]]),
        primes=torch.tensor([[[2, 3], [5, 7]], [[3, 5], [7, 7]]]),
        offsets=torch.tensor([[0, 2, 5, 10], [0, 3, 8, 15]]),
    )
    state.ensure_cache.return_value = True
    state.return_value = torch.arange(48, dtype=torch.int32).reshape(6, 2, 4)
    config = SimpleNamespace(image_token_id=14, image_pad_token_id=15)
    table = SimpleNamespace(
        layer_hash_index=1,
        head_start=2 if tp == 2 else 0,
        part_n_hash_cols=4 // tp,
        dim=256,
        tp_size=tp,
        vocab_start_idx=8 if tp == 2 else 0,
        vocab_end_idx=22,
    )
    fused = offload_a5.A5FusedLookup(pool, state, [(14, table)], config, 8192)
    plan = pool.plans[0]
    assert plan.spans == [(0, 12, 2, 11), (12, 23, 5, 11)]
    assert plan.chunk_rows == 12288
    assert plan.head_start == table.head_start and plan.tile_rows == (8190 if tp == 2 else 8188)
    assert torch.equal(plan.offsets, state.offsets[1])
    assert torch.equal(plan.multipliers, state.multipliers[1])
    model = SimpleNamespace(
        config=config,
        has_engram=True,
        engram_hash=state,
        local_engram_layer_ids=(14,),
        _engram_edp_buffer=None,
        _engram_use_packed_wkv=False,
        engram_dp_shared_memory=True,
        _engram_fused_a5=fused,
    )
    valid = torch.tensor([5], dtype=torch.int32)
    out = torch.full((8, 1024), -1, dtype=torch.bfloat16)
    ready = Mock()

    def submit(ids, positions, starts, history, current, local, *, valid_tokens, segment_rows):
        assert current is plan and valid_tokens is valid and segment_rows == 4000
        assert history.shape == (2, 2) and history.is_contiguous()
        assert ids.dtype == starts.dtype == torch.int32 and positions.dtype == torch.int64
        local.copy_(torch.arange(6)[:, None, None])
        if tp == 1:
            assert local.data_ptr() == out.data_ptr()
        local[valid_tokens.item() :].zero_()
        return 0

    def reference(slot, indices, target, *args):
        assert slot == 1 and torch.equal(indices, state.return_value[:, 1])
        target.copy_(torch.arange(6)[:, None, None])

    pool.lookup = Mock(side_effect=reference)
    native.engram_entry_gather_a5.side_effect = submit

    def run():
        return DeepseekV41Model.prepare_engram(
            model,
            torch.tensor([1, 14, 2, 15, 3, 0]),
            torch.arange(6),
            torch.full((8, 2), -1, dtype=torch.int32),
            torch.tensor([0, 3, 5]),
            valid_token_count=valid,
            token_indices=torch.tensor([4, 1, 5]) if tp == 2 else None,
            output_buffers={14: out},
            output_tokens=8,
            ready_events={14: ready},
        )

    values, mask = run()
    assert state.call_count == pool.lookup.call_count == int(verify)
    assert values[14] is out
    if tp == 2:
        assert mask.tolist() == [True, False, False]
        assert out[:3, 0].tolist() == [14, 11, 10] and out[:3, 512].tolist() == [4, 1, 0]
        assert not out[3:].any()
    else:
        assert mask.tolist() == [True, False, True, False, True, False]
        assert out[:5, 0].tolist() == [0, 1, 2, 3, 4] and not out[5:].any()
    ready.record.assert_called_once_with(caller)
    caller.wait_stream.assert_called_once_with(stream)
    stream.wait_stream.assert_called_once_with(caller)
    if tp == 1:
        valid.zero_()
        _, mask = run()
        assert not mask.any() and not out.any()
    if verify:
        pool.lookup.side_effect = lambda slot, ids, target, *args: target.zero_()
        with pytest.raises(AssertionError, match="rank=0 layer=14"):
            run()

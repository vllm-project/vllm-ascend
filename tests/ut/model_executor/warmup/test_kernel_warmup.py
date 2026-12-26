# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for ``kernel_warmup`` orchestration."""

import ast
import importlib
import inspect
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import (
    make_mock_vllm_config,
    make_registry,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.triton import rms_norm
from vllm_ascend.ops.triton.dcp import dcp_a2a, dcp_warmup
from vllm_ascend.ops.triton.dcp.dcp_jit import DcpJitKernel

# The package __init__ re-exports the function of the same name, so resolve
# the module explicitly.
kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")


def _make_worker(*, enable_jit_warmup=True, speculative_config=None):
    config = make_mock_vllm_config(
        enable_jit_warmup=enable_jit_warmup,
        speculative_config=speculative_config,
    )
    registry = make_registry(config)
    worker = SimpleNamespace(
        vllm_config=config,
        model_runner=SimpleNamespace(
            vllm_config=config,
            jit_warmup_registry=registry,
            drafter=None,
            input_batch=None,
        ),
    )
    return worker, registry


@patch.object(kw, "HAS_TRITON", False)
def test_skips_without_triton():
    worker, registry = _make_worker()
    registry.warmup = MagicMock()
    kw.kernel_warmup(worker)
    registry.warmup.assert_not_called()


@patch.object(kw, "HAS_TRITON", True)
def test_skips_when_jit_warmup_disabled():
    worker, registry = _make_worker(enable_jit_warmup=False)
    registry.warmup = MagicMock()
    kw.kernel_warmup(worker)
    registry.warmup.assert_not_called()


@patch.object(kw, "HAS_TRITON", True)
@pytest.mark.parametrize("enabled", [False, True])
def test_indexer_cache_registration_precedes_compilation(enabled):
    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
    from vllm_ascend.ops.triton import indexer_quant_cache_int8 as int8_ops

    worker, registry = _make_worker(enable_jit_warmup=enabled)
    indexer = MagicMock(spec=AscendSFAIndexerBackend)
    indexer.register_k_cache_warmup.side_effect = lambda: int8_ops._INDEXER_QUANT_CACHE_INT8_KERNEL.register_warmup(
        num_slots=1024,
        page_size=128,
        key_page_stride=16384,
        scale_page_stride=128,
    )
    worker.vllm_config.compilation_config.static_forward_context = {
        "attention": SimpleNamespace(impl=SimpleNamespace(indexer=indexer)),
        "unrelated": SimpleNamespace(),
    }
    registry.warmup = MagicMock(
        side_effect=lambda: int8_ops._INDEXER_QUANT_CACHE_INT8_KERNEL in registry._registrations or pytest.fail()
    )
    with patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0):
        kw.kernel_warmup(worker)
    assert indexer.register_k_cache_warmup.call_count == int(enabled)
    assert registry.warmup.call_count == int(enabled)


@patch.object(kw, "HAS_TRITON", True)
def test_prunes_non_ascend_registrations_and_warms():
    worker, registry = _make_worker()
    # One real Ascend registration...
    with registry.activate():
        rms_norm._TRITON_Q_RMS_KERNEL.register_warmup(worker.vllm_config)
    # ...and one foreign registration, as the upstream base RejectionSampler
    # leaves behind on NPU.
    registry._registrations[object()] = [((), {})]
    assert len(registry) == 2

    registry.warmup = MagicMock()
    kw.kernel_warmup(worker)

    assert len(registry) == 1
    assert rms_norm._TRITON_Q_RMS_KERNEL in registry._registrations
    registry.warmup.assert_called_once()


def _make_dspark_builder(*, device_metadata=True):
    """A (group, builder) pair shaped like the DSA draft groups."""
    from vllm_ascend.attention.dsa_v1 import AscendDSAMetadataBuilder

    builder = MagicMock()
    builder.__class__ = AscendDSAMetadataBuilder  # isinstance() passes
    builder._device_metadata_enabled = device_metadata
    builder._dspark_index_width = 4608
    builder.storage_block_size = 128
    builder.model_config.hf_config.sliding_window = 4096
    builder.speculative_config.num_speculative_tokens = 3
    group = MagicMock()
    group.metadata_builders = [builder]
    group.get_metadata_builder.return_value = builder
    group.kv_cache_group_id = 0
    return group, builder


@patch(
    "vllm_ascend.ops.triton.dspark_swa_indices.register_dspark_swa_indices_warmup",
    return_value=True,
)
@patch.object(kw, "HAS_TRITON", True)
def test_dspark_walker_v2_speculator_path_registers_nested_groups(mock_register):
    """The v2 runner keeps draft groups on the speculator (possibly nested);
    the walker must find them and register one key per DSA group."""
    worker, _ = _make_worker()
    group, _ = _make_dspark_builder()
    nested_group, _ = _make_dspark_builder()
    worker.model_runner.speculator = SimpleNamespace(
        attn_groups=[[group, SimpleNamespace(metadata_builders=[])], nested_group]
    )
    block_table = MagicMock()
    block_table.get_device_tensor.return_value.shape = [0, 1024]
    worker.model_runner.input_batch = SimpleNamespace(block_table=[block_table])

    assert kw._register_dspark_swa_indices_warmup(worker) == 2
    assert mock_register.call_count == 2
    assert mock_register.call_args_list[0].kwargs["block_table_width"] == 1024
    assert mock_register.call_args_list[0].kwargs["index_width"] == 4608


@patch("vllm_ascend.ops.triton.dspark_swa_indices.register_dspark_swa_indices_warmup")
@patch.object(kw, "HAS_TRITON", True)
@pytest.mark.parametrize("context_only", [False, True], ids=["eager", "context-only"])
def test_dspark_walker_skips_unused_warmup(mock_register, context_only):
    worker, _ = _make_worker(speculative_config=SimpleNamespace(prefill_context_kv_only=context_only))
    group, _ = _make_dspark_builder(device_metadata=context_only)
    worker.model_runner.speculator = SimpleNamespace(attn_groups=[group])

    assert kw._register_dspark_swa_indices_warmup(worker) == 0
    mock_register.assert_not_called()
    if context_only:
        group.get_metadata_builder.assert_not_called()


def _make_rows_group(ratio):
    spec = SimpleNamespace(tokens_per_state=ratio, num_states=128 // ratio)
    builder = SimpleNamespace(_uses_a5_packed_cache=True, kv_cache_spec=spec)
    return SimpleNamespace(backend=SimpleNamespace(metadata_role="Indexer"), get_metadata_builder=lambda _: builder)


@pytest.mark.parametrize("enabled", [False, True])
@patch.object(kw, "HAS_TRITON", True)
def test_paged_mqa_rows_respects_jit_warmup(enabled):
    from vllm_ascend.ops.triton.paged_mqa_rows import _ROWS, register_paged_mqa_rows_warmup

    worker, registry = _make_worker(enable_jit_warmup=enabled)
    runner = worker.model_runner
    runner.vllm_config.scheduler_config.max_num_seqs = 16
    runner.vllm_config.model_config.hf_text_config = SimpleNamespace(index_topk=512)
    runner.attn_groups = [[_make_rows_group(1)], [_make_rows_group(2)]]
    table = torch.empty((16, 8192), dtype=torch.int32)
    runner.block_tables = SimpleNamespace(input_block_tables=[table, table])

    def check_before_compile():
        layouts = registry._registrations[_ROWS]
        assert len(layouts) == 2
        keys = {key for args, kwargs in layouts for key in _ROWS.get_warmup_keys(*args, **kwargs)}
        assert len(keys) == 13

    with (
        patch("vllm_ascend.utils.use_deepselect_indexer", return_value=True),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
        patch.object(registry, "warmup", side_effect=check_before_compile) as compile_kernels,
    ):
        register_paged_mqa_rows_warmup(runner)
        assert _ROWS not in registry._registrations
        kw.kernel_warmup(worker)
    assert compile_kernels.call_count == int(enabled)
    assert (_ROWS in registry._registrations) == enabled


@pytest.mark.parametrize(
    ("requests", "tokens", "decode", "block"), [(3, 7, False, 16), (17, 40, False, 32), (3, 40, True, 4)]
)
def test_paged_mqa_rows_shared_launcher(requests, tokens, decode, block):
    from vllm_ascend.ops.triton.paged_mqa_rows import _ROWS, _paged_mqa_rows_kernel, build_mqa_rows

    positions = torch.arange(tokens, dtype=torch.int64)
    slots = torch.arange(tokens, dtype=torch.int64) if decode else None
    lengths = torch.empty(tokens, dtype=torch.int32) if decode else None
    metadata = SimpleNamespace(
        num_reqs=requests,
        query_start_loc=torch.arange(requests + 1, dtype=torch.int32),
        cache_seq_lens=torch.ones(requests, dtype=torch.int32),
        block_table=torch.empty((requests, 12), dtype=torch.int32)[:, :9],
    )
    kernel_fn = getattr(_paged_mqa_rows_kernel, "fn", _paged_mqa_rows_kernel)
    names = inspect.signature(kernel_fn).parameters
    with patch.object(_ROWS, "launch") as launch:
        visible, owners, pages = build_mqa_rows(positions, slots, metadata, 32, lengths, 1, 128, row_offset=8)
        (grid, runtime), _ = launch.call_args.args
        key = _ROWS.dispatch(requests, 9, 12, 32, 1, 128, decode, decode)
        _ROWS(**_ROWS.warmup_inputs(key))
        (_, warm), _ = launch.call_args.args

    runtime = dict(zip(names, runtime, strict=True))
    warm = dict(zip(names, warm, strict=True))
    assert grid == (min(tokens, 32),)
    assert runtime["tokens"] == tokens and runtime["requests"] == requests and runtime["row_offset"] == 8
    assert runtime["query_start_loc"] is metadata.query_start_loc
    assert runtime["positions"] is positions
    assert runtime["used"] is metadata.cache_seq_lens
    assert runtime["request_pages"] is metadata.block_table
    assert runtime["owners"] is owners and runtime["visible"] is visible and runtime["row_pages"] is pages
    assert runtime["slots"] is (slots if decode else positions)
    assert runtime["lengths"] is (lengths if decode else visible)
    assert runtime["ReqBlock"] == block
    for name in ("ReqBlock", "Pages", "PageBlock", "PageStride", "TopK", "HasSlots", "HasLengths", "Ratio", "PageRows"):
        assert runtime[name] == warm[name]


@pytest.mark.parametrize(
    "runner", [SimpleNamespace(), SimpleNamespace(attn_groups=None), SimpleNamespace(attn_groups=[])]
)
def test_paged_mqa_rows_without_groups(runner):
    from vllm_ascend.ops.triton.paged_mqa_rows import register_paged_mqa_rows_warmup

    register_paged_mqa_rows_warmup(runner)


@pytest.mark.parametrize(
    "attrs",
    [
        {},
        {"block_tables": SimpleNamespace(input_block_tables=[])},
        {"block_tables": SimpleNamespace(input_block_tables=[None])},
    ],
)
def test_paged_mqa_rows_skips_missing_table(attrs):
    from vllm_ascend.ops.triton import paged_mqa_rows as rows

    worker, registry = _make_worker()
    runner = worker.model_runner
    runner.attn_groups = [[_make_rows_group(1)]]
    vars(runner).update(attrs)
    with (
        registry.activate(),
        patch("vllm_ascend.utils.use_deepselect_indexer", return_value=True),
        patch.object(rows.logger, "warning_once") as warn,
    ):
        rows.register_paged_mqa_rows_warmup(runner)
    warn.assert_called_once()
    assert rows._ROWS not in registry._registrations


@pytest.mark.parametrize("enabled", [False, True])
def test_paged_mqa_rows_uses_index_group_layout_and_bounded_keys(enabled):
    from vllm_ascend.ops.triton.paged_mqa_rows import _ROWS, register_paged_mqa_rows_warmup

    worker, registry = _make_worker()
    runner = worker.model_runner
    runner.vllm_config.scheduler_config.max_num_seqs = 16
    runner.vllm_config.model_config.hf_text_config = SimpleNamespace(index_topk=512)
    table = torch.empty((16, 8240), dtype=torch.int32)[:, :8192]
    runner.block_tables = SimpleNamespace(input_block_tables=[None, table, table])

    # A missing table in group zero must not suppress later groups.
    runner.attn_groups = [
        [SimpleNamespace(backend=object()), _make_rows_group(1)],
        [_make_rows_group(1), _make_rows_group(1)],
        [_make_rows_group(2)],
    ]
    with registry.activate(), patch("vllm_ascend.utils.use_deepselect_indexer", return_value=enabled):
        register_paged_mqa_rows_warmup(runner)
    if not enabled:
        assert _ROWS not in registry._registrations
        return
    keys = {key for args, kwargs in registry._registrations[_ROWS] for key in _ROWS.get_warmup_keys(*args, **kwargs)}
    assert len(keys) == 13
    assert {(key.pages, key.stride, key.topk) for key in keys} == {(8192, 8240, 512)}
    assert {key.req_block for key in keys if key.slots} == {1, 2, 4, 8, 16}
    assert {(key.req_block, key.ratio, key.lengths) for key in keys if not key.slots} == {
        (16, 1, True),
        (16, 1, False),
        (16, 2, True),
    }


@patch.object(kw, "HAS_TRITON", True)
def test_model_state_post_kv_warmup_hook_activates_window():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState, PostKVWarmupContext

    worker, registry = _make_worker()
    kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    block_tables = SimpleNamespace(slot_mappings=torch.zeros((2, 64), dtype=torch.int32))
    input_buffers = SimpleNamespace(positions=torch.zeros(64, dtype=torch.int64))
    recorded = {}

    class CustomModelState:
        def register_post_kv_warmup(self, context):
            # Must execute inside an active JitWarmupRegistry window.
            rms_norm._TRITON_Q_RMS_KERNEL.register_warmup(worker.vllm_config)
            recorded["context"] = context
            return 2

    worker.model_runner.kv_cache_config = kv_cache_config
    worker.model_runner.block_tables = block_tables
    worker.model_runner.input_buffers = input_buffers
    worker.model_runner.model_state = CustomModelState()

    assert kw._register_model_state_warmup(worker) == 2
    assert isinstance(recorded["context"], PostKVWarmupContext)
    assert recorded["context"].kv_cache_config is kv_cache_config
    assert recorded["context"].block_tables is block_tables
    assert recorded["context"].input_buffers is input_buffers
    assert rms_norm._TRITON_Q_RMS_KERNEL in registry._registrations

    # Default AscendModelState cleanly returns 0 without registering anything.
    default_worker, default_registry = _make_worker()
    default_worker.model_runner.model_state = object.__new__(AscendModelState)
    assert kw._register_model_state_warmup(default_worker) == 0
    assert len(default_registry) == 0

    # Runners without model_state, without the hook, or without a registry no-op.
    plain_worker, _ = _make_worker()
    assert kw._register_model_state_warmup(plain_worker) == 0
    plain_worker.model_runner.model_state = SimpleNamespace()
    assert kw._register_model_state_warmup(plain_worker) == 0
    plain_worker.model_runner.jit_warmup_registry = None
    plain_worker.model_runner.model_state = CustomModelState()
    assert kw._register_model_state_warmup(plain_worker) == 0


@pytest.mark.parametrize(
    ("has_triton", "enabled"),
    [(True, True), (False, True), (True, False), (False, False)],
)
def test_kernel_warmup_invokes_model_state_hook_respecting_gates(has_triton, enabled):
    from vllm_ascend.worker.v2.model_states.default import PostKVWarmupContext

    worker, registry = _make_worker(enable_jit_warmup=enabled)
    kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    block_tables = SimpleNamespace()
    input_buffers = SimpleNamespace()
    contexts = []

    def register_post_kv_warmup(context):
        contexts.append(context)
        rms_norm._TRITON_Q_RMS_KERNEL.register_warmup(worker.vllm_config)
        return 1

    worker.model_runner.kv_cache_config = kv_cache_config
    worker.model_runner.block_tables = block_tables
    worker.model_runner.input_buffers = input_buffers
    worker.model_runner.model_state = SimpleNamespace(register_post_kv_warmup=register_post_kv_warmup)
    registry.warmup = MagicMock(
        side_effect=lambda: rms_norm._TRITON_Q_RMS_KERNEL in registry._registrations or pytest.fail()
    )

    with (
        patch.object(kw, "HAS_TRITON", has_triton),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
    ):
        kw.kernel_warmup(worker)

    # Generic model-state hook runs whenever enable_jit_warmup is True, even
    # when Triton is unavailable (non-Triton backends gate themselves).
    assert len(contexts) == int(enabled)
    assert registry.warmup.call_count == int(has_triton and enabled)
    if enabled:
        assert contexts[0] == PostKVWarmupContext(
            kv_cache_config=kv_cache_config,
            block_tables=block_tables,
            input_buffers=input_buffers,
        )


def test_v2_initialize_kv_cache_upstream_holds_registry_window():
    """Builder construction inside upstream initialize_kv_cache registers
    into the registry; a runner without one (tests, partial mocks) still
    works."""
    # The v2 runner's base is the MRv2 GPUModelRunner, a different class
    # from the v1-path vllm.v1.worker.gpu_model_runner.GPUModelRunner.
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as V2BaseRunner

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as V2Runner

    config = make_mock_vllm_config()
    registry = make_registry(config)
    runner = V2Runner.__new__(V2Runner)
    runner.jit_warmup_registry = registry

    with patch.object(V2BaseRunner, "initialize_kv_cache") as super_init:
        # init_attn_backend constructs the DSA builder, which registers here.
        super_init.side_effect = lambda *a, **k: rms_norm._TRITON_Q_RMS_KERNEL.register_warmup(config)
        runner._initialize_kv_cache_upstream(MagicMock(), None)
    super_init.assert_called_once()
    assert len(registry) == 1

    bare = V2Runner.__new__(V2Runner)  # no jit_warmup_registry attribute
    with patch.object(V2BaseRunner, "initialize_kv_cache") as super_init:
        bare._initialize_kv_cache_upstream(MagicMock(), None)
    super_init.assert_called_once()


@pytest.fixture(autouse=True)
def dcp_kernel_signatures(monkeypatch):
    # The no-Triton shim returns plain functions; emulate only JIT signature metadata.
    for owner in dcp_warmup._DCP_KERNELS:
        if not hasattr(owner.kernel, "arg_names"):
            monkeypatch.setattr(
                owner.kernel, "arg_names", list(inspect.signature(owner.kernel).parameters), raising=False
            )


def _register_dcp_warmup(**kwargs):
    registry = make_registry()
    with (
        registry.activate(),
        patch.object(dcp_warmup, "init_device_properties_triton"),
        patch.object(dcp_warmup, "get_vectorcore_num", return_value=24),
    ):
        dcp_warmup.register_dcp_warmup(**kwargs)
    return registry


def _dcp_warmup_keys(registry):
    return {
        owner: {key for args, kwargs in registrations for key in owner.get_warmup_keys(*args, **kwargs)}
        for owner, registrations in registry._registrations.items()
    }


@pytest.mark.parametrize(
    "device_type,dtype,route,expected_mode",
    [
        (AscendDeviceType.A3, torch.bfloat16, "head_scatter", 0),
        (AscendDeviceType.A5, torch.bfloat16, "head_scatter", 1),
        (AscendDeviceType.A5, torch.float16, "", None),
        (AscendDeviceType.A3, torch.bfloat16, "rank_tiled_static", None),
        (AscendDeviceType.A5, torch.bfloat16, "rank_tiled", None),
    ],
)
@pytest.mark.parametrize("tokens", [1, 33])
def test_runtime_combine_matches_registered_warmup(device_type, dtype, route, expected_mode, tokens, monkeypatch):
    monkeypatch.setattr(dcp_a2a, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(dcp_a2a, "get_ascend_device_type", lambda: device_type)
    monkeypatch.setattr(dcp_a2a, "is_950", lambda: device_type == AscendDeviceType.A5)
    monkeypatch.setattr(dcp_a2a, "_A3_STATIC_SIGNATURES", frozenset())
    monkeypatch.setattr(dcp_a2a, "_UNWARMED_LOGGED", set())
    heads, dim, scatter_size, pcp_size = 12, 512, 4, 2
    ranks = scatter_size * pcp_size
    registry = _register_dcp_warmup(
        dtype=dtype,
        local_heads=heads,
        head_dim=dim,
        scatter_size=scatter_size,
        pcp_size=pcp_size,
        max_tokens=33,
        from_stats=False,
        mla=True,
        decode_buckets=[tokens],
    )
    recv = dcp_warmup._Tensor(dtype, shape=(ranks, heads, tokens, dim + 4))
    output = dcp_warmup._Tensor(dtype, shape=(tokens, heads, dim))
    local, lse = (
        dcp_warmup._output_and_lse(dtype, tokens, heads, dim, "token_major")
        if route.startswith("rank_tiled")
        else (None, None)
    )
    launch = MagicMock()
    dcp_a2a._launch_fused_dcp_lse_combine(recv, output, dim, 1, False, local, lse, 24, launch)
    launch.assert_called_once()
    kernel, grid, *args = launch.call_args.args
    suffix = f"_{route}" if route else ""
    assert kernel is getattr(dcp_a2a, f"_fused_dcp_lse_combine{suffix}_kernel")
    assert launch.call_args.kwargs.get("MODE") == expected_mode
    registered = _dcp_warmup_keys(registry)
    owner = next(owner for owner in registered if owner.kernel is kernel)
    assert owner.key_from_launch(*args, **launch.call_args.kwargs) in registered[owner]


@pytest.mark.parametrize(
    "dtype,local_heads,head_dim,scatter_size,pcp_size,from_stats,mla,max_tokens",
    [
        (torch.bfloat16, 8, 512, 8, 1, True, False, 4097),
        (torch.bfloat16, 12, 512, 8, 1, True, False, 257),
        (torch.bfloat16, 8, 256, 4, 2, True, False, 257),
        (torch.float16, 8, 256, 4, 1, True, False, 257),
        (torch.float32, 8, 256, 4, 1, False, True, 257),
        (torch.bfloat16, 8, 512, 8, 1, False, True, 4097),
        (torch.bfloat16, 128, 512, 2, 1, True, False, 33),
        (torch.bfloat16, 1, 2, 2, 1, False, False, 33),
    ],
)
def test_finite_warmup_covers_every_token_count(
    dtype, local_heads, head_dim, scatter_size, pcp_size, from_stats, mla, max_tokens
):
    # Exhaustive token enumeration belongs in the test, never startup. This
    # exercises non-capture sizes, threshold neighbours, scalar residues,
    # native T1, full/tiled pack, all stats tiles and MLA's local contribution.
    registry = _register_dcp_warmup(
        dtype=dtype,
        local_heads=local_heads,
        head_dim=head_dim,
        scatter_size=scatter_size,
        pcp_size=pcp_size,
        max_tokens=max_tokens,
        from_stats=from_stats,
        mla=mla,
    )
    registered = _dcp_warmup_keys(registry)
    owners = {owner.kernel: owner for owner in dcp_warmup._DCP_KERNELS}
    exhaustive = defaultdict(set)

    def record(kernel, grid, *args, **kwargs):
        owner = owners[kernel]
        key = owner.key_from_launch(*args, **kwargs)
        assert key in registered[owner]
        exhaustive[owner].add(key)

    layouts = ("token_major", "head_major_lse", "head_major") if mla else ("token_major",)
    for tokens in range(1, max_tokens + 1):
        for layout in layouts:
            dcp_warmup._record_dcp_layout(
                dtype, tokens, local_heads, head_dim, scatter_size, pcp_size, from_stats, mla, layout, 24, record
            )
    assert dict(exhaustive) == registered


def test_registration_is_scoped_deduplicated_and_allocates_nothing():
    kwargs = dict(
        dtype=torch.bfloat16,
        local_heads=8,
        head_dim=512,
        scatter_size=8,
        pcp_size=1,
        max_tokens=4097,
        from_stats=False,
        mla=True,
    )
    registry = make_registry()
    with (
        patch.object(dcp_warmup, "init_device_properties_triton"),
        patch.object(dcp_warmup, "get_vectorcore_num", return_value=24),
        patch.object(torch, "empty", side_effect=AssertionError("warmup must not allocate payloads")),
        patch.object(torch.distributed, "all_to_all_single", side_effect=AssertionError("warmup must not communicate")),
    ):
        dcp_warmup.register_dcp_warmup(**kwargs)
        assert len(registry) == 0
        with registry.activate():
            dcp_warmup.register_dcp_warmup(**kwargs)
            dcp_warmup.register_dcp_warmup(**kwargs)
    expected = {owner.kernel for owner in dcp_warmup._DCP_KERNELS} - {
        dcp_a2a._fused_dcp_lse_combine_kernel,
        dcp_a2a._fused_dcp_lse_combine_rank_tiled_kernel,
        dcp_a2a._fused_dcp_lse_combine_rank_tiled_static_kernel,
    }
    assert {owner.kernel for owner in registry._registrations} == expected
    assert all(len(registrations) == 1 for registrations in registry._registrations.values())
    for original, keys in _dcp_warmup_keys(registry).items():
        kernel = MagicMock()
        kernel.arg_names = original.kernel.arg_names
        owner = DcpJitKernel(kernel, original.dynamic_scalars)
        with patch.object(torch, "empty", side_effect=AssertionError("compile must remain metadata-only")):
            for key in keys:
                owner.compile(key)
        assert kernel.warmup.call_count == len(keys)
        kernel.__getitem__.assert_not_called()
        assert all(call.kwargs["grid"] == (1,) for call in kernel.warmup.call_args_list)


def test_merge_rank_stride_is_runtime_and_offset_alignment_is_covered():
    registry = _register_dcp_warmup(
        dtype=torch.bfloat16,
        local_heads=1,
        head_dim=2,
        scatter_size=2,
        pcp_size=1,
        max_tokens=33,
        from_stats=True,
    )
    owner = next(owner for owner in registry._registrations if owner.kernel is dcp_warmup._fused_merge_kernel)
    inputs = [dict(key.inputs) for key in _dcp_warmup_keys(registry)[owner]]
    assert {case["lse_ptr"].aligned for case in inputs} == {False, True}
    assert {case["lse_stride_rank"] for case in inputs} == {2}
    assert {case["NATIVE_LAYOUT"] for case in inputs} == {False, True}
    # The no-Triton shim drops JIT metadata; inspect the actual declaration.
    kernel = dcp_warmup._fused_merge_kernel
    source = ast.parse(inspect.getsource(getattr(kernel, "fn", kernel)))
    function = source.body[0]
    assert isinstance(function, ast.FunctionDef)
    jit = function.decorator_list[0]
    assert isinstance(jit, ast.Call)
    do_not_specialize = next(ast.literal_eval(kw.value) for kw in jit.keywords if kw.arg == "do_not_specialize")
    assert "lse_stride_rank" in do_not_specialize


@pytest.mark.parametrize("a3", [False, True])
def test_dcp_target_and_draft_owners_register_before_compilation(a3):
    from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl
    from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl

    worker, registry = _make_worker()
    target = object.__new__(AscendSFADCPImpl)
    draft = object.__new__(AscendMlaDCPImpl)
    for impl, dtype in ((target, torch.bfloat16), (draft, torch.float16)):
        impl.vllm_config = make_mock_vllm_config(dtype=dtype)
        impl.dcp_size = 8
        impl.pcp_group = SimpleNamespace(world_size=2)
        impl.tp_group = SimpleNamespace(world_size=4)
        impl.local_num_heads = impl.num_heads = 12
        impl.kv_lora_rank = 512
    target.enable_sparse_sfa_turboquant = False
    draft.use_a3_mla_sink = a3
    worker.vllm_config.compilation_config.static_forward_context = {
        "target": SimpleNamespace(impl=target),
        "same_target_layout": SimpleNamespace(impl=target),
        "draft": SimpleNamespace(impl=draft),
        "other": SimpleNamespace(impl=object()),
    }
    registered = []

    def register(**kwargs):
        registered.append(kwargs)
        dcp_warmup._DCP_KERNELS[0].register_warmup(())

    registry.warmup = MagicMock(side_effect=lambda: len(registered) == 2 or pytest.fail())
    with (
        patch.object(kw, "HAS_TRITON", True),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
        patch.object(dcp_warmup, "register_dcp_warmup", side_effect=register),
    ):
        kw.kernel_warmup(worker)
    assert len(registered) == 2
    registry.warmup.assert_called_once()
    assert [(case["dtype"], case["mla"], case["from_stats"]) for case in registered] == [
        (torch.bfloat16, False, True),
        (torch.float16, True, False),
    ]
    assert all(case["scatter_size"] == 4 and case["pcp_size"] == 2 for case in registered)
    assert [case["masked_output"] for case in registered] == [False, a3]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for GDN model registration and shared warmup/runtime launches."""

import importlib
import inspect
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.v1.kv_cache_interface import MambaSpec

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.attention import gdn
from vllm_ascend.attention import gdn_attn_builder as builders
from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMMetadataBuilder
from vllm_ascend.ops import head_parallel
from vllm_ascend.ops.triton.fla import fused_gdn_prepare as ops
from vllm_ascend.ops.triton.qwen4_exp import fused_gdn_prepare as packed_ops
from vllm_ascend.ops.triton.qwen4_exp import gdn_layer_norm_scatter as norm_ops

kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")


def layer(tp=2, maximum=4096, dtype=torch.bfloat16, ba_dtype=None):
    config = make_mock_vllm_config(dtype=dtype, max_num_batched_tokens=maximum)
    config.model_config.max_model_len = 32768
    config.model_config.get_num_attention_heads = lambda _: 32 // tp
    config.cache_config = SimpleNamespace(enable_prefix_caching=False, mamba_cache_mode="none", use_replayssm=False)
    config.num_hash_lookahead_tokens = 0
    config.num_speculative_tokens = 0
    config.num_spec_tokens_for_verification = 0
    config.additional_config = None
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.compilation_config.max_cudagraph_capture_size = None
    return Mock(
        spec=QwenGatedDeltaNetAttention,
        vllm_config=config,
        key_dim=2048,
        value_dim=4096,
        num_v_heads=32,
        head_v_dim=128,
        tp_size=tp,
        gqa_interleaved_layout=False,
        in_proj_ba=SimpleNamespace(params_dtype=ba_dtype or dtype),
        out_proj=SimpleNamespace(),
        get_kv_cache_checkpoint_alignment=Mock(return_value=None),
    )


def descriptor(tp=2, maximum=4096, dtype=torch.bfloat16, ba_dtype=None):
    return ops.GdnPrepareWarmupDescriptor(
        width=8192 // tp,
        heads=32 // tp,
        dim=128,
        dtype=dtype,
        ba_dtype=ba_dtype or dtype,
        max_tokens=maximum,
    )


def worker_for_layers(*layers):
    config = layers[0].vllm_config
    config.compilation_config.static_forward_context = {str(i): model for i, model in enumerate(layers)}
    registry = make_registry(config)
    return SimpleNamespace(vllm_config=config, model_runner=SimpleNamespace(jit_warmup_registry=registry)), registry


def build_metadata(config, names, builder_cls=builders.AscendGDNAttentionMetadataBuilder):
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,))
    return builder_cls(spec, names, config, torch.device("cpu"))


def registered_descriptor(model):
    """Observe the descriptor passed by the real metadata builder."""
    worker, registry = worker_for_layers(model)
    with patch.object(ops, "register_gdn_prepare_warmup") as register, registry.activate():
        build_metadata(worker.vllm_config, ["0"])
    if not register.called:
        return None
    register.assert_called_once()
    return register.call_args.args[0]


@pytest.fixture(autouse=True)
def standard_hardware(monkeypatch):
    monkeypatch.setattr(builders, "get_current_hardware_profile", lambda: Mock(supports=lambda _: True))


@pytest.mark.parametrize("tp", [1, 2, 8])
def test_model_descriptor_carries_tp_local_projection_metadata(tp):
    model = layer(tp=tp, dtype=torch.float16, ba_dtype=torch.float32)
    describe = registered_descriptor
    assert describe(model) == descriptor(tp=tp, dtype=torch.float16, ba_dtype=torch.float32)


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_keys_cover_runtime_thresholds_without_duplicate_tiles(tp, dtype):
    owner = ops.GdnPrepareKernel()
    keys = owner.get_warmup_keys(descriptor(tp=tp, maximum=32768, dtype=dtype, ba_dtype=torch.float32))
    warmed = {ops._prepare_config(k.tokens, k.width, k.heads * k.dim, k.dtype) for k in keys}
    assert len(keys) == len(warmed)
    assert all(k.ba_dtype == torch.float32 for k in keys)
    for tokens in (1, 15, 16, 17, 1023, 1024, 1025, 8191, 8192, 8193, 32768):
        assert ops._prepare_config(tokens, 8192 // tp, 4096 // tp, dtype) in warmed


def test_scheduler_capture_and_pcp_bounds_limit_keys():
    owner = ops.GdnPrepareKernel()
    model = layer(tp=4, maximum=15)
    describe = registered_descriptor
    initial = describe(model)
    assert initial is not None
    assert [k.tokens for k in owner.get_warmup_keys(initial)] == [1]
    model.vllm_config.compilation_config.cudagraph_capture_sizes = [16, 4096]
    captured = describe(model)
    assert captured is not None
    assert [k.tokens for k in owner.get_warmup_keys(captured)] == [1, 16]
    model.out_proj.pcp_group = SimpleNamespace(world_size=2)
    gathered = describe(model)
    assert gathered is not None
    assert [k.tokens for k in owner.get_warmup_keys(gathered)] == [1, 16, 8192]


@pytest.mark.parametrize("case", ["separate", "interleaved", "replicated", "heads", "dtype"])
def test_unsupported_model_paths_have_no_keys(case):
    model = layer()
    if case == "separate":
        model.in_proj_qkv = object()
    elif case == "interleaved":
        model.gqa_interleaved_layout = True
    elif case == "replicated":
        model.disable_tp_for_ba_proj = True
    elif case == "heads":
        model.num_v_heads = 4096
    else:
        model.vllm_config.model_config.dtype = torch.int8
    descriptor = registered_descriptor(model)
    if case in ("separate", "interleaved", "replicated"):
        assert descriptor is None
    else:
        assert descriptor is not None
        assert ops.GdnPrepareKernel().get_warmup_keys(descriptor) == []


@pytest.mark.parametrize("enabled", [False, True])
def test_builder_registration_collects_target_and_draft_before_compilation(enabled, monkeypatch):
    target = layer()
    duplicate = layer()
    draft = layer(tp=8, dtype=torch.float16, ba_dtype=torch.float32)
    worker, registry = worker_for_layers(target, duplicate, draft)
    context = target.vllm_config.compilation_config.static_forward_context
    draft.vllm_config.compilation_config.static_forward_context = context
    target.vllm_config.kernel_config.enable_jit_warmup = enabled
    target.vllm_config.compilation_config.static_forward_context["unrelated"] = SimpleNamespace()
    owner = ops.GdnPrepareKernel()
    monkeypatch.setattr(ops, "_GDN_PREPARE_KERNEL", owner)
    monkeypatch.setattr(kw, "HAS_TRITON", True)
    monkeypatch.setattr(kw, "_register_dcp_warmup", Mock())
    monkeypatch.setattr(kw, "_register_dspark_swa_indices_warmup", Mock(return_value=0))

    def compile_registered():
        assert registry._registrations[owner] == [
            ((descriptor(),), {}),
            ((descriptor(tp=8, dtype=torch.float16, ba_dtype=torch.float32),), {}),
        ]

    registry.warmup = Mock(side_effect=compile_registered)
    assert len(registry) == 0
    with registry.activate():
        build_metadata(target.vllm_config, ["0", "1", "unrelated"])
        # Draft builders receive the draft config but the same active registry.
        build_metadata(draft.vllm_config, ["2"])
    assert len(registry) == 2
    registry.warmup.assert_not_called()
    kw.kernel_warmup(worker)
    assert registry.warmup.call_count == int(enabled)
    assert len(registry) == 2


def test_builder_registration_skips_hardware_without_standard_worker_patches(monkeypatch):
    worker, registry = worker_for_layers(layer())
    monkeypatch.setattr(builders, "get_current_hardware_profile", lambda: Mock(supports=lambda _: False))
    with registry.activate():
        build_metadata(worker.vllm_config, ["0"])
    assert len(registry) == 0


def test_runner_cache_window_collects_target_and_draft_builders(monkeypatch):
    from vllm_ascend.worker.v2.model_runner import GPUModelRunner, NPUModelRunner

    target, draft = layer(), layer(tp=8, dtype=torch.float16)
    worker, registry = worker_for_layers(target, draft)
    draft.vllm_config.compilation_config.static_forward_context = (
        worker.vllm_config.compilation_config.static_forward_context
    )
    owner = ops.GdnPrepareKernel()
    monkeypatch.setattr(ops, "_GDN_PREPARE_KERNEL", owner)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.jit_warmup_registry = registry
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
    runner.device = torch.device("cpu")

    def initialize_cache(self, kv_cache_config, kv_cache_allocation_context):
        # Both init_attn_backend and draft set_attn execute inside this call.
        build_metadata(target.vllm_config, ["0"])
        build_metadata(draft.vllm_config, ["1"])

    monkeypatch.setattr(GPUModelRunner, "initialize_kv_cache", initialize_cache)
    runner._initialize_kv_cache_upstream(Mock(), None)
    assert registry._registrations[owner] == [
        ((descriptor(),), {}),
        ((descriptor(tp=8, dtype=torch.float16),), {}),
    ]
    # The runner closes its window; later unrelated registrations are ignored.
    ops.register_gdn_prepare_warmup(descriptor(tp=16))
    assert len(registry) == 2


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize(
    "builder_cls",
    [
        builders.AscendGDNAttentionMetadataBuilder,
        builders.AscendGDNHostMetadataBuilder,
        AscendGDNRecoverSSMMetadataBuilder,
    ],
)
def test_builder_registers_only_selected_layers_in_active_window(active, builder_cls, monkeypatch):
    selected, unselected = layer(), layer(tp=8)
    unsupported = layer()
    unsupported.gqa_interleaved_layout = True
    worker, registry = worker_for_layers(selected, unselected, unsupported)
    owner = ops.GdnPrepareKernel()
    monkeypatch.setattr(ops, "_GDN_PREPARE_KERNEL", owner)
    with registry.activate() if active else nullcontext():
        build_metadata(worker.vllm_config, ["0", "2"], builder_cls)
    if active:
        assert registry._registrations[owner] == [((descriptor(),), {})]
    else:
        assert len(registry) == 0


@pytest.mark.parametrize("tp", [2, 8])
@pytest.mark.parametrize("plain_kernel", [False, True])
def test_compile_metadata_matches_runtime_launches(tp, plain_kernel, monkeypatch):
    if plain_kernel:
        source_kernel = ops.fused_gdn_prepare_kernel
        monkeypatch.setattr(ops, "fused_gdn_prepare_kernel", getattr(source_kernel, "fn", source_kernel))
    owner = ops.GdnPrepareKernel()
    keys = owner.get_warmup_keys(descriptor(tp=tp, maximum=32768))
    assert_compile_metadata_matches_runtime_launches(owner, keys)


def assert_compile_metadata_matches_runtime_launches(owner, keys, tokens_to_check=(1, 4, 16, 17, 1024, 8192, 8193)):
    kernel = Mock()
    # CPU-only environments can leave @triton.jit as a plain Python function.
    source_kernel = ops.fused_gdn_prepare_kernel
    kernel.arg_names = list(inspect.signature(getattr(source_kernel, "fn", source_kernel)).parameters)
    kernel.__getitem__ = Mock(return_value=Mock())
    owner.kernel = kernel
    with patch.object(torch, "empty", side_effect=AssertionError("warmup must not allocate payloads")):
        for key in keys:
            inputs = owner.warmup_inputs(key)
            assert isinstance(inputs["mixed_qkvz"], TritonWarmupTensor)
            owner.compile(key)
    kernel.__getitem__.assert_not_called()
    assert kernel.warmup.call_count == len(keys)
    compile_fields = (
        "QKVZ_ROW_STRIDE",
        "BA_ROW_STRIDE",
        "QKV_WIDTH",
        "BA_WIDTH",
        "CORE_WIDTH",
        "BLOCK_ROWS",
        "BLOCK_COLS",
        "BLOCK_CORE",
        "BLOCK_HEADS",
    )

    def bound(call):
        return dict(zip(kernel.arg_names, call.args)) | call.kwargs

    warmed = {tuple(bound(c)[n] for n in compile_fields) for c in kernel.warmup.call_args_list}
    for tokens in tokens_to_check:
        inputs = owner.warmup_inputs(keys[0])
        inputs["num_tokens"] = tokens
        owner(**inputs)
        launch = bound(kernel.__getitem__.return_value.call_args)
        assert tuple(launch[n] for n in compile_fields) in warmed
        assert launch["num_tokens"] == tokens


@pytest.mark.parametrize(
    "tp,pcp,restore", [(1, 1, False), (2, 1, False), (1, 2, True), (1, 4, True), (2, 2, False), (2, 4, False)]
)
def test_builder_registers_packed_prepare_for_opted_in_layer(tp, pcp, restore, monkeypatch):
    model = layer(tp=tp)
    model.use_packed_gdn = True
    model.norm = SimpleNamespace(weight=torch.ones(128), activation="sigmoid", eps=1e-5)
    model.vllm_config.parallel_config.tensor_parallel_size = tp
    model.vllm_config.parallel_config.prefill_context_parallel_size = pcp
    model.vllm_config.compilation_config.cudagraph_capture_sizes = [8192]
    worker, registry = worker_for_layers(model)
    builder_cls = builders.AscendGDNAttentionMetadataBuilder
    if pcp > 1:
        # Qwen4Exp opts into packed GDN before sharding, then registers at KV-cache initialization.
        with registry.activate():
            _shard_packed_gdn(model, monkeypatch)
        assert len(registry) == 0
        builder_cls = builders.AscendGDNPCPHostMetadataBuilder if tp == 1 else builders.AscendGDNPCPMetadataBuilder
    with registry.activate():
        build_metadata(worker.vllm_config, ["0"], builder_cls)
    expected = descriptor(tp=tp * pcp, maximum=8192 * pcp)
    assert len(registry) == (2 if restore else 1)
    assert registry._registrations[packed_ops._PACKED_GDN_PREPARE_KERNEL] == [((expected,), {"pcp": restore})]
    assert ops._GDN_PREPARE_KERNEL not in registry._registrations
    if restore:
        assert registry._registrations[norm_ops.GDN_NORM_SCATTER_KERNEL] == [
            ((expected,), dict(max_logical_rows=8192, weight_dtype=torch.float32, activation="sigmoid", eps=1e-5))
        ]
    else:
        assert norm_ops.GDN_NORM_SCATTER_KERNEL not in registry._registrations


@pytest.mark.parametrize("max_tokens", [31, 32, 3584])
@pytest.mark.parametrize("pcp", [False, True])
def test_packed_prepare_warmup_uses_runtime_kernel(monkeypatch, max_tokens, pcp):
    owner = packed_ops.PackedGdnPrepareKernel()
    kernel = Mock()
    kernel.__getitem__ = Mock(return_value=Mock())
    monkeypatch.setattr(owner, "kernel", kernel)
    monkeypatch.setattr(packed_ops, "_PACKED_GDN_PREPARE_KERNEL", owner)
    monkeypatch.setattr(packed_ops, "init_device_properties_triton", Mock())
    monkeypatch.setattr(packed_ops, "get_vectorcore_num", lambda: 48)
    keys = owner.get_warmup_keys(
        ops.GdnPrepareWarmupDescriptor(5120, 24, 128, torch.bfloat16, torch.float32, max_tokens),
        pcp=pcp,
    )
    assert [key.use_restore_idx for key in keys] == ([False, True] if pcp else [False])
    with patch.object(torch, "empty", side_effect=AssertionError("warmup must not allocate payloads")):
        for key in keys:
            owner.compile(key)
    assert kernel.warmup.call_count == len(keys)
    for key, call in zip(keys, kernel.warmup.call_args_list):
        assert call.kwargs["grid"] == (5,)
        assert call.args[7:] == (1, 5, 8192, 48, 5120, 24, 3072, 5, 8, 1024)
        restore_idx = call.args[6]
        if key.use_restore_idx:
            assert isinstance(restore_idx, TritonWarmupTensor)
            assert restore_idx.dtype == torch.int64 and restore_idx.shape == (1,)
        else:
            assert restore_idx is None

        indices = torch.empty(max_tokens, dtype=torch.int64, device="meta") if key.use_restore_idx else None
        packed_ops.fused_gdn_prepare(
            torch.empty((max_tokens, 8192), dtype=key.dtype, device="meta"),
            torch.empty((max_tokens, 48), dtype=key.ba_dtype, device="meta"),
            key.width,
            key.heads,
            key.dim,
            restore_idx=indices,
        )
        launch = kernel.__getitem__.return_value.call_args
        assert launch.args[6] is indices and launch.args[7] == max_tokens
        assert launch.args[9:] == call.args[9:]


@pytest.mark.parametrize(
    "heads,logical_limit,scatter_limit,logical_rows,scatter_rows",
    [
        (16, 255, 510, [1], [1]),
        (16, 256, 512, [1], [1, 512]),
        (16, 512, 1024, [1, 512], [1, 512]),
        (24, 512, 1024, [1], [1, 512]),  # Only grouped scatter changes tile.
        (32, 512, 1024, [1], [1]),  # The tile budget limits both layouts to one row.
    ],
)
def test_packed_norm_warmup_deduplicates_tiles(heads, logical_limit, scatter_limit, logical_rows, scatter_rows):
    desc = ops.GdnPrepareWarmupDescriptor(4096, heads, 128, torch.bfloat16, torch.bfloat16, scatter_limit)
    keys = norm_ops.GDN_NORM_SCATTER_KERNEL.get_warmup_keys(
        desc, max_logical_rows=logical_limit, weight_dtype=torch.float32, activation="silu", eps=1e-6
    )
    assert [k.rows for k in keys if not k.scatter] == logical_rows
    assert [k.rows for k in keys if k.scatter] == scatter_rows
    assert all(k.activation == 0 for k in keys)


def test_packed_norm_warmup_matches_runtime(monkeypatch):
    owner = norm_ops.GdnNormScatterKernel()
    kernel = Mock()
    kernel.__getitem__ = Mock(return_value=Mock())
    monkeypatch.setattr(owner, "kernel", kernel)
    monkeypatch.setattr(norm_ops, "GDN_NORM_SCATTER_KERNEL", owner)
    monkeypatch.setattr(norm_ops, "init_device_properties_triton", Mock())
    monkeypatch.setattr(norm_ops, "get_vectorcore_num", lambda: 48)
    keys = owner.get_warmup_keys(
        descriptor(), max_logical_rows=2048, weight_dtype=torch.float32, activation="sigmoid", eps=1e-5
    )
    with patch.object(torch, "empty", side_effect=AssertionError("warmup must not allocate payloads")):
        for key in keys:
            owner.compile(key)
    kernel.__getitem__.assert_not_called()
    assert kernel.warmup.call_count == 4

    def signature(call):
        pointers = tuple(t.dtype if t is not None else None for t in call.args[:7])
        return pointers, call.args[8:], {k: v for k, v in call.kwargs.items() if k != "grid"}

    warmed = [signature(call) for call in kernel.warmup.call_args_list]
    weight = torch.ones(128, dtype=torch.float32, device="meta")
    for rows in (508, 511, 512, 513, 516):
        for scatter in (False, True):
            # Padded scatter crosses the boundary even when fewer than 512 rows are live.
            live = rows - 1 if scatter else rows
            x = torch.empty((live, 16, 128), dtype=torch.bfloat16, device="meta")
            packed = torch.empty((rows, 6144), dtype=x.dtype, device=x.device)
            z = packed[:, 4096:].view(rows, 16, 128)
            restore = torch.empty(live, dtype=torch.int64, device=x.device)
            indices = torch.empty(rows, dtype=torch.int64, device=x.device) if scatter else None
            mask = torch.empty(rows, dtype=torch.bool, device=x.device) if scatter else None
            norm_ops.gdn_layer_norm_scatter_npu(
                x, z, weight, 1e-5, indices, mask, activation="sigmoid", restore_idx=restore
            )
            launch = kernel.__getitem__.return_value.call_args
            assert launch.args[7] == rows
            assert launch.kwargs["ACTIVATION"] == 1
            assert launch.kwargs["BLOCK_T"] == (2 if rows >= 512 else 1)
            assert launch.kwargs["DENSE_SCATTER"] == (scatter and rows >= 512)
            assert warmed.count(signature(launch)) == 1


def _shard_packed_gdn(model, monkeypatch):
    parallel = model.vllm_config.parallel_config
    tp, pcp = parallel.tensor_parallel_size, parallel.prefill_context_parallel_size
    tp_rank, pcp_rank, head_rank = (0, 1, 1) if tp == 1 else (1, 0, pcp)
    model.prefix = "model.layers.0.linear_attn"
    model.hidden_size = 128
    model.conv_kernel_size = 4
    model.quant_config = None
    model.dt_bias = torch.zeros(32)
    model.A_log = torch.zeros(32)
    model.out_proj.reduce_results = True

    tp_group = SimpleNamespace(world_size=tp, rank_in_group=tp_rank)
    pcp_group = SimpleNamespace(world_size=pcp, rank_in_group=pcp_rank)
    combined_group = SimpleNamespace(world_size=tp * pcp) if tp > 1 else None

    def projection(*args, **kwargs):
        return SimpleNamespace(
            weight=SimpleNamespace(data=torch.empty(1, 1)),
            params_dtype=torch.bfloat16,
            pcp_group=pcp_group,
            head_parallel_group=kwargs.get("head_parallel_group"),
        )

    monkeypatch.setattr(gdn, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: pcp_group)
    for name in ("HeadParallelColumnLinear", "HeadParallelMergedColumnLinear", "HeadParallelRowLinear"):
        monkeypatch.setattr(head_parallel, name, projection)
    monkeypatch.setattr(gdn, "initialize_packed_conv_weight", Mock())
    monkeypatch.setattr("vllm_ascend.ops.recurrent_pcp.get_pcp_group", lambda: pcp_group)
    gdn.shard_gdn_heads_over_pcp(model, parallel, head_parallel_group=combined_group)
    assert model.out_proj.head_parallel_group is (pcp_group if tp == 1 else combined_group)
    assert model.tp_size == tp * pcp
    assert model.tp_rank == head_rank
    checkpoint = torch.arange(model.num_v_heads, dtype=torch.float32)
    for param, weight in ((model.dt_bias, checkpoint), (model.A_log, checkpoint[:, None])):
        param.weight_loader(param, weight)
        torch.testing.assert_close(param, checkpoint.chunk(tp * pcp)[head_rank])

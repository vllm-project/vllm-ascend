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
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.ops import head_parallel
from vllm_ascend.ops.triton.fla import fused_gdn_prepare as ops
from vllm_ascend.ops.triton.qwen4_exp import fused_gdn_prepare as packed_ops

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
    assert registered_descriptor(model) == descriptor(tp=tp, dtype=torch.float16, ba_dtype=torch.float32)
    assert registered_descriptor(model).allow_wide_tile is False
    model.use_dense_decode = True
    assert registered_descriptor(model).allow_wide_tile is True


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_keys_cover_runtime_thresholds_without_duplicate_tiles(tp, dtype):
    owner = ops.GdnPrepareKernel()
    keys = owner.get_warmup_keys(descriptor(tp=tp, maximum=32768, dtype=dtype, ba_dtype=torch.float32))
    warmed = {ops._prepare_config(k.tokens, k.width, k.heads * k.dim, k.dtype, k.allow_wide_tile) for k in keys}
    assert len(keys) == len(warmed)
    assert all(k.ba_dtype == torch.float32 for k in keys)
    for tokens in (1, 15, 16, 17, 1023, 1024, 1025, 8191, 8192, 8193, 32768):
        assert ops._prepare_config(tokens, 8192 // tp, 4096 // tp, dtype) in warmed


@pytest.mark.parametrize(
    "supported,expected_tiles",
    [
        (True, {(1, 1024), (16, 1024)}),
        (False, {(1, 1024)}),
    ],
)
def test_wide_projection_warmup_keys_respect_hardware_capability(monkeypatch, supported, expected_tiles):
    profile = SimpleNamespace(supports=lambda c: supported and c is HardwareCapability.GDN_PREPARE_WIDE_TILE)
    monkeypatch.setattr(ops, "get_current_hardware_profile", lambda: profile)
    owner = ops.GdnPrepareKernel()
    wide = ops.GdnPrepareWarmupDescriptor(
        allow_wide_tile=True,
        width=10240,
        heads=48,
        dim=128,
        dtype=torch.bfloat16,
        ba_dtype=torch.bfloat16,
        max_tokens=32768,
    )
    keys = owner.get_warmup_keys(wide)
    warmed = {ops._prepare_config(k.tokens, k.width, k.heads * k.dim, k.dtype, k.allow_wide_tile) for k in keys}
    assert warmed == expected_tiles
    for tokens in (1, 15, 16, 17, 1024, 8193):
        assert ops._prepare_config(tokens, 10240, 48 * 128, torch.bfloat16, allow_wide_tile=True) in warmed
    assert_compile_metadata_matches_runtime_launches(owner, keys, (1, 15, 16, 17, 1024, 8193))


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


def test_builder_registers_packed_prepare_for_opted_in_layer():
    model = layer()
    model.use_packed_gdn = True
    worker, registry = worker_for_layers(model)
    with (
        patch.object(ops, "register_gdn_prepare_warmup") as shared_register,
        patch.object(packed_ops, "register_packed_gdn_prepare_warmup") as packed_register,
        registry.activate(),
    ):
        build_metadata(worker.vllm_config, ["0"])
    packed_register.assert_called_once_with(descriptor())
    shared_register.assert_not_called()


@pytest.mark.parametrize("max_tokens", [31, 32, 3584])
def test_packed_prepare_warmup_uses_runtime_kernel(monkeypatch, max_tokens):
    owner = packed_ops.PackedGdnPrepareKernel()
    kernel = Mock()
    monkeypatch.setattr(owner, "kernel", kernel)
    monkeypatch.setattr(packed_ops, "init_device_properties_triton", Mock())
    monkeypatch.setattr(packed_ops, "get_vectorcore_num", lambda: 48)
    keys = owner.get_warmup_keys(
        ops.GdnPrepareWarmupDescriptor(5120, 24, 128, torch.bfloat16, torch.float32, max_tokens)
    )
    assert len(keys) == 1
    with patch.object(torch, "empty", side_effect=AssertionError("warmup must not allocate payloads")):
        for key in keys:
            owner.compile(key)
    kernel.warmup.assert_called_once()
    assert kernel.warmup.call_args.kwargs["grid"] == (5,)
    assert kernel.warmup.call_args.args[6:] == (1, 5, 8192, 48, 5120, 24, 3072, 5, 8, 1024)


@pytest.mark.parametrize(
    "tp,pcp,tp_rank,pcp_rank,head_rank,model_type",
    [(1, 2, 0, 1, 1, "qwen4_exp"), (2, 4, 1, 0, 4, "qwen4_exp_text")],
)
def test_qwen4_pcp_registers_final_layout_and_matches_runtime_launches(
    tp, pcp, tp_rank, pcp_rank, head_rank, model_type, monkeypatch
):
    model = layer(tp=tp, maximum=4096)
    model.vllm_config.model_config.hf_text_config.model_type = model_type
    parallel = model.vllm_config.parallel_config
    parallel.tensor_parallel_size = tp
    parallel.prefill_context_parallel_size = pcp
    # Capture sizes, followed by PCP gathering, make the four-row tile reachable.
    model.vllm_config.compilation_config.cudagraph_capture_sizes = [8192]
    model.prefix = "model.layers.0.linear_attn"
    model.hidden_size = 128
    model.conv_kernel_size = 4
    model.quant_config = None
    model.dt_bias = torch.zeros(32)
    model.A_log = torch.zeros(32)
    model.out_proj.reduce_results = True
    owner = ops.GdnPrepareKernel()
    worker, registry = worker_for_layers(model)

    tp_group = SimpleNamespace(world_size=tp, rank_in_group=tp_rank)
    pcp_group = SimpleNamespace(world_size=pcp, rank_in_group=pcp_rank)

    def projection(*args, **kwargs):
        return SimpleNamespace(
            weight=SimpleNamespace(data=torch.empty(1, 1)),
            params_dtype=torch.bfloat16,
            pcp_group=pcp_group,
        )

    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: pcp_group)
    for name in ("HeadParallelColumnLinear", "HeadParallelMergedColumnLinear", "HeadParallelRowLinear"):
        monkeypatch.setattr(head_parallel, name, projection)
    monkeypatch.setattr(gdn, "initialize_packed_conv_weight", Mock())
    monkeypatch.setattr(ops, "_GDN_PREPARE_KERNEL", owner)
    monkeypatch.setattr("vllm_ascend.ops.recurrent_pcp.get_pcp_group", lambda: pcp_group)
    with registry.activate():
        assert len(registry) == 0
        gdn.shard_gdn_heads_over_pcp(model, parallel)
        assert len(registry) == 0
    assert model.tp_size == tp * pcp
    assert model.tp_rank == head_rank
    checkpoint = torch.arange(model.num_v_heads, dtype=torch.float32)
    for param, weight in ((model.dt_bias, checkpoint), (model.A_log, checkpoint[:, None])):
        param.weight_loader(param, weight)
        torch.testing.assert_close(param, checkpoint.chunk(tp * pcp)[head_rank])

    # KV-cache initialization constructs the PCP builder after model loading.
    with registry.activate():
        build_metadata(worker.vllm_config, ["0"], builders.AscendGDNPCPMetadataBuilder)
    assert len(registry) == 1
    final_descriptor = descriptor(tp=tp * pcp, maximum=8192 * pcp)
    assert registry._registrations[owner] == [((final_descriptor,), {})]
    registered_descriptor = registry._registrations[owner][0][0][0]
    keys = owner.get_warmup_keys(registered_descriptor)
    assert {key.width for key in keys} == {8192 // (tp * pcp)}
    assert {key.heads for key in keys} == {32 // (tp * pcp)}
    gathered_counts = (pcp, 4 * pcp, 16 * pcp, 1024 * pcp, 8192, 8193, 8192 * pcp)
    assert_compile_metadata_matches_runtime_launches(owner, keys, gathered_counts)

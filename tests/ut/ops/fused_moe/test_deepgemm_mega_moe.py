# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU checks for adapter guards, raw scale packing, and target/draft ownership."""

import importlib.util
import inspect
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from vllm.model_executor.layers.activation import SiluAndMulWithClamp

from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts


@pytest.fixture
def backend_module():
    spec = importlib.util.spec_from_file_location(
        "deepgemm_mega_moe_backend",
        Path(__file__).resolve().parents[4] / "vllm_ascend/ops/fused_moe/deepgemm_mega_moe.py",
    )
    assert spec is not None and spec.loader is not None
    backend: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    return backend


def _quantize_on_cpu(x, *, dst_type):
    scale = torch.full((x.shape[0], x.shape[1] // 64, 2), 127, dtype=torch.uint8)
    return x.to(dst_type), scale


@pytest.fixture
def context(backend_module):
    backend = backend_module
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        parallel_config=SimpleNamespace(use_ubatching=False),
        lora_config=None,
        rl_config=SimpleNamespace(enabled=False, sleep_mode_extra_cleanup=False),
        kv_transfer_config=None,
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
    )
    group = SimpleNamespace(world_size=8, device_group=object(), cpu_group=object())
    backend.get_current_vllm_config = lambda: config
    backend.get_ascend_config = lambda: config
    backend.get_ep_group = lambda: group
    backend.get_tensor_model_parallel_world_size = lambda: 1
    dependency = MagicMock()
    dependency._C.get_dry_run.return_value = False
    dependency.transform_weights_for_mega_moe.side_effect = lambda a, b: (a, b)
    dependency.bf16_mx_quant_into = None

    def buffer(group, experts, capacity, topk, hidden, intermediate, num_shared_experts, mma_type="fp8xfp4", base=None):
        return SimpleNamespace(
            buffer=torch.empty(1234, dtype=torch.int8),
            base=base,
            mma_type=mma_type,
            num_shared_experts=num_shared_experts,
            x=torch.empty((capacity, hidden), dtype=torch.float8_e4m3fn),
            x_sf=torch.empty((capacity, hidden // 64), dtype=torch.int16),
            topk_idx=torch.empty((capacity, topk), dtype=torch.int64),
            topk_weights=torch.empty((capacity, topk), dtype=torch.float32),
        )

    dependency.SymmBuffer.side_effect = buffer
    with (
        patch.object(backend, "load_deepgemm", return_value=dependency),
        patch.object(torch, "npu", SimpleNamespace(synchronize=MagicMock()), create=True),
        patch.object(torch.distributed, "all_reduce"),
        patch.object(torch.distributed, "barrier"),
    ):
        yield backend, config, group, dependency


def test_selecting_mega_moe_requires_shared_build(backend_module):
    with (
        patch.dict(sys.modules, {"vllm_ascend.third_party.deepgemm": None}),
        pytest.raises(RuntimeError, match="Install the November DeepGEMM-Ascend build"),
    ):
        backend_module.load_deepgemm()


@pytest.mark.parametrize(
    ("missing_module", "error", "message"),
    [
        ("vllm_ascend.third_party", RuntimeError, "Install the November DeepGEMM-Ascend build"),
        ("tilelang", ModuleNotFoundError, "missing tilelang"),
    ],
)
def test_mega_moe_distinguishes_missing_loader_parent_from_internal_failure(
    backend_module, missing_module, error, message
):
    original_import = __import__

    def import_with_missing_dependency(name, *args, **kwargs):
        if name == "vllm_ascend.third_party.deepgemm":
            raise ModuleNotFoundError(f"missing {missing_module}", name=missing_module)
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=import_with_missing_dependency), pytest.raises(error, match=message):
        backend_module.load_deepgemm()


def test_selecting_mega_moe_uses_only_the_deepgemm_operator_exports(backend_module):
    runtime = SimpleNamespace(mega_mhc=MagicMock(), bf16_mega_gate=MagicMock(), fp8_fp4_mega_moe=MagicMock())
    shared_package = SimpleNamespace(load_deepgemm=lambda: runtime)
    with (
        patch.dict(sys.modules, {"vllm_ascend.third_party.deepgemm": shared_package}),
        patch.object(torch.ops, "_C_ascend", SimpleNamespace()),
    ):
        assert backend_module.load_deepgemm() is runtime


@pytest.mark.parametrize("missing", ["mega_mhc", "bf16_mega_gate", "fp8_fp4_mega_moe"])
def test_selecting_mega_moe_requires_all_runtime_operators(backend_module, missing):
    operators = {name: MagicMock() for name in ("mega_mhc", "bf16_mega_gate", "fp8_fp4_mega_moe")}
    del operators[missing]
    package = SimpleNamespace(load_deepgemm=lambda: SimpleNamespace(**operators))
    with (
        patch.dict(sys.modules, {"vllm_ascend.third_party.deepgemm": package}),
        pytest.raises(RuntimeError, match=f"must export {missing}"),
    ):
        backend_module.load_deepgemm()


def layer(experts=384, topk=6, ep_size=8, *, shared_experts=0, hidden=256):
    local = experts // ep_size
    result = torch.nn.Module()
    result.moe_config = SimpleNamespace(
        activation="silu",
        deepgemm_packed_weights=DeepGemmPackedWeights(shared_experts),
        num_experts=experts,
        num_logical_experts=experts,
        num_local_experts=local,
        experts_per_token=topk,
        swiglu_limit=10.0,
    )
    result.router = None
    result.apply_router_weight_on_input = False
    for name, shape in {
        "w13_weight": (local, 512, 128),
        "w2_weight": (local, hidden, 128),
        "w13_weight_scale": (local, 512, 8),
        "w2_weight_scale": (local, hidden, 8),
    }.items():
        data = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.int64).to(torch.uint8).reshape(shape)
        result.register_parameter(name, torch.nn.Parameter(data, requires_grad=False))
    return result


def shared_module(count=1, block=32, fp32_scale=False, hidden=256):
    shared = torch.nn.Module()
    shared.act_fn = MagicMock(spec=SiluAndMulWithClamp, swiglu_limit=10.0, alpha=1.0, beta=0.0)
    for name, shape in {"gate_up_proj": (512 * count, hidden), "down_proj": (hidden, 256 * count)}.items():
        linear = torch.nn.Module()
        linear.weight = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float8_e4m3fn), requires_grad=False)
        scale_shape = (shape[0] // block, shape[1] // block) if block else (shape[0], shape[1] // 32)
        exponents = (torch.arange(scale_shape[0] * scale_shape[1]).reshape(scale_shape) % 5 + 125).to(torch.uint8)
        scale = torch.pow(2.0, exponents.float() - 127) if fp32_scale else exponents
        linear.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        setattr(shared, name, linear)
    owner = AscendSharedExperts.__new__(AscendSharedExperts)
    owner.layer = shared
    owner.megamoe_shared_weights_ready = False
    return owner


def _w4a4_adapter(backend, dependency, shared_experts, mma_type="fp4xfp4", hidden=256):
    from vllm_ascend.quantization.quant_type import QuantType

    def transform(a, b, mma_type="fp8xfp4"):
        return a, b

    def symm_buffer_with_mma(
        grp, experts, capacity, topk, hidden, intermediate, num_shared_experts=0, base=None, mma_type="fp8xfp4"
    ):
        is_fp4 = mma_type in ("fp4xfp4", "fp4xfp4_full")
        return SimpleNamespace(
            buffer=torch.empty(2048, dtype=torch.int8),
            base=base,
            num_shared_experts=num_shared_experts,
            mma_type=mma_type,
            x=torch.empty(
                (capacity, hidden // 2 if is_fp4 else hidden), dtype=torch.int8 if is_fp4 else torch.float8_e4m3fn
            ),
            x_sf=torch.empty((capacity, hidden // 64), dtype=torch.int16),
            shared_l1_acts=(
                torch.empty((capacity, hidden), dtype=torch.float8_e4m3fn) if is_fp4 and num_shared_experts else None
            ),
            shared_l1_acts_sf=(
                torch.empty((capacity, hidden // 64), dtype=torch.int16) if is_fp4 and num_shared_experts else None
            ),
            topk_idx=torch.empty((capacity, topk), dtype=torch.int64),
            topk_weights=torch.empty((capacity, topk), dtype=torch.float32),
        )

    dependency.transform_weights_for_mega_moe = MagicMock(side_effect=transform)
    dependency.transform_weights_for_mega_moe.__signature__ = inspect.signature(transform)
    dependency.SymmBuffer = MagicMock(side_effect=symm_buffer_with_mma)
    dependency.SymmBuffer.__signature__ = inspect.signature(symm_buffer_with_mma)
    item = layer(shared_experts=shared_experts, hidden=hidden)
    item.quant_type = QuantType.W4A4MXFP
    item.moe_config.deepgemm_packed_weights = DeepGemmPackedWeights(shared_experts, mma_type=mma_type)
    if shared_experts:
        shared = shared_module(count=shared_experts, hidden=hidden)
        item._deepgemm_mega_moe_shared_experts = weakref.ref(shared)
        item._w4a4_shared_ref = shared
    return backend.DeepGemmExperts(item), item, dependency


def test_redundant_experts_require_an_eplb_router(context):
    backend, _, _, dependency = context
    target = layer(400)
    target.moe_config.num_logical_experts = 384
    with pytest.raises(ValueError, match="require an EPLB router"):
        backend.DeepGemmExperts(target)
    dependency.transform_weights_for_mega_moe.assert_not_called()


def test_eplb_records_fresh_counts_for_physical_slots(context):
    backend, _, _, dependency = context
    target = layer(400)
    target.moe_config.num_logical_experts = 384
    target.router = SimpleNamespace(eplb_state=object())
    adapter = backend.DeepGemmExperts(target)
    assert dependency.SymmBuffer.call_args.args[1] == 400
    draft = backend.DeepGemmExperts(layer(128, 3))
    assert draft.expert_tokens is None
    assert draft.buffer.base is adapter.buffer

    x = torch.ones((2, adapter.hidden), dtype=torch.bfloat16)
    weights = torch.full((2, 6), 1 / 6)
    indices = torch.tensor([[0, 49, 50, 100, 398, 399]] * 2, dtype=torch.int64)

    def accumulate(out, *args, cumulative_local_expert_recv_stats, **kwargs):
        counts = cumulative_local_expert_recv_stats
        assert counts.shape == (50,) and counts.dtype == torch.int32
        assert not counts.any()
        assert torch.equal(adapter.topk_ids[: out.shape[0]], indices[: out.shape[0]])
        counts[-1].add_(out.shape[0])

    dependency.fp8_fp4_mega_moe.side_effect = accumulate
    result_module = SimpleNamespace(FusedExpertsResult=SimpleNamespace)
    with (
        patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_on_cpu),
        patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.moe_comm_method": result_module}),
    ):
        for tokens in (2, 1, 0):
            result = adapter.apply(target, x[:tokens], weights[:tokens], indices[:tokens])
            assert result.expert_tokens is adapter.expert_tokens
            expected = torch.zeros(50, dtype=torch.int32)
            expected[-1] = tokens
            torch.testing.assert_close(result.expert_tokens, expected)


def test_eplb_migrates_weights_in_the_native_packed_layout(context):
    from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod

    backend, _, _, _ = context
    target = layer()
    target._deepgemm_mega_moe = backend.DeepGemmExperts(target)
    actual = AscendW4A8MXFPDynamicFusedMoEMethod.get_eplb_weight_views(target)
    assert len(actual) == 4
    for view, parameter in zip(
        actual, (target.w13_weight, target.w2_weight, target.w13_weight_scale, target.w2_weight_scale), strict=True
    ):
        assert view is parameter
        assert view[0].is_contiguous()


def test_target_draft_share_one_allocation_and_keep_layouts(context):
    backend, _, group, dependency = context
    allocate = dependency.SymmBuffer.side_effect

    def allocate_without_probe(*args, **kwargs):
        torch.distributed.all_reduce.assert_not_called()
        if kwargs["base"] is None:
            torch.npu.synchronize.assert_not_called()
        return allocate(*args, **kwargs)

    dependency.SymmBuffer.side_effect = allocate_without_probe
    main = backend.DeepGemmExperts(layer())
    second_layer = backend.DeepGemmExperts(layer())
    draft = backend.DeepGemmExperts(layer(128, 3))
    assert main.buffer is second_layer.buffer
    assert draft.buffer is not main.buffer
    assert draft.buffer.base is main.buffer
    assert dependency.SymmBuffer.call_count == 2
    # Both mixed prefill/decode specializations are dry-run compiled per layout.
    assert dependency.fp8_fp4_mega_moe.call_count == 4
    assert all(c.args[0].shape[0] == 0 for c in dependency.fp8_fp4_mega_moe.call_args_list)
    assert [c.kwargs["low_latency"] for c in dependency.fp8_fp4_mega_moe.call_args_list] == [True, False] * 2
    assert dependency._C.set_dry_run.call_args_list == [call(True), call(False)] * 2
    assert torch.distributed.barrier.call_args_list == [call(group=group.cpu_group)] * 2
    assert torch.npu.synchronize.call_count == 2


@pytest.mark.parametrize(("ep_size", "kv_role"), [(8, None), (64, "kv_consumer")])
def test_optimized_deep_gemm_uses_the_pod_activation_and_weight_buffers(context, ep_size, kv_role):
    backend, config, group, original = context
    config.kernel_config.moe_backend = "deep_gemm_mega_moe_opt"
    config.kv_transfer_config = SimpleNamespace(kv_role=kv_role) if kv_role is not None else None
    group.world_size = ep_size
    item = layer(ep_size=ep_size)
    pod = MagicMock()
    pod._C.get_dry_run.return_value = False
    allocate = original.SymmBuffer.side_effect

    def pod_buffer(*args, input_dtype, **kwargs):
        assert input_dtype is torch.int8
        buffer = allocate(*args, **kwargs)
        capacity, hidden = buffer.x.shape
        buffer.x_A4 = torch.empty((capacity, hidden // 2), dtype=torch.int8)
        scales = torch.empty_like(buffer.x_sf)
        buffer.transform_weights = MagicMock(side_effect=lambda a, b: (a, b))
        buffer.mhc_outputs = lambda n, use_a4: {
            "y_fp8": buffer.x[:n],
            "y_fp8_routed_sf": buffer.x_sf[:n],
            "y_fp4": buffer.x_A4[:n],
            "y_routed_sf": scales[:n],
        }
        return buffer

    pod.SymmBuffer.side_effect = pod_buffer
    with patch.dict(sys.modules, {"deep_gemm_pod": pod}):
        adapter = backend.DeepGemmExperts(item)
    original.SymmBuffer.assert_not_called()
    original.transform_weights_for_mega_moe.assert_not_called()
    adapter.buffer.transform_weights.assert_called_once()
    call_args = pod.fp8_fp4_mega_moe.call_args
    assert call_args.args[3] is adapter.buffer
    if kv_role == "kv_consumer":
        assert call_args.kwargs["low_latency"] is True
    else:
        assert "low_latency" not in call_args.kwargs
    assert call_args.kwargs["y_fp4"].shape == (0, adapter.hidden // 2)

    x = torch.empty((2, adapter.hidden), dtype=torch.bfloat16)
    fp8, fp8_scale, fp4, fp4_scale = adapter.mx_activation_output(x)
    assert fp8.data_ptr() == adapter.buffer.x.data_ptr()
    assert fp8_scale.data_ptr() == adapter.buffer.x_sf.data_ptr()
    assert fp4.data_ptr() == adapter.buffer.x_A4.data_ptr()
    assert fp4_scale.shape == (2, adapter.hidden // 64)
    assert adapter.mega_gate is original.bf16_mega_gate


def test_npu_platform_registers_optimized_deepgemm_moe_backend():
    from vllm_ascend.ascend_config import (
        is_deepgemm_mega_moe_requested,
        is_optimized_deepgemm_mega_moe_requested,
    )
    from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DEEPGEMM_MEGA_MOE_OPT_BACKEND, DeepGemmExperts
    from vllm_ascend.platform import NPUPlatform

    backends = NPUPlatform.get_moe_backends()
    assert backends[DEEPGEMM_MEGA_MOE_OPT_BACKEND] is DeepGemmExperts

    opt_cfg: Any = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=DEEPGEMM_MEGA_MOE_OPT_BACKEND))
    std_cfg: Any = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"))
    auto_cfg: Any = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend="auto"))
    assert is_optimized_deepgemm_mega_moe_requested(opt_cfg) is True
    assert is_deepgemm_mega_moe_requested(opt_cfg) is True
    assert is_optimized_deepgemm_mega_moe_requested(std_cfg) is False
    assert is_deepgemm_mega_moe_requested(std_cfg) is True
    assert is_optimized_deepgemm_mega_moe_requested(auto_cfg) is False
    assert is_deepgemm_mega_moe_requested(auto_cfg) is False


@pytest.mark.parametrize("previous_dry_run", [False, True])
def test_failed_cold_compile_restores_mode_without_publishing_buffer(context, previous_dry_run):
    backend, _, group, dependency = context
    item, shared = layer(shared_experts=1), shared_module()
    item._deepgemm_mega_moe_shared_experts = weakref.ref(shared)
    raw_shared_scale = shared.layer.down_proj.weight_scale.detach()
    raw_routed = item.w13_weight.detach()
    dependency._C.get_dry_run.return_value = previous_dry_run
    dependency.fp8_fp4_mega_moe.side_effect = RuntimeError("cold compile failed")
    with pytest.raises(RuntimeError, match="cold compile failed"):
        backend.DeepGemmExperts(item)
    assert dependency._C.set_dry_run.call_args_list == [call(True), call(previous_dry_run)]
    assert group._deepgemm_mega_moe_buffers == {}
    torch.distributed.barrier.assert_not_called()
    assert not shared.megamoe_shared_weights_ready
    assert shared.layer.down_proj.weight_scale.data_ptr() == raw_shared_scale.data_ptr()
    assert item.w13_weight.data_ptr() == raw_routed.data_ptr()
    dependency.fp8_fp4_mega_moe.side_effect = None
    backend.DeepGemmExperts(item)
    assert shared.megamoe_shared_weights_ready


def test_strided_checkpoint_weights_and_scales_pack_identically(context):
    backend, _, _, dependency = context
    item = layer()
    original = {}
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        data = getattr(item, name).data
        storage = torch.empty((*data.shape[:-1], data.shape[-1] * 2), dtype=data.dtype)
        view = storage[..., ::2]
        view.copy_(data)
        getattr(item, name).data = view
        original[name] = data.clone()
        assert not view.is_contiguous()
    backend.DeepGemmExperts(item)
    for pair, prefix in zip(dependency.transform_weights_for_mega_moe.call_args.args, ("w13", "w2")):
        assert pair[0].dtype == torch.int8 and pair[1].dtype == torch.int16
        assert pair[0].is_contiguous() and pair[1].is_contiguous()
        torch.testing.assert_close(pair[0].view(torch.uint8), original[prefix + "_weight"])
        torch.testing.assert_close(pair[1].view(torch.uint8), original[prefix + "_weight_scale"])


@pytest.mark.parametrize("mode", ["missing_layout", "tp", "input_weight", "activation", "lora"])
def test_unsupported_config_fails_before_weight_conversion(context, mode):
    backend, config, group, dependency = context
    item = layer()
    if mode == "missing_layout":
        item.moe_config.deepgemm_packed_weights = None
    if mode == "tp":
        backend.get_tensor_model_parallel_world_size = lambda: 2
    if mode == "input_weight":
        item.apply_router_weight_on_input = True
    if mode == "activation":
        item.moe_config.activation = "relu"
    if mode == "lora":
        config.lora_config = object()
    with (
        patch.object(backend, "load_deepgemm") as load,
        pytest.raises(ValueError),
    ):
        backend.DeepGemmExperts(item)
    load.assert_not_called()
    dependency.transform_weights_for_mega_moe.assert_not_called()


@pytest.mark.parametrize(
    "model_type,group_size,declares_layout",
    [
        ("deepseek_v41", 32, True),
        ("deepseek_v41_text", 32, True),
        ("dspark", 32, True),
        ("deepseek_v4", 32, False),
        ("deepseek_v41", 64, False),
    ],
)
def test_v41_quantization_declares_packed_weights(monkeypatch, model_type, group_size, declares_layout):
    from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4 as quantization

    text = SimpleNamespace(model_type=model_type, n_shared_experts=1)
    if model_type == "dspark":

        class DraftTextConfig(SimpleNamespace):
            model_type = "deepseek_v41_text"

        text = DraftTextConfig()
        text.model_type = model_type
        text.n_shared_experts = 1
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        quant_config=SimpleNamespace(quant_description={"group_size": group_size}),
        parallel_config=SimpleNamespace(enable_eplb=False),
    )
    monkeypatch.setattr(quantization, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(quantization, "require_mx_weight_format", lambda _: None)
    scheme = quantization.AscendW4A8MXFPDynamicFusedMoEMethod()
    assert scheme.deepgemm_packed_weights == (DeepGemmPackedWeights(1) if declares_layout else None)


@pytest.mark.parametrize(
    ("counts", "rank", "fallback", "warning_prefix"),
    [
        ([32, 36], 0, False, None),
        ([32, None], 0, False, "Could not verify"),
        ([32, None], 1, False, None),
        ([None, None], 0, False, "Could not verify"),
        ([0, 32], 0, False, "Could not verify"),
        ([32, 24], 0, True, "Disabling"),
        ([40, None], 0, True, "Disabling"),
    ],
)
def test_device_support_is_resolved_for_the_ep_group(context, counts, rank, fallback, warning_prefix):
    backend, _, group, _ = context
    group.world_size = len(counts)
    group.rank_in_group = rank

    def collect(peers, local, group):
        assert local == counts[rank]
        peers[:] = counts

    with (
        patch.object(
            torch.npu, "get_device_properties", return_value=SimpleNamespace(cube_core_num=counts[rank]), create=True
        ),
        patch.object(torch.npu, "current_device", return_value=0, create=True),
        patch.object(torch.distributed, "all_gather_object", side_effect=collect) as gather,
        patch.object(backend.logger, "warning_once") as warning,
    ):
        assert backend.deepgemm_device_supported(group) is not fallback
        assert backend.deepgemm_device_supported(group) is not fallback
        gather.assert_called_once()
        if warning_prefix is None:
            warning.assert_not_called()
        else:
            warning.assert_called_once()
            assert warning.call_args.args[0].startswith(warning_prefix)
            assert warning.call_args.args[-1] == tuple(counts)


@pytest.mark.parametrize("ep_size", [4, 16])
def test_backend_uses_ep_group_size(context, ep_size):
    backend, _, group, dependency = context
    group.world_size = ep_size
    backend.DeepGemmExperts(layer(ep_size=ep_size))
    assert dependency.SymmBuffer.call_args.args[0] is group.device_group


@pytest.mark.parametrize("block,fp32_scale", [(0, False), (32, False), (32, True), (128, True)])
def test_shared_checkpoint_scales_and_kernel_weight_ownership(context, block, fp32_scale):
    backend, _, _, dependency = context
    item, shared = layer(shared_experts=1), shared_module(block=block, fp32_scale=fp32_scale)
    shared.moe_config = item.moe_config
    shared.moe_config.deepgemm_mega_moe = True
    shared._setup_megamoe_shared_fusion()
    assert not shared.megamoe_shared_weights_ready
    original = shared.layer.gate_up_proj.weight_scale.detach().clone()
    gate_weight_parameter = shared.layer.gate_up_proj.weight
    scale_parameter = shared.layer.gate_up_proj.weight_scale
    item._deepgemm_mega_moe_shared_experts = weakref.ref(shared)
    adapter = backend.DeepGemmExperts(item)
    assert shared.megamoe_shared_weights_ready
    shared_l1 = dependency.transform_weights_for_mega_moe.call_args_list[0].args[0]
    expected = ((original.view(torch.int32) >> 23) & 0xFF).to(torch.uint8) if fp32_scale else original
    if block:
        expected = expected.repeat_interleave(block, dim=0).repeat_interleave(block // 32, dim=1)
    assert shared_l1[0].dtype == torch.float8_e4m3fn
    assert shared_l1[1].shape == (512, 4)
    assert torch.equal(shared_l1[1].view(torch.uint8), expected)
    assert adapter.shared_l1_weights[0] is gate_weight_parameter
    assert adapter.shared_l1_weights[1] is scale_parameter
    assert adapter.shared_l2_weights[0] is shared.layer.down_proj.weight
    assert adapter.num_shared_experts == adapter.buffer.num_shared_experts == 1
    assert dependency.transform_weights_for_mega_moe.call_count == 2


def test_main_draft_shared_experts_reuse_base_but_keep_different_shared_layouts(context):
    backend, _, _, dependency = context
    main_layer, main_shared = layer(shared_experts=1), shared_module()
    main_layer._deepgemm_mega_moe_shared_experts = weakref.ref(main_shared)
    main = backend.DeepGemmExperts(main_layer)
    draft_layer, draft_shared = layer(128, 3, shared_experts=1), shared_module()
    draft_layer._deepgemm_mega_moe_shared_experts = weakref.ref(draft_shared)
    draft = backend.DeepGemmExperts(draft_layer)
    assert draft.buffer.base is main.buffer
    assert draft.shared_l1_weights[0] is not main.shared_l1_weights[0]
    routed_only = backend.DeepGemmExperts(layer())
    assert routed_only.buffer is not main.buffer
    assert routed_only.buffer.base is main.buffer
    assert dependency.SymmBuffer.call_count == 3


def test_two_shared_experts_keep_routed_expert_count_and_topk(context):
    backend, _, _, dependency = context
    item, shared = layer(shared_experts=2), shared_module(count=2)
    item._deepgemm_mega_moe_shared_experts = weakref.ref(shared)
    adapter = backend.DeepGemmExperts(item)
    assert adapter.num_shared_experts == adapter.buffer.num_shared_experts == 2
    assert adapter.num_experts == 384
    assert adapter.topk == 6
    assert dependency.SymmBuffer.call_args.kwargs["num_shared_experts"] == 2


def test_configured_shared_expert_cannot_be_silently_skipped(context):
    backend, _, _, _ = context
    with pytest.raises(RuntimeError, match="module reference"):
        backend.DeepGemmExperts(layer(shared_experts=1))


@pytest.mark.parametrize("mode", ["activation", "bias", "gate"])
def test_incompatible_shared_experts_fail_before_installing_hooks(mode):
    shared = shared_module()
    shared.moe_config = layer().moe_config
    shared.moe_config.deepgemm_mega_moe = True
    if mode == "activation":
        shared.layer.act_fn.swiglu_limit = 8.0
    elif mode == "bias":
        shared.layer.down_proj.bias = torch.nn.Parameter(torch.zeros(256))
    else:
        shared.layer.expert_gate = torch.nn.Identity()
    with patch.object(shared, "_wrap_linear_for_megamoe_fusion") as install, pytest.raises(ValueError):
        shared._setup_megamoe_shared_fusion()
    install.assert_not_called()
    assert not shared.megamoe_shared_weights_ready


@pytest.mark.parametrize(("scaling_factor", "limit"), [(1.0, None), (1.5, 10.0)])
def test_apply_fuses_shared_once_and_scales_only_routed_weights(context, scaling_factor, limit):
    backend, _, _, dependency = context
    item, shared = layer(shared_experts=1), shared_module()
    item._deepgemm_mega_moe_shared_experts = weakref.ref(shared)
    item.moe_config.swiglu_limit = limit
    item.ascend_megamoe_fold_scale = scaling_factor
    shared.layer.forward = MagicMock(side_effect=AssertionError("Shared experts must only execute inside MegaMoE"))
    adapter = backend.DeepGemmExperts(item)
    assert dependency.fp8_fp4_mega_moe.call_args.kwargs["activation_clamp"] == limit
    dependency.fp8_fp4_mega_moe.reset_mock()
    weights = torch.full((2, 6), 0.25)
    indices = torch.tensor([[0, 48, 96, 144, 192, 240]] * 2, dtype=torch.int32)
    x = torch.ones((2, 256), dtype=torch.bfloat16)
    quantized = x.to(torch.float8_e4m3fn)
    scales = torch.full((2, 8), 127, dtype=torch.uint8)
    stream = SimpleNamespace(record_event=lambda: object())
    result_module = SimpleNamespace(FusedExpertsResult=lambda **kwargs: SimpleNamespace(**kwargs))
    dependency.fp8_fp4_mega_moe.side_effect = lambda out, *args, **kwargs: out.fill_(2)

    with (
        patch.object(torch, "npu", SimpleNamespace(current_stream=lambda: stream), create=True),
        patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_on_cpu),
        patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.moe_comm_method": result_module}),
    ):
        result = adapter.apply(item, x, weights, indices)
    torch.testing.assert_close(adapter.buffer.x[:2].view(torch.uint8), quantized.view(torch.uint8))
    torch.testing.assert_close(adapter.buffer.x_sf[:2].view(torch.uint8), scales)
    assert torch.equal(adapter.buffer.topk_weights[:2], weights * scaling_factor)
    assert torch.equal(adapter.buffer.topk_idx[:2], indices)
    assert torch.equal(weights, torch.full((2, 6), 0.25))
    assert torch.equal(result.routed_out, torch.full_like(x, 2))
    kwargs = dependency.fp8_fp4_mega_moe.call_args.kwargs
    assert kwargs["activation_clamp"] == limit
    assert kwargs["shared_l1_weights"] is adapter.shared_l1_weights
    assert kwargs["shared_l2_weights"] is adapter.shared_l2_weights
    shared.layer.forward.assert_not_called()
    dependency.fp8_fp4_mega_moe.assert_called_once()


@pytest.mark.parametrize(
    ("role", "capacity", "compile_modes"),
    [
        (None, 1024, [True, False]),
        ("kv_both", 1024, [True, False]),
        ("kv_producer", 1024, [True, False]),
        ("kv_consumer", 1024, [True]),
        ("kv_consumer", 4095, [True]),
        ("kv_consumer", 4096, [True, False]),
        ("kv_consumer", 8192, [True, False]),
    ],
)
def test_compile_and_apply_use_pd_mega_moe_mode(context, role, capacity, compile_modes):
    backend, config, _, dependency = context
    config.kv_transfer_config = SimpleNamespace(kv_role=role) if role is not None else None
    config.scheduler_config.max_num_batched_tokens = capacity
    item = layer()
    adapter = backend.DeepGemmExperts(item)
    compile_calls = dependency.fp8_fp4_mega_moe.call_args_list
    assert [call.kwargs["low_latency"] for call in compile_calls] == compile_modes
    fixed_ll = compile_modes == [True]
    with (
        patch.object(backend, "is_forward_context_available", lambda: True),
        patch.object(backend, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=512 if fixed_ll else 513)),
        patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_on_cpu),
        patch.dict(
            sys.modules,
            {"vllm_ascend.ops.fused_moe.moe_comm_method": SimpleNamespace(FusedExpertsResult=SimpleNamespace)},
        ),
    ):
        adapter.apply(
            item, torch.ones((1, 256), dtype=torch.bfloat16), torch.ones((1, 6)), torch.zeros((1, 6), dtype=torch.int32)
        )
    assert dependency.fp8_fp4_mega_moe.call_args.kwargs["low_latency"] is fixed_ll


def test_pd_align_ll_uses_dp_wide_token_count(context):
    backend, config, _, dependency = context
    config.scheduler_config.max_num_batched_tokens = 1024
    item = layer()
    adapter = backend.DeepGemmExperts(item)
    dependency.fp8_fp4_mega_moe.reset_mock()
    result_module = SimpleNamespace(FusedExpertsResult=lambda **kwargs: SimpleNamespace(**kwargs))
    x = torch.ones((513, 256), dtype=torch.bfloat16)

    def apply(dp_tokens, count):
        with (
            patch.object(backend, "is_forward_context_available", lambda: True),
            patch.object(backend, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=dp_tokens)),
            patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_on_cpu),
            patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.moe_comm_method": result_module}),
        ):
            adapter.apply(
                item,
                x[:count],
                torch.ones((count, 6)),
                torch.zeros((count, 6), dtype=torch.int32),
            )
        return dependency.fp8_fp4_mega_moe.call_args.kwargs["low_latency"]

    # The DP-wide count decides, and a larger local count still selects Normal.
    assert apply(dp_tokens=512, count=1) is True
    assert apply(dp_tokens=513, count=1) is False
    assert apply(dp_tokens=None, count=512) is True
    assert apply(dp_tokens=1, count=513) is False
    with (
        patch.object(backend, "is_forward_context_available", lambda: False),
        patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_on_cpu),
        patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.moe_comm_method": result_module}),
    ):
        adapter.apply(item, x[:1], torch.ones((1, 6)), torch.zeros((1, 6), dtype=torch.int32))
    assert dependency.fp8_fp4_mega_moe.call_args.kwargs["low_latency"] is True


@pytest.mark.parametrize(("experts", "topk"), [(384, 6), (128, 3)])
@pytest.mark.parametrize("mx_source", ["dynamic", "native", "wrong_scale", "wrong_rows"])
@pytest.mark.parametrize("peak_to_mean", [None, 1.0, 4.0])
def test_mega_gate_writes_routing_directly_before_mega_moe(
    context, experts, topk, mx_source, peak_to_mean, monkeypatch
):
    from vllm_ascend.ops.fused_moe import force_eplb as balance
    from vllm_ascend.ops.fused_moe import routed_experts

    backend, config, _, dependency = context
    item = layer(experts, topk)
    adapter = backend.DeepGemmExperts(item)
    item.router = routed_experts.AscendFusedTopKRouter(
        top_k=topk,
        global_num_experts=experts,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.25,
    )
    item.ascend_megamoe_fold_scale = 1.5
    gate = SimpleNamespace(
        weight=torch.ones((experts, 256), dtype=torch.bfloat16),
        e_score_correction_bias=torch.zeros(experts),
    )
    x = torch.ones((2, 256), dtype=torch.bfloat16)
    item.mix_placement = False
    config.enable_force_eplb = peak_to_mean is not None
    config.force_eplb_peak_to_mean = peak_to_mean
    comm = SimpleNamespace(moe_config=SimpleNamespace(ep_size=8, ep_rank=0))
    monkeypatch.setattr(balance, "_EXTRA_CTX", SimpleNamespace(moe_comm_method=comm))
    item.layer_name = "mxfp8"
    moe_context = SimpleNamespace(
        in_profile_run=False,
        moe_comm_type=routed_experts.MoECommType.ALLGATHER,
        draft_moe_comm_types={"mxfp8": routed_experts.MoECommType.FUSED_MC2},
    )
    monkeypatch.setattr(routed_experts, "_EXTRA_CTX", moe_context)
    monkeypatch.setattr(routed_experts, "get_ascend_config", lambda: config)
    can_use = routed_experts.AscendRoutedExperts.can_use_mega_gate
    assert can_use(item, adapter, gate, x)
    moe_context.draft_moe_comm_types["mxfp8"] = routed_experts.MoECommType.ALLGATHER
    assert not can_use(item, adapter, gate, x)
    moe_context.draft_moe_comm_types["mxfp8"] = routed_experts.MoECommType.FUSED_MC2
    other_router = SimpleNamespace(router=object(), mix_placement=False)
    assert not can_use(other_router, adapter, gate, x)
    item.router.eplb_state = object()
    assert not can_use(item, adapter, gate, x)
    item.router.eplb_state = None
    item.router.tid2eid = torch.zeros((1, topk), dtype=torch.int32)
    assert not adapter.supports_mega_gate(item, gate, x)
    item.router.tid2eid = None
    item.router.bias_vl = torch.zeros(experts)
    assert not adapter.supports_mega_gate(item, gate, x)
    item.router.bias_vl = None
    item.router.capture_fn = MagicMock()
    assert not adapter.supports_mega_gate(item, gate, x)
    item.router.capture_fn = None
    assert not adapter.supports_mega_gate(item, gate, x[:0])
    assert adapter.mx_activation_output(x[:0]) is None
    assert adapter.mx_activation_output(x[:, :128]) is None
    assert adapter.mx_activation_output(x[:1].expand(adapter.max_tokens + 1, -1)) is None
    mx = adapter.mx_activation_output(x)
    assert mx is not None
    assert mx[0].dtype == torch.float8_e4m3fn and mx[0].data_ptr() == adapter.buffer.x.data_ptr()
    assert mx[1].dtype == torch.int16 and mx[1].data_ptr() == adapter.buffer.x_sf.data_ptr()
    if mx_source == "dynamic":
        mx = None
    elif mx_source == "wrong_scale":
        mx = mx[0], mx[1].clone()
    elif mx_source == "wrong_rows":
        mx = mx[0][1:], mx[1][1:]
    calls = []

    def write_gate(*args, out, **kwargs):
        ids, weights = out
        ids.fill_(1)
        weights.fill_(0.5)
        calls.append("gate")

    def quantize(x, *, dst_type):
        calls.append("quant")
        return _quantize_on_cpu(x, dst_type=dst_type)

    dependency.bf16_mega_gate.side_effect = write_gate
    dependency.fp8_fp4_mega_moe.side_effect = lambda *a, **kw: calls.append("moe")
    with (
        patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=quantize),
        patch.dict(
            sys.modules,
            {
                "vllm_ascend.models.deepseek_v41.mega_mhc": None,
                "vllm_ascend.ops.fused_moe.moe_comm_method": SimpleNamespace(FusedExpertsResult=SimpleNamespace),
            },
        ),
    ):
        adapter.apply(item, x, None, None, gate=gate, prequantized_mx=mx)
    assert calls == (["gate", "moe"] if mx_source == "native" else ["quant", "gate", "moe"])
    gate_call = dependency.bf16_mega_gate.call_args
    assert gate_call.args[0] is x
    assert gate_call.args[5] == 1.25 * 1.5
    ids, weights = gate_call.kwargs["out"]
    assert ids.dtype == torch.int64 and ids.data_ptr() == adapter.buffer.topk_idx.data_ptr()
    assert weights.dtype == torch.float32 and weights.data_ptr() == adapter.buffer.topk_weights.data_ptr()
    if peak_to_mean is None:
        assert torch.all(ids == 1)
    elif peak_to_mean == 1.0:
        slots = torch.arange(ids.numel()).reshape_as(ids)
        torch.testing.assert_close(ids, (slots % 8) * (experts // 8) + slots // 8)
    else:
        assert (ids < experts // 8).sum().item() == round(ids.numel() * peak_to_mean / 8)
        assert (ids.sort(dim=1).values.diff(dim=1) > 0).all()
    assert torch.all(weights == 0.5)


def test_mega_gate_reuses_updated_eplb_table_with_fp8_handoff(context):
    from vllm_ascend.distributed.eplb.tensor_ops import build_expert_replica_routing_table

    backend, config, _, dependency = context
    target = layer(400)
    target.moe_config.num_logical_experts = 384
    logical_to_physical = torch.arange(384, dtype=torch.int32)[:, None]
    replica_count = torch.ones(384, dtype=torch.int32)
    table = build_expert_replica_routing_table(logical_to_physical, replica_count, ep_rank=0)
    target.router = SimpleNamespace(
        bias_vl=torch.zeros(384),
        scoring_func="sqrtsoftplus",
        renormalize=True,
        use_grouped_topk=False,
        custom_routing_function=None,
        tid2eid=None,
        capture_fn=None,
        eplb_state=SimpleNamespace(expert_replica_routing_table=table),
        routed_scaling_factor=1.0,
    )
    x = torch.ones((2, 256), dtype=torch.bfloat16)
    gate = SimpleNamespace(
        weight=torch.ones((384, 256), dtype=torch.bfloat16), e_score_correction_bias=torch.zeros(384)
    )
    mask = torch.tensor([False, True])
    config.enable_force_eplb = False
    adapter = backend.DeepGemmExperts(target)
    assert adapter.supports_mega_gate(target, gate, x, mask)
    mx = adapter.mx_activation_output(x)
    assert mx is not None
    seen_slots = []

    def route(*args, out, image_token_mask, **kwargs):
        assert image_token_mask is mask
        ids, weights = out
        ids.fill_(42)
        weights.fill_(0.5)

    def launch(*args, cumulative_local_expert_recv_stats, **kwargs):
        seen_slots.append(adapter.topk_ids[:2].clone())
        cumulative_local_expert_recv_stats[-1].add_(12)

    dependency.bf16_mega_gate.side_effect = route
    dependency.fp8_fp4_mega_moe.side_effect = launch
    result_module = SimpleNamespace(FusedExpertsResult=SimpleNamespace)
    with (
        patch.object(backend.torch_npu, "npu_dynamic_mx_quant") as quantize,
        patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.moe_comm_method": result_module}),
    ):
        first = adapter.apply(target, x, None, None, gate=gate, prequantized_mx=mx, image_token_mask=mask)
        assert first.expert_tokens[-1] == 12
        logical_to_physical[42, 0] = 399
        table.copy_(build_expert_replica_routing_table(logical_to_physical, replica_count, ep_rank=0))
        second = adapter.apply(target, x, None, None, gate=gate, prequantized_mx=mx, image_token_mask=mask)
        assert second.expert_tokens[-1] == 12
        quantize.assert_not_called()
    assert len(seen_slots) == 2
    torch.testing.assert_close(seen_slots[0], torch.full((2, 6), 42, dtype=torch.int64))
    torch.testing.assert_close(seen_slots[1], torch.full((2, 6), 399, dtype=torch.int64))


@pytest.mark.parametrize("image_rows", [[False, False], [False, True]])
def test_megagate_passes_precomputed_vision_mask(context, image_rows):
    backend, config, _, dependency = context
    item = layer()
    adapter = backend.DeepGemmExperts(item)
    image_bias = torch.arange(384, dtype=torch.float32)
    item.router = SimpleNamespace(
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.0,
        renormalize=True,
        use_grouped_topk=False,
        custom_routing_function=None,
        tid2eid=None,
        bias_vl=image_bias,
        capture_fn=None,
        eplb_state=None,
    )
    config.enable_force_eplb = False
    gate = SimpleNamespace(
        weight=torch.ones((384, 256), dtype=torch.bfloat16), e_score_correction_bias=torch.zeros(384)
    )
    x = torch.ones((2, 256), dtype=torch.bfloat16)
    mask = torch.tensor(image_rows)
    assert adapter.supports_mega_gate(item, gate, x, mask)
    assert not adapter.supports_mega_gate(item, gate, x)
    assert not adapter.supports_mega_gate(item, gate, x, mask[:1])
    assert not adapter.supports_mega_gate(item, gate, x, mask.to(torch.int64))
    with patch.dict(
        sys.modules,
        {"vllm_ascend.ops.fused_moe.moe_comm_method": SimpleNamespace(FusedExpertsResult=SimpleNamespace)},
    ):
        adapter.apply(
            item, x, None, None, gate=gate, prequantized_mx=adapter.mx_activation_output(x), image_token_mask=mask
        )

    kwargs = dependency.bf16_mega_gate.call_args.kwargs
    assert kwargs["image_bias"] is image_bias
    assert kwargs["image_token_mask"] is mask


@pytest.mark.parametrize("selected", [False, True])
def test_mega_mhc_fp8_handoff_follows_backend(selected, monkeypatch):
    from vllm_ascend.models.deepseek_v41 import model

    config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False))
    backend = object()
    routed = SimpleNamespace(_deepgemm_mega_moe=backend, enable_npugraph_ex_static_kernel=False)
    runner = SimpleNamespace(layer_name="dsv41", routed_experts=routed, is_internal_router=True)
    layer = SimpleNamespace(tp_size=1, is_sequence_parallel=False, experts=runner)
    combined = MagicMock()
    monkeypatch.setattr(model, "get_ascend_config", lambda: config)
    monkeypatch.setattr(model, "is_deepgemm_mega_moe_requested", lambda: selected)
    monkeypatch.setattr(model, "mega_mhc_moe", combined)

    x = torch.empty((2, 64), dtype=torch.bfloat16)
    args = (x,) * 9 + (1e-6, 1e-6, 20)
    result = model.DeepseekV41MoE.forward_after_mega_mhc(layer, *args, input_ids=None)
    if selected:
        combined.assert_called_once_with(*args, "dsv41", None, None)
        assert result is combined.return_value
    else:
        combined.assert_not_called()
        assert result is None


@pytest.mark.parametrize(
    ("tp_size", "blocked_by", "allowed"),
    [(1, None, True), (1, "padding", True), (2, "padding", False), (1, "router", False)],
)
def test_mega_mhc_only_writes_unchanged_expert_rows(tp_size, blocked_by, allowed, monkeypatch):
    from vllm_ascend.ops.fused_moe import fused_moe

    x = torch.empty((3, 64), dtype=torch.bfloat16)
    backend = SimpleNamespace(mx_activation_output=MagicMock())
    routed = SimpleNamespace(_deepgemm_mega_moe=backend, can_use_mega_gate=lambda *_: blocked_by != "router")
    runner = SimpleNamespace(
        routed_experts=routed, _megamoe_shared_expert_fused=True, is_internal_router=True, gate=object()
    )
    monkeypatch.setattr(
        fused_moe,
        "_EXTRA_CTX",
        SimpleNamespace(
            moe_comm_type=fused_moe.MoECommType.FUSED_MC2,
            padded_num_tokens=x.shape[0] + (blocked_by == "padding"),
        ),
    )
    runner.moe_config = SimpleNamespace(tp_group=SimpleNamespace(world_size=tp_size))
    result = fused_moe.AscendMoERunner.mega_mhc_mx_output(runner, x)
    if allowed:
        assert result is backend.mx_activation_output.return_value
        backend.mx_activation_output.assert_called_once_with(x)
    else:
        assert result is None
        backend.mx_activation_output.assert_not_called()


@pytest.mark.parametrize("use_direct_write", [False, True])
def test_moe_runner_consumes_one_indexed_layer(use_direct_write, monkeypatch):
    from vllm_ascend.ops.fused_moe import fused_moe

    x = torch.empty((2, 64), dtype=torch.bfloat16)
    mx: tuple[torch.Tensor, ...] = (
        torch.empty_like(x, dtype=torch.float8_e4m3fn),
        torch.empty((2, 1), dtype=torch.int16),
    )
    mask = torch.tensor([False, True])
    encoded_name = "from_forward_context"
    runner = SimpleNamespace(
        layer_name="model.layers.0.mlp.experts",
        routed_experts=SimpleNamespace(),
        routed_scaling_factor=1.5,
        _megamoe_shared_expert_fused=True,
        _fused_output_is_reduced=True,
        _quant_method=SimpleNamespace(has_unpadded_output=False),
        _maybe_pad_hidden_states=lambda _, hidden: (hidden, None, None),
        _encode_layer_name=lambda: encoded_name,
        _forward_impl=MagicMock(return_value=(None, x)),
        _maybe_reduce_routed_output_before_transform=lambda y, _: y,
        _maybe_reduce_shared_expert_output=lambda y, _: y,
        apply_routed_output_transform=lambda y: y,
        _maybe_reduce_final_output=lambda y, *_: y,
        _maybe_add_zero_expert_output=lambda y: y,
    )
    runner._maybe_fused_muls_add = fused_moe.AscendMoERunner._maybe_fused_muls_add.__get__(runner)
    lookup = MagicMock(return_value=runner)

    def ordinary_entry(*args):
        lookup(args[4])
        return None, x

    runner._forward_entry = MagicMock(side_effect=ordinary_entry)
    monkeypatch.setattr(fused_moe, "get_layer_from_name", lookup)
    fused_moe.AscendMoERunner.forward(
        runner, x, x, shared_experts_input=x, prequantized_mx=mx if use_direct_write else None, image_token_mask=mask
    )
    lookup.assert_called_once_with(encoded_name)
    if use_direct_write:
        runner._forward_entry.assert_not_called()
        assert runner._forward_impl.call_args.kwargs["image_token_mask"] is mask
    else:
        runner._forward_impl.assert_not_called()
        runner._forward_entry.assert_called_once()


@pytest.mark.parametrize("draft_route", [False, True])
@pytest.mark.parametrize("rows_changed", [False, True])
def test_routed_experts_delivers_mhc_buffers_to_megamoe(draft_route, rows_changed, monkeypatch):
    from vllm_ascend import ascend_forward_context
    from vllm_ascend.ops.fused_moe import routed_experts

    x = torch.empty((2, 64), dtype=torch.bfloat16)
    activation = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((2, 1), dtype=torch.int16)
    mx = (activation, scale)
    gate = torch.nn.Linear(64, 8, bias=False)
    prepared = x.clone() if rows_changed else x
    ctx = SimpleNamespace(
        additional_kwargs={
            "moe_comm_type": routed_experts.MoECommType.MC2 if draft_route else routed_experts.MoECommType.FUSED_MC2,
            "draft_moe_comm_types": {"draft": routed_experts.MoECommType.FUSED_MC2} if draft_route else {},
        },
        all_moe_layers=None,
    )
    monkeypatch.setattr(ascend_forward_context, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(routed_experts, "get_forward_context", lambda: ctx)

    comm = MagicMock()
    comm.prepare.return_value = SimpleNamespace(
        hidden_states=prepared,
        router_logits=prepared,
        mc2_mask=None,
        padded_hidden_states_shape=prepared.shape,
        pertoken_scale=None,
    )

    def get_comm(moe_comm_type, _):
        assert moe_comm_type is routed_experts.MoECommType.FUSED_MC2
        return comm

    monkeypatch.setattr(routed_experts, "get_moe_comm_method", get_comm)
    layer = routed_experts.AscendRoutedExperts.__new__(routed_experts.AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "draft" if draft_route else "target"
    layer.enable_npugraph_ex_static_kernel = False
    object.__setattr__(layer, "quant_method", SimpleNamespace())
    layer.moe_config = SimpleNamespace(is_sequence_parallel=False, deepgemm_mega_moe=True)
    layer.router = SimpleNamespace(eplb_state=None)
    layer.return_with_event = False
    layer._deepgemm_mega_moe = MagicMock()

    image_mask = torch.tensor([False, True])
    aligned_mask = image_mask.flip(0)
    comm.pad_and_split_input_ids.return_value = aligned_mask
    out = layer.forward_impl(
        hidden_states=x, router_logits=x, mega_gate=gate, prequantized_mx=mx, image_token_mask=image_mask
    )

    assert out is comm.finalize.return_value
    layer._deepgemm_mega_moe.apply.assert_called_once()
    args, kwargs = layer._deepgemm_mega_moe.apply.call_args
    assert args[0] is layer and args[1] is prepared and args[2:] == (None, None)
    assert kwargs["gate"] is gate
    assert kwargs["prequantized_mx"] is (None if rows_changed else mx)
    assert kwargs["image_token_mask"] is (aligned_mask if rows_changed else image_mask)
    assert ascend_forward_context._EXTRA_CTX.moe_comm_type is ctx.additional_kwargs["moe_comm_type"]


@pytest.mark.parametrize("activation_format", [None, "fp8", "fp4"])
def test_mega_mhc_and_moe_share_one_graph_op(activation_format, monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    from vllm_ascend.models.deepseek_v41.mega_mhc_moe import mega_mhc_moe

    x = torch.empty((2, 64), dtype=torch.bfloat16)
    residual = torch.empty((2, 4, 64), dtype=torch.bfloat16)
    pre = torch.empty((2, 4), dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((2, 4, 4), dtype=torch.float32)
    mx: tuple[torch.Tensor, ...] = (
        torch.empty_like(x, dtype=torch.float8_e4m3fn),
        torch.empty((2, 1), dtype=torch.int16),
    )
    if activation_format == "fp4":
        mx += (torch.empty((2, 32), dtype=torch.int8), torch.empty((2, 1), dtype=torch.int16))
    use_direct_write = activation_format is not None
    input_ids = torch.tensor([10, 20], dtype=torch.int64)
    hidden = torch.full_like(x, 1)
    calls = []

    def producer(*args, out_fp8, out_scale, out_fp4, out_fp4_scale):
        if activation_format == "fp4":
            assert out_fp4 is mx[2] and out_fp4_scale is mx[3]
        else:
            assert out_fp4 is out_fp4_scale is None
        calls.append("mhc")
        if use_direct_write:
            assert out_fp8 is mx[0] and out_scale is mx[1]
        else:
            assert out_fp8 is out_scale is None
        return residual.clone(), hidden, post.clone(), comb.clone(), pre.clone()

    def run_moe(a, b, *, input_ids, prequantized_mx, image_token_mask):
        calls.append("moe")
        assert a is b is hidden
        assert prequantized_mx is (mx if use_direct_write else None)
        assert input_ids.dtype == torch.int64
        torch.testing.assert_close(image_token_mask, torch.tensor([False, True]))
        return hidden + 1

    runner = MagicMock(side_effect=run_moe)
    runner.mega_mhc_mx_output.return_value = mx if use_direct_write else None
    monkeypatch.setattr(moe_runner, "get_layer_from_name", lambda _: runner)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.models.deepseek_v41.mega_mhc", SimpleNamespace(mega_mhc_into=producer)
    )

    def forward(x, residual, pre, post, comb, input_ids, image_mask):
        return mega_mhc_moe(
            x, residual, pre, post, comb, pre, post, comb, pre, 1e-6, 1e-6, 20, "dsv41", input_ids, image_mask
        )

    image_mask = torch.tensor([False, True])
    args = (x, residual, pre, post, comb, input_ids, image_mask)
    graph = make_fx(forward, tracing_mode="fake")(*args)
    assert [node.target for node in graph.graph.nodes if node.op == "call_function"].count(
        torch.ops.vllm_ascend.dsv41_mega_mhc_moe.default
    ) == 1
    outputs = graph(*args)
    runner.mega_mhc_mx_output.assert_called_once()
    torch.testing.assert_close(runner.mega_mhc_mx_output.call_args.args[1], image_mask)
    assert calls == ["mhc", "moe"]
    assert [t.shape for t in outputs] == [t.shape for t in (residual, x, post, comb, pre)]
    assert torch.equal(outputs[1], torch.full_like(x, 2))


@pytest.mark.parametrize("tokens", [0, 1024])
def test_large_prefill_does_not_synchronize_host(context, tokens):
    backend, config, _, dependency = context
    config.scheduler_config.max_num_batched_tokens = 1024
    adapter = backend.DeepGemmExperts(layer())
    dependency.fp8_fp4_mega_moe.reset_mock()
    stream = MagicMock()

    with (
        patch.object(torch, "npu", SimpleNamespace(current_stream=lambda: stream), create=True),
        patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_on_cpu) as quant,
        patch.dict(
            sys.modules,
            {"vllm_ascend.ops.fused_moe.moe_comm_method": SimpleNamespace(FusedExpertsResult=SimpleNamespace)},
        ),
    ):
        adapter.apply(
            layer(),
            torch.ones((tokens, 256), dtype=torch.bfloat16),
            torch.ones((tokens, 6)),
            torch.zeros((tokens, 6), dtype=torch.int32),
        )
    assert quant.call_count == int(tokens > 0)
    stream.synchronize.assert_not_called()
    stream.record_event.assert_not_called()
    dependency.fp8_fp4_mega_moe.assert_called_once()


@pytest.mark.parametrize("name,value", [("expert_placement_strategy", "round_robin"), ("use_ubatching", True)])
def test_rejects_incompatible_symmetric_buffer_scheduling(context, name, value):
    backend, config, _, dependency = context
    setattr(config.parallel_config, name, value)
    with pytest.raises(ValueError):
        backend.DeepGemmExperts(layer())
    dependency.SymmBuffer.assert_not_called()
    dependency.transform_weights_for_mega_moe.assert_not_called()


@pytest.mark.parametrize(("rl_enabled", "extra_cleanup"), [(False, True), (True, False), (True, True)])
def test_rl_extra_sleep_cleanup_is_rejected_before_allocating(context, rl_enabled, extra_cleanup):
    backend, config, _, dependency = context
    config.rl_config.enabled = rl_enabled
    config.rl_config.sleep_mode_extra_cleanup = extra_cleanup
    if rl_enabled and extra_cleanup:
        with pytest.raises(ValueError, match="DeepGEMM MegaMoE does not support RL sleep_mode_extra_cleanup"):
            backend.DeepGemmExperts(layer())
        dependency.SymmBuffer.assert_not_called()
    else:
        backend.DeepGemmExperts(layer())
        dependency.SymmBuffer.assert_called_once()


def test_shared_post_load_preserves_only_the_two_fused_linears():
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts

    original = MagicMock()
    method = SimpleNamespace(process_weights_after_loading=original)
    gate_up, down, other = (SimpleNamespace(quant_method=method) for _ in range(3))
    owner = AscendSharedExperts.__new__(AscendSharedExperts)
    owner._wrap_linear_for_megamoe_fusion(gate_up, "w1", preserve_checkpoint=True)
    owner._wrap_linear_for_megamoe_fusion(down, "w2", preserve_checkpoint=True)

    method.process_weights_after_loading(gate_up)
    method.process_weights_after_loading(layer=down)
    assert method.process_weights_after_loading(other) is original.return_value
    original.assert_called_once_with(other)


def _mock_comm_implementations(monkeypatch, moe_comm_method):
    monkeypatch.setattr(moe_comm_method, "_MoECommMethods", {})
    for impl_name in (
        "AllGatherCommImpl",
        "AlltoAllCommImpl",
        "MC2CommImpl",
        "FusedMC2CommImpl",
        "DeepGemmFusedMC2CommImpl",
    ):
        monkeypatch.setattr(
            moe_comm_method, impl_name, lambda cfg, impl_name=impl_name: SimpleNamespace(moe_config=cfg, name=impl_name)
        )


def test_w8a8_mxfp8_quantization_declares_and_packs_weights(context, monkeypatch):
    import weakref

    import vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 as w8_quant
    from vllm_ascend.ops.fused_moe import moe_comm_method
    from vllm_ascend.quantization.quant_type import QuantType

    backend, config, group, dependency = context
    config.model_config = SimpleNamespace(
        architectures=("GlmMoeDsaForCausalLM",),
        hf_text_config=SimpleNamespace(n_shared_experts=1, model_type="glm_moe_dsa"),
    )
    config.quant_config = SimpleNamespace(quant_description={"group_size": 32})
    config.parallel_config.enable_eplb = False
    monkeypatch.setattr(w8_quant, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(w8_quant, "require_mx_weight_format", lambda _: None)
    monkeypatch.setattr(w8_quant, "get_dynamic_mx_quant_scale_alg", lambda _: 0)

    scheme = w8_quant.AscendW8A8MXFP8DynamicFusedMoEMethod()
    assert scheme.deepgemm_packed_weights == DeepGemmPackedWeights(num_shared_experts=1, mma_type="fp8xfp8")

    # Verify moe_comm_method enables deepgemm_mega_moe for W8A8MXFP on Ascend 950 (32/36 Cube cores).
    group.rank_in_group = 0
    _mock_comm_implementations(monkeypatch, moe_comm_method)
    moe_cfg = SimpleNamespace(ep_size=8, ep_group=group, num_experts=256, num_local_experts=32)
    with (
        patch.object(moe_comm_method, "is_deepgemm_mega_moe_requested", return_value=True),
        patch.object(moe_comm_method, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
        patch.object(
            moe_comm_method,
            "get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda _: True),
        ),
        patch.object(torch.npu, "get_device_properties", return_value=SimpleNamespace(cube_core_num=32), create=True),
        patch.object(torch.npu, "current_device", return_value=0, create=True),
        patch.object(
            torch.distributed,
            "all_gather_object",
            side_effect=lambda peers, local, group: peers.__setitem__(slice(None), [32] * len(peers)),
        ),
    ):
        moe_comm_method.setup_moe_comm_method(
            moe_cfg, QuantType.W8A8MXFP, packed_weights=scheme.deepgemm_packed_weights
        )
    assert moe_cfg.deepgemm_mega_moe is True

    # Build a W8A8 layer with float8_e4m3fn routed weights and shared experts.
    w8_layer = torch.nn.Module()
    w8_layer.moe_config = SimpleNamespace(
        activation="silu",
        deepgemm_mega_moe=True,
        deepgemm_packed_weights=scheme.deepgemm_packed_weights,
        num_experts=256,
        num_logical_experts=256,
        num_local_experts=32,
        experts_per_token=8,
        swiglu_limit=None,
    )
    w8_layer.router = None
    w8_layer.apply_router_weight_on_input = False
    w8_layer.register_parameter(
        "w13_weight", torch.nn.Parameter(torch.zeros((32, 512, 256), dtype=torch.float8_e4m3fn), requires_grad=False)
    )
    w8_layer.register_parameter(
        "w2_weight", torch.nn.Parameter(torch.zeros((32, 256, 256), dtype=torch.float8_e4m3fn), requires_grad=False)
    )
    w8_layer.register_parameter(
        "w13_weight_scale", torch.nn.Parameter(torch.full((32, 512, 8), 127, dtype=torch.uint8), requires_grad=False)
    )
    w8_layer.register_parameter(
        "w2_weight_scale", torch.nn.Parameter(torch.full((32, 256, 8), 127, dtype=torch.uint8), requires_grad=False)
    )
    shared = shared_module(count=1)
    w8_layer._deepgemm_mega_moe_shared_experts = weakref.ref(shared)

    # Equal shapes with different MMA types need separate views of one allocation.
    w4_layer = layer(256, 8, shared_experts=1)
    w4_shared = shared_module(count=1)
    w4_layer._deepgemm_mega_moe_shared_experts = weakref.ref(w4_shared)
    w4 = backend.DeepGemmExperts(w4_layer)
    with patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.deepgemm_mega_moe": backend}):
        scheme.process_weights_after_loading(w8_layer)

    assert hasattr(w8_layer, "_deepgemm_mega_moe")
    assert w8_layer._deepgemm_mega_moe.buffer.base is w4.buffer
    assert {key[-1] for key in group._deepgemm_mega_moe_buffers} == {"fp8xfp4", "fp8xfp8"}
    assert dependency.SymmBuffer.call_args.kwargs.get("mma_type") == "fp8xfp8"
    routed_call_args = dependency.transform_weights_for_mega_moe.call_args_list[-1].args
    assert routed_call_args[0][0].dtype == torch.float8_e4m3fn
    assert routed_call_args[1][0].dtype == torch.float8_e4m3fn
    assert w8_layer._deepgemm_mega_moe.supports_mega_gate(w8_layer, MagicMock(), torch.empty((1, 256))) is False
    assert scheme.get_eplb_weight_views(w8_layer) == [
        w8_layer.w13_weight,
        w8_layer.w2_weight,
        w8_layer.w13_weight_scale,
        w8_layer.w2_weight_scale,
    ]
    with pytest.raises(RuntimeError, match="cannot restore packed DeepGEMM MXFP8 weights"):
        scheme.restore_weights_for_rl_loading(w8_layer)


def test_w8a8_rejects_unpatched_deepgemm_wheel(context):
    backend, _, _, dependency = context
    w8_layer = torch.nn.Module()
    w8_layer.moe_config = SimpleNamespace(
        activation="silu",
        deepgemm_mega_moe=True,
        deepgemm_packed_weights=DeepGemmPackedWeights(num_shared_experts=0, mma_type="fp8xfp8"),
        num_experts=256,
        num_logical_experts=256,
        num_local_experts=32,
        experts_per_token=8,
        swiglu_limit=None,
    )
    w8_layer.router = None
    w8_layer.apply_router_weight_on_input = False
    w8_layer.register_parameter(
        "w13_weight", torch.nn.Parameter(torch.zeros((32, 512, 256), dtype=torch.float8_e4m3fn), requires_grad=False)
    )
    w8_layer.register_parameter(
        "w2_weight", torch.nn.Parameter(torch.zeros((32, 256, 256), dtype=torch.float8_e4m3fn), requires_grad=False)
    )
    w8_layer.register_parameter(
        "w13_weight_scale", torch.nn.Parameter(torch.full((32, 512, 8), 127, dtype=torch.uint8), requires_grad=False)
    )
    w8_layer.register_parameter(
        "w2_weight_scale", torch.nn.Parameter(torch.full((32, 256, 8), 127, dtype=torch.uint8), requires_grad=False)
    )

    dependency.SymmBuffer.side_effect = AssertionError("Ascend MegaMoE currently supports only fp8xfp4")
    with pytest.raises(RuntimeError, match="requires a deep-gemm-ascend wheel with fp8xfp8 MegaMoE support"):
        backend.DeepGemmExperts(w8_layer)


@pytest.mark.parametrize(
    ("draft_backend", "draft_quant", "packed", "expected"),
    [
        ("deep_gemm_mega_moe", "W4A8MXFP", True, "FUSED_MC2"),
        ("deep_gemm_mega_moe", "W8A8MXFP", True, "FUSED_MC2"),
        ("deep_gemm_mega_moe_opt", "W4A8MXFP", True, "FUSED_MC2"),
        ("deep_gemm_mega_moe_opt", "W8A8MXFP", True, "MC2"),
        ("auto", "W8A8MXFP", True, "MC2"),
        ("deep_gemm_mega_moe", "W8A8MXFP", False, "MC2"),
    ],
)
def test_draft_route_follows_layer_setup(monkeypatch, draft_backend, draft_quant, packed, expected):
    import vllm_ascend.ascend_forward_context as afc
    from vllm_ascend.ops.fused_moe import moe_comm_method as comm
    from vllm_ascend.quantization.quant_type import QuantType

    _mock_comm_implementations(monkeypatch, comm)
    ep_group = SimpleNamespace(world_size=8, _deepgemm_supported=True)
    profile = SimpleNamespace(supports=lambda _: True, moe_comm_policy=afc.MoECommPolicy.CAPACITY_AND_WORLD_SIZE)
    monkeypatch.setattr(comm, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(afc, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(afc, "get_mc2_tokens_capacity", lambda: 128)
    monkeypatch.setattr(afc, "is_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "is_drafter_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "requires_per_route_post_gemm2", lambda *_: False)
    monkeypatch.setattr(afc, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=0))
    draft_model = SimpleNamespace(hf_text_config=SimpleNamespace(num_experts_per_tok=1))
    target: Any = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_experts_per_tok=1)),
        parallel_config=SimpleNamespace(
            world_size_across_dp=8, pipeline_parallel_size=1, tensor_parallel_size=1, enable_expert_parallel=True
        ),
        speculative_config=SimpleNamespace(draft_model_config=draft_model),
    )
    # Runtime inherits the target backend, even if the loader applied a draft override.
    draft: Any = SimpleNamespace(**vars(target))
    draft.model_config = draft_model
    monkeypatch.setattr(afc, "get_current_vllm_config_or_none", lambda: target)

    def setup(name, backend, quant, packed):
        moe = SimpleNamespace(ep_size=8, ep_group=ep_group, num_experts=256, num_local_experts=32)
        mma = "fp8xfp4" if quant is QuantType.W4A8MXFP else "fp8xfp8"
        weights = DeepGemmPackedWeights(0, mma_type=mma) if packed else None
        monkeypatch.setattr(comm, "is_deepgemm_mega_moe_requested", lambda: backend != "auto")
        monkeypatch.setattr(
            comm, "is_optimized_deepgemm_mega_moe_requested", lambda: backend == "deep_gemm_mega_moe_opt"
        )
        comm.setup_moe_comm_method(moe, quant, packed_weights=weights)
        afc.record_deepgemm_moe_layer(name, moe.deepgemm_mega_moe)

    target_quant = QuantType.W8A8MXFP if draft_backend == "auto" else QuantType.W4A8MXFP
    setup("target", "deep_gemm_mega_moe", target_quant, True)
    quant = getattr(QuantType, draft_quant)
    with afc.mrv2_draft_routing_context(draft):
        setup("draft", draft_backend, quant, packed)
    draft_model.draft_moe_quant_types = {"draft": quant}
    route = afc.MoECommType
    assert afc.select_moe_comm_method(128, target) is route.FUSED_MC2
    assert afc.select_draft_moe_comm_routes(128, draft) == (getattr(route, expected), {})
    if expected == "MC2":
        assert afc.select_draft_moe_comm_routes(129, draft) == (route.ALLTOALL, {})
        monkeypatch.setattr(afc, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=1))
        monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
        assert afc.select_draft_moe_comm_routes(128, draft) == (route.FUSED_MC2, {})
        monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: False)
    if not packed:
        with afc.mrv2_draft_routing_context(draft):
            setup("packed", draft_backend, quant, True)
        draft_model.draft_moe_quant_types["packed"] = quant
        assert afc.select_draft_moe_comm_routes(128, draft) == (
            route.MC2,
            {"draft": route.MC2, "packed": route.FUSED_MC2},
        )


@pytest.mark.parametrize(
    ("group_size", "w13_num_shards", "scale_alg_name", "expected_enabled"),
    [
        (32, 2, "MAX_EXPONENT", True),
        (64, 2, "MAX_EXPONENT", False),
        (32, 1, "MAX_EXPONENT", False),
        (32, 2, "CEIL", False),
    ],
)
def test_w8a8_mxfp8_deepgemm_packed_weights_preconditions(
    monkeypatch, group_size, w13_num_shards, scale_alg_name, expected_enabled
):
    from vllm_ascend.quantization.methods.w8a8 import w8a8_mxfp8 as w8_quant
    from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(n_shared_experts=1)),
        quant_config=SimpleNamespace(quant_description={"group_size": group_size}),
        parallel_config=SimpleNamespace(enable_eplb=False),
    )
    monkeypatch.setattr(w8_quant, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(w8_quant, "require_mx_weight_format", lambda _: None)
    monkeypatch.setattr(
        w8_quant, "get_dynamic_mx_quant_scale_alg", lambda _: getattr(DynamicMXQuantScaleAlg, scale_alg_name)
    )

    scheme = w8_quant.AscendW8A8MXFP8DynamicFusedMoEMethod(w13_num_shards=w13_num_shards)
    if expected_enabled:
        assert scheme.deepgemm_packed_weights == DeepGemmPackedWeights(num_shared_experts=1, mma_type="fp8xfp8")
    else:
        assert scheme.deepgemm_packed_weights is None


@pytest.mark.parametrize("shared_experts", [0, 1])
def test_w4a4_selects_fp4xfp4_and_isolates_buffer_views_and_shared_fp8(context, shared_experts):
    from vllm_ascend.quantization.quant_type import QuantType

    backend, _, group, dependency = context

    def transform_with_mma(a, b, mma_type="fp8xfp4"):
        return a, b

    def symm_buffer_with_mma(
        grp, experts, capacity, topk, hidden, intermediate, num_shared_experts=0, base=None, mma_type="fp8xfp4"
    ):
        act_dtype = torch.int8 if mma_type == "fp4xfp4" else torch.float8_e4m3fn
        act_cols = hidden // 2 if mma_type == "fp4xfp4" else hidden
        return SimpleNamespace(
            buffer=torch.empty(2048, dtype=torch.int8),
            base=base,
            num_shared_experts=num_shared_experts,
            mma_type=mma_type,
            x=torch.empty((capacity, act_cols), dtype=act_dtype),
            x_sf=torch.empty((capacity, hidden // 64), dtype=torch.int16),
            shared_l1_acts=(
                torch.empty((capacity, hidden), dtype=torch.float8_e4m3fn)
                if mma_type == "fp4xfp4" and num_shared_experts
                else None
            ),
            shared_l1_acts_sf=(
                torch.empty((capacity, hidden // 64), dtype=torch.int16)
                if mma_type == "fp4xfp4" and num_shared_experts
                else None
            ),
            topk_idx=torch.empty((capacity, topk), dtype=torch.int64),
            topk_weights=torch.empty((capacity, topk), dtype=torch.float32),
        )

    dependency.transform_weights_for_mega_moe = MagicMock(side_effect=transform_with_mma)
    dependency.transform_weights_for_mega_moe.__signature__ = __import__("inspect").signature(transform_with_mma)
    dependency.SymmBuffer = MagicMock(side_effect=symm_buffer_with_mma)
    dependency.SymmBuffer.__signature__ = __import__("inspect").signature(symm_buffer_with_mma)

    w4a8_layer = layer(shared_experts=shared_experts)
    w4a8_layer.quant_type = QuantType.W4A8MXFP
    w4a4_layer = layer(shared_experts=shared_experts)
    w4a4_layer.quant_type = QuantType.W4A4MXFP
    w4a4_layer.moe_config.deepgemm_packed_weights = DeepGemmPackedWeights(shared_experts, mma_type="fp4xfp4")

    if shared_experts:
        w4a8_shared = shared_module()
        w4a4_shared = shared_module()
        w4a8_layer._deepgemm_mega_moe_shared_experts = weakref.ref(w4a8_shared)
        w4a4_layer._deepgemm_mega_moe_shared_experts = weakref.ref(w4a4_shared)

    w4a8_adapter = backend.DeepGemmExperts(w4a8_layer)
    w4a4_adapter = backend.DeepGemmExperts(w4a4_layer)

    assert w4a8_adapter.mma_type == "fp8xfp4"
    assert w4a4_adapter.mma_type == "fp4xfp4"
    assert w4a4_adapter.buffer is not w4a8_adapter.buffer
    assert w4a4_adapter.buffer.base is w4a8_adapter.buffer
    assert len(group._deepgemm_mega_moe_buffers) == 2
    assert w4a4_adapter.input_acts.dtype == torch.int8
    assert w4a4_adapter.input_acts.shape == (128, 128)
    assert dependency.SymmBuffer.call_args.kwargs["mma_type"] == "fp4xfp4"
    assert dependency.fp8_fp4_mega_moe.call_args.kwargs["mma_type"] == "fp4xfp4"
    assert "y_fp4" not in dependency.fp8_fp4_mega_moe.call_args.kwargs
    if shared_experts:
        assert w4a4_adapter.shared_acts is w4a4_adapter.buffer.shared_l1_acts
        assert w4a4_adapter.shared_scale is w4a4_adapter.buffer.shared_l1_acts_sf
    else:
        assert w4a4_adapter.shared_acts is None
        assert w4a4_adapter.shared_scale is None
    x = torch.empty((2, w4a4_adapter.hidden), dtype=torch.bfloat16)
    mx = w4a4_adapter.mx_activation_output(x)
    assert mx is not None and len(mx) == 4
    if shared_experts:
        assert mx[0].data_ptr() == w4a4_adapter.shared_acts.data_ptr()
        assert mx[1].data_ptr() == w4a4_adapter.shared_scale.data_ptr()
    else:
        assert mx[0] is None and mx[1] is None
    assert mx[2].dtype == torch.int8 and mx[2].data_ptr() == w4a4_adapter.input_acts.data_ptr()
    assert mx[2].shape == (2, w4a4_adapter.hidden // 2)
    assert mx[3].shape == (2, w4a4_adapter.hidden // 64)


def test_supports_kwarg_reads_pybind_docstring():
    class BuiltinLike:
        __doc__ = "mega_mhc(x: torch.Tensor, y_fp4: Optional[torch.Tensor] = None) -> None"

    class LegacyBuiltin:
        __doc__ = "mega_mhc(x: torch.Tensor, shared_sf_block_m: int = 0) -> None"

    class ProseOnly:
        __doc__ = "mega_mhc(x: torch.Tensor) -> None\n\ny_fp4: documented later"

    from vllm_ascend.ops.fused_moe import deepgemm_mega_moe as backend

    assert backend._supports_kwarg(BuiltinLike(), "y_fp4") is True
    assert backend._supports_kwarg(BuiltinLike(), "y_fp4_routed_sf") is False
    assert backend._supports_kwarg(LegacyBuiltin(), "y_fp4") is False
    assert backend._supports_kwarg(ProseOnly(), "y_fp4") is False

    def python_fn(a, y_fp4=None):
        return a, y_fp4

    assert backend._supports_kwarg(python_fn, "y_fp4") is True
    assert backend._supports_kwarg(python_fn, "y_fp4_routed_sf") is False


@pytest.mark.parametrize("shared_experts", [0, 1])
@pytest.mark.parametrize("deliver", [True, False])
def test_w4a4_mhc_fp4_output_skips_external_quantization(context, shared_experts, deliver):
    backend, config, _, dependency = context
    config.enable_force_eplb = False
    adapter, item, _ = _w4a4_adapter(backend, dependency, shared_experts)
    dependency.fp8_fp4_mega_moe.reset_mock()
    adapter._quantize_activation = MagicMock()
    x = torch.ones((2, 256), dtype=torch.bfloat16)
    mx = adapter.mx_activation_output(x)
    assert mx is not None and len(mx) == 4
    sent = mx if deliver else (mx[0], mx[1], mx[2].clone(), mx[3])
    item.router = SimpleNamespace(bias_vl=None, routed_scaling_factor=1.0, eplb_state=None)
    gate = SimpleNamespace(
        weight=torch.ones((384, 256), dtype=torch.bfloat16),
        e_score_correction_bias=torch.zeros(384),
    )

    def write_gate(*args, out, **kwargs):
        out[0].fill_(0)
        out[1].fill_(0.5)

    dependency.bf16_mega_gate.side_effect = write_gate
    result_module = SimpleNamespace(FusedExpertsResult=lambda **kwargs: SimpleNamespace(**kwargs))
    with patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.moe_comm_method": result_module}):
        adapter.apply(item, x, None, None, gate=gate, prequantized_mx=sent)
    assert adapter._quantize_activation.call_count == (0 if deliver else 1)
    assert "y_fp4" not in dependency.fp8_fp4_mega_moe.call_args.kwargs


def test_w4a4_mhc_fp4_output_falls_back_without_y_fp4_support(context):
    backend, _, _, dependency = context
    adapter, _, _ = _w4a4_adapter(backend, dependency, shared_experts=1)
    adapter._mhc_supports_fp4 = False
    x = torch.empty((2, adapter.hidden), dtype=torch.bfloat16)
    assert adapter.mx_activation_output(x) is None


@pytest.mark.parametrize(
    ("doc", "expected_supported"),
    [
        ("mega_mhc(x: torch.Tensor, y_fp4: Optional[torch.Tensor] = None) -> None", False),
        (
            "mega_mhc(x: torch.Tensor, y_fp4: Optional[torch.Tensor] = None, fp8_scale_alg: int = 1) -> None",
            True,
        ),
    ],
)
def test_w4a4_mhc_fp4_requires_both_y_fp4_and_fp8_scale_alg(context, doc, expected_supported):
    backend, _, _, dependency = context

    class BuiltinMhc:
        __doc__ = doc

    dependency.mega_mhc = BuiltinMhc()
    adapter, _, _ = _w4a4_adapter(backend, dependency, shared_experts=1)
    assert adapter._mhc_supports_fp4 is expected_supported
    assert adapter.mega_mhc_fp8_scale_alg == 0
    x = torch.empty((2, adapter.hidden), dtype=torch.bfloat16)
    if expected_supported:
        mx = adapter.mx_activation_output(x)
        assert mx is not None and len(mx) == 4
    else:
        assert adapter.mx_activation_output(x) is None

    adapter_sh0, _, _ = _w4a4_adapter(backend, dependency, shared_experts=0)
    assert adapter_sh0.mega_mhc_fp8_scale_alg is None


@pytest.mark.parametrize("with_shared_fp8", [True, False])
def test_mega_mhc_moe_forwards_fp8_scale_alg_only_when_shared_fp8_present(with_shared_fp8, monkeypatch):
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    from vllm_ascend.models.deepseek_v41.mega_mhc_moe import mega_mhc_moe

    x = torch.empty((2, 64), dtype=torch.bfloat16)
    residual = torch.empty((2, 4, 64), dtype=torch.bfloat16)
    pre = torch.empty((2, 4), dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((2, 4, 4), dtype=torch.float32)
    mx = (
        torch.empty_like(x, dtype=torch.float8_e4m3fn) if with_shared_fp8 else None,
        torch.empty((2, 1), dtype=torch.int16) if with_shared_fp8 else None,
        torch.empty((2, 32), dtype=torch.int8),
        torch.empty((2, 1), dtype=torch.int16),
    )
    input_ids = torch.tensor([10, 20], dtype=torch.int64)
    image_mask = torch.tensor([False, True])
    seen_kwargs = []

    def producer(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return residual.clone(), x.clone(), post.clone(), comb.clone(), pre.clone()

    runner = MagicMock(return_value=x + 1)
    runner.mega_mhc_mx_output.return_value = mx
    runner.routed_experts = SimpleNamespace(
        _deepgemm_mega_moe=SimpleNamespace(mega_mhc_fp8_scale_alg=0 if with_shared_fp8 else None)
    )
    monkeypatch.setattr(moe_runner, "get_layer_from_name", lambda _: runner)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.models.deepseek_v41.mega_mhc", SimpleNamespace(mega_mhc_into=producer)
    )

    mega_mhc_moe(x, residual, pre, post, comb, pre, post, comb, pre, 1e-6, 1e-6, 20, "dsv41", input_ids, image_mask)
    assert len(seen_kwargs) == 1
    if with_shared_fp8:
        assert seen_kwargs[0]["fp8_scale_alg"] == 0
    else:
        assert "fp8_scale_alg" not in seen_kwargs[0]


def test_w4a4_full_mma_type_shares_views_and_mx_handoff(context):
    backend, _, _, dependency = context
    adapter, _, _ = _w4a4_adapter(backend, dependency, shared_experts=1, mma_type="fp4xfp4_full")
    assert adapter.mma_type == "fp4xfp4_full"
    assert adapter.shared_acts is adapter.buffer.shared_l1_acts
    mx = adapter.mx_activation_output(torch.empty((2, adapter.hidden), dtype=torch.bfloat16))
    assert mx is not None and mx[0] is not None and mx[2].dtype == torch.int8


@pytest.mark.parametrize("mode", ["unsupported_quant", "mismatched_mma"])
def test_w4a4_rejects_mismatched_or_unsupported_quant_type_before_loading(context, mode):
    from vllm_ascend.quantization.quant_type import QuantType

    backend, _, _, dependency = context
    item = layer()
    if mode == "unsupported_quant":
        item.quant_type = QuantType.W8A8MXFP
    else:
        item.quant_type = QuantType.W4A4MXFP
        # Packed weights still advertise fp8xfp4 while layer.quant_type is W4A4MXFP.
    with patch.object(backend, "load_deepgemm") as load, pytest.raises(ValueError):
        backend.DeepGemmExperts(item)
    load.assert_not_called()
    dependency.transform_weights_for_mega_moe.assert_not_called()


def test_w4a4_rejects_opt_pod_backend_with_clear_error(context):
    from vllm_ascend.quantization.quant_type import QuantType

    backend, config, _, dependency = context
    config.kernel_config.moe_backend = "deep_gemm_mega_moe_opt"
    item = layer()
    item.quant_type = QuantType.W4A4MXFP
    item.moe_config.deepgemm_packed_weights = DeepGemmPackedWeights(0, mma_type="fp4xfp4")

    with (
        patch.dict(sys.modules, {"deep_gemm_pod": MagicMock()}),
        pytest.raises(ValueError, match="only supports W4A8 checkpoints"),
    ):
        backend.DeepGemmExperts(item)
    dependency.SymmBuffer.assert_not_called()
    dependency.transform_weights_for_mega_moe.assert_not_called()


def test_w4a4_probes_wheel_mma_type_capability(context):
    from vllm_ascend.quantization.quant_type import QuantType

    backend, _, _, dependency = context

    def legacy_symm_buffer(group, experts, capacity, topk, hidden, intermediate, num_shared_experts, base=None):
        return SimpleNamespace()

    dependency.SymmBuffer = legacy_symm_buffer
    item = layer()
    item.quant_type = QuantType.W4A4MXFP
    item.moe_config.deepgemm_packed_weights = DeepGemmPackedWeights(0, mma_type="fp4xfp4")

    with pytest.raises(RuntimeError, match="supporting mma_type='fp4xfp4'"):
        backend.DeepGemmExperts(item)
    dependency.transform_weights_for_mega_moe.assert_not_called()


@pytest.mark.parametrize("shared_experts", [0, 1])
def test_w4a4_apply_quantizes_fp4_and_optional_shared_fp8_with_rint(context, shared_experts):
    from vllm_ascend.quantization.quant_type import QuantType

    backend, _, _, dependency = context

    def symm_buffer_with_mma(
        grp, experts, capacity, topk, hidden, intermediate, num_shared_experts=0, base=None, mma_type="fp8xfp4"
    ):
        return SimpleNamespace(
            buffer=torch.empty(2048, dtype=torch.int8),
            base=base,
            num_shared_experts=num_shared_experts,
            x=torch.empty((capacity, hidden // 2), dtype=torch.int8),
            x_sf=torch.empty((capacity, hidden // 64), dtype=torch.int16),
            shared_l1_acts=torch.empty((capacity, hidden), dtype=torch.float8_e4m3fn) if num_shared_experts else None,
            shared_l1_acts_sf=torch.empty((capacity, hidden // 64), dtype=torch.int16) if num_shared_experts else None,
            topk_idx=torch.empty((capacity, topk), dtype=torch.int64),
            topk_weights=torch.empty((capacity, topk), dtype=torch.float32),
        )

    dependency.transform_weights_for_mega_moe = lambda a, b, mma_type="fp8xfp4": (a, b)
    dependency.SymmBuffer = symm_buffer_with_mma
    item = layer(shared_experts=shared_experts)
    item.quant_type = QuantType.W4A4MXFP
    item.moe_config.deepgemm_packed_weights = DeepGemmPackedWeights(shared_experts, mma_type="fp4xfp4")
    if shared_experts:
        shared = shared_module(count=shared_experts)
        item._deepgemm_mega_moe_shared_experts = weakref.ref(shared)

    adapter = backend.DeepGemmExperts(item)
    dependency.fp8_fp4_mega_moe.reset_mock()

    fp4_dtype = getattr(backend.torch_npu, "float4_e2m1fn_x2", torch.uint8)
    quant_calls = []

    def fake_mx_quant(x, *, dst_type, round_mode=None, scale_alg=None):
        quant_calls.append((dst_type, round_mode, scale_alg))
        rows, hidden = x.shape
        cols = hidden // 2 if dst_type == fp4_dtype else hidden
        fill = 0x5A if dst_type == fp4_dtype else 0x3C
        q = torch.full((rows, cols), fill, dtype=torch.uint8)
        if dst_type != fp4_dtype:
            q = q.view(dst_type)
        sf = torch.full((rows, hidden // 64, 2), 127 if dst_type == fp4_dtype else 128, dtype=torch.uint8)
        return q, sf

    x = torch.ones((2, 256), dtype=torch.bfloat16)
    weights = torch.full((2, 6), 0.25)
    indices = torch.tensor([[0, 48, 96, 144, 192, 240]] * 2, dtype=torch.int32)
    result_module = SimpleNamespace(FusedExpertsResult=lambda **kwargs: SimpleNamespace(**kwargs))

    with (
        patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=fake_mx_quant),
        patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.moe_comm_method": result_module}),
    ):
        adapter.apply(item, x, weights, indices)

    expected_calls = [(fp4_dtype, "rint", None)]
    if shared_experts:
        expected_calls.append((torch.float8_e4m3fn, "rint", 0))
    assert quant_calls == expected_calls
    assert torch.all(adapter.buffer.x[:2].view(torch.uint8) == 0x5A)
    assert torch.all(adapter.buffer.x_sf[:2].view(torch.uint8) == 127)
    if shared_experts:
        assert torch.all(adapter.buffer.shared_l1_acts[:2].view(torch.uint8) == 0x3C)
        assert torch.all(adapter.buffer.shared_l1_acts_sf[:2].view(torch.uint8) == 128)
    assert dependency.fp8_fp4_mega_moe.call_args.kwargs["mma_type"] == "fp4xfp4"
    assert "y_fp4" not in dependency.fp8_fp4_mega_moe.call_args.kwargs


@pytest.mark.parametrize("declared_by_adapter", [True, False])
def test_runner_prefers_model_adapter_packed_weight_declaration(declared_by_adapter):
    from vllm_ascend.ops.fused_moe import fused_moe

    adapter_layout = DeepGemmPackedWeights(1, mma_type="fp4xfp4")
    scheme_layout = DeepGemmPackedWeights(2)
    routed_experts = SimpleNamespace(
        deepgemm_packed_weights=adapter_layout if declared_by_adapter else None,
        quant_method=SimpleNamespace(quant_method=SimpleNamespace(deepgemm_packed_weights=scheme_layout)),
    )
    resolved = fused_moe._resolve_deepgemm_packed_weights(routed_experts)
    assert resolved is (adapter_layout if declared_by_adapter else scheme_layout)


@pytest.mark.parametrize(
    ("mma_type", "shared_experts"),
    [("fp8xfp4", 0), ("fp4xfp4", 0), ("fp4xfp4", 1), ("fp4xfp4_full", 0), ("fp4xfp4_full", 1)],
)
def test_quantize_activation_uses_single_pass_kernel_when_available(context, mma_type, shared_experts):
    backend, _, _, dependency = context
    quantize = MagicMock()
    dependency.bf16_mx_quant_into = quantize
    if mma_type == "fp8xfp4":
        adapter = backend.DeepGemmExperts(layer(hidden=512))
    else:
        adapter, _, _ = _w4a4_adapter(backend, dependency, shared_experts, mma_type, hidden=512)

    # Construction precompiles the meta-tensor specialization under dry-run.
    meta_call = quantize.call_args
    assert meta_call is not None and meta_call.args[0].is_meta
    assert meta_call.args[0].shape == (0, 512)
    quantize.reset_mock()

    x = torch.zeros((3, 512), dtype=torch.bfloat16)
    with patch.object(backend.torch_npu, "npu_dynamic_mx_quant") as legacy:
        adapter._quantize_activation(x, 3)
    legacy.assert_not_called()
    quantize.assert_called_once()
    assert quantize.call_args.args[0] is x
    kwargs = quantize.call_args.kwargs
    if mma_type == "fp8xfp4":
        assert kwargs["y_fp8"].data_ptr() == adapter.input_acts.data_ptr()
        assert kwargs["y_fp8"].shape == (3, 512)
        assert kwargs["y_fp8_sf"].data_ptr() == adapter.input_scale.data_ptr()
        assert kwargs["y_fp8_sf"].shape == (3, 8)
        assert kwargs["fp8_scale_alg"] == 0
    else:
        assert kwargs["y_fp4"].data_ptr() == adapter.input_acts.data_ptr()
        assert kwargs["y_fp4"].shape == (3, 256)
        assert kwargs["y_fp4_sf"].data_ptr() == adapter.input_scale.data_ptr()
        assert kwargs["y_fp4_sf"].shape == (3, 8)
        if shared_experts:
            assert kwargs["y_fp8"].data_ptr() == adapter.shared_acts.data_ptr()
            assert kwargs["y_fp8_sf"].data_ptr() == adapter.shared_scale.data_ptr()
            assert kwargs["fp8_scale_alg"] == adapter._shared_fp8_scale_alg
        else:
            assert kwargs["y_fp8"] is None and kwargs["y_fp8_sf"] is None


def test_quantize_activation_falls_back_for_old_wheel_and_ineligible_input(context):
    backend, _, _, dependency = context
    x = torch.zeros((2, 512), dtype=torch.bfloat16)
    adapter = backend.DeepGemmExperts(layer(hidden=512))
    with patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_on_cpu) as legacy:
        adapter._quantize_activation(x, 2)
    legacy.assert_called_once()

    dependency.bf16_mx_quant_into = MagicMock()
    adapter = backend.DeepGemmExperts(layer(hidden=512))
    dependency.bf16_mx_quant_into.reset_mock()
    non_contiguous = torch.zeros((512, 2), dtype=torch.bfloat16).t()
    assert not non_contiguous.is_contiguous()
    with patch.object(backend.torch_npu, "npu_dynamic_mx_quant", side_effect=_quantize_on_cpu) as legacy:
        adapter._quantize_activation(non_contiguous, 2)
    dependency.bf16_mx_quant_into.assert_not_called()
    legacy.assert_called_once()


@pytest.mark.parametrize("shared_experts", [0, 1])
def test_full_fp4_forwards_mma_type_and_shares_w4a4_activation_paths(context, shared_experts):
    backend, _, _, dependency = context
    adapter, item, dependency = _w4a4_adapter(backend, dependency, shared_experts, mma_type="fp4xfp4_full", hidden=512)

    assert adapter.mma_type == "fp4xfp4_full"
    dependency._C.get_mega_moe_layout_offsets.assert_called_once_with(2, 2, 1, 1, 512, 512, "fp4xfp4_full", "swiglu", 0)
    assert dependency.transform_weights_for_mega_moe.call_args.kwargs["mma_type"] == "fp4xfp4_full"
    assert dependency.SymmBuffer.call_args.kwargs["mma_type"] == "fp4xfp4_full"
    assert dependency.fp8_fp4_mega_moe.call_args.kwargs["mma_type"] == "fp4xfp4_full"
    assert (adapter.shared_acts is not None) == bool(shared_experts)
    assert adapter.mega_mhc_fp8_scale_alg == (0 if shared_experts else None)


def test_full_fp4_rejects_incompatible_wheel_and_w4a8_layer(context):
    from vllm_ascend.quantization.quant_type import QuantType

    backend, _, _, dependency = context

    def transform(a, b, mma_type="fp8xfp4"):
        return a, b

    def symm_buffer_with_mma(
        grp, experts, capacity, topk, hidden, intermediate, num_shared_experts=0, base=None, mma_type="fp8xfp4"
    ):
        return SimpleNamespace()

    dependency.transform_weights_for_mega_moe = MagicMock(side_effect=transform)
    dependency.transform_weights_for_mega_moe.__signature__ = inspect.signature(transform)
    dependency.SymmBuffer = MagicMock(side_effect=symm_buffer_with_mma)
    dependency.SymmBuffer.__signature__ = inspect.signature(symm_buffer_with_mma)
    dependency._C.get_mega_moe_layout_offsets.side_effect = RuntimeError("Assertion error: unsupported mma_type")

    item = layer(shared_experts=0, hidden=512)
    item.quant_type = QuantType.W4A4MXFP
    item.moe_config.deepgemm_packed_weights = DeepGemmPackedWeights(0, mma_type="fp4xfp4_full")
    with pytest.raises(RuntimeError, match="built with fp4xfp4_full support"):
        backend.DeepGemmExperts(item)
    dependency.transform_weights_for_mega_moe.assert_not_called()

    # W4A8 layer must reject fp4xfp4_full packed weights before probing the wheel.
    dependency._C.get_mega_moe_layout_offsets.side_effect = None
    w4a8_item = layer(shared_experts=0, hidden=512)
    w4a8_item.quant_type = QuantType.W4A8MXFP
    w4a8_item.moe_config.deepgemm_packed_weights = DeepGemmPackedWeights(0, mma_type="fp4xfp4_full")
    with pytest.raises(ValueError, match="does not match layer quant_type W4A8MXFP"):
        backend.DeepGemmExperts(w4a8_item)

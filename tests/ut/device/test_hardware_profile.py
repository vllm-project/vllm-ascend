# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from typing import cast

import pytest
import torch

from vllm_ascend.device.device_config import get_device_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import (
    AttentionBackendFamily,
    CPUBindingMode,
    DeviceAdaptorFamily,
    DeviceAddressingMode,
    FlashAttentionNpu3Model,
    HardwareCapability,
    MoECommPolicy,
    QuantizationBackendFamily,
    WeightFormat,
    WeightLayoutPolicy,
    get_current_hardware_profile,
    get_hardware_profile,
)

_STANDARD_CAPABILITIES = frozenset(
    {
        HardwareCapability.AUTO_ENABLE_CUSTOM_OPS,
        HardwareCapability.ATB_EXTENSIONS,
        HardwareCapability.ATB_WARMUP,
        HardwareCapability.BGMV_SGMV_META_REGISTRATION,
        HardwareCapability.ADD_RMS_NORM_BIAS_OP,
        HardwareCapability.FLA_GDN_PREFILL,
        HardwareCapability.FLA_GDN_RECURRENT_FUSION,
        HardwareCapability.FUSED_ROTARY_MUL_INTERLEAVE,
        HardwareCapability.FUSED_SWIGLU_TUNING_ARGS,
        HardwareCapability.GRAPH_MM_REDUCE_SCATTER_FUSION,
        HardwareCapability.GRAPH_MULS_ADD_FUSION,
        HardwareCapability.GRAPH_NORM_QUANT_FUSION,
        HardwareCapability.GRAPH_QKV_NORM_ROPE_FUSION,
        HardwareCapability.INPLACE_PARTIAL_ROTARY_MUL_NEGATE_SIN,
        HardwareCapability.IRQ_CPU_RESERVATION,
        HardwareCapability.LORA_CUSTOM_OPS,
        HardwareCapability.MC2_HIERARCHY_COMM,
        HardwareCapability.MOE_GATING_TOP_K_HASH_VISION,
        HardwareCapability.NPUGRAPH_EX,
        HardwareCapability.PAGED_ATTENTION,
        HardwareCapability.RUNTIME_CUSTOM_OPS,
        HardwareCapability.SFA_NOPE_PROLOG_V3,
        HardwareCapability.SCATTER_ND_CACHE_STORE,
        HardwareCapability.SCATTER_ND_STRIDED_CACHE_STORE,
        HardwareCapability.STANDARD_MAMBA_PATCH,
        HardwareCapability.STANDARD_WORKER_PATCHES,
        HardwareCapability.TRITON_BATCH_MEMCPY,
        HardwareCapability.TURBOQUANT_4BIT_NC_CACHE,
    }
)

_EXPECTED_CAPABILITIES = {
    AscendDeviceType.A2: _STANDARD_CAPABILITIES
    | {
        HardwareCapability.CANN_MEGAMOE,
        HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE,
        HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION,
        HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION,
        HardwareCapability.MM_REDUCE_SCATTER_BF16,
        HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK,
        HardwareCapability.RMS_NORM_CAST,
        HardwareCapability.NPU_TOP_K_TOP_P,
        HardwareCapability.FLASH_ATTN_NPU_3,
        HardwareCapability.QFA_INT8_PAGED_ATTENTION,
        HardwareCapability.FUSED_CATEGORICAL_SAMPLING,
    },
    AscendDeviceType.A3: _STANDARD_CAPABILITIES
    | {
        HardwareCapability.GMM1_SITU_QUANT_MSD,
        HardwareCapability.ENGRAM_LOCAL_HOST_VMM,
        HardwareCapability.ENGRAM_ROTATED_GATE,
        HardwareCapability.KDA_INT8_QUANT_OVERLAP,
        HardwareCapability.KIMI_DECODE_FUSED_OPS,
        HardwareCapability.KDA_CHUNKED_VERIFY,
        HardwareCapability.NATIVE_INT8_SPARSE,
        HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE,
        HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION,
        HardwareCapability.RMS_NORM_DYNAMIC_QUANT,
        HardwareCapability.CANN_MEGAMOE,
        HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION,
        HardwareCapability.MC2_FULLMESH_V2_COMM,
        HardwareCapability.MM_REDUCE_SCATTER_BF16,
        HardwareCapability.RMS_NORM_CAST,
        HardwareCapability.FLASH_ATTN_NPU_3,
        HardwareCapability.GLM_DSA_PACKED_INT8_QSFA,
        HardwareCapability.QFA_INT8_PAGED_ATTENTION,
        HardwareCapability.MOE_DISPATCH_EXTRA_ARGS,
        HardwareCapability.NPU_TOP_K_TOP_P,
        HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK,
        HardwareCapability.FUSED_CATEGORICAL_SAMPLING,
    },
    AscendDeviceType._310P: frozenset(
        {
            HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS,
            HardwareCapability.DISTRIBUTED_COMMUNICATION_ADAPTATION,
            HardwareCapability.FUSED_MOE_COMPATIBILITY,
            HardwareCapability.FUSED_SWIGLU_TUNING_ARGS,
            HardwareCapability.GDN_COMPATIBILITY,
            HardwareCapability.IRQ_CPU_RESERVATION,
            HardwareCapability.LORA_CUSTOM_OPS,
            HardwareCapability.NPU_TOP_K_TOP_P,
            HardwareCapability.RC_DEVICE_DISCOVERY,
            HardwareCapability.RUNTIME_CUSTOM_OPS,
        }
    ),
    AscendDeviceType.A5: frozenset(
        {
            HardwareCapability.AUTO_ENABLE_CUSTOM_OPS,
            HardwareCapability.SCATTER_ND_CACHE_STORE,
            HardwareCapability.SCATTER_ND_FP8_CACHE_STORE,
            HardwareCapability.CANN_MEGAMOE,
            HardwareCapability.CANN_MEGAMOE_MXFP,
            HardwareCapability.DEEPGEMM_MEGA_MOE,
            HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION,
            HardwareCapability.CHUNKED_PREFILL_PHASE_SPLIT,
            HardwareCapability.DEVICE_LENGTH_FLASH_ATTN,
            HardwareCapability.FLASH_ATTN_NPU_3,
            HardwareCapability.CLUSTER_CPU_TOPOLOGY,
            HardwareCapability.DSA_C128_STATE_SMALL_BLOCK_SIZES,
            HardwareCapability.DSV4_COMPRESSED_CACHE,
            HardwareCapability.DSV41_PACKED_CACHE,
            HardwareCapability.CROSS_DP_HBM_ENGRAM,
            HardwareCapability.ENGRAM_UNROTATED_GATE,
            HardwareCapability.ENGRAM_MXFP8,
            HardwareCapability.DEEPGEMM_MEGA_MHC,
            HardwareCapability.DYNAMIC_MX_QUANT_FUSION,
            HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE,
            HardwareCapability.ADD_RMS_NORM_BIAS_OP,
            HardwareCapability.FLA_GDN_PREFILL,
            HardwareCapability.FLA_GDN_RECURRENT_FUSION,
            HardwareCapability.FLA_GDN_PREFILL_CHUNK32,
            HardwareCapability.FP8_ATTENTION,
            HardwareCapability.HISPARSE_C8_OVERLAP,
            HardwareCapability.INDEXER_QUANT_CACHE,
            HardwareCapability.FUSED_ROTARY_MUL_INTERLEAVE,
            HardwareCapability.GRAPH_MM_REDUCE_SCATTER_FUSION,
            HardwareCapability.GRAPH_MULS_ADD_FUSION,
            HardwareCapability.GRAPH_NORM_QUANT_FUSION,
            HardwareCapability.KIMI_DECODE_FUSED_OPS,
            HardwareCapability.LOCAL_KV_COMM_RESOURCE,
            HardwareCapability.LORA_CUSTOM_OPS,
            HardwareCapability.MC2_HIERARCHY_COMM,
            HardwareCapability.MLA_FLASH,
            HardwareCapability.MLAPO_NATIVE_WEIGHTS,
            HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE,
            HardwareCapability.MM_REDUCE_SCATTER_AI_CPU_INFERENCE,
            HardwareCapability.MM_REDUCE_SCATTER_BF16,
            HardwareCapability.MOE_DISPATCH_EXTRA_ARGS,
            HardwareCapability.MOE_DISPATCH_SHARED_EXPERT_ARGS,
            HardwareCapability.MOE_GATING_TOP_K_HASH_VISION,
            HardwareCapability.NPUGRAPH_EX,
            HardwareCapability.NPU_TOP_K_TOP_P,
            HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK,
            HardwareCapability.RUNTIME_CUSTOM_OPS,
            HardwareCapability.STANDARD_MAMBA_PATCH,
            HardwareCapability.STANDARD_WORKER_PATCHES,
            HardwareCapability.SWIGLU_OAI_MX_QUANT,
            HardwareCapability.SUPPORT_TILELANG,
            HardwareCapability.TRITON_BATCH_MEMCPY,
            HardwareCapability.UNRESTRICTED_MLAPO,
        }
    ),
    AscendDeviceType.A6: frozenset(
        {
            HardwareCapability.AUTO_ENABLE_CUSTOM_OPS,
            HardwareCapability.CLUSTER_CPU_TOPOLOGY,
            HardwareCapability.DSA_C128_STATE_SMALL_BLOCK_SIZES,
            HardwareCapability.DSV4_COMPRESSED_CACHE,
            HardwareCapability.DYNAMIC_MX_QUANT_FUSION,
            HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE,
            HardwareCapability.FLA_GDN_PREFILL,
            HardwareCapability.FLA_GDN_RECURRENT_FUSION,
            HardwareCapability.FP8_ATTENTION,
            HardwareCapability.FUSED_ROTARY_MUL_INTERLEAVE,
            HardwareCapability.INDEXER_QUANT_CACHE,
            HardwareCapability.KV_QUANT_SPARSE_FLASH_ATTENTION_DELIVERED,
            HardwareCapability.LIGHTNING_INDEXER_DELIVERED,
            HardwareCapability.MHC_DELIVERED,
            HardwareCapability.RUNTIME_CUSTOM_OPS,
            HardwareCapability.SPARSE_FLASH_ATTENTION_DELIVERED,
            HardwareCapability.STANDARD_MAMBA_PATCH,
            HardwareCapability.STANDARD_WORKER_PATCHES,
            HardwareCapability.SWIGLU_GROUP_QUANT_DELIVERED,
        }
    ),
}


_STANDARD_WEIGHT_FORMATS = frozenset({WeightFormat.BF16, WeightFormat.FP16, WeightFormat.INT8})
_INT4_WEIGHT_FORMATS = _STANDARD_WEIGHT_FORMATS | {WeightFormat.INT4}
_FP8_WEIGHT_FORMATS = _INT4_WEIGHT_FORMATS | {
    WeightFormat.FP8,
    WeightFormat.HIF8,
    WeightFormat.MXFP8,
    WeightFormat.MXFP4,
}
_EXPECTED_WEIGHT_FORMATS = {
    AscendDeviceType.A2: _INT4_WEIGHT_FORMATS,
    AscendDeviceType.A3: _INT4_WEIGHT_FORMATS,
    AscendDeviceType._310P: _STANDARD_WEIGHT_FORMATS,
    AscendDeviceType.A5: _FP8_WEIGHT_FORMATS,
    AscendDeviceType.A6: _FP8_WEIGHT_FORMATS,
}


@pytest.mark.parametrize(
    (
        "device_type",
        "attention_backend_family",
        "cpu_binding_mode",
        "default_worker_cls",
        "device_adaptor_family",
        "device_addressing_mode",
        "weight_layout_policy",
        "moe_comm_policy",
        "quantization_backend_family",
        "native_weight_formats",
    ),
    [
        (
            AscendDeviceType.A2,
            AttentionBackendFamily.STANDARD,
            CPUBindingMode.TOPO_AFFINITY,
            "vllm_ascend.worker.worker.NPUWorker",
            DeviceAdaptorFamily.STANDARD,
            DeviceAddressingMode.DIRECT,
            WeightLayoutPolicy.CONFIGURABLE,
            MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY,
            QuantizationBackendFamily.STANDARD,
            _INT4_WEIGHT_FORMATS,
        ),
        (
            AscendDeviceType.A3,
            AttentionBackendFamily.STANDARD,
            CPUBindingMode.GLOBAL_SLICE,
            "vllm_ascend.worker.worker.NPUWorker",
            DeviceAdaptorFamily.STANDARD,
            DeviceAddressingMode.DUAL_CHIP_CARD,
            WeightLayoutPolicy.CONFIGURABLE,
            MoECommPolicy.FUSED_OR_CAPACITY,
            QuantizationBackendFamily.STANDARD,
            _INT4_WEIGHT_FORMATS,
        ),
        (
            AscendDeviceType._310P,
            AttentionBackendFamily.COMPATIBILITY,
            CPUBindingMode.TOPO_AFFINITY,
            "vllm_ascend._310p.worker_310p.NPUWorker310",
            DeviceAdaptorFamily.COMPATIBILITY,
            DeviceAddressingMode.DIRECT,
            WeightLayoutPolicy.FORCE_NZ,
            MoECommPolicy.ALLGATHER,
            QuantizationBackendFamily.COMPATIBILITY,
            _STANDARD_WEIGHT_FORMATS,
        ),
        (
            AscendDeviceType.A5,
            AttentionBackendFamily.STANDARD,
            CPUBindingMode.TOPO_AFFINITY,
            "vllm_ascend.worker.worker.NPUWorker",
            DeviceAdaptorFamily.FP8_OPTIMIZED,
            DeviceAddressingMode.DIRECT,
            WeightLayoutPolicy.CONFIGURABLE,
            MoECommPolicy.CAPACITY_AND_WORLD_SIZE,
            QuantizationBackendFamily.STANDARD,
            _FP8_WEIGHT_FORMATS,
        ),
        (
            AscendDeviceType.A6,
            AttentionBackendFamily.STANDARD,
            CPUBindingMode.TOPO_AFFINITY,
            "vllm_ascend.worker.worker.NPUWorker",
            DeviceAdaptorFamily.FP8_OPTIMIZED,
            DeviceAddressingMode.DIRECT,
            WeightLayoutPolicy.CONFIGURABLE,
            MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY,
            QuantizationBackendFamily.STANDARD,
            _FP8_WEIGHT_FORMATS,
        ),
    ],
)
def test_hardware_profile_implementation_matrix(
    device_type: AscendDeviceType,
    attention_backend_family: AttentionBackendFamily,
    cpu_binding_mode: CPUBindingMode,
    default_worker_cls: str,
    device_adaptor_family: DeviceAdaptorFamily,
    device_addressing_mode: DeviceAddressingMode,
    weight_layout_policy: WeightLayoutPolicy,
    moe_comm_policy: MoECommPolicy,
    quantization_backend_family: QuantizationBackendFamily,
    native_weight_formats: frozenset[WeightFormat],
) -> None:
    profile = get_hardware_profile(device_type)

    assert profile._device_type is device_type
    assert profile.attention_backend_family is attention_backend_family
    assert profile.cpu_binding_mode is cpu_binding_mode
    assert profile.default_worker_cls == default_worker_cls
    assert profile.device_adaptor_family is device_adaptor_family
    assert profile.device_addressing_mode is device_addressing_mode
    assert profile.weight_layout_policy is weight_layout_policy
    assert profile.moe_comm_policy is moe_comm_policy
    assert profile.quantization_backend_family is quantization_backend_family
    assert profile.native_weight_formats == native_weight_formats


@pytest.mark.parametrize("device_type", list(AscendDeviceType))
def test_hardware_profile_capability_matrix(device_type: AscendDeviceType) -> None:
    profile = get_hardware_profile(device_type)
    expected_capabilities = _EXPECTED_CAPABILITIES[device_type]
    expected_weight_formats = _EXPECTED_WEIGHT_FORMATS[device_type]

    assert profile.capabilities == expected_capabilities
    for capability in HardwareCapability:
        assert profile.supports(capability) is (capability in expected_capabilities)

    assert profile.native_weight_formats == expected_weight_formats
    for weight_format in WeightFormat:
        assert profile.supports_weight_format(weight_format) is (weight_format in expected_weight_formats)


@pytest.mark.parametrize(
    "device_type,expected_min_query_len",
    [
        (AscendDeviceType.A2, None),
        (AscendDeviceType.A3, None),
        (AscendDeviceType.A5, None),
        (AscendDeviceType.A6, None),
        (AscendDeviceType._310P, None),
    ],
)
def test_gdn_fixed_spec_recurrent_fallback_policy(device_type, expected_min_query_len):
    profile = get_hardware_profile(device_type)
    assert profile.gdn_fixed_spec_recurrent_fallback_min_query_len == expected_min_query_len


@pytest.mark.parametrize(
    "device_type,expected_min_rows",
    [
        (AscendDeviceType.A2, 2048),
        (AscendDeviceType.A3, 2048),
        (AscendDeviceType.A5, 1024),
    ],
)
def test_qwen4exp_hc_gate_mix_row_block_threshold(device_type, expected_min_rows):
    profile = get_hardware_profile(device_type)
    assert profile.qwen4exp_hc_gate_mix_row_block_min_rows == expected_min_rows


@pytest.mark.parametrize(
    "device_type,expected_precision",
    [
        (AscendDeviceType.A2, 0),
        (AscendDeviceType.A3, 0),
        (AscendDeviceType.A5, 1),
        (AscendDeviceType.A6, 0),
        (AscendDeviceType._310P, 0),
    ],
)
def test_minimax_m3_gbsa_bf16_softmax_precision_policy(device_type, expected_precision):
    assert get_hardware_profile(device_type).minimax_m3_gbsa_bf16_softmax_precision == expected_precision


def test_current_hardware_profile_uses_device_config() -> None:
    expected_profile = get_hardware_profile(get_device_config()._device_type)

    assert get_current_hardware_profile() is expected_profile


def test_current_hardware_profile_is_dynamo_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    # CPU UTs expose a mocked NPU backend that is not importable as
    # ``torch.npu``. Keep accelerator stream discovery out of this test so it
    # only exercises hardware-profile tracing.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    def use_profile_capability(value: torch.Tensor) -> torch.Tensor:
        if get_current_hardware_profile().supports(HardwareCapability.RUNTIME_CUSTOM_OPS):
            return value + 1
        return value

    value = torch.ones(1)
    expected = use_profile_capability(value)
    compiled = torch.compile(use_profile_capability, backend="eager", fullgraph=True)

    assert torch.equal(compiled(value), expected)


def test_unknown_device_type_is_rejected() -> None:
    unknown_device_type = cast(AscendDeviceType, object())

    with pytest.raises(RuntimeError, match="No hardware profile is registered"):
        get_hardware_profile(unknown_device_type)


def test_every_device_type_has_a_profile() -> None:
    for device_type in AscendDeviceType:
        assert get_hardware_profile(device_type)._device_type is device_type


@pytest.mark.parametrize(
    ("device_type", "models"),
    [
        (AscendDeviceType.A2, frozenset({FlashAttentionNpu3Model.MINIMAX, FlashAttentionNpu3Model.QWEN})),
        (
            AscendDeviceType.A3,
            frozenset({FlashAttentionNpu3Model.MINIMAX, FlashAttentionNpu3Model.QWEN, FlashAttentionNpu3Model.QWEN3}),
        ),
        (AscendDeviceType.A5, frozenset({FlashAttentionNpu3Model.STEP5})),
        (AscendDeviceType.A6, frozenset()),
        (AscendDeviceType._310P, frozenset()),
    ],
)
def test_flash_attn_npu_3_supported_models(device_type, models) -> None:
    profile = get_hardware_profile(device_type)
    assert profile.flash_attn_npu_3_models == models
    assert profile.supports(HardwareCapability.FLASH_ATTN_NPU_3) == bool(models)


def test_a6_sparse_flash_attention_op_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from vllm_ascend.device import device_op

    delivered_sfa = object()
    delivered_qsfa = object()
    custom_sfa = object()
    custom_qsfa = object()
    monkeypatch.setattr(
        device_op,
        "cann_transformer_ops",
        lambda: SimpleNamespace(
            sparse_flash_attention=delivered_sfa,
            kv_quant_sparse_flash_attention=delivered_qsfa,
        ),
    )
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", custom_sfa, raising=False)
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_kv_quant_sparse_flash_attention_vllm",
        custom_qsfa,
        raising=False,
    )

    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A6))
    assert device_op.get_sparse_flash_attention_op() is delivered_sfa
    assert device_op.get_kv_quant_sparse_flash_attention_op() is delivered_qsfa

    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    assert device_op.get_sparse_flash_attention_op() is custom_sfa
    assert device_op.get_kv_quant_sparse_flash_attention_op() is custom_qsfa


def test_a6_bf16_lightning_indexer_delivered_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vllm_ascend.device import device_op

    metadata_tensor = torch.zeros(1024, dtype=torch.int32)
    expected_indices = torch.zeros((2, 1, 16), dtype=torch.int32)
    li_meta_op = MagicMock(return_value=metadata_tensor)
    li_op = MagicMock(return_value=(expected_indices, None))

    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A6))
    monkeypatch.setattr(
        device_op,
        "cann_transformer_ops",
        lambda: SimpleNamespace(lightning_indexer_metadata=li_meta_op, lightning_indexer=li_op),
    )

    q_li = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    k_cache = torch.zeros((2, 16, 1, 8), dtype=torch.bfloat16)
    weights = torch.ones((2, 4), dtype=torch.bfloat16)
    attn_metadata = SimpleNamespace(block_table=torch.zeros((1, 2), dtype=torch.int32))
    actual_q = torch.tensor([2], dtype=torch.int32)
    actual_k = torch.tensor([2], dtype=torch.int32)

    out = device_op.A5DeviceAdaptor.indexer_select_post_process(
        q_li,
        None,
        None,
        weights,
        (k_cache,),
        0,
        1,
        attn_metadata,
        actual_q,
        actual_k,
        False,
        False,
        True,
        topk=16,
    )
    assert out is expected_indices
    li_meta_op.assert_called_once()
    assert li_meta_op.call_args.kwargs["layout_k"] == "PA_BBND"
    assert li_meta_op.call_args.kwargs["num_heads_q"] == 4
    assert li_meta_op.call_args.kwargs["num_heads_k"] == 1
    li_op.assert_called_once()
    assert li_op.call_args.kwargs["metadata"] is metadata_tensor
    assert li_op.call_args.kwargs["return_value"] == 0


def test_a6_swiglu_group_quant_delivered_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import MagicMock

    import torch_npu

    from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4

    gmm_out = torch.zeros((2, 16), dtype=torch.bfloat16)
    quant_out = torch.zeros((2, 8), dtype=torch.uint8)
    scale_out = torch.ones((2, 1), dtype=torch.uint8)
    delivered_op = MagicMock(return_value=(quant_out, scale_out, None))
    fake_mod = ModuleType("cann_ops_nn")
    fake_mod.swiglu_group_quant = delivered_op  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cann_ops_nn", fake_mod)
    monkeypatch.setattr(w4a8_mxfp4, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A6))
    monkeypatch.setattr(w4a8_mxfp4, "maybe_normalize_mxfp_scale_layout", lambda s: s)
    monkeypatch.setattr(w4a8_mxfp4, "dispose_tensor", lambda _t: None)
    monkeypatch.setattr(torch_npu, "npu_grouped_matmul", lambda **_kw: [gmm_out], raising=False)
    monkeypatch.setattr(torch_npu, "float8_e8m0fnu", torch.uint8, raising=False)
    monkeypatch.setattr(torch_npu, "float4_e2m1fn_x2", torch.uint8, raising=False)

    method = w4a8_mxfp4.AscendW4A8MXFPDynamicFusedMoEMethod.__new__(w4a8_mxfp4.AscendW4A8MXFPDynamicFusedMoEMethod)
    method.group_size = 32
    method._quant_hidden_states = lambda h, _s: (h, None)  # type: ignore[method-assign]
    method._get_mlp_weights = lambda _layer: ([None], [None], None, None)  # type: ignore[method-assign]
    mlp_input = SimpleNamespace(
        hidden_states=torch.zeros((2, 16), dtype=torch.bfloat16),
        dynamic_scale=None,
        layer=object(),
        activation=w4a8_mxfp4.MoEActivation.SILU,
        group_list=torch.tensor([2], dtype=torch.int64),
        group_list_type=0,
        swiglu_limit=0.0,
    )

    out, scale = method.apply_gmm1_act_quant(mlp_input)
    assert out is quant_out
    assert scale is scale_out
    delivered_op.assert_called_once()
    assert delivered_op.call_args.kwargs["dst_type"] == 292
    assert delivered_op.call_args.kwargs["quant_mode"] == 1
    assert delivered_op.call_args.kwargs["round_scale"] is True
    assert delivered_op.call_args.kwargs["clamp_limit"] == -1.0

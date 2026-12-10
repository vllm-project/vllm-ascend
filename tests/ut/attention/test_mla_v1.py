# mypy: disable-error-code="arg-type, assignment, index, method-assign, type-var, union-attr"
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.compilation import backends
from vllm.compilation.backends import set_model_tag
from vllm.config import CacheConfig, CUDAGraphMode, ParallelConfig, SchedulerConfig, SpeculativeConfig, VllmConfig
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.v1.worker.utils import AttentionGroup

from tests.ut.base import TestBase
from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.mla_v1 import (
    AscendMLABackend,
    AscendMLADecodeMetadata,
    AscendMLAImpl,
    AscendMLAMetadata,
    AscendMLAMetadataBuilder,
    AscendMLAPrefillMetadata,
    ChunkedContextMetadata,
    DecodeMLAPreprocessResult,
    MLAParamProvider,
    PrefillMLAPreprocessResult,
    _mla_nope_zero_rope,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, PreprocessType, mark_fused_preprocess_weights
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8LinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8fp8_dynamic import AscendW8A8FP8DynamicLinearMethod
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


def test_mla_block_table_uses_actual_native_padding_default():
    speculative = object.__new__(SpeculativeConfig)
    builder = object.__new__(AscendMLAMetadataBuilder)
    builder.speculative_config = speculative
    builder.graph_pad_size = 8
    builder.num_decodes = 2
    metadata = SimpleNamespace(num_reqs=4)
    assert builder.get_block_table_size(metadata, 0) == 4
    assert builder.get_block_table_size(metadata, 1) == 2


@pytest.mark.parametrize("num_tokens", [1, 3])
@pytest.mark.parametrize(
    "num_heads,kv_lora_rank",
    [(1, 65535), (1, 65536), (1, 65537), (127, 512), (128, 512), (129, 512)],
)
def test_v_up_proj_transpose_bmm_limits(num_tokens, num_heads, kv_lora_rank):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = kv_lora_rank
    impl.v_head_dim = 2
    impl.W_UV = torch.randn(num_heads, kv_lora_rank, impl.v_head_dim)
    x = torch.randn(num_tokens, num_heads, kv_lora_rank)
    expected = torch.bmm(x.transpose(0, 1), impl.W_UV).transpose(0, 1).reshape(num_tokens, -1)

    def fused_bmm(input, weight, *, perm_x1=(0, 1, 2), perm_y):
        return torch.bmm(input.permute(perm_x1), weight).permute(perm_y)

    with patch("vllm_ascend.attention.mla_v1.torch_npu.npu_transpose_batchmatmul", side_effect=fused_bmm) as fused:
        result = impl._v_up_proj_batch_major(x)
        use_fused = num_heads * kv_lora_rank < 65536

    assert fused.call_count == int(use_fused)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("kv_lora_rank", [4, 65536])
def test_v_up_proj_batch_major_matches_weight_dtype(kv_lora_rank):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.num_heads = 1
    impl.kv_lora_rank = kv_lora_rank
    impl.v_head_dim = 2
    impl.W_UV = torch.randn(1, kv_lora_rank, 2, dtype=torch.bfloat16)
    x = torch.randn(2, 1, kv_lora_rank, dtype=torch.float32)
    expected = torch.bmm(x.to(impl.W_UV.dtype).transpose(0, 1), impl.W_UV).transpose(0, 1).reshape(2, -1)

    def fused_bmm(input, weight, *, perm_x1=(0, 1, 2), perm_y):
        return torch.bmm(input.permute(perm_x1), weight).permute(perm_y)

    with patch("vllm_ascend.attention.mla_v1.torch_npu.npu_transpose_batchmatmul", side_effect=fused_bmm):
        result = impl._v_up_proj_batch_major(x)

    assert result.dtype == impl.W_UV.dtype
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("num_tokens", [1, 3], ids=["one-token", "multi-token"])
@pytest.mark.parametrize("head_padding", [0, 2], ids=["no-padding", "padded-layer"])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16], ids=["cast", "same-dtype"])
@pytest.mark.parametrize("layout", ["TND", "BNSD"])
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided-view"])
@pytest.mark.parametrize("use_fused", [False, True], ids=["at-size-limit", "below-size-limit"])
def test_shared_v_projection_preserves_dcp_contract(num_tokens, head_padding, input_dtype, layout, strided, use_fused):
    """FP8 decode guards must not narrow the projection shared with DCP."""
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.num_heads = 2
    impl.head_padding = head_padding
    impl.num_heads_padded = impl.num_heads + head_padding
    impl.kv_lora_rank = 4
    impl.v_head_dim = 3
    impl.W_UV = (
        torch.arange(impl.num_heads * impl.kv_lora_rank * impl.v_head_dim, dtype=torch.float32)
        .reshape(impl.num_heads, impl.kv_lora_rank, impl.v_head_dim)
        .div(4)
        .sub(1)
        .bfloat16()
    )
    values = (
        torch.arange(num_tokens * impl.num_heads * impl.kv_lora_rank, dtype=torch.float32)
        .reshape(num_tokens, impl.num_heads, impl.kv_lora_rank)
        .div(8)
        .sub(1)
        .to(input_dtype)
    )
    if strided:
        backing = torch.full((num_tokens, impl.num_heads, impl.kv_lora_rank * 2), -99, dtype=input_dtype)
        x = backing[..., 1::2]
        x.copy_(values)
    else:
        x = values.clone()
    if layout == "BNSD":
        x = x.unsqueeze(2)
    original = x.clone()
    original_stride, original_offset, original_ptr = x.stride(), x.storage_offset(), x.data_ptr()
    weight_snapshot = impl.W_UV.clone()
    # Accumulate independently in FP32, after the shared helper's required
    # conversion to the loaded weights' dtype, then round the result to BF16.
    expected = torch.einsum("thl,hlv->thv", values.to(impl.W_UV.dtype).float(), impl.W_UV.float())
    expected = expected.to(impl.W_UV.dtype).reshape(num_tokens, impl.num_heads * impl.v_head_dim)

    def fused_bmm(input, weight, *, perm_x1, perm_y):
        assert perm_x1 == perm_y == (1, 0, 2)
        assert input.shape == (num_tokens, impl.num_heads, impl.kv_lora_rank)
        assert input.dtype == weight.dtype == impl.W_UV.dtype
        assert weight is impl.W_UV
        if input_dtype == impl.W_UV.dtype:
            assert input.data_ptr() == original_ptr
            assert input.untyped_storage() is x.untyped_storage()
        return torch.bmm(input.permute(perm_x1), weight).permute(perm_y)

    # Retain ordinary tensor sizes while exercising both sides of the same
    # exclusive limit; the existing tests above also cover the real 65536 edge.
    limit = impl.num_heads * impl.kv_lora_rank + int(use_fused)
    with (
        patch("vllm_ascend.attention.mla_v1.TRANSPOSE_BMM_MAX_SUPPORTED_DIM", limit),
        patch("vllm_ascend.attention.mla_v1.torch_npu.npu_transpose_batchmatmul", side_effect=fused_bmm) as fused,
    ):
        result = impl._v_up_proj_batch_major(x)

    assert fused.call_count == int(use_fused)
    assert result.dtype == impl.W_UV.dtype
    assert x.dtype == input_dtype
    assert (x.stride(), x.storage_offset(), x.data_ptr()) == (original_stride, original_offset, original_ptr)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    torch.testing.assert_close(impl.W_UV, weight_snapshot, rtol=0, atol=0)


@pytest.mark.parametrize(
    "enable_mlapo,fa_quant_layer,is_draft,disable_after_init,uses_fused_weights",
    [
        (True, False, False, False, True),
        (False, True, False, False, True),
        (True, True, False, False, True),
        (False, False, False, False, False),
        (True, False, True, False, False),
        (True, True, True, False, True),
        (True, False, False, True, False),
        (True, True, False, True, True),
    ],
)
def test_mxfp8_mla_fused_preprocess_owns_nz_conversion(
    enable_mlapo, fa_quant_layer, is_draft, disable_after_init, uses_fused_weights
):
    scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 32
    projections = []
    for output_size, input_size in ((128, 256), (192, 64)):
        layer = torch.nn.Module()
        layer.quant_method = SimpleNamespace(quant_method=scheme)
        layer.weight = torch.nn.Parameter(torch.randn(output_size, input_size).to(torch.float8_e4m3fn), False)
        layer.weight_scale = torch.nn.Parameter(
            torch.randint(1, 128, (output_size, input_size // scheme.group_size), dtype=torch.uint8), False
        )
        projections.append(layer)
    fused_qkv_a_proj, q_b_proj = projections
    original_weights = [layer.weight.float().clone() for layer in projections]
    original_scales = [layer.weight_scale.clone() for layer in projections]
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="draft" if is_draft else "generate",
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(model_type="deepseek_v3"),
        ),
        parallel_config=ParallelConfig(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="float16"),
        speculative_config=None,
    )
    with (
        patch("vllm_ascend.attention.mla_v1.get_current_vllm_config", return_value=config),
        patch("vllm_ascend.attention.mla_v1.get_ascend_config", return_value=SimpleNamespace(enable_kv_nz=False)),
        patch(
            "vllm_ascend.attention.mla_v1.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ),
        patch("vllm_ascend.attention.mla_v1.enabling_mlapo", return_value=enable_mlapo),
        patch("vllm_ascend.attention.mla_v1.enable_fa_quant", return_value=fa_quant_layer),
        patch("vllm_ascend.utils._should_trans_nz", return_value=True),
        patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone()) as cast,
    ):
        impl = AscendMLAImpl(
            num_heads=2,
            head_size=64,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            q_lora_rank=64,
            kv_lora_rank=32,
            qk_nope_head_dim=64,
            qk_rope_head_dim=32,
            qk_head_dim=96,
            v_head_dim=128,
            rotary_emb=None,
            fused_qkv_a_proj=fused_qkv_a_proj,
            q_b_proj=q_b_proj,
            kv_b_proj=SimpleNamespace(weight=torch.randn(384, 32), quant_method=UnquantizedLinearMethod()),
            o_proj=None,
        )
        mark_fused_preprocess_weights(impl)
        if disable_after_init:
            # Embedded draft modules such as K3 DSpark disable MLAPO here.
            impl.enable_mlapo = False
            mark_fused_preprocess_weights(impl)
        for layer in projections:
            assert getattr(layer, "_fused_preprocess_managed", False) == uses_fused_weights
            scheme.process_weights_after_loading(layer)

        assert cast.call_count == (0 if uses_fused_weights else 2)
        source_ptrs = [layer.weight.data_ptr() for layer in projections]
        cast.reset_mock()
        with (
            patch.object(impl, "_load_fa_quant_scales"),
            patch.object(impl, "_prepare_prolog_v3_weights_after_loading"),
        ):
            impl.process_weights_after_loading(torch.bfloat16)
        assert [layer.weight.data_ptr() for layer in projections] == source_ptrs
        if not uses_fused_weights:
            assert not hasattr(impl, "weight_dq")
            return

        # Only kv_b is restored to ND. Projection weights stay ND until split,
        # and fused preprocessing performs their only NZ conversion.
        assert [call.args[1] for call in cast.call_args_list] == [ACL_FORMAT_FRACTAL_ND] + [ACL_FORMAT_FRACTAL_NZ] * 3
        torch.testing.assert_close(impl.weight_dq.float(), original_weights[0][:64].T)
        torch.testing.assert_close(impl.weight_dkv_kr.float(), original_weights[0][64:].T)
        torch.testing.assert_close(impl.weight_uq_qr.float(), original_weights[1].T)
        torch.testing.assert_close(impl.dequant_scale_w_dq, original_scales[0][:64])
        torch.testing.assert_close(impl.dequant_scale_w_dkv_kr, original_scales[0][64:])
        torch.testing.assert_close(impl.dequant_scale_w_uq_qr, original_scales[1])


@pytest.mark.parametrize(
    "quant_method,device_type,expected_type",
    [
        (
            SimpleNamespace(quant_method=MagicMock(spec=AscendW8A8MXFP8DynamicLinearMethod)),
            AscendDeviceType.A5,
            PreprocessType.PROLOG_V3,
        ),
        (UnquantizedLinearMethod(), AscendDeviceType.A5, None),
        (UnquantizedLinearMethod(), AscendDeviceType.A2, None),
        (SimpleNamespace(quant_method=object()), AscendDeviceType.A5, None),
        (None, AscendDeviceType.A5, None),
    ],
)
def test_mla_fused_preprocess_checks_weight_support(quant_method, device_type, expected_type):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.enable_mlapo = True
    impl.fa_quant_layer = False
    impl.support_fp8_attention = get_hardware_profile(device_type).supports(HardwareCapability.FP8_ATTENTION)
    impl.fused_qkv_a_proj = SimpleNamespace(quant_method=quant_method)
    impl.q_proj = SimpleNamespace()
    with patch(
        "vllm_ascend.attention.mla_v1.get_current_hardware_profile", return_value=get_hardware_profile(device_type)
    ):
        assert impl._fused_preprocess_type() == expected_type
        impl.fused_qkv_a_proj = None
        assert impl._fused_preprocess_type() is None


@pytest.mark.parametrize("device_type", list(AscendDeviceType))
@pytest.mark.parametrize("enable_mlapo,fa_quant_layer", [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("scheme_type", [AscendW8A8LinearMethod, AscendW8A8MXFP8DynamicLinearMethod])
def test_mla_nz_management_respects_hardware_profile(device_type, enable_mlapo, fa_quant_layer, scheme_type):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.use_flashmla = False
    impl.dcp_q_replicate_enabled = False
    profile = get_hardware_profile(device_type)
    impl.support_fp8_attention = profile.supports(HardwareCapability.FP8_ATTENTION)
    impl.enable_mlapo = enable_mlapo
    impl.fa_quant_layer = fa_quant_layer
    impl.fused_qkv_a_proj = SimpleNamespace(quant_method=SimpleNamespace(quant_method=MagicMock(spec=scheme_type)))
    impl.q_proj = SimpleNamespace()
    mark_fused_preprocess_weights(impl)
    expected_managed = (
        device_type == AscendDeviceType.A5
        and scheme_type is AscendW8A8MXFP8DynamicLinearMethod
        and (enable_mlapo or fa_quant_layer)
    )
    assert impl.fused_qkv_a_proj._fused_preprocess_managed == expected_managed
    assert impl.q_proj._fused_preprocess_managed == expected_managed

    if device_type not in (AscendDeviceType.A2, AscendDeviceType.A3) or scheme_type is not AscendW8A8LinearMethod:
        return
    # Isolating the NZ marker must not disable the existing W8A8/FA prolog.
    impl.kv_lora_rank = 4
    impl.num_heads = 1
    impl.qk_nope_head_dim = 2
    impl.v_head_dim = 2
    impl.kv_b_proj = SimpleNamespace(weight=torch.randn(4, 4), quant_method=UnquantizedLinearMethod())
    with (
        patch("vllm_ascend.attention.mla_v1.get_current_hardware_profile", return_value=profile),
        patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt: weight),
        patch("vllm_ascend.attention.mla_v1.maybe_trans_nz", side_effect=lambda weight: weight),
        patch.object(impl, "_process_weights_for_fused") as fused,
        patch.object(impl, "_prepare_prolog_v3_weights_after_loading"),
    ):
        impl.process_weights_after_loading(torch.bfloat16)
    assert impl.enable_mlapo == enable_mlapo
    assert fused.call_count == int(enable_mlapo or fa_quant_layer)


@pytest.mark.parametrize(
    "device_type,scheme_type,expected_enabled",
    [
        (AscendDeviceType.A2, AscendW8A8DynamicLinearMethod, True),
        (AscendDeviceType.A3, AscendW8A8DynamicLinearMethod, True),
        (AscendDeviceType.A5, AscendW8A8DynamicLinearMethod, False),
        (AscendDeviceType.A3, AscendW8A8FP8DynamicLinearMethod, False),
    ],
)
def test_mla_dynamic_int8_weight_whitelist(device_type, scheme_type, expected_enabled):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.use_flashmla = False
    impl.dcp_q_replicate_enabled = False
    profile = get_hardware_profile(device_type)
    impl.support_fp8_attention = profile.supports(HardwareCapability.FP8_ATTENTION)
    impl.enable_mlapo = True
    impl.fa_quant_layer = False
    impl.fused_qkv_a_proj = SimpleNamespace(quant_method=SimpleNamespace(quant_method=scheme_type()))
    impl.q_proj = SimpleNamespace()
    impl.kv_lora_rank = 4
    impl.num_heads = 1
    impl.qk_nope_head_dim = 2
    impl.v_head_dim = 2
    impl.kv_b_proj = SimpleNamespace(weight=torch.randn(4, 4), quant_method=UnquantizedLinearMethod())
    with (
        patch("vllm_ascend.attention.mla_v1.get_current_hardware_profile", return_value=profile),
        patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt: weight),
        patch("vllm_ascend.attention.mla_v1.maybe_trans_nz", side_effect=lambda weight: weight),
        patch.object(impl, "_process_weights_for_fused") as fused,
        patch.object(impl, "_prepare_prolog_v3_weights_after_loading"),
    ):
        impl.process_weights_after_loading(torch.bfloat16)
    assert impl.enable_mlapo is expected_enabled
    assert fused.call_count == int(expected_enabled)


class TestAscendMLABackend(TestBase):
    def setUp(self):
        self.mock_config = MagicMock()

        mock_parallel_config = MagicMock()
        mock_parallel_config.prefill_context_parallel_size = 1
        mock_parallel_config.decode_context_parallel_size = 1
        self.mock_parallel_config = mock_parallel_config

        self.mock_config.parallel_config = mock_parallel_config

        self.utils_patcher = patch("vllm_ascend.attention.utils.get_current_vllm_config", return_value=self.mock_config)
        self.utils_patcher.start()
        self.mla_config_patcher = patch(
            "vllm_ascend.attention.mla_v1.get_current_vllm_config",
            return_value=self.mock_config,
        )
        self.mla_config_patcher.start()

    def test_get_name(self):
        self.assertEqual(AscendMLABackend.get_name(), "ASCEND_MLA")

    def test_get_builder_cls(self):
        self.assertEqual(AscendMLABackend.get_builder_cls(), AscendMLAMetadataBuilder)
        self.mock_parallel_config.prefill_context_parallel_size = 2
        self.assertIs(AscendMLABackend.get_builder_cls(), AscendMLAMetadataBuilder)

    def test_get_kv_cache_shape(self):
        result = AscendMLABackend.get_kv_cache_shape(2, 4, 8, 128)
        self.assertEqual(result, (2, 4, 8, 128))

    def test_get_impl_cls(self):
        self.assertEqual(AscendMLABackend.get_impl_cls(), AscendMLAImpl)
        self.mock_parallel_config.prefill_context_parallel_size = 2
        self.assertIs(AscendMLABackend.get_impl_cls(), AscendMLAImpl)

    def test_get_supported_kernel_block_sizes(self):
        result = AscendMLABackend.get_supported_kernel_block_sizes()
        self.assertEqual(result, [128])

    @patch("vllm_ascend.attention.mla_v1.is_dcp_enabled")
    def test_get_builder_cls_with_dcp(self, mock_enable_dcp):
        mock_enable_dcp.return_value = True
        builder_cls = AscendMLABackend.get_builder_cls()
        self.assertIsNotNone(builder_cls)

    @patch("vllm_ascend.attention.mla_v1.is_dcp_enabled")
    def test_get_impl_cls_with_dcp(self, mock_enable_dcp):
        mock_enable_dcp.return_value = True
        impl_cls = AscendMLABackend.get_impl_cls()
        self.assertIsNotNone(impl_cls)


def _make_pcp_metadata(
    *,
    num_actual_tokens: int,
    num_decode_tokens: int,
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill,
) -> AscendMLAMetadata:
    num_prefills = int(num_actual_tokens > num_decode_tokens)
    prefill_metadata = None
    if num_prefills > 0:
        prefill_metadata = AscendMLAPrefillMetadata(
            attn_mask=torch.empty(0),
            query_lens=torch.empty(0, dtype=torch.int32),
            seq_lens=[],
            context_lens=torch.empty(0, dtype=torch.int32),
            input_positions=torch.empty(0, dtype=torch.int64),
            query_start_loc=torch.tensor([0], dtype=torch.int32),
            block_table=torch.empty(0, 0, dtype=torch.int32),
            max_query_len=0,
            max_seq_lens=0,
        )

    return AscendMLAMetadata(
        num_actual_tokens=num_actual_tokens,
        slot_mapping=torch.empty(0, dtype=torch.int64),
        query_start_loc=torch.tensor([0, num_actual_tokens], dtype=torch.int32),
        seq_lens=torch.tensor([num_actual_tokens], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([num_actual_tokens], dtype=torch.int32),
        block_tables=torch.zeros(1, 1, dtype=torch.int32),
        num_decodes=int(num_decode_tokens > 0),
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_prefills,
        attn_state=attn_state,
        prefill=prefill_metadata,
    )


def test_mla_pcp_metadata_keeps_expanded_slot_mapping() -> None:
    expanded_slots = torch.tensor(
        [5, 10, 11, -1, -1, 20, 21, -1],
        dtype=torch.int64,
    )
    metadata = _make_pcp_metadata(
        num_actual_tokens=3,
        num_decode_tokens=1,
        attn_state=AscendAttentionState.PrefillCacheHit,
    )
    builder = AscendMLAMetadataBuilder.__new__(AscendMLAMetadataBuilder)
    builder.pcp_size = 2

    builder._finalize_pcp_metadata(metadata, expanded_slots)

    assert metadata.uses_pcp_sharded_layout
    assert metadata.slot_mapping is expanded_slots
    prefill_metadata = metadata.prefill
    assert prefill_metadata is not None
    assert prefill_metadata.pcp_local_num_input_tokens == 4
    assert metadata.attn_state == AscendAttentionState.ChunkedPrefill


def test_mla_replicated_draft_decode_skips_pcp_kv_gather() -> None:
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.use_pcp = True
    impl.is_pcp_decode_sharded = True
    impl.fused_qkv_a_proj = None
    impl.kv_a_proj_with_mqa = MagicMock(return_value=(torch.zeros(1, 4), None))
    impl.layerwise_kv_cache_hook = None
    impl.exec_kv_prefill = MagicMock(side_effect=AssertionError("replicated decode must not gather KV"))
    impl.mla_preprocess_decode = MagicMock(return_value="decode")
    # Replicated draft metadata keeps an unexpanded, rank-local slot mapping.
    metadata = _make_pcp_metadata(num_actual_tokens=1, num_decode_tokens=1)
    metadata.num_input_tokens = 1
    metadata.slot_mapping = torch.tensor([5], dtype=torch.int64)
    with patch("vllm_ascend.attention.mla_v1.notify_kv_cache_written"):
        assert impl._mla_preprocess("draft", torch.zeros(1, 4), (), metadata) == ("decode", None, None)
    assert impl.mla_preprocess_decode.call_args.args[-1] is None


def test_mla_sharded_decode_empty_rank_writes_pcp_kv() -> None:
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.use_pcp = True
    impl.is_pcp_decode_sharded = True
    impl.fused_qkv_a_proj = None
    impl.kv_a_proj_with_mqa = MagicMock(return_value=(torch.zeros(1, 4), None))
    impl.layerwise_kv_cache_hook = MagicMock()
    impl.exec_kv_prefill = MagicMock(return_value="written")
    # A rank without local queries still joins the gather of the expanded slots.
    metadata = _make_pcp_metadata(num_actual_tokens=0, num_decode_tokens=0)
    metadata.uses_pcp_sharded_layout = True
    metadata.num_input_tokens = 1
    metadata.slot_mapping = torch.tensor([-1, 7], dtype=torch.int64)
    with patch("vllm_ascend.attention.mla_v1.notify_kv_cache_written"):
        assert impl._mla_preprocess("target", torch.zeros(1, 4), (), metadata) == (None, None, None)
    impl.layerwise_kv_cache_hook.wait_for_layer.assert_called_once_with("target")
    impl.exec_kv_prefill.assert_called_once()


def test_mla_pcp_prefill_gathers_padded_cache_inputs() -> None:
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.is_pcp_decode_sharded = False
    impl.use_quant_flashmla = False
    captured: dict[str, torch.Tensor] = {}

    def fake_gather(tensors, slot_mapping, num_decode_tokens):
        assert num_decode_tokens == 0
        captured["local_kv"] = tensors[0]
        captured["local_cos"] = tensors[1]
        captured["slots"] = slot_mapping
        return (
            tuple(torch.cat((tensor + 100, tensor), dim=0) for tensor in tensors),
            slot_mapping,
        )

    def fake_kv_cache(kv, _weight, cos, _sin, slots, *_args, **_kwargs):
        captured["gathered_kv"] = kv
        captured["cache_slots"] = slots
        return None, None, cos, kv.view(kv.shape[0], -1)[:, :kv_lora_rank]

    pcp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    metadata = _make_pcp_metadata(num_actual_tokens=3, num_decode_tokens=1)
    metadata.slot_mapping = torch.tensor(
        [5, 10, 11, -1, -1, 20, 21, -1],
        dtype=torch.int64,
    )
    prefill_metadata = metadata.prefill
    assert prefill_metadata is not None
    prefill_metadata.pcp_local_num_input_tokens = 4
    impl.use_pcp = True
    impl.use_mla_rope = True
    impl.kv_a_layernorm = SimpleNamespace(
        weight=torch.empty(0),
        variance_epsilon=1e-6,
    )
    impl.num_kv_heads = 1
    # The fused RoPE-cache writer is mocked for the ranks it accepts; other
    # ranks take the unfused writer.
    kv_lora_rank = 512
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = 1
    impl.fa_quant_layer = False
    impl.support_fp8_attention = False
    kv = torch.arange(3 * (kv_lora_rank + 1), dtype=torch.float32).view(3, kv_lora_rank + 1)
    cos = torch.tensor([[1.0], [2.0], [1.0]])
    sin = torch.tensor([[3.0], [4.0], [0.0]])

    with (
        patch(
            "vllm_ascend.attention.mla_v1.get_pcp_group",
            return_value=pcp_group,
        ),
        patch(
            "vllm_ascend.attention.mla_v1._gather_prefill_cache_inputs",
            side_effect=fake_gather,
        ),
        patch(
            "vllm_ascend.attention.mla_v1.torch_npu.npu_kv_rmsnorm_rope_cache",
            side_effect=fake_kv_cache,
        ),
    ):
        k_pe, k_nope = impl.exec_kv_prefill(
            kv,
            cos,
            sin,
            (torch.empty(0), torch.empty(0)),
            torch.empty(0, dtype=torch.int64),
            attn_metadata=metadata,
        )

    assert impl._get_num_prefill_kv_tokens(metadata) == 3
    expected_slots = torch.tensor([10, 11, -1, 20, 21, -1])
    torch.testing.assert_close(captured["slots"], expected_slots)
    assert captured["local_kv"] is kv
    assert captured["local_cos"] is cos
    assert captured["gathered_kv"].shape[0] == 6
    torch.testing.assert_close(captured["cache_slots"], expected_slots)
    torch.testing.assert_close(k_pe, cos[:2])
    torch.testing.assert_close(k_nope, kv[:2, :kv_lora_rank])


def test_mla_pcp_nope_prefill_trims_gathered_outputs() -> None:
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.is_pcp_decode_sharded = False
    impl.use_quant_flashmla = False

    def fake_gather(tensors, slot_mapping, num_decode_tokens):
        assert num_decode_tokens == 0
        return (
            tuple(torch.cat((tensor + 100, tensor), dim=0) for tensor in tensors),
            slot_mapping,
        )

    pcp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    metadata = _make_pcp_metadata(num_actual_tokens=3, num_decode_tokens=1)
    metadata.slot_mapping = torch.tensor(
        [5, 10, 11, -1, -1, 20, 21, -1],
        dtype=torch.int64,
    )
    prefill_metadata = metadata.prefill
    assert prefill_metadata is not None
    prefill_metadata.pcp_local_num_input_tokens = 4

    impl.use_pcp = True
    impl.use_mla_rope = True
    impl.kv_a_layernorm = object()
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 2
    impl.qk_rope_head_dim = 0

    gathered_k_pe = torch.empty(6, 1, 1, 0)
    gathered_k_nope = torch.arange(12, dtype=torch.float32).view(6, 1, 1, 2)
    impl._exec_kv_mla_nope = MagicMock(return_value=(gathered_k_pe, gathered_k_nope))

    with (
        patch(
            "vllm_ascend.attention.mla_v1.get_pcp_group",
            return_value=pcp_group,
        ),
        patch(
            "vllm_ascend.attention.mla_v1._gather_prefill_cache_inputs",
            side_effect=fake_gather,
        ),
    ):
        k_pe, k_nope = impl.exec_kv_prefill(
            torch.arange(6, dtype=torch.float32).view(3, 2),
            torch.empty(3, 0),
            torch.empty(3, 0),
            (torch.empty(0), torch.empty(0)),
            torch.empty(0, dtype=torch.int64),
            attn_metadata=metadata,
        )

    assert k_pe.shape == (2, 1, 1, 0)
    torch.testing.assert_close(k_nope, gathered_k_nope[3:5])


def test_mla_pcp_no_rope_gathers_before_cache_write() -> None:
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.is_pcp_decode_sharded = True
    seen: dict[str, torch.Tensor] = {}

    def fake_gather(tensors, slot_mapping, num_decode_tokens):
        assert num_decode_tokens == 0
        return (
            tuple(torch.cat((tensor, tensor), dim=0) for tensor in tensors),
            slot_mapping,
        )

    def fake_no_rope(kv, _cache, slots):
        seen["kv_rows"] = torch.tensor([kv.shape[0]])
        seen["slots"] = slots
        return kv[:, :1], kv

    pcp_group = SimpleNamespace(world_size=2, rank_in_group=0)
    metadata = _make_pcp_metadata(num_actual_tokens=2, num_decode_tokens=2)
    metadata.slot_mapping = torch.tensor([5, -1, 7, -1], dtype=torch.int64)
    impl.use_pcp = True
    impl.use_mla_rope = False
    with (
        patch("vllm_ascend.attention.mla_v1.get_pcp_group", return_value=pcp_group),
        patch("vllm_ascend.attention.mla_v1._gather_prefill_cache_inputs", side_effect=fake_gather),
    ):
        impl._exec_kv_no_rope = fake_no_rope
        impl.exec_kv_prefill(
            torch.zeros(2, 4),
            torch.zeros(2, 1),
            torch.zeros(2, 1),
            (torch.empty(0), torch.empty(0)),
            torch.empty(0, dtype=torch.int64),
            attn_metadata=metadata,
        )

    assert int(seen["kv_rows"]) == 4
    torch.testing.assert_close(seen["slots"], torch.tensor([5, -1, 7, -1]))


def test_mla_nope_cache_write_skips_padding_slots() -> None:
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.kv_lora_rank = 2
    impl.kv_a_layernorm = torch.nn.Identity()
    kv = torch.tensor([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]])
    slots = torch.tensor([0, 1, -1, 2])

    contiguous = torch.full((4, 2), -7.0)
    impl._exec_kv_mla_nope(kv, (contiguous, contiguous), slots, is_prefill=True, skip_padding_slots=True)
    torch.testing.assert_close(contiguous[0], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(contiguous[1], torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(contiguous[2], torch.tensor([7.0, 8.0]))
    torch.testing.assert_close(contiguous[3], torch.tensor([-7.0, -7.0]))

    raw = torch.full((4, 2, 2), -7.0)
    noncontiguous = raw.transpose(0, 1)
    assert not noncontiguous.is_contiguous()
    impl._exec_kv_mla_nope(
        kv[:, :, :2], (noncontiguous, noncontiguous), torch.tensor([0, -1]), is_prefill=True, skip_padding_slots=True
    )
    # -1 would address the last block and last offset of a non-contiguous cache.
    torch.testing.assert_close(raw[3, 1], torch.tensor([-7.0, -7.0]))
    torch.testing.assert_close(noncontiguous[0, 0], torch.tensor([1.0, 2.0]))


class TestDecodeMLAPreprocessResult(TestBase):
    def test_decode_mla_preprocess_result_default(self):
        result = DecodeMLAPreprocessResult()
        self.assertIsNone(result.ql_nope)
        self.assertIsNone(result.q_pe)
        self.assertIsNone(result.k_nope)
        self.assertIsNone(result.k_pe)
        self.assertIsNone(result.decode_q_wo_k_up)
        self.assertIsNone(result.dequant_scale_q_nope)

    def test_decode_mla_preprocess_result_with_values(self):
        ql_nope = torch.randn(2, 4, 8)
        q_pe = torch.randn(2, 4, 8)
        k_nope = torch.randn(2, 4, 8)
        k_pe = torch.randn(2, 4, 8)
        decode_q_wo_k_up = torch.randn(2, 4, 8)
        dequant_scale_q_nope = torch.randn(2, 4, 8)

        result = DecodeMLAPreprocessResult(
            ql_nope=ql_nope,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            decode_q_wo_k_up=decode_q_wo_k_up,
            dequant_scale_q_nope=dequant_scale_q_nope,
        )

        self.assertIs(result.ql_nope, ql_nope)
        self.assertIs(result.q_pe, q_pe)
        self.assertIs(result.k_nope, k_nope)
        self.assertIs(result.k_pe, k_pe)
        self.assertIs(result.decode_q_wo_k_up, decode_q_wo_k_up)
        self.assertIs(result.dequant_scale_q_nope, dequant_scale_q_nope)


class TestPrefillMLAPreprocessResult(TestBase):
    def test_prefill_mla_preprocess_result_default(self):
        result = PrefillMLAPreprocessResult()
        self.assertIsNone(result.q_nope)
        self.assertIsNone(result.q_pe)
        self.assertIsNone(result.k_nope)
        self.assertIsNone(result.k_pe)
        self.assertIsNone(result.value)

    def test_prefill_mla_preprocess_result_with_values(self):
        q_nope = torch.randn(2, 4, 8)
        q_pe = torch.randn(2, 4, 8)
        k_nope = torch.randn(2, 4, 8)
        k_pe = torch.randn(2, 4, 8)
        value = torch.randn(2, 4, 8)

        result = PrefillMLAPreprocessResult(q_nope=q_nope, q_pe=q_pe, k_nope=k_nope, k_pe=k_pe, value=value)

        self.assertIs(result.q_nope, q_nope)
        self.assertIs(result.q_pe, q_pe)
        self.assertIs(result.k_nope, k_nope)
        self.assertIs(result.k_pe, k_pe)
        self.assertIs(result.value, value)


class TestAscendMLAPrefillMetadata(TestBase):
    def test_ascend_mla_prefill_metadata_default(self):
        attn_mask = torch.tensor([[1, 0], [1, 1]], dtype=torch.bool)
        query_lens = [1, 2]
        seq_lens = [2, 2]
        context_lens = torch.tensor([1, 2])
        input_positions = torch.tensor([0, 1, 0, 1])
        query_start_loc = torch.tensor([0, 1, 3])
        block_table = torch.tensor([[0, 1], [2, 3]])
        max_query_len = 2
        max_seq_lens = 2

        metadata = AscendMLAPrefillMetadata(
            attn_mask=attn_mask,
            query_lens=query_lens,
            seq_lens=seq_lens,
            context_lens=context_lens,
            input_positions=input_positions,
            query_start_loc=query_start_loc,
            block_table=block_table,
            max_query_len=max_query_len,
            max_seq_lens=max_seq_lens,
        )
        self.assertIs(metadata.attn_mask, attn_mask)
        self.assertEqual(metadata.query_lens, query_lens)
        self.assertEqual(metadata.seq_lens, seq_lens)
        self.assertIs(metadata.context_lens, context_lens)
        self.assertIs(metadata.input_positions, input_positions)
        self.assertIs(metadata.query_start_loc, query_start_loc)
        self.assertIs(metadata.block_table, block_table)
        self.assertEqual(metadata.max_query_len, max_query_len)
        self.assertEqual(metadata.max_seq_lens, max_seq_lens)
        self.assertIsNone(metadata.chunked_context)

    def test_ascend_mla_prefill_metadata_with_chunked_context(self):
        cu_seq_lens = torch.tensor([0, 2, 4])
        starts = torch.tensor([0, 2])
        seq_tot = [2, 2]
        max_seq_lens = [2, 2]
        workspace = torch.randn(2, 4)
        chunk_seq_lens = torch.tensor([2, 2])

        chunked_context = ChunkedContextMetadata(
            cu_seq_lens=cu_seq_lens,
            starts=starts,
            seq_tot=seq_tot,
            max_seq_lens=max_seq_lens,
            workspace=workspace,
            chunk_seq_lens=chunk_seq_lens,
            chunk_seq_lens_npu=chunk_seq_lens,
            chunk_actual_seq_lengths_kv_list=[[2, 4]],
        )

        metadata = AscendMLAPrefillMetadata(
            attn_mask=torch.tensor([[1, 0], [1, 1]], dtype=torch.bool),
            query_lens=[1, 2],
            seq_lens=[2, 2],
            context_lens=torch.tensor([1, 2]),
            input_positions=torch.tensor([0, 1, 0, 1]),
            query_start_loc=torch.tensor([0, 1, 3]),
            block_table=torch.tensor([[0, 1], [2, 3]]),
            max_query_len=2,
            max_seq_lens=2,
            chunked_context=chunked_context,
        )

        self.assertIsNotNone(metadata.chunked_context)
        self.assertIs(metadata.chunked_context.cu_seq_lens, cu_seq_lens)
        self.assertIs(metadata.chunked_context.starts, starts)
        self.assertEqual(metadata.chunked_context.seq_tot, seq_tot)
        self.assertEqual(metadata.chunked_context.max_seq_lens, max_seq_lens)
        self.assertIs(metadata.chunked_context.workspace, workspace)
        self.assertIs(metadata.chunked_context.chunk_seq_lens, chunk_seq_lens)
        self.assertIs(metadata.chunked_context.chunk_seq_lens_npu, chunk_seq_lens)


class TestAscendMLADecodeMetadata(TestBase):
    def test_ascend_mla_decode_metadata_default(self):
        input_positions = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
        block_table = torch.tensor([[0, 3, 2, 1], [0, 2, 1, 3]])
        seq_lens = torch.tensor([[2], [3]])
        max_seq_lens = 4
        seq_lens_list = [2, 3]
        attn_mask = None

        metadata = AscendMLADecodeMetadata(
            input_positions=input_positions,
            block_table=block_table,
            seq_lens=seq_lens,
            max_seq_lens=max_seq_lens,
            seq_lens_list=seq_lens_list,
            attn_mask=attn_mask,
        )

        self.assertIs(metadata.input_positions, input_positions)
        self.assertIs(metadata.block_table, block_table)
        self.assertIs(metadata.seq_lens, seq_lens)
        self.assertEqual(metadata.max_seq_lens, max_seq_lens)
        self.assertEqual(metadata.seq_lens_list, seq_lens_list)
        self.assertIsNone(attn_mask)


class TestAscendMLAMetadata(TestBase):
    def test_ascend_mla_metadata_default(self):
        num_actual_tokens = 100
        slot_mapping = torch.randn(100, 4, 1024)
        query_start_loc = torch.tensor([1, 2, 3, 4])
        seq_lens = [30, 50]
        block_tables = torch.randint(0, 100, (100, 4))

        num_decodes = 4
        num_decode_tokens = 8
        num_prefills = 8

        num_input_tokens = 2

        query_lens = None
        head_dim = None
        attn_mask = None
        attn_state = AscendAttentionState.ChunkedPrefill

        decode = None
        prefill = None

        metadata = AscendMLAMetadata(
            num_actual_tokens=num_actual_tokens,
            slot_mapping=slot_mapping,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            block_tables=block_tables,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_input_tokens=num_input_tokens,
            query_lens=query_lens,
            head_dim=head_dim,
            attn_mask=attn_mask,
            attn_state=attn_state,
            decode=decode,
            prefill=prefill,
        )

        self.assertEqual(metadata.num_actual_tokens, num_actual_tokens)
        self.assertIs(metadata.slot_mapping, slot_mapping)
        self.assertIs(metadata.query_start_loc, query_start_loc)
        self.assertEqual(metadata.seq_lens, seq_lens)
        self.assertIs(metadata.block_tables, block_tables)
        self.assertEqual(metadata.num_decodes, num_decodes)
        self.assertEqual(metadata.num_decode_tokens, num_decode_tokens)
        self.assertEqual(metadata.num_prefills, num_prefills)
        self.assertEqual(metadata.num_input_tokens, num_input_tokens)
        self.assertEqual(metadata.query_lens, query_lens)
        self.assertEqual(metadata.head_dim, head_dim)
        self.assertEqual(metadata.attn_mask, attn_mask)
        self.assertEqual(metadata.attn_state, attn_state)
        self.assertTrue(metadata.causal)
        self.assertEqual(metadata.decode, decode)
        self.assertEqual(metadata.prefill, prefill)


class TestAscendMLAMetadataBuilder(TestBase):
    def setUp(self):
        dcp_patcher = patch("vllm_ascend.attention.mla_v1.is_dcp_enabled", return_value=False)
        dcp_patcher.start()
        self.addCleanup(dcp_patcher.stop)

        # Mock parent class __init__ to avoid complex initialization,
        # but still set the essential attributes that child class needs
        def mock_parent_init(
            self, kv_cache_spec, layer_names, vllm_config, device, metadata_cls, supports_dcp_with_varlen
        ):
            self.metadata_cls = metadata_cls
            self.kv_cache_spec = kv_cache_spec
            self.model_config = vllm_config.model_config
            self.vllm_config = vllm_config
            self.device = device
            self.chunked_prefill_workspace_size = 128 * 1024
            self.chunked_prefill_workspace = torch.empty(
                (self.chunked_prefill_workspace_size, vllm_config.model_config.get_head_size()),
                dtype=vllm_config.model_config.dtype,
                device=device,
            )

        self.parent_init_patcher = patch(
            "vllm.model_executor.layers.attention.mla_attention.MLACommonMetadataBuilder.__init__", mock_parent_init
        )
        self.parent_init_patcher.start()

    def tearDown(self):
        self.parent_init_patcher.stop()

    def test_ascend_mla_metadata_builder_default(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        mock_vllm_config.model_config.max_model_len = 1024
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.model_config.dtype = torch.float16
        mock_vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        mock_vllm_config.model_config.hf_text_config.mla_use_nope = False
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.scheduler_config.enable_chunked_prefill = False
        mock_device = "cpu"

        mock_vllm_config.speculative_config = None

        ascend_config = MagicMock()
        with patch("vllm_ascend.attention.mla_v1.get_ascend_config", return_value=ascend_config):
            builder = AscendMLAMetadataBuilder(None, [], mock_vllm_config, mock_device)

            self.assertEqual(builder.block_size, mock_vllm_config.cache_config.block_size)
            self.assertEqual(builder.chunked_prefill_enabled, mock_vllm_config.scheduler_config.enable_chunked_prefill)

    def test_metadata_builder_uses_layer_rope_mode(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.model_config.max_model_len = 1024
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.model_config.dtype = torch.float16
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.scheduler_config.enable_chunked_prefill = False
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        mock_vllm_config.speculative_config = None

        for layer_uses_rope in (True, False):
            with self.subTest(layer_uses_rope=layer_uses_rope):
                # Deliberately disagree with the target config: the layer wins.
                mock_vllm_config.model_config.hf_text_config = SimpleNamespace(
                    qk_rope_head_dim=64,
                    mla_use_nope=layer_uses_rope,
                )
                mock_vllm_config.compilation_config.static_forward_context = {
                    "self_attn": SimpleNamespace(
                        impl=SimpleNamespace(use_mla_rope=layer_uses_rope, use_flashmla=False, use_quant_flashmla=False)
                    ),
                }
                with patch("vllm_ascend.attention.mla_v1.get_ascend_config", return_value=MagicMock()):
                    builder = AscendMLAMetadataBuilder(None, ["self_attn"], mock_vllm_config, "cpu")

                self.assertEqual(builder.use_mla_rope, layer_uses_rope)

    def test_zero_rope_cache_only_for_nope_models(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.model_config.max_model_len = 1024
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.model_config.dtype = torch.float16
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.scheduler_config.enable_chunked_prefill = False
        mock_vllm_config.speculative_config = None
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1

        for qk_rope_head_dim, expected in ((64, None), (0, {})):
            with self.subTest(qk_rope_head_dim=qk_rope_head_dim):
                mock_vllm_config.model_config.hf_text_config = SimpleNamespace(
                    qk_rope_head_dim=qk_rope_head_dim,
                    mla_use_nope=False,
                )
                with patch("vllm_ascend.attention.mla_v1.get_ascend_config", return_value=MagicMock()):
                    builder = AscendMLAMetadataBuilder(None, [], mock_vllm_config, "cpu")

                self.assertEqual(builder.nope_zero_rope_cache, expected)

    def test_mla_nope_zero_rope_reuses_one_buffer_per_shape(self):
        cache: dict = {}
        ref = torch.ones(2, 1, 4, 8)

        first = _mla_nope_zero_rope(ref, 64, cache)
        second = _mla_nope_zero_rope(torch.ones_like(ref), 64, cache)

        self.assertIs(first, second)
        self.assertEqual(first.shape, (2, 1, 4, 64))
        self.assertTrue(torch.equal(first, torch.zeros_like(first)))
        self.assertEqual(len(cache), 1)

        _mla_nope_zero_rope(torch.ones(3, 1, 4, 8), 64, cache)
        self.assertEqual(len(cache), 2)

    def test_ascend_mla_metadata_builder_spec_decode(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        mock_vllm_config.model_config.max_model_len = 1024
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.model_config.dtype = torch.float16
        mock_vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.scheduler_config.enable_chunked_prefill = False
        mock_device = "cpu"

        mock_spec_config = MagicMock()
        mock_spec_config.num_speculative_tokens = 3
        mock_vllm_config.speculative_config = mock_spec_config

        ascend_config = MagicMock()
        with patch("vllm_ascend.attention.mla_v1.get_ascend_config", return_value=ascend_config):
            builder = AscendMLAMetadataBuilder(None, [], mock_vllm_config, mock_device)

            self.assertEqual(builder.block_size, mock_vllm_config.cache_config.block_size)
            self.assertEqual(builder.chunked_prefill_enabled, mock_vllm_config.scheduler_config.enable_chunked_prefill)

    def test_determine_chunked_prefill_workspace_size(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.scheduler_config.enable_chunked_prefill = True
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 128
        mock_vllm_config.scheduler_config.max_num_batched_tokens = 4096
        mock_vllm_config.model_config.max_model_len = 4096

        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        result = AscendMLAMetadataBuilder.determine_chunked_prefill_workspace_size(mock_vllm_config)
        self.assertGreater(result, 0)

    def test_get_cudagraph_support(self):
        mock_vllm_config = MagicMock()
        mock_kv_cache_spec = MagicMock()

        result = AscendMLAMetadataBuilder.get_cudagraph_support(mock_vllm_config, mock_kv_cache_spec)
        from vllm.v1.attention.backend import AttentionCGSupport

        self.assertEqual(result, AttentionCGSupport.UNIFORM_BATCH)

    def test_set_num_actual_tokens(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        mock_vllm_config.model_config.max_model_len = 1024
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.model_config.dtype = torch.float16
        mock_vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.scheduler_config.enable_chunked_prefill = False
        mock_device = "cpu"

        mock_vllm_config.speculative_config = None

        builder = AscendMLAMetadataBuilder(None, [], mock_vllm_config, mock_device)
        common_attn_metadata = MagicMock()
        common_attn_metadata.num_actual_tokens = 100

        builder.set_num_actual_tokens(common_attn_metadata)
        self.assertEqual(builder.num_actual_tokens, 100)

    def test_pad_actual_seq_lens_q_mtp_disable_pad(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        mock_vllm_config.model_config.max_model_len = 1024
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.model_config.dtype = torch.float16
        mock_vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.scheduler_config.chunked_prefill_enabled = False
        mock_vllm_config.scheduler_config.enable_chunked_prefill = False
        mock_device = "cpu"
        mock_vllm_config.speculative_config = None

        builder = AscendMLAMetadataBuilder(None, [], mock_vllm_config, mock_device)
        input_seq_lens = [1, 2, 4, 5]
        expect_output = [1, 2, 4, 5, 6, 6, 7, 8]
        num_reqs = 4
        num_reqs_pad_size = 4
        output_seq_lens = builder.pad_actual_seq_len_q_mtp_disable_pad(num_reqs_pad_size, num_reqs, input_seq_lens)
        self.assertEqual(output_seq_lens, expect_output)

    def test_pad_actual_seq_lens_q_mtp_enable_pad(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        mock_vllm_config.model_config.max_model_len = 1024
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.model_config.dtype = torch.float16
        mock_vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.scheduler_config.chunked_prefill_enabled = False
        mock_vllm_config.scheduler_config.enable_chunked_prefill = False
        mock_device = "cpu"
        mock_vllm_config.speculative_config = None

        common_metadata = MagicMock()
        common_metadata.actual_seq_lengths_q = [2, 4, 6, 8]

        builder = AscendMLAMetadataBuilder(None, [], mock_vllm_config, mock_device)
        input_seq_lens = [2, 4, 6]
        expect_output = [2, 4, 6, 8]
        num_reqs = 3
        num_reqs_pad_size = 1
        output_seq_lens = builder.pad_actual_seq_len_q_mtp_enable_pad(
            num_reqs_pad_size, num_reqs, input_seq_lens, common_metadata
        )
        self.assertEqual(output_seq_lens, expect_output)

    def test_pad_actual_seq_lens_q_mtp_enable_pad_with_padding(self):
        mock_vllm_config = MagicMock()
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        mock_vllm_config.model_config.max_model_len = 1024
        mock_vllm_config.model_config.get_head_size.return_value = 64
        mock_vllm_config.model_config.dtype = torch.float16
        mock_vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        mock_vllm_config.cache_config.block_size = 16
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.scheduler_config.chunked_prefill_enabled = False
        mock_vllm_config.scheduler_config.enable_chunked_prefill = False
        mock_device = "cpu"
        mock_vllm_config.speculative_config = None

        common_metadata = MagicMock()
        common_metadata.actual_seq_lengths_q = [2, 4, 6, 100]

        builder = AscendMLAMetadataBuilder(None, [], mock_vllm_config, mock_device)
        input_seq_lens = [2, 4, 6]
        num_reqs = 3
        num_reqs_pad_size = 1
        output_seq_lens = builder.pad_actual_seq_len_q_mtp_enable_pad(
            num_reqs_pad_size, num_reqs, input_seq_lens, common_metadata
        )
        self.assertEqual(len(output_seq_lens), 4)
        self.assertEqual(output_seq_lens[:3], [2, 4, 6])
        self.assertEqual(output_seq_lens[-1], 100)


class TestAscendMLAMetadataBuilderBuild(TestBase):
    def setUp(self):
        dcp_patcher = patch("vllm_ascend.attention.mla_v1.is_dcp_enabled", return_value=False)
        dcp_patcher.start()
        self.addCleanup(dcp_patcher.stop)

        # Mock parent class __init__ to avoid complex initialization,
        # but still set the essential attributes that child class needs
        def mock_parent_init(
            self, kv_cache_spec, layer_names, vllm_config, device, metadata_cls, supports_dcp_with_varlen
        ):
            self.metadata_cls = metadata_cls
            self.kv_cache_spec = kv_cache_spec
            self.model_config = vllm_config.model_config
            self.vllm_config = vllm_config
            self.device = device
            self.chunked_prefill_workspace_size = 128 * 1024
            self.chunked_prefill_workspace = torch.empty(
                (self.chunked_prefill_workspace_size, vllm_config.model_config.get_head_size()),
                dtype=vllm_config.model_config.dtype,
                device=device,
            )

        self.parent_init_patcher = patch(
            "vllm.model_executor.layers.attention.mla_attention.MLACommonMetadataBuilder.__init__", mock_parent_init
        )
        self.parent_init_patcher.start()

        self.mock_vllm_config = MagicMock(spec=VllmConfig)
        self.mock_vllm_config.cache_config = CacheConfig(block_size=32)
        mock_scheduler_config = MagicMock(spec=SchedulerConfig)
        mock_scheduler_config.max_num_seqs = 8
        mock_scheduler_config.chunked_prefill_enabled = True
        mock_scheduler_config.enable_chunked_prefill = True
        self.mock_vllm_config.scheduler_config = mock_scheduler_config
        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        self.mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        self.mock_vllm_config.speculative_config = None
        self.mock_device = torch.device("cpu")
        # Avoid real ModelConfig: it inspects architectures via a subprocess
        # that requires NPU tooling on CPU CI.
        model_config = MagicMock()
        model_config.max_model_len = 1024
        model_config.dtype = torch.float16
        model_config.get_head_size.return_value = 64
        model_config.hf_text_config.head_dim = 128
        model_config.hf_text_config.qk_rope_head_dim = 32
        self.mock_vllm_config.model_config = model_config
        self.kv_cache_spec = MagicMock()
        self.kv_cache_spec.num_layers = 32
        self.kv_cache_spec.head_size = 64
        self.kv_cache_spec.num_heads = 1
        self.kv_cache_spec.num_query_heads = 32

    def tearDown(self):
        self.parent_init_patcher.stop()

    def test_pcp_mode_is_initialized_from_config(self):
        builder = AscendMLAMetadataBuilder(
            self.kv_cache_spec,
            ["layer_0"],
            self.mock_vllm_config,
            self.mock_device,
        )
        self.assertFalse(builder.use_pcp)
        self.assertIs(builder.metadata_cls, AscendMLAMetadata)

        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 2
        pcp_builder = AscendMLAMetadataBuilder(
            self.kv_cache_spec,
            ["layer_0"],
            self.mock_vllm_config,
            self.mock_device,
        )
        self.assertTrue(pcp_builder.use_pcp)
        self.assertIs(pcp_builder.metadata_cls, AscendMLAMetadata)

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    @patch("vllm_ascend.attention.mla_v1.torch.zeros", wraps=torch.zeros)
    @patch("torch.Tensor.npu", new=lambda self: self, create=True)
    @patch("torch.npu.is_available")
    def test_build_prefix_no_cache_metadata(self, mock_npu_available, mock_zeros, mock_get_cos_and_sin_mla):
        mock_npu_available.return_value = False
        torch.Tensor.pin_memory = lambda x: x  # noqa

        def zeros_override(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return mock_zeros._mock_wraps(*args, **kwargs)

        mock_zeros.side_effect = zeros_override
        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 3, 7]),
            query_start_loc_cpu=torch.tensor([0, 3, 7]),
            seq_lens_cpu=torch.tensor([5, 6]),
            num_reqs=2,
            num_actual_tokens=10,
            max_query_len=5,
            decode_token_per_req=torch.tensor([1, 1]),
            block_table_tensor=torch.zeros((10, 10)),
            slot_mapping=torch.tensor(range(20)),
            actual_seq_lengths_q=torch.tensor([0, 1]),
            positions=torch.tensor([10, 10]),
            attn_state=AscendAttentionState.PrefillNoCache,
            num_computed_tokens_cpu=None,
            seq_lens=None,
            max_seq_len=6,
        )

        base_inputs = {
            "num_actual_tokens": 10,
            "slot_mapping": torch.tensor(range(10)),
            "query_start_loc": torch.tensor([0, 3, 7]),
            "seq_lens": torch.tensor([5, 6]),
            "block_tables": torch.zeros((10, 10)),
            "num_prefills": 2,
        }

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        mock_get_cos_and_sin_mla.return_value = (torch.tensor(10), torch.Tensor(10))
        metadata = builder.build(1, common_attn_metadata)

        self.assertIsInstance(metadata, AscendMLAMetadata)
        self.assertEqual(metadata.num_actual_tokens, base_inputs["num_actual_tokens"])
        self.assertTrue(torch.all(metadata.slot_mapping == base_inputs["slot_mapping"]))
        self.assertEqual(metadata.head_dim, self.kv_cache_spec.head_size)

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    @patch("vllm_ascend.attention.mla_v1.torch.zeros", wraps=torch.zeros)
    @patch("torch.Tensor.npu", new=lambda self: self, create=True)
    @patch("torch.npu.is_available")
    def test_build_chunked_prefix_metadata(self, mock_npu_available, mock_zeros, mock_get_cos_and_sin_mla):
        mock_npu_available.return_value = False
        torch.Tensor.pin_memory = lambda x: x  # noqa

        def zeros_override(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return mock_zeros._mock_wraps(*args, **kwargs)

        mock_zeros.side_effect = zeros_override

        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 2, 5, 9]),
            query_start_loc_cpu=torch.tensor([0, 2, 5, 9]),
            seq_lens_cpu=torch.tensor([4, 5, 6]),
            num_reqs=3,
            num_actual_tokens=15,
            max_query_len=6,
            decode_token_per_req=torch.tensor([1, 1, 1]),
            block_table_tensor=torch.zeros((10, 10)),
            slot_mapping=torch.tensor(range(20)),
            actual_seq_lengths_q=torch.tensor([0, 1, 2]),
            positions=torch.tensor([10, 10]),
            attn_state=AscendAttentionState.ChunkedPrefill,
            num_computed_tokens_cpu=None,
            seq_lens=None,
            max_seq_len=6,
        )

        base_inputs = {
            "num_actual_tokens": 15,
            "slot_mapping": torch.tensor(range(15)),
            "query_start_loc": torch.tensor([0, 2, 5, 9]),
            "seq_lens": torch.tensor([4, 5, 6]),
            "block_tables": torch.zeros((10, 10)),
            "num_prefills": 3,
        }

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        mock_get_cos_and_sin_mla.return_value = (torch.tensor(10), torch.Tensor(10))
        metadata = builder.build(1, common_attn_metadata)

        self.assertIsInstance(metadata, AscendMLAMetadata)
        self.assertEqual(metadata.num_actual_tokens, base_inputs["num_actual_tokens"])
        self.assertTrue(torch.all(metadata.slot_mapping == base_inputs["slot_mapping"]))
        self.assertEqual(metadata.head_dim, self.kv_cache_spec.head_size)

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    def test_build_decode_only_metadata(self, mock_get_cos_and_sin_mla):
        torch.Tensor.pin_memory = lambda x: x  # noqa

        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 1, 2, 3]),
            query_start_loc_cpu=torch.tensor([0, 1, 2, 3]),
            seq_lens_cpu=torch.tensor([4, 5, 6]),
            num_reqs=3,
            num_actual_tokens=3,
            max_query_len=1,
            block_table_tensor=torch.zeros((10, 10)),
            slot_mapping=torch.tensor(range(3)),
            actual_seq_lengths_q=torch.tensor([0, 1, 2]),
            decode_token_per_req=torch.tensor([1, 1, 1]),
            positions=torch.tensor([10, 10]),
            attn_state=AscendAttentionState.DecodeOnly,
            num_computed_tokens_cpu=None,
            seq_lens=None,
            max_seq_len=6,
        )

        base_inputs = {
            "num_actual_tokens": 3,
            "slot_mapping": torch.tensor(range(3)),
            "query_start_loc": torch.tensor([0, 1, 2, 3]),
            "seq_lens": torch.tensor([4, 5, 6]),
            "num_decodes": 3,
        }

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        mock_get_cos_and_sin_mla.return_value = (torch.tensor([10, 10]), torch.Tensor([10, 10]))
        metadata = builder.build(1, common_attn_metadata)

        self.assertIsInstance(metadata, AscendMLAMetadata)
        self.assertEqual(metadata.num_actual_tokens, base_inputs["num_actual_tokens"])
        self.assertTrue(torch.all(metadata.slot_mapping == base_inputs["slot_mapping"]))
        self.assertEqual(metadata.head_dim, self.kv_cache_spec.head_size)

        # PD recomputes the last prompt token (N-1 computed). Metadata building
        # runs outside set_current_vllm_config, unlike DCP manager initialization.
        self.mock_vllm_config.parallel_config.decode_context_parallel_size = 16
        self.mock_vllm_config.kv_transfer_config = SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
        common_attn_metadata.is_prefilling = torch.ones(3, dtype=torch.bool)
        with patch("vllm_ascend.attention.mla_v1.is_dcp_enabled", return_value=True) as mock_enable_dcp:
            builder = AscendMLAMetadataBuilder(
                self.kv_cache_spec, ["layer_0", "layer_1"], self.mock_vllm_config, self.mock_device
            )
        mock_enable_dcp.assert_called_once_with()
        self.assertTrue(builder.use_dcp)
        ascend_config = SimpleNamespace(scheduler_config=SimpleNamespace(recompute_scheduler_enable=True))
        with (
            patch("vllm.config.get_current_vllm_config_or_none", return_value=None),
            patch("vllm_ascend.utils.get_ascend_config", return_value=ascend_config),
            patch(
                "vllm_ascend.attention.mla_v1.is_dcp_enabled",
                side_effect=AssertionError("DCP state must be cached during initialization"),
            ),
        ):
            metadata = builder.build(0, common_attn_metadata)
        self.assertEqual(metadata.num_decodes, 3)
        self.assertEqual(metadata.num_prefills, 0)
        self.assertEqual(metadata.num_decode_tokens, 3)
        self.assertIsNone(metadata.prefill)
        self.assertEqual(metadata.decode.seq_lens_list, [4, 5, 6])

        # PCP respects the provided phase flags even when every local query has one token.
        self.mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        builder.use_dcp = False
        for pcp_size in (1, 2):
            with (
                self.subTest(pcp_size=pcp_size),
                patch("vllm.config.get_current_vllm_config_or_none", return_value=None),
                patch(
                    "vllm_ascend.attention.mla_v1.is_pd_decode_recompute_scheduler_enabled",
                    side_effect=AssertionError("DCP-only override must not run without DCP"),
                ),
                patch.object(builder, "build_prefill_metadata", return_value=MagicMock()),
            ):
                self.mock_vllm_config.parallel_config.prefill_context_parallel_size = pcp_size
                builder.pcp_size = pcp_size
                builder.use_pcp = pcp_size > 1
                common_attn_metadata.pcp_context = SimpleNamespace() if pcp_size > 1 else None
                common_attn_metadata.slot_mapping = torch.arange(3 * pcp_size)
                metadata = builder.build(0, common_attn_metadata)
                expected_decodes = 3 if pcp_size == 1 else 0
                self.assertEqual(metadata.num_decodes, expected_decodes)
                self.assertEqual(metadata.num_prefills, 3 - expected_decodes)
                self.assertEqual(metadata.num_decode_tokens, expected_decodes)
                self.assertEqual(builder.num_prefill_tokens, 3 - expected_decodes)

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    def test_pcp_short_prefill_uses_decode_subbatch(self, mock_get_cos_and_sin_mla):
        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 2
        # A decode, a converted cached tail, and a genuine prefill fragment
        # all have the same rank-local query length.
        batch = SimpleNamespace(
            num_reqs=3,
            num_tokens=3,
            num_tokens_after_padding=3,
            num_scheduled_tokens=np.ones(3, dtype=np.int32),
            query_start_loc_np=np.arange(4, dtype=np.int32),
            query_start_loc=torch.arange(4, dtype=torch.int32),
            max_query_len=None,
            is_prefilling_np=np.array([False, True, True]),
            prefill_runs_as_decode_np=np.array([False, True, False]),
            seq_lens=torch.tensor([64, 65, 1]),
            seq_lens_np=np.array([64, 65, 1], dtype=np.int32),
            positions=torch.tensor([63, 64, 0]),
            dcp_local_seq_lens=None,
            attn_state=AscendAttentionState.ChunkedPrefill,
        )
        block_tables = (torch.zeros((3, 10), dtype=torch.int32),)
        slot_mappings = torch.arange(6).view(1, -1)
        pcp_context = AscendPCPAttentionContext(
            global_batch=batch,
            global_block_tables=block_tables,
            global_slot_mappings=slot_mappings,
            hidden_restore_idx=torch.arange(batch.num_tokens),
            local_num_tokens=batch.num_tokens,
        )
        state = AscendModelState.__new__(AscendModelState)
        state.vllm_config = self.mock_vllm_config
        state.model_config = SimpleNamespace(max_model_len=65)
        state.kvpp_runtime = None
        state.pcp_manager = SimpleNamespace(
            is_target_attn_groups=lambda _: True,
            build_attention_context=lambda *_: pcp_context,
        )
        state.device_metadata = None
        state.decoder_replay = None
        state._prepare_decoder_replay = MagicMock()
        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        decode_metadata = MagicMock()
        prefill_metadata = MagicMock()
        mock_get_cos_and_sin_mla.return_value = (torch.zeros((3, 32)), torch.zeros((3, 32)))

        group = AttentionGroup(
            backend=AscendMLABackend,
            layer_names=["layer_0"],
            kv_cache_spec=self.kv_cache_spec,
            kv_cache_group_id=0,
            metadata_builders=[builder],
        )
        cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=self.kv_cache_spec)])
        with (
            patch(
                "vllm_ascend.worker.v2.model_states.default.get_ascend_config",
                return_value=SimpleNamespace(xlite_graph_config=None),
            ),
            patch.object(builder, "build", wraps=builder.build) as build,
            patch.object(builder, "build_decode_metadata", return_value=decode_metadata) as build_decode,
            patch.object(builder, "build_prefill_metadata", return_value=prefill_metadata) as build_prefill,
        ):
            metadata = state.prepare_attn(
                batch,
                CUDAGraphMode.NONE,
                block_tables,
                slot_mappings,
                [[group]],
                cache_config,
            )["layer_0"]

        common_attn_metadata = build.call_args.args[1]
        self.assertIs(common_attn_metadata.pcp_context, pcp_context)
        self.assertEqual(common_attn_metadata.is_prefilling.tolist(), [False, False, True])
        np.testing.assert_array_equal(batch.is_prefilling_np, [False, True, True])
        self.assertEqual(metadata.num_decodes, 2)
        self.assertEqual(metadata.num_decode_tokens, 2)
        self.assertEqual(metadata.num_prefills, 1)
        self.assertIs(metadata.decode, decode_metadata)
        self.assertIs(metadata.prefill, prefill_metadata)
        self.assertEqual(metadata.attn_state, AscendAttentionState.ChunkedPrefill)
        self.assertEqual(builder.num_prefill_tokens, 1)
        self.assertEqual(prefill_metadata.pcp_local_num_input_tokens, 3)
        build_decode.assert_called_once_with(0, common_attn_metadata)
        build_prefill.assert_called_once_with(0, common_attn_metadata)

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    def test_build_decode_metadata_without_disable_padded_drafter_batch(self, mock_get_cos_and_sin_mla):
        common_attn_metadata = MagicMock()
        common_attn_metadata.num_reqs = 3
        common_attn_metadata.query_start_loc_cpu = torch.tensor([0, 1, 2, 3])
        common_attn_metadata.positions = torch.tensor([10, 10, 10])
        common_attn_metadata.decode_token_per_req = 1

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )

        builder.num_actual_tokens = 3
        builder.num_decode_tokens = 3
        builder.num_decodes = 3
        builder.graph_pad_size = 5  # > num_reqs
        builder.seq_lens = torch.tensor([4, 5, 6])
        builder.slot_mapping = torch.tensor(range(3))
        builder.block_table = torch.zeros((3, 10))

        mock_speculative_config = MagicMock()
        mock_speculative_config.disable_padded_drafter_batch = False
        builder.speculative_config = mock_speculative_config

        builder.attn_mask_builder = MagicMock()
        builder.attn_mask_builder.get_splitfuse_attn_mask.return_value = torch.randn(1, 1, 5, 5)

        mock_get_cos_and_sin_mla.return_value = (torch.randn(5, 32), torch.randn(5, 32))

        metadata = builder.build_decode_metadata(0, common_attn_metadata)

        self.assertIsInstance(metadata, AscendMLADecodeMetadata)

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    def test_build_for_graph_capture_decode_only(self, mock_get_cos_and_sin_mla):
        torch.Tensor.pin_memory = lambda x: x  # noqa

        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 1, 2, 3]),
            query_start_loc_cpu=torch.tensor([0, 1, 2, 3]),
            seq_lens_cpu=torch.tensor([4, 5, 6]),
            num_reqs=3,
            num_actual_tokens=3,
            max_query_len=1,
            block_table_tensor=torch.zeros((10, 10)),
            slot_mapping=torch.tensor(range(3)),
            actual_seq_lengths_q=torch.tensor([0, 1, 2]),
            decode_token_per_req=torch.tensor([1, 1, 1]),
            positions=torch.tensor([10, 10]),
            attn_state=AscendAttentionState.DecodeOnly,
            num_computed_tokens_cpu=None,
            seq_lens=None,
            max_seq_len=6,
        )

        base_inputs = {
            "num_actual_tokens": 3,
            "slot_mapping": torch.tensor(range(3)),
            "query_start_loc": torch.tensor([0, 1, 2, 3]),
            "seq_lens": torch.tensor([4, 5, 6]),
            "num_decodes": 3,
        }

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        mock_get_cos_and_sin_mla.return_value = (torch.tensor([10, 10]), torch.Tensor([10, 10]))
        graph_states = (
            AscendAttentionState.DecodeOnly,
            AscendAttentionState.ChunkedPrefill,
            AscendAttentionState.SpecDecoding,
        )
        for graph_state in graph_states:
            metadata = builder.build_for_graph_capture(
                common_attn_metadata,
                graph_state,
            )

            self.assertIsInstance(metadata, AscendMLAMetadata)
            self.assertEqual(
                metadata.num_actual_tokens,
                base_inputs["num_actual_tokens"],
            )
            self.assertTrue(torch.all(metadata.slot_mapping == base_inputs["slot_mapping"]))
            self.assertEqual(metadata.head_dim, self.kv_cache_spec.head_size)
            self.assertEqual(metadata.attn_state, graph_state)

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    def test_build_for_graph_capture_prefill(self, mock_get_cos_and_sin_mla):
        torch.Tensor.pin_memory = lambda x: x  # noqa
        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 3, 7]),
            query_start_loc_cpu=torch.tensor([0, 3, 7]),
            seq_lens_cpu=torch.tensor([5, 6]),
            num_reqs=2,
            num_actual_tokens=10,
            max_query_len=5,
            decode_token_per_req=torch.tensor([1, 1]),
            block_table_tensor=torch.zeros((10, 10)),
            slot_mapping=torch.tensor(range(20)),
            actual_seq_lengths_q=torch.tensor([0, 1]),
            positions=torch.tensor([10, 10]),
            attn_state=AscendAttentionState.PrefillNoCache,
            num_computed_tokens_cpu=None,
            seq_lens=None,
            max_seq_len=6,
        )

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        mock_get_cos_and_sin_mla.return_value = (torch.tensor(10), torch.Tensor(10))
        with self.assertRaises(NotImplementedError) as ctx:
            builder.build_for_graph_capture(common_attn_metadata, AscendAttentionState.PrefillNoCache)
        self.assertIn(
            "Currently we only support building dummy metadata for DecodeOnly, ChunkedPrefill and SpecDecoding state",
            str(ctx.exception),
        )

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    def test_build_with_seq_lens_only(self, mock_get_cos_and_sin_mla):
        torch.Tensor.pin_memory = lambda x: x  # noqa

        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 2, 5, 8]),
            query_start_loc_cpu=torch.tensor([0, 2, 5, 8]),
            seq_lens_cpu=None,
            num_reqs=3,
            num_actual_tokens=8,
            max_query_len=3,
            block_table_tensor=torch.zeros((10, 10)),
            slot_mapping=torch.tensor(range(8)),
            actual_seq_lengths_q=torch.tensor([2, 3, 3]),
            decode_token_per_req=torch.tensor([0, 0, 0]),
            positions=torch.tensor([0, 1, 0, 1, 2, 0, 1, 2]),
            attn_state=AscendAttentionState.PrefillNoCache,
            num_computed_tokens_cpu=None,
            seq_lens=torch.tensor([2, 3, 3]),
            max_seq_len=3,
        )
        common_attn_metadata._seq_lens_cpu = None

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        mock_get_cos_and_sin_mla.return_value = (torch.randn(3, 32), torch.randn(3, 32))
        metadata = builder.build(0, common_attn_metadata)

        self.assertIsInstance(metadata, AscendMLAMetadata)

    def test_build_chunked_metadata_without_chunked_prefill(self):
        common_attn_metadata = MagicMock()
        common_attn_metadata.num_reqs = 3

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        builder.chunked_prefill_enabled = False

        result = builder.build_chunked_metadata(0, common_attn_metadata)

        self.assertIsNone(result)

    def test_build_chunked_metadata_with_no_context(self):
        common_attn_metadata = MagicMock()
        common_attn_metadata.num_reqs = 3

        builder = AscendMLAMetadataBuilder(
            kv_cache_spec=self.kv_cache_spec,
            layer_names=["layer_0", "layer_1"],
            vllm_config=self.mock_vllm_config,
            device=self.mock_device,
        )
        builder.chunked_prefill_enabled = True
        builder.seq_lens = torch.tensor([2, 2, 2])
        builder.query_lens = torch.tensor([2, 2, 2])
        builder.num_decodes = 0

        result = builder.build_chunked_metadata(0, common_attn_metadata)

        self.assertIsNone(result)


class TestAscendMLAImpl(TestBase):
    @patch("vllm.distributed.parallel_state._TP", new_callable=lambda: MagicMock(spec=GroupCoordinator))
    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    def setUp(self, get_current_vllm_config, mock_tp):
        mock_tp.world_size = 2
        mock_tp.rank_in_group = MagicMock()
        mock_tp.device_group = MagicMock()
        vllm_config = MagicMock()
        speculative_config = MagicMock()
        model_config = MagicMock()
        parallel_config = MagicMock()
        parallel_config.prefill_context_parallel_size = 1
        parallel_config.decode_context_parallel_size = 1
        parallel_config.pcp_shard_decode_requests = False
        speculative_config.num_speculative_tokens = 4
        vllm_config.speculative_config = speculative_config
        model_config.dtype = torch.float16
        model_config.runner_type = "generate"
        vllm_config.model_config = model_config
        get_current_vllm_config.return_value = vllm_config
        vllm_config.additional_config = {"refresh": True}
        vllm_config.parallel_config = parallel_config
        vllm_config.cache_config = MagicMock()
        vllm_config.cache_config.cache_dtype = "float16"
        init_ascend_config(vllm_config)

        # is_dcp_enabled() in vllm_ascend.attention.utils reads the global
        # vLLM config, which is not set on fresh xdist workers, so mock it
        # like TestAscendMLABackend does.
        self.utils_patcher = patch("vllm_ascend.attention.utils.get_current_vllm_config", return_value=vllm_config)
        self.utils_patcher.start()
        self.addCleanup(self.utils_patcher.stop)

        num_heads = 256
        head_size = 1024
        scale = 0.1
        num_kv_heads = 8
        kv_cache_dtype = "auto"

        kv_a_layernorm = MagicMock()
        kv_a_layernorm.weight = torch.randn(96)
        kv_a_layernorm.variance_epsilon = 1e-6
        kwargs = {
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 32,
            "qk_head_dim": 96,
            "v_head_dim": 128,
            "q_lora_rank": 64,
            "q_proj": MagicMock(),
            "q_b_proj": MagicMock(),
            "kv_b_proj": MagicMock(),
            "o_proj": MagicMock(),
            "kv_a_proj_with_mqa": MagicMock(),
            "fused_qkv_a_proj": MagicMock(),
            "kv_a_layernorm": kv_a_layernorm,
            "rotary_emb": MagicMock(),
            "g_proj": None,
            "use_mla_rope": True,
        }

        self.impl = AscendMLAImpl(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=kv_cache_dtype,
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            **kwargs,
        )
        self.impl.fa_quant_layer = False

    def test_init(self):
        self.assertEqual(self.impl.num_heads, 256)
        self.assertEqual(self.impl.head_size, 1024)
        self.assertEqual(self.impl.scale, 0.1)
        self.assertEqual(self.impl.num_kv_heads, 8)
        self.assertEqual(self.impl.kv_cache_dtype, "auto")
        self.assertFalse(self.impl.use_pcp)
        self.assertEqual(self.impl.kv_lora_rank, 32)
        self.assertEqual(self.impl.qk_nope_head_dim, 64)
        self.assertEqual(self.impl.qk_rope_head_dim, 32)
        self.assertEqual(self.impl.qk_head_dim, 96)
        self.assertEqual(self.impl.v_head_dim, 128)
        self.assertIsNotNone(self.impl.q_proj)
        self.assertIsNotNone(self.impl.kv_b_proj)
        self.assertIsNotNone(self.impl.o_proj)
        self.assertIsNotNone(self.impl.kv_a_proj_with_mqa)
        self.assertIsNotNone(self.impl.kv_a_layernorm)
        self.assertEqual(self.impl.num_queries_per_kv, 32)
        self.assertFalse(self.impl.is_draft_model)
        # 256 is power of 2, so padding should be 0
        self.assertEqual(self.impl.num_heads_padded, 256)
        self.assertEqual(self.impl.head_padding, 0)

    @patch("vllm_ascend.attention.mla_v1.enabling_mlapo", return_value=True)
    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    def test_draft_model_disables_mlapo_at_init(self, mock_get_current_vllm_config, mock_enabling_mlapo):
        self.impl.vllm_config.model_config.runner_type = "draft"
        mock_get_current_vllm_config.return_value = self.impl.vllm_config
        impl = AscendMLAImpl(
            num_heads=self.impl.num_heads,
            head_size=self.impl.head_size,
            scale=self.impl.scale,
            num_kv_heads=self.impl.num_kv_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=self.impl.kv_cache_dtype,
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            kv_lora_rank=self.impl.kv_lora_rank,
            qk_nope_head_dim=self.impl.qk_nope_head_dim,
            qk_rope_head_dim=self.impl.qk_rope_head_dim,
            qk_head_dim=self.impl.qk_head_dim,
            v_head_dim=self.impl.v_head_dim,
            q_lora_rank=self.impl.q_lora_rank,
            q_proj=self.impl.q_proj,
            q_b_proj=self.impl.q_proj,
            kv_b_proj=self.impl.kv_b_proj,
            o_proj=self.impl.o_proj,
            kv_a_proj_with_mqa=self.impl.kv_a_proj_with_mqa,
            fused_qkv_a_proj=self.impl.fused_qkv_a_proj,
            kv_a_layernorm=self.impl.kv_a_layernorm,
            rotary_emb=self.impl.rotary_emb,
            g_proj=None,
            use_mla_rope=True,
        )

        self.assertTrue(impl.is_draft_model)
        self.assertFalse(impl.enable_mlapo)
        mock_enabling_mlapo.assert_not_called()

    @patch("vllm_ascend.attention.mla_v1.enabling_mlapo", return_value=True)
    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    def test_eagle_tag_identifies_draft_without_replacing_config(self, mock_config, mock_enabling):
        config = self.impl.vllm_config
        config.model_config.runner_type = "generate"
        mock_config.return_value = config
        with set_model_tag("eagle_head"):
            impl = self._rebuild_impl()
        self.assertIs(impl.vllm_config, config)
        self.assertEqual(config.model_config.runner_type, "generate")
        self.assertTrue(impl.is_draft_model)
        self.assertFalse(impl.enable_mlapo)
        mock_enabling.assert_not_called()
        # The upstream tag scope has ended; the layer retains its own identity.
        self.assertNotEqual(backends.model_tag, "eagle_head")
        with patch.object(impl, "_supports_strided_mla_projection", return_value=True):
            impl.support_fp8_attention = True
            impl.use_pcp = impl.use_dcp = False
            impl.num_kv_heads = 1
            impl.fused_qkv_a_proj.input_size = 14336
            self.assertTrue(impl._uses_strided_kv_adapter())

    @patch("vllm_ascend.attention.mla_v1.enabling_mlapo", return_value=True)
    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    def test_non_eagle_tags_leave_target_identity_unchanged(self, mock_config, mock_enabling):
        config = self.impl.vllm_config
        config.model_config.runner_type = "generate"
        mock_config.return_value = config
        for tag in ("backbone", "dspark_head", "dflash_head"):
            with self.subTest(tag=tag), patch.object(backends, "model_tag", tag):
                impl = self._rebuild_impl()
                self.assertFalse(impl.is_draft_model)
                self.assertTrue(impl.enable_mlapo)

    def _rebuild_impl(self):
        """Rebuild the impl from ``setUp`` so tests can tweak projection kwargs."""
        return AscendMLAImpl(
            num_heads=self.impl.num_heads,
            head_size=self.impl.head_size,
            scale=self.impl.scale,
            num_kv_heads=self.impl.num_kv_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=self.impl.kv_cache_dtype,
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            kv_lora_rank=self.impl.kv_lora_rank,
            qk_nope_head_dim=self.impl.qk_nope_head_dim,
            qk_rope_head_dim=self.impl.qk_rope_head_dim,
            qk_head_dim=self.impl.qk_head_dim,
            v_head_dim=self.impl.v_head_dim,
            q_lora_rank=self.impl.q_lora_rank,
            q_proj=self.impl.q_proj,
            q_b_proj=self.impl.q_proj,
            kv_b_proj=self.impl.kv_b_proj,
            o_proj=self.impl.o_proj,
            kv_a_proj_with_mqa=self.impl.kv_a_proj_with_mqa,
            fused_qkv_a_proj=self.impl.fused_qkv_a_proj,
            kv_a_layernorm=self.impl.kv_a_layernorm,
            rotary_emb=self.impl.rotary_emb,
            g_proj=None,
            use_mla_rope=True,
        )

    @patch("vllm_ascend.attention.mla_v1.enabling_mlapo", return_value=True)
    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    def test_qkv_a_fused_output_gate_disables_mlapo(self, mock_get_current_vllm_config, mock_enabling_mlapo):
        """Kimi-K3 fuses its gate as a third QKV-A shard; MLAPO cannot carry it."""
        mock_get_current_vllm_config.return_value = self.impl.vllm_config
        self.impl.fused_qkv_a_proj.output_sizes = [64, 32, 128]
        # Both supported Kimi AMD implementations use the three-shard layout.
        gate_fused = True

        impl = self._rebuild_impl()

        self.assertEqual(impl.qkv_a_gate_fused, gate_fused)
        self.assertEqual(impl.use_output_gate, gate_fused)
        self.assertEqual(impl.enable_mlapo, not gate_fused)
        mock_enabling_mlapo.assert_called_once()

    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    def test_plain_qkv_a_projection_is_not_gate_fused(self, mock_get_current_vllm_config):
        """The two-shard projection must not be mistaken for the fused layout."""
        mock_get_current_vllm_config.return_value = self.impl.vllm_config
        self.impl.fused_qkv_a_proj.output_sizes = [64, 32]

        impl = self._rebuild_impl()

        self.assertFalse(impl.qkv_a_gate_fused)
        self.assertFalse(impl.use_output_gate)

    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    def test_init_head_padding_for_non_power_of_two(self, mock_get_current_vllm_config):
        """Test head padding computation for num_heads that are not power of 2 (e.g. GLM-4.7-Flash with 20 heads)."""
        mock_get_current_vllm_config.return_value = MagicMock()
        mock_get_current_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.parallel_config.decode_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.cache_config.cache_dtype = "float16"
        kwargs = {
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 32,
            "qk_head_dim": 96,
            "v_head_dim": 128,
            "q_lora_rank": 64,
            "q_proj": MagicMock(),
            "q_b_proj": MagicMock(),
            "kv_b_proj": MagicMock(),
            "o_proj": MagicMock(),
            "kv_a_proj_with_mqa": MagicMock(),
            "fused_qkv_a_proj": MagicMock(),
            "kv_a_layernorm": MagicMock(),
            "rotary_emb": MagicMock(),
            "g_proj": None,
            "use_mla_rope": True,
        }
        impl = AscendMLAImpl(
            num_heads=20,
            head_size=1024,
            scale=0.1,
            num_kv_heads=20,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            **kwargs,
        )
        self.assertEqual(impl.num_heads, 20)
        self.assertEqual(impl.num_heads_padded, 32)  # next power of 2
        self.assertEqual(impl.head_padding, 12)  # 32 - 20

    def test_q_proj_and_k_up_proj(self):
        batch_size = 4
        x = torch.randn(batch_size, self.impl.num_heads, self.impl.qk_head_dim)
        q_proj_output = torch.randn(batch_size, self.impl.num_heads, self.impl.qk_head_dim)
        self.impl.q_proj.return_value = (q_proj_output,)
        if not hasattr(self.impl, "W_UK_T") or self.impl.W_UK_T is None:
            self.impl.W_UK_T = torch.randn(self.impl.num_heads, self.impl.qk_nope_head_dim, self.impl.kv_lora_rank)
        result = self.impl._q_proj_and_k_up_proj(x)
        ql_nope, q_pe = result
        self.assertEqual(ql_nope.shape[0], batch_size)
        self.assertEqual(ql_nope.shape[1], self.impl.num_heads)
        self.assertEqual(ql_nope.shape[2], self.impl.kv_lora_rank)
        self.assertEqual(q_pe.shape[0], batch_size)
        self.assertEqual(q_pe.shape[1], self.impl.num_heads)
        self.assertEqual(q_pe.shape[2], self.impl.qk_rope_head_dim)

    @patch("torch_npu.npu_interleave_rope")
    def test_rope_single(self, mock_npu_interleave_rope):
        batch_size = 2
        seq_len = 10
        dim = 32

        x = torch.randn(batch_size, seq_len, dim)
        cos = torch.randn(seq_len, dim)
        sin = torch.randn(seq_len, dim)

        mock_npu_interleave_rope.return_value = torch.randn(batch_size, seq_len, 1, dim)

        result = self.impl.rope_single(x, cos, sin)

        self.assertEqual(result.shape, (batch_size, seq_len, dim))
        mock_npu_interleave_rope.assert_called_once()

    def test_forward_mha_not_implemented(self):
        layer_name = "layer_0"
        hidden_states = torch.randn(2, 10, 768)
        kv_cache = [torch.randn(10, 1, 1, 768), torch.randn(10, 1, 1, 768)]
        attn_metadata = MagicMock()

        with self.assertRaises(NotImplementedError) as ctx:
            self.impl.forward_mha(layer_name, hidden_states, kv_cache, attn_metadata)
        self.assertIn(
            "forward_mha is not supported for MLA attention. Use forward() instead.",
            str(ctx.exception),
        )

    def test_forward_mqa_not_implemented(self):
        layer_name = "layer_0"
        hidden_states = torch.randn(2, 10, 768)
        kv_cache = [torch.randn(10, 1, 1, 768), torch.randn(10, 1, 1, 768)]
        attn_metadata = MagicMock()

        with self.assertRaises(NotImplementedError) as ctx:
            self.impl.forward_mqa(layer_name, hidden_states, kv_cache, attn_metadata)
        self.assertIn(
            "forward_mqa is not supported for MLA attention. Use forward() instead.",
            str(ctx.exception),
        )

    @patch("vllm_ascend.attention.mla_v1.torch_npu")
    def test_v_up_proj(self, mock_torch_npu):
        batch_size = 4
        x = torch.randn(self.impl.num_heads, batch_size, self.impl.kv_lora_rank)
        if not hasattr(self.impl, "W_UV") or self.impl.W_UV is None:
            self.impl.W_UV = torch.randn(self.impl.num_heads, self.impl.kv_lora_rank, self.impl.v_head_dim)

        expected_shape = (batch_size, self.impl.num_heads * self.impl.v_head_dim)
        mock_torch_npu.npu_transpose_batchmatmul.return_value = torch.randn(*expected_shape)

        result = self.impl._v_up_proj(x)
        self.assertEqual(result.shape[0], batch_size)
        self.assertEqual(result.shape[1], self.impl.num_heads * self.impl.v_head_dim)

    def test_mla_param_provider_target_pads_sequence_lengths(self):
        metadata = SimpleNamespace(decode=SimpleNamespace(seq_lens_list=[10, 20, 30]))
        provider = MLAParamProvider(layer_name="layer_0", num_tokens=5)

        params = provider.resolve({"layer_0": metadata})

        self.assertEqual(params, {"actual_seq_kvlen": [10, 20, 30, 0, 0]})

    def test_mla_param_provider_target_builds_eagle_query_lengths(self):
        metadata = SimpleNamespace(decode=SimpleNamespace(seq_lens_list=[10, 20]))
        provider = MLAParamProvider(layer_name="layer_0", num_tokens=6, eagle_spec_multiple=2)

        params = provider.resolve({"layer_0": metadata})

        self.assertEqual(params["actual_seq_qlen"], [2, 4, 6])
        self.assertEqual(params["actual_seq_kvlen"], [10, 20, 0])

    def test_get_context_seq_len_npu(self):
        mock_attn_metadata = MagicMock()
        mock_prefill_metadata = MagicMock()
        mock_chunked_context = MagicMock()
        mock_chunked_context.chunk_seq_lens_npu = torch.tensor([10, 20, 30])
        mock_chunked_context.seq_tot = [10, 30, 60]
        mock_prefill_metadata.chunked_context = mock_chunked_context
        mock_attn_metadata.prefill = mock_prefill_metadata

        result = self.impl.get_context_seq_len_npu(1, mock_attn_metadata)
        self.assertEqual(result, 20)

    def test_reorg_kvcache(self):
        kv_c_normed = torch.randn(2, 4, 8)
        k_pe = torch.randn(2, 4, 8)
        mock_chunked_context = MagicMock()
        result_kv, result_k_pe = self.impl._reorg_kvcache(kv_c_normed, k_pe, mock_chunked_context, 0, 10)
        self.assertIs(result_kv, kv_c_normed)
        self.assertIs(result_k_pe, k_pe)

    @patch("torch_npu.npu_format_cast")
    @patch(
        "vllm_ascend.attention.mla_v1.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    def test_process_weights_for_fused_fa_quant(self, _mock_profile, mock_format_cast):
        mock_format_cast.return_value = torch.randn(128, 128)

        self.impl.fa_quant_layer = True
        quant_method = AscendLinearMethod(object.__new__(AscendW8A8LinearMethod))
        self.impl.q_proj = MagicMock(quant_method=quant_method)
        self.impl.q_proj.weight.data = torch.randn(128, 128)
        self.impl.q_proj.weight_scale.data = torch.randn(128)
        self.impl.fused_qkv_a_proj = MagicMock(quant_method=quant_method)
        self.impl.fused_qkv_a_proj.weight.data = torch.randn(128, 128, 64)
        self.impl.fused_qkv_a_proj.weight_scale = torch.randn(64)

        mock_layer = MagicMock()
        mock_layer.quant_kscale = torch.randn(128)
        mock_layer.fak_descale_float = torch.randn(1)
        self.impl.vllm_config = MagicMock()
        self.impl.vllm_config.compilation_config = MagicMock()
        self.impl.vllm_config.compilation_config.static_forward_context = {"layer_0": mock_layer}
        self.impl.layer_name = "layer_0"

        self.impl.enable_mlapo = False
        self.impl._process_weights_for_fused(torch.float16)
        self.assertTrue(hasattr(self.impl, "weight_uq_qr"))
        self.assertTrue(hasattr(self.impl, "weight_dq"))
        self.assertTrue(hasattr(self.impl, "weight_dkv_kr"))

    def _setup_mlapo_weight_prep_mocks(self):
        self.impl.enable_mlapo = True
        quant_method = AscendLinearMethod(object.__new__(AscendW8A8LinearMethod))
        self.impl.q_proj = MagicMock(quant_method=quant_method)
        self.impl.q_proj.weight.data = torch.randn(128, 128)
        self.impl.q_proj.weight_scale.data = torch.randn(128)
        self.impl.fused_qkv_a_proj = MagicMock(quant_method=quant_method)
        self.impl.fused_qkv_a_proj.weight.data = torch.randn(128, 128, 64)
        self.impl.fused_qkv_a_proj.weight_scale = torch.randn(64)
        self.impl.q_lora_rank = 32
        self.impl.vllm_config.scheduler_config.max_num_batched_tokens = 4096
        self.impl.vllm_config.kv_transfer_config = MagicMock()
        self.impl.vllm_config.kv_transfer_config.is_kv_consumer = False

    @patch("torch_npu.npu_format_cast")
    @patch(
        "vllm_ascend.attention.mla_v1.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    def test_process_weights_for_fused_mlapo(self, _mock_profile, mock_format_cast):
        mock_format_cast.return_value = torch.randn(128, 128)

        self.impl.fa_quant_layer = False
        self._setup_mlapo_weight_prep_mocks()
        # The existing MLAPO path accepts different INT8 projection schemes.
        self.impl.q_proj.quant_method = AscendLinearMethod(object.__new__(AscendW8A8DynamicLinearMethod))

        self.impl._process_weights_for_fused(torch.float16)
        self.assertTrue(hasattr(self.impl, "weight_uq_qr"))
        self.assertTrue(hasattr(self.impl, "weight_dq"))
        self.assertTrue(hasattr(self.impl, "weight_dkv_kr"))
        self.assertTrue(hasattr(self.impl, "dequant_scale_w_dq"))
        self.assertTrue(hasattr(self.impl, "dequant_scale_w_uq_qr"))
        self.assertTrue(hasattr(self.impl, "dequant_scale_w_dkv_kr"))
        self.assertFalse(hasattr(self.impl, "quant_kscale"))

    @patch("torch_npu.npu_format_cast")
    @patch(
        "vllm_ascend.attention.mla_v1.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    def test_process_weights_for_fused_mlapo_with_fa_quant(self, _mock_profile, mock_format_cast):
        mock_format_cast.return_value = torch.randn(128, 128)

        self.impl.fa_quant_layer = True
        self._setup_mlapo_weight_prep_mocks()

        mock_layer = MagicMock()
        mock_layer.quant_kscale = torch.randn(1, 512)
        mock_layer.fak_descale_float = torch.randn(1)
        self.impl.vllm_config.compilation_config = MagicMock()
        self.impl.vllm_config.compilation_config.static_forward_context = {"layer_0": mock_layer}
        self.impl.layer_name = "layer_0"

        self.impl._process_weights_for_fused(torch.float16)
        self.assertTrue(hasattr(self.impl, "dequant_scale_w_dq"))
        self.assertTrue(hasattr(self.impl, "dequant_scale_w_dkv_kr"))
        self.assertTrue(hasattr(self.impl, "quant_kscale"))
        self.assertTrue(hasattr(self.impl, "fak_descale_float"))

    @patch("vllm_ascend.attention.mla_v1.get_current_hardware_profile")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_for_fused_mlapo_a5(self, mock_format_cast, mock_get_ascend_device_type):
        mock_format_cast.return_value = torch.randn(128, 128)

        self.impl.enable_mlapo = True
        quant_method = AscendLinearMethod(object.__new__(AscendW8A8MXFP8DynamicLinearMethod))
        self.impl.fused_qkv_a_proj = MagicMock(quant_method=quant_method)
        self.impl.fused_qkv_a_proj.weight.data = torch.randn(128, 128, 64)
        self.impl.fused_qkv_a_proj.weight_scale = torch.randn(64, 128, 128)
        self.impl.q_proj = MagicMock(quant_method=quant_method)
        self.impl.q_proj.weight.data = torch.randn(128, 128)
        self.impl.q_proj.weight_scale.data = torch.randn(128, 128, 128)
        self.impl.q_lora_rank = 32
        self.impl._mlapo_quant_type = object
        self.impl._mlapo_uses_native_weights = False

        mock_get_ascend_device_type.return_value = get_hardware_profile(AscendDeviceType.A5)
        self.impl._process_weights_for_fused(torch.float16)
        self.assertTrue(hasattr(self.impl, "weight_dq"))
        self.assertTrue(hasattr(self.impl, "weight_uq_qr"))
        self.assertTrue(hasattr(self.impl, "weight_dkv_kr"))
        self.assertTrue(hasattr(self.impl, "dequant_scale_w_dq"))
        self.assertTrue(hasattr(self.impl, "dequant_scale_w_dkv_kr"))

    @patch("vllm_ascend.attention.mla_v1.DeviceOperator")
    @patch("torch_npu.npu_fused_infer_attention_score")
    @patch("torch_npu.npu_attention_update")
    def test__forward_prefill(self, mock_npu_attention_update, mock_fia, mock_device_operator):
        batch_size = 2

        # create input tensors
        q_nope = torch.randn(batch_size, self.impl.num_heads, self.impl.qk_nope_head_dim)
        q_pe = torch.randn(batch_size, self.impl.num_heads, self.impl.qk_rope_head_dim)
        k_nope = torch.randn(batch_size, self.impl.num_heads, self.impl.qk_nope_head_dim)
        k_pe = torch.randn(batch_size, self.impl.num_heads, self.impl.qk_rope_head_dim)
        value = torch.randn(batch_size, self.impl.num_heads, self.impl.v_head_dim)

        kv_c_and_k_pe_cache = [torch.randn(10, 1, 1, 192), torch.randn(10, 1, 1, 32)]

        attn_metadata = MagicMock()
        prefill_metadata = MagicMock()
        prefill_metadata.actual_seq_lengths_q = [10, 20]
        prefill_metadata.attn_mask = torch.randn(1, 1, 20, 20)
        prefill_metadata.chunked_context = MagicMock()
        prefill_metadata.chunked_context.seq_tot = [10, 10]
        prefill_metadata.chunked_context.starts = [0, 10]
        prefill_metadata.chunked_context.chunk_seq_lens_npu = [10, 10]
        prefill_metadata.chunked_context.chunk_actual_seq_lengths_kv_list = [[10], [10]]
        prefill_metadata.block_table = torch.randint(0, 100, (2, 4))
        attn_metadata.prefill = prefill_metadata

        mock_device_operator.kv_cache_load = MagicMock()

        mock_fia.return_value = (
            torch.randn(batch_size, self.impl.num_heads, self.impl.v_head_dim),
            torch.randn(self.impl.num_heads, batch_size),
        )

        mock_npu_attention_update.return_value = (
            torch.randn(batch_size, self.impl.num_heads, self.impl.v_head_dim),
            None,
        )

        mock_kv_b_proj = MagicMock()
        # create [toks, num_heads, qk_nope_head_dim + v_head_dim] tensor
        toks = 10
        kv_nope_shape = (toks, self.impl.num_heads, self.impl.qk_nope_head_dim + self.impl.v_head_dim)
        mock_kv_b_proj.return_value = (torch.randn(kv_nope_shape), None)
        self.impl.kv_b_proj = mock_kv_b_proj

        result = self.impl._forward_prefill(q_nope, q_pe, k_nope, k_pe, value, kv_c_and_k_pe_cache, attn_metadata)

        # verify result shape
        self.assertEqual(result.shape[0], batch_size)
        self.assertEqual(result.shape[1], self.impl.num_heads * self.impl.v_head_dim)

    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_forward_prefill_pads_marked_draft_qk(self, mock_fia):
        batch_size = 2
        semantic_qk_dim = 64
        physical_qk_dim = 128
        self.impl.qk_nope_head_dim = semantic_qk_dim
        self.impl.qk_rope_head_dim = 64
        self.impl.v_head_dim = 128
        self.impl.prefill_qk_head_dim = physical_qk_dim
        self.impl.head_padding = 0
        q_nope = torch.randn(
            batch_size,
            self.impl.num_heads,
            semantic_qk_dim,
        )
        q_pe = torch.randn(
            batch_size,
            self.impl.num_heads,
            self.impl.qk_rope_head_dim,
        )
        k_nope = torch.randn_like(q_nope)
        k_pe = torch.randn_like(q_pe)
        value = torch.randn(
            batch_size,
            self.impl.num_heads,
            self.impl.v_head_dim,
        )
        kv_cache = [
            torch.randn(10, 1, 1, self.impl.kv_lora_rank),
            torch.randn(10, 1, 1, self.impl.qk_rope_head_dim),
        ]
        metadata = MagicMock()
        metadata.prefill = MagicMock()
        metadata.prefill.actual_seq_lengths_q = [1, 2]
        metadata.prefill.attn_mask = MagicMock()
        metadata.prefill.chunked_context = None
        fia_output = torch.randn(
            batch_size,
            self.impl.num_heads,
            self.impl.v_head_dim,
        )
        mock_fia.return_value = (
            fia_output,
            torch.randn(self.impl.num_heads, batch_size),
        )

        self.impl._forward_prefill(
            q_nope,
            q_pe,
            k_nope,
            k_pe,
            value,
            kv_cache,
            metadata,
        )

        fia_q = mock_fia.call_args.args[0]
        fia_k = mock_fia.call_args.args[1]
        self.assertEqual(fia_q.shape[-1], physical_qk_dim)
        self.assertEqual(fia_k.shape[-1], physical_qk_dim)
        torch.testing.assert_close(
            fia_q[..., :semantic_qk_dim],
            q_nope.to(torch.bfloat16),
        )
        torch.testing.assert_close(
            fia_k[..., :semantic_qk_dim],
            k_nope.to(torch.bfloat16),
        )
        self.assertTrue(torch.count_nonzero(fia_q[..., semantic_qk_dim:]) == 0)
        self.assertTrue(torch.count_nonzero(fia_k[..., semantic_qk_dim:]) == 0)

    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    @patch("vllm_ascend.attention.mla_v1.DeviceOperator")
    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_forward_prefill_non_power_of_two_heads(self, mock_fia, mock_device_operator, mock_get_current_vllm_config):
        """Test prefill with non-power-of-2 heads uses concat instead of query_rope/key_rope kwargs."""
        mock_get_current_vllm_config.return_value = MagicMock()
        mock_get_current_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.parallel_config.decode_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.cache_config.cache_dtype = "float16"
        num_heads = 20
        kwargs = {
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 32,
            "qk_head_dim": 96,
            "v_head_dim": 128,
            "q_lora_rank": 64,
            "q_proj": MagicMock(),
            "q_b_proj": MagicMock(),
            "kv_b_proj": MagicMock(),
            "o_proj": MagicMock(),
            "kv_a_proj_with_mqa": MagicMock(),
            "fused_qkv_a_proj": MagicMock(),
            "kv_a_layernorm": MagicMock(),
            "rotary_emb": MagicMock(),
            "g_proj": None,
            "use_mla_rope": True,
        }
        impl = AscendMLAImpl(
            num_heads=num_heads,
            head_size=1024,
            scale=0.1,
            num_kv_heads=num_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            **kwargs,
        )
        batch_size = 2
        q_nope = torch.randn(batch_size, num_heads, impl.qk_nope_head_dim)
        q_pe = torch.randn(batch_size, num_heads, impl.qk_rope_head_dim)
        k_nope = torch.randn(batch_size, num_heads, impl.qk_nope_head_dim)
        k_pe = torch.randn(batch_size, num_heads, impl.qk_rope_head_dim)
        value = torch.randn(batch_size, num_heads, impl.v_head_dim)
        kv_c_and_k_pe_cache = [torch.randn(10, 1, 1, 192), torch.randn(10, 1, 1, 32)]

        attn_metadata = MagicMock()
        prefill_metadata = MagicMock()
        prefill_metadata.actual_seq_lengths_q = [10, 20]
        prefill_metadata.attn_mask = torch.randn(1, 1, 20, 20)
        prefill_metadata.chunked_context = None
        attn_metadata.prefill = prefill_metadata

        mock_device_operator.kv_cache_load = MagicMock()
        mock_fia.return_value = (
            torch.randn(batch_size, num_heads, impl.v_head_dim),
            torch.randn(num_heads, batch_size),
        )

        result = impl._forward_prefill(q_nope, q_pe, k_nope, k_pe, value, kv_c_and_k_pe_cache, attn_metadata)

        # FIA should be called without query_rope/key_rope when head_padding > 0
        mock_fia.assert_called_once()
        call_kwargs = mock_fia.call_args.kwargs
        self.assertNotIn("query_rope", call_kwargs)
        self.assertNotIn("key_rope", call_kwargs)
        self.assertEqual(call_kwargs.get("num_heads"), num_heads)
        self.assertEqual(result.shape, (batch_size, num_heads * impl.v_head_dim))

    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading(self, mock_format_cast):
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        quant_method = MagicMock(spec=UnquantizedLinearMethod)
        layer.quant_method = quant_method
        shape_0 = self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim)
        shape_1 = self.impl.kv_lora_rank
        layer.weight = torch.randn(shape_0, shape_1)
        self.impl.kv_b_proj = layer
        mock_format_cast.return_value = layer.weight
        self.impl.process_weights_after_loading(torch.bfloat16)

        self.assertEqual(self.impl.W_UK_T.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UK_T.shape[1], self.impl.qk_nope_head_dim)
        self.assertEqual(self.impl.W_UK_T.shape[2], self.impl.kv_lora_rank)

        self.assertEqual(self.impl.W_UV.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UV.shape[1], self.impl.kv_lora_rank)
        self.assertEqual(self.impl.W_UV.shape[2], self.impl.v_head_dim)

    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_mlapo(self, mock_format_cast):
        # test with enable_mlapo=True
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        quant_method = MagicMock(spec=UnquantizedLinearMethod)
        layer.quant_method = quant_method
        shape_0 = self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim)
        shape_1 = self.impl.kv_lora_rank
        layer.weight = torch.randn(shape_0, shape_1)
        self.impl.kv_b_proj = layer
        mock_format_cast.return_value = layer.weight

        self.impl.enable_mlapo = True

        self.impl.process_weights_after_loading(torch.bfloat16)

        self.assertEqual(self.impl.W_UK_T.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UK_T.shape[1], self.impl.qk_nope_head_dim)
        self.assertEqual(self.impl.W_UK_T.shape[2], self.impl.kv_lora_rank)

        self.assertEqual(self.impl.W_UV.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UV.shape[1], self.impl.kv_lora_rank)
        self.assertEqual(self.impl.W_UV.shape[2], self.impl.v_head_dim)

    @patch("vllm_ascend.attention.mla_v1.get_current_hardware_profile")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_mlapo_a5(self, mock_format_cast, mock_get_ascend_device_type):
        # test with enable_mlapo=True and device_type=A5
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        quant_method = MagicMock(spec=UnquantizedLinearMethod)
        layer.quant_method = quant_method
        shape_0 = self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim)
        shape_1 = self.impl.kv_lora_rank
        layer.weight = torch.randn(shape_0, shape_1)
        self.impl.kv_b_proj = layer
        mock_format_cast.return_value = layer.weight
        self.impl.enable_mlapo = True
        mock_fused_qkv_a_proj = MagicMock()
        mock_quant_method = MagicMock()

        from vllm_ascend.attention.mla_v1 import AscendW8A8LinearMethod

        mock_quant_method.quant_method = MagicMock(spec=AscendW8A8LinearMethod)
        mock_fused_qkv_a_proj.quant_method = mock_quant_method
        self.impl.fused_qkv_a_proj = mock_fused_qkv_a_proj

        # set device_type=A5

        mock_get_ascend_device_type.return_value = get_hardware_profile(AscendDeviceType.A5)

        self.impl._process_weights_for_fused = MagicMock()

        self.impl.process_weights_after_loading(torch.bfloat16)

        self.impl._process_weights_for_fused.assert_called_once_with(torch.bfloat16)

        self.assertEqual(self.impl.W_UK_T.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UK_T.shape[1], self.impl.qk_nope_head_dim)
        self.assertEqual(self.impl.W_UK_T.shape[2], self.impl.kv_lora_rank)

        self.assertEqual(self.impl.W_UV.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UV.shape[1], self.impl.kv_lora_rank)
        self.assertEqual(self.impl.W_UV.shape[2], self.impl.v_head_dim)

    @patch("vllm_ascend.attention.mla_v1.get_current_hardware_profile")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_mlapo_non_a5(self, mock_format_cast, mock_get_ascend_device_type):
        # test with enable_mlapo=True and device_type!=A5
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        quant_method = MagicMock(spec=UnquantizedLinearMethod)
        layer.quant_method = quant_method
        shape_0 = self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim)
        shape_1 = self.impl.kv_lora_rank
        layer.weight = torch.randn(shape_0, shape_1)
        self.impl.kv_b_proj = layer
        mock_format_cast.return_value = layer.weight

        self.impl.enable_mlapo = True

        mock_fused_qkv_a_proj = MagicMock()
        mock_quant_method = MagicMock()
        from vllm_ascend.attention.mla_v1 import AscendW8A8LinearMethod

        mock_quant_method.quant_method = MagicMock(spec=AscendW8A8LinearMethod)
        mock_fused_qkv_a_proj.quant_method = mock_quant_method
        self.impl.fused_qkv_a_proj = mock_fused_qkv_a_proj

        mock_get_ascend_device_type.return_value = get_hardware_profile(AscendDeviceType.A2)

        self.impl._process_weights_for_fused = MagicMock()

        self.impl.process_weights_after_loading(torch.bfloat16)

        self.impl._process_weights_for_fused.assert_called_once_with(torch.bfloat16)

        self.assertEqual(self.impl.W_UK_T.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UK_T.shape[1], self.impl.qk_nope_head_dim)
        self.assertEqual(self.impl.W_UK_T.shape[2], self.impl.kv_lora_rank)

        self.assertEqual(self.impl.W_UV.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UV.shape[1], self.impl.kv_lora_rank)
        self.assertEqual(self.impl.W_UV.shape[2], self.impl.v_head_dim)

    @patch("vllm_ascend.attention.mla_v1.maybe_trans_nz")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_fa_quant(self, mock_format_cast, mock_maybe_trans_nz):
        # test with enable_mlapo=False and fa_quant_layer=True
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        quant_method = MagicMock(spec=UnquantizedLinearMethod)
        layer.quant_method = quant_method
        shape_0 = self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim)
        shape_1 = self.impl.kv_lora_rank
        layer.weight = torch.randn(shape_0, shape_1)
        self.impl.kv_b_proj = layer
        mock_format_cast.return_value = layer.weight

        self.impl.enable_mlapo = False
        self.impl.fa_quant_layer = True

        self.impl._process_weights_for_fused = MagicMock()

        mock_maybe_trans_nz.return_value = torch.randn(1, 2, 3)

        self.impl.process_weights_after_loading(torch.bfloat16)

        self.impl._process_weights_for_fused.assert_called_once()

        self.assertEqual(self.impl.W_UK_T.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UK_T.shape[1], self.impl.qk_nope_head_dim)
        self.assertEqual(self.impl.W_UK_T.shape[2], self.impl.kv_lora_rank)

        self.assertEqual(self.impl.W_UV.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UV.shape[1], self.impl.kv_lora_rank)
        self.assertEqual(self.impl.W_UV.shape[2], self.impl.v_head_dim)

    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_kv_b_proj(self, mock_format_cast):
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        quant_method = MagicMock(spec=UnquantizedLinearMethod)
        layer.quant_method = quant_method
        shape_0 = self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim)
        shape_1 = self.impl.kv_lora_rank
        layer.weight = torch.randn(shape_0, shape_1)
        self.impl.kv_b_proj = layer
        mock_format_cast.return_value = layer.weight

        self.impl.enable_mlapo = False
        self.impl.fa_quant_layer = False

        self.impl.process_weights_after_loading(torch.bfloat16)

        self.assertEqual(self.impl.W_UK_T.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UK_T.shape[1], self.impl.qk_nope_head_dim)
        self.assertEqual(self.impl.W_UK_T.shape[2], self.impl.kv_lora_rank)

        self.assertEqual(self.impl.W_UV.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UV.shape[1], self.impl.kv_lora_rank)
        self.assertEqual(self.impl.W_UV.shape[2], self.impl.v_head_dim)

    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_keeps_runtime_weight_address(self, mock_format_cast):
        """A weight update reload must refresh ``W_UV``/``W_UK_T`` in place.

        In graph + RL scenario the graph is captured once, so the addresses of
        ``W_UV``/``W_UK_T`` are baked into the captured graph. Re-triggering
        ``process_weights_after_loading`` (which is exactly what vLLM does
        after a layerwise weight update) therefore has to reuse the existing
        storage instead of rebinding the attributes.
        """
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        layer.quant_method = MagicMock(spec=UnquantizedLinearMethod)
        kv_b_proj_shape = (
            self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim),
            self.impl.kv_lora_rank,
        )
        layer.weight = torch.randn(*kv_b_proj_shape, dtype=torch.bfloat16)
        self.impl.kv_b_proj = layer
        mock_format_cast.return_value = layer.weight
        self.impl.enable_mlapo = False
        self.impl.fa_quant_layer = False

        self.impl.process_weights_after_loading(torch.bfloat16)
        w_uv_ptr = self.impl.W_UV.data_ptr()
        w_uk_t_ptr = self.impl.W_UK_T.data_ptr()
        old_w_uv = self.impl.W_UV.clone()

        # A weight update replaces the raw kv_b_proj weight; the derived
        # tensors must follow it while staying at the same address.
        layer.weight = torch.randn(*kv_b_proj_shape, dtype=torch.bfloat16)
        mock_format_cast.return_value = layer.weight
        self.impl.process_weights_after_loading(torch.bfloat16)

        self.assertEqual(self.impl.W_UV.data_ptr(), w_uv_ptr)
        self.assertEqual(self.impl.W_UK_T.data_ptr(), w_uk_t_ptr)

        # ... and the refreshed buffers must hold the new kv_b_proj split.
        expected_w_uk, expected_w_uv = layer.weight.T.view(
            self.impl.kv_lora_rank,
            self.impl.num_heads,
            self.impl.qk_nope_head_dim + self.impl.v_head_dim,
        ).split([self.impl.qk_nope_head_dim, self.impl.v_head_dim], dim=-1)
        torch.testing.assert_close(self.impl.W_UV, expected_w_uv.transpose(0, 1).contiguous())
        torch.testing.assert_close(self.impl.W_UK_T, expected_w_uk.permute(1, 2, 0).contiguous())
        self.assertFalse(torch.equal(self.impl.W_UV, old_w_uv))

    @patch("vllm_ascend.attention.mla_v1.maybe_trans_nz")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_refreshes_prolog_v3_weights(self, mock_format_cast, mock_maybe_trans_nz):
        """A weight reload must refresh graph-captured PROLOG_V3 projections."""
        self.impl.num_heads = 8
        self.impl.num_heads_padded = 8
        self.impl.head_padding = 0
        self.impl.q_a_layernorm = SimpleNamespace(
            weight=SimpleNamespace(data=torch.ones(self.impl.q_lora_rank)),
            variance_epsilon=1e-6,
        )
        self.impl.kv_a_layernorm = SimpleNamespace(
            weight=SimpleNamespace(data=torch.ones(self.impl.kv_lora_rank)),
            variance_epsilon=1e-6,
        )

        kv_b_proj = MagicMock(spec=LinearBase)
        kv_b_proj.input_size_per_partition = 10
        kv_b_proj.quant_method = MagicMock(spec=UnquantizedLinearMethod)
        kv_b_proj.weight = torch.randn(
            self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim),
            self.impl.kv_lora_rank,
            dtype=torch.bfloat16,
        )
        self.impl.kv_b_proj = kv_b_proj
        mock_format_cast.side_effect = lambda tensor, _format: tensor
        mock_maybe_trans_nz.side_effect = lambda tensor: tensor
        self.impl.enable_mlapo = False
        self.impl.fa_quant_layer = False

        quant_method = object.__new__(AscendW8A8LinearMethod)
        fused_output_dim = self.impl.q_lora_rank + self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        q_output_dim = self.impl.num_heads * self.impl.qk_head_dim
        fused_weight = torch.ones(self.impl.q_lora_rank, fused_output_dim, dtype=torch.float32)
        q_weight = torch.ones(self.impl.q_lora_rank, q_output_dim, dtype=torch.float32)
        fused_scale = torch.ones(fused_output_dim, dtype=torch.float32)
        q_scale = torch.ones(q_output_dim, dtype=torch.float32)
        self.impl.fused_qkv_a_proj = SimpleNamespace(
            weight=SimpleNamespace(data=fused_weight),
            weight_scale=fused_scale,
            quant_method=SimpleNamespace(quant_method=quant_method),
        )
        self.impl.q_proj = SimpleNamespace(
            weight=SimpleNamespace(data=q_weight),
            weight_scale=q_scale,
            quant_method=SimpleNamespace(quant_method=quant_method),
            _chunk_size=0,
        )
        self.impl._prolog_v3_weights = None

        self.impl.process_weights_after_loading(torch.bfloat16)
        prepared = self.impl._prepare_prolog_v3_weights()
        captured_ptrs = {key: value.data_ptr() for key, value in prepared.items() if isinstance(value, torch.Tensor)}

        fused_weight.fill_(2.0)
        q_weight.fill_(3.0)
        fused_scale.fill_(4.0)
        q_scale.fill_(5.0)
        self.impl.process_weights_after_loading(torch.bfloat16)

        refreshed = self.impl._prepare_prolog_v3_weights()
        assert refreshed is prepared
        for key, captured_ptr in captured_ptrs.items():
            assert refreshed[key].data_ptr() == captured_ptr

        torch.testing.assert_close(refreshed["weight_dq"], fused_weight[:, : self.impl.q_lora_rank].contiguous())
        torch.testing.assert_close(
            refreshed["weight_dkv_kr"],
            fused_weight[:, self.impl.q_lora_rank :].contiguous(),
        )
        torch.testing.assert_close(refreshed["weight_uq_qr"], q_weight.contiguous())
        torch.testing.assert_close(
            refreshed["dequant_scale_w_dq"],
            fused_scale.unsqueeze(0)[..., : self.impl.q_lora_rank],
        )
        torch.testing.assert_close(
            refreshed["dequant_scale_w_dkv_kr"],
            fused_scale.unsqueeze(0)[..., self.impl.q_lora_rank :],
        )
        torch.testing.assert_close(refreshed["dequant_scale_w_uq_qr"], q_scale.unsqueeze(0))

    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_rebinds_incompatible_value(self, mock_format_cast):
        """An incompatible reload must rebind instead of raising from ``copy_``.

        Main copies a smaller value into the parameter's existing storage, so
        the new shape must be accepted.
        """
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        layer.quant_method = MagicMock(spec=UnquantizedLinearMethod)
        layer.weight = torch.randn(
            self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim),
            self.impl.kv_lora_rank,
            dtype=torch.bfloat16,
        )
        self.impl.kv_b_proj = layer
        mock_format_cast.return_value = layer.weight
        self.impl.enable_mlapo = False
        self.impl.fa_quant_layer = False

        self.impl.process_weights_after_loading(torch.bfloat16)
        w_uv_ptr = self.impl.W_UV.data_ptr()

        # Narrow the layer: the re-derived split is still a valid value, but it
        # no longer fits the buffer that is already stored.
        self.impl.num_heads //= 2
        layer.weight = torch.randn(
            self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim),
            self.impl.kv_lora_rank,
            dtype=torch.bfloat16,
        )
        mock_format_cast.return_value = layer.weight

        self.impl.process_weights_after_loading(torch.bfloat16)

        # Main copies a smaller value into the parameter's own storage, so
        # the address captured by graphs is preserved.
        self.assertEqual(self.impl.W_UV.data_ptr(), w_uv_ptr)
        self.assertEqual(
            self.impl.W_UV.shape,
            (self.impl.num_heads, self.impl.kv_lora_rank, self.impl.v_head_dim),
        )
        self.assertEqual(
            self.impl.W_UK_T.shape,
            (self.impl.num_heads, self.impl.qk_nope_head_dim, self.impl.kv_lora_rank),
        )

    def test_compute_prefill_context_none(self):
        batch_size = 4
        kv_cache = torch.randn(10, 1, 1, 192)
        query = torch.randn(batch_size, self.impl.num_heads, self.impl.qk_head_dim)
        metadata = MagicMock()
        metadata.prefill = None
        prefix_out = torch.randn(2, 16, 128)
        prefix_lse = torch.randn(2, 16, 8)
        q_pe = query[..., self.impl.qk_nope_head_dim :]
        q_nope = query[..., : self.impl.qk_nope_head_dim]

        out, lse = self.impl._compute_prefill_context(q_nope, q_pe, kv_cache, 32, metadata, prefix_out, prefix_lse)

        self.assertTrue(torch.equal(prefix_out, out))
        self.assertTrue(torch.equal(prefix_lse, lse))

    def test_compute_prefill_context_empty_iters(self):
        # test compute_prefill_context with iters == 0
        batch_size = 4
        kv_cache = [torch.randn(10, 1, 1, 192), torch.randn(10, 1, 1, 32)]
        query = torch.randn(batch_size, self.impl.num_heads, self.impl.qk_head_dim)

        # Create a mock metadata where prefill_metadata.chunked_context.seq_tot is an empty list, so that iters == 0
        metadata = MagicMock()
        prefill_metadata = MagicMock()
        chunked_context = MagicMock()
        chunked_context.seq_tot = []  # iters == 0
        prefill_metadata.chunked_context = chunked_context
        metadata.prefill = prefill_metadata

        prefix_out = torch.randn(2, 16, 128)
        prefix_lse = torch.randn(2, 16, 8)
        q_pe = query[..., self.impl.qk_nope_head_dim :]
        q_nope = query[..., : self.impl.qk_nope_head_dim]

        out, lse = self.impl._compute_prefill_context(q_nope, q_pe, kv_cache, 32, metadata, prefix_out, prefix_lse)

        self.assertTrue(torch.equal(prefix_out, out))
        self.assertTrue(torch.equal(prefix_lse, lse))

    @patch("torch_npu.npu_gather_pa_kv_cache")
    @patch("torch_npu.npu_attention_update")
    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_compute_prefill_context(self, mock_fia, mock_update, mock_load):
        S, N, D, VD = 2, self.impl.num_heads, self.impl.qk_head_dim, self.impl.v_head_dim
        _, AND = self.impl.qk_rope_head_dim, self.impl.qk_nope_head_dim
        latent_kv_dim = self.impl.kv_lora_rank
        num_blocks, block_size = 100, 20
        query = torch.randn(S, N, D)
        q_nope = query[..., : self.impl.qk_nope_head_dim]
        q_pe = query[..., self.impl.qk_nope_head_dim :]
        kv_cache_0 = torch.randn(num_blocks, block_size, N, latent_kv_dim)
        kv_cache_1 = torch.randn(num_blocks, block_size, N, D)
        kv_cache = [kv_cache_0, kv_cache_1]
        prefix_out = torch.randn(S, N, VD)
        prefix_lse = torch.randn(N, S)

        self.impl.kv_b_proj.return_value = (torch.randn(8, N, VD + AND),)

        # Mock FIA to return output and lse
        mock_fia.return_value = (torch.randn(S, N, VD), torch.randn(N, S))
        # Mock attention_update to return merged output
        mock_update.return_value = (torch.randn(S * N, VD), None)

        chunk_ctx = MagicMock()
        chunk_ctx.seq_tot = [8]
        chunk_ctx.chunk_seq_lens = [torch.tensor([8])]
        chunk_ctx.chunk_seq_lens_npu = [torch.tensor([8])]
        chunk_ctx.starts = [torch.tensor([0])]

        prefill_meta = MagicMock()
        prefill_meta.chunked_context = chunk_ctx
        prefill_meta.query_lens = torch.tensor([S])
        prefill_meta.block_table = torch.randint(0, 100, (S, 4))

        meta = MagicMock()
        meta.prefill = prefill_meta
        self.impl.prefill_mask = torch.triu(torch.ones(512, 512, device=q_nope.device, dtype=q_nope.dtype), 1)

        out, lse = self.impl._compute_prefill_context(q_nope, q_pe, kv_cache, 32, meta, prefix_out, prefix_lse)

        mock_load.assert_called_once()
        mock_fia.assert_called_once()
        mock_update.assert_called_once()

        projected_kv = self.impl.kv_b_proj.call_args.args[0]
        self.assertEqual(projected_kv.shape[-1], latent_kv_dim)
        self.assertEqual(out.shape, prefix_out.shape)

    @patch("vllm_ascend.attention.mla_v1.DeviceOperator")
    @patch("torch_npu.npu_attention_update")
    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_compute_prefill_context_slices_physical_draft_cache_rank(
        self,
        mock_fia,
        mock_update,
        mock_device_operator,
    ):
        num_tokens = 2
        context_tokens = 4
        semantic_rank = 256
        cache_rank = 512
        physical_qk_dim = 128
        self.impl.kv_lora_rank = semantic_rank
        self.impl.kv_cache_lora_rank = cache_rank
        self.impl.prefill_qk_head_dim = physical_qk_dim

        semantic_q_nope = torch.randn(
            num_tokens,
            self.impl.num_heads,
            self.impl.qk_nope_head_dim,
        )
        q_nope = self.impl._pad_prefill_qk(semantic_q_nope)
        q_pe = torch.randn(
            num_tokens,
            self.impl.num_heads,
            self.impl.qk_rope_head_dim,
        )
        cached_kv = torch.randn(
            context_tokens,
            self.impl.num_heads,
            cache_rank,
        )
        cached_rope = torch.randn(
            context_tokens,
            self.impl.num_heads,
            self.impl.qk_rope_head_dim,
        )
        kv_cache = [
            torch.randn(1, context_tokens, self.impl.num_heads, cache_rank),
            torch.randn(
                1,
                context_tokens,
                self.impl.num_heads,
                self.impl.qk_rope_head_dim,
            ),
        ]
        prefix_out = torch.randn(
            num_tokens,
            self.impl.num_heads,
            self.impl.v_head_dim,
        )
        prefix_lse = torch.randn(self.impl.num_heads, num_tokens)

        def load_cache(*args, **kwargs):
            kwargs["key"].copy_(cached_kv)
            kwargs["value"].copy_(cached_rope)

        mock_device_operator.kv_cache_load.side_effect = load_cache
        self.impl.kv_b_proj.return_value = (
            torch.randn(
                context_tokens,
                self.impl.num_heads,
                self.impl.qk_nope_head_dim + self.impl.v_head_dim,
            ),
        )
        mock_fia.return_value = (
            torch.randn(
                num_tokens,
                self.impl.num_heads,
                self.impl.v_head_dim,
            ),
            torch.randn(self.impl.num_heads, num_tokens),
        )
        mock_update.return_value = (
            torch.randn(
                num_tokens * self.impl.num_heads,
                self.impl.v_head_dim,
            ),
            None,
        )

        chunk_ctx = MagicMock()
        chunk_ctx.seq_tot = [context_tokens]
        chunk_ctx.chunk_seq_lens_npu = [torch.tensor([context_tokens])]
        chunk_ctx.starts = [torch.tensor([0])]
        chunk_ctx.chunk_actual_seq_lengths_kv_list = [[context_tokens]]
        prefill_meta = MagicMock()
        prefill_meta.chunked_context = chunk_ctx
        prefill_meta.actual_seq_lengths_q = [num_tokens]
        prefill_meta.block_table = torch.zeros((1, 1), dtype=torch.int32)
        metadata = MagicMock()
        metadata.prefill = prefill_meta

        self.impl._compute_prefill_context(
            q_nope,
            q_pe,
            kv_cache,
            self.impl.qk_rope_head_dim,
            metadata,
            prefix_out,
            prefix_lse,
        )

        projected_kv = self.impl.kv_b_proj.call_args.args[0]
        self.assertEqual(projected_kv.shape[-1], semantic_rank)
        torch.testing.assert_close(projected_kv, cached_kv[..., :semantic_rank])
        fia_query = mock_fia.call_args.args[0]
        fia_key = mock_fia.call_args.args[1]
        self.assertEqual(fia_query.shape[-1], physical_qk_dim)
        self.assertEqual(fia_key.shape[-1], physical_qk_dim)
        torch.testing.assert_close(fia_query, q_nope)
        torch.testing.assert_close(fia_query[..., : self.impl.qk_nope_head_dim], semantic_q_nope)

    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    @patch("torch_npu.npu_gather_pa_kv_cache")
    @patch("torch_npu.npu_attention_update")
    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_compute_prefill_context_non_power_of_two_heads(
        self, mock_fia, mock_update, mock_load, mock_get_current_vllm_config
    ):
        """Test prefill context with non-power-of-2 heads uses concat for query and key."""
        mock_get_current_vllm_config.return_value = MagicMock()
        mock_get_current_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.parallel_config.decode_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.cache_config.cache_dtype = "float16"
        num_heads = 20
        kwargs = {
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 32,
            "qk_head_dim": 96,
            "v_head_dim": 128,
            "q_lora_rank": 64,
            "q_proj": MagicMock(),
            "q_b_proj": MagicMock(),
            "kv_b_proj": MagicMock(),
            "o_proj": MagicMock(),
            "kv_a_proj_with_mqa": MagicMock(),
            "fused_qkv_a_proj": MagicMock(),
            "kv_a_layernorm": MagicMock(),
            "rotary_emb": MagicMock(),
            "g_proj": None,
            "use_mla_rope": True,
        }
        impl = AscendMLAImpl(
            num_heads=num_heads,
            head_size=1024,
            scale=0.1,
            num_kv_heads=num_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            **kwargs,
        )
        S, N, D, VD = 2, num_heads, impl.qk_head_dim, impl.v_head_dim
        latent_kv_dim = impl.kv_lora_rank
        num_blocks, block_size = 100, 20
        query = torch.randn(S, N, D)
        q_nope = query[..., : impl.qk_nope_head_dim]
        q_pe = query[..., impl.qk_nope_head_dim :]
        kv_cache_0 = torch.randn(num_blocks, block_size, N, latent_kv_dim)
        kv_cache_1 = torch.randn(num_blocks, block_size, N, D)
        kv_cache = [kv_cache_0, kv_cache_1]
        prefix_out = torch.randn(S, N, VD)
        prefix_lse = torch.randn(N, S)

        impl.kv_b_proj.return_value = (torch.randn(8, N, VD + impl.qk_nope_head_dim),)

        mock_fia.return_value = (torch.randn(S, N, VD), torch.randn(N, S))
        mock_update.return_value = (torch.randn(S * N, VD), None)

        chunk_ctx = MagicMock()
        chunk_ctx.seq_tot = [8]
        chunk_ctx.chunk_seq_lens = [torch.tensor([8])]
        chunk_ctx.chunk_seq_lens_npu = [torch.tensor([8])]
        chunk_ctx.starts = [torch.tensor([0])]
        chunk_ctx.chunk_actual_seq_lengths_kv_list = [[8]]

        prefill_meta = MagicMock()
        prefill_meta.chunked_context = chunk_ctx
        prefill_meta.query_lens = torch.tensor([S])
        prefill_meta.block_table = torch.randint(0, 100, (S, 4))

        meta = MagicMock()
        meta.prefill = prefill_meta

        out, lse = impl._compute_prefill_context(q_nope, q_pe, kv_cache, 32, meta, prefix_out, prefix_lse)

        mock_fia.assert_called_once()
        call_kwargs = mock_fia.call_args.kwargs
        self.assertNotIn("query_rope", call_kwargs)
        self.assertNotIn("key_rope", call_kwargs)
        self.assertEqual(out.shape, prefix_out.shape)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("vllm_ascend.attention.mla_v1.AscendMLAImpl._v_up_proj")
    @patch("torch_npu.npu_fused_infer_attention_score_v2")
    def test_forward_decode_without_graph(
        self, mock_npu_fused_infer_attention_score_v2, mock_up_proj, mock_get_forward_context
    ):
        num_tokens = 100
        block_size = 4
        q_nope = torch.randn(num_tokens, self.impl.num_heads, self.impl.qk_nope_head_dim)
        q_pe = torch.randn(num_tokens, self.impl.num_heads, self.impl.qk_rope_head_dim)
        k_nope = torch.randn(num_tokens, self.impl.num_heads, self.impl.qk_nope_head_dim)
        k_pe = torch.randn(num_tokens, self.impl.num_heads, self.impl.qk_rope_head_dim)
        metadata = MagicMock()
        metadata.decode = MagicMock()
        metadata.decode.block_table = MagicMock()
        metadata.decode.actual_seq_lengths = 10
        mock_npu_fused_infer_attention_score_v2.return_value = [
            torch.randn(num_tokens, self.impl.num_heads, self.impl.kv_lora_rank),
            None,
        ]
        mock_up_proj.return_value = torch.randn(num_tokens, self.impl.num_heads, self.impl.v_head_dim)
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        result = self.impl._forward_decode(
            DecodeMLAPreprocessResult(
                q_nope,
                q_pe,
                k_nope,
                k_pe,
            ),
            block_size,
            metadata,
        )
        self.assertEqual(result.shape[0], num_tokens)
        self.assertEqual(result.shape[1], self.impl.num_heads)
        self.assertEqual(result.shape[2], self.impl.v_head_dim)
        mock_up_proj.assert_called_once()
        mock_npu_fused_infer_attention_score_v2.assert_called_once()

    def test_kvpp_waits_after_projection_before_cache_access(self):
        from vllm_ascend.attention import mla_v1

        hidden = torch.zeros(2, 4)
        kv_cache = (torch.zeros(2, 1, 2), torch.zeros(2, 1, 2))
        events: list[object] = []

        def record_event(name, result):
            events.append(name)
            return result

        width = self.impl.q_lora_rank + self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        decode, prefill = object(), object()
        for decodes, prefills in ((1, 0), (0, 1), (1, 1)):
            with self.subTest(decodes=decodes, prefills=prefills):
                events.clear()

                def project(_hidden):
                    events.append("projection")
                    return (torch.zeros(2, width),)

                self.impl.fused_qkv_a_proj = project
                self.impl.q_a_layernorm = torch.nn.Identity()
                self.impl.layerwise_kv_cache_hook = SimpleNamespace(
                    wait_for_layer=lambda name: events.append(("wait", name))
                )
                self.impl.mla_preprocess_decode = MagicMock(
                    side_effect=lambda *_args: record_event("decode_cache", decode)
                )
                self.impl.mla_preprocess_prefill = MagicMock(
                    side_effect=lambda *_args: record_event("prefill_cache", prefill)
                )
                metadata = SimpleNamespace(num_actual_tokens=2, num_decodes=decodes, num_prefills=prefills)
                with (
                    patch.object(mla_v1, "wait_for_kv_layer_from_connector"),
                    patch.object(mla_v1, "notify_kv_cache_written"),
                ):
                    actual = self.impl._mla_preprocess("layer", hidden, kv_cache, metadata)
                expected = ["projection", ("wait", "layer")]
                if decodes:
                    expected.append("decode_cache")
                if prefills:
                    expected.append("prefill_cache")
                self.assertEqual(events, expected)
                self.assertEqual(actual, (decode if decodes else None, prefill if prefills else None, None))

    def test_kvpp_fused_decode_and_profile_hook(self):
        from vllm_ascend.attention import mla_v1

        events: list[object] = []

        def record_event(name, result):
            events.append(name)
            return result

        self.impl.num_heads = 1
        self.impl.v_head_dim = 2
        self.impl.use_output_gate = False
        self.impl.fa_quant_layer = False
        self.impl.enable_mlapo = True
        self.impl.use_mla_rope = True
        self.impl.layerwise_kv_cache_hook = SimpleNamespace(wait_for_layer=lambda name: events.append(("wait", name)))
        result = SimpleNamespace(ql_nope=None, q_pe=None, k_nope=None, k_pe=None, dequant_scale_q_nope=None)
        self.impl.mla_preprocess_only_decode = MagicMock(
            side_effect=lambda *_args: record_event("fused_cache", (result, None))
        )
        self.impl._forward_decode = MagicMock(return_value=torch.ones(2, 2))
        self.impl.o_proj = MagicMock(side_effect=lambda x, **_kwargs: (x,))
        hidden, output = torch.zeros(2, 4), torch.empty(2, 2)
        metadata = SimpleNamespace(
            external_flashmla=None, num_actual_tokens=2, num_decodes=2, num_prefills=0, num_decode_tokens=2
        )
        with (
            patch.object(mla_v1, "_EXTRA_CTX", SimpleNamespace(num_tokens=2)),
            patch.object(mla_v1, "maybe_save_kv_layer_to_connector"),
            patch.object(
                mla_v1,
                "wait_for_kv_layer_from_connector",
                side_effect=lambda name: events.append(("connector_wait", name)),
            ),
        ):
            self.assertIs(self.impl.forward("layer", hidden, (torch.zeros(2, 1, 2),), metadata, output), output)
            self.assertTrue(torch.all(output == 1))
            self.assertEqual(events, [("connector_wait", "layer"), ("wait", "layer"), "fused_cache"])
            events.clear()
            self.impl.forward("layer", hidden, (), None, output)
        self.assertEqual(events, [])
        self.assertEqual(torch.count_nonzero(output).item(), 0)

    def test_mla_preprocess(self):
        batch_size = 4
        seq_len = 8
        hidden_size = 1024
        hidden_states = torch.randn(batch_size * seq_len, hidden_size)

        kv_cache = MagicMock()

        attn_metadata = MagicMock()
        attn_metadata.num_decodes = 2
        attn_metadata.num_prefills = 2
        attn_metadata.num_decode_tokens = 2
        attn_metadata.num_actual_tokens = 4
        num_prefill_tokens = 2
        attn_metadata.slot_mapping = torch.arange(4)
        attn_metadata.decode.cos = torch.randn(2, 64)
        attn_metadata.decode.sin = torch.randn(2, 64)
        attn_metadata.prefill.cos = torch.randn(2, 64)
        attn_metadata.prefill.sin = torch.randn(2, 64)

        self.impl.q_a_layernorm = MagicMock()
        self.impl.q_a_layernorm.return_value = torch.randn(
            attn_metadata.num_actual_tokens, self.impl.num_heads, self.impl.qk_rope_head_dim
        )
        self.impl.kv_a_proj_with_mqa = MagicMock()
        self.impl.kv_a_proj_with_mqa.return_value = [
            torch.randn(num_prefill_tokens, self.impl.num_heads, self.impl.qk_rope_head_dim + self.impl.kv_lora_rank)
        ]
        self.impl.fused_qkv_a_proj = MagicMock()
        self.impl.fused_qkv_a_proj.return_value = [
            torch.randn(
                num_prefill_tokens,
                self.impl.num_heads,
                self.impl.qk_rope_head_dim + self.impl.kv_lora_rank + self.impl.q_lora_rank,
            )
        ]
        self.impl.q_proj = MagicMock()
        self.impl.q_proj.return_value = [torch.randn(num_prefill_tokens, self.impl.num_heads, self.impl.qk_head_dim)]
        self.impl.kv_b_proj = MagicMock()
        self.impl.kv_b_proj.return_value = [
            torch.randn(num_prefill_tokens, self.impl.num_heads, self.impl.v_head_dim + self.impl.qk_nope_head_dim)
        ]
        self.impl.rope_single = MagicMock(side_effect=lambda x, cos, sin: x)
        self.impl.exec_kv_decode = MagicMock()
        self.impl.exec_kv_decode.return_value = [MagicMock(), MagicMock()]
        self.impl.exec_kv_prefill = MagicMock()
        self.impl.exec_kv_prefill.return_value = [
            torch.randn(num_prefill_tokens, self.impl.num_heads, self.impl.qk_rope_head_dim),
            torch.randn(num_prefill_tokens, self.impl.num_heads, self.impl.kv_lora_rank),
        ]
        self.impl._q_proj_and_k_up_proj = MagicMock()
        self.impl._q_proj_and_k_up_proj.return_value = [MagicMock(), MagicMock()]
        self.impl.num_kv_heads = self.impl.num_heads

        decode_res, prefill_res, gate = self.impl._mla_preprocess("mock_layer", hidden_states, kv_cache, attn_metadata)

        self.assertIsNotNone(decode_res)
        self.assertIsNotNone(prefill_res)
        self.assertIsNone(gate)

    def test_mla_preprocess_prefill_pcp_empty_rank(self):
        self.impl.use_pcp = True
        self.impl.num_heads = self.impl.q_projection_heads = 2
        self.impl.num_kv_heads = 1
        self.impl.rope_single = MagicMock(side_effect=lambda x, cos, sin: x)
        self.impl.exec_kv_prefill = MagicMock()

        for num_tokens in (0, 1, 3):
            with self.subTest(num_tokens=num_tokens):
                padded_tokens = max(1, num_tokens)
                q_c = torch.zeros(padded_tokens, self.impl.q_lora_rank)
                kv = torch.zeros(padded_tokens, self.impl.kv_lora_rank + self.impl.qk_rope_head_dim)
                metadata = SimpleNamespace(
                    num_decode_tokens=0,
                    num_actual_tokens=num_tokens,
                    slot_mapping=torch.arange(2 * padded_tokens),
                    prefill=SimpleNamespace(
                        cos=torch.zeros(padded_tokens, self.impl.qk_rope_head_dim),
                        sin=torch.zeros(padded_tokens, self.impl.qk_rope_head_dim),
                        pcp_local_num_input_tokens=padded_tokens,
                    ),
                )
                self.impl.q_proj.return_value = (torch.zeros(num_tokens, 2 * self.impl.qk_head_dim),)
                self.impl.kv_b_proj.return_value = (
                    torch.zeros(num_tokens, 2 * (self.impl.qk_nope_head_dim + self.impl.v_head_dim)),
                )
                self.impl.exec_kv_prefill.return_value = (
                    torch.ones(num_tokens, 1, 1, self.impl.qk_rope_head_dim),
                    torch.zeros(num_tokens, 1, 1, self.impl.kv_lora_rank),
                )

                result = self.impl.mla_preprocess_prefill(q_c, kv, (), metadata)

                self.assertEqual(self.impl.exec_kv_prefill.call_args.args[0].shape[0], padded_tokens)
                self.assertEqual(result.q_nope.shape, (num_tokens, 2, self.impl.qk_nope_head_dim))
                self.assertEqual(result.q_pe.shape, (num_tokens, 2, self.impl.qk_rope_head_dim))
                self.assertEqual(result.k_nope.shape, (num_tokens, 2, self.impl.qk_nope_head_dim))
                self.assertEqual(result.value.shape, (num_tokens, 2, self.impl.v_head_dim))
                torch.testing.assert_close(result.k_pe, torch.ones(num_tokens, 2, self.impl.qk_rope_head_dim))

    @patch("vllm_ascend.attention.mla_v1.DeviceOperator.reshape_and_cache")
    @patch("torch_npu.npu_interleave_rope")
    @patch("torch_npu.npu_kv_rmsnorm_rope_cache")
    def test_mla_preprocess_prefill_without_rope(self, mock_rope_cache, mock_rope, mock_cache):
        self.impl.use_mla_rope = False
        self.impl.num_heads = self.impl.num_kv_heads = self.impl.q_projection_heads = 1
        self.impl.qk_nope_head_dim = self.impl.qk_rope_head_dim = 2
        self.impl.qk_head_dim = 4
        self.impl.kv_lora_rank = self.impl.v_head_dim = 2
        self.impl.q_proj.side_effect = lambda x: (x,)
        self.impl.kv_a_layernorm = torch.nn.Identity()
        self.impl.kv_b_proj.side_effect = lambda x: (torch.cat((x, x), dim=-1),)

        q_c = torch.arange(16, dtype=torch.float32).view(4, 4)
        kv_no_split = q_c + 100
        kv_cache = (torch.empty(4, 1, 2), torch.empty(4, 1, 2))
        for num_decode_tokens in (0, 1):
            with self.subTest(num_decode_tokens=num_decode_tokens):
                num_actual_tokens = num_decode_tokens + 2
                metadata = SimpleNamespace(
                    num_decode_tokens=num_decode_tokens,
                    num_actual_tokens=num_actual_tokens,
                    slot_mapping=torch.arange(4),
                    prefill=SimpleNamespace(cos=None, sin=None),
                )
                result = self.impl.mla_preprocess_prefill(q_c, kv_no_split, kv_cache, metadata)

                q = q_c[num_decode_tokens:num_actual_tokens].unsqueeze(1)
                kv = kv_no_split[num_decode_tokens:num_actual_tokens].unsqueeze(1)
                torch.testing.assert_close(result.q_nope, q[..., :2])
                torch.testing.assert_close(result.q_pe, q[..., 2:])
                torch.testing.assert_close(result.k_nope, kv[..., :2])
                torch.testing.assert_close(result.k_pe, kv[..., 2:])
                torch.testing.assert_close(result.value, kv[..., :2])
                torch.testing.assert_close(mock_cache.call_args.kwargs["key"], kv[..., :2])
                torch.testing.assert_close(mock_cache.call_args.kwargs["value"], kv[..., 2:])
                torch.testing.assert_close(
                    mock_cache.call_args.kwargs["slot_mapping"],
                    metadata.slot_mapping[num_decode_tokens:num_actual_tokens],
                )
        mock_rope.assert_not_called()
        mock_rope_cache.assert_not_called()

    @patch("vllm_ascend.attention.mla_v1.torch_npu.npu_kv_rmsnorm_rope_cache", create=True)
    def test_exec_kv_prefill(self, mock_kv_rmsnorm_rope_cache):
        B = 2
        N = self.impl.num_kv_heads
        self.impl.kv_lora_rank = 512
        D = self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        kv_no_split = torch.randn(B, N, D)
        self.impl.enable_kv_nz = None
        self.impl.kv_a_layernorm.weight = MagicMock()
        self.impl.kv_a_layernorm.variance_epsilon = MagicMock()
        cos = MagicMock()
        sin = MagicMock()
        slots = MagicMock()
        kv_cache = [MagicMock(), MagicMock()]

        mock_kv_rmsnorm_rope_cache.return_value = [
            None,
            None,
            torch.randn(B, N, 1, self.impl.qk_rope_head_dim),
            torch.randn(B, N, 1, self.impl.kv_lora_rank),
        ]

        k_pe, k_nope = self.impl.exec_kv_prefill(kv_no_split, cos, sin, kv_cache, slots)

        self.assertEqual(k_pe.shape[-1], self.impl.qk_rope_head_dim)
        self.assertEqual(k_nope.shape[-1], self.impl.kv_lora_rank)

    @patch("vllm_ascend.attention.mla_v1.torch_npu.npu_kv_rmsnorm_rope_cache", create=True)
    def test_exec_kv_prefill_with_fa_quant(self, mock_kv_rmsnorm_rope_cache):
        # if fa_quant_layer is True
        B = 2
        N = self.impl.num_kv_heads
        self.impl.kv_lora_rank = 512
        D = self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        kv_no_split = torch.randn(B, N, D)
        self.impl.enable_kv_nz = None
        self.impl.fa_quant_layer = True
        self.impl.support_fp8_attention = True
        self.impl.fak_descale_reciprocal = MagicMock()
        self.impl.kv_a_layernorm.weight = MagicMock()
        self.impl.kv_a_layernorm.variance_epsilon = MagicMock()
        cos = MagicMock()
        sin = MagicMock()
        slots = MagicMock()
        kv_cache = [MagicMock(), MagicMock()]

        block_size = 1

        mock_kv_rmsnorm_rope_cache.return_value = [
            None,
            None,
            torch.randn(B, N, block_size, self.impl.qk_rope_head_dim),
            torch.randn(B, N, block_size, self.impl.kv_lora_rank),
        ]

        k_pe, k_nope = self.impl.exec_kv_prefill(kv_no_split, cos, sin, kv_cache, slots)

        self.assertEqual(k_pe.shape[-1], self.impl.qk_rope_head_dim)
        self.assertEqual(k_nope.shape[-1], self.impl.kv_lora_rank)

    @patch("vllm_ascend.attention.mla_v1.torch_npu.npu_kv_rmsnorm_rope_cache", create=True)
    def test_exec_kv_decode(self, mock_kv_rmsnorm_rope_cache):
        B = 2
        N = self.impl.num_kv_heads
        self.impl.kv_lora_rank = 512
        D = self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        kv_no_split = torch.randn(B, N, D)
        self.impl.enable_kv_nz = None
        self.impl.kv_a_layernorm.weight = MagicMock()
        self.impl.kv_a_layernorm.variance_epsilon = MagicMock()
        cos = MagicMock()
        sin = MagicMock()
        slots = MagicMock()
        kv_cache = [MagicMock(), MagicMock()]

        mock_kv_rmsnorm_rope_cache.return_value = [
            torch.randn(B, N, 1, self.impl.qk_rope_head_dim),
            torch.randn(B, N, 1, self.impl.kv_lora_rank),
            None,
            None,
        ]

        k_pe, k_nope = self.impl.exec_kv_decode(kv_no_split, cos, sin, kv_cache, slots)

        self.assertEqual(k_pe.shape[-1], self.impl.qk_rope_head_dim)
        self.assertEqual(k_nope.shape[-1], self.impl.kv_lora_rank)

    @patch("vllm_ascend.attention.mla_v1.DeviceOperator.reshape_and_cache")
    @patch("torch_npu.npu_interleave_rope")
    @patch("torch_npu.npu_rms_norm")
    @patch("torch_npu.npu_kv_rmsnorm_rope_cache")
    def test_exec_kv_unfused_for_unsupported_rank(
        self,
        mock_kv_rmsnorm_rope_cache,
        mock_npu_rms_norm,
        mock_npu_interleave_rope,
        mock_reshape_and_cache,
    ):
        B = 2
        N = self.impl.num_kv_heads
        self.impl.kv_lora_rank = 256
        self.impl.kv_cache_lora_rank = 512
        self.impl.qk_rope_head_dim = 64
        self.impl.enable_kv_nz = False
        self.impl.fa_quant_layer = False
        D = self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        kv_no_split = torch.randn(B, N, D)
        k_nope = torch.randn(B, N, 1, self.impl.kv_lora_rank)
        k_pe = torch.randn(B, N, 1, self.impl.qk_rope_head_dim)
        mock_npu_rms_norm.return_value = (k_nope, MagicMock())
        mock_npu_interleave_rope.return_value = k_pe
        cos = MagicMock()
        sin = MagicMock()
        slots = torch.tensor([3, 129], dtype=torch.int64)
        kv_cache = [MagicMock(), MagicMock()]

        decode_k_pe, decode_k_nope = self.impl.exec_kv_decode(
            kv_no_split,
            cos,
            sin,
            kv_cache,
            slots,
        )
        prefill_k_pe, prefill_k_nope = self.impl.exec_kv_prefill(
            kv_no_split,
            cos,
            sin,
            kv_cache,
            slots,
        )

        self.assertIs(decode_k_pe, kv_cache[1])
        self.assertIs(decode_k_nope, kv_cache[0])
        self.assertIs(prefill_k_pe, k_pe)
        self.assertIs(prefill_k_nope, k_nope)

        mock_kv_rmsnorm_rope_cache.assert_not_called()
        self.assertEqual(mock_npu_rms_norm.call_count, 2)
        self.assertEqual(mock_npu_interleave_rope.call_count, 2)
        self.assertEqual(mock_reshape_and_cache.call_count, 2)
        cache_call = mock_reshape_and_cache.call_args
        cache_key = cache_call.kwargs["key"]
        self.assertEqual(cache_key.shape, (B, N, 512))
        torch.testing.assert_close(
            cache_key[..., : self.impl.kv_lora_rank],
            k_nope.view(B, N, self.impl.kv_lora_rank),
        )
        self.assertTrue(torch.count_nonzero(cache_key[..., self.impl.kv_lora_rank :]) == 0)
        self.assertEqual(cache_call.kwargs["value"].shape, (B, N, self.impl.qk_rope_head_dim))
        self.assertEqual(cache_call.kwargs["slot_mapping"].dtype, torch.int32)
        self.assertIs(cache_call.kwargs["key_cache"], kv_cache[0])
        self.assertIs(cache_call.kwargs["value_cache"], kv_cache[1])

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score_v2")
    def test_forward_decode_pads_draft_rank_and_slices_output(
        self,
        mock_npu_fused_infer_attention_score_v2,
        mock_get_forward_context,
    ):
        num_tokens = 2
        block_size = 4
        num_blocks = 3
        semantic_rank = 256
        cache_rank = 512
        self.impl.kv_lora_rank = semantic_rank
        self.impl.kv_cache_lora_rank = cache_rank
        self.impl.qk_rope_head_dim = 64
        self.impl.enable_kv_nz = False
        self.impl.fa_quant_layer = False
        self.impl.speculative_config = MagicMock()
        self.impl._v_up_proj = MagicMock(
            return_value=torch.randn(
                num_tokens,
                self.impl.num_heads,
                self.impl.v_head_dim,
            )
        )
        q_nope = torch.randn(
            num_tokens,
            self.impl.num_heads,
            semantic_rank,
        )
        q_pe = torch.randn(
            num_tokens,
            self.impl.num_heads,
            self.impl.qk_rope_head_dim,
        )
        k_nope = torch.randn(
            num_blocks,
            self.impl.num_kv_heads,
            block_size,
            cache_rank,
        )
        k_pe = torch.randn(
            num_blocks,
            self.impl.num_kv_heads,
            block_size,
            self.impl.qk_rope_head_dim,
        )
        metadata = MagicMock()
        metadata.attn_state = AscendAttentionState.SpecDecoding
        metadata.decode = MagicMock()
        metadata.decode.actual_seq_lengths_q = [1, 2]
        metadata.decode.seq_lens_list = [4, 4]
        metadata.decode.attn_mask = MagicMock()
        fia_output = torch.randn(
            self.impl.num_heads_padded,
            num_tokens,
            cache_rank,
        )
        mock_npu_fused_infer_attention_score_v2.return_value = (
            fia_output,
            None,
        )
        # _EXTRA_CTX reads its extras from ``additional_kwargs``; a plain
        # MagicMock would make every flag truthy and select graph capture.
        mock_get_forward_context.return_value = MagicMock(
            capturing=False,
            additional_kwargs={"capturing": False, "is_draft_model": True},
        )

        self.impl._forward_decode(
            DecodeMLAPreprocessResult(q_nope, q_pe, k_nope, k_pe),
            block_size,
            metadata,
        )

        fia_q = mock_npu_fused_infer_attention_score_v2.call_args.args[0]
        fia_k = mock_npu_fused_infer_attention_score_v2.call_args.args[1]
        self.assertEqual(fia_q.shape[-1], cache_rank)
        self.assertEqual(fia_k.shape[-1], cache_rank)
        torch.testing.assert_close(fia_q[..., :semantic_rank], q_nope)
        self.assertTrue(torch.count_nonzero(fia_q[..., semantic_rank:]) == 0)
        projected_input = self.impl._v_up_proj.call_args.args[0]
        self.assertEqual(projected_input.shape[-1], semantic_rank)
        torch.testing.assert_close(
            projected_input,
            fia_output[..., :semantic_rank],
        )

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score_v2")
    def test_forward_decode(self, mock_npu_fused_infer_attention_score_v2, mock_get_forward_context):
        B = 2
        N = self.impl.num_kv_heads
        BS = 100
        HD = self.impl.v_head_dim
        self.impl.kv_lora_rank = 256
        self.impl.spec_token_num = 1
        self.impl._v_up_proj = MagicMock()
        self.impl._v_up_proj.return_value = torch.randn(B, N, HD)
        q_nope = torch.randn(B, N, self.impl.qk_nope_head_dim)
        q_pe = torch.randn(B, N, self.impl.qk_rope_head_dim)
        k_nope = torch.randn(BS, N, self.impl.kv_lora_rank)
        k_pe = torch.randn(BS, N, self.impl.qk_rope_head_dim)
        attn_metadata = MagicMock()
        attn_metadata.attn_state = AscendAttentionState.SpecDecoding
        attn_metadata.decode = MagicMock()
        attn_metadata.decode.actual_seq_qlen = MagicMock()
        attn_metadata.decode.actual_seq_kvlen = MagicMock()
        self.impl.enable_kv_nz = True

        mock_npu_fused_infer_attention_score_v2.return_value = [torch.randn(B, N, self.impl.kv_lora_rank), None]
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        result = self.impl._forward_decode(
            DecodeMLAPreprocessResult(
                q_nope,
                q_pe,
                k_nope,
                k_pe,
            ),
            BS,
            attn_metadata,
        )

        self.assertEqual(result.shape[0], B)
        self.assertEqual(result.shape[1], N)
        self.assertEqual(result.shape[2], HD)

    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score_v2")
    def test_forward_decode_non_power_of_two_heads(
        self, mock_npu_fused_infer_attention_score_v2, mock_get_forward_context, mock_get_current_vllm_config
    ):
        """Test decode with non-power-of-2 heads pads to next power of 2 and slices output."""
        mock_get_current_vllm_config.return_value = MagicMock()
        mock_get_current_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.parallel_config.decode_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.cache_config.cache_dtype = "float16"
        num_heads = 20
        kwargs = {
            "kv_lora_rank": 256,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 32,
            "qk_head_dim": 96,
            "v_head_dim": 128,
            "q_lora_rank": 64,
            "q_proj": MagicMock(),
            "q_b_proj": MagicMock(),
            "kv_b_proj": MagicMock(),
            "o_proj": MagicMock(),
            "kv_a_proj_with_mqa": MagicMock(),
            "fused_qkv_a_proj": MagicMock(),
            "kv_a_layernorm": MagicMock(),
            "rotary_emb": MagicMock(),
            "g_proj": None,
            "use_mla_rope": True,
        }
        impl = AscendMLAImpl(
            num_heads=num_heads,
            head_size=1024,
            scale=0.1,
            num_kv_heads=num_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            **kwargs,
        )
        B = 2
        BS = 100
        HD = impl.v_head_dim
        impl.spec_token_num = 1
        impl._v_up_proj = MagicMock()
        impl._v_up_proj.return_value = torch.randn(B, num_heads, HD)
        q_nope = torch.randn(B, num_heads, impl.qk_nope_head_dim)
        q_pe = torch.randn(B, num_heads, impl.qk_rope_head_dim)
        k_nope = torch.randn(BS, num_heads, impl.kv_lora_rank)
        k_pe = torch.randn(BS, num_heads, impl.qk_rope_head_dim)
        attn_metadata = MagicMock()
        attn_metadata.attn_state = AscendAttentionState.SpecDecoding
        attn_metadata.decode = MagicMock()
        attn_metadata.decode.actual_seq_qlen = MagicMock()
        attn_metadata.decode.actual_seq_kvlen = MagicMock()
        impl.enable_kv_nz = True
        impl.fa_quant_layer = False

        # Return padded output so slice logic works
        mock_npu_fused_infer_attention_score_v2.return_value = [
            torch.randn(impl.num_heads_padded, B, impl.kv_lora_rank),
            None,
        ]
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        result = impl._forward_decode(
            DecodeMLAPreprocessResult(
                q_nope,
                q_pe,
                k_nope,
                k_pe,
            ),
            BS,
            attn_metadata,
        )

        self.assertEqual(result.shape[0], B)
        self.assertEqual(result.shape[1], num_heads)
        self.assertEqual(result.shape[2], HD)

        # Verify num_query_heads passed to FIA is padded
        mock_npu_fused_infer_attention_score_v2.assert_called_once()
        call_kwargs = mock_npu_fused_infer_attention_score_v2.call_args.kwargs
        self.assertEqual(call_kwargs.get("num_query_heads"), impl.num_heads_padded)

    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score_v2")
    def test_forward_decode_non_power_of_two_heads_normal(
        self, mock_npu_fused_infer_attention_score_v2, mock_get_forward_context, mock_get_current_vllm_config
    ):
        """Test normal decode (BNSD_NBSD) with non-power-of-2 heads pads q and slices output."""
        mock_get_current_vllm_config.return_value = MagicMock()
        mock_get_current_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.parallel_config.decode_context_parallel_size = 1
        mock_get_current_vllm_config.return_value.cache_config.cache_dtype = "float16"
        num_heads = 20
        kwargs = {
            "kv_lora_rank": 256,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 32,
            "qk_head_dim": 96,
            "v_head_dim": 128,
            "q_lora_rank": 64,
            "q_proj": MagicMock(),
            "q_b_proj": MagicMock(),
            "kv_b_proj": MagicMock(),
            "o_proj": MagicMock(),
            "kv_a_proj_with_mqa": MagicMock(),
            "fused_qkv_a_proj": MagicMock(),
            "kv_a_layernorm": MagicMock(),
            "rotary_emb": MagicMock(),
            "g_proj": None,
            "use_mla_rope": True,
        }
        impl = AscendMLAImpl(
            num_heads=num_heads,
            head_size=1024,
            scale=0.1,
            num_kv_heads=num_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            **kwargs,
        )
        B = 2
        BS = 100
        HD = impl.v_head_dim
        impl.spec_token_num = 1
        impl._v_up_proj = MagicMock()
        impl._v_up_proj.return_value = torch.randn(B, num_heads, HD)
        q_nope = torch.randn(B, num_heads, impl.qk_nope_head_dim)
        q_pe = torch.randn(B, num_heads, impl.qk_rope_head_dim)
        k_nope = torch.randn(BS, num_heads, impl.kv_lora_rank)
        k_pe = torch.randn(BS, num_heads, impl.qk_rope_head_dim)
        attn_metadata = MagicMock()
        attn_metadata.attn_state = AscendAttentionState.DecodeOnly
        attn_metadata.decode = MagicMock()
        attn_metadata.decode.actual_seq_qlen = MagicMock()
        attn_metadata.decode.actual_seq_kvlen = MagicMock()
        attn_metadata.decode.block_table = MagicMock()
        impl.enable_kv_nz = False
        impl.fa_quant_layer = False
        impl.speculative_config = None

        mock_npu_fused_infer_attention_score_v2.return_value = [
            torch.randn(impl.num_heads_padded, B, 1, impl.kv_lora_rank),
            None,
        ]
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        result = impl._forward_decode(
            DecodeMLAPreprocessResult(
                q_nope,
                q_pe,
                k_nope,
                k_pe,
            ),
            BS,
            attn_metadata,
        )

        self.assertEqual(result.shape[0], B)
        self.assertEqual(result.shape[1], num_heads)
        self.assertEqual(result.shape[2], HD)

        mock_npu_fused_infer_attention_score_v2.assert_called_once()
        call_kwargs = mock_npu_fused_infer_attention_score_v2.call_args.kwargs
        self.assertEqual(call_kwargs.get("num_query_heads"), impl.num_heads_padded)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score_v2")
    def test_forward_decode_with_fa_quant(self, mock_npu_fused_infer_attention_score_v2, mock_get_forward_context):
        # test fa_quant_layer is True
        B = 2
        N = self.impl.num_heads  # use num_heads instead of num_kv_heads
        BS = 100
        HD = self.impl.v_head_dim
        self.impl.kv_lora_rank = 256
        self.impl.spec_token_num = 1
        self.impl._v_up_proj = MagicMock()
        self.impl._v_up_proj.return_value = torch.randn(B, self.impl.num_kv_heads, HD)
        q_nope = torch.randn(B, N, self.impl.qk_nope_head_dim)
        q_pe = torch.randn(B, N, self.impl.qk_rope_head_dim)
        k_nope = torch.randn(BS, self.impl.num_kv_heads, self.impl.kv_lora_rank)
        k_pe = torch.randn(BS, self.impl.num_kv_heads, self.impl.qk_rope_head_dim)
        attn_metadata = MagicMock()
        attn_metadata.attn_state = AscendAttentionState.SpecDecoding
        attn_metadata.decode = MagicMock()
        attn_metadata.decode.actual_seq_qlen = MagicMock()
        attn_metadata.decode.actual_seq_kvlen = MagicMock()
        attn_metadata.decode.actual_seq_lengths_q = [10, 20]
        attn_metadata.decode.attn_mask = MagicMock()
        self.impl.fa_quant_layer = True
        self.impl.speculative_config = MagicMock()
        self.impl.fak_descale_float = torch.randn(1)  # add fak_descale_float attribute

        mock_npu_fused_infer_attention_score_v2.return_value = [
            torch.randn(B, self.impl.num_kv_heads, self.impl.kv_lora_rank),
            None,
        ]
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        dequant_scale_q_nope = torch.randn(B, N)  # shape is [B, num_heads]
        result = self.impl._forward_decode(
            DecodeMLAPreprocessResult(
                q_nope,
                q_pe,
                k_nope,
                k_pe,
                dequant_scale_q_nope=dequant_scale_q_nope,
            ),
            BS,
            attn_metadata,
        )

        self.assertEqual(result.shape[0], B)
        self.assertEqual(result.shape[1], self.impl.num_kv_heads)
        self.assertEqual(result.shape[2], HD)
        fia_kwargs = mock_npu_fused_infer_attention_score_v2.call_args.kwargs
        self.assertEqual(fia_kwargs["query_quant_mode"], 3)
        torch.testing.assert_close(fia_kwargs["dequant_scale_query"].reshape(B, N), dequant_scale_q_nope)


def test_mla_nope_decode_preserves_current_kv_contract():
    """DCP needs current KV tensors in addition to the paged NoPE cache."""
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.use_mla_rope = True
    impl.use_quant_flashmla = False
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 4
    impl.qk_rope_head_dim = 0
    impl.kv_a_layernorm = MagicMock(side_effect=lambda x: x)
    tokens = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    slots = torch.tensor([0, 2])
    for return_current_kv in (False, True):
        cache = (torch.zeros(2, 2, 1, 4), torch.empty(2, 2, 1, 0))
        result = impl.exec_kv_decode(tokens, None, None, cache, slots, return_current_kv=return_current_kv)
        assert result[0] is cache[1]
        assert result[1] is cache[0]
        torch.testing.assert_close(cache[0].view(-1, 4)[slots], tokens)
        assert len(result) == (4 if return_current_kv else 2)
        if return_current_kv:
            assert result[2].shape == (2, 1, 1, 0)
            torch.testing.assert_close(result[3].reshape(2, 4), tokens)


def _split_impl(qkv_a_gate_fused: bool) -> AscendMLAImpl:
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.q_lora_rank = 4
    impl.kv_lora_rank = 3
    impl.qk_rope_head_dim = 2
    impl.qkv_a_gate_fused = qkv_a_gate_fused
    return impl


def test_split_fused_qkv_lora_plain_layout_has_no_gate():
    """The two-shard MLA projection must keep the gate attribute unset."""
    qkv_lora = torch.arange(9, dtype=torch.float32).reshape(1, 9)

    q_c, kv_no_split, gate = _split_impl(False)._split_fused_qkv_lora(qkv_lora)

    assert gate is None
    torch.testing.assert_close(q_c, qkv_lora[:, :4])
    torch.testing.assert_close(kv_no_split, qkv_lora[:, 4:])


def test_split_fused_qkv_lora_peels_kimi_output_gate():
    """A gate-fused layout returns the trailing shard separately from q/kv."""
    qkv_lora = torch.arange(15, dtype=torch.float32).reshape(1, 15)

    q_c, kv_no_split, gate = _split_impl(True)._split_fused_qkv_lora(qkv_lora)

    torch.testing.assert_close(q_c, qkv_lora[:, :4])
    torch.testing.assert_close(kv_no_split, qkv_lora[:, 4:9])
    torch.testing.assert_close(gate, qkv_lora[:, 9:])

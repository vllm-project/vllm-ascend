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
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.mla import MLAAttention
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from tests.ut.base import TestBase
from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.attention import backend_selector, flash_attention_v3_mla, flashmla, mla_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.mla_v1 import (
    AscendMLAAttention,
    AscendMLABackend,
    AscendMLAImpl,
    AscendMLAMetadata,
    AscendMLAMetadataBuilder,
    AscendMLAPrefillMetadata,
    DecodeMLAPreprocessResult,
    MLAParamProvider,
    _mla_nope_zero_rope,
)
from vllm_ascend.attention.projection_binding import rebind_mla_projections
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    PreprocessType,
    mark_fused_preprocess_weights,
    supports_strided_mla_cache,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.lora import triton_ops
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8LinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8fp8_dynamic import AscendW8A8FP8DynamicLinearMethod
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, vllm_version_is
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


@pytest.mark.parametrize("route", ["token", "segment"])
@pytest.mark.parametrize("q_lora_rank", [None, 2], ids=["q-proj", "q-b-proj"])
@pytest.mark.parametrize(
    "decode_adapter,prefill_adapter", [(0, -1), (-1, 0), (1, 0)], ids=["lora-base", "base-lora", "two-adapters"]
)
def test_mixed_q_lora_matches_separate_requests(route, q_lora_rank, decode_adapter, prefill_adapter):
    """Keep full-batch Punica routing aligned before the MLA row split.

    Only the base GEMM and NPU attention/cache boundaries are CPU stand-ins;
    token/segment routing and nonzero adapter GEMMs use the actual Torch fallback.
    A non-identity absorbed K weight also checks decode-only Q absorption.
    """
    punica = object.__new__(PunicaWrapperNPU)
    punica._use_triton_lora = True
    punica._use_torch_ops = False
    punica.is_prefill = route == "segment"
    punica._max_num_batched_tokens = 33
    punica._lora_shrink_buffers = {}

    class RoutedQuery(BaseLayerWithLoRA):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.calls = []
            self.a = torch.tensor([[[[1.0, 0.0]]], [[[2.0, 0.0]]]])
            self.b = torch.tensor([[[[1.0], [1.0]]], [[[2.0], [2.0]]]])

        def forward(self, inputs):
            self.calls.append(inputs.shape[0])
            output = inputs.clone()
            punica._lora_linear_kernel(output, inputs, (self.a,), (self.b,), 1.0, (2,))
            return output, None

    projection = RoutedQuery()
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.q_lora_rank = q_lora_rank
    impl.q_proj = projection
    impl.fused_qkv_a_proj = None
    impl.num_heads = impl.num_kv_heads = impl.q_projection_heads = 1
    impl.qk_nope_head_dim = impl.qk_rope_head_dim = impl.v_head_dim = 1
    impl.qk_head_dim = impl.kv_lora_rank = 2
    impl.W_UK_T = torch.tensor([[[2.0, 3.0]]])
    impl.use_pcp = False
    impl.fa_quant_layer = impl.dcp_q_replicate_enabled = impl.is_pcp_decode_sharded = False
    impl.layerwise_kv_cache_hook = None
    impl.rope_single = lambda query, _cos, _sin: query
    impl.reorg_decode_q = lambda query, rope: (query, rope)
    impl._decode_requires_current_kv = lambda _metadata: False
    if q_lora_rank is None:
        impl.kv_a_proj_with_mqa = lambda hidden: (hidden.new_zeros(hidden.shape[0], 3), None)
    else:
        impl.fused_qkv_a_proj = lambda hidden: (torch.cat((hidden, hidden.new_zeros(hidden.shape[0], 3)), -1), None)
        impl.q_a_layernorm = torch.nn.Identity()
    impl.kv_b_proj = lambda latent: (latent, None)
    impl.exec_kv_prefill = lambda latent, *_args, **_kwargs: (
        latent.new_zeros(latent.shape[0], 1),
        latent.new_zeros(latent.shape[0], 2),
    )
    impl.exec_kv_decode = lambda latent, *_args, **_kwargs: (
        latent.new_zeros(latent.shape[0], 1, 1),
        latent.new_zeros(latent.shape[0], 1, 2),
    )

    def run(hidden, num_decode_tokens, adapter_ids, lengths):
        punica.batch_size = len(adapter_ids)
        punica.max_length = max(lengths)
        punica.token_nums = hidden.shape[0]
        punica._seq_lengths = torch.tensor(lengths)
        punica._seq_start_locs = torch.tensor([0, *lengths[:-1]]).cumsum(0)
        punica._lora_indices_per_batch = torch.tensor(adapter_ids)
        punica._token_lora_indices = torch.repeat_interleave(torch.tensor(adapter_ids), torch.tensor(lengths))
        metadata = SimpleNamespace(
            num_actual_tokens=hidden.shape[0],
            num_decode_tokens=num_decode_tokens,
            num_decodes=int(num_decode_tokens > 0),
            num_prefills=int(hidden.shape[0] > num_decode_tokens),
            pcp_partitioned=False,
            external_flashmla=None,
            slot_mapping=torch.arange(hidden.shape[0]),
            decode=SimpleNamespace(cos=None, sin=None),
            prefill=SimpleNamespace(cos=None, sin=None),
        )
        projection.calls.clear()
        result = impl._mla_preprocess("mixed", hidden, (), metadata)
        return result

    hidden = torch.arange(66, dtype=torch.float32).reshape(33, 2) / 32 + 1
    with (
        patch.object(triton_ops, "HAS_TRITON", False),
        patch("vllm_ascend.lora.punica_npu._lora_is_capturing", return_value=False),
        patch("vllm_ascend.attention.mla_v1.wait_for_kv_layer_from_connector"),
        patch("vllm_ascend.attention.mla_v1.notify_kv_cache_written"),
    ):
        mixed_decode, mixed_prefill, _ = run(hidden, 1, [decode_adapter, prefill_adapter], [1, 32])
        mixed_projection_rows = projection.calls.copy()
        separate_decode, _, _ = run(hidden[:1], 1, [decode_adapter], [1])
        _, separate_prefill, _ = run(hidden[1:], 0, [prefill_adapter], [32])
    torch.testing.assert_close(mixed_decode.ql_nope, separate_decode.ql_nope)
    torch.testing.assert_close(mixed_decode.q_pe, separate_decode.q_pe)
    for mixed, separate in zip(mixed_prefill, separate_prefill):
        torch.testing.assert_close(mixed, separate)
    assert mixed_projection_rows == [hidden.shape[0]]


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
        patch(
            "vllm_ascend.attention.mla_v1.get_ascend_config",
            return_value=SimpleNamespace(mlapo_keep_prefill_weights=False),
        ),
        patch(
            "vllm_ascend.attention.mla_v1.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ),
        patch("vllm_ascend.attention.mla_v1.enabling_mlapo", return_value=enable_mlapo),
        patch("vllm_ascend.attention.mla_v1.enable_fa_quant", return_value=fa_quant_layer),
        patch("vllm_ascend.utils._should_trans_nz", return_value=True),
        patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone()) as cast,
    ):
        impl_cls = flashmla.AscendFlashMLAImpl if fa_quant_layer else AscendMLAImpl
        impl = impl_cls(
            decode_kernels=mla_v1.MLADecodeKernels((MagicMock(), MagicMock()), quantized=True)
            if fa_quant_layer
            else None,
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
            patch.object(impl, "_prepare_flashmla_writer_buffers"),
            patch.object(impl, "_prepare_quant_flashmla_prolog_workspace"),
        ):
            impl.process_weights_after_loading(torch.bfloat16)
        assert [layer.weight.data_ptr() for layer in projections] == source_ptrs
        expected_restriction = "MLA fused preprocessing" if uses_fused_weights else None
        for layer in projections:
            assert getattr(layer, "_fused_preprocess_lora_unsupported", None) == expected_restriction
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


def test_lora_strided_writer_restriction_precedes_dcp_workspace_allocation():
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.enable_mlapo = False
    impl.fa_quant_layer = False
    impl.use_pcp = False
    impl.is_pcp_decode_sharded = False
    impl.use_dcp = True
    impl.use_flashmla = False
    impl.use_mla_rope = True
    impl.dtype = torch.bfloat16
    impl.qk_rope_head_dim = 64
    impl.q_lora_rank = 8
    impl.q_a_layernorm = torch.nn.Identity()
    impl.kv_a_layernorm = torch.nn.Identity()
    impl.fused_qkv_a_proj = torch.nn.Identity()
    impl.fused_qkv_a_proj.input_size = 1024
    impl.fused_qkv_a_proj.quant_method = UnquantizedLinearMethod()
    impl.q_proj = torch.nn.Identity()
    impl.q_proj.quant_method = UnquantizedLinearMethod()
    impl.o_proj = torch.nn.Identity()
    impl.layer_name = "layer_0"
    layer = MagicMock(spec=MLAAttention)
    layer.impl = impl
    layer.indexer = None
    layer.model_version = None
    layer.indexes_kv_by_block_stride = False
    cache_spec = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    layer.get_kv_cache_config.return_value = SimpleNamespace(spec=cache_spec)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={impl.layer_name: layer}))
    impl.vllm_config = config
    with (
        patch("vllm_ascend.attention.mla_v1.enable_sfa", return_value=False),
        patch("vllm_ascend.attention.utils.use_component_major_mla_pd_layout", return_value=True),
        patch("torch_npu.npu_mla_prolog_v3", create=True),
    ):
        # Cache allocation still waits for real workspaces; LoRA admission cannot.
        assert not supports_strided_mla_cache(config, layer, cache_spec)
        impl._check_fused_preprocess_lora_compatibility()
    for projection in (impl.fused_qkv_a_proj, impl.q_proj):
        assert projection._fused_preprocess_lora_unsupported == "MLA PROLOG_V3"
    assert not hasattr(impl.o_proj, "_fused_preprocess_lora_unsupported")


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
        self.addCleanup(self.utils_patcher.stop)
        self.mla_config_patcher = patch(
            "vllm_ascend.attention.mla_v1.get_current_vllm_config",
            return_value=self.mock_config,
        )
        self.mla_config_patcher.start()
        self.addCleanup(self.mla_config_patcher.stop)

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

    assert metadata.pcp_partitioned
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
    metadata.pcp_partitioned = True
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
        return None, None, cos, kv.view(kv.shape[0], -1)[:, :2]

    pcp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    metadata = _make_pcp_metadata(num_actual_tokens=3, num_decode_tokens=1)
    metadata.pcp_partitioned = True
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
    impl.kv_lora_rank = 2
    impl.qk_rope_head_dim = 1
    impl.fa_quant_layer = False
    impl.support_fp8_attention = False
    kv = torch.arange(9, dtype=torch.float32).view(3, 3)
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
    torch.testing.assert_close(k_nope, kv[:2, :2])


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
    metadata.pcp_partitioned = True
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
        assert len(tensors) == 1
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
    metadata.pcp_partitioned = True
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
            None,
            None,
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


def test_bailing_rotary_mixed_batch_and_mtp(monkeypatch):
    if vllm_version_is("0.36.0"):
        pytest.skip("Bailing VL requires vllm.models.bailing_v3")

    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding

    from vllm_ascend.models.bailing_moe_v3 import AscendBailingMoeV3ModelState
    from vllm_ascend.ops import rotary_embedding
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    config = MagicMock(spec=VllmConfig)
    config.compilation_config.custom_ops = ["all"]
    with set_current_vllm_config(config):
        rope = BailingMRotaryEmbedding(64, 64, 32, 6_000_000, False, torch.float32, [8, 12, 12])
    layers = {
        name: MagicMock(spec=AscendMLAAttention, impl=SimpleNamespace(rotary_emb=rope), is_draft_layer=name == "draft")
        for name in ("target", "next_target", "draft")
    }
    config.compilation_config.static_forward_context = layers

    def init_state(state, *_):
        state.max_num_reqs = 8
        state.prompt_embeds_state = None
        state.rope_state = MagicMock()
        state.rope_state.prefill_delta.gpu = torch.zeros(8, dtype=torch.int32)

    monkeypatch.setattr(AscendMambaHybridModelState, "__init__", init_state)
    monkeypatch.setattr(AscendMambaHybridModelState, "initialize_kv_cache", lambda *_: None)
    state = AscendBailingMoeV3ModelState(config, None, None, torch.device("cpu"))
    # The speculator shares its live mapping in set_attn(), before KV cache initialization.
    target, next_target, draft = (layer.impl.model_rotary for layer in layers.values())
    state.draft_idx_mapping = torch.full((8,), -1, dtype=torch.long)
    state.initialize_kv_cache(None, None)
    cos = torch.full((6, 1, 1, 64), torch.nan)
    sin = cos.clone()
    monkeypatch.setattr(rotary_embedding, "_cos_mla", cos)
    monkeypatch.setattr(rotary_embedding, "_sin_mla", sin)

    def check_rows(expected):
        for actual, ref in zip((cos, sin), rope.select_cos_sin(expected)):
            torch.testing.assert_close(actual[: len(ref), 0, 0], ref.repeat(1, 2))

    # Two decode rows, three image rows and one padded row with stale coordinates.
    expected = torch.tensor([[3, 5, 0, 0, 0, 0], [3, 5, -1, 0, 1, 0], [3, 5, 1, -1, 0, 0]])
    positions = expected.clone()
    positions[:, -1] = 99
    state.rope_state.get_positions.side_effect = lambda n: positions[:, :n]
    decode = SimpleNamespace(draft_index=0, cos=cos[:2], input_positions=torch.tensor([11, 5]))
    metadata = SimpleNamespace(num_input_tokens=5, decode=decode)
    with patch("vllm_ascend.models.bailing_moe_v3.get_forward_context") as context:
        context.return_value.is_padding = torch.arange(6) >= 5
        target.update(metadata)
        with patch.object(rope, "select_cos_sin", side_effect=AssertionError("must reuse target coefficients")):
            next_target.update(metadata)
            draft.update(metadata)
    check_rows(expected)
    assert (positions[:, -1] == 99).all()
    torch.testing.assert_close(decode.input_positions, torch.tensor([11, 5]))

    delta_ptr = draft.delta.data_ptr()

    def check_step(step, slots, raw, expected):
        assert draft.delta.data_ptr() == delta_ptr  # Graph replay reads the original address.
        state.draft_idx_mapping[:2] = torch.tensor(slots)
        decode.draft_index = step
        decode.cos = cos[:4]
        decode.input_positions = torch.tensor([*raw, 999, 999])
        draft.update(metadata)
        check_rows(torch.tensor([*expected, 0, 0]))
        torch.testing.assert_close(decode.input_positions, torch.tensor([*raw, 999, 999]))

    state.rope_state.prefill_delta.gpu[5] = -8
    state.apply_staged_writes()
    check_step(1, [5, 2], [12, 12], [4, 12])
    check_step(2, [5, 2], [13, 13], [5, 13])
    check_step(1, [2, 5], [12, 12], [12, 4])  # Request order changes.
    check_step(1, [2, 5], [12, 7], [12, -1])  # Unfinished image chunk.
    state.rope_state.prefill_delta.gpu = torch.zeros(8, dtype=torch.int32)
    state.apply_staged_writes()
    check_step(1, [5, 2], [12, 12], [12, 12])  # Slot 5 now holds a text request.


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
        static_forward_context = self.mock_vllm_config.compilation_config.static_forward_context
        static_forward_context.__getitem__.return_value.impl.use_flashmla = False
        static_forward_context.__getitem__.return_value.impl.rope_metadata_source = None
        static_forward_context.__getitem__.return_value.impl.model_rotary = None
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

    def test_model_rotary_splits_decode_and_prefill_views(self):
        from vllm_ascend.attention.mla_v1 import ModelMLARotary

        context = self.mock_vllm_config.compilation_config.static_forward_context
        context["layer"].impl.model_rotary = ModelMLARotary()
        builder = AscendMLAMetadataBuilder(self.kv_cache_spec, ["layer"], self.mock_vllm_config, self.mock_device)
        builder.num_decode_tokens = 2
        cos, sin = torch.empty(6, 1, 1, 64), torch.empty(6, 1, 1, 64)
        with patch("vllm_ascend.attention.mla_v1.get_mla_rotary_buffers", return_value=(cos, sin)):
            for kind, start, n in (("decode", 0, 2), ("prefill", 2, 4)):
                views = builder._get_metadata_rope(torch.arange(n), kind=kind)
                for view, buffer in zip(views, (cos, sin)):
                    self.assertEqual(view.data_ptr(), buffer[start].data_ptr())
                    self.assertEqual(len(view), n)

    def test_pcp_mode_is_initialized_from_config(self):
        builder = AscendMLAMetadataBuilder(
            self.kv_cache_spec,
            ["layer_0"],
            self.mock_vllm_config,
            self.mock_device,
        )
        self.assertEqual(builder.pcp_size, 1)
        self.assertIs(builder.metadata_cls, AscendMLAMetadata)

        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 2
        pcp_builder = AscendMLAMetadataBuilder(
            self.kv_cache_spec,
            ["layer_0"],
            self.mock_vllm_config,
            self.mock_device,
        )
        self.assertEqual(pcp_builder.pcp_size, 2)
        self.assertIs(pcp_builder.metadata_cls, AscendMLAMetadata)

    def test_external_decode_groups_use_final_layer_parameters(self):
        from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

        config = self.mock_vllm_config
        cls = flash_attention_v3_mla.AscendFlashAttnV3MLAMetadataBuilder
        spec = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
        context = config.compilation_config.static_forward_context = {}
        specs = {}
        ops = (MagicMock(), MagicMock())
        for name, window, scale in (("a", 256, 0.25), ("b", 512, 0.25), ("c", 256, 0.5), ("d", 256, 0.25)):
            layer = mla_v1.AscendMLAAttention.__new__(mla_v1.AscendMLAAttention)
            torch.nn.Module.__init__(layer)
            layer.impl = SimpleNamespace(
                num_heads=8,
                scale=scale,
                dtype=spec.dtype,
                use_mla_rope=True,
                sliding_window=window,
                use_quant_flashmla=False,
                decode_kernels=mla_v1.MLADecodeKernels(ops, window),
            )
            layer.non_causal_multi_token_decode = False
            layer.is_draft_layer = True
            context[name] = layer
            with (
                patch.object(MLAAttention, "get_kv_cache_config", return_value=FullAttentionManager.layer_config(spec)),
                patch.object(layer, "_get_ascend_cache_layout", return_value=spec),
            ):
                specs[name] = layer.get_kv_cache_spec(config).copy_with_new_block_size(128)

        # Backend and Q heads are identical, so only the per-layer spec distinguishes the adapters.
        assert len(set(specs.values())) == 3
        assert specs["a"] == specs["d"]
        assert {s.page_size_bytes for s in specs.values()} == {spec.page_size_bytes}
        with patch.object(flash_attention_v3_mla, "FlashMLAMetadataBuilder") as make_state:
            for names in (["a", "d"], ["b"], ["c"]):
                cls(specs[names[0]], names, config, self.mock_device)
                adapter = make_state.call_args.kwargs["adapter"]
                first = context[names[0]].impl
                assert adapter.config.sliding_window == first.sliding_window
                assert adapter.config.softmax_scale == first.scale
            for attr, value in (
                ("scale", 0.5),
                ("num_heads", 16),
                ("use_quant_flashmla", True),
                ("sliding_window", 512),
                ("decode_kernels", mla_v1.MLADecodeKernels(ops, 512)),
            ):
                with patch.object(context["d"].impl, attr, value), self.assertRaisesRegex(ValueError, "a and d"):
                    cls(specs["a"], ["a", "d"], config, self.mock_device)
            assert make_state.call_count == 3

    @patch("vllm_ascend.attention.mla_v1.get_cos_and_sin_mla")
    @patch("vllm_ascend.attention.mla_v1.torch.zeros", wraps=torch.zeros)
    @patch("torch.Tensor.npu", new=lambda self: self, create=True)
    @patch("torch.npu.is_available")
    def test_build_prefill_metadata(self, mock_npu_available, mock_zeros, mock_get_cos_and_sin_mla):
        """build() for PrefillNoCache and ChunkedPrefill carries the common metadata through."""
        cases = (
            (
                "prefix_no_cache",
                AscendAttentionState.PrefillNoCache,
                dict(
                    query_start_loc=torch.tensor([0, 3, 7]),
                    query_start_loc_cpu=torch.tensor([0, 3, 7]),
                    seq_lens_cpu=torch.tensor([5, 6]),
                    num_reqs=2,
                    num_actual_tokens=10,
                    max_query_len=5,
                    decode_token_per_req=torch.tensor([1, 1]),
                    actual_seq_lengths_q=torch.tensor([0, 1]),
                    num_prefills=2,
                    slot_mapping_len=10,
                ),
            ),
            (
                "chunked_prefix",
                AscendAttentionState.ChunkedPrefill,
                dict(
                    query_start_loc=torch.tensor([0, 2, 5, 9]),
                    query_start_loc_cpu=torch.tensor([0, 2, 5, 9]),
                    seq_lens_cpu=torch.tensor([4, 5, 6]),
                    num_reqs=3,
                    num_actual_tokens=15,
                    max_query_len=6,
                    decode_token_per_req=torch.tensor([1, 1, 1]),
                    actual_seq_lengths_q=torch.tensor([0, 1, 2]),
                    num_prefills=3,
                    slot_mapping_len=15,
                ),
            ),
        )
        for name, attn_state, c in cases:
            with self.subTest(case=name):
                mock_npu_available.return_value = False
                torch.Tensor.pin_memory = lambda x: x  # noqa

                def zeros_override(*args, **kwargs):
                    kwargs.pop("pin_memory", None)
                    return mock_zeros._mock_wraps(*args, **kwargs)

                mock_zeros.side_effect = zeros_override
                common_attn_metadata = AscendCommonAttentionMetadata(
                    query_start_loc=c["query_start_loc"],
                    query_start_loc_cpu=c["query_start_loc_cpu"],
                    seq_lens_cpu=c["seq_lens_cpu"],
                    num_reqs=c["num_reqs"],
                    num_actual_tokens=c["num_actual_tokens"],
                    max_query_len=c["max_query_len"],
                    decode_token_per_req=c["decode_token_per_req"],
                    block_table_tensor=torch.zeros((10, 10)),
                    slot_mapping=torch.tensor(range(20)),
                    actual_seq_lengths_q=c["actual_seq_lengths_q"],
                    positions=torch.tensor([10, 10]),
                    attn_state=attn_state,
                    num_computed_tokens_cpu=None,
                    seq_lens=None,
                    max_seq_len=6,
                )
                base_inputs = {
                    "num_actual_tokens": c["num_actual_tokens"],
                    "slot_mapping": torch.tensor(range(c["slot_mapping_len"])),
                    "query_start_loc": c["query_start_loc"],
                    "seq_lens": c["seq_lens_cpu"],
                    "block_tables": torch.zeros((10, 10)),
                    "num_prefills": c["num_prefills"],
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
            draft_index=2,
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
        self.assertEqual(metadata.decode.draft_index, 2)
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

        # This rank owns three decodes and no row of the fourth request.
        # Only a genuine remote prefill requires the padded suffix and KV plan.
        builder.is_pcp_decode_sharded = False
        builder.pcp_size = 2
        common_attn_metadata.is_prefilling = torch.zeros(3, dtype=torch.bool)
        common_attn_metadata.positions = torch.arange(4)
        common_attn_metadata.slot_mapping = torch.arange(8)
        global_batch = SimpleNamespace(num_reqs=4, is_prefilling_np=np.array([False, False, False, True]))
        common_attn_metadata.pcp_context = SimpleNamespace(global_batch=global_batch)
        with patch.object(builder, "build_chunked_metadata", return_value=None):
            metadata = builder.build(0, common_attn_metadata)
            self.assertTrue(metadata.pcp_idle_prefill)
            self.assertEqual(metadata.num_prefills, 0)
            self.assertEqual(metadata.prefill.pcp_local_num_input_tokens, 4)
            self.assertEqual(metadata.prefill.input_positions.tolist(), [3])
            # FA3 must also keep this rank in the prefill KV gather. Its
            # three decode queries must not consume the padded fourth row.
            with patch.object(builder, "flashmla_state", MagicMock()) as state:
                state.build.return_value = SimpleNamespace(
                    slots=torch.arange(3),
                    positions=torch.arange(3),
                    block_table=torch.zeros(3, 1),
                    cache_lens=torch.tensor([4, 5, 6]),
                    cos=None,
                    sin=None,
                )
                metadata = builder.build(0, common_attn_metadata)
                self.assertTrue(metadata.pcp_idle_prefill)
                self.assertTrue(state.build.call_args.args[3])
                self.assertEqual(metadata.num_decode_tokens, 3)
                self.assertIs(metadata.slot_mapping, common_attn_metadata.slot_mapping)
                self.assertEqual(metadata.prefill.pcp_local_num_input_tokens, 4)
                self.assertEqual(metadata.prefill.input_positions.tolist(), [3])
            global_batch.prefill_runs_as_decode_np = global_batch.is_prefilling_np
            metadata = builder.build(0, common_attn_metadata)
            self.assertFalse(metadata.pcp_idle_prefill)
            self.assertIsNone(metadata.prefill)
        common_attn_metadata.is_prefilling = torch.ones(3, dtype=torch.bool)

        # PCP respects the provided phase flags even when every local query has one token.
        self.mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        builder.use_dcp = False
        for pcp_size, partitioned in ((1, False), (2, True), (2, False)):
            with (
                self.subTest(pcp_size=pcp_size, partitioned=partitioned),
                patch("vllm.config.get_current_vllm_config_or_none", return_value=None),
                patch(
                    "vllm_ascend.attention.mla_v1.is_pd_decode_recompute_scheduler_enabled",
                    side_effect=AssertionError("DCP-only override must not run without DCP"),
                ),
                patch.object(builder, "build_prefill_metadata", return_value=MagicMock()),
            ):
                self.mock_vllm_config.parallel_config.prefill_context_parallel_size = pcp_size
                builder.pcp_size = pcp_size
                common_attn_metadata.pcp_context = (
                    SimpleNamespace(global_batch=SimpleNamespace(num_reqs=3, is_prefilling_np=np.ones(3, dtype=bool)))
                    if partitioned
                    else None
                )
                common_attn_metadata.slot_mapping = torch.arange(3 * pcp_size if partitioned else 3)
                metadata = builder.build(0, common_attn_metadata)
                self.assertEqual(metadata.pcp_partitioned, partitioned)
                expected_decodes = 0 if partitioned else 3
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
        kv_group = KVCacheGroup({"layer_0": self.kv_cache_spec}, FullAttentionManager.config(), 16)
        cache_config = KVCacheConfig(1, [], [kv_group])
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

        # Neither the builder config nor the current PD context may reclassify
        # the one-token prefill fragment after PCP applied the decode mask.
        builder.use_dcp = True
        with (
            patch("vllm_ascend.attention.mla_v1.is_pd_decode_recompute_scheduler_enabled", return_value=True),
            patch("vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled", return_value=True),
            patch.object(builder, "build_decode_metadata", return_value=decode_metadata),
            patch.object(builder, "build_prefill_metadata", return_value=prefill_metadata),
        ):
            metadata = builder.build(0, common_attn_metadata)
        self.assertEqual(metadata.num_decode_tokens, 2)
        self.assertEqual(builder.num_prefill_tokens, 1)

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
        metadata = builder.build_for_graph_capture(common_attn_metadata, AscendAttentionState.DecodeOnly)

        self.assertIsInstance(metadata, AscendMLAMetadata)
        self.assertEqual(metadata.num_actual_tokens, base_inputs["num_actual_tokens"])
        self.assertTrue(torch.all(metadata.slot_mapping == base_inputs["slot_mapping"]))
        self.assertEqual(metadata.head_dim, self.kv_cache_spec.head_size)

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
            "Currently we only support building dummy metadata for DecodeOnly and SpecDecoding state",
            str(ctx.exception),
        )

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
        self.impl_kwargs = {
            "num_heads": num_heads,
            "head_size": head_size,
            "scale": scale,
            "num_kv_heads": num_kv_heads,
            "alibi_slopes": None,
            "sliding_window": None,
            "kv_cache_dtype": kv_cache_dtype,
            "blocksparse_params": None,
            "logits_soft_cap": None,
            "attn_type": None,
            "kv_sharing_target_layer_name": None,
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
        self.impl = self._rebuild_impl()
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
        self.assertIs(self.impl.q_proj, self.impl_kwargs["q_b_proj"])
        self.assertIsNone(self.impl.g_proj)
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

    def test_quantized_mla_requires_quant_flashmla(self):
        config = self.impl.vllm_config
        config.speculative_config.method = "dspark"
        config.speculative_config.draft_model_config.hf_config.model_type = "k3_dspark"
        config.cache_config.cache_dtype = "fp8"
        config.model_config.dtype = torch.bfloat16
        with (
            patch("vllm_ascend.attention.mla_v1.get_current_vllm_config", return_value=config),
            patch("vllm_ascend.attention.mla_v1.enable_fa_quant", return_value=True) as fa_quant,
        ):
            for tag in ("backbone", "dspark_head"):
                with (
                    self.subTest(tag=tag),
                    patch.object(backends, "model_tag", tag),
                    self.assertRaisesRegex(ValueError, "require QuantFlashMLA"),
                ):
                    self._rebuild_impl()
            fa_quant.return_value = False
            self.assertFalse(self._rebuild_impl().use_quant_flashmla)

    def _rebuild_impl(self, **overrides):
        return AscendMLAImpl(**(self.impl_kwargs | overrides))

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

    def test_forward_mha_and_mqa_not_implemented(self):
        layer_name = "layer_0"
        hidden_states = torch.randn(2, 10, 768)
        kv_cache = [torch.randn(10, 1, 1, 768), torch.randn(10, 1, 1, 768)]
        attn_metadata = MagicMock()

        for method in ("forward_mha", "forward_mqa"):
            with self.subTest(method=method), self.assertRaises(NotImplementedError) as ctx:
                getattr(self.impl, method)(layer_name, hidden_states, kv_cache, attn_metadata)
            self.assertIn(
                f"{method} is not supported for MLA attention. Use forward() instead.",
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

    @patch("vllm_ascend.attention.mla_v1.get_current_hardware_profile")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_with_mlapo_reshapes_on_a5_and_non_a5(
        self, mock_format_cast, mock_get_ascend_device_type
    ):
        # enable_mlapo=True reshapes the transposed weights the same way on A5
        # and non-A5 devices.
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

        self.impl._process_weights_for_fused = MagicMock()

        for device in (AscendDeviceType.A5, AscendDeviceType.A2):
            with self.subTest(device=device):
                mock_get_ascend_device_type.return_value = get_hardware_profile(device)
                # The mock is shared across subTest iterations; reset it so the
                # call-count assertion below only sees the current iteration.
                self.impl._process_weights_for_fused.reset_mock()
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
        for layer in (self.impl.fused_qkv_a_proj, self.impl.q_proj):
            self.assertEqual(layer._fused_preprocess_lora_unsupported, "MLA PROLOG_V3")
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

        self.assertEqual(out.shape, prefix_out.shape)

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
                    side_effect=lambda *_args, projected_q=None: record_event("decode_cache", decode)
                )
                self.impl.mla_preprocess_prefill = MagicMock(
                    side_effect=lambda *_args, projected_q=None: record_event("prefill_cache", prefill)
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
        self.impl.model_rotary = SimpleNamespace(update=events.append)
        self.impl.layerwise_kv_cache_hook = SimpleNamespace(wait_for_layer=lambda name: events.append(("wait", name)))
        result = SimpleNamespace(ql_nope=None, q_pe=None, k_nope=None, k_pe=None, dequant_scale_q_nope=None)
        self.impl.mla_preprocess_only_decode = MagicMock(
            side_effect=lambda *_args: record_event("fused_cache", (result, None))
        )
        self.impl._forward_decode = MagicMock(return_value=torch.ones(2, 2))
        self.impl.o_proj = MagicMock(side_effect=lambda x: (x,))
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
            self.assertEqual(events, [metadata, ("connector_wait", "layer"), ("wait", "layer"), "fused_cache"])
            events.clear()
            self.impl.forward("layer", hidden, (), None, output)
        self.assertEqual(events, [])
        self.assertEqual(torch.count_nonzero(output).item(), 0)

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
                    pcp_partitioned=True,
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
                    pcp_partitioned=False,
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
        D = self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        kv_no_split = torch.randn(B, N, D)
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
        D = self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        kv_no_split = torch.randn(B, N, D)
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
        D = self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        kv_no_split = torch.randn(B, N, D)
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

    @patch("vllm_ascend.attention.mla_v1.get_current_vllm_config")
    def test_projection_rebinds_once_after_lora_initialization(self, mock_config):
        mock_config.return_value = self.impl.vllm_config
        projection_layouts = (
            (
                None,
                {
                    "q_proj": "q_proj",
                    "kv_a_proj_with_mqa": "kv_a_proj_with_mqa",
                    "o_proj": "o_proj",
                },
            ),
            (
                self.impl_kwargs["q_lora_rank"],
                {
                    "q_proj": "q_b_proj",
                    "fused_qkv_a_proj": "fused_qkv_a_proj",
                    "o_proj": "o_proj",
                    "g_proj": "g_proj",
                },
            ),
        )
        all_attributes = {attr for _, projection_map in projection_layouts for attr in projection_map}
        for q_lora_rank, projection_map in projection_layouts:
            with self.subTest(q_lora_rank=q_lora_rank):
                originals = {name: torch.nn.Identity() for name in projection_map.values()}
                unused = dict.fromkeys(all_attributes - projection_map.keys())
                impl = self._rebuild_impl(q_lora_rank=q_lora_rank, **unused, **originals)
                replacements = {id(layer): torch.nn.Identity() for layer in originals.values()}
                for attribute, projection_name in projection_map.items():
                    self.assertIs(vars(impl)[attribute], originals[projection_name])

                rebind_mla_projections(impl, replacements)
                for attribute, projection_name in projection_map.items():
                    self.assertIs(vars(impl)[attribute], replacements[id(originals[projection_name])])
                for attribute in all_attributes - projection_map.keys():
                    self.assertIsNone(getattr(impl, attribute), attribute)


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


@pytest.mark.parametrize(
    ("model_tag", "expected_use_pcp", "kimi_a3"),
    [
        ("backbone", True, False),
        ("dflash_head", False, False),
        ("dspark_head", False, False),
        ("dspark_head", False, True),
    ],
)
def test_mla_impl_init_disables_pcp_for_replicated_draft_tags(
    model_tag: str, expected_use_pcp: bool, kimi_a3: bool
) -> None:
    """Keep physical PCP for the target and select the local A3 sink only for a compatible Kimi draft."""
    mock_tp = MagicMock(spec=GroupCoordinator)
    mock_tp.world_size = 1
    mock_tp.rank_in_group = 0
    mock_tp.device_group = MagicMock()

    vllm_config = MagicMock()
    vllm_config.parallel_config = MagicMock(
        prefill_context_parallel_size=4,
        decode_context_parallel_size=4,
        pcp_shard_decode_requests=False,
        tensor_parallel_size=1,
        cp_kv_cache_interleave_size=128,
        enable_expert_parallel=False,
    )
    vllm_config.model_config = MagicMock(
        dtype=torch.bfloat16,
        runner_type="generate",
        is_hybrid=False,
        use_mla=True,
        max_model_len=4096,
    )
    vllm_config.model_config.hf_config = SimpleNamespace(model_type="deepseek_v3")
    vllm_config.model_config.hf_text_config = SimpleNamespace()
    vllm_config.cache_config = MagicMock(cache_dtype="auto", block_size=128)
    vllm_config.speculative_config = MagicMock(method="dspark", num_speculative_tokens=4)
    vllm_config.speculative_config.draft_model_config.quantization = None
    vllm_config.kv_transfer_config = None
    if kimi_a3:
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.pcp_shard_decode_requests = True
        vllm_config.model_config.hf_config.model_type = "kimi_k31"
        vllm_config.kv_transfer_config = SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config={"connectors": [{"kv_connector": "MooncakeConnectorV2"}]},
        )
    vllm_config.additional_config = {}
    ascend_config = SimpleNamespace(
        multistream_overlap_shared_expert=False,
        mla_config=SimpleNamespace(enable_shared_expert_dp=False),
        finegrained_tp_config=SimpleNamespace(oproj_tensor_parallel_size=0),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        recompute_scheduler_enable=False,
        enable_prefetch_mlp_weight=False,
        prolog_config=None,
    )

    with (
        patch.object(backends, "model_tag", model_tag),
        patch("vllm.distributed.parallel_state._TP", mock_tp),
        patch("vllm_ascend.attention.mla_v1.get_current_vllm_config", return_value=vllm_config),
        patch("vllm_ascend.attention.utils.get_current_vllm_config", return_value=vllm_config),
        patch("vllm_ascend.attention.mla_v1.get_ascend_config", return_value=ascend_config),
        patch("vllm_ascend.attention.utils.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch.object(flash_attention_v3_mla, "get_a3_mla_ops", return_value=(MagicMock(), MagicMock())),
        patch("vllm.v1.attention.selector.get_attn_backend", return_value=AscendMLABackend),
        patch.object(flash_attention_v3_mla, "is_dcp_enabled", return_value=not kimi_a3),
        patch("vllm_ascend.attention.mla_v1.enabling_mlapo", return_value=False),
    ):
        backend, kernels = backend_selector.select_mla_decode_backend(
            vllm_config,
            layer_name="model.layers.0.self_attn.attn",
            num_heads=8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            cache_config=None,
            quant_config=None,
            sliding_window=None,
            dflash_draft_window=False,
        )
        assert (backend is flash_attention_v3_mla.AscendFlashAttnV3MLABackend) is kimi_a3
        impl_cls = backend.get_impl_cls() if backend is not None else AscendMLAImpl
        impl = impl_cls(
            decode_kernels=kernels,
            num_heads=8,
            head_size=576,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            blocksparse_params=None,
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            qk_head_dim=192,
            v_head_dim=128,
            kv_b_proj=MagicMock(),
            o_proj=MagicMock(),
            q_proj=MagicMock(),
            q_b_proj=MagicMock(),
            fused_qkv_a_proj=None,
            kv_a_proj_with_mqa=MagicMock(),
            kv_a_layernorm=MagicMock(),
            q_a_layernorm=MagicMock(),
            rotary_emb=MagicMock(),
            g_proj=None,
            use_mla_rope=True,
        )
    assert impl.use_pcp is expected_use_pcp
    assert impl.use_dcp is (not kimi_a3)
    assert impl.use_a3_mla_sink is kimi_a3
    assert impl.is_pcp_decode_sharded is False


def test_mla_runtime_pcp_paths_follow_metadata_layout() -> None:
    from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl, DCPChunkedContextMetadata

    # 1. exec_kv_prefill & _get_num_prefill_kv_tokens stay local when pcp_partitioned=False
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.use_pcp = True
    impl.is_pcp_decode_sharded = False
    impl.use_mla_rope = False
    impl.use_quant_flashmla = False
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 2
    impl.qk_rope_head_dim = 1
    impl._exec_kv_no_rope = MagicMock(return_value=(torch.zeros(2, 1), torch.zeros(2, 2)))
    metadata = _make_pcp_metadata(num_actual_tokens=3, num_decode_tokens=1)
    metadata.pcp_partitioned = False
    metadata.prefill.pcp_local_num_input_tokens = 8
    slots = torch.tensor([10, 11], dtype=torch.int64)
    with patch(
        "vllm_ascend.attention.mla_v1._gather_prefill_cache_inputs",
        side_effect=AssertionError("non-PCP metadata must not gather KV"),
    ):
        impl.exec_kv_prefill(
            torch.zeros(2, 3),
            torch.zeros(2, 1),
            torch.zeros(2, 1),
            (torch.empty(0), torch.empty(0)),
            slots,
            attn_metadata=metadata,
        )
    assert impl._get_num_prefill_kv_tokens(metadata) == 2
    impl._exec_kv_no_rope.assert_called_once()

    # 2. AscendMlaDCPImpl.get_context_block_table switches between local and global table by pcp_partitioned
    dcp_impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    dcp_impl.use_pcp = True
    local_table = torch.tensor([[1, 2]], dtype=torch.int32)
    global_table = torch.tensor([[9, 10]], dtype=torch.int32)
    chunked_context = DCPChunkedContextMetadata.__new__(DCPChunkedContextMetadata)
    chunked_context.pcp_global_block_table = global_table
    metadata.prefill.block_table = local_table
    metadata.prefill.chunked_context = chunked_context
    metadata.pcp_partitioned = False
    assert dcp_impl.get_context_block_table(metadata) is local_table
    metadata.pcp_partitioned = True
    assert dcp_impl.get_context_block_table(metadata) is global_table


def test_fp8_skip_layers_override_the_dspark_recipe(monkeypatch):
    from vllm_ascend.quantization import utils as quant_utils
    from vllm_ascend.quantization.configs import modelslim_config

    recipe = modelslim_config.AscendModelSlimConfig(
        {
            "fa_quant_type": "FAKQuant",
            "model.layers.3.self_attn.fa_k.scale": "FAQuant",
            "model.layers.4.self_attn.fa_k.scale": "FAQuant",
        }
    )
    draft = SimpleNamespace(use_mla=True, hf_config=SimpleNamespace(model_type="k3_dspark"))
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, runner_type="generate"),
        speculative_config=SimpleNamespace(method="dspark", draft_model_config=draft, kv_cache_dtype="fp8"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="fp8", kv_cache_dtype_skip_layers=["3"]),
        kv_transfer_config=None,
    )
    monkeypatch.setattr(backends, "model_tag", "dspark_head")
    monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda: AscendDeviceType.A5)
    for module in (flashmla, quant_utils, modelslim_config):
        monkeypatch.setattr(module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(flashmla, "use_component_major_mla_pd_layout", lambda _: True)
    platform = MagicMock(return_value=AscendMLABackend)
    monkeypatch.setattr("vllm.v1.attention.selector.get_attn_backend", platform)
    monkeypatch.setattr(flashmla, "get_flashmla_ops", lambda: (MagicMock(), MagicMock()))
    monkeypatch.setattr(flashmla, "get_quant_flashmla_ops", lambda: (MagicMock(), MagicMock()))
    args = dict(
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        cache_config=cfg.cache_config,
        quant_config=recipe,
        sliding_window=None,
        dflash_draft_window=False,
    )
    for index, dtype in ((3, "auto"), (4, "fp8")):
        name = f"model.layers.{index}.self_attn.attn"
        assert recipe.enabling_fa_quant(cfg, name)
        backend, kernels = backend_selector.select_mla_decode_backend(cfg, layer_name=name, **args)
        assert platform.call_args.args[2] == dtype
        assert backend is flashmla.AscendFlashMLABackend
        assert kernels.quantized is (index == 4)
    assert cfg.cache_config.cache_dtype == "fp8"

    # If the floating operator is missing, initializing FIA must honor the same skip.
    monkeypatch.setattr(flashmla, "get_flashmla_ops", lambda: None)
    name = "model.layers.3.self_attn.attn"
    assert backend_selector.select_mla_decode_backend(cfg, layer_name=name, **args) == (None, None)
    impl = SimpleNamespace(vllm_config=cfg, layer_name=name, kv_cache_dtype="auto", _is_k3_dspark_draft=True)
    AscendMLAImpl._init_decode_backend(impl, layer_quant_config=recipe)
    assert not impl.fa_quant_layer and impl.dtype == torch.bfloat16


@pytest.mark.parametrize("dcp", [1, 8])
@pytest.mark.parametrize(
    "device,tag,adapter_cls",
    [
        (AscendDeviceType.A3, "dspark_head", flash_attention_v3_mla.A3MLAAdapter),
        (AscendDeviceType.A5, "backbone", flashmla.FlashMLAImpl),
        (AscendDeviceType.A5, "dspark_head", flashmla.QuantFlashMLAImpl),
    ],
)
def test_flashmla_backend_binds_adapter_and_cache_layout(monkeypatch, dcp, device, tag, adapter_cls):
    from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl, AscendMlaDCPMetadataBuilder

    a3 = device == AscendDeviceType.A3
    quant = adapter_cls is flashmla.QuantFlashMLAImpl
    model = SimpleNamespace(
        architecture="KimiK31ForConditionalGeneration" if a3 else "KimiK3ForConditionalGeneration",
        hf_config=SimpleNamespace(model_type="kimi_k31" if a3 else "kimi_k3"),
        dtype=torch.bfloat16,
        runner_type="generate",
    )
    draft = SimpleNamespace(hf_config=SimpleNamespace(model_type="k3_dspark"))
    cfg = SimpleNamespace(
        model_config=model,
        speculative_config=SimpleNamespace(method="dspark", target_model_config=model, draft_model_config=draft),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp, prefill_context_parallel_size=1, pipeline_parallel_size=1
        ),
        cache_config=SimpleNamespace(
            block_size=128, user_specified_block_size=False, cache_dtype="fp8" if quant else "auto"
        ),
    )
    monkeypatch.setattr(backends, "model_tag", tag)
    monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda: device)
    monkeypatch.setattr(flashmla, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr("vllm_ascend.quantization.utils.enable_fa_quant", lambda *args, **kwargs: quant)
    monkeypatch.setattr("vllm.utils.torch_utils.kv_cache_dtype_str_to_dtype", lambda *args: torch.float8_e4m3fn)
    module = flash_attention_v3_mla if a3 else flashmla
    monkeypatch.setattr(module, "is_dcp_enabled", lambda: dcp > 1)
    monkeypatch.setattr(flashmla, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(module, "use_component_major_mla_pd_layout", lambda *args, **kwargs: True)
    monkeypatch.setattr("vllm_ascend.attention.flash_attention_v3_mla.version", lambda _: "0.6.0.post2")
    monkeypatch.setattr("vllm.v1.attention.selector.get_attn_backend", lambda *args, **kwargs: AscendMLABackend)
    ops = MagicMock(), MagicMock()
    loader = "get_a3_mla_ops" if a3 else "get_quant_flashmla_ops" if quant else "get_flashmla_ops"
    monkeypatch.setattr(module, loader, lambda: ops)
    args = dict(
        layer_name="model.layers.3.self_attn.attn",
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        cache_config=None,
        quant_config=None,
        sliding_window=None,
        dflash_draft_window=False,
    )
    select = backend_selector.select_mla_decode_backend
    backend, kernels = select(cfg, **args)
    assert backend is (flash_attention_v3_mla.AscendFlashAttnV3MLABackend if a3 else flashmla.AscendFlashMLABackend)
    assert backend.get_name() == ("ASCEND_FLASH_ATTN_V3_MLA" if a3 else "ASCEND_FLASHMLA")
    assert kernels.quantized is quant
    impl = backend.get_impl_cls()
    builder = backend.get_builder_cls()
    assert issubclass(impl, AscendMlaDCPImpl) is (dcp > 1)
    assert issubclass(builder, AscendMlaDCPMetadataBuilder) is (dcp > 1)
    assert impl._forward_prefill is AscendMLAImpl._forward_prefill
    local_impl = flash_attention_v3_mla.AscendFlashAttnV3MLAImpl if a3 else flashmla.AscendFlashMLAImpl
    decode = AscendMlaDCPImpl if dcp > 1 else local_impl
    assert impl._forward_external_flashmla is decode._forward_external_flashmla
    layer = impl.__new__(impl)
    layer.vllm_config = cfg
    layer.scale = 0.25
    layer.num_heads = args["num_heads"]
    layer.use_dcp = dcp > 1
    layer._init_decode_backend(decode_kernels=kernels)
    assert layer.use_a3_mla_sink is a3
    assert layer.use_flashmla is (not a3)
    assert layer.use_quant_flashmla is quant
    assert layer.dtype == (torch.float8_e4m3fn if quant else torch.bfloat16)
    # A3 keeps the two cache views, A5 consumes the original token-fused tensor.
    owner = SimpleNamespace(impl=layer)
    views = (torch.empty(1, 128, 1, 512), torch.empty(1, 128, 1, 64)) if a3 else (torch.empty(1, 128, 1, 576),)
    mla_v1.AscendMLAAttention.bind_kv_cache(owner, views)
    assert owner.kv_cache is (views if a3 else views[0])
    # The model can apply YaRN between layer construction and builder creation.
    layer.scale *= 1.5
    instance = builder.__new__(builder)
    instance.decode_threshold = 8
    instance.attn_mask_builder = MagicMock()
    with patch.object(module, "FlashMLAMetadataBuilder") as build:
        instance._make_decode_state(layer, torch.device("cpu"), 16)
        bound = build.call_args.kwargs["adapter"]
        assert isinstance(bound, adapter_cls) and bound.config.softmax_scale == layer.scale
        assert bound.attention_op is ops[0] and bound.metadata_op is ops[1]
        assert (build.call_args.kwargs["attn_mask"] is None) is a3
        assert instance.use_a3_mla_sink is a3

    # A platform override must win even if the external kernel is available.
    with patch("vllm.v1.attention.selector.get_attn_backend", return_value=object()):
        assert select(cfg, **args) == (None, None)
    monkeypatch.setattr(module, loader, lambda: None)
    if quant:
        with pytest.raises(ValueError, match="require QuantFlashMLA"):
            select(cfg, **args)
    else:
        with patch.object(flash_attention_v3_mla.logger, "info_once") as log:
            assert select(cfg, **args) == (None, None)
            if a3:
                assert "operator is unavailable" in log.call_args.args[-1]


@pytest.mark.parametrize(
    "device,architecture,tag,method,window,dcp,expected",
    [
        (AscendDeviceType.A3, "KimiK3ForConditionalGeneration", "backbone", None, None, 8, True),
        (AscendDeviceType.A3, "KimiK3ForConditionalGeneration", "backbone", "dspark", None, 8, True),
        (AscendDeviceType.A3, "KimiK3ForConditionalGeneration", "backbone", "dspark", None, 1, True),
        (AscendDeviceType.A3, "KimiK3ForConditionalGeneration", "eagle_head", "dspark", None, 8, False),
        (AscendDeviceType.A3, "KimiK3ForConditionalGeneration", "dspark_head", "dspark", None, 8, True),
        (AscendDeviceType.A3, "KimiK3ForConditionalGeneration", "dspark_head", "dspark", 512, 1, False),
        (AscendDeviceType.A3, "KimiK3ForConditionalGeneration", "eagle_head", "eagle", None, 1, False),
        (AscendDeviceType.A3, "KimiK3ForConditionalGeneration", "backbone", None, 512, 1, False),
        (AscendDeviceType.A2, "KimiK3ForConditionalGeneration", "backbone", None, None, 1, False),
        (AscendDeviceType.A3, "KimiK31ForConditionalGeneration", "backbone", "dspark", None, 1, False),
        (AscendDeviceType.A3, "KimiK31ForConditionalGeneration", "dspark_head", "dspark", None, 8, True),
        (AscendDeviceType.A3, "KimiK31ForConditionalGeneration", "dflash_head", "dflash", 512, 1, True),
        (AscendDeviceType.A3, "KimiK31ForConditionalGeneration", "dflash_head", "dflash", 512, 8, False),
        (AscendDeviceType.A3, "KimiK31ForConditionalGeneration", "dflash_head", "dflash", None, 1, False),
        (AscendDeviceType.A3, "DeepseekV3ForCausalLM", "backbone", None, None, 1, False),
        (AscendDeviceType.A3, "GlmMoeDsaForCausalLM", "dspark_head", "dspark", None, 8, False),
        (AscendDeviceType.A3, "MistralLarge4ForCausalLM", "backbone", None, None, 1, False),
    ],
)
def test_a3_dense_decode_scope(monkeypatch, device, architecture, tag, method, window, dcp, expected):
    """Only selected Kimi MLA layers may load FA3, even when other layers have the same dimensions."""
    model = SimpleNamespace(
        architecture=architecture,
        runner_type="generate",
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(model_type="kimi_k31" if architecture.startswith("KimiK31") else "other"),
    )
    cfg = SimpleNamespace(
        model_config=model,
        speculative_config=SimpleNamespace(method=method) if method else None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp,
        ),
        cache_config=SimpleNamespace(block_size=128, cache_dtype="auto", kv_cache_dtype_skip_layers=[]),
        kv_transfer_config=None,
    )
    loader = MagicMock(return_value=(MagicMock(), MagicMock()))
    monkeypatch.setattr(backends, "model_tag", tag)
    monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda: device)
    monkeypatch.setattr(flash_attention_v3_mla, "get_a3_mla_ops", loader)
    monkeypatch.setattr("vllm.v1.attention.selector.get_attn_backend", lambda *args, **kwargs: AscendMLABackend)
    monkeypatch.setattr("vllm_ascend.quantization.utils.enable_fa_quant", lambda *args, **kwargs: False)
    monkeypatch.setattr("vllm_ascend.attention.flash_attention_v3_mla.version", lambda _: "0.6.0.post2")
    backend, kernels = backend_selector.select_mla_decode_backend(
        cfg,
        layer_name="model.layers.1.self_attn.attn",
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        cache_config=cfg.cache_config,
        quant_config=None,
        sliding_window=window,
        dflash_draft_window=method == "dflash" and window is not None,
    )
    assert loader.called is expected
    if expected:
        assert backend is flash_attention_v3_mla.AscendFlashAttnV3MLABackend
        assert kernels.window == window
    else:
        assert backend is kernels is None


@pytest.mark.parametrize(
    "impl_cls",
    [
        AscendMLAImpl,
        flash_attention_v3_mla.AscendFlashAttnV3MLAImpl,
        flash_attention_v3_mla.AscendFlashAttnV3MLADCPImpl,
        flashmla.AscendFlashMLAImpl,
        flashmla.AscendFlashMLADCPImpl,
    ],
)
def test_decode_never_switches_to_fia_after_selection(monkeypatch, impl_cls):
    """Exercise the real forward dispatch without invoking projections, kernels or collectives."""
    impl = impl_cls.__new__(impl_cls)
    impl.num_heads = impl.v_head_dim = impl.kv_lora_rank = 1
    impl.use_pcp = impl.fa_quant_layer = impl.enable_mlapo = False
    impl._decode_requires_current_kv = impl._prefill_requires_current_kv = lambda _: False
    impl._uses_strided_kv_adapter = lambda: False
    impl._cache_requires_prolog_v3_writer = lambda _: False
    impl._mla_preprocess = lambda *_: (object(), None, None)
    impl._forward_decode = MagicMock(return_value=torch.ones(1, 1))
    impl._forward_external_flashmla = MagicMock(return_value=torch.full((1, 1), 2.0))
    impl.o_proj = lambda x: (x,)
    monkeypatch.setattr(mla_v1, "_EXTRA_CTX", SimpleNamespace(num_tokens=1))
    monkeypatch.setattr(mla_v1, "maybe_save_kv_layer_to_connector", MagicMock())
    metadata = SimpleNamespace(
        num_actual_tokens=1, num_decodes=1, num_prefills=0, num_decode_tokens=1, external_flashmla=None
    )
    cache = torch.empty(1, 128, 1, 2) if impl.use_flashmla else (torch.empty(1, 128, 1, 1),) * 2
    args = ("layer", torch.ones(1, 1), cache, metadata, torch.empty(1, 1))
    if impl_cls is AscendMLAImpl:
        assert impl.forward(*args).item() == 1
        impl._forward_external_flashmla.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="requires device metadata"):
            impl.forward(*args)
        metadata.external_flashmla = object()
        assert impl.forward(*args).item() == 2
        assert impl._forward_external_flashmla.call_args.args[1] is cache
        impl._forward_decode.assert_not_called()

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.kv_cache_interface import AttentionSpec

import vllm_ascend.attention.attention_v1 as attn_module
from tests.ut.base import TestBase
from vllm_ascend.attention.alibi import _to_bnsd
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendAttentionState,
    AscendC8AttentionBackendImpl,
    AscendMetadata,
)
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    needs_layer_aware_fia_graph_replay,
    requires_contiguous_pa_kv_cache,
    using_paged_attention,
)
from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.device.utils import FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE
from vllm_ascend.utils import AscendDeviceType, vllm_version_is

LARGE_HEAD_PREFILL_PATH = "vllm_ascend.device.utils.npu_large_head_prefill_attention"


@pytest.mark.parametrize("lengths", [[3, 3], [4, 2]])
def test_alibi_sqrt_packs_strided_queries(lengths):
    # Q, K and V are interleaved by token in the output of qkv_proj.
    tokens, heads, kv_heads, dim = sum(lengths), 4, 2, 8
    fused = torch.arange(tokens * (heads + 2 * kv_heads) * dim).view(tokens, -1, dim)
    q, _, _ = fused.split([heads, kv_heads, kv_heads], dim=1)
    assert not q.is_contiguous()
    bnsd = _to_bnsd(q, lengths)
    assert bnsd.is_contiguous()
    expected = q.new_zeros((len(lengths), heads, max(lengths), dim))
    for i, request in enumerate(q.split(lengths)):
        expected[i, :, : lengths[i]] = request.transpose(0, 1)
    torch.testing.assert_close(bnsd, expected)


class TestAttentionGraphHelpers(TestBase):
    @patch("vllm_ascend.attention.utils.using_paged_attention", return_value=True)
    def test_pa_contiguous_cache_requirement_is_limited_to_normal_impl(self, mock_using_pa):
        config = SimpleNamespace(model_config=SimpleNamespace(runner_type="generate"))
        spec = AttentionSpec(block_size=8, num_kv_heads=2, head_size=128, dtype=torch.float16)
        for impl_cls in (AscendAttentionBackendImpl, AscendC8AttentionBackendImpl):
            with self.subTest(impl=impl_cls):
                impl = impl_cls.__new__(impl_cls)
                impl.sliding_window = None
                self.assertEqual(
                    requires_contiguous_pa_kv_cache(SimpleNamespace(impl=impl), config, spec),
                    impl_cls is AscendAttentionBackendImpl,
                )
        impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
        impl.sliding_window = 128
        self.assertFalse(requires_contiguous_pa_kv_cache(SimpleNamespace(impl=impl), config, spec))
        self.assertFalse(requires_contiguous_pa_kv_cache(None, config, spec))
        impl.sliding_window = None
        config.model_config.runner_type = "pooling"
        self.assertFalse(requires_contiguous_pa_kv_cache(SimpleNamespace(impl=impl), config, spec))
        config.model_config.runner_type = "generate"
        padded_spec = AttentionSpec(
            block_size=8,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.float16,
            page_size_padded=spec.real_page_size_bytes + 64,
        )
        self.assertFalse(requires_contiguous_pa_kv_cache(SimpleNamespace(impl=impl), config, padded_spec))
        mock_using_pa.assert_called_once()

    def test_paged_attention_allocation_checks_any_configured_shape(self):
        config = SimpleNamespace(
            speculative_config=None,
            model_config=SimpleNamespace(is_hybrid=False),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        )
        pa_config = SimpleNamespace(pa_shape_list=[32, 60])
        with (
            patch(
                "vllm_ascend.attention.utils.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A3),
            ),
            patch("vllm_ascend.attention.utils.get_ascend_config", return_value=pa_config),
        ):
            self.assertTrue(using_paged_attention(None, config, head_size=128))
            self.assertTrue(using_paged_attention(60, config, head_size=128))
            self.assertFalse(using_paged_attention(31, config, head_size=128))
            config.model_config.is_hybrid = True
            self.assertTrue(using_paged_attention(None, config, head_size=128))
            self.assertTrue(using_paged_attention(60, config, head_size=128))
            config.model_config.is_hybrid = False
            pa_config.pa_shape_list = []
            self.assertFalse(using_paged_attention(None, config, head_size=128))
            pa_config.pa_shape_list = [60]
            config.speculative_config = object()
            self.assertFalse(using_paged_attention(None, config, head_size=128))
            config.speculative_config = None
            config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            self.assertFalse(using_paged_attention(None, config, head_size=128))
            self.assertTrue(using_paged_attention(None, config, head_size=512))
            self.assertTrue(using_paged_attention(60, config, head_size=512))
            config.speculative_config = object()
            self.assertFalse(using_paged_attention(None, config, head_size=512))
            config.speculative_config = None
        with patch(
            "vllm_ascend.attention.utils.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ):
            self.assertFalse(using_paged_attention(None, config, head_size=512))

    def test_large_head_uses_paged_attention_on_a2(self):
        vllm_config = MagicMock()
        vllm_config.speculative_config = None
        with patch(
            "vllm_ascend.attention.utils.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ):
            self.assertTrue(using_paged_attention(1, vllm_config, head_size=FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE))
            self.assertTrue(using_paged_attention(None, vllm_config, head_size=FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE))


class TestAscendAttentionBackend(TestBase):
    def test_get_name(self):
        self.assertEqual(AscendAttentionBackend.get_name(), "CUSTOM")

    @patch.object(attn_module, "get_current_vllm_config_or_none")
    def test_alibi_sqrt_capability(self, current_config):
        class OtherBackend(AscendAttentionBackend):
            pass

        parallel = current_config.return_value.parallel_config
        parallel.prefill_context_parallel_size = parallel.decode_context_parallel_size = 1
        self.assertTrue(AscendAttentionBackend.supports_alibi_sqrt())
        self.assertFalse(OtherBackend.supports_alibi_sqrt())
        for pcp, dcp in [(2, 1), (1, 2)]:
            parallel.prefill_context_parallel_size = pcp
            parallel.decode_context_parallel_size = dcp
            self.assertFalse(AscendAttentionBackend.supports_alibi_sqrt())

    def test_get_impl_cls(self):
        self.assertEqual(AscendAttentionBackend.get_impl_cls(), AscendAttentionBackendImpl)

    def test_get_builder_cls(self):
        self.assertEqual(AscendAttentionBackend.get_builder_cls(), AscendAttentionMetadataBuilder)

    def test_supports_pcp_only_for_main_implementation(self):
        self.assertTrue(AscendAttentionBackend.supports_pcp())

        class OtherAttentionBackend(AscendAttentionBackend):
            @staticmethod
            def get_impl_cls():
                return AscendC8AttentionBackendImpl

        self.assertFalse(OtherAttentionBackend.supports_pcp())

    def test_get_runtime_shapes_and_dtypes_rejects_subclasses(self):
        class DerivedAttentionBackend(AscendAttentionBackend):
            pass

        spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float16)
        with self.assertRaisesRegex(NotImplementedError, "does not implement unified runtime shapes"):
            DerivedAttentionBackend.get_runtime_shapes_and_dtypes(spec, 3)

    def test_get_kv_cache_shape(self):
        with (
            patch("vllm_ascend.attention.attention_v1.get_current_vllm_config_or_none", return_value=None),
            patch.object(attn_module.envs_vllm, "VLLM_KV_CACHE_LAYOUT", None),
        ):
            result = AscendAttentionBackend.get_kv_cache_shape(10, 20, 30, 40)
        self.assertEqual(result, (2, 10, 20, 30, 40))

    def test_swap_blocks(self):
        src_kv_cache = [torch.zeros((10, 20)), torch.zeros((10, 20))]
        dst_kv_cache = [torch.zeros((10, 20)), torch.zeros((10, 20))]
        src_to_dst = torch.tensor([[0, 1], [2, 3]])
        AscendAttentionBackend.swap_blocks(src_kv_cache, dst_kv_cache, src_to_dst)
        self.assertTrue(torch.all(dst_kv_cache[0][1] == src_kv_cache[0][0]))
        self.assertTrue(torch.all(dst_kv_cache[1][3] == src_kv_cache[1][2]))

    def test_copy_blocks(self):
        kv_caches = [torch.zeros((10, 20)), torch.zeros((10, 20))]
        src_to_dists = torch.tensor([[0, 1], [2, 3]])
        AscendAttentionBackend.copy_blocks(kv_caches, src_to_dists)
        self.assertTrue(torch.all(kv_caches[0][1] == kv_caches[0][0]))
        self.assertTrue(torch.all(kv_caches[1][3] == kv_caches[1][2]))


class TestAscendAttentionMetadataBuilder(TestBase):
    def setUp(self):
        self.mock_vllm_config = MagicMock()
        self.mock_vllm_config.speculative_config = None
        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        self.mock_vllm_config.model_config.max_model_len = 640
        self.mock_vllm_config.model_config.hf_text_config.sliding_window = None
        self.mock_vllm_config.cache_config.block_size = 64
        self.mock_vllm_config.compilation_config.cudagraph_mode = None
        self.mock_vllm_config.scheduler_config.max_num_seqs = 10
        self.mock_vllm_config.scheduler_config.chunked_prefill_enabled = False
        self.mock_device = "cpu:0"
        torch.Tensor.pin_memory = lambda x: x  # noqa
        self.builder = AscendAttentionMetadataBuilder(None, None, self.mock_vllm_config, self.mock_device)

    def test_pcp_mode_is_initialized_from_config(self):
        self.assertEqual(self.builder.pcp_size, 1)
        self.assertIs(self.builder.metadata_cls, AscendMetadata)

        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 2
        pcp_builder = AscendAttentionMetadataBuilder(None, None, self.mock_vllm_config, self.mock_device)

        self.assertEqual(pcp_builder.pcp_size, 2)
        self.assertIs(pcp_builder.metadata_cls, AscendMetadata)

    def test_pcp_context_controls_short_extends_and_cache_slots(self):
        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 2
        builder = AscendAttentionMetadataBuilder(None, [], self.mock_vllm_config, self.mock_device)
        offsets = torch.tensor([0, 1, 5], dtype=torch.int32)
        lengths = torch.tensor([5, 4], dtype=torch.int32)
        common = AscendCommonAttentionMetadata(
            query_start_loc=offsets,
            query_start_loc_cpu=offsets,
            seq_lens=lengths,
            seq_lens_cpu=lengths,
            num_reqs=2,
            num_input_tokens=5,
            num_actual_tokens=5,
            max_query_len=4,
            max_seq_len=5,
            block_table_tensor=torch.zeros((2, 1), dtype=torch.int32),
            slot_mapping=torch.arange(10),
            is_prefilling=torch.tensor([True, True]),
            attn_state=AscendAttentionState.ChunkedPrefill,
            pcp_context=object(),
        )
        with patch.object(builder.attn_mask_builder, "get_attention_mask", return_value=None):
            target = builder.build(0, common)
            self.assertTrue(target.pcp_partitioned)
            self.assertEqual((target.num_decodes, target.num_prefills, target.num_decode_tokens), (0, 2, 0))
            self.assertIs(target.slot_mapping, common.slot_mapping)

            common.pcp_context = None
            common.slot_mapping = common.slot_mapping[:5]
            draft = builder.build(0, common)
            self.assertFalse(draft.pcp_partitioned)
            self.assertEqual((draft.num_decodes, draft.num_prefills, draft.num_decode_tokens), (1, 1, 1))
            torch.testing.assert_close(draft.slot_mapping, common.slot_mapping)

    def test_unpadded_preserves_internal_seq_lens_cpu_and_pcp_layout(self):
        internal_seq_lens_cpu = torch.tensor([4, 5, 6], dtype=torch.int32)
        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 2, 5, 9]),
            query_start_loc_cpu=torch.tensor([0, 2, 5, 9]),
            seq_lens=torch.tensor([4, 5, 6], dtype=torch.int32),
            _seq_lens_cpu=internal_seq_lens_cpu,
            pcp_context=MagicMock(),
            pcp_cache_group_idx=3,
            seq_lens_cpu=None,
            num_computed_tokens_cpu=None,
            num_reqs=3,
            num_actual_tokens=9,
            max_query_len=4,
            block_table_tensor=torch.zeros((3, 1), dtype=torch.int32),
            slot_mapping=torch.arange(9, dtype=torch.int32),
            causal=True,
            actual_seq_lengths_q=[2, 3, 4],
            positions=torch.arange(9),
            attn_state=AscendAttentionState.ChunkedPrefill,
            max_seq_len=6,
        )

        unpadded_metadata = common_attn_metadata.unpadded(num_actual_tokens=5, num_actual_reqs=2)

        self.assertTrue(torch.equal(unpadded_metadata._seq_lens_cpu, internal_seq_lens_cpu[:2]))
        self.assertIsNone(unpadded_metadata.seq_lens_cpu)
        self.assertIs(unpadded_metadata.pcp_context, common_attn_metadata.pcp_context)
        self.assertEqual(unpadded_metadata.pcp_cache_group_idx, 3)
        self.assertTrue(unpadded_metadata.pcp_partitioned)
        if not vllm_version_is("0.35.0"):
            draft = common_attn_metadata.replace(pcp_context=None)
            self.assertFalse(draft.pcp_partitioned)
            dummy = draft.replace(pcp_partitioned=True)
            self.assertTrue(dummy.unpadded(num_actual_tokens=5, num_actual_reqs=2).pcp_partitioned)

    @patch.object(AscendAttentionMetadataBuilder, "metadata_cls")
    def test_build(self, mock_ascend_metadata):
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
        self.builder.kv_cache_spec = AttentionSpec(block_size=64, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
        for input_causal in (True, False):
            with self.subTest(causal=input_causal):
                common_attn_metadata.causal = input_causal
                with patch.object(self.builder.attn_mask_builder, "get_attention_mask", return_value=None) as mask:
                    self.builder.build(1, common_attn_metadata)
                mask.assert_called_once_with(input_causal, self.builder.model_config)
                self.assertIs(mock_ascend_metadata.call_args.kwargs["causal"], input_causal)
                self.assertIs(common_attn_metadata.causal, input_causal)

    def test_cross_attention_mixed_prefill_decode_retains_encoder_lengths(self):
        import numpy as np
        from vllm.model_executor.layers.attention.cross_attention import create_cross_attention_backend

        spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
        builder_cls = create_cross_attention_backend(AscendAttentionBackend).get_builder_cls()
        builder = builder_cls(spec, ["layer.0"], self.mock_vllm_config, torch.device("cpu"))
        enc_lens = torch.tensor([23, 11], dtype=torch.int32)
        qsl = torch.tensor([0, 1, 4], dtype=torch.int32)
        dec_lens = torch.tensor([5, 3], dtype=torch.int32)
        common = AscendCommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=dec_lens,
            _seq_lens_cpu=dec_lens,
            seq_lens_cpu=dec_lens,
            seq_lens_cpu_upper_bound=dec_lens,
            encoder_seq_lens=enc_lens,
            encoder_seq_lens_cpu=np.array([23, 11], dtype=np.int32),
            num_reqs=2,
            num_actual_tokens=4,
            num_input_tokens=4,
            max_query_len=3,
            max_seq_len=5,
            block_table_tensor=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
            slot_mapping=torch.arange(4, dtype=torch.int32),
            causal=True,
            is_prefilling=torch.tensor([False, True]),
            attn_state=AscendAttentionState.ChunkedPrefill,
        )
        with patch.object(builder.attn_mask_builder, "get_attention_mask", return_value=None):
            metadata = builder.build(0, common)

        self.assertEqual((metadata.num_decodes, metadata.num_prefills, metadata.slot_mapping.numel()), (1, 1, 11))
        self.assertEqual(metadata.seq_lens_list, [23, 11])
        self.assertIs(metadata.seq_lens, enc_lens)
        self.assertIs(metadata.seq_lens_gpu, enc_lens)
        self.assertFalse(metadata.causal)


def test_pcp_metadata_keeps_expanded_slot_mapping() -> None:
    builder = AscendAttentionMetadataBuilder.__new__(AscendAttentionMetadataBuilder)
    builder.pcp_size = 2
    expanded_slot_mapping = torch.tensor(
        [10, 11, -1, -1, 20, 21, -1, -1],
        dtype=torch.int64,
    )
    metadata = AscendMetadata(
        num_actual_tokens=3,
        num_decode_tokens=1,
        num_prefills=1,
        attn_state=AscendAttentionState.PrefillCacheHit,
    )

    builder._finalize_pcp_metadata(metadata, expanded_slot_mapping)

    assert metadata.pcp_partitioned
    assert metadata.slot_mapping is expanded_slot_mapping
    assert metadata.pcp_local_num_input_tokens == 4
    assert metadata.attn_state == AscendAttentionState.ChunkedPrefill


@pytest.mark.parametrize("cache_write_error", [False, True], ids=["success", "cache-write-error"])
def test_pcp_cache_write_uses_gathered_inputs_and_restores_metadata(cache_write_error) -> None:
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.is_pcp_decode_sharded = False
    impl.attn_type = attn_module.AttentionType.DECODER
    impl.key_cache = None
    impl.value_cache = None
    impl.kv_sharing_target_layer_name = None
    impl.is_kv_producer = True
    impl.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(kv_cache_layout="LBNHC"))

    query = torch.empty((4, 2, 1))
    output = torch.empty((4, 2, 1))
    key = torch.arange(4).reshape(4, 1, 1)
    value = key + 10
    gathered_key = torch.arange(20, 27).reshape(7, 1, 1)
    gathered_value = torch.arange(30, 37).reshape(7, 1, 1)
    gathered_slots = torch.tensor([10, 11, -1, -1, 21, -1, -1])
    slot_mapping = torch.tensor([10, 11, -1, -1, 20, 21, -1, -1])
    metadata = AscendMetadata(
        num_actual_tokens=3,
        num_decode_tokens=1,
        pcp_local_num_input_tokens=4,
        slot_mapping=slot_mapping,
    )
    key_cache = torch.empty((8, 1, 1))
    value_cache = torch.empty((8, 1, 1))

    with (
        patch(
            "vllm_ascend.attention.attention_v1._gather_prefill_cache_inputs",
            return_value=(
                (gathered_key, gathered_value),
                gathered_slots,
            ),
        ) as gather_inputs,
        patch("vllm_ascend.attention.attention_v1.DeviceOperator.reshape_and_cache") as reshape_and_cache,
        patch("vllm_ascend.attention.attention_v1.notify_kv_cache_written"),
    ):

        def write_cache():
            return impl._reshape_and_cache_pcp(query, key, value, (key_cache, value_cache), metadata, output)

        if cache_write_error:
            reshape_and_cache.side_effect = RuntimeError("cache write failed")
            with pytest.raises(RuntimeError, match="cache write failed"):
                write_cache()
        else:
            result = write_cache()

    local_inputs, actual_slots, num_decode_tokens = gather_inputs.call_args.args
    torch.testing.assert_close(local_inputs[0], key)
    torch.testing.assert_close(local_inputs[1], value)
    assert actual_slots is slot_mapping
    assert num_decode_tokens == 1

    cache_args = reshape_and_cache.call_args.kwargs
    torch.testing.assert_close(cache_args["key"], gathered_key)
    torch.testing.assert_close(cache_args["value"], gathered_value)
    torch.testing.assert_close(cache_args["slot_mapping"], gathered_slots)
    assert metadata.slot_mapping is slot_mapping
    assert metadata.num_actual_tokens == 3
    reshape_and_cache.assert_called_once()
    if not cache_write_error:
        assert result[0] is query
        assert result[1] is gathered_key
        assert result[2] is gathered_value
        assert result[3] is output


def test_pcp_replicated_draft_decode_writes_cache_locally() -> None:
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.use_alibi_sqrt = False
    impl.is_pcp_decode_sharded = True
    impl.key_cache = object()
    # A draft decode built without a PCP context has no PCP-local layout.
    query, key, value, output = (torch.zeros(2, 1, 1) for _ in range(4))
    metadata = AscendMetadata(model_runner_type="generate", slot_mapping=torch.tensor([3, 4]))
    layer = SimpleNamespace(layer_name="layer", _k_scale_float=1.0, _v_scale_float=1.0)
    written = (query, key, value, output)
    with (
        patch.object(impl, "_reshape_and_cache_pcp", return_value=written) as pcp_write,
        patch.object(impl, "reshape_and_cache", return_value=written) as write,
        patch.object(impl, "forward_impl", return_value=output),
    ):
        impl.forward(layer, query, key, value, (), metadata, output)
    pcp_write.assert_not_called()
    write.assert_called_once()


class TestAscendAttentionBackendImpl(TestBase):
    def setUp(self):
        self.mock_event = MagicMock()
        self.mock_event.record.return_value = None
        self.mock_event.wait.return_value = None

        self.mock_stream = MagicMock()
        self.event_patcher = patch("torch_npu.npu.Event", return_value=self.mock_event)
        self.stream_patcher = patch("torch_npu.npu.current_stream", return_value=self.mock_stream)

        self.event_patcher.start()
        self.stream_patcher.start()

        self.layer = MagicMock()
        self.layer.layer_name = "test_layer"
        self.layer._k_scale_float = 1.0
        self.layer._v_scale_float = 1.0
        self.attention_type = MagicMock()
        self.attention_type.DECODER = "decoder"
        self.attention_type.ENCODER = "encoder"
        self.attn_metadata = MagicMock()
        self.attn_metadata.pcp_partitioned = False
        self.attn_metadata.return_value = "1"
        self.layer_no_quant = MagicMock(spec=["layer_name", "_k_scale_float", "_v_scale_float"])
        self.layer_no_quant.layer_name = "test_layer"
        self.layer_no_quant._k_scale_float = 1.0
        self.layer_no_quant._v_scale_float = 1.0
        self.mock_vllm_config = MagicMock()
        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        self.mock_vllm_config.cache_config.cache_dtype = "float16"
        self.mock_vllm_config.cache_config.kv_cache_layout = None

        self.config_patcher = patch(
            "vllm_ascend.attention.attention_v1.get_current_vllm_config", return_value=self.mock_vllm_config
        )
        self.optional_config_patcher = patch(
            "vllm_ascend.attention.attention_v1.get_current_vllm_config_or_none", return_value=self.mock_vllm_config
        )
        self.utils_config_patcher = patch(
            "vllm_ascend.attention.utils.get_current_vllm_config", return_value=self.mock_vllm_config
        )
        self.config_patcher.start()
        self.optional_config_patcher.start()
        self.utils_config_patcher.start()
        needs_layer_aware_fia_graph_replay.cache_clear()
        self.addCleanup(needs_layer_aware_fia_graph_replay.cache_clear)
        self.addCleanup(self.utils_config_patcher.stop)
        self.addCleanup(self.optional_config_patcher.stop)
        self.addCleanup(self.config_patcher.stop)

        self.impl = AscendAttentionBackendImpl(
            num_heads=8,
            head_size=64,
            scale=1.0,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="float16",
            logits_soft_cap=None,
            attn_type=self.attention_type.DECODER,
            kv_sharing_target_layer_name=None,
        )

        self.impl_192 = AscendAttentionBackendImpl(
            num_heads=8,
            head_size=192,
            scale=1.0,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="float16",
            logits_soft_cap=None,
            attn_type=self.attention_type.DECODER,
            kv_sharing_target_layer_name=None,
        )

        self.impl_error = AscendAttentionBackendImpl(
            num_heads=8,
            head_size=192,
            scale=1.0,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="float16",
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
        )

        self.impl_swa = AscendAttentionBackendImpl(
            num_heads=8,
            head_size=64,
            scale=1.0,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=1024,
            kv_cache_dtype="float16",
            logits_soft_cap=None,
            attn_type=self.attention_type.DECODER,
            kv_sharing_target_layer_name=None,
        )

        self.impl_swa_sink = AscendAttentionBackendImpl(
            num_heads=8,
            head_size=64,
            scale=1.0,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=1024,
            kv_cache_dtype="float16",
            logits_soft_cap=None,
            attn_type=self.attention_type.DECODER,
            kv_sharing_target_layer_name=None,
            sinks=torch.tensor([-3.4062], dtype=torch.bfloat16),
        )

        self.impl_large_head = AscendAttentionBackendImpl(
            num_heads=8,
            head_size=FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE,
            scale=1.0,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="float16",
            logits_soft_cap=None,
            attn_type=self.attention_type.DECODER,
            kv_sharing_target_layer_name=None,
        )

        self.impl_kv_share = AscendAttentionBackendImpl(
            num_heads=8,
            head_size=64,
            scale=1.0,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="float16",
            logits_soft_cap=None,
            attn_type=self.attention_type.DECODER,
            kv_sharing_target_layer_name="producer_layer",
        )

        self.impl_c8_kv_share = AscendC8AttentionBackendImpl(
            num_heads=8,
            head_size=64,
            scale=1.0,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="float16",
            logits_soft_cap=None,
            attn_type=self.attention_type.DECODER,
            kv_sharing_target_layer_name="producer_layer",
        )

    def test_kv_cache_dtype_honors_layer_override(self):
        self.mock_vllm_config.cache_config.cache_dtype = "fp8"
        self.mock_vllm_config.model_config.dtype = torch.bfloat16
        for recipe_c8 in (False, True):
            self.mock_vllm_config.quant_config.enable_c8_quant = recipe_c8
            for layer_dtype, expected in (("auto", torch.bfloat16), ("bfloat16", torch.bfloat16)):
                with self.subTest(layer_dtype=layer_dtype, recipe_c8=recipe_c8):
                    impl = AscendAttentionBackendImpl(
                        num_heads=16,
                        head_size=128,
                        scale=128**-0.5,
                        num_kv_heads=1,
                        alibi_slopes=None,
                        sliding_window=None,
                        kv_cache_dtype=layer_dtype,
                        logits_soft_cap=None,
                        attn_type=self.attention_type.DECODER,
                        kv_sharing_target_layer_name=None,
                    )
                    self.assertEqual(impl.kv_cache_dtype, expected)
                    self.assertFalse(impl.enable_c8_quant)

    def test_quantized_layer_still_requires_quantized_weights(self):
        self.mock_vllm_config.cache_config.cache_dtype = "bfloat16"
        self.mock_vllm_config.quant_config.enable_c8_quant = False
        with self.assertRaisesRegex(ValueError, "corresponding quantized weights are required"):
            AscendAttentionBackendImpl(
                num_heads=16,
                head_size=128,
                scale=128**-0.5,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="fp8",
                logits_soft_cap=None,
                attn_type=self.attention_type.DECODER,
                kv_sharing_target_layer_name=None,
            )

    def test_hnd_layout_falls_back_to_env_when_config_layout_unset(self):
        self.mock_vllm_config.cache_config.kv_cache_layout = None
        for layout in ("LBHNC", "HND", "BLHNC"):
            with self.subTest(layout=layout), patch.object(attn_module.envs_vllm, "VLLM_KV_CACHE_LAYOUT", layout):
                impl = AscendAttentionBackendImpl(
                    num_heads=8,
                    head_size=64,
                    scale=1.0,
                    num_kv_heads=8,
                    alibi_slopes=None,
                    sliding_window=None,
                    kv_cache_dtype="float16",
                    logits_soft_cap=None,
                    attn_type=self.attention_type.DECODER,
                    kv_sharing_target_layer_name=None,
                )
                self.assertTrue(impl.use_bnsd_kv_cache)
                self.assertEqual(
                    AscendAttentionBackend.get_kv_cache_shape(10, 128, 8, 64),
                    (2, 10, 8, 128, 64),
                )

    def test_connector_resolved_hnd_layout_keeps_shape_and_impl_consistent(self):
        with patch.object(attn_module.envs_vllm, "VLLM_KV_CACHE_LAYOUT", None):
            impl = AscendAttentionBackendImpl(
                num_heads=8,
                head_size=64,
                scale=1.0,
                num_kv_heads=4,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="float16",
                logits_soft_cap=None,
                attn_type=self.attention_type.DECODER,
                kv_sharing_target_layer_name=None,
            )
            # Connector resolution sets cache_config.kv_cache_layout after model
            # construction while VLLM_KV_CACHE_LAYOUT remains unset.
            self.mock_vllm_config.cache_config.kv_cache_layout = "LBHNC"
            self.assertTrue(impl.use_bnsd_kv_cache)
            self.assertEqual(
                AscendAttentionBackend.get_kv_cache_shape(10, 128, 4, 64),
                (2, 10, 4, 128, 64),
            )

            self.mock_vllm_config.cache_config.kv_cache_layout = "LBNHC"
            self.assertFalse(impl.use_bnsd_kv_cache)
            self.assertEqual(
                AscendAttentionBackend.get_kv_cache_shape(10, 128, 4, 64),
                (2, 10, 128, 4, 64),
            )

    def test_hnd_reshape_and_cache_passes_bnsd_to_device_operator(self):
        self.mock_vllm_config.cache_config.kv_cache_layout = "LBHNC"
        query = torch.empty(2, 8, 64)
        key = torch.randn(2, 8, 64)
        value = torch.randn(2, 8, 64)
        key_cache = torch.empty(4, 8, 128, 64)
        value_cache = torch.empty_like(key_cache)
        output = torch.empty_like(query)
        metadata = MagicMock()
        metadata.slot_mapping = torch.arange(2)
        metadata.num_actual_tokens = 2

        with (
            patch("vllm_ascend.attention.attention_v1.DeviceOperator.reshape_and_cache") as reshape_and_cache,
            patch("vllm_ascend.attention.attention_v1.notify_kv_cache_written"),
        ):
            self.impl.reshape_and_cache(
                query,
                key,
                value,
                (key_cache, value_cache),
                metadata,
                output,
            )

        reshape_and_cache.assert_called_once()
        call_kwargs = reshape_and_cache.call_args.kwargs
        self.assertIs(call_kwargs["key_cache"], key_cache)
        self.assertIs(call_kwargs["value_cache"], value_cache)
        self.assertTrue(call_kwargs["use_bnsd"])

    def test_hnd_do_kv_cache_update_passes_bnsd_to_device_operator(self):
        self.mock_vllm_config.cache_config.kv_cache_layout = "LBHNC"
        self.impl.key_cache = None
        self.impl.value_cache = None
        key = torch.randn(2, 8, 64)
        value = torch.randn_like(key)
        key_cache = torch.empty(4, 8, 128, 64)
        value_cache = torch.empty_like(key_cache)
        slot_mapping = torch.arange(2)

        with patch("vllm_ascend.attention.attention_v1.DeviceOperator.reshape_and_cache") as reshape_and_cache:
            self.impl.do_kv_cache_update(
                MagicMock(),
                key,
                value,
                [key_cache, value_cache],
                slot_mapping,
            )

        reshape_and_cache.assert_called_once()
        call_kwargs = reshape_and_cache.call_args.kwargs
        self.assertIs(call_kwargs["key_cache"], key_cache)
        self.assertIs(call_kwargs["value_cache"], value_cache)
        self.assertTrue(call_kwargs["use_bnsd"])

    def test_get_fia_params_uses_layout_specific_cache_view(self):
        metadata = MagicMock()
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.block_tables = torch.zeros(1, 1)
        metadata.seq_lens_list = [1]
        current_key = torch.empty(1, 8, 64)
        current_value = torch.empty_like(current_key)

        self.mock_vllm_config.cache_config.kv_cache_layout = "LBNHC"
        self.impl.key_cache = torch.empty(4, 128, 8, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        key, value, block_size, _, _ = self.impl._get_fia_params(current_key, current_value, metadata)
        self.assertEqual(key.shape, (4, 128, 512))
        self.assertEqual(value.shape, (4, 128, 512))
        self.assertEqual(block_size, 128)

        self.mock_vllm_config.cache_config.kv_cache_layout = "LBHNC"
        self.impl.key_cache = torch.empty(4, 8, 128, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        key, value, block_size, _, _ = self.impl._get_fia_params(current_key, current_value, metadata)
        self.assertEqual(key.shape, (4, 8, 128, 64))
        self.assertEqual(value.shape, (4, 8, 128, 64))
        self.assertEqual(block_size, 128)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_large_head_prefill_uses_device_operator_fallback(self, mock_get_forward_context):
        query = torch.randn(2, 8, FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE)
        key = torch.randn(2, 8, FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE)
        value = torch.randn(2, 8, FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.PrefillNoCache
        metadata.actual_seq_lengths_q = [2]
        metadata.causal = True
        metadata.attn_mask = None
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})

        with (
            patch.object(attn_module, "DeviceOperator", BaseDeviceAdaptor),
            patch(LARGE_HEAD_PREFILL_PATH, return_value=(torch.ones_like(query), None)) as mock_forward,
        ):
            result = self.impl_large_head.forward_impl(query, key, value, (), metadata, output)

        mock_forward.assert_called_once()
        self.assertIs(result, output)
        self.assertTrue(torch.equal(result, torch.ones_like(query)))

    def test_supported_head_prefill_uses_fia(self):
        query = torch.randn(2, 8, 64)
        key = torch.randn(2, 8, 64)
        value = torch.randn(2, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.PrefillNoCache
        metadata.actual_seq_lengths_q = [2]

        self.impl.forward_fused_infer_attention = MagicMock(return_value=output)
        with patch(LARGE_HEAD_PREFILL_PATH, return_value=(torch.empty_like(query), None)) as mock_forward:
            result = self.impl.forward_impl(query, key, value, (), metadata, output)

        mock_forward.assert_not_called()
        self.impl.forward_fused_infer_attention.assert_called_once()
        self.assertIs(result, output)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_eager_fia_attn_mask_and_sparse_mode(self, mock_fia, mock_get_forward_context):
        """Eager FIA drops the mask only for single-token decode batches.

        Multi-token batches labeled DecodeOnly (spec-decode draft/verify) and
        prefill batches still need the causal mask (sparse_mode=3).
        """
        cases = (
            # (name, attn_state, actual_seq_lengths_q, num_decodes, num_prefills,
            #  seq_lens_list, max_query_len, expect_mask_is_none, sparse_mode)
            ("single_token_decode", AscendAttentionState.DecodeOnly, [1, 2], 2, 0, [10, 20], 1, True, 0),
            ("multi_token_decode", AscendAttentionState.DecodeOnly, [2, 2], 2, 0, [10, 20], 2, False, 3),
            ("prefill", AscendAttentionState.ChunkedPrefill, [2], 0, 1, [10], None, False, 3),
        )
        for name, state, asq, num_decodes, num_prefills, seq_lens, mql, mask_none, sparse_mode in cases:
            with self.subTest(case=name):
                query = torch.randn(2, 8, 64)
                key = torch.randn(2, 8, 64)
                value = torch.randn(2, 8, 64)
                output = torch.empty_like(query)
                metadata = self.attn_metadata
                metadata.attn_state = state
                metadata.causal = True
                metadata.attn_mask = torch.zeros(4, 4, dtype=torch.int8)
                metadata.actual_seq_lengths_q = asq
                metadata.num_decodes = num_decodes
                metadata.num_prefills = num_prefills
                metadata.seq_lens_list = seq_lens
                if mql is not None:
                    metadata.max_query_len = mql
                else:
                    # metadata is shared across cases and the class default
                    # is None, so clear it instead of leaking the previous
                    # case's value.
                    metadata.max_query_len = None
                mock_get_forward_context.return_value = MagicMock(
                    capturing=False, additional_kwargs={"capturing": False}
                )
                mock_fia.return_value = (torch.empty_like(query), None)

                self.impl.key_cache = torch.empty(4, 128, 8, 64)
                self.impl.value_cache = torch.empty_like(self.impl.key_cache)
                self.impl.forward_fused_infer_attention(query, key, value, metadata, output)

                if mask_none:
                    self.assertIsNone(mock_fia.call_args.kwargs["atten_mask"])
                else:
                    self.assertIs(mock_fia.call_args.kwargs["atten_mask"], metadata.attn_mask)
                self.assertEqual(mock_fia.call_args.kwargs["sparse_mode"], sparse_mode)

    @patch("vllm_ascend.attention.attention_v1.register_task")
    @patch("vllm_ascend.attention.attention_v1.get_capture_resource", return_value=MagicMock())
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_full_graph_fia_capture_keeps_attn_mask_and_sparse_mode(
        self, mock_get_forward_context, _, mock_register_task
    ):
        """FULL-graph capture keeps the causal mask for every replay shape.

        Capture dummies are always DecodeOnly with one query token per request
        (AscendInputBatch.make_dummy), but the captured graphs also replay
        multi-token batches (speculative-decode and adaptive-verification
        batches, chunked prefill). FIA graph replay cannot rebind
        atten_mask/sparse_mode, so capture must keep the right-aligned causal
        mask (sparse_mode=3), which is valid for every replay shape. Skipping
        the mask at capture corrupts spec-decode acceptance rates (test_dynamic
        dspark/dflash, cf. #17948). SWA backends capture with sparse_mode=4.
        """
        cases = (
            # (name, attn_state, batch, mask_size, actual_seq_lengths_q,
            #  num_actual_tokens, seq_lens_list, max_query_len, impl_attr, sparse_mode)
            ("decode", AscendAttentionState.DecodeOnly, 2, 4, [1, 2], 2, [10, 20], 1, "impl", 3),
            ("spec_verify", AscendAttentionState.DecodeOnly, 4, 8, [4], 4, [10], 4, "impl", 3),
            ("prefill", AscendAttentionState.ChunkedPrefill, 2, 4, [2], 2, [10], None, "impl", 3),
            ("swa_decode", AscendAttentionState.DecodeOnly, 2, 4, [1, 2], 2, [10, 20], None, "impl_swa", 4),
        )
        for name, state, batch, mask_size, asq, num_tokens, seq_lens, mql, impl_attr, sparse_mode in cases:
            with self.subTest(case=name):
                query = torch.randn(batch, 8, 64)
                key = torch.randn(batch, 8, 64)
                value = torch.randn(batch, 8, 64)
                output = torch.empty_like(query)
                metadata = self.attn_metadata
                metadata.attn_state = state
                metadata.causal = True
                metadata.attn_mask = torch.zeros(mask_size, mask_size, dtype=torch.int8)
                metadata.actual_seq_lengths_q = asq
                metadata.num_actual_tokens = num_tokens
                metadata.seq_lens_list = seq_lens
                if mql is not None:
                    metadata.max_query_len = mql
                else:
                    # metadata is shared across cases and the class default
                    # is None, so clear it instead of leaking the previous
                    # case's value.
                    metadata.max_query_len = None
                mock_get_forward_context.return_value = MagicMock(capturing=True, additional_kwargs={"capturing": True})

                impl = getattr(self, impl_attr)
                impl.key_cache = torch.empty(4, 128, 8, 64)
                impl.value_cache = torch.empty_like(impl.key_cache)
                impl.full_graph_fia(query, key, value, metadata, output)

                task_kwargs = mock_register_task.call_args[0][1]
                self.assertIs(task_kwargs["atten_mask"], metadata.attn_mask)
                self.assertEqual(task_kwargs["sparse_mode"], sparse_mode)

    def test_alibi_sqrt_init_requires_one_slope_per_local_query_head(self):
        # Step1 at TP=8 has six local Q heads sharing one KV head, out of 48 Q heads globally.
        self.mock_vllm_config.compilation_config = SimpleNamespace(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
        )
        for slopes in (None, [0.5], [0.5] * 48):
            with self.subTest(slopes=slopes), self.assertRaisesRegex(ValueError, "one slope per local query head"):
                AscendAttentionBackendImpl(
                    num_heads=6,
                    head_size=64,
                    scale=64**-0.5,
                    num_kv_heads=1,
                    alibi_slopes=slopes,
                    use_alibi_sqrt=True,
                    sliding_window=None,
                    kv_cache_dtype="bfloat16",
                    logits_soft_cap=None,
                    attn_type=attn_module.AttentionType.DECODER,
                    kv_sharing_target_layer_name=None,
                )

    def test_alibi_sqrt_rejects_non_causal_before_cache_write(self):
        self.impl.use_alibi_sqrt = True
        query = torch.zeros(1, self.impl.num_heads, self.impl.head_size, dtype=torch.bfloat16)
        key = query.new_ones(1, self.impl.num_kv_heads, self.impl.head_size)
        value = torch.ones_like(key)
        cache = key.new_zeros(2, 1, 128, self.impl.num_kv_heads, self.impl.head_size)
        for causal, diffusion_causal in ((False, None), (True, torch.tensor([False]))):
            metadata = AscendMetadata(
                num_actual_tokens=1,
                slot_mapping=torch.tensor([3], dtype=torch.int32),
                causal=causal,
                diffusion_causal=diffusion_causal,
            )
            with (
                self.subTest(causal=causal, diffusion_causal=diffusion_causal),
                patch.object(self.impl, "reshape_and_cache") as write,
            ):
                with self.assertRaisesRegex(NotImplementedError, "requires causal attention"):
                    self.impl.forward(self.layer, query, key, value, cache, metadata, torch.empty_like(query))
                write.assert_not_called()

    def test_alibi_slopes_without_sqrt_preserve_dispatch(self):
        # Models such as BLOOM supply slopes without requesting square-root ALiBi.
        self.impl.alibi_slopes = torch.full((self.impl.num_heads,), 0.5)
        self.assertFalse(self.impl.use_alibi_sqrt)
        query = torch.zeros(1, self.impl.num_heads, self.impl.head_size, dtype=self.impl.kv_cache_dtype)
        key = query.new_zeros(1, self.impl.num_kv_heads, self.impl.head_size)
        value = torch.zeros_like(key)
        output = torch.empty_like(query)
        block_size = 128
        cache = key.new_zeros(2, 1, block_size, self.impl.num_kv_heads, self.impl.head_size)

        for state, allow_pa, expect_pa in (
            (AscendAttentionState.PrefillNoCache, True, False),
            (AscendAttentionState.DecodeOnly, False, False),
            (AscendAttentionState.DecodeOnly, True, True),
        ):
            with (
                self.subTest(state=state, allow_pa=allow_pa),
                patch.object(attn_module, "using_paged_attention", return_value=allow_pa),
                patch.object(attn_module, "forward_alibi_sqrt") as sqrt,
                patch.object(self.impl, "forward_paged_attention", return_value=output) as pa,
                patch.object(self.impl, "forward_fused_infer_attention", return_value=output) as fia,
            ):
                metadata = AscendMetadata(num_actual_tokens=query.size(0), attn_state=state)
                result = self.impl.forward_impl(query, key, value, cache, metadata, output)

                sqrt.assert_not_called()
                selected, other = (pa, fia) if expect_pa else (fia, pa)
                selected.assert_called_once()
                other.assert_not_called()
                self.assertIs(result, output)

    @patch.object(attn_module, "using_paged_attention", return_value=True)
    @patch.object(attn_module, "forward_alibi_sqrt")
    def test_alibi_sqrt_dispatch_precedes_pa(self, alibi, use_pa):
        self.impl.use_alibi_sqrt = True
        self.impl.alibi_slopes = torch.ones(self.impl.num_heads)
        query = torch.zeros(1, self.impl.num_heads, self.impl.head_size, dtype=torch.bfloat16)
        output = torch.empty_like(query)
        alibi.return_value = output
        cache = query.new_zeros(2, 1, 128, self.impl.num_kv_heads, self.impl.head_size)
        table = torch.zeros(1, 1, dtype=torch.int32)
        metadata = AscendMetadata(
            num_actual_tokens=query.size(0),
            attn_state=AscendAttentionState.DecodeOnly,
            block_tables=table,
            seq_lens_list=[3],
        )

        result = self.impl.forward_impl(query, None, None, cache, metadata, output)

        use_pa.assert_not_called()
        alibi.assert_called_once()
        self.assertIs(result, output)
        self.assertIs(alibi.call_args.kwargs["block_table"], table)
        self.assertEqual(alibi.call_args.kwargs["block_size"], 128)
        self.assertIs(alibi.call_args.kwargs["slopes"], self.impl.alibi_slopes)

    @patch.object(attn_module, "forward_alibi_sqrt")
    def test_alibi_sqrt_empty_rank(self, alibi):
        self.impl.use_alibi_sqrt = True
        query = torch.ones(1, self.impl.num_heads, self.impl.head_size, dtype=torch.bfloat16)
        output = torch.ones_like(query)
        result = self.impl.forward_impl(query, None, None, None, AscendMetadata(num_actual_tokens=0), output)
        alibi.assert_not_called()
        self.assertIs(result, output)
        torch.testing.assert_close(result, torch.zeros_like(result))

    @patch("vllm_ascend.attention.attention_v1.using_paged_attention", return_value=True)
    def test_decode_uses_paged_attention(self, mock_using_pa):
        query = torch.randn(2, 8, FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly

        self.impl_large_head.forward_paged_attention = MagicMock(return_value=output)
        self.impl_large_head.forward_fused_infer_attention = MagicMock(return_value=output)

        result = self.impl_large_head.forward_impl(query, None, None, (), metadata, output)

        self.impl_large_head.forward_paged_attention.assert_called_once()
        self.impl_large_head.forward_fused_infer_attention.assert_not_called()
        self.assertIs(result, output)
        mock_using_pa.assert_called_once()

    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_a5_device_operator_uses_fia_for_large_head(self, mock_fia):
        query = torch.randn(2, 8, FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE)
        key = torch.randn(2, 8, FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE)
        value = torch.randn(2, 8, FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.PrefillNoCache
        metadata.actual_seq_lengths_q = [2]

        mock_fia.return_value = (torch.ones_like(query), None)
        with patch(LARGE_HEAD_PREFILL_PATH, return_value=(torch.empty_like(query), None)) as mock_forward:
            result = A5DeviceAdaptor.npu_fused_infer_attention_score(
                query=query,
                key=key,
                value=value,
                attn_metadata=metadata,
                key_cache=None,
                value_cache=None,
                current_key=key,
                current_value=value,
                num_heads=8,
                num_key_value_heads=8,
                head_size=FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE,
                scale=1.0,
                is_prefill_no_cache=True,
                block_table=None,
                input_layout="TND",
                block_size=128,
                actual_seq_lengths=[2],
                actual_seq_lengths_kv=[2],
                sparse_mode=3,
            )

        mock_forward.assert_not_called()
        mock_fia.assert_called_once()
        self.assertEqual(result[0].shape, query.shape)

    def test_kv_sharing_targets_skip_their_cache_write(self):
        """A KV-consumer layer must not write the producer cache and must
        alias the incoming key/value/output instead, on both the plain and
        the C8 (NZ) cache-write paths."""

        class Case:
            def __init__(self, impl, method, patch_target):
                self.impl = impl
                self.method = method
                self.patch_target = patch_target

        cases = [
            Case(
                self.impl_kv_share,
                "reshape_and_cache",
                "vllm_ascend.attention.attention_v1.DeviceOperator.reshape_and_cache",
            ),
            Case(self.impl_c8_kv_share, "_reshape_and_cache", "torch_npu.npu_scatter_pa_kv_cache"),
        ]
        for case in cases:
            with self.subTest(method=case.method):
                query = torch.randn(2, 8, 64)
                key = torch.randn(2, 8, 64)
                value = torch.randn(2, 8, 64)
                kv_cache = (
                    torch.empty(4, 128, 8, 64),
                    torch.empty(4, 128, 8, 64),
                )
                output = torch.empty_like(query)
                metadata = MagicMock()
                metadata.slot_mapping = torch.arange(2)
                metadata.num_actual_tokens = 2
                case.impl.is_kv_producer = False

                with patch(case.patch_target, create=True) as cache_write:
                    returned = getattr(case.impl, case.method)(query, key, value, kv_cache, metadata, output)

                cache_write.assert_not_called()
                self.assertIs(case.impl.key_cache, kv_cache[0])
                self.assertIs(case.impl.value_cache, kv_cache[1])
                self.assertIs(returned[0], query)
                self.assertIs(returned[1], key)
                self.assertIs(returned[2], value)
                self.assertIs(returned[3], output)

    def test_forward_no_attn_metadata(self):
        """Test forward pass when attn_metadata is None"""
        query = torch.randn(10, 8 * 64)
        key = torch.randn(10, 8 * 64)
        value = torch.randn(10, 8 * 64)
        kv_cache = torch.empty(2, 0, 0, 8, 64)
        layer = self.layer_no_quant
        output = torch.empty_like(query)

        output = self.impl.forward(layer, query, key, value, kv_cache, None, output)

        assert output.shape == (10, 8 * 64)

    def test_forward_pooling_encoder_only_is_bidirectional_despite_causal_metadata(self):
        self.impl.attn_type = attn_module.AttentionType.ENCODER_ONLY
        query = torch.zeros(2, self.impl.num_heads, self.impl.head_size)
        output = torch.zeros_like(query)
        encoder_output = torch.ones_like(query)
        metadata = AscendMetadata(model_runner_type="pooling", causal=True, actual_seq_lengths_q=[query.shape[0]])

        with (
            patch("torch_npu.npu_fusion_attention", return_value=(encoder_output,)) as encoder_attention,
            patch.object(self.impl, "forward_impl", return_value=output),
        ):
            result = self.impl.forward(self.layer_no_quant, query, query, query, (), metadata, output)

        encoder_attention.assert_called_once()
        torch.testing.assert_close(result, encoder_output)

    def test_forward_empty_pcp_rank_updates_cache_without_calling_eager_fia(self):
        query = torch.zeros(1, 8, 64)
        output = torch.ones_like(query)
        kv_cache = (torch.empty(1, 128, 8, 64), torch.empty(1, 128, 8, 64))
        metadata = AscendMetadata(
            attn_state=AscendAttentionState.DecodeOnly,
            actual_seq_lengths_q=[0],
            seq_lens_list=[0],
            max_query_len=0,
            block_tables=torch.zeros(1, 1, dtype=torch.int32),
            pcp_partitioned=True,
            pcp_local_num_input_tokens=1,
        )

        with (
            patch.object(attn_module, "_EXTRA_CTX", MagicMock(capturing=False)),
            patch.object(attn_module, "using_paged_attention", return_value=False),
            patch.object(self.impl, "_reshape_and_cache_pcp", return_value=(query, query, query, output)) as cache,
            patch.object(
                attn_module.DeviceOperator, "npu_fused_infer_attention_score", return_value=(query[:0], None)
            ) as fia,
        ):
            result = self.impl.forward(self.layer_no_quant, query, query, query, kv_cache, metadata, output)

        cache.assert_called_once_with(query, query, query, kv_cache, metadata, output)
        fia.assert_not_called()
        self.assertIs(result, output)
        torch.testing.assert_close(result, torch.zeros_like(query))

    @patch("torch_npu.npu_scatter_pa_kv_cache")
    @patch("torch_npu.npu_fused_infer_attention_score")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_forward_fused_infer_attention(
        self, mock_get_forward_context, mock_npu_fused_infer_attention_score, mock_npu_scatter_pa_kv_cache
    ):
        """Test forward pass in PrefillCacheHit state"""
        query = torch.randn(10, 8, 64)
        key = torch.randn(10, 8, 64)
        value = torch.randn(10, 8, 64)
        kv_cache = torch.empty(2, 5, 128, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.PrefillCacheHit
        metadata.attn_mask = torch.randn(1, 1, 10, 10)
        metadata.query_lens = torch.tensor([10])
        metadata.seq_lens = torch.tensor([10])
        metadata.actual_seq_lengths_q = [10]
        metadata.block_tables = torch.zeros(1, 5, dtype=torch.long)
        metadata.num_actual_tokens = 10
        metadata.num_decode_tokens = 0
        metadata.num_decodes = 0
        metadata.num_prefills = 10
        metadata.slot_mapping = torch.zeros(10, dtype=torch.long)
        layer = self.layer_no_quant

        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        mock_npu_fused_infer_attention_score.return_value = (torch.ones(10, 8, 64), torch.ones(10, 8, 64))
        output = self.impl.forward(layer, query, key, value, kv_cache, metadata, output)

        mock_npu_fused_infer_attention_score.assert_called_once()
        assert output.shape == (10, 8, 64)

    @patch("vllm_ascend.attention.attention_v1._EXTRA_CTX")
    @patch("vllm_ascend.attention.attention_v1.DeviceOperator.reshape_and_cache")
    @patch("vllm_ascend.attention.attention_v1.torch_npu._npu_paged_attention")
    @patch("vllm_ascend.attention.attention_v1.using_paged_attention", return_value=True)
    def test_forward_paged_attention(
        self,
        mock_using_paged_attention,
        mock_paged_attention,
        mock_reshape_and_cache,
        mock_extra_ctx,
    ):
        """Test forward pass in DecodeOnly state"""
        mock_extra_ctx.capturing = False

        query = torch.randn(4, 8 * 64)
        key = torch.randn(4, 8 * 64)
        value = torch.randn(4, 8 * 64)
        kv_cache = torch.empty(2, 5, 128, 8, 64)
        output = torch.empty_like(query)

        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.seq_lens = torch.tensor([4])
        metadata.block_tables = torch.zeros(1, 5, dtype=torch.long)
        metadata.num_actual_tokens = 4
        metadata.slot_mapping = torch.zeros(4, dtype=torch.long)
        metadata.num_decodes = 4
        metadata.num_prefills = 0
        metadata.causal = True
        metadata.model_runner_type = None
        layer = self.layer_no_quant

        output = self.impl.forward(layer, query, key, value, kv_cache, metadata, output)

        mock_paged_attention.assert_called_once()
        mock_reshape_and_cache.assert_called_once()
        assert output.shape == (4, 8 * 64)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score")
    @patch("torch_npu.npu_scatter_pa_kv_cache")
    def test_forward_decode_only_swa(
        self, mock_npu_scatter_pa_kv_cache, mock_fused_infer_attention_score, mock_get_forward_context
    ):
        """Test forward pass in DecodeOnly state"""
        query = torch.randn(10, 8 * 64)
        key = torch.randn(10, 8 * 64)
        value = torch.randn(10, 8 * 64)
        kv_cache = torch.empty(2, 5, 128, 8, 64)
        output = torch.empty(10, 8, 64)

        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})

        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.seq_lens = torch.tensor([10] * 10)
        metadata.actual_seq_lengths_q = [10]
        metadata.block_tables = torch.zeros(1, 5, dtype=torch.long)
        metadata.num_actual_tokens = 100
        metadata.slot_mapping = torch.zeros(10, dtype=torch.long)
        metadata.num_decodes = 10
        metadata.num_prefills = 0
        layer = self.layer_no_quant
        mock_fused_infer_attention_score.return_value = (torch.ones(10, 8, 64), 1)
        output = self.impl_swa.forward(layer, query, key, value, kv_cache, metadata, output)
        print(output.shape)
        mock_fused_infer_attention_score.assert_called_once()
        assert output.shape == (10, 8, 64)

    @patch("vllm_ascend.attention.attention_v1._EXTRA_CTX")
    @patch("vllm_ascend.attention.attention_v1.DeviceOperator.reshape_and_cache")
    @patch("vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score_v2")
    def test_forward_decode_only_swa_sink(
        self, mock_fused_infer_attention_score_v2, mock_reshape_and_cache, mock_extra_ctx
    ):
        """Test forward pass in DecodeOnly state"""
        mock_extra_ctx.capturing = False

        query = torch.randn(10, 8 * 64)
        key = torch.randn(10, 8 * 64)
        value = torch.randn(10, 8 * 64)
        kv_cache = torch.empty(2, 5, 128, 8, 64)
        output = torch.empty(10, 8, 64)

        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.seq_lens = torch.tensor([10] * 10)
        metadata.seq_lens_list = [10] * 10
        metadata.actual_seq_lengths_q = [10]
        metadata.attn_mask = torch.randn(1, 1, 10, 10)
        metadata.block_tables = torch.zeros(1, 5, dtype=torch.long)
        metadata.num_actual_tokens = 100
        metadata.slot_mapping = torch.zeros(10, dtype=torch.long)
        metadata.num_decodes = 10
        metadata.num_prefills = 0
        metadata.causal = True
        metadata.model_runner_type = None
        layer = self.layer_no_quant
        mock_fused_infer_attention_score_v2.return_value = (torch.ones(10, 8, 64), 1)
        output = self.impl_swa_sink.forward(layer, query, key, value, kv_cache, metadata, output)
        mock_fused_infer_attention_score_v2.assert_called_once()
        mock_reshape_and_cache.assert_called_once()
        assert output.shape == (10, 8, 64)

    @patch("vllm_ascend.attention.attention_v1._EXTRA_CTX")
    @patch("vllm_ascend.attention.attention_v1.DeviceOperator.reshape_and_cache")
    @patch("vllm_ascend.attention.attention_v1.torch_npu._npu_paged_attention")
    @patch("vllm_ascend.attention.attention_v1.torch_npu.npu_fused_infer_attention_score")
    def test_forward_decode_only_swa_seq_len_mismatch(
        self,
        mock_fused_infer_attention_score,
        mock_paged_attention,
        mock_reshape_and_cache,
        mock_extra_ctx,
    ):
        """Test forward pass in DecodeOnly state when seq)len_mismatch"""
        mock_extra_ctx.capturing = False

        query = torch.randn(10, 8, 64)
        key = torch.randn(10, 8, 64)
        value = torch.randn(10, 8, 64)
        kv_cache = torch.empty(2, 5, 128, 8, 64)
        output = torch.empty_like(query)

        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.seq_lens = torch.tensor([10])  # len == 1 != query.size(0)==10
        metadata.seq_lens_list = [10]
        metadata.block_tables = torch.zeros(1, 5, dtype=torch.long)
        metadata.num_actual_tokens = 10
        metadata.slot_mapping = torch.zeros(10, dtype=torch.long)
        layer = self.layer_no_quant
        metadata.num_decodes = 10
        metadata.num_prefills = 0
        metadata.actual_seq_lengths_q = [10]
        metadata.causal = True
        metadata.model_runner_type = None

        mock_fused_infer_attention_score.return_value = (torch.ones(10, 8, 64), torch.ones(10, 8, 64))

        output = self.impl_swa.forward(layer, query, key, value, kv_cache, metadata, output)

        mock_paged_attention.assert_not_called()
        mock_fused_infer_attention_score.assert_called_once()
        mock_reshape_and_cache.assert_called_once()

        assert output.shape == (10, 8, 64)

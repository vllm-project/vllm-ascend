from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

import vllm_ascend.attention.attention_v1 as attn_module
from tests.ut.base import TestBase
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
    cache_graph_workspace,
    needs_layer_aware_fia_graph_replay,
    requires_contiguous_pa_kv_cache,
    using_paged_attention,
)
from vllm_ascend.core.kv_cache_compat import EncoderOnlyAttentionSpec, FullAttentionSpec
from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.device.utils import FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE
from vllm_ascend.utils import AscendDeviceType

LARGE_HEAD_PREFILL_PATH = "vllm_ascend.device.utils.npu_large_head_prefill_attention"


class TestAttentionGraphHelpers(TestBase):
    @patch("vllm_ascend.attention.utils.using_paged_attention", return_value=True)
    def test_pa_contiguous_cache_requirement_is_limited_to_normal_impl(self, mock_using_pa):
        config = SimpleNamespace(model_config=SimpleNamespace(runner_type="generate"))
        spec = FullAttentionSpec(block_size=8, num_kv_heads=2, head_size=128, dtype=torch.float16)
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
        padded_spec = FullAttentionSpec(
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

    def test_cache_graph_workspace_keeps_first_workspace_by_default(self):
        graph_params = SimpleNamespace(workspaces={1: torch.empty(4)})
        candidate_workspace = torch.empty(8)

        result = cache_graph_workspace(graph_params, 1, candidate_workspace, use_max_workspace=False)

        self.assertEqual(result.numel(), 4)
        self.assertEqual(graph_params.workspaces[1].numel(), 4)

    def test_cache_graph_workspace_updates_to_larger_workspace(self):
        graph_params = SimpleNamespace(workspaces={1: torch.empty(4)})
        candidate_workspace = torch.empty(8)

        result = cache_graph_workspace(graph_params, 1, candidate_workspace, use_max_workspace=True)

        self.assertEqual(result.numel(), 8)
        self.assertEqual(graph_params.workspaces[1].numel(), 8)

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

    def test_get_kv_cache_shape(self):
        with patch.object(attn_module.envs_vllm, "VLLM_KV_CACHE_LAYOUT", None):
            result = AscendAttentionBackend.get_kv_cache_shape(10, 20, 30, 40)
        self.assertEqual(result, (2, 10, 20, 30, 40))

    def test_get_kv_cache_shape_uses_bnsd_for_hnd_layouts(self):
        for layout in ("LBHNC", "HND"):
            with self.subTest(layout=layout), patch.object(attn_module.envs_vllm, "VLLM_KV_CACHE_LAYOUT", layout):
                result = AscendAttentionBackend.get_kv_cache_shape(10, 20, 30, 40)
            self.assertEqual(result, (2, 10, 30, 20, 40))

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
        self.assertFalse(self.builder.use_pcp)
        self.assertIs(self.builder.metadata_cls, AscendMetadata)

        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 2
        pcp_builder = AscendAttentionMetadataBuilder(None, None, self.mock_vllm_config, self.mock_device)

        self.assertTrue(pcp_builder.use_pcp)
        self.assertIs(pcp_builder.metadata_cls, AscendMetadata)

    def test_unpadded_preserves_internal_seq_lens_cpu(self):
        internal_seq_lens_cpu = torch.tensor([4, 5, 6], dtype=torch.int32)
        common_attn_metadata = AscendCommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 2, 5, 9]),
            query_start_loc_cpu=torch.tensor([0, 2, 5, 9]),
            seq_lens=torch.tensor([4, 5, 6], dtype=torch.int32),
            _seq_lens_cpu=internal_seq_lens_cpu,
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
        for spec_type, input_causal, expected_causal in (
            (FullAttentionSpec, True, True),
            (EncoderOnlyAttentionSpec, True, False),
            (FullAttentionSpec, False, False),
        ):
            with self.subTest(spec=spec_type, causal=input_causal):
                self.builder.kv_cache_spec = spec_type(
                    block_size=64, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
                )
                common_attn_metadata.causal = input_causal
                with patch.object(self.builder.attn_mask_builder, "get_attention_mask", return_value=None) as mask:
                    self.builder.build(1, common_attn_metadata)
                mask.assert_called_once_with(expected_causal, self.builder.model_config)
                self.assertIs(mock_ascend_metadata.call_args.kwargs["causal"], expected_causal)
                # Group-local overrides must not mutate metadata shared with recurrent layers.
                self.assertIs(common_attn_metadata.causal, input_causal)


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

    assert metadata.uses_pcp_sharded_layout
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
    impl.use_bnsd_kv_cache = False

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


def test_pcp_builder_keeps_short_extend_in_prefill() -> None:
    builder = AscendAttentionMetadataBuilder.__new__(AscendAttentionMetadataBuilder)
    builder.decode_threshold = 1
    builder.use_pcp = True
    common_metadata = SimpleNamespace(
        max_query_len=4,
        num_reqs=2,
        num_actual_tokens=5,
        query_start_loc_cpu=torch.tensor([0, 1, 5], dtype=torch.int32),
        is_prefilling=torch.tensor([True, True], dtype=torch.bool),
    )

    assert builder._split_decodes_and_prefills(common_metadata) == (0, 2, 0, 5)


def test_pcp_replicated_draft_decode_writes_cache_locally() -> None:
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.use_pcp = True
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
        self.attn_metadata.uses_pcp_sharded_layout = False
        self.attn_metadata.return_value = "1"
        self.layer_no_quant = MagicMock(spec=["layer_name", "_k_scale_float", "_v_scale_float"])
        self.layer_no_quant.layer_name = "test_layer"
        self.layer_no_quant._k_scale_float = 1.0
        self.layer_no_quant._v_scale_float = 1.0
        self.mock_vllm_config = MagicMock()
        self.mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        self.mock_vllm_config.cache_config.cache_dtype = "float16"

        self.config_patcher = patch(
            "vllm_ascend.attention.attention_v1.get_current_vllm_config", return_value=self.mock_vllm_config
        )
        self.ascend_config_patcher = patch(
            "vllm_ascend.attention.attention_v1.get_ascend_config",
            return_value=SimpleNamespace(enable_prefill_bnsd=False),
        )
        self.utils_config_patcher = patch(
            "vllm_ascend.attention.utils.get_current_vllm_config", return_value=self.mock_vllm_config
        )
        self.config_patcher.start()
        self.ascend_config_patcher.start()
        self.utils_config_patcher.start()
        needs_layer_aware_fia_graph_replay.cache_clear()
        self.addCleanup(needs_layer_aware_fia_graph_replay.cache_clear)
        self.addCleanup(self.utils_config_patcher.stop)
        self.addCleanup(self.config_patcher.stop)
        self.addCleanup(self.ascend_config_patcher.stop)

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

    def test_hnd_layout_is_recorded_during_initialization(self):
        with patch.object(attn_module.envs_vllm, "VLLM_KV_CACHE_LAYOUT", "HND"):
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

        self.assertEqual(impl.kv_cache_layout, "HND")
        self.assertTrue(impl.use_bnsd_kv_cache)

    def test_hnd_reshape_and_cache_passes_bnsd_to_device_operator(self):
        self.impl.use_bnsd_kv_cache = True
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
        self.impl.use_bnsd_kv_cache = True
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

        self.impl.use_bnsd_kv_cache = False
        self.impl.key_cache = torch.empty(4, 128, 8, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        key, value, block_size, _, _ = self.impl._get_fia_params(current_key, current_value, metadata)
        self.assertEqual(key.shape, (4, 128, 512))
        self.assertEqual(value.shape, (4, 128, 512))
        self.assertEqual(block_size, 128)

        self.impl.use_bnsd_kv_cache = True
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
    def test_decode_fia_skips_attn_mask_and_uses_sparse_mode_zero(self, mock_fia, mock_get_forward_context):
        query = torch.randn(2, 8, 64)
        key = torch.randn(2, 8, 64)
        value = torch.randn(2, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.causal = True
        metadata.attn_mask = torch.zeros(4, 4, dtype=torch.int8)
        metadata.actual_seq_lengths_q = [1, 2]
        metadata.num_decodes = 2
        metadata.num_prefills = 0
        metadata.seq_lens_list = [10, 20]
        metadata.max_query_len = 1
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        mock_fia.return_value = (torch.empty_like(query), None)

        self.impl.key_cache = torch.empty(4, 128, 8, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        self.impl.forward_fused_infer_attention(query, key, value, metadata, output)

        self.assertIsNone(mock_fia.call_args.kwargs["atten_mask"])
        self.assertEqual(mock_fia.call_args.kwargs["sparse_mode"], 0)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_multi_token_batch_labeled_decode_keeps_attn_mask_and_sparse_mode_three(
        self, mock_fia, mock_get_forward_context
    ):
        # Multi-token batches labeled DecodeOnly (spec-decode draft/verify)
        # still need the causal mask.
        query = torch.randn(2, 8, 64)
        key = torch.randn(2, 8, 64)
        value = torch.randn(2, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.causal = True
        metadata.attn_mask = torch.zeros(4, 4, dtype=torch.int8)
        metadata.actual_seq_lengths_q = [2, 2]
        metadata.num_decodes = 2
        metadata.num_prefills = 0
        metadata.seq_lens_list = [10, 20]
        metadata.max_query_len = 2
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        mock_fia.return_value = (torch.empty_like(query), None)

        self.impl.key_cache = torch.empty(4, 128, 8, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        self.impl.forward_fused_infer_attention(query, key, value, metadata, output)

        self.assertIs(mock_fia.call_args.kwargs["atten_mask"], metadata.attn_mask)
        self.assertEqual(mock_fia.call_args.kwargs["sparse_mode"], 3)

    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("torch_npu.npu_fused_infer_attention_score")
    def test_prefill_fia_keeps_attn_mask_and_sparse_mode_three(self, mock_fia, mock_get_forward_context):
        query = torch.randn(2, 8, 64)
        key = torch.randn(2, 8, 64)
        value = torch.randn(2, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.ChunkedPrefill
        metadata.causal = True
        metadata.attn_mask = torch.zeros(4, 4, dtype=torch.int8)
        metadata.actual_seq_lengths_q = [2]
        metadata.num_decodes = 0
        metadata.num_prefills = 1
        metadata.seq_lens_list = [10]
        mock_get_forward_context.return_value = MagicMock(capturing=False, additional_kwargs={"capturing": False})
        mock_fia.return_value = (torch.empty_like(query), None)

        self.impl.key_cache = torch.empty(4, 128, 8, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        self.impl.forward_fused_infer_attention(query, key, value, metadata, output)

        self.assertIs(mock_fia.call_args.kwargs["atten_mask"], metadata.attn_mask)
        self.assertEqual(mock_fia.call_args.kwargs["sparse_mode"], 3)

    @patch("vllm_ascend.attention.attention_v1.register_task")
    @patch("vllm_ascend.attention.attention_v1.get_capture_resource", return_value=MagicMock())
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_full_graph_fia_decode_capture_keeps_attn_mask_and_sparse_mode_three(
        self, mock_get_forward_context, mock_get_capture_resource, mock_register_task
    ):
        # FULL-graph capture dummies are always DecodeOnly with one query
        # token per request (AscendInputBatch.make_dummy), but the captured
        # graphs also replay multi-token batches (speculative-decode and
        # adaptive-verification batches, chunked prefill). FIA graph replay
        # cannot rebind atten_mask/sparse_mode, so capture must keep the
        # right-aligned causal mask (sparse_mode=3), which is valid for every
        # replay shape. Skipping the mask at capture corrupts spec-decode
        # acceptance rates (test_dynamic dspark/dflash, cf. #17948).
        query = torch.randn(2, 8, 64)
        key = torch.randn(2, 8, 64)
        value = torch.randn(2, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.causal = True
        metadata.attn_mask = torch.zeros(4, 4, dtype=torch.int8)
        metadata.actual_seq_lengths_q = [1, 2]
        metadata.num_actual_tokens = 2
        metadata.seq_lens_list = [10, 20]
        metadata.max_query_len = 1
        mock_get_forward_context.return_value = MagicMock(capturing=True, additional_kwargs={"capturing": True})

        self.impl.key_cache = torch.empty(4, 128, 8, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        self.impl.full_graph_fia(query, key, value, metadata, output)

        task_kwargs = mock_register_task.call_args[0][1]
        self.assertIs(task_kwargs["atten_mask"], metadata.attn_mask)
        self.assertEqual(task_kwargs["sparse_mode"], 3)

    @patch("vllm_ascend.attention.attention_v1.register_task")
    @patch("vllm_ascend.attention.attention_v1.get_capture_resource", return_value=MagicMock())
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_full_graph_fia_spec_verify_capture_keeps_attn_mask_and_sparse_mode_three(
        self, mock_get_forward_context, mock_get_capture_resource, mock_register_task
    ):
        # Spec-decode verify batches replay the same FULL graphs captured
        # with single-token decode dummies; the multi-token queries need the
        # right-aligned causal mask, which capture must therefore keep
        # (cf. PR #17948).
        query = torch.randn(4, 8, 64)
        key = torch.randn(4, 8, 64)
        value = torch.randn(4, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.causal = True
        metadata.attn_mask = torch.zeros(8, 8, dtype=torch.int8)
        metadata.actual_seq_lengths_q = [4]
        metadata.num_actual_tokens = 4
        metadata.seq_lens_list = [10]
        metadata.max_query_len = 4
        mock_get_forward_context.return_value = MagicMock(capturing=True, additional_kwargs={"capturing": True})

        self.impl.key_cache = torch.empty(4, 128, 8, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        self.impl.full_graph_fia(query, key, value, metadata, output)

        task_kwargs = mock_register_task.call_args[0][1]
        self.assertIs(task_kwargs["atten_mask"], metadata.attn_mask)
        self.assertEqual(task_kwargs["sparse_mode"], 3)

    @patch("vllm_ascend.attention.attention_v1.register_task")
    @patch("vllm_ascend.attention.attention_v1.get_capture_resource", return_value=MagicMock())
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_full_graph_fia_prefill_capture_keeps_attn_mask_and_sparse_mode_three(
        self, mock_get_forward_context, mock_get_capture_resource, mock_register_task
    ):
        query = torch.randn(2, 8, 64)
        key = torch.randn(2, 8, 64)
        value = torch.randn(2, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.ChunkedPrefill
        metadata.causal = True
        metadata.attn_mask = torch.zeros(4, 4, dtype=torch.int8)
        metadata.actual_seq_lengths_q = [2]
        metadata.num_actual_tokens = 2
        metadata.seq_lens_list = [10]
        mock_get_forward_context.return_value = MagicMock(capturing=True, additional_kwargs={"capturing": True})

        self.impl.key_cache = torch.empty(4, 128, 8, 64)
        self.impl.value_cache = torch.empty_like(self.impl.key_cache)
        self.impl.full_graph_fia(query, key, value, metadata, output)

        task_kwargs = mock_register_task.call_args[0][1]
        self.assertIs(task_kwargs["atten_mask"], metadata.attn_mask)
        self.assertEqual(task_kwargs["sparse_mode"], 3)

    @patch("vllm_ascend.attention.attention_v1.register_task")
    @patch("vllm_ascend.attention.attention_v1.get_capture_resource", return_value=MagicMock())
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_full_graph_fia_swa_decode_capture_keeps_attn_mask_and_sparse_mode_four(
        self, mock_get_forward_context, mock_get_capture_resource, mock_register_task
    ):
        query = torch.randn(2, 8, 64)
        key = torch.randn(2, 8, 64)
        value = torch.randn(2, 8, 64)
        output = torch.empty_like(query)
        metadata = self.attn_metadata
        metadata.attn_state = AscendAttentionState.DecodeOnly
        metadata.causal = True
        metadata.attn_mask = torch.zeros(4, 4, dtype=torch.int8)
        metadata.actual_seq_lengths_q = [1, 2]
        metadata.num_actual_tokens = 2
        metadata.seq_lens_list = [10, 20]
        mock_get_forward_context.return_value = MagicMock(capturing=True, additional_kwargs={"capturing": True})

        self.impl_swa.key_cache = torch.empty(4, 128, 8, 64)
        self.impl_swa.value_cache = torch.empty_like(self.impl_swa.key_cache)
        self.impl_swa.full_graph_fia(query, key, value, metadata, output)

        task_kwargs = mock_register_task.call_args[0][1]
        self.assertIs(task_kwargs["atten_mask"], metadata.attn_mask)
        self.assertEqual(task_kwargs["sparse_mode"], 4)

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

    @patch("vllm_ascend.attention.attention_v1.DeviceOperator.reshape_and_cache")
    def test_kv_sharing_target_skips_cache_write(self, mock_reshape_and_cache):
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
        self.impl_kv_share.is_kv_producer = False

        returned = self.impl_kv_share.reshape_and_cache(query, key, value, kv_cache, metadata, output)

        mock_reshape_and_cache.assert_not_called()
        self.assertIs(self.impl_kv_share.key_cache, kv_cache[0])
        self.assertIs(self.impl_kv_share.value_cache, kv_cache[1])
        self.assertIs(returned[0], query)
        self.assertIs(returned[1], key)
        self.assertIs(returned[2], value)
        self.assertIs(returned[3], output)

    @patch("vllm_ascend.attention.attention_v1.DeviceOperator.npu_fused_infer_attention_score")
    def test_kv_sharing_consumer_prefill_reads_producer_cache(self, mock_fia):
        """A layer without its own K/V reads the producer cache on PrefillNoCache."""
        query = torch.randn(2, 8, 64)
        output = torch.empty_like(query)
        metadata = MagicMock()
        metadata.attn_state = AscendAttentionState.PrefillNoCache
        metadata.actual_seq_lengths_q = [2]
        metadata.block_tables = torch.zeros(2, 4, dtype=torch.int32)
        metadata.seq_lens_list = [3, 5]
        metadata.causal = True
        metadata.num_decodes = 0
        metadata.num_prefills = 0
        metadata.max_query_len = 2
        kv_cache = (torch.empty(4, 128, 8, 64), torch.empty(4, 128, 8, 64))
        mock_fia.return_value = (torch.ones(2, 8, 64), None)

        self.impl_kv_share.use_bnsd_kv_cache = False
        self.impl_kv_share.key_cache = None
        self.impl_kv_share.value_cache = None

        with patch.object(attn_module, "_EXTRA_CTX", MagicMock(capturing=False)):
            self.impl_kv_share.forward_fused_infer_attention(query, None, None, metadata, output, kv_cache)

        mock_fia.assert_called_once()
        kwargs = mock_fia.call_args.kwargs
        # Fewer query tokens than cache pages: the producer cache must reach FIA
        # untrimmed, so `key[:num_tokens]` cannot have run on it.
        self.assertEqual(kwargs["key"].shape, (4, 128, 512))
        self.assertEqual(kwargs["value"].shape, (4, 128, 512))
        self.assertIs(kwargs["block_table"], metadata.block_tables)
        self.assertEqual(kwargs["actual_seq_lengths_kv"], metadata.seq_lens_list)
        self.assertEqual(kwargs["block_size"], 128)
        self.assertFalse(kwargs["is_prefill_no_cache"])

    @patch("torch_npu.npu_scatter_pa_kv_cache", create=True)
    def test_c8_kv_sharing_target_skips_nz_cache_write(self, mock_scatter_pa_kv_cache):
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
        self.impl_c8_kv_share.is_kv_producer = False

        returned = self.impl_c8_kv_share._reshape_and_cache(query, key, value, kv_cache, metadata, output)

        mock_scatter_pa_kv_cache.assert_not_called()
        self.assertIs(self.impl_c8_kv_share.key_cache, kv_cache[0])
        self.assertIs(self.impl_c8_kv_share.value_cache, kv_cache[1])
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
            uses_pcp_sharded_layout=True,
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

    @patch("vllm_ascend.attention.attention_v1.BNSD_PREFILL_MIN_QUERY_TOKENS", 8)
    @patch("vllm_ascend.attention.attention_v1.BNSD_PREFILL_MIN_KV_TOKENS", 100)
    @patch("vllm_ascend.attention.attention_v1.DeviceOperator.npu_fused_infer_attention_score")
    def test_bnsd_prefill_keeps_decode_in_tnd(self, mock_fia):
        impl = self.impl
        impl.enable_prefill_bnsd = True
        impl.attn_type = attn_module.AttentionType.DECODER
        impl.num_heads = 12
        impl.num_kv_heads = 2
        impl.head_size = 256
        impl.key_cache = torch.empty(4, 128, 2, 256, dtype=torch.bfloat16)
        impl.value_cache = torch.empty_like(impl.key_cache)

        query = torch.randn(20, 12, 256, dtype=torch.bfloat16)
        key = impl.key_cache.view(4, 128, -1)
        value = impl.value_cache.view(4, 128, -1)
        output = torch.empty_like(query)
        metadata = AscendMetadata(
            attn_mask=torch.zeros(8, 8, dtype=torch.bool),
            attn_state=AscendAttentionState.ChunkedPrefill,
            num_actual_tokens=20,
            num_decode_tokens=12,
            num_prefills=1,
            num_decodes=3,
            block_tables=torch.zeros(4, 2, dtype=torch.int32),
            seq_lens_list=[100, 101, 102, 110],
            actual_seq_lengths_q=[4, 8, 12, 20],
        )

        def fake_fia(**kwargs):
            fill_value = 2 if kwargs["input_layout"] == "BNSD" else 1
            return torch.full_like(kwargs["query"], fill_value), None

        mock_fia.side_effect = fake_fia

        use_bnsd = impl._can_use_bnsd_prefill(query, key, value, 128, metadata.block_tables, metadata)
        result = impl._forward_fia_chunked_prefill_split(
            query,
            key,
            value,
            key,
            value,
            128,
            metadata.block_tables,
            metadata,
            output,
            use_bnsd_prefill=use_bnsd,
        )

        self.assertTrue(use_bnsd)
        self.assertEqual(mock_fia.call_count, 2)
        decode_call, prefill_call = mock_fia.call_args_list
        self.assertEqual(decode_call.kwargs["input_layout"], "TND")
        self.assertEqual(tuple(decode_call.kwargs["query"].shape), (12, 12, 256))
        self.assertEqual(prefill_call.kwargs["input_layout"], "BNSD")
        self.assertEqual(tuple(prefill_call.kwargs["query"].shape), (1, 12, 8, 256))
        self.assertEqual(prefill_call.kwargs["actual_seq_lengths"], [8])
        self.assertEqual(prefill_call.kwargs["pre_tokens"], 2147483647)
        self.assertEqual(prefill_call.kwargs["next_tokens"], 0)
        self.assertEqual(prefill_call.kwargs["inner_precise"], 0)
        self.assertTrue(torch.all(result[:12] == 1))
        self.assertTrue(torch.all(result[12:20] == 2))

        metadata.num_prefills = 2
        self.assertFalse(impl._can_use_bnsd_prefill(query, key, value, 128, metadata.block_tables, metadata))

    def test_bnsd_prefill_query_and_kv_thresholds(self):
        impl = self.impl
        impl.enable_prefill_bnsd = True
        impl.attn_type = attn_module.AttentionType.DECODER
        impl.num_heads = 1
        impl.num_kv_heads = 1
        impl.head_size = 256

        query = torch.empty(8193, 1, 256, dtype=torch.bfloat16)
        key = torch.empty(1, 128, 256, dtype=torch.bfloat16)
        value = torch.empty_like(key)
        metadata = AscendMetadata(
            attn_state=AscendAttentionState.ChunkedPrefill,
            num_decode_tokens=0,
            num_prefills=1,
            num_decodes=0,
            block_tables=torch.zeros(1, 192, dtype=torch.int32),
            seq_lens_list=[24576],
            actual_seq_lengths_q=[1536],
        )

        def eligible(q_tokens, kv_tokens):
            metadata.actual_seq_lengths_q = [q_tokens]
            metadata.seq_lens_list = [kv_tokens]
            return impl._can_use_bnsd_prefill(query[:q_tokens], key, value, 128, metadata.block_tables, metadata)

        self.assertFalse(eligible(1535, 24576))
        self.assertFalse(eligible(1536, 24575))
        self.assertTrue(eligible(1536, 24576))
        self.assertTrue(eligible(8193, 24576))
        with patch.object(impl, "use_pcp", True):
            self.assertFalse(eligible(1536, 24576))

        impl.enable_prefill_bnsd = False
        self.assertFalse(eligible(1536, 24576))
        impl.enable_prefill_bnsd = True
        self.assertFalse(
            impl._can_use_bnsd_prefill(query[:1536].to(torch.float16), key, value, 128, metadata.block_tables, metadata)
        )
        self.assertFalse(
            impl._can_use_bnsd_prefill(
                query[:1536], key.view(1, 1, 128, 256), value.view(1, 1, 128, 256), 128, metadata.block_tables, metadata
            )
        )

        metadata.num_decodes = 1
        metadata.num_decode_tokens = 1
        metadata.block_tables = torch.zeros(2, 192, dtype=torch.int32)
        metadata.actual_seq_lengths_q = [1, 1537]
        metadata.seq_lens_list = [30000, 24575]
        self.assertFalse(impl._can_use_bnsd_prefill(query[:1537], key, value, 128, metadata.block_tables, metadata))
        metadata.seq_lens_list[1] = 24576
        self.assertTrue(impl._can_use_bnsd_prefill(query[:1537], key, value, 128, metadata.block_tables, metadata))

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

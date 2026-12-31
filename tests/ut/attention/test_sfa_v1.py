# mypy: disable-error-code="arg-type, assignment, index, method-assign, type-var, union-attr"
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import AttentionConfig, set_current_vllm_config
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

from tests.ut.attention.utils import patch_distributed_groups
from tests.ut.base import TestBase
from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionState

if "torch_npu._inductor" not in sys.modules:
    sys.modules["torch_npu._inductor"] = MagicMock()

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.projection_binding import rebind_mla_projections
from vllm_ascend.attention.sfa_kv_offload import (
    AscendSFAKVOffloadImpl,
    AscendSFAKVOffloadMetadataBuilder,
)
from vllm_ascend.attention.sfa_v1 import (
    TQ_QUANT_MODE,
    AscendSFABackend,
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    PreprocessType,
    _int64_kv_slots,
    _mask_unwritten_query_rows,
    custom_kv_rmsnorm_rope,
    turboquant_kv_rmsnorm_rope,
)
from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim, get_tq_packed_bytes
from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor, DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora.utils import AscendLoRAValidation
from vllm_ascend.quantization.methods import (
    AscendW8A8DynamicLinearMethod,
    AscendW8A8LinearMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.methods.kv_cache.sfa_fp4 import update_fp4_sfa_norm_buffers


def test_fp4_norm_weights_refresh_without_rebinding_graph_buffers():
    unloaded = torch.nn.Module()
    unloaded.weight = torch.nn.Parameter(torch.ones(8))
    unloaded.bias = torch.nn.Parameter(torch.full((8,), 0.25))
    unloaded.bias_loaded = False
    update_fp4_sfa_norm_buffers(unloaded, 2.0)
    assert not hasattr(unloaded, "_fp4_kv_bias") and unloaded.fp4_latent_scale == 2.0

    # RL may load a real bias only after the first graph capture.
    update_fp4_sfa_norm_buffers(unloaded, 2.0, reserve_bias=True)
    reserved = unloaded._fp4_kv_bias
    address = reserved.data_ptr()
    torch.testing.assert_close(reserved, torch.zeros_like(reserved))
    unloaded.bias_loaded = True
    update_fp4_sfa_norm_buffers(unloaded, 4.0, reserve_bias=True)
    assert unloaded._fp4_kv_bias is reserved and reserved.data_ptr() == address
    torch.testing.assert_close(reserved, torch.ones_like(reserved))

    norm = torch.nn.Module()
    norm.weight = torch.nn.Parameter(torch.full((8,), 0.125, dtype=torch.bfloat16))
    norm.bias = torch.nn.Parameter(torch.full((8,), 0.25, dtype=torch.bfloat16))
    norm.bias_loaded = True
    update_fp4_sfa_norm_buffers(norm, 8)
    gamma, bias = norm._fp4_kv_gamma, norm._fp4_kv_bias
    assert norm.fp4_latent_scale == 8.0
    torch.testing.assert_close(gamma, torch.ones_like(gamma))
    torch.testing.assert_close(bias, torch.full_like(bias, 2))

    norm.weight = torch.nn.Parameter(torch.full((8,), 0.5, dtype=torch.bfloat16))
    norm.bias_loaded = False
    update_fp4_sfa_norm_buffers(norm, 1)
    assert norm._fp4_kv_gamma is gamma and norm._fp4_kv_bias is bias and norm.fp4_latent_scale == 1.0
    torch.testing.assert_close(gamma, torch.full_like(gamma, 0.5))
    torch.testing.assert_close(bias, torch.zeros_like(bias))


def test_fp4_bigtensorloader_fast_restore_preserves_derived_state(tmp_path):
    import pytest

    from vllm_ascend.model_loader.bigtensorloader.bigtensorloader import BigTensorLoader
    from vllm_ascend.model_loader.bigtensorloader.config import BigTensorConfig

    def _make_model():
        model, attn, norm, kv_b = (torch.nn.Module() for _ in range(4))
        norm.weight = torch.nn.Parameter(torch.full((8,), 0.125, dtype=torch.bfloat16), requires_grad=False)
        norm.bias = torch.nn.Parameter(torch.full((8,), 0.25, dtype=torch.bfloat16), requires_grad=False)
        norm.bias_loaded, norm.variance_epsilon = True, 1e-6
        kv_b.weight = torch.nn.Parameter(torch.full((16, 8), 4.0, dtype=torch.bfloat16), requires_grad=False)
        attn.kv_a_layernorm, attn.kv_b_proj = norm, kv_b
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.__dict__.update(
            {
                "enable_sparse_sfa_fp4": True,
                "enable_sparse_sfa_c8": False,
                "enable_sparse_sfa_turboquant": False,
                "fp4_kv_gamma": None,
                "fp4_kv_bias": None,
                "kv_a_layernorm": norm,
                "kv_b_proj": kv_b,
                "kv_lora_rank": 8,
                "local_num_heads": 1,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "qk_rope_head_dim": 0,
                "use_rope": False,
                "num_kv_heads": 1,
                "is_pcp_decode_sharded": False,
                "rl_weight_update_enabled": False,
                "has_indexer": False,
                "_parallel_o_proj": None,
                "layer_name": None,
                "vllm_config": SimpleNamespace(kv_transfer_config=None),
                "_resolve_preprocess_type": lambda _dt: PreprocessType.NATIVE,
            }
        )
        attn.impl, model.attn = impl, attn
        return model

    extra = {"fast_restore": True, "checkpoint_path": str(tmp_path), "bulk_h2d": False}
    loader = BigTensorLoader.__new__(BigTensorLoader)
    loader._config = BigTensorConfig.from_extra_config(extra)
    pc = SimpleNamespace(
        tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, enable_expert_parallel=False
    )
    mc = SimpleNamespace(model="m", dtype=torch.bfloat16, quantization=None)
    fp4_vc = SimpleNamespace(parallel_config=pc, cache_config=SimpleNamespace(cache_dtype="fp4"), additional_config={})
    bf16_vc = SimpleNamespace(
        parallel_config=pc, cache_config=SimpleNamespace(cache_dtype="auto"), additional_config={}
    )
    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=1),
        patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_format_cast", side_effect=lambda x, _fmt: x),
        patch("vllm_ascend.attention.sfa_v1.maybe_trans_nz", side_effect=lambda x: x),
    ):
        fp4_fp, bf16_fp = loader._fingerprint(fp4_vc, mc), loader._fingerprint(bf16_vc, mc)
        assert fp4_fp.get("cache_dtype") == "fp4" and "cache_dtype" not in bf16_fp
        src = _make_model()
        pre_params, pre_scalar = set(src.state_dict()), loader._capture_scalar_state(src)
        src.attn.impl.process_weights_after_loading(torch.bfloat16)
        scalars = {k: v for k, v in loader._capture_scalar_state(src).items() if pre_scalar.get(k) != v}
        blob, manifest = loader.save_snapshot(src, fp4_fp, list(pre_params - set(src.state_dict())), scalars)
        loader._write_snapshot_async(blob, manifest)

        dst = _make_model()
        loader.restore_snapshot(dst, torch.device("cpu"), fp4_fp)
        assert dst.attn.impl.fp4_latent_scale == 8.0
        torch.testing.assert_close(dst.attn.impl.W_UV, src.attn.impl.W_UV)
        torch.testing.assert_close(dst.attn.impl.W_UK_T, src.attn.impl.W_UK_T)
        rms = patch(
            "vllm_ascend.attention.sfa_v1.torch_npu.npu_rms_norm",
            create=True,
            side_effect=lambda x, g, **_k: (x * g, None),
        )
        with rms:
            _, out = dst.attn.impl.exec_kv(
                torch.ones(2, 8, dtype=torch.bfloat16),
                None,
                None,
                (),
                torch.arange(2),
                SimpleNamespace(pcp_partitioned=False),
            )
        torch.testing.assert_close(out, torch.full((2, 8), 3.0, dtype=torch.bfloat16))
        with pytest.raises(RuntimeError, match="fingerprint mismatch"):
            loader.restore_snapshot(_make_model(), torch.device("cpu"), bf16_fp)


class TestAscendSFABackend(TestBase):
    def setUp(self):
        self.mock_config = MagicMock()
        self.mock_config.attention_config = AttentionConfig()
        mock_parallel_config = MagicMock()
        mock_parallel_config.prefill_context_parallel_size = 1
        mock_parallel_config.decode_context_parallel_size = 1
        self.mock_config.parallel_config = mock_parallel_config
        self.mock_config.model_config = MagicMock(spec=[])
        self.config_context = set_current_vllm_config(self.mock_config)
        self.config_context.__enter__()

        self.utils_patcher = patch("vllm_ascend.attention.utils.get_current_vllm_config", return_value=self.mock_config)
        self.utils_patcher.start()

        self.ascend_config_patcher = patch("vllm_ascend.attention.sfa_v1.get_ascend_config")
        mock_ascend_config = self.ascend_config_patcher.start()
        mock_ascend_config.return_value.sparse_kv_offload_config.enabled = False

    def tearDown(self):
        self.ascend_config_patcher.stop()
        self.utils_patcher.stop()
        self.config_context.__exit__(None, None, None)

    def test_get_name(self):
        self.assertEqual(AscendSFABackend.get_name(), "ASCEND_SFA")

    @patch("vllm_ascend.attention.sfa_v1.get_ascend_config")
    def test_get_builder_cls(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        self.assertEqual(AscendSFABackend.get_builder_cls(), AscendSFAMetadataBuilder)

    def test_get_kv_cache_shape(self):
        result = AscendSFABackend.get_kv_cache_shape(2, 4, 8, 128)
        self.assertEqual(result, (2, 4, 8, 128))

    @patch("vllm_ascend.attention.sfa_v1.get_ascend_config")
    def test_get_impl_cls(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        result = AscendSFABackend.get_impl_cls()
        self.assertEqual(result, AscendSFAImpl)

    @patch("vllm_ascend.attention.sfa_v1.get_ascend_config")
    def test_get_builder_cls_with_sparse_kv_offload(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = True
        result = AscendSFABackend.get_builder_cls()
        self.assertEqual(result, AscendSFAKVOffloadMetadataBuilder)

    @patch("vllm_ascend.attention.sfa_v1.get_ascend_config")
    def test_get_impl_cls_with_sparse_kv_offload(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = True
        result = AscendSFABackend.get_impl_cls()
        self.assertEqual(result, AscendSFAKVOffloadImpl)


class TestAscendSFADeviceOperator(TestBase):
    def _make_common_inputs(self):
        ql_nope = torch.randn(3, 4, 8)
        q_pe = torch.randn(3, 4, 2)
        topk_indices = torch.zeros(3, 1, dtype=torch.int32)
        attn_metadata = MagicMock()
        attn_metadata.block_table = torch.zeros(1, 4, dtype=torch.int32)
        actual_seq_lengths_query = torch.tensor([3], dtype=torch.int32)
        actual_seq_lengths_key = torch.tensor([3], dtype=torch.int32)
        impl = MagicMock()
        impl.scale = 0.125
        impl.qk_rope_head_dim = 2
        impl.sfa_qsfa_tile_size = 128
        return (
            impl,
            ql_nope,
            q_pe,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
        )

    def test_execute_sparse_flash_attention_returns_softmax_components(self):
        (
            impl,
            ql_nope,
            q_pe,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
        ) = self._make_common_inputs()
        impl.use_glm_int8_qsfa = True
        kv_cache = (
            torch.randn(4, 1, 1, 8, dtype=torch.bfloat16),
            torch.randn(4, 1, 1, 2, dtype=torch.bfloat16),
        )
        attn_output = torch.randn(3, 4, 8)
        softmax_max = torch.zeros(1, 3, 4)
        softmax_sum = torch.full((1, 3, 4), 2.0)

        with patch.object(
            torch.ops._C_ascend,
            "npu_sparse_flash_attention",
            create=True,
            return_value=(attn_output, softmax_max, softmax_sum),
        ) as mock_sfa:
            output, actual_softmax_max, actual_softmax_sum = DeviceOperator.execute_sparse_flash_attention_process(
                impl,
                ql_nope,
                q_pe,
                kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                return_lse=True,
            )

        self.assertIs(output, attn_output)
        self.assertIs(actual_softmax_max, softmax_max)
        self.assertIs(actual_softmax_sum, softmax_sum)
        self.assertTrue(mock_sfa.call_args.kwargs["return_softmax_lse"])

    def test_execute_sparse_flash_attention_nope_single_cache_returns_lse(self):
        (
            impl,
            ql_nope,
            _,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
        ) = self._make_common_inputs()
        impl.qk_rope_head_dim = 0
        kv_cache = (torch.randn(4, 1, 1, 8),)
        result = (torch.randn(3, 4, 8), torch.zeros(1, 3, 4), torch.ones(1, 3, 4))

        with patch.object(
            torch.ops._C_ascend,
            "npu_sparse_flash_attention",
            create=True,
            return_value=result,
        ) as mock_sfa:
            actual = DeviceOperator.execute_sparse_flash_attention_process(
                impl,
                ql_nope,
                torch.empty(3, 4, 0),
                kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                sparse_mode=0,
                return_lse=True,
            )

        self.assertIs(actual, result)
        self.assertIsNone(mock_sfa.call_args.kwargs["query_rope"])
        self.assertIsNone(mock_sfa.call_args.kwargs["key_rope"])
        self.assertTrue(mock_sfa.call_args.kwargs["return_softmax_lse"])

    def test_fp4_uses_custom_qsfa_without_lse(self):
        impl, _, _, indices, metadata, q_lens, kv_lens = self._make_common_inputs()
        impl.is_kimi_k31 = False
        impl.use_glm_int8_qsfa = False
        impl.enable_sparse_sfa_fp4 = True
        impl.sfa_qsfa_tile_size = 16
        query = torch.zeros(3, 4, 512, dtype=torch.bfloat16)
        for rope_dim in (0, 64):
            impl.qk_rope_head_dim = rope_dim
            rope = torch.zeros(3, 4, rope_dim, dtype=torch.bfloat16) if rope_dim else None
            cache = torch.empty(1, 128, 1, 288 + rope_dim, dtype=torch.uint8)
            custom = MagicMock(return_value=(query, None, None))
            ops = SimpleNamespace(npu_kv_quant_sparse_flash_attention_vllm=custom)
            with self.subTest(rope_dim=rope_dim), patch.object(torch.ops, "_C_ascend", ops):
                result = DeviceOperator.execute_sparse_flash_attention_process(
                    impl, query, rope, (cache,), indices, metadata, q_lens, kv_lens
                )
            self.assertIs(result, query)
            custom.assert_called_once()
            kwargs = custom.call_args.kwargs
            self.assertIs(kwargs["key"], cache)
            self.assertIs(kwargs["value"], cache)
            self.assertEqual(kwargs["key_quant_mode"], 3)
            self.assertEqual(kwargs["value_quant_mode"], 3)
            self.assertEqual(kwargs["tile_size"], 16)
            self.assertEqual(kwargs["rope_head_dim"], rope_dim)
            self.assertFalse(kwargs["return_softmax_lse"])

    def test_fp4_qsfa_dispatch_ignores_truthy_mock_flag(self):
        impl, query, rope, indices, metadata, q_lens, kv_lens = self._make_common_inputs()
        impl.is_kimi_k31 = impl.use_glm_int8_qsfa = False
        impl.enable_sparse_sfa_fp4, impl.sfa_qsfa_tile_size = MagicMock(), 128
        cache = torch.empty(1, 128, 1, 656, dtype=torch.uint8)
        self.assertFalse(DeviceOperator.uses_quantized_sfa_cache(impl, cache))
        with patch("vllm_ascend.device.device_op.torch_npu.npu_kv_quant_sparse_flash_attention", create=True) as qsfa:
            qsfa.return_value = query
            DeviceOperator._execute_kv_quant_sparse_flash_attention_vllm(
                impl, query, rope, cache, metadata.block_table, indices, q_lens, kv_lens
            )
        self.assertEqual((qsfa.call_args.kwargs["key_quant_mode"], qsfa.call_args.kwargs["value_quant_mode"]), (2, 2))

    def test_sync_pcp_kv_cache_handles_packed_fp4_main_cache(self):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = impl.is_pcp_decode_sharded = False
        impl.enable_sparse_sfa_fp4 = True
        slots = torch.tensor([1, 0, 6, 4], dtype=torch.int32)
        meta = SimpleNamespace(
            pcp_prolog_local_slots=slots[:2],
            pcp_prolog_global_slots=slots,
            num_decode_tokens=0,
        )

        def scatter_rows(cache, indices, updates):
            cache.index_copy_(0, indices.flatten().long(), updates)

        for width in (352, 288):
            main_cache = torch.zeros(2, 4, 1, width, dtype=torch.uint8)
            indexer_cache = torch.zeros(2, 4, 1, 128, dtype=torch.int8)
            gathered = torch.arange(4 * width).to(torch.int8).view(4, width)
            with (
                self.subTest(width=width),
                patch("vllm_ascend.attention.sfa_v1.copy_pcp_kv_cache", return_value=gathered[:2]) as copy_fn,
                patch("vllm_ascend.attention.sfa_v1.get_pcp_group") as group,
                patch.object(DeviceOperator, "scatter_cache", side_effect=scatter_rows) as scatter,
                patch.object(DeviceOperator, "reshape_and_cache") as reshape,
            ):
                group.return_value.all_gather.return_value = gathered
                impl._sync_pcp_kv_cache((main_cache, indexer_cache), meta)
                self.assertEqual(copy_fn.call_args.args[0], (main_cache,))
                scatter.assert_called_once()
                reshape.assert_not_called()
                torch.testing.assert_close(main_cache.view(-1, width)[slots], gathered.view(torch.uint8))

    def test_execute_sparse_flash_attention_c8_returns_softmax_components(self):
        (
            impl,
            ql_nope,
            q_pe,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
        ) = self._make_common_inputs()
        packed_kv_cache = (torch.empty(4, 1, 1, 12, dtype=torch.int8),)
        attn_output = torch.randn(3, 4, 8)
        softmax_max = torch.ones(1, 3, 4)
        softmax_sum = torch.full((1, 3, 4), 3.0)

        with (
            patch.object(
                torch.ops._C_ascend,
                "npu_kv_quant_sparse_flash_attention_vllm",
                create=True,
                return_value=(attn_output, softmax_max, softmax_sum),
            ) as mock_qsfa,
            patch(
                "vllm_ascend.device.device_op.torch_npu.npu_kv_quant_sparse_flash_attention",
                create=True,
                side_effect=AssertionError("C8 SFA with LSE must use the custom op"),
            ),
        ):
            output, actual_softmax_max, actual_softmax_sum = DeviceOperator.execute_sparse_flash_attention_process(
                impl,
                ql_nope,
                q_pe,
                packed_kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                sparse_mode=0,
                return_lse=True,
            )

        self.assertIs(output, attn_output)
        self.assertIs(actual_softmax_max, softmax_max)
        self.assertIs(actual_softmax_sum, softmax_sum)
        call_kwargs = mock_qsfa.call_args.kwargs
        self.assertIs(call_kwargs["key"], packed_kv_cache[0])
        self.assertIs(call_kwargs["value"], packed_kv_cache[0])
        self.assertEqual(call_kwargs["query"].shape, (3, 4, 10))
        self.assertEqual(call_kwargs["sparse_mode"], 0)
        self.assertTrue(call_kwargs["return_softmax_lse"])


class TestAscendSFACacheComposition(TestBase):
    def test_nope_cache_normalization_with_runtime_shared_indexer(self):
        for is_mtp in (False, True):
            with self.subTest(is_mtp=is_mtp):
                impl = AscendSFAImpl.__new__(AscendSFAImpl)
                impl.qk_rope_head_dim = 0
                impl.has_indexer = True
                impl._is_mtp_layer = is_mtp
                impl.skip_topk = True
                latent_cache = torch.empty(1, 128, 1, 512)
                empty_rope_cache = torch.empty(1, 128, 1, 0)

                self.assertEqual(impl.runtime_has_indexer, is_mtp)
                composed = impl._compose_sfa_kv_cache((latent_cache, empty_rope_cache))
                self.assertEqual(len(composed), 1)
                self.assertIs(composed[0], latent_cache)
                self.assertIsNone(impl._compose_sfa_kv_cache(None))
                with self.assertRaisesRegex(RuntimeError, "NoPE SFA requires one latent KV cache tensor"):
                    impl._compose_sfa_kv_cache((latent_cache, torch.empty(1)))

    def test_compose_independent_sfa_and_li_c8_layouts(self):
        for enable_sfa_c8, enable_li_c8 in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(
                enable_sfa_c8=enable_sfa_c8,
                enable_li_c8=enable_li_c8,
            ):
                impl = AscendSFAImpl.__new__(AscendSFAImpl)
                impl.qk_rope_head_dim = 64
                impl.layer_name = "model.layers.0.self_attn.attn"
                impl.has_indexer = True
                impl.enable_sparse_sfa_c8 = enable_sfa_c8
                impl.enable_sparse_sfa_turboquant = False
                impl.enable_sparse_li_c8 = enable_li_c8

                main_cache = tuple(torch.empty(1) for _ in range(1 if enable_sfa_c8 else 2))
                indexer_cache = tuple(torch.empty(1) for _ in range(2 if enable_li_c8 else 1))
                impl.indexer = SimpleNamespace(
                    k_cache=SimpleNamespace(kv_cache=indexer_cache),
                    num_cache_tensors=2 if enable_li_c8 else 1,
                )

                composed = impl._compose_sfa_kv_cache(main_cache)

                expected = (*main_cache, *indexer_cache)
                self.assertIsNotNone(composed)
                assert composed is not None
                self.assertEqual(len(composed), len(expected))
                for actual_tensor, expected_tensor in zip(composed, expected):
                    self.assertIs(actual_tensor, expected_tensor)

    @patch("vllm_ascend.attention.sfa_v1.get_forward_context")
    def test_get_indexer_attn_metadata_fetches_by_k_cache_prefix(self, mock_get_forward_context):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.has_indexer = True
        impl.layer_name = "model.layers.0.self_attn.attn"
        own_metadata = SimpleNamespace(slot_mapping=torch.tensor([1, 2]))
        impl.indexer = SimpleNamespace(
            k_cache=SimpleNamespace(prefix="model.layers.0.indexer"),
        )
        mock_get_forward_context.return_value.attn_metadata = {"model.layers.0.indexer": own_metadata}

        self.assertIs(impl._get_indexer_attn_metadata(), own_metadata)

    @patch("vllm_ascend.attention.sfa_v1.get_forward_context")
    def test_get_indexer_attn_metadata_missing_raises(self, mock_get_forward_context):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.has_indexer = True
        impl.layer_name = "model.layers.0.self_attn.attn"
        impl.indexer = SimpleNamespace(
            k_cache=SimpleNamespace(prefix="model.layers.0.indexer"),
        )
        mock_get_forward_context.return_value.attn_metadata = {}

        with self.assertRaises(RuntimeError):
            impl._get_indexer_attn_metadata()

    @patch("vllm_ascend.attention.sfa_v1.get_forward_context")
    def test_get_indexer_attn_metadata_does_not_fall_back_to_main_metadata(self, mock_get_forward_context):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.has_indexer = True
        impl.layer_name = "model.layers.78.self_attn.attn"
        impl.indexer = SimpleNamespace(
            k_cache=SimpleNamespace(prefix="model.layers.78.self_attn.indexer.k_cache"),
        )
        main_metadata = SimpleNamespace(slot_mapping=torch.tensor([3, 4]))
        mock_get_forward_context.return_value.attn_metadata = {"model.layers.78.self_attn.attn": main_metadata}

        with self.assertRaises(RuntimeError):
            impl._get_indexer_attn_metadata()

    @patch("vllm_ascend.attention.sfa_v1.get_forward_context")
    def test_get_indexer_attn_metadata_resolves_kv_sharing_target(self, mock_get_forward_context):
        # During draft propose the forward context is the main runner's, which
        # only keys main-layer prefixes; a KV-sharing draft layer resolves its
        # indexer metadata via the sharing target's indexer cache prefix.
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.has_indexer = True
        impl.layer_name = "model.layers.78.self_attn.attn"
        impl.kv_sharing_target_layer_name = "model.layers.77.self_attn.attn"
        impl.indexer = SimpleNamespace(
            k_cache=SimpleNamespace(prefix="model.layers.78.self_attn.indexer.k_cache"),
        )
        target_metadata = SimpleNamespace(slot_mapping=torch.tensor([5, 6]))
        mock_get_forward_context.return_value.attn_metadata = {
            "model.layers.77.self_attn.indexer.k_cache": target_metadata
        }

        self.assertIs(impl._get_indexer_attn_metadata(), target_metadata)

    @patch("vllm_ascend.attention.sfa_v1.get_forward_context")
    def test_get_indexer_attn_metadata_uses_own_indexer_when_target_is_absent(
        self,
        mock_get_forward_context,
    ):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.has_indexer = True
        impl.layer_name = "model.layers.78.self_attn.attn"
        impl.kv_sharing_target_layer_name = "model.layers.77.self_attn.attn"
        impl.indexer = SimpleNamespace(
            k_cache=SimpleNamespace(prefix="model.layers.78.self_attn.indexer.k_cache"),
        )
        own_metadata = object()
        mock_get_forward_context.return_value.attn_metadata = {
            "model.layers.78.self_attn.indexer.k_cache": own_metadata,
        }

        self.assertIs(impl._get_indexer_attn_metadata(), own_metadata)

    @patch(
        "vllm_ascend.device.device_op.torch_npu.npu_lightning_indexer",
        create=True,
    )
    def test_li_indexer_uses_torch_npu_operator(self, mock_indexer):
        expected_topk = torch.zeros(2, 1, 4, dtype=torch.int32)
        mock_indexer.return_value = expected_topk, torch.empty(0)
        q_li = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
        weights = torch.ones(2, 1, dtype=torch.bfloat16)
        indexer_k_cache = torch.empty(2, 16, 1, 128, dtype=torch.bfloat16)
        kv_cache = (indexer_k_cache,)
        attn_metadata = SimpleNamespace(block_table=torch.zeros(1, 2, dtype=torch.int32))

        result = BaseDeviceAdaptor.indexer_select_post_process(
            q_li,
            None,
            None,
            weights,
            kv_cache,
            0,
            1,
            attn_metadata,
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            False,
            False,
            False,
        )

        self.assertIs(result, expected_topk)
        call_kwargs = mock_indexer.call_args.kwargs
        self.assertIs(call_kwargs["key"], indexer_k_cache)
        self.assertEqual(call_kwargs["layout_query"], "TND")
        self.assertEqual(call_kwargs["layout_key"], "PA_BSND")

    @patch(
        "vllm_ascend.device.device_op.torch_npu.npu_quant_lightning_indexer",
        create=True,
    )
    def test_li_c8_indexer_uses_own_cache_tuple_slots(self, mock_indexer):
        expected_topk = torch.zeros(2, 1, 4, dtype=torch.int32)
        mock_indexer.return_value = expected_topk
        q_li = torch.zeros(2, 1, 128, dtype=torch.int8)
        q_li_scale = torch.ones(2, 1, dtype=torch.float16)
        weights = torch.ones(2, 1, dtype=torch.bfloat16)
        attn_metadata = SimpleNamespace(block_table=torch.zeros(1, 2, dtype=torch.int32))

        # The wrapper receives the indexer's own cache tuple (k + scale) at
        # the fixed slots; the main SFA cache is no longer part of it.
        indexer_k_cache = torch.empty(2, 16, 1, 128, dtype=torch.int8)
        indexer_scale_cache = torch.empty(2, 16, 1, 1, dtype=torch.float16)
        kv_cache = (indexer_k_cache, indexer_scale_cache)

        result = BaseDeviceAdaptor.indexer_select_post_process(
            q_li,
            q_li_scale,
            q_li.shape,
            weights,
            kv_cache,
            0,
            1,
            attn_metadata,
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            True,
            False,
            False,
        )

        self.assertIs(result, expected_topk)
        call_kwargs = mock_indexer.call_args.kwargs
        self.assertIs(call_kwargs["key"], indexer_k_cache)
        self.assertEqual(call_kwargs["pre_tokens"], torch.iinfo(torch.int64).max)
        self.assertEqual(call_kwargs["next_tokens"], torch.iinfo(torch.int64).max)
        self.assertEqual(
            call_kwargs["key_dequant_scale"].data_ptr(),
            indexer_scale_cache.data_ptr(),
        )


class TestAscendSFAKVQuantSparseAttention(TestBase):
    @patch("torch_npu.npu_dynamic_block_quant", create=True)
    @patch("torch_npu.npu_interleave_rope", create=True)
    @patch("torch_npu.npu_rms_norm", create=True)
    def test_native_nope_keeps_key_tail_bytes(self, norm, rope, quant):
        kv = torch.randn(2, 1, 1, 272, dtype=torch.bfloat16)
        norm.return_value = kv[..., :256].contiguous(), None
        quant.return_value = (torch.zeros(2, 1, 256, dtype=torch.int8), torch.ones(2, 1, 2))
        tail, _, _ = custom_kv_rmsnorm_rope(
            kv, torch.ones(256), None, None, 256, 16, dst_type=torch.int8, use_rope=False
        )
        rope.assert_not_called()
        torch.testing.assert_close(tail.view(torch.bfloat16), kv[..., 256:])

    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_dynamic_block_quant", create=True)
    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_interleave_rope", create=True)
    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_rms_norm", create=True)
    def test_pack_prefill_kv_cache(self, mock_rms_norm, mock_rope, mock_block_quant):
        k_nope = torch.randn(2, 1, 1, 256, dtype=torch.bfloat16)
        k_pe = torch.randn(2, 1, 1, 16, dtype=torch.bfloat16)
        quantized = torch.randint(-128, 127, (2, 1, 256), dtype=torch.int8)
        scales = torch.arange(1, 5, dtype=torch.float32).view(2, 1, 2)
        mock_rms_norm.return_value = k_nope, None
        mock_rope.return_value = k_pe
        mock_block_quant.return_value = quantized, scales

        custom_kv_rmsnorm_rope(
            torch.randn(2, 1, 1, 272, dtype=torch.bfloat16),
            torch.ones(256, dtype=torch.bfloat16),
            torch.randn(2, 1, 1, 16),
            torch.randn(2, 1, 1, 16),
            256,
            16,
            dst_type=torch.int8,
            tile_size=128,
        )

        self.assertEqual(mock_block_quant.call_args.kwargs["dst_type"], torch.int8)
        self.assertEqual(mock_block_quant.call_args.kwargs["row_block_size"], 1)
        self.assertEqual(mock_block_quant.call_args.kwargs["col_block_size"], 128)

    def test_execute_kv_quant_sparse_flash_attention_vllm(self):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.is_kimi_k31 = False
        impl.enable_sparse_sfa_c8 = True
        impl.enable_sparse_sfa_turboquant = False
        impl.scale = 0.125
        impl.sfa_qsfa_tile_size = 128
        impl.qk_rope_head_dim = 16
        ql_nope = torch.randn(3, 2, 32)
        q_pe = torch.randn(3, 2, 16)
        kv_cache = (torch.empty(4, 16, 1, 80, dtype=torch.int8),)
        topk_indices = torch.zeros(3, 1, dtype=torch.int32)
        attn_metadata = SimpleNamespace(block_table=torch.zeros(1, 4, dtype=torch.int32))
        actual_seq_lengths = torch.tensor([3], dtype=torch.int32)
        expected = torch.randn(3, 2, 32)

        with patch(
            "vllm_ascend.device.device_op.torch_npu.npu_kv_quant_sparse_flash_attention",
            create=True,
            return_value=expected,
        ) as mock_qsfa:
            result = impl._execute_sparse_flash_attention_process(
                ql_nope,
                q_pe,
                kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths,
                actual_seq_lengths,
            )

        self.assertIs(result, expected)
        call_kwargs = mock_qsfa.call_args.kwargs
        self.assertIs(call_kwargs["key"], kv_cache[0])
        self.assertEqual(call_kwargs["query"].shape, (3, 2, 48))
        self.assertEqual(call_kwargs["key_quant_mode"], 2)
        self.assertEqual(call_kwargs["tile_size"], 128)
        self.assertNotIn("return_softmax_lse", call_kwargs)

    def test_prolog_v3_enables_packed_int8_kv_cache(self):
        self._check_prolog_v3_enables_packed_kv_cache(AscendW8A8DynamicLinearMethod)

    def test_prolog_v3_mxfp8_c8_uses_cann_with_k3_op_registered(self):
        self._check_prolog_v3_enables_packed_kv_cache(AscendW8A8MXFP8DynamicLinearMethod)

    def _check_prolog_v3_enables_packed_kv_cache(self, quant_type):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.use_rope = True
        impl._quant_type = quant_type
        impl.enable_sparse_sfa_c8 = True
        impl.enable_sparse_sfa_turboquant = False
        impl.has_indexer = True
        impl.sfa_qsfa_tile_size = 128
        impl.sfa_qsfa_k_nope_clip_alpha = torch.ones(1)
        impl.sfa_qsfa_kr_cache_dummy = torch.empty(0, dtype=torch.bfloat16)
        impl.local_num_heads = 2
        impl.kv_lora_rank = 128
        impl.qk_rope_head_dim = 16
        impl.q_lora_rank = 8
        impl.q_a_layernorm = SimpleNamespace(weight=SimpleNamespace(data=torch.ones(8)), variance_epsilon=1e-5)
        impl.kv_a_layernorm = SimpleNamespace(weight=SimpleNamespace(data=torch.ones(128)), variance_epsilon=1e-5)
        impl.weight_dq = torch.empty(1)
        impl.weight_uq_qr = torch.empty(1)
        impl.W_UK_T = torch.empty(1)
        impl.weight_dkv_kr = torch.empty(1)
        impl.dequant_scale_w_dq = torch.empty(1)
        impl.dequant_scale_w_uq_qr = torch.empty(1)
        impl.dequant_scale_w_dkv_kr = torch.empty(1)
        impl.weight_dq_scale = torch.ones(1, dtype=torch.uint8)
        impl.weight_uq_qr_scale = torch.ones(1, dtype=torch.uint8)
        impl.weight_dkv_kr_scale = torch.ones(1, dtype=torch.uint8)
        is_mxfp8 = quant_type is AscendW8A8MXFP8DynamicLinearMethod
        cache_dtype = torch.float8_e4m3fn if is_mxfp8 else torch.int8
        k_cache = torch.empty(4, 16, 1, get_sfa_qsfa_packed_head_dim(128, 16), dtype=cache_dtype)
        dsa_k_cache = torch.empty(4, 16, 1, 128, dtype=torch.bfloat16)

        with (
            patch(
                "torch_npu.npu_dynamic_mx_quant",
                create=True,
                return_value=(torch.empty(2, 8, dtype=torch.float8_e4m3fn), torch.ones(2, 1, dtype=torch.uint8)),
            ),
            patch(
                "vllm_ascend.attention.sfa_v1.torch_npu.npu_dynamic_quant",
                create=True,
                return_value=(torch.empty(2, 8, dtype=torch.int8), torch.ones(2, 1)),
            ),
            patch(
                "vllm_ascend.attention.sfa_v1.torch_npu.npu_mla_prolog_v3",
                create=True,
                return_value=(torch.randn(2, 2, 128), torch.randn(2, 2, 16), None, torch.randn(2, 8), None),
            ) as mock_prolog,
        ):
            impl._prolog_v3_op = mock_prolog
            impl._sfa_preprocess_prolog_v3(
                hidden_states=torch.randn(2, 8),
                kv_cache=(k_cache, dsa_k_cache),
                cos=torch.randn(2, 1, 1, 16),
                sin=torch.randn(2, 1, 1, 16),
                slot_mapping=torch.arange(2),
            )

        call_kwargs = mock_prolog.call_args.kwargs
        mock_prolog.assert_called_once()
        self.assertEqual(call_kwargs["weight_quant_mode"], 3 if is_mxfp8 else 2)
        self.assertIs(call_kwargs["kv_cache"], k_cache)
        self.assertIs(call_kwargs["kr_cache"], impl.sfa_qsfa_kr_cache_dummy)
        self.assertEqual(call_kwargs["kv_cache_quant_mode"], 3)
        self.assertEqual(call_kwargs["ckvkr_repo_mode"], 1)
        self.assertEqual(call_kwargs["quant_scale_repo_mode"], 1)


class TestAscendSFAKPathFusion(TestBase):
    """K-path fusions: per-step int64 slot conversion and indexer weight reuse."""

    def test_int64_kv_slots_passthrough_for_int64_input(self):
        slots = torch.arange(4, dtype=torch.int64)
        metadata = SimpleNamespace()

        self.assertIs(_int64_kv_slots(slots, metadata), slots)

    def test_int64_kv_slots_reuses_equivalent_dcp_views(self):
        slots = torch.tensor([127, -1, 128, -1], dtype=torch.int32)
        metadata = SimpleNamespace()
        converted = _int64_kv_slots(slots[:3], metadata)
        self.assertIs(_int64_kv_slots(slots[:3], metadata), converted)
        for view in (slots[1:], slots[::2], slots.view(2, 2)):
            actual = _int64_kv_slots(view, metadata)
            self.assertIsNot(actual, converted)
            torch.testing.assert_close(actual, view.to(torch.int64))

    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_mla_prolog_v3", create=True)
    def test_fp4_prolog_stages_bf16_without_writing_the_packed_cache(self, prolog):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.enable_sparse_sfa_fp4 = True
        impl.enable_sparse_sfa_c8 = False
        impl._quant_type = None
        impl.q_lora_rank = 1536
        impl.kv_lora_rank = 512
        impl.qk_rope_head_dim = 64
        impl.use_rope = True
        impl.local_num_heads = 8
        impl.num_kv_heads = 1
        impl.has_indexer = False
        impl._prolog_v3_op = prolog
        impl.weight_dq = impl.weight_uq_qr = impl.W_UK_T = impl.weight_dkv_kr = None
        impl.q_a_layernorm = SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-6)
        impl.kv_a_layernorm = SimpleNamespace(
            weight=torch.ones(1), _fp4_kv_gamma=torch.ones(512), variance_epsilon=1e-6
        )
        impl._store_packed_kv_cache = MagicMock()
        hidden = torch.randn(4, 512, dtype=torch.bfloat16)
        cos = sin = torch.randn(4, 1, 1, 64, dtype=torch.bfloat16)
        packed = (torch.empty(3, 128, 1, 352, dtype=torch.uint8), torch.empty(0))
        slots = torch.tensor([7, 155, -1, 200])
        metadata = SimpleNamespace()
        prolog.return_value = (torch.empty(4, 8, 512), torch.empty(4, 8, 64), None, None, None)

        impl._sfa_preprocess_prolog_v3(hidden, packed, cos, sin, slots, attn_metadata=metadata)

        kwargs = prolog.call_args.kwargs
        self.assertEqual((kwargs["cache_mode"], kwargs["kv_cache_quant_mode"]), ("TND", 0))
        self.assertIsNone(kwargs["cache_index"])
        self.assertEqual(kwargs["kv_cache"].shape, (4, 1, 512))
        self.assertEqual(kwargs["kr_cache"].shape, (4, 1, 64))
        self.assertEqual(kwargs["kv_cache"].dtype, torch.bfloat16)
        self.assertIs(kwargs["rmsnorm_gamma_ckv"], impl.kv_a_layernorm._fp4_kv_gamma)
        k_pe, k_nope, scale, cache, slot_mapping, _ = impl._store_packed_kv_cache.call_args.args
        self.assertEqual(k_pe.data_ptr(), kwargs["kr_cache"].data_ptr())
        self.assertEqual(k_nope.data_ptr(), kwargs["kv_cache"].data_ptr())
        self.assertIs(cache, packed)
        self.assertIs(slot_mapping, slots)
        self.assertIsNone(scale)

    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_interleave_rope", create=True)
    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_rms_norm", create=True)
    def test_fp4_rms_norm_receives_the_native_kv_view(self, rms_norm, interleave_rope):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.enable_sparse_sfa_fp4 = True
        impl.qk_rope_head_dim = 64
        impl.use_rope = True
        impl.is_pcp_decode_sharded = False
        impl.kv_lora_rank = 512
        impl.num_kv_heads = 1
        impl.kv_a_layernorm = SimpleNamespace(_fp4_kv_gamma=torch.ones(512), variance_epsilon=1e-6)
        qkv = torch.ones(3, 2112, dtype=torch.bfloat16)
        kv = qkv[:, -576:]
        cos = sin = torch.ones(3, 1, 1, 64, dtype=torch.bfloat16)
        rms_norm.side_effect = lambda x, *_args, **_kwargs: (x.contiguous(), None)
        interleave_rope.side_effect = lambda x, *_args: x.contiguous()

        rope, latent = impl.exec_kv(kv, cos, sin, (), torch.arange(3), SimpleNamespace(pcp_partitioned=False))

        rms_in = rms_norm.call_args.args[0]
        self.assertEqual(rms_in.shape, (3, 1, 1, 512))
        self.assertEqual(rms_in.data_ptr(), kv.data_ptr())
        self.assertEqual(latent.shape, (3, 512))
        self.assertTrue(latent.is_contiguous())
        self.assertEqual(rope.shape, (3, 64))

    def test_int64_kv_slots_converts_and_caches_per_metadata(self):
        slots = torch.arange(4, dtype=torch.int32).view(-1, 1)
        metadata = SimpleNamespace()

        converted = _int64_kv_slots(slots, metadata)
        self.assertEqual(converted.dtype, torch.int64)
        self.assertTrue(torch.equal(converted, slots.to(torch.int64)))

        # The same slot tensor must return the cached conversion instead of
        # re-casting (one Cast kernel per step instead of one per layer).
        again = _int64_kv_slots(slots, metadata)
        self.assertIs(again, converted)

        # A different slot tensor on the same metadata re-converts.
        new_slots = torch.arange(4, 8, dtype=torch.int32).view(-1, 1)
        new_converted = _int64_kv_slots(new_slots, metadata)
        self.assertIsNot(new_converted, converted)
        self.assertTrue(torch.equal(new_converted, new_slots.to(torch.int64)))

        # A fresh metadata object (new scheduling step) re-converts.
        fresh_converted = _int64_kv_slots(slots, SimpleNamespace())
        self.assertIsNot(fresh_converted, converted)
        self.assertTrue(torch.equal(fresh_converted, converted))

    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_kv_rmsnorm_rope_cache", create=True)
    def test_exec_kv_reuses_int64_slots_across_layers(self, mock_kv_cache_op):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.is_pcp_decode_sharded = False
        impl.enable_sparse_sfa_c8 = False
        impl.enable_sparse_sfa_turboquant = False
        impl.num_kv_heads = 1
        impl.kv_lora_rank = 128
        impl.qk_rope_head_dim = 64
        impl.kv_a_layernorm = MagicMock()
        impl.kv_a_layernorm.weight = torch.ones(128)
        impl.kv_a_layernorm.variance_epsilon = 1e-6

        kv_no_split = torch.randn(2, 128 + 64)
        cos = torch.randn(2, 64)
        sin = torch.randn(2, 64)
        kv_cache = (torch.zeros(128, 128), torch.zeros(128, 64))
        slots = torch.arange(2, dtype=torch.int32)
        metadata = SimpleNamespace(pcp_partitioned=False)

        impl.exec_kv(kv_no_split, cos, sin, kv_cache, slots, metadata)
        impl.exec_kv(kv_no_split, cos, sin, kv_cache, slots, metadata)

        self.assertEqual(mock_kv_cache_op.call_count, 2)
        first_slots = mock_kv_cache_op.call_args_list[0].args[4]
        second_slots = mock_kv_cache_op.call_args_list[1].args[4]
        self.assertEqual(first_slots.dtype, torch.int64)
        self.assertIs(first_slots, second_slots)

    @patch("vllm_ascend.attention.indexer.DeviceOperator.indexer_select_post_process")
    @patch("vllm_ascend.attention.indexer.apply_indexer_rope", side_effect=lambda x, *a, **k: x)
    def test_indexer_forward_reuses_wk_weights_proj(self, mock_rope, mock_devop):
        """forward_k + forward must run wk_weights_proj only once."""
        num_tokens, head_dim, weights_dim = 4, 128, 32
        n_head = 2

        kw = torch.randn(num_tokens, head_dim + weights_dim)
        wk_weights_proj = MagicMock(return_value=(kw, None))

        indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
        indexer.topk_tokens = 4
        indexer.wk_weights_proj = wk_weights_proj
        indexer.k_norm = MagicMock(side_effect=lambda x: x)
        indexer.head_dim = head_dim
        indexer.qk_rope_head_dim = 64
        indexer.is_rope_neox_style = False
        indexer.enable_sparse_li_c8 = False
        indexer.enable_sparse_li_c4 = False
        indexer.n_head = n_head
        indexer.wq_b = MagicMock(return_value=(torch.randn(num_tokens, n_head * head_dim), None))
        indexer.use_torch_npu_lightning_indexer = False
        indexer.k_cache = SimpleNamespace(kv_cache=torch.zeros(2, 16, 1, 128))
        indexer.pcp_size = 1
        indexer._use_fused_cache_store = False
        indexer._sharded_dcp = False
        indexer._local_topk = False
        indexer.write_cache = MagicMock()

        hidden_states = torch.randn(num_tokens, head_dim + weights_dim)
        cos = torch.randn(num_tokens, 1, 1, 64)
        sin = torch.randn(num_tokens, 1, 1, 64)
        indexer_metadata = SimpleNamespace(
            pcp_partitioned=False,
            num_actual_tokens=num_tokens,
            kv_gather_block_ids=None,
            cos=cos,
            sin=sin,
            slot_mapping=torch.arange(num_tokens, dtype=torch.int64).view(-1, 1),
            cache_scatter_indices=torch.stack(
                (torch.zeros(num_tokens, dtype=torch.int64), torch.arange(num_tokens)), dim=-1
            ),
            actual_seq_lengths_query=torch.tensor([num_tokens], dtype=torch.int32),
            actual_seq_lengths_key=torch.tensor([num_tokens], dtype=torch.int32),
        )

        k_li, k_li_scale, indexer_weights = indexer.forward_k(hidden_states, cos, sin)

        self.assertIsNone(k_li_scale)
        self.assertTrue(torch.equal(indexer_weights, kw[:, head_dim:]))
        self.assertEqual(wk_weights_proj.call_count, 1)

        # forward runs forward_k internally; when the top-k stage is handed
        # the same hidden states, it reuses the weights tail instead of
        # re-running the wk_weights_proj GEMM.
        wk_weights_proj.reset_mock()
        expected_topk = torch.zeros(num_tokens, 1, 4, dtype=torch.int32)
        mock_devop.return_value = expected_topk
        topk = indexer.forward(
            hidden_states,
            torch.randn(num_tokens, 64),
            hidden_states,
            indexer_metadata,
            compute_topk=True,
        )

        self.assertIs(topk, expected_topk)
        self.assertEqual(wk_weights_proj.call_count, 1)
        self.assertTrue(torch.equal(mock_devop.call_args.args[3], kw[:, head_dim:]))

        # A distinct top-k input must fall back to recomputing the weights:
        # one GEMM inside forward_k plus one for the top-k stage.
        indexer.forward(
            torch.randn(num_tokens, head_dim + weights_dim),
            torch.randn(num_tokens, 64),
            hidden_states,
            indexer_metadata,
            compute_topk=True,
        )
        self.assertEqual(wk_weights_proj.call_count, 3)


class TestAscendSFAMetadataBuilder(TestBase):
    @patch("vllm.distributed.parallel_state._TP", new_callable=lambda: MagicMock(spec=GroupCoordinator))
    def setUp(self, mock_tp):
        mock_tp.world_size = 2
        mock_tp.rank_in_group = MagicMock()
        mock_tp.device_group = MagicMock()

        self.mock_cfg = MagicMock()

        self.mock_cfg.parallel_config = MagicMock()
        self.mock_cfg.parallel_config.tensor_parallel_size = 1
        self.mock_cfg.parallel_config.prefill_context_parallel_size = 1
        self.mock_cfg.parallel_config.decode_context_parallel_size = 1

        self.mock_cfg.compilation_config = MagicMock()
        self.mock_cfg.compilation_config.pass_config = MagicMock()
        self.mock_cfg.compilation_config.pass_config.enable_sp = False

        self.mock_cfg.speculative_config.num_speculative_tokens = 0

        self.mock_cfg.additional_config = {"refresh": True}
        init_ascend_config(self.mock_cfg)

        self.patcher = patch("vllm.config.get_current_vllm_config", return_value=self.mock_cfg)
        self.patcher.start()

        mock_ascend_config = MagicMock()
        mock_ascend_config.enable_shared_expert_dp = False
        self.ascend_config_patcher = patch(
            "vllm_ascend.attention.sfa_v1.get_ascend_config",
            return_value=mock_ascend_config,
        )
        self.ascend_config_patcher.start()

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
        self.patcher.stop()
        self.ascend_config_patcher.stop()
        self.parent_init_patcher.stop()

    @patch_distributed_groups(dcp_size=2, needs_mocks=False)
    def test_ascend_sfa_metadata_builder_default(self):
        kv_cache_spec = MagicMock()
        kv_cache_spec.block_size = 128
        layer_names = ["layer1", "layer2"]
        vllm_config = MagicMock()
        vllm_config.cache_config.block_size = 16
        vllm_config.scheduler_config.max_num_seqs = 16
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.model_config.max_model_len = 1024
        vllm_config.model_config.get_head_size.return_value = 64
        vllm_config.model_config.dtype = torch.float16
        vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        speculative_config = MagicMock()
        speculative_config.num_speculative_tokens = 4
        vllm_config.speculative_config = speculative_config
        device = torch.device("cpu")

        builder = AscendSFAMetadataBuilder(
            kv_cache_spec=kv_cache_spec, layer_names=layer_names, vllm_config=vllm_config, device=device
        )

        assert builder.device == device
        assert builder.vllm_config == vllm_config

    @patch("vllm_ascend.attention.sfa_v1.get_current_vllm_config")
    @patch("vllm_ascend.attention.sfa_v1.get_cos_and_sin_mla")
    @patch_distributed_groups(dcp_size=2, needs_mocks=False)
    def test_ascend_sfa_metadata_builder_build(
        self,
        mock_get_cos_and_sin_mla,
        mock_get_current_vllm_config,
    ):
        cfg = MagicMock()
        cfg.model_config = MagicMock()
        cfg.model_config.hf_text_config = MagicMock()

        mock_get_current_vllm_config.return_value = cfg
        kv_cache_spec = MagicMock()
        kv_cache_spec.block_size = 128
        layer_names = ["layer1", "layer2"]
        vllm_config = MagicMock()
        vllm_config.cache_config.block_size = 16
        vllm_config.scheduler_config.max_num_seqs = 16
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.model_config.max_model_len = 1024
        vllm_config.model_config.get_head_size.return_value = 64
        vllm_config.model_config.dtype = torch.float16
        vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        speculative_config = MagicMock()
        speculative_config.num_speculative_tokens = 4
        vllm_config.speculative_config = speculative_config
        device = torch.device("cpu")

        builder = AscendSFAMetadataBuilder(
            kv_cache_spec=kv_cache_spec, layer_names=layer_names, vllm_config=vllm_config, device=device
        )

        common_attn_metadata = MagicMock(pcp_partitioned=False)
        common_attn_metadata.decode_token_per_req = 1
        common_attn_metadata.max_query_len = 10
        common_attn_metadata.num_reqs = 10
        common_attn_metadata.num_actual_tokens = 100
        common_attn_metadata.query_start_loc = torch.arange(0, 101, 10, dtype=torch.int32)
        common_attn_metadata.query_start_loc_cpu = common_attn_metadata.query_start_loc.cpu()
        common_attn_metadata.slot_mapping = torch.randn(100, 4, 1024)
        common_attn_metadata.seq_lens = torch.full((10,), 10, dtype=torch.int32)
        common_attn_metadata.seq_lens_cpu = common_attn_metadata.seq_lens.cpu()
        common_attn_metadata._seq_lens_cpu = None
        common_attn_metadata.positions = torch.randn(100)
        common_attn_metadata.attn_mask = None
        common_attn_metadata.attn_state = AscendAttentionState.ChunkedPrefill
        common_attn_metadata.block_table_tensor = torch.randn(100, 4)
        common_attn_metadata.cos = None
        common_attn_metadata.sin = None
        common_attn_metadata.num_input_tokens = 100

        mock_get_cos_and_sin_mla.return_value = (torch.randn(100), torch.randn(100))

        metadata = builder.build(
            common_prefix_len=10,
            common_attn_metadata=common_attn_metadata,
        )

        assert isinstance(metadata, AscendSFAMetadata)
        assert metadata.num_actual_tokens == common_attn_metadata.num_actual_tokens
        assert metadata.slot_mapping.shape == (100, 4, 1024)

    @patch("vllm_ascend.attention.sfa_v1.get_current_vllm_config")
    @patch("vllm_ascend.attention.sfa_v1.get_cos_and_sin_mla")
    @patch("vllm.distributed.parallel_state.get_tp_group")
    @patch_distributed_groups(dcp_size=2, needs_mocks=False)
    def test_ascend_sfa_metadata_builder_build_for_graph_capture(
        self, mock_get_tp_group, mock_get_cos_and_sin_mla, mock_get_current_vllm_config
    ):
        cfg = MagicMock()
        cfg.model_config = MagicMock()
        cfg.model_config.hf_text_config = MagicMock()

        mock_get_current_vllm_config.return_value = cfg

        kv_cache_spec = MagicMock()
        kv_cache_spec.block_size = 128
        layer_names = ["layer1", "layer2"]
        vllm_config = MagicMock()
        vllm_config.cache_config.block_size = 16
        vllm_config.scheduler_config.max_num_seqs = 16
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.model_config.max_model_len = 1024
        vllm_config.model_config.get_head_size.return_value = 64
        vllm_config.model_config.dtype = torch.float16
        vllm_config.model_config.hf_text_config.qk_rope_head_dim = 64
        speculative_config = MagicMock()
        speculative_config.num_speculative_tokens = 4
        vllm_config.speculative_config = speculative_config
        device = torch.device("cpu")

        builder = AscendSFAMetadataBuilder(
            kv_cache_spec=kv_cache_spec, layer_names=layer_names, vllm_config=vllm_config, device=device
        )

        common_attn_metadata = MagicMock(pcp_partitioned=False)
        common_attn_metadata.decode_token_per_req = 1
        common_attn_metadata.max_query_len = 10
        common_attn_metadata.num_reqs = 10
        common_attn_metadata.num_actual_tokens = 100
        common_attn_metadata.query_start_loc = torch.arange(0, 101, 10, dtype=torch.int32)
        common_attn_metadata.query_start_loc_cpu = common_attn_metadata.query_start_loc.cpu()
        common_attn_metadata.slot_mapping = torch.randn(100, 4, 1024)
        common_attn_metadata.seq_lens = torch.full((10,), 10, dtype=torch.int32)
        common_attn_metadata.seq_lens_cpu = common_attn_metadata.seq_lens.cpu()
        common_attn_metadata._seq_lens_cpu = None
        common_attn_metadata.positions = torch.randn(100)
        common_attn_metadata.attn_mask = None
        common_attn_metadata.attn_state = AscendAttentionState.ChunkedPrefill
        common_attn_metadata.block_table_tensor = torch.randn(100, 4)
        common_attn_metadata.cos = None
        common_attn_metadata.sin = None
        common_attn_metadata.num_input_tokens = 100

        mock_get_cos_and_sin_mla.return_value = (torch.randn(100), torch.randn(100))

        attn_metadata = builder.build_for_graph_capture(
            common_attn_metadata=common_attn_metadata,
            attn_state=AscendAttentionState.DecodeOnly,
        )

        assert isinstance(attn_metadata, AscendSFAMetadata)
        assert attn_metadata.attn_state == AscendAttentionState.DecodeOnly


@pytest.mark.parametrize("batch_invariant, expected_fused_tokens", [(False, [2]), (True, [2, 65536])])
def test_sfa_q_projection_across_packed_token_limit(batch_invariant, expected_fused_tokens):
    class Projection(SimpleNamespace):
        _absorb_query = AscendSFAImpl._absorb_query

    impl = Projection(
        q_proj=lambda x: (x,),
        local_num_heads=2,
        qk_head_dim=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        W_UK_T=torch.arange(12, dtype=torch.bfloat16).view(2, 2, 3),
    )

    fused_token_counts = []

    def mock_fused_bmm(query, weight, *, perm_x1, perm_x2, perm_y):
        # Emulate the fused op on CPU by applying its input and output permutations.
        fused_token_counts.append(query.shape[0])
        result = torch.bmm(query.permute(perm_x1).float(), weight.permute(perm_x2).float())
        return result.permute(perm_y).to(query.dtype)

    # Keep the same two tokens at the front and pad the batch to the non-BI torch.bmm cutoff.
    request = torch.arange(16, dtype=torch.bfloat16).view(2, 8)
    packed_input = torch.zeros(65536, 8, dtype=request.dtype)
    packed_input[:2] = request
    with (
        patch("vllm_ascend.attention.sfa_v1.envs_vllm.VLLM_BATCH_INVARIANT", batch_invariant),
        patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_transpose_batchmatmul", mock_fused_bmm, create=True),
    ):
        solo, _ = AscendSFAImpl._q_proj_and_k_up_proj(impl, request)
        packed, _ = AscendSFAImpl._q_proj_and_k_up_proj(impl, packed_input)
        empty, _ = AscendSFAImpl._q_proj_and_k_up_proj(impl, request[:0])

    assert torch.equal(packed[:2], solo)
    assert empty.shape == (0, 2, 3)
    # The CPU mock and fallback can give identical values, so check which calls reached the fused op.
    assert fused_token_counts == expected_fused_tokens


class TestAscendSFAImpl(TestBase):
    @patch("vllm.distributed.parallel_state._TP", new_callable=lambda: MagicMock(spec=GroupCoordinator))
    @patch("vllm_ascend.attention.sfa_v1.get_current_vllm_config")
    @patch("vllm_ascend.attention.sfa_v1.enable_sp")
    @patch("vllm_ascend.attention.sfa_v1.get_ascend_config")
    def setUp(
        self,
        mock_get_ascend_config,
        mock_enable_sp,
        mock_get_current_vllm_config,
        mock_tp,
    ):
        mock_tp.world_size = 1
        mock_tp.device_group = MagicMock()

        mock_enable_sp.return_value = False

        # Default ascend config (non-C8)
        mock_ascend_config = MagicMock()
        mock_ascend_config.enable_sparse_sfa_c8 = False
        mock_ascend_config.enable_sparse_sfa_fp4 = False
        mock_ascend_config.enable_sparse_sfa_turboquant = False
        mock_ascend_config.enable_sparse_li_c8 = False
        mock_ascend_config.enable_shared_expert_dp = False
        mock_ascend_config.is_sparse_li_c8_layer.return_value = False
        mock_ascend_config.is_sparse_li_c4_layer.return_value = False
        mock_ascend_config.rl_config.enabled = False
        mock_get_ascend_config.return_value = mock_ascend_config
        self.mock_ascend_config = mock_ascend_config

        vllm_config = MagicMock()
        vllm_config.model_config.dtype = torch.float16
        vllm_config.model_config.hf_config = MagicMock()
        vllm_config.model_config.hf_text_config = None
        vllm_config.kv_transfer_config = None
        # Pin both live-weight-update switches off: a bare MagicMock attribute
        # is truthy and would silently enable the RL keep-alive paths.
        vllm_config.weight_transfer_config = None
        vllm_config.speculative_config = MagicMock()
        vllm_config.speculative_config.num_speculative_tokens = 0
        vllm_config.parallel_config = MagicMock()
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.additional_config = {"refresh": True}
        vllm_config.scheduler_config.max_num_batched_tokens = 4096
        mock_get_current_vllm_config.return_value = vllm_config

        init_ascend_config(vllm_config)

        num_heads = 256
        head_size = 1024
        kv_lora_rank = 128
        qk_nope_head_dim = 64
        v_head_dim = 128

        kv_a_layernorm = MagicMock()
        kv_a_layernorm.weight = torch.randn(96)
        kv_a_layernorm.variance_epsilon = 1e-6

        q_a_layernorm = MagicMock()
        q_a_layernorm.weight = torch.randn(96)

        kwargs = {
            "kv_lora_rank": kv_lora_rank,
            "qk_nope_head_dim": qk_nope_head_dim,
            "qk_rope_head_dim": 32,
            "qk_head_dim": 96,
            "v_head_dim": v_head_dim,
            "q_lora_rank": 64,
            "q_proj": MagicMock(),
            "q_b_proj": MagicMock(),
            "kv_b_proj": MagicMock(),
            "o_proj": MagicMock(),
            "kv_a_proj_with_mqa": MagicMock(),
            "fused_qkv_a_proj": MagicMock(),
            "kv_a_layernorm": kv_a_layernorm,
            "q_a_layernorm": q_a_layernorm,
            "rotary_emb": MagicMock(),
            "indexer": None,
            "skip_topk": True,
            "topk_indices_buffer": torch.zeros(4096, dtype=torch.int64),
            "layer_name": "model.layers.0",
        }

        self.impl_kwargs = dict(
            num_heads=num_heads,
            head_size=head_size,
            scale=0.1,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            **kwargs,
        )
        self.impl = AscendSFAImpl(**self.impl_kwargs)

    @patch("vllm_ascend.attention.sfa_v1.get_tensor_model_parallel_world_size", return_value=1)
    def test_fp4_init_validates_rope_and_custom_ops(self, _tp_size):
        writer, reader = "npu_kv_fp4_352_quant_scatter_vllm", "npu_kv_quant_sparse_flash_attention_vllm"
        ops = {writer: MagicMock(), reader: MagicMock()}
        nope_args = self.impl_kwargs | dict(kv_lora_rank=512, qk_rope_head_dim=0, kv_cache_dtype="fp4", rotary_emb=None)
        rope_args = nope_args | dict(qk_rope_head_dim=64, rotary_emb=SimpleNamespace(is_neox_style=False))
        with (
            patch("vllm_ascend.attention.sfa_v1.get_ascend_config", return_value=self.mock_ascend_config),
            patch("vllm_ascend.attention.sfa_v1.get_current_vllm_config", return_value=self.impl.vllm_config),
            patch.object(self.impl.vllm_config.cache_config, "cache_dtype", "fp4"),
            patch("vllm_ascend.attention.sfa_v1.DeviceOperator", A5DeviceAdaptor),
            patch("vllm_ascend.utils.enable_custom_op") as enabled,
        ):
            for overrides, error in (
                (dict(rotary_emb=SimpleNamespace(is_neox_style=True)), "interleaved RoPE"),
                (dict(rotary_emb=SimpleNamespace(is_neox_style=False, mrope_section=[16, 16])), "interleaved RoPE"),
                (dict(rotary_emb=None), "external RoPE"),
                (dict(kv_sharing_target_layer_name="model.layers.0.attn"), "KV sharing"),
                (dict(kv_sharing_target_layer_name="owner", kv_a_layernorm=None, rotary_emb=None), "KV sharing"),
                (dict(kv_a_layernorm=None), "kv_a_layernorm"),
            ):
                with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, error):
                    AscendSFAImpl(**(rope_args | overrides))
            enabled.return_value = False
            with (
                patch.object(torch.ops, "_C_ascend", SimpleNamespace(**ops)),
                self.assertRaisesRegex(RuntimeError, "fp4 requires.*custom ops"),
            ):
                AscendSFAImpl(**nope_args)
            enabled.return_value = True
            for missing in (writer, reader):
                with (
                    self.subTest(missing=missing),
                    patch.object(
                        torch.ops, "_C_ascend", SimpleNamespace(**{k: v for k, v in ops.items() if k != missing})
                    ),
                    self.assertRaisesRegex(RuntimeError, missing),
                ):
                    AscendSFAImpl(**nope_args)
            with patch.object(torch.ops, "_C_ascend", SimpleNamespace(**ops)):
                for args, width in ((nope_args, 288), (rope_args, 352)):
                    with self.subTest(width=width):
                        impl = AscendSFAImpl(**args)
                        self.assertEqual(impl.sfa_qsfa_packed_kv_head_dim, width)
                        self.assertEqual(impl.sfa_qsfa_tile_size, 16)
                with (
                    patch("vllm_ascend.attention.sfa_v1.DeviceOperator", BaseDeviceAdaptor),
                    self.assertRaisesRegex(NotImplementedError, "FP4"),
                ):
                    AscendSFAImpl(**nope_args)

    def test_fp4_store_dispatches_active_rows_to_device(self):
        self.impl.enable_sparse_sfa_fp4 = True
        latent = torch.empty(2, 512, dtype=torch.bfloat16)
        slots = torch.tensor([135, 0, 11, 0, -1, 0], dtype=torch.int32)[::2]
        for rope_dim in (0, 64):
            self.impl.qk_rope_head_dim = rope_dim
            rope = torch.empty(2, rope_dim, dtype=torch.bfloat16)
            cache = torch.empty(2, 128, 1, 288 + rope_dim, dtype=torch.uint8)
            writer = MagicMock()
            with (
                self.subTest(rope_dim=rope_dim),
                patch.object(torch.ops, "_C_ascend", SimpleNamespace(npu_kv_fp4_352_quant_scatter_vllm=writer)),
                patch("vllm_ascend.attention.sfa_v1.DeviceOperator", A5DeviceAdaptor),
            ):
                self.impl._store_packed_kv_cache(rope[:0], latent[:0], None, (cache,), slots, None)
                writer.assert_not_called()
                self.impl._store_packed_kv_cache(rope, latent, None, (cache,), slots, None)
                writer.assert_called_once()
                dst, k_nope, k_pe, active_slots = writer.call_args.args
                self.assertIs(dst, cache)
                self.assertIs(k_nope, latent)
                self.assertIs(k_pe, rope if rope_dim else None)
                self.assertTrue(active_slots.is_contiguous())
                torch.testing.assert_close(active_slots, torch.tensor([135, 11], dtype=torch.int32))
                with (
                    patch("vllm_ascend.attention.sfa_v1.DeviceOperator", BaseDeviceAdaptor),
                    self.assertRaisesRegex(NotImplementedError, "FP4"),
                ):
                    self.impl._store_packed_kv_cache(rope, latent, None, (cache,), slots, None)

    def test_fp4_prolog_accepts_a_bias_placeholder_after_weight_loading(self):
        impl = self.impl
        impl.enable_sparse_sfa_fp4 = True
        impl.qk_rope_head_dim = 64
        impl.qk_nope_head_dim = 192
        impl.q_lora_rank = 2048
        impl.q_proj._chunk_size = 0
        impl.kv_a_layernorm = SimpleNamespace(bias=torch.zeros(512), bias_loaded=False)
        quant = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
        with patch.object(impl, "_get_layer_quant_method", return_value=quant):
            self.assertIsNone(impl._fused_preprocess_type())
            impl.kv_a_layernorm._fp4_kv_gamma = torch.ones(512)
            self.assertIs(impl._fused_preprocess_type(), PreprocessType.PROLOG_V3)
            parallel = impl.vllm_config.parallel_config
            for owner, field, value in (
                (impl, "qk_rope_head_dim", 0),
                (impl, "use_rope", False),
                (impl, "qk_nope_head_dim", 64),
                (impl, "q_lora_rank", 512),
                (impl, "kv_a_layernorm", None),
                (parallel, "prefill_context_parallel_size", 2),
                (parallel, "decode_context_parallel_size", 2),
            ):
                with self.subTest(field=field), patch.object(owner, field, value):
                    self.assertIsNone(impl._fused_preprocess_type())
            with patch.object(
                impl, "_get_layer_quant_method", return_value=object.__new__(AscendW8A8DynamicLinearMethod)
            ):
                self.assertIsNone(impl._fused_preprocess_type())
            impl.kv_a_layernorm.bias_loaded = True
            self.assertIsNone(impl._fused_preprocess_type())
            impl.kv_a_layernorm.bias_loaded = False
            impl.rl_weight_update_enabled = True
            self.assertIsNone(impl._fused_preprocess_type())

    def test_rebind_only_wrapped_projections(self):
        original_query = self.impl_kwargs["q_b_proj"]
        self.assertIs(vars(self.impl)["q_proj"], original_query)
        wrapper = torch.nn.Identity()
        rebind_mla_projections(self.impl, {id(original_query): wrapper})
        self.assertIs(self.impl.q_proj, wrapper)
        self.assertIs(self.impl.o_proj, self.impl_kwargs["o_proj"])

    def test_custom_qsfa_dispatch_for_a3_glm_int8(self):
        config = self.impl.vllm_config
        impl_kwargs = dict(self.impl_kwargs, kv_lora_rank=512, qk_rope_head_dim=64, qk_head_dim=128)
        q_nope = torch.zeros(3, 4, 512, dtype=torch.bfloat16)
        q_rope = torch.zeros(3, 4, 64, dtype=torch.bfloat16)
        indices = torch.zeros(3, 1, 1, dtype=torch.int32)
        lengths = torch.tensor([3], dtype=torch.int32)
        metadata = SimpleNamespace(block_table=torch.zeros(1, 1, dtype=torch.int32))
        output = torch.zeros_like(q_nope)
        cases = (
            (AscendDeviceType.A3, "glm_moe_dsa", "int8", True, True),
            (AscendDeviceType.A3, "glm_moe_dsa", "int8", False, False),
            (AscendDeviceType.A2, "glm_moe_dsa", "int8", True, False),
            (AscendDeviceType.A5, "glm_moe_dsa", "int8", True, False),
            (AscendDeviceType.A5, "glm_moe_dsa", "fp8", True, False),
            (AscendDeviceType.A3, "deepseek_v32", "int8", True, False),
        )
        with patch.multiple(
            "vllm_ascend.attention.sfa_v1",
            get_current_vllm_config=MagicMock(return_value=config),
            get_ascend_config=MagicMock(return_value=self.mock_ascend_config),
            get_tensor_model_parallel_world_size=MagicMock(return_value=1),
            enable_sp=MagicMock(return_value=False),
        ):
            for device, model, dtype, enabled, use_custom in cases:
                config.model_config.hf_text_config = SimpleNamespace(model_type=model)
                config.cache_config.cache_dtype = dtype
                custom = MagicMock(return_value=(output, None, None))
                ops = SimpleNamespace(npu_kv_quant_sparse_flash_attention_vllm=custom)
                with (
                    self.subTest(device=device, model=model, dtype=dtype, enabled=enabled),
                    patch(
                        "vllm_ascend.attention.sfa_v1.get_current_hardware_profile",
                        return_value=get_hardware_profile(device),
                    ),
                    patch("vllm_ascend.attention.sfa_v1.enable_custom_op", return_value=enabled),
                    patch.object(torch.ops, "_C_ascend", ops),
                    patch(
                        "vllm_ascend.device.device_op.torch_npu.npu_kv_quant_sparse_flash_attention",
                        create=True,
                        return_value=output,
                    ) as builtin,
                ):
                    impl = AscendSFAImpl(**dict(impl_kwargs, kv_cache_dtype=dtype))
                    kv_dtype = torch.int8 if dtype == "int8" else torch.float8_e4m3fn
                    kv = torch.empty(4, 128, 1, impl.sfa_qsfa_packed_kv_head_dim, dtype=kv_dtype)
                    result = DeviceOperator.execute_sparse_flash_attention_process(
                        impl, q_nope, q_rope, (kv,), indices, metadata, lengths, lengths
                    )
                    self.assertIs(result, output)
                    self.assertEqual(custom.call_count, int(use_custom))
                    self.assertEqual(builtin.call_count, int(not use_custom))
                    if use_custom:
                        self.assertFalse(custom.call_args.kwargs["return_softmax_lse"])

    def test_kvpp_waits_before_native_and_fused_cache_access(self):
        from vllm_ascend.attention import sfa_v1

        hidden = torch.zeros(2, 4)
        metadata = SimpleNamespace(
            pcp_partitioned=False,
            cos=None,
            sin=None,
            slot_mapping=torch.arange(2),
            num_input_tokens=2,
            num_actual_tokens=2,
            num_decode_tokens=2,
            attn_state=AscendAttentionState.DecodeOnly,
            cum_query_lens=[1, 2],
            seq_lens=[1, 2],
        )
        cases = (
            (PreprocessType.NATIVE, True, False),
            (PreprocessType.NATIVE, False, False),
            (PreprocessType.PROLOG_V3, True, False),
            # MTP skip_topk layers keep a runtime indexer cache, so their k
            # path and cache write must still follow the KVPP wait.
            (PreprocessType.NATIVE, True, True),
        )
        events: list[object] = []

        def record_event(name, result):
            events.append(name)
            return result

        width = self.impl.q_lora_rank + self.impl.kv_lora_rank + self.impl.qk_rope_head_dim
        for preprocess_type, has_indexer, is_mtp in cases:
            with self.subTest(preprocess_type=preprocess_type, has_indexer=has_indexer, is_mtp=is_mtp):
                events.clear()
                self.impl.preprocess_type = preprocess_type
                self.impl.has_indexer = has_indexer
                self.impl._is_mtp_layer = is_mtp
                self.impl._get_indexer_attn_metadata = lambda: metadata if self.impl.has_indexer else None
                self.impl.skip_topk = True
                self.impl.vllm_config.parallel_config.prefill_context_parallel_size = 1
                self.impl._compose_sfa_kv_cache = lambda cache: cache
                self.impl._get_sfa_kv_slot_mapping = lambda _: metadata.slot_mapping
                self.impl.fused_qkv_a_proj = lambda _: record_event("projection", (torch.zeros(2, width),))
                self.impl.q_a_layernorm = torch.nn.Identity()
                self.impl.indexer = lambda *_args, **_kwargs: record_event(
                    "indexer_cache", torch.zeros(2, 1, dtype=torch.int64)
                )
                self.impl.layerwise_kv_cache_hook = SimpleNamespace(
                    wait_for_layer=lambda name: events.append(("wait", name))
                )
                self.impl.exec_kv = lambda *_args: record_event("cache", (hidden, hidden))
                self.impl._q_proj_and_k_up_proj = lambda _: (hidden, hidden)
                self.impl.rope_single = lambda x, *_args: x
                self.impl._on_query_ready = lambda *_args: record_event("query_gather", None)
                self.impl._sfa_preprocess_prolog_v3 = lambda **_kwargs: record_event(
                    "cache", (hidden, hidden, hidden, hidden)
                )
                self.impl._get_indexcache_topk_indices = lambda _: torch.zeros(2, 1, dtype=torch.int64)
                self.impl._execute_sparse_flash_attention_process = lambda *_args: torch.ones(2, 4)
                self.impl._v_up_proj = lambda x: x
                self.impl._finalize_o_proj = lambda x, output: output.copy_(x)
                output = torch.empty_like(hidden)
                with (
                    patch.object(sfa_v1, "wait_for_kv_layer_from_connector"),
                    patch.object(sfa_v1, "attention_transfer_window"),
                    patch.object(sfa_v1, "maybe_save_kv_layer_to_connector"),
                ):
                    self.assertIs(self.impl.forward("layer", hidden, (hidden,), metadata, output), output)
                    self.assertTrue(torch.all(output == 1))
                    expected: list[object] = ["projection"] if preprocess_type == PreprocessType.NATIVE else []
                    expected.extend([("wait", "layer"), "cache", "query_gather"])
                    # Static shared-index layers own no runtime indexer cache;
                    # only MTP skip_topk layers still write one.
                    if self.impl.runtime_has_indexer:
                        expected.append("indexer_cache")
                    self.assertEqual(events, expected)
                    events.clear()
                    self.impl.forward("layer", hidden, (), None, output)
                self.assertEqual(events, [])
                self.assertEqual(torch.count_nonzero(output).item(), 0)

    def _setup_kv_b_proj(self):
        """Set up kv_b_proj with real weight tensor for process_weights_after_loading."""
        shape_0 = self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim)
        shape_1 = self.impl.kv_lora_rank
        layer = MagicMock(spec=LinearBase)
        layer.input_size_per_partition = 10
        quant_method = MagicMock(spec=UnquantizedLinearMethod)
        layer.quant_method = quant_method
        layer.weight = torch.randn(shape_0, shape_1, dtype=torch.bfloat16)
        self.impl.kv_b_proj = layer
        return layer

    # ============ process_weights_after_loading ============

    @patch("vllm_ascend.attention.sfa_v1.maybe_trans_nz")
    @patch("vllm_ascend.attention.sfa_v1.dispose_layer")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading(self, mock_format_cast, mock_dispose, mock_maybe_trans_nz):
        """Basic weight reshape without MLAPO."""
        layer = self._setup_kv_b_proj()
        mock_format_cast.return_value = layer.weight
        mock_maybe_trans_nz.side_effect = lambda x: x

        self.impl.process_weights_after_loading(torch.bfloat16)

        self.assertEqual(self.impl.W_UK_T.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UK_T.shape[1], self.impl.qk_nope_head_dim)
        self.assertEqual(self.impl.W_UK_T.shape[2], self.impl.kv_lora_rank)

        self.assertEqual(self.impl.W_UV.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UV.shape[1], self.impl.kv_lora_rank)
        self.assertEqual(self.impl.W_UV.shape[2], self.impl.v_head_dim)

        mock_dispose.assert_called_once()
        mock_maybe_trans_nz.assert_called_once()

    @patch("vllm_ascend.attention.sfa_v1.maybe_trans_nz")
    @patch("vllm_ascend.attention.sfa_v1.dispose_layer")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_keeps_runtime_weight_address(
        self, mock_format_cast, mock_dispose, mock_maybe_trans_nz
    ):
        """RL reload preserves the source and derived weight addresses.

        RL keeps ``kv_b_proj`` loadable. In graph + RL the derived tensor
        addresses are captured, so reloading must refresh them in place.
        """
        layer = self._setup_kv_b_proj()
        mock_format_cast.return_value = layer.weight
        mock_maybe_trans_nz.side_effect = lambda x: x
        self.impl.rl_weight_update_enabled = True

        self.impl.process_weights_after_loading(torch.bfloat16)

        mock_dispose.assert_not_called()
        self.assertEqual(self.impl.W_UK_T.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UK_T.shape[2], self.impl.kv_lora_rank)
        self.assertEqual(self.impl.W_UV.shape[0], self.impl.num_heads)
        self.assertEqual(self.impl.W_UV.shape[2], self.impl.v_head_dim)
        w_uv_ptr = self.impl.W_UV.data_ptr()
        w_uk_t_ptr = self.impl.W_UK_T.data_ptr()
        old_w_uv = self.impl.W_UV.clone()

        # A weight update replaces the raw kv_b_proj weight; the derived
        # tensors must follow it while staying at the same address.
        kv_b_proj_shape = (
            self.impl.num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim),
            self.impl.kv_lora_rank,
        )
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

    @patch("vllm_ascend.attention.sfa_v1.maybe_trans_nz")
    @patch("vllm_ascend.attention.sfa_v1.dispose_layer")
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_rebinds_incompatible_value(
        self, mock_format_cast, mock_dispose, mock_maybe_trans_nz
    ):
        """An incompatible reload must rebind instead of raising from ``copy_``.

        Main copies a smaller value into the parameter's existing storage, so
        the new shape must be accepted.
        """
        layer = self._setup_kv_b_proj()
        mock_format_cast.return_value = layer.weight
        mock_maybe_trans_nz.side_effect = lambda x: x

        self.impl.process_weights_after_loading(torch.bfloat16)
        w_uv_ptr = self.impl.W_UV.data_ptr()

        # Narrow the layer: the re-derived split is still a valid value, but it
        # no longer fits the buffer that is already stored.
        self.impl.local_num_heads //= 2
        layer.weight = torch.randn(
            self.impl.local_num_heads * (self.impl.qk_nope_head_dim + self.impl.v_head_dim),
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
            (self.impl.local_num_heads, self.impl.kv_lora_rank, self.impl.v_head_dim),
        )
        self.assertEqual(
            self.impl.W_UK_T.shape,
            (self.impl.local_num_heads, self.impl.qk_nope_head_dim, self.impl.kv_lora_rank),
        )

    # ============ _process_weights_for_fused_prolog_v3 ============

    def _run_prolog_v3_weight_test(self, qt, has_scales):
        mock_format_cast = patch("torch_npu.npu_format_cast", return_value=torch.randn(128, 128))
        mock_format_cast.start()
        self.addCleanup(mock_format_cast.stop)

        self.impl._quant_type = qt
        self.impl.fused_qkv_a_proj = MagicMock()
        self.impl.fused_qkv_a_proj.weight.data = torch.randn(128, 96, 64)

        if qt is None:
            self.impl.q_proj = SimpleNamespace(weight=SimpleNamespace(data=torch.randn(128, 96)))
        else:
            self.impl.fused_qkv_a_proj.weight_scale = torch.randn(64, 128, 128)
            self.impl.q_proj = MagicMock()
            self.impl.q_proj.weight.data = torch.randn(128, 128)
            self.impl.q_proj.weight_scale.data = torch.randn(128, 128, 128)

        self.impl.q_lora_rank = 32
        self.impl._process_weights_for_fused_prolog_v3()

        self.assertTrue(hasattr(self.impl, "weight_dq"))
        self.assertTrue(hasattr(self.impl, "weight_uq_qr"))
        self.assertTrue(hasattr(self.impl, "weight_dkv_kr"))
        self.assertEqual(hasattr(self.impl, "weight_dq_scale"), has_scales)

    def test_process_weights_for_fused_prolog_v3_mxfp(self):
        self._run_prolog_v3_weight_test(AscendW8A8MXFP8DynamicLinearMethod, True)

    def test_prolog_v3_binding_follows_rope_mode(self):
        cann = MagicMock()
        self.impl.is_kimi_k31 = True
        with (
            patch.dict(sys.modules, {"cann_ops_transformer": cann}),
            patch("torch_npu.npu_mla_prolog_v3", create=True) as standard,
        ):
            for use_rope in (False, True):
                with self.subTest(use_rope=use_rope):
                    self.impl.use_rope = use_rope
                    self._run_prolog_v3_weight_test(AscendW8A8MXFP8DynamicLinearMethod, True)
                    expected = standard if use_rope else cann.mla_prolog
                    self.assertIs(self.impl._prolog_v3_op, expected)

    def test_prolog_v3_with_rope_does_not_require_cann_extension(self):
        self.impl.use_rope = True
        with (
            patch.dict(sys.modules, {"cann_ops_transformer": None}),
            patch("torch_npu.npu_mla_prolog_v3", create=True) as standard,
        ):
            for is_kimi_k31 in (False, True):
                with self.subTest(is_kimi_k31=is_kimi_k31):
                    self.impl.is_kimi_k31 = is_kimi_k31
                    self._run_prolog_v3_weight_test(AscendW8A8MXFP8DynamicLinearMethod, True)
                    self.assertIs(self.impl._prolog_v3_op, standard)

    def test_process_weights_for_fused_prolog_v3_unquantized(self):
        self._run_prolog_v3_weight_test(None, False)

    def _run_prolog_v3_kv_consumer_dispose_test(self, rl_weight_update_enabled: bool):
        """Exercise the kv-consumer dispose branch of the PROLOG_V3 path."""
        mock_format_cast = patch("torch_npu.npu_format_cast", return_value=torch.randn(128, 128))
        mock_format_cast.start()
        self.addCleanup(mock_format_cast.stop)
        mock_empty_cache = patch("torch.npu.empty_cache")
        mock_empty_cache.start()
        self.addCleanup(mock_empty_cache.stop)

        self.impl._quant_type = None
        self.impl.fused_qkv_a_proj = MagicMock()
        self.impl.fused_qkv_a_proj.weight.data = torch.randn(128, 96, 64)
        self.impl.q_proj = SimpleNamespace(weight=SimpleNamespace(data=torch.randn(128, 96)))
        self.impl.q_lora_rank = 32
        self.impl.is_kv_consumer = True
        self.impl.rl_weight_update_enabled = rl_weight_update_enabled

        with patch("vllm_ascend.attention.sfa_v1.dispose_layer") as mock_dispose:
            self.impl._process_weights_for_fused_prolog_v3()
        return mock_dispose

    def test_prolog_v3_disposes_sources_without_rl(self):
        mock_dispose = self._run_prolog_v3_kv_consumer_dispose_test(rl_weight_update_enabled=False)

        self.assertEqual(mock_dispose.call_count, 2)

    def test_prolog_v3_keeps_sources_for_rl(self):
        mock_dispose = self._run_prolog_v3_kv_consumer_dispose_test(rl_weight_update_enabled=True)

        mock_dispose.assert_not_called()
        self.assertTrue(hasattr(self.impl, "weight_dq"))
        self.assertTrue(hasattr(self.impl, "weight_dkv_kr"))
        self.assertTrue(hasattr(self.impl, "weight_uq_qr"))

    @patch("vllm_ascend.attention.sfa_v1.dispose_layer")
    def test_process_weights_prolog_v3_keeps_weights_non_pd(self, mock_dispose):
        """Non-PD workers keep the original qkv_a/q_b weights: the NATIVE
        fallback path still consumes them."""
        self.impl.is_kv_consumer = False
        self._run_prolog_v3_weight_test(AscendW8A8MXFP8DynamicLinearMethod, True)

        mock_dispose.assert_not_called()

    # ============ exec_kv: sparse C8 uses custom_kv_rmsnorm_rope ============

    @patch("vllm_ascend.attention.sfa_v1.custom_kv_rmsnorm_rope")
    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_kv_rmsnorm_rope_cache", create=True)
    def test_exec_kv_sparse_c8_uses_custom(
        self,
        mock_npu_kv_rmsnorm_rope_cache,
        mock_custom_kv_rmsnorm_rope,
    ):
        """exec_kv with enable_sparse_sfa_c8 delegates to custom_kv_rmsnorm_rope."""
        self.impl.enable_sparse_sfa_c8 = True
        self.impl.enable_sparse_sfa_turboquant = False
        self.impl.c8_cache_dtype = torch.int8
        self.impl.kv_a_layernorm = MagicMock()
        self.impl.kv_a_layernorm.weight = torch.ones(self.impl.kv_lora_rank)
        self.impl.kv_a_layernorm.variance_epsilon = 1e-5

        num_tokens = 2
        N = self.impl.num_kv_heads
        kv_lora_rank = self.impl.kv_lora_rank
        qk_rope_head_dim = self.impl.qk_rope_head_dim

        kv_no_split = torch.randn(num_tokens, N * (kv_lora_rank + qk_rope_head_dim))
        cos = torch.randn(num_tokens, qk_rope_head_dim)
        sin = torch.randn(num_tokens, qk_rope_head_dim)

        kv_cache = (torch.zeros(128, 72), torch.zeros(128, 128))
        slots = torch.arange(4).view(-1, 1)

        fake_result = (
            torch.randn(2, 8, 1, 16),
            torch.randn(16, 1, 4),
            torch.randn(16, 4),
        )
        mock_custom_kv_rmsnorm_rope.return_value = fake_result

        result = self.impl.exec_kv(kv_no_split, cos, sin, kv_cache, slots, MagicMock(pcp_partitioned=False))
        self.assertIs(result, fake_result)
        mock_custom_kv_rmsnorm_rope.assert_called_once()
        mock_npu_kv_rmsnorm_rope_cache.assert_not_called()

    # ============ _resolve_preprocess_type: routing logic ============

    def _set_quant(self, qt):
        """Make _resolve_preprocess_type see *qt* as the layer quant type."""
        self.impl.fused_qkv_a_proj = torch.nn.Identity()
        # Production code derives the type from the scheme *instance*; build one
        # without running __init__ (MXFP8 __init__ needs NPU/vllm config).
        quant_method = qt.__new__(qt) if qt is not None else None
        self.impl.fused_qkv_a_proj.quant_method = SimpleNamespace(quant_method=quant_method)
        # setUp's @patch stops at setUp exit; re-patch so the routing decision
        # sees self.mock_ascend_config at call time.
        patcher_cfg = patch("vllm_ascend.attention.sfa_v1.get_ascend_config", return_value=self.mock_ascend_config)
        patcher_cfg.start()
        self.addCleanup(patcher_cfg.stop)
        self.impl.q_proj = torch.nn.Identity()
        self.impl.q_proj._chunk_size = 0
        self.impl.o_proj = torch.nn.Identity()
        self.impl.kv_a_proj_with_mqa = None
        # Path resolution tests: mock weight processing so only the routing
        # decision is exercised, not tensor operations.
        patcher = patch.object(self.impl, "_process_weights_for_fused_prolog_v3")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_resolve_preprocess_type_routes_each_configuration(self):
        """Every routing input of _resolve_preprocess_type, one case per
        behavior the production routing distinguishes."""
        quantized = AscendW8A8DynamicLinearMethod
        mxfp = AscendW8A8MXFP8DynamicLinearMethod
        cases: list[tuple[str, object, dict[str, object], PreprocessType]] = [
            # (id, quant, flag overrides, expected path)
            ("w8a8dynamic-c8-pd-consumer", quantized, dict(is_kv_consumer=True, c8=True), PreprocessType.PROLOG_V3),
            ("mxfp-c8-pd-consumer", mxfp, dict(is_kv_consumer=True, c8=True), PreprocessType.PROLOG_V3),
            # Unquantized + C8 is blocked by _get_prolog_v3_unsupported_reasons,
            # so the path must fall back to NATIVE.
            ("unquantized-c8-pd-consumer", None, dict(is_kv_consumer=True, c8=True), PreprocessType.NATIVE),
            ("non-pd-w8a8dynamic-c8", quantized, dict(is_kv_consumer=False, c8=True), PreprocessType.PROLOG_V3),
            # The C8 switches only select the KV cache layout and are
            # orthogonal to the fused path.
            (
                "non-pd-w8a8dynamic-without-c8",
                quantized,
                dict(is_kv_consumer=False, c8=False),
                PreprocessType.PROLOG_V3,
            ),
            ("non-pd-mxfp", mxfp, dict(is_kv_consumer=False), PreprocessType.PROLOG_V3),
            # The unquantized weight preparation transposes
            # fused_qkv_a_proj.weight in place, which the NATIVE fallback
            # still consumes.
            ("non-pd-unquantized", None, dict(is_kv_consumer=False), PreprocessType.NATIVE),
            # KV producers (P-node) take the fused path too when quantized.
            (
                "kv-producer-quantized",
                quantized,
                dict(is_kv_producer=True, is_kv_consumer=False, c8=True),
                PreprocessType.PROLOG_V3,
            ),
            ("kv-producer-unquantized", None, dict(is_kv_producer=True, is_kv_consumer=False), PreprocessType.NATIVE),
            # Quantized PROLOG_V3 requires a quantized indexer wq_b projection.
            (
                "quantized-prolog-unquantized-indexer",
                quantized,
                dict(indexer=SimpleNamespace(wq_b=SimpleNamespace()), c8=True),
                PreprocessType.NATIVE,
            ),
            (
                "quantized-prolog-missing-indexer-projection",
                quantized,
                dict(indexer=SimpleNamespace(), c8=True),
                PreprocessType.NATIVE,
            ),
            (
                "quantized-prolog-quantized-indexer",
                quantized,
                dict(indexer=SimpleNamespace(wq_b=SimpleNamespace(weight_scale=torch.ones(1))), c8=True),
                PreprocessType.PROLOG_V3,
            ),
            (
                "unquantized-prolog-unquantized-indexer",
                None,
                dict(is_kv_consumer=True, indexer=SimpleNamespace(wq_b=SimpleNamespace()), c8=False),
                PreprocessType.NATIVE,
            ),
            # Skipping the indexer pre-process forces the native query path.
            (
                "skipped-unquantized-indexer",
                quantized,
                dict(indexer=SimpleNamespace(wq_b=SimpleNamespace()), skip_indexer=True),
                PreprocessType.NATIVE,
            ),
        ]
        for name, quant, overrides, expected in cases:
            with self.subTest(case=name):
                self._set_quant(quant)
                self.impl.is_kv_consumer = True
                self.impl.is_kv_producer = False
                self.impl.has_indexer = True
                self.impl.skip_indexer_pre_process = False
                self.impl.enable_sparse_sfa_c8 = False
                self.impl.enable_sparse_sfa_turboquant = False
                self.impl.indexer = SimpleNamespace(wq_b=SimpleNamespace(weight_scale=torch.ones(1)))
                if "is_kv_consumer" in overrides:
                    self.impl.is_kv_consumer = overrides["is_kv_consumer"]
                if "is_kv_producer" in overrides:
                    self.impl.is_kv_producer = overrides["is_kv_producer"]
                if "c8" in overrides:
                    self.impl.enable_sparse_sfa_c8 = overrides["c8"]
                if "indexer" in overrides:
                    self.impl.indexer = overrides["indexer"]
                if "skip_indexer" in overrides:
                    self.impl.skip_indexer_pre_process = True
                projections = (self.impl.fused_qkv_a_proj, self.impl.q_proj)
                o_proj = self.impl.o_proj
                for projection in projections:
                    projection._fused_preprocess_lora_unsupported = "previous fused path"
                self.assertEqual(self.impl._resolve_preprocess_type(torch.bfloat16), expected)
                reason = "SFA PROLOG_V3" if expected == PreprocessType.PROLOG_V3 else None
                for projection in projections:
                    self.assertEqual(getattr(projection, "_fused_preprocess_lora_unsupported", None), reason)
                self.assertIs(self.impl.q_proj, projections[1])
                self.assertIs(self.impl.o_proj, o_proj)
                self.assertFalse(hasattr(o_proj, "_fused_preprocess_lora_unsupported"))

    def test_quantized_indexer_lora_guard_clears_on_native_fallback(self):
        self._set_quant(AscendW8A8DynamicLinearMethod)
        wq_b = torch.nn.Identity()
        wq_b.prefix = "attn.indexer.wq_b"
        wq_b.weight_scale = torch.ones(1)
        self.impl.indexer = SimpleNamespace(wq_b=wq_b)
        self.impl.has_indexer = True
        self.impl.enable_sparse_sfa_turboquant = False

        self.assertEqual(self.impl._resolve_preprocess_type(torch.bfloat16), PreprocessType.PROLOG_V3)
        with self.assertRaisesRegex(ValueError, r"LoRA on attn\.indexer\.wq_b.*SFA PROLOG_V3"):
            AscendLoRAValidation.can_replace_layer(wq_b, MagicMock(), [])

        self.impl.enable_sparse_sfa_turboquant = True
        self.assertEqual(self.impl._resolve_preprocess_type(torch.bfloat16), PreprocessType.NATIVE)
        self.assertFalse(hasattr(wq_b, "_fused_preprocess_lora_unsupported"))

    def test_resolve_path_static_w8a8_goes_native(self):
        self._set_quant(AscendW8A8LinearMethod)

        path = self.impl._resolve_preprocess_type(torch.bfloat16)
        self.assertEqual(path, PreprocessType.NATIVE)
        self.assertIs(self.impl._quant_type, AscendW8A8LinearMethod)

    # ============ _get_prolog_v3_unsupported_reasons ============

    def _setup_prolog_v3_state(self):
        """Minimal setup so unsupported-reasons checks can run."""
        self.impl.preprocess_type = PreprocessType.PROLOG_V3
        self.impl._quant_type = AscendW8A8DynamicLinearMethod
        quant_method = AscendW8A8DynamicLinearMethod.__new__(AscendW8A8DynamicLinearMethod)
        self.impl.fused_qkv_a_proj = MagicMock()
        self.impl.fused_qkv_a_proj.quant_method = SimpleNamespace(quant_method=quant_method)
        self.impl.kv_a_layernorm = MagicMock()
        self.impl.kv_a_layernorm.variance_epsilon = 1e-5
        self.impl.q_a_layernorm = MagicMock()
        self.impl.q_a_layernorm.variance_epsilon = 1e-5
        self.impl.q_proj = MagicMock()
        self.impl.q_proj._chunk_size = 0

    def test_reasons_kv_producer_not_blocked(self):
        """KV producers take PROLOG_V3 too: the prefill/P-node CP route is
        selected by the implementation, not by the reasons."""
        self._setup_prolog_v3_state()
        self.impl.is_kv_producer = True

        reasons = self.impl._get_prolog_v3_unsupported_reasons()
        self.assertFalse(any("KV producer" in r for r in reasons))

    def test_reasons_unquantized_c8_blocked(self):
        self._setup_prolog_v3_state()
        self.impl._quant_type = None
        self.impl.fused_qkv_a_proj.quant_method = SimpleNamespace(quant_method=None)
        self.impl.enable_sparse_sfa_c8 = True
        self.impl.enable_sparse_sfa_turboquant = False

        reasons = self.impl._get_prolog_v3_unsupported_reasons()
        self.assertTrue(any("C8 sparse requires quantized" in r for r in reasons))

    def test_nope_preserves_learned_query_tail(self):
        self.impl.use_rope = False
        tail = torch.randn(3, 2, 192)[..., 128:]
        with patch("torch_npu.npu_interleave_rope", create=True) as rope:
            self.assertIs(self.impl.rope_single(tail, None, None), tail)
        rope.assert_not_called()

    # ============ _sfa_preprocess_prolog_v3: MXFP runtime ============

    def test_sfa_preprocess_prolog_v3_mxfp(self):
        """MXFP branch: npu_dynamic_mx_quant + q_c scale wrapping."""
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl._quant_type = AscendW8A8MXFP8DynamicLinearMethod
        impl.enable_sparse_sfa_c8 = False
        impl.enable_sparse_sfa_turboquant = False
        impl.local_num_heads = 2
        impl.num_heads = 2
        impl.kv_lora_rank = 128
        impl.qk_rope_head_dim = 16
        impl.q_lora_rank = 8
        impl.q_a_layernorm = MagicMock()
        impl.q_a_layernorm.weight.data = torch.ones(8)
        impl.q_a_layernorm.variance_epsilon = 1e-5
        impl.kv_a_layernorm = MagicMock()
        impl.kv_a_layernorm.weight.data = torch.ones(32)
        impl.kv_a_layernorm.variance_epsilon = 1e-5
        impl.has_indexer = True
        impl.weight_dq = torch.empty(1)
        impl.weight_uq_qr = torch.empty(1)
        impl.W_UK_T = torch.randn(2, 64, 32)
        impl.weight_dkv_kr = torch.empty(1)
        impl.weight_dq_scale = torch.randn(16, 1)
        impl.weight_uq_qr_scale = torch.randn(16, 1)
        impl.weight_dkv_kr_scale = torch.randn(16, 1)
        impl.sfa_qsfa_kr_cache_dummy = torch.empty(0)

        hidden = torch.randn(3, 32, dtype=torch.bfloat16)
        token_x = torch.empty_like(hidden, dtype=torch.float8_e4m3fn)
        mx_scale = torch.ones(3, 1, dtype=torch.uint8)
        query = torch.randn(3, 2, 128, dtype=torch.bfloat16)
        tail = torch.randn(3, 2, 16, dtype=torch.bfloat16)
        query_norm = torch.empty(3, 8, dtype=torch.float8_e4m3fn)
        query_scale = torch.ones(3, 1, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        impl._prolog_v3_op = MagicMock(return_value=(query, tail, None, query_norm, query_scale))
        slots = torch.tensor([127, -1, 128], dtype=torch.int32)
        metadata = SimpleNamespace()
        cache = (torch.empty(2, 128, 1, 128), torch.empty(2, 128, 1, 16))
        cos = torch.ones(3, 16)
        sin = torch.zeros_like(cos)

        for use_rope in (False, True):
            with self.subTest(use_rope=use_rope):
                impl.use_rope = use_rope
                with patch("torch_npu.npu_dynamic_mx_quant", create=True, return_value=(token_x, mx_scale)):
                    result = impl._sfa_preprocess_prolog_v3(hidden, cache, cos, sin, slots, attn_metadata=metadata)
                call = impl._prolog_v3_op.call_args.kwargs
                self.assertEqual(call["cache_mode"], "PA_BSND")
                self.assertIs(call["kv_cache"], cache[0])
                torch.testing.assert_close(call["cache_index"], slots.to(torch.int64))
                if use_rope:
                    torch.testing.assert_close(call["rope_cos"], cos)
                    torch.testing.assert_close(call["rope_sin"], sin)
                else:
                    self.assertIsNone(call["rope_cos"])
                    self.assertIsNone(call["rope_sin"])
                self.assertIs(result[0], hidden)
                torch.testing.assert_close(result[1], query)
                torch.testing.assert_close(result[2], tail)
                self.assertEqual(result[3][0].data_ptr(), query_norm.data_ptr())
                self.assertEqual(result[3][1].data_ptr(), query_scale.data_ptr())
                self.assertTrue(call["query_norm_flag"])

        # A later pass reuses the anchor's indices and needs only the attention query.
        impl._prolog_v3_op.return_value = (query, tail, None, None, None)
        with patch("torch_npu.npu_dynamic_mx_quant", create=True, return_value=(token_x, mx_scale)):
            result = impl._sfa_preprocess_prolog_v3(
                hidden, cache, cos, sin, slots, attn_metadata=metadata, use_indexer=False
            )
        self.assertFalse(impl._prolog_v3_op.call_args.kwargs["query_norm_flag"])
        torch.testing.assert_close(result[1], query)
        torch.testing.assert_close(result[2], tail)
        self.assertIsNone(result[3])


class TestAscendSFATurboQuantLatentCache(TestBase):
    """TQ4 packed cache: the latent goes through the shared TurboQuantLatent
    helper and the attention output is rotated back through the same instance."""

    KV_LORA_RANK = 128
    ROPE_HEAD_DIM = 32

    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_interleave_rope", create=True)
    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_rms_norm", create=True)
    def test_kv_rmsnorm_rope_packs_slot_components(self, mock_rms_norm, mock_rope):
        """turboquant_kv_rmsnorm_rope returns (rope, nibbles, scale) byte views."""
        tokens = 3
        packed_bytes = get_tq_packed_bytes(self.KV_LORA_RANK)
        latent = torch.randn(tokens, self.KV_LORA_RANK)
        mock_rms_norm.return_value = latent, None
        mock_rope.return_value = torch.randn(tokens, 1, 1, self.ROPE_HEAD_DIM, dtype=torch.bfloat16)

        packed = torch.randint(0, 256, (tokens, packed_bytes), dtype=torch.uint8)
        scale = torch.full((tokens,), 2.0, dtype=torch.float16)
        turboquant = MagicMock()
        turboquant.compress.return_value = torch.cat(
            [packed, scale.view(torch.uint8).reshape(-1, 2)], dim=-1
        ).unsqueeze(1)

        k_rope, k_nope, scale_bytes = turboquant_kv_rmsnorm_rope(
            torch.randn(tokens, 1, 1, self.KV_LORA_RANK + self.ROPE_HEAD_DIM),
            torch.ones(self.KV_LORA_RANK),
            torch.randn(tokens, 1, 1, self.ROPE_HEAD_DIM),
            torch.randn(tokens, 1, 1, self.ROPE_HEAD_DIM),
            self.KV_LORA_RANK,
            self.ROPE_HEAD_DIM,
            turboquant=turboquant,
            epsilon=1e-5,
        )

        # The helper compresses the rmsnorm'd latent, not the raw kv.
        self.assertTrue(torch.equal(turboquant.compress.call_args.args[0], latent))
        self.assertTrue(torch.equal(k_nope.view(torch.uint8), packed))
        self.assertTrue(torch.equal(scale_bytes.view(torch.float16), scale.view(tokens, 1)))
        # The rope half is pre-divided by s_t so attention rescales the slot once.
        raw_rope = mock_rope.return_value.reshape(tokens, self.ROPE_HEAD_DIM)
        self.assertTrue(torch.equal(k_rope.view(torch.bfloat16), (raw_rope.float() / 2.0).to(torch.bfloat16)))

    @patch("vllm_ascend.attention.sfa_v1.turboquant_kv_rmsnorm_rope")
    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_kv_rmsnorm_rope_cache", create=True)
    def test_exec_kv_turboquant_uses_latent_helper(self, mock_native, mock_helper):
        """exec_kv with enable_sparse_sfa_turboquant delegates to the TQ4 helper."""
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.use_rope = True
        impl.is_pcp_decode_sharded = False
        impl.enable_sparse_sfa_turboquant = True
        impl.enable_sparse_sfa_c8 = False
        impl.kv_lora_rank = self.KV_LORA_RANK
        impl.qk_rope_head_dim = self.ROPE_HEAD_DIM
        impl.num_kv_heads = 1
        impl.turboquant = MagicMock()
        impl.kv_a_layernorm = SimpleNamespace(weight=torch.ones(self.KV_LORA_RANK), variance_epsilon=1e-5)

        tokens = 2
        sentinel = (torch.zeros(1), torch.zeros(1), torch.zeros(1))
        mock_helper.return_value = sentinel

        result = impl.exec_kv(
            torch.randn(tokens, self.KV_LORA_RANK + self.ROPE_HEAD_DIM),
            torch.randn(tokens, self.ROPE_HEAD_DIM),
            torch.randn(tokens, self.ROPE_HEAD_DIM),
            (torch.zeros(4, 8),),
            torch.arange(tokens),
            MagicMock(pcp_partitioned=False),
        )

        self.assertIs(result, sentinel)
        self.assertIs(mock_helper.call_args.kwargs["turboquant"], impl.turboquant)
        mock_native.assert_not_called()

    def test_tq_rotate_query_uses_shared_forward(self):
        """The query is rotated by the same transform that compressed the latent."""
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        rotated = torch.randn(3, 2, self.KV_LORA_RANK)
        impl.turboquant = MagicMock()
        impl.turboquant.forward.return_value = rotated
        ql_nope = torch.randn(3, 2, self.KV_LORA_RANK)
        q_pe = torch.randn(3, 2, self.ROPE_HEAD_DIM)

        out = impl._tq_rotate_query(ql_nope, q_pe)

        impl.turboquant.forward.assert_called_once_with(ql_nope)
        self.assertTrue(torch.equal(out, torch.cat([rotated, q_pe], dim=-1)))

    @patch("vllm_ascend.attention.sfa_v1.torch_npu.npu_kv_quant_sparse_flash_attention", create=True)
    def test_execute_sparse_flash_attention_rotates_output_back(self, mock_op):
        """The TQ4 quantization type runs on the packed cache and the result is
        rotated back out of Hadamard space."""
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.enable_sparse_sfa_turboquant = True
        impl.scale = 0.125
        impl.qk_rope_head_dim = self.ROPE_HEAD_DIM
        attn_out = torch.randn(3, 2, self.KV_LORA_RANK)
        mock_op.return_value = (attn_out, torch.empty(0), torch.empty(0))
        impl.turboquant = MagicMock()
        impl.turboquant.forward.side_effect = lambda x: x
        impl.turboquant.inverse.return_value = torch.randn(3, 2, self.KV_LORA_RANK)

        kv_cache = (torch.empty(4, 16, 1, 386, dtype=torch.int8),)
        attn_metadata = SimpleNamespace(block_table=torch.zeros(1, 4, dtype=torch.int32))
        lengths = torch.tensor([3], dtype=torch.int32)

        result = impl._execute_sparse_flash_attention_process(
            torch.randn(3, 2, self.KV_LORA_RANK),
            torch.randn(3, 2, self.ROPE_HEAD_DIM),
            kv_cache,
            torch.zeros(3, 1, dtype=torch.int32),
            attn_metadata,
            lengths,
            lengths,
        )

        impl.turboquant.inverse.assert_called_once_with(attn_out)
        self.assertIs(result, impl.turboquant.inverse.return_value)
        # query, key, value and the sparse indices are positional.
        self.assertIs(mock_op.call_args.args[1], kv_cache[0])
        self.assertIs(mock_op.call_args.args[2], kv_cache[0])
        kwargs = mock_op.call_args.kwargs
        self.assertEqual(kwargs["key_quant_mode"], TQ_QUANT_MODE)
        self.assertEqual(kwargs["value_quant_mode"], TQ_QUANT_MODE)
        self.assertEqual(kwargs["rope_head_dim"], self.ROPE_HEAD_DIM)
        self.assertEqual(kwargs["attention_mode"], 2)
        self.assertEqual(kwargs["layout_query"], "TND")
        self.assertEqual(kwargs["layout_kv"], "PA_BSND")

    def test_forward_initializes_transform_outside_graph_capture(self):
        """The transform tensors are built before any graph-captured dispatch."""
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl._parallel_o_proj = None
        impl.enable_sparse_sfa_turboquant = True
        impl.turboquant = MagicMock()
        impl.o_proj = MagicMock()
        hidden_states = torch.randn(2, 4)

        result = impl.forward("model.layers.0", hidden_states, (), None, output=torch.empty(2, 4))

        impl.turboquant._initialize.assert_called_once_with(hidden_states.device)
        impl.o_proj.assert_not_called()
        self.assertTrue(torch.equal(result, torch.zeros(2, 4)))


def test_mask_unwritten_query_rows_only_rewrites_invalid_rows():
    # Production rows are 3-D [tokens, heads, dim]; a 2-D input broadcasts the
    # [rows, 1, 1] mask into an extra dimension.
    rows = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]], [[float("nan")] * 2], [[float("nan")] * 2]])
    result = _mask_unwritten_query_rows((rows, "lse", "extra"), 4, torch.tensor([2]))
    torch.testing.assert_close(result[0][:2], rows[:2])
    assert torch.all(result[0][2:] == 0)
    assert result[1] == "lse" and result[2] == "extra"


def test_mask_unwritten_query_rows_keeps_all_valid_values():
    rows = torch.ones(2, 2)
    expected = rows.clone()
    result = (rows, None, None)
    out = _mask_unwritten_query_rows(result, 2, torch.tensor([2]))
    assert out[0] is rows
    assert torch.equal(out[0], expected)
    assert out[1] is None and out[2] is None

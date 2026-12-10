from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import vllm.lora.utils as lora_utils
from torch import nn
from transformers import PretrainedConfig
from vllm.config import CacheConfig, CompilationConfig, LoRAConfig, VllmConfig
from vllm.forward_context import ForwardContext
from vllm.lora.model_manager import LoRAModelManager
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.mla import MLAModules
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from tests.ut.base import TestBase
from vllm_ascend.attention.indexer import (
    AscendSFAIndexerBackend,
    AscendSFAIndexerMetadata,
)
from vllm_ascend.attention.mla_v1 import AscendMLAImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, PreprocessType
from vllm_ascend.lora.utils import AscendRowParallelLinearWithLoRA, refresh_all_lora_classes
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention, IndexerWrapper
from vllm_ascend.utils import vllm_version_is


class TestAscendSFAIndexerBackend(TestBase):
    def setUp(self):
        super().setUp()
        sharded = patch("vllm_ascend.attention.indexer.enable_sfa_dcp_sharded_indexer", return_value=False)
        sharded.start()
        self.addCleanup(sharded.stop)

    def _make_vllm_indexer(self):
        mock_indexer = MagicMock()
        mock_indexer.config = SimpleNamespace()
        mock_indexer.n_head = 64
        mock_indexer.head_dim = 128
        mock_indexer.topk_tokens = 2048
        mock_indexer.q_lora_rank = 1536
        mock_indexer.wq_b = nn.Linear(128, 128)
        mock_indexer.wk_weights_proj = nn.Linear(128, 128)
        mock_indexer.k_norm = nn.LayerNorm(128)
        mock_indexer.softmax_scale = 0.123
        mock_indexer.topk_indices_buffer = torch.randn(10)
        mock_indexer.k_cache = MagicMock()
        mock_indexer.k_cache.prefix = "model.layers.0.indexer"
        mock_indexer.k_cache.head_dim = 132
        spec = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=132, dtype=torch.uint8)
        if vllm_version_is("0.34.0"):
            mock_indexer.k_cache.get_kv_cache_spec.return_value = spec
        else:
            from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

            mock_indexer.k_cache.get_kv_cache_config.return_value = FullAttentionManager.layer_config(spec)
        return mock_indexer

    @patch("vllm_ascend.attention.indexer.get_current_vllm_config")
    @patch("vllm_ascend.attention.indexer.get_ascend_config")
    def test_initialization(self, mock_get_ascend_config, mock_get_vllm_config):
        mock_get_ascend_config.return_value.is_sparse_li_c8_layer.return_value = False
        mock_get_ascend_config.return_value.is_sparse_li_c4_layer.return_value = False
        mock_get_vllm_config.return_value.model_config.hf_config.model_type = "deepseek_v32"
        mock_get_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
        mock_get_vllm_config.return_value.parallel_config.decode_context_parallel_size = 1
        mock_get_vllm_config.return_value.cache_config.cache_dtype = "auto"
        mock_get_vllm_config.return_value.model_config.dtype = torch.bfloat16
        mock_indexer = self._make_vllm_indexer()

        indexer = AscendSFAIndexerBackend(mock_indexer, qk_rope_head_dim=64)

        self.assertEqual(indexer.n_head, 64)
        self.assertEqual(indexer.head_dim, 128)
        self.assertEqual(indexer.topk_tokens, 2048)
        self.assertEqual(indexer.q_lora_rank, 1536)
        self.assertIs(indexer.wq_b, mock_indexer.wq_b)
        self.assertIs(indexer.wk_weights_proj, mock_indexer.wk_weights_proj)
        self.assertIs(indexer.k_norm, mock_indexer.k_norm)
        self.assertEqual(indexer.softmax_scale, 0.123)
        self.assertIs(indexer.k_cache, mock_indexer.k_cache)
        self.assertEqual(indexer.qk_rope_head_dim, 64)

        self.assertIsNone(mock_indexer.topk_indices_buffer)
        self.assertFalse(indexer.enable_sparse_li_c8)
        self.assertTrue(indexer.is_rope_neox_style)
        self.assertFalse(indexer.use_torch_npu_lightning_indexer)

    @patch("vllm_ascend.attention.indexer.get_current_vllm_config")
    @patch("vllm_ascend.attention.indexer.get_ascend_config")
    def test_glm_model_type_flags(self, mock_get_ascend_config, mock_get_vllm_config):
        mock_get_ascend_config.return_value.is_sparse_li_c8_layer.return_value = False
        mock_get_ascend_config.return_value.is_sparse_li_c4_layer.return_value = False
        mock_get_vllm_config.return_value.model_config.hf_config.model_type = "glm_moe_dsa"
        mock_get_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
        mock_get_vllm_config.return_value.parallel_config.decode_context_parallel_size = 1
        mock_get_vllm_config.return_value.cache_config.cache_dtype = "auto"
        mock_get_vllm_config.return_value.model_config.dtype = torch.bfloat16

        indexer = AscendSFAIndexerBackend(self._make_vllm_indexer(), qk_rope_head_dim=64)

        self.assertFalse(indexer.is_rope_neox_style)
        self.assertTrue(indexer.use_torch_npu_lightning_indexer)

    @patch("vllm_ascend.attention.indexer.get_current_vllm_config")
    @patch("vllm_ascend.attention.indexer.get_ascend_config")
    def test_li_c8_dtypes(self, mock_get_ascend_config, mock_get_vllm_config):
        mock_get_ascend_config.return_value.is_sparse_li_c8_layer.return_value = True
        mock_get_ascend_config.return_value.is_sparse_li_c4_layer.return_value = False
        mock_get_vllm_config.return_value.model_config.hf_config.model_type = "deepseek_v32"
        mock_get_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
        mock_get_vllm_config.return_value.parallel_config.decode_context_parallel_size = 1
        mock_get_vllm_config.return_value.cache_config.cache_dtype = "auto"
        mock_get_vllm_config.return_value.model_config.dtype = torch.bfloat16

        # The dtype pair is derived from attention_config.indexer_kv_dtype. In UT
        # processes the worker patch (patch_kv_cache_dtype) is not applied, so fp8
        # still maps to torch.uint8 here; emulate the worker-side flip to cover the
        # float8/float32 pair, then exercise the int8/float16 pair via "int8".
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

        mock_get_vllm_config.return_value.attention_config.indexer_kv_dtype = "fp8"
        with patch.dict(STR_DTYPE_TO_TORCH_DTYPE, {"fp8": torch.float8_e4m3fn}):
            indexer = AscendSFAIndexerBackend(self._make_vllm_indexer(), qk_rope_head_dim=64)
            self.assertTrue(indexer.enable_sparse_li_c8)
            self.assertEqual(indexer.c8_k_cache_dtype, torch.float8_e4m3fn)
            self.assertEqual(indexer.c8_k_scale_cache_dtype, torch.float32)

        mock_get_vllm_config.return_value.attention_config.indexer_kv_dtype = "int8"
        indexer = AscendSFAIndexerBackend(self._make_vllm_indexer(), qk_rope_head_dim=64)
        self.assertEqual(indexer.c8_k_cache_dtype, torch.int8)
        self.assertEqual(indexer.c8_k_scale_cache_dtype, torch.float16)

    def test_num_cache_tensors(self):
        indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)

        indexer.enable_sparse_li_c8 = False
        indexer.enable_sparse_li_c4 = False
        self.assertEqual(indexer.num_cache_tensors, 1)

        indexer.enable_sparse_li_c8 = True
        indexer.enable_sparse_li_c4 = False
        self.assertEqual(indexer.num_cache_tensors, 2)

    def _make_forward_indexer(self):
        indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
        indexer.topk_tokens = 2048
        indexer.head_dim = 128
        indexer.n_head = 2
        indexer.qk_rope_head_dim = 64
        indexer.is_rope_neox_style = True
        indexer.enable_sparse_li_c8 = False
        indexer.enable_sparse_li_c4 = False
        indexer.use_torch_npu_lightning_indexer = False
        indexer._use_fused_cache_store = False
        indexer._sharded_dcp = False
        indexer._local_topk = False
        indexer.wk_weights_proj = MagicMock(return_value=(torch.zeros(2, 128 + 4), None))
        indexer.wq_b = MagicMock(return_value=(torch.zeros(2, 2 * 128), None))
        indexer.use_pcp = False
        indexer._is_pcp_decode_sharded = False
        indexer_k_cache = MagicMock(name="indexer_k_cache")
        indexer.k_cache = SimpleNamespace(kv_cache=(indexer_k_cache,))
        return indexer

    def _make_indexer_metadata(self):
        return AscendSFAIndexerMetadata(
            num_actual_tokens=2,
            slot_mapping=MagicMock(name="slot_mapping"),
            seq_lens=torch.tensor([2], dtype=torch.int32),
            cum_query_lens=torch.tensor([2], dtype=torch.int32),
            block_table=torch.tensor([[0]], dtype=torch.int32),
            cache_scatter_indices=MagicMock(name="cache_scatter_indices"),
            uses_pcp_sharded_layout=False,
            num_decode_tokens=0,
            actual_seq_lengths_query=MagicMock(),
            actual_seq_lengths_key=MagicMock(),
            cos=MagicMock(name="cos"),
            sin=MagicMock(name="sin"),
        )

    def test_forward_runs_full_pipeline(self):
        # forward runs k path -> cache write -> top-k selection, reading the
        # freshly written cache at the selection stage.
        indexer = self._make_forward_indexer()
        indexer_metadata = self._make_indexer_metadata()

        calls = []
        k_li = torch.zeros(2, 128)

        def _forward_k(*args):
            calls.append("forward_k")
            return k_li, None, None

        indexer.forward_k = MagicMock(side_effect=_forward_k)
        indexer.write_cache = MagicMock(side_effect=lambda *args, **kwargs: calls.append("write_cache"))
        expected_topk = torch.zeros(2, 2048, dtype=torch.int32)

        def _select(*args, topk):
            calls.append("select")
            self.assertEqual(topk, expected_topk.shape[-1])
            return expected_topk

        hidden_states = torch.zeros(2, 32)
        q_c = torch.zeros(2, 16)
        k_hidden_states = torch.zeros(2, 32)
        with (
            patch("vllm_ascend.attention.indexer.HAS_TRITON", True),
            patch(
                "vllm_ascend.attention.indexer.rope_forward_triton_siso",
                side_effect=lambda x, *args, **kwargs: x,
            ),
            patch(
                "vllm_ascend.device.device_op.DeviceOperator.indexer_select_post_process",
                side_effect=_select,
            ),
        ):
            result = indexer.forward(hidden_states, q_c, k_hidden_states, indexer_metadata)

        self.assertIs(result, expected_topk)
        # The write completes before the selection kernel reads the cache.
        self.assertEqual(calls, ["forward_k", "write_cache", "select"])
        indexer.forward_k.assert_called_once_with(
            k_hidden_states,
            indexer_metadata.cos,
            indexer_metadata.sin,
        )
        indexer.write_cache.assert_called_once_with(
            k_li,
            None,
            indexer_metadata.slot_mapping,
            indexer_metadata.cache_scatter_indices,
        )

    def test_forward_skip_topk_still_persists_cache(self):
        # compute_topk=False (SFA layers sharing top-k indices): k path and
        # the cache write still run; the selection stage is skipped.
        indexer = self._make_forward_indexer()
        indexer_metadata = self._make_indexer_metadata()
        indexer.forward_k = MagicMock(return_value=(torch.zeros(2, 128), None, None))
        indexer.write_cache = MagicMock()

        with patch("vllm_ascend.device.device_op.DeviceOperator.indexer_select_post_process") as select:
            result = indexer.forward(
                torch.zeros(2, 32),
                None,
                torch.zeros(2, 32),
                indexer_metadata,
                compute_topk=False,
            )

        self.assertIsNone(result)
        indexer.forward_k.assert_called_once()
        indexer.write_cache.assert_called_once()
        select.assert_not_called()

    def test_gather_cache_inputs_identity_in_base_layout(self):
        indexer = self._make_forward_indexer()
        k_li, k_li_scale = MagicMock(), MagicMock()
        indexer_metadata = self._make_indexer_metadata()

        out_k, out_scale, out_slots = indexer._gather_cache_inputs(k_li, k_li_scale, indexer_metadata)

        self.assertIs(out_k, k_li)
        self.assertIs(out_scale, k_li_scale)
        self.assertIs(out_slots, indexer_metadata.slot_mapping)

    def test_gather_cache_inputs_pcp_gathers_prefill_region(self):
        indexer = self._make_forward_indexer()
        indexer.use_pcp = True
        k_li = torch.arange(8, dtype=torch.float32).view(2, 4)
        k_li_scale = torch.ones(2, 1, dtype=torch.float32)
        # The PCP slot mapping covers every rank's padded tokens.
        slots = torch.tensor([1, 2, 7, 8], dtype=torch.int64)
        gathered_k_li = torch.arange(16, dtype=torch.float32).view(4, 4)
        gathered_scale = torch.full((4, 1), 2.0)
        gathered_slots = torch.tensor([1, 2, 7, 8], dtype=torch.int64)
        indexer_metadata = self._make_indexer_metadata()
        indexer_metadata.uses_pcp_sharded_layout = True
        indexer_metadata.slot_mapping = slots
        indexer_metadata.num_decode_tokens = 1

        with patch(
            "vllm_ascend.attention.indexer._gather_prefill_cache_inputs",
            return_value=((gathered_k_li, gathered_scale), gathered_slots),
        ) as gather:
            out_k, out_scale, out_slots = indexer._gather_cache_inputs(k_li, k_li_scale, indexer_metadata)

        gather.assert_called_once_with((k_li, k_li_scale), slots, 1)
        self.assertIs(out_k, gathered_k_li)
        self.assertIs(out_scale, gathered_scale)
        self.assertIs(out_slots, gathered_slots)

    def test_gather_cache_inputs_pcp_replicated_draft_decode_writes_locally(self):
        indexer = self._make_forward_indexer()
        indexer.use_pcp = True
        indexer._is_pcp_decode_sharded = True
        k_li = torch.arange(8, dtype=torch.float32).view(2, 4)
        slots = torch.tensor([7, -1], dtype=torch.int64)
        indexer_metadata = self._make_indexer_metadata()
        # A draft decode built without a PCP context keeps its local slots.
        indexer_metadata.slot_mapping = slots
        indexer_metadata.num_decode_tokens = 0
        indexer_metadata.num_actual_tokens = 1

        with patch(
            "vllm_ascend.attention.indexer._gather_prefill_cache_inputs",
            return_value=((k_li[:1],), slots[:1]),
        ) as gather:
            out_k, out_scale, out_slots = indexer._gather_cache_inputs(k_li, None, indexer_metadata)

        # Every token is replicated, so the upstream helper keeps them local.
        gather.assert_called_once_with((k_li,), slots, 1)
        torch.testing.assert_close(out_k, k_li[:1])
        self.assertIsNone(out_scale)
        torch.testing.assert_close(out_slots, slots[:1])

    @patch("vllm_ascend.attention.indexer.DeviceOperator.scatter_cache")
    def test_write_cache_scatter_path(self, mock_scatter):
        indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
        indexer.enable_sparse_li_c8 = True
        indexer.enable_sparse_li_c4 = False

        k_li = torch.zeros(2, 4)
        k_li_scale = torch.zeros(2, 1)
        slot_mapping = torch.tensor([3, 5])
        indexer_k_cache = torch.zeros(8, 4)
        indexer_scale_cache = torch.zeros(8, 1)
        indexer.k_cache = SimpleNamespace(kv_cache=(indexer_k_cache, indexer_scale_cache))

        indexer.write_cache(k_li, k_li_scale, slot_mapping)

        self.assertEqual(mock_scatter.call_count, 2)
        k_call, scale_call = mock_scatter.call_args_list
        self.assertEqual(k_call.args[0].data_ptr(), indexer_k_cache.data_ptr())
        self.assertEqual(k_call.args[1].data_ptr(), slot_mapping.data_ptr())
        self.assertEqual(k_call.args[2].data_ptr(), k_li.data_ptr())
        self.assertEqual(len(k_call.args), 3)
        self.assertEqual(scale_call.args[0].data_ptr(), indexer_scale_cache.data_ptr())
        self.assertEqual(scale_call.args[1].data_ptr(), slot_mapping.data_ptr())
        self.assertEqual(scale_call.args[2].data_ptr(), k_li_scale.data_ptr())
        self.assertEqual(len(scale_call.args), 3)

    @patch("vllm_ascend.attention.indexer.DeviceOperator.scatter_cache")
    def test_write_cache_without_li_c8_writes_k_only(self, mock_scatter):
        indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
        indexer.enable_sparse_li_c8 = False
        indexer.enable_sparse_li_c4 = False

        k_li = torch.zeros(2, 4)
        slot_mapping = torch.tensor([3, 5])
        indexer_k_cache = torch.zeros(8, 4)
        indexer.k_cache = SimpleNamespace(kv_cache=(indexer_k_cache,))

        indexer.write_cache(k_li, None, slot_mapping)

        mock_scatter.assert_called_once()
        self.assertEqual(mock_scatter.call_args.args[0].data_ptr(), indexer_k_cache.data_ptr())
        self.assertEqual(mock_scatter.call_args.args[1].data_ptr(), slot_mapping.data_ptr())
        self.assertEqual(mock_scatter.call_args.args[2].data_ptr(), k_li.data_ptr())
        self.assertEqual(len(mock_scatter.call_args.args), 3)


class TestIndexerWrapper(TestBase):
    def test_prepare_pcp_hidden_leaves_ordinary_backend_inputs_unchanged(self):
        backend = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
        nn.Module.__init__(backend)
        wrapper = IndexerWrapper.__new__(IndexerWrapper)
        nn.Module.__init__(wrapper)
        wrapper.impl = backend
        hidden = torch.ones(2, 3)

        self.assertIs(wrapper.prepare_pcp_hidden(hidden, SimpleNamespace()), hidden)

    def test_constructs_backend_and_delegates_sfa_interface(self):
        vllm_indexer = MagicMock(name="vllm_indexer")
        mock_backend_cls = vllm_indexer.k_cache.get_attn_backend.return_value
        wrapper = IndexerWrapper(vllm_indexer, qk_rope_head_dim=64)

        vllm_indexer.k_cache.get_attn_backend.assert_called_once_with()
        mock_backend_cls.assert_called_once_with(vllm_indexer, 64)
        self.assertIs(wrapper.impl, mock_backend_cls.return_value)
        self.assertIs(wrapper.k_cache, wrapper.impl.k_cache)

        wrapper("hidden", "q_c", "k_hidden", "meta", False)
        wrapper.impl.assert_called_once_with("hidden", "q_c", "k_hidden", "meta", False)

        wrapper.process_weights_after_loading()
        wrapper.impl.process_weights_after_loading.assert_called_once_with()


class TestAscendMultiHeadLatentAttention(TestBase):
    def setUp(self):
        self.hidden_size = 4096
        self.num_heads = 32
        self.scale = 0.123
        self.qk_nope_head_dim = 64
        self.qk_rope_head_dim = 64
        self.v_head_dim = 128
        self.q_lora_rank = 1536
        self.kv_lora_rank = 128
        self.prefix = "model.layers.0.mla"

        self.mock_mla_modules = MagicMock(spec=MLAModules)
        self.mock_mla_modules.indexer = MagicMock()
        self.mock_mla_modules.is_sparse = False
        self.mock_mla_modules.rotary_emb = MagicMock()
        self.mock_mla_modules.fused_qkv_a_proj = MagicMock()
        self.mock_mla_modules.q_b_proj = MagicMock()
        self.mock_mla_modules.q_a_layernorm = MagicMock()
        self.mock_mla_modules.q_proj = MagicMock()
        self.mock_mla_modules.kv_a_proj_with_mqa = MagicMock()
        self.mock_mla_modules.kv_a_layernorm = MagicMock()
        self.mock_mla_modules.kv_b_proj = MagicMock()
        self.mock_mla_modules.o_proj = MagicMock()

        self.mock_cache_config = MagicMock(spec=CacheConfig)
        self.mock_quant_config = MagicMock()

    @patch("vllm_ascend.ops.mla.IndexerWrapper")
    @patch("vllm_ascend.ops.mla.get_current_vllm_config")
    @patch("vllm_ascend.ops.mla.get_tensor_model_parallel_world_size")
    def test_initialization(self, mock_tp_size, mock_get_vllm_config, mock_indexer_cls):
        # Create a proper mock for MLAAttention that has the required attributes
        mock_mla_attn = MagicMock()
        mock_mla_attn.process_weights_after_loading = MagicMock()
        mock_mla_attn.impl = MagicMock()
        mock_mla_attn.impl.process_weights_after_loading = MagicMock()

        with patch("vllm_ascend.ops.mla.AscendMLAAttention", return_value=mock_mla_attn) as backend:
            mock_tp_size.return_value = 2
            mock_vllm_config = MagicMock(spec=VllmConfig)
            mock_vllm_config.model_config.hf_text_config = MagicMock(num_hidden_layers=32, first_k_dense_replace=True)
            mock_get_vllm_config.return_value = mock_vllm_config
            # CUDA eligibility must not alter Ascend cache/indexer layout.
            for shardq_eligible in (False, True):
                mock_vllm_config.compilation_config = CompilationConfig()

                attn = AscendMultiHeadLatentAttention(
                    hidden_size=self.hidden_size,
                    num_heads=self.num_heads,
                    scale=self.scale,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    v_head_dim=self.v_head_dim,
                    q_lora_rank=self.q_lora_rank,
                    kv_lora_rank=self.kv_lora_rank,
                    mla_modules=self.mock_mla_modules,
                    cache_config=self.mock_cache_config,
                    quant_config=self.mock_quant_config,
                    prefix=self.prefix,
                    shardq_eligible=shardq_eligible,
                )

                self.assertEqual(attn.tp_size, 2)
                self.assertIsNotNone(attn.mla_attn)
                self.assertNotIn("shardq_eligible", backend.call_args.kwargs)

    @patch("vllm_ascend.ops.mla.IndexerWrapper")
    @patch("vllm_ascend.ops.mla.get_current_vllm_config")
    @patch("vllm_ascend.ops.mla.get_tensor_model_parallel_world_size")
    def test_marks_layers_only_when_fused_preprocess_type_resolved(
        self, mock_tp_size, mock_get_vllm_config, mock_indexer_cls
    ):
        for resolved_type, should_mark in ((PreprocessType.PROLOG_V3, True), (None, False)):
            with self.subTest(resolved_type=resolved_type):
                fused_qkv_a_proj = SimpleNamespace()
                q_proj = SimpleNamespace()
                mock_mla_attn = MagicMock()
                mock_mla_attn.process_weights_after_loading = MagicMock()
                mock_mla_attn.impl = MagicMock()
                mock_mla_attn.impl._fused_preprocess_type.return_value = resolved_type
                mock_mla_attn.impl.fused_qkv_a_proj = fused_qkv_a_proj
                mock_mla_attn.impl.q_proj = q_proj

                with patch("vllm_ascend.ops.mla.AscendMLAAttention", return_value=mock_mla_attn):
                    mock_tp_size.return_value = 2
                    mock_vllm_config = MagicMock(spec=VllmConfig)
                    mock_vllm_config.model_config.hf_text_config = MagicMock(
                        num_hidden_layers=32, first_k_dense_replace=True
                    )
                    mock_get_vllm_config.return_value = mock_vllm_config
                    mock_vllm_config.compilation_config = CompilationConfig()

                    AscendMultiHeadLatentAttention(
                        hidden_size=self.hidden_size,
                        num_heads=self.num_heads,
                        scale=self.scale,
                        qk_nope_head_dim=self.qk_nope_head_dim,
                        qk_rope_head_dim=self.qk_rope_head_dim,
                        v_head_dim=self.v_head_dim,
                        q_lora_rank=self.q_lora_rank,
                        kv_lora_rank=self.kv_lora_rank,
                        mla_modules=self.mock_mla_modules,
                        cache_config=self.mock_cache_config,
                        quant_config=self.mock_quant_config,
                        prefix=self.prefix,
                    )

                self.assertEqual(fused_qkv_a_proj._fused_preprocess_managed, should_mark)
                self.assertEqual(q_proj._fused_preprocess_managed, should_mark)

    @patch("vllm_ascend.ops.mla.IndexerWrapper")
    @patch("vllm_ascend.ops.mla.torch.ops.vllm.mla_forward")
    @patch("vllm_ascend.ops.mla.get_current_vllm_config")
    @patch("vllm_ascend.ops.mla.get_tensor_model_parallel_world_size")
    @patch("vllm_ascend.ops.mla.get_forward_context")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_forward(
        self,
        mock_get_forward_context_2,
        mock_get_forward_context,
        mock_tp_size,
        mock_get_vllm_config,
        mock_mla_forward,
        mock_indexer_cls,
    ):
        mock_tp_size.return_value = 1
        mock_vllm_config = MagicMock(spec=VllmConfig)
        mock_vllm_config.model_config.hf_text_config = MagicMock(num_hidden_layers=32, first_k_dense_replace=False)
        mock_get_vllm_config.return_value = mock_vllm_config
        mock_vllm_config.compilation_config = CompilationConfig()

        # Create a proper mock for MLAAttention that has the required attributes
        mock_mla_attn = MagicMock()
        mock_mla_attn.process_weights_after_loading = MagicMock()
        mock_mla_attn.impl = MagicMock()
        mock_mla_attn.impl.process_weights_after_loading = MagicMock()

        with patch("vllm_ascend.ops.mla.AscendMLAAttention", return_value=mock_mla_attn):
            attn = AscendMultiHeadLatentAttention(
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                scale=self.scale,
                qk_nope_head_dim=self.qk_nope_head_dim,
                qk_rope_head_dim=self.qk_rope_head_dim,
                v_head_dim=self.v_head_dim,
                q_lora_rank=self.q_lora_rank,
                kv_lora_rank=self.kv_lora_rank,
                mla_modules=self.mock_mla_modules,
                cache_config=self.mock_cache_config,
                quant_config=self.mock_quant_config,
                prefix=self.prefix,
            )
        positions = torch.tensor([0, 1, 2])
        hidden_states = torch.randn(3, self.hidden_size)

        mock_forward_context = MagicMock(spec=ForwardContext)
        mock_get_forward_context.return_value = mock_forward_context
        mock_get_forward_context_2.return_value = mock_forward_context

        mock_mla_forward.return_value = (3, self.hidden_size)

        output = attn.forward(positions, hidden_states)

        self.assertEqual(output.shape, (3, self.hidden_size))

    def test_skip_topk_property_forwards_to_impl(self):
        """The proposer's set_skip_topk must reach the impl that gates the indexer."""
        attn = AscendMultiHeadLatentAttention.__new__(AscendMultiHeadLatentAttention)

        # Before mla_attn exists, the setter only stores the backing value.
        attn.skip_topk = True
        self.assertTrue(attn.skip_topk)
        attn.skip_topk = False
        self.assertFalse(attn.skip_topk)

        # Once the impl exists, the setter must forward the toggle to it.
        mock_impl = MagicMock()
        mock_impl.skip_topk = False
        mock_mla_attn = MagicMock()
        mock_mla_attn.impl = mock_impl
        attn.mla_attn = mock_mla_attn

        attn.skip_topk = True
        self.assertTrue(attn.skip_topk)
        self.assertTrue(mock_impl.skip_topk, "impl skip_topk should be forwarded by the wrapper setter.")

        attn.skip_topk = False
        self.assertFalse(attn.skip_topk)
        self.assertFalse(mock_impl.skip_topk, "impl skip_topk should follow the wrapper toggle back.")

    def test_topk_indices_buffer_property_forwards_to_impl(self):
        """_maybe_share_topk_indices / compact_topk_indices must reach the impl buffer."""
        attn = AscendMultiHeadLatentAttention.__new__(AscendMultiHeadLatentAttention)
        self.assertIsNone(attn.topk_indices_buffer)

        buffer = torch.empty(8, 2048, dtype=torch.int32)
        mock_impl = MagicMock()
        mock_impl.topk_indices_buffer = None
        mock_mla_attn = MagicMock()
        mock_mla_attn.impl = mock_impl
        attn.mla_attn = mock_mla_attn

        attn.topk_indices_buffer = buffer
        self.assertIs(attn.topk_indices_buffer, buffer)
        self.assertIs(mock_impl.topk_indices_buffer, buffer)

    def test_lim_topk_metadata_compaction_forwards_to_impl(self):
        attn = AscendMultiHeadLatentAttention.__new__(AscendMultiHeadLatentAttention)
        mock_impl = MagicMock()
        mock_impl.use_fused_copy_sfa = True
        attn.mla_attn = SimpleNamespace(impl=mock_impl)
        indices = torch.tensor([1, 5], dtype=torch.int32)

        self.assertTrue(attn.uses_lim_topk_metadata)
        attn.compact_lim_topk_metadata(indices)

        mock_impl.compact_lim_topk_metadata.assert_called_once_with(indices)

    @patch("vllm_ascend.ops.mla.get_current_vllm_config")
    @patch("vllm_ascend.ops.mla.get_tensor_model_parallel_world_size")
    def test_initialization_skip_topk_consistency(self, mock_tp_size, mock_get_vllm_config):
        """Init must store skip_topk on the wrapper and pass it to MLAAttention."""
        mock_mla_attn = MagicMock()
        mock_mla_attn.process_weights_after_loading = MagicMock()
        mock_mla_attn.impl = MagicMock()
        mock_mla_attn.impl.process_weights_after_loading = MagicMock()

        with (
            patch("vllm_ascend.ops.mla.AscendMLAAttention", return_value=mock_mla_attn) as mock_mla_attn_cls,
            patch("vllm_ascend.ops.mla.IndexerWrapper"),
        ):
            mock_tp_size.return_value = 2
            mock_vllm_config = MagicMock(spec=VllmConfig)
            mock_vllm_config.model_config.hf_text_config = MagicMock(num_hidden_layers=32, first_k_dense_replace=True)
            mock_get_vllm_config.return_value = mock_vllm_config
            mock_vllm_config.compilation_config = CompilationConfig()

            attn = AscendMultiHeadLatentAttention(
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                scale=self.scale,
                qk_nope_head_dim=self.qk_nope_head_dim,
                qk_rope_head_dim=self.qk_rope_head_dim,
                v_head_dim=self.v_head_dim,
                q_lora_rank=self.q_lora_rank,
                kv_lora_rank=self.kv_lora_rank,
                mla_modules=self.mock_mla_modules,
                cache_config=self.mock_cache_config,
                quant_config=self.mock_quant_config,
                prefix=self.prefix,
                skip_topk=True,
            )

            self.assertTrue(attn.skip_topk)
            self.assertEqual(mock_mla_attn_cls.call_args.kwargs.get("skip_topk"), True)

    @patch("vllm_ascend.ops.mla.get_tensor_model_parallel_world_size", return_value=1)
    @patch("vllm_ascend.ops.mla.get_current_vllm_config")
    @patch("vllm_ascend.ops.mla.AscendMLAAttention")
    def test_projection_container_follows_lora_config(self, mock_backend, mock_get_vllm_config, _mock_tp_size):
        config = mock_get_vllm_config.return_value
        config.model_config.hf_text_config.num_hidden_layers = 1

        direct_names = ("q_proj", "kv_a_proj_with_mqa", "o_proj")
        low_rank_names = ("q_b_proj", "fused_qkv_a_proj", "o_proj", "g_proj")
        all_projection_names = set(direct_names) | set(low_rank_names)
        cases = (
            (True, None, direct_names),
            (True, self.q_lora_rank, low_rank_names),
            (False, None, direct_names),
        )
        for lora_enabled, q_lora_rank, projection_names in cases:
            with self.subTest(lora_enabled=lora_enabled, q_lora_rank=q_lora_rank):
                config.compilation_config = CompilationConfig()
                config.lora_config = object() if lora_enabled else None
                model = nn.Module()
                model.kv_b_proj = nn.Identity()
                for name in projection_names:
                    model.add_module(name, nn.Identity())

                modules = MLAModules(
                    kv_a_layernorm=nn.Identity(),
                    kv_b_proj=model.kv_b_proj,
                    rotary_emb=None,
                    q_a_layernorm=None,
                    indexer=None,
                    is_sparse=False,
                    topk_indices_buffer=None,
                    **{name: getattr(model, name, None) for name in all_projection_names},
                )
                model.attn = AscendMultiHeadLatentAttention(
                    hidden_size=self.hidden_size,
                    num_heads=self.num_heads,
                    scale=self.scale,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    v_head_dim=self.v_head_dim,
                    q_lora_rank=q_lora_rank,
                    kv_lora_rank=self.kv_lora_rank,
                    mla_modules=modules,
                    prefix=self.prefix,
                )

                projections = mock_backend.call_args.kwargs["projections"]
                tree = dict(model.named_modules(remove_duplicate=False))
                if lora_enabled:
                    self.assertIs(projections, tree["attn.projections"])
                    self.assertEqual(set(projections), set(projection_names))
                    for name in projection_names:
                        self.assertIs(tree[f"attn.projections.{name}"], tree[name], name)
                else:
                    self.assertIsNone(projections)
                    self.assertNotIn("attn.projections", tree)

    @patch("vllm_ascend.ops.mla.get_tensor_model_parallel_world_size", return_value=1)
    @patch("vllm_ascend.ops.mla.get_current_vllm_config")
    @patch("vllm_ascend.ops.mla.AscendMLAAttention")
    @patch("vllm.lora.model_manager.get_punica_wrapper")
    def test_full_path_lora_target_rebinds_projection(
        self, _mock_punica, mock_backend, mock_get_vllm_config, _mock_tp_size
    ):
        target_path = "model.layers.0.self_attn.o_proj"
        lora_config = LoRAConfig(
            max_loras=1,
            max_cpu_loras=1,
            max_lora_rank=8,
            lora_dtype=torch.float32,
            target_modules=[target_path],
        )
        config = mock_get_vllm_config.return_value
        config.model_config.hf_text_config.num_hidden_layers = 1
        config.parallel_config.enable_expert_parallel = False
        config.compilation_config = CompilationConfig()
        config.lora_config = lora_config

        model = nn.Module()
        model.config = PretrainedConfig()
        model.supports_lora = True
        model.packed_modules_mapping = {}
        model.embedding_modules = {}
        model.model = nn.Module()
        model.model.layers = nn.ModuleList([nn.Module()])
        model.model.layers[0].self_attn = self_attn = nn.Module()
        with torch.device("cpu"):
            self_attn.o_proj = RowParallelLinear(
                4, 4, bias=False, params_dtype=torch.float32, disable_tp=True, prefix=target_path
            )
        original_projection = self_attn.o_proj
        modules = MLAModules(
            kv_a_layernorm=nn.Identity(),
            kv_b_proj=nn.Identity(),
            rotary_emb=None,
            fused_qkv_a_proj=None,
            kv_a_proj_with_mqa=None,
            q_a_layernorm=None,
            q_b_proj=nn.Identity(),
            q_proj=None,
            o_proj=original_projection,
            indexer=None,
            is_sparse=False,
            topk_indices_buffer=None,
        )
        self_attn.mla_attn = AscendMultiHeadLatentAttention(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            scale=self.scale,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            mla_modules=modules,
            prefix="model.layers.0.self_attn.mla_attn",
        )

        # Keep each backend's real binding; skip its device-specific setup.
        implementations = []
        for impl_cls in (AscendMLAImpl, AscendSFAImpl):
            impl = impl_cls.__new__(impl_cls)
            impl.q_lora_rank = self.q_lora_rank
            impl._init_projections(mock_backend.call_args.kwargs)
            implementations.append(impl)

        with (
            patch.object(lora_utils, "_all_lora_classes", lora_utils._all_lora_classes),
            patch("vllm.lora.layers.base_linear.envs.VLLM_LORA_ENABLE_DUAL_STREAM", False),
        ):
            refresh_all_lora_classes()
            manager = LoRAModelManager(
                model=model,
                max_num_seqs=1,
                max_num_batched_tokens=8,
                vocab_size=16,
                lora_config=lora_config,
                device=torch.device("cpu"),
                vllm_config=config,
            )

        wrapper = model.get_submodule(target_path)
        self.assertIsInstance(wrapper, AscendRowParallelLinearWithLoRA)
        self.assertIs(wrapper.base_layer, original_projection)
        self.assertIs(self_attn.mla_attn.projections["o_proj"], wrapper)
        for impl in implementations:
            with self.subTest(backend=type(impl).__name__):
                self.assertIs(impl.projections, self_attn.mla_attn.projections)
                self.assertIs(impl.o_proj, wrapper)
        self.assertEqual(manager.modules, {target_path: wrapper})

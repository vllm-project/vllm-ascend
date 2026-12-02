from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from vllm.config import CacheConfig, CompilationConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import ForwardContext
from vllm.model_executor.layers.mla import MLAModules

from tests.ut.base import TestBase
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADSACPImpl, AscendSFADSADCPImpl
from vllm_ascend.attention.indexer import (
    AscendSFAIndexerBackend,
)
from vllm_ascend.attention.sfa_v1 import PreprocessType
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention, IndexerWrapper, mla_forward


class TestAscendSFAIndexerBackend(TestBase):
    def setUp(self):
        super().setUp()
        sharded = patch("vllm_ascend.attention.indexer.enable_sfa_dcp_sharded_indexer", return_value=False)
        sharded.start()
        self.addCleanup(sharded.stop)

    @staticmethod
    def _make_vllm_indexer():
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
        return mock_indexer

    @patch("vllm_ascend.attention.indexer.enable_dsa_cp", return_value=False)
    @patch("vllm_ascend.attention.indexer.get_current_vllm_config")
    @patch("vllm_ascend.attention.indexer.get_ascend_config")
    def test_initialization(self, mock_get_ascend_config, mock_get_vllm_config, _mock_enable_dsa_cp):
        mock_get_ascend_config.return_value.is_sparse_li_c8_layer.return_value = False
        mock_get_ascend_config.return_value.is_sparse_li_c4_layer.return_value = False
        mock_get_vllm_config.return_value.model_config.hf_config.model_type = "deepseek_v32"
        mock_get_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1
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

    @patch("vllm_ascend.attention.indexer.enable_dsa_cp", return_value=False)
    @patch("vllm_ascend.attention.indexer.get_current_vllm_config")
    @patch("vllm_ascend.attention.indexer.get_ascend_config")
    def test_glm_model_type_flags(self, mock_get_ascend_config, mock_get_vllm_config, _mock_enable_dsa_cp):
        mock_get_ascend_config.return_value.is_sparse_li_c8_layer.return_value = False
        mock_get_ascend_config.return_value.is_sparse_li_c4_layer.return_value = False
        mock_get_vllm_config.return_value.model_config.hf_config.model_type = "glm_moe_dsa"
        mock_get_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1

        indexer = AscendSFAIndexerBackend(self._make_vllm_indexer(), qk_rope_head_dim=64)

        self.assertFalse(indexer.is_rope_neox_style)
        self.assertTrue(indexer.use_torch_npu_lightning_indexer)

    @patch("vllm_ascend.attention.indexer.enable_dsa_cp", return_value=False)
    @patch("vllm_ascend.attention.indexer.get_current_vllm_config")
    @patch("vllm_ascend.attention.indexer.get_ascend_config")
    def test_li_c8_dtypes(self, mock_get_ascend_config, mock_get_vllm_config, _mock_enable_dsa_cp):
        mock_get_ascend_config.return_value.is_sparse_li_c8_layer.return_value = True
        mock_get_ascend_config.return_value.is_sparse_li_c4_layer.return_value = False
        mock_get_vllm_config.return_value.model_config.hf_config.model_type = "deepseek_v32"
        mock_get_vllm_config.return_value.parallel_config.prefill_context_parallel_size = 1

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
        indexer.head_dim = 128
        indexer.n_head = 2
        indexer.qk_rope_head_dim = 64
        indexer.is_rope_neox_style = True
        indexer.enable_sparse_li_c8 = False
        indexer.enable_sparse_li_c4 = False
        indexer.use_torch_npu_lightning_indexer = False
        indexer._use_fused_cache_store = False
        indexer._sharded_dcp = False
        indexer._use_fp8_causal_qli = False
        indexer._li_v2_disabled = "model"
        indexer._is_kimi_k31 = False
        indexer._local_topk = False
        indexer.wk_weights_proj = MagicMock(return_value=(torch.zeros(2, 128 + 4), None))
        indexer.wq_b = MagicMock(return_value=(torch.zeros(2, 2 * 128), None))
        indexer.use_pcp = False
        indexer._pcp_active = False
        indexer._is_pcp_decode_sharded = False
        indexer._dsa_cp_active = False
        indexer_k_cache = MagicMock(name="indexer_k_cache")
        indexer.k_cache = SimpleNamespace(kv_cache=(indexer_k_cache,))
        return indexer

    @staticmethod
    def _make_indexer_metadata():
        return SimpleNamespace(
            slot_mapping=MagicMock(name="slot_mapping"),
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

        def _select(*args):
            calls.append("select")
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
        indexer._pcp_active = True
        k_li = torch.arange(8, dtype=torch.float32).view(2, 4)
        k_li_scale = torch.ones(2, 1, dtype=torch.float32)
        slots = torch.tensor([7, 8], dtype=torch.int64)
        gathered_k_li = torch.arange(16, dtype=torch.float32).view(4, 4)
        gathered_scale = torch.full((4, 1), 2.0)
        gathered_slots = torch.tensor([1, 2, 7, 8], dtype=torch.int64)
        indexer_metadata = self._make_indexer_metadata()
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

    def test_gather_cache_inputs_dsa_cp_all_gathers_k(self):
        indexer = self._make_forward_indexer()
        indexer._dsa_cp_active = True
        k_li = MagicMock(name="k_li")
        gathered_k_li = MagicMock(name="gathered_k_li")
        indexer_metadata = self._make_indexer_metadata()

        with (
            patch(
                "vllm_ascend.attention.indexer.all_gather_async",
                return_value=(gathered_k_li, None),
            ) as gather,
            patch("vllm_ascend.attention.indexer.get_tp_group"),
        ):
            out_k, out_scale, out_slots = indexer._gather_cache_inputs(k_li, None, indexer_metadata)

        gather.assert_called_once()
        self.assertIs(gather.call_args.args[0], k_li)
        self.assertIs(out_k, gathered_k_li)
        self.assertIsNone(out_scale)
        self.assertIs(out_slots, indexer_metadata.slot_mapping)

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


@pytest.mark.parametrize(
    "dcp,scenario,expected,reason",
    [
        (1, "bf16", "causal", None),
        (8, "bf16", "window", None),
        (1, "missing-symbol", "postprocess", "missing aclnnLightningIndexerV2"),
        (8, "missing-symbol", "paged", "missing aclnnLightningIndexerV2"),
        (1, "quantized", "postprocess", "quantized_indexer"),
        (8, "custom", "custom", "metadata_selector"),
        (1, "full-graph", "causal", None),
        (1, "runtime-full", "causal", None),
        (1, "padded", "causal", None),
        (1, "old-padding-abi", "postprocess", "missing seqused_q"),
        (8, "A3", "paged", "requires_ascend_950"),
        (8, "workspace", "paged", "sort_workspace_limit"),
        (8, "no-pages", "paged", "no_local_pages"),
        (8, "request-rows", "paged", "missing_request_rows"),
        (8, "kv-layout", "paged", "kv_layout"),
        (8, "skip", "skip", "topk_not_requested"),
        (1, "native-error", "causal", None),
    ],
)
def test_kimi_lightning_indexer_v2_forward_dispatch(monkeypatch, dcp, scenario, expected, reason):
    from vllm_ascend.attention import indexer as module
    from vllm_ascend.attention.context_parallel import sharded_indexer

    quantized = scenario == "quantized"
    graph = dcp > 1 or scenario in ("full-graph", "runtime-full", "old-padding-abi")
    cfg = MagicMock()
    cfg.model_config.hf_config.model_type = "kimi_k31"
    cfg.model_config.dtype = torch.bfloat16
    cfg.model_config.max_model_len = 8192
    cfg.model_config.hf_text_config.index_n_heads = 64
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = dcp
    cfg.parallel_config.cp_kv_cache_interleave_size = 768
    cfg.attention_config.indexer_kv_dtype = "int8" if quantized else "bf16"
    cfg.additional_config = {}
    ascend = MagicMock()
    ascend.is_sparse_li_c8_layer.return_value = quantized
    ascend.is_sparse_li_c4_layer.return_value = False
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(module, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(module, "enable_sfa_dcp_sharded_indexer", lambda: dcp > 1)
    startup_log, forward_log = MagicMock(), MagicMock()
    monkeypatch.setattr(module.logger, "info_once", startup_log)
    monkeypatch.setattr(module.logger, "info", forward_log)

    def probe(*, require_seqused_q=False):
        if scenario == "missing-symbol":
            return "missing aclnnLightningIndexerV2"
        if require_seqused_q and scenario == "old-padding-abi":
            return "missing seqused_q"
        return None

    monkeypatch.setattr(module, "get_lightning_indexer_v2_unavailable_reason", probe)
    size_probe = MagicMock(return_value=1024)
    monkeypatch.setattr(module, "get_lightning_indexer_v2_metadata_size", size_probe)
    if scenario == "workspace":
        monkeypatch.setattr(module, "_BF16_LI_V2_MAX_SORT_ELEMENTS", 1024)
    monkeypatch.setattr(module, "is_950", lambda: scenario != "A3")
    monkeypatch.setattr(module, "enable_dsa_cp", lambda: False)
    monkeypatch.setattr(module, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(module, "get_dcp_group", lambda: SimpleNamespace(world_size=dcp))
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL if graph else CUDAGraphMode.NONE)
    monkeypatch.setattr(module, "get_forward_context", lambda: context)

    backend = AscendSFAIndexerBackend(TestAscendSFAIndexerBackend._make_vllm_indexer(), qk_rope_head_dim=64)
    dtype = torch.int8 if quantized else torch.bfloat16
    key = torch.empty(3, 128, 1, 256 if scenario == "kv-layout" else 128, dtype=dtype)
    if scenario == "kv-layout":
        key = key[..., ::2]
    backend.k_cache.kv_cache = (key, torch.empty(3, 128, 1, 1)) if quantized else (key,)
    query = torch.zeros(2, 64, 128, dtype=dtype)
    weights = torch.ones(2, 64)
    monkeypatch.setattr(backend, "forward_k", MagicMock(return_value=(query[:, 0], None, weights)))
    monkeypatch.setattr(backend, "_forward_q", MagicMock(return_value=(query, None, query.shape)))
    monkeypatch.setattr(backend, "write_cache", MagicMock())
    metadata = TestAscendSFAIndexerBackend._make_indexer_metadata()
    metadata.block_table = torch.tensor([[1, 2]], dtype=torch.int32)
    metadata.query_start_loc = torch.tensor([0, 1 if scenario == "padded" else 2], dtype=torch.int32)
    metadata.actual_seq_lengths_query = metadata.query_start_loc[1:]
    metadata.actual_seq_lengths_key = torch.tensor([4], dtype=torch.int32)
    metadata.local_visible_lengths = torch.tensor([3, 4], dtype=torch.int32)
    metadata.request_rows = None if scenario == "request-rows" else torch.zeros(2, dtype=torch.int32)
    metadata.num_actual_tokens = 1 if scenario == "padded" else 2
    metadata.max_local_indexer_pages = 0 if scenario == "no-pages" else 2
    metadata.first_valid_indexer_page = 1
    metadata.full_graph_mode = graph and scenario != "runtime-full"
    selectors = {name: MagicMock() for name in ("causal", "window", "paged", "postprocess", "custom")}
    ids = torch.empty(2, 1, 2048, dtype=torch.int32)
    scores = torch.empty_like(ids, dtype=torch.float32)
    for name, selector in selectors.items():
        selector.return_value = (ids, scores) if name in ("causal", "window", "paged") else ids
    metadata.topk_selector = selectors["custom"] if scenario == "custom" else None
    monkeypatch.setattr(torch.ops._C_ascend, "npu_lightning_indexer_v2_metadata", MagicMock(), raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_lightning_indexer_v2", selectors["causal"], raising=False)
    monkeypatch.setattr(module, "lightning_indexer_v2_candidates", selectors["window"])
    plan = SimpleNamespace(windows=3)
    monkeypatch.setattr(backend, "_get_bf16_li_v2_plan", MagicMock(return_value=plan))
    monkeypatch.setattr(module, "bf16_paged_indexer_candidates", selectors["paged"])
    monkeypatch.setattr(module.DeviceOperator, "indexer_select_post_process", selectors["postprocess"])
    merge = MagicMock(return_value=ids)
    monkeypatch.setattr(sharded_indexer, "distributed_topk", merge)
    disabled = scenario in ("missing-symbol", "quantized", "A3")
    assert startup_log.call_args.args[1] == ("disabled" if disabled else "eligible")
    assert size_probe.call_count == int(not disabled)
    assert startup_log.call_args.args[-1] == (None if disabled else 1024)
    if scenario == "native-error":
        selectors["causal"].side_effect = RuntimeError("native launch failed")
        with pytest.raises(RuntimeError, match="native launch failed"):
            backend(query, query, query, metadata)
        assert [call.args[1] for call in forward_log.call_args_list] == ["enter_causal"]
        selectors["postprocess"].assert_not_called()
        return
    for _ in range(2):
        out = backend(query, query, query, metadata, compute_topk=scenario != "skip")
        assert out is (None if scenario == "skip" else ids)
    assert [name for name, selector in selectors.items() if selector.called] == (
        [] if expected == "skip" else [expected]
    )
    decisions = [(call.args[1], call.args[2]) for call in forward_log.call_args_list]
    if expected in ("window", "causal"):
        padded = graph and dcp == 1 or scenario == "padded"
        suffix = "dcp_windows" if dcp > 1 else ("causal_padded" if padded else "causal")
        assert decisions == [("enter_" + suffix, None), ("dispatched_" + suffix, None)]
        if expected == "causal":
            assert ("seqused_q" in selectors["causal"].call_args.kwargs) == padded
        else:
            selectors["window"].assert_called_with(query, weights, key, plan, 2048, for_dcp_merge=True)
            dispatched = forward_log.call_args
            assert "windows=3 scorer_calls=1" in dispatched.args[0] % dispatched.args[1:]
    else:
        route = {
            "custom": "custom_selector",
            "skip": "skip_topk",
            "paged": "bf16_paged_fallback",
            "postprocess": "device_postprocess",
        }[expected]
        assert decisions == [(route, reason)]
    assert merge.called == (expected in ("window", "paged"))
    if merge.called:
        assert merge.call_args.args[:2] == (ids, scores)
        assert merge.call_args.kwargs["input_sorted"]


@pytest.mark.parametrize(
    "dcp,query_ends,key_lengths,rows,used_q",
    [
        (1, [30, 90], [48, 60], 90, None),
        (1, [2, 5, 7], [14, 21, 0], 8, [2, 3, 0]),
        (8, [1, 2], [4, 5], 2, None),
    ],
)
def test_kimi_fp8_pd_indexer_dispatch(monkeypatch, dcp, query_ends, key_lengths, rows, used_q):
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

    from vllm_ascend.attention import indexer as module
    from vllm_ascend.attention.context_parallel import sharded_indexer

    cfg = MagicMock()
    cfg.model_config.hf_config = SimpleNamespace(model_type="kimi_k31")
    cfg.model_config.hf_text_config = SimpleNamespace(index_n_heads=32, index_topk=2048)
    cfg.model_config.dtype = torch.bfloat16
    cfg.model_config.max_model_len = 131072
    cfg.parallel_config.decode_context_parallel_size = dcp
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.cp_kv_cache_interleave_size = 1664
    cfg.cache_config.cache_dtype = cfg.attention_config.indexer_kv_dtype = "fp8"
    cfg.kv_transfer_config.kv_connector = "MooncakeConnectorV2"
    cfg.kv_transfer_config.kv_role = "kv_producer" if dcp == 1 else "kv_consumer"
    ascend = MagicMock()
    ascend.is_sparse_li_c8_layer.return_value = True
    ascend.is_sparse_li_c4_layer.return_value = False
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(module, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(module, "is_950", lambda: True)
    monkeypatch.setattr(module, "enable_sfa_dcp_sharded_indexer", lambda: dcp > 1)
    monkeypatch.setattr(module, "enable_dsa_cp", lambda: False)
    monkeypatch.setattr(module, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(module, "get_dcp_group", lambda: SimpleNamespace(world_size=dcp))
    monkeypatch.setitem(STR_DTYPE_TO_TORCH_DTYPE, "fp8", torch.float8_e4m3fn)
    graph = dcp > 1 or used_q is not None
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL if graph else CUDAGraphMode.NONE)
    monkeypatch.setattr(module, "get_forward_context", lambda: context)
    indexer = TestAscendSFAIndexerBackend._make_vllm_indexer()
    indexer.n_head = 32
    layer = AscendSFAIndexerBackend(indexer, qk_rope_head_dim=0)
    key = torch.empty((3, 128, 1, 128), dtype=torch.float8_e4m3fn)
    key_scale = torch.empty((3, 128, 1, 1))
    layer.k_cache.kv_cache = (key, key_scale)
    query = torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn)
    q_scale = torch.ones(rows * 32)
    weights = torch.ones(rows, 160, dtype=torch.bfloat16)[:, 128:]
    monkeypatch.setattr(layer, "forward_k", lambda *args: (query[:, 0], None, weights))
    monkeypatch.setattr(layer, "_forward_q", lambda *args: (query.flatten(0, 1), q_scale, query.shape))
    monkeypatch.setattr(layer, "write_cache", MagicMock())

    meta = TestAscendSFAIndexerBackend._make_indexer_metadata()
    meta.query_start_loc = torch.tensor([0, *query_ends], dtype=torch.int32)
    meta.actual_seq_lengths_query = meta.query_start_loc[1:]
    meta.actual_seq_lengths_key = torch.tensor(key_lengths, dtype=torch.int32)
    meta.block_table = torch.arange(len(query_ends), dtype=torch.int32).view(-1, 1)
    meta.num_actual_tokens = sum(used_q) if used_q is not None else rows
    meta.full_graph_mode = graph
    meta.qli_dcp_args = None
    if dcp > 1:
        meta.qli_dcp_args = dict(
            cp_world=dcp, cp_rank=0, cp_interleave=1664, global_seq_lens=meta.actual_seq_lengths_key
        )
    meta.qli_metadata_group_id = None
    meta.seq_lens = meta.actual_seq_lengths_key

    indices = torch.empty((rows, 1, 2048), dtype=torch.int32)
    build = MagicMock()
    single = MagicMock(return_value=indices)
    sharded = MagicMock(return_value=(indices, torch.empty_like(indices, dtype=torch.bfloat16)))
    merge = MagicMock(return_value=indices)
    monkeypatch.setattr(module.DeviceOperator, "build_indexer_local_metadata", build)
    monkeypatch.setattr(module.DeviceOperator, "indexer_select_fp8_causal", single, raising=False)
    monkeypatch.setattr(module.DeviceOperator, "indexer_select_dcp_candidates", sharded)
    monkeypatch.setattr(sharded_indexer, "distributed_topk", merge)
    route = MagicMock()
    monkeypatch.setattr(module.logger, "info", route)

    assert layer(query, query, query, meta) is indices
    if dcp > 1:
        single.assert_not_called()
        sharded.assert_called_once()
        assert sharded.call_args.kwargs["cp_world"] == dcp
        merge.assert_called_once()
        assert route.call_args.args[1] == "quantized_dcp"
        return

    sharded.assert_not_called()
    merge.assert_not_called()
    single.assert_called_once()
    assert route.call_args.args[1] == "fp8_causal"
    args = single.call_args.args
    assert args[0].shape == query.shape and args[0].data_ptr() == query.data_ptr()
    assert args[2] is key and args[3] is key_scale and args[4] is meta.block_table
    torch.testing.assert_close(args[5], torch.tensor([0, *query_ends[:-1], rows], dtype=torch.int32))
    torch.testing.assert_close(args[6], meta.actual_seq_lengths_key)
    call_used_q = single.call_args.kwargs.get("seqused_q")
    if used_q is None:
        assert call_used_q is None
    else:
        torch.testing.assert_close(call_used_q, torch.tensor(used_q, dtype=torch.int32))
    assert single.call_args.kwargs["qli_metadata"] is build.return_value
    assert build.call_args.kwargs["causal"] is True
    assert build.call_args.kwargs.get("seqused_q") is call_used_q


class TestIndexerWrapper(TestBase):
    @patch("vllm_ascend.ops.mla.AscendSFAIndexerBackend")
    def test_constructs_backend_and_delegates_sfa_interface(self, mock_backend_cls):
        vllm_indexer = MagicMock(name="vllm_indexer")
        wrapper = IndexerWrapper(vllm_indexer, qk_rope_head_dim=64)

        mock_backend_cls.assert_called_once_with(vllm_indexer, 64)
        self.assertIs(wrapper.impl, mock_backend_cls.return_value)
        self.assertIs(wrapper.k_cache, wrapper.impl.k_cache)

        wrapper("hidden", "q_c", "k_hidden", "meta", False)
        wrapper.impl.assert_called_once_with("hidden", "q_c", "k_hidden", "meta", False, attn_q_gather_handle=None)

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

        with patch("vllm_ascend.ops.mla.AscendMLAAttention", return_value=mock_mla_attn):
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
            )

            self.assertEqual(attn.tp_size, 2)
            self.assertIsNotNone(attn.mla_attn)

    @patch("vllm_ascend.ops.mla.IndexerWrapper")
    @patch("vllm_ascend.ops.mla.get_current_vllm_config")
    @patch("vllm_ascend.ops.mla.get_tensor_model_parallel_world_size")
    def test_marks_layers_only_when_fused_preprocess_type_resolved(
        self, mock_tp_size, mock_get_vllm_config, mock_indexer_cls
    ):
        for resolved_type, should_mark in ((PreprocessType.MLAPO, True), (None, False)):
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


class _DerivedDSACPImpl(AscendSFADSACPImpl):
    pass


@pytest.mark.parametrize(
    "impl_cls,expected", [(AscendSFADSACPImpl, True), (_DerivedDSACPImpl, True), (AscendSFADSADCPImpl, False)]
)
def test_sp_input_capability_follows_backend_layout_contract(impl_cls, expected):
    impl = impl_cls.__new__(impl_cls)
    impl.o_proj = SimpleNamespace(custom_op=None, reduce_results=False)
    wrapper = AscendMultiHeadLatentAttention.__new__(AscendMultiHeadLatentAttention)
    nn.Module.__init__(wrapper)
    wrapper.tp_size = 2
    wrapper.output_token_shard_size = 1
    wrapper.qk_rope_head_dim = 2
    wrapper.mla_attn = SimpleNamespace(impl=impl)
    assert wrapper.supports_sequence_parallel_input is expected


@pytest.mark.parametrize("backend_supports", [False, True])
@pytest.mark.parametrize("output_token_shard_size", [1, 2])
@pytest.mark.parametrize("custom_projection", [False, True])
@pytest.mark.parametrize("reduce_results", [False, True])
def test_sp_interface_requires_same_token_layout(
    backend_supports, output_token_shard_size, custom_projection, reduce_results
):
    wrapper = AscendMultiHeadLatentAttention.__new__(AscendMultiHeadLatentAttention)
    nn.Module.__init__(wrapper)
    wrapper.output_token_shard_size = output_token_shard_size
    wrapper.mla_attn = SimpleNamespace(
        impl=SimpleNamespace(
            supports_sequence_parallel_input=backend_supports,
            o_proj=SimpleNamespace(custom_op=object() if custom_projection else None, reduce_results=reduce_results),
        )
    )
    assert wrapper.supports_sequence_parallel_input is (
        backend_supports and output_token_shard_size == 1 and not custom_projection and not reduce_results
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sp_wrapper_preserves_local_shape_and_dtype(dtype):
    wrapper = AscendMultiHeadLatentAttention.__new__(AscendMultiHeadLatentAttention)
    nn.Module.__init__(wrapper)
    wrapper.hidden_size = 3
    wrapper.prefix = "layer"
    hidden = torch.ones(2, 3, dtype=dtype)
    with patch("vllm_ascend.ops.mla.torch.ops.vllm.mla_forward") as forward:
        output = wrapper.forward_sequence_parallel(torch.arange(4), hidden, output_scale=0.5)
    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype
    forward.assert_called_once_with(hidden, output, "layer", True, 4, 0.5)


@pytest.mark.parametrize("num_decode_tokens", [0, 4])
@pytest.mark.parametrize("output_scale", [0.5, 1.0])
def test_mla_sp_input_keeps_prefill_and_mixed_local(num_decode_tokens, output_scale):
    hidden = torch.ones(4, 3, dtype=torch.bfloat16)
    output = torch.empty_like(hidden)
    metadata = SimpleNamespace(
        num_decode_tokens=num_decode_tokens,
        num_input_tokens=14,
        dsa_cp_context=SimpleNamespace(num_tokens=14, num_tokens_pad=16),
    )
    impl = SimpleNamespace(forward=MagicMock())
    impl.forward.side_effect = lambda _layer, x, _cache, _meta, out, **kw: out.copy_((x + 1) * kw["output_scale"])
    wrapper = SimpleNamespace(tp_size=4, mla_attn=SimpleNamespace(impl=impl, layer_name="attn", kv_cache=()))
    context = SimpleNamespace(no_compile_layers={"layer": wrapper}, attn_metadata={"attn": metadata})
    with (
        patch("vllm_ascend.ops.mla.get_forward_context", return_value=context),
        patch("vllm.distributed.tensor_model_parallel_all_gather") as gather,
        patch("torch.distributed.reduce_scatter_tensor") as scatter,
    ):
        mla_forward(hidden, output, "layer", True, 14, output_scale)
    torch.testing.assert_close(output, (hidden + 1) * output_scale)
    assert impl.forward.call_args.kwargs["input_is_sequence_parallel"] is True
    gather.assert_not_called()
    scatter.assert_not_called()


def test_mla_sp_rejects_inconsistent_model_metadata_without_communication():
    hidden = torch.ones(2, 3, dtype=torch.bfloat16)
    output = torch.empty_like(hidden)
    metadata = SimpleNamespace(num_input_tokens=4, dsa_cp_context=SimpleNamespace(num_tokens=4, num_tokens_pad=4))
    impl = SimpleNamespace(forward=MagicMock())
    wrapper = SimpleNamespace(
        tp_size=2, hidden_size=3, mla_attn=SimpleNamespace(impl=impl, layer_name="attn", kv_cache=())
    )
    context = SimpleNamespace(no_compile_layers={"layer": wrapper}, attn_metadata={"attn": metadata})
    with (
        patch("vllm_ascend.ops.mla.get_forward_context", return_value=context),
        patch("vllm.distributed.tensor_model_parallel_all_gather") as gather,
        patch("torch.distributed.reduce_scatter_tensor") as scatter,
        pytest.raises(RuntimeError, match="model/attention token count mismatch"),
    ):
        mla_forward(hidden, output, "layer", True, 3)
    impl.forward.assert_not_called()
    gather.assert_not_called()
    scatter.assert_not_called()


@pytest.mark.parametrize("has_metadata", [False, True])
def test_mla_default_dispatch_preserves_existing_backend_interface(has_metadata):
    hidden = torch.ones(2, 3)
    output = torch.empty_like(hidden)
    metadata = object() if has_metadata else None
    impl = SimpleNamespace(forward=MagicMock())
    wrapper = SimpleNamespace(mla_attn=SimpleNamespace(impl=impl, layer_name="attn", kv_cache=()))
    context = SimpleNamespace(no_compile_layers={"layer": wrapper}, attn_metadata={"attn": metadata})
    with patch("vllm_ascend.ops.mla.get_forward_context", return_value=context):
        mla_forward(hidden, output, "layer")
    impl.forward.assert_called_once_with("attn", hidden, (), metadata, output)


@pytest.mark.parametrize("profiling", [False, True])
@pytest.mark.parametrize("turboquant", [False, True])
def test_mla_sp_no_metadata_keeps_zero_output_local(profiling, turboquant):
    hidden = torch.ones(2, 3, dtype=torch.bfloat16)
    output = torch.empty_like(hidden)
    impl = AscendSFADSACPImpl.__new__(AscendSFADSACPImpl)
    impl.enable_sparse_sfa_turboquant = turboquant
    impl.turboquant = SimpleNamespace(_initialize=MagicMock()) if turboquant else None
    wrapper = SimpleNamespace(
        tp_size=2, hidden_size=3, mla_attn=SimpleNamespace(impl=impl, layer_name="attn", kv_cache=())
    )
    context = SimpleNamespace(no_compile_layers={"layer": wrapper}, attn_metadata=None, in_profile_run=profiling)
    with (
        patch("vllm_ascend.ops.mla.get_forward_context", return_value=context),
        patch("vllm_ascend.attention.sfa_v1.oproj_tp_enable", return_value=False),
        patch("vllm.distributed.tensor_model_parallel_all_gather") as gather,
        patch("torch.distributed.reduce_scatter_tensor", side_effect=lambda out, x, **kw: out.copy_(x[:2])) as scatter,
    ):
        mla_forward(hidden, output, "layer", True, 3)
    torch.testing.assert_close(output, torch.zeros_like(hidden))
    gather.assert_not_called()
    scatter.assert_not_called()
    if turboquant:
        assert impl.turboquant is not None
        impl.turboquant._initialize.assert_called_once_with(hidden.device)

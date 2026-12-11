# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend import utils
from vllm_ascend.attention import dsa_v41
from vllm_ascend.models.deepseek_v41 import indexer


class TestV41MQADecode(TestCase):
    def test_nonempty_decode_selects_shared_topk(self):
        prefix = "model.layers.0.self_attn.indexer.k_cache"
        positions = torch.tensor([7])
        shared = SimpleNamespace(topk_indices=torch.zeros(2, 512, dtype=torch.int32), topk_lengths=None)
        output = shared.topk_indices[: positions.numel()]
        attn = SimpleNamespace(shared_state=shared, indexer=SimpleNamespace(mqa_context=16384, select_projected=Mock()))
        swa = SimpleNamespace(
            num_actual_reqs=1, num_decodes=1, num_prefills=0, flat_slot_mapping=positions, flashmla_mqa_plans=None
        )
        cache = SimpleNamespace(max_cache_seq_len=8, storage_block_size=64)
        metadata = SimpleNamespace(swa=swa, indexer=SimpleNamespace(cache=cache))
        query = torch.zeros(1, 32, 64, dtype=torch.uint8)
        prepared = dsa_v41.DeepseekV41PreparedIndexer(
            query=query,
            quantized_query=query,
            query_scale=torch.ones(1, 32, 4, dtype=torch.uint8),
            weights=torch.ones(1, 32),
        )
        raw = torch.zeros(2, 64 * 68, dtype=torch.uint8)
        planes = raw[:, : 64 * 64].view(2, 64, 1, 64), raw[:, 64 * 64 :].view(2, 64, 1, 4)
        context = SimpleNamespace(
            no_compile_layers={prefix: SimpleNamespace(kv_cache=planes)},
            cudagraph_runtime_mode=dsa_v41.CUDAGraphMode.NONE,
        )
        impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
        impl.use_deepselect_indexer = True
        impl.index_k_source_prefix = prefix
        impl.topology = SimpleNamespace(candidate_block_size=8)
        for ratio in (1, 2):
            with self.subTest(ratio=ratio):
                impl.role = SimpleNamespace(
                    has_long_context=True,
                    is_index_source=True,
                    compress_ratio=ratio,
                    layer_idx=0,
                    is_candidate_source=ratio == 1,
                    uses_candidate_filter=False,
                )
                with (
                    patch.object(dsa_v41, "get_forward_context", return_value=context),
                    patch.object(indexer, "select_c1_mqa", autospec=True, return_value=output) as c1,
                    patch.object(indexer, "select_c2_mqa", autospec=True, return_value=output) as c2,
                ):
                    selected = impl._select_sparse_indices(attn, positions, metadata, prepared_indexer=prepared)
                self.assertIs(selected, output)
                if ratio == 1:
                    c1.assert_called_once()
                    self.assertIs(c1.call_args.args[-1], shared)
                    c2.assert_not_called()
                else:
                    c2.assert_called_once()
                    passed_output = c2.call_args.args[-2]
                    self.assertEqual(passed_output.shape, output.shape)
                    self.assertEqual(passed_output.data_ptr(), output.data_ptr())
                    c1.assert_not_called()
                attn.indexer.select_projected.assert_not_called()

    def test_graph_registers_indexer_task_once_without_context_parallelism(self):
        builder = dsa_v41.AscendDSAV41IndexerMetadataBuilder.__new__(dsa_v41.AscendDSAV41IndexerMetadataBuilder)
        text = dict(
            compress_ratios=[2],
            num_hidden_layers=1,
            index_source_layer_ids=[0],
            candidate_source_layer_id=-1,
            index_n_heads=32,
            index_topk=512,
        )
        parallel = SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        )
        builder.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=16384, hf_text_config=text),
            parallel_config=parallel,
            cache_config=SimpleNamespace(block_size=128),
            kernel_config=SimpleNamespace(sparse_indexer_topk_backend="deep_select"),
        )
        builder._device_metadata_tasks = ()
        positions = torch.tensor([7])
        metadata = {
            "layer.swa_cache": SimpleNamespace(
                positions=positions, flat_slot_mapping=positions, flashmla_mqa_plans=None
            ),
            "layer.indexer.k_cache": SimpleNamespace(
                global_metadata=None,
                num_input_tokens=1,
                num_reqs=1,
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                cache_seq_lens=torch.tensor([4], dtype=torch.int32),
                block_table=torch.tensor([[0]], dtype=torch.int32),
                compress_ratio=2,
                storage_block_size=64,
            ),
        }
        for in_graph, pcp, dcp, should_register in (
            (True, 1, 1, True),
            (False, 1, 1, False),
            (True, 2, 1, False),
            (True, 1, 2, False),
        ):
            with self.subTest(in_graph=in_graph, pcp=pcp, dcp=dcp):
                builder._device_metadata_in_graph = in_graph
                parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size = pcp, dcp
                prepared_ids: set[int] = set()
                with (
                    patch.object(utils, "_has_deepgemm_mqa", return_value=True),
                    patch.object(utils, "_supports_deepselect_outputs", return_value=True),
                ):
                    for _ in range(2):
                        builder.prepare_step_metadata(metadata, ["layer.indexer.k_cache"], 1, prepared_ids)
                tasks = builder.take_device_metadata_tasks()
                expected = [(dsa_v41.DeviceMetadataStage.INDEXER, id(builder))] if should_register else []
                self.assertEqual([(task.stage, task.group_id) for task in tasks], expected)

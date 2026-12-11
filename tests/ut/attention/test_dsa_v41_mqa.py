# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend import utils
from vllm_ascend.attention import dsa_v41
from vllm_ascend.models.deepseek_v41 import indexer
from vllm_ascend.third_party import deepgemm


class TestV41MQAPrefill(TestCase):
    def test_prefill_respects_page_order_causal_bounds_and_request_local_indices(self):
        key = torch.arange(12, dtype=torch.uint8).view(3, 4, 1, 1).expand(3, 4, 1, 64)
        key_scale = torch.zeros(3, 4, 1, 4, dtype=torch.uint8)
        metadata = SimpleNamespace(
            num_actual_reqs=3,
            query_start_loc_cpu=torch.tensor([0, 2, 3, 4]),
            seq_lens_cpu=torch.tensor([12, 4, 1]),
            block_table=torch.tensor([[2, 0], [1, -1], [-1, -1]], dtype=torch.int32),
            storage_block_size=4,
            compress_ratio=2,
        )
        shared = SimpleNamespace(
            topk_indices=torch.empty(4, 2, dtype=torch.int32),
            topk_lengths=torch.empty(4, 1, dtype=torch.int32),
            candidates=torch.empty(4, 1, 8, dtype=torch.int32),
        )
        seen = []

        def dense_mqa(q, kv, weights, starts, ends, width):
            self.assertEqual(q[0].dtype, torch.int8)
            self.assertEqual(q[1].dtype, torch.int16)
            self.assertEqual(weights.dtype, torch.bfloat16)
            self.assertEqual(starts.tolist(), [0])
            seen.append((kv[0][:, 0].tolist(), ends.tolist()))
            scores = torch.zeros(1, width, dtype=torch.bfloat16)
            scores[:, : kv[0].shape[0]] = kv[0][:, 0]
            return scores

        def topk(scores, valid, output):
            for row, length in enumerate(valid.tolist()):
                output[row].fill_(-1)
                count = min(length, output.shape[1])
                output[row, :count] = scores[row, :length].topk(count).indices

        with (
            patch.object(deepgemm, "load_deepgemm", return_value=SimpleNamespace(fp8_fp4_mqa_logits=dense_mqa)),
            patch.object(indexer, "_topk", side_effect=topk),
            patch.object(indexer, "_PREFILL_MAX_QUERY_CHUNK", 1),
        ):
            selected = indexer.select_prefill_mqa(
                (key, key_scale),
                torch.zeros(4, 32, 64, dtype=torch.uint8),
                torch.zeros(4, 32, 4, dtype=torch.uint8),
                torch.ones(4, 32),
                torch.tensor([10, 11, 3, 0]),
                metadata,
                shared,
                produce_candidates=False,
                use_candidates=False,
                block_size=8,
            )

        self.assertEqual(seen, [([8, 9, 10, 11, 0, 1], [5]), ([8, 9, 10, 11, 0, 1], [6]), ([4, 5], [2])])
        self.assertEqual(selected.tolist(), [[3, 2], [3, 2], [1, 0], [-1, -1]])
        self.assertEqual(shared.topk_lengths.tolist(), [[2], [2], [2], [0]])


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

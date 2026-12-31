# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata, QLIMetadataConfig
from vllm_ascend.attention.tree_attention.common_tree import TreeSpecConfig, ancestor_mask
from vllm_ascend.attention.tree_attention.dsa_layout import PAGE, index_rows, indexer_scratch_blocks
from vllm_ascend.attention.tree_attention.sfa_tree import SFATreeMetadataBuilder
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.triton.spec_decode.tree import dsa_tree


class TestGlmTree(unittest.TestCase):
    def test_validate_glm(self):
        hf = NS(index_topk=2048, index_head_dim=128)
        config = NS(
            model_config=NS(dtype=torch.bfloat16, hf_text_config=hf),
            cache_config=NS(block_size=128),
            attention_config=NS(indexer_kv_dtype="fp8"),
            parallel_config=NS(max_dcp_size=1),
            kv_transfer_config=None,
        )
        tree = TreeSpecConfig(budget=16)
        with patch("vllm_ascend.attention.tree_attention.common_tree.get_current_hardware_profile") as profile:
            profile.return_value = get_hardware_profile(AscendDeviceType.A5)
            tree._validate_glm(config, 15)
            for obj, field, value, error in (
                (hf, "index_topk", 1024, "Top-2048"),
                (hf, "index_head_dim", 64, "index_head_dim"),
                (config.cache_config, "block_size", 64, "cache blocks"),
                (config.attention_config, "indexer_kv_dtype", "int8", "indexer_kv_dtype"),
                (config.parallel_config, "max_dcp_size", 2, "unsharded"),
                (config, "kv_transfer_config", object(), "KV transfer"),
            ):
                with (
                    self.subTest(field=field),
                    patch.object(obj, field, value),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    tree._validate_glm(config, 15)
            with self.assertRaisesRegex(ValueError, "two draft levels"):
                TreeSpecConfig(budget=17, candidate_size=16)._validate_glm(config, 1)
            with TemporaryDirectory() as tmp:
                head = Path(tmp) / "head.safetensors"
                standalone = TreeSpecConfig(draft_lm_head=str(head))
                with self.assertRaisesRegex(ValueError, "draft_lm_head"):
                    standalone._validate_glm(config, 15)
                head.touch()
                standalone._validate_glm(config, 15)
            profile.return_value = get_hardware_profile(AscendDeviceType.A3)
            with self.assertRaisesRegex(ValueError, "A5 FP8 indexer"):
                tree._validate_glm(config, 15)

    def test_mixed_index_rows(self):
        rows = index_rows([3, 6, 1, 2], [False, True, False, False], 8, torch.device("cpu"), tree_width=4)
        # A prefill consumes six query tokens but only one indexer row.
        self.assertEqual(
            rows.tolist(),
            [
                [0, 0, 1, 3],
                [0, 1, 2, 3],
                [0, 2, 3, 3],
                [1, -1, 9, 6],
                [2, -1, 10, 1],
                [3, 0, 11, 2],
                [3, 1, 12, 2],
                [0, -1, 12, 0],
            ],
        )
        with self.assertRaisesRegex(ValueError, "verification width"):
            index_rows([5], [False], 0, torch.device("cpu"), tree_width=4)
        with self.assertRaisesRegex(ValueError, "fewer slots"):
            index_rows([3], [False], 2, torch.device("cpu"), tree_width=4)

    def test_ancestor_mask_isolates_siblings_and_requests(self):
        parents = torch.tensor([[-1, 0, 0, 1, 2], [-1, 0, 1, 2, 3]], dtype=torch.int32)
        nodes = torch.arange(5)
        mask = ancestor_mask(parents, nodes)
        self.assertEqual(mask[0, 3].tolist(), [True, True, False, True, False])
        self.assertEqual(mask[0, 4].tolist(), [True, False, True, False, True])
        torch.testing.assert_close(mask[1], torch.ones((5, 5), dtype=torch.bool).tril())
        torch.testing.assert_close(mask[0], ancestor_mask(parents[0], nodes))

    def test_padded_capture_and_replay(self):
        # Width 17 under TP8, a larger mixed bucket and an exact bucket.
        for requests, padded in [(1, 24), (4, 72), (1, 64), (1, 17)]:
            with self.subTest(requests=requests, padded=padded):
                self._check_bucket(requests, padded)

    def _check_bucket(self, requests, padded):
        config = NS(
            additional_config={"tree_spec_config": {"budget": 16}},
            speculative_config=NS(num_speculative_tokens=15),
            scheduler_config=NS(max_num_seqs=requests),
        )
        builder = SFATreeMetadataBuilder(config, torch.device("cpu"))
        live = requests * 17
        batch = NS(
            num_reqs=requests,
            num_scheduled_tokens=np.full(requests, 17),
            num_tokens_after_padding=padded,
            has_prefill=False,
            is_prefilling_np=np.zeros(requests, dtype=bool),
            is_dummy=False,
            spec_tree_parents=torch.zeros((requests, 17), dtype=torch.int32),
            seq_lens=torch.full((requests,), 17, dtype=torch.int32),
        )
        meta = AscendSFAIndexerMetadata(
            num_actual_tokens=live,
            slot_mapping=torch.arange(live),
            seq_lens=batch.seq_lens,
            cum_query_lens=batch.seq_lens.cumsum(0),
            block_table=torch.ones((requests, 1), dtype=torch.int32),
            sin=torch.empty(0),
            cos=torch.empty(0),
            block_size=PAGE,
        )
        pages = 2 + indexer_scratch_blocks(config)
        cache = torch.empty(pages, dtype=torch.int32), torch.empty(pages)
        indexer = NS(
            k_cache=NS(prefix="idx"),
            n_head=32,
            head_dim=128,
            enable_sparse_li_c8=True,
            enable_sparse_li_c4=False,
            select_local_topk=lambda *args: torch.empty((padded, 2048), dtype=torch.int32),
        )

        def write_lengths(rows, mask, seq, table, first_page, ends, lengths, *args, **kwargs):
            ends.copy_(rows[:, 2])
            lengths.copy_(rows[:, 3])

        with (
            patch.object(dsa_tree, "_index_plan_kernel") as plan,
            patch.object(dsa_tree, "_stage_keys_kernel") as stage,
            patch.object(dsa_tree, "_restore_topk_kernel"),
            patch.object(DeviceOperator, "get_indexer_metadata_op", return_value=lambda **kw: kw["seqused_k"]),
        ):
            plan.__getitem__.return_value.side_effect = write_lengths
            for capture in (True, False):
                mode = CUDAGraphMode.NONE if capture else CUDAGraphMode.FULL
                step = builder.prepare_step(batch, mode, 2, {"idx": cache}, for_capture=capture)
                step.prepare_qli("idx", meta, QLIMetadataConfig(32, 128, 1))
                meta.topk_selector(None, None, indexer, meta, torch.empty(0))
                # Capture must launch enough writers for replay, even though every dummy node is -1.
                self.assertEqual(stage.__getitem__.call_args.args[0], (live,))
                self.assertEqual(step.inputs.seq_lens.numel(), padded)
                if capture:
                    captured = step.inputs
                    self.assertEqual(captured.query_start_loc[-1].item(), padded)
                else:
                    self.assertEqual(captured.metadata.data_ptr(), step.inputs.metadata.data_ptr())
                    self.assertEqual(captured.query_start_loc.tolist(), [*range(live + 1), *([live] * (padded - live))])
                    self.assertEqual(captured.metadata.tolist(), [17] * live + [0] * (padded - live))
            with self.assertRaisesRegex(ValueError, "Insufficient private"):
                dsa_tree.stage_index_keys_((cache[0][:-1], cache[1]), meta.topk_selector.plan, 2, live)

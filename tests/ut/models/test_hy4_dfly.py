# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.models.hy_v4.config import HYV4VLConfig
from vllm_ascend.models.hy_v4.dfly_config import HYV4DFlySpeculatorConfig, derive_dfly_config
from vllm_ascend.models.hy_v4.dfly_indices import DFlyQueryBlock, build_reuse_indices
from vllm_ascend.worker.v2.spec_decode.hy4_dfly import AscendHY4DFlySpeculator


class TestHY4DFly(TestCase):
    def test_root_dfly_config_is_distinct_from_preview_mtp_and_target(self):
        target = HYV4VLConfig(
            text_config={"num_hidden_layers": 78},
            dfly_num_hidden_layers=2,
            dfly_mask_token_id=120009,
            dfly_target_index_layer=[61, 65],
            dfly_target_kv_layers=[61, 65],
            quantization_config={"format": "float-quantized"},
        )
        before = deepcopy(target.to_dict())
        draft = derive_dfly_config(target, target_config=target)
        self.assertEqual(draft.architectures, ["HYV4DFlyModel"])
        self.assertEqual(draft.num_hidden_layers, 2)
        self.assertEqual(draft.mlp_layer_types, ["dense", "dense"])
        self.assertFalse(draft.enable_ihc)
        self.assertEqual(draft.n_routed_experts, 0)
        self.assertEqual(draft.dflash_config, {"mask_token_id": 120009, "causal": True})
        self.assertEqual(target.to_dict(), before)
        self.assertFalse(HYV4DFlySpeculatorConfig(SimpleNamespace()).uses_aux_hidden_states)
        for field, value in (
            ("dfly_target_kv_layers", [61, 61]),
            ("dfly_target_index_layer", [78, 65]),
            ("dfly_enable_ihc", True),
            ("dfly_attn_causal", False),
        ):
            with self.subTest(field=field):
                invalid = deepcopy(target)
                setattr(invalid, field, value)
                with self.assertRaises(ValueError):
                    derive_dfly_config(invalid, target_config=invalid)

    def test_reuse_indices_preserve_history_multiplicity_and_causal_query_block(self):
        selected = torch.tensor([[0, 3, 3, -1, 7, 10], [2, -1, 0, -1, -1, -1]], dtype=torch.int32)
        out = torch.full((9, 16), 999, dtype=torch.int32)
        build_reuse_indices(selected, torch.tensor([8, 2]), 3, 2, torch.tensor([True, False]), out)
        for query in range(3):
            expected = [0, 3, 3, 6, 7] + list(range(8, 9 + query))
            self.assertEqual(out[query, : len(expected)].tolist(), expected)
            self.assertTrue(torch.all(out[query, len(expected) :] == -1))
        self.assertTrue(torch.all(out[3:6] == -1))
        # Rows beyond this batch are not read by this operation.
        self.assertTrue(torch.all(out[6:] == 999))

    def test_anchor_rows_follow_accepted_context_and_keep_each_layer_snapshot(self):
        spec = AscendHY4DFlySpeculator.__new__(AscendHY4DFlySpeculator)
        spec.num_query_per_req = 3
        spec.hidden_states = torch.arange(16).reshape(8, 2).float()
        spec.input_buffers = SimpleNamespace(
            positions=torch.tensor([7, 8, 9, 12, 13, 14]), is_padding=torch.zeros(6, dtype=torch.bool)
        )
        spec.model = SimpleNamespace(
            config=SimpleNamespace(target_index_layer=[61, 65], context_local_window=None),
            model=SimpleNamespace(topk_indices=torch.full((2, 6, 8), -1, dtype=torch.int32)),
        )
        snapshots = torch.arange(16, dtype=torch.int32).reshape(8, 2)
        spec._target_snapshots = {61: snapshots, 65: snapshots + 1}
        spec.prepare_context_anchor(2, torch.tensor([0, 4, 8]), torch.tensor([2, 1]))
        torch.testing.assert_close(spec.model.anchor_hidden, spec.hidden_states[[1, 6]])
        self.assertEqual(spec.model.model.topk_indices[0, 0, :3].tolist(), [2, 3, 7])
        self.assertEqual(spec.model.model.topk_indices[1, 0, :3].tolist(), [3, 4, 7])
        self.assertTrue(torch.all(spec.model.model.topk_indices[:, :, -1] == -1))

    def test_hisparse_query_block_keeps_history_and_local_rows_in_causal_order(self):
        width = 4
        anchors = torch.tensor([126, 255, 4094])
        positions = (anchors[:, None] + torch.arange(width)).flatten()
        snapshots = torch.tensor([[0, 2, 2, -1, 127], [128, 129, 255, -1, -1], [1, 2, 3, 4, 5]], dtype=torch.int32)
        logical = torch.full((12, 128), -1, dtype=torch.int32)
        build_reuse_indices(snapshots, anchors, width, 0, torch.tensor([True, True, False]), logical)
        kv = torch.arange(12 * 3).view(12, 3).bfloat16()
        block = DFlyQueryBlock(width, logical, positions, kv[:, :2].contiguous(), kv[:, 2:].contiguous())
        # A chunk starting part-way through a request can include other requests.
        for start, end in [(0, 3), (3, 9), (9, 12)]:
            history = block.history[start:end]
            lengths = (history >= 0).sum(1, dtype=torch.int32)
            latent = torch.full((end - start, 128, 1, 2), -1, dtype=kv.dtype)
            rope = torch.full((end - start, 128, 1, 1), -1, dtype=kv.dtype)
            total = block.append(start, lengths, latent, rope)
            for row in range(start, end):
                i = row - start
                req, offset = divmod(row, width)
                expected = [[0, 2, 2], [128, 129], []][req]
                self.assertEqual(history[i][history[i] >= 0].tolist(), expected)
                local = 0 if req == 2 else offset + 1
                self.assertEqual(int(total[i]), len(expected) + local)
                selected = torch.cat([latent[i], rope[i]], dim=-1).squeeze(1)
                torch.testing.assert_close(selected[len(expected) : total[i]], kv[req * width : req * width + local])

    def test_dfly_masks_incomplete_and_inactive_requests_without_reading_other_rows(self):
        spec = AscendHY4DFlySpeculator.__new__(AscendHY4DFlySpeculator)
        spec.num_query_per_req = 4
        spec.max_model_len_gpu = torch.tensor(4096)
        spec._dfly_num_sampled = torch.tensor([1, 4, 0, 1])
        spec.hidden_states = torch.arange(32).reshape(16, 2).float()
        positions = (torch.tensor([4092, 4093, 254, 128])[:, None] + torch.arange(4)).flatten().clamp_max(4095)
        spec.input_buffers = SimpleNamespace(positions=positions, is_padding=torch.zeros(16, dtype=torch.bool))
        spec.model = SimpleNamespace(
            config=SimpleNamespace(target_index_layer=[61], context_local_window=None),
            model=SimpleNamespace(topk_indices=torch.full((1, 16, 128), 999, dtype=torch.int32)),
        )
        spec._target_snapshots = {61: torch.arange(16, dtype=torch.int32).view(-1, 1)}
        # Three rejected drafts leave the anchor. Four would leave no row in this request.
        spec.prepare_context_anchor(4, torch.tensor([0, 4, 8, 12, 16]), torch.tensor([3, 0, 0, 4]))
        self.assertEqual(spec.model.model.topk_indices[0, 3, :5].tolist(), [0, 4092, 4093, 4094, 4095])
        self.assertTrue(spec.model.model.topk_indices[0, 4:].eq(-1).all())
        self.assertTrue(spec.model.anchor_hidden[1:].eq(0).all())
        self.assertEqual(spec.input_buffers.is_padding.tolist(), [False] * 4 + [True] * 12)

    def test_hisparse_reader_requires_matching_geometry_and_independent_groups(self):
        from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

        spec = AscendHY4DFlySpeculator.__new__(AscendHY4DFlySpeculator)
        spec.num_query_per_req, spec.max_num_reqs = 4, 2
        config = SimpleNamespace(target_index_topk=2048, context_local_window=None)

        def layer():
            runtime = SimpleNamespace(
                index_group=SimpleNamespace(followers=[]),
                is_group_leader=True,
                kv_dtype=torch.bfloat16,
                row_width=576,
                region_stride=16384,
                max_swap_rows=8,
            )
            impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
            impl.topk, impl.qk_rope_head_dim, impl.enable_sparse_sfa_c8 = 2176, 64, False
            return SimpleNamespace(impl=impl, hisparse_cache=SimpleNamespace(runtime=runtime))

        owner, reader = layer(), layer()
        spec._bind_hisparse_reader(owner, reader, config)
        self.assertEqual((owner.impl.dfly_query_width, reader.impl.dfly_query_width), (0, 4))
        for key, value in (("region_stride", 8192), ("max_swap_rows", 7), ("row_width", 512), ("kv_dtype", torch.int8)):
            reader = layer()
            setattr(reader.hisparse_cache.runtime, key, value)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "geometry"):
                spec._bind_hisparse_reader(owner, reader, config)
            self.assertEqual(reader.impl.dfly_query_width, 0)
        owner.hisparse_cache.runtime.index_group.followers.append(object())
        with self.assertRaisesRegex(ValueError, "independent"):
            spec._bind_hisparse_reader(owner, layer(), config)

    def test_hisparse_draft_slots_are_private_but_page_tables_stay_live(self):
        from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator

        spec = AscendHY4DFlySpeculator.__new__(AscendHY4DFlySpeculator)
        spec.vllm_config = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=object()))
        target = SimpleNamespace(slot_mappings=torch.arange(12).view(3, 4), input_block_tables=[torch.zeros(2)])
        spec.block_tables = target
        with patch.object(AscendDFlashSpeculator, "set_attn"):
            spec.set_attn()
        self.assertTrue(spec.block_tables.slot_mappings.eq(-1).all())
        spec.block_tables.slot_mappings[0].fill_(42)
        self.assertEqual(target.slot_mappings[0].tolist(), [0, 1, 2, 3])
        self.assertIs(spec.block_tables.input_block_tables, target.input_block_tables)

    def test_conditional_head_samples_and_caches_corrected_hidden_states_in_order(self):
        spec = AscendHY4DFlySpeculator.__new__(AscendHY4DFlySpeculator)
        spec.num_speculative_steps, spec.num_query_per_req = 2, 3
        spec.input_buffers = SimpleNamespace(
            input_ids=torch.tensor([10, 0, 0, 20, 0, 0]), is_padding=torch.zeros(6, dtype=torch.bool)
        )
        spec.sample_indices = torch.tensor([1, 2, 4, 5])
        spec.sample_pos = torch.tensor([4, 5, 9, 10])
        spec.sample_idx_mapping = torch.tensor([0, 0, 1, 1])
        spec.sample_col = torch.tensor([0, 1, 0, 1])
        spec.temperature, spec.seeds = torch.ones(2), torch.tensor([5, 6])
        spec.draft_logits = object()
        spec.draft_tokens = torch.zeros(2, 2, dtype=torch.long)
        spec.model = SimpleNamespace(apply_hidden_correction=lambda hidden, previous: hidden + previous[:, None])
        hidden = torch.arange(6).float().unsqueeze(-1)
        with (
            patch.object(spec, "_run_model", return_value=hidden),
            patch.object(spec, "sample_draft", side_effect=lambda h, *args, **kwargs: h[:, 0].long()) as sample,
        ):
            spec._generate_draft(2, 6, None, None, None, None)
        self.assertEqual(spec.draft_tokens.tolist(), [[11, 13], [24, 29]])
        self.assertIs(sample.call_args_list[0].args[-1], spec.draft_logits)
        self.assertEqual(sample.call_args_list[1].kwargs["spec_step_idx"], 1)

    def test_mtp_config_bootstrap_selects_the_mrv2_dfly_factory(self):
        from tempfile import TemporaryDirectory

        from vllm import ModelRegistry
        from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
        from vllm.config.compilation import CUDAGraphMode

        from vllm_ascend.models import register_model
        from vllm_ascend.models.hy_v4.config import validate_bringup_config
        from vllm_ascend.models.hy_v4.dfly_model import HYV4DFlyForCausalLM
        from vllm_ascend.models.hy_v4.model import AscendHYV4VLForConditionalGeneration
        from vllm_ascend.patch.platform import patch_speculative_config  # noqa: F401
        from vllm_ascend.worker.v2.spec_decode import init_speculator

        recipe = {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {
                "fp8": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "block",
                        "block_structure": [128, 128],
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 128,
                        "symmetric": True,
                        "dynamic": True,
                    },
                }
            },
        }
        root = HYV4VLConfig(
            text_config={"num_hidden_layers": 78},
            architectures=["HYV4VLForConditionalGeneration"],
            dfly_num_hidden_layers=2,
            dfly_mask_token_id=120009,
            dfly_target_index_layer=[61, 65],
            dfly_target_kv_layers=[61, 65],
            quantization_config=recipe,
        )
        # Keep registry inspection in-process so it inherits the CPU device mocks.
        with TemporaryDirectory() as directory, patch.dict(ModelRegistry.models):
            register_model()
            ModelRegistry.register_model("HYV4VLForConditionalGeneration", AscendHYV4VLForConditionalGeneration)
            ModelRegistry.register_model("HYV4DFlyModel", HYV4DFlyForCausalLM)
            root.save_pretrained(directory)
            target = ModelConfig(
                model=directory,
                dtype="bfloat16",
                enforce_eager=True,
                max_model_len=4096,
                quantization="compressed-tensors",
            )
            parallel = ParallelConfig(tensor_parallel_size=8, enable_expert_parallel=True)
            spec = SpeculativeConfig(
                method="mtp",
                num_speculative_tokens=3,
                enforce_eager=True,
                target_model_config=target,
                target_parallel_config=parallel,
            )
            self.assertEqual(spec.draft_model_config.architectures, ["HYV4DFlyModel"])
            self.assertFalse(spec.uses_aux_hidden_states)
            self.assertEqual(spec.speculator_config.num_lookahead_tokens, 4)
            self.assertEqual(spec.draft_parallel_config.tensor_parallel_size, 8)
            self.assertFalse(spec.draft_parallel_config.enable_expert_parallel)
            config = SimpleNamespace(
                model_config=target,
                parallel_config=parallel,
                speculative_config=spec,
                scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=512),
                compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
                load_config=SimpleNamespace(load_format="dummy"),
                lora_config=None,
                cache_config=SimpleNamespace(cache_dtype="auto"),
                attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(device_buffer_size=16384)),
            )
            validate_bringup_config(config)
            target.enforce_eager = False
            config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
            validate_bringup_config(config)
            self.assertTrue(spec.enforce_eager)
            for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE):
                with (
                    self.subTest(mode=mode),
                    patch.object(config.compilation_config, "cudagraph_mode", mode),
                    self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY"),
                ):
                    validate_bringup_config(config)
            with patch.object(spec, "enforce_eager", False), self.assertRaisesRegex(ValueError, "speculative"):
                validate_bringup_config(config)
            for capacity in (None, 8192):
                config.attention_config.hisparse_config.device_buffer_size = capacity
                with self.assertRaisesRegex(ValueError, "device_buffer_size"):
                    validate_bringup_config(config)
            config.attention_config.hisparse_config.device_buffer_size = 16384
            with patch("vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils.lmhead_tp_enable", return_value=False):
                drafter = init_speculator(config, torch.device("cpu"))
            self.assertIsInstance(drafter, AscendHY4DFlySpeculator)
            self.assertEqual(drafter.num_query_per_req, 4)
            self.assertEqual(drafter.hidden_states.shape, (512, target.get_hidden_size()))
            self.assertFalse(drafter.requires_non_causal)

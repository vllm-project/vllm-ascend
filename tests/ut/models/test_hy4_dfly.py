# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.models.hy_v4.config import HYV4VLConfig
from vllm_ascend.models.hy_v4.dfly_config import HYV4DFlySpeculatorConfig, derive_dfly_config
from vllm_ascend.models.hy_v4.dfly_indices import build_reuse_indices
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

    def test_conditional_head_samples_and_caches_corrected_hidden_states_in_order(self):
        spec = AscendHY4DFlySpeculator.__new__(AscendHY4DFlySpeculator)
        spec.num_speculative_steps, spec.num_query_per_req = 2, 3
        spec.input_buffers = SimpleNamespace(input_ids=torch.tensor([10, 0, 0, 20, 0, 0]))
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
            for capacity in (None, 8192):
                config.attention_config.hisparse_config.device_buffer_size = capacity
                with self.assertRaisesRegex(ValueError, "device_buffer_size"):
                    validate_bringup_config(config)
            with patch("vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils.lmhead_tp_enable", return_value=False):
                drafter = init_speculator(config, torch.device("cpu"))
            self.assertIsInstance(drafter, AscendHY4DFlySpeculator)
            self.assertEqual(drafter.num_query_per_req, 4)
            self.assertEqual(drafter.hidden_states.shape, (512, target.get_hidden_size()))
            self.assertFalse(drafter.requires_non_causal)

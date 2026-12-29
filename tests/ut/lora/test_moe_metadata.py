# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.lora import fused_moe
from vllm_ascend.lora.fused_moe import _recover_moe_lora_routing_allgather
from vllm_ascend.ops.fused_moe import prepare_finalize
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.quantization.quant_type import QuantType


def _context():
    wrapper = SimpleNamespace(token_lora_indices=torch.tensor([-1, 0, 0]), lora_config=SimpleNamespace(max_loras=1))
    return SimpleNamespace(punica_wrapper=wrapper, use_ep=True, dp_size=2, top_k=1, ep_rank=0, local_num_experts=2)


class TestMoELoRAMetadata(TestCase):
    def test_dp_padding_and_expert_permutation(self):
        def gather(tensor, dim):
            peer = torch.tensor([0, -1, -1]) if tensor.ndim == 1 else torch.tensor([[3.0], [4.0], [5.0]])
            return torch.cat((tensor, peer), dim=dim)

        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        ctx = layer.lora_context = _context()
        layer.moe_config = SimpleNamespace(
            dp_size=2, pcp_size=1, is_sequence_parallel=False, dp_group=SimpleNamespace(all_gather=gather)
        )
        with patch.object(prepare_finalize, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=3)):
            output = layer.prepare(torch.tensor([[1.0], [2.0]]), torch.ones(2, 1))
        self.assertEqual(output.hidden_states.flatten().tolist(), [1, 2, 0, 3, 4, 5])
        self.assertEqual(ctx.gathered_lora_indices.tolist(), [-1, 0, -1, 0, -1, -1])
        _, slots = _recover_moe_lora_routing_allgather(
            ctx, torch.tensor([3, 0, 4, 1, 2, 5]), torch.tensor([[1], [0], [1], [0], [0], [1]])
        )
        self.assertEqual(slots.tolist(), [0, 0, -1, -1, -1, -1])

    def test_cross_dp_replay_masks_stale_slots_before_allgather(self):
        # Reuse the same bucket and mask across a full batch, a short batch and an idle step.
        slots = torch.tensor([0, -1, 0, 0])
        padding = torch.zeros(4, dtype=torch.bool)
        remote = torch.tensor([0, -1, 0, -1])
        sent: list[torch.Tensor] = []

        def gather(tensor, dim):
            if tensor.ndim == 1:
                sent.append(tensor.clone())
                return torch.cat((tensor, remote), dim=dim)
            return torch.cat((tensor, tensor), dim=dim)

        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        ctx = layer.lora_context = _context()
        ctx.punica_wrapper.token_lora_indices = slots
        layer.moe_config = SimpleNamespace(
            dp_size=2, pcp_size=1, is_sequence_parallel=False, dp_group=SimpleNamespace(all_gather=gather)
        )
        with (
            patch.object(prepare_finalize, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=4)),
            patch.object(fused_moe, "is_forward_context_available", return_value=True),
            patch.object(fused_moe, "get_forward_context", return_value=SimpleNamespace(is_padding=padding)),
        ):
            for live, expected in ((4, [0, -1, 0, 0]), (2, [0, -1, -1, -1]), (0, [-1, -1, -1, -1])):
                with self.subTest(live=live):
                    padding[live:].fill_(True)
                    if live < 4:
                        slots[-1] = 1024  # Invalid slot in a retired row must never reach a peer.
                    before = slots.clone()
                    layer.prepare(torch.ones(4, 2), torch.ones(4, 2))
                    self.assertEqual(sent[-1].tolist(), expected)
                    self.assertEqual(ctx.gathered_lora_indices.tolist(), expected + remote.tolist())
                    torch.testing.assert_close(slots, before)

    def test_rejects_incomplete_cross_dp_mapping(self):
        ctx = _context()
        ctx.gathered_lora_indices = torch.tensor([0])
        with self.assertRaisesRegex(ValueError, "cross-DP"):
            _recover_moe_lora_routing_allgather(ctx, torch.tensor([0, 1]), torch.tensor([[0], [1]]))

    def test_alltoall_only_modes_skip_allgather_guards(self):
        config = SimpleNamespace(
            lora_config=SimpleNamespace(max_loras=2),
            model_config=SimpleNamespace(dtype=torch.float16, quantization=None, enforce_eager=False),
            compilation_config=SimpleNamespace(),
        )
        for eager, mode in (
            (True, CUDAGraphMode.FULL_DECODE_ONLY),
            (False, CUDAGraphMode.NONE),
            (False, CUDAGraphMode.PIECEWISE),
        ):
            with self.subTest(eager=eager, mode=mode):
                config.model_config.enforce_eager = eager
                config.compilation_config.cudagraph_mode = mode
                fused_moe._check_cross_dp_ep_lora(config)

    def test_quantized_cross_dp_ep_rejected_before_dispatch(self):
        parallel = SimpleNamespace(use_ep=True, dp_size=2)
        layer = SimpleNamespace(moe_config=SimpleNamespace(moe_parallel_config=parallel))
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(enable_eplb=False),
            lora_config=SimpleNamespace(max_loras=1),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
            compilation_config=SimpleNamespace(),
        )
        with (
            patch.object(fused_moe, "get_current_vllm_config_or_none", return_value=config),
            patch.object(fused_moe, "get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
        ):
            for eager, mode in (
                (True, CUDAGraphMode.NONE),
                (False, CUDAGraphMode.NONE),
                (False, CUDAGraphMode.PIECEWISE),
                (False, CUDAGraphMode.FULL_DECODE_ONLY),
            ):
                config.model_config.enforce_eager = eager
                config.compilation_config.cudagraph_mode = mode
                for scheme, quant_type in (("ascend", QuantType.NONE), (None, QuantType.W8A8)):
                    with self.subTest(eager=eager, mode=mode, quant_type=quant_type):
                        config.model_config.quantization = scheme
                        layer.quant_type = quant_type
                        with self.assertRaisesRegex(ValueError, "quantized"):
                            fused_moe._assert_ascend_moe_lora_supported(layer)

            # The existing single-DP W8A8 expert path remains available.
            parallel.dp_size = 1
            fused_moe._assert_ascend_moe_lora_supported(layer)

    def test_fixed_adapter_guards(self):
        config = SimpleNamespace(
            lora_config=SimpleNamespace(max_loras=1, default_mm_loras=None),
            model_config=SimpleNamespace(dtype=torch.bfloat16, quantization=None, enforce_eager=False),
            parallel_config=SimpleNamespace(local_engines_only=False),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        )
        with (
            patch.object(fused_moe, "vllm_version_is", return_value=True) as legacy,
            patch.object(fused_moe.envs, "VLLM_ALLOW_RUNTIME_LORA_UPDATING", False),
        ):
            fused_moe._check_cross_dp_ep_lora(config)
            for obj, key, value, error in (
                (config.lora_config, "max_loras", 2, "max-loras"),
                (config.model_config, "dtype", torch.float16, "BF16"),
                (config.lora_config, "default_mm_loras", {"image": "/a"}, "one fixed adapter"),
                (config.parallel_config, "local_engines_only", True, "internal DP"),
                (fused_moe.envs, "VLLM_ALLOW_RUNTIME_LORA_UPDATING", True, "updates off"),
                (config.compilation_config, "cudagraph_mode", CUDAGraphMode.FULL, "FULL_DECODE_ONLY"),
                (config.compilation_config, "cudagraph_mode", CUDAGraphMode.FULL_AND_PIECEWISE, "FULL_DECODE_ONLY"),
            ):
                with self.subTest(key=key), patch.object(obj, key, value), self.assertRaisesRegex(ValueError, error):
                    fused_moe._check_cross_dp_ep_lora(config)

            legacy.return_value = False
            with patch.object(fused_moe, "import_module") as load:
                resolve = load.return_value.resolve_dp_lora_mode
                resolve.return_value = "static"
                fused_moe._check_cross_dp_ep_lora(config)
                resolve.assert_called_once_with(config.lora_config, config.parallel_config)
                resolve.return_value = None
                with self.assertRaisesRegex(ValueError, "static DP"):
                    fused_moe._check_cross_dp_ep_lora(config)
                load.side_effect = ModuleNotFoundError("vllm.lora.dp_manager")
                with self.assertRaisesRegex(ValueError, "lacks static DP"):
                    fused_moe._check_cross_dp_ep_lora(config)

    def test_cross_dp_expert_lora_requires_ep(self):
        parallel = SimpleNamespace(use_ep=True, dp_size=2)
        layer = SimpleNamespace(moe_config=SimpleNamespace(moe_parallel_config=parallel))
        with (
            patch.object(fused_moe, "get_current_vllm_config_or_none", return_value=None),
            patch.object(fused_moe, "get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
        ):
            with self.assertRaisesRegex(ValueError, "LoRA configuration"):
                fused_moe._assert_ascend_moe_lora_supported(layer)
            parallel.dp_size = 1
            fused_moe._assert_ascend_moe_lora_supported(layer)
            parallel.use_ep = False
            fused_moe._assert_ascend_moe_lora_supported(layer)

            parallel.dp_size = 2
            for quant_type in (QuantType.NONE, QuantType.W8A8):
                with self.subTest(quant_type=quant_type):
                    layer.quant_type = quant_type
                    with self.assertRaisesRegex(ValueError, "--enable-expert-parallel"):
                        fused_moe._assert_ascend_moe_lora_supported(layer)

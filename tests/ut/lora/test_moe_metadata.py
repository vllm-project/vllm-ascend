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


def _non_ep_config_and_layer():
    config = SimpleNamespace(
        lora_config=SimpleNamespace(max_loras=1, fully_sharded_loras=False, default_mm_loras=None, lora_dtype="auto"),
        model_config=SimpleNamespace(dtype=torch.bfloat16, enforce_eager=True, quantization=None),
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            local_engines_only=False,
            use_sequence_parallel_moe=False,
            prefill_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )
    parallel = SimpleNamespace(use_ep=False, dp_size=2, tp_size=2, is_sequence_parallel=False, pcp_size=1)
    moe_config = SimpleNamespace(moe_parallel_config=parallel, is_sequence_parallel=False)
    return config, SimpleNamespace(moe_config=moe_config, quant_type=QuantType.NONE)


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

    def test_non_ep_dp_slots_follow_gathered_tokens_through_routing(self):
        # Two routes per token interleave local, padded and remote rows.
        topk_ids = torch.tensor([[1, 0], [0, 2], [2, 0], [1, 2]])
        rows = torch.tensor([[3, 0], [1, 5], [6, 2], [4, 7]])
        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        ctx = layer.lora_context = _context()
        ctx.use_ep = False
        ctx.top_k = 2
        ctx.punica_wrapper.lora_config.max_loras = 2

        def gather(tensor, dim):
            peer = torch.tensor([remote, -1]) if tensor.ndim == 1 else torch.tensor([[2.0], [3.0]])
            return torch.cat((tensor, peer), dim=dim)

        layer.moe_config = SimpleNamespace(
            dp_size=2, pcp_size=1, is_sequence_parallel=False, dp_group=SimpleNamespace(all_gather=gather)
        )
        with patch.object(prepare_finalize, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=2)):
            for name, local, remote in (("A/B", [0], 1), ("A/Base", [0], -1), ("Base/A", [-1], 0), ("Idle/A", [], 0)):
                with self.subTest(name=name):
                    ctx.punica_wrapper.token_lora_indices = torch.tensor(local, dtype=torch.long)
                    output = layer.prepare(torch.ones(len(local), 1), torch.ones(len(local), 1))
                    self.assertEqual(output.hidden_states.flatten().tolist(), [len(local), 0, 2, 3])
                    first = local[0] if local else -1
                    self.assertEqual(ctx.gathered_lora_indices.tolist(), [first, -1, remote, -1])
                    for expanded in (rows.flatten(), rows):
                        experts, slots = _recover_moe_lora_routing_allgather(ctx, expanded, topk_ids)
                        self.assertEqual(experts.tolist(), [0, 0, 0, 1, 1, 2, 2, 2])
                        self.assertEqual(slots.tolist(), [first, -1, remote, first, -1, -1, remote, -1])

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

    def test_non_ep_slots_are_shared_only_within_one_forward_layout(self):
        ctx = _context()
        ctx.use_ep = False
        ctx.punica_wrapper.no_lora = True
        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        cpu_group = object()
        extra = SimpleNamespace(max_tokens_across_dp=2, is_draft_model=False)
        forward = SimpleNamespace(additional_kwargs={}, is_padding=None)

        def gather(tensor, dim):
            peer = torch.full_like(tensor, -1)
            peer[0] = 1
            return torch.cat((tensor, peer), dim=dim)

        def remote_active(value, op, group):
            self.assertIs(group, cpu_group)
            self.assertEqual(value.device.type, "cpu")
            self.assertEqual(value.item(), 0)
            value.fill_(1)

        layer.moe_config = SimpleNamespace(
            dp_size=2,
            pcp_size=1,
            is_sequence_parallel=False,
            dp_group=SimpleNamespace(all_gather=gather, cpu_group=cpu_group),
        )

        def prepare(rows=1):
            # Each layer owns its context but all layers share one Punica mapping.
            layer.lora_context = SimpleNamespace(use_ep=False, punica_wrapper=ctx.punica_wrapper)
            layer.prepare(torch.ones(rows, 1), torch.ones(rows, 1))
            self.assertFalse(layer.lora_context.skip_lora)
            return layer.lora_context.gathered_lora_indices

        with (
            patch.object(prepare_finalize, "_EXTRA_CTX", extra),
            patch.object(prepare_finalize, "is_forward_context_available", return_value=True),
            patch.object(prepare_finalize, "get_forward_context", return_value=forward) as current,
            patch.object(prepare_finalize, "dbo_current_ubatch_id", return_value=0) as ubatch,
            patch.object(prepare_finalize, "_lora_is_capturing", return_value=False),
            patch.object(prepare_finalize.dist, "all_reduce", side_effect=remote_active) as vote,
            patch.object(prepare_finalize, "local_token_slots", wraps=fused_moe.local_token_slots) as local,
            patch.object(layer, "_all_gather_token_metadata", wraps=layer._all_gather_token_metadata) as metadata,
        ):
            first = prepare()
            self.assertEqual(first.tolist(), [-1, -1, 1, -1])
            for _ in range(47):
                self.assertIs(prepare(), first)
            self.assertEqual((vote.call_count, local.call_count, metadata.call_count), (1, 1, 1))
            ubatch.return_value = 1
            self.assertIsNot(prepare(), first)
            ctx.punica_wrapper.token_lora_indices = torch.tensor([-1, -1])
            self.assertEqual(prepare(2).tolist(), [-1, -1, 1, -1])
            extra.max_tokens_across_dp = 3
            self.assertEqual(prepare(2).tolist(), [-1, -1, -1, 1, -1, -1])
            current.return_value = SimpleNamespace(additional_kwargs={}, is_padding=None)
            prepare(2)
            self.assertEqual((vote.call_count, metadata.call_count), (5, 5))
            extra.is_draft_model = True
            prepare(2)
            extra.is_draft_model = False
            with patch.object(prepare_finalize, "get_mrv2_draft_routing_config", return_value=object()):
                prepare(2)
            current.return_value.is_draft_model = True
            prepare(2)
            self.assertEqual((vote.call_count, metadata.call_count), (5, 8))

    def test_base_skip_requires_eager_and_global_agreement(self):
        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        ctx = layer.lora_context = _context()
        ctx.use_ep = False
        ctx.punica_wrapper.no_lora = True
        ctx.punica_wrapper.token_lora_indices = torch.tensor([-1])
        group = SimpleNamespace(cpu_group=object(), all_gather=lambda t, dim: torch.cat((t, t), dim=dim))
        layer.moe_config = SimpleNamespace(dp_size=2, pcp_size=1, is_sequence_parallel=False, dp_group=group)
        extra = SimpleNamespace(max_tokens_across_dp=1, is_draft_model=False)
        hidden = torch.ones(1, 1)
        with (
            patch.object(prepare_finalize, "_EXTRA_CTX", extra),
            patch.object(prepare_finalize, "is_forward_context_available", return_value=True),
            patch.object(prepare_finalize, "get_forward_context") as current,
            patch.object(prepare_finalize, "_lora_is_capturing", return_value=False) as capturing,
            patch.object(torch.compiler, "is_compiling", return_value=False) as compiling,
            patch.object(prepare_finalize.dist, "all_reduce") as vote,
            patch.object(layer, "_all_gather_token_metadata", wraps=layer._all_gather_token_metadata) as metadata,
        ):
            for dp in (2, 1):
                vote.reset_mock()
                metadata.reset_mock()
                layer.moe_config.dp_size = dp
                current.return_value = SimpleNamespace(additional_kwargs={}, is_padding=None)
                for _ in range(48):
                    layer.prepare(hidden, hidden)
                    self.assertTrue(ctx.skip_lora)
                    self.assertIsNone(ctx.gathered_lora_indices)
                self.assertEqual(vote.call_count, int(dp > 1))
                metadata.assert_not_called()
                for guard in (capturing, compiling):
                    # Even a cached base-only vote must not prune the captured graph.
                    guard.return_value = True
                    layer.prepare(hidden, hidden)
                    self.assertFalse(ctx.skip_lora)
                    if dp == 2:
                        self.assertEqual(ctx.gathered_lora_indices.tolist(), [-1, -1])
                    guard.return_value = False
                self.assertEqual(metadata.call_count, 2 if dp == 2 else 0)
            ctx.punica_wrapper.no_lora = False
            layer.prepare(hidden, hidden)
            self.assertFalse(ctx.skip_lora)
            layer.moe_config.dp_size = 2
            group.cpu_group = None
            ctx.punica_wrapper.no_lora = True
            current.return_value = SimpleNamespace(additional_kwargs={}, is_padding=None)
            layer.prepare(hidden, hidden)
            self.assertFalse(ctx.skip_lora)
            self.assertEqual(ctx.gathered_lora_indices.tolist(), [-1, -1])
            self.assertEqual((vote.call_count, metadata.call_count), (0, 1))

    def test_rejects_incomplete_cross_dp_mapping(self):
        ctx = _context()
        for use_ep in (True, False):
            ctx.use_ep = use_ep
            for slots in (None, torch.tensor([0]), torch.tensor([0, 1, 0])):
                ctx.gathered_lora_indices = slots
                with self.subTest(use_ep=use_ep, slots=slots), self.assertRaisesRegex(ValueError, "cross-DP"):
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

    def test_only_cross_dp_expert_lora_requires_config(self):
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
            with self.assertRaisesRegex(ValueError, "LoRA configuration"):
                fused_moe._assert_ascend_moe_lora_supported(layer)

    def test_non_ep_static_dp_coordination(self):
        config, layer = _non_ep_config_and_layer()
        parallel = layer.moe_config.moe_parallel_config
        with (
            patch.object(fused_moe, "get_current_vllm_config_or_none", return_value=config),
            patch.object(fused_moe, "get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
            patch.object(fused_moe, "vllm_version_is", return_value=False),
            patch.object(fused_moe, "import_module") as load,
        ):
            resolve = load.return_value.resolve_dp_lora_mode
            resolve.return_value = "static"
            for dp_size, tp_size in ((2, 1), (4, 1), (2, 2)):
                config.parallel_config.data_parallel_size = dp_size
                config.parallel_config.tensor_parallel_size = tp_size
                parallel.dp_size = dp_size
                parallel.tp_size = dp_size * tp_size
                for mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY):
                    config.model_config.enforce_eager = mode == CUDAGraphMode.NONE
                    config.compilation_config.cudagraph_mode = mode
                    for slots in (1, 2):
                        with self.subTest(dp=dp_size, tp=tp_size, mode=mode, slots=slots):
                            config.lora_config.max_loras = slots
                            fused_moe._assert_ascend_moe_lora_supported(layer)
            resolve.return_value = "dynamic"
            with self.assertRaisesRegex(ValueError, "static DP"):
                fused_moe._assert_ascend_moe_lora_supported(layer)
            load.side_effect = ModuleNotFoundError("vllm.lora.dp_manager")
            with self.assertRaisesRegex(ValueError, "lacks static DP"):
                fused_moe._assert_ascend_moe_lora_supported(layer)

    def test_non_ep_allgather_guards(self):
        config, layer = _non_ep_config_and_layer()
        moe = layer.moe_config
        parallel = moe.moe_parallel_config
        with (
            patch.object(fused_moe, "get_current_vllm_config_or_none", return_value=config),
            patch.object(
                fused_moe, "get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0, mix_placement=False)
            ) as ascend_cfg,
            patch.object(fused_moe, "vllm_version_is", return_value=True),
            patch.object(fused_moe.envs, "VLLM_ALLOW_RUNTIME_LORA_UPDATING", False),
        ):
            # vLLM 0.35.0 needs a fixed adapter even for eager execution.
            for lora_dtype in ("auto", "bfloat16", torch.bfloat16):
                with self.subTest(lora_dtype=lora_dtype), patch.object(config.lora_config, "lora_dtype", lora_dtype):
                    self.assertIsNone(
                        fused_moe.get_moe_lora_unsupported_reason(moe, config.lora_config, quant_type=layer.quant_type)
                    )
                    fused_moe._assert_ascend_moe_lora_supported(layer)
            self.assertIn(
                "quantized",
                fused_moe.get_moe_lora_unsupported_reason(moe, config.lora_config, quant_type=QuantType.W8A8) or "",
            )
            with (
                patch.object(parallel, "is_sequence_parallel", True),
                self.assertRaisesRegex(NotImplementedError, "sequence parallelism"),
            ):
                fused_moe._assert_ascend_moe_lora_supported(layer)
            for obj, key, value, error in (
                (config, "lora_config", None, "LoRA configuration"),
                (config.model_config, "quantization", "ascend", "quantized"),
                (layer, "quant_type", QuantType.W8A8, "quantized"),
                (moe, "is_sequence_parallel", True, "sequence parallelism"),
                (config.parallel_config, "use_sequence_parallel_moe", True, "sequence parallelism"),
                (parallel, "pcp_size", 2, "PCP"),
                (config.parallel_config, "prefill_context_parallel_size", 2, "PCP"),
                (config.model_config, "dtype", torch.float16, "BF16"),
                (config.lora_config, "lora_dtype", torch.float16, "BF16 or auto"),
                (config.lora_config, "lora_dtype", "float16", "BF16 or auto"),
                (config.lora_config, "max_loras", 2, "max-loras"),
                (config.lora_config, "default_mm_loras", {"image": "/a"}, "one fixed adapter"),
                (config.parallel_config, "local_engines_only", True, "internal DP"),
                (fused_moe.envs, "VLLM_ALLOW_RUNTIME_LORA_UPDATING", True, "updates off"),
            ):
                with self.subTest(key=key), patch.object(obj, key, value), self.assertRaisesRegex(ValueError, error):
                    fused_moe._assert_ascend_moe_lora_supported(layer)

            with (
                patch.object(ascend_cfg.return_value, "mix_placement", True),
                self.assertRaisesRegex(ValueError, "mix_placement"),
            ):
                fused_moe._assert_ascend_moe_lora_supported(layer)

            with patch.object(config.model_config, "enforce_eager", False):
                for mode in (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.PIECEWISE):
                    config.compilation_config.cudagraph_mode = mode
                    with self.subTest(mode=mode):
                        fused_moe._assert_ascend_moe_lora_supported(layer)
                        with (
                            patch.object(config.lora_config, "max_loras", 2),
                            self.assertRaisesRegex(ValueError, "max-loras 1 on vLLM 0.35.0"),
                        ):
                            fused_moe._assert_ascend_moe_lora_supported(layer)
                for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL, CUDAGraphMode.FULL_AND_PIECEWISE):
                    config.compilation_config.cudagraph_mode = mode
                    with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY or PIECEWISE"):
                        fused_moe._assert_ascend_moe_lora_supported(layer)

            config.lora_config.fully_sharded_loras = True
            for dp_size in (1, 2):
                parallel.dp_size = dp_size
                with self.subTest(dp_size=dp_size), self.assertRaisesRegex(ValueError, "fully_sharded_loras"):
                    fused_moe._assert_ascend_moe_lora_supported(layer)

    def test_routed_experts_clears_lora_context_on_exception(self):
        from dataclasses import fields
        from unittest.mock import Mock

        from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

        from vllm_ascend.ops.fused_moe import routed_experts as re_mod

        prep = object.__new__(PrepareAndFinalizeWithAllGather)
        cpu_group = object()
        prep.moe_config = SimpleNamespace(
            dp_size=2,
            pcp_size=1,
            is_sequence_parallel=False,
            dp_group=SimpleNamespace(all_gather=lambda t, dim: torch.cat((t, t), dim=dim), cpu_group=cpu_group),
        )
        comm = SimpleNamespace(
            prepare_finalize=prep,
            lora_context=None,
            prepare=lambda **kw: prep.prepare(kw["hidden_states"], kw["router_logits"]),
        )

        def set_comm_lora_context(c):
            comm.lora_context = c
            prep.set_lora_context(c)

        comm.set_lora_context = set_comm_lora_context

        quant = SimpleNamespace(
            lora_context=None,
            _lora_routing="stale",
            quant_type=QuantType.NONE,
        )

        def set_quant_lora_context(c):
            quant.lora_context = c

        quant.set_lora_context = set_quant_lora_context
        ctx = fused_moe.AscendMoELoRAContext(
            **{field.name: Mock() for field in fields(MoELoRAContext) if field.init},
            use_ep=False,
            dp_size=2,
        )
        ctx.top_k = 1
        ctx.punica_wrapper = SimpleNamespace(no_lora=True, token_lora_indices=torch.tensor([-1]))
        layer = object.__new__(re_mod.AscendRoutedExperts)
        layer.enable_npugraph_ex_static_kernel = False
        layer._ascend_moe_lora_context = ctx
        layer.moe_config = prep.moe_config
        layer.quant_method = quant
        layer.apply_router_weight_on_input = False
        layer.router = object()
        layer._can_route_on_owner = lambda *a, **kw: False
        layer._select_experts = lambda **kw: (_ for _ in ()).throw(RuntimeError("routing boom"))
        extra = SimpleNamespace(
            in_profile_run=False,
            moe_comm_type=None,
            moe_comm_method=None,
            max_tokens_across_dp=1,
            is_draft_model=False,
        )
        forward = SimpleNamespace(additional_kwargs={}, is_padding=None, all_moe_layers=None)
        hidden = torch.ones(1, 2)
        with (
            patch.object(re_mod, "_EXTRA_CTX", extra),
            patch.object(fused_moe, "_EXTRA_CTX", extra),
            patch.object(prepare_finalize, "_EXTRA_CTX", extra),
            patch.object(re_mod, "get_forward_context", return_value=forward),
            patch.object(prepare_finalize, "is_forward_context_available", return_value=True),
            patch.object(prepare_finalize, "get_forward_context", return_value=forward),
            patch.object(re_mod, "get_moe_comm_method", return_value=comm),
            patch.object(prepare_finalize, "_lora_is_capturing", return_value=False),
            patch.object(prepare_finalize.dist, "all_reduce") as vote,
        ):
            with self.assertRaisesRegex(RuntimeError, "routing boom"):
                layer.forward_impl(hidden_states=hidden, router_logits=hidden)
            self.assertIsNone(comm.lora_context)
            self.assertIsNone(prep.lora_context)
            self.assertIsNone(quant.lora_context)
            self.assertIsNone(quant._lora_routing)
            self.assertFalse(ctx.skip_lora)
            self.assertFalse(hasattr(ctx, "gathered_lora_indices"))
            self.assertEqual(vote.call_count, 1)

            # A subsequent non-LoRA layer reusing the same comm singleton must not vote or gather.
            prep.prepare(hidden, hidden)
            self.assertEqual(vote.call_count, 1)

    def test_full_graph_capture_caches_slots_without_base_skip(self):
        layer = object.__new__(PrepareAndFinalizeWithAllGather)
        ctx = layer.lora_context = _context()
        ctx.use_ep = False
        ctx.punica_wrapper.no_lora = True
        ctx.punica_wrapper.token_lora_indices = torch.tensor([-1, 0])
        group = SimpleNamespace(cpu_group=object(), all_gather=lambda t, dim: torch.cat((t, t), dim=dim))
        layer.moe_config = SimpleNamespace(dp_size=2, pcp_size=1, is_sequence_parallel=False, dp_group=group)
        extra = SimpleNamespace(max_tokens_across_dp=2, is_draft_model=False)
        hidden = torch.ones(2, 1)
        breakable = SimpleNamespace(is_active=lambda: False)

        with (
            patch.object(prepare_finalize, "_EXTRA_CTX", extra),
            patch.object(prepare_finalize, "is_forward_context_available", return_value=True),
            patch.object(prepare_finalize, "get_forward_context") as current,
            patch.object(prepare_finalize, "_lora_is_capturing", return_value=False) as capturing,
            patch.object(torch.compiler, "is_compiling", return_value=False),
            patch.object(prepare_finalize, "BreakableCUDAGraphCapture", breakable),
            patch.object(prepare_finalize.dist, "all_reduce") as vote,
            patch.object(prepare_finalize, "local_token_slots", wraps=fused_moe.local_token_slots) as local,
            patch.object(layer, "_all_gather_token_metadata", wraps=layer._all_gather_token_metadata) as metadata,
        ):
            # Even if an eager base-only vote cached None in the same context,
            # monolithic FULL capture must record 1 gather shared by all 48 layers.
            forward = SimpleNamespace(additional_kwargs={}, is_padding=None, cudagraph_runtime_mode=CUDAGraphMode.FULL)
            current.return_value = forward
            layer.prepare(hidden, hidden)
            self.assertTrue(ctx.skip_lora)
            self.assertEqual((vote.call_count, local.call_count, metadata.call_count), (1, 0, 0))

            capturing.return_value = True
            layer.prepare(hidden, hidden)
            first = ctx.gathered_lora_indices
            self.assertFalse(ctx.skip_lora)
            self.assertEqual(first.tolist(), [-1, 0, -1, 0])
            for _ in range(47):
                layer.prepare(hidden, hidden)
                self.assertFalse(ctx.skip_lora)
                self.assertIs(ctx.gathered_lora_indices, first)
            self.assertEqual((vote.call_count, local.call_count, metadata.call_count), (1, 1, 1))

            # Separate piecewise or breakable subgraphs must never share a graph-pool buffer.
            for mode, is_breakable in ((CUDAGraphMode.PIECEWISE, False), (CUDAGraphMode.FULL, True)):
                with self.subTest(mode=mode, is_breakable=is_breakable):
                    local.reset_mock()
                    metadata.reset_mock()
                    breakable.is_active = lambda active=is_breakable: active
                    current.return_value = SimpleNamespace(
                        additional_kwargs={}, is_padding=None, cudagraph_runtime_mode=mode
                    )
                    for _ in range(3):
                        layer.prepare(hidden, hidden)
                        self.assertFalse(ctx.skip_lora)
                        self.assertEqual(ctx.gathered_lora_indices.tolist(), [-1, 0, -1, 0])
                    self.assertEqual((local.call_count, metadata.call_count), (3, 3))
            self.assertEqual(vote.call_count, 1)

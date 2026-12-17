# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

from vllm_ascend.models.mistral_large5.config import NanoConfig
from vllm_ascend.models.mistral_large5.gdp_metadata import NanoGDPMetadataBuilder
from vllm_ascend.models.mistral_large5.ops import (
    batch_causal_conv,
    combine_tokens,
    copy_expert_shard,
    dequantize_expert_shard,
    gdp_decode,
    route_tokens,
    routed_clamped_relu2,
    write_decode_states,
)


class TestMistral5Nano(unittest.TestCase):
    def test_dense_mqa_stops_at_indexer_budget(self):
        quant = {"quant_method": "mistral_large5", "mxfp8_linears": True}
        text = SimpleNamespace(
            hidden_size=3072, moe_latent_size=768, linear_num_householder=3, index_topk=2048, quantization_config=quant
        )
        model = SimpleNamespace(
            hf_text_config=text,
            hf_config=SimpleNamespace(quantization_config=quant),
            model_arch_config=SimpleNamespace(quantization_config=quant),
            enforce_eager=False,
            dtype=torch.bfloat16,
            multimodal_config=SimpleNamespace(language_model_only=True),
            quantization=None,
            quantization_config=None,
            max_model_len=2049,
        )
        with self.assertRaisesRegex(ValueError, "max-model-len"):
            NanoConfig.verify_and_update_model_config(model)
        model.max_model_len = 2048
        NanoConfig.verify_and_update_model_config(model)
        self.assertFalse(hasattr(text, "index_topk"))
        self.assertIsNone(model.model_arch_config.quantization_config)
        self.assertFalse(hasattr(model.hf_config, "quantization_config"))
        self.assertFalse(hasattr(text, "quantization_config"))

    def test_nano_decode_graph_is_opt_in(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=CompilationConfig(),
            cache_config=SimpleNamespace(
                enable_prefix_caching=False, cache_dtype="auto", mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto"
            ),
            speculative_config=None,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=4,
                enable_expert_parallel=False,
                data_parallel_size=1,
                pipeline_parallel_size=1,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
        )
        compilation = config.compilation_config
        NanoConfig.verify_and_update_config(config)
        self.assertEqual(compilation.cudagraph_mode, CUDAGraphMode.NONE)
        compilation.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        NanoConfig.verify_and_update_config(config)
        self.assertEqual(compilation.mode, CompilationMode.NONE)
        self.assertEqual(compilation.cudagraph_mode, CUDAGraphMode.FULL_DECODE_ONLY)
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY"):
                compilation.cudagraph_mode = mode
                NanoConfig.verify_and_update_config(config)
        # --enforce-eager takes precedence even when a graph mode was supplied.
        config.model_config.enforce_eager = True
        config.cache_config.mamba_ssm_cache_dtype = "auto"
        NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.cache_config.mamba_ssm_cache_dtype, "float32")

    def test_prefill_chunks_follow_householder_steps_per_request(self):
        builder = object.__new__(NanoGDPMetadataBuilder)
        text = SimpleNamespace(linear_num_householder=3, linear_num_value_heads=24)
        builder.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=4), model_config=SimpleNamespace(hf_text_config=text)
        )
        # One decode followed by three prompts. Only the last spans two 64-step chunks.
        starts = (0, 10, 20, 42)
        meta = SimpleNamespace(
            num_prefills=3,
            non_spec_query_start_loc=torch.tensor([0, 1, 11, 21, 43]),
            prefill_query_start_loc=torch.tensor(starts),
            has_initial_state=None,
            non_spec_prefill_metadata=None,
        )
        builder._attach_non_spec_prefill_metadata(meta, SimpleNamespace(cu_seqlens_host=starts), torch.arange(4))
        prefill = meta.non_spec_prefill_metadata
        self.assertEqual(prefill.chunk.cu_seqlens_host, starts)
        self.assertEqual(prefill.step_offsets.tolist(), [0, 30, 60, 126])
        self.assertEqual(prefill.step_chunks.cu_seqlens_host, (0, 30, 60, 126))
        self.assertEqual(prefill.step_chunks.chunk_indices_chunk64.tolist(), [[0, 0], [1, 0], [2, 0], [2, 1]])

    def test_mixed_batch_convolution_keeps_separate_histories(self):
        x = torch.arange(21).view(7, 3).float() / 10
        weight = torch.arange(12).view(3, 4).float() / 10
        history = torch.arange(27).view(3, 3, 3).float()
        inputs = [torch.cat((prev, part.T), dim=1) for prev, part in zip(history, x.split([1, 2, 4]))]
        expected = [F.conv1d(seq, weight[:, None], groups=3).T for seq in inputs]
        output = batch_causal_conv(x, history, weight, 1, (0, 2, 6))
        torch.testing.assert_close(output, F.silu(torch.cat(expected)))
        torch.testing.assert_close(history, torch.stack([seq[:, -3:] for seq in inputs]))

    def test_decode_applies_decay_once_and_reads_after_third_update(self):
        gen = torch.Generator().manual_seed(17)
        q, k, v, state = [
            torch.randn(shape, generator=gen) for shape in ((2, 1, 8), (2, 1, 3, 8), (2, 1, 3, 4), (2, 1, 4, 8))
        ]
        decay = -torch.rand(2, 1, generator=gen)
        beta = torch.rand(2, 1, 3, generator=gen)
        output, final = gdp_decode(q, k, v, decay, beta, state)

        # Independent matrix form S' = S (I - beta k k^T) + beta v k^T.
        expected = state.double() * decay.double().exp()[..., None, None]
        for step in range(3):
            key = k[:, :, step].double().unsqueeze(-1)
            key = key / (key.square().sum(-2, keepdim=True) + 1e-6).sqrt()
            strength = beta[:, :, step, None, None].double()
            transform = torch.eye(8) - strength * key @ key.mT
            expected = expected @ transform + strength * v[:, :, step, :, None].double() @ key.mT
        query = q.double() / (q.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
        readout = (expected @ query.unsqueeze(-1)).squeeze(-1) / 8**0.5
        torch.testing.assert_close(final, expected.float())
        torch.testing.assert_close(output, readout.float())

    def test_decode_writeback_skips_null_and_empty_rows(self):
        def copy_rows(cache, packed, indices, starts, packed_indices, *, write_back):
            self.assertTrue(write_back)
            self.assertTrue(packed.is_contiguous())
            active = (indices >= 0) & (starts[1:] > starts[:-1])
            cache[indices[active]] = packed[active]

        slots = torch.tensor([2, 0, 1, 3])
        offsets = torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32)
        history = torch.arange(60).view(4, 5, 3).bfloat16()
        state = torch.arange(96).view(4, 2, 3, 4).float()
        conv_cache = torch.full((4, 3, 5), -1, dtype=torch.bfloat16).transpose(1, 2)
        pages = torch.full((4, 28), -1.0)
        state_cache = pages[:, :24].view_as(state)
        with patch("vllm_ascend.models.mistral_large5.ops.copy_conv_state", copy_rows):
            write_decode_states(conv_cache, state_cache, history, state, slots, offsets)
        for cache, updates in ((conv_cache, history), (state_cache, state)):
            torch.testing.assert_close(cache[[2, 1]], updates[[0, 2]])
            self.assertTrue((cache[[0, 3]] == -1).all())
        self.assertTrue((pages[:, 24:] == -1).all())

    def test_tp_experts_preserve_mx_groups_in_matmul_layout(self):
        buffer = torch.empty(8, 64, dtype=torch.uint8)
        scales = torch.arange(32, dtype=torch.uint8).view(8, 4) % 7 + 124
        # Low and high nibbles decode to 0.5 and 1.0. Each scale covers 32 values.
        values = torch.tensor([0.5, 1.0]).repeat(64)
        expected = values * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
        for projection, axis in (("w1", 1), ("w2", 0)):
            shards = []
            for rank in range(4):
                weight = copy_expert_shard(buffer.fill_(0x21), projection, rank, 4)
                # Reuse the same loader buffer for the scale tensor.
                scale = copy_expert_shard(buffer[:, :4].copy_(scales), projection, rank, 4)
                shards.append(dequantize_expert_shard(weight, scale))
            torch.testing.assert_close(torch.cat(shards, axis), expected.T.bfloat16(), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "scale group"):
            copy_expert_shard(scales, "w2", 0, 8)

    def test_routing_restores_order_with_padding_and_unused_experts(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        ids = torch.tensor([[3, 1], [1, 0], [-1, -1]])
        scores = torch.tensor([[0.25, 0.75], [0.6, 0.4], [0.0, 0.0]])
        grouped, order, ends = route_tokens(x, ids, 5)
        self.assertEqual(ends.tolist(), [3, 5, 5, 6, 6])
        gains = torch.tensor([2, 3, 5, 7, 11])
        result = grouped * gains.repeat_interleave(torch.diff(ends, prepend=ends.new_zeros(1)))[:, None]
        expected = x * (scores * gains[ids]).sum(1, keepdim=True)
        torch.testing.assert_close(combine_tokens(result, order, scores), expected)

    def test_routed_experts_round_before_squaring(self):
        x = torch.linspace(-20, 20, 128).bfloat16()
        expected = (16.0 * torch.tanh(x.float() / 16.0)).bfloat16().relu().square()
        torch.testing.assert_close(routed_clamped_relu2(x, 16.0), expected, rtol=0, atol=0)

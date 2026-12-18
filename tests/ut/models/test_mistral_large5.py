# SPDX-License-Identifier: Apache-2.0
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from vllm.config import CacheConfig, CompilationConfig, CompilationMode, CUDAGraphMode, ParallelConfig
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
    def _require_upstream_gdp(self):
        name = "vllm.models.mistral.mistral_large5.nvidia.gdp"
        try:
            return import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name and (exc.name == name or name.startswith(f"{exc.name}.")):
                self.skipTest("requires vLLM's Mistral Large 5 implementation")
            raise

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
            model_config=SimpleNamespace(enforce_eager=True),
            compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL),
            cache_config=CacheConfig(enable_prefix_caching=False),
            parallel_config=ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp"),
            speculative_config=None,
        )
        # --enforce-eager takes precedence even when a graph mode was supplied.
        NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.cache_config.mamba_ssm_cache_dtype, "float32")

        config.model_config.enforce_eager = False
        config.compilation_config = CompilationConfig()
        NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.NONE)
        config.compilation_config = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
        NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.mode, CompilationMode.NONE)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.FULL_DECODE_ONLY)
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE):
            config.compilation_config = CompilationConfig(cudagraph_mode=mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY"):
                NanoConfig.verify_and_update_config(config)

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

    def test_gdp_prefill_hands_off_both_caches_to_decode(self):
        gdp = self._require_upstream_gdp()
        from vllm_ascend.models.mistral_large5 import attention

        # Run the adapter around a CPU reference for the device recurrence.
        # Asymmetric dimensions make a missing state transpose observable.
        def chunk_reference(q, k, v, g, beta, *, initial_state, cu_seqlens, prebuilt_meta, **kwargs):
            self.assertTrue(kwargs["output_final_state"])
            self.assertTrue(kwargs["use_qk_l2norm_in_kernel"])
            self.assertEqual(cu_seqlens.tolist(), [0, 66])
            self.assertEqual(prebuilt_meta.chunk_indices_chunk64.tolist(), [[0, 0], [0, 1]])
            state = initial_state
            outputs = []
            for step in range(q.size(1)):
                key = k[:, step].double()
                key = key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
                state = state * g[:, step].double().exp()[..., None, None]
                error = v[:, step] - (key.unsqueeze(-2) @ state).squeeze(-2)
                state = state + key.unsqueeze(-1) * (error * beta[:, step, :, None]).unsqueeze(-2)
                query = q[:, step].double()
                query = query / (query.square().sum(-1, keepdim=True) + 1e-6).sqrt()
                outputs.append(((query.unsqueeze(-2) @ state).squeeze(-2) / q.size(-1) ** 0.5).to(q.dtype))
            return torch.stack(outputs, dim=1), state.float()

        gen = torch.Generator().manual_seed(21)
        hidden = torch.randn(23, 22, generator=gen)
        weight = torch.randn(22, 4, generator=gen) / 4
        conv_cache = torch.full((2, 22, 3), 5.0)
        state_cache = torch.full((2, 1, 2, 4), 5.0)
        cfg = SimpleNamespace(
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
            scheduler_config=SimpleNamespace(max_num_seqs=1),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_num_value_heads=1)),
        )
        layer = SimpleNamespace(
            num_householder=3,
            local_k_heads=1,
            local_v_heads=1,
            head_k_dim=4,
            head_v_dim=2,
            q_dim=4,
            k_dim=12,
            v_dim=6,
            output_dim=2,
            tp_size=1,
            vllm_config=cfg,
            conv1d=SimpleNamespace(weight=weight),
            kv_cache=(conv_cache, state_cache),
            get_state_dtype=lambda: (torch.float32, torch.float32),
            wqkv_gate=lambda x: (F.pad(x, (0, 2)), None),
            w_decay_beta=lambda x: (x[:, :4], None),
            _gates=lambda decay, beta: (-decay.abs(), beta.sigmoid() * 0.5),
            o_norm=lambda x, gate: x,
            o_proj=lambda x: (x, None),
        )
        for name in ("_project", "_prefill", "_profile_prefill"):
            setattr(layer, name, getattr(attention.NanoGDP, name).__get__(layer))
        for name in ("_split_qkv", "_beta_logits"):
            setattr(layer, name, getattr(gdp.MistralGDPAttention, name).__get__(layer))
        layer._conv_state_and_weight = lambda: (conv_cache, weight)
        prefill_offsets = torch.tensor([0, 66], dtype=torch.int32)
        prefill = SimpleNamespace(
            chunk=SimpleNamespace(cu_seqlens_host=(0, 22)),
            step_offsets=prefill_offsets,
            step_chunks=SimpleNamespace(chunk_indices_chunk64=torch.tensor([[0, 0], [0, 1]])),
        )

        def run(start, end, slot, prompt=False):
            layer._metadata = lambda: SimpleNamespace(
                num_decodes=int(not prompt),
                num_decode_tokens=int(not prompt),
                num_actual_tokens=end - start,
                num_prefills=int(prompt),
                non_spec_query_start_loc=torch.tensor([0, end - start]),
                non_spec_state_indices_tensor=torch.tensor([slot]),
                non_spec_prefill_metadata=prefill,
            )
            return attention.NanoGDP.forward(layer, torch.arange(start, end), hidden[start:end])

        with patch.object(attention, "chunk_gated_delta_rule", chunk_reference):
            prompt_output = run(0, 22, 0, prompt=True)
            next_output = run(22, 23, 0)
            token_outputs = torch.cat([run(i, i + 1, 1) for i in range(23)])
            torch.testing.assert_close(prompt_output, token_outputs[:-1])
            torch.testing.assert_close(next_output, token_outputs[-1:])
            torch.testing.assert_close(conv_cache[0], conv_cache[1])
            torch.testing.assert_close(state_cache[0], state_cache[1])

            before = (conv_cache.clone(), state_cache.clone())
            layer._metadata = lambda: None
            with patch.object(attention, "get_forward_context", return_value=SimpleNamespace(attn_metadata=None)):
                profiled = attention.NanoGDP.forward(layer, torch.arange(22), hidden[:22])
            torch.testing.assert_close(profiled, prompt_output)
            torch.testing.assert_close((conv_cache, state_cache), before)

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

    def test_expert_loader_bounds_pending_shards_for_unpaired_input(self):
        self._require_upstream_gdp()
        from vllm_ascend.models.mistral_large5 import model

        params = {f"layer.experts.{p}": torch.zeros(2, 32, 2, dtype=torch.bfloat16) for p in ("w1", "w2")}
        loader = SimpleNamespace(
            config=SimpleNamespace(hybrid_layer_pattern=""),
            num_moe_layers=1,
            num_routed_experts=2,
            named_parameters=params.items,
            named_modules=lambda: (),
            _packed_weights_mapper=lambda: None,
        )

        def checkpoint(first, second):
            weight = torch.empty(2, 16, dtype=torch.uint8)
            scale = torch.empty(2, 1, dtype=torch.uint8)
            for leaf in (first, second):
                if leaf == second:
                    # The first shard fits the host budget. The remaining
                    # unmatched tensors are staged in their BF16 destinations.
                    self.assertFalse(params["layer.experts.w1"][0].any())
                    self.assertTrue(params["layer.experts.w2"][0].any())
                for i in range(2):
                    for projection in ("w1", "w2"):
                        name = f"layer.experts.{i}.{projection}.{leaf}"
                        yield name, weight.fill_(0x21 + i) if leaf == "weight" else scale.fill_(127 + i)

        with (
            patch.object(model, "blocks_of_sublayers", return_value=None),
            patch.object(model, "map_ml5_weight_name", side_effect=lambda name, _: name),
            patch.object(model, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(model, "get_tensor_model_parallel_world_size", return_value=1),
        ):
            for first, second in (("weight", "weight_scale"), ("weight_scale", "weight")):
                for target in params.values():
                    target.zero_()
                with (
                    self.subTest(first=first),
                    patch.object(model, "_MAX_PENDING_EXPERT_BYTES", 32 if first == "weight" else 2),
                ):
                    loaded = model.AscendNanoForCausalLM.load_weights(loader, checkpoint(first, second))
                    self.assertEqual(loaded, set(params))
                    expected = torch.tensor([[0.5, 1.0] * 16, [2.0, 2.0] * 16]).bfloat16()
                    for target in params.values():
                        torch.testing.assert_close(target, expected[:, :, None].expand_as(target), rtol=0, atol=0)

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

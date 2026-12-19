# SPDX-License-Identifier: Apache-2.0
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from vllm import ModelRegistry
from vllm.config import CacheConfig, CompilationConfig, CompilationMode, CUDAGraphMode, ParallelConfig

from vllm_ascend.models.mistral5.config import Mistral5NanoConfig
from vllm_ascend.models.mistral5.gdp_metadata import NanoGDPMetadataBuilder
from vllm_ascend.models.mistral5.ops import (
    batch_causal_conv,
    combine_tokens,
    copy_expert_shard,
    dequantize_expert_shard,
    route_tokens,
    routed_clamped_relu2,
    write_decode_states,
)


class TestMistral5Nano(unittest.TestCase):
    def _import_nano(self, module):
        if "Mistral5ForCausalLM" not in ModelRegistry.get_supported_archs():
            self.skipTest("requires vLLM's Mistral 5 implementation")
        return import_module(f"vllm_ascend.models.mistral5.{module}")

    def test_indexer_vector_scale_and_rounding(self):
        sparse = self._import_nano("sparse")
        # The second vector crosses the 448 threshold and needs a new scale.
        x = torch.tensor([[448.0, 1.0625, -1.125], [449.0, -0.5, 32.0], [0.0, 0.0, 0.0]])
        expected = torch.tensor([[448.0, 1.0, -1.125], [448.0, -0.5, 32.0], [0.0, 0.0, 0.0]])
        torch.testing.assert_close(sparse.round_index(x, 1e-10).float(), expected)

    def test_sparse_mqa_runtime_pages(self):
        sparse = self._import_nano("sparse")
        spec = SimpleNamespace(block_size=256, num_kv_heads=1, head_size=512, head_size_v=128, dtype=torch.bfloat16)
        shapes, dtypes = sparse.NanoSparseBackend.get_runtime_shapes_and_dtypes(spec, 3, kernel_block_size=128)
        self.assertEqual(shapes, ((6, 128, 640),))
        self.assertEqual(dtypes, (torch.bfloat16,))
        with self.assertRaisesRegex(ValueError, "geometry"):
            sparse.NanoSparseBackend.get_runtime_shapes_and_dtypes(spec, 3, kernel_block_size=96)

    def test_sparse_hybrid_cache_binding(self):
        sparse = self._import_nano("sparse")
        layer = sparse.NanoSparseAttention.__new__(sparse.NanoSparseAttention)
        torch.nn.Module.__init__(layer)
        # A leading offset models another layer sharing the backing pool.
        buf = torch.zeros(4, 128 * 640, dtype=torch.bfloat16)
        kv = buf[1:, : 128 * 512].view(3, 128, 1, 512)
        index = buf[1:, 128 * 512 :].view(3, 128, 1, 128)
        layer.bind_kv_cache((kv, index))
        (page,) = layer.kv_cache
        self.assertEqual(page.shape, (3, 128, 640))
        self.assertEqual(page.data_ptr(), kv.data_ptr())
        page.fill_(1)
        self.assertTrue(index.all() and kv.all())
        self.assertFalse(buf[0].any())
        with self.assertRaisesRegex(ValueError, "adjacent"):
            layer.bind_kv_cache((kv, index.clone()))
        with self.assertRaisesRegex(ValueError, "adjacent"):
            layer.bind_kv_cache((kv, index[:2]))

    def test_sparse_page_maps_preserve_physical_slots(self):
        sparse = self._import_nano("sparse")
        for block in (128, 256):
            # Two requests with shuffled pages, a partially filled last page
            # and a padded row. Include all four packed attention subblocks.
            table = torch.tensor([[3, 1], [4, 2]], dtype=torch.int32)
            slots = (table.flatten().long()[:, None] * block + torch.arange(block)).flatten()
            slots = torch.cat((slots, torch.tensor([-1])))
            kv, idx, write_kv, write_idx = sparse.page_maps(table, slots, block)
            self.assertEqual((write_kv[-1], write_idx[-1]), (-1, -1))
            self.assertEqual(kv.dtype, torch.int32)
            self.assertEqual(idx.dtype, torch.int32)
            cache = torch.full((5, block, 640), -1, dtype=torch.int32)
            cache.view(-1, 512)[write_kv[:-1]] = slots[:-1, None].int()
            cache.view(-1, 128)[write_idx[:-1]] = -slots[:-1, None].int()
            self.assertTrue((cache[0] == -1).all())
            keys = cache.view(-1, block // 4, 512)[kv.long()].reshape(-1, 512)
            index = cache.view(-1, block, 128)[idx.long()].reshape(-1, 128)
            self.assertTrue((keys == slots[:-1, None]).all())
            self.assertTrue((index == -slots[:-1, None]).all())

    def test_sparse_mqa_packed_algebra(self):
        g = torch.Generator().manual_seed(372)
        q, k, v = (torch.randn(n, 256, generator=g) for n in (4, 31, 31))
        selected = torch.tensor([0, 2, 13, 27, 30])
        expected = ((q @ k[selected].T) / 16).softmax(-1) @ v[selected]
        packed = torch.cat((k, v), -1)[selected]
        full = (F.pad(q, (0, 256)) @ packed.T / 16).softmax(-1) @ packed
        torch.testing.assert_close(full[:, 256:], expected)

    def test_nano_inherits_upstream_forward(self):
        model = self._import_nano("model")
        for local, parent in (
            (model.NanoMoE, model.moe.MistralLatentMoE),
            (model.NanoBlock, model.mistral5.Mistral5DecoderLayer),
            (model.NanoModel, model.mistral5.Mistral5Model),
            (model.AscendMistral5NanoForCausalLM, model.mistral5.Mistral5ForCausalLM),
        ):
            self.assertIs(local.forward, parent.forward)

    def test_sparse_mqa_context_limit(self):
        quant = {"quant_method": "mistral5", "mxfp8_linears": True}
        text = SimpleNamespace(
            hidden_size=3072,
            moe_latent_size=768,
            linear_num_householder=3,
            index_topk=2048,
            index_n_heads=4,
            index_head_dim=128,
            num_key_value_heads=1,
            head_dim=256,
            quantization_config=quant,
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
            max_model_len=1_048_577,
        )
        with self.assertRaisesRegex(ValueError, "max-model-len"):
            Mistral5NanoConfig.verify_and_update_model_config(model)
        model.max_model_len = 1_048_576
        text.index_n_heads = 8
        with self.assertRaisesRegex(ValueError, "index heads"):
            Mistral5NanoConfig.verify_and_update_model_config(model)
        text.index_n_heads = 4
        Mistral5NanoConfig.verify_and_update_model_config(model)
        self.assertFalse(hasattr(text, "index_topk"))
        self.assertEqual(text.nano_topk, 2048)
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
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.cache_config.mamba_ssm_cache_dtype, "float32")

        config.model_config.enforce_eager = False
        config.compilation_config = CompilationConfig()
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.NONE)
        config.compilation_config = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.mode, CompilationMode.NONE)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.FULL_DECODE_ONLY)
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE):
            config.compilation_config = CompilationConfig(cudagraph_mode=mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY"):
                Mistral5NanoConfig.verify_and_update_config(config)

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

    def test_gdp_prefill_pads_kernel_values_only(self):
        attention = self._import_nano("attention")
        layer = SimpleNamespace(num_householder=3)
        q = torch.randn(2, 1, 128)
        k = torch.randn(2, 1, 3, 128)
        v = torch.randn(2, 1, 3, 64)
        state = torch.randn(1, 1, 64, 128)

        def chunk(*, v, initial_state, **kwargs):
            self.assertEqual(v.shape, (1, 6, 1, 128))
            self.assertEqual(initial_state.shape, (1, 1, 128, 128))
            self.assertEqual(v[..., 64:].count_nonzero(), 0)
            self.assertEqual(initial_state[..., 64:].count_nonzero(), 0)
            return v, initial_state + 1

        with patch.object(attention, "chunk_gated_delta_rule", chunk):
            out, final = attention.NanoGDP._prefill(
                layer, q, k, v, torch.zeros(2, 1), torch.ones(2, 1, 3), state, torch.tensor([0, 6]), None
            )
        torch.testing.assert_close(out, v[:, :, -1])
        torch.testing.assert_close(final, state + 1)

    def test_gdp_prefill_hands_off_both_caches_to_decode(self):
        attention = self._import_nano("attention")

        def chunk_reference(q, k, v, g, beta, *, initial_state, cu_seqlens, **kwargs):
            self.assertEqual(cu_seqlens.tolist(), [0, 66])
            q = q.double() / (q.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            k = k.double() / (k.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            state, outputs = initial_state.double(), []
            for i in range(66):
                key, strength = k[:, i, :, :, None], beta[:, i, :, None, None]
                state = g[:, i, :, None, None].exp() * ((torch.eye(2) - strength * key @ key.mT) @ state)
                state = state + strength * key @ v[:, i, :, None, :].double()
                outputs.append((q[:, i, :, None, :] @ state).squeeze(-2) / 2**0.5)
            return torch.stack(outputs, dim=1).float(), state.float()

        # The two slots begin dirty. The unequal K/V dimensions expose state layout errors.
        hidden = torch.randn(23, 11, generator=torch.Generator().manual_seed(21))
        conv, state = torch.ones(2, 11, 1), torch.ones(2, 1, 1, 2)
        weight = torch.tensor([[0.2, 0.5]]).expand(11, 2)
        prefill = SimpleNamespace(
            chunk=SimpleNamespace(cu_seqlens_host=(0, 22)), step_offsets=torch.tensor([0, 66]), step_chunks=None
        )

        def split(x):
            q, k, v = x.split((2, 6, 3), dim=1)
            return q.reshape(-1, 1, 2), k.reshape(-1, 1, 3, 2), v.reshape(-1, 1, 3, 1)

        layer = SimpleNamespace(
            num_householder=3,
            local_v_heads=1,
            head_v_dim=1,
            kv_cache=(conv, state),
            vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)),
            _project=lambda x, qkv_gate_input=None: (x, None, -x[:, :1].abs(), x[:, None, :3].sigmoid()),
            _split_qkv=split,
            _conv_state_and_weight=lambda: (conv, weight),
            o_norm=lambda x, _: x,
            o_proj=lambda x: (x, None),
        )
        layer._prefill = attention.NanoGDP._prefill.__get__(layer)

        def run(start, end, slot):
            decode = int(end - start == 1)
            meta = SimpleNamespace(
                num_decodes=decode,
                num_decode_tokens=decode,
                num_prefills=1 - decode,
                num_actual_tokens=end - start,
                non_spec_prefill_metadata=prefill,
                non_spec_query_start_loc=torch.tensor([0, end - start]),
                non_spec_state_indices_tensor=torch.tensor([slot]),
            )
            layer._metadata = lambda: meta
            return attention.NanoGDP.forward(layer, torch.arange(start, end), hidden[start:end])

        with patch.object(attention, "chunk_gated_delta_rule", chunk_reference):
            chunked = torch.cat((run(0, 22, 0), run(22, 23, 0)))
        tokenwise = torch.cat([run(i, i + 1, 1) for i in range(23)])
        torch.testing.assert_close(chunked, tokenwise)
        torch.testing.assert_close((conv[0], state[0]), (conv[1], state[1]))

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
        with patch("vllm_ascend.models.mistral5.ops.copy_conv_state", copy_rows):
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

    def test_expert_loader_stages_weights_first_within_host_budget(self):
        model = self._import_nano("model")
        loader = torch.nn.Module()
        loader.config = SimpleNamespace(hybrid_layer_pattern="ME")
        loader.num_moe_layers = loader.num_routed_experts = 1
        loader._packed_weights_mapper = lambda: None
        loader.model = torch.nn.Module()
        layer = torch.nn.Module()
        loader.model.layers = torch.nn.ModuleList([layer])
        layer.mlp = torch.nn.Module()
        experts = torch.nn.ParameterDict(
            {p: torch.nn.Parameter(torch.zeros(1, 32, 1, dtype=torch.bfloat16)) for p in ("w1", "w2")}
        )
        layer.mlp.experts = experts

        def checkpoint():
            for projection in ("w1", "w2"):
                yield f"layers.1.experts.0.{projection}.weight", torch.full((1, 16), 0x21, dtype=torch.uint8)
            self.assertFalse(experts.w1.any())
            self.assertTrue(experts.w2.any())
            for projection in ("w1", "w2"):
                yield f"layers.1.experts.0.{projection}.weight_scale", torch.full((1, 1), 127, dtype=torch.uint8)

        with (
            patch.object(model, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(model, "get_tensor_model_parallel_world_size", return_value=1),
            patch.object(model, "_MAX_PENDING_EXPERT_BYTES", 16),
        ):
            model.AscendMistral5NanoForCausalLM.load_weights(loader, checkpoint())
        expected = torch.tensor([0.5, 1.0] * 16, dtype=torch.bfloat16).view(1, 32, 1)
        for expert in experts.values():
            torch.testing.assert_close(expert, expected)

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

# SPDX-License-Identifier: Apache-2.0
import unittest
from contextlib import contextmanager
from importlib import import_module
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from torch import nn
from vllm import ModelRegistry
from vllm.config import CacheConfig, CompilationConfig, CompilationMode, CUDAGraphMode, ParallelConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayout, KVCacheTensor, MambaSpec

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.models.mistral5.config import Mistral5NanoConfig
from vllm_ascend.models.mistral5.gdp_metadata import NanoGDPBackend, NanoGDPMetadataBuilder
from vllm_ascend.models.mistral5.ops import (
    batch_causal_conv,
    combine_tokens,
    copy_expert_shard,
    dequantize_expert_shard,
    route_tokens,
    routed_clamped_relu2,
    write_decode_states,
)
from vllm_ascend.models.mistral5.sparse import NanoSparseAttention, NanoSparseBackend
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers
from vllm_ascend.worker.v2 import attn_utils


class TestMistral5Nano(unittest.TestCase):
    def _import_nano(self, module):
        if "Mistral5ForCausalLM" not in ModelRegistry.get_supported_archs():
            self.skipTest("requires vLLM's Mistral 5 implementation")
        return import_module(f"vllm_ascend.models.mistral5.{module}")

    def test_indexer_vector_scale_and_rounding(self):
        round_index = self._import_nano("sparse").round_index
        values = torch.tensor([[448.0, 1.0625], [449.0, 0.0]])
        torch.testing.assert_close(round_index(values, 1e-10).float(), torch.tensor([[448.0, 1.0], [448.0, 0.0]]))

    def test_sparse_page_maps_preserve_physical_slots(self):
        page_maps = self._import_nano("sparse").page_maps
        _, _, kv, index = page_maps(torch.tensor([[3, 1]]), torch.tensor([511, 135, -1]), 128)
        torch.testing.assert_close((kv, index), (torch.tensor([607, 167, -1]), torch.tensor([2559, 1159, -1])))

    def test_sparse_page_maps_reuse_forward_metadata(self):
        sparse = self._import_nano("sparse")
        context = SimpleNamespace(additional_kwargs={})
        table = torch.tensor([[3, 1]])
        slots = torch.tensor([511, 135, -1])
        meta = object()

        with patch.object(sparse, "page_maps", wraps=sparse.page_maps) as build:
            first = sparse._page_maps_for_forward(context, meta, table, slots, 128)
            second = sparse._page_maps_for_forward(context, meta, table, slots, 128)
            other = sparse._page_maps_for_forward(context, object(), table, slots, 128)

        self.assertIs(first, second)
        self.assertIsNot(first, other)
        self.assertEqual(build.call_count, 2)
        self.assertIs(context.additional_kwargs["mistral5_sparse_page_maps"][(id(meta), 128)][0], meta)

    def test_lightning_indexer_head_padding(self):
        sparse = self._import_nano("sparse")
        q = torch.zeros(1, 1, 256, dtype=torch.bfloat16)
        args = (None, None, None, None, None, None, 2048)
        with (
            patch.object(sparse.torch_npu, "npu_lightning_indexer", return_value=(None, None), create=True) as indexer,
            patch.object(
                sparse.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(torch.cat((q, q), -1), None, None),
                create=True,
            ),
        ):
            for heads in (4, 8):
                with self.subTest(heads=heads):
                    iq = torch.ones(1, heads, 128, dtype=q.dtype)
                    weights = torch.arange(1, heads + 1, dtype=torch.float32).reshape(1, heads)
                    sparse.native_attention(q, iq, weights, *args)
                    actual = indexer.call_args.kwargs
                    torch.testing.assert_close(actual["query"], F.pad(iq, (0, 0, 0, 8 - heads)))
                    torch.testing.assert_close(actual["weights"], F.pad(weights.to(q.dtype), (0, 8 - heads)))
                    if heads == 8:
                        self.assertIs(actual["query"], iq)

    def test_flash_sparse_indexer_geometry(self):
        text = SimpleNamespace(
            hidden_size=5632,
            moe_latent_size=1536,
            linear_num_householder=3,
            index_topk=2048,
            index_n_heads=4,
            index_head_dim=128,
            num_key_value_heads=1,
            head_dim=256,
        )
        model = SimpleNamespace(
            hf_text_config=text,
            hf_config=text,
            dtype=torch.bfloat16,
            multimodal_config=None,
            quantization=None,
            quantization_config=None,
            model_arch_config=SimpleNamespace(quantization_config=None),
            max_model_len=2049,
        )
        with self.assertRaisesRegex(ValueError, "sparse MQA"):
            Mistral5NanoConfig.verify_and_update_model_config(model)
        text.index_n_heads = 8
        Mistral5NanoConfig.verify_and_update_model_config(model)
        self.assertEqual(text.nano_topk, 2048)

    def test_multimodal_config(self):
        for hidden_size, latent_size in ((3072, 768), (5632, 1536)):
            with self.subTest(hidden_size=hidden_size):
                text = SimpleNamespace(
                    hidden_size=hidden_size, moe_latent_size=latent_size, linear_num_householder=3, index_topk=2048
                )
                vision = SimpleNamespace(image_token_id=10)
                config = SimpleNamespace(
                    hf_config=SimpleNamespace(text_config=text, vision_config=vision),
                    hf_text_config=text,
                    multimodal_config=SimpleNamespace(language_model_only=False),
                    dtype=torch.bfloat16,
                    quantization=None,
                    quantization_config=None,
                    model_arch_config=SimpleNamespace(quantization_config={"quant_method": "mistral5"}),
                    max_model_len=2048,
                )
                Mistral5NanoConfig.verify_and_update_model_config(config)
                self.assertFalse(config.multimodal_config.language_model_only)
                self.assertIs(config.hf_config.vision_config, vision)
                self.assertEqual(config.hf_config.text_config.nano_topk, 2048)
                self.assertIsNone(config.model_arch_config.quantization_config)

    def test_mistral5_graph_modes_are_opt_in(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, hf_text_config=SimpleNamespace(hidden_size=3072)),
            compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL),
            cache_config=CacheConfig(enable_prefix_caching=False),
            parallel_config=ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp"),
            speculative_config=None,
        )
        # --enforce-eager takes precedence even when a graph mode was supplied.
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.cache_config.mamba_ssm_cache_dtype, "float32")

        config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=4)
        with self.assertRaisesRegex(ValueError, "one to three"):
            Mistral5NanoConfig.verify_and_update_config(config)
        config.speculative_config.num_speculative_tokens = 1
        with self.assertRaisesRegex(ValueError, "checkpoint's MTP head"):
            Mistral5NanoConfig.verify_and_update_config(config)
        config.speculative_config.draft_model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="mistral5_mtp")
        )
        Mistral5NanoConfig.verify_and_update_config(config)
        config.model_config.enforce_eager = False
        config.compilation_config = CompilationConfig(
            cudagraph_mode=CUDAGraphMode.PIECEWISE, use_breakable_cudagraph=True
        )
        with self.assertRaisesRegex(ValueError, "piecewise graphs require speculation disabled"):
            Mistral5NanoConfig.verify_and_update_config(config)
        config.model_config.hf_text_config.hidden_size = 5632
        with self.assertRaisesRegex(ValueError, "Flash requires speculation disabled"):
            Mistral5NanoConfig.verify_and_update_config(config)
        config.speculative_config = None
        config.compilation_config = CompilationConfig()
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.NONE)
        config.compilation_config = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.mode, CompilationMode.NONE)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.FULL_DECODE_ONLY)
        for hidden_size in (3072, 5632):
            config.model_config.hf_text_config.hidden_size = hidden_size
            for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE):
                with self.subTest(hidden_size=hidden_size, mode=mode):
                    config.compilation_config = CompilationConfig(cudagraph_mode=mode, use_breakable_cudagraph=False)
                    with self.assertRaisesRegex(ValueError, "breakable"):
                        Mistral5NanoConfig.verify_and_update_config(config)
                    config.compilation_config.use_breakable_cudagraph = True
                    Mistral5NanoConfig.verify_and_update_config(config)
                    self.assertEqual(config.compilation_config.cudagraph_mode, mode)
                    self.assertEqual(config.compilation_config.mode, CompilationMode.NONE)
        config.compilation_config = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL)
        with self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY"):
            Mistral5NanoConfig.verify_and_update_config(config)

    @staticmethod
    @contextmanager
    def _capture_attention():
        from vllm.compilation import breakable_cudagraph

        # Simulate a graph break without a device. Replay must update the buffer
        # already held by the downstream segment, including newly padded rows.
        callbacks = []

        def record(fn):
            callbacks.append(fn)
            fn()

        capture = SimpleNamespace(_capturing=True, add_eager=record)
        with (
            patch.object(breakable_cudagraph.BreakableCUDAGraphCapture, "current", return_value=capture),
            patch.object(breakable_cudagraph, "weak_ref_tensor", side_effect=lambda value: value),
        ):
            yield callbacks

    def test_piecewise_gdp_refreshes_captured_output(self):
        from vllm.forward_context import ForwardContext, override_forward_context
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        attention = self._import_nano("attention")

        def context(rows):
            meta = GDNAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=rows,
                num_decode_tokens=rows,
                num_spec_decodes=0,
                num_spec_decode_tokens=0,
                num_actual_tokens=rows,
            )
            return ForwardContext(no_compile_layers={}, attn_metadata={"gdp": meta}, slot_mapping={})

        layer = SimpleNamespace(
            prefix="gdp",
            _project=lambda x, qkv_gate_input: (x + qkv_gate_input, None, None, None),
            _conv_state_and_weight=lambda: (torch.empty(1, 2, 1), torch.empty(2, 2)),
            kv_cache=(None, None),
            _regular=lambda meta, caches, positions, mixed, decay, beta: mixed,
            o_norm=lambda x, _: x,
            o_proj=lambda x: (x, None),
        )
        layer._metadata = attention.NanoGDP._metadata.__get__(layer)
        layer._forward_gdp = attention.NanoGDP._forward_gdp.__get__(layer)
        positions = torch.arange(3)
        hidden = torch.ones(3, 2)
        gate = torch.ones_like(hidden)
        with override_forward_context(context(3)), self._capture_attention() as callbacks:
            output = attention.NanoGDP.forward(layer, positions, hidden, qkv_gate_input=gate)
        torch.testing.assert_close(output, torch.full_like(hidden, 2))
        hidden.fill_(3)
        with override_forward_context(context(2)):
            callbacks[0]()
        torch.testing.assert_close(output, torch.tensor([[4.0, 4.0], [4.0, 4.0], [0.0, 0.0]]))

    def test_piecewise_sparse_mqa_refreshes_captured_output(self):
        attention = self._import_nano("attention")
        layer = SimpleNamespace(
            qkv_proj=lambda x: (x, None),
            sizes=(2, 1, 1),
            indexer=object(),
            attn=object(),
            o_proj=lambda x: (x, None),
        )
        hidden = torch.arange(8, dtype=torch.float32).view(2, 4)
        normed = torch.ones(2, 2)

        def sparse_mqa(attn, indexer, x, q, k, v):
            return x + q + k - v

        with patch.object(attention, "sparse_mqa", sparse_mqa), self._capture_attention() as callbacks:
            output = attention.NanoMQA.forward(layer, hidden, normed_hidden_states=normed)
        torch.testing.assert_close(output, hidden[:, :2])
        self.assertEqual(len(callbacks), 1)
        hidden.copy_(torch.tensor([[3.0, 4.0, 5.0, 1.0], [6.0, 7.0, 2.0, 3.0]]))
        normed.fill_(2)
        callbacks[0]()
        torch.testing.assert_close(output, torch.tensor([[9.0, 10.0], [7.0, 8.0]]))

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
            num_spec=0,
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
        layer._regular = attention.NanoGDP._regular.__get__(layer)
        layer._forward_gdp = attention.NanoGDP._forward_gdp.__get__(layer)

        def run(start, end, slot):
            decode = int(end - start == 1)
            meta = SimpleNamespace(
                num_decodes=decode,
                num_spec_decodes=0,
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

        # A padded decode row targets the null block even in combined mode.
        layer.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        padded = SimpleNamespace(
            num_decodes=2,
            num_prefills=0,
            non_spec_prefill_metadata=None,
            non_spec_query_start_loc=torch.tensor([0, 1, 2]),
            non_spec_state_indices_tensor=torch.tensor([1, 0]),
        )
        mixed, _, decay, beta = layer._project(hidden[:2])
        with patch.object(attention, "write_decode_states") as write:
            layer._regular(padded, (conv, state, weight), torch.ones(2), mixed, decay, beta)
        write.assert_called_once()
        torch.testing.assert_close(write.call_args.args[4], padded.non_spec_state_indices_tensor)
        layer.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

        # Resume from column 1 after a partial rejection, with one fewer token in the next window.
        conv[0].zero_()
        state[0].zero_()
        meta = SimpleNamespace(
            spec_state_indices_tensor=torch.tensor([[0, 1, 0]]),
            spec_query_start_loc=torch.tensor([0, 2]),
            num_accepted_tokens=torch.tensor([2]),
        )
        x, _, decay, beta = layer._project(hidden[1:3])

        def gather(cache, packed, slots, *args, write_back):
            self.assertFalse(write_back)
            packed[: slots.numel()].copy_(cache[slots])

        def recurrent(*, q, k, v, g, beta, o, h0, ht, ssm_state_indices, num_accepted_tokens, **kwargs):
            slots = ssm_state_indices[0]
            current = h0[slots[num_accepted_tokens.item() - 1]]
            for i, slot in enumerate(slots):
                key = k.flatten(0, 1)[i]
                current = current * g.flatten(0, 1)[i].exp()
                error = v.flatten(0, 1)[i] - (current * key).sum(-1)
                current = current + beta.flatten(0, 1)[i] * error.unsqueeze(-1) * key
                o.flatten(0, 1)[i] = (current * q.flatten(0, 1)[i]).sum(-1)
                if slot:
                    ht[slot] = current

        with (
            patch.object(attention, "write_decode_states") as write,
            patch("vllm_ascend.models.mistral5.ops.fused_recurrent_gated_delta_rule_fwd_kernel") as kernel,
            patch("vllm_ascend.models.mistral5.ops.copy_conv_state", gather),
        ):
            kernel.__getitem__.return_value.side_effect = recurrent
            out = attention.NanoGDP._verify(layer, meta, (conv, state, weight), x, decay, beta)
        self.assertEqual(write.call_args.args[4].tolist(), [0, 1, -1])
        expected = torch.cat([run(i, i + 1, 1) for i in (1, 2)])
        torch.testing.assert_close(out.flatten(1), expected)
        torch.testing.assert_close(tuple(t[1] for t in write.call_args.args[2:4]), (conv[1], state[1]))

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
        loader.model.sparse = True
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

    def test_unified_kv_cache_allocation_and_binding(self):
        """Verify Mistral 5 target, multimodal, and MTP caches allocate and bind via the unified path."""
        num_blocks = 2
        cases = [
            ("sparse_split_pages", "mistral5", "mistral5", True, True, 256, 128),
            ("dense_multimodal", "pixtral", "mistral5", False, True, 128, 128),
            ("mtp_standalone", "mistral5_mtp", "mistral5_mtp", True, False, 128, 128),
        ]
        for name, outer_type, text_type, sparse, with_gdp, block_size, kernel_block_size in cases:
            with self.subTest(case=name):
                mqa_spec = FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=512 if sparse else 256,
                    head_size_v=128 if sparse else 256,
                    dtype=torch.bfloat16,
                )
                page_bytes = mqa_spec.page_size_bytes
                layer_bytes = num_blocks * page_bytes
                mqa_layers = ["model.layers.1.self_attn.attn", "model.layers.2.self_attn.attn"]
                groups: list[KVCacheGroupSpec] = []
                placements: list[tuple[list[str], int]] = []
                offsets: dict[str, int] = {}
                owners: dict[str, Any] = {}
                offset = 0
                if with_gdp:
                    gdp_name = "model.layers.0.self_attn"
                    gdp_spec = MambaSpec(
                        block_size=block_size,
                        shapes=((3, 16), (2, 4, 8)),
                        dtypes=(torch.bfloat16, torch.float32),
                        page_size_padded=page_bytes,
                    )
                    groups.append(KVCacheGroupSpec(layer_names=[gdp_name], kv_cache_spec=gdp_spec))
                    placements.append(([gdp_name], offset))
                    offsets[gdp_name] = offset
                    offset += layer_bytes
                    owners[gdp_name] = SimpleNamespace(get_attn_backend=lambda: NanoGDPBackend)
                groups.append(KVCacheGroupSpec(layer_names=mqa_layers, kv_cache_spec=mqa_spec))
                placements.append((mqa_layers, offset))
                for idx, layer_name in enumerate(mqa_layers):
                    offsets[layer_name] = offset + idx * layer_bytes
                    if sparse:
                        layer = NanoSparseAttention.__new__(NanoSparseAttention)
                        nn.Module.__init__(layer)
                        layer.get_attn_backend = lambda: NanoSparseBackend
                        owners[layer_name] = layer
                    else:
                        owners[layer_name] = SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend)
                offset += len(mqa_layers) * layer_bytes
                plan = KVCacheConfig(
                    num_blocks=num_blocks,
                    kv_cache_tensors=[
                        KVCacheTensor(
                            size=offset,
                            layers=layer_list,
                            offset=desc_offset,
                            layer_stride=layer_bytes,
                            block_stride=page_bytes,
                        )
                        for layer_list, desc_offset in placements
                    ],
                    kv_cache_groups=groups,
                )
                runtime = SimpleNamespace(
                    additional_config={},
                    kv_transfer_config=None,
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(model_type=outer_type),
                        hf_text_config=SimpleNamespace(model_type=text_type),
                    ),
                )
                with (
                    patch.object(attn_utils, "get_current_vllm_config", return_value=runtime),
                    patch.object(attn_utils, "get_layers_from_vllm_config", return_value=owners),
                    patch.object(
                        attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("unexpected legacy path"))
                    ),
                ):
                    caches = attn_utils.allocate_kv_cache_main(
                        plan, torch.device("cpu"), KVCacheLayout.LBNHC, [kernel_block_size] * len(groups)
                    )

                self.assertEqual(set(caches), set(offsets))
                first_name = next(iter(caches))
                first_view = caches[first_name][0]
                base_ptr = first_view.data_ptr() - offsets[first_name]
                self.assertEqual(
                    {view.untyped_storage().data_ptr() for parts in caches.values() for view in parts},
                    {first_view.untyped_storage().data_ptr()},
                )
                ratio = block_size // kernel_block_size
                for layer_name, parts in caches.items():
                    expected_ptr = base_ptr + offsets[layer_name]
                    expected_stride = page_bytes // ratio if layer_name in mqa_layers else page_bytes
                    for view in parts:
                        self.assertEqual(view.data_ptr(), expected_ptr)
                        self.assertEqual(view.stride(0) * view.element_size(), expected_stride)
                        expected_ptr += view[0].nbytes
                    if layer_name in mqa_layers and sparse:
                        self.assertEqual(len(parts), 1)
                        self.assertEqual(parts[0].shape, (num_blocks * ratio, kernel_block_size, 640))
                        self.assertEqual(parts[0].dtype, torch.bfloat16)
                        self.assertTrue(parts[0].is_contiguous())
                    elif layer_name in mqa_layers:
                        self.assertEqual(
                            [v.shape for v in parts], [(num_blocks * ratio, kernel_block_size, 1, 256)] * 2
                        )

                # Verify concrete byte-level write isolation across layers and sibling components.
                base_byte_offset = first_view.storage_offset() * first_view.element_size() - offsets[first_name]
                backing = torch.empty(0, dtype=torch.int8).set_(
                    first_view.untyped_storage(), base_byte_offset, (offset,), (1,)
                )
                for layer_idx, (layer_name, parts) in enumerate(caches.items(), start=1):
                    before = backing.clone()
                    for comp_idx, view in enumerate(parts):
                        view.fill_(layer_idx + comp_idx * 0.5)
                    start, end = offsets[layer_name], offsets[layer_name] + layer_bytes
                    for comp_idx, view in enumerate(parts):
                        self.assertTrue(torch.all(view == layer_idx + comp_idx * 0.5))
                    torch.testing.assert_close(backing[:start], before[:start])
                    torch.testing.assert_close(backing[end:], before[end:])

                if sparse:
                    bind_kv_cache_to_layers(caches, owners)
                    bound_layer = owners[mqa_layers[0]]
                    self.assertEqual(bound_layer.kv_cache, caches[mqa_layers[0]])
                    (page,) = caches[mqa_layers[0]]
                    with self.assertRaisesRegex(ValueError, "single packed"):
                        bound_layer.bind_kv_cache((page[..., :512], page[..., 512:]))
                    with self.assertRaisesRegex(ValueError, "contiguous BF16"):
                        bound_layer.bind_kv_cache((page.transpose(0, 1),))

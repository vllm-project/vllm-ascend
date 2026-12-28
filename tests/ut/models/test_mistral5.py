# SPDX-License-Identifier: Apache-2.0
import unittest
from contextlib import contextmanager
from importlib import import_module
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from vllm import ModelRegistry
from vllm.config import CacheConfig, CompilationConfig, CompilationMode, CUDAGraphMode, ParallelConfig

from vllm_ascend.models.mistral5.config import Mistral5NanoConfig
from vllm_ascend.models.mistral5.gdp_metadata import NanoGDPMetadataBuilder
from vllm_ascend.models.mistral5.ops import (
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

    def _gdp_layer_stub(self, cache_config):
        """A built GDP layer as the checkpoint helpers read it."""
        layer = torch.nn.Module()
        layer.vllm_config = SimpleNamespace(
            cache_config=cache_config,
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=4),
            compilation_config=SimpleNamespace(static_forward_context={}),
            kv_transfer_config=None,
        )
        layer.head_k_dim, layer.head_v_dim = 128, 64
        layer.prefill_state_v_dim = 128
        layer.num_v_heads, layer.tp_size = 24, 4
        layer.conv_kernel_size = 4
        # MambaBase defaults this to False; the stub is a bare Module.
        layer.use_replayssm = False
        layer._checkpoint_alignment = None
        return layer

    def _initialize_checkpoints(self, layer, enabled):
        from vllm_ascend.ops import gdn_checkpoint

        flag = SimpleNamespace(gdn_internal_prefill_checkpoints=enabled)
        with patch.object(gdn_checkpoint, "get_ascend_config", lambda: flag):
            gdn_checkpoint.initialize_gdn_checkpoints(layer)
        return gdn_checkpoint

    def test_prefix_caching_leaves_prefill_splits_to_the_scheduler(self):
        attention = self._import_nano("attention")
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            compilation_config=CompilationConfig(),
            cache_config=CacheConfig(enable_prefix_caching=True),
            parallel_config=ParallelConfig(tensor_parallel_size=1, distributed_executor_backend="mp"),
            speculative_config=None,
        )
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.cache_config.mamba_ssm_cache_dtype, "float32")
        # Every prefill chunk length is exact, so Mistral 5 asks for no chunk
        # alignment. Without the opt-in flag it takes no internal checkpoint
        # either: a prefill then stores its state only at the end of its chunk,
        # and the scheduler has to keep splitting prompts on block boundaries.
        self.assertEqual(attention.NanoGDP.get_prefill_chunk_alignment(SimpleNamespace()), 1)
        layer = self._gdp_layer_stub(config.cache_config)
        self._initialize_checkpoints(layer, enabled=False)
        self.assertIsNone(attention.NanoGDP.get_cache_checkpoint_alignment(layer))
        self.assertFalse(getattr(layer, "_ascend_internal_checkpoint_enabled", False))
        # Prefix caching and native MTP are accepted together; speculation
        # keeps the checks the shared hook already applies.
        config.model_config.hf_text_config = SimpleNamespace(hidden_size=3072)
        config.speculative_config = SimpleNamespace(
            method="mtp",
            num_speculative_tokens=2,
            draft_model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="mistral5_mtp")),
        )
        Mistral5NanoConfig.verify_and_update_config(config)
        # Flash shares the cache path, so prefix caching reaches it too, but it
        # keeps rejecting speculation.
        config.model_config.hf_text_config.hidden_size = 5632
        with self.assertRaisesRegex(ValueError, "Flash requires speculation disabled"):
            Mistral5NanoConfig.verify_and_update_config(config)
        config.speculative_config = None
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertTrue(config.cache_config.enable_prefix_caching)

    def test_gdp_checkpoints_snapshot_padded_values_and_store_cache_rows(self):
        attention = self._import_nano("attention")
        layer = self._gdp_layer_stub(CacheConfig(enable_prefix_caching=True))
        gdn_checkpoint = self._initialize_checkpoints(layer, enabled=True)
        # 64-wide value heads export; a 64-token grid is whole 64-step chunks.
        self.assertEqual(attention.NanoGDP.get_cache_checkpoint_alignment(layer), 64)
        self.assertTrue(layer._ascend_internal_checkpoint_enabled)

        layer._exports_checkpoints = True
        gdn_checkpoint.ensure_gdn_checkpoint_workspace(layer, torch.zeros(1))
        # The Triton store writes the value dimension in two 64-wide halves.
        self.assertEqual(tuple(layer._ascend_checkpoint_workspace.shape), (4, 6, 128, 128))

        snapshots = layer._ascend_checkpoint_workspace[:2]
        snapshots[:, :, :64] = 1.0
        snapshots[:, :, 64:] = 7.0
        layer.kv_cache = [None, torch.zeros(3, 6, 64, 128)]
        stored = {}
        layer._checkpoint_exporter = SimpleNamespace(export=lambda checkpoint, **kwargs: stored.update(kwargs))
        gdn_checkpoint.export_gdn_checkpoint(
            layer, object(), torch.zeros(5, 8), torch.zeros(3, 8, 3), torch.tensor([0, 5]), snapshots
        )
        rows = stored["recurrent_checkpoint"]
        # Each row must be the contiguous block of one cache page, with the
        # padded value channels left behind.
        self.assertEqual(rows[0].numel(), layer.kv_cache[1][0].numel())
        self.assertTrue(rows.is_contiguous())
        torch.testing.assert_close(rows, torch.ones_like(rows))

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
            checkpoint=None,
        )
        builder._attach_non_spec_prefill_metadata(meta, SimpleNamespace(cu_seqlens_host=starts), torch.arange(4))
        prefill = meta.non_spec_prefill_metadata
        self.assertEqual(prefill.chunk.cu_seqlens_host, starts)
        self.assertEqual(prefill.step_offsets.tolist(), [0, 30, 60, 126])
        self.assertEqual(prefill.step_chunks.cu_seqlens_host, (0, 30, 60, 126))
        self.assertEqual(prefill.step_chunks.chunk_indices_chunk64.tolist(), [[0, 0], [1, 0], [2, 0], [2, 1]])
        self.assertIsNone(prefill.step_checkpoint_offsets)

        # The planner's token offsets become whole 64-step kernel chunks.
        meta.checkpoint = SimpleNamespace(checkpoint_offsets=torch.tensor([0, 0, 64], dtype=torch.int32))
        builder._attach_non_spec_prefill_metadata(meta, SimpleNamespace(cu_seqlens_host=starts), torch.arange(4))
        step_checkpoints = meta.non_spec_prefill_metadata.step_checkpoint_offsets.tolist()
        self.assertEqual(step_checkpoints, [0, 0, 192])
        self.assertEqual([offset % 64 for offset in step_checkpoints], [0, 0, 0])

    def test_gdp_prefill_pads_kernel_values_only(self):
        attention = self._import_nano("attention")
        layer = SimpleNamespace(num_householder=3, prefill_state_v_dim=128)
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

        def normalize(x):
            return x.double() / (x.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()

        def chunk_reference(q, k, v, g, beta, *, initial_state, cu_seqlens, **kwargs):
            self.assertEqual(cu_seqlens.tolist(), [0, q.size(1)])
            q, k = normalize(q), normalize(k)
            state, outputs = initial_state.double(), []
            for i in range(q.size(1)):
                key, strength = k[:, i, :, :, None], beta[:, i, :, None, None]
                state = g[:, i, :, None, None].exp() * ((torch.eye(2) - strength * key @ key.mT) @ state)
                state = state + strength * key @ v[:, i, :, None, :].double()
                outputs.append((q[:, i, :, None, :] @ state).squeeze(-2) / 2**0.5)
            return torch.stack(outputs, dim=1).float(), state.float()

        def conv_update(x, conv_state, weight, *, conv_state_indices, activation, **kwargs):
            # The kernel takes [blocks, history, dim] states and [width, dim] filters.
            self.assertEqual((conv_state.shape[1:], weight.shape), ((1, 11), (2, 11)))
            inputs = torch.cat((conv_state[conv_state_indices], x[:, None]), dim=1)
            conv_state[conv_state_indices] = inputs[:, 1:]
            return F.silu((inputs * weight).sum(1))

        def conv_prefill(x, weight, bias, *, conv_states, query_start_loc, cache_indices, has_initial_state, **kw):
            self.assertEqual((conv_states.shape[1:], weight.shape, bias), ((1, 11), (2, 11), None))
            outputs = []
            for row, (start, end) in enumerate(zip(query_start_loc, query_start_loc[1:])):
                slot = cache_indices[row]
                history = conv_states[slot] * has_initial_state[row]
                inputs = torch.cat((history, x[start:end]))
                conv_states[slot] = inputs[1 - weight.size(0) :]
                outputs.append(F.silu((inputs.unfold(0, weight.size(0), 1) * weight.T).sum(-1)))
            return torch.cat(outputs)

        def gather_states(state, indices, has_initial_state, **kwargs):
            return state[indices.long()] * has_initial_state[:, None, None, None]

        def scatter_states(state, indices, source):
            self.assertTrue(source.is_contiguous())
            state[indices.long()] = source

        def decode_reference(q, k, v, g, beta, ssm_state, state_indices, query_start_loc):
            # One token per request: decay once, then one update per Householder step.
            rows = state_indices[:, 0]
            state = ssm_state[rows].double() * g.exp()[..., None, None]
            for step in range(k.size(2)):
                key = normalize(k[:, :, step])
                error = (v[:, :, step] - (state * key.unsqueeze(-2)).sum(-1)) * beta[:, :, step, None]
                state = state + error.unsqueeze(-1) * key.unsqueeze(-2)
            ssm_state[rows] = state.float()
            return ((state * normalize(q).unsqueeze(-2)).sum(-1) / 2**0.5).float()

        # Every slot begins dirty, each differently, so reusing a recycled slot's
        # state diverges. The unequal K/V dimensions expose state layout errors.
        hidden = torch.randn(23, 11, generator=torch.Generator().manual_seed(21))
        conv, state = torch.ones(3, 11, 1), torch.ones(3, 1, 1, 2)
        conv[1], state[1], conv[2], state[2] = 5.0, -3.0, -2.0, 7.0
        weight = torch.tensor([[0.2, 0.5]]).expand(11, 2)

        def split(x):
            q, k, v = x.split((2, 6, 3), dim=1)
            return q.reshape(-1, 1, 2), k.reshape(-1, 1, 3, 2), v.reshape(-1, 1, 3, 1)

        layer = SimpleNamespace(
            num_householder=3,
            num_spec=0,
            local_v_heads=1,
            head_v_dim=1,
            # Narrow synthetic heads, with the kernels patched out: no padding.
            prefill_state_v_dim=1,
            kv_cache=(conv, state),
            _project=lambda x, qkv_gate_input=None: (x, None, -x[:, :1].abs(), x[:, None, :3].sigmoid()),
            _split_qkv=split,
            conv1d=SimpleNamespace(weight=weight),
            _conv_filter_t=None,
            _exports_checkpoints=False,
            _conv_state_and_weight=lambda: (conv, weight),
            o_norm=lambda x, _: x,
            o_proj=lambda x: (x, None),
        )
        for name in ("_prefill", "_conv_filter", "_prefill_conv", "_regular", "_forward_gdp"):
            setattr(layer, name, getattr(attention.NanoGDP, name).__get__(layer))

        def run(*spans):
            """One forward over (start, end, slot) requests, decodes first.

            A request's one-token chunk is a decode only once it has state.
            """
            lengths = [end - start for start, end, _ in spans]
            decodes = sum(1 for start, end, _ in spans if end - start == 1 and start > 0)
            starts = torch.tensor(tuple(accumulate(lengths, initial=0)))
            prefill_starts = starts[decodes:] - starts[decodes]
            meta = SimpleNamespace(
                num_decodes=decodes,
                num_decode_tokens=decodes,
                num_prefills=len(spans) - decodes,
                num_actual_tokens=starts[-1],
                non_spec_prefill_metadata=SimpleNamespace(
                    step_offsets=3 * prefill_starts, step_chunks=None, step_checkpoint_offsets=None
                ),
                non_spec_query_start_loc=starts,
                non_spec_state_indices_tensor=torch.tensor([slot for *_, slot in spans]),
                prefill_query_start_loc=prefill_starts,
                prefill_state_indices=torch.tensor([slot for *_, slot in spans[decodes:]]),
                prefill_has_initial_state=torch.tensor([start > 0 for start, _, _ in spans[decodes:]]),
                checkpoint=None,
                num_spec_decodes=0,
            )
            layer._metadata = lambda: meta
            positions = torch.cat([torch.arange(start, end) for start, end, _ in spans])
            tokens = torch.cat([hidden[start:end] for start, end, _ in spans])
            return attention.NanoGDP.forward(layer, positions, tokens).split(lengths)

        # Slot 2 shares its batches with slot 1, so a prefill chunk and a decode
        # of another request run together, as they do under continuous batching.
        partners = {10: (0, 10, 2), 11: (10, 22, 2), 12: (22, 23, 2)}
        with (
            patch.object(attention, "chunk_gated_delta_rule", chunk_reference),
            patch.object(attention, "causal_conv1d_update_varlen", conv_update),
            patch.object(attention, "causal_conv1d_fn", conv_prefill),
            patch.object(attention, "gather_ssm_states", gather_states),
            patch.object(attention, "scatter_ssm_states_", scatter_states),
            patch.object(attention, "gated_delta_net_decode", decode_reference),
        ):
            chunked = torch.cat(run((0, 22, 0)) + run((22, 23, 0)))
            tokenwise, batched = [], []
            for i in range(23):
                outputs = run((i, i + 1, 1), *([partners[i]] if i in partners else []))
                tokenwise.append(outputs[0])
                batched.extend(outputs[1:])
        torch.testing.assert_close(chunked, torch.cat(tokenwise))
        torch.testing.assert_close(chunked, torch.cat(batched))
        for slot in (1, 2):
            torch.testing.assert_close((conv[0], state[0]), (conv[slot], state[slot]))

        # Decodes write through the kernels, so a padded row reaches both of
        # them as the slot the metadata gave rather than a separate writeback.
        padded = SimpleNamespace(
            num_decodes=2,
            num_prefills=0,
            non_spec_prefill_metadata=None,
            non_spec_query_start_loc=torch.tensor([0, 1, 2]),
            non_spec_state_indices_tensor=torch.tensor([1, 0]),
        )
        mixed, _, decay, beta = layer._project(hidden[:2])
        seen = {}

        def record_conv(*args, **kwargs):
            seen["conv"] = kwargs["conv_state_indices"]
            return conv_update(*args, **kwargs)

        def record_decode(*args):
            seen["decode"] = args[6]
            return decode_reference(*args)

        with (
            patch.object(attention, "causal_conv1d_update_varlen", record_conv),
            patch.object(attention, "gated_delta_net_decode", record_decode),
        ):
            layer._regular(padded, (conv, state, weight), torch.ones(2), mixed, decay, beta)
        torch.testing.assert_close(seen["conv"], padded.non_spec_state_indices_tensor)
        torch.testing.assert_close(seen["decode"].flatten(), padded.non_spec_state_indices_tensor)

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
            patch.object(attention, "chunk_gated_delta_rule", chunk_reference),
            patch.object(attention, "causal_conv1d_update_varlen", conv_update),
            patch.object(attention, "causal_conv1d_fn", conv_prefill),
            patch.object(attention, "gather_ssm_states", gather_states),
            patch.object(attention, "scatter_ssm_states_", scatter_states),
            patch.object(attention, "gated_delta_net_decode", decode_reference),
        ):
            kernel.__getitem__.return_value.side_effect = recurrent
            out = attention.NanoGDP._verify(layer, meta, (conv, state, weight), x, decay, beta)
            # The mocked writeback leaves slot 1 where the loop above left it,
            # so the same two tokens replayed there are the reference.
            expected = torch.cat(run((1, 2, 1)) + run((2, 3, 1)))
        self.assertEqual(write.call_args.args[4].tolist(), [0, 1, -1])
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

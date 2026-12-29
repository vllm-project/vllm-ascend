# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression tests for NOVA-KV backend selection and batched GQA."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.kv_cache_interface import KVQuantMode

from vllm_ascend.attention import attention_v1
from vllm_ascend.attention.attention_nova_kv import (
    AscendNovaKVBackend,
    AscendNovaKVImpl,
    AscendNovaKVMetadata,
    AscendNovaKVMetadataBuilder,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder, AscendAttentionState
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec as AttentionSpec
from vllm_ascend.core.kv_cache_dtype_handlers import Int8AscendHandler
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.nova_kv import gqa as nova_kv
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaKVGQACacheSpec


def _layer_args():
    return dict(
        num_heads=6,
        num_kv_heads=1,
        head_size=256,
        scale=1 / 16,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=NOVA_KV_CACHE_DTYPE,
        logits_soft_cap=None,
        attn_type=AttentionType.DECODER,
        kv_sharing_target_layer_name=None,
    )


class TestNovaKVAttention(unittest.TestCase):
    def test_selector_rejects_incompatible_layouts_before_lookup(self):
        for flag in ("use_mla", "use_sparse", "use_compress", "use_pcp", "use_dcp", "use_non_causal"):
            selector = SimpleNamespace(kv_cache_dtype=NOVA_KV_CACHE_DTYPE, **{flag: True})
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "dense decoder"):
                NPUPlatform.get_attn_backend_cls(None, selector)

    def test_selector_uses_effective_layer_dtype(self):
        selector = SimpleNamespace(kv_cache_dtype=NOVA_KV_CACHE_DTYPE, use_mla=False, use_sparse=False, use_pcp=False)
        compiler = "vllm_ascend.ops.tilelang.nova_kv"
        with (
            patch.dict(sys.modules),
            patch("vllm_ascend.attention.backend_selector.get_ascend_config") as config,
            patch("vllm_ascend.attention.backend_selector.get_current_hardware_profile") as profile,
        ):
            sys.modules.pop(compiler, None)
            config.return_value.rl_config.enabled = False
            profile.return_value.supports.return_value = False
            self.assertEqual(
                NPUPlatform.get_attn_backend_cls(None, selector),
                "vllm_ascend.attention.attention_nova_kv.AscendNovaKVBackend",
            )
            self.assertNotIn(compiler, sys.modules)
            with self.assertRaisesRegex(ValueError, "explicitly selected"):
                NPUPlatform.get_attn_backend_cls("FLASH_ATTN", selector)
            config.return_value.rl_config.enabled = True
            config.return_value.rl_config.enable_training_consistency = True
            with self.assertRaisesRegex(ValueError, "FA3"):
                NPUPlatform.get_attn_backend_cls(None, selector)
            config.return_value.rl_config.enabled = False
            # A BF16 draft keeps the native backend even when the target uses NOVA-KV.
            selector.kv_cache_dtype = "bfloat16"
            self.assertEqual(
                NPUPlatform.get_attn_backend_cls(None, selector),
                "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
            )

    def test_packed_layer_uses_registered_dtype_and_owns_cache_write(self):
        self.assertIs(AscendNovaKVBackend.get_impl_cls(), AscendNovaKVImpl)
        self.assertIs(AscendNovaKVBackend.get_builder_cls(), AscendNovaKVMetadataBuilder)
        self.assertEqual(AscendNovaKVBackend.get_supported_kernel_block_sizes(), [128])
        self.assertTrue(AscendNovaKVBackend.forward_includes_kv_cache_update)
        self.assertTrue(AscendNovaKVBackend.supports_kv_cache_dtype(NOVA_KV_CACHE_DTYPE))
        self.assertFalse(AscendNovaKVBackend.supports_kv_cache_dtype("bfloat16"))
        args = _layer_args()
        self.assertEqual(AscendNovaKVImpl(**args).kv_quant_mode, KVQuantMode.CUSTOM)

        config = SimpleNamespace(
            parallel_config=SimpleNamespace(pcp_shard_decode_requests=False),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
            quant_config=SimpleNamespace(enable_c8_quant=True),
            kv_transfer_config=None,
        )
        args["kv_cache_dtype"] = Int8AscendHandler.name
        with (
            patch.object(attention_v1, "get_current_vllm_config", return_value=config),
            patch.object(attention_v1, "needs_layer_aware_fia_graph_replay", return_value=False),
        ):
            c8 = attention_v1.AscendAttentionBackendImpl(**args)
        self.assertEqual(c8.kv_cache_dtype, torch.int8)
        self.assertTrue(c8.enable_c8_quant)

    def test_packed_layer_rejects_unsupported_attention(self):
        for override, error in (
            ({"attn_type": AttentionType.ENCODER_DECODER}, "full decoder"),
            ({"kv_sharing_target_layer_name": "other"}, "KV sharing"),
            ({"sliding_window": 128}, "sliding windows"),
            ({"alibi_slopes": [0.1] * 6}, "ALiBi"),
            ({"sinks": torch.zeros(6)}, "sinks"),
            ({"logits_soft_cap": 1.0}, "soft capping"),
            ({"head_size": 128}, "D256"),
            ({"num_heads": 7}, "1 to 6"),
            ({"num_kv_heads": 4}, "whole number"),
            ({"kv_cache_dtype": "bfloat16"}, NOVA_KV_CACHE_DTYPE),
        ):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, error):
                AscendNovaKVImpl(**(_layer_args() | override))

    def test_packed_spec_preserves_allocator_padding(self):
        with self.assertRaisesRegex(ValueError, "D256"):
            NovaKVGQACacheSpec.from_spec(
                AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, head_size_v=128, dtype=torch.uint8)
            )
        dense = AttentionSpec(
            block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16, page_size_padded=262144
        )
        result = NovaKVGQACacheSpec.from_spec(dense)
        self.assertEqual(result.dtype, torch.uint8)
        self.assertEqual(result.state_content_bytes, 132)
        self.assertEqual(result.page_size_padded, 262144)
        self.assertEqual(result.real_page_size_bytes, 128 * 2 * 132)
        self.assertIsInstance(result.copy_with_new_block_size(128), NovaKVGQACacheSpec)

    def test_packed_cache_graph_support(self):
        config = SimpleNamespace(speculative_config=None)
        base = AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
        spec = NovaKVGQACacheSpec.from_spec(base)
        self.assertEqual(AscendAttentionMetadataBuilder.get_cudagraph_support(config, base), AttentionCGSupport.ALWAYS)
        self.assertEqual(
            AscendNovaKVMetadataBuilder.get_cudagraph_support(config, spec),
            AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE,
        )
        config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=2)
        self.assertEqual(
            AscendNovaKVMetadataBuilder.get_cudagraph_support(config, spec), AttentionCGSupport.UNIFORM_BATCH
        )

    def test_builder_preserves_prompt_flags_and_only_marks_captured_verification(self):
        builder = object.__new__(AscendNovaKVMetadataBuilder)
        common = SimpleNamespace(
            slot_mapping=torch.tensor([1, 2, 3, -1]),
            is_prefilling=torch.tensor([False, False, True]),
            num_reqs=2,
        )
        builder.speculative_config = None
        common.is_prefilling[1] = True
        tail = AscendNovaKVMetadata(attn_state=AscendAttentionState.DecodeOnly, max_query_len=1)
        with patch.object(AscendAttentionMetadataBuilder, "build", return_value=tail):
            eager = builder.build(0, common)
        self.assertEqual(eager.nova_is_prefilling, [False, True])
        self.assertEqual(eager.attn_state, AscendAttentionState.ChunkedPrefill)

        common.is_prefilling[1] = False
        builder.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=2)
        for width in (1, 3):
            with (
                self.subTest(width=width),
                patch.object(
                    AscendAttentionMetadataBuilder,
                    "build",
                    side_effect=[AscendNovaKVMetadata(max_query_len=width) for _ in range(2)],
                ),
            ):
                eager = builder.build(0, common)
                captured = builder.build_for_cudagraph_capture(common)
                self.assertEqual(eager.nova_verify_width, 0)
                self.assertEqual(eager.nova_is_prefilling, [False, False])
                self.assertIs(captured.slot_mapping, common.slot_mapping)
                self.assertEqual(captured.nova_verify_width, width if width > 1 else 0)

    def test_prepare_binds_only_full_attention_and_shares_decoder(self):
        """Exercise the last TP rank, including replication, shared warmup and FP16 lookup layouts."""

        class Decoder:
            def __init__(self, tokens, capacity, *args, **kwargs):
                self.capacity = capacity
                self.bindings = []

            def register_warmup(self, views, sizes, *, width=1, pipelined=False):
                self.bindings.append((views, sizes, width, pipelined))

        def owner():
            impl = SimpleNamespace(_uses_nova_kv=True, num_kv_heads=1, num_queries_per_kv=6, scale=1 / 16)
            return SimpleNamespace(impl=impl, kv_cache_dtype=NOVA_KV_CACHE_DTYPE, kv_cache=(torch.empty(0),))

        config = SimpleNamespace(
            model_config=SimpleNamespace(
                model=".",
                max_model_len=4096,
                get_total_num_kv_heads=lambda: 4,
                hf_text_config=SimpleNamespace(full_attention_interval=4, num_hidden_layers=8),
            ),
            speculative_config=None,
            scheduler_config=SimpleNamespace(max_num_seqs=3),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"), decode_cudagraph_capture_request_sizes=[1, 4]
            ),
        )
        first, last = owner(), owner()
        layers = {"model.layers.0.linear_attn": object(), "model.layers.7.self_attn.attn": last}
        # Keep the book data on CPU while exercising the NPU dispatch decision.
        device = SimpleNamespace(type="npu")
        centers = torch.arange(8 * 64 * 256 * 4).remainder(1021).half().view(2, 4, 64, 256, 4)
        matrix = torch.eye(256).expand(4, 256, 256)
        load = nova_kv.GQACodebooks.from_global_tensors

        def layer_tensors(index):
            return dict(
                key_mean=torch.full((4, 256), float(index)),
                key_transform=matrix,
                key_inverse=matrix,
                value_transform=matrix,
                key_codebooks=centers[0],
                value_codebooks=centers[1],
            )

        def load_on_cpu(data, device, *args, **kwargs):
            return load(data, "cpu", *args, **kwargs)

        with (
            patch.object(nova_kv, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False)) as envs,
            patch.dict(sys.modules, {"vllm_ascend.ops.tilelang.nova_kv": SimpleNamespace(NovaKVDecode=Decoder)}),
            patch.object(nova_kv, "get_tensor_model_parallel_rank") as rank,
            patch.object(nova_kv, "get_tensor_model_parallel_world_size") as world_size,
            patch.object(nova_kv, "reserve_codec"),
            patch.object(nova_kv, "register_codec"),
            patch.object(nova_kv, "_bounds"),
            patch.object(nova_kv, "open_artifact") as open_artifact,
            patch.object(nova_kv.GQACodebooks, "from_global_tensors", side_effect=load_on_cpu),
        ):
            reader = open_artifact.return_value.__enter__.return_value
            reader.layer.side_effect = layer_tensors
            with self.assertRaisesRegex(ValueError, "coverage"):
                nova_kv.prepare_nova_kv(layers, config, device)
            layers["model.layers.3.self_attn.attn"] = first
            for tp, width, invariant, pipelined in (
                (1, 1, False, True),
                (2, 1, False, True),
                (4, 1, False, True),
                (8, 1, False, True),
                (1, 1, True, False),
                (1, 3, False, False),
            ):
                with self.subTest(tp=tp, width=width, invariant=invariant):
                    world_size.return_value, rank.return_value = tp, tp - 1
                    heads = max(1, 4 // tp)
                    for impl in (first.impl, last.impl):
                        impl.num_kv_heads = heads
                        impl.num_queries_per_kv = 24 // tp // heads
                    envs.VLLM_BATCH_INVARIANT = invariant
                    if width > 1:
                        config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=width - 1)
                    nova_kv.prepare_nova_kv(layers, config, device)
                    nova_kv.register_nova_kv(layers, (1, 4))
                    a, b = first.impl.nova_gqa, last.impl.nova_gqa
                    self.assertTrue(a.codec.books.key.mean.eq(3).all())
                    self.assertTrue(b.codec.books.key.mean.eq(7).all())
                    books = centers[:, -heads:].reshape(2 * heads, 64, 256, 4)
                    self.assertTrue(torch.equal(a.codec.books.decode_books, books))
                    open_artifact.assert_called_once_with(config.model_config)
                    open_artifact.return_value.__exit__.assert_called_once()
                    open_artifact.reset_mock()
                    if pipelined:
                        expected = books.view(torch.uint8).view(2, heads, 64, 256, 4, 2).permute(0, 1, 2, 4, 5, 3)
                        self.assertTrue(a.planes.is_contiguous())
                        self.assertTrue(torch.equal(a.planes.view(torch.uint8), expected))
                    else:
                        self.assertIsNone(a.planes)
                    if pipelined:
                        self.assertTrue(a.packed.is_contiguous())
                        self.assertTrue(torch.equal(a.packed, books.transpose(-1, -2)))
                    else:
                        self.assertIsNone(a.packed)
                    self.assertIs(a.decoder, b.decoder)
                    self.assertEqual(a.decoder.capacity, 4 * width)
                    sizes = (width, 4 * width)
                    self.assertEqual(
                        a.decoder.bindings,
                        [(last.kv_cache, sizes, width, pipelined), (first.kv_cache, sizes, width, pipelined)],
                    )

    def test_missing_decode_rows_fail_before_launch(self):
        owner = nova_kv.NovaKVAttention(None, None, 1, 1, 1 / 16)
        q = torch.randn(2, 1, 1, 256)
        rows = torch.ones(2, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "one sequence length"):
            owner._decode(q, None, None, rows[:1], rows)
        with self.assertRaisesRegex(ValueError, "scale views"):
            owner.forward(q, q, q, (q, q), AscendNovaKVMetadata(), q, decode_only=True)
        with self.assertRaisesRegex(RuntimeError, "prepared"):
            AscendNovaKVImpl(**_layer_args()).forward(None, q, q, q, (), None, q)

    def test_invalid_batch_fails_before_writing_cache(self):
        def store(*args):
            self.fail("invalid batch reached the cache writer")

        decoder = SimpleNamespace(max_batch=4, max_tokens=256)
        owner = nova_kv.NovaKVAttention(SimpleNamespace(store=store), decoder, 1, 1, 1 / 16, width=2)
        q = torch.zeros(4, 1, 256)
        codes = torch.empty(4, 1, 64, 128, dtype=torch.uint8)
        views = (codes, torch.empty_like(codes), torch.empty(4, 1, 2, 128, dtype=torch.bfloat16))
        table = torch.zeros(2, 2, dtype=torch.int32)
        defaults = dict(seq_lens_gpu=torch.tensor([2, 3]), slot_mapping=torch.arange(4), block_tables=table)
        for name, changes in (
            ("short K", {"key": q[:3]}),
            ("short V", {"value": q[:3]}),
            ("invalid V type", {"value": q.int()}),
            ("short output", {"output": q[:3]}),
            ("wrong query heads", {"query": q.expand(-1, 2, -1)}),
            ("short slots", {"slot_mapping": torch.arange(3)}),
            ("strided slots", {"slot_mapping": torch.arange(8)[::2]}),
            ("strided lengths", {"seq_lens_gpu": torch.arange(4)[::2]}),
            ("missing request", {"block_tables": table[:1]}),
            ("short context", {"block_tables": table[:, :1]}),
            ("invalid table type", {"block_tables": table.long()}),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "NOVA-KV"):
                tensors = {field: changes.pop(field, q) for field in ("query", "key", "value", "output")}
                metadata = AscendNovaKVMetadata(nova_verify_width=2, **(defaults | changes))
                owner.forward(**tensors, views=views, metadata=metadata, decode_only=False)

        mixed = AscendNovaKVMetadata(
            num_actual_tokens=4,
            actual_seq_lengths_q=[2, 4],
            nova_is_prefilling=[False, True],
            seq_lens_list=[2, 1],
            **defaults,
        )
        with self.assertRaisesRegex(ValueError, "query length"):
            owner.forward(q, q, q, views, mixed, q, decode_only=False)

    def test_graph_preserves_request_tables_and_skips_fia_padding(self):
        for width in (1, 3):
            with self.subTest(width=width):
                self._check_graph_padding(width)

    def _check_graph_padding(self, width):
        count = 2 * width
        metadata = AscendNovaKVMetadata(
            attn_state=AscendAttentionState.DecodeOnly,
            max_query_len=width,
            nova_verify_width=width if width > 1 else 0,
            seq_lens_list=[132, 7, 1],
            seq_lens_gpu=torch.tensor([130, 5], dtype=torch.int32),
            slot_mapping=torch.arange(count + 1),
            block_tables=torch.tensor([[1, 2], [3, 4], [0, 0]], dtype=torch.int32),
        )
        metadata.slot_mapping[-1] = -1
        q = torch.randn(count + 1, 6, 256)
        kv = torch.randn(count + 1, 1, 256)
        output = torch.empty_like(q)

        def store(key, value, views, slots):
            self.assertEqual((len(key), len(value), len(slots)), (count,) * 3)

        packed = torch.empty((2, 1, 64, 4, 2, 128), dtype=torch.float16) if width == 1 else None

        def attend(owner, query, views, table, starts, ends, *, width=1, planes=None):
            self.assertIs(planes, packed)
            self.assertEqual(table.data_ptr(), metadata.block_tables.data_ptr())
            self.assertEqual(table.tolist(), [[1, 2], [3, 4]])
            self.assertEqual(len(query), len(table) * width)
            return torch.ones_like(query), None

        impl = AscendNovaKVImpl(**_layer_args())
        decoder = SimpleNamespace(max_batch=count, max_tokens=512)
        impl.nova_gqa = nova_kv.NovaKVAttention(
            SimpleNamespace(store=store), decoder, 1, 6, 1 / 16, width, planes=packed
        )
        with (
            patch.object(nova_kv.NovaKVAttention, "_attend", attend),
            patch.object(nova_kv, "_bounds", return_value=torch.empty(2, count, dtype=torch.int32)),
            patch.object(nova_kv, "compute_decode_bounds") as bounds,
        ):
            actual = impl.forward(None, q, kv, kv, (q, kv, kv), metadata, output)
        self.assertIs(actual, output)
        lengths, slots, *_ = bounds.call_args.args
        self.assertIs(lengths, metadata.seq_lens_gpu)
        torch.testing.assert_close(slots, metadata.slot_mapping[:count])
        torch.testing.assert_close(actual[:count], torch.ones_like(q[:count]))
        torch.testing.assert_close(actual[count], torch.zeros_like(q[count]))

    def test_mixed_batch_groups_consecutive_decodes_and_keeps_prompt_tails(self):
        # CPU lengths can include rejected draft tokens. Every decode group
        # must see the device lengths while prefill uses its own prefix.
        for widths, scheduled, expected_groups in (
            ([1] * 32, 1, [(31, 1), (1, 0)]),
            ([2, 2, 3, 1, 2], 3, [(2, 2), (1, 3), (1, 1), (1, 0)]),
        ):
            with self.subTest(widths=widths):
                self._check_mixed_batch(widths, scheduled, expected_groups)

    def _check_mixed_batch(self, widths, scheduled, expected_groups):
        requests, tokens = len(widths), sum(widths)
        metadata = AscendNovaKVMetadata(
            num_actual_tokens=tokens,
            max_query_len=scheduled,
            attn_state=AscendAttentionState.DecodeOnly if scheduled > 1 else AscendAttentionState.ChunkedPrefill,
            nova_is_prefilling=[False] * (requests - 1) + [True],
            actual_seq_lengths_q=torch.tensor(widths + [1]).cumsum(0).tolist(),
            seq_lens_list=[130] * (requests - 1) + [5 + widths[-1], 1],
            seq_lens_gpu=torch.arange(10, 10 + requests, dtype=torch.int32),
            slot_mapping=torch.arange(tokens + 1),
            block_tables=torch.arange(requests, dtype=torch.int32).view(-1, 1),
            attn_mask=torch.ones(scheduled, scheduled, dtype=torch.bool).triu_(1),
        )
        q = torch.ones(tokens + 1, 6, 256)
        kv = torch.ones(tokens + 1, 1, 256)
        calls = []

        def decode(owner, query, views, table, seq_lens, slots, width=1):
            calls.append((len(table), width))
            self.assertEqual(len(query), width * len(table))
            torch.testing.assert_close(seq_lens, table[:, 0].int() + 10)
            return seq_lens.repeat_interleave(width).view(-1, 1, 1, 1).expand_as(query)

        def prefill(owner, query, key, value, views, table, length, mask):
            calls.append((len(table), 0))
            self.assertEqual(length, 5)
            self.assertEqual(len(query), widths[-1])
            return torch.full_like(query, -1)

        impl = AscendNovaKVImpl(**_layer_args())
        decoder = SimpleNamespace(max_batch=tokens, max_tokens=256)
        impl.nova_gqa = nova_kv.NovaKVAttention(
            SimpleNamespace(store=lambda *args: None), decoder, 1, 6, 1 / 16, scheduled
        )
        batches = metadata.request_batches
        with (
            patch.object(nova_kv.NovaKVAttention, "_decode", decode),
            patch.object(nova_kv.NovaKVAttention, "_verify", decode),
            patch.object(nova_kv.NovaKVAttention, "_prefill", prefill),
        ):
            result = impl.forward(None, q, kv, kv, (q, kv, kv), metadata, torch.empty_like(q))
        self.assertIs(metadata.request_batches, batches)
        self.assertEqual(calls, expected_groups)
        expected = metadata.seq_lens_gpu.float().repeat_interleave(torch.tensor(widths))
        expected[-widths[-1] :] = -1
        torch.testing.assert_close(result[:tokens, 0, 0], expected)
        torch.testing.assert_close(result[tokens], torch.zeros_like(q[tokens]))

    def test_large_prefill_preserves_current_chunk_and_causal_alignment(self):
        query = torch.randn(7, 1, 1, 256)
        key, value = torch.randn(2, 7, 1, 256)
        lengths = []

        def fia(q, k, v, scale, mask=None):
            lengths.append((len(q), len(k)))
            torch.testing.assert_close(k, key[: len(k)])
            torch.testing.assert_close(v, value[: len(v)])
            self.assertEqual(mask is None, len(q) == 1)
            return q, None

        owner = nova_kv.NovaKVAttention(None, None, 1, 1, 1 / 16)
        with patch.multiple(nova_kv, PREFILL_TILE_TOKENS=3, _fia=fia):
            actual = owner._prefill(query, key, value, None, None, 0, True)
        self.assertEqual(lengths, [(3, 3), (3, 6), (1, 7)])
        torch.testing.assert_close(actual, query)

    def test_tiled_history_merges_mean_corrected_scores(self):
        # Two historical tiles, plus one current segment with a different key mean.
        query = torch.ones(17, 1, 1, 256)
        tiles = []

        def read(views, table, start, stop):
            tiles.append((start, stop))
            return torch.ones(stop - start, 1, 256), None

        def fia(q, key, value, scale, mask=None):
            result = torch.zeros_like(q) if mask is not None else torch.ones_like(q)
            return result, torch.zeros(q.shape[:-1])

        def merge(a, la, b, lb):
            weights = torch.stack((la, lb)).softmax(0)
            return a * weights[0, ..., None] + b * weights[1, ..., None], torch.logaddexp(la, lb)

        codec = SimpleNamespace(
            read=read, project_query=lambda q: (q, torch.full(q.shape[:-1], 2.0)), restore_output=lambda y: y
        )
        attention = nova_kv.NovaKVAttention(codec, None, 1, 1, 0.5)
        with patch.multiple(nova_kv, PREFILL_TILE_TOKENS=3, merge_history=merge, _fia=fia):
            result = attention._prefill_tile(query, None, None, None, [None], 5, True)
        self.assertEqual(tiles, [(0, 3), (3, 5)])
        weights = torch.tensor([1.0, 1.0, 0.0])
        torch.testing.assert_close(result, weights.softmax(0)[:2].sum().expand_as(result))

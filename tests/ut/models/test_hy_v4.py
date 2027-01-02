# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from vllm.v1.attention.ops import shardq
from vllm.v1.attention.selector import AttentionSelectorConfig, _cached_get_attn_backend
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpecKind, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.backend_selector import _select_attn_backend_cls
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.device.hardware_profile import AttentionBackendFamily
from vllm_ascend.models.hy_v4.attention import (
    HYV4Backend,
    HYV4Impl,
    HYV4MetadataBuilder,
    dequantize_e4m3,
    gather_rows,
    indexer_topk,
    pack_cache,
    quantize_e4m3,
    sparse_mqa,
    unpack_cache,
    use_hyv4_backend,
    write_rows,
)
from vllm_ascend.worker.v2.attn_utils import _can_use_unified_kv_cache


class TestHYV4Attention(unittest.TestCase):
    @staticmethod
    def _selector():
        return AttentionSelectorConfig(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8_ds_mla",
            block_size=64,
            use_mla=True,
            use_sparse=True,
        )

    @staticmethod
    @contextmanager
    def _backend_profile():
        with (
            patch("vllm_ascend.attention.backend_selector._validate_fa3_backend", return_value=False),
            patch("vllm_ascend.attention.backend_selector._validate_flash_attn_backend", return_value=False),
            patch("vllm_ascend.attention.backend_selector._validate_flash_attn_npu_3", return_value=False),
            patch("vllm_ascend.attention.backend_selector.get_current_hardware_profile") as profile,
        ):
            profile.return_value.attention_backend_family = AttentionBackendFamily.STANDARD
            yield profile

    def test_backend_scope_preserves_other_paths(self):
        selector = self._selector()
        sfa = "vllm_ascend.attention.sfa_v1.AscendSFABackend"
        with self._backend_profile() as profile:
            self.assertEqual(_select_attn_backend_cls(selector), sfa)
            config = SimpleNamespace(backend_per_kind={})
            with use_hyv4_backend(config):
                backend = config.backend_per_kind[KVCacheSpecKind.MLA_ATTENTION.value]
                self.assertEqual(
                    _select_attn_backend_cls(selector, backend), "vllm_ascend.models.hy_v4.attention.HYV4Backend"
                )
                for change in (
                    {"dtype": torch.float16},
                    {"kv_cache_dtype": "auto"},
                    {"use_dcp": True},
                    {"use_pcp": True},
                    {"use_hisparse": True},
                ):
                    with self.subTest(change=change):
                        self.assertEqual(_select_attn_backend_cls(selector._replace(**change), backend), sfa)
                dense = selector._replace(use_sparse=False)
                self.assertEqual(
                    _select_attn_backend_cls(dense, backend), "vllm_ascend.attention.mla_v1.AscendMLABackend"
                )
                profile.return_value.attention_backend_family = AttentionBackendFamily.COMPATIBILITY
                self.assertEqual(
                    _select_attn_backend_cls(selector, backend),
                    "vllm_ascend._310p.attention.attention_v1.AscendAttentionBackend310",
                )
                profile.return_value.attention_backend_family = AttentionBackendFamily.STANDARD
            self.assertEqual(_select_attn_backend_cls(selector), sfa)

    def test_backend_cache_isolated_across_loads_and_restored_after_failure(self):
        selector = self._selector()

        def resolve(backend, attn_selector_config, num_heads):
            return _select_attn_backend_cls(attn_selector_config, backend)

        kind = KVCacheSpecKind.MLA_ATTENTION.value
        original = {"other": object()}
        config = SimpleNamespace(backend_per_kind=original)
        self.addCleanup(_cached_get_attn_backend.cache_clear)
        with (
            patch("vllm.platforms.current_platform.get_attn_backend_cls", side_effect=resolve),
            self._backend_profile(),
            ThreadPoolExecutor(max_workers=1) as other,
        ):
            for first in (True, False):
                _cached_get_attn_backend.cache_clear()
                with self.subTest(hyv4_first=first), use_hyv4_backend(config):
                    key = config.backend_per_kind[kind]
                    if first:
                        self.assertIs(_cached_get_attn_backend(key, selector), HYV4Backend)
                    ordinary = other.submit(_cached_get_attn_backend, None, selector).result()
                    self.assertIsNot(ordinary, HYV4Backend)
                    self.assertIs(_cached_get_attn_backend(key, selector), HYV4Backend)
                    with self.assertRaisesRegex(RuntimeError, "load failed"), use_hyv4_backend(config):
                        raise RuntimeError("load failed")
                    self.assertIs(config.backend_per_kind[kind], key)
                self.assertIs(config.backend_per_kind, original)
                self.assertIs(_cached_get_attn_backend(None, selector), ordinary)
                self.assertEqual(_cached_get_attn_backend.cache_info().misses, 2)

    def test_e4m3_exact_bytes_and_scales(self):
        for indexer in (False, True):
            with self.subTest(indexer=indexer):
                x = torch.linspace(-448, 448, 8192).reshape(-1, 128)
                x[0].zero_()
                x[-1, :8] = torch.tensor([0, 2**-10, 2**-9, 2**-6, 1.0625, 1.1875, 416, 448])
                codes, scales = quantize_e4m3(x, indexer=indexer)
                peak = x.abs().amax(-1, keepdim=True)
                scale = (peak.clamp_min(1e-4) / 448) if indexer else (peak / 448).clamp_min(1e-4)
                expected = scale.log2().ceil().exp2()
                self.assertTrue(torch.equal(scales, expected))
                ref = (x / expected).to(torch.float8_e4m3fn)
                self.assertTrue(torch.equal(codes, ref.view(torch.uint8)))
                self.assertTrue(torch.equal(dequantize_e4m3(codes, scales), ref.float() * expected))

    def test_unified_cache_for_projected_mla(self):
        # Projected MLA stores a single row. Splitting it into K and V would
        # divide by the zero-sized V component during worker initialization.
        config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="hy_v4")))
        spec = MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            state_content_bytes=656,
        )
        group = KVCacheGroupSpec(layer_names=["attn"], kv_cache_spec=spec)
        plan = KVCacheConfig(num_blocks=2, kv_cache_tensors=[], kv_cache_groups=[group])
        groups = [AttentionGroup(HYV4Backend, ["attn"], spec, 0)]
        layout = KVCacheLayout.LBHNC
        self.assertTrue(_can_use_unified_kv_cache(config, plan, layout, groups))
        self.assertFalse(_can_use_unified_kv_cache(config, plan, KVCacheLayout.BLHNC, groups))
        shapes, dtypes = HYV4Backend.get_runtime_shapes_and_dtypes(spec, 2, layout=layout, kernel_block_size=64)
        self.assertEqual(shapes, ((2, 64, 656),))
        self.assertEqual(dtypes, (torch.uint8,))

    def test_fp8_ds_mla_layout(self):
        generator = torch.Generator().manual_seed(0)
        latent = torch.randn(11, 512, dtype=torch.bfloat16, generator=generator)
        rope = torch.randn(11, 1, 64, dtype=torch.bfloat16, generator=generator)
        rows = pack_cache(latent, rope)
        self.assertEqual(rows.shape, (11, 656))
        self.assertEqual(rows.dtype, torch.uint8)
        scale = rows[:, 512:528].contiguous().view(torch.float32)
        quant = (latent.view(11, 4, 128).float() / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        self.assertTrue(torch.equal(rows[:, :512], quant.view(torch.uint8).flatten(1)))
        self.assertTrue(torch.equal(rows[:, 528:], rope.view(torch.uint8).flatten(1)))
        ref = (quant.float() * scale.unsqueeze(-1)).bfloat16().flatten(1)
        self.assertTrue(torch.equal(unpack_cache(rows), torch.cat([ref, rope[:, 0]], -1)))

    def test_cache_uses_block_table_and_ignores_padding(self):
        storage = torch.zeros(5, 9, 4, dtype=torch.uint8)
        storage[0, 0].fill_(73)
        cache = storage[:, :4]
        rows = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
        write_rows((cache,), torch.tensor([12, 14, -1, 4]), rows)
        m = SimpleNamespace(max_seq_len=5, block_size=4, num_reqs=1, block_table=torch.tensor([[3, 1]]))
        selected = gather_rows((cache,), m, torch.tensor([0]), torch.tensor([0, 2, 4]))
        self.assertTrue(torch.equal(selected[0], rows[[0, 1, 3]]))
        self.assertTrue(not storage[:, 4:].any() and not storage[-1].any())
        self.assertTrue((storage[0, 0] == 73).all())
        before = storage.clone()
        write_rows((cache,), torch.full((4,), -1), rows)
        self.assertTrue(torch.equal(storage, before))

    def test_sparse_mqa_with_shared_indices(self):
        for use_sink in (False, True):
            with self.subTest(use_sink=use_sink):
                generator = torch.Generator().manual_seed(42)
                q = torch.randn(35, 2, 576, generator=generator)
                source = torch.randn(10, 576, generator=generator).bfloat16()
                cache = pack_cache(source[:, :512], source[:, 512:]).view(2, 5, 656)
                kv = unpack_cache(cache).float()
                req = torch.arange(35) % 2
                topk = torch.tensor([[3, 1, -1]]).expand(35, 3)
                sinks = torch.tensor([0.5, -1.0]) if use_sink else None
                m = SimpleNamespace(req_id_per_token=req, block_table=torch.tensor([[0], [1]]), block_size=5)
                output = sparse_mqa(q.bfloat16(), cache, topk, m, 0.04, sinks)
                ref = torch.einsum("thd,tkd->thk", q.bfloat16().float(), kv[req][:, [3, 1]]).bfloat16().float() * 0.04
                if sinks is not None:
                    ref = torch.cat([ref, sinks[None, :, None].expand(35, 2, 1)], -1)
                expected = ref.softmax(-1)[..., :2].bfloat16() @ kv[req][:, [3, 1], :512].bfloat16()
                torch.testing.assert_close(output, expected)

    def test_page_padding_smaller_than_a_row_is_not_read_or_overwritten(self):
        for width in (132, 656):
            with self.subTest(width=width):
                pool = torch.full((5, 4 * width + 128), 29, dtype=torch.uint8)
                cache = pool[1:, : 4 * width].view(4, 4, width)
                rows = torch.arange(2 * width).byte().view(2, width)
                write_rows(cache, torch.tensor([15, 4, -1]), torch.cat((rows, rows[:1])))
                expected = torch.full_like(pool, 29)
                expected[4, 3 * width : 4 * width] = rows[0]
                expected[2, :width] = rows[1]
                self.assertTrue(torch.equal(pool, expected))
                m = SimpleNamespace(block_size=4, block_table=torch.tensor([[3, 1]]))
                selected = gather_rows(cache, m, torch.tensor([0]), torch.tensor([[3, 4]]))
                self.assertTrue(torch.equal(selected[0], rows))

    def test_paged_mqa_uses_only_selected_rows_at_long_capture_limit(self):
        cache = torch.zeros(4, 64, 656, dtype=torch.uint8)
        cache[0].fill_(255)
        cache[3, 63] = pack_cache(torch.ones(1, 512), torch.zeros(1, 64, dtype=torch.bfloat16))[0]
        table = torch.zeros(2, 2048, dtype=torch.int32)
        table[1, -1] = 3
        m = SimpleNamespace(req_id_per_token=torch.tensor([1, 0]), block_table=table, block_size=64, max_seq_len=131072)
        q = torch.ones(2, 1, 576, dtype=torch.bfloat16)
        topk = torch.tensor([[131071, -1], [-1, -1]])
        with patch("vllm_ascend.models.hy_v4.attention.unpack_cache", wraps=unpack_cache) as unpack:
            actual = sparse_mqa(q, (cache,), topk, m, 0.04, None)
        self.assertEqual(unpack.call_args.args[0].shape, (2, 2, 656))
        self.assertTrue(torch.equal(actual[0], torch.ones_like(actual[0])))
        self.assertTrue(torch.equal(actual[1], torch.zeros_like(actual[1])))

    def test_indexer_preserves_global_topk_across_tiles(self):
        rng = torch.Generator().manual_seed(17)
        keys = torch.randn(6, 4, 128, generator=rng)
        codes, scales = quantize_e4m3(keys, indexer=True)
        cache = torch.cat((codes, scales.view(torch.uint8)), -1)
        q = torch.randn(4, 2, 128, generator=rng)
        weights = torch.randn(4, 2, generator=rng)
        table = torch.tensor([[2, 1, 3], [4, 5, 2], [0, 0, 0]])
        req = torch.tensor([0, 1, 1, 2])
        m = SimpleNamespace(
            block_size=4,
            max_seq_len=10,
            num_reqs=3,
            block_table=table,
            req_id_per_token=req,
            seq_lens=torch.tensor([10, 6, 0]),
            query_start_loc=torch.tensor([0, 1, 3, 4]),
        )
        query = dequantize_e4m3(*quantize_e4m3(q, indexer=True)).bfloat16()
        dense = dequantize_e4m3(codes, scales).bfloat16()[table].flatten(1, 2)[:, :10]
        scores = (torch.bmm(query, dense[req].transpose(1, 2)).float().relu() * weights[:, :, None]).sum(1)
        length = torch.tensor([10, 5, 6, 0])[:, None]
        expected = scores.masked_fill(torch.arange(10) >= length, -torch.inf).topk(7, dim=1).indices
        expected = expected.masked_fill(expected >= length, -1).int()
        for tile in (3, 16):
            with (
                self.subTest(tile=tile),
                patch("vllm_ascend.models.hy_v4.attention._INDEXER_KEY_CHUNK", tile),
                patch("vllm_ascend.models.hy_v4.attention.gather_rows", wraps=gather_rows) as gather,
            ):
                out = torch.empty_like(expected)
                indexer_topk(q, weights, cache, m, out)
                self.assertTrue(torch.equal(out, expected))
                self.assertTrue(all(len(call.args[-1]) <= tile for call in gather.call_args_list))

    def test_long_prefill_reuses_each_key_tile_across_query_chunks(self):
        # Two query chunks cross the 4096-key boundary in a single request.
        count = 33
        meta = SimpleNamespace(
            block_size=64,
            max_seq_len=4097,
            num_reqs=1,
            block_table=torch.arange(65)[None],
            req_id_per_token=torch.zeros(count, dtype=torch.int32),
            seq_lens=torch.tensor([4097]),
            query_start_loc=torch.tensor([0, count]),
        )
        cache = torch.zeros(65, 64, 132, dtype=torch.uint8)
        q = torch.ones(count, 1, 128)
        codes, scale = quantize_e4m3(q[0], indexer=True)
        cache[-1, 0] = torch.cat((codes, scale.view(torch.uint8)), dim=-1)[0]
        out = torch.empty(count, 1, dtype=torch.int32)
        with patch("vllm_ascend.models.hy_v4.attention.gather_rows", wraps=gather_rows) as reads:
            indexer_topk(q, torch.ones(count, 1), cache, meta, out)
        self.assertEqual(out[-1].item(), 4096)
        self.assertTrue((out[:-1] < 4096).all())
        self.assertEqual([(len(c.args[2]), len(c.args[3])) for c in reads.call_args_list], [(1, 4096), (1, 1)])

    def test_projected_impl_does_not_require_fused_projections(self):
        config = SimpleNamespace(
            attention_config=SimpleNamespace(sparse_mla_shard_q=False),
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
        )
        buffer = torch.empty(32, 4, dtype=torch.int32)
        with patch("vllm_ascend.models.hy_v4.attention.get_current_vllm_config", return_value=config):
            impl = HYV4Backend.get_impl_cls()(
                num_heads=2,
                scale=0.1,
                kv_cache_dtype="fp8_ds_mla",
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                q_lora_rank=128,
                topk_indices_buffer=buffer,
                indexer=None,
            )
        self.assertIsInstance(impl, HYV4Impl)
        self.assertIs(impl.topk_indices_buffer, buffer)
        self.assertFalse(impl.use_shardq)

    def test_unsupported_cache_layout_is_rejected(self):
        for dtype, rank, rope_dim in (("auto", 512, 64), ("fp8_ds_mla", 256, 64), ("fp8_ds_mla", 512, 32)):
            with (
                self.subTest(dtype=dtype, rank=rank, rope_dim=rope_dim),
                self.assertRaisesRegex(NotImplementedError, "fp8_ds_mla"),
            ):
                HYV4Impl(
                    num_heads=2,
                    scale=0.1,
                    kv_cache_dtype=dtype,
                    kv_lora_rank=rank,
                    qk_rope_head_dim=rope_dim,
                    topk_indices_buffer=torch.empty(1, 2, dtype=torch.int32),
                )

    def test_metadata_for_mixed_shardq_or_decode_capture(self):
        for shard in (False, True):
            with self.subTest(shard=shard):
                offsets = torch.tensor([0, 1, 4] if shard else [0, 1, 2, 3, 4], dtype=torch.int32)
                common = SimpleNamespace(
                    query_start_loc=offsets,
                    query_start_loc_cpu=offsets,
                    num_reqs=len(offsets) - 1,
                    num_actual_tokens=4,
                    token_to_req_indices=lambda buf: buf[:4].copy_(torch.tensor([0, 1, 1, 1])),
                    max_query_len=3 if shard else 1,
                    max_seq_len=256 if shard else 1,
                    slot_mapping=torch.tensor([128, 253, 254, 255] if shard else [128, 64, -1, -1]),
                    block_table_tensor=torch.ones(len(offsets) - 1, 8, dtype=torch.int32),
                    seq_lens=torch.tensor([1, 256] if shard else [1, 1, 0, 0]),
                )
                config = SimpleNamespace(
                    scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
                    model_config=SimpleNamespace(max_model_len=512, hf_text_config=SimpleNamespace(index_topk=128)),
                    compilation_config=SimpleNamespace(
                        static_forward_context={"layer": SimpleNamespace(use_shardq=shard)}
                    ),
                    parallel_config=SimpleNamespace(decode_context_parallel_size=1),
                )
                builder = HYV4MetadataBuilder(SimpleNamespace(block_size=64), ["layer"], config, torch.device("cpu"))
                if shard:
                    legacy_split = getattr(shardq, "ShardQSplit", None)
                    split = (
                        legacy_split(1, np.array([0, 2, 1]), np.array([2, 1]))
                        if legacy_split is not None
                        else SimpleNamespace(num_decode_tokens=1, local_token_ids=torch.tensor([0, 2]))
                    )
                    with ExitStack() as stack:
                        stack.enter_context(
                            patch("vllm_ascend.models.hy_v4.attention.build_shardq_split", return_value=split)
                        )
                        if legacy_split is not None:
                            stack.enter_context(
                                patch.object(shardq, "get_tp_group", return_value=SimpleNamespace(rank_in_group=0))
                            )
                        result = builder.build(0, common)
                    local = result.shardq.attn_metadata
                    self.assertEqual(local.req_id_per_token.tolist(), [1, 1])
                    self.assertEqual(local.topk_start, 1)
                    self.assertEqual(local.num_decode_tokens, 0)
                    self.assertIsNone(local.shardq)
                    self.assertEqual(result.req_id_per_token.tolist(), [0, 1, 1, 1])
                    self.assertEqual(result.num_decode_tokens, 1)
                else:
                    result = builder.build_for_cudagraph_capture(common)
                    self.assertEqual(result.max_seq_len, 512)
                    again = builder.build_for_cudagraph_capture(common)
                    self.assertEqual(result.req_id_per_token.data_ptr(), again.req_id_per_token.data_ptr())
                    self.assertIsNone(result.shardq)
                    self.assertEqual(result.req_id_per_token.tolist(), [0, 1, 2, 3])
                self.assertIs(result.block_table, common.block_table_tensor)
                self.assertIs(result.seq_lens, common.seq_lens)
                self.assertIs(result.slot_mapping, common.slot_mapping)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.v1.attention.selector import AttentionSelectorConfig, _cached_get_attn_backend
from vllm.v1.kv_cache_interface import KVCacheConfig, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.backend_selector import _select_attn_backend_cls, use_sparse_mla_selector
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.device.hardware_profile import AttentionBackendFamily
from vllm_ascend.models.hy_v4.attention import (
    HYV4Backend,
    HYV4Impl,
    HYV4MetadataBuilder,
    dequantize_e4m3,
    pack_cache,
    quantize_e4m3,
    read_context,
    select_hyv4_backend,
    sparse_mqa,
    unpack_cache,
    write_rows,
)
from vllm_ascend.worker.v2.attn_utils import _can_use_unified_kv_cache


class TestHYV4Attention(unittest.TestCase):
    def test_backend_scope_preserves_other_paths(self):
        selector = AttentionSelectorConfig(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8_ds_mla",
            block_size=64,
            use_mla=True,
            use_sparse=True,
        )
        sfa = "vllm_ascend.attention.sfa_v1.AscendSFABackend"
        with (
            patch("vllm_ascend.attention.backend_selector._validate_fa3_backend", return_value=False),
            patch("vllm_ascend.attention.backend_selector._validate_flash_attn_backend", return_value=False),
            patch("vllm_ascend.attention.backend_selector._validate_flash_attn_npu_3", return_value=False),
            patch("vllm_ascend.attention.backend_selector.get_current_hardware_profile") as profile,
        ):
            profile.return_value.attention_backend_family = AttentionBackendFamily.STANDARD
            self.assertEqual(_select_attn_backend_cls(selector), sfa)
            with use_sparse_mla_selector(select_hyv4_backend):
                self.assertEqual(_select_attn_backend_cls(selector), "vllm_ascend.models.hy_v4.attention.HYV4Backend")
                for change in (
                    {"dtype": torch.float16},
                    {"kv_cache_dtype": "auto"},
                    {"use_dcp": True},
                    {"use_pcp": True},
                    {"use_hisparse": True},
                ):
                    with self.subTest(change=change):
                        self.assertEqual(_select_attn_backend_cls(selector._replace(**change)), sfa)
                dense = selector._replace(use_sparse=False)
                self.assertEqual(_select_attn_backend_cls(dense), "vllm_ascend.attention.mla_v1.AscendMLABackend")
                profile.return_value.attention_backend_family = AttentionBackendFamily.COMPATIBILITY
                self.assertEqual(
                    _select_attn_backend_cls(selector),
                    "vllm_ascend._310p.attention.attention_v1.AscendAttentionBackend310",
                )
                profile.return_value.attention_backend_family = AttentionBackendFamily.STANDARD
            self.assertEqual(_select_attn_backend_cls(selector), sfa)

    def test_cached_backend_restored_after_failed_nested_load(self):
        selector = AttentionSelectorConfig(
            head_size=576,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8_ds_mla",
            block_size=64,
            use_mla=True,
            use_sparse=True,
        )

        def resolve(_backend, attn_selector_config, num_heads):
            return _select_attn_backend_cls(attn_selector_config)

        with (
            patch("vllm.platforms.current_platform.get_attn_backend_cls", side_effect=resolve),
            patch("vllm_ascend.attention.backend_selector._validate_fa3_backend", return_value=False),
            patch("vllm_ascend.attention.backend_selector._validate_flash_attn_backend", return_value=False),
            patch("vllm_ascend.attention.backend_selector._validate_flash_attn_npu_3", return_value=False),
            patch("vllm_ascend.attention.backend_selector.get_current_hardware_profile") as profile,
            use_sparse_mla_selector(lambda _: None),
        ):
            profile.return_value.attention_backend_family = AttentionBackendFamily.STANDARD
            default = _cached_get_attn_backend(None, selector)
            self.assertIsNot(default, HYV4Backend)
            with self.assertRaisesRegex(RuntimeError, "load failed"), use_sparse_mla_selector(select_hyv4_backend):
                self.assertIs(_cached_get_attn_backend(None, selector), HYV4Backend)
                raise RuntimeError("load failed")
            self.assertIs(_cached_get_attn_backend(None, selector), default)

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
        selected = read_context((cache,), m)
        self.assertTrue(torch.equal(selected[0, [0, 2, 4]], rows[[0, 1, 3]]))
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
                kv = torch.randn(2, 5, 576, generator=generator)
                req = torch.arange(35) % 2
                topk = torch.tensor([[3, 1, -1]]).expand(35, 3)
                sinks = torch.tensor([0.5, -1.0]) if use_sink else None
                output = sparse_mqa(q, kv, topk, req, 0.04, sinks)
                ref = torch.einsum("thd,tkd->thk", q, kv[req][:, [3, 1]]) * 0.04
                if sinks is not None:
                    ref = torch.cat([ref, sinks[None, :, None].expand(35, 2, 1)], -1)
                expected = ref.softmax(-1)[..., :2] @ kv[req][:, [3, 1], :512]
                torch.testing.assert_close(output, expected)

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
                    max_query_len=3 if shard else 1,
                    max_seq_len=256 if shard else 1,
                    slot_mapping=torch.tensor([128, 253, 254, 255] if shard else [128, 64, -1, -1]),
                    block_table_tensor=torch.ones(len(offsets) - 1, 8, dtype=torch.int32),
                    seq_lens=torch.tensor([1, 256] if shard else [1, 1, 0, 0]),
                )
                config = SimpleNamespace(
                    scheduler_config=SimpleNamespace(max_num_seqs=4),
                    model_config=SimpleNamespace(max_model_len=512, hf_text_config=SimpleNamespace(index_topk=128)),
                    compilation_config=SimpleNamespace(
                        static_forward_context={"layer": SimpleNamespace(use_shardq=shard)}
                    ),
                    parallel_config=SimpleNamespace(decode_context_parallel_size=1),
                )
                builder = HYV4MetadataBuilder(SimpleNamespace(block_size=64), ["layer"], config, torch.device("cpu"))
                if shard:
                    split = SimpleNamespace(num_decode_tokens=1, local_token_ids=torch.tensor([0, 2]))
                    with patch("vllm_ascend.models.hy_v4.attention.build_shardq_split", return_value=split):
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

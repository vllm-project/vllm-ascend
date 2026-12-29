from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from tests.ut.base import TestBase
from vllm_ascend.attention.attention_c8_mxfp import (
    AscendC8MXFPAttentionBackend,
    AscendC8MXFPAttentionBackendImpl,
    mxfp_packet_size_bytes,
    mxfp_paged_cache_views,
)
from vllm_ascend.utils import uses_ascend_store_memcache, uses_mooncake_connector


class TestC8ParallelConfig(TestBase):
    def test_pcp_supported_and_dcp_rejected(self):
        self.assertTrue(AscendC8MXFPAttentionBackend.supports_pcp())

        with patch("vllm_ascend.attention.utils.get_current_vllm_config") as config:
            parallel = config.return_value.parallel_config
            parallel.prefill_context_parallel_size = 2
            for select in (AscendC8MXFPAttentionBackend.get_impl_cls, AscendC8MXFPAttentionBackend.get_builder_cls):
                with self.subTest(select=select):
                    parallel.decode_context_parallel_size = 1
                    self.assertIsNotNone(select())
                    parallel.decode_context_parallel_size = 2
                    with self.assertRaisesRegex(NotImplementedError, "DCP"):
                        select()


class TestC8TransferConnector(TestBase):
    def test_forward_waits_before_cache_write(self):
        impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        impl.vllm_config = SimpleNamespace(kv_transfer_config=None)
        impl.kv_sharing_target_layer_name = None
        layer = SimpleNamespace(layer_name="model.layers.0.attn", v_cache_scale_float_reciprocal=torch.ones(1))
        tensor = torch.ones(1, 1, 64)
        metadata = SimpleNamespace(num_actual_tokens=1, pcp_partitioned=False, slot_mapping=torch.tensor([0]))
        output = torch.zeros(1)
        calls: list[tuple[str, ...]] = []

        with (
            patch(
                "vllm_ascend.attention.attention_c8_mxfp.wait_for_kv_layer_from_connector",
                side_effect=lambda name: calls.append(("wait", name)),
            ),
            patch(
                "vllm_ascend.attention.attention_c8_mxfp.torch_npu.npu_dynamic_mx_quant", return_value=(tensor, tensor)
            ),
            patch("vllm_ascend.attention.attention_c8_mxfp.torch_npu.npu_quantize", return_value=tensor, create=True),
            patch.object(impl, "reshape_and_cache", side_effect=lambda *_args: calls.append(("write",))),
            patch.object(impl, "_forward_mxfp8_attention", side_effect=lambda *_args: calls.append(("attention",))),
        ):
            impl.forward(layer, tensor, tensor, tensor, (tensor,) * 4, metadata, output=output)

        self.assertEqual(calls, [("wait", layer.layer_name), ("write",), ("attention",)])

    def test_scatter_and_qfa_use_the_same_packet_sections(self):
        impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        impl.num_heads, impl.head_size, impl.scale = 1, 256, 0.0625
        raw = torch.empty(mxfp_packet_size_bytes(1, 512, 256, 256), dtype=torch.int8)
        cache = mxfp_paged_cache_views(raw, 1, 1, 256, 256, 512)
        k, ks, v, vs = cache
        metadata = SimpleNamespace(slot_mapping=torch.tensor([0]), block_tables=torch.tensor([[0]]))
        token = torch.empty(1, 1, 256, dtype=torch.float8_e4m3fn)
        scale = torch.empty(1, 1, 4, 2, dtype=torch.uint8)
        output = torch.empty_like(token, dtype=torch.bfloat16)
        ops = MagicMock()
        ops.quant_flash_attn.return_value = output
        with (
            patch("vllm_ascend.attention.attention_c8_mxfp.scatter_mxfp_pa_nz_kv_cache") as scatter_kv,
            patch("vllm_ascend.attention.attention_c8_mxfp.scatter_mxfp_k_scale_cache") as scatter_scale,
            patch.dict("sys.modules", {"cann_ops_transformer.ops": ops}),
        ):
            impl.reshape_and_cache(token, token, scale, cache, metadata, metadata.slot_mapping)
            impl._run_qfa(
                token,
                scale,
                cache,
                metadata,
                cu_seqlens_q=torch.tensor([0, 1]),
                seqused_kv=torch.tensor([1]),
                qfa_metadata=None,
                max_seqlen_q=1,
                mask_mode=0,
                layout_q_descale="TND",
                num_tokens=1,
                output=output,
            )
        self.assertIs(scatter_kv.call_args.args[2], k)
        self.assertIs(scatter_kv.call_args.args[3], v)
        self.assertIs(scatter_scale.call_args.args[1], ks)
        _, key, value, _, key_scale, value_scale, _ = ops.quant_flash_attn.call_args.args
        self.assertIs(key, k)
        self.assertIs(value, v)
        # QFA receives E8M0 reinterpretations of the original scale storage.
        self.assertEqual(key_scale.data_ptr(), ks.data_ptr())
        self.assertEqual(value_scale.data_ptr(), vs.data_ptr())

    def test_non_partitioned_forward_with_zero_actual_tokens(self):
        impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        impl.vllm_config = SimpleNamespace(kv_transfer_config=None)
        impl.kv_sharing_target_layer_name = None
        layer = SimpleNamespace(layer_name="attn", v_cache_scale_float_reciprocal=torch.ones(128))
        x = torch.ones(1, 2, 64)
        metadata = SimpleNamespace(num_actual_tokens=0, pcp_partitioned=False, slot_mapping=torch.tensor([-1]))

        with (
            patch("vllm_ascend.attention.attention_c8_mxfp.wait_for_kv_layer_from_connector"),
            patch("torch_npu.npu_dynamic_mx_quant", side_effect=lambda t, **kw: (t, t), create=True),
            patch("torch_npu.npu_quantize", side_effect=lambda t, *a, **kw: t, create=True) as quantize,
            patch.object(impl, "reshape_and_cache") as write,
            patch.object(impl, "_forward_mxfp8_attention"),
        ):
            impl.forward(layer, x, x, x, (x,) * 4, metadata, output=x)

        self.assertEqual(quantize.call_args.args[0].shape, (0, 128))
        self.assertEqual(write.call_args.args[1].shape, (0, 2, 64))
        self.assertEqual(write.call_args.args[-1].numel(), 0)

    def test_pcp_rejects_short_kv_input(self):
        impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        impl.vllm_config = SimpleNamespace(kv_transfer_config=None)
        impl.kv_sharing_target_layer_name = None
        x = torch.ones(2, 1, 64)
        metadata = SimpleNamespace(num_actual_tokens=2, pcp_partitioned=True, pcp_local_num_input_tokens=4)

        with (
            patch("vllm_ascend.attention.attention_c8_mxfp.wait_for_kv_layer_from_connector"),
            patch("torch_npu.npu_dynamic_mx_quant", return_value=(x, x), create=True),
            self.assertRaisesRegex(RuntimeError, "PCP key input too short: 2 < 4"),
        ):
            impl.forward(SimpleNamespace(layer_name="attn"), x, x, x, (x,) * 4, metadata, output=x)

    def test_pcp_gathers_kv_before_mxfp8_quantization(self):
        impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        impl.vllm_config = SimpleNamespace(kv_transfer_config=None)
        impl.kv_sharing_target_layer_name = None
        impl.is_pcp_decode_sharded = True
        layer = SimpleNamespace(layer_name="attn", v_cache_scale_float_reciprocal=torch.ones(1))
        x = torch.arange(4.0).view(4, 1, 1)
        metadata = SimpleNamespace(
            pcp_partitioned=True,
            pcp_local_num_input_tokens=3,
            num_actual_tokens=2,
            num_decode_tokens=1,
            slot_mapping=torch.tensor([1, 2, -1, 3, 4, -1]),
        )
        with (
            patch("vllm.v1.attention.ops.pcp.get_pcp_group") as group,
            patch("vllm_ascend.attention.attention_c8_mxfp.wait_for_kv_layer_from_connector"),
            patch("torch_npu.npu_dynamic_mx_quant", side_effect=lambda t, **kw: (t, t * 2), create=True),
            patch("torch_npu.npu_quantize", side_effect=lambda t, *a, **kw: t * 3, create=True),
            patch.object(impl, "reshape_and_cache") as write,
            patch.object(impl, "_forward_mxfp8_attention") as attention,
        ):
            group.return_value.world_size = 2
            group.return_value.all_gather.side_effect = lambda t, dim: torch.cat((t, t + 10))
            impl.forward(layer, x, x, x + 20, (x,) * 4, metadata, output=x)

        key, value, scale, _, _, slots = write.call_args.args
        expected = torch.tensor([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
        torch.testing.assert_close(key.flatten(), expected)
        torch.testing.assert_close(value.flatten(), (expected + 20) * 3)
        torch.testing.assert_close(scale.flatten(), expected * 2)
        torch.testing.assert_close(slots, metadata.slot_mapping)
        torch.testing.assert_close(attention.call_args.args[0], x[:2])

    def test_memcache_connector_is_separate_from_mooncake(self):
        memcache = {
            "kv_connector": "AscendStoreConnector",
            "kv_connector_extra_config": {"backend": "memcache"},
        }
        multi = {
            "kv_connector": "MultiConnector",
            "kv_connector_extra_config": {"connectors": [memcache]},
        }
        object_config = SimpleNamespace(
            kv_connector="AscendStoreConnector",
            kv_connector_extra_config=SimpleNamespace(backend="MEMCACHE"),
        )
        object_multi = SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config=SimpleNamespace(connectors=[object_config]),
        )
        for config in (memcache, multi, SimpleNamespace(**memcache), object_config, object_multi):
            with self.subTest(config=config):
                self.assertTrue(uses_ascend_store_memcache(config))
                self.assertFalse(uses_mooncake_connector(config))

        self.assertFalse(
            uses_ascend_store_memcache(
                {"kv_connector": "AscendStoreConnector", "kv_connector_extra_config": {"backend": "mooncake"}}
            )
        )

    def test_memcache_passes_forward_connector_check(self):
        impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        output = torch.zeros(1)
        for backend, expected_error in (
            ("memcache", "requires a.*KV cache"),
            ("mooncake", "requires MooncakeConnectorV1"),
        ):
            with self.subTest(backend=backend):
                impl.vllm_config = SimpleNamespace(
                    kv_transfer_config=SimpleNamespace(
                        kv_connector="AscendStoreConnector",
                        kv_connector_extra_config={"backend": backend},
                    )
                )
                error_type = RuntimeError if backend == "memcache" else NotImplementedError
                with self.assertRaisesRegex(error_type, expected_error):
                    impl.forward(None, None, None, None, (), SimpleNamespace(), output=output)

    def test_no_transfer_config_skips_connector_checks(self):
        impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        impl.vllm_config = SimpleNamespace(kv_transfer_config=None)
        with (
            patch("vllm_ascend.attention.attention_c8_mxfp.uses_mooncake_connector") as uses_mooncake,
            patch("vllm_ascend.attention.attention_c8_mxfp.uses_ascend_store_memcache") as uses_memcache,
            self.assertRaisesRegex(RuntimeError, "requires a.*KV cache"),
        ):
            impl.forward(None, None, None, None, (), SimpleNamespace(), output=torch.zeros(1))
        uses_mooncake.assert_not_called()
        uses_memcache.assert_not_called()


class TestC8MXFPQfaQueryPlan(TestBase):
    """What the two QFA operators are planned against for one step.

    max_seqlen_q is the longest single query, not the batch total: the
    metadata op seeds querySeqSize with it and then raises it with
    max(attr, per-request length), so an inflated attr is never walked back.
    The q scale layout then picks the kernel -- TND compiles the prefill
    template, N2TGD the decode one -- and both operators must be given the
    same one.
    """

    NUM_KV_HEADS = 2
    GROUP_SIZE = 4
    NUM_HEADS = NUM_KV_HEADS * GROUP_SIZE
    D_GROUPS = 2  # head_dim // 64

    def setUp(self):
        self.impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        self.impl.sliding_window = None
        self.impl.num_heads = self.NUM_HEADS
        self.impl.num_kv_heads = self.NUM_KV_HEADS

    def _forward(self, query_start_loc, max_query_len):
        """Run one step and report what each operator was handed."""
        num_tokens = int(query_start_loc[-1])
        # Distinct value per (token, head, group, element) so the N2TGD
        # permutation can be checked entry by entry.
        scale = (
            torch.arange(num_tokens * self.NUM_HEADS * self.D_GROUPS * 2, dtype=torch.int32)
            .remainder(251)
            .to(torch.uint8)
            .view(num_tokens, self.NUM_HEADS, self.D_GROUPS, 2)
        )
        attn_metadata = SimpleNamespace(
            causal=True,
            query_start_loc_gpu=torch.tensor(query_start_loc, dtype=torch.int32),
            seq_lens_gpu=torch.ones(len(query_start_loc) - 1, dtype=torch.int32),
            max_query_len=max_query_len,
        )
        seen = {"source_scale": scale}

        def fake_metadata(_self, _metadata, *, cu_seqlens_q, seqused_kv, max_seqlen_q, mask_mode, layout_q_descale):
            seen["metadata_max_seqlen_q"] = max_seqlen_q
            seen["metadata_mask_mode"] = mask_mode
            seen["metadata_layout"] = layout_q_descale
            return MagicMock()

        def fake_run(
            _self,
            _query,
            query_scale,
            _kv_cache,
            _attn_metadata,
            *,
            max_seqlen_q,
            mask_mode,
            layout_q_descale,
            output,
            **kwargs,
        ):
            seen["max_seqlen_q"] = max_seqlen_q
            seen["mask_mode"] = mask_mode
            seen["layout"] = layout_q_descale
            seen["scale"] = query_scale
            return output

        with (
            patch.object(AscendC8MXFPAttentionBackendImpl, "_get_qfa_metadata", fake_metadata),
            patch.object(AscendC8MXFPAttentionBackendImpl, "_run_qfa", fake_run),
        ):
            self.impl._forward_mxfp8_attention(
                torch.zeros(num_tokens, self.NUM_HEADS, 8, dtype=torch.uint8),
                scale,
                (MagicMock(), MagicMock(), MagicMock(), MagicMock()),
                attn_metadata,
                torch.zeros(num_tokens, self.NUM_HEADS, 8),
            )

        # A plan computed for one kernel must not be fed to the other.
        self.assertEqual(seen["metadata_max_seqlen_q"], seen["max_seqlen_q"])
        self.assertEqual(seen["metadata_layout"], seen["layout"])
        self.assertEqual(seen["metadata_mask_mode"], seen["mask_mode"])
        return seen

    # --- max_seqlen_q -----------------------------------------------------

    def test_uniform_decode_does_not_declare_the_batch_total(self):
        # 4 requests, one query token each: the old code declared 4.
        self.assertEqual(self._forward([0, 1, 2, 3, 4], max_query_len=1)["max_seqlen_q"], 1)

    def test_mtp_decode_uses_the_draft_query_length(self):
        # 3 requests x 2 tokens (1 + 1 draft): the old code declared 6.
        self.assertEqual(self._forward([0, 2, 4, 6], max_query_len=2)["max_seqlen_q"], 2)

    def test_mixed_batch_uses_the_longest_prefill(self):
        # One 5-token prefill plus 3 decodes; the longest query is the prefill.
        self.assertEqual(self._forward([0, 5, 6, 7, 8], max_query_len=5)["max_seqlen_q"], 5)

    def test_missing_max_query_len_falls_back_to_the_token_count(self):
        self.assertEqual(self._forward([0, 1, 2, 3, 4], max_query_len=None)["max_seqlen_q"], 4)

    # --- q scale layout ---------------------------------------------------

    def test_decode_sends_the_scale_as_n2tgd(self):
        seen = self._forward([0, 1, 2, 3, 4], max_query_len=1)
        self.assertEqual(seen["layout"], "N2TGD")
        num_tokens = seen["source_scale"].shape[0]
        self.assertEqual(
            tuple(seen["scale"].shape),
            (self.NUM_KV_HEADS, num_tokens, self.GROUP_SIZE, self.D_GROUPS, 2),
        )

    def test_n2tgd_keeps_every_head_scale_with_its_kv_head(self):
        seen = self._forward([0, 1, 2, 3, 4], max_query_len=1)
        source, permuted = seen["source_scale"], seen["scale"]
        for token in range(source.shape[0]):
            for head in range(self.NUM_HEADS):
                # Query heads are GQA-contiguous: head n serves kv head n // G.
                kv_head, group = divmod(head, self.GROUP_SIZE)
                self.assertTrue(
                    torch.equal(permuted[kv_head, token, group], source[token, head]),
                    f"token={token} head={head} lost its scale",
                )

    def test_prefill_keeps_the_scale_in_tnd_untouched(self):
        # G=4, so a 21-token query crosses the operator's G*Q_S boundary.
        seen = self._forward([0, 21], max_query_len=21)
        self.assertEqual(seen["layout"], "TND")
        self.assertIs(seen["scale"], seen["source_scale"])

    def test_boundary_value_still_takes_the_decode_layout(self):
        # G*Q_S == 80 exactly; the operator doc recommends N2TGD at or below.
        self.assertEqual(self._forward([0, 20], max_query_len=20)["layout"], "N2TGD")

    def test_mtp_verify_queries_take_the_decode_layout(self):
        # MTP verify steps are SpecDecoding with 1+spec query tokens each;
        # the layout decision reads the query shape, not the scheduler
        # state, so the decode kernel applies here too. Regression guard
        # against keying this on attn_state == DecodeOnly, which never
        # fires once MTP is enabled.
        seen = self._forward([0, 4, 8], max_query_len=4)
        self.assertEqual(seen["layout"], "N2TGD")
        self.assertEqual(seen["max_seqlen_q"], 4)

    def test_non_divisible_heads_stay_in_tnd(self):
        # MTP draft layers can run a head count that does not split into
        # whole kv-head groups; the group reshape would miscount elements
        # and raise, so the guard falls back to TND instead.
        self.impl.num_kv_heads = 3  # 8 % 3 != 0
        seen = self._forward([0, 1, 2, 3, 4], max_query_len=1)
        self.assertEqual(seen["layout"], "TND")
        self.assertIs(seen["scale"], seen["source_scale"])

    def test_zero_kv_heads_stay_in_tnd(self):
        # Degenerate layers must not hit a ZeroDivisionError in the guard.
        self.impl.num_kv_heads = 0
        seen = self._forward([0, 1, 2, 3, 4], max_query_len=1)
        self.assertEqual(seen["layout"], "TND")
        self.assertIs(seen["scale"], seen["source_scale"])

    # --- mask mode --------------------------------------------------------

    def test_uniform_decode_drops_the_mask(self):
        # One query row per request: CAUSAL constrains nothing there (the KV
        # range is bounded by seqused_kv), and NO_MASK is a separate tiling
        # key whose kernel never reads the mask.
        self.assertEqual(self._forward([0, 1, 2, 3, 4], max_query_len=1)["mask_mode"], 0)

    def test_mtp_verify_keeps_the_causal_mask(self):
        # 1 + num_spec query rows per request: row 0 must not see row 1's KV.
        self.assertEqual(self._forward([0, 2, 4, 6], max_query_len=2)["mask_mode"], 3)

    def test_prefill_keeps_the_causal_mask(self):
        self.assertEqual(self._forward([0, 5, 6, 7, 8], max_query_len=5)["mask_mode"], 3)

    def test_unknown_query_length_keeps_the_causal_mask(self):
        # max_query_len absent falls back to the token total, which is only
        # 1 for a genuinely single-token step -- never a silent NO_MASK.
        self.assertEqual(self._forward([0, 1, 2, 3, 4], max_query_len=None)["mask_mode"], 3)


class TestC8MXFPPerStepDerivations(TestBase):
    """Per-step quantities are derived once, not once per layer.

    cu_seqlens_q / seqused_kv and the K-scale slot decomposition depend only
    on the runner's per-step buffers, but a step walks 23 full-attention
    layers. Caching them on the shared AscendMetadata is what keeps that from
    being ~200 redundant device ops a decode step, so the reuse is the thing
    worth pinning.
    """

    def setUp(self):
        self.impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        self.attn_metadata = SimpleNamespace(
            query_start_loc_gpu=torch.tensor([0, 4, 8], dtype=torch.int32),
            seq_lens_gpu=torch.tensor([10, 20], dtype=torch.int32),
        )

    def test_lengths_are_derived_once_per_step(self):
        first = self.impl._qfa_step_lengths(self.attn_metadata, 8)
        second = self.impl._qfa_step_lengths(self.attn_metadata, 8)
        # Same tensor objects, so later layers add no ops to the graph.
        self.assertIs(first[0], second[0])
        self.assertIs(first[1], second[1])

    def test_lengths_are_sanitized(self):
        # -1 padding clamps to 0, and cummax keeps the boundaries monotonic
        # so cu_seqlens_q[-1] still equals the token total.
        self.attn_metadata.query_start_loc_gpu = torch.tensor([0, 4, 8, -1, -1], dtype=torch.int32)
        self.attn_metadata.seq_lens_gpu = torch.tensor([10, 20, 0, 0], dtype=torch.int32)
        cu_seqlens_q, seqused_kv = self.impl._qfa_step_lengths(self.attn_metadata, 8)
        self.assertEqual(cu_seqlens_q.tolist(), [0, 4, 8, 8, 8])
        self.assertEqual(seqused_kv.tolist(), [10, 20, 1, 1])

    def test_k_scale_slot_index_is_derived_once_per_step(self):
        slots = torch.tensor([2, 5, -1], dtype=torch.int64)
        first = self.impl._qfa_k_scale_slot_index(self.attn_metadata, slots, 4)
        second = self.impl._qfa_k_scale_slot_index(self.attn_metadata, slots, 4)
        for a, b in zip(first, second):
            self.assertIs(a, b)

    def test_k_scale_slot_index_decomposes_slots(self):
        # block_size 4, K-scale token fragment 16: slot 5 -> block 1,
        # offset 1 -> segment 0, fragment 1. The padded row clamps to slot 0,
        # the null block's, which keeps every shape static without a mask.
        slots = torch.tensor([2, 5, -1], dtype=torch.int64)
        block_ids, seg_ids, frag_ids = self.impl._qfa_k_scale_slot_index(self.attn_metadata, slots, 4)
        self.assertEqual(block_ids.tolist(), [0, 1, 0])
        self.assertEqual(seg_ids.tolist(), [0, 0, 0])
        self.assertEqual(frag_ids.tolist(), [2, 1, 0])

    def test_the_two_derivations_do_not_collide_in_the_step_cache(self):
        lengths = self.impl._qfa_step_lengths(self.attn_metadata, 8)
        slots = self.impl._qfa_k_scale_slot_index(self.attn_metadata, torch.tensor([2, 5, -1], dtype=torch.int64), 4)
        self.assertIs(self.impl._qfa_step_lengths(self.attn_metadata, 8)[0], lengths[0])
        self.assertIs(
            self.impl._qfa_k_scale_slot_index(self.attn_metadata, torch.tensor([2, 5, -1], dtype=torch.int64), 4)[0],
            slots[0],
        )


class TestC8MXFPQfaMetadataPlan(TestBase):
    """One AICPU metadata plan a step, capture included.

    The plan's inputs are head counts, head dim, quant mode, the two length
    tensors, mask mode, window and layouts -- nothing layer-specific -- and
    the main operator declares ``metadata`` a read-only Input. So the step's
    full-attention layers share one plan instead of each paying an
    AICore-to-AICPU round trip. That holds while a graph is captured too: the
    deriving call is recorded inside the captured region, ahead of every read
    of its output.
    """

    LAYERS_PER_STEP = 23

    def setUp(self):
        self.impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
        self.impl.num_heads = 8
        self.impl.num_kv_heads = 2
        self.impl.head_size = 128

    def _plans(self, calls):
        """Issue one step's worth of plans; return (plans, operator calls)."""
        attn_metadata = SimpleNamespace()
        invocations = []

        def metadata_op(*args, **kwargs):
            invocations.append((args, kwargs))
            return MagicMock()

        defaults = {
            "cu_seqlens_q": torch.tensor([0, 1, 2], dtype=torch.int32),
            "seqused_kv": torch.tensor([10, 20], dtype=torch.int32),
            "max_seqlen_q": 1,
            "mask_mode": 0,
            "layout_q_descale": "N2TGD",
        }
        ops_module = MagicMock(quant_flash_attn_metadata=metadata_op)
        with patch.dict("sys.modules", {"cann_ops_transformer.ops": ops_module}):
            plans = [self.impl._get_qfa_metadata(attn_metadata, **{**defaults, **call}) for call in calls]
        return plans, invocations

    def test_one_plan_serves_every_layer(self):
        # Bypassing the cache during graph capture used to record one AICPU op per layer.
        # This test checks plan reuse without simulating capture.
        plans, invocations = self._plans([{}] * self.LAYERS_PER_STEP)
        self.assertEqual(len(invocations), 1)
        for plan in plans[1:]:
            self.assertIs(plan, plans[0])

    def test_a_different_non_tensor_input_gets_its_own_plan(self):
        for override in ({"layout_q_descale": "TND"}, {"mask_mode": 3}, {"max_seqlen_q": 2}):
            with self.subTest(**override):
                plans, invocations = self._plans([{}, override])
                self.assertEqual(len(invocations), 2)
                self.assertIsNot(plans[0], plans[1])

    def test_the_step_mask_mode_reaches_the_operator(self):
        # The plan is a schedule for one kernel variant, so the mask mode it
        # was built for has to be the one the main call then uses.
        _, invocations = self._plans([{"mask_mode": 3}])
        self.assertEqual(invocations[0][1]["mask_mode"], 3)

    def test_distinct_kv_lengths_do_not_share_a_plan(self):
        _, calls = self._plans([{}, {"seqused_kv": torch.tensor([10, 21], dtype=torch.int32)}])
        self.assertEqual(len(calls), 2)

    def test_direct_verify_scale_preserves_bytes(self):
        with patch("vllm_ascend.attention.attention_c8_mxfp.QFA_VERIFY_LAYOUT", "direct"):
            for heads, dim, width in [(16, 256, 6), (32, 128, 4)]:
                self.impl.num_heads, self.impl.num_kv_heads, self.impl.head_size = heads, 1, dim
                self.impl.vllm_config = SimpleNamespace(
                    speculative_config=SimpleNamespace(num_speculative_tokens=width - 1)
                )
                shape = (width * 2, heads, dim // 64, 2)
                scales = torch.randint(256, shape, dtype=torch.uint8)
                pack = self.impl._qfa_query_scale_for_layout
                packed, layout = pack(scales, width, decode_only=True)
                self.assertEqual(layout, "N2TGD")
                self.assertEqual(packed.data_ptr(), scales.data_ptr())
                torch.testing.assert_close(packed[0], scales)
                self.assertEqual(pack(scales, width + 1, decode_only=True)[1], "TND")
                self.assertEqual(pack(scales, width)[1], "TND")
                self.assertEqual(pack(scales[::2], width, decode_only=True)[1], "TND")

    def test_direct_verify_rejects_scale_copy(self):
        self.impl.num_heads, self.impl.num_kv_heads = 32, 2
        self.impl.vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=5))
        scales = torch.zeros((12, 32, 2, 2), dtype=torch.uint8)
        with patch("vllm_ascend.attention.attention_c8_mxfp.QFA_VERIFY_LAYOUT", "direct"):
            packed, layout = self.impl._qfa_query_scale_for_layout(scales, 6, decode_only=True)
            self.assertIs(packed, scales)
            self.assertEqual(layout, "TND")

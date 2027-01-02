# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402


import gc
import sys
import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

pytest.importorskip(
    "vllm.models.hy_v4_flash.common.model",
    reason="HY4 Flash requires the paired vLLM main revision",
)

import torch
from torch import nn
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import SlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.models.deepseek_v41.engram import npu
from vllm_ascend.models.deepseek_v41.engram.npu import SharedUvaBuffer
from vllm_ascend.models.hy_v4_flash import attention, attention_backend, engram
from vllm_ascend.models.hy_v4_flash.config import PACKED_CACHE_FORMAT, PackedSlidingWindowSpec
from vllm_ascend.models.hy_v4_flash.engram import (
    FlashEngram,
    FlashNgramHashState,
    ReadOnlySharedUvaBuffer,
    batched_hashes,
    hash_ngrams,
)
from vllm_ascend.models.hy_v4_flash.model import (
    AscendHYV4FlashForCausalLM,
    AscendHYV4FlashVLForConditionalGeneration,
    preserve_expert_clamp,
    validate_runtime,
)
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops
from vllm_ascend.ops.triton.hy_v4_flash import c8_sparse_attention as gather_compact_c8_ops
from vllm_ascend.ops.triton.hy_v4_flash import write_c8_rows as write_c8_rows_ops
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import mla_context
from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import PackedC8KV
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_rope import pack_rope_inputs
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.registry import get_scheme_class

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def _hash_request(ids, history, state):
    return hash_ngrams(
        ids,
        history,
        state.token_map,
        state.multipliers,
        state.primes,
        state.offsets,
        state.pad_id,
        state.layout.pad_token_id,
        state.visual_token_ids,
    )


class _TupleLinear(nn.Linear):
    def forward(self, value):
        return super().forward(value), None


class TestHYV4Flash(unittest.TestCase):
    def setUp(self):
        self.ascend = SimpleNamespace(enable_fused_mc2=0, multistream_overlap_shared_expert=False)
        for target in ("vllm_ascend.models.hy_v4_flash.model", "vllm_ascend.ops.fused_moe.moe_mlp"):
            mocked = patch(f"{target}.get_ascend_config", return_value=self.ascend)
            mocked.start()
            self.addCleanup(mocked.stop)

    def test_metadata_builder_preserves_request_lengths_and_device_views(self):
        builder = attention.FlashMetadataBuilder(
            None, ["test.attn"], SimpleNamespace(speculative_config=None), torch.device("cpu")
        )
        common = SimpleNamespace(
            num_reqs=2,
            seq_lens_cpu=torch.tensor([3, 7]),
            query_start_loc_cpu=torch.tensor([0, 1, 3]),
            query_start_loc=torch.tensor([0, 1, 3]),
            seq_lens=torch.tensor([3, 7]),
            block_table_tensor=torch.tensor([[1, 2], [3, 4]]),
            slot_mapping=torch.tensor([2, 6, 7]),
            is_prefilling=torch.tensor([False, True]),
        )
        metadata = builder.build(0, common)
        self.assertEqual(metadata.seq_lens, (3, 7))
        self.assertEqual(metadata.query_start_loc, (0, 1, 3))
        self.assertIs(metadata.block_table, common.block_table_tensor)
        captured = builder.build_for_cudagraph_capture(common)
        self.assertIs(captured.decode_seq_lens, common.seq_lens)

    def test_expanded_window_prefill_dispatch_uses_runtime_page_size(self):
        # A page size outside the old allowlist must reach the expanded-window operator.
        layer = Mock(
            kv_cache=torch.empty(2, 1, 256, C8_ROW_BYTES, dtype=torch.uint8),
            cache_width=C8_ROW_BYTES,
            topk_snapshot=None,
            flashmla_cache=None,
            use_expanded_window_prefill=True,
        )
        layer._absorb_query.side_effect = AssertionError("Unexpected fallback for 256-token pages")
        meta = SimpleNamespace(query_start_loc=(0, 512), decode_seq_lens=None)
        query = torch.zeros(512, 1)
        expected = torch.ones_like(query)
        with patch.object(attention_ops, "attend_expanded_window", return_value=expected) as attend:
            result = attention_backend.FlashAttentionImpl.forward_paged(
                layer, meta, None, None, query, query, None, None, None, torch.zeros_like(query)
            )
        torch.testing.assert_close(result, expected)
        self.assertEqual(attend.call_args.kwargs["block_size"], 256)

    def test_attention_rejects_unimplemented_geometry_before_allocation(self):
        for changed in ({"kv_lora_rank": 128}, {"gated_mla": False}, {"full_nope": True}):
            fields = dict(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                swa_qk_rope_head_dim=64,
                learnable_sink=True,
                gated_mla=True,
                gating_type="elementwise",
                gate_lora_rank=None,
                o_lora_rank=None,
                gate_groups=1,
                o_groups=1,
                full_nope=False,
                qk_norm=True,
            )
            fields.update(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                attention.AscendHYV4FlashAttention(None, SimpleNamespace(**fields), 0, "model.layers.0.self_attn")

    def test_hashes_match_integer_reference_and_chunked_prefill(self):
        config = SimpleNamespace(
            engram_layer_ids=[1, 2],
            engram_max_ngram_size=3,
            engram_n_head_per_ngram=2,
            engram_n_embed_per_ngram=4,
            engram_pad_id=31,
            vocab_size=32,
            engram_seed=1024,
            engram_layer_head_vocab_sizes={"1": [[11, 13], [17, 19]], "2": [[23, 29], [31, 37]]},
        )
        state = FlashNgramHashState(config, dummy=True)
        ids = torch.tensor([2, 3, 4, 5, 6, 31, 7])
        full = _hash_request(ids, torch.tensor([-1, -1]), state)
        expected = torch.empty_like(full)
        for layer in range(2):
            for token in range(len(ids)):
                rolling = 0
                for shift in range(3):
                    value = int(ids[token - shift]) if token >= shift else state.pad_id
                    rolling ^= value * int(state.multipliers[layer, shift]) & ((1 << 64) - 1)
                    if shift:
                        signed = rolling if rolling < 1 << 63 else rolling - (1 << 64)
                        for head in range(2):
                            col = (shift - 1) * 2 + head
                            expected[layer, token, col] = signed % int(state.primes.flatten(1)[layer, col]) + int(
                                state.offsets[layer, col]
                            )
        expected[:, ids == 31] = -1
        torch.testing.assert_close(full, expected, rtol=0, atol=0)
        for boundary in (1, 2, 5):
            with self.subTest(boundary=boundary):
                history = torch.nn.functional.pad(ids[:boundary].flip(0)[:2], (0, max(0, 2 - boundary)), value=-1)
                chunk = _hash_request(ids[boundary:], history, state)
                torch.testing.assert_close(chunk, full[:, boundary:], rtol=0, atol=0)

    def test_attention_sink_does_not_add_a_value_and_padding_is_masked(self):
        rows = torch.zeros(1, 2, 576)
        rows[0, :, 0] = torch.tensor([7.0, 100.0])
        output = mla_context(torch.zeros(1, 1, 576), torch.tensor([[0, -1]]), rows, torch.zeros(1), 1.0)
        expected = torch.zeros(1, 1, 512)
        expected[..., 0] = 3.5
        torch.testing.assert_close(output, expected)

    def test_indexpool_keeps_completed_groups_and_the_causal_tail(self):
        from vllm.models.hy_v4_flash.amd.indexpool_ops import expand_groups, select_groups

        from vllm_ascend.ops.triton.hy_v4_flash.build_indexpool_candidates import sparse_candidates

        for position in (0, 2, 4, 8):
            with self.subTest(position=position):
                pos = torch.tensor([position])
                logits = torch.tensor([[1.0, 0.0]])
                selected = select_groups(logits, pos // 4, 1)
                reference = expand_groups(selected, pos, 4)[0]
                actual = sparse_candidates(torch.ones(1, 1, 1), torch.ones(1, 1), logits.T, pos, 4, 1)[0]
                self.assertEqual(actual[actual >= 0].tolist(), reference[reference >= 0].tolist())

    def test_target_skips_only_declared_dfly_auxiliary_weights(self):
        model = AscendHYV4FlashForCausalLM.__new__(AscendHYV4FlashForCausalLM)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(
            num_nextn_predict_layers=0,
            dfly_num_hidden_layers=1,
            dfly_enable_logit_correction=True,
            dfly_enable_confidence_head=True,
        )
        model._seen_weights = set()
        correction = ("model.dfly_layers.logit_correction.down_proj.weight", torch.ones(1))
        confidence = ("model.dfly_layers.confidence_head.proj.weight", torch.ones(1))
        target = ("lm_head.weight", torch.ones(1))
        draft = ("model.dfly_layers.0.mlp.down_proj.weight", torch.ones(1))
        self.assertEqual(list(model._target_weights(iter([draft, target, correction, confidence]))), [target])
        with self.assertRaisesRegex(ValueError, "Undeclared auxiliary Flash weight"):
            list(model._target_weights([("model.dfly_layers.unknown.weight", torch.ones(1))]))
        for weight in (target, correction, confidence):
            with (
                self.subTest(duplicate=weight[0]),
                self.assertRaisesRegex(ValueError, "Duplicate Flash checkpoint weight"),
            ):
                list(model._target_weights([weight]))

        for layers, enabled in ((1, False), (0, True)):
            with self.subTest(layers=layers, enabled=enabled):
                model._seen_weights.clear()
                model.config.dfly_num_hidden_layers = layers
                model.config.dfly_enable_logit_correction = enabled
                model.config.dfly_enable_confidence_head = enabled
                with self.assertRaisesRegex(ValueError, "Undeclared auxiliary Flash weight"):
                    list(model._target_weights([correction]))
                if layers:
                    # The paired upstream loader accepts legacy confidence heads.
                    self.assertEqual(list(model._target_weights([confidence])), [])
                else:
                    with self.assertRaisesRegex(ValueError, "Undeclared auxiliary Flash weight"):
                        list(model._target_weights([confidence]))

    def test_fp8_scale_alias_keeps_exponent_storage_and_fp8_weights(self):
        model = AscendHYV4FlashForCausalLM.__new__(AscendHYV4FlashForCausalLM)
        nn.Module.__init__(model)
        model.quant_config = Fp8Config(weight_block_size=[128, 128])
        weight = torch.ones(2, 2).to(torch.float8_e4m3fn)
        scales = torch.tensor([[127, 128]], dtype=torch.uint8)
        with patch.object(HYV4FlashForCausalLM, "load_weights", side_effect=lambda weights: list(weights)):
            loaded = model.load_weights([("model.test.weight", weight), ("model.test.scale", scales)])
        self.assertEqual(loaded[1][0], "model.test.weight_scale_inv")
        torch.testing.assert_close(loaded[1][1].float(), torch.tensor([[1.0, 2.0]]))
        self.assertEqual(loaded[0][1].data_ptr(), weight.data_ptr())
        self.assertEqual(loaded[0][1].dtype, torch.float8_e4m3fn)

    def test_runtime_accepts_supported_weights_but_rejects_unimplemented_features(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, dtype=torch.bfloat16, quantization="fp8"),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                use_sequence_parallel_moe=False,
                enable_eplb=False,
                enable_dbo=False,
            ),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
            quant_config=SimpleNamespace(weight_block_size=[128, 128]),
            cache_config=SimpleNamespace(cache_dtype="bfloat16"),
            engram_config=SimpleNamespace(
                cpu_offload=True, disk_offload=False, dp_shared_memory=False, embedding_across_dp=False
            ),
            speculative_config=None,
            kv_transfer_config=None,
            lora_config=None,
        )
        validate_runtime(config)
        with patch.object(config, "speculative_config", SimpleNamespace(method="dfly")):
            validate_runtime(config)
        with patch.object(config, "kv_transfer_config", SimpleNamespace(kv_connector="AscendStoreConnector")):
            validate_runtime(config)
        with (
            patch.object(config, "speculative_config", SimpleNamespace(method="eagle")),
            self.assertRaisesRegex(ValueError, "requires DFly"),
        ):
            validate_runtime(config)
        for recipe, group in (("W4A8_MXFP", 32), ("W4A4_MXFP4", 32), ("W4A8_MXFP", 16), ("W8A8_DYNAMIC", 32)):
            quant = SimpleNamespace(quant_description={"model_quant_type": recipe, "group_size": group})
            with (
                self.subTest(recipe=recipe, group=group),
                patch.object(config, "quant_config", quant),
                patch.object(config.model_config, "quantization", "ascend"),
            ):
                if group == 32 and recipe in ("W4A8_MXFP", "W4A4_MXFP4"):
                    validate_runtime(config)
                else:
                    with self.assertRaises(ValueError):
                        validate_runtime(config)
        self.ascend.enable_fused_mc2 = 2
        with self.assertRaises(ValueError):
            validate_runtime(config)

    def test_modelslim_resolves_mixed_recipes_and_preserves_clamped_activation(self):
        # Exercise the public mapper/config and MLP dispatcher. Substitute
        # matrix/quantization compute on CPU; keep the actual gate/up clamp.
        prefix = "model.layers.1"
        for recipe in ("W4A8_MXFP", "W4A4_MXFP4"):
            for model_class in (AscendHYV4FlashForCausalLM, AscendHYV4FlashVLForConditionalGeneration):
                description = {
                    "model_quant_type": recipe,
                    "group_size": 32,
                    f"{prefix}.self_attn.q_a_proj.weight": "W8A8_MXFP8",
                    f"{prefix}.self_attn.kv_a_proj_with_mqa.weight": "W8A8_MXFP8",
                    f"{prefix}.self_attn.kv_b_proj.weight": "FLOAT",
                    f"{prefix}.mlp.shared_experts.gate_proj.weight": "W8A8_MXFP8",
                    f"{prefix}.mlp.shared_experts.up_proj.weight": "W8A8_MXFP8",
                    **{
                        f"{prefix}.mlp.experts.0.{proj}.weight": recipe
                        for proj in ("gate_proj", "up_proj", "down_proj")
                    },
                }
                quant = AscendModelSlimConfig(description)
                configure_quant_config(quant, model_class)
                root = "language_model." if model_class is AscendHYV4FlashVLForConditionalGeneration else ""
                runtime = SimpleNamespace(
                    quant_config=quant,
                    kernel_config=SimpleNamespace(linear_backend="torch"),
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(model_type="hy_v4_flash_vl" if root else "hy_v4_flash"),
                        hf_text_config=None,
                    ),
                    parallel_config=SimpleNamespace(enable_eplb=False),
                )
                linear = LinearBase.__new__(LinearBase)
                nn.Module.__init__(linear)
                routed = RoutedExperts.__new__(RoutedExperts)
                nn.Module.__init__(routed)
                routed.moe_config = SimpleNamespace()
                with self.subTest(recipe=recipe, model=model_class.__name__):
                    with (
                        patch("vllm.config.vllm._current_vllm_config", runtime),
                        patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile") as profile,
                    ):
                        profile.return_value.supports_weight_format.return_value = True
                        for name in ("self_attn.fused_qkv_a_proj", "mlp.shared_experts.gate_up_proj"):
                            method = quant.get_quant_method(linear, f"{root}{prefix}.{name}")
                            self.assertIsInstance(method.quant_method, get_scheme_class("W8A8_MXFP8", "linear"))
                        self.assertIsInstance(
                            quant.get_quant_method(linear, f"{root}{prefix}.self_attn.kv_b_proj"),
                            UnquantizedLinearMethod,
                        )
                        routed.quant_method = quant.get_quant_method(routed, f"{root}{prefix}.mlp.experts")
                        mlp = SimpleNamespace(experts=SimpleNamespace(routed_experts=routed))
                        preserve_expert_clamp(mlp)
                    scheme = routed.quant_method.quant_method
                    self.assertIsInstance(scheme, get_scheme_class(recipe, "moe"))
                    values = torch.tensor([[20.0, -20.0, 30.0, -30.0]], dtype=torch.bfloat16)
                    inputs = SimpleNamespace(
                        activation=MoEActivation.SILU,
                        swiglu_limit=10.0,
                        quant=SimpleNamespace(is_quant=True),
                        lora_context=None,
                    )

                    def silu(value):
                        gate, up = value.chunk(2, -1)
                        return torch.nn.functional.silu(gate) * up

                    expected = silu(torch.tensor([[10.0, -20.0, 10.0, -10.0]], dtype=torch.bfloat16))
                    with (
                        patch.object(scheme, "apply_gmm1", return_value=values),
                        patch("torch_npu.npu_swiglu", side_effect=silu, create=True),
                        patch.object(scheme, "apply_act_quant", side_effect=lambda _, x: (x, None)),
                        patch.object(scheme, "apply_gmm2", side_effect=lambda _, x, scale: x),
                    ):
                        actual, _ = apply_moe_mlp(inputs, scheme)
                    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("queries", [6, 7, 8])
def test_pd_sliding_decode_defaults_to_cann_and_masks_inactive_queries(monkeypatch, queries):
    heads, window = 64, 512
    seq_lens = torch.tensor([0, 3, 2000])
    live = torch.tensor([[False] * queries, [True] * queries, [True] * (queries - 2) + [False] * 2])
    meta = SimpleNamespace(
        decode_seq_lens=seq_lens,
        slot_mapping=torch.where(live.flatten(), 0, -1),
        block_table=torch.zeros(3, 1, dtype=torch.int32),
    )

    class NativeQuery:
        device = torch.device("npu")
        dtype = torch.bfloat16
        shape = (3 * queries, heads, 576)

        def __getitem__(self, slots):
            assert slots == slice(0, 3 * queries)
            return self

    arange = torch.arange
    monkeypatch.setattr(torch, "arange", lambda *args, device=None, **kwargs: arange(*args, device="cpu", **kwargs))
    monkeypatch.setattr(torch.npu, "current_stream", lambda *args: SimpleNamespace(npu_stream=0))
    context = SimpleNamespace(additional_kwargs={})
    monkeypatch.setattr(attention_backend, "get_forward_context", lambda: context)
    calls = []

    def compact(query, packed, selected, sink, scale, **kwargs):
        calls.append(selected.clone())
        assert packed.shape == (3 * queries, window, C8_ROW_BYTES)
        return torch.ones(3 * queries, heads, 512, dtype=torch.bfloat16)

    monkeypatch.setattr(attention_ops, "attend_compact_c8", compact)
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    torch.nn.Module.__init__(layer)
    layer.use_pd_decode = True
    layer.native_decode_attention = True
    layer.use_fp8_cache = True
    layer.share_swa_c8_reads = True
    monkeypatch.setattr(layer, "attend_paged_c8", lambda *args: pytest.fail("SWA has no IndexPool pages"))
    layer.indexer = None
    layer.decode_index_scales = None
    layer.window = window
    layer.max_model_len = 4096
    layer.local_heads = heads
    layer.learnable_sink_param = torch.zeros(heads)
    layer.scale = 576**-0.5
    layer.topk_snapshot = torch.empty(3 * queries, window, dtype=torch.long)
    monkeypatch.setattr(
        layer,
        "_gather",
        lambda cache, table, block_size, positions, columns: torch.zeros(
            *positions.shape, C8_ROW_BYTES, dtype=torch.uint8
        ),
    )
    cache = torch.zeros(1, 1000, dtype=torch.uint8)
    wv = torch.ones(heads, 512, 2, dtype=torch.bfloat16)
    out = torch.empty(3 * queries, heads * 2, dtype=torch.bfloat16)
    attention_backend._forward_decode_graph(layer, meta, cache, 64, None, None, None, NativeQuery(), wv, out)

    (geometry,) = context.additional_kwargs["hy4_decode_geometry"].values()
    assert ("window_positions", window) not in geometry
    assert len(calls) == 1
    torch.testing.assert_close(layer.topk_snapshot, calls[0])
    assert torch.count_nonzero(out[~live.flatten()]) == 0
    assert torch.all(out[live.flatten()] == 512)
    assert torch.all(calls[0][:queries] == -1)
    torch.testing.assert_close(calls[0][2 * queries - 1, :3], torch.tensor([0, 1, 2]))
    assert torch.all(calls[0][2 * queries - 1, 3:] == -1)


@pytest.mark.parametrize("queries", range(1, 10))
def test_shared_window_matches_per_query_reads(monkeypatch, queries):
    heads, window, page = 8, 512, 64
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    torch.nn.Module.__init__(layer)
    layer.indexer = layer.topk_snapshot = layer.decode_index_scales = None
    layer.use_pd_decode = layer.use_fp8_cache = False
    layer.max_model_len, layer.window, layer.local_heads = 1024, window, heads
    layer.kv_storage_width = layer.latent_dim = 4
    layer.scale, layer.learnable_sink_param = 0.5, torch.zeros(heads)
    table = torch.arange(18).flip(0).view(2, 9).int()
    live = torch.ones(2, queries, dtype=torch.bool)
    live[1, (queries + 1) // 2 :] = False
    meta = SimpleNamespace(
        decode_seq_lens=torch.tensor([3, 520]), slot_mapping=torch.where(live.flatten(), 0, -1), block_table=table
    )
    rng = torch.Generator().manual_seed(42)
    cache = torch.randn(18 * page, 4, generator=rng)
    query = torch.randn(2 * queries, heads, 4, generator=rng)
    wv = torch.ones(heads, 4, 1)
    gather = Mock(wraps=layer._gather_attention_rows)
    monkeypatch.setattr(layer, "_gather_attention_rows", gather)

    def run(shared):
        layer.share_swa_c8_reads = shared
        out = torch.empty(2 * queries, heads)
        attention_backend._forward_decode_graph(layer, meta, cache, page, None, None, None, query, wv, out)
        return out

    expected = run(False)
    torch.testing.assert_close(run(True), expected, rtol=0, atol=0)
    expected_shape = (window + queries - 1,) if 2 <= queries <= 8 else (queries, window)
    assert gather.call_args.args[3].shape == expected_shape


@pytest.mark.parametrize("with_scores", [False, True])
@pytest.mark.parametrize("empty_row", [False, True])
def test_packed_c8_keeps_mask_and_precomputed_score_permutation(with_scores, empty_row):
    generator = torch.Generator().manual_seed(1024)
    selected = torch.tensor([[-1, 3, -1, 7]])
    if empty_row:
        selected.fill_(-1)
    values = torch.randn(1, 4, 576, generator=generator)
    mask = torch.tensor([[[[False, False, True, True]]]])
    if empty_row:
        mask.fill_(True)
    values.masked_fill_(mask.reshape(1, 4, 1), 0)
    dense = torch.zeros_like(values)
    dense[:, 1::2] = values[:, :2]
    packed = PackedC8KV(values, mask)
    query = torch.randn(1, 2, 576, generator=generator)
    sink = torch.randn(2, generator=generator)
    scores = torch.randn(1, 2, 4, generator=generator) if with_scores else None
    kwargs = dict(scores=scores)
    expected = mla_context(query, selected, dense, sink, 576**-0.5, **kwargs)
    actual = mla_context(query, selected, packed, sink, 576**-0.5, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_packed_c8_fallback_gathers_strided_rows_and_zeroes_padding():
    # The second logical page precedes the first in physical memory.
    latent = torch.arange(4, dtype=torch.float32)[:, None].expand(4, 512).contiguous()
    rope = (latent[:, :64] + 10).to(torch.bfloat16)
    scales = torch.full((4, 4), 0.5)
    payload = torch.cat(
        (latent.to(torch.float8_e4m3fn).view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=1
    )
    cache = torch.zeros(4, payload.shape[1] * 2, dtype=torch.uint8)[:, ::2]
    cache.copy_(payload)
    selected = torch.tensor([[-1, 3, 3, 0], [-1, -1, -1, -1]])
    rows = gather_compact_c8_ops.gather_compact_c8_packed_rows(cache, torch.tensor([1, 0]), 2, selected)
    expected = torch.zeros_like(rows.values)
    expected[0, :3] = torch.cat((latent * 0.5, rope.float()), dim=1)[[1, 1, 2]].bfloat16()
    torch.testing.assert_close(rows.values, expected, rtol=0, atol=0)
    assert rows.mask.reshape(2, 4).tolist() == [[False, False, False, True], [True] * 4]


def test_packed_c8_rejects_invalid_output_without_launching():
    cache = torch.empty(1, 656, dtype=torch.uint8)
    table = torch.zeros(1, dtype=torch.int32)
    selected = torch.zeros(1, 8, dtype=torch.int32)
    output = (torch.empty(1, 8, 576, dtype=torch.float64), torch.empty(1, 1, 1, 8, dtype=torch.bool))
    with pytest.raises(ValueError, match="contiguous BF16 KV"):
        gather_compact_c8_ops.gather_compact_c8_packed_rows(cache, table, 64, selected, output=output)


def test_rope_cpu_inputs_select_original_cat_path():
    value = torch.zeros(6, 16, 64)
    phase = torch.zeros(6, 1, 32)
    assert pack_rope_inputs(value[..., ::2], value[..., 1::2], phase, phase) is None


@pytest.mark.parametrize("batch", [1, 7, 8, 9, 17, 128])
@pytest.mark.parametrize("queries", [6, 8])
def test_compact_decode_tiles_keep_request_page_tables_and_output_order(monkeypatch, batch, queries):
    width, block_size = 4, 4
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    torch.nn.Module.__init__(layer)
    layer.learnable_sink_param = torch.zeros(1)
    layer.scale = 1.0
    table = torch.arange(batch - 1, -1, -1, dtype=torch.int32).view(batch, 1)
    ids = torch.arange(width).expand(batch, queries, width).clone()
    ids[::3, -1, -2:] = -1
    query = torch.arange(batch * queries).view(-1, 1, 1)
    cache = torch.zeros(batch * block_size, C8_ROW_BYTES, dtype=torch.uint8)
    cache[:, 0] = torch.arange(cache.shape[0]).to(torch.uint8)
    observed = []

    def compact(q, packed, selected, sink, scale, **kwargs):
        observed.append(q.shape[0] // queries)
        return torch.stack((q.flatten(), packed[:, -1, 0], selected[:, -1]), dim=1)

    monkeypatch.setattr(attention_ops, "attend_compact_c8", compact)
    got = attention_backend._compact_c8_context(layer, query, cache, table, block_size, ids)
    last = ids[..., -1].flatten()
    expected = torch.stack(
        (
            query.flatten(),
            (table.long().flatten().repeat_interleave(queries) * block_size + last.clamp_min(0)).to(torch.uint8),
            last,
        ),
        dim=1,
    )
    assert torch.equal(got, expected)
    assert sum(observed) == batch
    assert max(observed) <= 8


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 9, 16, 128])
@pytest.mark.parametrize(
    "quantized,ratio,budget,paged_bf16",
    [(False, 4, 511, False), (True, 4, 511, False), (True, 8, 255, False), (False, 4, 511, True)],
)
def test_sparse_verification_preserves_indexpool_accuracy_boundary(
    monkeypatch, batch, quantized, ratio, budget, paged_bf16
):
    """Keep batched selection at validated sizes and preserve every request's output order."""
    from vllm_ascend.ops.triton.hy_v4_flash import select_indexpool as select_indexpool_ops

    queries = 6
    rows = torch.arange(batch * queries).view(-1, 1)
    table = torch.arange(batch, dtype=torch.int32).view(-1, 1)
    meta = SimpleNamespace(decode_seq_lens=torch.full((batch,), 5120), slot_mapping=rows.flatten(), block_table=table)
    cache = SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(1, 1000))
    request_tiles = []
    update_tiles = []
    updated_requests: list[int] = []
    single_requests: list[int] = []
    page_scales = object() if quantized else None
    paged_state = object()

    expected_geometry = ratio, budget

    def select(
        q,
        weights,
        pages,
        page_table,
        visible,
        max_groups,
        *,
        ratio,
        budget,
        fuse_postprocess,
        scales=None,
        selection_state=None,
    ):
        assert scales is page_scales
        assert selection_state is (paged_state if quantized else None)
        assert (ratio, budget) == expected_geometry
        assert fuse_postprocess is (not quantized)
        assert updated_requests == list(range(batch))
        size = page_table.shape[0]
        request_tiles.append(size)
        assert torch.equal(q.view(size, queries)[:, 0], page_table.flatten() * queries)
        assert visible.shape == (size, queries)
        return q.view(size, queries, 1)

    def select_one(q, weights, pool, visible, state, *, fuse_postprocess, block_table=None, max_groups=None):
        if block_table is not None:
            assert paged_bf16 and pool is layer.decode_index_pages
            assert max_groups == layer.max_model_len // ratio
            request = block_table.item()
        else:
            request = pool.item()
        single_requests.append(request)
        assert q.shape == (queries, 1)
        assert q[0, 0] == request * queries
        assert visible.shape == (queries,)
        return q

    def select_generic(q, weights, pool, visible, compress_ratio, history_budget):
        assert (compress_ratio, history_budget) == expected_geometry
        return select_one(q.long(), weights, pool, visible, None, fuse_postprocess=False)

    def compact(layer, q, kv, page_table, block_size, selected, prepared_metadata=None, **kwargs):
        assert selected.shape == (batch, queries, 1)
        torch.testing.assert_close(selected.view(-1, 1), rows)
        return selected.view(-1, 1)

    layer = SimpleNamespace(
        use_pd_decode=True,
        native_decode_attention=True,
        use_fp8_cache=True,
        share_swa_c8_reads=False,
        indexer=SimpleNamespace(
            ratio=ratio,
            budget=budget,
            num_heads=16,
            encode_queries=lambda *args, **kwargs: (rows, rows),
        ),
        window=512,
        max_model_len=8192,
        local_heads=32,
        topk_snapshot=None,
        fuse_indexpool_select=True,
        decode_data_fusions=True,
        incremental_index_pool=True,
        decode_index_pages=torch.zeros(2, 16, 1, 128, dtype=torch.bfloat16) if paged_bf16 else object(),
        decode_index_scales=page_scales,
        ops=attention_backend.triton_ops,
    )

    def update_pool(layer, cache, page_table, block_size, seq_lens, num_queries, position_ndim, *, decode_factor_cache):
        assert (block_size, num_queries, position_ndim) == (64, queries, 2)
        assert torch.equal(seq_lens, meta.decode_seq_lens[page_table.flatten()])
        update_tiles.append(page_table.shape[0])
        updated_requests.extend(page_table.flatten().tolist())

    def update_one(layer, cache, page_table, block_size, seq_len, num_queries, position_ndim, *, decode_factor_cache):
        assert (block_size, num_queries, position_ndim) == (64, queries, 2)
        request = page_table.item()
        assert seq_len == meta.decode_seq_lens[request]
        updated_requests.append(request)

    monkeypatch.setattr(torch.npu, "current_stream", lambda device: SimpleNamespace(npu_stream=0))
    monkeypatch.setattr(attention_backend, "get_forward_context", lambda: SimpleNamespace(additional_kwargs={}))
    monkeypatch.setattr(attention_backend, "_update_decode_pool_batched", update_pool)
    monkeypatch.setattr(attention_backend, "_update_decode_pool", update_one)
    monkeypatch.setattr(attention_backend, "_compact_c8_context", compact)
    monkeypatch.setattr(select_indexpool_ops, "select_pages", select)
    monkeypatch.setattr(attention_backend, "sparse_candidates", select_generic)
    monkeypatch.setattr(select_indexpool_ops, "prepare_paged_indexpool_selection", lambda *a, **kw: paged_state)

    def read_pool(layer, cache, table, *args, decode_factor_cache):
        assert not paged_bf16, "B1 paged scoring must not materialize the full history"
        return table

    monkeypatch.setattr(attention_backend, "_read_decode_pool", read_pool)
    monkeypatch.setattr(attention_backend, "prepare_indexpool_selection", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_backend, "native_indexpool_select", select_one)
    monkeypatch.setattr(attention_backend, "_head_bmm", lambda context, weight: context)
    out = torch.empty_like(rows)
    query = torch.zeros(batch * queries, 1, 576, dtype=torch.bfloat16)
    attention_backend._forward_decode_graph(layer, meta, cache, 64, rows, rows, rows.T, query, None, out)
    if batch in (2, 4, 8):
        assert request_tiles == [batch]
        assert update_tiles == [batch]
        assert not single_requests
    else:
        assert not request_tiles
        assert not update_tiles
        assert single_requests == list(range(batch))
    assert updated_requests == list(range(batch))
    assert torch.equal(out, rows)


@pytest.mark.parametrize("num_queries", [1, 6, 8])
@pytest.mark.parametrize("position_ndim", [1, 2])
def test_batched_indexpool_encoding_preserves_scalar_page_write_order(monkeypatch, num_queries, position_ndim):
    ratio, block_size = 4, 8
    tables = torch.tensor([[2, 0], [2, 1], [2, 3], [1, 3]], dtype=torch.int32)
    lengths = torch.tensor([0, 7, 8, 13])
    encodes, writes = [], []

    def read_rows(cache, table, size, history, ndim):
        rows = (table[..., :1] * size + history).flatten()
        positions = rows if ndim == 1 else torch.stack((rows, rows + 1, rows + 2))
        return rows[:, None], positions

    def encode(raw, positions, *, full_graph, decode_factor_cache=None):
        assert full_graph and positions.ndim == position_ndim
        encodes.append(raw.shape[0])
        axes = positions if position_ndim == 1 else positions[-1]
        return raw.reshape(-1, ratio).sum(dim=1, keepdim=True) + axes[::ratio, None]

    def write_pool(layer, cache, table, keys, first, end, size):
        assert size == block_size
        writes.append((table.tolist(), keys.tolist(), int(first), int(end)))

    layer = SimpleNamespace(indexer=SimpleNamespace(ratio=ratio, encode_keys=encode), _read_index_rows=read_rows)
    monkeypatch.setattr(attention_backend, "_write_decode_pool", write_pool)
    for table, length in zip(tables, lengths, strict=True):
        attention_backend._update_decode_pool(layer, None, table, block_size, length, num_queries, position_ndim)
    expected_writes, expected_rows = writes[:], sum(encodes)
    writes.clear()
    encodes.clear()

    attention_backend._update_decode_pool_batched(layer, None, tables, block_size, lengths, num_queries, position_ndim)

    assert encodes == [expected_rows]
    assert writes == expected_writes


@pytest.mark.parametrize("batch", [1, 9])
@pytest.mark.parametrize("quantized", [False, True])
def test_paged_selection_metadata_preserves_padded_query_window(monkeypatch, batch, quantized):
    ops = SimpleNamespace()

    from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import prepare_paged_indexpool_selection

    visible = torch.arange(4090, 4096).expand(batch, -1).clone()
    visible[-1, -2:] = -1
    if batch > 1:
        visible[0].fill_(-1)
    observed = []

    def metadata(*args, **kwargs):
        observed.append(kwargs)
        return object()

    name = "quant_lightning_indexer_metadata" if quantized else "lightning_indexer_metadata"
    setattr(ops, name, metadata)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=ops))
    lengths, residual, _ = prepare_paged_indexpool_selection(visible, 65536, quantized=quantized)
    expected_lengths = torch.full((batch,), 1023, dtype=torch.int32)
    expected_residual = torch.full((batch,), 3, dtype=torch.int32)
    if batch > 1:
        expected_lengths[0] = 512
        expected_residual[0] = 0
    torch.testing.assert_close(lengths, expected_lengths)
    torch.testing.assert_close(residual, expected_residual)
    assert observed[0]["batch_size"] == batch
    assert observed[0]["max_seqlen_q"] == 6


@pytest.mark.parametrize("incremental_pool", [False, True])
def test_eager_decode_fallback_uses_configured_candidate_geometry(monkeypatch, incremental_pool):
    ratio, budget, heads, sequence_length, query_rows = 8, 2, 3, 27, 4
    block_size = 64 if incremental_pool else 60
    pool = torch.arange(1, 4, dtype=torch.bfloat16)[:, None].expand(-1, 128)
    query = torch.ones(query_rows, 1, 1)
    weights = torch.ones(query_rows, heads)
    index_query = torch.ones(query_rows, heads, 128, dtype=torch.bfloat16)
    width = (budget + 1) * ratio
    snapshot = torch.empty(query_rows, width, dtype=torch.int64)
    table = torch.tensor([0], dtype=torch.int32)
    read_paths = []

    def copy_pool_keys(cache, block_table, keys, first_group, actual_block_size, compress_ratio, *, write, end_group):
        read_paths.append("pooled")
        assert (first_group, actual_block_size, compress_ratio, write, end_group) == (0, block_size, ratio, False, None)
        keys.copy_(pool)

    def read_index_rows(cache, block_table, actual_block_size, history, position_ndim):
        read_paths.append("raw")
        assert (actual_block_size, position_ndim) == (block_size, 2)
        torch.testing.assert_close(history, torch.arange(sequence_length // ratio * ratio))
        return pool, history

    def encode_keys(raw, positions, *, full_graph, decode_factor_cache=None):
        assert not full_graph
        assert positions.numel() == 24
        return raw

    def must_not_select_with_fixed_geometry(*args, **kwargs):
        pytest.fail("Nondefault geometry was passed to the fixed-shape native IndexPool")

    layer = SimpleNamespace(
        indexer=SimpleNamespace(ratio=ratio, budget=budget, num_heads=heads, encode_keys=encode_keys),
        incremental_index_pool=incremental_pool,
        decode_index_scales=None,
        decode_data_fusions=True,
        ops=SimpleNamespace(copy_pool_keys=copy_pool_keys),
        topk_snapshot=snapshot,
        use_fp8_cache=False,
        fuse_c8_qk=False,
        learnable_sink_param=None,
        scale=1.0,
        _read_index_rows=read_index_rows,
        _gather_attention_rows=lambda *args, **kwargs: None,
    )
    meta = SimpleNamespace(query_start_loc=[0, query_rows], block_table=table.unsqueeze(0))
    monkeypatch.setattr(attention_backend, "native_indexpool_select", must_not_select_with_fixed_geometry)
    monkeypatch.setattr(attention_backend, "mla_context", lambda query, *args, **kwargs: query)
    monkeypatch.setattr(attention_backend, "_head_bmm", lambda context, weights: context)
    out = torch.empty_like(query)
    attention_backend._attend_decode_request(
        layer, meta, 0, sequence_length, torch.empty(0), block_size, query, None, out, index_query, weights, 2
    )
    assert read_paths == ["pooled" if incremental_pool else "raw"]
    torch.testing.assert_close(out, query)
    torch.testing.assert_close(snapshot[0], torch.arange(width))
    for row in range(1, query_rows):
        visible = sequence_length - query_rows + row
        expected = torch.full((width,), -1)
        expected[: visible - ratio + 1] = torch.arange(ratio, visible + 1)
        torch.testing.assert_close(snapshot[row], expected)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
@pytest.mark.parametrize("axes", [0, 1, 3])
def test_packed_cache_writes_preserve_index_state_and_reserved_row(dtype, axes):
    tokens = 4
    slots = torch.tensor([2, -1, 5, -1])
    payload = torch.arange(tokens * 8).reshape(tokens, 8).to(dtype)
    keys = torch.arange(tokens * 6).reshape(tokens, 6).bfloat16()[:, ::2] if axes else None
    positions = torch.arange(tokens) if axes <= 1 else torch.arange(3 * tokens).reshape(3, tokens)
    cache = torch.full((7, 64), 3, dtype=dtype)
    expected = cache.clone()
    for i, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        parts = [payload[i].view(torch.uint8)]
        if keys is not None:
            coords = positions[i].repeat(3) if axes == 1 else positions[:, i]
            parts.extend([keys[i].contiguous().view(torch.uint8), coords.contiguous().view(torch.uint8)])
        row = torch.cat(parts)
        expected[slot].zero_()
        expected[slot].view(torch.uint8)[: row.numel()] = row
    write_c8_rows_ops.write_packed_cache_rows(cache, slots, payload, keys, positions)
    assert torch.equal(cache.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
@pytest.mark.parametrize("model_type", ["hy_v4_flash", "hy_v4_flash_vl"])
@pytest.mark.parametrize("kernel_size", [2, 4])
def test_packed_cache_uses_shared_views_and_preserves_overlays(monkeypatch, dtype, model_type, kernel_size):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheTensor, MLAAttentionSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.worker.v2 import attn_utils

    geometry = dict(block_size=4, num_kv_heads=1, head_size=8, dtype=dtype, cache_dtype_str=PACKED_CACHE_FORMAT)
    full = MLAAttentionSpec(**geometry)
    sliding = PackedSlidingWindowSpec(**geometry, sliding_window=8)
    groups = [
        KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(full) for name in ("a", "b")}),
        KVCacheGroup.from_layers({"c": SlidingWindowManager.layer_config(sliding, sliding_window=8)}),
    ]
    page = full.page_size_bytes
    region = 2 * page
    descriptors = [
        KVCacheTensor(size=2 * region, layers=names, offset=0, layer_stride=region, block_stride=page)
        for names in (["a", "b"], ["c"])
    ]
    config = KVCacheConfig(num_blocks=2, kv_cache_tensors=descriptors, kv_cache_groups=groups)
    layers = {}
    for name in ("a", "b", "c"):
        layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
        nn.Module.__init__(layer)
        layers[name] = layer
    runtime = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
        compilation_config=SimpleNamespace(static_forward_context=layers),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC),
        additional_config={},
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    # Retain the Ascend allocator's nonzero aligned slice offset.
    storage = torch.zeros(4 * region + 16, dtype=torch.int8)
    monkeypatch.setattr(
        attn_utils, "_allocate_int8_cache_tensor", lambda size, alignment, device: storage[16 : 16 + size]
    )
    runtime_groups = [
        SimpleNamespace(
            kv_cache_spec=spec,
            backend=attention_backend.FlashAttentionBackend,
            layer_names=names,
            kv_cache_group_id=index,
            kernel_block_size=kernel_size,
        )
        for index, (spec, names) in enumerate(((full, ["a", "b"]), (sliding, ["c"])))
    ]
    monkeypatch.setattr(
        attn_utils, "_resolve_cache_attention_groups", lambda *args: (layers, {"alias": "a"}, runtime_groups)
    )

    def reject_legacy_reshape(*args, **kwargs):
        raise AssertionError("Packed cache allocation must produce final shared runtime views")

    monkeypatch.setattr(attn_utils, "_reshape_kv_cache_v2", reject_legacy_reshape)
    views = attn_utils.allocate_kv_cache_main(config, torch.device("cpu"), KVCacheLayout.LBHNC, [kernel_size] * 2)
    assert views["alias"] is views["a"]
    for name in ("a", "b", "c"):
        layers[name].bind_kv_cache(views[name])
    shape = (2 * (4 // kernel_size), 1, kernel_size, 8)
    for name, offset in (("a", 0), ("b", region), ("c", 0)):
        view = layers[name].kv_cache
        assert view.shape == shape and view.dtype == dtype and view.is_contiguous()
        assert view.stride() == torch.empty(shape).stride()
        assert view.data_ptr() == storage.data_ptr() + 16 + offset
    layers["c"].kv_cache[1].fill_(2)
    assert torch.all(layers["a"].kv_cache[1] == 2) and not torch.any(layers["b"].kv_cache)

    # The common contiguous-component contract rejects a padded physical stride.
    for descriptor in descriptors:
        descriptor.size = 4 * region
    descriptors[0].block_stride = 2 * page
    with pytest.raises(ValueError, match="require dense unpadded layer blocks"):
        attn_utils.allocate_kv_cache_main(config, torch.device("cpu"), KVCacheLayout.LBHNC, [kernel_size] * 2)


@pytest.mark.parametrize("model_class", [AscendHYV4FlashForCausalLM, AscendHYV4FlashVLForConditionalGeneration])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
def test_packed_cache_model_hook_preserves_shared_placement(model_class, dtype, monkeypatch):
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend
    from vllm.model_executor.models.interfaces import supports_kv_cache_grouping
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    resolved = []

    def resolve(*args):
        resolved.append(args)
        return model_class, None

    runtime = SimpleNamespace(
        model_config=SimpleNamespace(
            supports_kv_cache_grouping=supports_kv_cache_grouping(model_class),
            architectures=[model_class.__name__],
            hf_config=SimpleNamespace(model_type="hy_v4_flash"),
            hf_text_config=SimpleNamespace(
                model_type="hy_v4_flash" if model_class is AscendHYV4FlashForCausalLM else "hy_v4_flash_vl"
            ),
            registry=SimpleNamespace(resolve_model_cls=resolve),
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            block_size=64,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
            prefix_cache_retention_interval=None,
        ),
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        additional_config={},
    )
    configs, layers = {}, {}
    for index in range(42):
        layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
        nn.Module.__init__(layer)
        layer.cache_width = 1000
        layer.use_fp8_cache = dtype == torch.uint8
        layer.is_window_layer = index >= 12
        layer.window = 512
        layers[f"layer.{index}"] = layer
        configs[f"layer.{index}"] = layer.get_kv_cache_config(runtime)
    assert all(isinstance(config.spec, MLAAttentionSpec) and config.spec.dtype == dtype for config in configs.values())
    assert all(not isinstance(config.spec, SlidingWindowMLASpec) for config in configs.values())
    full = configs["layer.0"].spec
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, configs, resolve_dcp_interleave=False)
    assert len(resolved) == 1 and len(groups) == 7
    assert [group.layer_names for group in groups] == [
        [f"layer.{index}" for index in range(start, start + 6)] for start in range(0, 42, 6)
    ]
    assert [group.manager_cls for group in groups] == [FullAttentionManager] * 2 + [SlidingWindowManager] * 5
    assert all(group.manager_config.params.extra_retained_tokens == 1 for group in groups[2:])

    # Core still owns placement and byte accounting; groups overlay six slots.
    config = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(runtime, groups, num_blocks=2)
    assert config.prefix_cache_retention_interval is None
    assert len(config.kv_cache_tensors) == 7
    for descriptor in config.kv_cache_tensors:
        assert descriptor.size == 2 * 6 * full.page_size_bytes
        assert descriptor.offset == 0
        assert descriptor.block_stride == full.page_size_bytes
        assert descriptor.layer_stride == 2 * full.page_size_bytes

    from vllm_ascend.worker.v2 import attn_utils

    runtime.compilation_config = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    caches = attn_utils.allocate_kv_cache_main(config, torch.device("cpu"), KVCacheLayout.LBHNC, [64] * 7)
    for name, cache in caches.items():
        layers[name].bind_kv_cache(cache)
    base = layers["layer.0"].kv_cache.data_ptr()
    assert len(caches) == 42 and len({layers[name].kv_cache.data_ptr() for name in caches}) == 6
    for index in range(42):
        cache = layers[f"layer.{index}"].kv_cache
        assert cache.shape == (2, 1, 64, 1000) and cache.dtype == dtype and cache.is_contiguous()
        assert cache.data_ptr() == base + (index % 6) * 2 * full.page_size_bytes
    layers["layer.0"].kv_cache[0].fill_(9)
    assert all(torch.all(layers[f"layer.{index}"].kv_cache[0] == 9) for index in range(0, 42, 6))
    assert not layers["layer.1"].kv_cache.any()

    # Pool sizing lives on AscendKVCacheConfigBuilder and unified allocation
    # requires an opted-in model type, compatible layout, and capable backends.
    assert AscendKVCacheConfigBuilder()._get_pool_bytes_per_block(runtime, groups) == 6 * full.page_size_bytes
    _, _, attn_groups = attn_utils._resolve_cache_attention_groups(runtime, config, [64] * 7)
    original_model_type = runtime.model_config.hf_text_config.model_type
    for layout, model_type, expected in (
        (KVCacheLayout.LBHNC, original_model_type, True),
        (KVCacheLayout.BLHNC, original_model_type, False),
        (KVCacheLayout.LBHNC, "other_model", False),
    ):
        runtime.model_config.hf_text_config.model_type = model_type
        assert attn_utils._can_use_unified_kv_cache(runtime, config, layout, attn_groups) is expected
    runtime.model_config.hf_text_config.model_type = original_model_type

    # One cache owner without runtime-view capability must prevent unified routing.
    with patch.object(layers["layer.41"], "get_attn_backend", return_value=CacheOnlyAttentionBackend):
        _, _, mixed_groups = attn_utils._resolve_cache_attention_groups(runtime, config, [64] * 7)
        assert not attn_utils._can_use_unified_kv_cache(runtime, config, KVCacheLayout.LBHNC, mixed_groups)


@pytest.mark.parametrize(
    ("pp", "expected_stage_sizes"),
    [
        (1, [12] * 7),
        (2, [6] * 7),
    ],
)
def test_hy4_packed_cache_groups_interleave_for_pipeline_parallelism(pp, expected_stage_sizes):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    geometry = dict(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.uint8, cache_dtype_str=PACKED_CACHE_FORMAT)
    full = MLAAttentionSpec(**geometry)
    sliding = PackedSlidingWindowSpec(**geometry, sliding_window=8)
    configs = {}
    for index in range(12 * 7):
        if index % 7 == 0:
            configs[f"layer.{index}"] = FullAttentionManager.layer_config(full)
        else:
            configs[f"layer.{index}"] = SlidingWindowManager.layer_config(sliding, sliding_window=8)

    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
    )
    groups = AscendHYV4FlashForCausalLM.get_kv_cache_groups(vllm_config, configs)
    stage_layers = 12 * 7 // pp
    stage_sizes = [sum(int(name.rsplit(".", 1)[1]) < stage_layers for name in group.layer_names) for group in groups]
    assert stage_sizes == expected_stage_sizes
    assert [group.manager_cls for group in groups] == [FullAttentionManager] + [SlidingWindowManager] * 6


def _decode_index_layer(cache, *, c8: bool):
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    nn.Module.__init__(layer)
    layer.cache_width = cache.shape[-1]
    layer.use_pd_decode = True
    layer.indexer = SimpleNamespace(ratio=4, num_heads=16, budget=511)
    layer.incremental_index_pool = True
    layer.use_c8_decode_li = c8
    layer.use_fp8_cache = True
    layer.fuse_indexpool_select = True
    layer.kv_cache = cache
    layer.decode_index_pages = None
    layer.decode_index_scales = None
    return layer


@pytest.mark.parametrize(
    "route,queries",
    [("paged", q) for q in range(2, 9)] + [(route, q) for route in ("compact", "fallback", "error") for q in (6, 8)],
)
def test_graph_admission_refreshes_fp8_history_before_tail_and_pki(monkeypatch, route, queries):
    """Check admission flags and production dispatch; A5 tests cover numerical refresh."""
    from vllm_ascend.ops.triton.hy_v4_flash import indexpool_cache, select_indexpool

    batch, block = 16, 64
    rows = torch.zeros(batch * queries, 1)
    query = torch.zeros(batch * queries, 32, 576, dtype=torch.bfloat16)
    cache = torch.zeros(batch, 1, block, 1000, dtype=torch.uint8)
    layer = _decode_index_layer(cache, c8=True)
    layer.native_decode_attention = layer.decode_data_fusions = True
    layer.share_swa_c8_reads = False
    layer.window, layer.max_model_len, layer.local_heads = 512, 4096, 32
    layer.ops = attention_backend.triton_ops
    layer.topk_snapshot = torch.full((batch * queries, 2048), -2, dtype=torch.int32)
    layer.indexer.encode_queries = lambda *args, **kwargs: (query[:, :16, :128].contiguous(), rows)
    state = engram.FlashModelState.__new__(engram.FlashModelState)
    state.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"attn": layer}),
        scheduler_config=SimpleNamespace(max_num_seqs=batch),
    )
    state._decode_optimizations = False
    state.device = torch.device("cpu")
    monkeypatch.setattr(engram.AscendModelState, "initialize_kv_cache", lambda *args: None)
    state.initialize_kv_cache(SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["attn"])]), None)
    table = torch.arange(batch, dtype=torch.int32).view(-1, 1)
    meta = SimpleNamespace(
        decode_seq_lens=torch.full((batch,), block),
        slot_mapping=torch.arange(batch * queries),
        block_table=table,
    )
    monkeypatch.setattr(engram.AscendModelState, "prepare_attn", lambda *args, **kwargs: meta)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: SimpleNamespace(npu_stream=0))
    monkeypatch.setattr(attention_backend, "get_forward_context", lambda: SimpleNamespace(additional_kwargs={}))
    monkeypatch.setattr(attention_backend, "supports_decode_pki", lambda *args: True)
    monkeypatch.setattr(select_indexpool, "prepare_paged_indexpool_selection", lambda *args, **kwargs: None)
    trace = []

    def seed(kv, pages, tables, lengths, flags, block_size, num_queries, ratio, *, scales=None):
        assert flags is layer.pool_refresh and scales is layer.decode_index_scales
        trace.append("seed")

    def tail(layer, kv, tables, block_size, lengths, num_queries, position_ndim, **kwargs):
        trace.append("tail")

    def select(q, weights, pages, tables, visible, max_groups, *, scales, use_pki, pki_out, **kwargs):
        assert use_pki and pki_out.data_ptr() == layer.topk_snapshot.data_ptr()
        trace.append("pki")
        return pki_out.fill_(7)

    layer.use_paged_qsfa = route != "compact"
    execution_error = RuntimeError("QSFA execution failed")

    def paged(q, kv, tables, block_size, selected):
        assert tables.shape == (batch, 1) and block_size == block
        trace.append("paged")
        if route == "error":
            raise execution_error
        if route == "fallback":
            return None
        return selected[:, :, :1].reshape(-1, 1).float()

    monkeypatch.setattr(layer, "attend_paged_c8", paged)

    def compact(layer, q, kv, tables, block_size, selected, **kwargs):
        assert kwargs["preserve_gaps"]
        trace.append("attention")
        return selected[:, :, :1].reshape(-1, 1).float()

    monkeypatch.setattr(indexpool_cache, "seed_history", seed)
    monkeypatch.setattr(attention_backend, "_update_decode_pool_batched", tail)
    monkeypatch.setattr(select_indexpool, "select_pages", select)
    monkeypatch.setattr(attention_backend, "_compact_c8_context", compact)
    monkeypatch.setattr(attention_backend, "_head_bmm", lambda context, weight: context)
    requests = [f"req-{i}" for i in range(batch)]
    for step in range(3):
        if step == 1:
            requests.reverse()
            table.copy_(table.flip(0))
        elif step == 2:
            requests[9] = "replacement"
        batch_input = SimpleNamespace(req_ids=requests, num_reqs=batch, is_dummy=False)
        assert state.prepare_attn(batch_input, CUDAGraphMode.FULL) is meta
        expected_flags = torch.zeros(batch, dtype=torch.int32)
        if step == 0:
            expected_flags.fill_(1)
        elif step == 2:
            expected_flags[9] = 1
        torch.testing.assert_close(layer.pool_refresh, expected_flags)
        trace.clear()
        out = torch.empty_like(rows)
        outcome = pytest.raises(RuntimeError, match="QSFA execution failed") if route == "error" else nullcontext()
        with outcome as caught:
            attention_backend._forward_decode_graph(
                layer, meta, cache.view(-1, 1000), block, rows, rows, rows.T, query, None, out
            )
        if route == "error":
            assert caught.value is execution_error
        else:
            torch.testing.assert_close(out, torch.full_like(rows, 7))
        expected = {
            "compact": ["attention"],
            "paged": ["paged"],
            "fallback": ["paged", "attention"],
            "error": ["paged"],
        }
        assert trace == ["seed", "tail", "pki", *expected[route]]


def test_flash_backend_runtime_layout_contract():
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout

    spec = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    shapes, dtypes = attention_backend.FlashAttentionBackend.get_runtime_shapes_and_dtypes(spec, 2, KVCacheLayout.LBNHC)
    assert shapes == ((2, 1, 4, 8),)
    assert dtypes == (torch.bfloat16,)
    assert attention_backend.FlashAttentionBackend.supported_kv_cache_layouts() == (
        KVCacheLayout.LBNHC,
        KVCacheLayout.LBHNC,
    )
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    cache = torch.empty(2, 1, 4, 8)
    layer.bind_kv_cache((cache,))
    assert layer.kv_cache is cache


@pytest.mark.parametrize("c8", [False, True])
def test_decode_index_pages_are_shared_by_physical_cache(c8):
    from vllm_ascend.models.hy_v4_flash.engram import FlashModelState

    first = torch.zeros(2, 1, 64, 1000, dtype=torch.uint8)
    second = torch.zeros_like(first)
    aliases = (first.view_as(first), second.view_as(second))
    layers = {
        "a": _decode_index_layer(first, c8=c8),
        "b": _decode_index_layer(second, c8=c8),
        "c": _decode_index_layer(aliases[0], c8=c8),
        "d": _decode_index_layer(aliases[1], c8=c8),
    }
    state = FlashModelState.__new__(FlashModelState)
    state.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layers),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    state.device = torch.device("cpu")
    state.initialize_kv_cache(
        SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["a", "b"]),
                SimpleNamespace(layer_names=["c", "d"]),
            ]
        ),
        None,
    )

    assert layers["a"].decode_index_pages is layers["c"].decode_index_pages
    assert layers["b"].decode_index_pages is layers["d"].decode_index_pages
    assert layers["a"].decode_index_pages is not layers["b"].decode_index_pages
    pages = layers["a"].decode_index_pages
    assert pages.shape == (2, 16, 1, 128)
    assert pages.dtype == (torch.float8_e4m3fn if c8 else torch.bfloat16)
    if c8:
        scales = layers["a"].decode_index_scales
        assert scales is layers["c"].decode_index_scales
        assert scales.shape == (2, 16, 1) and scales.dtype == torch.float32
    else:
        assert layers["a"].decode_index_scales is None
        assert layers["b"].decode_index_scales is None
    assert all(layer.pool_refresh is state._pool_refresh for layer in layers.values())
    torch.testing.assert_close(state._pool_refresh, torch.zeros(8, dtype=torch.int32))


@pytest.mark.parametrize("c8", [False, True])
def test_decode_index_pages_overlay_in_kv_budget(c8):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.models.hy_v4_flash.config import get_hy4_kv_cache_bytes_per_block

    cache = torch.zeros(2, 1, 64, 1000, dtype=torch.uint8)
    names = [f"layer.{index}" for index in range(12)]
    layers = {name: _decode_index_layer(cache, c8=c8) for name in names}
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=1000,
        dtype=torch.uint8,
        cache_dtype_str=PACKED_CACHE_FORMAT,
    )
    groups = [
        KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec) for name in names[start : start + 6]})
        for start in (0, 6)
    ]
    runtime = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="hy_v4_flash")),
        compilation_config=SimpleNamespace(static_forward_context=layers),
    )
    per_slot = (64 // 4) * (128 * (1 if c8 else 2) + (4 if c8 else 0))
    expected = 6 * spec.page_size_bytes + 6 * per_slot
    assert get_hy4_kv_cache_bytes_per_block(runtime, groups) == expected
    assert AscendKVCacheConfigBuilder()._get_pool_bytes_per_block(runtime, groups) == expected


def test_flash_backend_uses_public_full_graph_replay():
    from vllm_ascend.worker.v2 import aclgraph_utils

    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.vllm_config = MagicMock()
    manager.update_stream = MagicMock()
    manager.model_runner = MagicMock()
    manager.model_runner.attn_groups = [[SimpleNamespace(backend=attention_backend.FlashAttentionBackend)]]
    metadata = {"attn": object()}
    manager.model_runner.model_state = SimpleNamespace(attn_metadata=metadata)
    manager.model_runner.dp_size = 2
    manager.model_runner.speculative_config = None
    manager.recovery_replayed_graphs = None
    descriptor = MagicMock(num_tokens=2, cg_mode=CUDAGraphMode.FULL)
    # HY4 registers no host-side graph update tasks; replay must fall back to
    # the public full-graph replay path.
    manager.graphs = {descriptor: SimpleNamespace(tasks=[])}
    output = torch.tensor([7.0])
    with (
        patch.object(aclgraph_utils, "set_current_vllm_config", side_effect=lambda _: nullcontext()),
        patch("vllm.config.set_current_vllm_config", side_effect=lambda _: nullcontext()),
        patch.object(aclgraph_utils, "set_forward_context", return_value=nullcontext()),
        patch.object(aclgraph_utils, "get_forward_context", return_value=object()),
        patch.object(aclgraph_utils.ModelCudaGraphManager, "run_fullgraph", return_value=output) as replay,
    ):
        result = manager.run_fullgraph(descriptor)
    assert result is output
    replay.assert_called_once_with(descriptor)


@pytest.mark.parametrize("tuple_kv", [False, True])
def test_fp32_attention_preserves_kv_and_sink(tuple_kv):
    torch.manual_seed(1024)
    query = torch.randn(3, 2, 576, dtype=torch.bfloat16)
    kv = torch.randn(3, 4, 576, dtype=torch.float32)
    selected = torch.tensor([[-1, -1, -1, 0], [-1, 0, 1, -1], [-1, -1, -1, -1]])
    sink = torch.tensor([0.3, -0.5])
    scale = 0.04
    rows = (kv[..., :512, None].transpose(-1, -2), kv[..., 512:, None].transpose(-1, -2), None) if tuple_kv else kv
    result = attention_ops.mla_context(
        query,
        selected,
        rows,
        sink,
        scale,
    )
    logits = (query.float() @ kv.transpose(-1, -2) * scale).masked_fill(selected[:, None] < 0, -torch.inf)
    denominator = torch.cat((logits, sink[None, :, None].expand(3, -1, -1)), -1).softmax(-1)
    expected = (denominator[..., :-1] @ kv[..., :512]).to(query.dtype)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert torch.count_nonzero(result[2]) == 0


@pytest.mark.parametrize("prompt_tokens", [1, 17, 64, 65, 512, 513, 705, 4096, 4643])
def test_packed_swa_uses_public_pd_tail_and_mapping(prompt_tokens):
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    nn.Module.__init__(layer)
    layer.cache_width, layer.window = 1000, 512
    layer.use_fp8_cache = layer.is_window_layer = True
    config = layer.get_kv_cache_config(
        SimpleNamespace(
            cache_config=SimpleNamespace(block_size=64),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        )
    )
    spec = config.spec
    group = KVCacheGroup.from_layers({"attn": config})
    producer = MooncakePullConnectorScheduler.__new__(MooncakePullConnectorScheduler)
    producer.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="hy_v4_flash"))
    )
    producer.kv_cache_groups = [group]
    producer.dcp_size = 1
    producer.kv_cache_config = SimpleNamespace(hash_block_size=64)
    producer.vllm_config.num_hash_lookahead_tokens = 0
    producer._heartbeat_thread = None
    producer.need_truncate = producer._needs_prefill_token_truncation()
    request = Request(
        "request",
        list(range(prompt_tokens)),
        SamplingParams(max_tokens=10, extra_args={"kv_transfer_params": {"do_remote_decode": True}}),
        None,
    )
    producer.on_new_request(request)
    transferred_tokens = max(1, prompt_tokens - 1)
    assert request.num_prompt_tokens == transferred_tokens
    assert list(request.prompt_token_ids) == list(range(transferred_tokens))
    assert producer._state_prefill_token_count(prompt_tokens) == transferred_tokens
    producer.on_new_request(request)
    assert request.num_prompt_tokens == transferred_tokens

    pages = (transferred_tokens + 63) // 64
    first_required = max(0, transferred_tokens - 512) // 64
    remote_full = [0] * first_required + list(range(200 + first_required, 200 + pages))
    remote_suffix = producer._get_transfer_block_ids((remote_full,), transferred_tokens)[0]
    # The wire payload must retain the window suffix, not the null history.
    keep = (512 + 1 + 63) // 64 + 1
    assert remote_suffix == remote_full[max(0, pages - keep) :]
    local_pages = (prompt_tokens + 63) // 64 + 1  # Include Decode lookahead allocation.
    local_full = list(range(100, 100 + local_pages))
    consumer = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    consumer.kv_cache_config = SimpleNamespace(kv_cache_groups=[group])
    consumer.dcp_size = 1
    consumer.dcp_rank = 0
    starts = sorted({min(pages, max(first_required, cached_pages)) for cached_pages in (0, 1, 8)})
    for start in starts:
        result = consumer._compute_group_block_ids(
            "request",
            [[0]],
            1,
            0,
            64,
            64,
            local_full[start:],
            local_full,
            remote_suffix,
            prompt_tokens,
            transferred_tokens,
            start * 64,
            1,
            1,
            spec,
            0,
            remote_interleave_size=64,
        )
        assert result == [(0, list(range(100 + start, 100 + pages)), list(range(200 + start, 200 + pages)))]


@pytest.mark.parametrize(
    "decode_optimizations,uses_dfly",
    [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ],
)
def test_async_dfly_rejections_do_not_expose_future_kv(monkeypatch, decode_optimizations, uses_dfly):
    from vllm_ascend.models.hy_v4_flash.engram import FlashModelState
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    # Two six-token verification steps; the first rejects five draft tokens.
    state = FlashModelState.__new__(FlashModelState)
    state._decode_optimizations = decode_optimizations
    state._flash_model = SimpleNamespace(uses_dfly=uses_dfly)
    state._flashmla_request_slots = None
    lengths = torch.zeros(1, dtype=torch.int32)
    runner = SimpleNamespace(
        speculator=object(),
        sync_spec_pp_cpu_counts=False,
        req_states=SimpleNamespace(req_id_to_index={"r": 0}, num_computed_tokens_np=np.array([100], dtype=np.int32)),
        num_computed_tokens_cpu=torch.tensor([100]),
        input_buffers=SimpleNamespace(seq_lens_np=lengths.numpy()),
        _can_skip_spec_cpu_length_sync=state.can_skip_spec_cpu_length_sync,
        _sync_num_computed_tokens=MagicMock(),
    )
    scheduler = SimpleNamespace(scheduled_cached_reqs=SimpleNamespace(req_ids=["r"]))
    batch = SimpleNamespace(req_ids=["r"], idx_mapping_np=torch.tensor([0]).numpy(), num_scheduled_tokens=6)
    for computed in (100, 101):
        runner.num_computed_tokens_cpu.fill_(computed)
        NPUModelRunner._update_seq_lens_cpu(runner, scheduler, batch)
        runner.req_states.num_computed_tokens_np += 6

    common = SimpleNamespace(
        num_reqs=1,
        query_start_loc_cpu=torch.tensor([0, 6]),
        seq_lens_cpu=lengths,
        block_table_tensor=torch.tensor([[0, 1]]),
        slot_mapping=torch.arange(6),
        is_prefilling=torch.tensor([False]),
    )
    builder = attention.FlashMetadataBuilder(
        None, ["test.attn"], SimpleNamespace(speculative_config=object()), torch.device("cpu")
    )
    meta = builder.build(0, common)
    cache = torch.zeros(128, 576)
    layer = SimpleNamespace(
        indexer=None,
        window=16,
        max_model_len=128,
        topk_snapshot=None,
        decode_data_fusions=False,
        learnable_sink_param=torch.zeros(1),
        scale=1.0,
        _gather_attention_rows=lambda cache, table, block_size, selected, **kwargs: cache[selected.clamp_min(0)],
    )
    monkeypatch.setattr(attention_backend, "_head_bmm", lambda context, weights: context)
    query = torch.zeros(6, 1, 576)
    outputs = []
    for future_value in (0.0, 1000.0):
        cache[102, 0] = future_value
        output = torch.empty(6, 1, 512)
        attention_backend._attend_decode_request(
            layer, meta, 0, meta.seq_lens[0], cache, 64, query, None, output, None, None, 1
        )
        outputs.append(output)
    # Query position 101 cannot see row 102, but the following query can.
    torch.testing.assert_close(outputs[0][0], outputs[1][0], rtol=0, atol=0)
    assert not torch.equal(outputs[0][1], outputs[1][1])
    assert meta.seq_lens == (107,)
    assert runner._sync_num_computed_tokens.call_count == 2


@pytest.mark.parametrize(
    "operator,invalid",
    [
        ("gate", "width"),
        ("gate", "strided"),
        ("gate", "shape"),
        ("scores", "queries"),
        ("scores", "strided"),
        ("scores", "output"),
        ("scores", "weights"),
        ("qk", "heads"),
    ],
)
def test_public_operator_rejects_unsafe_geometry_before_launch(operator, invalid):
    from vllm_ascend.ops.triton.hy_v4_flash import gate_dynamic_mx_quant, indexpool_scores

    if operator == "gate":
        width = 96 if invalid == "width" else 64
        value = torch.zeros(1, width, dtype=torch.bfloat16)
        logits = torch.zeros_like(value)
        if invalid == "strided":
            logits = torch.zeros(1, width * 2, dtype=torch.bfloat16)[:, ::2]
        elif invalid == "shape":
            logits = logits[:, :-1]
        module, kernel = gate_dynamic_mx_quant, "_gate_dynamic_mx_quant"
        invoke = lambda: module.gate_dynamic_mx_quant(value, logits)
    elif operator == "scores":
        queries = 5 if invalid == "queries" else 6
        query = torch.zeros(queries, 16, 128, dtype=torch.bfloat16)
        weights, visible = torch.ones(queries, 16), torch.arange(queries)
        scores = torch.empty(queries, 520)
        if invalid == "strided":
            query = torch.zeros(queries, 16, 256, dtype=torch.bfloat16)[..., ::2]
        elif invalid == "output":
            scores = torch.empty(queries, 1040)[:, ::2]
        elif invalid == "weights":
            weights = weights[:, :-1]
        module, kernel = indexpool_scores, "_score_paged_pool"
        invoke = lambda: module.write_pool_scores(
            query,
            weights,
            torch.zeros(64, 1000, dtype=torch.uint8),
            torch.tensor([0]),
            visible,
            64,
            520,
            4,
            511,
            scores,
        )
    else:
        module, kernel = gather_compact_c8_ops, "_read_c8_qk"
        invoke = lambda: module.gather_c8_qk(
            torch.zeros(1, 17, 576),
            torch.zeros(64, 1000, dtype=torch.uint8),
            torch.tensor([0]),
            64,
            torch.zeros(1, 33, dtype=torch.int64),
        )
    with patch.object(module, kernel) as launch:
        with pytest.raises(ValueError):
            invoke()
        launch.__getitem__.assert_not_called()


# HY4 Flash Engram: hashing, projection packing, shared storage and checkpoint reload.


class NpuOutput:
    """Only model the device/address contract for cache dispatch checks."""

    device = SimpleNamespace(type="npu")

    def __init__(self, layers):
        self.shape = (layers, 1, 4)

    def data_ptr(self):
        return id(self)

    def stride(self):
        return (4, 4, 1)


@pytest.fixture
def hash_state():
    return SimpleNamespace(
        layout=SimpleNamespace(lookup_table=[0], pad_token_id=31),
        lookback_depth=2,
        token_map=torch.arange(32).flip(0),
        multipliers=torch.tensor([[1000000007, 1000000009, 1000000033]]).expand(4, -1),
        primes=torch.tensor([[[13, 17], [19, 23]]]).expand(4, -1, -1),
        offsets=torch.tensor([0, 13, 30, 49]).expand(4, -1),
        pad_id=0,
        visual_token_ids=(30,),
    )


def test_dynamic_npu_outputs_are_not_retained(hash_state, monkeypatch):
    calls = 0

    def eager_hashes(*args):
        nonlocal calls
        calls += 1
        return args[-1]

    monkeypatch.setattr(engram, "batched_hashes", eager_hashes)
    # As in production, each graph would keep a strong reference to its output.
    monkeypatch.setattr(engram, "DecodeHashGraph", lambda *args: SimpleNamespace(run=lambda *unused: args[-1]))
    ids = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.int32)
    history = torch.zeros((1, 2), dtype=torch.int32)
    references = []
    for _ in range(256):
        output = NpuOutput(hash_state.offsets.shape[0])
        references.append(weakref.ref(output))
        assert engram.FlashNgramHashState.prepare_batch_hashes(hash_state, ids, history, [0, 1], output) is output
        del output
    gc.collect()
    assert all(reference() is None for reference in references)
    assert calls == 256
    assert not getattr(hash_state, "_decode_hash_graphs", {})


def test_executor_owned_output_reuses_graph(hash_state, monkeypatch):
    graph_factory = Mock(side_effect=lambda *args: SimpleNamespace(run=Mock(return_value=args[-1])))
    monkeypatch.setattr(engram, "DecodeHashGraph", graph_factory)
    ids = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.int32)
    history = torch.zeros((1, 2), dtype=torch.int32)
    output = NpuOutput(hash_state.offsets.shape[0])
    for _ in range(16):
        assert (
            engram.FlashNgramHashState.prepare_batch_hashes(hash_state, ids, history, [0, 1], output, use_graph=True)
            is output
        )
    assert graph_factory.call_count == 1
    assert len(hash_state._decode_hash_graphs) == 1


@pytest.mark.parametrize("lengths", [[0, 0], [1], [1, 6, 0, 3], [8, 0, 6, 1], [8, 7], [9, 1]])
@pytest.mark.parametrize("padding", [0, 4])
def test_hash_results_match_request_local_reference(hash_state, lengths, padding):
    count = sum(lengths)
    generator = torch.Generator().manual_seed(1024)
    ids = torch.randint(-2, 34, (count + padding,), generator=generator)
    history = torch.randint(-2, 34, (len(lengths), 2), generator=generator)
    starts = np.cumsum([0, *lengths]).tolist()
    output = torch.full((hash_state.offsets.shape[0], count + padding, 4), 999, dtype=torch.int32)
    expected = torch.full_like(output, -1)
    for request, (start, stop) in enumerate(zip(starts, starts[1:])):
        if start != stop:
            expected[:, start:stop] = engram.hash_ngrams(
                ids[start:stop],
                history[request],
                hash_state.token_map,
                hash_state.multipliers,
                hash_state.primes,
                hash_state.offsets,
                hash_state.pad_id,
                hash_state.layout.pad_token_id,
                hash_state.visual_token_ids,
            )
    with patch.object(engram, "batched_hashes", wraps=engram.batched_hashes) as batched:
        engram.FlashNgramHashState.prepare_batch_hashes(hash_state, ids, history, starts, output)
        assert batched.call_count == int(all(n <= 8 for n in lengths))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("missing_map", [False, True])
def test_invalid_hash_state_is_rejected(missing_map):
    state = SimpleNamespace(layout=SimpleNamespace(lookup_table=None if missing_map else [0]), lookback_depth=2)
    lookback = torch.zeros(1, 2, dtype=torch.long) if missing_map else None
    error = (
        "Missing checkpoint Engram token map" if missing_map else "Flash Engram requires per-request lookback_token_ids"
    )
    with pytest.raises(ValueError, match=f"^{error}$"):
        engram.FlashNgramHashState.prepare_batch_hashes(state, None, lookback, [0, 1], None)


def test_captured_hash_layout_masks_inactive_rows_without_losing_history():
    from vllm_ascend.models.hy_v4_flash.engram import _write_ngram_hashes

    ids = torch.tensor([3, 4, 6, 15, 2])
    history = torch.tensor([[1], [7]])
    token_map = torch.arange(16)
    multipliers = torch.tensor([[11, 17]])
    primes, offsets = torch.tensor([[[23]]]), torch.tensor([[5]])
    expected = torch.empty(1, 5, 1, dtype=torch.int32)
    batched_hashes(ids, history, [0, 2, 3], token_map, multipliers, primes, offsets, 0, 15, [], expected)
    actual = torch.empty_like(expected)
    position = torch.arange(5)
    _write_ngram_hashes(
        ids,
        history,
        torch.tensor([0, 0, 1, 0, 0]),
        torch.tensor([0, 1, 0, 0, 0]),
        position,
        token_map,
        multipliers,
        primes,
        offsets,
        0,
        15,
        [],
        actual,
        live=position < 3,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def make_engram(tp=1, dtype=torch.bfloat16):
    layer = FlashEngram.__new__(FlashEngram)
    torch.nn.Module.__init__(layer)
    layer.hidden_size, layer.total_width, layer.hc_mult = 8, 16, 4
    layer.start, layer.stop, layer.rank = 0, 16, 0
    layer.multi_head_embedding = cast(Any, SimpleNamespace(tp_size=tp))
    layer.use_packed_decode_projection = True
    layer.register_buffer("_decode_kv_weight", None, persistent=False)
    layer.register_buffer("_decode_kv_bias", None, persistent=False)
    layer._decode_pack_constants = None
    layer.key_projs = torch.nn.ModuleList([torch.nn.Linear(16, 8, dtype=dtype) for _ in range(layer.hc_mult)])
    layer.value_proj = torch.nn.Linear(16, 8, dtype=dtype)
    with torch.no_grad():
        for channel, projection in enumerate((*layer.key_projs, layer.value_proj)):
            # Exact, bounded arithmetic isolates packing/layout from GEMM rounding.
            projection.weight.copy_(torch.arange(128).reshape(8, 16).remainder(3) - 1)
            projection.bias.fill_(channel)
    return layer


@pytest.mark.parametrize("rows", [1, 6, 768])
def test_packed_projection_preserves_key_value_order_and_strided_views(rows):
    layer = make_engram()
    parameter_ids = [id(p) for p in layer.parameters()]
    layer.pack_decode_weights()
    x = torch.arange(rows * 16).reshape(rows, 16).remainder(3).bfloat16()
    parts = layer._project_decode_kv(x)
    assert len(parts) == layer.hc_mult + 1
    for actual, projection in zip(parts, (*layer.key_projs, layer.value_proj), strict=True):
        torch.testing.assert_close(actual, projection(x), rtol=0, atol=0)
        assert actual.stride() == ((layer.hc_mult + 1) * layer.hidden_size, 1)
    assert [id(p) for p in layer.parameters()] == parameter_ids
    assert not any("_decode_kv" in name for name in layer.state_dict())


@pytest.mark.parametrize(
    "tp,dtype,enabled", [(2, torch.bfloat16, True), (1, torch.float32, True), (1, torch.bfloat16, False)]
)
def test_unsupported_or_disabled_packing_preserves_fallback(tp, dtype, enabled):
    layer = make_engram(tp=tp, dtype=dtype)
    layer.use_packed_decode_projection = enabled
    layer.pack_decode_weights()
    assert layer._decode_kv_weight is None
    assert layer._project_decode_kv(torch.zeros(6, 16, dtype=dtype)) is None


@pytest.mark.parametrize("case", ["empty", "dtype", "strided", "disabled"])
def test_runtime_input_guards(case):
    layer = make_engram()
    layer.pack_decode_weights()
    x = torch.zeros(6, 16, dtype=torch.bfloat16)
    if case == "empty":
        x = x[:0]
    elif case == "dtype":
        x = x.float()
    elif case == "strided":
        x = torch.zeros(6, 32, dtype=torch.bfloat16)[:, ::2]
    else:
        layer.use_packed_decode_projection = False
    assert layer._project_decode_kv(x) is None


@pytest.mark.parametrize("reload_bias", [False, True])
def test_weight_reload_invalidates_pack_and_repacking_uses_new_values(reload_bias):
    layer = make_engram()
    layer.pack_decode_weights()
    layer._decode_pack_constants = object()
    projection = layer.key_projs[0]
    with torch.no_grad():
        if reload_bias:
            layer._load_bias(projection.bias, torch.full_like(projection.bias, 7))
        else:
            layer._load_projection(projection.weight, torch.zeros_like(projection.weight))
    assert layer._decode_kv_weight is None
    assert layer._decode_kv_bias is None
    assert layer._decode_pack_constants is None
    layer.pack_decode_weights()
    x = torch.ones(6, 16, dtype=torch.bfloat16)
    torch.testing.assert_close(layer._project_decode_kv(x)[0], projection(x), rtol=0, atol=0)


@pytest.fixture
def shared_embedding(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    buffers: dict[tuple, torch.Tensor] = {}

    class SharedBuffer:
        def __init__(self, shape, dtype, *args, read_only=False):
            key = (tuple(shape), dtype)
            self.tensor = buffers.setdefault(key, torch.empty(shape, dtype=dtype, device="cpu"))
            self.shm = SimpleNamespace(name="test-shared-table")
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(engram, "get_dp_group", lambda: group)
    monkeypatch.setattr(engram, "in_the_same_node_as", lambda _: [True, True])
    monkeypatch.setattr(engram, "SharedUvaBuffer", SharedBuffer)
    monkeypatch.setattr(engram, "ReadOnlySharedUvaBuffer", SharedBuffer)
    monkeypatch.setattr(engram, "PageableEngramBuffer", SharedBuffer)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    original = engram.FlashEmbedding._allocate_storage

    def allocate(self, shape, dtype, leaf):
        if not shape[0]:
            return torch.empty(shape, dtype=dtype, device="cpu")
        return original(self, shape, dtype, leaf)

    monkeypatch.setattr(engram.FlashEmbedding, "_allocate_storage", allocate)

    def gather(output, error, group):
        output[:] = [error, None]

    monkeypatch.setattr(engram.dist, "all_gather_object", gather)
    return group


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("fp8", [False, True])
def test_shared_table_preserves_shards_and_lookup_without_dp_collectives(shared_embedding, monkeypatch, tp_rank, fp8):
    group = shared_embedding
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: tp_rank)
    weight = (torch.arange(36).reshape(18, 2).float() / 8).to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
    scales = torch.arange(1, 19).bfloat16() / 4
    leader = engram.FlashEmbedding([3, 4, 5, 6], 2, None, True, True)
    leader.load_weight("weight", weight)
    if fp8:
        leader.load_weight("weight_scale_inv", scales)
    group.rank_in_group = 1
    follower = engram.FlashEmbedding([3, 4, 5, 6], 2, None, True, True)
    # A peer must attach to the writer's values instead of overwriting them.
    follower.load_weight("weight", (weight.float() + 1).to(weight.dtype))
    if fp8:
        follower.load_weight("weight_scale_inv", scales + 1)
    assert leader.embedding.weight.data_ptr() == follower.embedding.weight.data_ptr()
    expected = weight[leader.vocab_start : leader.vocab_end]
    stored = expected.view(torch.uint8) if fp8 else expected
    torch.testing.assert_close(leader.embedding.weight, stored, atol=0, rtol=0)
    if fp8:
        torch.testing.assert_close(
            follower.embedding.weight_scale_inv,
            scales[leader.vocab_start : leader.vocab_end],
            atol=0,
            rtol=0,
        )

    def forbid_collective(*args, **kwargs):
        pytest.fail("DP-shared lookup must not communicate across replicas")

    monkeypatch.setattr(engram.dist, "all_gather_object", forbid_collective)
    hashes = torch.tensor([[0, 3, 7, 12], [2, 6, 11, 17]])
    ids = hashes[:, leader.head_start : leader.head_end]
    expected_rows = weight.float()[ids]
    if fp8:
        expected_rows *= scales.float()[ids, None]
    torch.testing.assert_close(leader(hashes), expected_rows, atol=0, rtol=0)
    torch.testing.assert_close(follower(hashes), expected_rows, atol=0, rtol=0)


def test_shared_table_propagates_writer_load_failure(shared_embedding, monkeypatch):
    embedding = engram.FlashEmbedding([3, 4, 5, 6], 2, None, True, True)

    def fail(*args):
        raise ValueError("writer copy failed")

    monkeypatch.setattr(engram, "default_weight_loader", fail)
    with pytest.raises(RuntimeError, match="writer copy failed"):
        embedding.load_weight("weight", torch.zeros(18, 2, dtype=torch.bfloat16))


def test_shared_table_rejects_unsupported_topologies(shared_embedding, monkeypatch):
    with pytest.raises(ValueError, match="CPU offload"):
        engram.FlashEmbedding([3, 4], 2, None, False, True)
    shared_embedding.world_size = 1
    with pytest.raises(ValueError, match="DP > 1"):
        engram.FlashEmbedding([3, 4], 2, None, True, True)
    shared_embedding.world_size = 2
    monkeypatch.setattr(engram, "in_the_same_node_as", lambda _: [True, False])
    with pytest.raises(ValueError, match="same node"):
        engram.FlashEmbedding([3, 4], 2, None, True, True)


def test_shared_table_cleanup_keeps_alias_on_unregister_failure(shared_embedding, monkeypatch):
    embedding = engram.FlashEmbedding([3, 4], 2, None, True, True)
    embedding.load_weight("weight", torch.zeros(7, 2, dtype=torch.bfloat16))
    buffer = embedding._host_buffers["weight"]
    pointer = embedding.embedding.weight.data_ptr()

    def fail():
        raise RuntimeError("unregister failed")

    with monkeypatch.context() as patcher:
        patcher.setattr(buffer, "close", fail)
        with pytest.raises(RuntimeError, match="unregister failed"):
            embedding.close_host_offload()
    assert embedding.embedding.weight.data_ptr() == pointer
    assert embedding._host_buffers["weight"] is buffer
    embedding.close_host_offload()
    embedding.close_host_offload()
    assert buffer.closed
    assert embedding.embedding.weight.numel() == 0
    assert not embedding._host_buffers


def test_private_table_load_preserves_parameter_device(shared_embedding):
    embedding = engram.FlashEmbedding([3, 4], 2, None, False, False)
    weight = torch.arange(14).reshape(7, 2).bfloat16()
    with torch.device("meta"):
        embedding.load_weight("weight", weight)
    assert embedding.embedding.weight.device.type == "cpu"
    torch.testing.assert_close(embedding.embedding.weight, weight[:3], atol=0, rtol=0)


@pytest.mark.parametrize(
    "message, fallback",
    [
        ("aclrtHostRegisterV2 failed: rc=507899 size=12", True),
        ("aclrtHostRegisterV2 failed: rc=1 size=12", False),
        ("aclrtMallocHost failed: rc=507899 size=12", False),
    ],
)
def test_private_mapped_table_registration_fallback(shared_embedding, monkeypatch, message, fallback):
    def fail(*args, read_only=False):
        assert not read_only
        raise RuntimeError(message)

    monkeypatch.setattr(engram, "HostUvaBuffer", fail)
    original_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(engram.torch, "empty", cpu_empty)
    embedding = engram.FlashEmbedding([3, 4], 2, None, True, False, map_host_weight=True)
    weight = torch.arange(14).reshape(7, 2).bfloat16()
    if fallback:
        embedding.load_weight("weight", weight)
        assert not embedding.map_host_weight
        assert not embedding._host_buffers
        torch.testing.assert_close(embedding.embedding.weight, weight[:3], rtol=0, atol=0)
    else:
        with pytest.raises(RuntimeError, match="failed"):
            embedding.load_weight("weight", weight)
        assert embedding.map_host_weight


@pytest.mark.parametrize(
    "mapped,decode_uva,tp,dtype,expected",
    [
        (False, False, 2, torch.bfloat16, "pageable"),
        (True, False, 2, torch.bfloat16, "uva"),
        (False, True, 1, torch.bfloat16, "ro"),
        (False, True, 2, torch.bfloat16, "ro"),
        (False, True, 1, torch.int8, "ro"),
        (True, False, 2, torch.int8, "ro"),
        (False, True, 1, torch.float8_e4m3fn, "pageable"),
    ],
)
def test_shared_storage_follows_mapping_requirements(
    shared_embedding, monkeypatch, mapped, decode_uva, tp, dtype, expected
):
    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: tp)
    calls = []
    flags = []

    class Buffer:
        def __init__(self, shape, dtype, group):
            calls.append("pageable")
            self.tensor = torch.empty(shape, dtype=dtype)
            self.shm = SimpleNamespace(name="route-test")

    def device_pointer(host, out, flags):
        out._obj.value = host.value
        return 0

    def register_host(ptr, size, flag):
        flags.append(flag)
        return 0

    library = SimpleNamespace(
        aclrtHostRegisterV2=register_host,
        aclrtHostGetDevicePointer=device_pointer,
        aclrtHostUnregister=lambda *args: 0,
    )
    monkeypatch.setattr(npu, "_host_library", lambda: library)
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(npu.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(npu.dist, "broadcast_object_list", lambda *args, **kwargs: None)

    def mapped_buffer(shape, dtype, device, group, buffer_name, module, *, read_only=False):
        assert group is shared_embedding and device.type == "npu"
        assert buffer_name in ("_host_weight", "_host_scale") and module is embedding
        calls.append("ro" if read_only else "uva")
        # Use the real V4.1 allocation and ownership code with a CPU pointer table.
        buffer_cls = ReadOnlySharedUvaBuffer if read_only else SharedUvaBuffer
        return buffer_cls(shape, dtype, "cpu", group, buffer_name, module)

    monkeypatch.setattr(engram, "SharedUvaBuffer", mapped_buffer)
    monkeypatch.setattr(engram, "ReadOnlySharedUvaBuffer", lambda *args: mapped_buffer(*args, read_only=True))
    monkeypatch.setattr(engram, "PageableEngramBuffer", Buffer)
    embedding = engram.FlashEmbedding([3, 4], 2, None, True, True, map_host_weight=mapped, map_decode_bf16=decode_uva)
    embedding.load_weight("weight", torch.zeros(7, 2, dtype=dtype))
    if dtype == torch.int8:
        embedding.load_weight("scale", torch.ones(7, 1))
    expected_fields = 2 if dtype == torch.int8 else 1
    assert calls == [expected] * expected_fields
    assert embedding.has_decode_bf16_mapping == (expected == "ro" and dtype == torch.bfloat16)
    if expected != "pageable":
        assert flags == [npu.DeviceOperator.host_register_flags() | (0x8 if expected == "ro" else 0)] * expected_fields
        ptrs = embedding._host_buffers["weight"].ptrs
        assert dict(embedding.named_buffers())["_host_weight_ptrs"] is ptrs
        assert "_host_weight_ptrs" not in embedding.state_dict()
        if dtype == torch.int8:
            assert "_host_scale_ptrs" in dict(embedding.named_buffers())
        embedding.close_host_offload()
        assert "_host_weight_ptrs" not in dict(embedding.named_buffers())
        assert "_host_scale_ptrs" not in dict(embedding.named_buffers())
        assert not embedding.has_decode_bf16_mapping


def test_int8_storage_loads_group_scales_and_matches_cpu_lookup(monkeypatch):
    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 0)
    embedding = engram.FlashEmbedding([3, 4], 4, torch.int8, True)
    codes = torch.arange(-14, 14, dtype=torch.int8).view(7, 4)
    scales = torch.arange(1, 15).float().view(7, 2) / 8
    embedding.load_weight("weight", codes)
    embedding.load_weight("scale", scales)
    hashes = torch.tensor([[2, 4], [-1, 3], [1, 6]])
    expected = codes[torch.tensor([2, 0, 1])].float().view(3, 2, 2) * scales[torch.tensor([2, 0, 1]), :, None]
    expected[1] = 0
    torch.testing.assert_close(embedding.prefetch_rows(hashes), expected.view(3, 1, 4), rtol=0, atol=0)


def test_dummy_graph_inputs_clear_replayed_rows_without_reallocating():
    state = engram.FlashModelState.__new__(engram.FlashModelState)
    state.model = SimpleNamespace(token_lookback_depth=2)
    state.device = torch.device("cpu")
    state._decode_optimizations, state._graph_decode = False, True
    state._graph_hashes = torch.full((2, 8, 4), 17, dtype=torch.int32)
    state._graph_rows = (torch.full((8, 4, 3), 17.0), torch.full((8, 2, 3), 17.0))
    pointers = [x.data_ptr() for x in (state._graph_hashes, *state._graph_rows)]
    batch = SimpleNamespace(is_dummy=True, num_reqs=2, num_reqs_after_padding=2, num_tokens_after_padding=8)
    for count in (8, 3):
        state._graph_hashes.fill_(17)
        for row in state._graph_rows:
            row.fill_(17)
        batch.num_tokens_after_padding = count
        result = state.prepare_engram_inputs(batch, None)
        hashes, rows = result["prepared_engram"]
        assert hashes.shape == (2, count, 4) and torch.all(hashes == -1)
        assert all(row.shape[0] == count and not row.any() for row in rows)
        assert [x.data_ptr() for x in (hashes, *rows)] == pointers
        assert torch.all(state._graph_hashes[:, count:] == 17)
        assert all(torch.all(row[count:] == 17) for row in state._graph_rows)
    state._graph_decode = False
    result = state.prepare_engram_inputs(batch, None)
    assert result["lookback_token_ids"].tolist() == [[-1, -1], [-1, -1]]
    state.model.token_lookback_depth = 0
    assert state.prepare_engram_inputs(batch, None) == {}


@pytest.mark.parametrize(
    "dummy,tokens,mapping,starts,expected",
    [
        (False, 3, [1, 0], [0, 1, 3], True),
        (False, 12, [1, 0], [0, 6, 12], True),
        (True, 3, [1, 0], [0, 1, 3], False),
        (False, 0, [1, 0], [0, 0, 0], False),
        (False, 3, [1, 0, 0], [0, 1, 3], False),
        (False, 3, [[1, 0]], [0, 1, 3], False),
        (False, 8, [1, 0], [0, 1, 8], True),
        (False, 15, [1, 0], [0, 7, 15], True),
        (False, 16, [1, 0], [0, 8, 16], True),
        (False, 10, [1, 0], [0, 1, 10], False),
        (False, 3, [1, 0], [0, 3, 2], False),
    ],
)
def test_rope_hash_fusion_requires_matching_live_request_layout(dummy, tokens, mapping, starts, expected):
    state = engram.FlashModelState.__new__(engram.FlashModelState)
    state._decode_optimizations, state._graph_decode = True, True
    state._graph_hashes = torch.empty(2, 16, 4, dtype=torch.int32)
    state.model, state.rope_state = SimpleNamespace(token_lookback_depth=2), object()
    batch = SimpleNamespace(
        is_dummy=dummy,
        num_reqs=2,
        num_tokens_after_padding=tokens,
        idx_mapping=torch.tensor(mapping),
        query_start_loc_np=np.array(starts),
    )
    assert state._can_fuse_rope_hash(batch) == expected


@pytest.mark.parametrize("buffer_cls", [engram.ReadOnlyHostUvaBuffer, engram.ReadOnlySharedUvaBuffer])
def test_readonly_registration_is_private_to_hy4_instance(buffer_cls):
    register = Mock(return_value=17)
    unregister = Mock(return_value=0)
    library = SimpleNamespace(aclrtHostRegisterV2=register, aclrtHostUnregister=unregister)
    buffer = buffer_cls.__new__(buffer_cls)
    # The inherited constructor makes this same assignment. It must not
    # replace the callable used by other models sharing this library.
    buffer.lib = library
    flags = npu.DeviceOperator.host_register_flags()
    assert library.aclrtHostRegisterV2(1, 64, flags) == 17
    assert buffer.lib.aclrtHostRegisterV2(2, 64, flags) == 17
    assert library.aclrtHostRegisterV2(3, 64, flags) == 17
    assert [call.args[2] for call in register.call_args_list] == [flags, flags | 0x8, flags]
    assert library.aclrtHostRegisterV2 is register
    assert buffer.lib.aclrtHostUnregister(2) == 0
    unregister.assert_called_once_with(2)


@pytest.mark.parametrize(
    "tp,fusable,route,storage",
    [
        (1, True, "fused", "bf16"),
        (2, True, "layer", "bf16"),
        (1, False, "layer", "bf16"),
        (1, True, "layer", "int8"),
        (1, True, "layer", "mixed"),
    ],
)
def test_decode_lookup_uses_one_route_for_hash_storage_and_gather(monkeypatch, tp, fusable, route, storage):
    torch = MagicMock()
    fused = Mock(return_value=fusable)
    hash_kernel = Mock()
    monkeypatch.setattr(engram, "torch", torch)
    monkeypatch.setattr(engram, "try_gather_decode_engram_rows", fused)
    monkeypatch.setattr(engram, "fused_engram_hashes", hash_kernel)
    prepare = engram.FlashModelState.prepare_engram_inputs
    gather = engram.FlashModelState._prepare_engram_rows
    hashes = MagicMock(shape=(4, 48, 16))
    hashes.__iter__.return_value = range(4)
    rows = tuple(SimpleNamespace(shape=(48, 16 // tp, 96)) for _ in range(4))
    int8_storage = storage == "int8"
    embeddings = tuple(
        SimpleNamespace(
            has_decode_bf16_mapping=not (int8_storage or (storage == "mixed" and i % 2)),
            int8=int8_storage or (storage == "mixed" and bool(i % 2)),
            map_decode_bf16=True,
            _host_buffers={name: SimpleNamespace(ptrs=i) for name in ("weight", "scale")},
            tp_size=tp,
            head_start=0,
            head_end=16 // tp,
            vocab_start=0,
            vocab_end=100 + i,
            _host_weight_ptrs=i,
            fp8=False,
            embedding=SimpleNamespace(
                weight=SimpleNamespace(
                    device=SimpleNamespace(type="cpu"), dtype=torch.bfloat16 if storage == "bf16" else torch.int8
                )
            ),
            prefetch_rows=Mock(),
        )
        for i in range(4)
    )
    state = SimpleNamespace(
        model=SimpleNamespace(token_lookback_depth=2),
        _graph_decode=True,
        _decode_optimizations=True,
        _engram_embeddings=embeddings,
        _flash_model=Mock(),
        _graph_hashes=hashes,
        prepare_engram_dummy_inputs=lambda *_: {"prepared_engram": (hashes, rows)},
    )
    state._prepare_engram_rows = gather.__get__(state)
    batch = Mock(is_dummy=False)
    prepare(cast(Any, state), batch, Mock(), rope_state=object())
    assert hash_kernel.call_args.kwargs["packed_output"] is None
    if tp == 1 and storage == "bf16":
        fused.assert_called_once_with(hashes, (0, 1, 2, 3), (100, 101, 102, 103), rows)
    else:
        fused.assert_not_called()
    for i, embedding in enumerate(embeddings):
        if route == "layer":
            embedding.prefetch_rows.assert_called_once_with(i, out=rows[i])
        else:
            embedding.prefetch_rows.assert_not_called()


@pytest.mark.parametrize("precise", [False, True])
@pytest.mark.parametrize("mask", [None, [], [True] * 4, [False] * 4, [True, False, True, False]])
def test_fields_match_original_and_groups_remain_independent(precise, mask):
    n = 0 if mask == [] else 4
    common = SimpleNamespace(
        num_reqs=n,
        query_start_loc_cpu=torch.arange(n + 1, dtype=torch.int32) * 6,
        seq_lens_cpu=torch.arange(n, dtype=torch.int32) + 131072,
        is_prefilling=None if mask is None else torch.tensor(mask, dtype=torch.bool),
    )
    prefill = () if mask is None else tuple(mask)
    builder = attention_backend.FlashMetadataBuilder(
        None, ["attn"], SimpleNamespace(speculative_config=object() if precise else None), torch.device("cpu")
    )
    with attention_backend.flash_metadata_batch():
        groups = []
        for i in range(7):
            source = SimpleNamespace(
                **vars(common), block_table_tensor=torch.tensor([i]), slot_mapping=torch.tensor([i + 1])
            )
            group = builder.build(0, source)
            assert group.block_table is source.block_table_tensor
            assert group.slot_mapping is source.slot_mapping
            assert group.query_start_loc == tuple(common.query_start_loc_cpu.tolist())
            assert group.seq_lens == tuple(common.seq_lens_cpu.tolist())
            assert group.precise_decode_reqs == (tuple(not x for x in prefill) if precise else ())
            assert group.prefill_reqs == prefill
            groups.append(group)
        assert len({id(group) for group in groups}) == 7
        for group in groups[1:]:
            assert group.query_start_loc is groups[0].query_start_loc
            assert group.seq_lens is groups[0].seq_lens
            assert group.precise_decode_reqs is groups[0].precise_decode_reqs
            assert group.prefill_reqs is groups[0].prefill_reqs
        assert [group.block_table.item() for group in groups] == list(range(7))
        assert [group.slot_mapping.item() for group in groups] == list(range(1, 8))
    assert attention_backend._metadata_batch_fields.get() is None
    # Reused request buffers must acquire fresh fields in the next batch.
    common.seq_lens_cpu.add_(1)
    with attention_backend.flash_metadata_batch():
        source = SimpleNamespace(**vars(common), block_table_tensor=torch.tensor([0]), slot_mapping=torch.tensor([1]))
        assert builder.build(0, source).seq_lens == tuple(common.seq_lens_cpu.tolist())


def test_distinct_sources_and_request_counts_do_not_alias():
    a = SimpleNamespace(
        num_reqs=2,
        query_start_loc_cpu=torch.tensor([0, 6, 12]),
        seq_lens_cpu=torch.tensor([10, 20]),
        is_prefilling=None,
    )
    b = SimpleNamespace(**vars(a))
    b.seq_lens_cpu = torch.tensor([30, 40])
    with attention_backend.flash_metadata_batch():
        assert attention_backend.flash_request_fields(a, True)[1] == (10, 20)
        assert attention_backend.flash_request_fields(b, True)[1] == (30, 40)
        b.num_reqs = 1
        assert attention_backend.flash_request_fields(b, True)[1] == (30,)


def test_nested_and_failed_scopes_reset():
    with attention_backend.flash_metadata_batch():
        outer = attention_backend._metadata_batch_fields.get()
        with pytest.raises(RuntimeError), attention_backend.flash_metadata_batch():
            assert attention_backend._metadata_batch_fields.get() is not outer
            raise RuntimeError("metadata failure")
        assert attention_backend._metadata_batch_fields.get() is outer
    assert attention_backend._metadata_batch_fields.get() is None


def test_partial_prefill_fallback_keeps_sorted_history_and_causal_tail():
    layer = SimpleNamespace(indexer=SimpleNamespace(ratio=4, budget=511))
    positions = torch.tensor([2, 8, 32767])
    keys = torch.zeros(8192, 128)
    keys[:, 0] = torch.arange(len(keys))
    query = torch.ones(3, 16, 128)
    weights = torch.ones(3, 16)
    actual, _ = attention_backend._select_sparse_prefill_fallback(
        layer, query, weights, keys, None, None, len(keys), positions, 2, use_cann_sparse=True, can_store_bf16=False
    )
    expected = torch.full((3, 2048), -1, dtype=torch.int64)
    for row, position in enumerate(positions.tolist()):
        cutoff = position // 4
        history = torch.arange(max(0, cutoff - 511) * 4, cutoff * 4)
        expected[row, : len(history)] = history
        expected[row, 2044 : 2045 + position % 4] = torch.arange(cutoff * 4, position + 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "decode_pool, dtype, mapped",
    [
        (True, torch.bfloat16, False),
        (True, torch.float32, True),
        (False, torch.bfloat16, False),
        (False, torch.float32, True),
    ],
)
def test_encode_keys_fallback_preserves_pooling_dtype_and_rotation(monkeypatch, decode_pool, dtype, mapped):
    layer = _decode_rope_layer(monkeypatch)
    monkeypatch.setattr(attention, "is_decode_batch", lambda meta: decode_pool)
    monkeypatch.setattr(attention, "supports_decode_keypool", lambda *args: False)
    monkeypatch.setattr(attention, "HAS_TRITON", True)
    keypool_enabled = Mock(return_value=False)
    monkeypatch.setattr(attention, "keypool_enabled", keypool_enabled)
    monkeypatch.setattr(attention, "pool_complete_groups", lambda *args, **kwargs: pytest.fail("KP is unavailable"))
    layer.use_eager_fp8_encoding = True
    layer.key_projection = nn.Linear(128, 256, bias=False)
    layer.key_norm = nn.RMSNorm(128, eps=1e-6)
    layer.eps = 1e-6
    generator = torch.Generator().manual_seed(7)
    groups = 5 if decode_pool else 128
    raw = torch.randn(groups * layer.ratio, 128, generator=generator).to(dtype)
    projection = torch.randn(256, 128, generator=generator) * 0.05
    layer.key_projection.weight.data.copy_(projection)
    layer.intra_group_ape = torch.randn(4, 128, generator=generator)
    layer.key_norm.weight.data.copy_(torch.randn(128, generator=generator))
    positions = torch.arange(len(raw))
    group_map = torch.arange(groups) if mapped else None
    trace = []
    pooled_keys = attention.pool_norm_ops.pooled_keys

    def pool(value, *args):
        trace.append("pool")
        assert value.dtype == (dtype if decode_pool else torch.float32)
        return pooled_keys(value, *args)

    def rotate(value, selected_positions, **kwargs):
        trace.append("rotate")
        assert kwargs["normalization"] is None
        assert kwargs["group_map"] is group_map
        torch.testing.assert_close(selected_positions, positions if mapped else positions[::4])
        return value + 1

    def encode(value, **kwargs):
        trace.append("encode")
        return value

    monkeypatch.setattr(attention.pool_norm_ops, "pooled_keys", pool)
    monkeypatch.setattr(layer, "rotate", rotate)
    monkeypatch.setattr(layer, "_encode_fp8", encode)
    actual = layer.encode_keys(raw, positions, eager_prefill=not decode_pool, group_map=group_map)
    value_weight, gate_weight = projection.chunk(2, dim=0)
    grouped = raw.float().reshape(groups, layer.ratio, 128)
    values = grouped @ value_weight.T
    gates = grouped @ gate_weight.T + layer.intra_group_ape
    pooled = (values * gates.softmax(dim=1)).sum(dim=1)
    expected = pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + layer.eps) * layer.key_norm.weight
    expected = expected.to(torch.bfloat16 if mapped and not decode_pool else dtype) + 1
    torch.testing.assert_close(actual, expected)
    assert trace == ["pool", "rotate", "encode"]
    assert keypool_enabled.call_count == (0 if decode_pool else 1)


def _decode_rope_layer(monkeypatch):
    monkeypatch.setattr(attention, "get_flash_attention_metadata", lambda name: None)
    monkeypatch.setattr(attention, "is_decode_batch", lambda meta: True)
    layer = attention.FlashIndexPool.__new__(attention.FlashIndexPool)
    torch.nn.Module.__init__(layer)
    layer.metadata_layer_name = "test"
    layer.theta, layer.rope_dim, layer.ratio = 10000.0, 64, 4
    layer.interleaved, layer.sections = False, None
    layer._decode_inverse_frequency = None
    return layer


def test_indexpool_decode_factors_reuse_only_matching_selection(monkeypatch):
    layer = _decode_rope_layer(monkeypatch)
    x = torch.randn(6, 128)
    shared: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
    positions = torch.arange(6)
    for label, offset in (("query", 0), ("query", 0), (("tail", 0, 1), 1)):
        expected = layer.rotate(x, positions + offset)
        actual = layer.rotate(x, positions + offset, decode_factor_cache=({"indexer_factors": shared}, label))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(shared) == 2


def test_fused_decode_keypool_reuses_rope_factors_across_layers(monkeypatch):
    monkeypatch.setattr(attention, "supports_decode_keypool", lambda *args: True)
    monkeypatch.setattr(attention.FlashIndexPool, "_encode_fp8", lambda self, value, **kwargs: value)

    raw = torch.zeros(8, 128, dtype=torch.bfloat16)
    positions = torch.arange(8)
    evaluated = []
    position_factors = attention.FlashIndexPool._position_factors

    def count_factors(layer, *args):
        evaluated.append(layer)
        return position_factors(layer, *args)

    monkeypatch.setattr(attention.FlashIndexPool, "_position_factors", count_factors)

    def pool(_raw, _wk, _gate, _ape, *, rope, **_kwargs):
        return torch.cat(rope, dim=-1)

    monkeypatch.setattr(attention, "pool_complete_groups", pool)

    def make_layer():
        layer = _decode_rope_layer(monkeypatch)
        layer.key_projection = torch.nn.Linear(128, 256, bias=False)
        layer.intra_group_ape = torch.zeros(4, 128)
        layer.key_norm = torch.nn.RMSNorm(128)
        layer.eps = 1e-6
        return layer

    first, second = make_layer(), make_layer()
    cache: dict[str, dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]]] = {"indexer_factors": {}}
    selection = (cache, ("tail", 0, 1))
    expected = torch.cat(position_factors(first, positions[::4], False, True), dim=-1)
    for layer in (first, second):
        torch.testing.assert_close(layer.encode_keys(raw, positions, decode_factor_cache=selection), expected)
    assert evaluated == [first]

    other = (cache, ("tail", 1, 2))
    other_positions = positions + 4
    expected_other = torch.cat(position_factors(second, other_positions[::4], False, True), dim=-1)
    torch.testing.assert_close(second.encode_keys(raw, other_positions, decode_factor_cache=other), expected_other)
    assert evaluated == [first, second]


def test_quant_swa_does_not_absorb_query_twice():
    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    torch.nn.Module.__init__(layer)
    layer._hy4_quant_prolog = {}
    layer.latent_dim = 512
    layer._decode_key_projection = torch.empty(2, 192, 512)
    layer._decode_value_projection = torch.empty(2, 512, 256)
    latent, rotary = torch.randn(3, 2, 512), torch.randn(3, 2, 64)
    query, value = layer._absorb_query(latent, rotary)
    assert torch.equal(query, torch.cat((latent, rotary), dim=-1))
    assert value is layer._decode_value_projection


def _make_a2_runtime_config(*, dtype=torch.bfloat16, quantization=None, cache_dtype="auto", quant_config_dict=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            enforce_eager=True,
            dtype=dtype,
            quantization=quantization,
            model_arch_config=SimpleNamespace(quantization_config=quant_config_dict),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_sequence_parallel_moe=False,
            enable_eplb=False,
            enable_dbo=False,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        quant_config=None,
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        engram_config=SimpleNamespace(
            cpu_offload=True, disk_offload=False, dp_shared_memory=False, embedding_across_dp=False
        ),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
    )


@pytest.mark.parametrize("activation_strategy", ["token", "tensor"])
def test_a2_w8a8_checkpoint_requires_dynamic_per_token_activations(activation_strategy):
    from vllm_ascend.device.device_config import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    common = {"type": "int", "num_bits": 8, "symmetric": True}
    group = {
        "weights": dict(common, strategy="channel", dynamic=False),
        "input_activations": dict(common, strategy=activation_strategy, dynamic=True),
    }
    quant_cfg = {"format": "int-quantized", "config_groups": {"group_0": group}}
    cfg = _make_a2_runtime_config(
        dtype=torch.bfloat16,
        quantization="compressed-tensors",
        cache_dtype="auto",
        quant_config_dict=quant_cfg,
    )
    a2_profile = get_hardware_profile(AscendDeviceType.A2)
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    with (
        patch(
            "vllm_ascend.models.hy_v4_flash.model.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)
        ),
        patch("vllm_ascend.models.hy_v4_flash.model.get_current_hardware_profile", return_value=a2_profile),
    ):
        if activation_strategy == "token":
            validate_runtime(cfg)
        else:
            with pytest.raises(ValueError, match="dynamic token activations"):
                validate_runtime(cfg)
    if activation_strategy == "token":
        with (
            patch(
                "vllm_ascend.models.hy_v4_flash.model.get_ascend_config",
                return_value=SimpleNamespace(enable_fused_mc2=0),
            ),
            patch("vllm_ascend.models.hy_v4_flash.model.get_current_hardware_profile", return_value=a5_profile),
            pytest.raises(ValueError, match="BF16 compute"),
        ):
            validate_runtime(cfg)


def test_a2_fp16_runtime_validation_and_cache_dtype():
    from vllm_ascend.device.device_config import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    a2_profile = get_hardware_profile(AscendDeviceType.A2)
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    with (
        patch(
            "vllm_ascend.models.hy_v4_flash.model.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)
        ),
        patch("vllm_ascend.models.hy_v4_flash.model.get_current_hardware_profile", return_value=a2_profile),
    ):
        validate_runtime(_make_a2_runtime_config(dtype=torch.float16, cache_dtype="auto"))
        validate_runtime(_make_a2_runtime_config(dtype=torch.float16, cache_dtype="float16"))
        with pytest.raises(ValueError, match="FP16 KV cache"):
            validate_runtime(_make_a2_runtime_config(dtype=torch.float16, cache_dtype="bfloat16"))
        with pytest.raises(ValueError, match="unquantized weights"):
            validate_runtime(_make_a2_runtime_config(dtype=torch.float16, quantization="fp8", cache_dtype="float16"))
        with pytest.raises(ValueError, match="BF16 or FP8 KV cache"):
            validate_runtime(_make_a2_runtime_config(dtype=torch.bfloat16, cache_dtype="float16"))
    with (
        patch(
            "vllm_ascend.models.hy_v4_flash.model.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)
        ),
        patch("vllm_ascend.models.hy_v4_flash.model.get_current_hardware_profile", return_value=a5_profile),
        pytest.raises(ValueError, match="BF16 compute"),
    ):
        validate_runtime(_make_a2_runtime_config(dtype=torch.float16, cache_dtype="float16"))


def test_absorbed_w8a8_kv_b_weights_matches_scaled_local_projection():
    from vllm_ascend.models.hy_v4_flash import attention_utils

    checkpoint = torch.arange(-9, 9, dtype=torch.int8).reshape(6, 3)
    scales = torch.tensor([0.125, 0.25, 0.5, 1.0, 2.0, 4.0])
    mixin = attention_utils.HY4MLACacheMixin()
    mixin.kv_b_proj = cast(Any, SimpleNamespace(weight=checkpoint.T.contiguous(), weight_scale_fp32=scales))
    mixin.local_heads = 2
    mixin.latent_dim = 3
    mixin.nope_dim = 1
    mixin.v_dim = 2
    with patch.object(attention_utils.torch_npu, "get_npu_format", return_value=attention_utils.ACL_FORMAT_ND):
        wk, wv = mixin._kv_b_weights()
    expected = (checkpoint.float() * scales[:, None]).reshape(2, 3, 3).bfloat16()
    torch.testing.assert_close(wk, expected[:, :1])
    torch.testing.assert_close(wv, expected[:, 1:])


def test_missing_w8a8_projection_scale_rejected_at_end_of_weight_stream():
    from vllm_ascend.models.hy_v4_flash.model import AscendFlashModel

    model = AscendFlashModel.__new__(AscendFlashModel)
    nn.Module.__init__(model)
    model.local_engram_layer_ids = []
    model.w8a8 = True
    model.proj = nn.Module()
    model.proj.weight = nn.Parameter(torch.zeros(3, 2, dtype=torch.int8), requires_grad=False)
    model.loaded_parts = {"proj.weight": {None}}
    with pytest.raises(ValueError, match=r"proj\.weight_scale"):
        model.verify_loaded_parts()
    model.loaded_parts["proj.weight_scale"] = {None}
    model.verify_loaded_parts()


def test_symmetric_w8a8_checkpoint_initializes_dense_and_expert_zero_points():
    from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashModel

    from vllm_ascend.models.hy_v4_flash.model import AscendFlashModel

    model = AscendFlashModel.__new__(AscendFlashModel)
    nn.Module.__init__(model)
    model.w8a8 = True
    model.proj = nn.Module()
    stems = ("weight", "w13_weight", "w2_weight")
    for stem in stems:
        model.proj.register_parameter(stem + "_offset", nn.Parameter(torch.full((2,), 5.0), requires_grad=False))
    scales = {"proj." + stem + "_scale" for stem in stems}
    with patch.object(HYV4FlashModel, "load_weights", return_value=scales.copy()):
        loaded = model.load_weights(iter(()))
    assert loaded == scales | {"proj." + stem + "_offset" for stem in stems}
    for param in model.proj.parameters():
        torch.testing.assert_close(param, torch.zeros_like(param))


def test_a2_indexpool_fp8_matches_reference_e4m3_after_hadamard():
    from vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8 import indexpool_fp8

    generator = torch.Generator().manual_seed(9)
    values = torch.randn((32, 128), generator=generator).bfloat16()
    values[0].zero_()
    values[1] *= 1e-7
    torch.testing.assert_close(attention._a2_indexpool_fp8(values), indexpool_fp8(values), rtol=0, atol=0)


def test_fp16_packed_cache_roundtrips_kv_and_bf16_index_rows():
    from vllm_ascend.ops.triton.hy_v4_flash.write_c8_rows import write_packed_cache_rows

    layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
    nn.Module.__init__(layer)
    layer.use_fp8_cache = False
    layer.kv_storage_width = 4
    layer.token_storage_width = 4 + 128 + 12
    layer.cache_width = layer.token_storage_width

    cache = torch.zeros((4, layer.cache_width), dtype=torch.float16)
    slots = torch.tensor([1, 3], dtype=torch.int64)
    kv = torch.tensor([[1.0, -2.5, 3.25, 0.5], [0.25, 4.0, -1.0, 2.0]], dtype=torch.float16)
    keys = torch.randn((2, 128), dtype=torch.bfloat16)
    positions = torch.tensor([7, 19], dtype=torch.int64)
    write_packed_cache_rows(cache, slots, kv, keys, positions)

    block_table = torch.tensor([0, 1], dtype=torch.int32)
    read_keys, read_pos = layer._read_index_rows(cache, block_table, 2, torch.tensor([1, 3]), 1)
    torch.testing.assert_close(read_keys, keys, rtol=0, atol=0)
    assert read_pos.tolist() == [7, 19]


def test_preserve_expert_clamp_disables_fused_activation_for_w8a8_dynamic():
    from vllm_ascend.models.hy_v4_flash.moe import _use_clamped_experts
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

    with patch.object(AscendW8A8DynamicFusedMoEMethod, "__init__", return_value=None):
        routed = SimpleNamespace(quant_method=SimpleNamespace(quant_method=AscendW8A8DynamicFusedMoEMethod()))
        mlp = SimpleNamespace(experts=SimpleNamespace(routed_experts=routed))
        preserve_expert_clamp(mlp)
        native_routed = SimpleNamespace(quant_method=SimpleNamespace(quant_method=AscendW8A8DynamicFusedMoEMethod()))
        _use_clamped_experts(native_routed)
    for scheme in (routed.quant_method.quant_method, native_routed.quant_method.quant_method):
        assert isinstance(scheme, AscendW8A8DynamicFusedMoEMethod)
        assert scheme.fused_activations == frozenset()
    scheme = routed.quant_method.quant_method

    values = torch.tensor([[20.0, -20.0, 30.0, -30.0]], dtype=torch.bfloat16)
    inputs = SimpleNamespace(
        activation=MoEActivation.SILU,
        swiglu_limit=10.0,
        quant=SimpleNamespace(is_quant=True),
        lora_context=None,
    )

    def silu(value):
        gate, up = value.chunk(2, -1)
        return torch.nn.functional.silu(gate) * up

    expected = silu(torch.tensor([[10.0, -20.0, 10.0, -10.0]], dtype=torch.bfloat16))
    with (
        patch.object(scheme, "apply_gmm1", return_value=values),
        patch("torch_npu.npu_swiglu", side_effect=silu, create=True),
        patch.object(scheme, "apply_act_quant", side_effect=lambda _, x: (x, None)),
        patch.object(scheme, "apply_gmm2", side_effect=lambda _, x, scale: x),
    ):
        actual, _ = apply_moe_mlp(inputs, scheme)
    torch.testing.assert_close(actual, expected)


def test_flash_prefill_hash_clamps_lookback_and_token_indices():
    import inspect

    from vllm_ascend.ops.triton.hy_v4_flash import engram_hash

    src = inspect.getsource(engram_hash._flash_hash_and_store)
    assert "safe_history_index = tl.minimum(tl.maximum(history_index, 0), MAX_NGRAM - 2)" in src
    assert "safe_index = tl.minimum(tl.maximum(index, 0), max_token)" in src
    assert "safe_ids = tl.minimum(tl.maximum(ids, 0), max_vocab)" in src
    assert "if shift == 0:" in src
    by_req_src = inspect.getsource(engram_hash._flash_prefill_hash_by_request)
    assert "tl.minimum(req + 1, num_reqs)" in by_req_src


def test_native_validate_runtime_accepts_a2_fp16_and_w8a8():
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models.hy_v4_flash import native_model

    a2_profile = get_hardware_profile(AscendDeviceType.A2)
    a5_profile = get_hardware_profile(AscendDeviceType.A5)
    hf_text = SimpleNamespace(
        validate_flash_config=lambda: None,
        enable_ihc=True,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        swa_qk_rope_head_dim=64,
        learnable_sink=True,
        gated_mla=True,
        gating_type="elementwise",
        num_attention_heads=64,
        swa_num_attention_heads=64,
    )
    w8a8_ckpt = {
        "format": "int-quantized",
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {
                "weights": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "channel",
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "token",
                    "dynamic": True,
                },
            }
        },
    }

    def _make_cfg(*, dtype, cache_dtype, quantization, checkpoint=None):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=hf_text,
                enforce_eager=True,
                dtype=dtype,
                quantization=quantization,
                model_arch_config=SimpleNamespace(quantization_config=checkpoint),
            ),
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                enable_eplb=False,
                enable_dbo=False,
                tensor_parallel_size=4,
            ),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
            speculative_config=None,
            kv_transfer_config=None,
            lora_config=None,
            quant_config=None,
        )

    fp16_cfg = _make_cfg(dtype=torch.float16, cache_dtype="float16", quantization=None)
    w8a8_cfg = _make_cfg(
        dtype=torch.bfloat16, cache_dtype="auto", quantization="compressed-tensors", checkpoint=w8a8_ckpt
    )
    ascend_cfg = SimpleNamespace(enable_fused_mc2=0, megamoe_shared_expert_fusion=False)
    with (
        patch.object(native_model, "get_ascend_config", return_value=ascend_cfg),
        patch.object(native_model, "get_current_hardware_profile", return_value=a2_profile),
    ):
        native_model.validate_runtime(fp16_cfg)
        native_model.validate_runtime(w8a8_cfg)
    with (
        patch.object(native_model, "get_ascend_config", return_value=ascend_cfg),
        patch.object(native_model, "get_current_hardware_profile", return_value=a5_profile),
    ):
        for cfg in (fp16_cfg, w8a8_cfg):
            with pytest.raises(ValueError):
                native_model.validate_runtime(cfg)

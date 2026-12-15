# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402


import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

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
from vllm_ascend.models.hy_v4_flash import attention, attention_backend
from vllm_ascend.models.hy_v4_flash.config import PACKED_CACHE_FORMAT, PackedSlidingWindowSpec
from vllm_ascend.models.hy_v4_flash.engram import FlashNgramHashState, hash_ngrams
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
        for feature in ("speculative_config", "kv_transfer_config"):
            with (
                self.subTest(feature=feature),
                patch.object(config, feature, SimpleNamespace(kv_connector="Other")),
                self.assertRaises(ValueError),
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


def test_pd_sliding_decode_defaults_to_cann_and_masks_inactive_queries(monkeypatch):
    queries, heads, window = 6, 64, 512
    seq_lens = torch.tensor([0, 3, 2000])
    live = torch.tensor([[False] * queries, [True] * queries, [True] * 4 + [False] * 2])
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
    monkeypatch.setattr(attention_backend, "get_forward_context", lambda: SimpleNamespace(additional_kwargs={}))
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
    layer.share_swa_c8_reads = False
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

    assert len(calls) == 1
    torch.testing.assert_close(layer.topk_snapshot, calls[0])
    assert torch.count_nonzero(out[~live.flatten()]) == 0
    assert torch.all(out[live.flatten()] == 512)
    assert torch.all(calls[0][:queries] == -1)
    torch.testing.assert_close(calls[0][2 * queries - 1, :3], torch.tensor([0, 1, 2]))
    assert torch.all(calls[0][2 * queries - 1, 3:] == -1)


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


@pytest.mark.parametrize("batch", [1, 3, 7, 8, 9, 16, 17, 31, 32, 64, 128])
def test_compact_decode_tiles_keep_request_page_tables_and_output_order(monkeypatch, batch):
    queries, width, block_size = 6, 4, 4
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


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 32, 64, 128])
@pytest.mark.parametrize("quantized,ratio,budget", [(False, 4, 511), (True, 4, 511), (True, 8, 255)])
def test_sparse_verification_preserves_indexpool_accuracy_boundary(monkeypatch, batch, quantized, ratio, budget):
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
    single_requests = []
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

    def select_one(q, weights, pool, visible, state, *, fuse_postprocess):
        single_requests.append(pool.item())
        assert q.shape == (queries, 1)
        assert q[0, 0] == pool[0] * queries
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
        decode_index_pages=object(),
        decode_index_scales=page_scales,
        ops=attention_backend.triton_ops,
    )

    def update_pool(layer, cache, page_table, block_size, seq_lens, num_queries, position_ndim):
        assert (block_size, num_queries, position_ndim) == (64, queries, 2)
        assert torch.equal(seq_lens, meta.decode_seq_lens[page_table.flatten()])
        update_tiles.append(page_table.shape[0])
        updated_requests.extend(page_table.flatten().tolist())

    def update_one(layer, cache, page_table, block_size, seq_len, num_queries, position_ndim):
        assert (block_size, num_queries, position_ndim) == (64, queries, 2)
        request = page_table.item()
        assert seq_len == meta.decode_seq_lens[request]
        updated_requests.append(request)

    monkeypatch.setattr(attention_backend, "get_forward_context", lambda: SimpleNamespace(additional_kwargs={}))
    monkeypatch.setattr(attention_backend, "_update_decode_pool_batched", update_pool)
    monkeypatch.setattr(attention_backend, "_update_decode_pool", update_one)
    monkeypatch.setattr(attention_backend, "_compact_c8_context", compact)
    monkeypatch.setattr(select_indexpool_ops, "select_pages", select)
    monkeypatch.setattr(attention_backend, "sparse_candidates", select_generic)
    monkeypatch.setattr(select_indexpool_ops, "prepare_paged_indexpool_selection", lambda *a, **kw: paged_state)
    monkeypatch.setattr(attention_backend, "_read_decode_pool", lambda layer, cache, table, *args: table)
    monkeypatch.setattr(attention_backend, "prepare_indexpool_selection", lambda *args: None)
    monkeypatch.setattr(attention_backend, "native_indexpool_select", select_one)
    monkeypatch.setattr(attention_backend, "_head_bmm", lambda context, weight: context)
    out = torch.empty_like(rows)
    query = torch.zeros(batch * queries, 1, 576)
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


@pytest.mark.parametrize("num_queries", [1, 6])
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

    def encode(raw, positions, *, full_graph):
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


@pytest.mark.parametrize("batch", [1, 3, 9, 17])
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

    def encode_keys(raw, positions, *, full_graph):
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
@pytest.mark.parametrize("model_type", ["hy_v4_flash", "hy_v4_flash_vl", "declared_layout_model"])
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
@pytest.mark.parametrize("retention", [0, None])
def test_packed_cache_model_hook_preserves_shared_placement(model_class, dtype, retention, monkeypatch):
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend
    from vllm.model_executor.models.interfaces import supports_kv_cache_grouping
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.worker import worker as worker_module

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
            prefix_cache_retention_interval=retention,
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
    assert config.prefix_cache_retention_interval is retention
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

    # Architecture names cannot establish budget eligibility: the backend
    # declaration, resolved layout and runner must all permit shared backing.
    runtime.model_config.hf_text_config.model_type = "declared_layout_model"
    worker = cast(
        worker_module.NPUWorker,
        SimpleNamespace(
            vllm_config=runtime,
            model_config=runtime.model_config,
            get_kv_cache_layer_configs=lambda: configs,
        ),
    )
    budget = 70 * 6 * full.page_size_bytes
    for shared_backing, sparse, compressed, layout, declared, expected in (
        (True, False, False, KVCacheLayout.LBHNC, True, budget),
        (False, False, False, KVCacheLayout.LBHNC, True, budget // 7),
        (True, True, False, KVCacheLayout.LBHNC, True, budget // 7),
        (True, False, True, KVCacheLayout.LBHNC, True, budget // 7),
        (True, False, False, KVCacheLayout.BLHNC, True, budget // 7),
        (True, False, False, KVCacheLayout.LBHNC, False, budget // 7),
    ):
        worker.model_runner = SimpleNamespace(
            supports_standardized_shared_kv_backing=shared_backing, use_sparse=sparse, use_compress=compressed
        )
        with (
            patch.object(runtime.cache_config, "get_resolved_kv_cache_layout", return_value=layout),
            patch.object(attention_backend.FlashAttentionBackend, "supports_unified_kv_cache", declared),
            patch.object(worker_module, "get_kv_cache_groups", return_value=groups),
        ):
            assert worker_module.NPUWorker._scale_kv_cache_memory_for_multi_group(worker, budget) == expected

    worker.model_runner = SimpleNamespace(
        supports_standardized_shared_kv_backing=True, use_sparse=False, use_compress=False
    )
    # One cache owner without the capability must prevent a whole-pool opt-in.
    with (
        patch.object(layers["layer.41"], "get_attn_backend", return_value=CacheOnlyAttentionBackend),
        patch.object(worker_module, "get_kv_cache_groups", return_value=groups),
    ):
        assert worker_module.NPUWorker._scale_kv_cache_memory_for_multi_group(worker, budget) == budget // 7
    runtime.parallel_config = SimpleNamespace(tensor_parallel_size=2, prefill_context_parallel_size=1)
    runtime.additional_config = {"enable_kvpp": True}
    with patch.object(worker_module, "get_kv_cache_groups", return_value=groups):
        assert worker_module.NPUWorker._scale_kv_cache_memory_for_multi_group(worker, budget) == budget // 7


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
    state.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=layers))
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
    producer.group_unique_specs = [[spec]]
    producer.group_block_size = [64]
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
        pytest.param(
            True,
            True,
            marks=pytest.mark.xfail(
                raises=AssertionError,
                strict=True,
                reason="DFly CPU length sync is disabled; eager verification can retain optimistic causal lengths",
            ),
        ),
    ],
)
def test_async_dfly_rejections_do_not_expose_future_kv(monkeypatch, decode_optimizations, uses_dfly):
    from vllm_ascend.models.hy_v4_flash.engram import FlashModelState
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    # Two six-token verification steps; the first rejects five draft tokens.
    state = FlashModelState.__new__(FlashModelState)
    state._decode_optimizations = decode_optimizations
    state._flash_model = SimpleNamespace(uses_dfly=uses_dfly)
    lengths = torch.zeros(1, dtype=torch.int32)
    runner = SimpleNamespace(
        speculator=object(),
        sync_spec_pp_cpu_counts=False,
        req_states=SimpleNamespace(req_id_to_index={"r": 0}, num_computed_tokens_cpu=torch.tensor([100])),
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
        runner.req_states.num_computed_tokens_cpu.add_(6)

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

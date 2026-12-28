# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import ihc
from vllm_ascend.models.hy_v4_flash import native_model as model


def test_ihc_tail_cpu_preserves_fallback():
    pre = object.__new__(ihc.FlashHCPreLayer)
    pre.fuse_decode_tail = True
    assert not pre._can_fuse_decode_tail(torch.empty(6, 4, 3072, dtype=torch.bfloat16))


@pytest.mark.parametrize("case", ["eligible", "prefill", "imprecise", "padding", "strided", "fp32"])
def test_ihc_tail_checks_live_batch_without_revalidating_owned_parameters(monkeypatch, case):
    class NpuTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("npu:0")

    pre = object.__new__(ihc.FlashHCPreLayer)
    pre.fuse_decode_tail, pre.sequence_parallel_input, pre.hc_mult = True, False, 4
    x = torch.empty(
        6, 4, 6144 if case == "strided" else 3072, dtype=torch.float32 if case == "fp32" else torch.bfloat16
    ).as_subclass(NpuTensor)
    if case == "strided":
        x = x[:, :, ::2]
    batch = SimpleNamespace(
        prefill_reqs=(case == "prefill",),
        precise_decode_reqs=(case != "imprecise",),
        query_start_loc=(0, 5 if case == "padding" else 6),
    )
    monkeypatch.setattr(ihc, "HAS_TRITON", True)
    monkeypatch.setattr(ihc, "is_950", lambda: True)
    monkeypatch.setattr(ihc, "get_flash_attention_metadata", lambda _: batch)
    assert pre._can_fuse_decode_tail(x) == (case == "eligible")


def test_ihc_decode_configuration_is_automatic(monkeypatch):
    wrapper = object.__new__(ihc.FlashHCLayer)
    wrapper.enable_ihc = True
    wrapper.hc_pre = SimpleNamespace()
    monkeypatch.setattr(ihc, "is_950", lambda: False)
    wrapper.configure_decode_post()
    assert wrapper.hc_pre.fuse_decode_tail is True


def test_ihc_rms_uses_global_query_boundaries_on_sequence_shards(monkeypatch):
    metadata = SimpleNamespace(query_start_loc=(0, 7, 11), precise_decode_reqs=(False, True))
    monkeypatch.setattr(ihc, "get_flash_attention_metadata", lambda layer_name=None: metadata)
    rows = torch.arange(16 * 33, dtype=torch.float32).view(16, 33) / 7
    eps = 1e-5
    means = [rows[:7].square().mean(-1, keepdim=True)]
    means.extend(row.square().mean(-1, keepdim=True) for row in rows[7:11].split(1))
    means.append(rows[11:].square().mean(-1, keepdim=True))
    expected = (torch.cat(means) + eps).rsqrt()
    shards = [ihc._inverse_rms(shard, eps, rank * 2) for rank, shard in enumerate(rows.split(2))]
    torch.testing.assert_close(torch.cat(shards), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "cores, eager, rows, tiles",
    [(32, True, 24, [16, 8]), (32, True, 71, [64, 4, 2, 1]), (28, True, 6, []), (32, False, 6, [])],
)
def test_ihc_mean_tiles_only_for_supported_eager_decode(monkeypatch, cores, eager, rows, tiles):
    class NpuTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("npu:0")

    batch = SimpleNamespace(
        query_start_loc=(0, rows),
        precise_decode_reqs=(True,),
        prefill_reqs=(False,),
        eager_prompt_tokens_cpu=(1,) if eager else None,
    )
    monkeypatch.setattr(ihc, "get_flash_attention_metadata", lambda _: batch)
    monkeypatch.setattr(ihc, "is_950", lambda: True)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=cores))
    x = torch.ones(rows, 12288).as_subclass(NpuTensor)
    with (
        patch.object(torch, "empty", return_value=torch.empty(rows, 1)),
        patch.object(torch, "mean", wraps=torch.mean) as mean,
    ):
        result = ihc._inverse_rms(x, 0.0)
    assert [call.args[0].shape[0] for call in mean.call_args_list] == tiles
    assert torch.equal(result, torch.ones(rows, 1))


class TestDecodeMean(TestCase):
    def test_precise_mean_preserves_unselected_rows_and_stream_dependencies(self):
        for contiguous, count, supplied in [(True, 6, True), (True, 192, False), (False, 6, True), (False, 192, True)]:
            with self.subTest(contiguous=contiguous, count=count, supplied=supplied):
                squares = torch.arange(200 * 64, dtype=torch.float32).reshape(200, 64)[:, ::2]
                if contiguous:
                    squares = squares.contiguous()
                rows = list(range(count - 2)) + [198, 199]
                means = torch.full((200, 1), -17.0) if supplied else None
                workers, main = tuple(Mock() for _ in range(3)), Mock()
                with (
                    patch.object(ihc.torch_npu.npu, "current_stream", return_value=main),
                    patch.object(ihc.torch_npu.npu, "stream", side_effect=lambda stream: nullcontext()),
                ):
                    result = ihc.precise_row_mean(squares, means, rows, workers)
                expected = torch.stack([squares[row].mean() for row in rows]).unsqueeze(-1)
                torch.testing.assert_close(result[rows], expected, rtol=0, atol=0)
                if supplied:
                    self.assertIs(result, means)
                    self.assertTrue(result[count - 2 : 198].eq(-17).all())
                active = () if contiguous else workers[:1] if count < 18 else workers
                for worker in active:
                    worker.wait_stream.assert_called_once_with(main)
                self.assertEqual(main.wait_stream.call_count, len(active))

    def test_mean_workers_are_reused_only_on_the_same_device(self):
        ihc.decode_mean_workers.cache_clear()
        try:
            with patch.object(ihc.torch_npu.npu, "Stream", side_effect=lambda **kw: object()) as stream:
                first = ihc.decode_mean_workers(0)
                self.assertIs(ihc.decode_mean_workers(0), first)
                other = ihc.decode_mean_workers(1)
                self.assertEqual(len(first), 3)
                self.assertEqual(len(other), 3)
                self.assertTrue(set(first).isdisjoint(other))
                self.assertEqual(stream.call_count, 6)
        finally:
            ihc.decode_mean_workers.cache_clear()


@pytest.mark.parametrize(
    "mode,tokens,prefill_reqs,lengths,expected",
    [
        ("off", 2048, [True], None, False),
        ("decode", 0, [False], [32], False),
        ("decode", 1, [False], [32], True),
        ("decode", 6, [True], [32], False),
        ("decode", 6, [True, False], None, False),
        ("prefill", 2047, [True], None, False),
        ("prefill", 2048, [True], None, True),
        ("prefill", 2048, [False], [32], False),
    ],
)
def test_mega_mhc_batch_dispatch(monkeypatch, mode, tokens, prefill_reqs, lengths, expected):
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.sequence_parallel = False
    layer._mega_mhc_params = object()
    layer._use_mega_mhc_decode = mode == "decode"
    layer._use_mega_mhc_prefill = mode == "prefill"
    layer.self_attn = SimpleNamespace(layer_name="layer")
    metadata = SimpleNamespace(prefill_reqs=prefill_reqs, decode_seq_lens=lengths)
    monkeypatch.setattr(model, "get_flash_attention_metadata", lambda name: metadata)
    hidden = torch.empty(tokens, 4, 3072, dtype=torch.bfloat16)
    assert layer._can_use_mega_mhc(hidden) is expected
    layer.sequence_parallel = True
    assert not layer._can_use_mega_mhc(hidden)


def test_mega_mhc_identity_buffer_is_shared_across_capture_layers():
    layer = SimpleNamespace(_use_mega_mhc=True)
    other_layer = SimpleNamespace(_use_mega_mhc=True)
    non_mega_layer = SimpleNamespace(_use_mega_mhc=False)
    instance = object.__new__(model.AscendHYV4FlashModel)
    torch.nn.Module.__init__(instance)
    instance.layers = [layer, other_layer, non_mega_layer]
    instance.device = torch.device("cpu")
    instance._init_mega_mhc_identity(128 * 6)
    assert layer._mega_mhc_identity is other_layer._mega_mhc_identity
    buffer = layer._mega_mhc_identity
    assert buffer.is_contiguous()
    torch.testing.assert_close(buffer, torch.eye(4).expand(128 * 6, 4, 4), rtol=0, atol=0)
    assert not hasattr(non_mega_layer, "_mega_mhc_identity")


def test_mega_mhc_post_gate_keeps_hy4_ihc_epsilon(monkeypatch):
    tokens, channels, width = 2, 4, 3
    hidden = torch.zeros(tokens, width)
    residual = torch.zeros(tokens, channels, width)
    raw_post_gate = torch.full((tokens, channels, 1), 0.5)
    eps = 1e-6
    identity = torch.eye(4, dtype=torch.float32).expand(tokens, -1, -1).contiguous()
    ops = ModuleType("cann_ops_transformer.ops")

    def mega_mhc(*args, **kwargs):
        assert kwargs["hc_pre_eps"] == eps
        assert kwargs["comb_res_mix"].data_ptr() == identity.data_ptr()
        assert kwargs["comb_res_mix"].shape == (tokens, 4, 4)
        return residual, raw_post_gate.clone(), None, None, hidden, None, None

    monkeypatch.setattr(ops, "mega_mhc", mega_mhc, raising=False)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer._mega_mhc_identity = identity
    pre = SimpleNamespace(layernorm_epsilon=1e-5, hc_eps=eps, magnitude=2.0)
    norm = SimpleNamespace(variance_epsilon=1e-5)

    result, gates, result_residual = layer._mega_mhc_boundary(
        hidden, residual, raw_post_gate.squeeze(-1), (), pre, norm
    )

    assert result is hidden
    assert result_residual is residual
    torch.testing.assert_close(gates, raw_post_gate.squeeze(-1) + eps, rtol=0, atol=0)

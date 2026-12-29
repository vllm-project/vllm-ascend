# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for Qwen4Exp MTP bridge and sampling."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def test_mtp_hidden_buffer_writes_only_live_rows_in_aot():
    from torch._dynamo.backends.common import aot_autograd
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.models.qwen4_exp.model import _record_mtp_hidden

    lib = torch.library.Library("vllm", "FRAGMENT")
    if not torch._C._dispatch_has_kernel_for_dispatch_key("vllm::qwen4_exp_record_mtp_hidden", "CPU"):
        lib.impl("qwen4_exp_record_mtp_hidden", _record_mtp_hidden, "CPU")

    name = "model.mtp_hidden_buffer"
    buffer = torch.zeros((128, 64), dtype=torch.bfloat16)
    model = SimpleNamespace(_mtp_hidden_buffer=buffer)
    context = ForwardContext(no_compile_layers={name: model}, attn_metadata={}, slot_mapping={})
    graphs: list[torch.fx.GraphModule] = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    def record(packed):
        return torch.ops.vllm.qwen4_exp_record_mtp_hidden(packed[:, :16], packed[:, 16:], name)

    compiled = torch.compile(record, backend=aot_autograd(fw_compiler=capture), fullgraph=True, dynamic=True)
    with override_forward_context(context):
        for rows in (80, 40, 4, 1):
            packed = torch.randn((rows, 80), dtype=torch.bfloat16)
            tail = buffer[rows:].clone()
            sample = compiled(packed)
            assert sample.is_contiguous() and sample.untyped_storage().data_ptr() != packed.untyped_storage().data_ptr()
            assert torch.equal(sample, packed[:, :16])
            assert torch.equal(buffer[:rows], packed[:, 16:])
            assert torch.equal(buffer[rows:], tail)

        with pytest.raises(RuntimeError, match="needs 129 rows"):
            record(torch.empty(129, 80))
        model._mtp_hidden_buffer = None
        with pytest.raises(RuntimeError, match="unavailable"):
            record(torch.empty(1, 80))

    assert graphs
    for gm in graphs:
        for node in gm.graph.nodes:
            assert "slice_scatter" not in str(node.target)
            if node.op == "placeholder":
                assert getattr(node.meta.get("val"), "shape", None) != buffer.shape

    # The ordered write must survive even if no consumer needs the sample output.
    def record_only(sample, multi):
        torch.ops.vllm.qwen4_exp_record_mtp_hidden(sample, multi, name)
        return sample + 1

    write = torch.compile(record_only, backend="aot_eager", fullgraph=True)
    for value in (3, 7):
        other = torch.zeros(4, 64, dtype=torch.bfloat16)
        context.no_compile_layers[name] = SimpleNamespace(_mtp_hidden_buffer=other)
        multi = torch.full_like(other, value)
        with override_forward_context(context):
            write(torch.zeros(4, 16, dtype=torch.bfloat16), multi)
        assert torch.equal(other, multi)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("org_vocab_size", [248320, 1010])
def test_mtp_local_argmax_matches_full_vocab(monkeypatch, tp_size: int, org_vocab_size: int):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding, pad_vocab_size
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    from vllm_ascend.models.qwen4_exp import mtp
    from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import pack_local_argmax_pair, reduce_tp_argmax_pairs

    padded_vocab = pad_vocab_size(org_vocab_size, 64 * tp_size)
    shard_vocab = padded_vocab // tp_size
    rows = 20
    torch.manual_seed(100 + tp_size + org_vocab_size)
    full_padded_logits = torch.randn((rows, padded_vocab), dtype=torch.bfloat16)
    # Exercise NaNs next to a valid local winner and in a wholly invalid row.
    full_padded_logits[2, 0] = torch.nan
    full_padded_logits[2, 1] = 9.0
    full_padded_logits[3, :] = torch.nan
    if tp_size >= 2:
        # An all-NaN shard must lose to any finite candidate on another rank.
        full_padded_logits[4, :shard_vocab] = torch.nan
        # An all-NaN shard must tie with -inf, preserving the earliest token.
        full_padded_logits[5, :] = -torch.inf
        full_padded_logits[5, shard_vocab:] = torch.nan
        tie_val = torch.tensor(9.5, dtype=torch.bfloat16)
        full_padded_logits[0, 5] = tie_val
        full_padded_logits[0, shard_vocab + 3] = tie_val
        # Inject an out-of-vocab high value in padding region to verify _mask_outside_vocab.
        if padded_vocab > org_vocab_size:
            full_padded_logits[1, org_vocab_size] = torch.tensor(50.0, dtype=torch.bfloat16)

    processor = object.__new__(LogitsProcessor)
    nn.Module.__init__(processor)
    processor.org_vocab_size = org_vocab_size
    processor.logits_as_input = False
    processor.scale = 1
    processor.soft_cap = None
    processor._apply_head = lambda _, hidden, bias: hidden.clone()
    ref_tokens = greedy_argmax(full_padded_logits[:, :org_vocab_size])

    # NPU test hosts register the custom ops for PrivateUse1 only. Exercise
    # their real CPU implementations with the same dispatch as the bridge test.
    lib = torch.library.Library("vllm", "FRAGMENT")
    for op, impl in (
        ("ascend_pack_local_argmax_pair", pack_local_argmax_pair),
        ("ascend_reduce_tp_argmax_pairs", reduce_tp_argmax_pairs),
    ):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op}", "CPU"):
            lib.impl(op, impl, "CPU")

    valid_logits = full_padded_logits.masked_fill(full_padded_logits.isnan(), -torch.inf)
    valid_logits[:, org_vocab_size:] = -torch.inf
    pairs = []
    for rank, shard in enumerate(valid_logits.split(shard_vocab, dim=-1)):
        indices = torch.argmax(shard, dim=-1).to(torch.int64)
        pairs.append(pack_local_argmax_pair(shard, indices, rank * shard_vocab))

    for rank, shard in enumerate(full_padded_logits.split(shard_vocab, dim=-1)):

        def all_gather(pair, dim, rank=rank):
            assert dim == 0
            assert pair.dtype == torch.int32
            assert torch.equal(pair, pairs[rank])
            return torch.cat(pairs, dim=dim)

        monkeypatch.setattr(mtp, "get_tp_group", lambda: SimpleNamespace(all_gather=all_gather))
        head = SimpleNamespace(
            parallel_mode=mtp.VocabParallelMode.STANDARD,
            tp_size=tp_size,
            shard_indices=VocabParallelEmbedding._get_indices(
                padded_vocab, padded_vocab, org_vocab_size, org_vocab_size, rank, tp_size
            ),
        )
        model = object.__new__(mtp.AscendQwen4ExpMTP)
        nn.Module.__init__(model)
        model.lm_head = head
        model.logits_processor = processor
        assert torch.equal(model.get_top_tokens(shard), ref_tokens)


def test_lm_head_nz_skips_tied_and_missing_heads():
    from vllm_ascend.models.qwen4_exp import model

    assert not model._prepare_lm_head_nz(SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=True)))
    assert not model._prepare_lm_head_nz(SimpleNamespace(lm_head=None))


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_lm_head_nz_respects_global_weight_layout(monkeypatch, mode):
    import torch_npu

    from vllm_ascend import utils
    from vllm_ascend.models.qwen4_exp import model

    profile = SimpleNamespace(weight_layout_policy=utils.WeightLayoutPolicy.CONFIGURABLE)
    monkeypatch.setattr(utils, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(utils, "get_ascend_config", lambda: SimpleNamespace(weight_nz_mode=mode))
    weight = Mock(spec=torch.Tensor, dtype=torch.bfloat16, ndim=2, shape=(64, 16), is_meta=False)
    weight.device = SimpleNamespace(type="npu")
    weight.detach.return_value.contiguous.return_value = weight
    head = Mock(spec=model.ParallelLMHead, quant_method=model.UnquantizedEmbeddingMethod(), weight=weight)
    nd_weight = weight.data
    nz_weight = torch.empty(64, 16, dtype=torch.bfloat16)
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda w: utils.ACL_FORMAT_FRACTAL_NZ if w is nz_weight else 2)
    monkeypatch.setattr(torch_npu, "npu_format_cast", lambda w, fmt: nz_weight)

    assert model._prepare_lm_head_nz(SimpleNamespace(lm_head=head)) is (mode == 2)
    assert head.weight is weight
    assert weight.data is (nz_weight if mode == 2 else nd_weight)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_mtp_argmax_pairs_match_ascend_nonfinite_and_signed_zero_order(tp_size):
    from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import (
        pack_local_argmax_pair,
        reduce_tp_argmax_pairs,
    )

    # The original score at a selected index can be NaN when the shard has
    # no finite scores. It must rank as -inf, preserving Ascend's zero order.
    first = torch.tensor([float("nan"), 1.0, float("nan"), -0.0, 0.0, -0.0, 3.0])
    second = torch.tensor([float("inf"), float("nan"), float("nan"), 0.0, -0.0, -0.0, 3.0])
    shards = [first, second, *[torch.full_like(first, -float("inf")) for _ in range(tp_size - 2)]]
    local_indices = torch.zeros(first.shape[0], dtype=torch.int64)
    pairs = torch.cat(
        [pack_local_argmax_pair(scores[:, None].bfloat16(), local_indices, rank) for rank, scores in enumerate(shards)]
    )

    expected = torch.tensor([1, 0, 0, 1, 0, 0, 0])
    assert torch.equal(reduce_tp_argmax_pairs(pairs, tp_size), expected)


def _make_entry_predictor(emb_weight, hid_weight, hc, *, fused, hc_sp):
    from vllm_ascend.models.qwen4_exp import mtp

    class Column:
        gather_output = True
        bias = None
        custom_op = None

        def __init__(self, weight):
            self.tp_size = weight.shape[1] // weight.shape[0]
            self.quant_method = SimpleNamespace(apply=lambda layer, x, bias=None: F.linear(x, weight))

        def __call__(self, x):
            return mtp.tensor_model_parallel_all_gather(self.quant_method.apply(self, x), dim=-1)

    predictor = object.__new__(mtp.AscendQwen4ExpMultiTokenPredictor)
    nn.Module.__init__(predictor)
    predictor.hc_count, predictor.hidden_size = hc, emb_weight.shape[1]
    predictor.pre_fc_norm_embedding = lambda x: x * 1.125
    predictor.pre_fc_norm_hidden = lambda x: x * 0.875
    predictor.fc_embedding = Column(emb_weight)
    predictor.fc_hidden = Column(hid_weight)
    predictor._fuse_mtp_entry = fused
    predictor.use_hc_sequence_parallel = hc_sp
    return predictor


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("hc_sp", [False, True])
def test_mtp_entry_projection_collectives(monkeypatch, rank, fused, hc_sp):
    from vllm_ascend.models.qwen4_exp import mtp

    torch.manual_seed(2026)
    rows, hc, width = 12, 4, 64
    emb = torch.randn(rows, width, dtype=torch.bfloat16)
    hidden = torch.randn(rows, hc * width, dtype=torch.bfloat16)
    emb_weights, hid_weights = torch.randn(2, 2, width // 2, width, dtype=torch.bfloat16)
    predictor = _make_entry_predictor(emb_weights[rank], hid_weights[rank], hc, fused=fused, hc_sp=hc_sp)
    emb_shards = [F.linear(emb * 1.125, w) for w in emb_weights]
    hid_shards = [F.linear((hidden * 0.875).reshape(-1, width), w) for w in hid_weights]
    sums = [e.unsqueeze(1) + h.reshape(rows, hc, -1) for e, h in zip(emb_shards, hid_shards)]
    expected = (torch.cat(emb_shards, -1).unsqueeze(1) + torch.cat(hid_shards, -1).reshape(rows, hc, width)).flatten(-2)
    collectives = [sums] if fused else [emb_shards, hid_shards]

    def all_gather(local, dim):
        shards = collectives.pop(0)
        assert torch.equal(local, shards[rank])
        return torch.cat(shards, dim=dim)

    # Without a device group the fused SP path must still gather and shard once.
    monkeypatch.setattr(mtp, "get_tp_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(mtp, "sp_shard", lambda x: x.chunk(2)[rank])
    monkeypatch.setattr(mtp, "tensor_model_parallel_all_gather", all_gather)
    if hc_sp:
        expected = expected.chunk(2)[rank]
    assert torch.equal(predictor._forward_entry_projections(emb, hidden), expected)
    assert not collectives


@pytest.mark.parametrize(
    "configured,opt_in,tp,pcp,head_tp,method,adaptive,expected",
    [
        (None, True, 2, 1, False, "greedy", False, True),
        (False, True, 2, 1, False, "greedy", False, False),
        (True, False, 1, 1, False, "greedy", False, True),
        (None, False, 2, 1, False, "greedy", False, False),
        (None, True, 1, 1, False, "greedy", False, False),
        (None, True, 2, 2, False, "greedy", False, False),
        (None, True, 2, 1, True, "greedy", False, False),
        (None, True, 2, 1, False, "probabilistic", False, False),
        (None, True, 2, 1, False, "greedy", True, False),
    ],
)
def test_mtp_auto_argmax_requires_model_capability_and_compatible_sampling(
    monkeypatch, configured, opt_in, tp, pcp, head_tp, method, adaptive, expected
):
    from vllm_ascend.worker.v2.spec_decode.mtp import speculator

    spec = object.__new__(speculator.AscendMTPSpeculator)
    spec.model = (
        SimpleNamespace(prefers_local_argmax_reduction=opt_in, get_top_tokens=Mock())
        if opt_in or configured
        else object()
    )
    spec.use_local_argmax_reduction = False if configured is None else configured
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp))
    spec.draft_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=tp))
    spec.speculative_config = SimpleNamespace(draft_sample_method=method, use_local_argmax_reduction=configured)
    spec.enable_adaptive_verification = adaptive
    monkeypatch.setattr(speculator, "lmhead_tp_enable", lambda: head_tp)
    spec._validate_local_argmax_reduction()
    assert spec.use_local_argmax_reduction is expected


def test_local_argmax_requires_standard_vocab_shards():
    from vllm_ascend.models.qwen4_exp import mtp

    model = object.__new__(mtp.AscendQwen4ExpMTP)
    nn.Module.__init__(model)
    model.lm_head = None
    assert not model.prefers_local_argmax_reduction
    model.lm_head = SimpleNamespace(parallel_mode=mtp.VocabParallelMode.STANDARD)
    assert model.prefers_local_argmax_reduction

    model.lm_head.parallel_mode = mtp.VocabParallelMode.PCP_X_TP
    assert not model.prefers_local_argmax_reduction
    model.compute_logits = Mock(return_value=torch.tensor([[1.0, 3.0, 2.0]]))
    hidden = torch.zeros(1, 4)
    assert model.get_top_tokens(hidden).tolist() == [1]
    model.compute_logits.assert_called_once_with(hidden)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_fused_vocab_parallel_embedding_lookup_matches_standard(tp_size: int):
    from vllm_ascend.ops.triton.qwen4_exp.mtp_embedding import vocab_parallel_embedding_lookup

    vocab_size = 256
    shard_size = vocab_size // tp_size
    hidden_size = 64
    torch.manual_seed(42 + tp_size)
    full_weight = torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16)
    input_ids = torch.tensor([0, 1, shard_size - 1, shard_size, vocab_size - 1, 7, 130], dtype=torch.int32)
    ref = F.embedding(input_ids.long(), full_weight)

    reduced = torch.zeros_like(ref)
    for rank in range(tp_size):
        start = rank * shard_size
        end = start + shard_size
        shard_w = full_weight[start:end].contiguous()
        partial = vocab_parallel_embedding_lookup(input_ids, shard_w, start, end)
        reduced = reduced + partial
    assert torch.equal(reduced, ref)

    empty_out = vocab_parallel_embedding_lookup(
        torch.empty((0,), dtype=torch.int32), full_weight[:shard_size], 0, shard_size
    )
    assert empty_out.shape == (0, hidden_size)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("rows", [1, 5, 8])
def test_mtp_entry_all_to_all_matches_all_gather_plus_sp_shard(monkeypatch, tp_size: int, rows: int):
    from vllm_ascend.models.qwen4_exp import mtp

    lib = torch.library.Library("vllm", "FRAGMENT")
    op = "ascend_qwen4_exp_mtp_entry_all_to_all"
    if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op}", "CPU"):
        lib.impl(op, mtp._mtp_entry_all_to_all_impl, "CPU")

    hc, width = 4, 32
    local_w = width // tp_size
    torch.manual_seed(99 + tp_size)
    emb = torch.randn((rows, width), dtype=torch.bfloat16)
    hidden = torch.randn((rows, hc * width), dtype=torch.bfloat16)
    emb_weights = [torch.randn((local_w, width), dtype=torch.bfloat16) for _ in range(tp_size)]
    hid_weights = [torch.randn((local_w, width), dtype=torch.bfloat16) for _ in range(tp_size)]

    emb_shards = [F.linear(emb * 1.125, w) for w in emb_weights]
    hid_shards = [F.linear((hidden * 0.875).reshape(-1, width), w) for w in hid_weights]
    local_sums = [e.unsqueeze(1) + h.reshape(rows, hc, -1) for e, h in zip(emb_shards, hid_shards)]
    full_expected = torch.cat(local_sums, dim=-1).flatten(-2)
    pad = (-rows) % tp_size
    full_expected = F.pad(full_expected, (0, 0, 0, pad))
    chunks = [F.pad(shard, (0, 0, 0, 0, 0, pad)).reshape(tp_size, -1, hc, local_w) for shard in local_sums]
    chunk = (rows + pad) // tp_size

    monkeypatch.setattr(mtp, "get_tp_group", lambda: SimpleNamespace(device_group=object()))
    for rank in range(tp_size):

        def fake_a2a(recv_buf, send_buf, rank=rank):
            assert torch.equal(send_buf, chunks[rank])
            for src, shard in enumerate(chunks):
                recv_buf[src].copy_(shard[rank])

        monkeypatch.setattr(mtp, "_mtp_entry_all_to_all_comm", fake_a2a)
        predictor = _make_entry_predictor(emb_weights[rank], hid_weights[rank], hc, fused=True, hc_sp=True)
        actual = predictor._forward_entry_projections(emb, hidden)
        expected_shard = full_expected[rank * chunk : (rank + 1) * chunk]
        assert torch.equal(actual, expected_shard)


def test_mtp_load_hook_preserves_entry_weights(monkeypatch):
    import torch_npu

    from vllm_ascend import utils
    from vllm_ascend.models.qwen4_exp import hc_fused, model, mtp

    def _mock_npu_weight(dtype: torch.dtype) -> Any:
        weight = Mock(spec=torch.Tensor, dtype=dtype, ndim=2, shape=(32, 32), is_meta=False)
        weight.device = SimpleNamespace(type="npu")
        weight.data = torch.empty((32, 32), dtype=dtype)
        weight.detach.return_value.contiguous.return_value = weight
        return weight

    profile = SimpleNamespace(weight_layout_policy=utils.WeightLayoutPolicy.CONFIGURABLE)
    monkeypatch.setattr(utils, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(utils, "get_ascend_config", lambda: SimpleNamespace(weight_nz_mode=2))

    nz_tensors: list[torch.Tensor] = []

    def _get_npu_format(tensor: torch.Tensor) -> int:
        if any(tensor is item for item in nz_tensors):
            return utils.ACL_FORMAT_FRACTAL_NZ
        return utils.ACL_FORMAT_FRACTAL_ND

    def _npu_format_cast(tensor: torch.Tensor, acl_format: int) -> torch.Tensor:
        converted = torch.empty((32, 32), dtype=tensor.dtype)
        if acl_format == utils.ACL_FORMAT_FRACTAL_NZ:
            nz_tensors.append(converted)
        return converted

    monkeypatch.setattr(torch_npu, "get_npu_format", _get_npu_format)
    monkeypatch.setattr(torch_npu, "npu_format_cast", _npu_format_cast)

    wrapper = mtp.AscendQwen4ExpMTP.__new__(mtp.AscendQwen4ExpMTP)
    nn.Module.__init__(wrapper)
    predictor: Any = nn.Module()
    fc_embedding: Any = nn.Module()
    fc_embedding.weight = _mock_npu_weight(torch.float16)
    fc_hidden: Any = nn.Module()
    fc_hidden.weight = _mock_npu_weight(torch.bfloat16)
    textgr = hc_fused.AscendTextGatedResidual.__new__(hc_fused.AscendTextGatedResidual)
    nn.Module.__init__(textgr)
    textgr_hook = Mock()
    textgr.prepare_textgr_weights = textgr_hook
    textgr.prepare_textgr_nz_weights = Mock(return_value=False)
    predictor.fc_embedding = fc_embedding
    predictor.fc_hidden = fc_hidden
    predictor.textgr = textgr
    wrapper.model = predictor

    head = model.ParallelLMHead.__new__(model.ParallelLMHead)
    nn.Module.__init__(head)
    head.quant_method = model.UnquantizedEmbeddingMethod()
    head.weight = _mock_npu_weight(torch.bfloat16)
    wrapper.lm_head = head

    emb_nd_data = fc_embedding.weight.data
    hid_nd_data = fc_hidden.weight.data
    parent_hook = Mock()
    monkeypatch.setattr(mtp.upstream_mtp.Qwen4ExpMTP, "process_weights_after_loading", parent_hook, raising=False)

    wrapper.process_weights_after_loading()

    parent_hook.assert_called_once()
    textgr_hook.assert_called_once()
    assert torch_npu.get_npu_format(head.weight.data) == utils.ACL_FORMAT_FRACTAL_NZ
    assert fc_embedding.weight.data is emb_nd_data
    assert fc_hidden.weight.data is hid_nd_data
    assert torch_npu.get_npu_format(fc_embedding.weight.data) == utils.ACL_FORMAT_FRACTAL_ND
    assert torch_npu.get_npu_format(fc_hidden.weight.data) == utils.ACL_FORMAT_FRACTAL_ND


def test_mtp_hc_forward_omits_aux_keyword_without_aux_taps(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.models.qwen4_exp import model as qwen4_model

    lib = torch.library.Library("vllm", "FRAGMENT")
    if not torch._C._dispatch_has_kernel_for_dispatch_key("vllm::qwen4_exp_record_mtp_hidden", "CPU"):
        lib.impl("qwen4_exp_record_mtp_hidden", qwen4_model._record_mtp_hidden, "CPU")

    class StrictDecoderLayer(nn.Module):
        def forward(
            self,
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor | None,
            prev_injection: torch.Tensor | None,
            positions: torch.Tensor,
            *,
            input_ids: torch.Tensor | None,
            query_start_loc: torch.Tensor | None,
            ngram_context: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            del prev_block_output, prev_injection, positions, input_ids, query_start_loc, ngram_context
            return hidden_states + 1, hidden_states[:, :4], torch.ones((hidden_states.shape[0], 2))

    monkeypatch.setattr(qwen4_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    m = qwen4_model.AscendQwen4ExpModel.__new__(qwen4_model.AscendQwen4ExpModel)
    nn.Module.__init__(m)
    m.config = SimpleNamespace(hc_count=2, hidden_size=4, num_hidden_layers=1)
    m.use_hc_sequence_parallel = False
    m.aux_hidden_state_layers = ()
    m._aux_hidden_state_source = "hc_mix"
    m.start_layer = 0
    m.end_layer = 1
    m.layers = nn.ModuleList([StrictDecoderLayer()])
    m.hyper_connection_mixer = SimpleNamespace(combine_and_mix=lambda h, b, injection: (h + 2, b + 3, injection))
    m._mtp_hidden_buffer = torch.zeros((4, 8), dtype=torch.float32)
    m._mtp_buffer_name = "model.mtp_hidden_buffer"

    context = ForwardContext(no_compile_layers={m._mtp_buffer_name: m}, attn_metadata={}, slot_mapping={})
    with override_forward_context(context):
        out = m.forward(input_ids=None, positions=torch.arange(2), inputs_embeds=torch.ones((2, 4)))

    assert torch.equal(out, torch.full((2, 4), 5.0))
    assert torch.equal(m._mtp_hidden_buffer[:2], torch.full((2, 8), 4.0))


@pytest.mark.parametrize("method,lora", [(None, False), ("eagle3", False), ("mtp", False), ("mtp", True)])
def test_target_vocab_optimizations_require_mtp(monkeypatch, method, lora) -> None:
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from vllm_ascend.models.qwen4_exp import model as qwen4_model
    from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode

    def init_backbone(self, **kwargs):
        nn.Module.__init__(self)
        self.layers = []
        self.start_layer = self.end_layer = 0

    base = qwen4_model.AscendQwen4ExpModel.__bases__[0]
    monkeypatch.setattr(base, "__init__", init_backbone)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
        speculative_config=SimpleNamespace(method=method) if method else None,
        lora_config=object() if lora else None,
    )
    m = qwen4_model.AscendQwen4ExpModel(vllm_config=config)
    m.embed_tokens = SimpleNamespace(
        parallel_mode=VocabParallelMode.STANDARD,
        token_exchange_group=None,
        tp_size=4,
        shard_indices=SimpleNamespace(
            org_vocab_start_index=0,
            org_vocab_end_index=62080,
            added_vocab_start_index=62080,
            added_vocab_end_index=62080,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
        output_reduce_group=SimpleNamespace(world_size=4, unique_name="tp:0"),
        weight=torch.empty((62080, 16), dtype=torch.bfloat16),
    )
    ids = torch.tensor([1, 3], dtype=torch.int32)
    reference = torch.zeros(2, 16, dtype=torch.bfloat16)
    fused = torch.ones_like(reference)
    monkeypatch.setattr(base, "embed_input_ids", lambda self, x: reference)
    monkeypatch.setattr(torch.ops.vllm, "ascend_qwen4_exp_vocab_parallel_embedding", lambda *args: fused)
    monkeypatch.setattr(torch.ops.vllm, "all_reduce", lambda x, group: x)
    assert m.embed_input_ids(ids) is (fused if method == "mtp" and not lora else reference)
    m.embed_tokens.tp_size = 1
    assert m.embed_input_ids(ids) is reference

    prepare = Mock()
    monkeypatch.setattr(qwen4_model, "_prepare_lm_head_nz", prepare)
    text_cls = qwen4_model.AscendQwen4ExpForCausalLM
    text = text_cls.__new__(text_cls)
    nn.Module.__init__(text)
    text.model = m
    vl_cls = qwen4_model.AscendQwen4ExpForConditionalGeneration
    vl = vl_cls.__new__(vl_cls)
    nn.Module.__init__(vl)
    vl.use_deepstack = False
    vl.language_model = text
    for wrapper in (text, vl):
        wrapper.process_weights_after_loading()
        if method == "mtp":
            prepare.assert_called_once_with(text)
        else:
            prepare.assert_not_called()
        prepare.reset_mock()

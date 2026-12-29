# SPDX-License-Identifier: Apache-2.0
"""310P Qwen4 prefix reuse and speculative state contracts."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.models.qwen4_exp import ple, qsa_native
from vllm_ascend._310p.models.qwen4_exp.model_state import AscendQwen4Exp310ModelState
from vllm_ascend._310p.models.qwen4_exp.ple import (
    Ascend310PNGramEmbedding,
    PleShortConvAttentionMetadata,
    ple_conv,
    prepare_ple_graph_inputs,
)
from vllm_ascend._310p.models.qwen4_exp.qsa import configure_paged_qsa, use_native_qsa
from vllm_ascend._310p.models.qwen4_exp.qsa_inputs import QSADecodeBatch, QSADecodeRow, stage_device_rows
from vllm_ascend._310p.models.qwen4_exp.qsa_metadata import QSARequest, build_request_plan
from vllm_ascend._310p.models.qwen4_exp.qsa_sparse import (
    _select_top_groups,
    _selected_tokens,
    _update_indexer,
    prepared_paged_qsa,
)
from vllm_ascend._310p.worker.v2.model_state import Ascend310PMambaHybridModelState


def _qsa_config(drafts=0, *, limit=4096, budget=2048, ratio=4, eager=True):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(indexer_budget=budget, indexer_compress_ratio=ratio),
            dtype=torch.float16,
            max_model_len=limit,
            enforce_eager=eager,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE if eager else CUDAGraphMode.FULL_DECODE_ONLY
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=drafts) if drafts else None,
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )


@pytest.mark.parametrize("budget,ratio,expected", [(2048, 4, True), (1024, 4, True), (4096, 4, True), (2048, 2, False)])
def test_native_decode_budget(monkeypatch, budget, ratio, expected):
    monkeypatch.setattr(qsa_native, "is_available", lambda: True)
    cfg = _qsa_config(limit=8192, budget=budget, ratio=ratio, eager=False)
    layer = SimpleNamespace(
        _needs_indexer_cache=True, num_heads=16, num_kv_heads=1, head_dim=256, impl=SimpleNamespace(scale=1 / 16)
    )
    assert use_native_qsa(cfg, [layer]) is expected
    layer._needs_indexer_cache = False
    assert not use_native_qsa(cfg, [layer])
    layer._needs_indexer_cache = True
    layer.num_heads = 17
    assert not use_native_qsa(cfg, [layer])
    layer.num_heads, layer.impl.scale = 8, 0.2
    assert not use_native_qsa(cfg, [layer])
    cfg.model_config.hf_text_config.indexer_n_heads = 8
    assert use_native_qsa(cfg) is expected


def test_native_gbsa_metadata_does_not_require_cann_metadata(monkeypatch):
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace())
    module = SimpleNamespace(generic_block_sparse_attention=Mock())
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops.attention.generic_block_sparse_attention", module)
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", Mock())
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace(npu_generic_block_sparse_attention_metadata=Mock()))
    assert qsa_native.is_available.__wrapped__()
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace())
    assert not qsa_native.is_available.__wrapped__()


def test_missing_cann_keeps_torch_index_cache_only_for_long_context(monkeypatch):
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    monkeypatch.setattr(qsa_native, "is_available", qsa_native.is_available.__wrapped__)
    for limit in (1024, 4096):
        cfg = _qsa_config(limit=limit)
        layer = SimpleNamespace()
        configure_paged_qsa(layer, cfg)
        assert not use_native_qsa(cfg)
        assert layer._needs_indexer_cache == (limit > layer._indexer_budget)


@pytest.mark.parametrize("drafts", [0, 1, 2, 3, 4])
def test_long_qsa_dispatch(monkeypatch, drafts):
    monkeypatch.setattr(qsa_native, "is_available", lambda: True)
    config = _qsa_config(drafts)
    layer = SimpleNamespace()
    if drafts > 3:
        with pytest.raises(ValueError):
            configure_paged_qsa(layer, config)
        return
    configure_paged_qsa(layer, config)
    assert layer._needs_indexer_cache and use_native_qsa(config)
    if drafts:
        config.model_config.enforce_eager = False
        config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        configure_paged_qsa(layer, config)
        config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
        with pytest.raises(ValueError, match="FULL_DECODE_ONLY"):
            configure_paged_qsa(layer, config)


@pytest.mark.parametrize("prefix", [False, True])
def test_gdn_partial_acceptance_and_reordered_slots(monkeypatch, prefix):
    monkeypatch.setattr(Ascend310PMambaHybridModelState, "preprocess_state", lambda *args: None)
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.prefix_caching = prefix
    layer = Mock(spec=AscendGatedDeltaNetAttention310)
    layer.conv_kernel_size = 4
    conv = torch.arange(32 * 6 * 2).reshape(32, 6, 2)
    ssm = torch.arange(32).reshape(32, 1)
    layer.kv_cache = (conv, ssm)
    state.vllm_config = SimpleNamespace(
        num_speculative_tokens=3,
        compilation_config=SimpleNamespace(static_forward_context={"gdn": layer, "ple": object()}),
    )
    state._mamba_state_idx_cpu = np.array([1, 0, 1, 1, 0, 0])
    state._num_accepted_tokens_cpu = np.array([2, 1, 4, 3, 2, 2])
    slots = np.arange(1, 31).reshape(6, 5)
    batch = SimpleNamespace(
        idx_mapping_np=np.array([3, 2, 0, 1, 4, 5]),
        num_scheduled_tokens=np.array([1, 1, 1, 1, 2, 1]),
        is_prefilling_np=np.array([False] * 5 + [True]),
        block_tables_np=(slots,),
    )
    expected = conv.clone()
    recurrent = ssm.clone()
    for row, offset in enumerate([2, 3, 1]):
        col = int(prefix)
        base = slots[row, col]
        expected[base, :3] = conv[base, offset : offset + 3]
        recurrent[base] = ssm[slots[row, col + offset]]
    config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["gdn", "ple"])])
    state.preprocess_state(batch, (), config, torch.empty(0))
    assert torch.equal(conv, expected)
    assert torch.equal(ssm, recurrent)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, [2, 1, 4, 3, 2, 2])


@pytest.mark.parametrize("drafts", [1, 2, 3])
@pytest.mark.parametrize("tail", range(4))
def test_qsa_prefix_and_rejected_keys(drafts, tail):
    ring = torch.full((3, 8, 1, 1), torch.nan)
    groups = torch.full((5, 4, 1, 1), torch.nan)
    groups[1, :, 0, 0] = torch.arange(16.0).view(4, 4).mean(-1)
    shared = groups[1].clone()
    indexer = SimpleNamespace(
        project_qk=lambda x, pos: (x, x),
        raw_key_cache=SimpleNamespace(key_cache=ring, rope_position_cache=None),
        compressed_key_cache=SimpleNamespace(kv_cache=groups),
        compress_ratio=4,
        index_head_dim=1,
        normalize_compressed_keys=lambda keys, pos: keys,
    )
    compressed = SimpleNamespace(block_table=torch.tensor([[1, 2, 3]]))

    def append(start, values):
        pos = torch.arange(start, start + len(values))
        raw = SimpleNamespace(block_table=torch.tensor([[1]]), logical_positions=pos, slot_mapping=8 + pos % 8)
        request = QSARequest(0, 0, len(values), None)
        _update_indexer(indexer, values.view(-1, 1, 1), pos, raw, compressed, [request], pos.tolist())

    if tail:
        append(16, torch.arange(16.0, 16 + tail))
    first = 16 + tail
    append(first, torch.tensor([float(first)] + [-999.0] * drafts))
    append(first + 1, torch.arange(first + 1, 24).float())
    assert torch.equal(shared, groups[1])
    assert torch.equal(groups[2, :2, 0, 0], torch.tensor([17.5, 21.5]))
    positions = torch.arange(20, 21 + drafts)
    ids, valid = _selected_tokens(
        torch.ones(len(positions), 1, 1), groups, compressed.block_table[0], positions, 4, 8, positions[-1].item()
    )
    for row, pos in enumerate(positions.tolist()):
        end = (pos + 1) // 4 * 4
        assert sorted(ids[row, valid[row]].tolist()) == list(range(end - 8, pos + 1))


@pytest.mark.parametrize("drafts", [1, 2, 3])
def test_ple_rejects_suffix_and_continues_from_prefix(drafts):
    for accepted in range(drafts + 1):
        state = torch.zeros(3, 9 + drafts, 1)
        state[1, :9, 0] = torch.arange(9.0)
        state[2].copy_(state[1])

        def verify(values, offset, state=state):
            tokens = torch.tensor(values).float().view(-1, 1)
            residual = torch.zeros_like(tokens)
            ple_conv(
                inputs=tokens,
                residual=residual,
                conv_state=state,
                conv_weights=torch.ones(1, 4),
                state_indices=torch.tensor([2]),
                outer_residual=None,
                mode="spec",
                dilation=3,
                query_start_loc=torch.tensor([0, len(values)]),
                num_accepted_tokens=torch.tensor([1 + offset]),
                spec_query_len=1 + drafts,
            )
            return residual

        verify(list(range(9, 10 + drafts)), 0)
        actual = verify([50.0], accepted)
        seq = torch.tensor(list(range(10 + accepted)) + [50.0])
        expected = torch.nn.functional.silu(seq[-10::3].sum())
        torch.testing.assert_close(actual.squeeze(), expected)
        assert torch.equal(state[2, :9, 0], seq[-9:])
        assert torch.equal(state[1, :9, 0], torch.arange(9.0))


@pytest.mark.parametrize("hit", [0, 384, 2304, 2305, 2308])
def test_prefix_only_reuses_complete_pages(monkeypatch, hit):
    add = Mock()
    monkeypatch.setattr(Ascend310PMambaHybridModelState, "add_request", add)
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.prefix_caching = True
    state.cache_config = SimpleNamespace(block_size=384)
    state.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(indexer_compress_ratio=4))
    )
    request = SimpleNamespace(num_computed_tokens=hit)
    if hit % 384:
        with pytest.raises(ValueError, match="prefix hits"):
            state.add_request(1, request)
        add.assert_not_called()
    else:
        state.add_request(1, request)
        add.assert_called_once_with(1, request)


@pytest.mark.parametrize("logical, width", [(8, 8), (384, 96)])
def test_qsa_single_tensor_zeroing(logical, width):
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_ascend._310p.worker.v2.kv_block_zeroer import AscendKVBlockZeroer310V2

    zeroer = AscendKVBlockZeroer310V2(torch.device("cpu"), pin_memory=False)
    cache = torch.ones(5, 1, width, 32, dtype=torch.float16)
    layer = SimpleNamespace(kv_cache=cache)
    group = SimpleNamespace(
        kv_cache_group_id=0,
        kv_cache_spec=AttentionSpec(block_size=logical, num_kv_heads=1, head_size=32, dtype=cache.dtype),
        backend=SimpleNamespace(uses_qsa_index_cache=True),
        layer_names=["index", "alias"],
    )
    context = {"index": layer, "alias": layer}
    zeroer.init_meta([group], [logical], "float16", set(), context)
    assert len(zeroer._kv_meta) == 1
    zeroer.zero_block_ids([3, 1, 1])
    assert cache[[1, 3]].eq(0).all()
    assert cache[[0, 2, 4]].eq(1).all()
    with pytest.raises(ValueError, match="logical pages"):
        zeroer.init_meta([group], [logical // 2], "float16", set(), context)


def _draft_layer():
    return SimpleNamespace(
        _indexer_budget=8,
        layer_name="main",
        kv_cache=(torch.empty(10, 8, 1, 1),),
        indexer=SimpleNamespace(
            compress_ratio=4,
            raw_key_cache=SimpleNamespace(prefix="raw"),
            compressed_key_cache=SimpleNamespace(prefix="groups", kv_cache=torch.empty(10, 1, 2, 1)),
        ),
    )


@pytest.mark.parametrize("width", [2, 3, 4])
def test_graph_token_request_mapping(width):
    main = torch.tensor([[7, 4, 9], [2, 6, 3]])
    comp = torch.tensor([[2, 5, 3], [7, 8, 4]])
    raw = torch.tensor([[4], [9]])
    owners = torch.arange(2).repeat_interleave(width)
    positions = torch.cat([torch.arange(width) + i for i in (7, 15)])
    slots = main[owners, positions // 8] * 8 + positions % 8
    side = SimpleNamespace(block_table=raw, token_to_req=owners, logical_positions=positions)
    metadata = {
        "raw": side,
        "main": SimpleNamespace(block_table=main, slot_mapping=slots),
        "groups": SimpleNamespace(block_table=comp),
    }
    layer = _draft_layer()
    storage = torch.zeros(len(owners), 33, dtype=torch.long)
    rows = [x.split([1, 1, 1, 24, 6]) for x in storage]
    stage_device_rows(storage, layer, metadata, torch.arange(24), torch.arange(6), 4, multi_query=True)
    for i, (pos, ring, slot, keys, groups) in enumerate(rows):
        req = owners[i]
        assert (pos.item(), ring.item(), slot.item()) == (positions[i], raw[req, 0], slots[i])
        live = torch.arange(24).clamp_max(pos.item())
        closed = torch.arange(6).clamp_max((pos.item() + 1) // 4 - 1)
        assert torch.equal(keys, main[req, live // 8] * 8 + live % 8)
        assert torch.equal(groups, comp[req, closed // 2] * 2 + closed % 2)


@pytest.mark.parametrize("offsets,rows", [([0, 5], 13), ([0, 4], 16), ([0, 6], 16), ([0, 5], 11), ([0], 16)])
def test_ple_checkpoint_layout(offsets, rows):
    validate = Ascend310PNGramEmbedding._validate_layout
    args = torch.tensor([1, 3, 5]), torch.tensor([5, 7]), torch.tensor(offsets), 1, rows
    if rows == 13:
        validate(*args)  # The final checkpoint row is padding.
    else:
        with pytest.raises(ValueError, match="PLE"):
            validate(*args)


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("tail", range(4))
def test_graph_sparse_verify_causal_and_rollback(width, tail):
    ring = torch.full((2, 8, 1, 1), torch.nan)
    groups = torch.full((2, 8, 1, 1), torch.nan)
    cache = (torch.zeros(2, 32, 1, 1), torch.full((2, 32, 1, 1), torch.nan))
    idx = SimpleNamespace(
        compress_ratio=4,
        project_qk=lambda h, p: (torch.ones_like(h), h),
        normalize_compressed_keys=lambda pooled, anchor: pooled,
        raw_key_cache=SimpleNamespace(key_cache=ring, rope_position_cache=None),
        compressed_key_cache=SimpleNamespace(kv_cache=groups),
    )
    start = 16 + tail
    prefix = torch.arange(start).float()
    cache[1][1, :start, 0, 0] = prefix
    groups[1, :4, 0, 0] = prefix[:16].reshape(4, 4).mean(-1)
    ring[1, :tail, 0, 0] = prefix[16:]

    def verify(history, proposed):
        sequence = torch.cat((history, proposed))
        positions = torch.arange(len(history), len(sequence))
        rows = tuple(
            QSADecodeRow(
                p.view(1),
                torch.tensor([1]),
                (32 + p).view(1),
                32 + torch.arange(32).clamp_max(p.item()),
                8 + torch.arange(8).clamp_max((p.item() + 1) // 4 - 1),
            )
            for p in positions
        )
        values = proposed.view(-1, 1, 1)
        zero = torch.zeros_like(values)
        out = torch.empty_like(values)
        prepared_paged_qsa(idx, values, positions, zero, zero, values, cache, out, QSADecodeBatch(rows), 1.0, 8)
        for i, pos in enumerate(positions.tolist()):
            closed = (pos + 1) // 4 * 4
            # Positive, increasing group means select the two newest groups.
            torch.testing.assert_close(out[i, 0, 0], sequence[closed - 8 : pos + 1].mean())

    verify(prefix, torch.tensor([float(start)] + [1000.0] * (width - 1)))
    verify(torch.arange(start + 1).float(), torch.arange(start + 1, start + width + 1).float())
    assert torch.isnan(ring[0]).all() and torch.isnan(groups[0]).all()


@pytest.mark.parametrize("hit", [0, 384, 768])
def test_reused_request_slot_drops_stale_mtp_acceptance(monkeypatch, hit):
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    monkeypatch.setattr(MambaHybridModelState.__bases__[0], "add_request", Mock())
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.prefix_caching = True
    state.cache_config = SimpleNamespace(block_size=128, mamba_block_size=384)
    state.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(indexer_compress_ratio=4))
    )
    state._mamba_state_idx_cpu = np.array([8, 9])
    state._num_accepted_tokens_cpu = np.array([3, 4])
    state.add_request(1, SimpleNamespace(num_computed_tokens=hit))
    assert state._num_accepted_tokens_cpu.tolist() == [3, 1]
    assert state._mamba_state_idx_cpu.tolist() == [8, (hit - 1) // 384]


def test_ple_graph_groups_keep_independent_buffers():
    batch = SimpleNamespace(num_tokens_after_padding=2, num_reqs_after_padding=2, num_reqs=2)
    buffers = {}
    metadata = {}
    for name, page in (("a", 3), ("b", 7)):
        item = object.__new__(PleShortConvAttentionMetadata)
        item.spec_state_indices_tensor = None
        item.state_indices_tensor = torch.tensor([page, page + 1])
        item.has_initial_states_d = None
        metadata[name] = item
    prepare_ple_graph_inputs(metadata, batch, buffers, 1, True, None, capacity=2, device="cpu")
    captured = {k: v.ple_310_graph_inputs[0] for k, v in metadata.items()}
    prepare_ple_graph_inputs(dict(reversed(metadata.items())), batch, buffers, 1, False, None, capacity=2, device="cpu")
    assert captured["a"].tolist() == [3, 4]
    assert captured["b"].tolist() == [7, 8]


def test_sparse_topk_is_independent_of_capture_padding():
    scores = torch.zeros(3, 513)
    scores[0, 505:] = 1
    scores[1, 511] = 1
    scores[1, 512] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    scores[2, 300:] = -torch.inf
    padded = torch.nn.functional.pad(scores, (0, 4096 - scores.shape[-1]), value=-torch.inf)

    eager = _select_top_groups(scores, 512)
    graph = _select_top_groups(padded, 512)
    torch.testing.assert_close(eager, graph)
    assert eager[0, :8].tolist() == list(range(505, 513))
    assert eager[1, :2].tolist() == [512, 511]
    assert eager[2, :300].tolist() == list(range(300))


def test_prefill_tile_uses_host_boundary_without_scalar_reads(monkeypatch):
    q = torch.zeros(2, 4, 2)
    groups = torch.zeros(2, 4, 1, 2)
    table = torch.tensor([1, 0])

    def reject_item(*args):
        raise AssertionError("unexpected scalar read")

    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "item", reject_item)
        prefix, mask = _selected_tokens(q, groups, table, torch.tensor([8, 9]), 4, 8, 9)
        sparse, valid = _selected_tokens(q, groups, table, torch.tensor([11, 12]), 4, 8, 12)
    assert prefix.shape == (2, 10)
    assert mask.sum(1).tolist() == [9, 10]
    assert sparse[0, valid[0]].tolist() == list(range(8))
    assert sparse[1, valid[1]].tolist() == [*range(8), 12]


@pytest.mark.parametrize("arch", ["Qwen4ExpMTP", "Qwen4MoeMTP", "OtherMTP"])
def test_qwen4_draft_config(monkeypatch, arch):
    from vllm_ascend._310p.worker.v2.spec_decode import mtp_speculator as mod

    draft = SimpleNamespace(architectures=[arch], model="draft", hf_overrides={})
    target = SimpleNamespace(model_config=SimpleNamespace(model="target"), quant_config=None, engram_config=object())
    spec = SimpleNamespace(speculative_config=SimpleNamespace(draft_model_config=draft), vllm_config=target)
    obj = mod.AscendMTPSpeculator310.__new__(mod.AscendMTPSpeculator310)
    obj.speculative_config = spec.speculative_config
    obj.num_speculative_steps = 1
    mode = CUDAGraphMode.FULL_DECODE_ONLY
    init = Mock()
    monkeypatch.setattr(mod.AscendTargetDependentARSpeculator, "init_cudagraph_manager", init)
    obj.init_cudagraph_manager(mode)
    init.assert_called_once_with(mode if arch == "OtherMTP" else CUDAGraphMode.NONE)
    monkeypatch.setattr(mod, "get_mtp_draft_parallel_config", lambda cfg: None)
    monkeypatch.setattr(mod, "replace", lambda cfg, **kw: SimpleNamespace(**kw))
    result = mod.AscendMTPSpeculator310._create_draft_vllm_config(spec)
    assert result.engram_config is (target.engram_config if arch == "OtherMTP" else None)


@pytest.mark.parametrize("cpu,eager,raises", [(True, False, False), (False, True, False), (False, False, True)])
def test_ple_graph_config(monkeypatch, cpu, eager, raises):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=eager),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        engram_config=SimpleNamespace(cpu_offload=cpu),
    )
    monkeypatch.setattr(ple, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(ple.Qwen4ExpNGramEmbedding, "__init__", torch.nn.Module.__init__)
    if raises:
        with pytest.raises(ValueError, match="cpu_offload"):
            ple.Ascend310PNGramEmbedding()
    else:
        ple.Ascend310PNGramEmbedding()


def test_oscar_310p():
    from vllm_ascend.models.qwen4_exp.oscar import register_oscar_rotations

    layer = torch.nn.Module()
    recipe = {f"attn.{name}_rot": "FLOAT" for name in "qkvo"}
    register_oscar_rotations(layer, {}, "attn", 4, paged_310p=True)
    with pytest.raises(ValueError, match="310P"):
        register_oscar_rotations(layer, recipe, "attn", 4, paged_310p=True)


def test_draft_replay_refreshes_position_and_physical_slot(monkeypatch):
    from vllm_ascend._310p.worker.v2.spec_decode import aclgraph as mod

    manager = object.__new__(mod.DraftQsaDecode)
    manager.max_num_reqs = 1
    manager.layer = _draft_layer()
    manager.use_native = True
    meta = {
        "main": SimpleNamespace(block_table=torch.tensor([[2, 4]])),
        "raw": SimpleNamespace(block_table=torch.tensor([[3]])),
        "groups": SimpleNamespace(block_table=torch.tensor([[6, 8]])),
    }
    seq = torch.tensor([8])
    manager.speculator = SimpleNamespace(
        share_mtp_topk_indices=False,
        device="cpu",
        max_model_len=16,
        input_buffers=SimpleNamespace(seq_lens=seq),
        _pending_draft_attn_metadata=meta,
    )
    manager._decode_step_hidden_states = manager._decode_step_draft_tokens = None
    desc = mod.BatchExecutionDescriptor(CUDAGraphMode.FULL, 1, 1)
    manager.bind_rows(desc, meta)
    monkeypatch.setattr(mod.CudaGraphManager, "run_fullgraph", lambda *_: None)
    assert meta["main"].qsa_310_decode_inputs.use_native
    row = meta["main"].qsa_310_decode_inputs.rows[0]
    manager.run_fullgraph(desc)
    assert (row.positions.item(), row.main_slots.item(), row.raw_pages.item()) == (7, 23, 3)
    seq.add_(1)
    meta["raw"].block_table.fill_(5)
    manager.run_fullgraph(desc)
    assert (row.positions.item(), row.main_slots.item(), row.raw_pages.item()) == (8, 32, 5)
    assert row.kv_rows.tolist() == [2, 4] and row.group_rows.tolist() == [6, 6]


def test_qsa_scheduler_rows_match_device_with_empty_request():
    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan

    starts = torch.tensor([0, 1, 1, 4])
    phases = torch.tensor([False, False, True])
    plan = build_qsa_request_plan(starts, 4, phases)
    raw = SimpleNamespace(
        num_actual_tokens=4,
        num_decodes=1,
        query_start_loc=starts,
        logical_positions=torch.tensor([17, 2047, 2048, 2049]),
    )
    expected = build_request_plan(raw, phases)
    assert build_request_plan(raw, phases, request_plan=plan, computed=[17]) == expected
    del raw.logical_positions, raw.query_start_loc
    assert build_request_plan(raw, phases, request_plan=plan, computed=[17, 0, 2047]) == expected

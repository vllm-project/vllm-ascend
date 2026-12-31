# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from copy import copy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly model APIs require paired vLLM main")

if not vllm_version_is("0.34.0"):
    from vllm.models.hy_v4.common import dfly_speculator as upstream_dfly
    from vllm.v1.worker.dp_utils import skip_dp_coordination
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.spec_decode import speculator as upstream_speculator

    from vllm_ascend.models.hy_v4_flash.dfly import DFlyFusion, FlashDFlyDraft
    from vllm_ascend.models.hy_v4_flash.dfly21 import DFlyFusion012, Fuse012DFlyDraft
    from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
    from vllm_ascend.worker.v2.spec_decode import lmhead_tp_utils
    from vllm_ascend.worker.v2.spec_decode.dfly import aclgraph as dfly_aclgraph
    from vllm_ascend.worker.v2.spec_decode.dfly import attention_metadata, target_reuse
    from vllm_ascend.worker.v2.spec_decode.dfly import speculator as dfly_speculator


@pytest.fixture(autouse=True)
def cpu_query_inputs(monkeypatch):
    """Replace only the upstream device boundary; exercise real host orchestration."""

    def prepare(**k):
        width, batch = k["query_width"], k["padded_batch"]
        offsets = torch.arange(width)
        for request in range(batch):
            real = request < k["num_reqs"]
            state = int(k["idx_mapping"][request]) if real else -1
            source = int(k["target_query_start_loc"][request + 1] - k["num_rejected"][request] - 1) if real else 0
            anchor = int(k["target_positions"][source]) + 1 if real else 0
            active = real and k["num_sampled"][request] > 0 and anchor + width <= k["max_model_len"]
            span = slice(request * width, (request + 1) * width)
            k["input_ids"][span] = k["mask_token_id"]
            k["input_ids"][request * width] = k["last_sampled"][state, 0] if active else 0
            k["positions"][span] = offsets + (anchor if active else 0)
            k["is_padding"][span] = not active
            k["active"][request], k["source_rows"][request], k["anchors"][request] = bool(active), source, anchor

    monkeypatch.setattr(upstream_dfly, "prepare_dfly_inputs", prepare)

    def indices(out, snapshots, slots, active, sources, anchors, topk, window, width, batch):
        for layer, slot in enumerate(slots.tolist()):
            for request in range(batch):
                start = anchors[request] - window
                history = snapshots[slot, sources[request]]
                history = history.masked_fill((history < 0) | (history >= start), -1)
                for query in range(width):
                    row = out[layer, request * width + query]
                    row.fill_(-1)
                    if active[request]:
                        row[:topk] = history
                        row[topk : topk + window] = torch.arange(start, start + window).clamp_min(-1)
                        row[topk + window : topk + window + query + 1] = anchors[request] + torch.arange(query + 1)

    monkeypatch.setattr(attention_metadata, "build_dfly_reuse_indices", indices)


def make_speculator(capacity=3, *, shared_vocab=False, fusion="slot0"):
    draft_cls = Fuse012DFlyDraft if fusion == "fuse012" else FlashDFlyDraft
    width = draft_cls.query_width_for(5)
    spec = object.__new__(dfly_speculator.AscendFlashDFlySpeculator)
    parallel = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=4,
        is_moe_model=True,
    )
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=256, uses_mrope=False),
        additional_config={},
        parallel_config=parallel,
        compilation_config=SimpleNamespace(decode_cudagraph_capture_request_sizes=[1, 3]),
    )
    spec.speculative_config = SimpleNamespace(
        enforce_eager=False, draft_parallel_config=copy(parallel), kv_cache_dtype=None
    )
    spec.dp_size = 4
    spec.max_num_reqs = capacity
    spec.max_num_tokens = capacity * width
    spec.num_query_per_req = width
    spec.num_speculative_steps = 5
    spec.hidden_size = 4
    spec.device = torch.device("cpu")
    spec.dtype = torch.bfloat16
    spec.cudagraph_manager = None
    spec.model_state = SimpleNamespace(rope_state=None)
    spec.offsets = torch.arange(width)
    spec.input_buffers = InputBuffers(capacity, spec.max_num_tokens, spec.device)
    spec.max_model_len_gpu = torch.tensor(spec.max_model_len, dtype=torch.int32)
    spec.idx_mapping = torch.zeros(capacity, dtype=torch.int32)
    spec.temperature = torch.zeros(capacity)
    spec.seeds = torch.zeros(capacity, dtype=torch.int64)
    spec.draft_tokens = torch.zeros(capacity, 5, dtype=torch.long)
    spec._draft_vllm_config = copy(spec.vllm_config)
    spec._draft_vllm_config.parallel_config = copy(parallel)
    spec._draft_vllm_config.parallel_config.is_moe_model = False
    spec.target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=SimpleNamespace(tp_size=1, token_exchange_group=None)),
        lm_head=SimpleNamespace(tp_size=1),
    )
    if shared_vocab:
        spec.target.lm_head = SimpleNamespace(tp_size=4, parallel_mode=VocabParallelMode.FINE_GRAINED)
    spec.model = object.__new__(draft_cls)
    torch.nn.Module.__init__(spec.model)
    spec.model.logit_correction = None
    spec.model.config = SimpleNamespace(
        mask_token_id=99, target_index_topk=4, context_local_window=2, target_index_layer=[0], target_kv_layers=[0]
    )
    spec.model.query_width = width
    spec.model.layers = [
        SimpleNamespace(self_attn=SimpleNamespace(layer_name="draft.0", context=None, bind_target=Mock()))
    ]
    source = torch.nn.Module()
    source.layer_name = "target.0"
    source.kv_cache = torch.zeros(1, 1, 16, 576)
    source.cache_width = source.kv_storage_width = 576
    source.indexer = object()
    spec.target.model.layers = [SimpleNamespace(self_attn=source)]
    spec._init_query_buffers()
    spec.reuse = target_reuse.AscendDFlyTargetReuse(
        spec.target, spec.model, spec.max_num_tokens, spec.query_capacity, spec.device
    )
    spec.set_attn(
        spec.model_state,
        SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[source.layer_name], kv_cache_specs={source.layer_name: object()})
            ]
        ),
        SimpleNamespace(input_block_tables=[torch.zeros(capacity, 16, dtype=torch.int32)]),
        None,
        [],
    )
    source.topk_snapshot.copy_(torch.tensor([1, 2, -1, 500]).repeat(spec.max_num_tokens, 1))
    spec._storage_validated = False
    spec._real_num_reqs = None
    spec._target_attn_metadata = None
    return spec


def test_auto_fit_uses_finalized_target_table_width():
    spec = make_speculator(1)
    source = spec.reuse.kv_layers[0]
    source.kv_cache = torch.zeros(1, 1, 128, 576)
    spec.vllm_config.model_config.max_model_len = 131072
    # Loading sees 128K; set_attn receives the finalized 32K target table.
    spec.reuse = target_reuse.AscendDFlyTargetReuse(spec.target, spec.model, spec.max_num_tokens, 1, spec.device)
    spec.vllm_config.model_config.max_model_len = 32768
    final_table = torch.arange(32768 // 128, dtype=torch.int32)[None]
    spec.set_attn(
        spec.model_state,
        SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[source.layer_name], kv_cache_specs={source.layer_name: object()})
            ]
        ),
        SimpleNamespace(input_block_tables=[final_table]),
        None,
        [],
    )
    spec.reuse.build_metadata(
        torch.arange(6),
        {source.layer_name: SimpleNamespace(block_table_tensor=final_table)},
        torch.tensor([True]),
        torch.tensor([0]),
        torch.tensor([10]),
        num_reqs=1,
        batch=1,
    )
    metadata = spec.reuse.metadata["draft.0"]
    assert metadata.block_table.shape == final_table.shape
    torch.testing.assert_close(metadata.block_table, final_table)


@pytest.mark.parametrize(("fusion", "width"), [("slot0", 6), ("fuse012", 5)])
def test_draft_config_isolated_from_target_for_loading_and_execution(monkeypatch, fusion, width):
    target = make_speculator()
    draft_model_config = SimpleNamespace(name="draft", hf_text_config=SimpleNamespace(mtp_fusion=fusion))

    def base_init(spec, config, device):
        spec.vllm_config = config
        spec.speculative_config = target.speculative_config
        spec.draft_model_config = draft_model_config
        spec.num_speculative_steps = 5
        spec.max_num_reqs = 3
        spec.max_num_tokens = 18
        spec.hidden_size = 4
        spec.dtype = torch.bfloat16
        spec.device = device

    monkeypatch.setattr(dfly_speculator.DraftModelSpeculator, "__init__", base_init)
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: False)
    spec = dfly_speculator.AscendFlashDFlySpeculator(target.vllm_config, torch.device("cpu"))
    assert spec.num_query_per_req == width
    assert spec._step_cols.tolist() == list(range(spec.num_speculative_steps))
    assert spec._draft_vllm_config.model_config is draft_model_config
    assert spec._draft_vllm_config.parallel_config is not target.speculative_config.draft_parallel_config
    assert spec._draft_vllm_config.parallel_config.is_moe_model is False
    assert spec._draft_vllm_config.parallel_config.enable_expert_parallel is False
    assert target.vllm_config.parallel_config.is_moe_model is True
    assert target.speculative_config.draft_parallel_config.is_moe_model is True


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="slot0 sample_from_anchor is a main DFly option")
def test_slot0_sample_from_anchor_sets_query_width_and_step_columns(monkeypatch):
    target = make_speculator()
    draft_model_config = SimpleNamespace(
        name="draft",
        hf_text_config=SimpleNamespace(mtp_fusion="slot0", sample_from_anchor=True),
    )

    def base_init(spec, config, device):
        spec.vllm_config = config
        spec.speculative_config = target.speculative_config
        spec.draft_model_config = draft_model_config
        spec.num_speculative_steps = 4
        spec.max_num_reqs = 3
        spec.max_num_tokens = 12
        spec.hidden_size = 4
        spec.dtype = torch.bfloat16
        spec.device = device

    monkeypatch.setattr(dfly_speculator.DraftModelSpeculator, "__init__", base_init)
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: False)
    spec = dfly_speculator.AscendFlashDFlySpeculator(target.vllm_config, torch.device("cpu"))
    assert spec.draft_cls is FlashDFlyDraft
    assert spec.sample_from_anchor is True
    assert spec.num_query_per_req == 4
    assert spec.offsets.tolist() == [0, 1, 2, 3]
    assert spec._step_cols.tolist() == [0, 1, 2, 3]


def target_inputs(spec, batch):
    ends = torch.arange(batch + 1, dtype=torch.int32) * 6
    positions = torch.arange(batch * 6) + 10
    return upstream_dfly.DFlyProposeInputs(
        ends,
        positions,
        torch.arange(batch - 1, -1, -1),
        torch.ones(batch, dtype=torch.int32),
        torch.arange(batch, dtype=torch.int32) % 6,
        torch.arange(spec.max_num_reqs * 2).view(-1, 2) + 1000,
        torch.arange(batch * 6 * spec.hidden_size).view(-1, spec.hidden_size).to(spec.dtype),
        spec.temperature,
        spec.seeds,
    )


def run_propose(spec, batch, **options):
    inputs = dict.fromkeys(
        (
            "attn_metadata",
            "slot_mappings",
            "last_hidden_states",
            "aux_hidden_states",
            "num_sampled",
            "num_rejected",
            "last_sampled",
            "next_prefill_tokens",
            "temperature",
            "seeds",
        )
    )
    inputs.update(options)
    return spec.propose(batch, **inputs)


def test_capture_prepares_metadata_outside_model_graph(monkeypatch):
    spec = make_speculator()
    state = {"switched": False, "in_graph": False}
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 18, 3)
    calls = []

    @contextmanager
    def switch():
        state["switched"] = True
        try:
            yield
        finally:
            state["switched"] = False

    build = spec.reuse.builder.build

    def metadata(*args):
        assert not state["in_graph"]
        calls.append("metadata")
        return build(*args)

    query_model = spec.query_model = torch.nn.Identity()

    def model(count, attention, slots, mode):
        assert spec.query_model is query_model
        assert state["switched"] and state["in_graph"] == (mode == CUDAGraphMode.FULL)
        assert count == 18 and attention["draft.0"].indices.eq(-1).all()
        assert spec.input_buffers.is_padding[:count].all()
        calls.append("model" if state["in_graph"] else "warmup")

    def capture(manager, factory, *, progress_bar_desc, stream):
        assert state["switched"] and stream == "vocab-capture-stream"
        factory(desc)(CUDAGraphMode.NONE)
        forward = factory(desc)
        state["in_graph"] = True
        forward(CUDAGraphMode.FULL)
        state["in_graph"] = False

    monkeypatch.setattr(dfly_aclgraph, "communicator_switch", switch)
    monkeypatch.setattr(dfly_aclgraph.CudaGraphManager, "capture", capture)
    monkeypatch.setattr(torch.npu, "Stream", lambda *, device: "vocab-capture-stream", raising=False)
    spec.target.lm_head = SimpleNamespace(tp_size=4, parallel_mode=VocabParallelMode.FINE_GRAINED)
    spec.reuse.builder.build = metadata
    spec._run_query_model = model
    manager = object.__new__(dfly_aclgraph.DFlyAclGraphManager)
    manager.speculator, manager.device = spec, spec.device
    manager.needs_capture = lambda: True
    spec.cudagraph_manager = manager
    spec.capture()
    assert spec.query_model is query_model
    assert calls == ["metadata", "warmup", "metadata", "model"]


def test_replay_refreshes_captured_metadata_as_batch_changes():
    spec = make_speculator(4)
    spec._prepare_query(None, 0, 4)
    captured = spec.reuse.metadata["draft.0"]
    pointers = tuple(t.data_ptr() for t in captured[1:])
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4)

    def replay(descriptor):
        assert descriptor is desc
        current = spec.reuse.metadata["draft.0"]
        assert tuple(t.data_ptr() for t in current[1:]) == pointers
        assert captured.block_table[:batch].eq(page).all() and captured.block_table[batch:].eq(0).all()
        assert captured.indices[batch:].eq(-1).all()
        selected_rows = inputs.query_start_loc[1:] - inputs.num_rejected - 1
        expected_history = snapshot[selected_rows, 0]
        assert captured.indices[:batch, :, 0].eq(expected_history[:, None]).all()
        anchor = int(captured.query_positions[0, 0])
        assert captured.indices[0, 0, -6:].tolist() == [anchor, -1, -1, -1, -1, -1]
        assert captured.indices[0, -1, -6:].tolist() == list(range(anchor, anchor + 6))
        assert spec.input_buffers.input_ids[0] == 1000 + 2 * (batch - 1)

    spec.cudagraph_manager = SimpleNamespace(
        dispatch=lambda *args, **kwargs: desc, run_fullgraph=Mock(side_effect=replay)
    )
    # One captured allocation must serve a shrinking and then growing batch.
    for page, batch in enumerate((2, 1, 3), start=1):
        inputs = target_inputs(spec, batch)
        input_batch = SimpleNamespace(
            num_reqs=batch,
            query_start_loc=inputs.query_start_loc,
            positions=inputs.positions,
            idx_mapping=inputs.idx_mapping,
            seq_lens_cpu_upper_bound=torch.zeros(batch, dtype=torch.int32),
        )
        source = spec.reuse.index_layers[0]
        snapshot = source.topk_snapshot.clone()
        snapshot[:, 0] = (torch.arange(snapshot.shape[0]) + page) % 7
        source.topk_snapshot = snapshot
        block_table = torch.full_like(captured.block_table[:batch], page)
        run_propose(
            spec,
            input_batch,
            attn_metadata={"target.0": SimpleNamespace(block_table_tensor=block_table)},
            last_hidden_states=inputs.last_hidden_states,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            temperature=inputs.temperature,
            seeds=inputs.seeds,
        )
    assert spec.cudagraph_manager.run_fullgraph.call_count == 3


def test_query_failure_restores_attention_and_temporary_state(monkeypatch):
    spec = make_speculator(shared_vocab=True)
    prior_context = object()
    spec.model.layers[0].self_attn.context = prior_context
    spec._real_num_reqs, spec._lmhead_pad_size = 3, 17
    prior_target_metadata = object()
    spec._target_attn_metadata = prior_target_metadata

    # One live request participates in a two-request DP bucket.
    num_local_reqs = 1
    inputs = target_inputs(spec, num_local_reqs)
    batch = SimpleNamespace(
        num_reqs=num_local_reqs,
        query_start_loc=inputs.query_start_loc,
        positions=inputs.positions,
        idx_mapping=inputs.idx_mapping,
        seq_lens_cpu_upper_bound=torch.zeros(num_local_reqs, dtype=torch.int32),
    )
    target_metadata = {"target.0": SimpleNamespace(block_table=torch.zeros(num_local_reqs, 16, dtype=torch.int32))}
    sync = SimpleNamespace(num_reqs=2, skip_drafts=False)

    @contextmanager
    def context(attention, config, **kwargs):
        assert config is spec._draft_vllm_config
        yield

    def fail(**kwargs):
        assert spec.model.layers[0].self_attn.context is spec.reuse.metadata["draft.0"]
        assert spec._target_attn_metadata is target_metadata
        assert spec._real_num_reqs == num_local_reqs and spec._lmhead_pad_size == sync.num_reqs
        assert spec.active_requests[:2].tolist() == [True, False]
        raise RuntimeError("query failed")

    monkeypatch.setattr(upstream_dfly, "set_forward_context", context)
    spec.query_model = fail
    with pytest.raises(RuntimeError, match="query failed"):
        run_propose(
            spec,
            batch,
            attn_metadata=target_metadata,
            dp_sync_state=sync,
            last_hidden_states=inputs.last_hidden_states,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            temperature=inputs.temperature,
            seeds=inputs.seeds,
        )
    assert spec.model.layers[0].self_attn.context is prior_context
    assert spec._target_attn_metadata is prior_target_metadata and spec._real_num_reqs == 3
    assert spec._lmhead_pad_size == 17 and batch.num_reqs == num_local_reqs
    assert spec._dp_batch.positions is spec.input_buffers.positions


def test_memory_profile_keeps_mrope_shape_before_attention_binding():
    spec = make_speculator()
    spec.vllm_config.model_config.uses_mrope = True
    spec.vllm_config.model_config.mrope_num_dims = 3
    spec.target.lm_head = SimpleNamespace(tp_size=4, parallel_mode=VocabParallelMode.FINE_GRAINED)
    spec.query_model = Mock()
    result = run_propose(spec, SimpleNamespace(num_reqs=0), dummy_run=True, is_profile=True)
    inputs = spec.query_model.call_args.kwargs
    assert inputs["positions"].shape == (3, spec.query_capacity * 6)
    assert not inputs["active"].any() and spec.idx_mapping.eq(-1).all()
    assert result.shape == (0, 5)


@pytest.mark.parametrize("fusion,width,rows", [("slot0", 6, 48), ("fuse012", 5, 40)])
def test_idle_rank_joins_the_shared_draft_graph_with_masked_rows(fusion, width, rows):
    spec = make_speculator(8, shared_vocab=True, fusion=fusion)
    spec._query_attention_state = Mock(return_value=({}, None))
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, rows, 8)
    spec.cudagraph_manager = SimpleNamespace(dispatch=Mock(return_value=desc), run_fullgraph=Mock())
    sync = SimpleNamespace(num_reqs=8, skip_drafts=False)
    batch = SimpleNamespace(num_reqs=0, query_start_loc=None, positions=None, idx_mapping=None)
    result = run_propose(
        spec,
        batch,
        attn_metadata={},
        slot_mappings={},
        dp_sync_state=copy(sync),
        dummy_run=True,
        num_speculative_tokens=0,
    )
    spec.cudagraph_manager.dispatch.assert_called_once_with(8, rows, uniform_token_count=width, num_active_loras=0)
    spec.cudagraph_manager.run_fullgraph.assert_called_once_with(desc)
    assert spec.active_requests.eq(False).all() and spec.input_buffers.is_padding.all()
    assert result.shape == (0, 5) and batch.num_reqs == 0


def test_shared_vocab_skip_and_local_warmup_do_not_launch_queries():
    spec = make_speculator(shared_vocab=True)
    spec.query_model = Mock()
    batch = SimpleNamespace(num_reqs=1)
    sync = SimpleNamespace(num_reqs=2, skip_drafts=True)
    assert run_propose(spec, batch, dp_sync_state=sync).eq(-1).all()
    assert run_propose(spec, batch, dummy_run=True).eq(-1).all()
    with skip_dp_coordination():
        local = SimpleNamespace(num_reqs=batch.num_reqs, skip_drafts=False)
        assert run_propose(spec, batch, dummy_run=True, dp_sync_state=local).eq(-1).all()
    with pytest.raises(RuntimeError, match="requires DP coordination"):
        run_propose(spec, batch)
    spec.query_model.assert_not_called()


def test_dfly_greedy_draft_routes_logits_through_lmhead_tp(monkeypatch):
    spec = object.__new__(dfly_speculator.AscendFlashDFlySpeculator)
    spec.num_query_per_req = 3
    spec.num_speculative_steps = 2
    spec.use_local_argmax_reduction = False
    spec.acceptance_estimator = None
    spec.draft_logits = None
    spec._lmhead_pad_size = 3
    spec._step_cols = torch.arange(2, dtype=torch.int32)
    spec.anchors = torch.tensor([0, 1])
    spec.idx_mapping = torch.arange(2)
    spec.temperature = torch.zeros(2)
    spec.seeds = torch.zeros(2, dtype=torch.int64)
    spec.target = torch.nn.Module()
    spec.target.embed_input_ids = lambda ids: ids.float().unsqueeze(1)
    spec.model = object.__new__(FlashDFlyDraft)
    torch.nn.Module.__init__(spec.model)
    spec.model.logit_correction = None

    class Layer(torch.nn.Module):
        def forward(self, positions, hidden, residual):
            return hidden, torch.zeros_like(hidden)

    spec.model.layers = torch.nn.ModuleList([Layer()])
    spec.model.norm = torch.nn.Identity()
    spec.model.query_width = 3
    monkeypatch.setattr(spec.model, "mtp_fusion", lambda embeddings, hidden: embeddings, raising=False)
    monkeypatch.setattr(spec.model, "hidden_correction", lambda hidden, previous: hidden, raising=False)
    logits = Mock(side_effect=lambda hidden: torch.cat((-hidden, hidden), dim=1))
    monkeypatch.setattr(spec.model, "compute_logits", logits)
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: True)
    monkeypatch.setattr(upstream_speculator, "greedy_argmax", lambda logits: logits.argmax(dim=-1))

    ids = torch.tensor([[8, 6, 5], [2, 3, 4]])
    result = torch.empty((2, 2), dtype=torch.int64)
    query = spec.model.create_query_model(spec.target, result, spec._sample_step)
    query(ids.flatten(), torch.arange(6), torch.zeros(2, 1), torch.tensor([True, False]))

    assert result.tolist() == [[1, 1], [-1, -1]]
    assert all(module is not spec.target for module in query.modules())
    assert [call.args[0].shape for call in logits.call_args_list] == [(3, 1), (3, 1)]


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="3D anchor fusion requires paired vLLM main")
def test_dfly_fusion_writes_only_the_first_anchor_slot(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.models.hy_v4_flash.dfly.dual_rms_concat",
        lambda a, b, norm_a, norm_b: torch.cat((norm_a(a), norm_b(b)), dim=-1),
    )
    monkeypatch.setattr(
        "vllm_ascend.models.hy_v4_flash.dfly.gated_residual",
        lambda anchor, branch, gate: anchor + branch * gate,
    )

    class Projection(torch.nn.Module):
        def forward(self, pair):
            return pair[..., :4] + pair[..., 4:], None

    fusion = DFlyFusion.__new__(DFlyFusion)
    torch.nn.Module.__init__(fusion)
    fusion.enorm = fusion.hnorm = torch.nn.Identity()
    fusion.eh_proj = Projection()
    fusion.gate = torch.tensor([1.0, 2.0, 3.0, 4.0])

    anchor = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)
    hidden = torch.full((2, 4), -1.0)
    original = anchor.clone()
    result = fusion(anchor, hidden)

    assert result is anchor
    expected_slot0 = original[:, 0] + (original[:, 0] + hidden) * fusion.gate
    torch.testing.assert_close(anchor[:, 0], expected_slot0)
    torch.testing.assert_close(anchor[:, 1:], original[:, 1:])


@pytest.mark.parametrize("width", range(1, 8))
@pytest.mark.parametrize("local", [False, True])
def test_fuse012_anchor_and_previous_token_drive_corrected_logits(monkeypatch, width, local):
    from vllm_ascend.models.hy_v4_flash import dfly21

    if local:
        monkeypatch.setattr(dfly21, "_can_use_local_head", lambda *_: True)
    monkeypatch.setattr(
        "vllm_ascend.models.hy_v4_flash.dfly21.dual_rms_concat",
        lambda a, b, norm_a, norm_b: torch.cat((norm_a(a), norm_b(b)), dim=-1),
    )

    class Projection(torch.nn.Module):
        def forward(self, pair):
            return pair.sum(dim=-1, keepdim=True), None

    class Correction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.slot_scale = torch.ones(width, dtype=torch.float64)
            self.slot_scale[0] = 3
            self.out_proj = torch.tensor([[0.0], [1.0]])

        def forward(self, hidden, previous):
            return previous

    fusion = DFlyFusion012.__new__(DFlyFusion012)
    torch.nn.Module.__init__(fusion)
    fusion.enorm = fusion.hnorm = torch.nn.Identity()
    fusion.eh_proj = Projection()
    fusion.gates = torch.arange(1, 4).float().view(3, 1)
    draft: Any = Fuse012DFlyDraft.__new__(Fuse012DFlyDraft)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(hidden_size=1, dfly_logit_correction_rank=1)
    draft.query_width = width
    draft.mtp_fusion = fusion
    draft.logit_correction = Correction()
    draft.logits_processor = lambda weight, x, **kwargs: torch.nn.functional.linear(x, weight)
    monkeypatch.setattr(draft, "forward", lambda embeddings, positions: embeddings)
    monkeypatch.setattr(draft, "confidence_head", lambda hidden, latent: latent[:, 0] / 2, raising=False)
    target = torch.nn.Module()
    target.lm_head = torch.tensor([[1.0], [0.0]])
    draft.bind_lm_head(target.lm_head)
    target.embed_input_ids = lambda ids: ids.float().unsqueeze(-1)
    logits = []

    def sample(step, features):
        if local:
            assert isinstance(features, dfly21.LocalHeadInputs)
            assert features.hidden.is_contiguous() and features.hidden.dtype == torch.float32
        else:
            assert features.dtype == torch.float32
        logits.append(draft.compute_logits(features))
        return logits[step].argmax(-1)

    ids = torch.zeros(2, width, dtype=torch.int64)
    ids[:, 0] = 2
    tokens = torch.empty_like(ids)
    confidence = torch.empty_like(tokens, dtype=torch.float32)
    query = draft.create_query_model(target, tokens, sample, confidence)
    query(ids.flatten(), torch.arange(ids.numel()), torch.ones(2, 1), torch.tensor([True, False]))
    # Anchor + (anchor + target) * gate, then two masks with their own gates.
    expected = torch.tensor([[5, 6], [6, 1], [9, 0]] + [[0, 0]] * 4, dtype=torch.float32)
    torch.testing.assert_close(torch.stack(logits)[:, 0], expected[:width])
    assert tokens[0].tolist() == [1] + [0] * (width - 1)
    assert tokens[1].eq(-1).all() and confidence[1].eq(0).all()
    assert confidence[0].tolist() == ([3.0, 0.5] + [0.0] * 5)[:width]


def test_fuse012_shared_head_preserves_bf16_inputs_and_keeps_correction_local():
    def project(head, x, *, skip_gather=False):
        # HCCL all-gather requires contiguous input for each LM-head TP projection.
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        return head(x)

    draft: Any = Fuse012DFlyDraft.__new__(Fuse012DFlyDraft)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(hidden_size=2, dfly_logit_correction_rank=2)
    draft.logits_processor = project
    target_head = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    draft.logit_correction = torch.nn.Module()
    draft.logit_correction.out_proj = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        target_head.weight.copy_(torch.eye(2))
        draft.logit_correction.out_proj.weight.copy_(torch.eye(2).flip(0))
    draft.bind_lm_head(target_head)
    features = torch.tensor([[1.0, 0.3, 0.7, 2.0, 0.5], [0.5, 2.0, 3.0, 1.0, 0.25]], dtype=torch.bfloat16)
    expected = features[:, :2].float() + features[:, 4:].float() * features[:, 2:4].flip(-1).float()
    torch.testing.assert_close(draft.compute_logits(features), expected, rtol=0, atol=0)
    assert list(draft.state_dict()) == ["logit_correction.out_proj.weight"]


@pytest.mark.parametrize(
    "mismatch", [None, "shard_indices", "num_embeddings_padded", "org_vocab_size", "output_gather_group"]
)
def test_fuse012_shares_communication_only_for_aligned_vocabularies(monkeypatch, mismatch):
    from vllm_ascend.models.hy_v4_flash import dfly21 as fusion

    def shard(weight):
        head = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        head.weight.data.copy_(weight)
        head.parallel_mode = VocabParallelMode.FINE_GRAINED
        head.tp_size, head.tp_rank = 2, 0
        head.org_vocab_size, head.num_embeddings_padded = 3, 4
        head.shard_indices = (0, 2)
        head.output_gather_group = None
        return head

    class Processor:
        org_vocab_size = 3

        def __call__(self, head, rows, *, skip_gather=False):
            assert rows.is_contiguous()
            scores = head(rows)
            return scores if skip_gather else torch.cat((scores, scores), dim=1)[:, :3]

    head = shard(torch.eye(2))
    correction = shard(torch.tensor([[1.0], [-1.0]]))
    draft: Any = Fuse012DFlyDraft.__new__(Fuse012DFlyDraft)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(hidden_size=2, dfly_logit_correction_rank=1)
    draft.bind_lm_head(head)
    monkeypatch.setattr(draft, "logit_correction", SimpleNamespace(out_proj=correction), raising=False)
    draft.logits_processor = Processor()
    if mismatch is not None:
        setattr(correction, mismatch, object())
    rows = torch.tensor([[1.0, 2.0, 3.0, 0.5], [0.0, 0.0, 0.0, 0.0]])
    remote = torch.tensor([[2.0, 3.0, 4.0, 2.0], [0.0, 0.0, 0.0, 0.0]])
    gather = Mock(return_value=torch.cat((rows, remote)))
    exchange = Mock(side_effect=lambda scores, *_: torch.cat((scores[:2], scores[:2]), dim=1))
    monkeypatch.setattr(fusion, "gather_lm_head_hidden_states", gather)
    monkeypatch.setattr(fusion, "gather_lm_head_outputs", exchange)
    actual = draft.compute_logits(rows)
    torch.testing.assert_close(actual, torch.tensor([[2.5, 0.5, 2.5], [0.0, 0.0, 0.0]]), rtol=0, atol=0)
    if mismatch is None:
        gather.assert_called_once_with(rows)
        exchange.assert_called_once()
        torch.testing.assert_close(
            exchange.call_args.args[0], torch.tensor([[2.5, 0.5], [0.0, 0.0], [10.0, -5.0], [0.0, 0.0]])
        )
    else:
        gather.assert_not_called()
        exchange.assert_not_called()


@pytest.mark.parametrize("unpacked", [False, True])
def test_fuse012_local_inputs_preserve_sampling(monkeypatch, unpacked):
    from vllm_ascend.models.hy_v4_flash.dfly21 import LocalHeadInputs

    spec = make_speculator(shared_vocab=False)
    spec.draft_logits = None
    spec.use_local_argmax_reduction = False
    spec.acceptance_estimator = None
    spec.anchors = torch.zeros(2, dtype=torch.int64)
    spec.idx_mapping = torch.arange(2)
    spec.temperature = torch.zeros(2)
    spec.seeds = torch.zeros(2, dtype=torch.int64)
    spec._step_cols = torch.arange(5, dtype=torch.int32)
    spec.model = Fuse012DFlyDraft.__new__(Fuse012DFlyDraft)
    torch.nn.Module.__init__(spec.model)
    head = torch.nn.Linear(2, 2, bias=False)
    spec.model.bind_lm_head(head)
    monkeypatch.setattr(spec.model, "logit_correction", SimpleNamespace(out_proj=head), raising=False)
    monkeypatch.setattr(spec.model, "logits_processor", lambda module, x, **kwargs: x, raising=False)
    spec.model.config = SimpleNamespace(hidden_size=2, dfly_logit_correction_rank=2)
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(upstream_speculator, "greedy_argmax", lambda logits: logits.argmax(dim=-1))
    inputs = LocalHeadInputs(torch.eye(2), torch.eye(2).flip(0), torch.tensor([[2.0], [0.0]]))
    features = inputs if unpacked else torch.cat(inputs, dim=-1)
    assert spec._sample_step(0, features).tolist() == [1, 1]

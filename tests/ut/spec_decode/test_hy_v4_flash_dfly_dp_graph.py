# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly model APIs require paired vLLM main")

if not vllm_version_is("0.34.0"):
    from vllm.models.hy_v4.common import dfly_speculator as upstream_dfly
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.spec_decode import speculator as upstream_speculator

    from vllm_ascend.models.hy_v4_flash.dfly import FlashDFlyDraft, FlashDFlyQueryAdapter
    from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
    from vllm_ascend.worker.v2.spec_decode import lmhead_tp_utils
    from vllm_ascend.worker.v2.spec_decode.dfly import aclgraph as dfly_aclgraph
    from vllm_ascend.worker.v2.spec_decode.dfly import speculator as dfly_speculator
    from vllm_ascend.worker.v2.spec_decode.dfly import target_reuse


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
            k["draft_idx_mapping"][request] = state if active else -1
            k["seq_lens"][request] = (anchor if active else 0) + width
            k["target_hidden_out"][request] = k["target_hidden"][source] if real else 0
            if real:
                k["out_temperature"][state] = k["temperature"][state]
                k["out_seeds"][state] = k["seeds"][state]
            if k["mrope_positions"] is not None:
                delta = k["mrope_delta"][state] if real else 0
                k["mrope_positions"][:, span] = k["positions"][span] + delta if active else 0
        k["query_start_loc"][: batch + 1] = torch.arange(batch + 1) * width

    monkeypatch.setattr(upstream_dfly, "prepare_dfly_inputs", prepare)
    monkeypatch.setattr(target_reuse, "prepare_scratch_storage", lambda *args: None)


def make_speculator(capacity=3):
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
    spec.speculative_config = SimpleNamespace(enforce_eager=False, draft_parallel_config=copy(parallel))
    spec.dp_size = 4
    spec.max_num_reqs = capacity
    spec.max_num_tokens = capacity * 6
    spec.num_query_per_req = 6
    spec.num_speculative_steps = 5
    spec.hidden_size = 4
    spec.device = torch.device("cpu")
    spec.dtype = torch.bfloat16
    spec.cudagraph_manager = None
    spec.model_state = SimpleNamespace(rope_state=None)
    spec.offsets = torch.arange(6)
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(spec.max_num_tokens, dtype=torch.int32),
        positions=torch.zeros(spec.max_num_tokens, dtype=torch.long),
        is_padding=torch.zeros(spec.max_num_tokens, dtype=torch.bool),
        query_start_loc=torch.zeros(capacity + 1, dtype=torch.int32),
        seq_lens=torch.zeros(capacity, dtype=torch.int32),
    )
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
    spec.model = torch.nn.Identity()
    spec.model.config = SimpleNamespace(
        mask_token_id=99, target_index_topk=4, context_local_window=2, target_index_layer=[0], target_kv_layers=[0]
    )
    spec.model.query_width = 6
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
        spec.target, spec.model, spec.vllm_config, spec.max_num_tokens, spec.query_capacity, spec.device
    )
    source.topk_snapshot.copy_(torch.tensor([1, 2, -1, 500]).repeat(spec.max_num_tokens, 1))
    spec._storage_validated = False
    spec._real_num_reqs = None
    return spec


def test_draft_config_isolated_from_target_for_loading_and_execution(monkeypatch):
    target = make_speculator()
    draft_model_config = SimpleNamespace(name="draft")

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
    assert spec._draft_vllm_config.model_config is draft_model_config
    assert spec._draft_vllm_config.parallel_config is not target.speculative_config.draft_parallel_config
    assert spec._draft_vllm_config.parallel_config.is_moe_model is False
    assert spec._draft_vllm_config.parallel_config.enable_expert_parallel is False
    assert target.vllm_config.parallel_config.is_moe_model is True
    assert target.speculative_config.draft_parallel_config.is_moe_model is True


def target_inputs(spec, batch):
    ends = torch.arange(batch + 1, dtype=torch.int32) * 6
    positions = torch.arange(batch * 6) + 10
    return dfly_speculator.DFlyProposeInputs(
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


def prepare_state(spec, padded_batch, inputs=None, num_reqs=0, target=None):
    with spec.reuse.use_target_metadata(target):
        spec._prepare_query(inputs, num_reqs, padded_batch)
    return spec.reuse.metadata


def test_graph_eligibility_for_shared_head(monkeypatch):
    spec = make_speculator()
    spec.target.lm_head = SimpleNamespace(tp_size=4, parallel_mode=VocabParallelMode.FINE_GRAINED)
    monkeypatch.setattr(
        dfly_aclgraph.CudaGraphManager, "__init__", lambda self, *a, **kw: setattr(self, "pool", "shared-pool")
    )
    spec.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    assert spec.cudagraph_manager.pool == "shared-pool"


def test_reuse_preserves_captured_views_across_batch_changes():
    spec = make_speculator(4)
    source = spec.target.model.layers[0].self_attn
    spec.model.layers[0].self_attn.bind_target.assert_called_once_with(source)
    spec.reuse.validate_storage()
    captured = prepare_state(spec, 4)["draft.0"]
    pointers = (captured.block_table.data_ptr(), captured.indices.data_ptr(), captured.query_positions.data_ptr())
    # One replay lifecycle: shrink and grow the real batch while the captured
    # allocation stays fixed. Separate isolated calls cannot catch stale rows.
    for batch, page in [(4, 7), (1, 11), (3, 19)]:
        target = {"target.0": SimpleNamespace(block_table_tensor=torch.full((batch, 16), page, dtype=torch.int32))}
        current = prepare_state(spec, 4, target_inputs(spec, batch), batch, target)["draft.0"]
        assert pointers == (
            current.block_table.data_ptr(),
            current.indices.data_ptr(),
            current.query_positions.data_ptr(),
        )
        assert captured.block_table[:batch].eq(page).all() and captured.block_table[batch:].eq(0).all()
        assert captured.indices[batch:].eq(-1).all()
        for request in range(batch):
            anchor = int(spec.anchors[request])
            history = [value if 0 <= value < anchor - 2 else -1 for value in [1, 2, -1, 500]]
            for query in range(6):
                expected = history + [max(anchor - 2, -1), max(anchor - 1, -1)]
                expected += [anchor + key if key <= query else -1 for key in range(6)]
                assert captured.indices[request, query].tolist() == expected
    assert spec.reuse.target_metadata is None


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

    def model(count, attention, slots, mode):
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
    monkeypatch.setattr(dfly_aclgraph, "model_capture_wrapper", lambda *args: nullcontext())
    monkeypatch.setattr(dfly_aclgraph.CudaGraphManager, "capture", capture)
    monkeypatch.setattr(torch.npu, "Stream", lambda *, device: "vocab-capture-stream", raising=False)
    spec._requires_dp_vocab_sync = lambda: True
    spec.reuse.builder.build = metadata
    spec._run_query_model = model
    manager = object.__new__(dfly_aclgraph.DFlyAclGraphManager)
    manager.speculator, manager.device = spec, spec.device
    manager.needs_capture = lambda: True
    spec.cudagraph_manager = manager
    spec.capture()
    assert calls == ["metadata", "warmup", "metadata", "model"]


def test_propose_refreshes_captured_inputs_before_replay():
    spec = make_speculator(4)
    inputs = target_inputs(spec, 2)
    target = {"target.0": SimpleNamespace(block_table=torch.ones(2, 16, dtype=torch.int32))}
    batch = SimpleNamespace(
        num_reqs=2,
        query_start_loc=inputs.query_start_loc,
        positions=inputs.positions,
        idx_mapping=inputs.idx_mapping,
        seq_lens_cpu_upper_bound=torch.zeros(2, dtype=torch.int32),
    )
    captured = prepare_state(spec, 4)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4)

    def replay(descriptor):
        assert descriptor is desc
        assert spec.source_rows[:2].tolist() == [5, 10]
        assert spec.input_buffers.input_ids[:12:6].tolist() == [1002, 1000]
        assert captured["draft.0"].block_table[:2].eq(1).all()
        assert captured["draft.0"].indices[2:].eq(-1).all()

    spec.cudagraph_manager = SimpleNamespace(
        dispatch=lambda *args, **kwargs: desc, run_fullgraph=Mock(side_effect=replay)
    )
    run_propose(
        spec,
        batch,
        attn_metadata=target,
        last_hidden_states=inputs.last_hidden_states,
        num_sampled=inputs.num_sampled,
        num_rejected=inputs.num_rejected,
        last_sampled=inputs.last_sampled,
        temperature=spec.temperature,
        seeds=spec.seeds,
    )
    spec.cudagraph_manager.run_fullgraph.assert_called_once()


def test_query_failure_restores_attention_and_temporary_state(monkeypatch):
    spec = make_speculator()
    prior_context = object()
    spec.model.layers[0].self_attn.context = prior_context
    spec._real_num_reqs, spec._lmhead_pad_size = 3, 17
    inputs = target_inputs(spec, 1)
    target = {"target.0": SimpleNamespace(block_table=torch.ones(1, 16, dtype=torch.int32))}
    batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc=inputs.query_start_loc,
        positions=inputs.positions,
        idx_mapping=inputs.idx_mapping,
        seq_lens_cpu_upper_bound=torch.zeros(1, dtype=torch.int32),
    )

    @contextmanager
    def context(attention, config, **kwargs):
        assert config is spec._draft_vllm_config
        yield

    def fail(**kwargs):
        assert spec.model.layers[0].self_attn.context is spec.reuse.metadata["draft.0"]
        assert spec._real_num_reqs == 1 and spec._lmhead_pad_size == 1
        raise RuntimeError("query failed")

    monkeypatch.setattr(upstream_dfly, "set_forward_context", context)
    spec.query_model = fail
    with pytest.raises(RuntimeError, match="query failed"):
        run_propose(
            spec,
            batch,
            attn_metadata=target,
            last_hidden_states=inputs.last_hidden_states,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            temperature=spec.temperature,
            seeds=spec.seeds,
        )
    assert spec.model.layers[0].self_attn.context is prior_context
    assert spec.reuse.target_metadata is None and spec._real_num_reqs == 3
    assert spec.cudagraph_manager is None and spec._lmhead_pad_size == 17


def test_memory_profile_keeps_mrope_shape_before_attention_binding():
    spec = make_speculator()
    spec.vllm_config.model_config.uses_mrope = True
    spec.vllm_config.model_config.mrope_num_dims = 3
    spec._requires_dp_vocab_sync = lambda: True
    seen = []
    spec.target.embed_input_ids = lambda ids: torch.zeros(ids.numel(), spec.hidden_size)
    spec.model.forward = lambda embeddings, positions: seen.append(positions.shape)
    result = run_propose(spec, SimpleNamespace(num_reqs=0), dummy_run=True, is_profile=True)
    assert seen == [torch.Size([3, spec.query_capacity * 6])]
    assert result.shape == (0, 5)


def test_idle_rank_joins_the_shared_draft_graph_with_masked_rows():
    spec = make_speculator(8)
    spec._requires_dp_vocab_sync = lambda: True
    spec._query_attention_state = Mock(return_value=({}, None))
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 48, 8)
    spec.cudagraph_manager = SimpleNamespace(dispatch=Mock(return_value=desc), run_fullgraph=Mock())
    sync = SimpleNamespace(num_reqs=8, skip_drafts=False)
    spec._coordinated_draft_dp_sync = sync
    result = run_propose(
        spec,
        SimpleNamespace(num_reqs=0),
        attn_metadata={},
        slot_mappings={},
        dp_sync_state=sync,
        dummy_run=True,
        num_speculative_tokens=0,
    )
    spec.cudagraph_manager.dispatch.assert_called_once_with(8, 48, uniform_token_count=6, num_active_loras=0)
    spec.cudagraph_manager.run_fullgraph.assert_called_once_with(desc)
    assert spec.active_requests.eq(False).all() and spec.input_buffers.is_padding.all()
    assert result.shape == (0, 5)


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
    spec.target.lm_head = torch.nn.Linear(1, 2)
    spec.target.embed_input_ids = lambda ids: ids.float().unsqueeze(1)
    spec.model = object.__new__(FlashDFlyDraft)
    torch.nn.Module.__init__(spec.model)

    class Layer(torch.nn.Module):
        def forward(self, positions, hidden, residual):
            return hidden, torch.zeros_like(hidden)

    spec.model.layers = torch.nn.ModuleList([Layer()])
    spec.model.norm = torch.nn.Identity()
    spec.model.query_width = 3
    spec.model.mtp_fusion = lambda embeddings, hidden: embeddings
    spec.model.hidden_correction = lambda hidden, previous: hidden
    spec.model.bind_lm_head(spec.target.lm_head)
    spec.model.compute_logits = Mock(side_effect=lambda hidden: torch.cat((-hidden, hidden), dim=1))
    monkeypatch.setattr(lmhead_tp_utils, "lmhead_tp_enable", lambda: True)
    monkeypatch.setattr(upstream_speculator, "greedy_argmax", lambda logits: logits.argmax(dim=-1))

    ids = torch.tensor([[8, 6, 5], [2, 3, 4]])
    result = torch.empty((2, 2), dtype=torch.int64)
    query = dfly_speculator.HYV4DFlyQueryModel(
        FlashDFlyQueryAdapter(spec.model, spec.target), result, spec._sample_step
    )
    query(ids.flatten(), torch.arange(6), torch.zeros(2, 1), torch.tensor([True, False]))

    assert result.tolist() == [[1, 1], [-1, -1]]
    assert all(module is not spec.target for module in query.modules())
    assert [call.args[0].shape for call in spec.model.compute_logits.call_args_list] == [(3, 1), (3, 1)]

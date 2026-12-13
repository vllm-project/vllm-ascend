# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.models.hy_v4.common import dfly_speculator as upstream_dfly
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode import speculator as upstream_speculator

from vllm_ascend.models.hy_v4_flash.dfly import FlashDFlyDraft, FlashDFlyQueryAdapter
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode import lmhead_tp_utils
from vllm_ascend.worker.v2.spec_decode.dfly import aclgraph as dfly_aclgraph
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
        model_config=SimpleNamespace(max_model_len=256),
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
    spec.model.config = SimpleNamespace(mask_token_id=99, target_index_topk=4, context_local_window=2)
    spec.model.layers = [SimpleNamespace(self_attn=SimpleNamespace(layer_name="draft.0", context=None))]
    spec.kv_layers = (SimpleNamespace(layer_name="target.0", kv_cache=torch.zeros(1, 1, 16, 576)),)
    spec.index_layers = (SimpleNamespace(topk_snapshot=torch.tensor([1, 2, -1, 500]).repeat(spec.max_num_tokens, 1)),)
    spec._init_query_buffers()
    spec.reuse = dfly_speculator._C8TargetReuse(spec)
    spec._storage_validated = False
    spec._real_num_reqs = None
    spec._target_metadata = None
    return spec


@pytest.mark.parametrize("table_field", ["block_table", "block_table_tensor"])
def test_query_state_accepts_target_and_common_attention_metadata(table_field):
    spec = make_speculator()
    spec.active_requests[:2] = True
    spec.source_rows[:2] = torch.tensor([1, 0])
    spec.anchors[:2] = torch.tensor([8, 4])
    table = torch.arange(48, dtype=torch.int32).view(3, 16)
    desc = BatchExecutionDescriptor(num_tokens=18, num_reqs=3, cg_mode=CUDAGraphMode.FULL)
    metadata = {"target.0": SimpleNamespace(**{table_field: table})}
    actual = spec._build_attention_state(desc.num_tokens, 2, metadata)["draft.0"]
    torch.testing.assert_close(actual.block_table[:2], table[:2])
    assert actual.block_table[2].eq(0).all()
    expected = dfly_speculator.build_reuse_indices(
        spec.index_layers[0].topk_snapshot[spec.source_rows[:2]], spec.anchors[:2], 6, 2, spec.active_requests[:2]
    )
    torch.testing.assert_close(actual.indices[:2], expected)
    assert actual.indices[2].eq(-1).all()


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


@pytest.mark.parametrize(
    "case,expected",
    [
        ("default", True),
        ("single_dp_tp4", True),
        ("fine_head", True),
        ("exchange", True),
        *[
            (f"{owner}:{field}", False)
            for owner in ("target", "draft")
            for field in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        ],
        *[
            (case, False)
            for case in ("standard_head", "embedding", "reduce", "draft_linear", "eager", "no_graphs", "no_sizes")
        ],
    ],
)
def test_graph_eligibility(monkeypatch, case, expected):
    spec = make_speculator()
    mode = CUDAGraphMode.FULL_DECODE_ONLY
    if ":" in case:
        owner, field = case.split(":")
        parallel = (
            spec.vllm_config.parallel_config if owner == "target" else spec.speculative_config.draft_parallel_config
        )
        setattr(parallel, field, 2)
    elif case == "single_dp_tp4":
        spec.dp_size = spec.vllm_config.parallel_config.data_parallel_size = 1
        spec.vllm_config.parallel_config.tensor_parallel_size = 4
    elif case == "fine_head":
        spec.target.lm_head = SimpleNamespace(tp_size=4, parallel_mode=VocabParallelMode.FINE_GRAINED)
    elif case == "exchange":
        spec.target.model.embed_tokens = SimpleNamespace(tp_size=4, token_exchange_group=SimpleNamespace(world_size=4))
    elif case == "standard_head":
        spec.target.lm_head.tp_size = 4
    elif case == "embedding":
        spec.target.model.embed_tokens.tp_size = 4
    elif case == "reduce":
        spec.target.model.embed_tokens.output_reduce_group = SimpleNamespace(world_size=4)
    elif case == "draft_linear":
        spec.model.tp_size = 2
    elif case == "eager":
        spec.speculative_config.enforce_eager = True
    elif case == "no_graphs":
        mode = CUDAGraphMode.NONE
    elif case == "no_sizes":
        spec.vllm_config.compilation_config.decode_cudagraph_capture_request_sizes = []
    monkeypatch.setattr(
        dfly_aclgraph.CudaGraphManager, "__init__", lambda self, *a, **kw: setattr(self, "pool", "shared-pool")
    )
    spec.init_cudagraph_manager(mode)
    assert (spec.cudagraph_manager is not None) is expected
    if expected:
        assert spec.cudagraph_manager.pool == "shared-pool"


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


def test_c8_metadata_buffers_survive_batch_shrink_and_keep_padding_invalid():
    spec = make_speculator(4)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4)
    captured = spec._build_attention_state(desc.num_tokens, 0, None)["draft.0"]
    pointers = (captured.block_table.data_ptr(), captured.indices.data_ptr(), captured.query_positions.data_ptr())
    for batch, page in [(4, 7), (1, 11), (3, 19)]:
        inputs = target_inputs(spec, batch)
        target = {"target.0": SimpleNamespace(block_table=torch.full((batch, 16), page, dtype=torch.int32))}
        spec._target_metadata = target
        spec._prepare_query(inputs, batch, 4)
        current = spec._build_attention_state(desc.num_tokens, batch, target)["draft.0"]
        assert pointers == (
            current.block_table.data_ptr(),
            current.indices.data_ptr(),
            current.query_positions.data_ptr(),
        )
        # Inspect the original capture views, not the newly returned objects.
        assert captured.block_table[:batch].eq(page).all()
        assert captured.block_table[batch:].eq(0).all()
        assert captured.indices[batch:].eq(-1).all()
        for request in range(batch):
            anchor = int(spec.anchors[request])
            expected_history = [value if 0 <= value < anchor - 2 else -1 for value in [1, 2, -1, 500]]
            for query in range(6):
                expected = expected_history + [max(anchor - 2, -1), max(anchor - 1, -1)]
                expected += [anchor + key if key <= query else -1 for key in range(6)]
                assert captured.indices[request, query].tolist() == expected


@pytest.mark.parametrize("sync_vocab", [False, True])
def test_capture_prepares_metadata_outside_model_graph(monkeypatch, sync_vocab):
    spec = make_speculator()
    state = {"switched": False, "in_graph": False}
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 18, 3)
    calls = []

    @contextmanager
    def switch():
        state["switched"] = True
        yield
        state["switched"] = False

    prepare = spec._prepare_query
    metadata = spec._build_attention_state

    def checked_prepare(*args):
        assert not state["in_graph"]
        calls.append("prepare")
        return prepare(*args)

    def checked_metadata(*args):
        assert not state["in_graph"]
        calls.append("metadata")
        return metadata(*args)

    def model(count, attention, slots, mode):
        assert state["switched"]
        assert state["in_graph"] == (mode == CUDAGraphMode.FULL)
        assert count == 18 and mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
        assert attention["draft.0"].indices.eq(-1).all()
        assert spec.input_buffers.is_padding[:count].all()
        calls.append("model" if mode == CUDAGraphMode.FULL else "warmup")

    def capture(manager, factory, *, progress_bar_desc, stream):
        assert state["switched"]
        assert stream == ("vocab-capture-stream" if sync_vocab else None)
        forward = factory(desc)
        forward(CUDAGraphMode.NONE)
        forward = factory(desc)
        state["in_graph"] = True
        forward(CUDAGraphMode.FULL)
        state["in_graph"] = False

    monkeypatch.setattr(dfly_aclgraph, "communicator_switch", switch)
    monkeypatch.setattr(dfly_aclgraph, "model_capture_wrapper", lambda *args: nullcontext())
    monkeypatch.setattr(dfly_aclgraph.CudaGraphManager, "capture", capture)
    monkeypatch.setattr(torch.npu, "Stream", lambda *, device: "vocab-capture-stream", raising=False)
    spec._requires_dp_vocab_sync = lambda: sync_vocab
    spec._prepare_query = checked_prepare
    spec._build_attention_state = checked_metadata
    spec._run_query_model = model
    manager = object.__new__(dfly_aclgraph.DFlyAclGraphManager)
    manager.speculator = spec
    manager.device = spec.device
    manager.needs_capture = lambda: True
    spec.cudagraph_manager = manager
    spec.capture()
    assert calls == ["prepare", "metadata", "warmup", "prepare", "metadata", "model"]


@pytest.mark.parametrize("fullgraph", [False, True])
def test_propose_prepares_current_inputs_before_execution(monkeypatch, fullgraph):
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
    seen = []

    def check(count, metadata, slots, mode):
        assert count == (24 if fullgraph else 12)
        assert spec.source_rows[:2].tolist() == [5, 10]
        assert spec.input_buffers.input_ids[:12:6].tolist() == [1002, 1000]
        assert metadata["draft.0"].block_table[:2].eq(1).all()
        seen.append(mode)

    spec._run_query_model = check
    if fullgraph:
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4)
        # Actual FULL replay reads the persistent views established at capture.
        metadata = spec._build_attention_state(desc.num_tokens, 0, None)
        spec.cudagraph_manager = SimpleNamespace(
            dispatch=lambda *args, **kwargs: desc,
            run_fullgraph=lambda desc: check(desc.num_tokens, metadata, None, desc.cg_mode),
        )
    spec.propose(
        batch,
        target,
        None,
        inputs.last_hidden_states,
        None,
        inputs.num_sampled,
        inputs.num_rejected,
        inputs.last_sampled,
        None,
        spec.temperature,
        spec.seeds,
    )
    assert seen == [CUDAGraphMode.FULL if fullgraph else CUDAGraphMode.NONE]


def test_query_model_installs_and_clears_context_on_failure(monkeypatch):
    spec = make_speculator()
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 18, 3)
    spec._prepare_query(None, 0, 3)
    metadata = spec._build_attention_state(desc.num_tokens, 0, None)

    @contextmanager
    def context(attention, config, **kwargs):
        assert config is spec._draft_vllm_config
        assert kwargs["is_padding"].all()
        yield

    def fail(*args):
        assert spec.model.layers[0].self_attn.context is metadata["draft.0"]
        raise RuntimeError("query failed")

    monkeypatch.setattr(upstream_dfly, "set_forward_context", context)
    spec.query_model = lambda **kwargs: fail()
    with pytest.raises(RuntimeError, match="query failed"):
        spec._run_query_model(18, metadata, None, CUDAGraphMode.NONE)
    assert spec.model.layers[0].self_attn.context is None


def test_propose_rejects_query_block_beyond_capacity():
    spec = make_speculator()
    with pytest.raises(ValueError, match="exceeds"):
        spec.propose(SimpleNamespace(num_reqs=4), None, None, None, None, None, None, None, None, None, None)


@pytest.mark.parametrize("batch,num_speculative_tokens", [(0, None), (2, 0)])
def test_empty_or_disabled_drafting_does_not_read_inputs(batch, num_speculative_tokens):
    spec = make_speculator()
    spec.draft_tokens.fill_(42)
    result = spec.propose(
        SimpleNamespace(num_reqs=batch),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        num_speculative_tokens=num_speculative_tokens,
    )
    assert result.shape == (batch, 5)
    assert result.eq(-1).all()


@pytest.mark.parametrize("sync_vocab", [False, True])
@pytest.mark.parametrize("batch", [0, 2])
def test_memory_profile_keeps_mrope_shape_before_attention_binding(sync_vocab, batch):
    spec = make_speculator()
    spec.vllm_config.model_config.uses_mrope = True
    spec.vllm_config.model_config.mrope_num_dims = 3
    spec._requires_dp_vocab_sync = lambda: sync_vocab
    assert spec.mrope_positions is None
    observed = []
    spec.target.embed_input_ids = lambda ids: torch.zeros(ids.numel(), spec.hidden_size)
    spec.model.forward = lambda embeddings, positions: observed.append(positions.shape)
    result = spec.propose(
        SimpleNamespace(num_reqs=batch),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        dummy_run=True,
        is_profile=True,
    )
    expected_batch = spec.query_capacity if sync_vocab else batch
    assert observed == ([torch.Size([3, expected_batch * 6])] if expected_batch else [])
    assert result.eq(-1).all()


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
def test_idle_vocab_replica_uses_the_same_draft_bucket_and_masks_output(mode):
    spec = make_speculator(4)
    spec._requires_dp_vocab_sync = Mock(return_value=True)
    spec._query_attention_state = Mock(return_value=({}, None))
    spec._run_query_model = Mock()
    spec.cudagraph_manager = Mock()
    desc = BatchExecutionDescriptor(mode, 24, 4)
    spec.cudagraph_manager.dispatch.return_value = desc

    result = spec.propose(
        input_batch=SimpleNamespace(num_reqs=1),
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=None,
        aux_hidden_states=None,
        num_sampled=None,
        num_rejected=None,
        last_sampled=None,
        next_prefill_tokens=None,
        temperature=None,
        seeds=None,
        dp_sync_state=SimpleNamespace(num_reqs=4, skip_drafts=False),
        dummy_run=True,
        num_speculative_tokens=0,
    )

    spec.cudagraph_manager.dispatch.assert_called_once_with(4, 24, uniform_token_count=6, num_active_loras=0)
    assert spec.active_requests.eq(False).all()
    assert spec.input_buffers.is_padding.all()
    if mode == CUDAGraphMode.FULL:
        spec.cudagraph_manager.run_fullgraph.assert_called_once_with(desc)
        spec._run_query_model.assert_not_called()
    else:
        spec.cudagraph_manager.run_fullgraph.assert_not_called()
        spec._run_query_model.assert_called_once_with(24, {}, None, CUDAGraphMode.NONE)
    assert result.tolist() == [[-1] * 5]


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

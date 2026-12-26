# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production host control flow without loading CANN or an NPU plugin."""

import ast
import runpy
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
MODEL = ROOT / "models/deepseek_v41"
TREE = ROOT / "worker/v2/spec_decode/tree"


def host_function(path, name, **bindings):
    """Load one real method from a module whose top-level imports initialize hardware."""
    module = ast.parse(path.read_text(encoding="utf-8"))
    (method,) = [node for node in ast.walk(module) if isinstance(node, ast.FunctionDef) and node.name == name]
    exec(compile(ast.Module([method], []), str(path), "exec"), bindings)
    return bindings[name]


@pytest.mark.parametrize("budget", [7, 15, 31])
def test_tree_sampler_and_grammar_use_verification_width(monkeypatch, budget):
    configure = host_function(TREE.parents[1] / "model_runner.py", "_configure_tree_sampling")
    shape = runpy.run_path(str(TREE / "shape.py"))["TreeShape"](7, budget, 8)
    rejection = Mock()
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler", NS(TreeRejectionSampler=rejection)
    )
    runner = NS(
        ascend_config=NS(tree_spec_decode=NS(enabled=True)),
        speculator=NS(tree_shape=shape),
        speculative_config=NS(num_speculative_tokens=7),
        num_speculative_steps=7,
        decode_query_len=8,
        sampler=NS(num_speculative_tokens=8),
        structured_outputs_worker=NS(mask_stride=8),
        batch_sharder=object(),
        device="cpu",
    )
    configure(runner)
    assert runner.decode_query_len == runner.structured_outputs_worker.mask_stride == budget + 1
    assert runner.sampler.num_speculative_tokens == budget + 1
    assert runner.batch_sharder is None
    assert runner.num_speculative_steps == runner.speculative_config.num_speculative_tokens == 7
    rejection.assert_called_once_with(runner.sampler, runner.speculative_config, "cpu")
    # Reinitialization without a grammar worker must still restore the target width.
    del runner.structured_outputs_worker
    runner.sampler = NS(num_speculative_tokens=8)
    runner.decode_query_len = 8
    configure(runner)
    assert runner.sampler.num_speculative_tokens == runner.decode_query_len == budget + 1


def test_linear_sampling_width_unchanged():
    configure = host_function(TREE.parents[1] / "model_runner.py", "_configure_tree_sampling")
    runner = NS(
        ascend_config=NS(tree_spec_decode=NS(enabled=False)),
        decode_query_len=8,
        sampler=NS(num_speculative_tokens=8),
        structured_outputs_worker=NS(mask_stride=8),
    )
    configure(runner)
    assert (
        runner.decode_query_len
        == runner.sampler.num_speculative_tokens
        == runner.structured_outputs_worker.mask_stride
        == 8
    )


def test_tree_warmup_expands_only_synthetic_verification_rows():
    execute = host_function(ROOT / "worker/worker.py", "_execute_tree_warmup", SchedulerOutput=NS)
    worker = NS(model_runner=NS(decode_query_len=16), execute_model=Mock())
    params = NS(logprobs=5, prompt_logprobs=1)
    prefill = NS(scheduled_new_reqs=[NS(sampling_params=params)], scheduled_spec_decode_tokens={})
    execute(worker, prefill)
    assert params.logprobs is None and params.prompt_logprobs == 1
    decode = NS(
        scheduled_new_reqs=[],
        num_spec_tokens_to_schedule=7,
        scheduled_spec_decode_tokens={"tree": [0] * 7},
        num_scheduled_tokens={"tree": 16, "linear": 1},
    )
    assert execute(worker, decode) is worker.execute_model.return_value
    assert decode.num_spec_tokens_to_schedule == 7
    assert decode.scheduled_spec_decode_tokens == {"tree": [0] * 15}
    batch = NS(
        num_reqs=2,
        num_tokens=17,
        query_start_loc_np=[0, 16, 17],
        num_draft_tokens_per_req=[
            len(decode.scheduled_spec_decode_tokens.get(k, ())) for k in decode.num_scheduled_tokens
        ],
    )
    geometry = runpy.run_path(str(TREE / "mixed_batch.py"))["TreeMixedBatch"].from_batch(batch, 15)
    assert geometry.linear_lengths == (0, 1)


def test_deepselect_bypassed_only_for_tree():
    can_use = host_function(ROOT / "attention/dsa_v41.py", "_can_use_mqa")
    impl = NS(use_deepselect_indexer=True, _mqa_decode_batch=Mock(return_value=True))
    metadata = NS(swa=NS(tree_plan={}), indexer=NS(cache=NS(max_cache_seq_len=20)))
    query = NS(quantized_query=object())
    assert not can_use(impl, query, metadata)
    impl._mqa_decode_batch.assert_not_called()
    metadata.swa.tree_plan = None
    assert can_use(impl, query, metadata)


class Rows(np.ndarray):
    """Small CPU tensor adapter for the indexer and metadata calls."""

    fill_ = np.ndarray.fill

    def zero_(self):
        self.fill(0)

    def contiguous(self):
        return self

    def int(self):
        return self.astype(np.int32)

    def copy_(self, rows):
        self[:] = rows

    def data_ptr(self):
        return self.ctypes.data

    def stride(self, dim=None):
        strides = tuple(s // self.itemsize for s in self.strides)
        return strides if dim is None else strides[dim]


def rows(values):
    return np.asarray(values).view(Rows)


@pytest.mark.parametrize("mixed", [False, True])
def test_qsli_prefix_lengths_and_joint_merge(mixed):
    # Two valid trees, one with a C2 residual only. A mixed batch also
    # contains a truncated slot and a prompt whose causal lengths are nonzero.
    starts = [1, 1, 20, 20] + ([20, 0, 0] if mixed else [])
    n = len(starts)
    plan = dict(
        mixed=mixed,
        req_valid=rows([True] * 4 + [False] * (n - 4)),
        tree_rows=rows([True] * 4 + ([True, False, False] if mixed else [])),
        start=rows(starts),
        prefix=rows([1, 20, 0] if mixed else [1, 20]),
        n_req=3 if mixed else 2,
        query_start_loc=rows([0, 2, 5, 7] if mixed else [0, 2, 4]),
    )
    meta = NS(tree_plan=plan, qli_metadata=None, block_table=np.zeros((plan["n_req"], 1)), tree_scratch=None)
    lengths = rows([[2]] * n)
    candidates = rows([[[11, 12]]] * n)
    selected, sizes = rows([[5, 6]] * n), rows([[2]] * n)
    options = dict(
        quantized_query=np.zeros((n, 1, 64)),
        query_scale=Mock(),
        topk=2,
        compress_ratio=2,
        candidate_lengths=lengths,
        candidates=candidates,
        candidate_block_size=8,
        candidate_topk_blocks=2,
        indices_output=selected,
        topk_lengths=sizes,
    )
    linear = Mock(return_value=(selected, candidates.copy()))
    impl = NS(packed_cache_ops=NS(run_a5_indexer=linear))
    ops = Mock()
    ops.quant_lightning_indexer.return_value = (None, None, rows([[[13, 14]]] * n), rows([[1]] * n))
    ops.quant_sparse_lightning_indexer.return_value = (None, None)
    joint = Mock(return_value=(rows([[[41, -1]]] * n), rows([[1]] * n)))
    select = host_function(MODEL / "indexer.py", "_select_tree", torch=NS(where=lambda *args: rows(np.where(*args))))
    args = (impl, None, Mock(), None, (Mock(), Mock(), Mock()), meta)
    with patch.dict(
        sys.modules,
        {
            "vllm_ascend.ops": NS(packaged_attention=ops),
            "vllm_ascend.ops.triton.spec_decode.tree.a5_joint_topk": NS(merge_a5_tree_indexer_topk=joint),
        },
    ):
        select(*args, is_candidate_source=True, uses_candidate_filter=False, **options)
        np.testing.assert_array_equal(candidates[:, 0, 0], [13] * 4 + [11] * (n - 4))
        np.testing.assert_array_equal(lengths[:, 0], [1] * 4 + [2] * (n - 4))
        saved = lengths.copy()
        select(*args, is_candidate_source=False, uses_candidate_filter=True, **options)
    metadata = ops.quant_sparse_lightning_indexer_metadata.call_args
    launch = ops.quant_sparse_lightning_indexer.call_args
    assert metadata.args[0] is launch.args[5]
    np.testing.assert_array_equal(metadata.args[0][:, 0], [0, 0, 1, 1] + [0] * (n - 4))
    np.testing.assert_array_equal(launch.kwargs["seqused_k"], [0, 10] + ([0] if mixed else []))
    np.testing.assert_array_equal(lengths, saved)
    np.testing.assert_array_equal(selected[:, 0], [41] * 4 + [5] * (n - 4))
    np.testing.assert_array_equal(sizes[:, 0], [1] * 4 + [2] * (n - 4))
    assert joint.call_count == 2 and linear.call_count == (2 if mixed else 0)


def test_markov_single_root_rounds_bias_before_add():
    with patch.dict(sys.modules, {"torch": NS(Tensor=np.ndarray)}):
        module = runpy.run_path(str(TREE / "scoring.py"))
    model = Mock()
    model.markov_embed.return_value = np.zeros((1, 1, 3))
    # Halfway between two representable values: the separate projection
    # rounds to 1 before cancellation, while an unrounded fused add would not.
    model.markov_bias.return_value.view.return_value = np.array([[[1 + 2**-11, 1.0]]], dtype=np.float16)
    ctx = NS(logits=MagicMock(), frontier_tokens=object())
    ctx.logits.__getitem__.return_value.unsqueeze.return_value = np.array([[[-1.0, 2.0]]], dtype=np.float16)
    select = Mock(return_value=(None, object(), None))
    scorer = module["MarkovScorer"](model)
    with patch.dict(scorer.score.__globals__, select_candidates=select):
        scorer.score(NS(width=1), ctx, 0, False)
    model.markov_bias.assert_called_once()
    np.testing.assert_array_equal(select.call_args.args[0], [[[0.0, 3.0]]])
    assert "linear" not in scorer.score.__code__.co_names


@pytest.mark.parametrize(("width", "expected"), [(0, 0), (1, 1), (2, 2), (3, 5), (5, 5)])
def test_publication_never_expands_a_truncated_draft(width, expected):
    class Handler:
        def set_draft_tokens(self, batch, tokens):
            self.published = tokens

    with patch.dict(
        sys.modules, {"torch": Mock(), "vllm.v1.worker.gpu.spec_decode.utils": NS(DraftTokensHandler=Handler)}
    ):
        cls = runpy.run_path(str(TREE / "draft_tokens.py"))["TreeDraftTokensHandler"]
    shape = runpy.run_path(str(TREE / "shape.py"))["TreeShape"](3, 5, 2)
    handler = cls.__new__(cls)
    handler.speculator = NS(tree_shape=shape, tree_builder=NS(num_selected_nodes=5))
    tokens = np.arange(10).reshape(2, 5)
    if width < shape.depth:
        tokens[:, width:] = -1
    handler.req_states = NS(draft_tokens=tokens)
    batch = NS(idx_mapping=[1, 0])
    handler.set_draft_tokens(batch, tokens[batch.idx_mapping, :width])
    np.testing.assert_array_equal(handler.published, tokens[batch.idx_mapping, :expected])
    assert (handler.published >= 0).all()


def test_mla_plan_guards_and_per_step_reuse():
    tp, ops, wait = Mock(return_value=1), Mock(), Mock()
    make = ops.mixed_quant_sparse_flash_mla_metadata
    make.side_effect = lambda *args, **kwargs: object()
    prepare = host_function(
        MODEL / "tree_metadata.py",
        "prepare_tree_attention",
        __package__="tree_test",
        get_tensor_model_parallel_world_size=tp,
        DeviceMetadataStage=NS(ATTENTION=1),
        wait_for_device_metadata=wait,
        ops=ops,
        build_a5_tree_ori_indices=Mock(return_value=(object(), rows([[1], [2]]))),
        _verify_table=lambda x: x.block_table,
        replace=lambda x, **updates: NS(**(vars(x) | updates)),
    )

    def new_step():
        return dict(mixed=False, query_start_loc=rows([0, 2]))

    swa = NS(
        tree_plan=new_step(),
        a5_smla_plans=None,
        storage_block_size=128,
        tree_scratch=NS(lane_stride=16),
        block_table=rows([[1, 2]]),
    )
    meta = NS(swa=swa, attention=NS(compress_ratio=2, block_table=rows([[3, 4]])))
    q = NS(ndim=3, shape=(2, 64, 512))
    counts = rows([[1], [1]])
    with patch.dict(sys.modules, {"tree_test.mixed_quant_attention": NS(_resolve_window_indices=Mock())}):
        for bad in (None, {}, {2: None}):
            swa.a5_smla_plans = bad
            with pytest.raises(RuntimeError, match="plan"):
                prepare(meta, q, counts, 128)
        task = Mock()
        swa.a5_smla_plans = {2: task, 1: Mock()}
        tp.return_value = 2
        with pytest.raises(ValueError, match="TP=1"):
            prepare(meta, q, counts, 128)
        tp.return_value = 1
        with pytest.raises(ValueError, match="64"):
            prepare(meta, NS(ndim=3, shape=(2, 32, 512)), counts, 128)
        with pytest.raises(ValueError, match="lengths"):
            prepare(meta, q, None, 128)
        make.assert_not_called()
        for _ in range(40):
            output = prepare(meta, q, counts[:], 128)
            assert output.swa.seq_lens is None and output.attention.cache_seq_lens is None
        make.assert_called_once()
        wait.assert_called_once_with(1, id(task))
        first = task.copy_.call_args.args[0]
        # A different producer must receive the same plan after its own wait.
        second = Mock()
        swa.a5_smla_plans[2] = second
        prepare(meta, q, counts, 128)
        second.copy_.assert_called_once_with(first)
        wait.assert_called_with(1, id(second))
        make.assert_called_once()
        other = rows([[0], [1]])
        prepare(meta, q, other, 128)
        assert second.copy_.call_args.args[0] is not first
        prepare(meta, q, counts, 128)
        assert second.copy_.call_args.args[0] is first
        assert make.call_count == 2
        meta.attention.compress_ratio = 1
        prepare(meta, q, counts, 128)
        assert make.call_count == 3
        swa.tree_plan = new_step()
        prepare(meta, q, counts, 128)
        assert make.call_count == 4


@pytest.mark.parametrize("row_sharded", [False, True])
def test_engram_tree_warmup_mirrors_linear_cases(row_sharded):
    registry = Mock()
    register = host_function(
        MODEL / "engram/hash_state.py",
        "register_hash_warmup",
        product=product,
        torch=NS(int32="i32", int64="i64", bool="bool"),
        TritonWarmupTensor=lambda dtype, shape=(1,): NS(dtype=dtype, shape=shape),
        _REQUEST_INDEX=Mock(),
        _request_index_args=Mock(),
        _HASH_IDS=registry,
    )
    state = NS(lookback_depth=3, _hash_launch_args=lambda *args, **kw: dict(TREE_WIDTH=0, **kw))
    kwargs = dict(image_token_id=42, image_pad_token_id=43, row_sharded=row_sharded, layer_first=True)
    register(state, **kwargs)
    linear = registry.register_warmup.call_args.args[0]
    register(state, tree_width=15, **kwargs)
    cases = registry.register_warmup.call_args.args[0]
    assert len(cases) == 2 * len(linear)
    for base, tree in zip(cases[: len(linear)], cases[len(linear) :]):
        assert base["TREE_WIDTH"] == 0 and tree["TREE_WIDTH"] == 15
        assert tree["tree_parents"].shape == (1, 15)
        assert tree["tree_num_nodes"].shape == (1,)
        assert tree["tree_parents"].dtype == tree["tree_num_nodes"].dtype == "i32"
        assert all(tree[k] == v for k, v in base.items() if k != "TREE_WIDTH")


def test_vl_wrapper_passes_engram_tree_inputs():
    prepare = host_function(MODEL / "vl_model.py", "prepare_engram_inputs")
    language = NS(prepare_engram_inputs=lambda *args, **kwargs: kwargs)
    model = NS(language_model=language)
    parents, counts = rows([[0, 1], [0, 0]]), rows([2, 0])
    result = prepare(model, 1, 2, tree_parents=parents, tree_num_nodes=counts)
    assert result["tree_parents"] is parents and result["tree_num_nodes"] is counts
    linear = prepare(model, 1, 2)
    assert linear.get("tree_parents") is linear.get("tree_num_nodes") is None


@pytest.mark.parametrize(
    "mode,capturing,recording,bind",
    [
        ("NONE", True, True, True),
        ("FULL", True, True, True),
        ("FULL", False, True, False),
        ("FULL", True, False, False),
        ("PIECEWISE", True, True, False),
    ],
)
def test_mc2_binding_requires_active_target_capture(mode, capturing, recording, bind):
    ctx = NS(cudagraph_runtime_mode=mode)
    forward = host_function(
        TREE.parents[1] / "aclgraph_utils.py",
        "forward",
        get_forward_context=lambda: ctx,
        torch=NS(npu=NS(is_current_stream_capturing=lambda: capturing)),
        _EXTRA_CTX=NS(),
        CUDAGraphMode=NS(FULL="FULL", PIECEWISE="PIECEWISE"),
    )
    mask = Mock()
    wrapper = NS(
        tree_manager=NS(recording=NS(mc2_mask=mask) if recording else None),
        original_model=lambda x: x + 1,
        is_draft_model=False,
        is_draft_model_prefill=False,
        device_metadata=None,
    )
    assert forward(wrapper, 7) == 8
    if bind:
        mask.bind.assert_called_once_with(ctx, None)
    else:
        mask.bind.assert_not_called()


def test_engram_graph_clears_tree_rows_for_linear_and_idle_batches(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.engram_lookback", NS(_gather_lookback_kernel=MagicMock()))
    prepare = host_function(
        MODEL / "engram/model_state.py",
        "prepare_engram_inputs",
        AscendInputBatch=object,
        Any=object,
        triton=NS(next_power_of_2=lambda n: n),
        CUDAGraphMode=NS(FULL=1, PIECEWISE=2),
    )
    graph_inputs = dict(
        engram_tree_parents=rows([[9, 9], [9, 9]]),
        engram_tree_num_nodes=rows([9, 9]),
        engram_query_start_loc=rows([0, 0, 0]),
        engram_valid_token_count=rows([0]),
    )
    state = NS(
        lookback_token_ids=rows([[0], [0]]),
        kvpp_is_dummy_run=False,
        pcp_context=None,
        _engram_graph_inputs=graph_inputs,
        _cg_mode=1,
    )
    req = NS(all_token_ids=NS(gpu=rows([[1, 2, 3]])), num_computed_tokens=NS(gpu=rows([1])))
    batch = NS(is_dummy=False, num_reqs=1, num_tokens=3, query_start_loc=rows([0, 3]), idx_mapping=rows([0]))
    for dummy in (False, True):
        batch.is_dummy = False
        batch.tree_plan = dict(parents=rows([[0, 1]]), counts=rows([2]))
        tree = prepare(state, batch, req)
        np.testing.assert_array_equal(tree["engram_tree_parents"], [[0, 1], [0, 0]])
        np.testing.assert_array_equal(tree["engram_tree_num_nodes"], [2, 0])
        batch.is_dummy = dummy
        if not dummy:
            del batch.tree_plan
        result = prepare(state, batch, req)
        assert not result["engram_tree_parents"].any() and not result["engram_tree_num_nodes"].any()
        assert result["engram_valid_token_count"][0] == (0 if dummy else 3)

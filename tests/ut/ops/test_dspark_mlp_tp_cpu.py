# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch and collective-contract tests; no vLLM/NPU imports required.

Run with --confcutdir=tests/ut/ops. Execute production Python definitions with
simulated groups, as in test_kimi_bfg_gate_copy_cpu.py. This does not validate
HCCL, ACL graph capture, BF16 accuracy, or device performance.
"""

import ast
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def load_definitions(path, names, scope, *, class_name=None):
    body = ast.parse((ROOT / path).read_text(encoding="utf-8")).body
    if class_name is not None:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
    nodes = [
        node
        for node in body
        if getattr(node, "name", None) in names
        or isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in names
    ]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(module, path, "exec"), scope)


@pytest.fixture
def runtime():
    options = SimpleNamespace(oproj_size=16, mlp_size=8, moe=True)
    standard = SimpleNamespace(rank_in_group=0, world_size=1)
    otp = SimpleNamespace(rank_in_group=3, world_size=16)
    mlp = SimpleNamespace(rank_in_group=1, world_size=8)
    scope = dict(
        ContextVar=ContextVar,
        contextmanager=contextmanager,
        get_tp_group=lambda: standard,
        get_otp_group=lambda: otp,
        get_mlp_tp_group=lambda: mlp,
        oproj_tp_enable=lambda: options.oproj_size > 1,
        mlp_tp_enable=lambda: options.mlp_size > 1,
        is_moe_layer=lambda _: options.moe,
        shared_expert_tp_enable=lambda: False,
        shared_expert_dp_enabled=lambda: False,
        logger=SimpleNamespace(debug=lambda *args: None),
    )
    load_definitions(
        "vllm_ascend/ops/linear_op.py",
        {
            "_DSPARK_MLP_TP_CONTEXT",
            "dspark_mlp_tp_context",
            "CustomLinearOp",
            "CustomColumnParallelOp",
            "CustomRowParallelOp",
            "MLPColumnParallelOp",
            "MLPRowParallelOp",
            "DSparkMLPColumnParallelOp",
            "DSparkMLPRowParallelOp",
            "OProjRowParallelOp",
            "_is_shared_expert_layer",
            "_get_column_parallel_op",
            "_get_row_parallel_op",
            "get_parallel_op",
        },
        scope,
    )
    return SimpleNamespace(scope=scope, options=options, otp=otp, mlp=mlp)


@pytest.mark.parametrize("oproj_size,mlp_size", [(16, 8), (8, 1), (4, 16), (1, 8)])
@pytest.mark.parametrize("projection,direction", [("gate_up_proj", "column"), ("down_proj", "row")])
def test_draft_mlp_follows_otp_independently_of_target(runtime, oproj_size, mlp_size, projection, direction):
    ns = runtime.scope
    runtime.options.oproj_size, runtime.options.mlp_size = oproj_size, mlp_size
    runtime.otp.world_size = oproj_size
    runtime.mlp.world_size = mlp_size
    layer = SimpleNamespace()
    prefix = f"draft.model.layers.93.mlp.{projection}"
    with ns["dspark_mlp_tp_context"]():
        op, _, size = ns["get_parallel_op"](False, prefix, layer, direction)
    assert size == oproj_size
    assert (op is None) == (oproj_size == 1)
    if op is not None:
        assert op.comm_group is runtime.otp

    runtime.options.moe = False
    op, _, size = ns["get_parallel_op"](False, f"model.layers.0.mlp.{projection}", layer, direction)
    assert size == mlp_size
    if mlp_size > 1:
        assert op.comm_group is runtime.mlp


def test_context_restores_on_nesting_and_failure(runtime):
    ns = runtime.scope
    active = ns["_DSPARK_MLP_TP_CONTEXT"]
    assert not active.get()
    with pytest.raises(RuntimeError), ns["dspark_mlp_tp_context"]():
        with ns["dspark_mlp_tp_context"]():
            assert active.get()
        assert active.get()
        raise RuntimeError("construction failed")
    assert not active.get()
    assert ns["_get_column_parallel_op"]("model.layers.93.mlp.gate_up_proj", SimpleNamespace()) is None


def test_draft_scope_keeps_other_projection_routes(runtime):
    ns = runtime.scope
    with ns["dspark_mlp_tp_context"]():
        assert ns["_get_column_parallel_op"]("draft.model.layers.93.self_attn.qkv_proj", None) is None
        op = ns["_get_row_parallel_op"]("draft.model.layers.93.self_attn.o_proj", None)
        assert type(op) is ns["OProjRowParallelOp"]
        assert op.comm_group is runtime.otp
        # Shared-expert policy and explicit disable_tp still take precedence.
        for prefix, disabled in [
            ("model.layers.1.shared_experts.gate_up_proj", False),
            ("draft.model.layers.93.mlp.gate_up_proj", True),
        ]:
            assert ns["get_parallel_op"](disabled, prefix, SimpleNamespace(), "column") == (None, 0, 1)


@pytest.mark.parametrize("size", [2, 4, 8, 16])
def test_ag_sharded_swiglu_rs_matches_dense_for_distinct_and_idle_owners(runtime, size):
    ns = runtime.scope
    rng = np.random.default_rng(42)
    capacity, hidden, intermediate = 3, 8, 32
    inputs = [rng.normal(size=(capacity, hidden)) for _ in range(size)]
    inputs[-1][:] = 0  # An idle owner still participates in both collectives.
    gate, up = rng.normal(size=(2, intermediate, hidden))
    down = rng.normal(size=(hidden, intermediate))
    partials, outputs = {}, {}
    events = []

    class Group:
        world_size = size

        def __init__(self, rank):
            self.rank_in_group = rank

        def all_gather(self, local, dim):
            events.append(("ag", self.rank_in_group))
            np.testing.assert_equal(local, inputs[self.rank_in_group])
            assert dim == 0
            return np.concatenate(inputs, axis=dim)

        def reduce_scatter(self, partial, dim):
            events.append(("rs", self.rank_in_group))
            assert dim == 0
            partials[self.rank_in_group] = partial
            result = outputs[self.rank_in_group] = np.empty_like(inputs[0])
            if len(partials) == size:
                for rank, owner in enumerate(np.split(sum(partials.values()), size, axis=0)):
                    outputs[rank][:] = owner
            return result

    quant = SimpleNamespace(apply=lambda layer, x, bias: x @ layer.weight.T)
    results = []
    for rank in range(size):
        group = Group(rank)
        ns["get_otp_group"] = lambda group=group: group
        part = slice(rank * intermediate // size, (rank + 1) * intermediate // size)
        common = dict(bias=None, skip_bias_add=False, return_bias=False, quant_method=quant)
        column = SimpleNamespace(
            **common,
            prefix="draft.mlp.gate_up_proj",
            gather_output=False,
            weight=np.concatenate([gate[part], up[part]]),
        )
        col_op = ns["DSparkMLPColumnParallelOp"](column)
        col_op.update_attrs()
        projected = col_op.apply(inputs[rank])
        g, u = np.split(projected, 2, axis=-1)
        activated = g / (1 + np.exp(-g)) * u
        row = SimpleNamespace(
            **common,
            prefix="draft.mlp.down_proj",
            input_is_parallel=True,
            reduce_results=True,
            input_size_per_partition=intermediate // size,
            weight=down[:, part],
        )
        row_op = ns["DSparkMLPRowParallelOp"](row)
        row_op.update_attrs()
        results.append(row_op.apply(activated))
    for owner, actual in zip(inputs, results):
        g = owner @ gate.T
        expected = (g / (1 + np.exp(-g)) * (owner @ up.T)) @ down.T
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert events == [(event, rank) for rank in range(size) for event in ("ag", "rs")]


@pytest.mark.parametrize("architecture", ["Qwen3DSparkModel", "Qwen3OmniDSparkModel", "K3DSparkModel", None])
@pytest.mark.parametrize("method", ["dspark", "dflash"])
@pytest.mark.parametrize("enabled", [False, True])
def test_sync_is_enabled_only_for_the_adapted_draft_architectures(architecture, method, enabled):
    ns: dict[str, Any] = {"oproj_tp_enable": lambda: enabled}
    load_definitions("vllm_ascend/utils.py", {"dspark_mlp_tp_enable"}, ns)
    draft = SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture] if architecture else None))
    config = SimpleNamespace(speculative_config=SimpleNamespace(method=method, draft_model_config=draft))
    expected = enabled and method == "dspark" and architecture in ("Qwen3DSparkModel", "Qwen3OmniDSparkModel")
    assert ns["dspark_mlp_tp_enable"](config) is expected
    assert not ns["dspark_mlp_tp_enable"](SimpleNamespace(speculative_config=None))


@pytest.mark.parametrize("mlp_size", [8, 1, 16])
def test_draft_down_proj_adds_static_w8a8_bias_once_per_otp_group(runtime, mlp_size):
    class RowParallelLinear(SimpleNamespace):
        pass

    def quant_matmul(x, weight, scale, *, bias, output_dtype):
        # Zero weights isolate the bias contribution before reduce-scatter.
        return np.zeros_like(scale) if bias is None else bias * scale

    ns = runtime.scope
    ns.update(
        RowParallelLinear=RowParallelLinear,
        LinearMethodBase=object,
        get_tensor_model_parallel_rank=lambda: 0,
        PreparedLinearInput=SimpleNamespace,
        COMPRESSED_TENSORS_METHOD="compressed-tensors",
        torch=SimpleNamespace(int8=np.int8),
        torch_npu=SimpleNamespace(npu_quant_matmul=quant_matmul),
    )
    load_definitions("vllm_ascend/quantization/method_adapters.py", {"AscendLinearMethod"}, ns)
    load_definitions(
        "vllm_ascend/quantization/methods/w8a8/w8a8_static.py", {"apply"}, ns, class_name="AscendW8A8LinearMethod"
    )

    class StaticW8A8:
        quant_method = "modelslim"
        apply = ns["apply"]

    adapter = ns["AscendLinearMethod"](StaticW8A8())
    runtime.options.mlp_size = runtime.mlp.world_size = mlp_size
    layer = RowParallelLinear(
        prefix="draft.model.layers.93.mlp.down_proj",
        quant_bias=np.array([64, -32], dtype=np.int32),
        deq_scale=np.ones(2, dtype=np.float32),
        weight=np.zeros((1, 2), dtype=np.int8),
        params_dtype=np.float32,
    )
    partials = []
    for rank in range(runtime.otp.world_size):
        runtime.otp.rank_in_group = rank
        runtime.mlp.rank_in_group = rank % mlp_size
        with ns["dspark_mlp_tp_context"]():
            _, layer.tp_rank, layer.tp_size = ns["get_parallel_op"](False, layer.prefix, layer, "row")
        partials.append(adapter.apply(layer, np.zeros((1, 1), dtype=np.int8)))
    np.testing.assert_array_equal(sum(partials), layer.quant_bias)
    assert [rank for rank, partial in enumerate(partials) if partial.any()] == [0]


def test_model_constructor_scopes_mlp_layout_before_allocating_weights(runtime):
    ns = runtime.scope.copy()
    entered = []

    class Parent:
        def __init__(self, **kwargs):
            entered.append(ns["_DSPARK_MLP_TP_CONTEXT"].get())
            self.config = SimpleNamespace()

    ns["Qwen3DSparkForCausalLM"] = Parent
    load_definitions("vllm_ascend/models/qwen3_dspark.py", {"AscendQwen3DSparkForCausalLM"}, ns)
    ns["AscendQwen3DSparkForCausalLM"](vllm_config=None)
    assert entered == [True]
    assert not ns["_DSPARK_MLP_TP_CONTEXT"].get()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("skip_drafts", [False, True])
def test_mlp_tp_agrees_on_query_pass_for_active_k0_and_idle_owners(enabled, skip_drafts):
    forwarded = []

    class Parent:
        def propose(self, *args, **kwargs):
            forwarded.append(kwargs["num_speculative_tokens"])

    path = "vllm_ascend/worker/v2/spec_decode/dspark/speculator.py"
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendDSparkSpeculator")
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "propose"]
    cls.bases = [ast.Name(id="Parent", ctx=ast.Load())]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    ns: dict[str, Any] = dict(
        Parent=Parent,
        torch=SimpleNamespace(from_numpy=np.asarray),
        dspark_mlp_tp_enable=lambda _: enabled,
        embedding_tp_enable=lambda: False,
        lmhead_tp_enable=lambda: False,
        draft_metadata_request_count=lambda *args: nullcontext(),
        build_attn_metadata_wrapper=nullcontext,
        build_attn_metadata_factory=lambda *args, **kwargs: nullcontext(),
    )
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])), path, "exec"), ns)
    draft = ns["AscendDSparkSpeculator"]()
    draft.pcp_manager = None
    draft.vllm_config = draft.attn_vllm_config = SimpleNamespace(parallel_config=None)
    draft.input_buffers = SimpleNamespace(positions=None)
    draft.max_num_tokens = 3
    batch = SimpleNamespace(num_reqs=1, is_prefilling_np=np.array([False]))
    sync = SimpleNamespace(num_reqs=1, skip_drafts=skip_drafts)
    for local_k, dummy in [(0, False), (3, False), (None, True)]:
        draft.propose(
            batch, {}, {}, None, None, *[None] * 6, dp_sync_state=sync, num_speculative_tokens=local_k, dummy_run=dummy
        )
    expected: list[int | None] = ([0, 0, 0] if skip_drafts else [None, 3, None]) if enabled else [0, 3, None]
    assert forwarded == expected

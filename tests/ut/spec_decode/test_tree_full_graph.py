# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the MRV2 tree graph lifecycle, with no torch_npu imports."""

import ast
import runpy
import sys
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
TREE = ROOT / "worker/v2/spec_decode/tree"


def host_code(path, *names, **bindings):
    module = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in module.body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(nodes, []), str(path), "exec"), bindings)
    return NS(**bindings)


class Tensor(np.ndarray):
    def copy_(self, source):
        self[:] = source

    def zero_(self):
        self.fill(0)

    def data_ptr(self):
        return self.ctypes.data

    def stride(self):
        return self.strides


def tensor(n, value=0):
    return np.full(n, value, dtype=np.int64).view(Tensor)


def plan(rows, value=0):
    plan = dict(width=3, n_req=rows, n=3 * rows, mixed=False)
    for key in ("prefix", "counts"):
        plan[key] = tensor(rows, value)
    for key in ("start", "depths", "parent", "token_valid", "req_valid"):
        plan[key] = tensor(3 * rows, value)
    plan["ancestors"] = tensor((3 * rows, 2), value)
    return plan


def manager(capacity, **bindings):
    api = host_code(
        TREE / "full_graph.py", "_binding", "GraphMetadata", "TreeTargetGraph", "TreeFullGraphManager", **bindings
    )
    owner = api.TreeFullGraphManager(NS(target_query_len=3))
    table = tensor((capacity, 8))
    target = api.TreeTargetGraph.__new__(api.TreeTargetGraph)
    target.plan = plan(capacity)
    target.mc2_mask = Mock()
    target.metadata = api.GraphMetadata(target.plan, (table,))
    desc = type("Desc", (), {"num_tokens": capacity * 3})()
    owner.pending = target
    owner.finish_target(desc)
    owner.capturing = False
    return owner, target, desc, table


@pytest.mark.parametrize("capacity", [1, 4])
def test_prefix_staging_shrink_idle_and_release(capacity):
    owner, target, desc, table = manager(capacity)
    for n in (capacity, 1, 0, capacity):
        batch = NS(is_dummy=not n, num_reqs=n, tree_plan=plan(n, 9))
        assert owner.prepare(batch, (table,), capture=not n, full=True)
        owner.stage(desc, runtime_idle=not n)
        target.mc2_mask.stage.assert_called_once_with(3 * n if n else None, runtime_idle=not n)
        target.mc2_mask.stage.reset_mock()
        assert owner.pending is None
        if n:
            assert batch.tree_graph is target
        for key, dst, scale in target.metadata.fields:
            np.testing.assert_array_equal(dst[: n * scale], batch.tree_plan[key])
            assert not dst[n * scale :].any()
    owner.release_graphs()
    owner.release_graphs()
    assert not owner.targets and owner.pending is None and not target.plan
    assert target.query is target.post is None


def test_reject_changed_table_and_truncated_replay():
    owner, _, desc, table = manager(2)
    batch = NS(is_dummy=False, num_reqs=2, tree_plan=plan(2))
    owner.prepare(batch, (table.copy(),), capture=False, full=True)
    with pytest.raises(RuntimeError, match="block table"):
        owner.stage(desc, runtime_idle=False)
    batch.tree_plan["n"] -= 1
    owner.prepare(batch, (table,), capture=False, full=True)
    with pytest.raises(ValueError, match="truncated"):
        owner.stage(desc, runtime_idle=False)


def test_mixed_phase_boundaries_and_prompt_placeholders():
    geometry = runpy.run_path(str(TREE / "mixed_batch.py"))["TreeMixedBatch"]
    batch = NS(
        num_reqs=3,
        num_tokens=10,
        query_start_loc_np=[0, 3, 7, 10, 999],
        num_draft_tokens_per_req=[2, 2, 2],
        is_prefilling_np=[False, True, False],
        prefill_len_np=[0, 10, 0],
        num_computed_prefill_tokens_np=[0, 8, 0],
    )
    phases = geometry.from_batch(batch, 2)
    assert phases.mixed and phases.linear_lengths == (0, 2, 0)
    for bad in ([], [0, 3, 10], [0, 3, 3, 10], [0, 3, 7, 11]):
        batch.query_start_loc_np = bad
        with pytest.raises(ValueError):
            geometry.from_batch(batch, 2)


def test_dummy_profile_is_not_idle():
    owner, target, desc, table = manager(2)
    batch = NS(is_dummy=True, num_reqs=2)
    owner.prepare(batch, (table,), capture=True, full=True)
    owner.stage(desc, runtime_idle=False)
    target.mc2_mask.stage.assert_called_once_with(None, runtime_idle=False)
    assert target.metadata.live == 0


class Mask(Tensor):
    device = "cpu"

    def numel(self):
        return self.size

    def fill_(self, value):
        self.fill(value)


def mask_fixture():
    stream = NS(npu_stream=1)
    torch = NS(
        bool=bool,
        npu=NS(current_stream=lambda device: stream),
        ones=lambda n, **kwargs: np.ones(n, dtype=bool).view(Mask),
    )
    api = host_code(ROOT / "ascend_forward_context.py", "MoECommType", "TreeMC2Mask", Enum=Enum, torch=torch)
    reserved = torch.ones(12)
    method = NS(token_dispatcher=NS(global_bs=0), moe_config=NS(deepgemm_mega_moe=False))
    extras = dict(
        moe_comm_type=api.MoECommType.MC2,
        moe_comm_method=method,
        mc2_mask=reserved,
        padded_num_tokens=12,
    )
    return api, api.TreeMC2Mask(12, None), NS(additional_kwargs=extras), reserved, stream


def test_partial_target_mask_key_and_stream():
    _, mask, context, reserved, stream = mask_fixture()
    mask.bind(context)
    bound = context.additional_kwargs["mc2_mask"]
    assert bound is mask.mask and not np.shares_memory(bound, reserved)
    keys = []
    for active in (3, 9, 6, 12):
        mask.stage(active, runtime_idle=False)
        np.testing.assert_array_equal(bound, np.arange(12) < active)
        keys.append(mask.key)
    assert len(set(keys)) == 4
    stream.npu_stream += 1
    mask.stage(12, runtime_idle=False)
    assert mask.key != keys[-1]
    mask.stage(None, runtime_idle=True)
    assert not bound.any() and reserved.all()
    mask.stage(None, runtime_idle=False)
    assert bound.all()
    with pytest.raises(ValueError):
        mask.stage(13, runtime_idle=False)


@pytest.mark.parametrize("mode", ["deepgemm", "fused", "mega", "draft", "allgather", "nonuniform"])
def test_reserved_mask_isolation(mode):
    api, mask, context, reserved, _ = mask_fixture()
    extras = context.additional_kwargs
    if mode == "deepgemm":
        extras["moe_comm_method"].moe_config.deepgemm_mega_moe = True
    elif mode == "fused":
        extras["moe_comm_type"] = api.MoECommType.FUSED_MC2
    elif mode == "mega":
        extras["use_mega_moe"] = True
    elif mode == "draft":
        extras["is_draft_model"] = True
    elif mode == "allgather":
        extras["moe_comm_type"] = api.MoECommType.ALLGATHER
    else:
        extras["moe_comm_method"].token_dispatcher.global_bs = 48
    mask.bind(context)
    mask.stage(3, runtime_idle=False)
    assert not mask.bound and extras["mc2_mask"] is reserved and reserved.all()


@pytest.mark.parametrize("target_uses_deepgemm", [True, False])
def test_mask_uses_target_route_even_after_drafter_load(target_uses_deepgemm):
    api, mask, context, reserved, _ = mask_fixture()
    route = api.MoECommType.MC2
    context.additional_kwargs["moe_comm_method"].moe_config.deepgemm_mega_moe = not target_uses_deepgemm
    target = NS(token_dispatcher=NS(global_bs=0), moe_config=NS(deepgemm_mega_moe=target_uses_deepgemm))
    mask.bind(context, {route: target})
    mask.stage(3, runtime_idle=False)
    assert mask.bound is not target_uses_deepgemm
    assert (context.additional_kwargs["mc2_mask"] is reserved) is target_uses_deepgemm
    assert reserved.all()


def test_tree_dp_lockstep(monkeypatch):
    cfg = NS(
        additional_config={"tree_spec_decode": dict(enabled=True, budget=15, topk=8)},
        speculative_config=NS(method="dspark", num_speculative_tokens=7),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.tree_config", NS(**runpy.run_path(str(ROOT / "tree_config.py"))))
    spec = host_code(ROOT / "worker/v2/spec_decode/__init__.py", "tree_enabled")
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2.spec_decode", spec)
    runner = host_code(ROOT / "worker/v2/model_runner.py", "_should_skip_dp_metadata_sync", VllmConfig=object)
    utils = host_code(
        ROOT / "utils.py",
        "should_skip_allreduce_across_dp_group",
        VllmConfig=object,
        get_ascend_config=lambda: NS(tree_spec_decode=NS(enabled=True)),
    )
    for draft in (True, False):
        assert runner._should_skip_dp_metadata_sync(cfg, draft) is False
        assert utils.should_skip_allreduce_across_dp_group(cfg, is_draft_model=draft) is False


@pytest.mark.parametrize("output_kind", ["shared", "bare", "missing_stream", "tuple"])
def test_capture_tails_output_and_stream_fallbacks(output_kind):
    current = Mock()
    npu = NS(current_stream=lambda: current, stream=Mock(side_effect=nullcontext))
    unique = host_code(TREE / "transport.py", "unique_context").unique_context
    tree, target, desc, _ = manager(
        1,
        torch=NS(npu=npu),
        TreePostGraph=Mock(),
        TreeQueryGraph=lambda plan, post, tensors, positions, stream: tensors,
        unique_context=unique,
    )
    tree.capturing = True
    target.plan["positions"] = tensor(3)
    owner = NS(hidden_states=tensor((6, 2), 1), aux_hidden_states=[tensor((6, 2), 2)])
    hidden, aux = tensor((3, 2), 3), tensor((3, 2), 4)
    if output_kind in ("shared", "missing_stream"):
        if output_kind == "shared":
            owner.capture_stream = None
        else:
            owner.graph_outputs = {}
        expected = [owner.hidden_states, *owner.aux_hidden_states]
    elif output_kind == "bare":
        owner.capture_stream = None
        owner.graph_outputs = {desc: hidden}
        expected = [hidden]
    else:
        owner.capture_stream = object()
        owner.graph_outputs = {desc: (hidden, [aux])}
        expected = [hidden, aux]

    tree.capture_tails(owner)
    assert not tree.capturing and tree.recording is None
    stream = owner.capture_stream if output_kind == "tuple" else current
    npu.stream.assert_called_once_with(stream)
    if stream is current:
        current.wait_stream.assert_not_called()
    else:
        current.wait_stream.assert_called_once_with(stream)
    tensors = target.query
    assert len(tensors) == len(expected)
    for view, source in zip(tensors, expected):
        assert view.shape == (3, 2) and np.shares_memory(view, source)


@pytest.mark.parametrize("has_graph_outputs", [False, True])
def test_hot_swap_releases_native_tree_and_draft_graphs(has_graph_outputs):
    class Native:
        def __init__(self):
            self.graphs = {}

        def release_graphs(self):
            self.graphs.clear()

    def host_manager(path, name, *methods):
        module = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == name)
        cls.bases = [ast.Name(id="Native", ctx=ast.Load())]
        cls.body = [n for n in cls.body if getattr(n, "name", None) in methods]
        namespace = {"Native": Native}
        exec(compile(ast.fix_missing_locations(ast.Module([cls], [])), str(path), "exec"), namespace)
        return namespace[name]()

    model = host_manager(
        TREE.parents[1] / "aclgraph_utils.py", "ModelAclGraphManager", "clear_graphs", "release_graphs"
    )
    draft = host_manager(TREE.parent / "dflash/aclgraph.py", "DFlashAclGraphManager", "release_graphs")
    draft.speculator = NS(query_cudagraph_manager=draft)
    state = NS()
    model.model_runner = NS(model_state=state, speculator=draft.speculator)
    for capacity in (1, 4):
        owner, target, desc, _ = manager(capacity)
        state.tree_full_graph_manager = model.tree_full_graph_manager = owner
        model.graphs[desc] = draft.graphs[desc] = object()
        if has_graph_outputs:
            model.graph_outputs = {desc: object()}
        model.hidden_states = object()
        model.aux_hidden_states = [object()]
        draft.speculator.draft_graph_replay_metadata = {"key": object()}
        model.clear_graphs()
        model.release_graphs()
        assert state.tree_full_graph_manager is model.tree_full_graph_manager is None
        assert not (model.graphs or getattr(model, "graph_outputs", None) or model.aux_hidden_states or draft.graphs)
        assert model.hidden_states is draft.speculator.draft_graph_replay_metadata is None
        assert not target.plan and not owner.targets and target.mc2_mask is None


def test_mixed_dsa_counts_ignore_fia_padding_and_stale_suffix():
    class CPUArray(Tensor):
        device = NS(type="cpu")

        def numel(self):
            return self.size

        def numpy(self):
            return np.asarray(self)

    api = host_code(
        ROOT / "attention/dsa_v41.py",
        "_request_counts",
        Any=object,
        torch=NS(bool=np.bool_, int32=np.int32, int64=np.int64),
        np=np,
    )
    common = NS(
        query_start_loc_cpu=np.array([0, 3, 10, 13, 18, 999], dtype=np.int32).view(CPUArray),
        is_prefilling=np.array([False, True, False, True, False]).view(CPUArray),
    )
    assert api._request_counts(common, 3) == (2, 6, 1, 7)
    common.query_start_loc_cpu = common.query_start_loc_cpu[:3]
    assert api._request_counts(common, 3) == (1, 3, 1, 7)

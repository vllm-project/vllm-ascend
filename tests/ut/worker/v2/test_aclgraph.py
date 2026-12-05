# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.hisparse.cache_ops import in_hisparse_resident_target_capture
from vllm_ascend.hisparse.connector import HiSparseConnector
from vllm_ascend.worker.v2 import aclgraph_utils as target_aclgraph
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import (
    AutoRegressiveAclGraphManager,
    CudaGraphManager,
    SpeculatorCudaGraphManager,
)


def _parent_init(
    self,
    vllm_config,
    device,
    cudagraph_mode,
    decode_query_lens,
    lora_capture_cases=None,
    varlen_decode=False,
    **kwargs,
):
    """Mock the parent graph manager initialization."""
    self._capture_descs = [object()]
    self.cudagraph_mode = cudagraph_mode


def _graph_config(pcp_size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size))


def _query_shape(query_len):
    return {"decode_query_lens": {query_len: 8}}


@pytest.mark.parametrize(
    ("cpu_lru", "device_resolver", "dp_size", "skip_dp_sync", "lmhead_sync", "captures"),
    [
        (True, False, 1, False, False, True),
        (False, True, 1, False, False, True),
        (False, False, 1, False, False, False),
        (True, False, 16, True, False, True),
        (True, False, 16, False, False, False),
        (True, False, 16, True, True, False),
    ],
    ids=[
        "cpu-lru-dp1",
        "device-resolver-dp1",
        "default-resolver-dp1",
        "multi-connector-rank-local",
        "dp-sync-required",
        "lmhead-sync-required",
    ],
)
def test_capture_resident_target_graph_respects_dp_policy(
    cpu_lru, device_resolver, dp_size, skip_dp_sync, lmhead_sync, captures
):
    manager = target_aclgraph.ModelAclGraphManager.__new__(target_aclgraph.ModelAclGraphManager)
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=dp_size, prefill_context_parallel_size=1)
    )
    manager.model_runner = SimpleNamespace(
        ascend_config=SimpleNamespace(
            enable_hisparse_cpu_lru=cpu_lru, enable_hisparse_device_resolver=device_resolver
        )
    )
    manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    manager.capture_stream = object()
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=4, num_reqs=1)
    original = {CUDAGraphMode.FULL: [desc]}
    manager._capture_descs = original
    manager._hisparse_resident_graphs = {}
    manager._hisparse_resident_context = None
    target = SimpleNamespace(draft_layer=False, view=object())
    worker = SimpleNamespace(_initialized=True, cache_handles=[target])
    hisparse = HiSparseConnector.__new__(HiSparseConnector)
    hisparse.connector_worker = worker
    connector = hisparse if dp_size == 1 else SimpleNamespace(sub_connectors=[object(), hisparse])
    captured = []

    def capture():
        assert in_hisparse_resident_target_capture()
        captured.extend(manager._capture_descs[CUDAGraphMode.FULL])

    with (
        patch.object(target_aclgraph, "should_skip_allreduce_across_dp_group", return_value=skip_dp_sync, create=True),
        patch.object(target_aclgraph, "requires_lmhead_dp_sync", return_value=lmhead_sync, create=True),
        patch.object(target_aclgraph, "set_current_vllm_config", return_value=nullcontext()),
        patch.object(target_aclgraph, "_get_graph_update_backend", return_value=AscendSFABackend),
        patch("vllm.distributed.kv_transfer.has_kv_transfer_group", return_value=True),
        patch("vllm.distributed.kv_transfer.get_kv_transfer_group", return_value=connector),
    ):
        manager._capture_hisparse_resident_graphs(capture, [])

    assert manager._capture_descs is original
    assert not in_hisparse_resident_target_capture()
    if captures:
        alternate = manager._hisparse_resident_graphs[desc]
        assert captured == [alternate]
        assert alternate != desc
        assert vars(alternate) == vars(desc)
        assert manager._hisparse_resident_context == (worker, target)
    else:
        assert not captured
        assert manager._hisparse_resident_graphs == {}
        assert manager._hisparse_resident_context is None


@pytest.mark.parametrize(
    ("in_step", "all_resident", "has_view", "uses_resident_graph"),
    [(True, True, True, True), (True, False, True, False), (False, True, True, False), (True, True, False, False)],
    ids=["resident", "cold", "dummy", "missing-view"],
)
def test_replay_selects_resident_target_graph_for_live_resident_pages(
    in_step, all_resident, has_view, uses_resident_graph
):
    manager = target_aclgraph.ModelAclGraphManager.__new__(target_aclgraph.ModelAclGraphManager)
    manager.vllm_config = object()
    manager.model_runner = SimpleNamespace(attn_groups=[], model_state=SimpleNamespace(attn_metadata={}))
    manager.update_stream = object()
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=4, num_reqs=1)
    alternate = target_aclgraph._ResidentFullDescriptor(**vars(desc))
    manager._hisparse_resident_graphs = {desc: alternate}
    manager.graphs = {desc: object(), alternate: object()}
    target = SimpleNamespace(view=object() if has_view else None, all_context_pages_resident=all_resident)
    manager._hisparse_resident_context = (SimpleNamespace(_in_step=in_step), target)
    output = object()

    with (
        patch.object(target_aclgraph, "set_current_vllm_config", return_value=nullcontext()),
        patch.object(target_aclgraph, "_get_graph_update_backend", return_value=AscendSFABackend),
        patch.object(target_aclgraph, "use_updatable_graph", return_value=True),
        patch.object(manager, "_updatable_graph_replay", return_value=output) as replay,
    ):
        assert manager.run_fullgraph(desc) is output

    expected = alternate if uses_resident_graph else desc
    replay.assert_called_once_with(expected, {})


def test_init_draft_prefill_graph():
    """Verify initialization for the draft prefill graph."""
    with (
        patch.object(SpeculatorCudaGraphManager, "__init__", _parent_init),
        patch.object(SpeculatorCudaGraphManager, "needs_capture", return_value=True),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.collect_sorted_captured_token_sizes",
            return_value=[4, 8],
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.set_draft_graph_prefill_params"
        ) as set_prefill,
        patch("vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.set_draft_graph_params") as set_decode,
    ):
        manager = AutoRegressiveAclGraphManager(
            _graph_config(), torch.device("cpu"), CUDAGraphMode.FULL, **_query_shape(2)
        )
    assert manager.capture_sizes == [4, 8]
    assert manager.is_draft_model_prefill is True
    assert manager.speculator is None
    set_prefill.assert_called_once_with([4, 8])
    set_decode.assert_not_called()


@pytest.mark.parametrize(
    ("decode_query_len", "mode", "expected"),
    [
        (2, CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.PIECEWISE),
        (2, CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.NONE),
        (1, CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_DECODE_ONLY),
    ],
)
def test_sharded_pcp_draft_prefill_avoids_full_graphs(decode_query_len, mode, expected):
    """Sharded draft prefill stages inputs and all-gathers outside the forward."""
    with (
        patch.object(SpeculatorCudaGraphManager, "__init__", _parent_init),
        patch.object(SpeculatorCudaGraphManager, "needs_capture", return_value=False),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.collect_sorted_captured_token_sizes",
            return_value=[4],
        ),
    ):
        manager = AutoRegressiveAclGraphManager(
            _graph_config(pcp_size=2), torch.device("cpu"), mode, **_query_shape(decode_query_len)
        )
    assert manager.cudagraph_mode == expected


def test_init_draft_decode_graph():
    """Verify initialization for the draft decode graph."""
    with (
        patch.object(SpeculatorCudaGraphManager, "__init__", _parent_init),
        patch.object(SpeculatorCudaGraphManager, "needs_capture", return_value=True),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.collect_sorted_captured_token_sizes",
            return_value=[4, 8],
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.set_draft_graph_prefill_params"
        ) as set_prefill,
        patch("vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.set_draft_graph_params") as set_decode,
    ):
        manager = AutoRegressiveAclGraphManager(object(), torch.device("cpu"), CUDAGraphMode.FULL, **_query_shape(1))
    assert manager.is_draft_model_prefill is False
    set_decode.assert_called_once_with([4, 8])
    set_prefill.assert_not_called()


@pytest.mark.parametrize(
    "draft_moe,method,query_len,mode,limit,expected_max_requests",
    [
        (True, MoECommType.MC2, 1, CUDAGraphMode.FULL_DECODE_ONLY, 16, 16),
        (True, MoECommType.MC2, 1, CUDAGraphMode.FULL_DECODE_ONLY, 8, 8),
        (True, MoECommType.FUSED_MC2, 1, CUDAGraphMode.FULL_DECODE_ONLY, 512, 512),
        (True, MoECommType.ALLGATHER, 1, CUDAGraphMode.FULL_DECODE_ONLY, 512, 512),
        (False, MoECommType.MC2, 1, CUDAGraphMode.FULL_DECODE_ONLY, 16, 512),
        (True, MoECommType.MC2, 4, CUDAGraphMode.FULL_DECODE_ONLY, 16, 512),
        (True, MoECommType.MC2, 1, CUDAGraphMode.NONE, 16, 512),
        (True, MoECommType.ALLTOALL, 1, CUDAGraphMode.FULL_DECODE_ONLY, 512, 0),
    ],
)
def test_draft_decode_capture_respects_moe_comm_policy(
    draft_moe, method, query_len, mode, limit, expected_max_requests
):
    sizes = [1, 4, 8, 16, 32, 512]
    original_sizes = sizes.copy()
    parent_kwargs: dict[str, Any] = {}

    def parent_init(self, *args, **kwargs):
        parent_kwargs.update(kwargs)
        _parent_init(self, *args, **kwargs)

    with (
        patch.object(SpeculatorCudaGraphManager, "__init__", parent_init),
        patch.object(SpeculatorCudaGraphManager, "needs_capture", return_value=False),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.collect_sorted_captured_token_sizes",
            return_value=[],
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.is_drafter_moe_model",
            return_value=draft_moe,
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.select_moe_comm_method",
            side_effect=lambda size, _: method if size <= limit else MoECommType.ALLTOALL,
        ),
    ):
        AutoRegressiveAclGraphManager(
            _graph_config(),
            torch.device("cpu"),
            mode,
            decode_query_lens={query_len: 512},
            decode_request_sizes=sizes,
        )
    compatible_sizes = parent_kwargs["decode_request_sizes"]
    assert max(compatible_sizes, default=0) == expected_max_requests
    assert sizes == original_sizes

    # Exercise native descriptor creation and dispatch, including the eager
    # boundary, without allocating a device graph or changing the config grid.
    compilation = SimpleNamespace(
        prefill_cudagraph_capture_token_sizes=[4, 8, 12, 16],
        decode_cudagraph_capture_request_sizes=[1, 2, 3, 4],
        max_decode_cudagraph_capture_tokens=None,
        max_cudagraph_capture_size=4096,
    )
    native: Any = SimpleNamespace(
        compilation_config=compilation,
        cudagraph_mode=mode,
        max_num_reqs=512,
        decode_query_len=query_len,
        decode_max_reqs={query_len: 512},
        decode_request_sizes=compatible_sizes,
        varlen_decode=False,
        lora_capture_cases=[0],
        vllm_config=SimpleNamespace(
            uniform_decode_query_len=4,
            model_config=SimpleNamespace(max_model_len=512),
            cache_config=SimpleNamespace(use_kda_recoverssm=False),
        ),
        _capture_descs={},
        _decode_descs={},
        _candidates={},
        _graphs_captured=True,
        _maybe_ubatch_twin=lambda _: None,
        _resolve_effective_loras=lambda count: count,
    )
    CudaGraphManager._init_candidates(native)
    captured = [desc for descs in native._capture_descs.values() for desc in descs]
    if mode == CUDAGraphMode.NONE:
        assert not captured
    else:
        assert max((desc.num_reqs for desc in captured), default=0) == expected_max_requests
    if draft_moe and query_len == 1 and method == MoECommType.MC2 and mode != CUDAGraphMode.NONE:
        at_limit = CudaGraphManager.dispatch(native, limit, limit, uniform_token_count=1, num_active_loras=0)
        above_limit = CudaGraphManager.dispatch(native, limit + 1, limit + 1, uniform_token_count=1, num_active_loras=0)
        assert at_limit.cg_mode == CUDAGraphMode.FULL
        assert above_limit.cg_mode == CUDAGraphMode.NONE
        assert above_limit.num_reqs == limit + 1
        assert above_limit.num_tokens == limit + 1
    assert compilation.decode_cudagraph_capture_request_sizes == [1, 2, 3, 4]


def test_run_fullgraph_uses_updatable_graph():
    """Verify full-graph replay uses the updatable graph path."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.update_stream = MagicMock()
    manager.is_draft_model_prefill = False
    backend = object()
    draft_vllm_config = object()
    draft_attn_metadatas = [{"draft": object()}]
    manager.speculator = SimpleNamespace(
        attn_backend=backend,
        draft_vllm_config=draft_vllm_config,
        build_draft_attn_metadatas=MagicMock(return_value=draft_attn_metadatas),
    )
    manager._updatable_graph_replay = MagicMock(return_value="result")  # type: ignore[method-assign]
    manager._graph_replay = MagicMock()  # type: ignore[method-assign]
    desc = SimpleNamespace(num_tokens=8, num_reqs=2)
    with patch(
        "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.use_updatable_graph",
        return_value=True,
    ):
        result = manager.run_fullgraph(desc)
    assert result == "result"
    manager.speculator.build_draft_attn_metadatas.assert_called_once_with(2, 8, False)
    manager._updatable_graph_replay.assert_called_once_with(
        desc,
        draft_attn_metadatas,
    )
    manager._graph_replay.assert_not_called()


def test_run_fullgraph_uses_legacy_graph():
    """Verify full-graph replay falls back to the legacy graph path."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.update_stream = MagicMock()
    manager.is_draft_model_prefill = False
    backend = object()
    draft_vllm_config = object()
    draft_attn_metadatas = [{"draft": object()}]
    manager.speculator = SimpleNamespace(
        attn_backend=backend,
        draft_vllm_config=draft_vllm_config,
        build_draft_attn_metadatas=MagicMock(return_value=draft_attn_metadatas),
    )
    manager._updatable_graph_replay = MagicMock()  # type: ignore[method-assign]
    manager._graph_replay = MagicMock(return_value="result")  # type: ignore[method-assign]
    desc = SimpleNamespace(num_tokens=8, num_reqs=2)
    with patch(
        "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.use_updatable_graph",
        return_value=False,
    ):
        result = manager.run_fullgraph(desc)
    assert result == "result"
    manager.speculator.build_draft_attn_metadatas.assert_called_once_with(2, 8, False)
    manager._graph_replay.assert_called_once_with(
        desc,
        backend,
        8,
        draft_vllm_config,
        draft_attn_metadatas,
    )
    manager._updatable_graph_replay.assert_not_called()


@pytest.mark.parametrize("warmup", [False, True])
def test_capture_draft_prefill_prepares_pcp_inputs_and_runs_forward(warmup):
    """Draft prefill capture stages PCP metadata before invoking its forward."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.speculator = object()
    manager.is_draft_model_prefill = True
    manager.max_num_reqs = 4
    manager.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1))
    forward_fn = MagicMock()
    model_state, input_buffers, block_tables, kv_cache_config = (object() for _ in range(4))
    attn_groups: Any = object()
    pcp_manager = MagicMock()
    metadata, slots = object(), object()
    desc = SimpleNamespace(num_tokens=8, num_reqs=2, cg_mode=CUDAGraphMode.FULL, max_query_len=4, uniform_token_count=4)

    def capture_side_effect(manager_arg, create_forward_fn, progress_bar_desc=None):
        assert manager_arg is manager
        create_forward_fn(desc, warmup)(CUDAGraphMode.FULL)

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.communicator_switch",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.model_capture_wrapper",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.prepare_inputs_to_capture",
            return_value=(metadata, slots),
        ) as prepare_inputs,
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.CudaGraphManager.capture",
            side_effect=capture_side_effect,
        ),
    ):
        manager.capture(
            forward_fn, model_state, input_buffers, block_tables, attn_groups, kv_cache_config, pcp_manager=pcp_manager
        )
    prepare_inputs.assert_called_once_with(
        2,
        8,
        model_state,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        full_cudagraph=True,
        max_query_len=4,
        pcp_manager=pcp_manager,
    )
    forward_fn.assert_called_once_with(2, 8, metadata, slots, None, CUDAGraphMode.FULL)


def test_capture_draft_decode_prepares_inputs_and_runs_forward():
    """Verify draft decode capture prepares inputs and invokes the forward path."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.speculator = SimpleNamespace(num_speculative_steps=3)
    manager.is_draft_model_prefill = False
    manager.max_num_reqs = 3
    # vLLM #53934 turned `dp_size` into a read-only property backed by
    # `vllm_config.parallel_config.data_parallel_size`.
    manager.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=2))
    forward_fn = MagicMock()
    model_state = object()
    input_buffers = SimpleNamespace(seq_lens_cpu=torch.tensor([10, 20, 30], dtype=torch.int32))
    block_tables = object()
    attn_groups: Any = object()
    kv_cache_config = object()
    desc_fields = {"num_tokens": 4, "num_reqs": None, "cg_mode": CUDAGraphMode.FULL}
    # vLLM main (#58275) reads max_query_len/uniform_token_count off the
    # descriptor when preparing capture inputs.
    desc_fields.update(max_query_len=None, uniform_token_count=None)
    desc = SimpleNamespace(**desc_fields)

    def capture_side_effect(manager_arg, create_forward_fn, progress_bar_desc=None):
        """Execute the captured forward function for the test descriptor."""
        runner = create_forward_fn(desc, False)
        runner(CUDAGraphMode.FULL)

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.communicator_switch",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.model_capture_wrapper",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.prepare_inputs_to_capture",
            return_value=(None, None),
        ) as prepare_inputs,
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.CudaGraphManager.capture",
            side_effect=capture_side_effect,
        ),
    ):
        manager.capture(forward_fn, model_state, input_buffers, block_tables, attn_groups, kv_cache_config)

    expected_capture_kwargs: dict[str, Any] = {"full_cudagraph": True}
    expected_capture_kwargs["max_query_len"] = None
    expected_capture_kwargs["pcp_manager"] = None
    prepare_inputs.assert_called_once_with(
        3,
        4,
        model_state,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        **expected_capture_kwargs,
    )
    args = forward_fn.call_args.args
    assert args[0] == 3
    assert args[1] is False
    # The full-graph capture invokes the draft steps without replaying a graph.
    assert args[2].cg_mode == CUDAGraphMode.NONE
    assert args[2].num_tokens == 4
    assert args[2].num_reqs == 3
    assert torch.equal(args[3], torch.tensor([4, 4], dtype=torch.int32))
    assert torch.equal(args[4], torch.tensor([10, 20, 30], dtype=torch.int32))
    # vLLM #60335 passes `num_speculative_steps` on main.
    assert args[5] == 3


def test_graph_replay_updates_full_graph_params():
    """Verify legacy graph replay updates full-graph parameters correctly."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.update_stream = MagicMock()
    manager.is_draft_model_prefill = False
    draft_attn_metadatas = [{"draft": object()}]
    speculative_config = object()
    manager.speculator = SimpleNamespace(
        dp_size=2,
        model_state=SimpleNamespace(attn_metadata={"draft": object()}),
        speculative_config=speculative_config,
    )
    desc = SimpleNamespace(
        num_reqs=2,
        num_tokens=4,
        cg_mode=CUDAGraphMode.FULL,
    )
    attn_backend = object()
    draft_vllm_config = object()
    current_stream = object()
    forward_context = object()
    extra_ctx = SimpleNamespace()

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.torch.npu.current_stream",
            return_value=current_stream,
        ),
        patch.object(
            SpeculatorCudaGraphManager,
            "run_fullgraph",
            return_value="result",
        ) as parent_replay,
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.set_current_vllm_config",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.set_forward_context",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.get_forward_context",
            return_value=forward_context,
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph._EXTRA_CTX",
            extra_ctx,
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.update_full_graph_params"
        ) as update_params,
    ):
        result = manager._graph_replay(
            desc,
            attn_backend,
            4,
            draft_vllm_config,
            draft_attn_metadatas,
        )

    assert result == "result"
    assert extra_ctx.is_draft_model is True
    assert extra_ctx.is_draft_model_prefill is False
    manager.update_stream.wait_stream.assert_called_once_with(current_stream)
    parent_replay.assert_called_once_with(desc)
    update_params.assert_called_once_with(
        attn_backend,
        manager.update_stream,
        forward_context,
        4,
        draft_vllm_config,
        speculative_config,
        draft_attn_metadatas=draft_attn_metadatas,
    )


@pytest.mark.parametrize("use_dcp,architecture", [(False, "GQA"), (True, "MLA")])
@pytest.mark.parametrize("is_prefill", [False, True])
def test_updatable_graph_replay_uses_param_source(use_dcp, architecture, is_prefill):
    """Resolve the parameter source built for the current draft graph."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.update_stream = MagicMock()
    manager.is_draft_model_prefill = is_prefill
    desc = MagicMock(num_reqs=2)
    graph = MagicMock()
    resolved_tasks = object()
    graph.resolve_tasks.return_value = resolved_tasks
    manager.graphs = {desc: graph}
    steps = [{"draft": object()} for _ in range(1 if is_prefill else 2)]
    source = object()
    manager.speculator = SimpleNamespace(
        use_dcp=use_dcp,
        attn_architecture=architecture,
        build_param_source=MagicMock(return_value=source),
    )
    current_stream = object()

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.UpdatableGraph",
            MagicMock,
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.torch.npu.current_stream",
            return_value=current_stream,
        ),
        patch.object(
            SpeculatorCudaGraphManager,
            "run_fullgraph",
            return_value="result",
        ) as parent_replay,
    ):
        result = manager._updatable_graph_replay(desc, steps)

    manager.speculator.build_param_source.assert_called_once_with(2, steps[0], is_prefill, num_tokens=desc.num_tokens)
    assert result == "result"
    graph.resolve_tasks.assert_called_once_with(source)
    manager.update_stream.wait_stream.assert_called_once_with(current_stream)
    parent_replay.assert_called_once_with(desc)
    graph.update.assert_called_once_with(manager.update_stream, resolved_tasks)


@pytest.mark.parametrize(
    "use_dcp,architecture,is_prefill",
    [(True, "MLA", True), (True, "MLA", False), (True, "GQA", True), (False, "MLA", True)],
)
def test_target_dependent_param_source_selects_metadata_or_fia(use_dcp, architecture, is_prefill):
    from vllm_ascend.compilation.updatable_graph import ContextSource, SharedSource
    from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator

    metadata = {"layer": object()}
    params = [{"layer_name": "layer", "actual_seq_kvlen": [3]}]
    speculator = SimpleNamespace(
        use_dcp=use_dcp, attn_architecture=architecture, build_fia_params=MagicMock(return_value=params)
    )
    source = AscendTargetDependentARSpeculator.build_param_source(speculator, 2, metadata, is_prefill, num_tokens=4)

    if use_dcp and architecture == "MLA" and is_prefill:
        assert isinstance(source, ContextSource)
        assert source.context is metadata
        speculator.build_fia_params.assert_not_called()
    else:
        assert isinstance(source, SharedSource)
        assert source.params is params
        speculator.build_fia_params.assert_called_once_with(2, metadata, is_prefill, num_tokens=4)


def test_multi_module_param_source_keeps_fia_parameters():
    from vllm_ascend.compilation.updatable_graph import SharedSource
    from vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator import AscendMultiModuleMTPSpeculator

    metadata = {"layer": object()}
    params = [{"layer_name": "layer", "actual_seq_kvlen": [3]}]
    speculator = SimpleNamespace(build_fia_params=MagicMock(return_value=params))
    source = AscendMultiModuleMTPSpeculator.build_param_source(speculator, 2, metadata, False, num_tokens=4)

    assert isinstance(source, SharedSource)
    assert source.params is params
    speculator.build_fia_params.assert_called_once_with(2, metadata, False, num_tokens=4)

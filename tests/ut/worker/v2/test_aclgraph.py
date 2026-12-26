# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.compilation import breakable_cudagraph
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.compilation import breakable_aclgraph
from vllm_ascend.device.hardware_profile import MoECommPolicy
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.v2 import aclgraph_utils
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import (
    AutoRegressiveAclGraphManager,
    CudaGraphManager,
    SpeculatorBatchDescriptor,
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
    self._capture_descs = {}
    self.cudagraph_mode = cudagraph_mode


def _graph_config(pcp_size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size),
        speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace()),
    )


def _query_shape(query_len):
    return {"decode_query_lens": {query_len: 8}}


@pytest.mark.parametrize("case", ["shared", "no_pcp", "dflash", "no_graphs"])
def test_target_capture_orders_pcp_input_reuse(case):
    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.capture_stream = None
    capture_stream = object()
    pcp_manager = None if case == "no_pcp" else object()
    if case == "dflash":
        speculator = MagicMock(spec=DFlashSpeculator)
    else:
        speculator = MagicMock(spec=TargetDependentARSpeculator)
        speculator.prefill_cudagraph_manager = MagicMock(spec=SpeculatorCudaGraphManager)
        speculator.prefill_cudagraph_manager.needs_capture.return_value = case != "no_graphs"
    manager.model_runner = SimpleNamespace(speculator=speculator)

    def capture(*args, **kwargs):
        manager.capture_stream = capture_stream

    with (
        patch.object(aclgraph_utils.ModelCudaGraphManager, "capture", side_effect=capture),
        patch.object(aclgraph_utils, "communicator_switch", return_value=nullcontext()),
        patch.object(torch, "npu", create=True) as npu,
    ):
        manager.capture(torch.nn.Identity(), SimpleNamespace(), None, None, None, [], None, pcp_manager=pcp_manager)

    wait_stream = npu.current_stream.return_value.wait_stream
    if case == "shared":
        wait_stream.assert_called_once_with(capture_stream)
    else:
        wait_stream.assert_not_called()


@pytest.mark.parametrize(
    ("static_kernel", "npugraph_ex", "expect_prepare"),
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_full_capture_static_kernel_warmup(static_kernel, npugraph_ex, expect_prepare):
    desc = cudagraph_utils.BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1)
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.device = torch.device("cpu")
    manager._capture_descs = {CUDAGraphMode.FULL: [desc]}
    manager._max_full_descs_to_capture = None
    manager._capture_mem_samples = None
    manager.ubatch_runner = None
    manager.graphs = {}
    manager.pool = None
    manager.vllm_config = MagicMock()
    manager.compilation_config = manager.vllm_config.compilation_config
    manager.max_num_reqs = 1
    config = SimpleNamespace(enable_static_kernel=static_kernel, enable_npugraph_ex=npugraph_ex)
    warmup_forward, capture_forward = MagicMock(), MagicMock()
    factory = MagicMock(side_effect=[warmup_forward, capture_forward])

    with (
        patch.object(
            aclgraph_utils, "get_ascend_config", return_value=SimpleNamespace(ascend_compilation_config=config)
        ),
        patch.object(
            aclgraph_utils, "prepare_static_kernels", side_effect=lambda forward, _: forward(CUDAGraphMode.NONE)
        ) as prepare,
        patch.object(cudagraph_utils, "graph_capture"),
        patch.object(cudagraph_utils, "capture_pool"),
        patch.object(cudagraph_utils, "current_stream"),
        patch.object(cudagraph_utils, "get_offloader"),
        patch.object(cudagraph_utils, "is_global_first_rank", return_value=False),
        patch.object(cudagraph_utils, "compilation_counter"),
        patch.object(torch.cuda, "graph"),
        patch.object(torch.cuda, "CUDAGraph"),
    ):
        CudaGraphManager.capture(manager, factory)

    if expect_prepare:
        prepare.assert_called_once_with(warmup_forward, config)
    else:
        prepare.assert_not_called()
    warmup_forward.assert_called_once_with(CUDAGraphMode.NONE)
    capture_forward.assert_called_once_with(CUDAGraphMode.FULL)


def _native_parent_init(self, config, device, mode, decode_query_lens, *, decode_request_sizes, **kwargs):
    query_len, max_num_reqs = next(iter(decode_query_lens.items()))
    """Build native dispatch tables without allocating device graphs."""
    manager = SimpleNamespace(
        compilation_config=SimpleNamespace(
            prefill_cudagraph_capture_token_sizes=[4, 8, 12, 16],
            decode_cudagraph_capture_request_sizes=[1, 2, 3, 4],
            max_decode_cudagraph_capture_tokens=None,
            max_cudagraph_capture_size=4096,
        ),
        cudagraph_mode=mode,
        max_num_reqs=max_num_reqs,
        decode_query_len=query_len,
        decode_max_reqs={query_len: max_num_reqs},
        decode_request_sizes=decode_request_sizes,
        varlen_decode=False,
        lora_capture_cases=[0],
        vllm_config=SimpleNamespace(
            uniform_decode_query_len=4,
            model_config=SimpleNamespace(max_model_len=max_num_reqs),
            cache_config=SimpleNamespace(use_kda_recoverssm=False),
        ),
        _capture_descs={},
        _decode_descs={},
        _candidates={},
        _graphs_captured=True,
        _maybe_ubatch_twin=lambda _: None,
        _resolve_effective_loras=lambda count: count,
    )
    CudaGraphManager._init_candidates(manager)
    self.__dict__.update(vars(manager))


def test_breakable_optimizes_each_graph_segment_once():
    class Graph(MagicMock):
        def replay(self):
            raise AssertionError("Optimization must not replay the graph")

    graphs = [Graph(), Graph(), Graph()]
    with (
        patch.object(torch.cuda, "CUDAGraph", side_effect=graphs),
        breakable_cudagraph.BreakableCUDAGraphCapture() as capture,
    ):
        capture.add_eager(lambda: None)
        capture.add_eager(lambda: None)

    entry = SimpleNamespace(capture=capture)
    config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=True))
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)
    wrapper = object.__new__(breakable_aclgraph.BreakableACLGraphWrapper)
    with (
        patch.object(breakable_aclgraph, "get_ascend_config", return_value=config),
        patch.object(breakable_aclgraph, "get_forward_context", return_value=ctx),
        patch.object(breakable_cudagraph.BreakableCUDAGraphWrapper, "_capture"),
    ):
        wrapper._capture(entry, (), {})

    assert entry.capture is capture
    for graph in graphs:
        graph.super_kernel_optimize.assert_called_once_with()


@pytest.mark.parametrize("query_len", [2, 1])
def test_init_draft_prefill_graph(query_len):
    """Verify initialization for the draft prefill graph."""
    with (
        patch.object(SpeculatorCudaGraphManager, "__init__", _parent_init),
        patch.object(SpeculatorCudaGraphManager, "needs_capture", return_value=True),
    ):
        manager = AutoRegressiveAclGraphManager(
            _graph_config(),
            torch.device("cpu"),
            CUDAGraphMode.FULL,
            is_draft_model_prefill=True,
            **_query_shape(query_len),
        )
    assert manager.is_draft_model_prefill is True
    assert manager.speculator is None


@pytest.mark.parametrize(
    ("decode_query_len", "is_prefill", "mode", "expected"),
    [
        (2, True, CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.PIECEWISE),
        (2, True, CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.NONE),
        (1, True, CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.NONE),
        (1, False, CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_DECODE_ONLY),
    ],
)
def test_sharded_pcp_draft_prefill_avoids_full_graphs(decode_query_len, is_prefill, mode, expected):
    """Sharded draft prefill stages inputs and all-gathers outside the forward."""
    with (
        patch.object(SpeculatorCudaGraphManager, "__init__", _parent_init),
        patch.object(SpeculatorCudaGraphManager, "needs_capture", return_value=False),
    ):
        manager = AutoRegressiveAclGraphManager(
            _graph_config(pcp_size=2),
            torch.device("cpu"),
            mode,
            is_draft_model_prefill=is_prefill,
            **_query_shape(decode_query_len),
        )
    assert manager.cudagraph_mode == expected


def test_init_draft_decode_graph():
    """Verify initialization for the draft decode graph."""
    with (
        patch.object(SpeculatorCudaGraphManager, "__init__", _parent_init),
        patch.object(SpeculatorCudaGraphManager, "needs_capture", return_value=True),
    ):
        manager = AutoRegressiveAclGraphManager(
            object(), torch.device("cpu"), CUDAGraphMode.FULL, is_draft_model_prefill=False, **_query_shape(1)
        )
    assert manager.is_draft_model_prefill is False


@pytest.mark.parametrize("enable_lora", [False, True])
@pytest.mark.parametrize(
    ("is_prefill", "query_len", "request_sizes", "draft_quant_type", "full_tokens"),
    [
        (False, 1, [511, 512, 513], QuantType.NONE, {511, 512}),
        (False, 1, [511, 512, 513], QuantType.W8A8MXFP, {511, 512, 513}),
        (True, 4, [128, 256], QuantType.NONE, {512}),
        (True, 4, [128, 256], QuantType.W8A8MXFP, {512, 1024}),
        (True, 4, [128, 256], {"mxfp8": QuantType.W8A8MXFP, "bf16": QuantType.NONE}, {512}),
    ],
)
def test_a5_draft_full_graph_uses_descriptor_tokens(
    monkeypatch, is_prefill, query_len, request_sizes, draft_quant_type, full_tokens, enable_lora
):
    config = _graph_config()
    if enable_lora:
        config.lora_config = SimpleNamespace()
        # All FULL descriptors can use AllGather, including mixed-quantization drafts.
        full_tokens = {size * query_len for size in request_sizes}
    config.parallel_config.enable_expert_parallel = True
    config.parallel_config.tensor_parallel_size = 1
    config.parallel_config.world_size_across_dp = 8
    config.parallel_config.pipeline_parallel_size = 1
    config.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(num_experts_per_tok=10))
    draft_config = config.speculative_config.draft_model_config
    if isinstance(draft_quant_type, dict):
        draft_config.draft_moe_quant_types = draft_quant_type
    else:
        draft_config.draft_moe_quant_type = draft_quant_type
    draft_config.hf_text_config = SimpleNamespace(num_experts_per_tok=4)
    monkeypatch.setattr(afc, "is_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "is_drafter_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "get_ep_group", lambda: SimpleNamespace(world_size=8))
    monkeypatch.setattr(afc, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=1))
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    monkeypatch.setattr(afc, "_mc2_tokens_capacity", 1024)
    monkeypatch.setattr(
        afc,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _: True, moe_comm_policy=MoECommPolicy.CAPACITY_AND_WORLD_SIZE),
    )
    with (
        patch.object(SpeculatorCudaGraphManager, "__init__", _native_parent_init),
        patch("vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.is_drafter_moe_model", return_value=True),
    ):
        draft_config_for_routing = SimpleNamespace(**vars(config))
        draft_config_for_routing.model_config = draft_config
        with afc.mrv2_draft_routing_context(draft_config_for_routing):
            manager = AutoRegressiveAclGraphManager(
                config,
                torch.device("cpu"),
                CUDAGraphMode.FULL_DECODE_ONLY,
                decode_query_lens={query_len: max(request_sizes)},
                is_draft_model_prefill=is_prefill,
                decode_request_sizes=request_sizes,
            )

    assert {desc.num_tokens for desc in manager._capture_descs.get(CUDAGraphMode.FULL, [])} == full_tokens

    for reqs in request_sizes:
        tokens = reqs * query_len
        desc = manager.dispatch(reqs, tokens, uniform_token_count=query_len, num_active_loras=0)
        assert desc.cg_mode == (CUDAGraphMode.FULL if tokens in full_tokens else CUDAGraphMode.NONE)
        assert (desc.num_reqs, desc.num_tokens) == (reqs, tokens)


def test_fused_decode_capture_and_replay_delegate_to_upstream():
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.speculator = SimpleNamespace(
        supports_decode_metadata_update=True,
        speculative_config=SimpleNamespace(uses_dynamic_speculative_decoding=lambda: True),
        build_draft_attn_metadatas=MagicMock(),
    )
    manager.is_draft_model_prefill = False
    args = tuple(object() for _ in range(6))
    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.communicator_switch",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.model_capture_wrapper",
            return_value=nullcontext(),
        ),
        patch.object(SpeculatorCudaGraphManager, "capture", autospec=True) as capture,
    ):
        manager.capture(*args)
    capture.assert_called_once_with(
        manager,
        *args,
        progress_bar_desc="Capturing CUDA graphs",
        specialize_spec_tokens=True,
    )
    manager.update_stream = None
    desc = MagicMock()
    with patch.object(SpeculatorCudaGraphManager, "run_fullgraph", autospec=True, return_value="result") as replay:
        assert manager.run_fullgraph(desc) == "result"
    replay.assert_called_once_with(manager, desc)
    manager.speculator.build_draft_attn_metadatas.assert_not_called()


@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize("verification_width", [3, 0])
def test_capture_draft_prefill_prepares_pcp_inputs_and_runs_forward(warmup, verification_width):
    """Draft prefill capture stages PCP metadata before invoking its forward."""
    query_len = verification_width + 1
    num_tokens = 2 * query_len
    config = _graph_config()
    config.parallel_config.data_parallel_size = 1
    with patch.object(SpeculatorCudaGraphManager, "__init__", _parent_init):
        manager = AutoRegressiveAclGraphManager(
            config, torch.device("cpu"), CUDAGraphMode.FULL, is_draft_model_prefill=True, **_query_shape(query_len)
        )
    manager.speculator = object()
    manager.max_num_reqs = 4
    manager.vllm_config = config
    forward_fn = MagicMock()
    model_state, input_buffers, block_tables, kv_cache_config = (object() for _ in range(4))
    attn_groups: Any = object()
    pcp_manager = MagicMock()
    metadata, slots = {"draft": object()}, object()
    desc = SimpleNamespace(
        num_tokens=num_tokens,
        num_reqs=2,
        cg_mode=CUDAGraphMode.FULL,
        max_query_len=query_len,
        uniform_token_count=query_len,
    )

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
        num_tokens,
        model_state,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        full_cudagraph=True,
        max_query_len=query_len,
        pcp_manager=pcp_manager,
    )
    forward_fn.assert_called_once_with(2, num_tokens, metadata, slots, None, CUDAGraphMode.FULL)


def test_capture_draft_decode_prepares_inputs_and_runs_forward():
    """Verify draft decode capture prepares inputs and invokes the forward path."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.speculator = SimpleNamespace(num_speculative_steps=3, supports_decode_metadata_update=False)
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


def _make_decode_descs(sizes: list[int]):
    descs = [
        cudagraph_utils.BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=s,
            num_reqs=s,
            uniform_token_count=1,
        )
        for s in sorted(sizes, reverse=True)
    ]
    table: list[Any] = []
    for desc in sorted(descs, key=lambda d: d.num_tokens):
        table.extend([desc] * (desc.num_reqs + 1 - len(table)))
    return {CUDAGraphMode.FULL: descs}, {(1, 0, 1): table}


def test_fallback_dynamic_k_prunes_unreachable_graphs_and_forwards_width():
    """Fallback UpdatableGraph capture skips unreachable (desc, k) pairs (vLLM #74881)."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.is_draft_model_prefill = False
    manager.max_num_reqs = 8
    manager._capture_descs, manager._decode_descs = _make_decode_descs([1, 4, 8])
    spec_cfg = SimpleNamespace(
        num_speculative_tokens_per_batch_size=[(1, 2, 4), (3, 4, 2), (5, 6, 1), (7, 8, 0)],
        num_speculative_tokens=4,
        uses_dynamic_speculative_decoding=lambda: True,
    )
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        speculative_config=spec_cfg,
        num_speculative_tokens=4,
    )
    manager.speculator = SimpleNamespace(
        num_speculative_steps=4,
        supports_decode_metadata_update=False,
        speculative_config=spec_cfg,
    )
    forward_fn = MagicMock()
    input_buffers = SimpleNamespace(seq_lens_cpu=torch.arange(1, 9, dtype=torch.int32))
    captured_pairs: list[tuple[int, int]] = []

    def capture_side_effect(mgr, create_forward_fn, progress_bar_desc=None):
        for desc in mgr._capture_descs[CUDAGraphMode.FULL]:
            create_forward_fn(desc)(CUDAGraphMode.FULL)
            captured_pairs.append((desc.num_tokens, forward_fn.call_args.args[5]))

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
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.CudaGraphManager.capture",
            side_effect=capture_side_effect,
        ),
    ):
        manager.capture(forward_fn, object(), input_buffers, object(), [], object())

    # Batch 2 pads to 4 (K=4 and K=2). Batches padding to 8 only use K<=1.
    assert captured_pairs == [(4, 4), (4, 2), (1, 4)]


def test_dynamic_k_pruning_respects_alltoall_truncation_and_keeps_piecewise():
    """Reachable pruning composes with _exclude_alltoall_full_graphs and keeps PIECEWISE."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.is_draft_model_prefill = False
    manager.max_num_reqs = 8
    manager._capture_descs, manager._decode_descs = _make_decode_descs([1, 4, 8])
    piecewise_desc = cudagraph_utils.BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE,
        num_tokens=16,
        num_reqs=16,
    )
    manager._capture_descs[CUDAGraphMode.PIECEWISE] = [piecewise_desc]
    manager._candidates = {}
    spec_cfg = SimpleNamespace(
        num_speculative_tokens_per_batch_size=[(1, 2, 4), (3, 4, 2), (5, 8, 2)],
        num_speculative_tokens=4,
        uses_dynamic_speculative_decoding=lambda: True,
    )
    manager.vllm_config = SimpleNamespace(speculative_config=spec_cfg, num_speculative_tokens=4)
    manager.speculator = SimpleNamespace(speculative_config=spec_cfg)

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.is_drafter_moe_model",
            return_value=True,
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.select_draft_moe_comm_routes",
            side_effect=lambda num_tokens, _cfg: (
                (afc.MoECommType.ALLTOALL, {}) if num_tokens >= 8 else (afc.MoECommType.ALLGATHER, {})
            ),
        ),
    ):
        manager._exclude_alltoall_full_graphs(manager.vllm_config)

    manager._prune_unreachable_dynamic_k_capture_descs(specialize_width=True)
    full_pairs = [(d.num_tokens, d.num_speculative_tokens) for d in manager._capture_descs[CUDAGraphMode.FULL]]
    assert full_pairs == [(4, 4), (4, 2), (1, 4)]
    assert manager._capture_descs[CUDAGraphMode.PIECEWISE] == [piecewise_desc]

    # Second capture pass after release_graphs() must remain idempotent and keep
    # the exact same 3 specialized descriptors rather than dropping to 0.
    manager.graphs = {d: object() for d in manager._capture_descs[CUDAGraphMode.FULL]}
    manager._graphs_captured = True
    manager.breakable_cg_runner = None
    manager.release_graphs()
    manager._prune_unreachable_dynamic_k_capture_descs(specialize_width=True)
    full_pairs_second = [(d.num_tokens, d.num_speculative_tokens) for d in manager._capture_descs[CUDAGraphMode.FULL]]
    assert full_pairs_second == [(4, 4), (4, 2), (1, 4)]
    assert manager._capture_descs[CUDAGraphMode.PIECEWISE] == [piecewise_desc]


def test_updatable_graph_replay_forwards_specialized_spec_steps():
    """Dynamic-K SpeculatorBatchDescriptor passes its K to metadata and param builders."""
    manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    manager.update_stream = MagicMock()
    manager.is_draft_model_prefill = False
    desc = SpeculatorBatchDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=4,
        num_reqs=4,
        uniform_token_count=1,
        num_speculative_tokens=2,
    )
    graph = MagicMock(tasks=[object()])
    resolved_tasks = object()
    graph.resolve_tasks.return_value = resolved_tasks
    manager.graphs = {desc: graph}
    steps = [{"draft": object()}]
    source = object()
    manager.speculator = SimpleNamespace(
        supports_decode_metadata_update=False,
        build_draft_attn_metadatas=MagicMock(return_value=steps),
        build_param_source=MagicMock(return_value=source),
    )

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.UpdatableGraph",
            MagicMock,
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.torch.npu.current_stream",
            return_value=object(),
        ),
        patch.object(SpeculatorCudaGraphManager, "run_fullgraph", return_value="ok"),
    ):
        assert manager.run_fullgraph(desc) == "ok"

    manager.speculator.build_draft_attn_metadatas.assert_called_once_with(4, 4, False, num_speculative_steps=2)
    manager.speculator.build_param_source.assert_called_once_with(
        4, steps[0], False, num_tokens=4, num_speculative_steps=2
    )

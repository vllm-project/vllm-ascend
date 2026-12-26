# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBuffers

from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import (
    AutoRegressiveAclGraphManager,
    get_draft_prefill_cudagraph_mode,
)


def make_manager():
    manager = object.__new__(AutoRegressiveAclGraphManager)
    manager.pcp_model_only = True
    manager.model_replay_desc = None
    manager.model_graph_outputs = {}
    manager.is_draft_model_prefill = True
    manager.max_num_reqs = 4
    manager.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1))
    return manager


@pytest.mark.parametrize(
    "method, draft_type, expected",
    [
        ("mtp", "glm_loop_mtp", CUDAGraphMode.FULL_DECODE_ONLY),
        ("mtp", "deepseek_mtp", CUDAGraphMode.NONE),
        ("eagle3", "glm_loop_mtp", CUDAGraphMode.NONE),
    ],
)
def test_only_glm_loop_mtp_uses_pcp_model_replay(method, draft_type, expected):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2),
        speculative_config=SimpleNamespace(
            method=method, draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=draft_type))
        ),
    )
    assert get_draft_prefill_cudagraph_mode(config, CUDAGraphMode.FULL_DECODE_ONLY) == expected


def test_pcp_reuses_target_dispatch_and_respects_dp_fallback():
    manager = make_manager()
    manager.vllm_config.parallel_config.data_parallel_size = 2
    pcp = SimpleNamespace(draft_prefill_batch=SimpleNamespace(num_tokens=0), target_uniform_token_count=6)
    manager.speculator = SimpleNamespace(pcp_manager=pcp)
    full = BatchExecutionDescriptor(CUDAGraphMode.FULL, 6, 1, uniform_token_count=6)
    manager._graphs_captured = True
    manager._candidates = {(6, 0): [full]}
    manager._decode_descs = {}
    # Even an empty owner has six padded tokens for the uniform target graph.
    assert manager.dispatch(16, 6, None, 0, max_query_len=6).cg_mode == CUDAGraphMode.PIECEWISE
    assert manager.model_replay_desc == full
    # An idle rank must not use a previous target partition.
    pcp.draft_prefill_batch = None
    assert manager.dispatch(1, 6, 6, 0, max_query_len=6).cg_mode == CUDAGraphMode.NONE
    assert manager.model_replay_desc is None
    pcp.draft_prefill_batch = SimpleNamespace(num_tokens=6)
    pcp.target_uniform_token_count = None
    assert manager.dispatch(1, 6, 6, 0, max_query_len=6).cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize("separate_feedback", [False, True])
def test_replay_runs_upstream_restore_and_sampling_with_current_indices(separate_feedback):
    manager = make_manager()
    spec = manager.speculator = object.__new__(AscendMTPSpeculator)
    spec.prefill_cudagraph_manager = manager
    spec.vllm_config = manager.vllm_config
    spec.draft_vllm_config = object()
    spec.dp_size, spec.dp_rank = 1, 0
    spec.max_num_reqs, spec.max_model_len = 3, 128
    spec.supports_mm_inputs = spec.supports_decode_metadata_update = False
    spec.draft_attn_layer_names = set()
    spec.input_buffers = buffers = InputBuffers(3, 6, torch.device("cpu"))
    spec.idx_mapping = torch.tensor([2, 1, 0])
    spec.hidden_states = torch.zeros(6, 1)
    spec.draft_tokens = torch.zeros(3, 2, dtype=torch.int64)
    spec.sample_src_positions = torch.zeros(3, dtype=torch.int64)
    spec.temperature = spec.seeds = spec.current_draft_step = spec.draft_logits = spec.early_exit = None
    spec._copy_request_inputs = MagicMock()
    spec._prepare_eplb_forward = MagicMock()
    spec._build_drafter_attn_metadata = MagicMock(return_value=({}, {}))
    spec.block_tables = MagicMock()
    spec._prepare_decode_inputs = MagicMock()
    spec.decode_cudagraph_manager = MagicMock()
    spec.decode_cudagraph_manager.dispatch.return_value = BatchExecutionDescriptor(CUDAGraphMode.NONE, 3, 3)
    spec.decode_cudagraph_manager.specialize_spec_tokens.side_effect = lambda desc, k: desc
    spec.sample_draft = MagicMock(side_effect=lambda states, *args: states[:, 0].long())

    def decode(num_reqs, *args):
        spec.draft_tokens[:num_reqs, 1] = spec.hidden_states[:num_reqs, 0].long()

    spec._multi_step_decode = MagicMock(side_effect=decode)
    pcp = spec.pcp_manager = object.__new__(AscendPCPManager)
    pcp.target_uniform_token_count = 2
    pcp.prepare_draft_prefill = MagicMock()
    pcp._draft_input_ids_stash = torch.empty_like(buffers.input_ids)
    pcp._draft_positions_stash = torch.empty_like(buffers.positions)
    pcp._draft_is_padding_stash = torch.empty_like(buffers.is_padding)
    batch = SimpleNamespace(
        num_reqs=3,
        num_tokens=6,
        num_tokens_after_padding=6,
        num_scheduled_tokens=np.full(3, 2),
        seq_lens_cpu_upper_bound=torch.full((3,), 32),
        decode_graph_eligible=True,
        idx_mapping=spec.idx_mapping,
    )
    # Only the local padded shape fits this graph. Sampling still needs all three requests.
    full = BatchExecutionDescriptor(CUDAGraphMode.FULL, 4, 2, uniform_token_count=2)
    manager._candidates = {(4, 0): [full]}
    manager._decode_descs = {}

    def model(input_ids, positions, **kwargs):
        assert pcp._staged_draft_inputs is not None
        assert torch.equal(positions, pcp.draft_prefill_batch.positions)
        local = input_ids.float().view(4, 1)
        return local, local + 100 if separate_feedback else local

    spec.model = model
    manager.run_fullgraph = MagicMock(side_effect=lambda desc: model(buffers.input_ids[:4], buffers.positions[:4]))

    def run(captured):
        manager._graphs_captured = captured
        spec.sample_draft.reset_mock()
        spec._multi_step_decode.reset_mock()
        for k, n, indices in [(0, 4, [1, 3, 5]), (2, 2, [0, 3, 4])]:
            spec.last_token_indices = torch.tensor(indices)
            positions = torch.arange(6) + 10 * k
            buffers.positions.copy_(positions)
            buffers.input_ids.fill_(77)
            buffers.is_padding.fill_(True)
            pcp.draft_prefill_batch = SimpleNamespace(
                num_tokens=n,
                num_tokens_after_padding=4,
                input_ids=torch.arange(4) + 10 * k,
                positions=torch.arange(100, 104),
                is_padding=torch.arange(4) >= n,
            )
            # Emulate only the collective, replacing local padding with the remote rows.
            pcp.restore_hidden_states = MagicMock(
                side_effect=lambda x, n=n: torch.cat((x[:n], x[:1] + torch.arange(n, 6)[:, None]))
            )
            drafts = spec.propose(batch, {}, {}, torch.zeros(4, 1), *([None] * 7), num_speculative_tokens=k)
            assert pcp.restore_hidden_states.call_count == (2 if separate_feedback else 1)
            assert pcp._staged_draft_inputs is None and pcp.draft_prefill_batch is None
            assert manager.model_replay_desc is None
            assert buffers.input_ids.eq(77).all() and buffers.is_padding.all()
            if k == 0:
                spec.sample_draft.assert_not_called()
                spec._multi_step_decode.assert_not_called()
                assert drafts.eq(-1).all()
                assert torch.equal(buffers.positions, positions)
            else:
                spec.sample_draft.assert_called_once()
                spec._multi_step_decode.assert_called_once()
                assert torch.equal(spec.sample_src_positions, positions[indices] + 1)
                assert torch.equal(drafts[:, 0], positions[indices])
                assert torch.equal(drafts[:, 1], drafts[:, 0] + (100 if separate_feedback else 0))
        return drafts.clone()

    upstream = "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator."
    prefix = "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator."
    with (
        patch(upstream + "prepare_prefill_inputs"),
        patch(upstream + "set_forward_context", return_value=nullcontext()),
        patch(prefix + "build_attn_metadata_wrapper", return_value=nullcontext()),
        patch(prefix + "torch_gather_wrapper", return_value=nullcontext()),
        patch.object(spec, "_lmhead_pad_size_context", return_value=nullcontext()),
    ):
        eager = run(False)
        manager.run_fullgraph.assert_not_called()
        assert torch.equal(run(True), eager)
        assert manager.run_fullgraph.call_count == 2
        manager.run_fullgraph.assert_called_with(full)


def test_replay_cleans_up_after_staging_error():
    manager = make_manager()
    source = InputBuffers(4, 8, torch.device("cpu"))
    source.input_ids.copy_(torch.arange(8))
    source.positions.copy_(torch.arange(8) + 17)
    source.is_padding.fill_(True)
    pcp = object.__new__(AscendPCPManager)
    pcp.draft_prefill_batch = SimpleNamespace(
        num_tokens_after_padding=4,
        input_ids=torch.arange(4) + 80,
        positions=torch.arange(4) + 90,
        is_padding=torch.zeros(4, dtype=torch.bool),
    )
    pcp._draft_input_ids_stash = torch.empty_like(source.input_ids)
    pcp._draft_positions_stash = torch.empty_like(source.positions)
    pcp._draft_is_padding_stash = torch.empty_like(source.is_padding)
    manager.speculator = SimpleNamespace(pcp_manager=pcp)
    manager.model_replay_desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 4, 2)
    manager.run_fullgraph = MagicMock(side_effect=RuntimeError("forward failed"))
    pcp.get_draft_input_buffers(source, 4)
    assert source.input_ids[0] == 80
    with pytest.raises(RuntimeError, match="forward failed"):
        manager.run_pw_graph(None, {})
    assert manager.model_replay_desc is None
    assert pcp._staged_draft_inputs is None and pcp.draft_prefill_batch is None
    assert torch.equal(source.input_ids, torch.arange(8))
    assert torch.equal(source.positions, torch.arange(8) + 17)
    assert source.is_padding.all()


@pytest.mark.parametrize("warmup", [False, True])
def test_capture_returns_model_outputs_and_preserves_pcp_runtime_state(warmup):
    manager = make_manager()
    previous = object()
    pcp = object.__new__(AscendPCPManager)
    pcp.draft_prefill_batch = previous
    pcp._moe_is_padding = torch.empty(64, dtype=torch.bool)
    pcp.pcp_world_size = 8
    buffers = InputBuffers(4, 8, torch.device("cpu"))
    outputs = (torch.ones(8, 1), torch.zeros(8, 1))

    def run_model(*args):
        inputs, mask = pcp.get_draft_input_buffers(buffers, 8)
        assert inputs is buffers
        assert mask.shape == (64,)
        assert pcp._staged_draft_inputs is None
        return outputs

    manager.speculator = SimpleNamespace(_run_model=MagicMock(side_effect=run_model), input_buffers=buffers)
    desc = BatchExecutionDescriptor(num_tokens=8, num_reqs=2, cg_mode=CUDAGraphMode.FULL, max_query_len=4)
    prefix = "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph."

    def capture(_, create_forward_fn, **kwargs):
        fn = create_forward_fn(desc)
        assert fn(CUDAGraphMode.NONE if warmup else CUDAGraphMode.FULL) is outputs
        assert pcp.draft_prefill_batch is previous
        assert pcp.draft_model_graph_inputs is None

    full_prefill = MagicMock()
    with (
        patch(prefix + "communicator_switch", return_value=nullcontext()),
        patch(prefix + "model_capture_wrapper", return_value=nullcontext()),
        patch(prefix + "prepare_inputs_to_capture", return_value=({}, {})),
        patch(prefix + "CudaGraphManager.capture", side_effect=capture),
    ):
        manager.capture(full_prefill, None, None, None, None, None, pcp_manager=pcp)
    full_prefill.assert_not_called()
    manager.speculator._run_model.assert_called_once()
    if not warmup:
        assert manager.model_graph_outputs[desc] is outputs
    else:
        assert not manager.model_graph_outputs


@pytest.mark.parametrize("updatable", [False, True])
def test_model_replay_returns_captured_outputs_when_upstream_replay_returns_none(updatable):
    manager = make_manager()
    manager.update_stream = object()
    manager.speculator = SimpleNamespace(
        attn_backend=object(),
        draft_vllm_config=object(),
        build_draft_attn_metadatas=MagicMock(return_value=[{}]),
    )
    desc = BatchExecutionDescriptor(num_tokens=6, num_reqs=1, cg_mode=CUDAGraphMode.FULL)
    outputs = (torch.ones(6, 1), torch.zeros(6, 1))
    manager.model_graph_outputs[desc] = outputs
    manager.graphs = {desc: SimpleNamespace(tasks=[object()] if updatable else [])}
    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.SpeculatorCudaGraphManager.run_fullgraph",
            return_value=None,
        ) as replay,
        patch.object(manager, "_updatable_graph_replay", return_value=None) as update,
    ):
        assert manager.run_fullgraph(desc) is outputs
        if updatable:
            update.assert_called_once_with(desc, [{}])
            replay.assert_not_called()
        else:
            replay.assert_called_once_with(desc)
            update.assert_not_called()
    manager.model_replay_desc = desc
    manager.breakable_cg_runner = None
    manager.release_graphs()
    assert not manager.model_graph_outputs and not manager.graphs
    assert manager.model_replay_desc is None

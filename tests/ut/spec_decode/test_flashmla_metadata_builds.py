# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dflash.aclgraph as aclgraph_module
import vllm_ascend.worker.v2.spec_decode.dflash.speculator as dflash_module
import vllm_ascend.worker.v2.spec_decode.dspark.speculator as dspark_module
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


def group(names, *, flashmla=True, builders=True):
    builder = SimpleNamespace(flashmla_state=object() if flashmla else None)
    return SimpleNamespace(
        layer_names=names,
        metadata_builders=[builder] if builders else [],
        get_metadata_builder=lambda index: builder,
    )


def setup_metadata():
    draft = group(["draft.0"])
    state = AscendModelState.__new__(AscendModelState)
    state.pcp_manager = None
    state._offload_req_ids = None
    parallel = SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1)
    spec = SimpleNamespace(
        context_kv_only=False,
        use_dcp=False,
        replicated_pcp=False,
        vllm_config=SimpleNamespace(kv_transfer_config=None),
        attn_vllm_config=SimpleNamespace(parallel_config=parallel),
        attn_groups=[[], [draft]],
        draft_attn_layer_names={"draft.0"},
    )
    return spec, state


def test_filter_preserves_group_indices_mixed_groups_and_independent_draft():
    spec, state = setup_metadata()
    target, draft = group(["target.0"]), group(["draft.0"])
    mixed, fia, empty = group(["target.0", "draft.0"]), group(["draft.0"], flashmla=False), group([])
    builderless = group(["draft.0"], builders=False)
    groups = [[target, draft], [], [mixed, fia, empty, builderless]]
    dflash_module.configure_flashmla_metadata_builds(spec, state, groups)

    batch = SimpleNamespace(is_dummy=False)
    selected = state._target_attn_groups_for_step(groups, batch, CUDAGraphMode.FULL, False)
    assert selected == [[target], [], [mixed, fia, empty, builderless]]
    assert groups == [[target, draft], [], [mixed, fia, empty, builderless]]
    independent = [[group(["draft.0"])]]
    assert state._target_attn_groups_for_step(independent, batch, CUDAGraphMode.FULL, False) is independent


def test_setup_accepts_legacy_dflash_without_context_only_flag():
    spec, state = setup_metadata()
    del spec.context_kv_only
    groups = [[group(["draft.0"])]]
    dflash_module.configure_flashmla_metadata_builds(spec, state, groups)
    assert spec._flashmla_replay_builds_metadata


@pytest.mark.parametrize("guard", ["capture", "dummy", "eager", "piecewise", "pcp", "offload"])
def test_target_metadata_fallbacks(guard):
    spec, state = setup_metadata()
    groups = [[group(["draft.0"])]]
    dflash_module.configure_flashmla_metadata_builds(spec, state, groups)
    batch = SimpleNamespace(is_dummy=guard == "dummy")
    mode = {"eager": CUDAGraphMode.NONE, "piecewise": CUDAGraphMode.PIECEWISE}.get(guard, CUDAGraphMode.FULL)
    if guard == "pcp":
        state.pcp_manager = object()
    if guard == "offload":
        state._offload_req_ids = object()
    assert state._target_attn_groups_for_step(groups, batch, mode, guard == "capture") is groups


@pytest.mark.parametrize(
    "guard",
    ["dcp", "pcp", "replicated_pcp", "kv_transfer", "offload", "context_only", "empty", "mixed", "builderless"],
)
def test_ineligible_setup_clears_previous_optimization(guard):
    spec, state = setup_metadata()
    groups = [[group(["draft.0"])]]
    dflash_module.configure_flashmla_metadata_builds(spec, state, groups)
    assert spec._flashmla_replay_builds_metadata
    if guard == "dcp":
        spec.attn_vllm_config.parallel_config.decode_context_parallel_size = 2
    elif guard == "pcp":
        spec.attn_vllm_config.parallel_config.prefill_context_parallel_size = 2
    elif guard == "replicated_pcp":
        spec.replicated_pcp = True
    elif guard == "kv_transfer":
        spec.vllm_config.kv_transfer_config = object()
    elif guard == "offload":
        state._offload_req_ids = object()
    elif guard == "context_only":
        spec.context_kv_only = True
    elif guard == "empty":
        spec.attn_groups = [[]]
    elif guard == "mixed":
        spec.attn_groups[1].append(group(["draft.fia"], flashmla=False))
    else:
        spec.attn_groups = [[group(["draft.0"], builders=False)]]

    dflash_module.configure_flashmla_metadata_builds(spec, state, groups)
    assert not spec._flashmla_replay_builds_metadata
    assert state._flashmla_target_graph_groups is None


@pytest.mark.parametrize(
    "spec_cls,parent", [(AscendDFlashSpeculator, DFlashSpeculator), (AscendDSparkSpeculator, DSparkSpeculator)]
)
@pytest.mark.parametrize("guard", [None, "eager", "piecewise", "outside_proposal", "other_manager", "local_lengths"])
def test_proposal_skip_preserves_one_real_replay_refresh(monkeypatch, spec_cls, parent, guard):
    metadata = {"draft.0": object()}
    build = MagicMock(return_value=metadata)
    monkeypatch.setattr(parent, "_build_uniform_attn_metadata", build)
    monkeypatch.setattr(aclgraph_module, "use_updatable_graph", lambda backend: False)
    monkeypatch.setattr(dspark_module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(dspark_module, "build_attn_metadata_factory", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(spec_cls, "attn_vllm_config", property(lambda self: SimpleNamespace(parallel_config=object())))
    spec = spec_cls.__new__(spec_cls)
    spec._flashmla_replay_builds_metadata = True
    spec.use_a3_mla_sink = False
    spec.input_batch = SimpleNamespace(num_reqs=3, seq_lens_cpu_upper_bound=torch.tensor([20, 30, 40]))
    spec.num_query_per_req = 2
    spec.input_buffers = SimpleNamespace(positions=object())
    spec.attn_architecture = "MLA"
    spec.attn_backends = {"draft.0": AscendMLABackend}
    spec._group_causal = False
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = spec
    manager._graph_replay = MagicMock(return_value=object())
    spec.query_cudagraph_manager = object() if guard == "other_manager" else manager
    mode = {"eager": CUDAGraphMode.NONE, "piecewise": CUDAGraphMode.PIECEWISE}.get(guard, CUDAGraphMode.FULL)
    desc = BatchExecutionDescriptor(cg_mode=mode, num_tokens=8, num_reqs=4)
    lengths = spec.input_batch.seq_lens_cpu_upper_bound
    local_lengths = lengths if guard == "local_lengths" else None

    with dflash_module.draft_metadata_request_count(spec, 2 if guard == "outside_proposal" else 3):
        result = spec._build_uniform_attn_metadata(desc, 3, 2, lengths, step=2, dcp_local_seq_lens=local_lengths)
        assert (result is None) is (guard is None)
        assert build.call_count == int(guard is not None)
        if guard is None:
            assert manager.run_fullgraph(desc) is manager._graph_replay.return_value
            assert build.call_count == 1
            manager._graph_replay.assert_called_once_with(desc, AscendMLABackend, 8, [metadata])
            kwargs = build.call_args.kwargs
            assert kwargs["num_reqs"] == 3
            assert kwargs["batch_desc"].num_reqs == 4
            assert kwargs["batch_desc"].num_tokens == 8
            assert kwargs["seq_lens_cpu_upper_bound"] is lengths

    assert spec._draft_metadata_num_reqs is None
    assert spec._build_uniform_attn_metadata(desc, 3, 2, lengths, step=2) is metadata

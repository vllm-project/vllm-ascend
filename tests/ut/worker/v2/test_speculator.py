# mypy: disable-error-code="annotation-unchecked, arg-type, assignment, attr-defined, method-assign, misc"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from inspect import signature
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from vllm.config.compilation import CUDAGraphMode
from vllm.config.utils import hash_config_cached
from vllm.model_executor import model_loader
from vllm.model_executor.utils import get_live_param
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.ascend_forward_context import get_mrv2_draft_routing_config
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.context_parallel.common_cp import CPKVScope
from vllm_ascend.attention.dsa_v1 import AscendDSABackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAMetadata
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.device.hardware_profile import MoECommPolicy
from vllm_ascend.distributed.eplb.tensor_ops import make_allgather_mask
from vllm_ascend.ops.fused_moe import routed_experts as experts
from vllm_ascend.quantization.methods.w8a8 import w8a8_mxfp8 as mxfp8
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import pad_num_tokens, vllm_version_is
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers
from vllm_ascend.worker.v2.spec_decode.draft_metadata import draft_metadata_request_count
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
    gather,
    torch_gather_wrapper,
)


def test_calc_next_seq_lens_cpu():
    """Test calculation of the next CPU sequence lengths."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=100))
    seq_lens_cpu = torch.tensor([10, 20, 98, 66], dtype=torch.int32)
    result = speculator._calc_next_seq_lens_cpu(seq_lens_cpu, num_reqs=3, num_reqs_padded=4, step=3)
    expected = torch.tensor([13, 23, 100, 0], dtype=torch.int32)
    torch.testing.assert_close(result, expected)


def test_get_seq_lens_cpu():
    """Test retrieval of CPU sequence lengths."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    buffers = AscendInputBuffers.__new__(AscendInputBuffers)
    buffers.seq_lens_cpu = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32)
    speculator.target_input_buffers = buffers
    result = speculator._get_seq_lens_cpu(num_reqs_padded=4)
    expected = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    assert torch.equal(result, expected)


def test_gather_without_out():
    """Test gather without an output tensor."""
    input_tensor = torch.tensor([[1, 2], [3, 4]])
    index = torch.tensor([[1, 0], [0, 1]])
    result = gather(input_tensor, 1, index)
    expected = torch.tensor([[2, 1], [3, 4]])
    assert torch.equal(result, expected)


def test_gather_with_out():
    """Test gather with a provided output tensor."""
    input_tensor = torch.tensor([[1, 2], [3, 4]])
    index = torch.tensor([[1, 0], [0, 1]])
    out = torch.zeros((2, 2), dtype=torch.int64)
    result = gather(input_tensor, 1, index, out=out)
    expected = torch.tensor([[2, 1], [3, 4]])
    assert result is out
    assert torch.equal(out, expected)


def test_torch_gather_wrapper():
    """Test temporary replacement of torch.gather."""
    original_gather = torch.gather
    with torch_gather_wrapper():
        assert torch.gather is gather
    assert torch.gather is original_gather


def test_maybe_remove_d2t_for_eagle3_same_vocab():
    """Test removing D2T mapping for Eagle3 with the same vocabulary."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.method = "eagle3"
    speculator.draft_model_config = SimpleNamespace(get_vocab_size=lambda: 100)
    draft_model = SimpleNamespace(config=SimpleNamespace(draft_vocab_size=100), draft_id_to_target_id=object())
    speculator._maybe_remove_d2t(draft_model)
    assert draft_model.draft_id_to_target_id is None


def test_maybe_remove_d2t_for_eagle3_different_vocab():
    """Test keeping D2T mapping for Eagle3 with different vocabularies."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.method = "eagle3"
    speculator.draft_model_config = SimpleNamespace(get_vocab_size=lambda: 100)
    mapping = object()
    draft_model = SimpleNamespace(config=SimpleNamespace(draft_vocab_size=80), draft_id_to_target_id=mapping)
    speculator._maybe_remove_d2t(draft_model)
    assert draft_model.draft_id_to_target_id is mapping


def test_maybe_remove_d2t_for_non_eagle3():
    """Test keeping D2T mapping for non-Eagle3 methods."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.method = "mtp"
    mapping = object()
    draft_model = SimpleNamespace(draft_id_to_target_id=mapping)
    speculator._maybe_remove_d2t(draft_model)
    assert draft_model.draft_id_to_target_id is mapping


def test_load_model_disables_mm_inputs_for_pp():
    """Test disabling multimodal inputs when pipeline parallelism is enabled."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=2))
    speculator.supports_mm_inputs = True
    target_model = MagicMock()
    with patch.object(TargetDependentARSpeculator, "load_model") as parent_load_model:
        speculator.load_model(target_model)
    parent_load_model.assert_called_once_with(target_model)
    assert speculator.supports_mm_inputs is False


def test_load_draft_model_calls_remove_d2t():
    """Test D2T cleanup after loading the draft model."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    target_model = MagicMock()
    draft_model = MagicMock()
    target_attn_layer_names = {"layer.0"}
    speculator._maybe_remove_d2t = MagicMock()
    target_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=2))
    speculator.vllm_config = target_config
    speculator.draft_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )

    def load_with_draft_topology(*args):
        assert speculator.vllm_config.parallel_config.decode_context_parallel_size == 1
        return draft_model

    with patch.object(
        TargetDependentARSpeculator, "load_draft_model", side_effect=load_with_draft_topology
    ) as parent_load_draft_model:
        result = speculator.load_draft_model(target_model, target_attn_layer_names)
    parent_load_draft_model.assert_called_once_with(target_model, target_attn_layer_names)
    speculator._maybe_remove_d2t.assert_called_once_with(draft_model)
    assert result is draft_model
    assert speculator.vllm_config is target_config
    assert target_config.parallel_config.decode_context_parallel_size == 2


@pytest.mark.parametrize(
    ("mixed", "resolve_layout"),
    [(False, False), (True, False), (True, True)],
    ids=["mxfp8", "mxfp8-and-bf16", "mxfp8-resolved-during-loading"],
)
def test_mtp_load_records_expert_layouts(monkeypatch, tmp_path, mixed, resolve_layout):
    """Exercise the upstream draft loader with a small MXFP8 checkpoint."""
    checkpoint = tmp_path / "draft.safetensors"
    weights = {
        "w13_weight": torch.zeros(2, 128, 64, dtype=torch.float8_e4m3fn),
        "w2_weight": torch.zeros(2, 64, 64, dtype=torch.float8_e4m3fn),
        "w13_weight_scale": torch.full((2, 128, 2), 127, dtype=torch.uint8),
        "w2_weight_scale": torch.full((2, 64, 2), 127, dtype=torch.uint8),
    }
    save_file(weights, checkpoint)

    speculator = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    speculator.method = "mtp"
    speculator.use_draft_logits = False
    speculator.use_acceptance_estimator = False
    parallel = SimpleNamespace(
        enable_expert_parallel=True,
        prefill_context_parallel_size=1,
        tensor_parallel_size=1,
        world_size_across_dp=8,
        pipeline_parallel_size=1,
    )
    model = SimpleNamespace(runner_type="generate", hf_text_config=SimpleNamespace(num_experts_per_tok=4))
    draft = SimpleNamespace(dtype=torch.bfloat16, hf_config=SimpleNamespace(), hf_text_config=model.hf_text_config)
    spec = SimpleNamespace(
        method=speculator.method,
        use_local_argmax_reduction=None,
        draft_model_config=draft,
        draft_load_config=None,
        draft_lm_head_quantization=None,
        apply_draft_overrides=lambda config: config,
    )
    load_config = SimpleNamespace(load_format="safetensors", device="cpu")
    target_config = SimpleNamespace(
        parallel_config=parallel,
        model_config=model,
        speculative_config=spec,
        load_config=load_config,
        device_config=SimpleNamespace(device=torch.device("cpu")),
        quant_config=None,
    )
    speculator.vllm_config = target_config
    speculator.draft_vllm_config = SimpleNamespace(
        parallel_config=parallel,
        model_config=draft,
        speculative_config=spec,
    )

    scheme = mxfp8.AscendW8A8MXFP8DynamicFusedMoEMethod.__new__(mxfp8.AscendW8A8MXFP8DynamicFusedMoEMethod)
    scheme.use_expert_weight_list = False

    def parent_init(layer, layer_name, quant_type):
        torch.nn.Module.__init__(layer)
        layer.layer_name = layer_name
        layer.quant_config = object()
        layer.quant_method = SimpleNamespace(quant_method=SimpleNamespace(quant_type=quant_type))
        if layer_name == "mxfp8":
            for name, tensor in weights.items():
                layer.register_parameter(name, torch.nn.Parameter(torch.empty_like(tensor), requires_grad=False))

    class TinyCheckpointLoader(model_loader.BaseModelLoader):
        def download_model(self, model_config):
            pass

        def create_model(self, vllm_config, model_config, prefix=""):
            assert model_config is draft
            assert vllm_config.model_config.runner_type == "generate"
            result = torch.nn.Module()
            initial_type = QuantType.NONE if resolve_layout else QuantType.W8A8MXFP
            result.model = torch.nn.ModuleList([experts.AscendRoutedExperts("mxfp8", initial_type)])
            if mixed:
                result.model.append(experts.AscendRoutedExperts("bf16", QuantType.NONE))
            return result

        def load_weights(self, loaded_model, model_config):
            loaded_model.model[0].load_state_dict(load_file(checkpoint))

    def process_weights(loaded_model, *args):
        layer = loaded_model.model[0]
        layer.quant_method.quant_method = scheme
        scheme.process_weights_after_loading(layer)

    ascend_config = SimpleNamespace(
        enable_fused_mc2=1, ascend_compilation_config=SimpleNamespace(enable_static_kernel=False)
    )
    monkeypatch.setattr(model_loader, "get_model_loader", lambda _: TinyCheckpointLoader(load_config))
    monkeypatch.setattr("vllm.model_executor.model_loader.base_loader.process_weights_after_loading", process_weights)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "empty_cache", lambda: None)
    monkeypatch.setattr(experts.RoutedExperts, "__init__", parent_init)
    monkeypatch.setattr(experts, "get_current_vllm_config", lambda: target_config)
    monkeypatch.setattr(mxfp8, "get_current_vllm_config", lambda: target_config)
    monkeypatch.setattr(experts, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(afc, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(afc, "get_ep_group", lambda: SimpleNamespace(world_size=8))
    monkeypatch.setattr(afc, "_mc2_tokens_capacity", 1024)
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    monkeypatch.setattr(afc, "is_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "is_drafter_moe_model", lambda _: True)
    monkeypatch.setattr(
        afc,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _: True, moe_comm_policy=MoECommPolicy.CAPACITY_AND_WORLD_SIZE),
    )
    monkeypatch.setattr("vllm.distributed.parallel_state._PP", SimpleNamespace(world_size=1))
    monkeypatch.setattr(mxfp8, "maybe_trans_nz_with_scale", lambda w, s, **_: (w.transpose(1, 2), s.transpose(1, 2)))
    monkeypatch.setattr(mxfp8, "mxfp8_nz", lambda: SimpleNamespace(cast_kwargs=dict))

    target = torch.nn.Module()
    target.model = torch.nn.Module()
    loaded = speculator.load_draft_model(target, set())
    draft_routing = speculator.draft_vllm_config

    route = afc.MoECommType
    assert hasattr(loaded.model[0], "cann_mega_moe_w13_weight_list")
    assert isinstance(loaded.model[0].w13_weight, torch.nn.Parameter)
    assert loaded.model[0].w13_weight.numel() == 0
    assert get_live_param(loaded.model[0], "w13_weight") is None
    if mixed:
        default_route, layer_routes = afc.select_draft_moe_comm_routes(512, draft_routing)
        assert default_route is route.MC2
        assert layer_routes == {
            "mxfp8": route.FUSED_MC2,
            "bf16": route.MC2,
        }
        default_route, layer_routes = afc.select_draft_moe_comm_routes(1024, draft_routing)
        assert default_route is route.ALLTOALL
        assert layer_routes == {
            "mxfp8": route.FUSED_MC2,
            "bf16": route.ALLTOALL,
        }
    else:
        assert afc.select_draft_moe_comm_routes(128, draft_routing) == (
            route.FUSED_MC2,
            {},
        )
    assert not hasattr(model, "draft_moe_quant_types")
    assert get_mrv2_draft_routing_config() is None


def test_init_cudagraph_manager_enforce_eager():
    """Test CUDA graph manager initialization in eager mode."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.speculative_config = SimpleNamespace(enforce_eager=True)
    speculator.draft_vllm_config = object()
    speculator.prefill_cudagraph_manager = MagicMock()
    speculator.decode_cudagraph_manager = MagicMock()
    speculator.update_stream = object()
    with patch.object(TargetDependentARSpeculator, "init_cudagraph_manager") as parent_init:
        speculator.init_cudagraph_manager(CUDAGraphMode.FULL)
    parent_init.assert_called_once_with(CUDAGraphMode.NONE)
    assert speculator.prefill_cudagraph_manager.speculator is speculator
    assert speculator.decode_cudagraph_manager.speculator is speculator
    assert speculator.prefill_cudagraph_manager.update_stream is speculator.update_stream
    assert speculator.decode_cudagraph_manager.update_stream is speculator.update_stream


def test_init_cudagraph_manager_keeps_graph_mode():
    """Test preserving CUDA graph mode when eager mode is disabled."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.speculative_config = SimpleNamespace(enforce_eager=False)
    speculator.draft_vllm_config = object()
    speculator.prefill_cudagraph_manager = MagicMock()
    speculator.decode_cudagraph_manager = MagicMock()
    speculator.update_stream = object()

    def check_draft_config(_mode):
        assert get_mrv2_draft_routing_config() is speculator.draft_vllm_config

    with patch.object(
        TargetDependentARSpeculator, "init_cudagraph_manager", side_effect=check_draft_config
    ) as parent_init:
        speculator.init_cudagraph_manager(CUDAGraphMode.FULL)
    parent_init.assert_called_once_with(CUDAGraphMode.FULL)
    assert get_mrv2_draft_routing_config() is None


def test_run_model_scopes_draft_routing_before_upstream_forward():
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.vllm_config = object()
    speculator.draft_vllm_config = object()
    result = (torch.empty(0), torch.empty(0))

    def run_upstream(*args):
        assert get_mrv2_draft_routing_config() is speculator.draft_vllm_config
        return result

    with patch.object(TargetDependentARSpeculator, "_run_model", side_effect=run_upstream):
        assert speculator._run_model(8, None, None, None) is result
    assert get_mrv2_draft_routing_config() is None


@pytest.mark.parametrize("supports_update", [False, True])
def test_decode_updates_attn_metadata(supports_update):
    """Test updating attention metadata during draft decoding."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.supports_decode_metadata_update = supports_update
    attn_metadata = {"layer.0": MagicMock()}
    speculator._update_decode_attn_metadata = MagicMock()
    with patch.object(TargetDependentARSpeculator, "_decode") as parent_generate:
        # main always passes the per-batch step count; there is no fallback to
        # the configured count.
        speculator._decode(2, 4, attn_metadata, None, None, num_speculative_steps=3)
    expected_args: tuple[Any, ...] = (2, 4, attn_metadata, None, None, CUDAGraphMode.NONE)
    # vLLM #60335 added `num_speculative_steps` on main.
    expected_args = (*expected_args, 3)
    parent_generate.assert_called_once_with(*expected_args)
    if supports_update:
        speculator._update_decode_attn_metadata.assert_not_called()
    else:
        speculator._update_decode_attn_metadata.assert_called_once_with(attn_metadata, 1, 2)


def test_decode_skips_update_without_attn_metadata():
    """Test skipping metadata updates when attention metadata is absent."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.num_speculative_steps = 3
    speculator._update_decode_attn_metadata = MagicMock()
    with patch.object(TargetDependentARSpeculator, "_decode"):
        speculator._decode(2, 4, None, None, None)
    speculator._update_decode_attn_metadata.assert_not_called()


def test_multi_step_decode_full_graph():
    """A 10-row idle-DP dummy batch on an 8-row draft graph keeps row 8 empty.

    Upstream drops the dummy rows the draft never prepared (7 of 10 target
    rows), so the replay publishes 7 and rebuilds its metadata and FIA
    parameters for those rows inside the 8-row captured capacity, leaving
    the padding row with a zero KV length instead of borrowing the target
    row length.
    """
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.attn_architecture = "GQA"
    speculator.use_dcp = False
    speculator.draft_attn_layer_names = {"draft"}
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=1024))
    speculator.input_batch = SimpleNamespace(
        num_reqs=10,
        seq_lens_np=np.arange(10, 20, dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.arange(10, 20, dtype=torch.int32),
    )
    speculator.input_buffers = SimpleNamespace(
        draft_seq_lens_cpus=[
            torch.arange(8, dtype=torch.int32),
            torch.arange(8, dtype=torch.int32) + 1,
        ]
    )
    speculator.model_state = SimpleNamespace(attn_metadata={"draft": object()})
    per_step = SimpleNamespace(seq_lens_cpu=None, seq_lens_list=None, actual_seq_lengths_q=None)
    speculator._build_uniform_attn_metadata = MagicMock(return_value={"draft": per_step})
    speculator._get_seq_lens_cpu = MagicMock(return_value=torch.arange(8, dtype=torch.int32))

    replayed: dict[str, Any] = {}

    def replay(desc):
        replayed["metadata"] = speculator.build_draft_attn_metadatas(desc.num_reqs, desc.num_tokens, False)
        block_tables = torch.zeros(desc.num_reqs, 4, dtype=torch.int32)
        replayed["params"] = speculator.build_fia_params(
            desc.num_reqs, {"draft": SimpleNamespace(block_tables=block_tables)}, False
        )

    speculator.decode_cudagraph_manager = MagicMock()
    speculator.decode_cudagraph_manager.run_fullgraph.side_effect = replay
    batch_desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_reqs=8, num_tokens=8)
    with patch.object(TargetDependentARSpeculator, "_multi_step_decode") as parent_decode:
        speculator._multi_step_decode(7, False, batch_desc, None)

    speculator.decode_cudagraph_manager.run_fullgraph.assert_called_once_with(batch_desc)
    assert speculator._draft_metadata_num_reqs is None
    assert speculator.input_batch.num_reqs == 10
    parent_decode.assert_not_called()

    kwargs = speculator._build_uniform_attn_metadata.call_args.kwargs
    assert kwargs["num_reqs"] == 7
    assert kwargs["batch_desc"].num_reqs == 8
    assert replayed["metadata"][0]["draft"].seq_lens_list == [1, 2, 3, 4, 5, 6, 7, 0]

    params = replayed["params"]
    assert [entry["actual_seq_kvlen"] for entry in params] == [
        [11, 12, 13, 14, 15, 16, 17, 0],
        [12, 13, 14, 15, 16, 17, 18, 0],
    ]
    for entry in params:
        assert len(entry["actual_seq_qlen"]) == 8
        assert entry["block_table"].shape[0] == 8


@pytest.mark.parametrize("qsa_enabled", [False, True])
def test_refresh_qsa_schedules_after_fused_metadata_update(qsa_enabled):
    from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMTP

    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator._use_model_draft_metadata_update = qsa_enabled
    speculator.model = object.__new__(AscendQwen4ExpMTP) if qsa_enabled else object()
    attn_metadata = {
        "main": SimpleNamespace(qsa_graph_query_offsets=torch.tensor([0, 1], dtype=torch.int32)),
        "indexer": SimpleNamespace(seq_lens=torch.tensor([3], dtype=torch.int32)),
    }

    def refresh_indexer(metadata, num_reqs):
        assert num_reqs == 1
        metadata["indexer"].seq_lens.add_(1)

    if qsa_enabled:

        def prepare(metadata, *, full_graph):
            assert full_graph
            assert metadata["indexer"].seq_lens.tolist() == [4]

        speculator.model._draft_qsa_input_adapter = SimpleNamespace(
            prepare_attention_metadata=MagicMock(side_effect=prepare)
        )

    with patch.object(TargetDependentARSpeculator, "_update_draft_decode_metadata", side_effect=refresh_indexer):
        speculator._update_draft_decode_metadata(attn_metadata, 1)

    assert attn_metadata["indexer"].seq_lens.tolist() == [4]
    if qsa_enabled:
        speculator.model._draft_qsa_input_adapter.prepare_attention_metadata.assert_called_once_with(
            attn_metadata, full_graph=True
        )


@pytest.mark.parametrize("kwarg_form", [False, True], ids=["positional", "keyword"])
def test_multi_step_decode_forwards_explicit_speculative_steps(kwarg_form):
    """main forwards the per-batch `num_speculative_steps` from `propose`."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    batch_desc = SimpleNamespace(cg_mode=CUDAGraphMode.NONE)
    seq_lens_cpu_upper_bound = torch.tensor([10, 20], dtype=torch.int32)
    # The keyword case must not also pass 5 positionally: that would bind
    # `num_speculative_steps` twice.
    positional_steps = () if kwarg_form else (5,)
    steps_kwargs = {"num_speculative_steps": 5} if kwarg_form else {}
    with patch.object(TargetDependentARSpeculator, "_multi_step_decode") as parent_decode:
        speculator._multi_step_decode(
            2, False, batch_desc, None, seq_lens_cpu_upper_bound, *positional_steps, **steps_kwargs
        )
    # The subclass forwards to the upstream parent positionally, so both
    # caller forms must end up as the same positional call.
    parent_decode.assert_called_once_with(2, False, batch_desc, None, seq_lens_cpu_upper_bound, 5)


def test_prefill_filters_target_only_metadata():
    """Test filtering target-only metadata during prefill."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    draft_metadata = object()
    target_metadata = object()
    attn_metadata = {"draft": draft_metadata, "target": target_metadata}
    slot_mappings = {"draft": torch.tensor([1])}
    speculator.draft_attn_layer_names = {"draft"}
    with patch.object(TargetDependentARSpeculator, "_prefill") as parent_prefill:
        speculator._prefill(2, 4, attn_metadata, slot_mappings, None)
    expected_args = [
        2,
        4,
        {"draft": draft_metadata},
        slot_mappings,
        None,
        CUDAGraphMode.NONE,
        None,
    ]
    # vLLM main added `skip_sample` and forwards it to the upstream _prefill.
    expected_args.append(False)
    parent_prefill.assert_called_once_with(*expected_args)


@pytest.mark.parametrize("runtime_mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
def test_prefill_preserves_mla_query_lengths_from_caller(runtime_mode):
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.draft_attn_layer_names = {"draft"}
    speculator._lmhead_pad_size_context = MagicMock(side_effect=lambda **kwargs: nullcontext())
    metadata = AscendMLAMetadata.__new__(AscendMLAMetadata)
    metadata.num_decode_tokens = 2
    metadata.decode = SimpleNamespace(actual_seq_lengths_q=[2, 4, 6, 8], seq_lens_list=[10, 0, 0, 0])
    slot_mappings = {"draft": object()}
    metadata.slot_mapping = slot_mappings["draft"]
    with patch.object(TargetDependentARSpeculator, "_prefill") as parent_prefill:
        speculator._prefill(1, 8, {"draft": metadata}, slot_mappings, None, runtime_mode)

    parent_prefill.assert_called_once()
    forwarded = parent_prefill.call_args.args[2]["draft"]
    assert forwarded is metadata
    assert metadata.decode.actual_seq_lengths_q == [2, 4, 6, 8]
    assert parent_prefill.call_args.args[3] is slot_mappings


@pytest.mark.parametrize("skip_sample", [False, True])
def test_prefill_forwards_skip_sample_on_main(skip_sample):
    """Preserve upstream prefill arguments inside the LMHead padding scope."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.method = "mtp"
    speculator.max_num_reqs = 8
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))
    draft_metadata = object()
    attn_metadata = {"draft": draft_metadata}
    speculator.draft_attn_layer_names = {"draft"}

    def parent(*args):
        assert speculator._lmhead_pad_size == 2

    module = "vllm_ascend.worker.v2.spec_decode."
    with (
        patch(module + "lmhead_tp_utils.lmhead_tp_enable", return_value=True),
        patch.object(TargetDependentARSpeculator, "_prefill", side_effect=parent) as parent_prefill,
    ):
        speculator._prefill(2, 4, attn_metadata, None, None, skip_sample=skip_sample)
    expected_args = [2, 4, attn_metadata, None, None, CUDAGraphMode.NONE, None]
    expected_args.append(skip_sample)
    parent_prefill.assert_called_once_with(*expected_args)
    assert speculator._lmhead_pad_size is None


def _make_decode_speculator() -> AscendTargetDependentARSpeculator:
    """Bare speculator pre-wired for decode-only metadata build tests."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.supports_decode_metadata_update = False
    speculator._sparse_kv_offload_metadata = SimpleNamespace(build_kwargs=MagicMock(return_value=None))
    speculator.model_state = object()
    speculator.input_batch = SimpleNamespace(is_prefilling_np=np.array([False, False]))
    speculator.input_buffers = SimpleNamespace(positions=torch.tensor([0, 1]))
    speculator.use_dcp = False
    speculator.draft_vllm_config = SimpleNamespace(parallel_config=object())
    speculator._update_decode_attn_metadata = MagicMock()
    return speculator


def test_build_uniform_attn_metadata_sets_decode_only():
    """Test uniform attention metadata is marked decode-only."""
    speculator = _make_decode_speculator()
    metadata = SimpleNamespace(attn_state=None)
    speculator.arange_np = np.arange(3, dtype=np.int32)
    batch_desc = SimpleNamespace(num_tokens=2)
    seq_lens = torch.tensor([10, 20], dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_factory",
            return_value=nullcontext(),
        ),
        patch.object(
            TargetDependentARSpeculator,
            "_build_attn_metadata",
            return_value={"draft": metadata},
        ),
    ):
        result = speculator._build_uniform_attn_metadata(
            batch_desc,
            2,
            1,
            seq_lens,
            1,
        )

    assert result == {"draft": metadata}
    assert metadata.attn_state == AscendAttentionState.DecodeOnly
    speculator._sparse_kv_offload_metadata.build_kwargs.assert_called_once()
    speculator._update_decode_attn_metadata.assert_called_once_with(
        {"draft": metadata},
        1,
        2,
    )


def test_build_attn_metadata_sets_decode_only():
    """Test attention metadata is marked decode-only."""
    speculator = _make_decode_speculator()
    speculator.supports_decode_metadata_update = True
    metadata = SimpleNamespace(attn_state=None)
    batch_desc = SimpleNamespace(num_tokens=2)
    query_start_loc_np = np.array([0, 1, 2], dtype=np.int32)
    seq_lens = torch.tensor([10, 20], dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_factory",
            return_value=nullcontext(),
        ),
        patch.object(
            TargetDependentARSpeculator,
            "_build_attn_metadata",
            return_value={"draft": metadata},
        ) as parent_build,
    ):
        result = speculator._build_attn_metadata(
            2,
            batch_desc,
            query_start_loc_np,
            seq_lens,
            1,
        )

    assert result == {"draft": metadata}
    assert metadata.attn_state == AscendAttentionState.DecodeOnly
    parent_build.assert_called_once()
    speculator._sparse_kv_offload_metadata.build_kwargs.assert_called_once()
    speculator._update_decode_attn_metadata.assert_not_called()


def test_build_attn_metadata_delegates_offload_kwargs_once():
    """Pass the helper's exact result to the factory before the parent build."""
    speculator = _make_decode_speculator()
    offload_kwargs = {"req_ids_tensor": torch.tensor([7, 8]), "copy_sfa_draft_index": 1}
    calls = []

    def prepare(*args):
        calls.append("offload")
        return offload_kwargs

    def factory(*args, **kwargs):
        calls.append("factory")
        assert kwargs["offload_kwargs"] is offload_kwargs
        assert kwargs["draft_index"] == 1
        return nullcontext()

    def parent(*args, **kwargs):
        calls.append("parent")
        return None

    build_kwargs = MagicMock(side_effect=prepare)
    speculator._sparse_kv_offload_metadata = SimpleNamespace(build_kwargs=build_kwargs)
    batch_desc = SimpleNamespace(num_tokens=2)
    query_start = np.array([0, 1, 2], dtype=np.int32)
    seq_lens = torch.tensor([10, 20], dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_factory",
            side_effect=factory,
        ),
        patch.object(TargetDependentARSpeculator, "_build_attn_metadata", side_effect=parent),
    ):
        assert speculator._build_attn_metadata(2, batch_desc, query_start, seq_lens, 1) is None

    build_kwargs.assert_called_once_with(speculator.input_batch, speculator.model_state, 2, batch_desc, query_start, 1)
    assert calls == ["offload", "factory", "parent"]


def test_build_draft_attn_metadatas_prefill():
    """Test building draft attention metadata for prefill."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    draft_metadata = object()
    speculator.model_state = SimpleNamespace(attn_metadata={"draft": draft_metadata, "target": object()})
    speculator.draft_attn_layer_names = {"draft"}
    # Draft prefill replays with the target's (rank-local under PCP) metadata.
    result = speculator.build_draft_attn_metadatas(4, 8, True)
    assert result == [{"draft": draft_metadata}]


def test_build_draft_attn_metadatas_decode_updates_each_step():
    """Test updating draft attention metadata for each decode step."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.model_state = SimpleNamespace(attn_metadata={"draft": object(), "target": object()})
    speculator.draft_attn_layer_names = {"draft"}
    speculator.input_batch = SimpleNamespace(num_reqs=2)
    first = {"draft": object()}
    second = {"draft": object()}
    speculator._init_decode_draft_attn_metadatas = MagicMock(return_value=[first, second])
    speculator._update_decode_attn_metadata = MagicMock()
    result = speculator.build_draft_attn_metadatas(4, 4, False)
    assert result == [first, second]
    speculator._update_decode_attn_metadata.assert_any_call(first, 1, 2)
    speculator._update_decode_attn_metadata.assert_any_call(second, 2, 2)
    assert speculator._update_decode_attn_metadata.call_count == 2


def test_draft_decode_skips_host_metadata_updates():
    """Device-managed metadata does not expose host FIA lengths."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    for architecture in ("DSA", "SFA", "FA3"):
        speculator.attn_architecture = architecture
        assert speculator._init_decode_draft_attn_metadatas({"draft": object()}, 4) == []
        speculator._update_decode_attn_metadata({"draft": object()}, 1)


def test_init_decode_draft_attn_metadatas_gqa():
    """Test draft decode metadata initialization for GQA."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.attn_architecture = "GQA"
    speculator.use_dcp = False
    speculator.input_batch = SimpleNamespace(
        num_reqs=2,
        seq_lens_cpu_upper_bound=torch.tensor([10, 20]),
    )
    speculator.input_buffers = SimpleNamespace(
        draft_seq_lens_cpus=[
            torch.tensor([11, 21, 0]),
            torch.tensor([12, 22, 0]),
        ]
    )
    metadata = SimpleNamespace(attn_state=None, seq_lens_cpu=None)
    speculator._build_uniform_attn_metadata = MagicMock(return_value={"draft": metadata})

    result = speculator._init_decode_draft_attn_metadatas(
        {"draft": metadata},
        3,
    )

    assert len(result) == 2
    assert speculator._build_uniform_attn_metadata.call_args.kwargs["num_reqs"] == 2
    assert speculator._build_uniform_attn_metadata.call_args.kwargs["batch_desc"].num_reqs == 3
    assert result[0]["draft"].attn_state == AscendAttentionState.DecodeOnly
    assert torch.equal(
        result[0]["draft"].seq_lens_cpu,
        torch.tensor([11, 21, 0]),
    )
    assert torch.equal(
        result[1]["draft"].seq_lens_cpu,
        torch.tensor([12, 22, 0]),
    )


def test_update_decode_attn_metadata_gqa():
    """Test updating decode attention metadata for GQA."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.attn_architecture = "GQA"
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    speculator.use_dcp = False
    metadata = SimpleNamespace(
        seq_lens_cpu=torch.zeros(4, dtype=torch.int32),
        seq_lens_list=None,
        actual_seq_lengths_q=None,
    )
    speculator._get_seq_lens_cpu = MagicMock(return_value=torch.tensor([10, 20, 31, 7], dtype=torch.int32))
    speculator._update_decode_attn_metadata({"draft": metadata}, step=2, num_reqs=3)
    assert metadata.seq_lens_list == [12, 22, 32, 0]
    assert metadata.actual_seq_lengths_q == [1, 2, 3, 4]
    assert torch.equal(metadata.seq_lens_cpu, torch.tensor([12, 22, 32, 0], dtype=torch.int32))


def test_build_fia_params_prefill():
    """Test building FIA parameters for prefill."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    block_table = torch.arange(12).reshape(4, 3)
    metadata = SimpleNamespace(
        block_tables=block_table,
        actual_seq_lengths_q=[1, 2],
        seq_lens_list=[10, 20],
        decode=SimpleNamespace(actual_seq_lengths_q=[1, 2], seq_lens_list=[10, 20]),
    )
    speculator.use_dcp = False
    speculator.model_state = SimpleNamespace(attn_metadata={"draft": metadata})
    speculator.draft_attn_layer_names = {"draft"}
    result = speculator.build_fia_params(3, {"draft": metadata}, True)
    assert len(result) == 1
    assert result[0]["layer_name"] == "draft"
    assert result[0]["actual_seq_lengths"] == [1, 2]
    assert result[0]["actual_seq_lengths_kv"] == [10, 20]
    assert result[0]["actual_seq_qlen"] == [1, 2]
    assert result[0]["actual_seq_kvlen"] == [10, 20]
    assert result[0]["block_table"].shape == (4, 3)


def test_build_fia_params_decode():
    """Test building FIA parameters for decode."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.use_dcp = False
    metadata = SimpleNamespace(
        block_tables=torch.arange(12).reshape(4, 3),
        decode=SimpleNamespace(actual_seq_lengths_q=[1, 2, 3], seq_lens_list=[10, 29]),
    )
    speculator.model_state = SimpleNamespace(attn_metadata={"draft": metadata})
    speculator.draft_attn_layer_names = {"draft"}
    speculator.input_batch = SimpleNamespace(num_reqs=2, seq_lens_np=np.array([10, 29]))
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=30))
    result = speculator.build_fia_params(3, {"draft": metadata}, False)
    assert len(result) == 2
    assert result[0]["actual_seq_lengths"] == [1, 2, 3]
    assert result[0]["actual_seq_lengths_kv"] == [11, 30, 0]
    assert result[0]["actual_seq_qlen"] == [1, 2, 3]
    assert result[0]["actual_seq_kvlen"] == [11, 30, 0]
    assert result[1]["actual_seq_lengths_kv"] == [12, 30, 0]


def test_build_fia_params_decode_binds_per_layer_block_tables():
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.use_dcp = False
    draft_attn_metadata = {
        "draft.0": SimpleNamespace(block_tables=torch.tensor([[1]], dtype=torch.int32)),
        "draft.1": SimpleNamespace(block_tables=torch.tensor([[2, 3]], dtype=torch.int32)),
    }
    speculator.draft_attn_layer_names = {"draft.0", "draft.1"}
    speculator.input_batch = SimpleNamespace(num_reqs=1, seq_lens_np=np.array([10]))
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    result = speculator.build_fia_params(1, draft_attn_metadata, False)
    assert len(result) == 4
    for entry in result:
        assert entry["block_table"] is draft_attn_metadata[entry["layer_name"]].block_tables


def test_build_fia_params_mla_dcp_decode_uses_local_lengths():
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.use_dcp = True
    speculator.attn_architecture = "MLA"
    speculator.dcp_manager = SimpleNamespace(dcp_world_rank=1)
    speculator.draft_vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=1)
    )
    # Idle-DP dummy: the batch carries 5 rows, the draft prepared 2 in a 3-row graph.
    speculator.input_batch = SimpleNamespace(num_reqs=5, seq_lens_np=np.array([10, 20, 30, 40, 50]))
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    speculator.draft_attn_layer_names = {"draft"}
    metadata = SimpleNamespace(decode=object(), external_flashmla=None)
    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.get_dcp_local_seq_lens",
            side_effect=[torch.tensor([5, 10, 0]), torch.tensor([6, 11, 0])],
        ) as local_lengths,
        draft_metadata_request_count(speculator, 2),
    ):
        result = speculator.build_fia_params(3, {"draft": metadata}, False)

    assert result == [
        {"layer_name": ("draft", CPKVScope.FULL), "actual_seq_kvlen": [5, 10, 0]},
        {"layer_name": ("draft", CPKVScope.FULL), "actual_seq_kvlen": [6, 11, 0]},
    ]
    assert local_lengths.call_count == 2
    assert local_lengths.call_args_list[0].args[0].tolist() == [11, 21, 0]
    assert local_lengths.call_args_list[1].args[0].tolist() == [12, 22, 0]
    for call in local_lengths.call_args_list:
        assert call.kwargs == {"dcp_size": 2, "dcp_rank": 1, "cp_kv_cache_interleave_size": 1}


def test_set_attn_detects_architecture():
    """Test detection of the attention architecture."""

    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend

    class FA3Backend:
        @staticmethod
        def full_cls_name():
            return "vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend"

    cases = [
        (AscendDSABackend, "DSA"),
        (AscendMLABackend, "MLA"),
        (AscendSFABackend, "SFA"),
        (AscendAttentionBackend, "GQA"),
        (FA3Backend, "FA3"),
        (AscendFlashAttentionBackend, "CANN_FLASH_ATTN"),
    ]
    for backend, expected in cases:
        speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
        speculator.vllm_config = SimpleNamespace()
        speculator.draft_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))
        speculator.attn_groups = object()
        speculator.speculative_config = SimpleNamespace(  # type: ignore[assignment]
            moe_backend=None, attention_backend=None, kv_cache_dtype=None
        )
        with (
            patch(
                "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.set_current_vllm_config",
                return_value=nullcontext(),
            ),
            patch.object(TargetDependentARSpeculator, "set_attn"),
            patch(
                "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator._get_graph_update_backend",
                return_value=backend,
            ),
        ):
            speculator.set_attn(object(), object(), object(), object(), object(), kernel_block_sizes=[128])
        assert speculator.attn_backend is backend
        assert speculator.attn_architecture == expected


def test_capture_single_step_only_captures_prefill():
    """Test single-step capture only captures the prefill graph."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.last_token_indices = MagicMock()
    speculator.idx_mapping = torch.ones(2, dtype=torch.int32)
    speculator.max_num_reqs = 2
    speculator.prefill_cudagraph_manager = MagicMock()
    speculator.prefill_cudagraph_manager.use_breakable_cg = True
    speculator.decode_cudagraph_manager = MagicMock()
    speculator.model = object()
    speculator.model_state = object()
    speculator.target_input_buffers = object()
    speculator.block_tables = object()
    speculator.target_attn_groups = object()
    speculator.kv_cache_config = object()
    speculator.pcp_manager = None
    speculator.num_speculative_steps = 1
    speculator.vllm_config = SimpleNamespace(num_spec_tokens_for_verification=1)
    with patch(
        "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_wrapper",
        return_value=nullcontext(),
    ):
        speculator.capture()
    speculator.last_token_indices.zero_.assert_called_once_with()
    speculator.prefill_cudagraph_manager.init_breakable_cg_runner.assert_called_once_with(speculator.model)
    speculator.prefill_cudagraph_manager.capture.assert_called_once()
    speculator.decode_cudagraph_manager.capture.assert_not_called()


@pytest.mark.parametrize(
    "fallback",
    [
        None,
        "single_step",
        "pcp",
        "dcp",
        "adaptive",
        "dynamic",
        "offload",
        "other_builder",
        "empty_group",
        "no_hook",
        "missing_adapter",
        "quantized",
        "kv_transfer",
        "hisparse",
    ],
)
def test_enable_qsa_draft_metadata_update(monkeypatch, fallback):
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMTP

    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.model = object() if fallback == "no_hook" else object.__new__(AscendQwen4ExpMTP)
    speculator.model_state = SimpleNamespace(
        qsa_prepared_input_adapter=None if fallback == "missing_adapter" else MagicMock(),
    )
    speculator.num_speculative_steps = 1 if fallback == "single_step" else 3
    speculator.enable_adaptive_verification = fallback == "adaptive"
    speculator.speculative_config = SimpleNamespace(
        method="mtp", uses_dynamic_speculative_decoding=lambda: fallback == "dynamic"
    )
    speculator.vllm_config = SimpleNamespace(
        kv_transfer_config=object() if fallback == "kv_transfer" else None,
        attention_config=SimpleNamespace(hisparse_config=object() if fallback == "hisparse" else None),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2 if fallback == "pcp" else 1,
            decode_context_parallel_size=2 if fallback == "dcp" else 1,
        ),
    )
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.get_ascend_config",
        lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=fallback == "offload")),
    )
    speculator.model_state.vllm_config = speculator.vllm_config
    builder = object.__new__(qsa.AscendQSAStateMetadataBuilder)
    builder.request_capacity = 4
    builder.device = torch.device("cpu")
    builder.kv_cache_spec = SimpleNamespace(dtype=torch.bfloat16)
    main_builder = object.__new__(qsa.AscendQSAMetadataBuilder)
    main_builder.kv_cache_spec = SimpleNamespace(dtype=torch.int8 if fallback == "quantized" else torch.bfloat16)
    main_group = AttentionGroup(qsa.AscendQSABackend, ["main"], None, 0)
    main_group.metadata_builders = [main_builder]
    indexer_group = AttentionGroup(qsa.AscendQSAIndexerBackend, ["indexer"], None, 1)
    indexer_group.metadata_builders = [builder]
    speculator.attn_groups = [[main_group], [indexer_group]]
    if fallback == "other_builder":
        other_group = AttentionGroup(qsa.AscendPCPQSAIndexerBackend, ["other"], None, 2)
        other_group.metadata_builders = [object.__new__(qsa.AscendPCPQSAIndexerMetadataBuilder)]
        speculator.attn_groups.append([other_group])
    if fallback == "empty_group":
        speculator.attn_groups.append([AttentionGroup(qsa.AscendQSAIndexerBackend, ["empty"], None, 2)])

    speculator._configure_decode_metadata_update()

    assert speculator._use_model_draft_metadata_update is (fallback is None)
    assert speculator.supports_decode_metadata_update is (fallback is None)
    assert builder.supports_draft_decode_metadata_update is (fallback is None)
    assert main_builder.supports_draft_decode_metadata_update is (fallback is None)
    assert qsa.AscendQSAStateMetadataBuilder.supports_draft_decode_metadata_update is False
    if fallback is None:
        rows = builder._draft_row_indices
        assert rows is not None
        torch.testing.assert_close(rows, torch.arange(4, dtype=torch.int32))
        speculator._configure_decode_metadata_update()
        assert builder._draft_row_indices is rows
        speculator.enable_adaptive_verification = True
        speculator._configure_decode_metadata_update()
        assert not builder.supports_draft_decode_metadata_update
        assert not main_builder.supports_draft_decode_metadata_update
        assert not speculator._use_model_draft_metadata_update
    else:
        assert builder._draft_row_indices is None


@pytest.mark.parametrize("verification_width", [3] if vllm_version_is("0.35.0") else [3, 0])
@pytest.mark.parametrize("supports_update", [False, True])
def test_capture_multi_step_respects_target_verification(verification_width, supports_update):
    """A prefill producer can keep a multi-step drafter but verify no drafts."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.supports_decode_metadata_update = supports_update
    speculator.last_token_indices = MagicMock()
    speculator.idx_mapping = torch.ones(2, dtype=torch.int32)
    speculator.max_num_reqs = 2
    speculator.prefill_cudagraph_manager = MagicMock()
    speculator.prefill_cudagraph_manager.use_breakable_cg = False
    speculator.decode_cudagraph_manager = MagicMock()
    speculator.model_state = object()
    speculator.target_input_buffers = object()
    speculator.input_buffers = object()
    speculator.block_tables = object()
    speculator.target_attn_groups = object()
    speculator.attn_groups = object()
    speculator.kv_cache_config = object()
    speculator.pcp_manager = None
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(num_spec_tokens_for_verification=verification_width)
    speculator._eplb_source_is_padding = torch.zeros(8, dtype=torch.bool)
    with patch(
        "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_wrapper",
        return_value=nullcontext(),
    ):
        speculator.capture()
    assert speculator._eplb_source_is_padding.all()
    assert speculator.idx_mapping.tolist() == [-1, -1]
    speculator.prefill_cudagraph_manager.capture.assert_called_once()
    if verification_width == 0:
        speculator.decode_cudagraph_manager.capture.assert_not_called()
    else:
        speculator.decode_cudagraph_manager.capture.assert_called_once()
        decode = speculator.decode_cudagraph_manager.capture.call_args
        assert decode.args[0] == (
            speculator._fused_multi_step_decode if supports_update else speculator._multi_step_decode
        )


@pytest.mark.parametrize(
    "adaptive,enforce_eager,dummy,sync_uniform,clear_uniform",
    [
        (True, False, True, 6, True),
        (True, False, False, 6, False),
        (False, False, True, 6, False),
        (False, False, False, 6, False),
        (True, False, True, None, False),
        (False, True, True, 2, True),
        (False, True, False, 2, False),
    ],
)
def test_propose_accepts_main_dp_sync_state_and_num_speculative_tokens(
    adaptive, enforce_eager, dummy, sync_uniform, clear_uniform
):
    # vLLM #60754 renamed the DP-sync argument to `dp_sync_state` on main and
    # vLLM #60335 added `num_speculative_tokens`; both are keyword-only upstream.
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    )
    speculator.dp_size = 2
    speculator.pcp_manager = None
    speculator.enable_adaptive_verification = adaptive
    speculator.speculative_config = SimpleNamespace(enforce_eager=enforce_eager)
    input_batch = object()
    attn_metadata = {"draft": object()}
    args = [object() for _ in range(9)]
    sync_kwargs = dict(
        num_tokens_across_dp=torch.tensor([8, 8]),
        uniform_token_count=sync_uniform,
        eager=False,
        num_reqs=1,
        skip_drafts=True,
        max_query_len=6,
    )
    dp_sync = DPSyncState(**sync_kwargs)
    expected = object()
    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.build_attn_metadata_wrapper",
            return_value=nullcontext(),
        ),
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.torch_gather_wrapper",
            return_value=nullcontext(),
        ),
        patch.object(TargetDependentARSpeculator, "propose", return_value=expected) as parent_propose,
    ):
        result = speculator.propose(
            input_batch, attn_metadata, *args, dp_sync_state=dp_sync, dummy_run=dummy, num_speculative_tokens=2
        )
    assert result is expected
    assert parent_propose.call_args.args[1] == attn_metadata
    forwarded = parent_propose.call_args.args[11]
    assert (forwarded is dp_sync) is (not clear_uniform)
    assert forwarded.uniform_token_count == (None if clear_uniform else sync_uniform)
    assert dp_sync.uniform_token_count == sync_uniform
    assert forwarded.num_tokens_across_dp is dp_sync.num_tokens_across_dp
    assert (forwarded.num_reqs, forwarded.eager, forwarded.skip_drafts) == (1, False, True)
    assert forwarded.max_query_len == 6
    assert parent_propose.call_args.kwargs.get("num_speculative_tokens") == 2


@pytest.mark.parametrize(
    "mode,enforce_eager,logical_tokens,tp_size,padded",
    [(CUDAGraphMode.FULL_DECODE_ONLY, True, 2, 16, 16), (CUDAGraphMode.NONE, False, 3, 2, 4)],
)
def test_eager_mtp_dummy_reuses_sp_padded_dp_agreement(mode, enforce_eager, logical_tokens, tp_size, padded):
    num_reqs = 1
    parallel_config = SimpleNamespace(tensor_parallel_size=tp_size, use_sequence_parallel_moe=True)
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config, compilation_config=SimpleNamespace(cudagraph_mode=mode)
    )
    padded_tokens = pad_num_tokens(logical_tokens, vllm_config)
    assert padded_tokens == padded
    dp_token_counts = torch.full((2,), padded_tokens, dtype=torch.int32)
    dp_sync = DPSyncState(
        num_tokens_across_dp=dp_token_counts,
        uniform_token_count=logical_tokens,
        max_query_len=logical_tokens,
        eager=True,
        num_reqs=num_reqs,
    )

    device = torch.device("cpu")
    buffers = InputBuffers(num_reqs, padded_tokens, device)
    # Match idle batch reconstruction before and after vLLM #64878.
    dummy_kwargs = {}
    if "uniform_token_count" in signature(InputBatch.make_dummy).parameters:
        dummy_kwargs["uniform_token_count"] = dp_sync.uniform_token_count
    input_batch = InputBatch.make_dummy(num_reqs, padded_tokens, buffers, **dummy_kwargs)

    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.dp_size, speculator.dp_rank = 2, 1
    speculator.pcp_manager = None
    speculator.enable_adaptive_verification = False
    speculator.speculative_config = SimpleNamespace(enforce_eager=enforce_eager)
    vllm_config.model_config = SimpleNamespace(max_model_len=padded_tokens * 2)
    speculator.vllm_config = vllm_config
    speculator.max_num_reqs = num_reqs
    speculator.prefill_cudagraph_manager = None
    speculator.eplb_state = None
    speculator.input_buffers = buffers
    speculator.last_token_indices = torch.zeros(num_reqs, dtype=torch.int32)
    speculator.current_draft_step = torch.zeros((), dtype=torch.int32)
    speculator.temperature = torch.ones(num_reqs)
    speculator.seeds = torch.zeros(num_reqs, dtype=torch.int64)
    speculator.idx_mapping = torch.zeros_like(speculator.seeds)
    speculator.draft_tokens = torch.zeros((num_reqs, 1), dtype=torch.int64)
    hidden_states = torch.zeros((padded_tokens, 1))
    speculator.hidden_states = torch.empty_like(hidden_states)

    with (
        patch.object(speculator, "_lmhead_pad_size_context", return_value=nullcontext()),
        patch(
            "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator.prepare_prefill_inputs",
        ),
        patch("vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding") as negotiate_dp,
        patch.object(speculator, "_prefill") as prefill,
    ):
        speculator.propose(
            input_batch,
            attn_metadata={},
            slot_mappings={},
            last_hidden_states=hidden_states,
            aux_hidden_states=None,
            num_sampled=torch.ones(num_reqs, dtype=torch.int32),
            num_rejected=torch.zeros(num_reqs, dtype=torch.int32),
            last_sampled=buffers.input_ids[:num_reqs],
            next_prefill_tokens=buffers.input_ids[:num_reqs],
            temperature=torch.ones_like(speculator.temperature),
            seeds=torch.zeros_like(speculator.seeds),
            dp_sync_state=dp_sync,
            dummy_run=True,
            skip_attn_for_dummy_run=True,
            num_speculative_tokens=1,
        )

    negotiate_dp.assert_not_called()
    prefill.assert_called_once()
    assert prefill.call_args.args[:2] == (num_reqs, padded_tokens)
    assert prefill.call_args.kwargs["cudagraph_runtime_mode"] is CUDAGraphMode.NONE
    assert prefill.call_args.kwargs["num_tokens_across_dp"] is dp_token_counts


def test_init_dcp_disabled():
    """Test DCP initialization when DCP is disabled."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.draft_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))

    speculator._init_dcp()

    assert speculator.use_dcp is False
    assert speculator.dcp_size == 1
    assert speculator.dcp_manager is None


def test_init_dcp_enabled():
    """Test DCP initialization when DCP is enabled."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.draft_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=2))
    speculator.max_num_tokens = 128
    speculator.max_num_reqs = 16
    speculator.device = torch.device("cpu")
    speculator.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=True))
    dcp_group = SimpleNamespace(rank_in_group=1)

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.get_dcp_group",
            return_value=dcp_group,
        ),
        patch("vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.DCPManager") as dcp_manager_cls,
    ):
        speculator._init_dcp()

    assert speculator.use_dcp is True
    assert speculator.dcp_size == 2
    assert speculator.dcp_manager is dcp_manager_cls.return_value
    dcp_manager_cls.assert_called_once_with(
        dcp_world_size=2,
        dcp_rank=1,
        vllm_config=speculator.draft_vllm_config,
    )


def test_update_decode_attn_metadata_mla_with_dcp():
    """Test MLA decode metadata updates with DCP enabled."""
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.attn_architecture = "MLA"
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    speculator.use_dcp = True

    local_seq_lens = torch.tensor([6, 11, 0], dtype=torch.int32)
    dcp_manager = SimpleNamespace(
        prepare_dcp_local_seq_lens_cpu=MagicMock(return_value=local_seq_lens),
        dcp_world_rank=1,
    )
    speculator.dcp_manager = dcp_manager
    speculator.draft_vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=2,
            cp_kv_cache_interleave_size=1,
        )
    )

    decode_metadata = MagicMock()
    metadata = SimpleNamespace(
        seq_lens_cpu=torch.zeros(3, dtype=torch.int32),
        decode=decode_metadata,
    )
    seq_lens_cpu = torch.tensor([10, 20, 30], dtype=torch.int32)
    speculator._get_seq_lens_cpu = MagicMock(return_value=seq_lens_cpu)

    speculator._update_decode_attn_metadata(
        {"draft": metadata},
        step=1,
        num_reqs=2,
    )

    expected = torch.tensor([11, 21, 0], dtype=torch.int32)

    dcp_manager.prepare_dcp_local_seq_lens_cpu.assert_called_once()
    prepare_args = dcp_manager.prepare_dcp_local_seq_lens_cpu.call_args.args
    torch.testing.assert_close(prepare_args[0], expected)

    assert decode_metadata.seq_lens_list == [11, 21, 0]
    assert decode_metadata.actual_seq_lengths_q == [1, 2, 3]

    decode_metadata.update_dcp_seq_lens_cpu.assert_called_once()
    update_args = decode_metadata.update_dcp_seq_lens_cpu.call_args.args
    update_kwargs = decode_metadata.update_dcp_seq_lens_cpu.call_args.kwargs

    torch.testing.assert_close(update_args[0], expected)
    torch.testing.assert_close(update_args[1], local_seq_lens)
    torch.testing.assert_close(update_args[2], torch.ones_like(expected))
    assert update_kwargs["dcp_size"] == 2
    assert update_kwargs["dcp_rank"] == 1
    assert update_kwargs["cp_kv_cache_interleave_size"] == 1

    assert torch.equal(metadata.seq_lens_cpu, expected)


def test_eplb_draft_mask_tracks_prefill_decode_and_dummy_replay():
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.input_buffers = SimpleNamespace(is_padding=torch.zeros(8, dtype=torch.bool))
    speculator._eplb_source_is_padding = None
    speculator._eplb_dummy_run = False
    speculator.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(compute_hash=lambda: "draft", compile_factors=lambda: {"identity": "draft"})
    )
    layer_state = SimpleNamespace()
    state = SimpleNamespace(
        allgather_record_tensor=torch.tensor(-1),
        model_states={
            "draft": SimpleNamespace(model=SimpleNamespace(moe_layers=[SimpleNamespace(eplb_state=layer_state)]))
        },
    )
    state.model_states[hash_config_cached(speculator.speculative_config.draft_model_config)] = state.model_states[
        "draft"
    ]
    speculator.set_eplb_state(state)
    mask = layer_state.allgather_source_is_padding
    speculator.set_eplb_state(state)
    assert layer_state.allgather_source_is_padding is mask
    assert mask.all()
    # A restored PCP view may retain a longer backing mask with valid tail
    # rows; only the actual prefill extent belongs to this forward.
    speculator.input_batch = SimpleNamespace(
        num_tokens_after_padding=4, is_padding=torch.tensor([False, True, False, False, False, False])
    )
    speculator.on_prefill_begin(1)
    assert mask.tolist() == [False, True, False, False, True, True, True, True]
    # Even when captured _prepare_eplb_forward fills a padded count, source
    # validity keeps graph padding out of each SP shard.
    gathered = torch.cat(
        [
            make_allgather_mask(2, torch.tensor(4), torch.tensor(True), is_padding=mask, tp_size=2, tp_rank=rank)
            for rank in range(2)
        ]
    )
    assert gathered.tolist() == [True, False, True, True]
    for dummy, num_reqs in ((False, 3), (True, 4), (False, 1)):
        speculator._eplb_dummy_run = dummy
        speculator.on_multi_step_decode_begin(num_reqs)
        assert layer_state.allgather_source_is_padding is mask
        assert int((~mask).sum()) == (0 if dummy else num_reqs)
    speculator._eplb_dummy_run = True
    speculator.on_prefill_begin(1)
    assert mask.all()


@pytest.mark.parametrize("num_reqs,num_tokens", [(1, 4), (2, 8), (4, 16)])
def test_decode_capture_uses_request_rows(num_reqs, num_tokens):
    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.method = "mtp"
    speculator.max_num_reqs = 8
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))

    def parent(*args):
        assert speculator._lmhead_pad_size == num_reqs

    module = "vllm_ascend.worker.v2.spec_decode."
    # #60989 renamed the native single-step draft entry point on main.
    with (
        patch(module + "lmhead_tp_utils.lmhead_tp_enable", return_value=True),
        patch.object(TargetDependentARSpeculator, "_decode", side_effect=parent) as generate,
    ):
        speculator._decode(num_reqs, num_tokens, None, None, None)
    expected = [num_reqs, num_tokens, None, None, None, CUDAGraphMode.NONE]
    expected.append(None)
    generate.assert_called_once_with(*expected)
    assert speculator._lmhead_pad_size is None

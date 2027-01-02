# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the unified ``decode_backend='latency_specialized'`` backend."""

from __future__ import annotations

import ast
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.distributed import ubmem_comm
from vllm_ascend.models.deepseek_v41 import low_latency
from vllm_ascend.models.deepseek_v41.low_latency import (
    _check_kernel_wheel_abi,
    can_enable_low_latency,
)
from vllm_ascend.models.deepseek_v41.low_latency import model_state as specialized_state
from vllm_ascend.models.deepseek_v41.low_latency import runtime as decode_runtime
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager, ModelCudaGraphManager


def _valid_vllm_config():
    shape = dict(
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_shared_experts=1,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        vocab_size=129280,
        hc_mult=4,
    )
    target = SimpleNamespace(
        num_hidden_layers=40, num_hash_layers=0, **shape, n_routed_experts=384, num_experts_per_tok=6
    )
    draft = SimpleNamespace(**shape, n_routed_experts=128, num_experts_per_tok=3)
    parallel = SimpleNamespace(
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        use_sequence_parallel_moe=False,
        enable_eplb=False,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
    )
    return SimpleNamespace(
        num_spec_tokens_for_verification=5,
        parallel_config=parallel,
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        model_config=SimpleNamespace(
            max_model_len=131072,
            architecture="DeepseekV41ForCausalLM",
            model="target",
            hf_config=target,
            enable_sleep_mode=False,
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=5,
            draft_model_config=SimpleNamespace(model="target", hf_text_config=draft),
            draft_parallel_config=parallel,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        kernel_config=SimpleNamespace(moe_backend="auto"),
        lora_config=None,
        quant_config=SimpleNamespace(
            get_name=lambda: "deepseek_v4_fp8", expert_dtype="fp4", weight_block_size=[32, 32]
        ),
    )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("", None, ""),
        ("scheduler_config.max_num_seqs", 2, "max_num_seqs"),
        ("model_config.max_model_len", 131073, "max_model_len"),
        ("model_config.hf_config.num_hidden_layers", 39, "40"),
        ("model_config.hf_config.num_hash_layers", 1, "hash"),
        ("parallel_config.tensor_parallel_size", 4, "TP8"),
        ("parallel_config.use_ubatching", True, "microbatching"),
        ("num_spec_tokens_for_verification", 0, "verification"),
        ("ubatch_runner", object(), "microbatching"),
        ("parallel_config.enable_expert_parallel", True, "TP8"),
        ("speculative_config.method", "mtp", "DSpark"),
        ("compilation_config.cudagraph_mode", CUDAGraphMode.NONE, "FULL"),
        ("lora_config", object(), "LoRA"),
        ("kernel_config", SimpleNamespace(moe_backend="deep_gemm_mega_moe"), "DeepGEMM"),
        ("ascend.weight_nz_mode", 1, "weight_nz_mode"),
        ("ascend.finegrained_tp_config.embedding_tensor_parallel_size", 2, "embedding"),
        ("ascend.finegrained_tp_config.lmhead_tensor_parallel_size", 2, "LM"),
        ("quant_config.expert_dtype", "fp8", "MXFP4"),
        ("quant_config.weight_block_size", [128, 128], "MXFP4"),
        ("speculative_config.draft_model_config.hf_text_config.n_routed_experts", 384, "draft"),
        ("speculative_config.draft_parallel_config", None, "draft"),
        ("ascend.rl_config.enabled", True, "reload"),
    ],
)
@pytest.mark.parametrize("steps", [5, 7])
@pytest.mark.parametrize("mode", ["W4A4_MXFP4", "W4A8_MXFP"])
def test_preflight(field, value, reason, steps, mode):
    vc = _valid_vllm_config()
    vc.speculative_config.num_speculative_tokens = vc.num_spec_tokens_for_verification = steps
    vc.quant_config.quant_description = {"model_quant_type": mode}
    vc.ascend = SimpleNamespace(
        weight_nz_mode=2,
        enable_force_eplb=False,
        mix_placement=False,
        enable_shared_expert_dp=False,
        rl_config=SimpleNamespace(enabled=False),
        finegrained_tp_config=SimpleNamespace(
            lmhead_tensor_parallel_size=1, embedding_tensor_parallel_size=1, shared_expert_tensor_parallel_size=1
        ),
    )
    if field:
        owner = vc
        *path, key = field.split(".")
        for name in path:
            owner = getattr(owner, name)
        setattr(owner, key, value)
    with (
        patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile") as profile,
        patch("vllm_ascend.utils.is_deepseek_v41", return_value=True),
        patch("vllm_ascend.models.deepseek_v41.low_latency._check_kernel_wheel_abi", return_value=(True, "")),
    ):
        profile.return_value.supports.return_value = True
        ok, message, plan = can_enable_low_latency(vc, vc.ascend)
        assert ok == (not reason) and reason in message
        if not field:
            assert can_enable_low_latency(vc, vc.ascend, draft=True) == (True, "", plan)
            assert not hasattr(vc.ascend, "_decode_plan")
            assert plan.target_mode == plan.draft_mode == mode
            shape = plan.shape
            assert (shape.draft_rows, shape.target_rows) == (steps, steps + 1)
            batch = SimpleNamespace(
                num_reqs=1, num_tokens=steps + 1, has_prefill=False, has_structured_output_reqs=False, is_dummy=False
            )
            assert low_latency.is_uniform_dspark_decode_batch(batch, shape)
            batch.num_tokens = 8 if steps == 5 else 6
            assert not low_latency.is_uniform_dspark_decode_batch(batch, shape)
            del vc.num_spec_tokens_for_verification
            assert "verification" in can_enable_low_latency(vc, vc.ascend)[1]
            vc.num_spec_tokens_for_verification = steps
            vc.quant_config.expert_dtype = "fp8"
            assert "draft MXFP4" in can_enable_low_latency(vc, vc.ascend, draft=True)[1]


@pytest.mark.parametrize("steps", [5, 7])
@pytest.mark.parametrize("matches", [True, False])
def test_capture_scope_uses_descriptor_and_restores_context(monkeypatch, steps, matches):
    state = object.__new__(specialized_state.DeepseekV41SpecializedDecodeModelState)
    state.shape = low_latency.DecodeShape(num_spec=steps)
    state._decoder = decoder = SimpleNamespace(resident=object(), defer_tail=False)
    state._captures = {}
    state.device_metadata = Mock()
    desc = Mock(num_tokens=steps + int(matches))
    assert state.supports_capture(desc) is matches
    ctx = SimpleNamespace(skip_compiled=False)
    monkeypatch.setattr(specialized_state, "get_forward_context", lambda: ctx)
    if matches:
        with pytest.raises(RuntimeError, match="capture"), state.capture_scope(desc):
            assert ctx.skip_compiled and decoder.defer_tail
            decoder.pending_tail = object()
            raise RuntimeError("capture")
        assert decoder.submit_metadata is decoder.pending_tail is None
    assert not ctx.skip_compiled and not decoder.defer_tail
    assert not state._captures


@pytest.mark.parametrize("failure", [None, ImportError("incomplete wheel"), RuntimeError("950DT required")])
def test_kernel_preflight(failure):
    def verify(*, min_abi):
        assert min_abi == "1.0"
        if failure:
            raise failure

    with patch.object(low_latency, "kernels", return_value=SimpleNamespace(verify_runtime_contract=verify)):
        ok, reason = _check_kernel_wheel_abi()
    assert ok == (failure is None)
    if failure:
        assert str(failure) in reason


def test_capture_replay_release_and_recapture(monkeypatch):
    manager = object.__new__(ModelAclGraphManager)
    state = object.__new__(specialized_state.DeepseekV41SpecializedDecodeModelState)
    state._decoder = decoder = SimpleNamespace(resident=object(), defer_tail=False)
    state._captures = {}
    state.device_metadata = None
    runtime = state.decode_specialization = object.__new__(decode_runtime.LowLatencyDecodeRuntime)
    runtime.generation = 0
    runtime.index_cache = {}
    ctx = SimpleNamespace(skip_compiled=False)
    buffers = tuple(torch.zeros(6) for _ in range(4))
    monkeypatch.setattr(specialized_state, "get_forward_context", lambda: ctx)
    with patch.object(ModelCudaGraphManager, "release_graphs"):
        for epoch in (1, 2):
            manager._capture_state = state
            desc = Mock(num_tokens=6)
            outputs = tuple(x + epoch for x in buffers)
            monkeypatch.setitem(
                specialized_state.ops.__dict__,
                "validate_decode_graph_outputs",
                Mock(return_value=(outputs, buffers)),
            )
            with state.capture_scope(desc) as finish:
                assert decoder.defer_tail
                decoder.pending_tail = epoch
                finish(desc, (outputs[0], list(outputs[1:])), None, [])
            assert not decoder.defer_tail and decoder.pending_tail is None
            hidden, aux = state.replay_outputs(desc, None)
            assert hidden is outputs[0] and len(aux) == 3 and runtime.replay.tail == epoch
            assert state.replay_outputs(object(), "ordinary") == "ordinary"
            manager.release_graphs()
            assert runtime.replay is None and not state._captures and manager._capture_state is None
            assert runtime.generation == epoch


@pytest.mark.parametrize("draft,rows", [(True, 5), (False, 6)])
def test_tp8_mega_mhc_ffn_keeps_token_axis_dynamic(monkeypatch, draft, rows):
    from tests.ut.models.test_deepseek_v41_hyper_connection import _cross_layer_fixture
    from vllm_ascend.models.deepseek_v41 import model as deepseek_v41_module

    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    class TP8MLP(torch.nn.Module):
        tp_size = 8
        tp8_decode_shard = object()
        is_draft_layer = draft
        needs_fp32_router_input = False

        def forward_after_mega_mhc(self, *args, **kwargs):
            return None

        def forward(self, x, **kwargs):
            return x * 2

    def native(x, residual, mixes, *args, **kwargs):
        return (residual, x + 1, mixes.post, mixes.comb, mixes.pre), None, None

    monkeypatch.setattr(deepseek_v41_module, "DeviceOperator", SimpleNamespace(megamhc=native))
    layer = _cross_layer_fixture(deepseek_v41_module.DeepseekV41DecoderLayer, 0)
    layer.mlp = TP8MLP()

    def ffn(x):
        pre = x[:, :4]
        mixes = deepseek_v41_module.MHCMixes(pre, pre, x[:, :16].reshape(-1, 4, 4))
        return layer._forward_ffn(x, x[:, None, :].expand(-1, 4, -1), mixes, input_ids=None)[1]

    compiled = torch.compile(ffn, backend="eager", fullgraph=True)
    for count in (rows, 512):
        x = torch.randn(count, 1024, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(x, 0)
        assert torch.equal(compiled(x), (x + 1) * 2)


def test_graph_factory_restored_after_nested_cache_failure():
    from vllm.v1.worker.gpu import model_runner

    from vllm_ascend.worker.v2 import model_runner as ascend

    original = model_runner.ModelCudaGraphManager
    runner = SimpleNamespace()
    with patch.object(ascend, "ModelAclGraphManager") as acl, ascend.graph_manager_wrapper(runner):
        outer = model_runner.ModelCudaGraphManager
        assert outer is not original
        with pytest.raises(RuntimeError, match="cache"), ascend.graph_manager_wrapper(runner):
            assert model_runner.ModelCudaGraphManager is not outer
            model_runner.ModelCudaGraphManager(None, torch.device("cpu"), CUDAGraphMode.FULL, decode_query_lens={1: 6})
            assert acl.call_args.args[4] is runner
            raise RuntimeError("cache")
        assert model_runner.ModelCudaGraphManager is outer
    assert model_runner.ModelCudaGraphManager is original


def test_decode_plans_do_not_share_width():
    plans = [
        low_latency.DecodeBackend(low_latency.DecodeShape(num_spec=n), "W4A8_MXFP", "W4A8_MXFP") for n in (5, 7, 5)
    ]
    assert [p.shape.target_rows for p in plans] == [6, 8, 6]


@pytest.mark.parametrize(
    "causal,rows,draft_w4a8,expected",
    [
        (True, 8, False, False),
        (False, 7, True, False),
        (False, 7, False, True),
    ],
)
def test_wide_graph_keeps_a5_plan_for_generic_warmup(causal, rows, draft_w4a8, expected):
    from vllm_ascend.models.deepseek_v41.low_latency.attention import MetadataExtension

    req = SimpleNamespace(
        num_reqs=1,
        num_actual_reqs=1,
        num_prefills=0,
        num_decodes=1,
        causal=causal,
        global_metadata=None,
        dcp_read_layout=None,
        replay_block_table=None,
        is_runtime_idle_dp=False,
        num_actual_tokens=rows,
        num_input_tokens=rows,
    )
    ext = SimpleNamespace(shape=low_latency.DecodeShape(num_spec=7), smla=True, draft_w4a8=draft_w4a8)
    builder = SimpleNamespace(
        _device_metadata_in_graph=True, _a5_smla_metadata=torch.empty(1024), vllm_config=_valid_vllm_config()
    )
    assert bool(MetadataExtension.native_only(ext, builder, req, 8, 512)) is expected


@pytest.mark.parametrize("draft_w4a8,expect_generic", [(True, True), (False, False)])
def test_wide_draft_inputs_build_generic_plan_alongside_native(monkeypatch, draft_w4a8, expect_generic):
    from vllm_ascend.models.deepseek_v41.low_latency import attention

    builder = SimpleNamespace(_build_query_metadata=True)
    common = object()
    req = SimpleNamespace(cache_kind="swa", max_seq_len=131072, native_smla_plans={0: object()}, a5_smla_plans={})
    ext = SimpleNamespace(shape=low_latency.DecodeShape(num_spec=7), smla=True, draft_w4a8=draft_w4a8, plan=object())
    build = Mock()
    monkeypatch.setattr(attention, "decode_rows", lambda req, shape: shape.draft_rows)
    monkeypatch.setattr(attention, "maybe_build_draft_swa_inputs", Mock(return_value=True))
    monkeypatch.setattr(attention, "rope_dsv4", SimpleNamespace(snapshot_default_rope=Mock()))
    monkeypatch.setattr(
        attention,
        "dsa",
        SimpleNamespace(AscendDSAV41AttentionMetadataBuilder=SimpleNamespace(_build_smla_metadata=build)),
    )
    assert attention.MetadataExtension.draft_inputs(ext, builder, common, req)
    if expect_generic:
        build.assert_called_once_with(builder, common, req, max_ori_seq_len=req.max_seq_len)
    else:
        build.assert_not_called()


@pytest.mark.parametrize("draft,mode", [(True, "W4A8_MXFP"), (False, "W4A8_MXFP"), (True, "W4A4_MXFP4")])
def test_tp8_local_draft_layout_selection(draft, mode):
    pytest.importorskip("dsv41_kernels")
    from vllm_ascend.models.deepseek_v41.low_latency import moe

    shard = moe.TP8MoEShard.for_rank("padded", 0, 0, quant_mode=mode)
    cfg = SimpleNamespace(tp_size=8, ep_size=1, num_local_experts=128)
    layer = Mock(moe_config=cfg, custom_weight_packer=None)
    shard.bind_routed(layer, 128, draft=draft)
    assert layer.tp8_w4a8_draft == (draft and mode == "W4A8_MXFP")
    assert (layer.custom_weight_packer is moe.pack_routed_weights) == (draft or mode == "W4A4_MXFP4")


@pytest.mark.parametrize("rows", [0, 1, 5, 7, 9])
def test_tp8_w4a8_draft_custom_op_preserves_live_rows(monkeypatch, rows):
    from vllm_ascend.models.deepseek_v41.low_latency import moe

    def fake(x, ids, prob, planes):
        assert len(x) in (5, 7) and ids.shape == prob.shape == (len(x), 3)
        return x + 1

    monkeypatch.setitem(moe.ops.__dict__, "run_local_w4a8", fake)
    x = torch.randn(rows, 5120)
    y = moe.tp8_w4a8_draft(x, torch.zeros(rows, 3, dtype=torch.int64), torch.ones(rows, 3), [torch.empty(1)] * 4)
    assert y.shape == x.shape
    if rows > 0:
        assert torch.equal(y, x + 1)


@pytest.mark.parametrize("steps", [5, 7])
@pytest.mark.parametrize("mode", ["W4A4_MXFP4", "W4A8_MXFP"])
def test_resident_verify_2x2_matrix(steps, mode):
    vc = _valid_vllm_config()
    vc.speculative_config.num_speculative_tokens = vc.num_spec_tokens_for_verification = steps
    vc.quant_config.quant_description = {"model_quant_type": mode}
    vc.scheduler_config = SimpleNamespace(max_num_seqs=1)
    vc.model_config.max_model_len = 131072
    vc.model_config.hf_config.num_hidden_layers = 40
    assert low_latency.decode_shape(vc).target_rows == steps + 1

    pytest.importorskip("dsv41_kernels")
    from vllm_ascend.models.deepseek_v41.low_latency import moe

    shard = moe.TP8MoEShard.for_rank("padded", 0, 0, quant_mode=mode)
    cfg = SimpleNamespace(tp_size=8, ep_size=1, num_local_experts=384)
    layer = Mock(moe_config=cfg, custom_weight_packer=None)
    shard.bind_routed(layer, 384, draft=False, resident=True)
    assert layer.resident_w4a8 == (mode == "W4A8_MXFP")
    assert layer.custom_weight_packer is moe.pack_routed_weights


def test_w4a8_five_proposal_draft_keeps_a5_plan_c0(monkeypatch):
    from vllm_ascend.models.deepseek_v41.low_latency import attention

    req = SimpleNamespace(
        num_reqs=1,
        num_actual_reqs=1,
        num_prefills=0,
        num_decodes=1,
        causal=False,
        global_metadata=None,
        dcp_read_layout=None,
        replay_block_table=None,
        is_runtime_idle_dp=False,
        num_actual_tokens=5,
        num_input_tokens=5,
        cache_kind="swa",
        max_seq_len=131072,
        native_smla_plans={0: object()},
        a5_smla_plans={},
    )
    ext = SimpleNamespace(
        shape=low_latency.DecodeShape(num_spec=5),
        draft_w4a8=True,
        smla=True,
        plan=object(),
    )
    builder = SimpleNamespace(
        _device_metadata_in_graph=True,
        _build_query_metadata=True,
        _a5_smla_metadata=torch.empty(1024),
        vllm_config=_valid_vllm_config(),
    )
    assert not attention.MetadataExtension.native_only(ext, builder, req, 8, 512)
    build = Mock()
    monkeypatch.setattr(attention, "maybe_build_draft_swa_inputs", Mock(return_value=True))
    monkeypatch.setattr(attention, "rope_dsv4", SimpleNamespace(snapshot_default_rope=Mock()))
    monkeypatch.setattr(
        attention,
        "dsa",
        SimpleNamespace(AscendDSAV41AttentionMetadataBuilder=SimpleNamespace(_build_smla_metadata=build)),
    )
    common = object()
    assert attention.MetadataExtension.draft_inputs(ext, builder, common, req)
    build.assert_called_once_with(builder, common, req, max_ori_seq_len=131072)


def test_quant_mode_defaults_to_w4a8_and_inherits_hf_override():
    vc = _valid_vllm_config()
    vc.ascend = SimpleNamespace(
        weight_nz_mode=2,
        enable_force_eplb=False,
        mix_placement=False,
        enable_shared_expert_dp=False,
        rl_config=SimpleNamespace(enabled=False),
        finegrained_tp_config=SimpleNamespace(
            lmhead_tensor_parallel_size=1, embedding_tensor_parallel_size=1, shared_expert_tensor_parallel_size=1
        ),
    )
    assert low_latency.quant_mode(vc.model_config.hf_config, vc.quant_config) == "W4A8_MXFP"
    with (
        patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile") as profile,
        patch("vllm_ascend.utils.is_deepseek_v41", return_value=True),
        patch("vllm_ascend.models.deepseek_v41.low_latency._check_kernel_wheel_abi", return_value=(True, "")),
    ):
        profile.return_value.supports.return_value = True
        ok, reason, plan = can_enable_low_latency(vc, vc.ascend)
        assert ok and not reason
        assert (plan.target_mode, plan.draft_mode) == ("W4A8_MXFP", "W4A8_MXFP")
        vc.model_config.hf_config.quantization_config = {"model_quant_type": "W4A4_MXFP4"}
        ok, reason, plan = can_enable_low_latency(vc, vc.ascend)
        assert ok and not reason
        assert (plan.target_mode, plan.draft_mode) == ("W4A4_MXFP4", "W4A4_MXFP4")


def test_quant_mode_rejects_conflicts_and_bad_group_size():
    vc = _valid_vllm_config()
    vc.quant_config.quant_description = {"model_quant_type": "W4A4_MXFP4"}
    vc.model_config.hf_config.quantization_config = {"model_quant_type": "W4A8_MXFP"}
    assert low_latency.quant_mode(vc.model_config.hf_config, vc.quant_config) is None
    vc.quant_config.quant_description = {}
    vc.model_config.hf_config.quantization_config = {"model_quant_type": "W4A8_MXFP", "group_size": 64}
    assert low_latency.quant_mode(vc.model_config.hf_config, vc.quant_config) is None
    vc.model_config.hf_config.quantization_config = {"model_quant_type": "W4A8_MXFP"}
    vc.model_config.hf_config.swiglu_limit = 8
    assert not low_latency._mxfp4(vc.model_config.hf_config, vc.quant_config, 384, 6)


def test_decode_import_boundaries():
    root = Path(__file__).resolve().parents[2] / "vllm_ascend"
    violations = []
    model = "models/deepseek_v41/"
    allowed = {model + name for name in ("model.py", "dspark.py", "engram/layer.py")}
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text("utf-8"))
        deferred = set()
        if rel == "ascend_config.py":
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or (
                    isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
                ):
                    deferred.update(child for stmt in node.body for child in ast.walk(stmt))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names = [(node.module or "") + "." + item.name for item in node.names]
            elif isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            else:
                continue
            for name in names:
                if name.split(".")[0] == "dsv41_kernels" and rel != model + "low_latency/ops.py":
                    violations.append((rel, node.lineno, name))
                if (
                    "low_latency" in name.split(".")
                    and not rel.startswith(model + "low_latency/")
                    and rel not in allowed
                    and node not in deferred
                ):
                    violations.append((rel, node.lineno, name))
    assert not violations, violations


def test_input_replay_refreshes_same_uva_storage():
    prefill = torch.tensor([9])
    blocks = torch.tensor([[2]])
    replay = decode_runtime._InputReplay((), Mock(), (), (), {}, torch.empty_like(prefill), torch.empty_like(blocks))
    runner = SimpleNamespace(
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=prefill)),
        block_tables=SimpleNamespace(num_blocks=SimpleNamespace(gpu=blocks)),
    )
    observed = []
    replay.graph.replay.side_effect = lambda: observed.append((replay.prefill_len.item(), replay.num_blocks.item()))
    replay.replay(runner)
    prefill.fill_(13)
    blocks.add_(1)
    replay.replay(runner)
    assert observed == [(9, 2), (13, 3)]
    assert runner.req_states.prefill_len.gpu is prefill and runner.block_tables.num_blocks.gpu is blocks


def test_ubmem_requires_scope_without_forward(monkeypatch):
    stream = SimpleNamespace(device="npu")
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            is_current_stream_capturing=lambda: False,
            current_stream=lambda: stream,
            default_stream=lambda device: stream,
        ),
        raising=False,
    )
    with patch("vllm.forward_context.is_forward_context_available", return_value=False):
        assert not ubmem_comm.is_decode_or_capture()
        with pytest.raises(ValueError), ubmem_comm.allow_standalone_collective():
            assert ubmem_comm.is_decode_or_capture()
            raise ValueError
        assert not ubmem_comm.is_decode_or_capture()


def test_ubmem_teardown_does_not_wait_for_failed_peer(monkeypatch):
    window, group = Mock(), object()
    npu = Mock()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(ubmem_comm.dist, "is_initialized", lambda: True)
    barrier = Mock(side_effect=RuntimeError("peer lost"))
    monkeypatch.setattr(ubmem_comm.dist, "monitored_barrier", barrier)
    ubmem_comm.close_ubmem_context(window, group, failed=True)
    npu.Event.assert_not_called()
    barrier.assert_not_called()
    with pytest.raises(RuntimeError, match="peer lost"):
        ubmem_comm.close_ubmem_context(window, group)
    barrier.assert_called_once_with(group=group, timeout=timedelta(seconds=10), wait_all_ranks=True)
    window.close.assert_not_called()


@pytest.mark.parametrize("failure", [None, RuntimeError("capture failed"), SimpleNamespace(num_drafted=None)])
def test_greedy_capture_never_publishes_invalid_output(monkeypatch, failure):
    rt = object.__new__(decode_runtime.LowLatencyDecodeRuntime)
    rt.shape = low_latency.DecodeShape()
    rt.generation = 0
    rt.index_cache = {}
    t = torch.ones(1)
    ctx = Mock()
    norm = SimpleNamespace(weight=t, variance_epsilon=1e-6)
    model = SimpleNamespace(logits_processor=None, lm_head=SimpleNamespace(weight=t), model=SimpleNamespace(norm=norm))
    rt.runner = SimpleNamespace(model_state=SimpleNamespace(model=model), req_states=SimpleNamespace(draft_tokens=t))
    rt.sampling = Mock()
    rt.sampling.tp8_window.return_value = ctx
    rt.sampling.project_tail.return_value = (t, t, None)
    rt.sampling.ops.run_tp8_verify_and_sample.return_value = SimpleNamespace(
        num_drafted=t, num_verified=t, sampled_token_ids=t, num_sampled=t, num_rejected=t
    )
    rt._greedy_graph_ready = lambda *args: SimpleNamespace(prefill_len=t)
    batch = SimpleNamespace(
        **dict.fromkeys(
            [
                "idx_mapping",
                "input_ids",
                "positions",
                "logits_indices",
                "expanded_local_pos",
                "seq_lens",
                "cu_num_logits",
            ],
            t,
        )
    )
    step = SimpleNamespace(slot=0)
    record = decode_runtime.CapturedDecodeOutputs((t,), Mock(operands=()))
    rt._try_greedy_graph(record, batch, step)
    assert record.verify is not None and record.verify.graph is None
    graph = Mock()
    monkeypatch.setattr(
        decode_runtime,
        "_capture_graph",
        Mock(side_effect=failure if isinstance(failure, Exception) else None, return_value=(graph, failure)),
    )
    with pytest.raises(RuntimeError, match="capture|captured"):
        rt._try_greedy_graph(record, batch, step)
    graph.replay.assert_not_called()
    assert record.verify is None


def test_auto_k7_uses_original_dflash_and_engram(monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState
    from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41LLMForCausalLM
    from vllm_ascend.worker.v2.spec_decode.dflash import speculator

    with patch("vllm_ascend.ascend_config.get_ascend_config", return_value=SimpleNamespace(decode_backend="auto")):
        assert AscendDeepseekV41LLMForCausalLM.get_model_state_cls(None) is EngramModelState
        native = Mock()
        monkeypatch.setattr(speculator, "prepare_dflash_inputs_triton", native)
        batch = SimpleNamespace(num_reqs=1)
        args = (*([None] * 9), batch, *([None] * 7), 128, 128, 0, 1, 1, 1, 7, 7, 1, 2048, 131072, True, 1)
        speculator._prepare_dflash_inputs_with_block_stride(*args)
        native.assert_called_once_with(*args[:18], *args[19:], block_stride=128)


@pytest.mark.parametrize(("steps", "cp", "expected"), [(5, 1, False), (7, 2, False), (7, 1, True)])
def test_specialized_draft_inputs_dispatch_by_name(monkeypatch, steps, cp, expected):
    from vllm_ascend.models.deepseek_v41.low_latency import model_state
    from vllm_ascend.models.deepseek_v41.low_latency.shape import DecodeShape

    state = object.__new__(model_state.DeepseekV41SpecializedDecodeModelState)
    state.shape = DecodeShape(num_spec=steps)
    prepare = Mock()
    monkeypatch.setattr(model_state, "prepare_single_request", prepare)
    shared = dict(num_speculative_steps=steps, max_num_reqs=1, cp_rank=0, cp_size=cp, num_reqs_override=1)
    groups = [dict(block_size=64), dict(block_size=128)]
    assert state.prepare_draft_inputs(shared, groups) is expected
    assert prepare.call_count == (2 if expected else 0)
    if expected:
        for call, group in zip(prepare.call_args_list, groups):
            assert not call.args and call.kwargs == {**shared, **group}


def test_ubmem_local_fence_timeout_keeps_ipc_mappings(monkeypatch):
    npu, window, barrier = Mock(), Mock(), Mock()
    npu.Event.return_value.query.return_value = False
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(ubmem_comm, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 11, 12])))
    monkeypatch.setattr(ubmem_comm.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ubmem_comm.dist, "monitored_barrier", barrier)
    with pytest.raises(TimeoutError, match="writers"):
        ubmem_comm.close_ubmem_context(window, object())
    barrier.assert_not_called()
    window.close.assert_not_called()
    npu.Event.return_value.query.return_value = True
    ubmem_comm.close_ubmem_context(window, object())
    barrier.assert_called_once()
    window.close.assert_called_once_with(drained=True)


def test_prepare_attn_falls_back_when_provider_has_no_batch(monkeypatch):
    from vllm_ascend.worker.v2 import model_runner

    runner = object.__new__(model_runner.NPUModelRunner)
    provider = Mock()
    provider.attention_for.return_value = None
    runner._decode = provider
    runner.spec_tree = Mock()
    batch = SimpleNamespace(positions=torch.arange(6))
    original = Mock(return_value=(object(), object()))
    rope = Mock()
    monkeypatch.setattr(model_runner.GPUModelRunner, "prepare_attn", original)
    monkeypatch.setattr(model_runner, "update_cos_sin", rope)
    assert runner.prepare_attn(batch) is original.return_value
    provider.attention_for.assert_called_once_with(batch)
    original.assert_called_once_with(batch)
    runner.spec_tree.apply.assert_called_once_with(batch, dummy_run=False)
    rope.assert_called_once_with(batch.positions)


@pytest.mark.parametrize(("has_state", "has_desc"), [(False, False), (True, False), (False, True)])
def test_model_with_context_guards_missing_capture_state_or_desc(monkeypatch, has_state, has_desc):
    from vllm_ascend.worker.v2 import aclgraph_utils

    manager = object.__new__(ModelAclGraphManager)
    manager._capture_state = Mock(supports_capture=Mock(return_value=True)) if has_state else None
    manager._capture_desc = Mock() if has_desc else None
    model = Mock(return_value="raw-output")
    wrapper = aclgraph_utils.ModelWithContext(model)
    wrapper.capture_manager = manager
    monkeypatch.setattr(
        aclgraph_utils, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
    )
    monkeypatch.setattr(aclgraph_utils, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), raising=False)
    assert wrapper.forward("x") == "raw-output"
    model.assert_called_once_with("x")
    if has_state:
        manager._capture_state.supports_capture.assert_not_called()


def test_aclgraph_manager_init_and_release_reset_capture_desc(monkeypatch):
    from vllm_ascend.worker.v2 import aclgraph_utils

    monkeypatch.setattr(ModelCudaGraphManager, "__init__", lambda self, *a, **kw: None)
    monkeypatch.setattr(ModelCudaGraphManager, "release_graphs", lambda self: None)
    monkeypatch.setattr(aclgraph_utils.expert_offload, "prepare_graph_capture", lambda *a, **kw: None)
    manager = ModelAclGraphManager(
        None, torch.device("cpu"), CUDAGraphMode.FULL, {}, SimpleNamespace(update_stream=None)
    )
    assert manager._capture_state is None and manager._capture_desc is None
    manager._capture_state = Mock()
    manager._capture_desc = object()
    manager.release_graphs()
    assert manager._capture_state is None and manager._capture_desc is None


def test_preflight_short_circuits_non_dsv41_and_formats_expert_count():
    vc = _valid_vllm_config()
    vc.ascend = SimpleNamespace(
        weight_nz_mode=2,
        enable_force_eplb=False,
        mix_placement=False,
        enable_shared_expert_dp=False,
        rl_config=SimpleNamespace(enabled=False),
        finegrained_tp_config=SimpleNamespace(
            lmhead_tensor_parallel_size=1, embedding_tensor_parallel_size=1, shared_expert_tensor_parallel_size=1
        ),
    )
    # Minimal non-DSv4.1 hf_config missing MoE attributes must short-circuit cleanly without AttributeError.
    vc.model_config.hf_config = SimpleNamespace(num_hidden_layers=40)
    with (
        patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile") as profile,
        patch("vllm_ascend.utils.is_deepseek_v41", return_value=False),
    ):
        profile.return_value.supports.return_value = True
        ok, reason, plan = can_enable_low_latency(vc, vc.ascend)
        assert not ok and "TP8" in reason and plan is None

    # Target MXFP4 failure must format numeric expert count, never literal "TARGET_EXPERTS".
    vc2 = _valid_vllm_config()
    vc2.ascend = vc.ascend
    vc2.quant_config.expert_dtype = "fp8"
    with (
        patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile") as profile,
        patch("vllm_ascend.utils.is_deepseek_v41", return_value=True),
    ):
        profile.return_value.supports.return_value = True
        ok, reason, plan = can_enable_low_latency(vc2, vc2.ascend)
        assert not ok and "384 experts" in reason and "TARGET_EXPERTS" not in reason and plan is None


def test_close_ubmem_detaches_context_and_retains_reference_on_timeout(monkeypatch):
    from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator

    comm = object.__new__(NPUCommunicator)
    ctx = object()
    comm.ubmem_ctx = ctx
    comm._retained_ubmem_ctx = None
    comm.cpu_group = object()
    close_mock = Mock(side_effect=TimeoutError("writers stuck"))
    monkeypatch.setattr(ubmem_comm, "close_ubmem_context", close_mock)
    comm._close_ubmem()
    assert comm.ubmem_ctx is None
    assert comm._retained_ubmem_ctx is ctx
    # Subsequent destroy/_close_ubmem is an immediate no-op (no second 10s timeout).
    comm._close_ubmem()
    close_mock.assert_called_once_with(ctx, comm.cpu_group, failed=False)


def test_replay_outputs_safe_before_bind_decode():
    state = object.__new__(specialized_state.DeepseekV41SpecializedDecodeModelState)
    state.decode_specialization = None
    desc = object()
    hidden = torch.zeros(6)
    aux = [torch.ones(6) for _ in range(3)]
    state._captures = {desc: decode_runtime.CapturedDecodeOutputs((hidden, *aux), None)}
    out_hidden, out_aux = state.replay_outputs(desc, None)
    assert out_hidden is hidden and len(out_aux) == 3


def test_sample_raises_on_deferred_tail_identity_mismatch():
    rt = object.__new__(decode_runtime.LowLatencyDecodeRuntime)
    pinned = torch.zeros(6, 5120)
    rt.replay = decode_runtime.CapturedDecodeOutputs((pinned,), tail=object())
    with pytest.raises(RuntimeError, match="identity changed"):
        rt._sample(pinned.clone(), object(), None)

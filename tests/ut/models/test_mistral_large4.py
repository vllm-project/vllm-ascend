#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Unit tests for the Mistral Large 4 Ascend adapter.

These tests require an upstream Mistral Large 4 package that can be imported
on the active platform.
"""

import abc
from collections.abc import Callable
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.platforms import current_platform

try:
    from vllm_ascend.models.mistral_large4 import model as ml4
except NotImplementedError as exc:
    # The package is present in stock vLLM but its entry point rejects CPU.
    if current_platform.device_type == "npu" or str(exc) != "Mistral Large 4 is only supported on NVIDIA and AMD GPUs.":
        raise
    pytest.skip(str(exc), allow_module_level=True)

from vllm.config import CompilationConfig, set_current_vllm_config  # noqa: E402
from vllm.forward_context import ForwardContext, override_forward_context  # noqa: E402

from vllm_ascend.device import device_op  # noqa: E402
from vllm_ascend.ops import mla as ops_mla  # noqa: E402
from vllm_ascend.ops.layernorm import AscendRMSNorm  # noqa: E402
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention  # noqa: E402


def _spec(layer_idx: int, kv_source_layer: int, has_indexer: bool = True):
    return SimpleNamespace(
        layer_idx=layer_idx,
        kv_source_layer=kv_source_layer,
        shares_kv=kv_source_layer != layer_idx,
        use_rope=layer_idx % 4 != 3,
        use_sparse=True,
        has_indexer=has_indexer,
        indexer_use_rope=True,
        is_moe=layer_idx > 0,
    )


# B024: an ABC with no abstract methods is the point. The stand-in has to
# inherit from abc.ABC to get the layout AscendSFAImpl has -- a metaclass=
# ABCMeta class does not reproduce it, and neither does a plain class -- and
# it has to be instantiable.
class _Impl(abc.ABC):  # noqa: B024
    """Stand-in for AscendSFAImpl, with its object layout.

    The base matters. ``AscendSFAImpl`` descends from ``MLAAttentionImpl`` and
    ``AttentionImplBase(ABC, Generic[T])``, none of which declare
    ``__slots__``, so ``AttentionImplBase`` is the class that adds the instance
    dict. Putting a mixin in front of that layout is refused by CPython, which
    is why the write skip is installed on the instance instead. A stand-in
    without the ABC accepts the class switch and would let that regression
    back in; ``Generic`` is left out because it declares empty slots and so
    does not change the layout.
    """

    def _get_sfa_kv_slot_mapping(self, attn_metadata):
        return attn_metadata.slot_mapping


class _ImplWithTopkHook(_Impl):
    """An impl that defines the top-k hook AscendSFAImpl does not."""

    def __init__(self, calls: list[str]):
        self._calls = calls

    def record_logical_topk_ready(self) -> None:
        self._calls.append("topk_ready")


class _Attn:
    """Stand-in for the outer Ascend MLA wrapper."""

    def __init__(self, impl: _Impl | None = None, on_call=None):
        self.impl = impl if impl is not None else _Impl()
        self.mla_attn = SimpleNamespace(impl=self.impl)
        self._on_call = on_call

    def __call__(self, *_args, **_kwargs):
        if self._on_call is not None:
            self._on_call()
        return torch.zeros(3, 8)


def _attn(spec):
    module = ml4.MistralMLAAttention.__new__(ml4.MistralMLAAttention)
    torch.nn.Module.__init__(module)
    module.spec = spec
    module.attn = _Attn()
    module.indexer_stream = object()
    module.indexer_events = [object(), object()]
    return module


@pytest.mark.parametrize("tensor_order", ["weight_first", "scale_first"])
def test_restore_modelslim_mxfp8_kv_projection_weights(tensor_order):
    kv_a = "layers.0.attention.wkv_a_with_mqa"
    kv_b = "layers.0.attention.wkv_b"
    weight = torch.ones(2, 64).to(torch.float8_e4m3fn)
    scales = torch.tensor([[127, 128], [126, 129]], dtype=torch.uint8)
    packed_expert = torch.ones(2, 32, dtype=torch.uint8)
    float_kv = torch.ones(2, 64, dtype=torch.bfloat16)
    items = [(f"{kv_a}.weight", weight), (f"{kv_b}.weight", weight)]
    paired = [(f"{kv_b}.weight_scale", scales), (f"{kv_a}.weight_scale", scales)]
    if tensor_order == "scale_first":
        items, paired = paired, items
    passthrough = [
        ("layers.1.experts.0.w1.weight", packed_expert),
        ("layers.1.attention.wkv_b.weight", float_kv),
    ]

    restored = dict(ml4._restore_mxfp8_kv_projections([*items, *passthrough, *paired]))

    expected = torch.tensor([[1, 2], [0.5, 4]], dtype=torch.bfloat16).repeat_interleave(32, dim=1)
    for name in (kv_a, kv_b):
        torch.testing.assert_close(restored[f"{name}.weight"], expected)
        assert f"{name}.weight_scale" not in restored
    for name, tensor in passthrough:
        assert restored[name] is tensor


def test_restore_modelslim_mxfp8_kv_projection_requires_both_tensors():
    weight = torch.zeros(1, 32).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="Incomplete MXFP8 KV projection"):
        list(ml4._restore_mxfp8_kv_projections([("layers.0.attention.wkv_b.weight", weight)]))


def test_restore_modelslim_mxfp8_kv_projection_checks_scale_shape():
    weight = torch.zeros(1, 64).to(torch.float8_e4m3fn)
    scale = torch.full((1, 1), 127, dtype=torch.uint8)
    with pytest.raises(ValueError, match="Invalid MXFP8 weight or E8M0 scale"):
        list(
            ml4._restore_mxfp8_kv_projections(
                [("layers.0.attention.wkv_b.weight", weight), ("layers.0.attention.wkv_b.weight_scale", scale)]
            )
        )


# -------------------------------------------------------------- CUDA paths


def test_forward_delegates_hidden_states_to_the_outer_ascend_mla():
    calls: list[str] = []
    attn = _attn(_spec(0, 0))
    attn.__class__ = ml4.AscendMistralMLAAttention
    attn.num_local_heads = 2
    attn.v_head_dim = 4
    # Driving the indexer is AscendSFAImpl's job, not this module's.
    attn.indexer = lambda *a, **k: pytest.fail("the model must not run the indexer")

    attn._project_qkv = lambda *_a: pytest.fail("the outer Ascend MLA owns projection")
    attn.attn = _Attn(impl=_ImplWithTopkHook(calls), on_call=lambda: calls.append("attn"))
    attn.o_proj = lambda *_a: pytest.fail("the outer Ascend MLA owns o_proj")

    attn.forward(torch.zeros(3), torch.zeros(3, 16), torch.zeros(3), None)

    assert calls == ["attn"]


# ------------------------------------------------------------- rejections


def _vllm_config(**overrides):
    parallel = SimpleNamespace(
        enable_eplb=False,
        use_sequence_parallel_moe=False,
        enable_expert_parallel=False,
    )
    compilation = SimpleNamespace(pass_config=SimpleNamespace(fuse_allreduce_rms=False))
    for key, value in overrides.items():
        target = parallel if hasattr(parallel, key) else compilation.pass_config
        setattr(target, key, value)
    return SimpleNamespace(parallel_config=parallel, compilation_config=compilation)


def test_fused_allreduce_rms_is_rejected():
    with pytest.raises(NotImplementedError, match="fuse_allreduce_rms"):
        ml4._reject_unsupported(_vllm_config(fuse_allreduce_rms=True))


def test_sequence_parallel_and_eplb_are_accepted():
    ml4._reject_unsupported(_vllm_config(use_sequence_parallel_moe=True, enable_eplb=True, enable_expert_parallel=True))


@pytest.mark.parametrize("enabled", [False, True])
def test_flashcomm_constructor_selection_is_scoped(enabled):
    from vllm.models.mistral.mistral_large4.amd import model as upstream_model

    original_moe = upstream_model.MistralMoE
    original_attention = upstream_model.MistralMLAAttention
    with ml4._use_ascend_mistral_layers(None, use_sequence_parallel_moe=enabled):
        assert upstream_model.MistralMoE is (ml4.AscendMistralSequenceParallelMoE if enabled else original_moe)
        assert upstream_model.MistralMLAAttention is ml4.AscendMistralMLAAttention
    assert upstream_model.MistralMoE is original_moe
    assert upstream_model.MistralMLAAttention is original_attention


def test_mistral_rms_norm_bias_ignores_indexer_layernorm_bias():
    quant_description = {
        "layers.0.attention.indexer.k_norm.bias": "FLOAT",
        "layers.0.attention.indexer.q_input_norm.bias": "FLOAT",
    }
    quant_config = SimpleNamespace(quant_description=quant_description)
    config = SimpleNamespace(quant_config=quant_config, compilation_config=CompilationConfig(custom_ops=["all"]))

    with set_current_vllm_config(config):
        with ml4._use_ascend_mistral_layers(quant_config):
            assert AscendRMSNorm(hidden_size=8).bias is None
        assert AscendRMSNorm(hidden_size=8).bias is not None

        quant_description["layers.0.attention_norm.bias"] = "FLOAT"
        with ml4._use_ascend_mistral_layers(quant_config):
            assert AscendRMSNorm(hidden_size=8).bias is not None


def test_flashcomm_moe_preserves_routing_and_shared_expert_contract(monkeypatch):
    calls: dict[str, Any] = {}
    monkeypatch.setattr(ml4, "GateLinear", lambda *args, **kwargs: calls.setdefault("gate", (args, kwargs)))
    monkeypatch.setattr(ml4, "MistralMLP", lambda *args, **kwargs: calls.setdefault("shared", (args, kwargs)))
    monkeypatch.setattr(ml4, "FusedMoEFactory", lambda **kwargs: calls.setdefault("experts", kwargs))
    vc = _vllm_config(use_sequence_parallel_moe=True, enable_expert_parallel=True)
    vc.quant_config = None
    vc.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    config = SimpleNamespace(
        scoring_func="softmax",
        topk_method=None,
        n_group=1,
        hidden_size=4,
        n_routed_experts=8,
        moe_intermediate_size=16,
        n_shared_experts=1,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
    )
    moe = ml4.AscendMistralSequenceParallelMoE(vc, config, "model.layers.1.mlp")
    assert isinstance(moe, ml4.MistralMoE)
    assert calls["experts"]["is_sequence_parallel"]
    assert calls["experts"]["scoring_func"] == "softmax"
    assert calls["experts"]["router_logits_dtype"] == torch.float32
    assert calls["experts"]["routed_scaling_factor"] == 1.5
    assert calls["experts"]["shared_experts"] is moe.shared_experts
    assert calls["shared"][1]["reduce_results"] is False
    assert calls["shared"][1]["prefix"] == "model.layers.1.mlp.shared_experts"


class _FlashCommNorm(torch.nn.Module):
    def forward(self, hidden, residual=None):
        if residual is None:
            return torch.nn.functional.rms_norm(hidden, (hidden.shape[-1],))
        residual = hidden + residual
        return torch.nn.functional.rms_norm(residual, (residual.shape[-1],)), residual


class _FlashCommExperts(torch.nn.Module):
    def forward(self, hidden_states, router_logits=None):
        return torch.nn.functional.silu(hidden_states) * 0.25


class _FlashCommAttention(torch.nn.Module):
    def __init__(self, rank, world_size):
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.o_proj = SimpleNamespace(reduce_results=True)

    def forward(self, positions, hidden, log_positions, rotary_emb):
        assert hidden.shape[0] == positions.shape[0] == log_positions.shape[0]
        output = hidden * 0.125 + log_positions[:, None] * 0.001
        if not self.o_proj.reduce_results:
            output = output * ((self.rank + 1) / sum(range(1, self.world_size + 1)))
        return output


class _FlashCommLayer(torch.nn.Module):
    def __init__(self, is_moe, rank, world_size, use_sp):
        super().__init__()
        self.input_layernorm = _FlashCommNorm()
        self.post_attention_layernorm = _FlashCommNorm()
        self.self_attn = _FlashCommAttention(rank, world_size)
        if is_moe:
            moe_cls = ml4.AscendMistralSequenceParallelMoE if use_sp else ml4.MistralMoE
            self.mlp = moe_cls.__new__(moe_cls)
            torch.nn.Module.__init__(self.mlp)
            self.mlp.experts = _FlashCommExperts()
        else:
            self.mlp = _FlashCommExperts()

    def input_norm(self, hidden, residual):
        if residual is None:
            return self.input_layernorm(hidden), hidden
        return self.input_layernorm(hidden, residual)

    def residual_norm(self, norm, hidden, residual):
        return norm(hidden, residual)

    def forward(self, positions, hidden, residual, log_positions, rotary_emb):
        hidden = self.self_attn(positions, hidden, log_positions, rotary_emb)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden), residual


def _check_flashcomm_distributed_layout(rank, world_size, rendezvous):
    import torch.distributed as dist

    from vllm_ascend.models.common.ops import sequence_parallel as sp

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=60)
    )
    sp.get_tensor_model_parallel_world_size = lambda: world_size
    sp.get_tensor_model_parallel_rank = lambda: rank
    ml4.sp_shard = sp._ascend_sp_shard_impl

    def all_gather(value):
        outputs = [torch.empty_like(value) for _ in range(world_size)]
        dist.all_gather(outputs, value.contiguous())
        return torch.cat(outputs)

    def reduce_scatter(value):
        value = torch.nn.functional.pad(value, (0, 0, 0, (-value.shape[0]) % world_size))
        dist.all_reduce(value)
        return value.chunk(world_size)[rank].contiguous()

    ml4.sp_all_gather = all_gather
    ml4.sp_reduce_scatter = reduce_scatter
    try:
        for layout in ((False, True, True), (True, False, True), (True,), (False,)):
            for num_tokens in (1, 3, 8):
                models = []
                for use_sp in (False, True):
                    model = ml4.MistralLarge4Model.__new__(ml4.MistralLarge4Model)
                    torch.nn.Module.__init__(model)
                    model.layers = torch.nn.ModuleList(
                        [_FlashCommLayer(is_moe, rank, world_size, use_sp) for is_moe in layout]
                    )
                    model.norm = _FlashCommNorm()
                    model.rotary_emb = None
                    model.aux_hidden_state_layers = tuple(range(len(layout) + 1))
                    model.specialized_decode = None
                    if use_sp:
                        ml4._adopt_flashcomm1(model, _vllm_config(use_sequence_parallel_moe=True))
                    models.append(model)
                hidden = torch.arange(num_tokens * 4, dtype=torch.float64).reshape(num_tokens, 4) * 0.01
                positions = torch.arange(num_tokens)
                expected, expected_aux = models[0](None, positions, inputs_embeds=hidden.clone())
                for model in models[1:]:
                    actual, actual_aux = model(None, positions, inputs_embeds=hidden.clone())
                    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
                    assert len(actual_aux) == len(expected_aux) == len(layout) + 1
                    for actual_tap, expected_tap in zip(actual_aux, expected_aux):
                        assert actual_tap.shape == hidden.shape
                        torch.testing.assert_close(actual_tap, expected_tap, atol=1e-12, rtol=1e-12)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "taps, first_count",
    [
        ((2, 19, 35, 37, 55, 72), 3),  # The first stage owns the tap at the cut.
        ((2, 19, 36, 37, 55, 72), 2),  # The first tap after the cut belongs to the last stage.
    ],
)
def test_pp_35_37_matches_full_target_and_dspark_taps(monkeypatch, taps, first_count):
    from vllm.distributed import parallel_state
    from vllm.v1.worker.gpu.pp_utils import PPHandler

    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    hidden = torch.arange(12, dtype=torch.float64).reshape(3, 4) * 0.01
    positions = torch.arange(len(hidden))

    def model(start, end):
        # Use upstream's unsplit forward as an independent reference for the PP path.
        full = start == 0 and end == 72
        cls = ml4.MistralLarge4Model if full else ml4.AscendMistralPipelineModel
        target = cls.__new__(cls)
        torch.nn.Module.__init__(target)
        target.layers = torch.nn.ModuleList(
            _FlashCommLayer(False, 0, 1, False) if start <= i < end else ml4.PPMissingLayer() for i in range(72)
        )
        target.start_layer, target.end_layer = start, end
        target.norm = _FlashCommNorm()
        target.rotary_emb = None
        pp = SimpleNamespace(world_size=1 if full else 2, is_first_rank=start == 0, is_last_rank=end == 72)
        monkeypatch.setattr(parallel_state, "get_pp_group", lambda: pp)
        target._set_aux_hidden_state_layers(taps)
        return target

    full, full_taps = model(0, 72)(None, positions, inputs_embeds=hidden.clone())
    intermediate = model(0, 35)(None, positions, inputs_embeds=hidden.clone())
    keys = [f"aux_hidden_states_{i}" for i in range(first_count)]
    assert set(intermediate.tensors) == {"hidden_states", "residual", *keys}
    torch.testing.assert_close([intermediate[key] for key in keys], full_taps[:first_count])

    last_stage = model(35, 72)
    output = last_stage(None, positions, intermediate_tensors=intermediate)
    # v0.34 collects earlier taps in forward. Newer runners prepend them on the last stage.
    if hasattr(PPHandler, "add_upstream_aux_hidden_states"):
        handler = PPHandler.__new__(PPHandler)
        handler.configure_aux_hidden_state_relay(SimpleNamespace(model=last_stage))
        output = handler.add_upstream_aux_hidden_states(intermediate, output)
    split, split_taps = output
    torch.testing.assert_close(split, full)
    assert len(split_taps) == len(full_taps) == len(taps)
    torch.testing.assert_close(split_taps, full_taps)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Requires CPU Gloo")
def test_flashcomm_matches_full_layout_across_two_cpu_ranks(tmp_path):
    # Real collectives exercise single-token ambiguity, TP padding, dense/MoE
    # transitions and the full-layout DSpARK taps without requiring NPUs.
    torch.multiprocessing.spawn(
        _check_flashcomm_distributed_layout,
        args=(2, (tmp_path / "rendezvous").as_uri()),
        nprocs=2,
        join=True,
    )


# ------------------------------------------------------------- MoE layout


def _moe_config(enable_ep=False, n_routed_experts=128, moe_intermediate_size=6144):
    parallel = SimpleNamespace(enable_expert_parallel=enable_ep)
    hf = SimpleNamespace(
        n_routed_experts=n_routed_experts,
        moe_intermediate_size=moe_intermediate_size,
    )
    return SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(hf_config=hf),
    )


def test_experts_must_divide_across_the_expert_parallel_group(monkeypatch):
    monkeypatch.setattr(ml4, "get_ep_group", lambda: SimpleNamespace(world_size=5))

    with pytest.raises(ValueError, match="divide evenly"):
        ml4.validate_moe_parallelism(_moe_config(enable_ep=True))


@pytest.mark.parametrize("ep_size", [1, 2, 4, 8, 16])
def test_a_divisible_expert_parallel_group_is_accepted(monkeypatch, ep_size):
    monkeypatch.setattr(ml4, "get_ep_group", lambda: SimpleNamespace(world_size=ep_size))

    ml4.validate_moe_parallelism(_moe_config(enable_ep=True))


def test_the_expert_group_is_not_consulted_when_expert_parallel_is_off(monkeypatch):
    """vLLM builds the EP group either way; only the flag shards the experts."""

    def _boom():
        raise AssertionError("EP group must not be consulted with EP disabled")

    monkeypatch.setattr(ml4, "get_ep_group", _boom)

    ml4.validate_moe_parallelism(_moe_config(enable_ep=False, n_routed_experts=127))


def test_the_megamoe_fallback_is_reported_once(caplog):
    with caplog.at_level("INFO"):
        ml4.validate_moe_parallelism(_moe_config(moe_intermediate_size=6144))

    assert "grouped-matmul" in caplog.text


def test_an_expert_width_inside_the_window_reports_nothing(caplog):
    with caplog.at_level("INFO"):
        ml4.validate_moe_parallelism(_moe_config(moe_intermediate_size=2048))

    assert "grouped-matmul" not in caplog.text


def test_a_dense_config_is_left_alone(monkeypatch):
    monkeypatch.setattr(ml4, "get_ep_group", lambda: SimpleNamespace(world_size=7))

    ml4.validate_moe_parallelism(_moe_config(enable_ep=True, n_routed_experts=0))


# ------------------------------------------------------------------- EPLB


class _FakeMoE:
    """Stands in for upstream's MistralMoE, counting expert-map rewrites."""

    def __init__(self, local_num_experts):
        self.experts = SimpleNamespace(remaps=0, local_num_experts=local_num_experts)
        self.experts.update_expert_map = self._remap

    def _remap(self):
        self.experts.remaps += 1


def _eplb_config(num_redundant_experts=0, n_shared_experts=1, n_routed_experts=128):
    hf_config = SimpleNamespace(
        n_routed_experts=n_routed_experts,
        n_shared_experts=n_shared_experts,
        n_group=1,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(
            eplb_config=SimpleNamespace(num_redundant_experts=num_redundant_experts),
        ),
    )


def _moe_view(monkeypatch, num_moe=3, num_dense=1, local_num_experts=16, **config_kwargs):
    """Build the mixin over a stage of ``num_moe`` MoE and ``num_dense`` dense layers."""
    monkeypatch.setattr(ml4, "MistralMoE", _FakeMoE)

    layers = [SimpleNamespace(mlp=object()) for _ in range(num_dense)]
    layers += [SimpleNamespace(mlp=_FakeMoE(local_num_experts)) for _ in range(num_moe)]

    view = ml4.MistralLarge4MixtureOfExperts()
    view.model = SimpleNamespace(layers=layers)
    view.extract_moe_parameters(_eplb_config(**config_kwargs))
    return view


def test_only_moe_layers_of_this_stage_are_collected(monkeypatch):
    view = _moe_view(monkeypatch, num_moe=3, num_dense=2)

    assert view.num_moe_layers == 3
    assert len(view.moe_layers) == 3
    assert view.expert_weights == []


def test_counts_come_from_the_config_and_the_local_expert_layout(monkeypatch):
    view = _moe_view(monkeypatch, n_shared_experts=1)

    assert view.num_routed_experts == 128
    assert view.num_logical_experts == 128
    assert view.num_physical_experts == 128
    assert view.num_local_physical_experts == 16
    assert view.num_shared_experts == 1
    assert view.num_redundant_experts == 0
    assert view.num_expert_groups == 1


def test_redundant_experts_widen_the_physical_placement(monkeypatch):
    view = _moe_view(monkeypatch, local_num_experts=18, num_redundant_experts=16)

    assert view.num_logical_experts == 128
    assert view.num_physical_experts == 144
    assert view.num_local_physical_experts == 18


def test_a_stage_without_moe_layers_reports_no_experts(monkeypatch):
    view = _moe_view(monkeypatch, num_moe=0, num_dense=2)

    # is_mixture_of_experts() keys on num_moe_layers, so a dense stage must
    # report zero rather than the config's expert count.
    assert view.num_moe_layers == 0
    assert view.num_logical_experts == 0
    assert view.num_physical_experts == 0
    assert view.num_local_physical_experts == 0


def test_rebalancing_rewrites_the_counts_and_remaps_every_layer(monkeypatch):
    view = _moe_view(monkeypatch, num_moe=3, local_num_experts=18, num_redundant_experts=16)

    view.update_physical_experts_metadata(144, 18)

    assert view.num_physical_experts == 144
    assert view.num_redundant_experts == 16
    assert [moe.experts.remaps for moe in view.moe_mlp_layers] == [1, 1, 1]


def test_rebalancing_refuses_to_resize_the_local_expert_slots(monkeypatch):
    view = _moe_view(monkeypatch)

    with pytest.raises(AssertionError):
        view.update_physical_experts_metadata(128, 8)


# ---------------------------------------------------------------- indexer


@pytest.mark.parametrize(
    "layer_idx,expected",
    [(0, False), (16, True), (17, False), (18, False), (19, False), (20, True)],
)
def test_only_the_producer_before_shared_layers_caches_topk(layer_idx, expected):
    config = SimpleNamespace(index_sharing=["full"] * 17 + ["shared", "shared", "full", "full", "shared"])
    spec = _spec(layer_idx, layer_idx, has_indexer=config.index_sharing[layer_idx] == "full")

    assert ml4._produces_topk_for_shared_layers(config, spec) is expected


def test_no_index_sharing_needs_no_topk_cache_copy():
    assert not ml4._produces_topk_for_shared_layers(SimpleNamespace(index_sharing=None), _spec(0, 0))


def test_prepare_supplies_the_three_scalars_the_backend_reads():
    """MistralIndexer defines none of them; the Ascend backend reads all three."""
    indexer = SimpleNamespace(head_dim=128)

    ml4.prepare_indexer_for_ascend(indexer, SimpleNamespace(index_topk=2048))

    assert indexer.topk_tokens == 2048
    # No q-LoRA: the value AscendSFAImpl already branches on.
    assert indexer.q_lora_rank is None
    assert indexer.softmax_scale == pytest.approx(128**-0.5)


def test_prepare_leaves_the_shared_module_names_alone():
    """The backend borrows these by name; the shim must not rebind them."""
    wq_b, wk, k_norm = object(), object(), object()
    indexer = SimpleNamespace(head_dim=128, n_head=32, wq_b=wq_b, wk_weights_proj=wk, k_norm=k_norm)

    ml4.prepare_indexer_for_ascend(indexer, SimpleNamespace(index_topk=2048))

    assert indexer.wq_b is wq_b
    assert indexer.wk_weights_proj is wk
    assert indexer.k_norm is k_norm
    assert indexer.n_head == 32


@pytest.fixture
def indexer_backend(monkeypatch):
    monkeypatch.setattr(ml4, "DeviceOperator", device_op.A5DeviceAdaptor)
    backend = ml4.AscendMistralIndexerBackend.__new__(ml4.AscendMistralIndexerBackend)
    backend.n_head, backend.head_dim = 2, 4
    backend.q_input_norm = lambda x: x + 1
    backend.wq_b = lambda x: (x[:, :8] * 2,)
    backend.qk_rope_head_dim = 0
    backend._enable_indexer_query_fusion = False
    backend.ssmax = SimpleNamespace(s=torch.tensor([1.0, 2.0]), b=torch.tensor([1.0, 0.5]))
    return backend


@pytest.mark.parametrize("logs,message", [(None, "log"), (torch.tensor([0.0, 0.7]), "3 tokens but SSMax")])
def test_ssmax_rejects_missing_or_short_positions(indexer_backend, logs, message):
    indexer_backend.log_positions = logs
    x = torch.zeros(3, 16)
    with pytest.raises(RuntimeError, match=message):
        indexer_backend.project_query(x, x, x, x)


@pytest.mark.parametrize("padded", [False, True])
def test_indexer_scales_projected_rows_and_retains_weights(indexer_backend, padded):
    # The captured step can be longer than the three logical query rows.
    logs = torch.tensor([0.0, 0.7, 1.1, 9.0])
    indexer_backend.log_positions = logs if padded else logs[:3]
    x = torch.zeros(3, 16)
    weights = torch.randn(3, 2)
    q, scores = indexer_backend._project_query_and_weights(x, x, x, x, weights)
    scale = torch.stack((logs[:3] + 1, 2 * logs[:3] + 0.5), dim=1)
    torch.testing.assert_close(q, 2 * scale[..., None].expand(3, 2, 4))
    torch.testing.assert_close(indexer_backend.project_query(x, x, x, x), q)
    assert scores is weights


def test_a_model_without_ssmax_needs_no_log_positions(indexer_backend):
    indexer_backend.ssmax = None
    indexer_backend.log_positions = None
    x = torch.zeros(3, 16)
    torch.testing.assert_close(indexer_backend.project_query(x, x, x, x), torch.full((3, 2, 4), 2.0))


@pytest.mark.parametrize("use_rope,scaled", [(True, True), (True, False), (False, True), (False, False)])
def test_target_query_preserves_upstream_rope_then_ssmax_rounding(monkeypatch, use_rope, scaled):
    from vllm.models.mistral.amd.ssmax import SSMaxScaling

    from vllm_ascend.attention import sfa_v1

    tokens, heads, rank = 3, 8, 512
    content_dim = 64 if use_rope else 128
    generator = torch.Generator().manual_seed(1024)
    query = torch.randn(tokens, heads, 128, generator=generator).bfloat16()
    query[..., 64:66] = torch.tensor([-0.10107421875, -1.875]).bfloat16()
    cos = torch.full((tokens, 1, 1, 64), 0.474609375, dtype=torch.bfloat16)
    sin = torch.full_like(cos, 0.87890625)
    log_positions = torch.tensor([0.0, 7.0, 11.0, 0.0])  # one graph-padding row
    scaling = SSMaxScaling(heads, tp_sharded=False).bfloat16() if scaled else None
    if scaling is not None:
        scaling.fused = False
        with torch.no_grad():
            scaling.s.zero_()
            scaling.b.fill_(1.3828125)

    def rotate(value, cos, sin):
        value = value.float()
        even, odd = value[..., ::2], value[..., 1::2]
        c, s = cos[:, 0, 0, :32, None].transpose(1, 2).float(), sin[:, 0, 0, :32, None].transpose(1, 2).float()
        return torch.cat((even * c - odd * s, odd * c + even * s), dim=-1).to(query.dtype)

    weights = torch.zeros(heads, content_dim, rank, dtype=query.dtype)
    weights[..., :content_dim] = torch.eye(content_dim, dtype=query.dtype)
    impl = SimpleNamespace(W_UK_T=weights)
    monkeypatch.setattr(ml4, "DeviceOperator", device_op.A5DeviceAdaptor)
    monkeypatch.setattr(
        device_op.torch_npu,
        "npu_interleave_rope",
        lambda x, c, s: rotate(x.squeeze(2), c, s).unsqueeze(2),
        raising=False,
    )
    adapter = SimpleNamespace(
        spec=SimpleNamespace(use_rope=use_rope),
        qk_head_dim=128,
        qk_nope_head_dim=content_dim,
        qk_rope_head_dim=64,
        num_local_heads=heads,
        ssmax=scaling,
        _query_log_positions=log_positions,
    )
    monkeypatch.setattr(
        sfa_v1.torch_npu,
        "npu_transpose_batchmatmul",
        lambda q, w, **_: torch.bmm(q.transpose(0, 1), w).transpose(0, 1),
    )
    actual_nope, actual_rope = ml4.AscendMistralMLAAttention._prepare_sfa_query(
        adapter, query.flatten(1).clone(), cos, sin, False
    )
    actual_content = sfa_v1.AscendSFAImpl._absorb_query(impl, actual_nope)
    # Independent upstream sequence: rotate the raw query, then scale, then
    # absorb the content lane. The indexer deliberately has the other order.
    expected = query.clone()
    if use_rope:
        expected[..., 64:] = rotate(query[..., 64:], cos, sin)
    else:
        expected = torch.nn.functional.pad(expected, (0, 64))
    if scaling is not None:
        expected = scaling(expected, log_positions[:tokens])
    expected_content = torch.bmm(expected[..., :content_dim].transpose(0, 1), weights).transpose(0, 1)
    torch.testing.assert_close(actual_content, expected_content, rtol=0, atol=0)
    torch.testing.assert_close(actual_rope, expected[..., content_dim:], rtol=0, atol=0)
    if use_rope:
        assert actual_rope.is_contiguous()


def test_target_query_trims_padding_before_decode_fusion(monkeypatch):
    from vllm_ascend.ops.triton.mistral import mla_q

    query = torch.zeros(2, 128, dtype=torch.bfloat16)
    logs = torch.tensor([0.5, 1.5, 0.0])
    adapter = SimpleNamespace(
        spec=SimpleNamespace(use_rope=True),
        num_local_heads=1,
        qk_head_dim=128,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        ssmax=SimpleNamespace(s=torch.ones(1), b=torch.zeros(1)),
        _query_log_positions=logs,
    )
    fused = (torch.full((2, 1, 64), 2.0), torch.full((2, 1, 64), 3.0))
    kernel = Mock(return_value=fused)
    monkeypatch.setattr(ml4, "DeviceOperator", device_op.A5DeviceAdaptor)
    monkeypatch.setattr(mla_q, "ssmax_split_rope", kernel)
    prepare = ml4.AscendMistralMLAAttention._prepare_sfa_query
    cos = torch.ones(2, 1, 1, 64, dtype=query.dtype)
    sin = torch.zeros_like(cos)
    assert prepare(adapter, query, cos, sin, True) is fused
    args = kernel.call_args.args
    torch.testing.assert_close(args[0], query.view(2, 1, 128))
    torch.testing.assert_close(args[1], logs[:2])
    assert args[2] is adapter.ssmax.s and args[3] is adapter.ssmax.b

    adapter._query_log_positions = logs[:1]
    with pytest.raises(RuntimeError, match="2 tokens but SSMax"):
        prepare(adapter, query, cos, sin, True)
    assert kernel.call_count == 1


@pytest.mark.parametrize("use_rope", [True, False])
def test_indexer_uses_interleaved_rope_or_bypasses_it_for_both_q_and_k(monkeypatch, use_rope):
    from vllm_ascend.attention import indexer
    from vllm_ascend.ops import rotary_embedding

    def init_backend(self, _indexer, rope_dim):
        torch.nn.Module.__init__(self)
        self.qk_rope_head_dim = rope_dim
        self.is_rope_neox_style = True
        self.head_dim = 8
        self.n_head = 1
        self.wq_b = self.wk_weights_proj = lambda x: (x, None)
        self.k_norm = lambda x: x
        self.enable_sparse_li_c8 = self.enable_sparse_li_c4 = False

    calls = []

    def fake_rope(x, cos, sin, *, rope_dim, is_neox_style):
        calls.append((rope_dim, is_neox_style))
        return torch.cat((x[..., :rope_dim] + 1, x[..., rope_dim:]), dim=-1)

    monkeypatch.setattr(ml4, "DeviceOperator", device_op.A5DeviceAdaptor)
    monkeypatch.setattr(indexer.AscendSFAIndexerBackend, "__init__", init_backend)
    monkeypatch.setattr(rotary_embedding, "HAS_TRITON", True)
    monkeypatch.setattr(rotary_embedding, "rope_forward_triton_siso", fake_rope, raising=False)
    upstream = SimpleNamespace(indexer_use_rope=use_rope, q_input_norm=lambda x: x, ssmax=None)
    backend = ml4.AscendMistralIndexerBackend(upstream, 4)
    x = torch.arange(16).reshape(2, 8)
    cos = sin = torch.ones(2, 1, 1, 4)

    q = backend.project_query(x, x, cos, sin)
    k, _, _ = backend.forward_k(x, cos, sin)
    assert calls == ([(4, False), (4, False)] if use_rope else [])
    expected = x.clone()
    if use_rope:
        expected[:, :4] += 1
    torch.testing.assert_close(q, expected.unsqueeze(1))
    torch.testing.assert_close(k, q)


def test_nontriton_indexer_restores_interleaved_cache_layout(monkeypatch):
    from vllm_ascend.attention import indexer
    from vllm_ascend.ops import rotary_embedding

    def split_half_rope(x, cos, sin):
        return torch.cat((-x[..., 1::2], x[..., 0::2]), dim=-1)

    monkeypatch.setattr(rotary_embedding, "HAS_TRITON", False)
    monkeypatch.setattr(indexer.torch_npu, "npu_interleave_rope", split_half_rope)
    backend = SimpleNamespace(qk_rope_head_dim=4, head_dim=6, is_rope_neox_style=False)
    x = torch.tensor([[[1, 2, 3, 4, 5, 6]]])
    cos, sin = torch.zeros(1, 1, 1, 4), torch.ones(1, 1, 1, 4)

    out = indexer.AscendSFAIndexerBackend.apply_indexer_rope(backend, x, cos, sin)

    torch.testing.assert_close(out, torch.tensor([[[-2, 1, -4, 3, 5, 6]]]))


@pytest.mark.parametrize("draft_dcp,windowed", [(1, True), (2, False)])
def test_dspark_constructor_enables_local_rope(monkeypatch, draft_dcp, windowed):
    rotary_emb = object()
    impl = SimpleNamespace(use_mla_rope=False)

    def init_draft(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        layer = SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(impl=impl)))
        self.model = SimpleNamespace(rotary_emb=rotary_emb, layers=[layer])

    monkeypatch.setattr(ml4.MistralLarge4DSparkForCausalLM, "__init__", init_draft)
    config = SimpleNamespace(
        quant_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=draft_dcp),
        speculative_config=SimpleNamespace(
            target_parallel_config=SimpleNamespace(decode_context_parallel_size=4),
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(layer_types=["sliding_attention" if windowed else "full_attention"])
            ),
        ),
    )
    ml4.AscendMistralLarge4DSparkForCausalLM(vllm_config=config)

    assert impl.use_mla_rope
    assert impl.rope_metadata_source is rotary_emb


def test_dspark_rejects_windowed_draft_dcp_before_constructing_the_model(monkeypatch):
    def unexpected_construction(*args, **kwargs):
        pytest.fail("an unsupported draft must be rejected before model construction")

    monkeypatch.setattr(ml4.MistralLarge4DSparkForCausalLM, "__init__", unexpected_construction)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(layer_types=["full_attention", "sliding_attention"])
            )
        ),
    )
    with pytest.raises(ValueError, match="effective draft decode_context_parallel_size=1"):
        ml4.AscendMistralLarge4DSparkForCausalLM(vllm_config=config)


def test_dspark_draft_uses_local_rope_and_stable_metadata_buffers(monkeypatch):
    from vllm_ascend.attention import mla_v1

    def target_rope(*args, **kwargs):
        pytest.fail("the draft must use its own table")

    monkeypatch.setattr(mla_v1, "get_cos_and_sin_mla", target_rope)
    builder = mla_v1.AscendMLAMetadataBuilder.__new__(mla_v1.AscendMLAMetadataBuilder)
    table = torch.arange(24).view(6, 4)
    builder.rope_metadata_source = SimpleNamespace(cos_sin_cache=table)
    builder.rope_buffer_capacity = 4
    builder.rope_buffers = {}
    positions = torch.tensor([1, 3])

    prefill = builder._get_metadata_rope(positions, kind="prefill")
    decode = builder._get_metadata_rope(torch.tensor([2]), kind="decode", use_cache=True)
    updated = builder._get_metadata_rope(torch.tensor([4, 5]), kind="decode", use_cache=True)

    for actual, expected in zip(prefill, ml4.gather_mla_rope(table, positions)):
        torch.testing.assert_close(actual, expected)
    for actual, expected, old in zip(updated, ml4.gather_mla_rope(table, torch.tensor([4, 5])), decode):
        torch.testing.assert_close(actual, expected)
        assert actual.data_ptr() == old.data_ptr()


# ----------------------------------------------------- graph and DSpark


def test_target_uses_the_ascend_model_state_for_mrv2():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    model_cls = ml4.AscendMistralLarge4ForCausalLM

    assert model_cls.get_model_state_cls(None) is AscendModelState


def test_outer_mla_exposes_the_backend_cache_contract():
    outer = ml4.AscendMultiHeadLatentAttention.__new__(ml4.AscendMultiHeadLatentAttention)
    torch.nn.Module.__init__(outer)
    original_cache = torch.zeros(2, 6)
    impl = object()
    outer.mla_attn = SimpleNamespace(
        impl=impl,
        kv_cache=original_cache,
        kv_cache_dtype="auto",
        _k_scale=torch.tensor(1.0),
    )

    assert outer.impl is impl
    assert outer.kv_cache is original_cache
    assert outer.kv_cache_dtype == "auto"
    assert outer._k_scale.item() == 1.0

    replacement = torch.ones(2, 6)
    outer.kv_cache = replacement
    assert outer.mla_attn.kv_cache is replacement


def test_dspark_splits_a_fused_mla_cache_into_component_views():
    fused = torch.arange(24).view(2, 12)

    nope, rope = ml4.AscendMistralLarge4DSparkForCausalLM._normalize_draft_kv_cache(fused, kv_lora_rank=8)

    torch.testing.assert_close(nope, fused[..., :8])
    torch.testing.assert_close(rope, fused[..., 8:])
    assert nope.untyped_storage().data_ptr() == fused.untyped_storage().data_ptr()
    assert rope.untyped_storage().data_ptr() == fused.untyped_storage().data_ptr()


def test_dspark_accepts_nested_component_cache_views():
    nope, rope = torch.zeros(2, 8), torch.zeros(2, 4)

    actual = ml4.AscendMistralLarge4DSparkForCausalLM._normalize_draft_kv_cache(((nope, rope),), kv_lora_rank=8)

    assert actual[0] is nope
    assert actual[1] is rope


@pytest.mark.parametrize("cache", [torch.zeros(2, 8), object()])
def test_dspark_rejects_an_invalid_cache_layout(cache):
    with pytest.raises(RuntimeError, match="Mistral DSpark"):
        ml4.AscendMistralLarge4DSparkForCausalLM._normalize_draft_kv_cache(cache, kv_lora_rank=8)


# ------------------------------------------------ delivering log positions


class _LogPositionsImpl:
    """Records the adapter's query positions when attention actually runs."""

    def __init__(self, observed: list[torch.Tensor | None], indexer=None):
        self._observed = observed
        self.indexer = indexer
        self.get_log_positions: Callable[[], torch.Tensor | None] = lambda: None

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output):
        seen = self.get_log_positions()
        self._observed.append(None if seen is None else seen.clone())
        output.copy_(hidden_states)


class _OpLayer(torch.nn.Module):
    """The production outer-MLA forward, over a stub impl."""

    forward = AscendMultiHeadLatentAttention.forward

    def __init__(self, impl, prefix: str, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.output_token_shard_size = 1
        self.prefix = prefix
        self.mla_attn = SimpleNamespace(impl=impl, layer_name=prefix, kv_cache=[])


class _ML4Layer(torch.nn.Module):
    """The production Mistral forward over the production outer MLA."""

    forward = ml4.AscendMistralMLAAttention.forward

    def __init__(self, impl, prefix: str, hidden_size: int):
        super().__init__()
        self.attn = _OpLayer(impl, prefix, hidden_size)
        self._query_log_positions: torch.Tensor | None = None
        impl.get_log_positions = lambda: self._query_log_positions
        ml4.install_log_positions_hook(self, impl)


def test_the_hook_reaches_both_ssmax_users():
    backend = ml4.AscendMistralIndexerBackend.__new__(ml4.AscendMistralIndexerBackend)
    backend.log_positions = None
    impl = _LogPositionsImpl([], indexer=SimpleNamespace(impl=backend))
    adapter = SimpleNamespace(attn=torch.nn.Module())

    ml4.install_log_positions_hook(adapter, impl)
    log_positions = torch.tensor([0.0, 0.7, 1.1])
    adapter.attn.set_log_positions(log_positions)

    assert adapter._query_log_positions is log_positions
    assert backend.log_positions is log_positions


def test_the_hook_serves_a_layer_that_has_no_indexer():
    # Layers on a shared index schedule own no indexer, and still run SSMax.
    impl = _LogPositionsImpl([], indexer=None)
    adapter = SimpleNamespace(attn=torch.nn.Module())

    ml4.install_log_positions_hook(adapter, impl)
    log_positions = torch.tensor([0.0, 0.7, 1.1])
    adapter.attn.set_log_positions(log_positions)

    assert adapter._query_log_positions is log_positions


def test_the_op_refuses_positions_it_has_no_hook_to_deliver():
    """Rather than drop them and let SSMax raise somewhere less obvious."""
    impl = _LogPositionsImpl([])
    layer = _OpLayer(impl, "layer.0", 4)
    context = ForwardContext(
        no_compile_layers={"layer.0": layer},
        attn_metadata={},
        slot_mapping={},
    )

    with override_forward_context(context), pytest.raises(RuntimeError, match="set_log_positions"):
        ops_mla.mla_forward(torch.zeros(3, 4), torch.zeros(3, 4), "layer.0", torch.zeros(3))


def test_the_compiled_graph_hands_the_impl_the_current_step_positions():
    """The step's log positions must survive torch.compile.

    They reach the impl as an explicit input to the MLA custom op. Set as an
    attribute from the traced model forward instead, Dynamo would replay the
    write after the compiled graph had already run the op, so the impl would
    read whatever the *previous* step left behind. One position set cannot
    catch that — the stale value equals the right one — so this runs two
    different sets and compares the compiled reads against the eager one.
    """
    # vLLM dispatches mla_forward on NPU only. Keep a CPU registration alive
    # for this test so inductor sees the same custom op.
    cpu_impl = torch.library.Library("vllm", "IMPL", "CPU")
    cpu_impl.impl("mla_forward", ops_mla.mla_forward)

    observed: list[torch.Tensor | None] = []
    impl = _LogPositionsImpl(observed)
    layer = _ML4Layer(impl, "layer.0", 4)
    context = ForwardContext(
        no_compile_layers={"layer.0": layer.attn},
        attn_metadata={},
        slot_mapping={},
    )

    positions = torch.zeros(3)
    hidden_states = torch.ones(3, 4)
    first = torch.tensor([0.0, 0.69, 1.09])
    second = torch.tensor([6.21, 6.22, 6.23])

    with override_forward_context(context):
        layer(positions, hidden_states, first, None)
        compiled = torch.compile(layer, backend="inductor", fullgraph=True)
        compiled(positions, hidden_states, first, None)
        compiled(positions, hidden_states, second, None)

    assert len(observed) == 3
    torch.testing.assert_close(observed[0], first)
    torch.testing.assert_close(observed[1], first)
    # The one that matters: a different set must not read back the first.
    torch.testing.assert_close(observed[2], second)


@pytest.mark.parametrize(
    "dcp,non_causal,tp,cache_dtype,enabled",
    [
        (1, False, 4, torch.float8_e4m3fn, True),
        (2, False, 4, torch.float8_e4m3fn, False),
        (1, True, 4, torch.float8_e4m3fn, False),
        (1, False, 1, torch.float8_e4m3fn, False),
        (1, False, 4, torch.int8, False),
    ],
)
def test_qsfa_hook_registration(monkeypatch, dcp, non_causal, tp, cache_dtype, enabled):
    impl = SimpleNamespace(enable_sparse_sfa_c8=True, c8_cache_dtype=cache_dtype, prefill_sfa_hook=None)
    monkeypatch.setattr(ml4, "get_tensor_model_parallel_world_size", lambda: tp)
    for name in ("ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.setattr(ml4, name, Mock(return_value=torch.nn.Identity()))
    monkeypatch.setattr(
        ml4, "AscendMultiHeadLatentAttention", Mock(return_value=SimpleNamespace(mla_attn=SimpleNamespace(impl=impl)))
    )
    vllm_config = SimpleNamespace(
        quant_config=None,
        cache_config=None,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    config = SimpleNamespace(
        num_attention_heads=64,
        q_lora_rank=None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        hidden_size=8192,
        index_topk=2048,
    )
    spec = SimpleNamespace(
        use_sparse=True, use_rope=True, shares_kv=True, kv_source_layer=0, has_indexer=False, layer_idx=1
    )
    ml4.AscendMistralMLAAttention(
        vllm_config,
        config,
        spec,
        "layers.1.self_attn",
        None,
        None,
        (torch.empty(0), torch.empty(0)),
        non_causal=non_causal,
    )
    assert impl.prefill_sfa_hook is (ml4.token_parallel_prefill if enabled else None)


@pytest.mark.parametrize("tp,threshold", [(2, 4096), (4, 2048), (8, 2048)])
def test_qsfa_prefill_threshold(tp, threshold):
    from vllm_ascend.models.mistral_large4 import qsfa

    eligible = qsfa._use_token_parallel_qsfa
    heads = 64 // tp
    assert eligible(threshold, heads, tp)
    assert eligible(8192, heads, tp)
    assert not eligible(threshold - tp, heads, tp)
    assert not eligible(threshold + 1, heads, tp)
    assert not eligible(8192 + tp, heads, tp)


@pytest.mark.parametrize(
    "batch,rank", [(batch, rank) for batch in ("prefill", "mixed", "pcp") for rank in range(4 if batch == "pcp" else 2)]
)
def test_qsfa_prefill_preserves_prefix_and_head_order(monkeypatch, rank, batch):
    from vllm_ascend.models.mistral_large4 import qsfa

    pcp = batch == "pcp"
    tp = 4 if pcp else 2
    rows = 8 // tp
    override = torch.tensor([[11, 12], [21, 22]]) if pcp else None
    mixed = batch == "mixed"
    query_ends, kv_ends, max_query_len = {
        "prefill": ([8], [136], 8),
        "pcp": ([4, 8], [132, 256], 4),
        "mixed": ([1, 8], [129, 135], 7),  # One decode and one prefill share a 128-token prefix.
    }[batch]
    group = SimpleNamespace(world_size=tp, rank_in_group=rank, device_group=object())
    monkeypatch.setattr(qsfa, "get_tp_group", lambda: group)
    monkeypatch.setattr(qsfa, "_use_token_parallel_qsfa", lambda *_: True)
    queries = torch.randn(tp, 8, 2, 576, dtype=torch.bfloat16)
    indices = torch.arange(8).view(8, 1, 1).expand(8, 1, 2048)
    local = slice(rank * rows, (rank + 1) * rows)
    expected = queries[:, local].transpose(0, 1).reshape(rows, tp * 2, 576)
    exchanges = iter([(queries[rank], queries[:, local]), (queries[:, local, :, :512], queries[rank, :, :, :512])])

    def exchange(out, x, group):
        sent, received = next(exchanges)
        assert torch.equal(x.reshape_as(sent), sent)
        out.copy_(received.reshape_as(out))

    def attention(impl, query, rope, cache, sparse, meta, q_len, kv_len, **kwargs):
        assert torch.equal(query, expected)
        assert rope is None
        assert torch.equal(sparse, indices[local])
        if mixed:
            assert q_len.tolist() == [[1, 4], [0, 4]][rank]
            assert kv_len.tolist() == [[129, 131], [129, 135]][rank]
            assert kwargs["block_table"] is None
        elif pcp:
            assert q_len.item() == rows
            assert kv_len.item() == [130, 132, 254, 256][rank]
            assert kwargs["block_table"].tolist() == [[[11, 12]], [[21, 22]]][rank // 2]
        else:
            assert q_len.item() == rows
            assert kv_len.item() == 128 + local.stop
        return expected[..., :512].contiguous()

    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    monkeypatch.setattr(qsfa, "DeviceOperator", SimpleNamespace(execute_sparse_flash_attention_process=attention))
    meta = SimpleNamespace(
        pcp_partitioned=pcp,
        num_prefills=2 if pcp else 1,
        num_decode_tokens=1 if mixed else 0,
        num_actual_tokens=8,
        max_query_len=max_query_len,
        block_table=torch.tensor([[0, 1], [0, 2]]) if mixed else torch.arange(4).view(2, 2),
    )
    args = (
        None,
        *queries[rank].split([512, 64], dim=-1),
        (torch.empty(1, 128, 1, 656, dtype=torch.float8_e4m3fn),),
        indices,
        meta,
        torch.tensor(query_ends),
        torch.tensor(kv_ends),
    )
    result = qsfa.token_parallel_prefill(*args, block_table=override)
    assert torch.equal(result, queries[rank, :, :, :512])
    if not mixed:
        meta.num_decode_tokens = 1
        assert qsfa.token_parallel_prefill(*args) is None
        meta.num_decode_tokens = 0
    meta.num_actual_tokens = 7
    assert qsfa.token_parallel_prefill(*args) is None


@pytest.mark.parametrize("ends", [[4, 12, 8192], [4, 8, 28, 8192], [1024, 2048, 3072, 8192], [333, 5637, 8192]])
def test_qsfa_local_lengths(ends):
    from vllm_ascend.models.mistral_large4.qsfa import _local_lengths

    starts = [0, *ends[:-1]]
    prefixes = [128 * i for i in range(len(ends))]
    kv = [prefix + end - start for prefix, start, end in zip(prefixes, starts, ends)]
    for offset in range(0, 8192, 1024):
        q_local, kv_local = _local_lengths(torch.tensor(ends), torch.tensor(kv), offset, 1024)
        cumulative = 0
        for i, (start, end) in enumerate(zip(starts, ends)):
            cumulative += max(0, min(offset + 1024, end) - max(offset, start))
            assert q_local[i].item() == cumulative
            assert kv_local[i].item() == prefixes[i] + max(0, min(end, offset + 1024) - start)
        assert cumulative == 1024


@pytest.mark.parametrize("tp,pcp,rank", [(8, 1, 0), (8, 1, 7), (2, 1, 1), (4, 2, 1), (4, 2, 2), (2, 4, 0), (1, 8, 0)])
def test_mistral_qli_prefill_partition_preserves_absolute_causal_position(monkeypatch, tp, pcp, rank):
    """Check causal KV lengths and TopK row order across TP ranks, and fallback for unsupported layouts."""
    from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata, QLIMetadata
    from vllm_ascend.models.mistral_large4 import qli

    config = qli.QLIMetadataConfig(num_heads_q=32, head_dim=128, quant_mode=1, topk=2048)
    rows = 8192 // tp
    num_segments = 2 if pcp > 1 else 1
    ends = [0, 8192] if pcp == 1 else [0, 4096, 8192]
    full_lengths = torch.tensor([16384] if pcp == 1 else [16384, 32768], dtype=torch.int32)
    full_qli = QLIMetadata(config, torch.tensor(ends, dtype=torch.int32), full_lengths, torch.empty(0))
    metadata = AscendSFAIndexerMetadata(
        8192,
        torch.empty(0),
        full_lengths,
        full_qli.query_start_loc[1:],
        torch.arange(num_segments).view(num_segments, 1),
        torch.empty(0),
        torch.empty(0),
    )
    metadata.qli_inputs = full_qli
    metadata.pcp_partitioned = pcp > 1
    monkeypatch.setattr(qli.AscendSFAIndexerMetadataBuilder, "_build", lambda *_: metadata)
    group = SimpleNamespace(world_size=tp, rank_in_group=rank, device_group=object())
    get_tp_group = Mock(return_value=group)
    monkeypatch.setattr(qli, "get_tp_group", get_tp_group)
    monkeypatch.setattr(qli.DeviceOperator, "get_indexer_metadata_op", lambda: (lambda **_: torch.empty(0)))
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, decode_context_parallel_size=1, prefill_context_parallel_size=pcp
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=qli.CUDAGraphMode.FULL_DECODE_ONLY),
    )
    monkeypatch.setattr(
        qli.AscendSFAIndexerMetadataBuilder,
        "__init__",
        lambda self, *_: setattr(self, "_qli_metadata_buffers", SimpleNamespace(config=config)),
    )
    builder = qli.MistralQLIMetadataBuilder(None, [], vllm_config, torch.device("cpu"))
    common = SimpleNamespace(
        num_reqs=num_segments,
        num_actual_tokens=8192,
        num_input_tokens=8192,
        query_start_loc_cpu=torch.tensor(ends),
        pcp_context=SimpleNamespace(global_batch=SimpleNamespace(num_reqs=1)) if pcp > 1 else None,
    )
    assert builder._build(common, None, False, False) is metadata
    if pcp in (4, 8):
        assert metadata.topk_selector is None
        get_tp_group.assert_not_called()
        return

    assert metadata.topk_selector is not None
    ranks_per_segment = tp // num_segments
    segment, offset = divmod(rank, ranks_per_segment)

    def native(query, scales, shape, weights, cache, k_slot, scale_slot, local, q_len, k_len, *flags, topk):
        assert query.shape == shape == (rows, 32, 128)
        assert scales.shape == (rows, 32)
        torch.testing.assert_close(scales[:, 0], weights[:, 0])
        assert q_len.tolist() == [rows]
        assert k_len.tolist() == [full_lengths[segment].item() - (ranks_per_segment - offset - 1) * rows]
        assert local.qli_inputs.seq_lens is k_len
        torch.testing.assert_close(local.block_table, metadata.block_table[segment : segment + 1])
        assert topk == 2048
        return weights[:, 0].to(torch.int32).reshape(-1, 1, 1)

    def gather(output, part, group):
        assert part.flatten().tolist() == list(range(rank * rows, (rank + 1) * rows))
        output.copy_(torch.arange(8192, dtype=torch.int32).view(-1, 1, 1))

    monkeypatch.setattr(qli.DeviceOperator, "indexer_select_post_process", native)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    indexer = SimpleNamespace(
        n_head=32,
        head_dim=128,
        k_cache=SimpleNamespace(kv_cache=()),
        enable_sparse_li_c8=True,
        enable_sparse_li_c4=False,
        use_torch_npu_lightning_indexer=False,
        topk_tokens=2048,
    )
    # Use global row IDs as scores so the mock TopK result reveals any reordering during gather.
    query = torch.empty((8192, 32, 128), dtype=torch.float8_e4m3fn)
    weights = torch.arange(8192, dtype=torch.float32).view(-1, 1).expand(-1, 32)
    query_scale = weights.contiguous().flatten()
    result = metadata.topk_selector(query, weights, indexer, metadata, query_scale)
    torch.testing.assert_close(result.flatten(), torch.arange(8192, dtype=torch.int32))

    metadata.topk_selector = None
    if pcp == 1:
        assert metadata.project_local_query is not None
        start = rank * rows
        local = weights[start : start + rows]

        def project(hidden, cos, sin, scores, positions):
            for tensor in (hidden, cos, sin, scores, positions):
                torch.testing.assert_close(tensor, local)
            return query[:rows], scores

        indexer.ssmax = True
        indexer._step_log_positions = lambda n: weights[:n]
        indexer._prepare_indexer_query = project
        indexer._quantize_li_tensor = lambda q: (q, torch.empty(rows * 32))
        q, scales, shape, scores = metadata.project_local_query(indexer, weights, weights, weights, weights)
        assert shape == (rows, 32, 128)
        torch.testing.assert_close(scores, local)
        # The middle request spans rank boundaries. Each rank must retain its cached prefix.
        common.num_reqs = 3
        common.query_start_loc_cpu = torch.tensor([0, 512, 7680, 8192])
        metadata.block_table = torch.arange(3).view(3, 1)
        metadata.qli_inputs = QLIMetadata(
            config, common.query_start_loc_cpu.int(), torch.tensor([612, 7368, 812], dtype=torch.int32), torch.empty(0)
        )
        builder._build(common, None, False, False)

        def check_batch(
            query, scales, shape, weights, cache, k_slot, scale_slot, local_meta, q_len, k_len, *flags, topk
        ):
            if rank == 0:
                assert q_len.tolist() == [512, rows]
                assert k_len.tolist() == [612, 200 + rows - 512]
                assert local_meta.block_table.flatten().tolist() == [0, 1]
            else:
                assert q_len.tolist() == [rows - 512, rows]
                assert k_len.tolist() == [7368, 812]
                assert local_meta.block_table.flatten().tolist() == [1, 2]
            return weights[:, 0].int().view(-1, 1, 1)

        monkeypatch.setattr(qli.DeviceOperator, "indexer_select_post_process", check_batch)
        metadata.topk_selector(q, scores, indexer, metadata, scales)
        metadata.topk_selector = None
    else:
        assert metadata.project_local_query is None
        common.num_reqs = num_segments + 1
        assert builder._build(common, None, False, False).topk_selector is None

    common.num_reqs = num_segments
    metadata.pcp_partitioned = not metadata.pcp_partitioned
    assert builder._build(common, None, False, False).topk_selector is None
    metadata.pcp_partitioned = not metadata.pcp_partitioned

    vllm_config.parallel_config.decode_context_parallel_size = 2
    disabled = qli.MistralQLIMetadataBuilder(None, [], vllm_config, torch.device("cpu"))
    assert disabled._build(common, None, False, False).topk_selector is None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the MRV2 GQA DSpark target/draft contract."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config.utils import hash_config_cached
from vllm.model_executor.model_loader.utils import get_model_cls
from vllm.model_executor.models import ModelRegistry
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dspark.speculator as dspark_module
from vllm_ascend.distributed.eplb.tensor_ops import make_allgather_mask
from vllm_ascend.models import register_model
from vllm_ascend.models.quarot_utils import process_weight
from vllm_ascend.models.qwen3_dspark import AscendQwen3DSparkForCausalLM
from vllm_ascend.worker.v2.spec_decode import lmhead_tp_utils
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import (
    AscendDSparkSpeculator,
)

_HIDDEN = 8


def _spec(vllm_config, draft_hf_config) -> AscendDSparkSpeculator:
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.vllm_config = vllm_config
    spec.context_kv_only = False
    spec.draft_model_config = SimpleNamespace(hf_config=draft_hf_config)
    vllm_config.speculative_config = SimpleNamespace(draft_model_config=spec.draft_model_config)
    return spec


def _target() -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(embed_tokens=object(), dspark_aux_capture_materialized=False),
        lm_head=object(),
    )


def _vllm_config(*, quarot: bool) -> SimpleNamespace:
    quant_config = None
    if quarot:
        quant_config = SimpleNamespace(
            quant_description={"optional": {"quarot": {"rotation_map": {"global_rotation": "rotation.safetensors"}}}}
        )
    return SimpleNamespace(
        quant_config=quant_config,
        model_config=SimpleNamespace(model="/target"),
    )


@pytest.mark.parametrize("architecture", ["Qwen3DSparkModel", "Qwen3OmniDSparkModel", "DSparkDraftModel"])
def test_registered_draft_class_declares_capabilities(architecture, monkeypatch):
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    register_model()
    config = SimpleNamespace(
        model=f"/test/{architecture}",
        convert_type="none",
        runner_type="generate",
        trust_remote_code=False,
        model_impl="vllm",
        hf_config=SimpleNamespace(architectures=[architecture]),
        registry=ModelRegistry,
        _get_transformers_backend_cls=lambda: "TransformersForCausalLM",
    )
    draft_cls = get_model_cls(config)
    assert not hasattr(draft_cls, "configure_target_aux_hidden_capture")
    if architecture != "DSparkDraftModel":
        assert draft_cls is AscendQwen3DSparkForCausalLM


def test_draft_without_hook_preserves_target_capture(monkeypatch):
    config = SimpleNamespace(architectures=["DSparkDraftModel"])
    target = _target()
    draft = object()

    def load(*args):
        return draft

    monkeypatch.setattr(DSparkSpeculator, "load_draft_model", load)
    assert _spec(_vllm_config(quarot=True), config).load_draft_model(target, set()) is draft
    assert target.model.dspark_aux_capture_materialized is False
    assert vars(config) == {"architectures": ["DSparkDraftModel"]}


@pytest.mark.parametrize(
    "case", ["affected", "other-draft", "a5", "w8a8", "mc2-off", "draft-off", "layer-off", "static", "kv-only", "list"]
)
def test_dspark_draft_migration_warning(monkeypatch, case):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.ops.fused_moe import mega_moe_context
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    from vllm_ascend.quantization.quant_type import QuantType

    arch = "DSparkDraftModel" if case == "other-draft" else "DeepseekV41DSparkModel"
    spec = _spec(_vllm_config(quarot=False), SimpleNamespace(architectures=[arch]))
    spec.context_kv_only = case == "kv-only"
    spec.vllm_config.speculative_config.draft_enable_eplb = case != "draft-off"
    profile = get_hardware_profile(AscendDeviceType.A5 if case == "a5" else AscendDeviceType.A3)
    config = SimpleNamespace(
        enable_fused_mc2=int(case != "mc2-off"),
        eplb_config=SimpleNamespace(mode="static" if case == "static" else "dynamic"),
    )
    routed = MagicMock(spec=AscendRoutedExperts)
    routed.quant_type = QuantType.W8A8 if case == "w8a8" else QuantType.W4A8
    target = SimpleNamespace(modules=lambda: [routed])
    weight = torch.empty(2, 16, 16, dtype=torch.bfloat16)
    experts = SimpleNamespace(w13_weight_list=list(weight)) if case == "list" else SimpleNamespace(w13_weight=weight)
    layer = SimpleNamespace(enable_eplb=case != "layer-off", experts=SimpleNamespace(routed_experts=experts))
    draft = SimpleNamespace(moe_mlp_layers=[layer])
    warnings: list[str] = []
    monkeypatch.setattr(DSparkSpeculator, "load_draft_model", lambda *_: draft)
    monkeypatch.setattr(mega_moe_context, "try_share_dspark_mega_moe_buffer", lambda *a, **kw: False)
    monkeypatch.setattr(dspark_module, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(dspark_module, "get_ascend_config", lambda: config)
    monkeypatch.setattr(dspark_module.logger, "warning_once", warnings.append)
    assert spec.load_draft_model(target, set()) is draft
    if case == "affected":
        assert len(warnings) == 1 and "enable_fused_mc2 to 0" in warnings[0]
        assert "https://github.com/vllm-project/vllm-ascend/pull/27565" in warnings[0]
        assert "keep enable_fused_mc2=1" in warnings[0]
        assert config.enable_fused_mc2 == 1
    else:
        assert not warnings


def test_dspark_allgather_ignores_dummy_queries_and_restores_real_rows(monkeypatch):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.pcp_manager = None
    spec.model_state = SimpleNamespace(force_draft=False)
    config = SimpleNamespace(compute_hash=lambda: "draft", compile_factors=lambda: {"identity": "draft"})
    spec.speculative_config = SimpleNamespace(draft_model_config=config)
    padding = torch.tensor([False, True, False, False, True, True])
    spec.input_buffers = SimpleNamespace(is_padding=padding.clone())
    layer = SimpleNamespace(eplb_state=SimpleNamespace(allgather_source_is_padding=None))
    state = SimpleNamespace(
        allgather_record_tensor=torch.tensor(-1),
        model_states={hash_config_cached(config): SimpleNamespace(model=SimpleNamespace(moe_layers=[layer]))},
        prepare_forward=MagicMock(),
    )
    spec.set_eplb_state(state)
    captured_mask = layer.eplb_state.allgather_source_is_padding

    def query_forward(self, *args, **kwargs):
        # Idle ranks can enter the same query graph with a positive token count.
        self._prepare_eplb_forward(query_tokens)
        mask = captured_mask if captured_mask is not None else self.input_buffers.is_padding
        return make_allgather_mask(6, torch.tensor(query_tokens), torch.tensor(True), is_padding=mask)

    monkeypatch.setattr(DSparkSpeculator, "propose", query_forward)
    for dummy, query_tokens, expected in (
        (False, 4, [True, False, True, True, False, False]),
        (True, 4, [False] * 6),
        (False, 2, [True, False, False, False, False, False]),
    ):
        valid = spec.propose(*([None] * 11), dummy_run=dummy)
        assert valid.tolist() == expected
        assert layer.eplb_state.allgather_source_is_padding is captured_mask
        assert torch.equal(spec.input_buffers.is_padding, padding)
        state.prepare_forward.assert_called_with(config, query_tokens)


def test_dspark_without_allgather_keeps_upstream_eplb():
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.speculative_config = SimpleNamespace(draft_model_config=object())
    state = SimpleNamespace(allgather_record_tensor=None, prepare_forward=MagicMock())
    spec.set_eplb_state(state)
    spec._prepare_eplb_forward(4)
    state.prepare_forward.assert_called_once_with(spec.speculative_config.draft_model_config, 4)


def test_process_weight_preserves_the_unrotated_projection():
    generator = torch.Generator().manual_seed(7)
    rotation, _ = torch.linalg.qr(torch.randn(_HIDDEN, _HIDDEN, dtype=torch.float64, generator=generator))
    inputs = torch.randn(3, 5, _HIDDEN, dtype=torch.float64, generator=generator)
    weight = torch.randn(_HIDDEN, 5 * _HIDDEN, dtype=torch.float64, generator=generator)

    expected = torch.nn.functional.linear(inputs.reshape(3, -1), weight)
    actual = torch.nn.functional.linear((inputs @ rotation).reshape(3, -1), process_weight(weight, rotation))

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-6)


@pytest.mark.parametrize(
    "num_rows,mode",
    [(rows, "tp") for rows in (0, 3, 8, 9)] + [(9, "disabled"), (3, "adaptive"), (3, "context-only")],
)
def test_dspark_lmhead_aligns_collective_rows_and_trims_logits(monkeypatch, num_rows, mode):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.context_kv_only = mode == "context-only"
    spec.max_num_reqs, spec.num_speculative_steps = 4, 2
    spec.use_local_argmax_reduction = False
    spec.enable_adaptive_verification = mode == "adaptive"
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    compute_logits = MagicMock(side_effect=lambda hidden: hidden @ weight)
    model = SimpleNamespace(compute_draft_logits=compute_logits)
    for module in (dspark_module, lmhead_tp_utils):
        monkeypatch.setattr(module, "lmhead_tp_enable", lambda: mode != "disabled")
    if mode == "adaptive":
        spec._lmhead_tp_validate_draft_sampling()
    spec._lmhead_tp_wrap_draft_logits(model)

    if mode in ("disabled", "context-only"):
        assert model.compute_draft_logits is compute_logits
    if spec.context_kv_only:
        return
    hidden = torch.arange(num_rows * 2, dtype=torch.float32).reshape(num_rows, 2)
    if mode != "disabled" and num_rows > 8:
        with pytest.raises(ValueError, match="exceed the group-agreed capacity"):
            model.compute_draft_logits(hidden)
        compute_logits.assert_not_called()
        return
    torch.testing.assert_close(model.compute_draft_logits(hidden), hidden @ weight)
    compute_logits.assert_called_once()
    padded = compute_logits.call_args.args[0]
    assert padded.shape == (num_rows if mode == "disabled" else 8, 2)
    torch.testing.assert_close(padded[:num_rows], hidden)
    assert torch.count_nonzero(padded[num_rows:]) == 0


def _context_speculator(monkeypatch, group_ids=(0, 1), layer_map=(1, 0)):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.model = SimpleNamespace(get_draft_kv_cache_layer_names=lambda: ("draft.0", "draft.1"))
    spec.draft_kv_cache_group_ids = group_ids
    spec._layer_group_idx = layer_map
    spec.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(block_size=size) for size in (64, 128)])
    spec.attn_architecture, spec.use_dcp = "MLA", False
    spec.device = torch.device("cpu")
    spec.speculative_config = object()
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(get_hidden_size=lambda: 4, max_model_len=16),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    return spec


@pytest.mark.parametrize("group_ids,layer_map,expected", [((0,), None, (0, 0)), ((0, 1), (1, 0), (1, 0))])
def test_dspark_context_layout_uses_loaded_layer_cache_groups(monkeypatch, group_ids, layer_map, expected):
    spec = _context_speculator(monkeypatch, group_ids, layer_map)
    groups, layers, sizes = spec.get_draft_context_group_layout()
    assert groups == group_ids
    assert layers == expected
    assert sizes == {group: (64, 128)[group] for group in group_ids}


@pytest.mark.parametrize(
    "group_ids,layer_map,empty_layers,message",
    [
        ((0, 1), None, False, "explicit cache-group map"),
        ((0,), (0,), False, "does not match"),
        ((), (), True, "requires loaded draft attention layers"),
        ((0,), None, True, "requires loaded draft attention layers"),
    ],
)
def test_dspark_context_layout_rejects_incomplete_cache_maps(monkeypatch, group_ids, layer_map, empty_layers, message):
    spec = _context_speculator(monkeypatch, group_ids, layer_map)
    if empty_layers:
        spec.model.get_draft_kv_cache_layer_names = lambda: ()
    with pytest.raises(ValueError, match=message):
        spec.get_draft_context_group_layout()


@pytest.mark.parametrize(
    "invalid",
    [None, "gqa", "dcp", "pcp", "aux_layers", "hidden_size", "prompt_length", "dtype", "shape"],
)
def test_dspark_local_context_validates_before_writing_kv(monkeypatch, invalid):
    spec = _context_speculator(monkeypatch)
    descriptor = SimpleNamespace(aux_layer_ids=(1, 3), hidden_size=4, prompt_tokens=8, feature_width=8)
    chunk = SimpleNamespace(descriptor=descriptor, num_tokens=2)
    features = torch.ones(2, 8, dtype=torch.bfloat16)
    monkeypatch.setattr(dspark_module, "get_eagle3_aux_layers_from_config", lambda _: [1, 3])
    monkeypatch.setattr(dspark_module, "set_current_vllm_config", lambda _: nullcontext())
    write_kv = MagicMock()
    monkeypatch.setattr(dspark_module, "initialize_draft_context_chunk", write_kv)
    if invalid == "gqa":
        spec.attn_architecture = "GQA"
    elif invalid == "dcp":
        spec.use_dcp = True
    elif invalid == "pcp":
        spec.vllm_config.parallel_config.prefill_context_parallel_size = 2
    elif invalid == "aux_layers":
        descriptor.aux_layer_ids = (3, 1)
    elif invalid == "hidden_size":
        descriptor.hidden_size = 8
    elif invalid == "prompt_length":
        descriptor.prompt_tokens = 17
    elif invalid == "dtype":
        features = features.float()
    elif invalid == "shape":
        features = features[:, :4]

    if invalid is not None:
        with pytest.raises(ValueError):
            spec.initialize_local_context(chunk, features, {0: [4], 1: [7]})
        write_kv.assert_not_called()
    else:
        spec.initialize_local_context(chunk, features, {0: [4], 1: [7]})
        args, kwargs = write_kv.call_args
        assert args[:2] == (spec.model, chunk)
        assert args[2] is features
        assert kwargs["draft_block_ids_by_group"] == {0: (4,), 1: (7,)}
        assert kwargs["layer_group_ids"] == (1, 0)
        assert kwargs["block_sizes_by_group"] == {0: 64, 1: 128}


@pytest.mark.parametrize("architecture,use_flashmla", [("MLA", True), ("GQA", False), (None, False)])
def test_non_dcp_draft_does_not_copy_lengths_to_host(architecture, use_flashmla):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.use_dcp = False
    spec.attn_architecture = architecture
    spec.use_flashmla = use_flashmla
    spec.input_buffers = MagicMock()
    spec.input_buffers.seq_lens.__getitem__.side_effect = AssertionError("unexpected host length access")
    lengths = spec._prepare_draft_dcp_metadata_inputs(2, 3)
    assert lengths is None


def test_non_dcp_fia_mla_copies_exact_lengths_and_zeros_padding():
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.use_dcp = False
    spec.use_flashmla = False
    spec.attn_architecture = "MLA"
    spec.input_buffers = SimpleNamespace(seq_lens=torch.tensor([11, 23, 99], dtype=torch.int32))
    lengths = spec._prepare_draft_dcp_metadata_inputs(2, 3)
    torch.testing.assert_close(lengths, torch.tensor([11, 23, 0], dtype=torch.int32))


@pytest.mark.parametrize("use_flashmla", [False, True])
def test_mla_dcp_draft_uses_exact_device_lengths(monkeypatch, use_flashmla):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.use_dcp = True
    spec.use_flashmla = use_flashmla
    spec.attn_architecture = "MLA"
    spec.target_input_buffers = SimpleNamespace(seq_lens_cpu=object())
    spec.input_buffers = SimpleNamespace(seq_lens=torch.tensor([11, 23, 99], dtype=torch.int32))
    monkeypatch.setattr(AscendDSparkSpeculator, "max_model_len", 1024, raising=False)
    lengths = spec._prepare_draft_dcp_metadata_inputs(2, 3)
    if use_flashmla:
        assert lengths is None
    else:
        torch.testing.assert_close(lengths, torch.tensor([11, 23, 0], dtype=torch.int32))

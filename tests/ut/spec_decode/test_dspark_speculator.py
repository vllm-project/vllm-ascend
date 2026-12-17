# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the MRV2 GQA DSpark target/draft contract."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.model_loader.utils import get_model_cls
from vllm.model_executor.models import ModelRegistry
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dspark.speculator as dspark_module
from vllm_ascend.models import register_model
from vllm_ascend.models.quarot_utils import process_weight
from vllm_ascend.models.qwen3_dspark import AscendQwen3DSparkForCausalLM
from vllm_ascend.worker.v2.spec_decode import lmhead_tp_utils
from vllm_ascend.worker.v2.spec_decode.dspark.aux_states import ProjectedDraftAuxStates
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import (
    AscendDSparkSpeculator,
)

_HIDDEN = 8


@pytest.mark.parametrize(
    ("projection_supported", "context_kv_only"),
    [(False, False), (True, True)],
    ids=["unsupported-projection", "context-kv-only"],
)
def test_pcp_aux_projection_preserves_staging_on_fallback(projection_supported, context_kv_only):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.context_kv_only = context_kv_only
    spec.model = SimpleNamespace(supports_pcp_local_aux_projection=projection_supported)
    staging = torch.empty(4, 6)
    spec._aux_staging = staging

    assert not spec.configure_pcp_aux_projection()
    assert not spec._pcp_aux_projection_enabled
    assert spec._aux_staging is staging


def test_pcp_aux_projection_graph_forward_reads_current_projected_states():
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.vllm_config = SimpleNamespace(quant_config=object())
    spec.context_kv_only = False
    spec.model = SimpleNamespace(
        supports_pcp_local_aux_projection=True,
        combine_hidden_states=MagicMock(side_effect=AssertionError("projected features must not be combined twice")),
    )
    spec.hidden_states = torch.full((4, 2), float("nan"))
    spec._aux_staging = torch.empty(4, 6)
    spec._num_rejected = None
    spec._num_graph_context_tokens = lambda _: 4
    spec.target_input_buffers = SimpleNamespace(query_start_loc=torch.tensor([0, 3]))
    spec.prepare_context_anchor = MagicMock()
    stored = []
    spec._precompute_context_kv = lambda start, end: stored.append(spec.hidden_states[start:end].clone())
    assert spec.configure_pcp_aux_projection()

    # Exercise the real graph-forward preparation twice with different inputs.
    # This checks the captured branch contract, not device graph capture itself.
    for value in (1.0, 2.0):
        context = torch.full((3, 2), value)
        spec._store_hidden_states(3, torch.empty_like(context), ProjectedDraftAuxStates(context), 4)
        spec._prepare_graph_forward(1, None)
        torch.testing.assert_close(stored[-1][:3], context)
        torch.testing.assert_close(stored[-1][3:], torch.zeros(1, 2))
    spec.model.combine_hidden_states.assert_not_called()
    assert spec.prepare_context_anchor.call_count == 2


def test_pcp_aux_projection_uses_draft_dtype(monkeypatch):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.vllm_config = SimpleNamespace()
    spec.context_kv_only = False
    spec.dtype = torch.bfloat16
    spec.hidden_states = torch.empty(4, 2, dtype=spec.dtype)
    spec._aux_staging = None

    def combine(states):
        assert states.dtype == spec.dtype
        return states[:, :2] + states[:, 2:]

    spec.model = SimpleNamespace(
        supports_pcp_local_aux_projection=True,
        model=SimpleNamespace(target_layer_ids=[0, 1]),
        combine_hidden_states=combine,
    )
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(dspark_module, "set_current_vllm_config", lambda _: nullcontext())
    assert spec.configure_pcp_aux_projection()
    raw = [torch.full((4, 2), value, dtype=torch.float32) for value in (1.25, 2.5)]

    projected = spec.project_pcp_aux_states(raw)
    expected = raw[0].to(spec.dtype) + raw[1].to(spec.dtype)
    torch.testing.assert_close(projected, expected)
    assert projected.is_contiguous()


def test_pcp_aux_projection_raw_singleton_uses_original_store():
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.context_kv_only = False
    spec.dtype = torch.float32
    spec.hidden_states = torch.full((4, 2), float("nan"))
    spec._aux_staging = None
    spec.model = SimpleNamespace(
        supports_pcp_local_aux_projection=True,
        combine_hidden_states=MagicMock(side_effect=lambda raw: raw * 2),
    )
    assert spec.configure_pcp_aux_projection()
    raw = torch.arange(6, dtype=spec.dtype).reshape(3, 2)

    # A plain singleton list is raw aux, not the projected-state carrier.
    spec._store_hidden_states(3, torch.empty_like(raw), [raw])
    torch.testing.assert_close(spec.hidden_states[:3], raw * 2)
    spec.model.combine_hidden_states.assert_called_once()


def _spec(vllm_config, draft_hf_config) -> AscendDSparkSpeculator:
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.vllm_config = vllm_config
    spec.context_kv_only = False
    spec.draft_model_config = SimpleNamespace(hf_config=draft_hf_config)
    vllm_config.speculative_config = SimpleNamespace(draft_model_config=spec.draft_model_config)
    return spec


def _target() -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(embed_tokens=object()),
        lm_head=object(),
        set_dspark_aux_capture_materialized=MagicMock(),
    )


def _gqa_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        model_type="qwen3",
        dspark_aux_hidden_state_format="materialized",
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
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )


def _draft():
    draft = AscendQwen3DSparkForCausalLM.__new__(AscendQwen3DSparkForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.config = _gqa_config()
    return draft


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
    if architecture == "DSparkDraftModel":
        assert not hasattr(draft_cls, "configure_target_aux_hidden_capture")
    else:
        assert draft_cls is AscendQwen3DSparkForCausalLM


def test_draft_without_hook_preserves_target_capture(monkeypatch):
    config = SimpleNamespace(architectures=["DSparkDraftModel"])
    target = _target()
    draft = object()

    def load(*args):
        return draft

    monkeypatch.setattr(DSparkSpeculator, "load_draft_model", load)
    assert _spec(_vllm_config(quarot=True), config).load_draft_model(target, set()) is draft
    target.set_dspark_aux_capture_materialized.assert_not_called()
    assert vars(config) == {"architectures": ["DSparkDraftModel"]}


def test_qwen3_class_selects_materialized_target_capture():
    target = _target()
    _draft().configure_target_aux_hidden_capture(target)
    target.set_dspark_aux_capture_materialized.assert_called_once_with(True)


def test_undeclared_format_uses_materialized_capture():
    target = _target()
    draft = _draft()
    del draft.config.dspark_aux_hidden_state_format
    draft.configure_target_aux_hidden_capture(target)
    target.set_dspark_aux_capture_materialized.assert_called_once_with(True)


def test_wrapped_target_capture():
    target = _target()
    _draft().configure_target_aux_hidden_capture(SimpleNamespace(get_language_model=lambda: target))
    target.set_dspark_aux_capture_materialized.assert_called_once_with(True)


@pytest.mark.parametrize("wrapped", [False, True])
def test_missing_target_setter_preserves_native_behavior(wrapped):
    target = SimpleNamespace()
    model = SimpleNamespace(get_language_model=lambda: target) if wrapped else target
    _draft().configure_target_aux_hidden_capture(model)
    assert vars(target) == {}


def test_configures_capture_after_loading_draft(monkeypatch):
    events = []
    target = _target()
    target.set_dspark_aux_capture_materialized = lambda enabled: events.append(("capture", enabled))
    draft = _draft()
    draft.post_process = MagicMock()
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.spec_decode.dspark.speculator.set_current_vllm_config", lambda _: nullcontext()
    )

    def _load(self, target_model, target_attn_layer_names):
        events.append(("load", None))
        return draft

    monkeypatch.setattr(DSparkSpeculator, "load_draft_model", _load)
    spec = _spec(_vllm_config(quarot=False), _gqa_config())

    assert spec.load_draft_model(target, set()) is draft
    assert events == [("load", None), ("capture", True)]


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
    spec.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=size)) for size in (64, 128)]
    )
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
    spec.dcp_manager = MagicMock()
    lengths = spec._prepare_draft_dcp_metadata_inputs(2, 3)
    if use_flashmla:
        assert lengths is None
    else:
        torch.testing.assert_close(lengths, torch.tensor([11, 23, 0], dtype=torch.int32))
    spec.dcp_manager.prepare_draft_dcp_metadata_inputs.assert_not_called()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import namedtuple
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm_ascend.ops  # noqa: F401  # Register ops before importing attention/device modules.
from vllm_ascend.attention import mla_v1
from vllm_ascend.attention import utils as flashmla
from vllm_ascend.attention.flashmla import prepare_flashmla_batch_req_state, split_flashmla_requests
from vllm_ascend.ops import mla as mla_ops


def _band_flashmla_api(*, win_left=-1, win_right=-1):
    return win_left, win_right


def _build_mla_wrapper(
    monkeypatch, config, *, heads=8, cache_config=None, quant_config=None, use_sparse=False, sliding_window=None
):
    args = {}

    def initialize_layer(layer, **kwargs):
        torch.nn.Module.__init__(layer)
        layer.impl = object()
        layer.layer_name = kwargs["prefix"]
        args.update(kwargs)

    monkeypatch.setattr(mla_ops, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(mla_ops, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mla_ops, "mark_fused_preprocess_weights", lambda _: None)
    monkeypatch.setattr(mla_v1.MLAAttention, "__init__", initialize_layer)
    wrapper = mla_ops.AscendMultiHeadLatentAttention(
        hidden_size=128,
        num_heads=heads,
        scale=1.0,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        q_lora_rank=None,
        kv_lora_rank=512,
        mla_modules=Mock(indexer=None, q_proj=None, is_sparse=use_sparse),
        cache_config=cache_config,
        quant_config=quant_config,
        prefix="model.layers.0",
        sliding_window=sliding_window,
        dflash_draft_window=sliding_window is not None,
    )
    assert isinstance(wrapper.mla_attn, mla_v1.AscendMLAAttention)
    assert args["prefix"] == args["layer_name"] == "model.layers.0.attn"
    assert args["layer_quant_config"] is quant_config
    return args


@pytest.mark.parametrize(
    "quantized,draft,heads,sliding_window,ops_available,flash",
    [
        (False, False, 8, None, True, True),
        (False, False, 48, None, True, False),
        (False, False, 8, None, False, False),
        (True, False, 8, None, True, False),
        (True, True, 8, None, True, True),
        (True, True, 8, None, False, False),
        (False, False, 8, 1024, True, True),
    ],
)
@pytest.mark.parametrize("dcp_size", [1, 2])
def test_wrapper_selects_backend_before_impl(
    monkeypatch, quantized, draft, heads, sliding_window, ops_available, flash, dcp_size
):
    from vllm_ascend.attention.context_parallel.mla_cp import (
        AscendFlashMlaDCPImpl,
        AscendMlaDCPImpl,
        AscendMlaDCPMetadataBuilder,
    )

    model_dtype = torch.bfloat16
    cache = SimpleNamespace(cache_dtype="fp8", kv_cache_dtype_skip_layers=["0"])
    draft_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="k3_dspark"))
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=model_dtype, runner_type="generate", hf_text_config=SimpleNamespace(num_hidden_layers=1)
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=dcp_size),
        speculative_config=SimpleNamespace(
            method="dspark" if sliding_window is None else "dflash", draft_model_config=draft_config
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=cache,
    )
    monkeypatch.setattr(mla_v1.backends, "model_tag", "dspark_head" if draft else "target")
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(mla_ops, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(mla_v1, "get_ascend_config", lambda: SimpleNamespace(enable_kv_nz=False))
    monkeypatch.setattr(mla_v1, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    ops = (_band_flashmla_api, _band_flashmla_api) if ops_available else None
    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: ops)
    monkeypatch.setattr(mla_v1, "get_quant_flashmla_ops", lambda: ops)
    monkeypatch.setattr(mla_v1, "is_dcp_enabled", lambda: dcp_size > 1)
    recipe = object()

    def layer_quantization(current_config, name, *, draft_quant_config=None):
        assert current_config.cache_config.cache_dtype == "fp8" and name == "model.layers.0.attn"
        assert draft_quant_config is (recipe if draft else None)
        return quantized

    def platform_backend(head_size, dtype, kv_cache_dtype, **kwargs):
        assert head_size == 576 and kv_cache_dtype == "auto" and kwargs["use_mla"]
        assert kwargs["has_sliding_window"] is (sliding_window is not None)
        return mla_v1.AscendMLABackend

    monkeypatch.setattr(mla_v1, "enable_fa_quant", layer_quantization)
    monkeypatch.setattr(mla_ops, "get_attn_backend", platform_backend)
    monkeypatch.setattr(mla_v1, "kv_cache_dtype_str_to_dtype", lambda *_: torch.float8_e4m3fn)

    def build_layer():
        return _build_mla_wrapper(
            monkeypatch, config, heads=heads, cache_config=cache, quant_config=recipe, sliding_window=sliding_window
        )

    if quantized and not flash:
        with pytest.raises(ValueError, match="Quantized MLA layers require QuantFlashMLA"):
            build_layer()
        return

    args = build_layer()
    flash = flash and (sliding_window is None or dcp_size == 1)
    backend = args["attn_backend"]
    assert backend is (mla_v1.AscendFlashMLABackend if flash else mla_v1.AscendMLABackend)
    assert issubclass(backend, mla_v1.AscendMLABackendBase)
    assert not issubclass(mla_v1.AscendFlashMLABackend, mla_v1.AscendMLABackend)
    assert backend.is_mla()
    assert mla_v1.AscendFlashMLABackend.full_cls_name() != mla_v1.AscendMLABackend.full_cls_name()
    assert issubclass(backend.get_builder_cls(), mla_v1.AscendFlashMLAMetadataBuilder) is flash
    assert issubclass(backend.get_builder_cls(), AscendMlaDCPMetadataBuilder) is (dcp_size > 1)
    if dcp_size == 1:
        assert backend.get_impl_cls() is (mla_v1.AscendFlashMLAImpl if flash else mla_v1.AscendMLAImpl)
    else:
        assert backend.get_impl_cls() is (AscendFlashMlaDCPImpl if flash else AscendMlaDCPImpl)
    assert issubclass(backend.get_impl_cls(), mla_v1.AscendFlashMLAImpl) is flash
    assert args["mla_quantization"] == mla_v1.MLAQuantization(
        quantized, torch.float8_e4m3fn if quantized else model_dtype, draft
    )


@pytest.mark.parametrize(
    "use_sparse,has_flashmla,platform_backend,window",
    [
        (True, True, None, None),
        (False, False, None, None),
        (False, False, None, 1024),
        (False, True, mla_v1.AscendFlashMLABackend, None),
    ],
)
def test_wrapper_only_specializes_default_dense_candidate(
    monkeypatch, use_sparse, has_flashmla, platform_backend, window
):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_hidden_layers=1)),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(
        mla_ops, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: has_flashmla)
    )
    selector = Mock(return_value=platform_backend)
    monkeypatch.setattr(mla_ops, "get_attn_backend", selector)
    args = _build_mla_wrapper(monkeypatch, config, use_sparse=use_sparse, sliding_window=window)
    assert selector.call_count == int(platform_backend is not None)
    assert args["attn_backend"] is platform_backend and args["use_sparse"] is use_sparse
    assert "mla_quantization" not in args


@pytest.mark.parametrize("mode", ["fia", "a3", "flash", "quant_flash"])
@pytest.mark.parametrize("dcp", [False, True])
def test_selected_builder_creates_decode_state(monkeypatch, mode, dcp):
    monkeypatch.setattr(mla_v1, "is_dcp_enabled", lambda: dcp)
    backend = mla_v1.AscendFlashMLABackend if mode in ("flash", "quant_flash") else mla_v1.AscendMLABackend
    cls = backend.get_builder_cls()
    builder = cls.__new__(cls)
    builder.use_a3_mla_sink = mode == "a3"
    builder.attn_mask_builder = Mock()
    builder.decode_threshold = 3
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2 if dcp else 1),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
    )
    impl = SimpleNamespace(use_quant_flashmla=mode == "quant_flash", num_heads=8, scale=1.0)
    state = Mock()
    adapter = Mock()
    monkeypatch.setattr(mla_v1, "FlashMLAMetadataBuilder", state)
    monkeypatch.setattr(mla_v1.QuantFlashMLAImpl, "load", adapter)
    result = builder._make_decode_state(impl, torch.device("cpu"))
    if mode == "fia":
        assert result is None
        state.assert_not_called()
    else:
        assert result is state.return_value
        mask = None if mode == "a3" else builder.attn_mask_builder.get_splitfuse_attn_mask.return_value
        state.assert_called_once_with(
            impl,
            torch.device("cpu"),
            16,
            mask,
            adapter=adapter.return_value if mode == "quant_flash" else None,
            max_query_len=3,
        )
    assert adapter.call_count == int(mode == "quant_flash")
    if mode == "quant_flash":
        assert adapter.call_args.args[0].return_softmax_lse is dcp


def test_flashmla_api_detection_distinguishes_absence_from_broken_import(monkeypatch):
    monkeypatch.setattr(flashmla, "_has_flashmla_module", lambda: True)

    def missing_package(_name):
        raise ModuleNotFoundError("No module named 'cann_ops_transformer'", name="cann_ops_transformer")

    monkeypatch.setattr(flashmla, "import_module", missing_package)
    assert flashmla.get_flashmla_ops() is None

    monkeypatch.setattr(flashmla, "import_module", lambda _name: SimpleNamespace(flash_mla=lambda: None))
    assert flashmla.get_flashmla_ops() is None

    def attention_op():
        return None

    def metadata_op():
        return None

    monkeypatch.setattr(
        flashmla,
        "import_module",
        lambda _name: SimpleNamespace(
            flash_mla=attention_op,
            flash_mla_metadata=metadata_op,
        ),
    )
    assert flashmla.get_flashmla_ops() == (attention_op, metadata_op)

    def broken_dependency(_name):
        raise ModuleNotFoundError("No module named 'installed_package_dependency'", name="installed_package_dependency")

    monkeypatch.setattr(flashmla, "import_module", broken_dependency)
    with pytest.raises(ModuleNotFoundError, match="installed_package_dependency"):
        flashmla.get_flashmla_ops()


def test_flashmla_module_precheck_skips_absent_cann_import(monkeypatch):
    flashmla._has_flashmla_module.cache_clear()
    monkeypatch.setattr(flashmla, "find_spec", lambda _name: None)
    monkeypatch.setattr(flashmla, "import_module", lambda _name: pytest.fail("absent package must not be imported"))
    try:
        assert flashmla.get_flashmla_ops() is None
    finally:
        flashmla._has_flashmla_module.cache_clear()


@pytest.mark.parametrize("num_heads", (16, 32))
def test_flashmla_selection_requires_operator_and_supported_mla_config(monkeypatch, num_heads):
    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v3")),
    )
    config.parallel_config.prefill_context_parallel_size = 1
    ascend_config = SimpleNamespace(enable_kv_nz=False)
    monkeypatch.setattr(mla_v1, "get_ascend_config", lambda: ascend_config)
    layer = dict(
        config=config,
        dflash_draft_window=False,
        num_heads=num_heads,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quantization=mla_v1.MLAQuantization(False, torch.bfloat16, False),
        sliding_window=None,
    )
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _config: True)
    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: (lambda: None, lambda: None))
    monkeypatch.setattr(mla_v1, "get_pcp_group", lambda: SimpleNamespace(world_size=1))

    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer)

    monkeypatch.setattr(mla_v1, "enable_sfa", lambda _config: True)
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    config.speculative_config = SimpleNamespace(method="dspark")
    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    layer["sliding_window"] = 2048
    config.parallel_config.decode_context_parallel_size = 8
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    config.parallel_config.decode_context_parallel_size = 1
    layer["sliding_window"] = None
    config.speculative_config = None
    monkeypatch.setattr(mla_v1, "enable_sfa", lambda _config: False)

    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: None)
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)

    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: (lambda: None, lambda: None))
    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer)

    config.parallel_config.prefill_context_parallel_size = 2
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    config.parallel_config.prefill_context_parallel_size = 1
    layer["quantization"] = mla_v1.MLAQuantization(False, torch.float8_e4m3fn, True)
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    layer["quantization"] = mla_v1.MLAQuantization(False, torch.bfloat16, False)
    layer["num_heads"] = 48
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)

    layer["num_heads"] = 8
    config.parallel_config.decode_context_parallel_size = 2
    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer)

    config.parallel_config.decode_context_parallel_size = 8
    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    layer["num_heads"] = 12
    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    config.parallel_config.decode_context_parallel_size = 4
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)


@pytest.mark.parametrize("model_type,heads", [("kimi_linear", 8), ("kimi_k3", 8), ("kimi_k31", 96)])
def test_quant_flashmla_selection_requires_k3_dspark_draft(monkeypatch, model_type, heads):
    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        model_config=SimpleNamespace(
            runner_type="generate", dtype=torch.bfloat16, hf_config=SimpleNamespace(model_type=model_type)
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
    )
    ascend_config = SimpleNamespace(enable_kv_nz=False)
    monkeypatch.setattr(mla_v1, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(mla_v1, "get_quant_flashmla_ops", lambda: (object(), object()))
    monkeypatch.setattr(mla_v1, "enable_fa_quant", lambda *args, **kwargs: True)
    monkeypatch.setattr(mla_v1, "kv_cache_dtype_str_to_dtype", lambda *_: torch.float8_e4m3fn)

    def supports_layer():
        return mla_v1.AscendFlashMLABackend.supports_layer(
            config,
            num_heads=heads,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            sliding_window=None,
            dflash_draft_window=False,
            quantization=mla_v1.resolve_mla_quantization(config, "model.layers.0.attn", None),
        )

    assert not supports_layer()
    config.model_config.runner_type = "draft"
    config.speculative_config = SimpleNamespace(method="dspark", draft_model_config=None)
    assert not supports_layer()
    config.speculative_config.draft_model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="k3_dspark"))
    assert supports_layer()
    config.parallel_config.prefill_context_parallel_size = 2
    assert not supports_layer()
    config.parallel_config.prefill_context_parallel_size = 1
    ascend_config.enable_kv_nz = True
    assert not supports_layer()
    ascend_config.enable_kv_nz = False
    config.parallel_config.decode_context_parallel_size = 2
    # The full DCP head count is 16 for the 8-head layer and 192 for the 96-head layer.
    assert supports_layer() is (heads == 8)
    config.parallel_config.decode_context_parallel_size = 1
    monkeypatch.setattr(mla_v1, "get_quant_flashmla_ops", lambda: None)
    assert not supports_layer()


@pytest.mark.parametrize("dcp_size", [1, 8])
@pytest.mark.parametrize("pcp_size", [1, 8])
@pytest.mark.parametrize(
    "model_type, expected_flashmla",
    [
        ("kimi_k31", True),
        ("glm4_moe", True),
        ("glm4_moe_lite", True),
        ("deepseek_v3", True),
        ("kimi_k3", True),
        ("kimi_linear", True),
    ],
)
def test_flashmla_dspark_target_model_gate(monkeypatch, dcp_size, pcp_size, model_type, expected_flashmla):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type),
            hf_text_config=SimpleNamespace(model_type="kimi_linear", index_topk=2048),
        ),
    )
    config.parallel_config.prefill_context_parallel_size = 1
    ascend_config = SimpleNamespace(enable_kv_nz=False)
    monkeypatch.setattr(mla_v1, "get_ascend_config", lambda: ascend_config)
    layer = dict(
        config=config,
        dflash_draft_window=False,
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quantization=mla_v1.MLAQuantization(False, torch.bfloat16, False),
        sliding_window=None,
    )
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: (object(), object()))
    monkeypatch.setattr(mla_v1, "get_pcp_group", lambda: SimpleNamespace(world_size=pcp_size))
    if model_type == "kimi_k31":
        # K3.1 has 96 global Q heads: TP8 yields 12 local heads, and
        # DCP8 consumes all 96 for history attention.
        layer["num_heads"] = 96 if pcp_size > 1 else 12
    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer) is expected_flashmla
    if pcp_size > 1:
        config.parallel_config.prefill_context_parallel_size = pcp_size
        monkeypatch.setattr(mla_v1.backends, "model_tag", "backbone")
        assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)
        # Replicated drafts keep the physical PCP group but do not shard their queries.
        monkeypatch.setattr(mla_v1.backends, "model_tag", "dspark_head")
        assert mla_v1.AscendFlashMLABackend.supports_layer(**layer) is expected_flashmla
    config.speculative_config.method = "eagle"
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)


def test_flashmla_window_requires_unsharded_kv_and_band_ops(monkeypatch):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="kimi_k31"),
            hf_text_config=SimpleNamespace(model_type="kimi_linear"),
        ),
    )
    config.parallel_config.prefill_context_parallel_size = 1
    ascend_config = SimpleNamespace(enable_kv_nz=False)
    monkeypatch.setattr(mla_v1, "get_ascend_config", lambda: ascend_config)
    layer = dict(
        config=config,
        dflash_draft_window=False,
        num_heads=12,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quantization=mla_v1.MLAQuantization(False, torch.bfloat16, False),
        sliding_window=None,
    )
    ops = (_band_flashmla_api, _band_flashmla_api)
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: ops)

    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    layer["sliding_window"] = 1024
    assert mla_v1.AscendFlashMLABackend.supports_layer(**(layer | {"dflash_draft_window": True}))
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)  # A target layer cannot use the draft lengths.
    config.speculative_config.method = "dspark"
    assert mla_v1.AscendFlashMLABackend.supports_layer(**layer)
    ops = (_band_flashmla_api, lambda: None)
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**layer)

    config.speculative_config.method = "dflash"
    ops = None
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**(layer | {"dflash_draft_window": True}))
    ops = (_band_flashmla_api, _band_flashmla_api)
    config.parallel_config.decode_context_parallel_size = 8
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**(layer | {"dflash_draft_window": True}))
    config.parallel_config.decode_context_parallel_size = 1
    config.parallel_config.prefill_context_parallel_size = 2
    assert not mla_v1.AscendFlashMLABackend.supports_layer(**(layer | {"dflash_draft_window": True}))


@pytest.mark.parametrize("prefilling", [[True, False, True], [False, False, False]])
@pytest.mark.parametrize("graph_eligible", [None, True, False])
@pytest.mark.parametrize("override", [False, True])
def test_request_order_preserves_fields_and_real_prefill_graph_gate(prefilling, graph_eligible, override):
    fields = [
        "req_ids",
        "num_scheduled_tokens",
        "idx_mapping_np",
        "prefill_len_np",
        "num_computed_prefill_tokens_np",
        "is_prefilling_np",
        "has_prefill",
        "num_tokens",
    ]
    values = [
        ["a", "b", "c"],
        np.array([1, 1, 1]),
        np.array([10, 20, 30]),
        np.array([100, 200, 300]),
        np.array([11, 22, 33]),
        np.array(prefilling),
        any(prefilling),
        3,
    ]
    if graph_eligible is not None:
        fields += ["num_draft_tokens_np", "prefill_runs_as_decode_np", "max_seq_len_np", "decode_graph_eligible"]
        values += [
            np.array([0, 1, 0]),
            np.array(prefilling) & override,
            np.array([100, 200, 300]),
            graph_eligible,
        ]
    state = cast(Any, namedtuple("BatchReqState", fields))(*values)
    result, uniform = prepare_flashmla_batch_req_state(state, 1)
    has_prefill = state.has_prefill and not (override and graph_eligible is not None)
    order = [1, 0, 2] if has_prefill else [0, 1, 2]
    assert result.req_ids == [state.req_ids[index] for index in order]
    for field in state._fields:
        expected = getattr(state, field)
        actual = getattr(result, field)
        if isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected[order])
        elif field == "decode_graph_eligible":
            assert actual is (expected and not has_prefill)
        elif field != "req_ids":
            assert actual == expected
    assert uniform == (None if has_prefill or graph_eligible is False else 1)
    prefill_runs_as_decode = getattr(result, "prefill_runs_as_decode_np", None)
    common = SimpleNamespace(
        is_prefilling=torch.from_numpy(
            flashmla.apply_prefill_as_decode_mask(result.is_prefilling_np, prefill_runs_as_decode)
        ),
        query_start_loc_cpu=torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32),
        num_reqs=4,
        num_actual_tokens=3,
    )
    # Fresh prompts stay FIA prefill; explicit overrides use decode. Trailing
    # empty graph rows are ignored in either case.
    assert split_flashmla_requests(common) == ((1, 2, 1, 2) if has_prefill else (3, 0, 3, 0))


def test_request_split_rejects_decode_after_real_prefill():
    common = SimpleNamespace(
        is_prefilling=torch.tensor([True, False]),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=2,
    )
    with pytest.raises(RuntimeError, match="decode requests before prefill"):
        split_flashmla_requests(common)


def test_request_split_requires_phase_for_each_active_row():
    common = SimpleNamespace(
        is_prefilling=torch.tensor([False]),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=2,
    )
    with pytest.raises(RuntimeError, match="is_prefilling does not cover the active request batch"):
        split_flashmla_requests(common)

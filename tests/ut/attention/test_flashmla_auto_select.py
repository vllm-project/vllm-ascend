# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import namedtuple
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import ParallelConfig
from vllm.model_executor.offloader.base import NoopOffloader
from vllm.v1.worker.workspace import WorkspaceManager

import vllm_ascend.ops  # noqa: F401  # Register ops before importing attention/device modules.
from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.attention import mla_v1
from vllm_ascend.attention import utils as flashmla
from vllm_ascend.attention.flashmla import FlashMLAConfig, prepare_flashmla_batch_req_state, split_flashmla_requests
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLAImpl
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.quantization.methods import AscendW8A8LinearMethod


def _selector_impl(**attrs):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.sliding_window = None
    vars(impl).update(attrs)
    return impl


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


@pytest.fixture
def flashmla_impl(monkeypatch):
    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v3")),
    )
    impl = _selector_impl(
        vllm_config=config,
        num_heads=8,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        fa_quant_layer=False,
        dtype=torch.bfloat16,
        use_pcp=False,
        sliding_window=None,
    )
    monkeypatch.setattr(
        mla_v1,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda capability: capability is HardwareCapability.MLA_FLASH),
    )
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _config: True)
    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: (lambda: None, lambda: None))
    monkeypatch.setattr(mla_v1, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    return impl


def test_flashmla_selection_requires_operator_and_supported_mla_config(monkeypatch, flashmla_impl):
    impl = flashmla_impl
    config = impl.vllm_config
    assert AscendMLAImpl._can_use_flashmla(impl)

    monkeypatch.setattr(mla_v1, "enable_sfa", lambda _config: True)
    assert not AscendMLAImpl._can_use_flashmla(impl)
    config.speculative_config = SimpleNamespace(method="dspark")
    assert AscendMLAImpl._can_use_flashmla(impl)
    impl.sliding_window = 2048
    config.parallel_config.decode_context_parallel_size = 8
    assert not AscendMLAImpl._can_use_flashmla(impl)
    config.parallel_config.decode_context_parallel_size = 1
    impl.sliding_window = None
    config.speculative_config = None
    monkeypatch.setattr(mla_v1, "enable_sfa", lambda _config: False)

    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: None)
    assert not AscendMLAImpl._can_use_flashmla(impl)

    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: (lambda: None, lambda: None))
    assert AscendMLAImpl._can_use_flashmla(impl)

    config.use_v2_model_runner = True
    impl.num_heads = 16
    assert AscendMLAImpl._can_use_flashmla(impl)
    impl.use_pcp = True
    assert not AscendMLAImpl._can_use_flashmla(impl)


@pytest.mark.parametrize(
    "num_heads,dcp_size,expected",
    [
        (1, 1, True),
        (6, 4, True),
        (8, 2, True),
        (8, 8, True),
        (12, 4, True),
        (12, 8, True),
        (16, 8, True),
        (24, 4, True),
        (32, 1, True),
        (48, 1, True),
        (128, 1, True),
        (24, 8, False),  # Only the gathered history query exceeds 128 heads.
        (129, 1, False),
    ],
)
def test_flashmla_selection_checks_local_and_gathered_q_heads(flashmla_impl, num_heads, dcp_size, expected):
    flashmla_impl.num_heads = num_heads
    flashmla_impl.vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    assert flashmla_impl._can_use_flashmla() is expected


@pytest.mark.parametrize("num_heads", [0, 129])
def test_flashmla_config_rejects_out_of_range_q_heads(num_heads):
    with pytest.raises(ValueError, match="Q heads"):
        FlashMLAConfig(num_heads, 0.125)


@pytest.mark.parametrize(
    "case, expect_flashmla, expect_pcp_writer",
    [
        ("target", True, True),
        ("wide", True, True),
        ("static_w8a8", True, True),
        ("a3", False, True),
        ("mrope", False, True),
        ("kvpp", False, True),
        ("heads_24", True, True),
        ("unsupported_heads", False, False),
        ("no_ops", False, True),
        ("draft_spec", False, True),
        ("noncausal", False, True),
        ("draft", False, False),
        ("draft_tag", False, False),
        ("pcp_dcp", False, False),
        ("unsharded", False, False),
        ("dcp_only", False, False),
        ("q_rank", False, False),
        ("nope_dim", False, False),
        ("fp16_kv", False, False),
        ("no_writer", False, False),
        ("invalid_input_size", False, False),
        ("connector", False, False),
        ("indexer", False, False),
    ],
)
def test_pcp_flashmla_post_load_selection(monkeypatch, case, expect_flashmla, expect_pcp_writer):
    pcp, dcp = {"pcp_dcp": (2, 2), "unsharded": (1, 1), "dcp_only": (1, 2)}.get(case, (2, 1))
    parallel = ParallelConfig(
        tensor_parallel_size=dcp, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
    )
    spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float16 if case == "fp16_kv" else torch.bfloat16,
        is_draft=case == "draft_spec",
        non_causal_multi_token_decode=case == "noncausal",
    )
    layer = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(layer)
    layer.indexer = object() if case == "indexer" else None
    layer.get_kv_cache_config = lambda _: SimpleNamespace(spec=spec)
    config = SimpleNamespace(
        additional_config={"enable_kvpp": case == "kvpp"},
        model_config=SimpleNamespace(uses_mrope=case == "mrope"),
        parallel_config=parallel,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(static_forward_context={"layer": layer}, cudagraph_capture_sizes=[]),
        kv_transfer_config=object() if case == "connector" else None,
    )
    manager = WorkspaceManager(torch.device("cpu"))
    kvpp = KVPPConfig.from_vllm_config(config)
    profile = SimpleNamespace(supports=lambda cap: case != "a3" and cap is HardwareCapability.MLA_FLASH)
    monkeypatch.setattr(mla_v1, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(mla_v1, "get_offloader", NoopOffloader)
    monkeypatch.setattr(mla_v1, "get_ascend_config", lambda: SimpleNamespace(kvpp_config=kvpp))
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: None if case == "no_ops" else (object(), object()))
    monkeypatch.setattr(mla_v1.backends, "model_tag", "dspark_head" if case == "draft_tag" else "backbone")
    if case == "no_writer":
        monkeypatch.delattr(mla_v1.torch_npu, "npu_mla_prolog_v3", raising=False)

    use_pcp = mla_v1.is_pcp_enabled(config)
    method = SimpleNamespace(quant_method=object.__new__(AscendW8A8LinearMethod)) if case == "static_w8a8" else None
    impl = layer.impl = _selector_impl(
        vllm_config=config,
        layer_name="layer",
        _model_tag=mla_v1.backends.model_tag,
        is_draft_model=case == "draft",
        use_pcp=use_pcp,
        use_dcp=dcp > 1,
        is_pcp_decode_sharded=use_pcp and parallel.pcp_shard_decode_requests,
        use_flashmla=False,
        use_pcp_flashmla=False,
        num_heads={"heads_24": 24, "unsupported_heads": 129}.get(case, 8),
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        q_lora_rank={"q_rank": 1024, "wide": 2048}.get(case, 1536),
        qk_nope_head_dim={"nope_dim": 64, "wide": 192}.get(case, 128),
        use_mla_rope=True,
        dtype=torch.bfloat16,
        fa_quant_layer=False,
        q_a_layernorm=object(),
        kv_a_layernorm=object(),
        fused_qkv_a_proj=SimpleNamespace(input_size=123 if case == "invalid_input_size" else 7168, quant_method=method),
        q_proj=SimpleNamespace(quant_method=method),
        W_UV=torch.empty(0),
        _prepare_prolog_v3_weights=Mock(),
        _pcp_decode_workspace=None,
    )
    impl._prepare_prolog_v3_weights_after_loading()
    assert impl.use_pcp_flashmla is expect_flashmla
    if expect_pcp_writer:
        # FIA can still consume the PCP writer when only the FlashMLA reader is unsupported.
        impl._prepare_prolog_v3_weights.assert_called_once()
        assert impl._pcp_decode_workspace[2].tolist() == list(range(8))
    else:
        assert impl._pcp_decode_workspace is None
        if use_pcp:
            impl._prepare_prolog_v3_weights.assert_not_called()


def test_quant_flashmla_selection_is_k3_dspark_c8(monkeypatch):
    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=SimpleNamespace(model_type="kimi_linear")),
    )
    impl = _selector_impl(
        vllm_config=config,
        _is_k3_dspark_draft=False,
        support_fp8_attention=True,
        num_heads=8,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        fa_quant_layer=True,
        dtype=torch.float8_e4m3fn,
        use_pcp=False,
    )
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(mla_v1, "get_quant_flashmla_ops", lambda: (object(), object()))

    assert not AscendMLAImpl._can_use_quant_flashmla(impl)
    config.model_config.hf_config.model_type = "kimi_k3"
    assert not AscendMLAImpl._can_use_quant_flashmla(impl)

    config.speculative_config = SimpleNamespace(method="dspark")
    impl._is_k3_dspark_draft = True
    assert AscendMLAImpl._can_use_quant_flashmla(impl)
    impl.num_heads = 7
    assert not AscendMLAImpl._can_use_quant_flashmla(impl)
    impl.num_heads = 8
    impl.use_pcp = True
    assert not AscendMLAImpl._can_use_quant_flashmla(impl)
    impl.use_pcp = False
    impl.fa_quant_layer = False
    assert not AscendMLAImpl._can_use_quant_flashmla(impl)
    impl.fa_quant_layer = True
    config.parallel_config.decode_context_parallel_size = 2
    assert AscendMLAImpl._can_use_quant_flashmla(impl)
    impl.num_heads = 96
    assert not AscendMLAImpl._can_use_quant_flashmla(impl)
    impl.num_heads = 8
    config.parallel_config.decode_context_parallel_size = 1
    monkeypatch.setattr(mla_v1, "get_quant_flashmla_ops", lambda: None)
    assert not AscendMLAImpl._can_use_quant_flashmla(impl)


def test_quant_flashmla_selection_supports_k31_dspark_draft_c8(monkeypatch):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=SimpleNamespace(model_type="kimi_k31")),
    )
    impl = _selector_impl(
        vllm_config=config,
        _is_k3_dspark_draft=True,
        support_fp8_attention=True,
        num_heads=96,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        fa_quant_layer=True,
        dtype=torch.float8_e4m3fn,
        use_pcp=False,
    )
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(mla_v1, "get_quant_flashmla_ops", lambda: (object(), object()))
    assert AscendMLAImpl._can_use_quant_flashmla(impl)

    # K3.1 target SFA remains on its sparse attention path. Only a DSpark
    # draft is allowed to use the dense 576-wide QuantFlashMLA cache.
    impl._is_k3_dspark_draft = False
    assert not AscendMLAImpl._can_use_quant_flashmla(impl)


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
    impl = _selector_impl(
        vllm_config=config,
        num_heads=8,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        fa_quant_layer=False,
        dtype=torch.bfloat16,
        use_pcp=False,
        sliding_window=None,
    )
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(mla_v1, "get_flashmla_ops", lambda: (object(), object()))
    monkeypatch.setattr(mla_v1, "get_pcp_group", lambda: SimpleNamespace(world_size=pcp_size))
    if model_type == "kimi_k31":
        # K3.1 has 96 global Q heads: TP8 yields 12 local heads, and
        # DCP8 consumes all 96 for history attention.
        impl.num_heads = 96 if pcp_size > 1 else 12
    assert AscendMLAImpl._can_use_flashmla(impl) is expected_flashmla
    if model_type == "kimi_k31":
        monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False))
        assert not AscendMLAImpl._can_use_flashmla(impl)
        monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    config.speculative_config.method = "eagle"
    assert not AscendMLAImpl._can_use_flashmla(impl)


def _band_flashmla_api(*, win_left=-1, win_right=-1):
    return win_left, win_right


def test_flashmla_window_requires_a5_and_flashmla_ops(monkeypatch):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="kimi_k31"),
            hf_text_config=SimpleNamespace(model_type="kimi_linear"),
        ),
    )
    impl = _selector_impl(
        vllm_config=config,
        num_heads=12,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        fa_quant_layer=False,
        dtype=torch.bfloat16,
        use_pcp=False,
        sliding_window=None,
    )
    has_mla_flash = True
    ops_available = True
    monkeypatch.setattr(
        mla_v1,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(
            supports=lambda capability: has_mla_flash and capability is HardwareCapability.MLA_FLASH
        ),
    )
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(
        mla_v1, "get_flashmla_ops", lambda: (_band_flashmla_api, _band_flashmla_api) if ops_available else None
    )

    assert impl._can_use_flashmla()
    impl.sliding_window = 1024
    assert impl._can_use_flashmla(dflash_draft_window=True)
    assert not impl._can_use_flashmla()  # A target layer cannot use the draft lengths.
    has_mla_flash = False  # A3.
    assert not impl._can_use_flashmla(dflash_draft_window=True)
    has_mla_flash = True
    ops_available = False
    assert not impl._can_use_flashmla(dflash_draft_window=True)
    ops_available = True
    config.parallel_config.decode_context_parallel_size = 8
    assert not impl._can_use_flashmla(dflash_draft_window=True)
    config.parallel_config.decode_context_parallel_size = 1
    impl.use_pcp = True
    assert not impl._can_use_flashmla(dflash_draft_window=True)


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

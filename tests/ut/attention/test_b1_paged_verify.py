#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.selector import AttentionSelectorConfig

from vllm_ascend.attention import attention_v2_b1
from vllm_ascend.attention.attention_v2_b1 import build_paged_verify_mask
from vllm_ascend.attention.utils import (
    expand_pa_per_token_rows,
    in_full_cudagraph_mode,
)

BLOCK_SIZE = 4


def _paged_metadata(block_tables, query_ends, seq_lens_list):
    return SimpleNamespace(
        pa_rows_expanded=False,
        pa_block_tables=None,
        pa_seq_lens=None,
        block_tables=block_tables,
        seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32),
        actual_seq_lengths_q=query_ends,
        seq_lens_list=seq_lens_list,
    )


def test_build_paged_verify_mask_is_causal_over_the_paged_width():
    # Two requests, three speculative tokens (k + 1 = 3 queries each) and a
    # block table wide enough for 2 * 4 = 8 KV positions.
    block_table = torch.zeros((2, 2), dtype=torch.int32)
    seq_lens = torch.tensor([3, 8], dtype=torch.int32)

    mask = build_paged_verify_mask(
        seq_lens,
        block_table,
        num_speculative_tokens=2,
        block_size=BLOCK_SIZE,
        device=torch.device("cpu"),
    )

    assert mask.dtype == torch.bool
    assert mask.shape == (2, 1, 3, 8)
    for batch, seq_len in enumerate(seq_lens.tolist()):
        for query in range(3):
            # Query j may read prefix + j + 1 positions, where the prefix is
            # seq_len - (k + 1).
            allowed = seq_len - 3 + query + 1
            assert not mask[batch, 0, query, :allowed].any()
            assert mask[batch, 0, query, allowed:].all()


def test_build_paged_verify_mask_reuses_the_kpos_cache():
    attention_v2_b1._get_verify_mask_kpos.cache_clear()
    block_table = torch.zeros((1, 2), dtype=torch.int32)
    seq_lens = torch.tensor([5], dtype=torch.int32)

    for _ in range(2):
        build_paged_verify_mask(
            seq_lens,
            block_table,
            num_speculative_tokens=2,
            block_size=BLOCK_SIZE,
            device=torch.device("cpu"),
        )

    assert attention_v2_b1._get_verify_mask_kpos.cache_info().currsize == 1


def test_expand_pa_per_token_rows_splits_multi_query_rows():
    block_tables = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.int32)
    # The runner appends a zero-query pad row, which contributes nothing.
    metadata = _paged_metadata(block_tables, [2, 5, 5], [2, 5, 5])

    assert expand_pa_per_token_rows(metadata) is True

    assert metadata.pa_block_tables.tolist() == [
        [10, 11],
        [10, 11],
        [20, 21],
        [20, 21],
        [20, 21],
    ]
    # Request 0 holds the whole prefix (2 tokens), request 1 attends 2 computed
    # tokens plus its own causal position.
    assert metadata.pa_seq_lens.tolist() == [1, 2, 3, 4, 5]
    assert metadata.pa_rows_expanded is True
    # The stock per-request view must survive: an uncaptured FULL batch falls
    # back to FIA, which binds one block-table row per request.
    assert metadata.block_tables is block_tables
    assert metadata.seq_lens.tolist() == [2, 5, 5]
    assert metadata.seq_lens_list == [2, 5, 5]


def test_expand_pa_per_token_rows_keeps_single_query_metadata():
    block_tables = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    metadata = _paged_metadata(block_tables, [1, 2], [4, 5])

    assert expand_pa_per_token_rows(metadata) is True
    # One query per row already: the PA view aliases the per-request fields.
    assert metadata.pa_block_tables is block_tables
    assert metadata.pa_seq_lens is metadata.seq_lens
    assert metadata.block_tables is block_tables
    assert metadata.seq_lens_list == [4, 5]
    assert metadata.pa_rows_expanded is True


def test_expand_pa_per_token_rows_rejects_incomplete_metadata():
    assert not expand_pa_per_token_rows(SimpleNamespace(actual_seq_lengths_q=[1], seq_lens_list=[1]))
    assert not expand_pa_per_token_rows(_paged_metadata(torch.zeros((1, 2)), [2, 4], [4]))
    assert not expand_pa_per_token_rows(_paged_metadata(torch.zeros((2, 2)), [2, 1], [2, 1]))


def test_expand_pa_per_token_rows_is_idempotent():
    metadata = _paged_metadata(torch.tensor([[1, 2]], dtype=torch.int32), [2], [2])
    assert expand_pa_per_token_rows(metadata) is True
    pa_block_tables = metadata.pa_block_tables

    assert expand_pa_per_token_rows(metadata) is True
    assert metadata.pa_block_tables is pa_block_tables
    assert metadata.block_tables.tolist() == [[1, 2]]


def test_shared_metadata_builder_keeps_pa_row_expansion_out():
    # Regression for the stock FIA path: with B1 disabled the 512-dim layer
    # dispatches to FIA, and using_paged_attention() is False whenever
    # speculative decoding is on, so every request must keep exactly one
    # block-table row. The expansion belongs to the B1 builder only.
    from vllm_ascend.attention import attention_v1

    assert not hasattr(attention_v1, "expand_pa_per_token_rows")


def test_b1_builder_expands_pa_rows_in_full_mode(monkeypatch):
    builder = object.__new__(attention_v2_b1.AscendB1AttentionMetadataBuilder)
    builder.kv_cache_spec = SimpleNamespace(head_size=512)
    builder.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL))
    # Two requests with two queries each: the decode-only PA op needs one row
    # per query, which the B1 builder must produce for FULL capture/replay.
    metadata = _paged_metadata(torch.tensor([[10, 11], [20, 21]], dtype=torch.int32), [2, 4], [2, 4])
    monkeypatch.setattr(
        attention_v2_b1.AscendAttentionMetadataBuilder,
        "build",
        lambda *args, **kwargs: metadata,
    )

    built = builder.build(0, SimpleNamespace())

    assert built.b1_pa_graph is True
    assert built.pa_block_tables.tolist() == [[10, 11], [10, 11], [20, 21], [20, 21]]
    assert built.pa_seq_lens.tolist() == [1, 2, 3, 4]
    # The per-request view stays intact for steps that are not replayed.
    assert built.block_tables.tolist() == [[10, 11], [20, 21]]
    assert built.seq_lens.tolist() == [2, 4]
    assert built.seq_lens_list == [2, 4]


def test_uncaptured_full_batch_falls_back_to_the_per_request_table(monkeypatch):
    # FULL mode does not guarantee a graph hit: a batch that misses the capture
    # sizes runs eagerly through the stock FIA path, which binds one block-table
    # row per request. The expanded PA rows must therefore never leak into
    # block_tables/seq_lens (two requests with two queries each here).
    builder = object.__new__(attention_v2_b1.AscendB1AttentionMetadataBuilder)
    builder.kv_cache_spec = SimpleNamespace(head_size=512)
    builder.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL))
    block_tables = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
    metadata = _paged_metadata(block_tables, [2, 4], [2, 4])
    monkeypatch.setattr(
        attention_v2_b1.AscendAttentionMetadataBuilder,
        "build",
        lambda *args, **kwargs: metadata,
    )
    built = builder.build(0, SimpleNamespace())
    assert built.pa_block_tables.tolist() == [[10, 11], [10, 11], [20, 21], [20, 21]]

    impl = object.__new__(attention_v2_b1.AscendB1AttentionBackendImpl)
    impl.full_cudagraph = True
    seen = {}

    def stock_fia(self, query, key, value, attn_metadata, output, kv_cache=None):
        seen["block_tables"] = attn_metadata.block_tables
        seen["seq_lens"] = attn_metadata.seq_lens
        seen["seq_lens_list"] = attn_metadata.seq_lens_list
        return output

    monkeypatch.setattr(attention_v2_b1.AscendAttentionBackendImpl, "forward_fused_infer_attention", stock_fia)
    monkeypatch.setattr(attention_v2_b1, "_EXTRA_CTX", SimpleNamespace(capturing=False, is_draft_model=False))

    output = torch.zeros(4, 3)
    query = torch.zeros(4, 2, 3)
    assert impl.forward_fused_infer_attention(query, None, None, built, output) is output

    # The fallback sees the original, per-request layout.
    assert seen["block_tables"].tolist() == [[10, 11], [20, 21]]
    assert seen["seq_lens"].tolist() == [2, 4]
    assert seen["seq_lens_list"] == [2, 4]


def test_b1_pa_param_provider_rebinds_the_expanded_view():
    metadata = _paged_metadata(torch.tensor([[10, 11], [20, 21]], dtype=torch.int32), [2, 4], [2, 4])
    assert expand_pa_per_token_rows(metadata) is True

    layer = "model.layers.0.self_attn.attn"
    params = attention_v2_b1.B1PAParamProvider(layer).resolve({layer: metadata})

    assert params["block_table"].tolist() == [[10, 11], [10, 11], [20, 21], [20, 21]]
    assert params["context_lens"].tolist() == [1, 2, 3, 4]


def test_in_full_cudagraph_mode_only_matches_full():
    def config(mode):
        return SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=mode))

    assert in_full_cudagraph_mode(config(CUDAGraphMode.FULL)) is True
    assert in_full_cudagraph_mode(config(CUDAGraphMode.FULL_DECODE_ONLY)) is False
    assert in_full_cudagraph_mode(SimpleNamespace(compilation_config=None)) is False


def _gemma4_selector(**overrides):
    return AttentionSelectorConfig(
        head_size=overrides.pop("head_size", 512),
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=128,
        attn_type=overrides.pop("attn_type", AttentionType.DECODER),
        use_mm_prefix=overrides.pop("use_mm_prefix", True),
        **overrides,
    )


def _model_config(architecture: str = "Gemma4ForConditionalGeneration", **text_overrides):
    """Checkpoint config used by the capability-declaration tests."""
    text_config = SimpleNamespace(
        use_bidirectional_attention=text_overrides.pop("use_bidirectional_attention", "vision"),
        global_head_dim=text_overrides.pop("global_head_dim", 512),
        head_dim=text_overrides.pop("head_dim", 256),
        layer_types=text_overrides.pop("layer_types", ["sliding_attention", "full_attention"]),
    )
    return SimpleNamespace(
        architectures=[architecture],
        hf_config=SimpleNamespace(model_type="gemma4", text_config=text_config),
    )


def _speculative_config(dynamic: bool = False, model_config=None):
    return SimpleNamespace(
        model_config=_model_config() if model_config is None else model_config,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            uses_dynamic_speculative_decoding=lambda: dynamic,
        ),
    )


def _b1_deployment(
    *,
    kv_role: str = "kv_consumer",
    kv_connector: str = "MooncakeConnectorV2",
    total_kv_heads: int = 8,
    tensor_parallel_size: int = 8,
    model_config=None,
    dynamic: bool = False,
):
    """vLLM config for the narrow Mooncake decode-consumer contract."""
    deployment = _speculative_config(dynamic=dynamic, model_config=model_config)
    deployment.model_config.get_total_num_kv_heads = lambda: total_kv_heads
    deployment.parallel_config = SimpleNamespace(tensor_parallel_size=tensor_parallel_size)
    deployment.kv_transfer_config = SimpleNamespace(kv_role=kv_role, kv_connector=kv_connector)
    return deployment


@pytest.fixture
def b1_enabled():
    from vllm_ascend import ascend_config

    config = SimpleNamespace(b1_paged_verify_config=SimpleNamespace(enabled=True))
    with patch.object(ascend_config, "get_ascend_config", return_value=config):
        yield config


def test_want_b1_paged_verify_accepts_gemma4_mtp_geometry(b1_enabled):
    from vllm_ascend import platform

    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=_speculative_config()),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector()) is True


def test_want_b1_paged_verify_requires_explicit_opt_in():
    from vllm_ascend import ascend_config, platform

    config = SimpleNamespace(b1_paged_verify_config=SimpleNamespace(enabled=False))
    with (
        patch.object(ascend_config, "get_ascend_config", return_value=config),
        patch("vllm.config.get_current_vllm_config_or_none", return_value=_speculative_config()),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector()) is False


def test_want_b1_paged_verify_rejects_dynamic_speculative_decoding(b1_enabled):
    from vllm_ascend import platform

    with (
        patch(
            "vllm.config.get_current_vllm_config_or_none",
            return_value=_speculative_config(dynamic=True),
        ),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector()) is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"head_size": 128},
        {"has_sliding_window": True},
        {"attn_type": AttentionType.ENCODER},
        {"use_mla": True},
        {"has_sink": True},
        {"use_non_causal": True},
        {"use_adaptive_verification": True},
        {"use_rswa": True},
    ],
)
def test_want_b1_paged_verify_rejects_other_geometries(b1_enabled, overrides):
    from vllm_ascend import platform

    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=_speculative_config()),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector(**overrides)) is False


def test_want_b1_paged_verify_rejects_hisparse(b1_enabled):
    if "use_hisparse" not in AttentionSelectorConfig._fields:
        pytest.skip("this vLLM revision does not expose use_hisparse")

    from vllm_ascend import platform

    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=_speculative_config()),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector(use_hisparse=True)) is False


def test_want_b1_paged_verify_rejects_missing_or_a5_context(b1_enabled):
    from vllm_ascend import platform

    selector = _gemma4_selector()
    with patch("vllm.config.get_current_vllm_config_or_none", return_value=None):
        assert platform._want_b1_paged_verify(selector) is False
    with patch(
        "vllm.config.get_current_vllm_config_or_none",
        return_value=SimpleNamespace(speculative_config=None),
    ):
        assert platform._want_b1_paged_verify(selector) is False
    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=_speculative_config()),
        patch("vllm_ascend.utils.is_950", return_value=True),
    ):
        assert platform._want_b1_paged_verify(selector) is False


def test_config_hook_drops_stale_backend_cache_for_dynamic_speculation(b1_enabled):
    """A static B1 selection must not leak into a later dynamic-SD engine.

    vLLM memoizes the selected backend by attention geometry only, so both
    selections below share one cache key. ``_reset_b1_attn_backend_cache`` is
    the config-hook behaviour under test; the test never clears the cache
    itself.
    """
    from vllm.v1.attention import selector as attn_selector

    from vllm_ascend import platform

    selector = _gemma4_selector()
    fake_platform = SimpleNamespace(
        device_name="npu",
        get_attn_backend_cls=platform.NPUPlatform.get_attn_backend_cls,
    )
    # num_heads is part of the core cache key; 7 keeps this entry private to
    # the test without touching the cache.
    cache_kwargs = {"backend": None, "attn_selector_config": selector, "num_heads": 7}

    with (
        patch("vllm.platforms.current_platform", fake_platform),
        patch("vllm.config.get_current_vllm_config_or_none", return_value=_speculative_config()),
        patch("vllm_ascend.utils.is_950", return_value=False),
        patch.object(platform, "_validate_fa3_backend", return_value=False),
        patch.object(platform, "_validate_flash_attn_backend", return_value=False),
        patch.object(platform, "_validate_flash_attn_npu_3", return_value=False),
        patch.object(
            platform,
            "get_current_hardware_profile",
            return_value=SimpleNamespace(attention_backend_family=platform.AttentionBackendFamily.STANDARD),
        ),
    ):
        static_backend = attn_selector._cached_get_attn_backend(**cache_kwargs)
        assert issubclass(static_backend, attention_v2_b1.AscendB1AttentionBackend)

        # A second engine is configured; its hook drops the geometry-keyed memo
        # before the selector runs for the dynamic-SD config.
        platform._reset_b1_attn_backend_cache(b1_enabled)
        with patch("vllm.config.get_current_vllm_config_or_none", return_value=_speculative_config(dynamic=True)):
            dynamic_backend = attn_selector._cached_get_attn_backend(**cache_kwargs)

        assert not issubclass(dynamic_backend, attention_v2_b1.AscendB1AttentionBackend)


def test_gemma4_adapter_declares_the_causal_only_global_layer_class():
    from vllm_ascend.models.gemma4_mm import b1_causal_only_verify_signatures

    assert b1_causal_only_verify_signatures(_model_config()) == {(512, False)}


def test_gemma4_adapter_does_not_declare_sliding_layers():
    from vllm_ascend.models.gemma4_mm import b1_causal_only_verify_signatures

    signatures = b1_causal_only_verify_signatures(_model_config())
    assert (256, True) not in signatures
    # Same head size, but the sliding class is a different layer class.
    assert (512, True) not in signatures


def test_gemma4_all_bidirectional_mode_declares_no_causal_only_layer():
    from vllm_ascend.models.gemma4_mm import b1_causal_only_verify_signatures

    signatures = b1_causal_only_verify_signatures(_model_config(use_bidirectional_attention="all"))
    assert signatures == set()


def test_want_b1_paged_verify_rejects_undeclared_model_with_the_same_geometry(b1_enabled):
    from vllm_ascend import platform

    model_config = _model_config(architecture="SomeOtherForCausalLM")
    with (
        patch(
            "vllm.config.get_current_vllm_config_or_none",
            return_value=_speculative_config(model_config=model_config),
        ),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector()) is False


def test_want_b1_paged_verify_keeps_b1_for_the_declared_geometry(b1_enabled):
    from vllm_ascend import platform

    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=_speculative_config()),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector()) is True
        # Same head size, but sliding layers are not part of the declaration.
        assert platform._want_b1_paged_verify(_gemma4_selector(has_sliding_window=True)) is False


def test_want_b1_paged_verify_accepts_mooncake_decode_consumer(b1_enabled):
    from vllm_ascend import platform

    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=_b1_deployment()),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector(use_kv_connector=True)) is True


@pytest.mark.parametrize(
    "deployment_overrides",
    [
        {"kv_role": "kv_producer"},
        {"kv_connector": "MooncakeConnector"},
        {"kv_connector": "MultiConnector"},
        # Two KV heads per rank: the transfer slices the 512-dim cache per head.
        {"total_kv_heads": 16, "tensor_parallel_size": 8},
        {"total_kv_heads": 12, "tensor_parallel_size": 8},
    ],
)
def test_want_b1_paged_verify_rejects_kv_connector_outside_the_contract(b1_enabled, deployment_overrides):
    from vllm_ascend import platform

    with (
        patch(
            "vllm.config.get_current_vllm_config_or_none",
            return_value=_b1_deployment(**deployment_overrides),
        ),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector(use_kv_connector=True)) is False


def test_want_b1_paged_verify_rejects_kv_connector_without_transfer_config(b1_enabled):
    from vllm_ascend import platform

    deployment = _b1_deployment()
    deployment.kv_transfer_config = None
    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=deployment),
        patch("vllm_ascend.utils.is_950", return_value=False),
    ):
        assert platform._want_b1_paged_verify(_gemma4_selector(use_kv_connector=True)) is False


def test_validate_b1_kv_connector_config_accepts_mooncake_decode_consumer(b1_enabled):
    from vllm_ascend import platform

    platform._validate_b1_kv_connector_config(_b1_deployment(), b1_enabled)


@pytest.mark.parametrize(
    "deployment_overrides",
    [
        {"kv_connector": "MooncakeConnector"},
        {"kv_connector": "MultiConnector"},
        {"total_kv_heads": 16, "tensor_parallel_size": 8},
        {"total_kv_heads": 12, "tensor_parallel_size": 8},
    ],
)
def test_validate_b1_kv_connector_config_rejects_unsupported_consumer_layout(b1_enabled, deployment_overrides):
    from vllm_ascend import platform

    with pytest.raises(ValueError, match="MooncakeConnectorV2"):
        platform._validate_b1_kv_connector_config(_b1_deployment(**deployment_overrides), b1_enabled)


def test_validate_b1_kv_connector_config_leaves_producer_nodes_alone(b1_enabled):
    from vllm_ascend import platform

    platform._validate_b1_kv_connector_config(
        _b1_deployment(kv_role="kv_producer", kv_connector="MooncakeConnector"),
        b1_enabled,
    )


def test_validate_b1_kv_connector_config_ignores_models_without_a_declaration(b1_enabled):
    from vllm_ascend import platform

    platform._validate_b1_kv_connector_config(
        _b1_deployment(
            kv_connector="MooncakeConnector",
            model_config=_model_config(architecture="SomeOtherForCausalLM"),
        ),
        b1_enabled,
    )


def test_validate_b1_kv_connector_config_ignores_dynamic_speculative_decoding(b1_enabled):
    from vllm_ascend import platform

    platform._validate_b1_kv_connector_config(
        _b1_deployment(kv_connector="MooncakeConnector", dynamic=True),
        b1_enabled,
    )

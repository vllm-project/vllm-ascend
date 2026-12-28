# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import AttentionConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.selector import AttentionSelectorConfig

from vllm_ascend.attention import fa_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.backend_selector import _select_attn_backend_cls, _validate_flash_attn_backend
from vllm_ascend.attention.fa_v1 import (
    AscendFlashAttentionBackend,
    AscendFlashAttentionImpl,
    AscendFlashAttentionMetadataBuilder,
)
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.models.minimax_m3 import msa_m3
from vllm_ascend.worker.v2 import attn_utils


def make_builder(monkeypatch, *impls, graph_mode=CUDAGraphMode.NONE, pcp_size=1):
    layers = {f"draft.{i}": SimpleNamespace(impl=impl) for i, impl in enumerate(impls)}
    first = impls[0]
    kv_spec = FullAttentionSpec(
        block_size=128, num_kv_heads=first.num_kv_heads, head_size=first.head_size, dtype=torch.bfloat16
    )
    with monkeypatch.context() as patches:
        patches.setattr(fa_v1.AscendAttentionMetadataBuilder, "__init__", lambda *_args: None)
        patches.setattr(fa_v1, "get_layers_from_vllm_config", Mock(return_value=layers))
        config = SimpleNamespace(
            compilation_config=SimpleNamespace(cudagraph_mode=graph_mode),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size),
        )
        return AscendFlashAttentionMetadataBuilder(kv_spec, list(layers), config, torch.device("cpu"))


@pytest.mark.parametrize("head_size,padding", [(128, None), (256, None), (192, None), (192, 64), (192, 1048576)])
def test_flash_attn_physical_cache_budget(head_size, padding):
    original = FullAttentionSpec(
        block_size=128, num_kv_heads=8, head_size=head_size, dtype=torch.bfloat16, page_size_padded=padding
    )
    physical = AscendFlashAttentionBackend.customize_spec(original)
    if head_size != 192:
        assert physical is original
        return
    assert original.head_size == original.head_size_v == 192
    assert physical.head_size == physical.head_size_v == 256
    natural_bytes = 2 * 128 * 8 * 256 * 2
    assert physical.page_size_bytes == max(padding or 0, natural_bytes)
    assert AscendFlashAttentionBackend.customize_spec(physical) is physical


@pytest.mark.parametrize("num_tokens,head_size", [(0, 192), (7, 192), (7, 128), (7, 256)])
def test_flash_attn_padding_preserves_input(num_tokens, head_size):
    tensor = torch.randn(num_tokens, 2, head_size)
    padded = AscendFlashAttentionImpl._pad_head(tensor)
    torch.testing.assert_close(padded[..., :head_size], tensor, rtol=0, atol=0)
    if head_size == 192:
        assert padded.shape == (num_tokens, 2, 256)
        assert torch.count_nonzero(padded[..., head_size:]) == 0
    else:
        assert padded is tensor


@pytest.mark.parametrize("writer", ["reshape_and_cache", "do_kv_cache_update"])
@pytest.mark.parametrize("bnsd", [False, True])
def test_flash_attn_both_cache_writers_pad_kv(monkeypatch, writer, bnsd):
    from vllm_ascend.attention import attention_v1

    query = torch.randn(7, 2, 192)
    key, value = torch.randn_like(query), torch.randn_like(query)
    impl = make_impl(query, num_kv_heads=2, layout="PA_BNBD" if bnsd else "PA_BBND")
    impl.attn_type = AttentionType.DECODER
    impl.kv_sharing_target_layer_name = None
    cache_shape = (2, 2, 128, 256) if bnsd else (2, 128, 2, 256)
    cache = (torch.empty(cache_shape), torch.empty(cache_shape))
    slots = torch.tensor([0, 3, 127, 128, 130, 150, 255], dtype=torch.int32)
    cache_write = Mock()
    monkeypatch.setattr(attention_v1.DeviceOperator, "reshape_and_cache", cache_write)
    monkeypatch.setattr(attention_v1, "notify_kv_cache_written", lambda: None)
    if writer == "reshape_and_cache":
        impl.reshape_and_cache(
            query, key, value, cache, SimpleNamespace(slot_mapping=slots, num_actual_tokens=7), torch.empty_like(query)
        )
    else:
        impl.do_kv_cache_update(None, key, value, cache, slots)
    cache_write.assert_called_once()
    args = cache_write.call_args.kwargs
    for name, original in (("key", key), ("value", value)):
        assert args[name].shape == (7, 2, 256)
        torch.testing.assert_close(args[name][..., :192], original, rtol=0, atol=0)
        assert torch.count_nonzero(args[name][..., 192:]) == 0
    assert args["key_cache"] is cache[0]
    assert args["value_cache"] is cache[1]
    assert args["use_bnsd"] is bnsd
    torch.testing.assert_close(args["slot_mapping"], slots)


def test_flash_attn_192_preserves_scale_and_output_buffer(monkeypatch):
    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionMetadata

    query = torch.randn(7, 2, 192)
    impl = make_impl(query)
    result = torch.randn(7, 2, 256)
    output = torch.full((8, 2, 192), float("nan"))
    ops = SimpleNamespace(
        flash_attn_metadata=Mock(return_value=torch.empty(16)),
        flash_attn=Mock(return_value=(result, None)),
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    metadata = AscendFlashAttentionMetadata(
        query_start_loc_gpu=torch.tensor([0, 7], dtype=torch.int32),
        seq_lens_gpu=torch.tensor([31], dtype=torch.int32),
        block_tables=torch.zeros(1, 1, dtype=torch.int32),
        max_query_len=7,
        causal=False,
    )
    metadata.num_actual_tokens = query.shape[0]
    make_builder(monkeypatch, impl).update_draft_decode_metadata(metadata)
    assert impl.forward_impl(query, None, None, None, metadata, output) is output
    assert ops.flash_attn_metadata.call_args.args[2] == 256
    assert ops.flash_attn.call_args.kwargs["softmax_scale"] == 192**-0.5
    padded_query = ops.flash_attn.call_args.args[0]
    torch.testing.assert_close(padded_query[..., :192], query, rtol=0, atol=0)
    assert torch.count_nonzero(padded_query[..., 192:]) == 0
    torch.testing.assert_close(output[:7], result[..., :192], rtol=0, atol=0)
    assert output[7].isnan().all()


@pytest.mark.parametrize("backend", [AscendFlashAttentionBackend, AscendAttentionBackend])
def test_flash_attn_192_cache_spec_integration(monkeypatch, backend):
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "attention"
    layer.attn_type = AttentionType.DECODER
    layer.attn_backend = backend
    layer.is_draft_layer = True
    layer.kv_cache_dtype = "bfloat16"
    layer.kv_cache_torch_dtype = torch.bfloat16
    layer.sliding_window = None
    layer.num_kv_heads = 8
    layer.head_size = layer.head_size_v = 192
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=AttentionConfig(),
        cache_config=SimpleNamespace(cache_dtype="fp8", block_size=128, skip_page_size_padded=None),
    )
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_args: {"draft.attn": layer})
    spec = attn_utils.get_kv_cache_spec(config)["draft.attn"]
    physical_size = 256 if backend is AscendFlashAttentionBackend else 192
    assert spec.head_size == spec.head_size_v == physical_size
    assert spec.page_size_bytes == 2 * 128 * 8 * physical_size * 2
    assert layer.head_size == layer.head_size_v == 192


def test_flash_attn_preserves_m3_fp8_target_kernel_pages(monkeypatch):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["MiniMaxM3SparseForCausalLM"])),
        cache_config=SimpleNamespace(cache_dtype="fp8", kv_cache_dtype_skip_layers=["0", "1", "2"]),
    )
    monkeypatch.setattr(msa_m3, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(msa_m3, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    for backend in (
        msa_m3.AscendMiniMaxM3DenseBackend,
        msa_m3.AscendMiniMaxM3SparseBackend,
        msa_m3.AscendMiniMaxM3IndexerBackend,
    ):
        assert backend.get_supported_kernel_block_sizes() == [64, 128]
    assert AscendAttentionBackend.get_supported_kernel_block_sizes() == [128]
    assert AscendFlashAttentionBackend.get_supported_kernel_block_sizes() == [128]


@pytest.fixture
def dflash2_config():
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        quant_config=None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        model_config=SimpleNamespace(runner_type="generate", hf_config=SimpleNamespace(architectures=["DFlash2Model"])),
        speculative_config=SimpleNamespace(
            method="dflash",
            target_model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_moe_dsa")),
            draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
            draft_sample_method="greedy",
            enforce_eager=False,
        ),
    )


def make_impl(query, *, num_kv_heads=1, window=None, layout="PA_BBND", sinks=None):
    impl = AscendFlashAttentionImpl.__new__(AscendFlashAttentionImpl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = query.shape[1], num_kv_heads, query.shape[-1]
    impl.scale, impl.sliding_window = query.shape[-1] ** -0.5, window
    impl.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_layout="LBHNC" if layout == "PA_BNBD" else "LBNHC")
    )
    impl.sinks = sinks
    impl.key_cache = impl.value_cache = None
    return impl


@pytest.fixture
def select_flash_attn(monkeypatch):
    from vllm_ascend import platform
    from vllm_ascend.attention import backend_selector
    from vllm_ascend.device.hardware_profile import AttentionBackendFamily

    profile = SimpleNamespace(
        supports=lambda _: True,
        attention_backend_family=AttentionBackendFamily.STANDARD,
        flash_attn_npu_3_models=frozenset(),
    )
    monkeypatch.setattr(backend_selector, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(backend_selector, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(backend_selector, "util", SimpleNamespace(find_spec=lambda _: None))

    def select(config, selector, tag="dflash_head"):
        monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
        with monkeypatch.context() as context:
            context.setattr("vllm.compilation.backends.model_tag", tag)
            backend = platform.NPUPlatform.get_attn_backend_cls(None, selector)
        return backend == "vllm_ascend.attention.fa_v1.AscendFlashAttentionBackend"

    return select, profile


@pytest.mark.parametrize(
    "architecture,head_size,enforce_eager,capability",
    [
        ("MiniMaxM3SparseForCausalLM", 128, False, False),
        ("MiniMaxM3SparseForConditionalGeneration", 128, False, False),
        ("GlmMoeDsaForCausalLM", 128, False, False),
        ("GlmMoeDsaForCausalLM", 192, True, False),
        ("GlmMoeDsaForCausalLM", 256, False, False),
        ("KimiK31ForConditionalGeneration", 64, False, True),
        ("KimiK31ForConditionalGeneration", 64, True, True),
        ("OtherCapableTarget", 64, False, True),
    ],
)
def test_dspark_selects_flash_attn_for_eager_and_graph_drafts(
    select_flash_attn, dflash2_config, architecture, enforce_eager, head_size, capability
):
    select, _ = select_flash_attn
    config = dflash2_config
    spec = config.speculative_config
    spec.method = "dspark"
    spec.enforce_eager = enforce_eager
    if capability:
        config.parallel_config.decode_context_parallel_size = 8
    spec.target_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture], supports_dspark_device_length_flash_attn=capability)
    )
    spec.draft_model_config.architectures = ["Qwen3DSparkModel"]
    selector = AttentionSelectorConfig(head_size=head_size, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")

    assert select(config, selector, "dspark_head")
    assert not select(config, selector, "backbone")
    assert not select(config, selector, "dflash_head")
    assert not select(config, selector._replace(kv_cache_dtype="fp8"), "dspark_head")
    spec.draft_model_config.architectures = ["DFlash2DraftModel"]
    assert not select(config, selector, "dspark_head")
    spec.draft_model_config.architectures = ["Qwen3DSparkModel"]
    spec.target_model_config.hf_config = SimpleNamespace(architectures=["OtherModel"])
    assert not select(config, selector, "dspark_head")


@pytest.mark.parametrize("capability", [False, None])
def test_dspark_requires_target_capability(select_flash_attn, dflash2_config, capability):
    select, _ = select_flash_attn
    spec = dflash2_config.speculative_config
    spec.method = "dspark"
    target = SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
    if capability is not None:
        target.supports_dspark_device_length_flash_attn = capability
    spec.target_model_config = SimpleNamespace(hf_config=target)
    spec.draft_model_config.architectures = ["Qwen3DSparkModel"]
    selector = AttentionSelectorConfig(head_size=64, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    assert not select(dflash2_config, selector, "dspark_head")


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "glm5_next_text"])
def test_flash_attn_is_selected_for_supported_glm53_dflash2_targets(select_flash_attn, dflash2_config, model_type):
    select, profile = select_flash_attn
    config = dflash2_config
    config.speculative_config.target_model_config.hf_text_config.model_type = model_type
    selector = AttentionSelectorConfig(head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    assert select(config, selector)
    profile.supports = lambda _: False
    assert not select(config, selector)
    profile.supports = lambda _: True
    config.speculative_config = None
    config.model_config = None
    assert not select(config, selector)
    assert not select(None, selector)


@pytest.mark.parametrize("tag", ["backbone", "eagle_head", "dflash2_candidate_selector"])
def test_flash_attn_requires_live_dflash_loader_tag(monkeypatch, select_flash_attn, dflash2_config, tag):
    from vllm.compilation import backends

    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: dflash2_config)
    monkeypatch.setattr(backends, "model_tag", tag)
    selector = AttentionSelectorConfig(head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    assert not _validate_flash_attn_backend((False, False, False), selector)


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_dflash_selection_is_independent_of_eager(select_flash_attn, dflash2_config, enforce_eager):
    select, _ = select_flash_attn
    dflash2_config.speculative_config.enforce_eager = enforce_eager
    selector = AttentionSelectorConfig(head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    assert select(dflash2_config, selector)


@pytest.mark.parametrize("sampling", ["greedy", "probabilistic"])
def test_flash_attn_selection_is_independent_of_draft_sampling(select_flash_attn, dflash2_config, sampling):
    select, _ = select_flash_attn
    dflash2_config.speculative_config.draft_sample_method = sampling
    selector = AttentionSelectorConfig(head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    assert select(dflash2_config, selector)


@pytest.mark.parametrize("tag", ["backbone", "eagle_head", "dflash_head", "dspark_head"])
def test_qwen3_selects_cann_flash_attn_with_pcp(select_flash_attn, dflash2_config, tag):
    select, _ = select_flash_attn
    dflash2_config.model_config.hf_config.architectures = ["Qwen3ForCausalLM"]
    selector = AttentionSelectorConfig(
        head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", use_pcp=True
    )
    assert select(dflash2_config, selector, tag)
    assert not select(dflash2_config, selector._replace(use_dcp=True), tag)


FA3 = "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"
FIA = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"


@pytest.mark.parametrize(
    "target,draft,tag,expected",
    [
        ("Qwen3_5ForConditionalGeneration", "DFlash2DraftModel", "backbone", FA3),
        ("Qwen3_5ForConditionalGeneration", "DFlash2DraftModel", "dflash_head", FA3),
        ("Qwen4ExpForCausalLM", "DFlash2DraftModel", "dflash_head", FA3),
        ("Qwen3_5ForConditionalGeneration", "Qwen3DFlashForCausalLM", "backbone", FIA),
        ("Qwen3_5ForConditionalGeneration", "DFlash2DraftModel", "eagle_head", FIA),
    ],
)
def test_qwen_dflash2_fa3_routing(monkeypatch, dflash2_config, target, draft, tag, expected):
    from vllm_ascend.attention import backend_selector
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    config = dflash2_config
    config.model_config.hf_config.architectures = [target]
    config.model_config.hf_text_config = SimpleNamespace(model_type="qwen3_5_text")
    config.speculative_config.target_model_config = config.model_config
    config.speculative_config.draft_model_config.architectures = [draft]
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr("vllm.compilation.backends.model_tag", tag)
    monkeypatch.setattr(
        backend_selector, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    monkeypatch.setattr(backend_selector, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(backend_selector, "util", SimpleNamespace(find_spec=lambda _: object()))
    selector = AttentionSelectorConfig(head_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", block_size=128)
    assert _select_attn_backend_cls(selector) == expected


@pytest.mark.parametrize(
    "field,value",
    [
        ("method", "eagle3"),
        ("method", "mtp"),
        ("architectures", ["DFlashDraftModel"]),
        ("architectures", None),
    ],
)
def test_other_drafts_retain_legacy_backend(select_flash_attn, dflash2_config, field, value):
    select, _ = select_flash_attn
    spec = dflash2_config.speculative_config
    setattr(spec.draft_model_config if field == "architectures" else spec, field, value)
    selector = AttentionSelectorConfig(head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    assert not select(dflash2_config, selector)


def test_other_target_architectures_retain_legacy_backend(select_flash_attn, dflash2_config):
    select, _ = select_flash_attn
    dflash2_config.speculative_config.target_model_config.hf_text_config.model_type = "qwen3"
    selector = AttentionSelectorConfig(head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    assert not select(dflash2_config, selector)


@pytest.mark.parametrize(
    "field,value",
    [
        ("use_mla", True),
        ("use_sparse", True),
        ("use_dcp", True),
        ("use_compress", True),
        ("use_mm_prefix", True),
        ("use_rswa", True),
        ("use_batch_invariant", True),
        ("use_per_head_quant_scales", True),
        ("head_size", 160),
        ("dtype", torch.float32),
        ("kv_cache_dtype", "fp8"),
        ("kv_cache_dtype", "int8"),
    ],
)
def test_unsupported_gqa_features_retain_legacy_backend(select_flash_attn, dflash2_config, field, value):
    select, _ = select_flash_attn
    selector = AttentionSelectorConfig(head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto")
    if field == "use_compress":
        selector = SimpleNamespace(**{**selector._asdict(), "use_mla": True, field: value})
    else:
        selector = selector._replace(**{field: value})
        if field == "use_sparse":
            selector = selector._replace(use_mla=True)
    assert not select(dflash2_config, selector)


@pytest.mark.parametrize(
    "window,causal,mask_mode,win_right",
    [(None, False, 0, -1), (None, True, 3, -1), (2048, False, 4, 2047), (2048, True, 4, 0)],
)
def test_flash_attn_forward_uses_prepared_plan(monkeypatch, window, causal, mask_mode, win_right):
    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionMetadata

    plan = torch.empty(16, dtype=torch.int32)
    query = torch.zeros(12, 8, 128, dtype=torch.bfloat16)
    sinks = torch.zeros(8)
    impl = make_impl(query, window=window, sinks=sinks)
    output = torch.empty_like(query)
    ops = SimpleNamespace(flash_attn_metadata=Mock(return_value=plan), flash_attn=Mock(return_value=(query, None)))
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    lengths = torch.tensor([256, 254, 0], dtype=torch.int32)
    metadata = AscendFlashAttentionMetadata(
        num_actual_tokens=query.shape[0],
        seq_lens_gpu=lengths,
        query_start_loc_gpu=torch.tensor([0, 6, 12, -1], dtype=torch.int32),
        block_tables=torch.tensor([[1, 0], [3, 2], [0, 0]], dtype=torch.int32),
        max_query_len=6,
        causal=causal,
        flash_attn_mask=torch.ones(2, 2, dtype=torch.int8),
    )
    builder = make_builder(monkeypatch, impl)
    builder.update_draft_decode_metadata(metadata)
    for _ in range(2):
        impl.forward_impl(query, None, None, None, metadata, output)
    ops.flash_attn_metadata.assert_called_once()
    assert ops.flash_attn.call_count == 2
    assert all(call.kwargs["metadata"] is plan for call in ops.flash_attn.call_args_list)
    meta_args = ops.flash_attn_metadata.call_args.kwargs
    args = ops.flash_attn.call_args.kwargs
    assert args["sinks"] is sinks
    assert args["attn_mask"] is (metadata.flash_attn_mask if mask_mode else None)
    torch.testing.assert_close(meta_args["seqused_kv"], lengths.clamp(min=1))
    torch.testing.assert_close(meta_args["cu_seqlens_q"], torch.tensor([0, 6, 12, 12], dtype=torch.int32))
    assert meta_args["mask_mode"] == mask_mode
    assert meta_args["win_left"] == (2047 if window else -1)
    assert meta_args["win_right"] == win_right


@pytest.mark.parametrize("cpu_mirrors", [False, True])
@pytest.mark.parametrize("for_capture", [False, True])
def test_metadata_builder_does_not_materialize_exact_device_lengths(monkeypatch, cpu_mirrors, for_capture):
    from vllm_ascend.attention.attention_v1 import AscendAttentionState

    builder = make_builder(monkeypatch, make_impl(torch.empty(12, 8, 128)))
    ops = SimpleNamespace(flash_attn_metadata=Mock(return_value=torch.empty(16)))
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    builder.model_config = SimpleNamespace(runner_type="draft")
    builder.attn_mask_builder = SimpleNamespace(
        get_splitfuse_attn_mask=Mock(return_value=torch.ones(2, 2)),
    )
    common = SimpleNamespace(
        pcp_partitioned=False,
        num_reqs=2,
        num_actual_tokens=12,
        query_start_loc_cpu=torch.tensor([0, 999, 1998], dtype=torch.int32) if cpu_mirrors else None,
        query_start_loc=torch.tensor([0, 6, 12, 999], dtype=torch.int32),
        block_table_tensor=torch.zeros(3, 2, dtype=torch.int32),
        seq_lens=torch.tensor([256, 254, 999], dtype=torch.int32),
        _seq_lens_cpu=torch.tensor([999, 999], dtype=torch.int32) if cpu_mirrors else None,
        seq_lens_cpu=torch.tensor([888, 888], dtype=torch.int32) if cpu_mirrors else None,
        max_seq_len=256,
        slot_mapping=torch.arange(24),
        causal=False,
        max_query_len=6,
        attn_mask=None,
        attn_state=AscendAttentionState.ChunkedPrefill,
    )

    def forbidden_host_materialization(*args, **kwargs):
        raise AssertionError("draft length metadata must not be materialized or staged on the host")

    with monkeypatch.context() as patches:
        for operation in ("tolist", "item", "cpu"):
            patches.setattr(torch.Tensor, operation, forbidden_host_materialization)
        if for_capture:
            result = builder.build_for_cudagraph_capture(common)
        else:
            result = builder.build(common_prefix_len=0, common_attn_metadata=common, fast_build=True)
    assert ops.flash_attn_metadata.call_count == 1
    assert result.block_tables.shape == (2, 2)
    assert result.slot_mapping.shape == (12,)
    assert not result.pcp_partitioned
    builder.pcp_size = 2
    builder.decode_threshold = 6
    common.pcp_partitioned = True
    common.query_start_loc_cpu = common.query_start_loc[:3]
    common.is_prefilling = torch.tensor([False, True])
    pcp = builder.build_for_cudagraph_capture(common) if for_capture else builder.build(0, common)
    assert pcp.slot_mapping is common.slot_mapping
    assert pcp.pcp_local_num_input_tokens == 12
    assert pcp.pcp_partitioned and pcp.num_decode_tokens == 6
    assert pcp.seq_lens_gpu.data_ptr() == common.seq_lens.data_ptr()
    torch.testing.assert_close(result.seq_lens_gpu, common.seq_lens[:2])
    torch.testing.assert_close(result.query_start_loc_gpu, common.query_start_loc[:3])
    assert result.seq_lens_gpu.data_ptr() == common.seq_lens.data_ptr()
    assert result.query_start_loc_gpu.data_ptr() == common.query_start_loc.data_ptr()
    assert not result.causal
    assert result.flash_attn_mask is builder.attn_mask_builder.get_splitfuse_attn_mask.return_value


def test_metadata_updates_reuse_preallocated_plan_buffer(monkeypatch):
    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionMetadata

    query = torch.empty(12, 8, 128, dtype=torch.bfloat16)
    impl = make_impl(query)
    metadata = AscendFlashAttentionMetadata(
        query_start_loc_gpu=torch.tensor([0, 4, 8, -1], dtype=torch.int32),
        seq_lens_gpu=torch.tensor([256, 254, 0], dtype=torch.int32),
        block_tables=torch.zeros(3, 4, dtype=torch.int32),
        max_query_len=4,
        causal=False,
    )
    ops = SimpleNamespace(
        flash_attn_metadata=Mock(
            side_effect=lambda *args, **kwargs: (
                torch.empty(32, dtype=torch.int32, device="meta")
                if kwargs["cu_seqlens_q"].is_meta
                else kwargs["seqused_kv"][:1].repeat(16)
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    metadata.num_actual_tokens = query.shape[0]
    builder = make_builder(monkeypatch, impl, graph_mode=CUDAGraphMode.FULL, pcp_size=2)
    assert ops.flash_attn_metadata.call_args.kwargs["seqused_kv"].numel() == 9
    assert builder.plan_buffer.numel() == 32
    plan_address = builder.plan_buffer.data_ptr()
    for boundaries, lengths in (
        ([0, 4, 8, -1], [256, 254, 0]),
        ([0, 4, 4, -1], [250, 0, 0]),
    ):
        metadata.query_start_loc_gpu.copy_(torch.tensor(boundaries, dtype=torch.int32))
        metadata.seq_lens_gpu.copy_(torch.tensor(lengths, dtype=torch.int32))
        builder.update_draft_decode_metadata(metadata)
        plan, attrs = metadata.flash_attn_plan
        assert plan.shape == (16,)
        assert attrs["cu_seqlens_q"].data_ptr() == builder.cu_seqlens_q.data_ptr()
        assert attrs["seqused_kv"].data_ptr() == builder.seqused_kv.data_ptr()
        assert plan.data_ptr() == plan_address
        for tensor in (attrs["cu_seqlens_q"], attrs["seqused_kv"]):
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
        torch.testing.assert_close(plan, torch.full((16,), lengths[0], dtype=torch.int32))
    other_builder = make_builder(monkeypatch, impl, graph_mode=CUDAGraphMode.FULL)
    assert other_builder.plan_buffer.data_ptr() != plan_address
    metadata.seq_lens_gpu[0] = 128
    other_builder.update_draft_decode_metadata(metadata)
    torch.testing.assert_close(builder.plan_buffer[:16], torch.full((16,), 250, dtype=torch.int32))
    torch.testing.assert_close(other_builder.plan_buffer[:16], torch.full((16,), 128, dtype=torch.int32))


def test_flash_attn_rejects_mixed_windows_in_one_attention_group(monkeypatch):
    query = torch.empty(6, 8, 128)
    with pytest.raises(ValueError, match="same sliding window"):
        make_builder(monkeypatch, make_impl(query), make_impl(query, window=2048))


@pytest.mark.parametrize(
    "backend,is_draft,window,num_kv_heads,padding_kind",
    [
        (AscendFlashAttentionBackend, True, 1024, 1, "undersized"),
        (AscendAttentionBackend, True, 1024, 2, "undersized"),
        (AscendFlashAttentionBackend, False, 1024, 1, "undersized"),
        (AscendFlashAttentionBackend, True, None, 1, "undersized"),
        (AscendAttentionBackend, False, None, 2, "undersized"),
        (AscendFlashAttentionBackend, True, 1024, 1, "none"),
        (AscendFlashAttentionBackend, True, 1024, 1, "exact"),
        (AscendAttentionBackend, True, 1024, 2, "surplus"),
    ],
)
def test_draft_swa_padding_follows_upstream_lane(monkeypatch, backend, is_draft, window, num_kv_heads, padding_kind):
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "attention"
    layer.attn_type = AttentionType.DECODER
    layer.attn_backend = backend
    layer.is_draft_layer = is_draft
    layer.kv_cache_dtype = "bfloat16"
    layer.kv_cache_torch_dtype = torch.bfloat16
    layer.sliding_window = window
    layer.num_kv_heads = num_kv_heads
    layer.head_size = layer.head_size_v = 128
    natural_page = 128 * num_kv_heads * 128 * 2 * 2
    padding = {"none": None, "undersized": 32768, "exact": natural_page, "surplus": natural_page * 2}[padding_kind]
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=AttentionConfig(),
        cache_config=SimpleNamespace(
            cache_dtype="fp8", block_size=128, skip_page_size_padded=padding, mamba_page_size_padded=None
        ),
        speculative_config=None,
    )
    getter_name = "get_kv_cache_config"
    getter = getattr(layer, getter_name)
    allocation = getter(config)
    original = allocation.spec
    upstream_drops_padding = is_draft and window is not None
    if upstream_drops_padding:
        assert original.page_size_padded is None
    incompatible = window is not None and padding_kind == "undersized"
    if incompatible and not upstream_drops_padding:
        with pytest.raises(AssertionError):
            _ = original.page_size_bytes
    get_spec = Mock(wraps=getter)
    monkeypatch.setattr(layer, getter_name, get_spec)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_args: {"draft.attn": layer})

    layer_cache = attn_utils.get_kv_cache_layer_configs(config)["draft.attn"]
    spec = layer_cache.spec
    assert layer_cache.is_draft is is_draft

    recover = incompatible and is_draft and not upstream_drops_padding
    if incompatible and not is_draft:
        with pytest.raises(AssertionError):
            _ = spec.page_size_bytes
    else:
        expected_padding = None if recover else original.page_size_padded
        assert spec.page_size_bytes == (expected_padding or natural_page)
        assert spec.page_size_padded == expected_padding
    assert config.cache_config.skip_page_size_padded == padding
    assert get_spec.call_count == (2 if recover else 1)
    assert get_spec.call_args_list[0].args[0] is config
    if recover:
        layer_config = get_spec.call_args_list[1].args[0]
        assert layer_config is not config
        assert layer_config.cache_config is not config.cache_config
        assert layer_config.cache_config.skip_page_size_padded is None


def test_flash_attn_pcp_selection(select_flash_attn, dflash2_config):
    select, _ = select_flash_attn
    dflash2_config.parallel_config.prefill_context_parallel_size = 2
    selector = AttentionSelectorConfig(
        head_size=128, block_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", use_pcp=True
    )
    assert select(dflash2_config, selector)
    assert AscendFlashAttentionBackend.supports_pcp()


def _fa_metadata_common(num_reqs=2, table_rows=3):
    return SimpleNamespace(
        pcp_partitioned=False,
        num_reqs=num_reqs,
        num_actual_tokens=12,
        query_start_loc=torch.tensor([0, 6, 12, 18], dtype=torch.int32),
        block_table_tensor=torch.arange(table_rows * 2, dtype=torch.int32).reshape(table_rows, 2),
        seq_lens=torch.tensor([256, 254, 252], dtype=torch.int32),
        max_seq_len=256,
        slot_mapping=torch.arange(24),
        causal=True,
        max_query_len=6,
        attn_state=None,
    )


def _fa_builder_for_metadata(monkeypatch):
    builder = make_builder(monkeypatch, make_impl(torch.empty(12, 8, 128)))
    builder.model_config = SimpleNamespace(runner_type="draft")
    builder.attn_mask_builder = SimpleNamespace(get_splitfuse_attn_mask=Mock(return_value=None))
    return builder


def test_metadata_reuses_trimmed_views(monkeypatch):
    builder = _fa_builder_for_metadata(monkeypatch)
    common = _fa_metadata_common()

    first = builder._build_metadata(common)
    assert first.block_tables.shape == (2, 2)
    torch.testing.assert_close(first.block_tables, common.block_table_tensor[:2])
    torch.testing.assert_close(first.query_start_loc, common.query_start_loc[:3])
    torch.testing.assert_close(first.seq_lens, common.seq_lens[:2])
    torch.testing.assert_close(first.slot_mapping, common.slot_mapping[:12])

    second = builder._build_metadata(common)
    assert second.block_tables is first.block_tables
    assert second.query_start_loc is first.query_start_loc
    assert second.seq_lens is first.seq_lens
    assert second.slot_mapping is first.slot_mapping

    # The cached views share storage, so in-place updates stay visible.
    common.block_table_tensor[0, 0] = 999
    assert second.block_tables[0, 0].item() == 999
    common.slot_mapping[0] = 999
    assert second.slot_mapping[0].item() == 999

    common.num_reqs = 1
    third = builder._build_metadata(common)
    assert third.block_tables is not first.block_tables
    assert third.query_start_loc is not first.query_start_loc
    assert third.seq_lens is not first.seq_lens
    torch.testing.assert_close(third.block_tables, common.block_table_tensor[:1])
    torch.testing.assert_close(third.query_start_loc, common.query_start_loc[:2])
    torch.testing.assert_close(third.seq_lens, common.seq_lens[:1])


def test_metadata_slot_mapping_view_invalidates_on_token_count(monkeypatch):
    builder = _fa_builder_for_metadata(monkeypatch)
    common = _fa_metadata_common()
    first = builder._build_metadata(common)
    common.num_actual_tokens = 6
    second = builder._build_metadata(common)
    assert second.slot_mapping is not first.slot_mapping
    torch.testing.assert_close(second.slot_mapping, common.slot_mapping[:6])
    # The request-level views are unaffected by the token-count change.
    assert second.block_tables is first.block_tables


def test_metadata_view_cache_invalidates_on_layout_change(monkeypatch):
    builder = _fa_builder_for_metadata(monkeypatch)
    base = torch.arange(12, dtype=torch.int32).reshape(6, 2)
    common = _fa_metadata_common()
    common.block_table_tensor = base[:3]
    first = builder._build_metadata(common)
    torch.testing.assert_close(first.block_tables, base[:2])

    # Same storage address and shape but a different stride must miss.
    strided = base.view(3, 4)[:, :2]
    assert strided.data_ptr() == base.data_ptr()
    common.block_table_tensor = strided
    second = builder._build_metadata(common)
    assert second.block_tables is not first.block_tables
    torch.testing.assert_close(second.block_tables, strided[:2])

    # A different block table tensor must miss as well.
    replacement = torch.arange(6, dtype=torch.int32).reshape(3, 2) + 100
    common.block_table_tensor = replacement
    third = builder._build_metadata(common)
    torch.testing.assert_close(third.block_tables, replacement[:2])


def test_metadata_exact_size_buffers_are_passed_through(monkeypatch):
    builder = _fa_builder_for_metadata(monkeypatch)
    common = _fa_metadata_common(table_rows=2)
    common.query_start_loc = common.query_start_loc[:3]
    common.seq_lens = common.seq_lens[:2]
    common.slot_mapping = common.slot_mapping[:12]
    metadata = builder._build_metadata(common)
    assert metadata.block_tables is common.block_table_tensor
    assert metadata.query_start_loc is common.query_start_loc
    assert metadata.seq_lens is common.seq_lens
    assert metadata.slot_mapping is common.slot_mapping


def test_metadata_builder_without_init_lazily_creates_view_cache():
    # Builders constructed via __new__ (graph-capture / test paths) skip
    # __init__; the trim cache must still be created on first use.
    builder = AscendFlashAttentionMetadataBuilder.__new__(AscendFlashAttentionMetadataBuilder)
    table = torch.arange(12, dtype=torch.int32).reshape(6, 2)
    first = builder._trim_rows(table, 2, builder._BLOCK_TABLE)
    assert builder._trim_rows(table, 2, builder._BLOCK_TABLE) is first
    torch.testing.assert_close(first, table[:2])

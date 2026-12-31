# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for GLM-5.3 backend selection and kernel contracts."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.models import glm5
from vllm_ascend.models.glm5 import indexer, sfa
from vllm_ascend.models.glm5 import mla_prolog as mla
from vllm_ascend.models.glm5 import mx_cache as mx
from vllm_ascend.models.glm5.indexer import Glm53MXIndexerBackend
from vllm_ascend.models.glm5.qsfa import FlashInferQSFA, supports_qsfa
from vllm_ascend.models.glm5.sfa import Glm53SFABackend

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def config(monkeypatch):
    hf = SimpleNamespace(
        model_type="glm_moe_dsa",
        num_hidden_layers=78,
        hidden_size=6144,
        num_attention_heads=64,
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=192,
        index_topk=2048,
    )
    ascend = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_config", lambda: ascend)
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=hf, enforce_eager=True, enable_sleep_mode=False, dtype=torch.bfloat16
        ),
        lora_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=8
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        attention_config=SimpleNamespace(indexer_kv_dtype="fp8", hisparse_config=None, backend_per_kind={}),
        kernel_config=SimpleNamespace(sparse_indexer_topk_backend="auto"),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=False),
    )


@pytest.mark.parametrize("model_type", ["kimi_k31", "deepseek_v32", "glm_loop_text", "glm_moe_dsa"])
def test_backend_selection_is_opt_in_and_model_scoped(config, model_type, monkeypatch):
    # Use identical dimensions to exercise the model gate independently.
    config.model_config.hf_text_config.model_type = model_type
    probe = Mock()
    monkeypatch.setattr(A5DeviceAdaptor, "_check_flashinfer_indexer", probe)
    select = A5DeviceAdaptor.get_sparse_mla_backends
    assert select(config) == (None, None)
    config.attention_config.backend_per_kind["mla_attention"] = SimpleNamespace(name="FLASHINFER_MLA_SPARSE")
    target = model_type == "glm_moe_dsa"
    assert select(config) == ((Glm53SFABackend if target else None), None)
    assert supports_qsfa(config, 128) == target
    probe.assert_not_called()
    config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    assert BaseDeviceAdaptor.get_sparse_mla_backends(config) == (None, None)
    for consumer in (False, True):
        config.kv_transfer_config.is_kv_consumer = consumer
        expected = (Glm53SFABackend, Glm53MXIndexerBackend) if target else (None, None)
        assert select(config) == expected
    assert not supports_qsfa(config, 128)
    config.attention_config.backend_per_kind.clear()
    assert select(config) == (None, Glm53MXIndexerBackend if target else None)
    if not target:
        probe.assert_not_called()


@pytest.mark.parametrize("use_sfa", [False, True])
@pytest.mark.parametrize("use_mx", [False, True])
def test_hisparse_keeps_native_residency_with_optional_mx(config, monkeypatch, use_sfa, use_mx):
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerMetadataBuilder
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder
    from vllm_ascend.models.glm5.hisparse import Glm53HiSparseSFABackend

    config.kv_transfer_config.is_kv_consumer = True
    config.parallel_config.prefill_context_parallel_size = 1
    config.attention_config.hisparse_config = SimpleNamespace(device_buffer_size=14336)
    config.model_config.enforce_eager = False
    config.compilation_config = SimpleNamespace(cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"))
    if use_sfa:
        config.attention_config.backend_per_kind["mla_attention"] = SimpleNamespace(name="FLASHINFER_MLA_SPARSE")
    if use_mx:
        config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    probe = Mock()
    monkeypatch.setattr(A5DeviceAdaptor, "_check_flashinfer_indexer", probe)
    attention, index = A5DeviceAdaptor.get_sparse_mla_backends(config)
    assert attention is (Glm53HiSparseSFABackend if use_sfa else None)
    assert index is (indexer.Glm53HiSparseMXIndexerBackend if use_mx else None)
    assert probe.call_count == int(use_mx)
    if use_sfa:
        assert attention.get_builder_cls() is AscendHiSparseMetadataBuilder
        impl = attention.get_impl_cls()
        assert issubclass(impl, AscendHiSparseImpl)
        assert impl._sfa_preprocess_prolog_v3 is AscendHiSparseImpl._sfa_preprocess_prolog_v3
        assert (
            impl._execute_sparse_flash_attention_process is AscendHiSparseImpl._execute_sparse_flash_attention_process
        )
        assert impl._process_weights_for_fused_prolog_v3 is sfa.Glm53SFAImpl._process_weights_for_fused_prolog_v3
    if use_mx:
        assert issubclass(index.get_builder_cls(), AscendHiSparseIndexerMetadataBuilder)
        assert index.write_cache is Glm53MXIndexerBackend.write_cache


def test_hisparse_does_not_enable_separate_sparse_kv_offload(config, monkeypatch):
    config.attention_config.hisparse_config = SimpleNamespace()
    config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    ascend = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=True))
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_config", lambda: ascend)
    with pytest.raises(ValueError, match="sparse KV offload"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)


def test_mx_requires_consistent_cache_and_parallel_layout(config):
    config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    config.attention_config.indexer_kv_dtype = "int8"
    with pytest.raises(ValueError, match="indexer_kv_dtype=fp8"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)
    config.attention_config.indexer_kv_dtype = "fp8"
    config.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP1"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)
    config.parallel_config.decode_context_parallel_size = 1
    config.model_config.enable_sleep_mode = True
    with pytest.raises(ValueError, match="sleep mode"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)


def test_mx_rejects_unavailable_jit_before_backend_construction(config, monkeypatch):
    config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    monkeypatch.setitem(sys.modules, "catlass", SimpleNamespace(tla=Mock()))
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(config=SimpleNamespace(jit_disabled=lambda: True), quant_lightning_indexer=Mock()),
    )
    monkeypatch.setitem(sys.modules, "flashinfer.glm_v5", SimpleNamespace(qli_prolog=Mock()))
    A5DeviceAdaptor._check_flashinfer_indexer.cache_clear()
    with pytest.raises(RuntimeError, match="JIT"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)


def test_mla_reuses_only_current_layer_slot_storage(monkeypatch):
    layer = SimpleNamespace(layer_name="layer")
    original = torch.tensor([[19], [-1], [4]], dtype=torch.int32)
    converted = original.long()
    step = SimpleNamespace(kv_slots_i64=(original, converted))
    context = SimpleNamespace(attn_metadata={layer.layer_name: step})
    monkeypatch.setattr(mla, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(mla, "get_forward_context", lambda: context)

    slots = converted.view(-1)
    reused = mla._int32_slots(layer, slots)
    assert reused.data_ptr() == original.data_ptr()
    torch.testing.assert_close(reused, original.view(-1))

    for other in (slots.clone(), slots[:2], slots[::2]):
        result = mla._int32_slots(layer, other)
        assert result.data_ptr() != original.data_ptr()
        torch.testing.assert_close(result, other.int())

    context.attn_metadata = {"other": step}
    assert mla._int32_slots(layer, slots).data_ptr() != original.data_ptr()

    # Sharing a pointer and length is insufficient for a strided view.
    converted = torch.arange(6, dtype=torch.int64)
    context.attn_metadata = {layer.layer_name: SimpleNamespace(kv_slots_i64=(original.view(-1), converted[:3]))}
    torch.testing.assert_close(mla._int32_slots(layer, converted[::2]), converted[::2].int())


def test_mla_casts_native_int64_slots_without_forward_context(monkeypatch):
    monkeypatch.setattr(mla, "is_forward_context_available", lambda: False)
    slots = torch.tensor([19, -1, 4], dtype=torch.int64)
    torch.testing.assert_close(mla._int32_slots(None, slots), slots.int())


@pytest.mark.parametrize("stage", ["replaced_scale", "cold_capture", "launch"])
def test_mla_only_falls_back_before_launch(stage, monkeypatch):
    scales = tuple(torch.zeros(1) for _ in mla.SCALE_NAMES)
    layer = SimpleNamespace(**dict(zip(mla.SCALE_NAMES, scales)))
    layer.weight_dq = layer.weight_uq_qr = layer.W_UK_T = layer.weight_dkv_kr = torch.empty(1)
    layer.q_a_layernorm = layer.kv_a_layernorm = SimpleNamespace(weight=torch.empty(1))
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: stage == "cold_capture"), raising=False
    )
    monkeypatch.setattr(mla, "is_forward_context_available", lambda: False)
    op = Mock(side_effect=RuntimeError("kernel launch failed"))
    adapter = mla.Adapter(op, "D", (), scales, stage == "cold_capture")
    if stage == "replaced_scale":
        layer.weight_dq_scale = layer.weight_dq_scale.clone()
    rope = torch.empty(1, 64)
    native = Mock()
    kwargs = dict(
        token_x=torch.empty(1, 6144),
        dequant_scale_x=torch.empty(1, 192),
        kv_cache=torch.empty(1, 128, 1, 656, dtype=mx.FP8),
        kr_cache=torch.empty(0, dtype=torch.bfloat16),
        cache_index=torch.zeros(1, dtype=torch.int64),
        rope_sin=rope,
        rope_cos=rope,
        rmsnorm_epsilon_cq=1e-6,
        rmsnorm_epsilon_ckv=1e-6,
        qc_qr_scale=1.0,
        kc_scale=1.0,
        query_norm_flag=True,
    )
    if stage == "launch":
        with pytest.raises(RuntimeError, match="kernel launch failed"):
            adapter(layer, native, **kwargs)
        op.assert_called_once()
        native.assert_not_called()
        return
    assert adapter(layer, native, **kwargs) is native.return_value
    native.assert_called_once_with(**kwargs)
    assert native.call_args.kwargs["cache_index"] is kwargs["cache_index"]
    op.assert_not_called()


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("fused", "main project wait_main index scatter wait_index store select"),
        ("split", "main project wait_main scatter fallback"),
        ("project_error", "main project wait_main"),
        ("scatter_error", "main project wait_main index scatter wait_index"),
    ],
)
def test_pcp_overlap_respects_cache_order_and_drains_on_failure(monkeypatch, mode, expected):
    events = []

    def record(event, result=None):
        def run(*args, **kwargs):
            events.append(event)
            if mode == event + "_error":
                raise RuntimeError(mode)
            return result

        return run

    backend = Glm53MXIndexerBackend.__new__(Glm53MXIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.pcp_size, backend.n_head, backend.head_dim = 8, 32, 128
    backend.k_cache = SimpleNamespace(kv_cache=(Mock(), Mock()))
    projection = (torch.empty(1, 32, 128), Mock(), Mock(), Mock(), Mock())
    backend.prolog = SimpleNamespace(run=record("project", None if mode == "split" else projection))
    backend._gather_cache_inputs = record("index", record("wait_index", (Mock(), Mock(), Mock())))
    backend.write_cache = record("store")
    monkeypatch.setattr(mx, "select_mx", record("select"))
    monkeypatch.setattr(indexer.AscendSFAIndexerBackend, "forward", record("fallback"))

    layer = sfa.Glm53SFAImpl.__new__(sfa.Glm53SFAImpl)
    layer.has_indexer = layer.enable_sparse_sfa_c8 = True
    layer.preprocess_type = sfa.PreprocessType.PROLOG_V3
    layer._is_mtp_layer = layer._skip_topk = False
    layer.indexer = SimpleNamespace(impl=backend)
    slots = torch.arange(8)
    plan = mx.MXPlan(torch.tensor([0, 1]), torch.tensor([1]), torch.tensor([[0]]), 1, pcp_prefill=True)
    meta = SimpleNamespace(
        pcp_partitioned=True,
        num_actual_tokens=1,
        num_input_tokens=1,
        num_decode_tokens=0,
        pcp_prolog_local_slots=slots[:1],
        pcp_prolog_global_slots=slots,
        topk_selector=plan,
        slot_mapping=slots,
        kv_gather_block_ids=None,
        cache_scatter_indices=None,
    )
    layer._get_indexer_attn_metadata = lambda: meta
    monkeypatch.setattr(sfa, "get_pcp_group", Mock())
    monkeypatch.setattr(sfa, "copy_pcp_kv_cache", Mock())
    monkeypatch.setattr(sfa, "all_gather_async", record("main", (Mock(), SimpleNamespace(wait=record("wait_main")))))
    monkeypatch.setattr(sfa, "_write_paged_cache", record("scatter"))

    def forward(self, name, hidden, cache, metadata, output):
        self._sync_pcp_kv_cache(cache, metadata)
        return backend.forward(hidden, None, hidden, meta)

    monkeypatch.setattr(sfa.AscendSFAImpl, "_forward_impl", forward)
    args = ("layer", None, (torch.empty(1, dtype=mx.FP8),), meta)
    if mode.endswith("_error"):
        with pytest.raises(RuntimeError, match=mode):
            layer._forward_impl(*args)
    else:
        layer._forward_impl(*args)
    assert events == expected.split()
    assert indexer.pcp_overlap.get() is None


def test_glm_target_does_not_opt_an_unrelated_draft_into_mx_cache():
    target = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="glm_moe_dsa", num_hidden_layers=78, hidden_size=6144)
    )
    draft = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="kimi_k31"))
    spec = SimpleNamespace(method="mtp", target_model_config=target, draft_model_config=draft)
    vc = SimpleNamespace(model_config=draft, speculative_config=spec)
    assert not glm5.matches_model(vc)
    draft.hf_text_config.model_type = "deepseek_mtp"
    assert glm5.matches_model(vc)
    spec.method = "dflash"
    assert not glm5.matches_model(vc)


@pytest.mark.parametrize("offsets,uniform", [([0, 2, 4], True), ([0, 1, 4], False)])
def test_qsfa_uses_offsets_only_for_nonuniform_queries(offsets, uniform):
    cu = torch.tensor(offsets, dtype=torch.int32)
    meta = SimpleNamespace(
        block_table=torch.ones(2, 2, dtype=torch.int32),
        seq_lens=torch.tensor([95, 190], dtype=torch.int32),
        query_start_loc=cu,
        num_actual_tokens=4,
    )
    kernel = Mock(return_value=(torch.ones(4, 64, 512, dtype=torch.bfloat16), None))
    plan = FlashInferQSFA.prepare(meta, cu, kernel)
    assert plan is not None
    if uniform:
        assert plan.offsets is None
    else:
        assert torch.equal(plan.offsets, cu)
    assert FlashInferQSFA.prepare(meta, cu[:-1], kernel) is None

    # A packed query with one PCP padding row should only need a view.
    query = torch.empty(5, 64, 576, dtype=torch.bfloat16)
    indices = torch.zeros(5, 1, 2048, dtype=torch.int32)
    output = plan.run(query[..., :512], query[..., 512:], Mock(), indices, 1.0)
    kernel.assert_called_once()
    packed, _, trimmed = kernel.call_args.args[:3]
    assert packed.data_ptr() == query.data_ptr() and packed.shape == (4, 64, 576)
    assert trimmed.shape[0] == 4 and kernel.call_args.kwargs["cu_seqlens_q"] is plan.offsets
    assert output.shape == (5, 64, 512) and not output[-1].count_nonzero()

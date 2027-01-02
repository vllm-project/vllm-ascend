# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 Prolog, PCP and HiSparse kernel contracts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder
from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS, gather_plan_width
from vllm_ascend.models import glm5
from vllm_ascend.models.glm5 import hisparse, indexer, sfa
from vllm_ascend.models.glm5 import mla_prolog as mla
from vllm_ascend.models.glm5 import mx_cache as mx
from vllm_ascend.models.glm5.hisparse import Glm53HiSparseImpl, Glm53HiSparseSFABackend
from vllm_ascend.models.glm5.indexer import Glm53MXIndexerBackend
from vllm_ascend.models.glm5.qsfa import FlashInferQSFA, supports_qsfa
from vllm_ascend.quantization.methods import AscendW4A4MXFP4DynamicLinearMethod

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_decode_prolog_opt_in(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("GLM53_FI_D_MLA", raising=False)
    else:
        monkeypatch.setenv("GLM53_FI_D_MLA", value)
    native = Mock()
    monkeypatch.setattr(sfa.AscendSFAImpl, "_process_weights_for_fused_prolog_v3", native)
    prepare = Mock(return_value=None)
    monkeypatch.setattr(mla, "prepare", prepare)
    layer = Glm53HiSparseImpl.__new__(Glm53HiSparseImpl)
    layer.is_kv_consumer = True
    layer._quant_type = sfa.AscendW8A8MXFP8DynamicLinearMethod
    layer.fused_qkv_a_proj = layer.q_proj = SimpleNamespace(weight_scale=torch.empty(1))
    layer._process_weights_for_fused_prolog_v3()
    native.assert_called_once()
    assert prepare.called is expected
    # The decode setting must not turn off FlashInfer in the prefill process.
    layer.is_kv_consumer = False
    prepare.reset_mock()
    layer._process_weights_for_fused_prolog_v3()
    prepare.assert_called_once()


def test_invalid_opt_in(monkeypatch):
    monkeypatch.setenv("GLM53_FI_D_MLA", "false")
    with pytest.raises(ValueError, match="GLM53_FI_D_MLA"):
        glm5.env_enabled("GLM53_FI_D_MLA")


def test_qsfa_prefill_contract():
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
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf, enforce_eager=True, dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=8),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=False),
    )
    assert supports_qsfa(config, 128)
    assert not supports_qsfa(config, 64)
    config.kv_transfer_config.is_kv_consumer = True
    assert not supports_qsfa(config, 128)


def test_hisparse_preserves_native_lifecycle_and_mx_selector():
    assert Glm53HiSparseSFABackend.get_builder_cls() is AscendHiSparseMetadataBuilder
    impl = Glm53HiSparseSFABackend.get_impl_cls()
    assert issubclass(impl, AscendHiSparseImpl)
    assert impl._sfa_preprocess_prolog_v3 is AscendHiSparseImpl._sfa_preprocess_prolog_v3
    assert impl._execute_sparse_flash_attention_process is AscendHiSparseImpl._execute_sparse_flash_attention_process
    assert impl._execute_fused is AscendHiSparseImpl._execute_fused
    layer = impl.__new__(impl)
    plan = object()
    metadata = SimpleNamespace(topk_selector=plan)
    layer._mx_indexer = True
    layer._prepare_indexer_metadata(metadata, None)
    assert metadata.topk_selector is plan
    layer._mx_indexer = False
    layer._fused_plan = None
    layer._fused_enabled = False
    layer._prepare_indexer_metadata(metadata, None)
    assert metadata.topk_selector is plan
    layer._fused_enabled = True
    layer._prepare_indexer_metadata(metadata, None)
    assert metadata.topk_selector is None


@pytest.mark.parametrize("consumer", [False, True])
def test_native_leader_never_changes_prefill(monkeypatch, consumer):
    monkeypatch.setenv("GLM53_FI_NATIVE_LEADER", "1")
    monkeypatch.setattr(AscendHiSparseImpl, "__init__", lambda self: None)
    load, paged = Mock(), Mock()
    monkeypatch.setattr(hisparse.catlass, "load_op", load)
    monkeypatch.setattr(hisparse, "get_qsfa_kernel", paged)
    layer = Glm53HiSparseImpl.__new__(Glm53HiSparseImpl)
    layer.vllm_config = SimpleNamespace(kernel_config=SimpleNamespace(sparse_indexer_topk_backend="auto"))
    layer._fused_enabled, layer.enable_sparse_sfa_c8 = False, True
    layer.is_kv_consumer, layer.is_kv_producer = consumer, True
    layer.ascend_hisparse_cache_handle = Mock()
    layer.__init__()
    load.assert_not_called()
    paged.assert_not_called()
    layer.ascend_hisparse_cache_handle.enable_gather_plan.assert_not_called()
    assert layer._qsfa_op is layer._qsfa_gather is None


@pytest.mark.parametrize("native_leader", [True, False])
@pytest.mark.parametrize("leader", [True, False])
@pytest.mark.parametrize("backend,fused", [("auto", False), ("auto", True), ("flashinfer", False)])
def test_hisparse_qsfa_preserves_copy_sfa_ownership(monkeypatch, backend, fused, leader, native_leader):
    monkeypatch.setenv("GLM53_FI_NATIVE_LEADER", str(int(native_leader)))
    monkeypatch.setattr(AscendHiSparseImpl, "__init__", lambda self: None)
    monkeypatch.setattr(hisparse, "get_current_hardware_profile", Mock())
    load, paged = Mock(), Mock()
    monkeypatch.setattr(hisparse.catlass, "load_op", load)
    monkeypatch.setattr(hisparse, "get_qsfa_kernel", paged)
    layer = Glm53HiSparseImpl.__new__(Glm53HiSparseImpl)
    layer.vllm_config = SimpleNamespace(kernel_config=SimpleNamespace(sparse_indexer_topk_backend=backend))
    layer._fused_enabled, layer.enable_sparse_sfa_c8 = fused, True
    layer.is_kv_consumer, layer.is_kv_producer = True, False
    layer.c8_cache_dtype, layer.num_heads, layer.topk = mx.FP8, 8, 2048
    layer.index_group_index, layer.ascend_hisparse_cache_handle = int(not leader), Mock()
    layer.__init__()
    enabled = not fused and not (leader and native_leader)
    assert paged.called is enabled
    assert load.called is (enabled and leader)
    assert (layer._qsfa_op is not None) is enabled
    assert (layer._qsfa_gather is not None) is (enabled and leader)
    assert layer.ascend_hisparse_cache_handle.enable_gather_plan.called is (enabled and leader)


@pytest.mark.parametrize("mapped", [False, True])
def test_native_indexer_qsfa_preserves_interleaved_pages_and_holes(monkeypatch, mapped):
    monkeypatch.setattr(AscendHiSparseImpl, "__init__", lambda self: None)
    monkeypatch.setattr(hisparse, "get_current_hardware_profile", Mock())
    monkeypatch.setattr(hisparse.catlass, "_supported_query", lambda q, rope: True)
    kernel = Mock(return_value=(torch.empty(1, 64, 512), None))
    monkeypatch.setattr(hisparse, "get_qsfa_kernel", lambda: kernel)
    layer = Glm53HiSparseImpl.__new__(Glm53HiSparseImpl)
    layer.vllm_config = SimpleNamespace(kernel_config=SimpleNamespace(sparse_indexer_topk_backend="auto"))
    layer._fused_enabled, layer.enable_sparse_sfa_c8 = False, True
    layer.is_kv_consumer, layer.is_kv_producer = True, False
    layer.c8_cache_dtype, layer.num_heads, layer.topk = mx.FP8, 64, 2048
    layer.index_group_index, layer.scale = 1, 0.125
    layer.__init__()
    # An MXFP4 projection must skip the MXFP8 adapter without disabling
    # attention on the resulting BF16 query and FP8 main cache.
    projection = object.__new__(AscendW4A4MXFP4DynamicLinearMethod)
    layer.fused_qkv_a_proj = SimpleNamespace(quant_method=SimpleNamespace(quant_method=projection))
    assert layer._fused_preprocess_type() is None
    # Page 1 starts at physical row 256 relative to this layer's first page.
    cache = torch.empty(4, 128, 656, dtype=mx.FP8)[1::2]
    slots = torch.full((1, 2048), -1, dtype=torch.int32)
    slots[0, :4] = torch.tensor([127, -1, 258 if mapped else 130, 127])
    q = torch.empty(1, 64, 576, dtype=torch.bfloat16)
    layer._attention_physical(q[..., :512], q[..., 512:], cache, slots, indices_are_mapped=mapped, lengths=(1, 1))
    _, pages_kv, indices, table, _ = kernel.call_args.args
    assert kernel.call_args.kwargs["backend"] == "catlass_dsl"
    assert pages_kv.data_ptr() == cache.data_ptr()
    assert table[0, :4].tolist() == [0, -1, 2, 0]
    assert indices[0, [0, 2, 3]].tolist() == [127, 258, 511]


def test_hisparse_overlap_choice_stays_local(monkeypatch):
    layer = Glm53HiSparseImpl.__new__(Glm53HiSparseImpl)
    layer.index_group_index, layer._qsfa_op = 0, Mock()
    metadata = SimpleNamespace(c8_overlap=True, num_prefills=0)
    monkeypatch.setattr(AscendHiSparseImpl, "forward", lambda self, *args: args[3])
    assert not layer.forward("main", None, None, metadata).c8_overlap
    layer._qsfa_gather = Mock()
    assert layer.forward("main", None, None, metadata) is metadata
    metadata.num_prefills = 1
    assert not layer.forward("main", None, None, metadata).c8_overlap
    assert metadata.c8_overlap


def test_hisparse_pending_refill_runs_once(monkeypatch):
    layer = Glm53HiSparseImpl.__new__(Glm53HiSparseImpl)
    layer.index_group_index, layer.scale = 0, 0.125
    layer._qsfa_gather, layer._qsfa_op = Mock(), Mock()
    native, paged = Mock(), Mock()
    monkeypatch.setattr(AscendHiSparseImpl, "_attention_physical", native)
    monkeypatch.setattr(hisparse.catlass, "try_qsfa", paged)
    slots = torch.zeros(2, 2048, dtype=torch.int32)
    plan = torch.arange(2 * gather_plan_width(2048), dtype=torch.int32).view(2, -1)
    host = Mock()

    def run():
        return layer._attention_physical(
            Mock(), Mock(), Mock(), slots, lengths=(1, 1), indices_are_mapped=True, overlap_inputs=(plan, host)
        )

    assert run() is layer._qsfa_gather.return_value
    native.assert_not_called()
    layer._qsfa_gather.return_value = None
    assert run() is native.return_value
    prefix, forwarded_host = native.call_args.kwargs["overlap_inputs"]
    assert prefix.shape == (2, 2048 + HOST_PLAN_BITMAP_WORDS)
    assert prefix.is_contiguous() and prefix.data_ptr() == plan.data_ptr()
    assert forwarded_host is host
    layer._qsfa_gather.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        run()
    native.assert_called_once()
    paged.assert_not_called()
    # A follower has already waited for its dedicated swap event.
    layer.index_group_index, layer._qsfa_gather = 1, None
    assert run() is paged.return_value


def test_mla_reuses_only_current_layer_slot_storage(monkeypatch):
    layer = SimpleNamespace(layer_name="layer")
    original = torch.tensor([[19], [-1], [4]], dtype=torch.int32)
    converted = original.long()
    step = SimpleNamespace(kv_slots_i64=(original, converted))
    context = SimpleNamespace(attn_metadata={layer.layer_name: step})
    monkeypatch.setattr(mla, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(mla, "get_forward_context", lambda: context)

    slots = converted.view(-1)
    reused = mla._int32_slots(mla._step_metadata(layer), slots)
    assert reused.data_ptr() == original.data_ptr()
    torch.testing.assert_close(reused, original.view(-1))

    for other in (slots.clone(), slots[:2], slots[::2]):
        result = mla._int32_slots(step, other)
        assert result.data_ptr() != original.data_ptr()
        torch.testing.assert_close(result, other.int())

    context.attn_metadata = {"other": step}
    assert mla._int32_slots(mla._step_metadata(layer), slots).data_ptr() != original.data_ptr()

    # Sharing a pointer and length is insufficient for a strided view.
    converted = torch.arange(6, dtype=torch.int64)
    context.attn_metadata = {layer.layer_name: SimpleNamespace(kv_slots_i64=(original.view(-1), converted[:3]))}
    torch.testing.assert_close(mla._int32_slots(mla._step_metadata(layer), converted[::2]), converted[::2].int())


def test_mla_casts_native_int64_slots_without_forward_context(monkeypatch):
    monkeypatch.setattr(mla, "is_forward_context_available", lambda: False)
    slots = torch.tensor([19, -1, 4], dtype=torch.int64)
    torch.testing.assert_close(mla._int32_slots(mla._step_metadata(None), slots), slots.int())


@pytest.fixture
def mla_inputs():
    scales = tuple(torch.zeros(1) for _ in mla.SCALE_NAMES)
    layer = SimpleNamespace(**dict(zip(mla.SCALE_NAMES, scales)))
    layer.weight_dq = layer.weight_uq_qr = layer.W_UK_T = layer.weight_dkv_kr = torch.empty(1)
    layer.q_a_layernorm = layer.kv_a_layernorm = SimpleNamespace(weight=torch.empty(1))
    rope = torch.empty(1, 64)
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
    return layer, scales, kwargs


@pytest.mark.parametrize(
    "role,heads,planned,packed",
    [
        ("P", 64, True, True),
        ("P", 8, True, False),
        ("P", 64, False, False),
        ("D", 64, True, False),
        ("MTP", 64, True, False),
    ],
)
def test_mla_packs_only_for_prefill_qsfa(monkeypatch, mla_inputs, role, heads, planned, packed):
    layer, scales, kwargs = mla_inputs
    layer.local_num_heads, layer.kv_lora_rank, layer.qk_rope_head_dim = heads, 512, 64
    kernel = Mock(return_value=(torch.empty(1, heads, 512), None))
    plan = FlashInferQSFA(1, Mock(), Mock(), None, kernel)
    monkeypatch.setattr(mla, "_step_metadata", lambda _: SimpleNamespace(qsfa=plan if planned else None))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    query = torch.randn(1, heads, 576, dtype=torch.bfloat16)
    outputs = (query, torch.empty(0)) if packed else (query[..., :512].clone(), query[..., 512:].clone())
    op = Mock(return_value=(*outputs, kwargs["kv_cache"], kwargs["kr_cache"], None, None, None))
    q, rope, *_ = mla.Adapter(op, role, (), scales, False)(layer, Mock(), **kwargs)
    assert op.call_args.kwargs["query_layout"] == int(packed)
    if packed:
        plan.run(q, rope, kwargs["kv_cache"], torch.zeros(1, 1, 2048, dtype=torch.int32), 1.0)
        actual = kernel.call_args.args[0]
        assert actual.data_ptr() == query.data_ptr()
        torch.testing.assert_close(actual, query)
    else:
        assert q is outputs[0] and rope is outputs[1]


@pytest.mark.parametrize("index,packed", [(0, False), (1, True)])
def test_mla_packed_hisparse_follower(monkeypatch, mla_inputs, index, packed):
    layer, scales, kwargs = mla_inputs
    layer.index_group_index, layer._qsfa_op = index, Mock()
    layer.local_num_heads, layer.kv_lora_rank, layer.qk_rope_head_dim = 64, 512, 64
    monkeypatch.setattr(mla, "_step_metadata", lambda _: None)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    query = torch.randn(3, 64, 576, dtype=torch.bfloat16)[1:]
    split = (query, torch.empty(0)) if packed else (query[..., :512].clone(), query[..., 512:].clone())
    op = Mock(return_value=(*split, kwargs["kv_cache"], kwargs["kr_cache"], None, None, None))
    q, rope, *_ = mla.Adapter(op, "D", (), scales, False)(layer, Mock(), **kwargs)
    assert op.call_args.kwargs["query_layout"] == int(packed)
    actual = hisparse.catlass._pack_query(q, rope, reuse_views=True)
    assert (actual.data_ptr() == query.data_ptr()) == packed
    torch.testing.assert_close(actual, query)
    # Separate tensors may have the same strides and relative offsets.
    other = query.clone()[..., 512:]
    actual = hisparse.catlass._pack_query(q, other, reuse_views=True)
    assert actual.data_ptr() != query.data_ptr()
    torch.testing.assert_close(actual, query)


def test_mla_resident_writes_skip_gaps_and_refresh_slots(monkeypatch, mla_inputs):
    layer, scales, kwargs = mla_inputs
    layer.ascend_hisparse_cache_handle = object()
    layer.q_a_layernorm.weight = torch.nn.Parameter(torch.ones(1))
    contexts = [SimpleNamespace(attn_metadata=None)]
    monkeypatch.setattr(mla, "get_forward_context", lambda: contexts[0])
    monkeypatch.setattr(mla, "is_forward_context_available", lambda: True)
    npu = SimpleNamespace(
        is_current_stream_capturing=lambda: False, current_stream=lambda: SimpleNamespace(npu_stream=2)
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    storage = torch.zeros((714, 656), dtype=torch.uint8)
    kv = storage[5:].view(mx.FP8).as_strided((2, 128, 1, 656), (576 * 656, 656, 656, 1))
    slots = torch.tensor([0, 127, 128, 255, -1, 256])
    kwargs.update(kv_cache=kv, cache_index=slots, token_x=torch.empty(6, 6144))
    seen = []

    def kernel(*args, **options):
        cache, kr, ids = args[9:12]
        assert not args[5].requires_grad and args[5].data_ptr() == layer.q_a_layernorm.weight.data_ptr()
        assert cache.is_contiguous() and cache.data_ptr() == kv.data_ptr()
        seen.append(ids)
        cache.view(torch.uint8).view(-1, 656)[ids[ids >= 0].long()] = 1
        return None, None, cache, kr, None, None, None

    native = Mock()
    adapter = mla.Adapter(kernel, "D", (), scales, False)
    for _ in range(2):
        adapter(layer, native, **kwargs)
    assert seen[0] is seen[1]
    assert seen[0].tolist() == [0, 127, 576, 703, -1, -1]
    assert storage.any(dim=1).nonzero().flatten().tolist() == [5, 132, 581, 708]
    contexts[0] = SimpleNamespace(attn_metadata=None)
    slots.fill_(129)
    adapter(layer, native, **kwargs)
    assert seen[-1].tolist() == [577] * 6
    native.assert_not_called()
    for role in ("P", "MTP"):
        assert mla.Adapter(kernel, role, (), scales, False)(layer, native, **kwargs) is native.return_value


@pytest.mark.parametrize("stage", ["replaced_scale", "cold_capture", "launch"])
def test_mla_only_falls_back_before_launch(stage, monkeypatch, mla_inputs):
    layer, scales, kwargs = mla_inputs
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: stage == "cold_capture"), raising=False
    )
    monkeypatch.setattr(mla, "is_forward_context_available", lambda: False)
    op = Mock(side_effect=RuntimeError("kernel launch failed"))
    adapter = mla.Adapter(op, "D", (), scales, stage == "cold_capture")
    if stage == "replaced_scale":
        layer.weight_dq_scale = layer.weight_dq_scale.clone()
    native = Mock()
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

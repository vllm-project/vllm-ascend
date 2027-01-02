# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from vllm.config import AttentionConfig, CUDAGraphMode
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend import utils
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention import dsa_v41, dsa_v41_flashmla
from vllm_ascend.attention.context_parallel import dsa_cp, dsa_v41_cp
from vllm_ascend.models.deepseek_v41 import cache_config, input_projections, model
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DSDynamicLinearMethod


@pytest.mark.parametrize("use_flashmla", [False, True])
def test_flashmla_epoch_is_created_before_the_compiled_backbone(monkeypatch, use_flashmla):
    # The CPU suite exposes a mock NPU, but Dynamo cannot query its streams.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_attention_state = model.DeepseekV41SharedAttentionState(None, None)

        @torch.compile(fullgraph=True, backend="eager")
        def forward(self, input_ids, *args, **kwargs):
            self.shared_attention_state.reset()
            return input_ids + 1

    backbone = Backbone()
    wrapper = model.AscendDeepseekV41LLMForCausalLM
    target = wrapper.__new__(wrapper)
    torch.nn.Module.__init__(target)
    target.model = backbone
    target.use_flashmla = use_flashmla
    previous = backbone.shared_attention_state.flashmla_prefill_epoch
    for _ in range(2):
        torch.testing.assert_close(target(torch.tensor([1]), None), torch.tensor([2]))
        epoch = backbone.shared_attention_state.flashmla_prefill_epoch
        assert (epoch is not previous) is use_flashmla
        previous = epoch


def test_flashmla_prefill_qkv_uses_the_prefill_quantizer(monkeypatch):
    quantize = object()
    weight, scale = object(), object()
    attn = SimpleNamespace(
        flashmla_prefill_qkv=True,
        packed_qkv_weight=weight,
        packed_qkv_scale=scale,
        dsa_attn=SimpleNamespace(
            dsa_attn=SimpleNamespace(impl=SimpleNamespace(cv_wq_a=SimpleNamespace(quantize=quantize)))
        ),
    )
    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    rows = torch.empty((16385, 1), dtype=torch.bfloat16)
    metadata = SimpleNamespace(swa=SimpleNamespace(num_prefills=2))
    project = Mock(return_value=(object(), object()))
    monkeypatch.setattr(input_projections, "project_qkv", project)
    assert impl._project_prefill_qkv(attn, rows, metadata) is project.return_value
    project.assert_called_once_with(rows, weight, scale, prefill_quantize=quantize)
    project.reset_mock()
    attn.flashmla_prefill_qkv = False
    assert impl._project_prefill_qkv(attn, rows, metadata) is None
    project.assert_not_called()


@pytest.mark.parametrize("published", [False, True])
def test_native_draft_decode_write_uses_published_rows(published):
    """The fused writer must take its coordinates from the published decode rows."""
    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    calls = []
    impl.kv_ops = SimpleNamespace(
        idle_dp_step=lambda: False,
        fused_norm_rope_write=lambda *args: calls.append(args),
    )
    decode_rows = None
    write_slots = None
    if published:
        decode_rows = (
            torch.zeros(2, 2, dtype=torch.int32),
            torch.tensor([5, 6], dtype=torch.int32),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.int32),
        )
        write_slots = torch.tensor([7, 8], dtype=torch.int32)
    attn = SimpleNamespace(
        is_native_flashmla_draft=True,
        dsa_attn=SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=torch.empty(1))),
        kv_norm=SimpleNamespace(weight=torch.ones(4)),
        rotary_emb=SimpleNamespace(flashmla_rope_table=torch.zeros(16, 64)),
    )
    metadata = SimpleNamespace(
        flashmla_decode_rows=decode_rows,
        flashmla_write_slots=write_slots,
        flat_slot_mapping=torch.tensor([11, 12], dtype=torch.int64),
    )
    latent = torch.zeros(2, 4, dtype=torch.bfloat16)
    stale_positions = torch.tensor([99, 100], dtype=torch.int64)

    if not published:
        # Falling back to the per-step tensors would resurrect the stale-pointer bug.
        with pytest.raises(RuntimeError, match="must publish flashmla_decode_rows"):
            impl._write_decode_swa(attn, metadata, latent, stale_positions)
        assert calls == []
        return

    impl._write_decode_swa(attn, metadata, latent, stale_positions)

    assert len(calls) == 1
    cache, slots, values, norm, positions, rope_table = calls[0]
    assert cache is attn.dsa_attn.swa_cache_layer.kv_cache
    assert write_slots is not None and decode_rows is not None
    assert slots.data_ptr() == write_slots.data_ptr()
    assert positions.data_ptr() == decode_rows[1].data_ptr()
    assert values is latent
    assert norm is attn.kv_norm
    assert rope_table is attn.rotary_emb.flashmla_rope_table


@pytest.mark.parametrize(
    ("has_weights", "prefills", "use_pcp", "eligible"),
    [(True, 0, False, True), (True, 1, False, False), (False, 0, False, False), (True, 0, True, False)],
)
def test_megamhc_reuses_loaded_flashmla_decode_projection(monkeypatch, has_weights, prefills, use_pcp, eligible):
    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    swa = SimpleNamespace(num_actual_tokens=7, num_actual_reqs=1, num_reqs=1, num_decodes=1, num_prefills=prefills)
    monkeypatch.setattr(impl, "_get_layer_metadata", lambda _: SimpleNamespace(swa=swa))
    monkeypatch.setattr(model, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(model, "get_forward_context", lambda: SimpleNamespace(attn_metadata={}))
    attn = SimpleNamespace(v41_impl=impl)
    if has_weights:
        attn.packed_qkv_weight = torch.empty(0)
    decoder = object.__new__(model.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(decoder)
    decoder.use_sequence_parallel = False
    decoder.use_pcp = use_pcp
    decoder.self_attn = attn

    x = torch.empty(7, 4, dtype=torch.bfloat16)
    assert decoder._can_emit_packed_attention_input(x) is eligible


@pytest.mark.parametrize("path", ["parent", "parent_callback", "projected"])
def test_flashmla_multistream_finishes_swa_before_compressed_cache(monkeypatch, path):
    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    impl.multistream_dsv4_dsa_overlap = True
    impl.role = SimpleNamespace(is_index_source=False)
    hidden = torch.ones(1, 4)
    q = torch.ones(1, 1, 4)
    projected = (hidden, hidden) if path == "projected" else None
    swa = SimpleNamespace(num_actual_tokens=1, num_decodes=0, global_metadata=None, positions=None)
    metadata = SimpleNamespace(swa=swa, rope=lambda *_: (None, None))
    effects = Mock()
    effects.indexer.return_value = None
    parent_qkv = Mock(return_value=(q, hidden, effects.finish if path == "parent_callback" else None))
    monkeypatch.setattr(dsa_v41.AscendDSAV41Impl, "_multistream_qkv", parent_qkv)
    monkeypatch.setattr(impl, "_fused_qkv", lambda *_: None)
    monkeypatch.setattr(impl, "_project_prefill_qkv", lambda *_: projected)
    monkeypatch.setattr(impl, "_prepare_indexer_inputs", effects.indexer)
    monkeypatch.setattr(impl, "_prepare_compressed_cache", effects.compress)
    monkeypatch.setattr(impl, "_write_swa_cache", effects.write)

    attn = SimpleNamespace(rotary_emb=SimpleNamespace(layername="test"))
    if projected is not None:
        stream = Mock()
        monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)
        monkeypatch.setattr(dsa_v41_flashmla, "dsv4_dsa_overlap_stream", Mock())
        monkeypatch.setattr(dsa_v41_flashmla, "npu_stream_switch", lambda _: nullcontext())
        monkeypatch.setattr(impl, "_write_swa_cache_on_main_stream", lambda *_: True)
        impl.supports_fused_q_norm = False
        monkeypatch.setattr(type(impl), "_apply_rotary", staticmethod(lambda *_: None))
        wq_b = SimpleNamespace(quantize=lambda qr: (qr, None), matmul=Mock(return_value=q.flatten(1)))
        attn.dsa_attn = SimpleNamespace(dsa_attn=SimpleNamespace(impl=SimpleNamespace(cv_wq_b=wq_b)))
        attn.wq_b = SimpleNamespace(bias=None)
        attn.head_dim = 4
        attn.q_norm = attn.kv_norm = torch.nn.Identity()

    actual_q, _ = impl._preprocess(attn, hidden, metadata, metadata)

    torch.testing.assert_close(actual_q, q)
    expected = ["indexer", "compress"]
    if path == "parent_callback":
        expected.insert(0, "finish")
    elif path == "projected":
        expected.insert(0, "write")
    assert [call[0] for call in effects.mock_calls] == expected
    assert parent_qkv.call_count == (0 if projected is not None else 1)


@pytest.mark.parametrize(
    ("cache_dtype", "backend", "pcp", "dcp", "role", "impl_cls", "swa_bytes", "long_bytes"),
    [
        ("auto", None, 1, 1, "kv_producer", dsa_v41.AscendDSAV41Impl, 544, 320),
        ("auto", None, 2, 1, "kv_producer", dsa_v41_cp.AscendDSAV41PCPImpl, 544, 320),
        ("auto", None, 2, 2, "kv_producer", dsa_v41_cp.AscendDSAV41PCPImpl, 544, 320),
        ("auto", None, 2, 1, "kv_consumer", dsa_v41_cp.AscendDSAV41PCPImpl, 544, 320),
        ("auto", None, 2, 1, "kv_both", dsa_v41_cp.AscendDSAV41PCPImpl, 544, 320),
        ("auto", None, 2, 1, None, dsa_v41_cp.AscendDSAV41PCPImpl, 544, 320),
        ("auto", "FLASHMLA_MEGA_ATTN_DSV41", 1, 1, None, dsa_v41_flashmla.AscendDSAV41FlashMLAImpl, 528, 288),
        ("auto", "FLASHMLA_MEGA_ATTN_DSV41", 2, 1, None, dsa_v41_flashmla.AscendDSAV41FlashMLAPCPImpl, 528, 288),
        ("auto", "FLASHMLA_MEGA_ATTN_DSV41", 3, 1, None, dsa_v41_flashmla.AscendDSAV41FlashMLAPCPImpl, 528, 288),
        ("auto", "FLASHMLA_MEGA_ATTN_DSV41", 4, 1, None, dsa_v41_flashmla.AscendDSAV41FlashMLAPCPImpl, 528, 288),
        ("auto", "FLASHMLA_MEGA_ATTN_DSV41", 8, 1, None, dsa_v41_flashmla.AscendDSAV41FlashMLAPCPImpl, 528, 288),
        ("bfloat16", None, 4, 1, None, dsa_v41_cp.AscendDSAV41PCPImpl, 1024, 1024),
        ("int8_swa_bf16", None, 4, 1, None, dsa_v41_cp.AscendDSAV41PCPImpl, 1024, 544),
    ],
)
def test_v41_attention_config_selects_backend_and_cache_layout(
    monkeypatch, cache_dtype, backend, pcp, dcp, role, impl_cls, swa_bytes, long_bytes
):
    from vllm.config import CacheConfig, KVTransferConfig

    if TYPE_CHECKING or not utils.vllm_version_is("0.36.0"):
        from vllm.v1.worker.gpu.cp_utils import check_attention_cp_compatibility
    else:
        from vllm.v1.worker.cp_utils import check_attention_cp_compatibility

    from vllm_ascend.models.layer.attention import layer as dsa_layer
    from vllm_ascend.ops import dsa

    vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(backend=backend),
        cache_config=CacheConfig(block_size=128, cache_dtype=cache_dtype, enable_prefix_caching=False),
        model_config=SimpleNamespace(max_model_len=4096, architecture="DeepseekV41ForCausalLM", dtype=torch.bfloat16),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "MooncakeConnectorV2", "kv_role": role},
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": role,
                        "kv_connector_extra_config": {"use_layerwise": True},
                    },
                ],
            },
        )
        if role
        else None,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
        compilation_config=SimpleNamespace(static_forward_context={}, cudagraph_mode=CUDAGraphMode.NONE),
        additional_config={},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=dcp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=128,
            use_sequence_parallel_moe=False,
        ),
    )
    config = SimpleNamespace(
        hidden_size=64,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=8,
        rms_norm_eps=1e-6,
        rope_theta=10000,
        compress_rope_theta=10000,
        rope_parameters={"factor": 1.0, "beta_fast": 32, "beta_slow": 1},
        head_dim=512,
        num_attention_heads=64,
        qk_rope_head_dim=64,
        num_hidden_layers=2,
        compress_ratios=(2, 2),
        kv_source_layer_ids=(0, 1),
        index_source_layer_ids=(0,),
        engram_layer_ids=(),
        candidate_source_layer_id=0,
        candidate_topk_blocks=32,
        candidate_block_size=128,
        index_topk=128,
        sliding_window=128,
    )
    ascend_config = SimpleNamespace(
        finegrained_tp_config=SimpleNamespace(oproj_tensor_parallel_size=1),
        enable_pcp_o_proj_weight_sharding=True,
        multistream_dsv4_dsa_overlap=False,
    )
    monkeypatch.setattr(model, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(dsa_v41, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(dsa_v41_flashmla, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(dsa_v41_flashmla, "uses_a5_packed_cache", lambda: cache_dtype == "auto")
    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: cache_dtype == "auto")
    monkeypatch.setattr(model, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(model.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: None)
    monkeypatch.setattr(model, "DeepseekV41Compressor", lambda *_: None)
    monkeypatch.setattr(dsa_v41_cp, "is_pcp_enabled", lambda: pcp > 1)

    # Use the real target, wrapper, inner attention and cache constructors; stub weight and device allocation.
    for name in (
        "ReplicatedLinear",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "RMSNorm",
        "ComplexExpRotaryEmbedding",
    ):
        monkeypatch.setattr(model, name, lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: dcp)
    monkeypatch.setattr(dsa, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(dsa_layer, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(dsa_layer, "_init_kv_cache_quant", lambda *args: None)
    projector = SimpleNamespace(
        support_fp8_attention=True,
        wo_a=SimpleNamespace(weight_scale=torch.ones(1)),
        n_local_groups=8,
        need_to_return_lse_for_decode=False,
    )
    monkeypatch.setattr(dsa_layer.AscendDSASWABackend, "get_impl_cls", lambda: lambda **kw: projector)
    # Skip the bundled library load in the CPU test, preserving base implementation setup.
    monkeypatch.setattr(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl, "__init__", dsa_v41.AscendDSAV41Impl.__init__)
    prefix = "model.layers.1.self_attn"
    layer = model.DeepseekV41Attention(vllm_config, config, cache_config=vllm_config.cache_config, prefix=prefix)
    context = vllm_config.compilation_config.static_forward_context
    swa = layer.dsa_attn.swa_cache_layer
    assert context[prefix] is layer.dsa_attn
    assert context[f"{prefix}.v41_attn"] is layer
    assert context[f"{prefix}.swa_cache"] is swa
    assert context[f"{prefix}.long_kv_cache"] is layer.long_kv_cache
    assert layer.dsa_attn.dsa_attn.impl is projector
    if cache_dtype in ("bfloat16", "int8_swa_bf16"):
        from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkAttention

        assert layer.long_kv_cache.spec.dtype == (torch.int8 if cache_dtype == "int8_swa_bf16" else torch.bfloat16)
        assert swa.spec.dtype == torch.bfloat16
        assert layer.dsa_attn.dsa_attn.kv_cache_dtype == "bfloat16"
        draft = DeepseekV41DSparkAttention(
            vllm_config=vllm_config,
            config=config,
            cache_config=vllm_config.cache_config,
            prefix="draft.layers.0.self_attn",
        )
        assert draft.dsa_attn.swa_cache_layer.get_kv_cache_config(vllm_config).spec.dtype == torch.bfloat16
        assert vllm_config.cache_config.cache_dtype == cache_dtype
    if pcp > 1 and dcp > 1 and role == "kv_producer":
        assert f"{prefix}.attn" not in context
        check_attention_cp_compatibility(vllm_config)
    else:
        assert context[f"{prefix}.attn"] is layer.dsa_attn.dsa_attn
    assert type(layer.v41_impl) is impl_cls
    assert swa.spec.head_size * swa.spec.dtype.itemsize == swa_bytes
    long_spec = layer.long_kv_cache.spec
    assert long_spec.head_size * long_spec.dtype.itemsize == long_bytes
    if backend is None:
        assert swa.get_attn_backend() is dsa_v41.DeepseekV41SWABackend
        assert layer.long_kv_cache.get_attn_backend() is dsa_v41.DeepseekV41AttentionBackend
    else:
        from vllm_ascend.attention.dsa_v41_flashmla_metadata import FlashMLALongBackend, FlashMLASWABackend

        assert swa.get_attn_backend() is FlashMLASWABackend
        assert layer.long_kv_cache.get_attn_backend() is FlashMLALongBackend


@pytest.mark.parametrize(
    ("role", "recompute", "fused"),
    [
        (None, False, False),
        ("kv_producer", True, False),
        ("kv_both", True, False),
        ("kv_consumer", False, False),
        ("kv_consumer", True, True),
    ],
)
def test_flashmla_configures_single_wo_layout_only_on_recompute_decode(monkeypatch, role, recompute, fused):
    transfer = (
        None
        if role is None
        else SimpleNamespace(
            is_kv_consumer=role in ("kv_consumer", "kv_both"),
            is_kv_producer=role in ("kv_producer", "kv_both"),
        )
    )
    config = SimpleNamespace(kv_transfer_config=transfer)
    monkeypatch.setattr(
        utils,
        "get_ascend_config",
        lambda: SimpleNamespace(scheduler_config=SimpleNamespace(recompute_scheduler_enable=recompute)),
    )
    scheme = object.__new__(AscendW8A8MXFP8DSDynamicLinearMethod)
    scheme.quant_method = None
    scheme.block_size = 32
    wo_a_method = AscendLinearMethod(scheme)
    wo_b_method = AscendLinearMethod(scheme)
    projector = SimpleNamespace(
        support_fp8_attention=True,
        wo_a=SimpleNamespace(weight_scale=object(), quant_method=wo_a_method),
        wo_b=SimpleNamespace(quant_method=wo_b_method),
        n_local_groups=8,
    )

    dsa_v41_flashmla.AscendDSAV41FlashMLAImpl.configure_output_projection(projector, config)

    for layer, original in ((projector.wo_a, wo_a_method), (projector.wo_b, wo_b_method)):
        assert getattr(layer, "_flashmla_fused_wo", False) is fused
        assert (layer.quant_method is not original) is fused
        assert layer.quant_method.quant_method is original.quant_method


def test_flashmla_wo_projection_consumes_packed_activation_scale(monkeypatch):
    values = torch.zeros((1, 1, 64), dtype=torch.uint8).view(torch.float8_e4m3fn)
    packed_scale = torch.tensor([[[0x4140]]], dtype=torch.int16)
    weight = torch.empty((1, 64, 8))
    weight_scale = torch.tensor([0x42, 0x43], dtype=torch.uint8)
    wo_a_output = torch.ones((1, 1, 8))
    wo_a_matmul = Mock(return_value=wo_a_output)
    wo_b = Mock(return_value=torch.ones((1, 4)))
    projector = SimpleNamespace(wo_a=SimpleNamespace(weight=weight, weight_scale=weight_scale), wo_b=wo_b)
    monkeypatch.setattr(dsa_v41_flashmla.torch_npu, "npu_transpose_quant_batchmatmul", wo_a_matmul, raising=False)

    assert dsa_v41_flashmla.project_wo_from_fp8(projector, values, packed_scale) is wo_b.return_value
    args, kwargs = wo_a_matmul.call_args
    assert args[0] is values and args[1] is weight
    assert kwargs["group_sizes"] == (0, 0, 32)
    torch.testing.assert_close(
        kwargs["x1_scale"].view(torch.uint8), torch.tensor([[[[0x40, 0x41]]]], dtype=torch.uint8)
    )
    torch.testing.assert_close(kwargs["x2_scale"].view(torch.uint8), weight_scale)
    torch.testing.assert_close(wo_b.call_args.args[0], wo_a_output.flatten(1))


@pytest.mark.parametrize(("fused", "num_prefills"), [(True, 0), (True, 1), (False, 0), (False, 1)])
def test_flashmla_forward_uses_wo_layout_for_the_worker(monkeypatch, fused, num_prefills):
    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    context = SimpleNamespace(attn_metadata=object(), cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(dsa_v41_flashmla, "get_forward_context", lambda: context)
    monkeypatch.setattr(dsa_v41_flashmla, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(dsa_v41_flashmla, "maybe_save_kv_layer_to_connector", Mock())
    project = Mock()
    monkeypatch.setattr(dsa_v41_flashmla, "project_wo", project)
    rows = torch.ones((1, 1, 8))
    project_fp8 = Mock(return_value=rows.flatten(1))
    monkeypatch.setattr(dsa_v41_flashmla, "project_wo_from_fp8", project_fp8)
    swa = SimpleNamespace(
        num_actual_tokens=1,
        num_actual_reqs=1,
        num_prefills=num_prefills,
        num_decodes=1 - num_prefills,
        is_runtime_idle_dp=False,
    )
    impl._get_layer_metadata = Mock(return_value=SimpleNamespace(swa=swa, positions=torch.arange(1)))
    impl.kv_ops = SimpleNamespace()
    impl.role = SimpleNamespace(has_long_context=False)
    impl._prepare_inputs_and_caches = Mock(return_value=(rows, None))
    impl._select_sparse_indices = Mock(return_value=None)
    impl._decode = Mock(return_value=(rows, None))
    impl._prefill = Mock()
    projector = SimpleNamespace(wo_a=SimpleNamespace(_flashmla_fused_wo=fused))
    attn = SimpleNamespace(
        v41_layer_name="layer",
        dsa_attn=SimpleNamespace(
            dsa_attn=SimpleNamespace(impl=projector), swa_cache_layer=SimpleNamespace(kv_cache=None)
        ),
    )

    if fused and num_prefills:
        with pytest.raises(RuntimeError, match="decode-only batches"):
            impl.forward(attn, None, rows.flatten(1))
        impl._prepare_inputs_and_caches.assert_not_called()
    else:
        impl.forward(attn, None, rows.flatten(1))
    assert project.call_count == int(fused and not num_prefills)
    assert project_fp8.call_count == int(not fused and not num_prefills)
    assert impl._prefill.call_count == int(not fused and num_prefills)


@pytest.mark.parametrize("ratio, rows", [(1, 128), (2, 64)])
def test_flashmla_cache_specs_keep_storage_rows(monkeypatch, ratio, rows):
    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: True)
    long = cache_config.make_mla_cache_spec(block_size=128, head_size=512, compress_ratio=ratio, use_flashmla=True)
    swa = cache_config.make_swa_cache_spec(
        block_size=128, window_size=128, head_size=512, dtype=torch.bfloat16, cache_dtype="auto", use_flashmla=True
    )
    assert (long.dtype, long.num_states, long.head_size, long.unpadded_page_size_bytes) == (
        torch.uint8,
        rows,
        288,
        rows * 288,
    )
    assert (swa.spec.dtype, swa.spec.head_size, swa.manager_config.params.sliding_window) == (torch.uint8, 528, 128)


@pytest.fixture
def flashmla_decode_impl():
    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    impl.flashmla = SimpleNamespace(decode=object())
    return impl


def test_flashmla_decode_passes_pre_rope_q_and_separate_paged_kv(monkeypatch, flashmla_decode_impl):
    impl = flashmla_decode_impl
    q = torch.ones((1, 64, 512), dtype=torch.bfloat16)
    swa_cache = torch.zeros((4, 128, 1, 528), dtype=torch.uint8)
    long_cache = torch.zeros((4, 64, 1, 288), dtype=torch.uint8)
    qstart = torch.tensor([0, 1], dtype=torch.int32)
    swa = SimpleNamespace(
        num_actual_reqs=1,
        num_reqs=1,
        query_start_loc=qstart,
        block_table=torch.tensor([[2]]),
        ori_sparse_indices=torch.tensor([[[7]]]),
        ori_topk_length=torch.tensor([[1]]),
        flashmla_decode_rows=None,
    )
    long = SimpleNamespace(block_table=torch.tensor([[3]]), query_start_loc=qstart)
    metadata = SimpleNamespace(swa=swa, attention=long)
    selected = torch.tensor([[5]])
    attn = SimpleNamespace(window_size=128)
    positions = torch.tensor([7])
    calls = []

    def build_swa_rows(metadata, indices, lengths, input_positions, long_topk, rows):
        calls.append(("swa", long_topk))
        assert metadata.query_start_loc is qstart and input_positions is positions
        rows[0].fill_(-1)
        rows[0][0, 0] = 263
        rows[1].copy_(input_positions)
        rows[2].zero_()
        rows[3].fill_(long_topk)

    def map_long_rows(indices, lengths, metadata, page_rows, tokens):
        assert tokens == q.shape[0]
        calls.append(("long", page_rows))
        assert metadata.query_start_loc is qstart
        return metadata.block_table * page_rows + indices.reshape(1, 1)

    def fused(kernel, current_attn, query, token_positions, **kwargs):
        assert current_attn is attn and query is q
        torch.testing.assert_close(token_positions, positions.int())
        assert kwargs["k_cache"] is swa_cache and kwargs["extra_k_cache"] is long_cache
        assert kwargs["indices_in_kvcache"][0, 0].item() == 263
        assert kwargs["extra_indices_in_kvcache"].item() == 197
        return query, None

    monkeypatch.setattr(dsa_v41_flashmla, "build_swa_rows", build_swa_rows)
    monkeypatch.setattr(dsa_v41_flashmla, "map_long_rows", map_long_rows)
    impl._call_fused = fused
    assert impl._decode(attn, q, positions, metadata, swa_cache, long_cache, selected, None) == (q, None)
    assert calls == [("swa", 1), ("long", 64)]


def test_flashmla_long_slot_reuse_is_scoped_by_index_and_kv_source(monkeypatch, flashmla_decode_impl):
    impl = flashmla_decode_impl
    impl.role = SimpleNamespace(index_source_layer=4, is_index_source=True)
    q = torch.zeros((1, 1, 1))
    positions = torch.tensor([7], dtype=torch.int32)
    selected = torch.tensor([[5]], dtype=torch.int32)
    slots = torch.tensor([[135]], dtype=torch.int32)
    rows = (slots, positions, torch.tensor([False]), torch.tensor([1], dtype=torch.int32))
    swa = SimpleNamespace(num_actual_reqs=1, num_reqs=1, flashmla_decode_rows=rows, flashmla_long_topk=1)
    long = SimpleNamespace(
        block_table=torch.tensor([[2]]),
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=positions,
        flashmla_row_owner=torch.tensor([0], dtype=torch.int32),
    )
    metadata = SimpleNamespace(swa=swa, attention=long)
    attn = SimpleNamespace(shared_state=SimpleNamespace(flashmla_decode_long_slots={}))
    kv_cache = torch.empty((1, 128, 1, 288), dtype=torch.uint8)
    maps: list[torch.Tensor] = []

    def map_rows(*args):
        result = torch.full_like(slots, len(maps))
        maps.append(result)
        return result

    monkeypatch.setattr(dsa_v41_flashmla, "map_long_rows", map_rows)
    impl._call_fused = lambda *args, **kwargs: kwargs["extra_indices_in_kvcache"]

    def decode(kv_source):
        impl.long_kv_source_prefix = kv_source
        return impl._decode(attn, q, positions, metadata, kv_cache, kv_cache, selected, None)

    first = decode("kv-a")
    impl.role.is_index_source = False
    assert decode("kv-b") is not first
    assert decode("kv-a") is first
    impl.role.is_index_source = True
    assert decode("kv-a") is not first
    impl.role.is_index_source = False
    long.flashmla_row_owner = torch.tensor([-1], dtype=torch.int32)
    assert decode("kv-a") is not first
    assert len(maps) == 4


def test_flashmla_decode_consumes_prebuilt_swa_rows(monkeypatch, flashmla_decode_impl):
    impl = flashmla_decode_impl
    q = torch.zeros((2, 1, 1))
    slots = torch.tensor([[129], [-1]], dtype=torch.int32)
    positions = torch.tensor([1, 0], dtype=torch.int32)
    rows = (slots, positions, torch.tensor([False, True]), torch.zeros(2, dtype=torch.int32))
    metadata = SimpleNamespace(swa=SimpleNamespace(num_actual_reqs=1, num_reqs=2, flashmla_decode_rows=rows))
    cache = torch.zeros((2, 128, 1, 528), dtype=torch.uint8)

    def fused(kernel, _, query, token_positions, **kwargs):
        assert kernel is impl.flashmla.decode and query is q
        torch.testing.assert_close(token_positions, positions)
        torch.testing.assert_close(kwargs["indices_in_kvcache"], slots)
        assert kwargs["extra_k_cache"] is None
        return query, None

    def unexpected_mapping(*args):
        pytest.fail("prebuilt FlashMLA slots must bypass logical-to-physical mapping")

    monkeypatch.setattr(dsa_v41_flashmla, "build_swa_rows", unexpected_mapping)
    impl._call_fused = fused
    assert impl._decode(SimpleNamespace(), q, torch.tensor([1, -1]), metadata, cache, None, None, None) == (q, None)


@pytest.fixture
def flashmla_pcp_config(monkeypatch):
    parallel = SimpleNamespace(
        prefill_context_parallel_size=8,
        pcp_shard_decode_requests=True,
        decode_context_parallel_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        use_sequence_parallel_moe=False,
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        additional_config={
            "multistream_engram_overlap": False,
            "multistream_overlap_shared_expert": False,
            "combine_quant_mode": 4,
        },
        attention_config=SimpleNamespace(
            backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41, sparse_mla_prefill_workspace_factor=None
        ),
        model_config=SimpleNamespace(max_model_len=1048576),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        cache_config=SimpleNamespace(block_size=128),
        kv_transfer_config=None,
        speculative_config=None,
    )
    model_config = SimpleNamespace(
        num_attention_heads=64,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        compress_ratios=(0, 1, 2),
        num_hidden_layers=3,
        index_topk=512,
    )
    monkeypatch.setattr(dsa_v41_flashmla, "uses_a5_packed_cache", lambda: True)
    return config, model_config


@pytest.mark.parametrize("setting", [None, False, True, "false", "true"])
def test_flashmla_pcp_o_proj_policy(monkeypatch, flashmla_pcp_config, setting):
    config, model_config = flashmla_pcp_config
    key = "enable_pcp_o_proj_weight_sharding"
    if setting is not None:
        config.additional_config[key] = setting
    ascend = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False), **config.additional_config)
    monkeypatch.setattr(dsa_v41_flashmla, "get_ascend_config", lambda: ascend)
    log = Mock()
    monkeypatch.setattr(dsa_v41_flashmla, "logger", log)
    if setting in (True, "true"):
        with pytest.raises(ValueError, match="weight_sharding=false"):
            dsa_v41_flashmla.validate_flashmla_config(config, model_config)
        return
    dsa_v41_flashmla.validate_flashmla_config(config, model_config)
    assert ascend.enable_pcp_o_proj_weight_sharding is (setting is None)
    assert log.info_once.call_count == int(setting is None)

    def init_base(impl):
        impl.multistream_dsv4_dsa_overlap = False
        impl.n_local_heads, impl.head_dim, impl.n_local_groups = 64, 512, 8
        impl.wo_a, impl.wo_b = Mock(), Mock()
        impl.vllm_config = config

    # Exercise the actual projector selection while isolating device weights.
    monkeypatch.setattr(dsa_cp.dsa_v1.AscendDSAImpl, "__init__", init_base)
    monkeypatch.setattr(dsa_cp, "enable_pcp_o_proj_weight_sharding", lambda: ascend.enable_pcp_o_proj_weight_sharding)
    projection = Mock()
    monkeypatch.setattr(dsa_cp, "ParallelOProjection", projection)
    for name in ("WeightSwitchConfig", "get_pcp_group", "get_tp_group"):
        monkeypatch.setattr(dsa_cp, name, Mock())
    projector = dsa_cp.AscendDSAPCPImpl()
    assert not projector.enable_pcp_o_proj_weight_sharding
    projection.return_value.prepare_weight_load.assert_not_called()
    # A different backend must still respect the shared default.
    config.attention_config.backend = None
    assert dsa_cp.AscendDSAPCPImpl().enable_pcp_o_proj_weight_sharding is ascend.enable_pcp_o_proj_weight_sharding


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("prefill_context_parallel_size", 0, "positive integer PCP"),
        ("prefill_context_parallel_size", -1, "positive integer PCP"),
        ("prefill_context_parallel_size", 2.5, "positive integer PCP"),
        ("decode_context_parallel_size", 2, "DCP=1"),
        ("tensor_parallel_size", 2, "TP=PP"),
        ("pipeline_parallel_size", 2, "TP=PP"),
        ("use_sequence_parallel_moe", True, "without SP"),
        ("block_size", 64, "block size 128"),
        ("oproj_tensor_parallel_size", 2, "TP=PP"),
        ("kv_transfer_config", object(), "KV transfer"),
        ("speculative_config", SimpleNamespace(use_dspark=lambda: False), "DSpark"),
        ("speculative_config", SimpleNamespace(use_dspark=lambda: True, num_speculative_tokens=2), "DSpark"),
        ("cudagraph_mode", CUDAGraphMode.FULL, "FULL_DECODE_ONLY"),
    ],
)
def test_flashmla_pcp_rejects_incompatible_modes(monkeypatch, flashmla_pcp_config, field, value, message):
    config, model_config = flashmla_pcp_config
    tp_config = SimpleNamespace(oproj_tensor_parallel_size=1)
    ascend = SimpleNamespace(finegrained_tp_config=tp_config, enable_pcp_o_proj_weight_sharding=False)
    monkeypatch.setattr(dsa_v41_flashmla, "get_ascend_config", lambda: ascend)
    owners = (config, config.parallel_config, config.cache_config, config.compilation_config, tp_config)
    setattr(next(owner for owner in owners if hasattr(owner, field)), field, value)
    with pytest.raises(ValueError, match=message):
        dsa_v41_flashmla.validate_flashmla_config(config, model_config)


def test_flashmla_pcp_head_and_tail_have_distinct_causal_windows():
    # Rank zero owns [0,128) and [384,512) of the same request. The two
    # block-table rows alias the same pages but have different right edges.
    swa = SimpleNamespace(
        num_actual_reqs=2,
        num_reqs=2,
        query_start_loc_cpu=torch.tensor([0, 128, 256]),
        seq_lens_cpu=torch.tensor([128, 512]),
    )
    ranges = dsa_v41_flashmla._prefill_ranges(swa, 128, 2)
    assert ranges == [(0, 0, 128, 0, 128, 64), (1, 128, 256, 257, 512, 256)]
    assert dsa_v41_flashmla._prefill_groups(ranges, 511) == [([ranges[0]], 192), ([ranges[1]], 511)]


def test_flashmla_prefill_workspace_covers_longest_request():
    config = SimpleNamespace(sliding_window=128, compress_ratios=(0, 1, 2), num_hidden_layers=3, index_topk=512)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1024),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=2),
    )
    assert dsa_v41_flashmla._prefill_workspace_config(vllm_config, config) == (2048, 2048, 640)
    vllm_config.attention_config.sparse_mla_prefill_workspace_factor = 1
    with pytest.raises(ValueError, match="one request can need 2048"):
        dsa_v41_flashmla._prefill_workspace_config(vllm_config, config)


@pytest.mark.parametrize("budget_rows", [8, 16])
def test_flashmla_prefill_batches_indices_and_reuses_long_kv(monkeypatch, budget_rows):
    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    impl.flashmla = SimpleNamespace(prefill=object())
    impl.role = SimpleNamespace(is_kv_source=True)
    state = model.DeepseekV41SharedAttentionState(None, None)
    budget = dsa_v41_flashmla.FlashMLAPrefillWorkspace(budget_rows, 3, 64)
    manager = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(dsa_v41_flashmla, "current_workspace_manager", lambda: manager)
    attn = SimpleNamespace(window_size=4, shared_state=state, flashmla_prefill_workspace=budget)
    budget.reserve(1)
    manager.lock()
    q = torch.arange(3, dtype=torch.bfloat16).view(3, 1, 1)
    positions = torch.tensor([5, 6, 8])
    swa_cache = torch.empty((4, 4, 1, 1))
    long_cache = torch.empty((4, 2, 1, 1))
    starts = torch.tensor([0, 2, 2, 3])
    lengths = torch.tensor([7, 3, 9])
    metadata = SimpleNamespace(
        swa=SimpleNamespace(
            num_actual_reqs=3,
            num_reqs=3,
            query_start_loc_cpu=starts,
            query_start_loc=starts,
            seq_lens_cpu=lengths,
            seq_lens=lengths,
            block_table=torch.tensor([[3, 1, 0], [0, 0, 0], [3, 2, 0]]),
        ),
        attention=SimpleNamespace(compress_ratio=2, block_table=torch.tensor([[2, 0], [0, 0], [1, 3]])),
    )
    swa_indices = torch.tensor([[2, 6], [3, -1], [5, 9]])
    monkeypatch.setattr(dsa_v41_flashmla, "_resolve_window_indices", lambda *_: (swa_indices, None))
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: SimpleNamespace(npu_stream=1))
    gathers = []
    launches = []

    def gather(cache, segments, out):
        gathers.append((cache is long_cache, segments))
        for _, first, end, start in segments.tolist():
            out[start : start + end - first].fill_(10 if cache is long_cache else 20)

    def fused(kernel, _, query, pos, **kwargs):
        assert kernel is impl.flashmla.prefill
        indices = kwargs["indices"][:, 0]
        assert (indices[:, 4:] == -1).all()
        launches.append((pos.tolist(), kwargs["kv"].flatten().tolist(), indices[:, :4].tolist()))
        return query, None

    # CPU stand-ins for the device ops. Keep grouping, workspace ownership and
    # plan reuse in the real attention implementation.
    def build_plan(starts, lengths, swa_pages, long_pages, group, window, ratio, swa_rows, long_rows):
        swa_segments: list[list[int]] = []
        long_segments: list[list[int]] = []
        offset = 0
        for req in group:
            for segments, table, rows, first, end in (
                (swa_segments, swa_pages, swa_rows, req.swa_start, req.swa_end),
                (long_segments, long_pages, long_rows, 0, req.compressed_rows),
            ):
                while first < end:
                    page, left = divmod(first, rows)
                    count = min(rows - left, end - first)
                    segments.append([int(table[req.request_id, page]), left, left + count, offset])
                    first += count
                    offset += count
        return SimpleNamespace(
            group=group, swa_segments=torch.tensor(swa_segments), long_segments=torch.tensor(long_segments)
        )

    def combine_indices(swa, swa_lens, long, long_lens, starts, plan, first_req, first_row, output):
        output.fill_(-1)
        offset = 0
        for req in plan.group:
            rows = slice(req.query_start - first_row, req.query_end - first_row)
            for src, col, first, end in (
                (swa, 0, req.swa_start, req.swa_end),
                (long, swa.shape[1], 0, req.compressed_rows),
            ):
                indices = src[rows]
                output[rows, col : col + src.shape[1]] = torch.where(
                    (indices >= first) & (indices < end), indices - first + offset, -1
                )
                offset += end - first

    impl.kv_ops = SimpleNamespace(gather=gather)
    monkeypatch.setattr(dsa_v41_flashmla, "build_prefill_plan", build_plan)
    monkeypatch.setattr(dsa_v41_flashmla, "combine_prefill_indices", combine_indices)
    impl._call_fused = fused
    monkeypatch.setattr(dsa_v41_flashmla, "project_wo_from_fp8", lambda _, values, scale: values.flatten(1))
    projector = SimpleNamespace()
    output = q.new_empty((3, 1))
    selected = torch.tensor([[0, -1], [2, -1], [3, -1]])

    def call():
        launches.clear()
        impl._prefill(attn, q, positions, metadata, swa_cache, long_cache, selected, None, projector, output)
        torch.testing.assert_close(output, q[:, 0])

    swa_gather = (False, [[3, 2, 4, 0], [1, 0, 3, 2], [2, 1, 4, 8], [0, 0, 1, 11]])
    long_gather = (True, [[2, 0, 2, 5], [0, 0, 1, 7], [1, 0, 2, 12], [3, 0, 2, 14]])

    def descriptors():
        return [(is_long, segments.tolist()) for is_long, segments in gathers]

    call()
    if budget_rows == 8:
        assert launches == [
            ([5, 6], [20] * 5 + [10] * 3, [[0, 4, 5, -1], [1, -1, 7, -1]]),
            ([8], [20] * 4 + [10] * 4, [[0, -1, 7, -1]]),
        ]
        assert [is_long for is_long, _ in gathers] == [False, True, False, True]
        source_launches = launches.copy()
        gathers.clear()
        impl.role.is_kv_source = False
        call()
        assert launches == source_launches[::-1]
        assert [is_long for is_long, _ in gathers] == [False, False, True]
        gathers.clear()
        call()
        assert launches == source_launches
        assert [is_long for is_long, _ in gathers] == [False, False, True]
        gathers.clear()
        manager.get_simultaneous(((3, 64), torch.int32), ((budget_rows, 1), q.dtype))
        call()
        assert [is_long for is_long, _ in gathers] == [False, True, False, True]
        gathers.clear()
        state.begin_flashmla_forward()
        state.reset()
        call()
        assert launches == source_launches
        assert [is_long for is_long, _ in gathers] == [False, True, False, True]
        return
    assert launches == [
        ([5, 6, 8], [20] * 5 + [10] * 3 + [20] * 4 + [10] * 4, [[0, 4, 5, -1], [1, -1, 7, -1], [8, -1, 15, -1]])
    ]
    assert descriptors() == [swa_gather, long_gather]
    swa_segments = gathers[0][1]
    gathers.clear()
    impl.role.is_kv_source = False
    call()
    assert descriptors() == [swa_gather] and len(launches) == 1
    assert gathers[0][1] is swa_segments
    gathers.clear()
    state.begin_flashmla_forward()
    state.reset()
    call()
    assert descriptors() == [swa_gather, long_gather] and len(launches) == 1
    assert gathers[0][1] is not swa_segments
    gathers.clear()
    manager.get_simultaneous(((3, 64), torch.int32), ((budget_rows, 1), q.dtype))
    call()
    assert descriptors() == [swa_gather, long_gather]


@pytest.mark.parametrize("lengths", [(0, 0, 1), (4, 4, 8), (8, 8, 4)])
def test_decode_replay_prefix_views_follow_size_and_storage(lengths):
    cache = dsa_v41.DecodeReplayPrefixViews()
    first = torch.arange(16, dtype=torch.int32).view(8, 2)
    second = first.clone()
    before, again, after = lengths

    views = cache.get((first,), before)
    assert cache.get((first,), again) is views
    first.fill_(7)
    torch.testing.assert_close(views[0], first[:before])

    resized = cache.get((first,), after)
    torch.testing.assert_close(resized[0], first[:after])
    assert resized[0].stride() == first.stride()
    rebound = cache.get((second,), after)
    assert rebound[0].data_ptr() == second.data_ptr()
    torch.testing.assert_close(rebound[0], second[:after])


def test_decode_replay_prefix_views_cache_multiple_buckets_and_evict():
    buf = torch.arange(16, dtype=torch.int32).view(8, 2)
    cache = dsa_v41.DecodeReplayPrefixViews()
    v2 = cache.get((buf,), 2)
    v4 = cache.get((buf,), 4)
    v8 = cache.get((buf,), 8)
    assert cache.get((buf,), 2) is v2
    assert cache.get((buf,), 4) is v4
    assert cache.get((buf,), 8) is v8
    assert v8[0] is buf

    bounded = dsa_v41.DecodeReplayPrefixViews(max_size=2)
    b1 = bounded.get((buf,), 1)
    b2 = bounded.get((buf,), 2)
    b4 = bounded.get((buf,), 4)
    assert bounded.get((buf,), 2) is b2
    assert bounded.get((buf,), 4) is b4
    assert bounded.get((buf,), 1) is not b1

    replacement = buf.clone()
    rebound = cache.get((replacement,), 4)
    assert rebound is not v4
    assert rebound[0].data_ptr() == replacement.data_ptr()

# SPDX-License-Identifier: Apache-2.0

import collections
import itertools
import queue
import random
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch_npu
import vllm.envs as vllm_envs
from torch import nn
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CUDAGraphMode
from vllm.config.compilation import CompilationMode
from vllm.distributed import parallel_state
from vllm.forward_context import override_forward_context
from vllm.model_executor import offloader
from vllm.model_executor.models import deepseek_v2
from vllm.model_executor.models.utils import PPMissingLayer, extract_layer_index
from vllm.sequence import IntermediateTensors
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

from vllm_ascend.ascend_forward_context import override_mrv2_in_dummy_run
from vllm_ascend.attention import indexer as indexer_module
from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.device_op import BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import attention as glm54_attention
from vllm_ascend.models.glm54 import config as glm54_config
from vllm_ascend.models.glm54 import model as glm54_model
from vllm_ascend.models.glm54.attention import Glm54SFAImpl
from vllm_ascend.models.glm54.config import validate_glm54_config
from vllm_ascend.models.glm54.layout import (
    Glm54Layout,
    Glm54StagePlan,
    expanded_index_pattern,
    glm54_handoff_keys,
    glm54_stage_plans,
)
from vllm_ascend.models.glm54.loop import (
    DampGate,
    LoopAttention,
    LoopKVCache,
    interleaved_rope,
    mrope_axis_map,
    use_model_rope,
)
from vllm_ascend.models.glm54.loop_stage import LoopStage as LoopStageDriver
from vllm_ascend.models.glm54.loop_stage import loop_model
from vllm_ascend.models.glm54.model import Glm54Model, LoopPipeline, expand_loop_moe_calls
from vllm_ascend.ops import mla
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.ops.mla import mla_forward
from vllm_ascend.patch.worker.patch_deepseek_v2 import _should_skip_indexer_init
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod
from vllm_ascend.utils import should_reuse_topk


@pytest.fixture(autouse=True)
def standard_device_profile(monkeypatch):
    monkeypatch.setattr(glm54_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))


@pytest.fixture(autouse=True)
def loop_stages_not_overlapped(monkeypatch):
    # These tests build no Ascend config, which the switch is read from: it reads as off.
    monkeypatch.setattr(glm54_config, "overlap_loop_stages", lambda *_: False)


def config():
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(
            hf_config=glm54_config.GlmLoopTextConfig(
                first_k_dense_replace=2,
                loop_prelude_layers=2,
                loop_layers=2,
                loop_coda_layers=2,
                loop_cycles=2,
                loop_swa_window=128,
                num_hidden_layers=6,
                q_lora_rank=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                num_attention_heads=16,
            ),
            enforce_eager=True,
            dtype=torch.bfloat16,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            use_sequence_parallel_moe=False,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}),
        quant_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        additional_config={},
    )


@pytest.mark.parametrize("field", ["enforce_eager", "tp_heads", "quant", "mtp", "pd", "dtype", "cache", "dbo"])
def test_unsupported_execution_is_rejected(field):
    value = config()
    if field == "enforce_eager":
        value.model_config.enforce_eager = False
    elif field == "tp_heads":
        value.parallel_config.tensor_parallel_size = 3
    elif field == "quant":
        value.quant_config = object()
    elif field == "mtp":
        value.speculative_config = object()
    elif field == "pd":
        value.kv_transfer_config = SimpleNamespace(kv_connector="OtherConnector")
    elif field == "cache":
        value.cache_config.cache_dtype = "turboquant_4bit_nc"
    elif field == "dbo":
        value.parallel_config.enable_dbo = True
    else:
        value.model_config.dtype = torch.float16
    with pytest.raises(ValueError):
        validate_glm54_config(value)


@pytest.mark.parametrize("mode", ["hisparse", "pcp", "dcp", "eplb", "mtp", "pd"])
def test_text_model_rejects_unsupported_runtime_modes(mode):
    value = config()
    if mode == "hisparse":
        value.attention_config = SimpleNamespace(hisparse_config=object())
    elif mode == "pcp":
        value.parallel_config.prefill_context_parallel_size = 2
    elif mode == "dcp":
        value.parallel_config.decode_context_parallel_size = 2
    elif mode == "eplb":
        value.parallel_config.enable_eplb = True
    elif mode == "mtp":
        value.speculative_config = SimpleNamespace(method="mtp")
    else:
        value.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2")
    with pytest.raises(ValueError, match="GLM-5.4"):
        validate_glm54_config(value)


def test_model_rejects_moe_sequence_parallelism_after_platform_setup():
    value = config()
    value.parallel_config.tensor_parallel_size = 2
    value.parallel_config.enable_expert_parallel = True
    value.parallel_config.use_sequence_parallel_moe = True

    # The platform can still disable SP after the early model config hook.
    glm54_config.Glm54ModelConfig.verify_and_update_config(value)
    with pytest.raises(ValueError, match="MoE sequence parallelism"):
        Glm54Model(vllm_config=value)


@pytest.mark.parametrize(("tp_size", "dp_size"), [(1, 1), (8, 1), (4, 2), (8, 2)])
def test_supported_config(tp_size, dp_size):
    value = config()
    value.parallel_config.tensor_parallel_size = tp_size
    value.parallel_config.data_parallel_size = dp_size
    value.parallel_config.enable_expert_parallel = True
    value.parallel_config.enable_eplb = False
    value.cache_config.enable_prefix_caching = True
    value.quant_config = SimpleNamespace(get_name=lambda: "fp8")
    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)


def test_moe_dispatcher_tracks_invocations_without_duplicating_physical_layers():
    names = [f"model.layers.{index}.mlp.experts" for index in range(1, 6)]
    compilation = SimpleNamespace(static_all_moe_layers=["other.model.layers.0.mlp.experts", *names])
    expand_loop_moe_calls(compilation, 1, Glm54Layout(2, 2, 2, 6))
    assert compilation.static_all_moe_layers == [
        "other.model.layers.0.mlp.experts",
        names[0],
        names[1],
        names[2],
        names[1],
        names[2],
        names[3],
        names[4],
    ]
    assert len(set(compilation.static_all_moe_layers[1:])) == 5


@pytest.mark.parametrize("packed", [False, True])
def test_loop_cache_owns_no_weights_and_has_a_separate_allocation_identity(packed):
    class Source(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
            self.kv_lora_rank = 512
            self.qk_rope_head_dim = 64
            self.layer_name = "language_model.model.layers.2.self_attn.attn"

        def get_kv_cache_spec(self, config):
            return AscendMLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=656 if packed else 576,
                dtype=torch.float8_e4m3fn if packed else torch.bfloat16,
                cache_sparse_sfa_c8=packed,
            )

        def get_attn_backend(self):
            return "physical-backend"

    source = Source()
    source.impl.use_index_cache = False
    value = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = LoopKVCache(source, "model.layers.2.loop_kv", 128, value)
    assert not source.impl.use_index_cache
    assert list(cache.parameters()) == []
    layer = cache.get_kv_cache_config(value)
    assert layer.spec == source.get_kv_cache_spec(value)
    assert layer.spec.uses_packed_sfa_main_cache is packed
    assert layer.manager_cls is SlidingWindowManager
    assert layer.manager_config.params.sliding_window == 128
    assert layer.spec.page_size_bytes == 128 * (656 if packed else 576 * 2)
    assert cache.qk_rope_head_dim == 64
    assert value.compilation_config.static_forward_context[cache.layer_name] is cache
    work_buffer = torch.tensor([[1, 7]])
    source.impl.topk_indices_buffer = work_buffer
    assert cache.impl.source.impl.topk_indices_buffer is work_buffer
    assert layer.source_layer_name == source.layer_name


@pytest.mark.parametrize("model_type", ["glm_loop_text", "glm_moe_dsa", "deepseek_v32"])
def test_only_loop_sfa_selects_the_window_implementation(monkeypatch, model_type):
    value = config()
    text = (
        glm54_config.GlmLoopTextConfig()
        if model_type == "glm_loop_text"
        else SimpleNamespace(model_type=model_type, num_hidden_layers=6)
    )
    value.model_config.hf_text_config = text
    value.attention_config = SimpleNamespace(hisparse_config=None)
    value.compilation_config.static_forward_context = {}
    monkeypatch.setattr(mla, "get_current_vllm_config", lambda: value)
    monkeypatch.setattr(mla, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(sfa_v1, "get_current_vllm_config", lambda: value)
    monkeypatch.setattr(sfa_v1, "enable_sfa_dcp", lambda config: False)
    monkeypatch.setattr(
        sfa_v1, "get_ascend_config", lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    )
    attention, indexer = MagicMock(), MagicMock()
    monkeypatch.setattr(mla, "AscendMLAAttention", attention)
    monkeypatch.setattr(mla, "IndexerWrapper", indexer)
    mla.AscendMultiHeadLatentAttention(4096, 32, 0.125, 128, 64, 128, 1536, 512, MagicMock())
    backend = attention.call_args.kwargs["attn_backend"]
    if model_type == "glm_loop_text":
        assert backend.is_mla() and backend.get_impl_cls() is Glm54SFAImpl
        assert indexer.call_args.args[-1] is glm54_attention.Glm54IndexerBackend
    else:
        assert backend is None and indexer.call_args.args[-1] is None
        assert sfa_v1.AscendSFABackend.get_impl_cls() is sfa_v1.AscendSFAImpl


@pytest.mark.parametrize("model_rope", [True, False])
def test_sfa_and_indexer_use_the_same_rotary_source(monkeypatch, model_rope):
    value = config()
    text = glm54_config.GlmLoopTextConfig(index_topk=2048)
    if not model_rope:
        text.rope_parameters = {"rope_type": "default", "rope_theta": 1000000}
    value.model_config.hf_text_config = text
    value.parallel_config.pcp_shard_decode_requests = False
    value.scheduler_config = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=16)
    value.compilation_config.static_forward_context = {"layer": SimpleNamespace(qk_rope_head_dim=64)}
    monkeypatch.setattr(sfa_v1, "AttentionMaskBuilder", Mock())
    monkeypatch.setattr(indexer_module, "enable_sfa_dcp_sharded_indexer", lambda _: False)
    monkeypatch.setattr(indexer_module, "enable_sfa_dcp_replicated_indexer", lambda _: False)
    monkeypatch.setattr(indexer_module.DeviceOperator, "get_indexer_metadata_config", lambda *args: None)
    for backend in text.get_ascend_mla_backends():
        builder = backend.get_builder_cls()(SimpleNamespace(block_size=128), ["layer"], value, torch.device("cpu"))
        assert builder.use_rope is not model_rope


@pytest.fixture
def loop_sfa():
    impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
    impl.enable_sparse_sfa_turboquant = impl.is_kv_consumer = False
    impl.enable_sparse_sfa_c8 = impl.has_indexer = True
    impl.q_lora_rank, impl.kv_lora_rank, impl.qk_rope_head_dim = 4, 2, 2
    impl.kv_a_layernorm = impl.q_a_layernorm = nn.Identity()
    impl.indexer = SimpleNamespace(wq_b=SimpleNamespace(weight_scale=torch.ones(1)))
    impl._process_weights_for_fused_prolog_v3 = Mock()
    return impl


def projection(method_cls):
    method = method_cls.__new__(method_cls)
    return SimpleNamespace(quant_method=SimpleNamespace(quant_method=method))


@pytest.mark.parametrize("hisparse", [False, True])
def test_mxfp8_indexer_wk_decodes_scale_and_preserves_reload_storage(monkeypatch, hisparse):
    from vllm.model_executor.layers.quantization.dequant_linear import DequantLinearMethod

    wk = nn.Module()
    wk.weight = nn.Parameter(torch.zeros(1, 160, dtype=torch.float8_e4m3fn), requires_grad=False)
    encoded = torch.tensor([[0, 126, 127, 128, 255]], dtype=torch.uint8)
    wk.weight_scale = nn.Parameter(encoded.clone(), requires_grad=False)
    original_storage = wk.weight_scale.data_ptr()
    wk.quant_method = DequantLinearMethod(Mock())

    def dequantize(self, layer):
        torch.testing.assert_close(layer.weight_scale, encoded.view(torch.float8_e8m0fnu).float(), equal_nan=True)

    monkeypatch.setattr(DequantLinearMethod, "process_weights_after_loading", dequantize)
    monkeypatch.setattr(indexer_module.AscendSFAIndexerBackend, "__init__", lambda *_: None)
    backend = glm54_attention.Glm54HiSparseIndexerBackend if hisparse else glm54_attention.Glm54IndexerBackend
    backend(SimpleNamespace(wk=wk), 64)
    wk.quant_method.process_weights_after_loading(wk)
    assert wk.weight_scale.data_ptr() == original_storage
    torch.testing.assert_close(wk.weight_scale, encoded)


@pytest.mark.parametrize("excluded", [True, False])
@pytest.mark.parametrize("hisparse", [False, True])
def test_mxfp8_kv_b_proj_is_dense_before_sfa_absorption(monkeypatch, excluded, hisparse):
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

    layer = nn.Module()
    weight = torch.arange(-4, 4).repeat_interleave(32).reshape(4, 64).to(torch.float8_e4m3fn)
    scale = torch.tensor([[125, 127], [128, 126], [129, 128], [126, 127]], dtype=torch.uint8)
    dense = (weight.float() * scale.view(torch.float8_e8m0fnu).float().repeat_interleave(32, dim=1)).bfloat16()
    layer.weight = nn.Parameter(dense.clone() if excluded else weight, requires_grad=False)
    if excluded:
        layer.quant_method = AscendUnquantizedLinearMethod()
    else:
        layer.quant_method = projection(AscendW8A8MXFP8DynamicLinearMethod).quant_method
        layer.quant_method.quant_method.group_size = 32
        layer.weight_scale = nn.Parameter(scale, requires_grad=False)
    base = AscendHiSparseImpl if hisparse else sfa_v1.AscendSFAImpl

    def init_projection(self):
        self.kv_b_proj = layer
        self.c8_cache_dtype = torch.float8_e4m3fn
        self.num_heads = 1

    monkeypatch.setattr(base, "__init__", init_projection)
    impl = glm54_attention.Glm54HiSparseSFABackend.get_impl_cls()() if hisparse else Glm54SFAImpl()
    if excluded:
        assert isinstance(layer.quant_method, AscendUnquantizedLinearMethod)
    else:
        layer.quant_method.process_weights_after_loading(layer)
    torch.testing.assert_close(impl.kv_b_proj.weight, dense)


@pytest.mark.parametrize("method_cls", [AscendW8A8MXFP8DynamicLinearMethod, AscendW8A8DynamicLinearMethod])
@pytest.mark.parametrize("has_indexer", [True, False])
def test_window_reuses_first_pass_prolog(loop_sfa, method_cls, has_indexer):
    impl = loop_sfa
    impl.fused_qkv_a_proj, impl.q_proj = projection(method_cls), projection(method_cls)
    impl.has_indexer = has_indexer
    if not has_indexer:
        impl.indexer = None
    impl.preprocess_type = impl._resolve_preprocess_type(torch.bfloat16)
    assert impl.preprocess_type == PreprocessType.PROLOG_V3

    hidden = torch.zeros(2, 4)
    cache = (torch.empty(1),)
    metadata = SimpleNamespace(slot_mapping=torch.arange(3), cos=torch.ones(3, 2), sin=torch.zeros(3, 2))
    latent, rope = torch.ones(2, 2), torch.zeros(2, 2)
    impl._sfa_preprocess_prolog_v3 = Mock(return_value=(hidden, latent, rope, hidden if has_indexer else None))
    query, rotary = impl._preprocess_window(hidden, cache, metadata)
    assert query is latent and rotary is rope
    impl._process_weights_for_fused_prolog_v3.assert_called_once_with()
    args, kwargs = impl._sfa_preprocess_prolog_v3.call_args
    assert args[0] is hidden and args[1] is cache and kwargs == {"attn_metadata": metadata, "use_indexer": False}
    torch.testing.assert_close(args[4], metadata.slot_mapping[:2])


@pytest.mark.parametrize("fallback", ["dense_indexer", "wrapped_mxfp8", "unquantized"])
def test_window_keeps_first_pass_native_fallback(loop_sfa, fallback):
    impl = loop_sfa
    if fallback == "dense_indexer":
        impl.indexer.wq_b = nn.Identity()
        impl.q_proj = projection(AscendW8A8MXFP8DynamicLinearMethod)
    elif fallback == "wrapped_mxfp8":
        impl.q_proj = projection(AscendFp8BlockLinearMethod)
        wrapped = impl.q_proj.quant_method.quant_method
        wrapped.use_mxfp8 = True
        wrapped.mxfp8_method = projection(AscendW8A8MXFP8DynamicLinearMethod).quant_method.quant_method
    else:
        impl.q_proj = SimpleNamespace(quant_method=None)
    qkv = torch.arange(16).view(2, 8)
    impl.fused_qkv_a_proj = Mock(quant_method=impl.q_proj.quant_method, return_value=(qkv, None))
    impl.preprocess_type = impl._resolve_preprocess_type(torch.bfloat16)
    assert impl.preprocess_type == PreprocessType.NATIVE

    metadata = SimpleNamespace(slot_mapping=torch.arange(2), cos=torch.ones(2, 2), sin=torch.zeros(2, 2))
    cache = (torch.empty(1),)
    impl.exec_kv = Mock(return_value=(qkv, qkv))
    impl._store_packed_kv_cache = Mock()
    impl._q_proj_and_k_up_proj = Mock(return_value=(qkv, qkv))
    impl.rope_single = Mock(return_value=qkv)
    impl._preprocess_window(torch.zeros(2, 4), cache, metadata)
    impl._process_weights_for_fused_prolog_v3.assert_not_called()
    torch.testing.assert_close(impl._q_proj_and_k_up_proj.call_args.args[0], qkv[:, :4])
    torch.testing.assert_close(impl.exec_kv.call_args.args[0], qkv[:, 4:])
    assert impl._store_packed_kv_cache.call_args.args[3] is cache


def test_window_indices_are_reused_only_within_one_forward():
    def source(buffer):
        impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
        impl.topk_indices_buffer = buffer
        return impl

    saved = torch.tensor([[1, -1, 2, 8]], dtype=torch.int32)
    first, shared = source(saved), source(saved)
    other = source(torch.tensor([[0, -1, 1, 9]], dtype=torch.int32))
    metadata = SimpleNamespace(positions=torch.tensor([3]), num_actual_tokens=1)
    with glm54_attention.use_loop_indices() as step:
        selected, local = step.get(first, metadata, 3)
        assert selected[0, 0, :3].tolist() == [1, 2, -1]
        assert local[0, 0, :3].tolist() == [1, 2, 3]
        reused, window = step.get(shared, metadata, 3)
        assert reused is selected and window is local
        changed, window = step.get(other, metadata, 3)
        assert changed[0, 0, :3].tolist() == [0, 1, -1] and window is local
        _, shorter = step.get(other, metadata, 2)
        assert shorter[0, 0, :3].tolist() == [2, 3, -1]

    # Graph replay can reuse the same input buffers with new contents.
    saved.fill_(0)
    metadata.positions.fill_(1)
    with glm54_attention.use_loop_indices() as step:
        selected, local = step.get(first, metadata, 3)
        assert selected[0, 0, :3].tolist() == [0, 0, 0]
        assert local[0, 0, :3].tolist() == [0, 1, -1]
    assert glm54_attention._loop_indices.get() is None


def attention_update(lse, outputs, mode):
    values = torch.stack(outputs)
    assert torch.isfinite(values).all()
    weights = torch.stack(lse).softmax(0)
    return (values * weights.unsqueeze(-1)).sum(0), None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.int8])
def test_loop_dispatch_uses_distinct_page_tables_and_combines_softmax_mass(monkeypatch, dtype):
    packed = dtype != torch.bfloat16
    impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
    impl.qk_rope_head_dim, impl.scale = 2, 1.0
    impl.enable_sparse_sfa_c8, impl.enable_sparse_sfa_turboquant = packed, False
    impl.is_kimi_k31 = False
    impl._parallel_o_proj = None
    saved = torch.tensor([[2, -1, 2, 5], [1, -1, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    impl.topk_indices_buffer = saved.clone()
    q = torch.ones(3, 1, 2)
    impl._preprocess_window = Mock(return_value=(q, q))
    impl._v_up_proj = lambda latent: latent.flatten(1)
    impl.o_proj = lambda hidden: (hidden, None)

    def cache():
        return tuple(torch.empty(1, 128, 1, 2, dtype=dtype) for _ in range(1 if packed else 2))

    source = SimpleNamespace(
        impl=impl, kv_lora_rank=2, qk_rope_head_dim=2, layer_name="model.layers.2.attn", kv_cache=cache()
    )
    wrapper = SimpleNamespace(mla_attn=source, hidden_size=2, output_token_shard_size=1)
    value = config()
    context = value.compilation_config.static_forward_context = {}
    layer = LoopAttention(wrapper, "model.layers.4.self_attn", 3, value)
    window = cache()
    layer.mla_attn.bind_kv_cache(window)
    main = SimpleNamespace(
        block_table=torch.tensor([[1], [2]]), cum_query_lens=torch.tensor([1, 3]), seq_lens=torch.tensor([5, 2])
    )
    local = SimpleNamespace(
        block_table=torch.tensor([[3], [4]]),
        cum_query_lens=main.cum_query_lens,
        seq_lens=main.seq_lens,
        positions=torch.tensor([4, 0, 1]),
        num_actual_tokens=3,
        slot_mapping=torch.tensor([0, 1, 2]),
        cos=q,
        sin=q,
    )
    metadata = {source.layer_name: main, layer.mla_attn.layer_name: local}
    ctx = SimpleNamespace(no_compile_layers=context, attn_metadata=metadata, cudagraph_runtime_mode=CUDAGraphMode.NONE)

    def attend(**kwargs):
        history = kwargs["key"] is source.kv_cache[0]
        assert kwargs["key"] is (source.kv_cache[0] if history else window[0])
        assert kwargs["block_table"] is (main if history else local).block_table
        assert kwargs["return_softmax_lse"] and kwargs["sparse_mode"] == 0
        assert kwargs["query"].shape[-1] == (4 if packed else 2)
        ids = kwargs["sparse_indices"]
        expected = [[2, 2, -1], [-1, -1, -1], [-1, -1, -1]] if history else [[2, 3, 4], [0, -1, -1], [0, 1, -1]]
        assert ids.shape == (3, 1, 128) and ids[:, 0, :3].tolist() == expected
        assert (ids[:, :, 3:] == -1).all()
        mass = torch.tensor([2.0, 0.0, 0.0] if history else [1.0, 1.0, 0.0]).view(1, 3, 1)
        maximum = torch.zeros_like(mass) if history else torch.full_like(mass, 2.0).log()
        output = torch.full_like(q, 3.0 if history else 7.0)
        return output.masked_fill(mass.transpose(0, 1) == 0, torch.nan), maximum, mass

    kernel = "npu_kv_quant_sparse_flash_attention_vllm" if packed else "npu_sparse_flash_attention"
    monkeypatch.setattr(torch.ops._C_ascend, kernel, attend, raising=False)
    monkeypatch.setattr(torch_npu, "npu_attention_update", attention_update, raising=False)
    monkeypatch.setattr(glm54_attention, "DeviceOperator", BaseDeviceAdaptor)
    monkeypatch.setattr(torch.ops.vllm, "mla_forward", mla_forward, raising=False)
    hidden = torch.ones(4, 2)
    with override_forward_context(ctx):
        result = layer(local.positions, hidden)
        ctx.attn_metadata = None
        torch.testing.assert_close(layer(local.positions, hidden), torch.zeros_like(hidden))
    impl._preprocess_window.assert_called_once()
    live, written_cache, written_metadata = impl._preprocess_window.call_args.args
    torch.testing.assert_close(live, hidden[:3])
    assert written_cache is window and written_metadata is local
    torch.testing.assert_close(impl.topk_indices_buffer, saved)
    torch.testing.assert_close(result, torch.tensor([[5.0, 5.0], [7.0, 7.0], [0.0, 0.0], [0.0, 0.0]]))


def test_loop_merge_masks_unwritten_rows_using_live_query_lengths(monkeypatch):
    monkeypatch.setattr(torch_npu, "npu_attention_update", attention_update, raising=False)
    output = torch.tensor([[[3.0], [5.0]], [[torch.nan], [torch.nan]]])
    # Positive stale sums must not make an unwritten graph row look valid.
    bank = output, torch.zeros(1, 2, 2), torch.ones(1, 2, 2)
    query_ends = torch.tensor([1], dtype=torch.int32)
    result = glm54_attention._merge_banks(bank, bank, query_ends)
    torch.testing.assert_close(result[0], output[0])
    torch.testing.assert_close(result[1], torch.zeros_like(output[1]))
    query_ends.zero_()
    torch.testing.assert_close(glm54_attention._merge_banks(bank, bank, query_ends), torch.zeros_like(output))


def make_metadata(count):
    common = dict(
        num_actual_tokens=count,
        slot_mapping=torch.arange(count),
        seq_lens=torch.tensor([count]),
        cum_query_lens=torch.tensor([count]),
        block_table=torch.tensor([[0]]),
        cos=None,
        sin=None,
    )
    return AscendSFAMetadata(**common, num_input_tokens=count, seq_lens_cpu=None), AscendSFAIndexerMetadata(**common)


@pytest.mark.parametrize("multimodal", [False, True])
def test_interleaved_rope_uses_checkpoint_axis_order(multimodal):
    positions = torch.tensor([0, 1, 127, 512, 6678, 7941, 134999])
    if multimodal:
        positions = torch.stack((positions, positions + 17, positions + 63))
    frequency = 8000000 ** (-torch.arange(0, 64, 2).float() / 64)
    axes = torch.tensor(mrope_axis_map([8, 12, 12]))
    cos, sin = interleaved_rope(positions, frequency, axes, torch.bfloat16)

    # After eight complete triples, only the height and width axes have lanes left.
    expected_axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    coords = positions if multimodal else positions.expand(3, -1)
    phase = coords[expected_axes].T.float() * frequency
    for actual, expected in ((cos, phase.cos()), (sin, phase.sin())):
        torch.testing.assert_close(actual, expected.repeat(1, 2)[:, None, None, :].bfloat16())


def test_model_rope_shares_group_metadata_without_overwriting_runner_buffers():
    main, indexer = make_metadata(2)
    window, _ = make_metadata(3)
    unrelated, other_indexer = make_metadata(1)
    old_cos, old_sin = torch.ones(1), torch.zeros(1)
    unrelated.cos, unrelated.sin = old_cos, old_sin
    original = {
        "first": main,
        "second": main,
        "window": window,
        "indexer": indexer,
        "other": unrelated,
        "other_indexer": other_indexer,
        "other_alias": main,
    }
    owned = ("first", "second", "window", "indexer", "absent")
    ctx = SimpleNamespace(attn_metadata=original, moe_layer_index=0)
    axes = torch.tensor([0, 1, 2])
    freq = torch.tensor([1.0, 0.1, 0.01])
    with override_forward_context(ctx):
        for offset in (0, 5):
            positions = torch.arange(12).reshape(3, 4) + offset
            cos, sin = interleaved_rope(positions, freq, axes, torch.bfloat16)
            with use_model_rope(positions, freq, axes, torch.bfloat16, owned):
                step = ctx.attn_metadata
                assert step["first"] is step["second"] and step["first"] is not main
                assert step["other"] is unrelated
                assert unrelated.cos is old_cos and unrelated.sin is old_sin
                assert step["other_indexer"] is other_indexer
                assert step["other_alias"] is main
                assert "absent" not in step
                for name, count in (("first", 2), ("window", 3), ("indexer", 2)):
                    assert step[name].slot_mapping is original[name].slot_mapping
                    torch.testing.assert_close(step[name].cos, cos[:count])
                    torch.testing.assert_close(step[name].sin, sin[:count])
                    assert original[name].cos is original[name].sin is None
                ctx.moe_layer_index += 1
            assert ctx.attn_metadata is original
    assert ctx.moe_layer_index == 2


@pytest.mark.parametrize("cycles", [2, 3])
@pytest.mark.parametrize("hisparse", [False, True])
@pytest.mark.parametrize("anchor", [1, 2])
def test_expanded_slots_share_weights_and_keep_one_topk_buffer_per_anchor(monkeypatch, cycles, anchor, hisparse):
    value = config()
    text = value.model_config.hf_config
    if hisparse:
        value.cache_config.cache_dtype = "fp8"
        value.attention_config = SimpleNamespace(hisparse_config=object())
        monkeypatch.setattr(glm54_model, "get_sparse_mla_index_group_max_rows", lambda _: 8)
        monkeypatch.setattr(glm54_model, "SparseMLAIndexGroupBuilder", lambda buffer, rows: object())
    text.loop_cycles = cycles
    text.hidden_size, text.vocab_size = 4, 8
    text.rms_norm_eps = 1e-5
    text.indexer_types = ["full" if i in (0, anchor, 4) else "shared" for i in range(6)]
    value.scheduler_config = SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2)
    value.parallel_config.enable_eplb = False
    value.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    value.compilation_config.static_forward_context = {"unrelated.attn": object()}
    value.compilation_config.static_all_moe_layers = []
    monkeypatch.setattr(PhysicalLayer, "indexer_slots", [])
    monkeypatch.setattr(glm54_model, "DeepseekV2DecoderLayer", PhysicalLayer)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    monkeypatch.setattr(offloader, "get_offloader", lambda: SimpleNamespace(wrap_modules=list))
    monkeypatch.setattr(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(deepseek_v2, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(deepseek_v2, "get_fused_shared_expert_layers", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek_v2, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    model = Glm54Model(vllm_config=value, prefix="model")
    assert set(model.rope_layer_names) == set(value.compilation_config.static_forward_context) - {"unrelated.attn"}
    assert len(model.layers) == 4 + 2 * cycles
    assert model.layers[4].mlp is model.layers[2].mlp
    assert model.layers[5].mlp is model.layers[3].mlp
    assert model.layers[4].input_layernorm is model.layers[2].input_layernorm
    assert len(list(model.layers.parameters())) == 6
    implementations = [layer.self_attn.mla_attn.impl for layer in model.layers if isinstance(layer, PhysicalLayer)]
    assert len(implementations) == 6
    if hisparse:
        assert implementations[2].index_group_builder is implementations[3].index_group_builder
        assert implementations[2].index_group_builder is not implementations[4].index_group_builder
    else:
        assert all(impl.index_group_builder is None for impl in implementations)
    window = model.layers[4].self_attn.mla_attn
    assert window.impl.source is model.layers[2].self_attn.mla_attn.mla_attn
    assert implementations[2].topk_indices_buffer is implementations[3].topk_indices_buffer
    assert model.layers[5].self_attn.mla_attn.impl.source.impl is implementations[3]
    assert [i for i, impl in enumerate(implementations) if impl.use_index_cache] == [anchor]
    if cycles == 3:
        third = model.layers[6].self_attn.mla_attn
        assert third.impl.source is window.impl.source
        assert third.layer_name != window.layer_name and third.kv_cache is not window.kv_cache
    retained = torch.tensor([[2, -1, 1, 7]], dtype=torch.int32)
    implementations[anchor].topk_indices_buffer.fill_(-1)
    implementations[anchor]._update_indexcache_topk_indices(retained)
    implementations[4].topk_indices_buffer.fill_(9)
    for slot in range(model.loop_layout.first_loop_end, model.loop_layout.coda_start):
        source = model.layers[slot].self_attn.mla_attn.impl.source.impl
        assert source.topk_indices_buffer is implementations[anchor].topk_indices_buffer
        selected = source.get_loop_topk(torch.tensor([3]))
        assert selected[0, :4].tolist() == [2, 1, -1, -1]
    torch.testing.assert_close(implementations[anchor].topk_indices_buffer[:1, :4], retained)
    coda = model.loop_layout.coda_start
    assert PhysicalLayer.indexer_slots == [0, anchor, coda]
    assert len(text.indexer_types) == 6
    order = [0, 1] + [2, 3] * cycles + [coda, coda + 1]
    assert value.compilation_config.static_all_moe_layers == [f"model.layers.{index}.mlp.experts" for index in order]


@pytest.mark.parametrize("fail_second_pass", [False, True])
def test_loop_reuses_layers_materializes_residuals_and_clears_step_state(fail_second_pass):
    model = Glm54Model.__new__(Glm54Model)
    nn.Module.__init__(model)
    model.loop_layout = Glm54Layout(2, 2, 2, 6)
    model.start_layer, model.end_layer = 0, 8
    metadata, _ = make_metadata(3)
    original = {"layer": metadata}
    ctx = SimpleNamespace(attn_metadata=original)
    model.rope_axes = torch.tensor([0, 1])
    model.rope_layer_names = ("layer",)
    model.rope_frequency = torch.tensor([1.0, 0.01])
    calls = []

    class Layer(nn.Module):
        def __init__(self, index, slot):
            super().__init__()
            self.index = index
            self.slot = slot
            self.use_sequence_parallel_moe = False

        def forward(self, positions, hidden, residual, scaling):
            assert ctx.attn_metadata["layer"].cos is not None
            calls.append((self.index, id(self)))
            if fail_second_pass and self.slot == 5:
                raise RuntimeError("interrupted loop")
            inputs = hidden if residual is None else hidden + residual
            return torch.full_like(inputs, self.index + 1), inputs

    class Norm(nn.Module):
        def forward(self, hidden, residual=None):
            return hidden if residual is None else (hidden + residual, residual)

    model.layers = nn.ModuleList(Layer(index, slot) for slot, index in enumerate([0, 1, 2, 3, 2, 3, 4, 5]))
    model.damp_gates = nn.ModuleList(DampGate(4) for _ in range(2))
    for gate in model.damp_gates:
        with torch.no_grad():
            gate.proj.weight.zero_()
            gate.proj.bias.zero_()
    model.norm = Norm()
    inputs = torch.randn(3, 4)
    with override_forward_context(ctx):
        if fail_second_pass:
            with pytest.raises(RuntimeError, match="interrupted loop"):
                model.forward(None, torch.arange(3), inputs_embeds=inputs)
        else:
            output = model.forward(None, torch.arange(3), inputs_embeds=inputs)
            assert [index for index, _ in calls] == [0, 1, 2, 3, 2, 3, 4, 5]
            assert calls[2] != calls[4] and calls[3] != calls[5]
            torch.testing.assert_close(output, inputs + 21)
    assert ctx.attn_metadata is original
    assert metadata.cos is metadata.sin is None


def test_cycle_input_is_preserved_when_decoder_updates_its_input_in_place():
    model = Glm54Model.__new__(Glm54Model)
    nn.Module.__init__(model)
    model.rope_frequency = model.rope_axes = None
    model.rope_layer_names = ()
    model.loop_layout = Glm54Layout(0, 1, 2, 1)
    model.start_layer, model.end_layer = 0, 2

    class Layer(nn.Module):
        use_sequence_parallel_moe = False

        def forward(self, positions, hidden, residual, scaling):
            return hidden.add_(2), None

    model.layers = nn.ModuleList([Layer(), Layer()])
    model.damp_gates = nn.ModuleList(DampGate(4) for _ in range(2))
    for gate in model.damp_gates:
        nn.init.zeros_(gate.proj.weight)
        nn.init.zeros_(gate.proj.bias)
    model.norm = nn.Identity()
    inputs = torch.randn(3, 4)
    saved = inputs.clone()
    output = model.forward(None, torch.arange(3), inputs_embeds=inputs)
    torch.testing.assert_close(output, saved + 2)
    torch.testing.assert_close(inputs, saved)


def test_decode_graph_preserves_python_loop_execution(monkeypatch):
    value = config()
    text = value.model_config.hf_config
    text.hidden_size = 4
    text.vocab_size = 8
    text.model_type = "glm_loop"
    text.rms_norm_eps = 1e-5
    text.indexer_types = ["full"] * text.num_hidden_layers
    value.scheduler_config = SimpleNamespace(max_num_batched_tokens=16)
    value.model_config.enforce_eager = False
    value.parallel_config.enable_eplb = False
    value.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    value.compilation_config.mode = CompilationMode.VLLM_COMPILE
    value.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    value.compilation_config.static_all_moe_layers = []
    # Keep construction on CPU while exercising the inherited compile wrapper.
    monkeypatch.setattr(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(deepseek_v2, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(deepseek_v2, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(deepseek_v2, "make_layers", lambda *args, **kwargs: (0, 0, nn.ModuleList()))
    monkeypatch.setattr(deepseek_v2, "get_fused_shared_expert_layers", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek_v2, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    compile_init = Mock(side_effect=AssertionError("Python attention state must not be traced by Dynamo"))
    monkeypatch.setattr(TorchCompileWithNoGuardsWrapper, "__init__", compile_init)

    model = Glm54Model(vllm_config=value)
    model.loop_layout = Glm54Layout(0, 0, 2, 0)
    compile_init.assert_not_called()
    inputs = torch.randn(6, 4)
    positions = torch.arange(6).repeat(3, 1)
    torch.testing.assert_close(model(None, positions, inputs_embeds=inputs), inputs)
    assert value.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY


class PhysicalLayer(nn.Module):
    """Stands in for a decoder layer, keeping the attention attributes GLM-5.4 reads."""

    indexer_slots: list | None = None  # where set, the slots whose stand-in would build an indexer

    def __init__(self, *, vllm_config, prefix, topk_indices_buffer, index_group_builder, config=None):
        super().__init__()
        config = config if config is not None else vllm_config.model_config.hf_config
        slot = int(prefix.rsplit(".", 1)[-1])
        if self.indexer_slots is not None and not _should_skip_indexer_init(
            config, f"{prefix}.self_attn", should_reuse_topk(config, slot)
        ):
            self.indexer_slots.append(slot)
        self.hidden_size, self.use_mha, self.use_sequence_parallel_moe = 4, False, False
        self.routed_scaling_factor = 1.0
        self.mlp = nn.Linear(4, 4, bias=False)
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.self_attn = nn.Module()
        wrapper = nn.Module()
        wrapper.hidden_size, wrapper.output_token_shard_size = 4, 1
        attention = nn.Module()
        attention.kv_lora_rank, attention.qk_rope_head_dim = 512, 64
        attention.layer_name = f"{prefix}.self_attn.attn"
        attention.impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
        attention.impl.use_index_cache = False
        attention.impl.topk_indices_buffer = topk_indices_buffer
        attention.impl.index_group_builder = index_group_builder
        wrapper.mla_attn = attention
        wrapper.impl = attention.impl
        self.self_attn.mla_attn = wrapper
        vllm_config.compilation_config.static_forward_context[attention.layer_name] = attention
        vllm_config.compilation_config.static_all_moe_layers.append(f"{prefix}.mlp.experts")


class ComputingLayer(PhysicalLayer):
    """A stand-in layer whose output depends on its slot, so a cycle run in the wrong place shows."""

    def __init__(self, *, prefix, **kwargs):
        super().__init__(prefix=prefix, **kwargs)
        self.layer_idx = extract_layer_index(prefix)

    def forward(self, positions, hidden, residual, scaling):
        inputs = hidden if residual is None else hidden + residual
        return self.mlp(inputs) * (self.layer_idx + 1), inputs


def sfa_impl(layer):
    """The attention of a stand-in layer: a decoder layer's own, or the one a later cycle reuses."""
    attention = layer.self_attn.mla_attn.impl
    return attention.source.impl if hasattr(attention, "source") else attention


class Norm(nn.Module):
    """A stand-in for the final norm that folds the residual stream like upstream's."""

    def forward(self, hidden, residual=None):
        return hidden if residual is None else (hidden + residual, residual)


def loop_model_config(prelude, loop_layers, cycles, coda, indexer_types=None):
    """A model with ``prelude + cycles * loop_layers + coda`` execution slots."""
    value = config()
    physical = prelude + loop_layers + coda
    value.model_config.hf_config = text = glm54_config.GlmLoopTextConfig(
        first_k_dense_replace=min(2, prelude),
        loop_prelude_layers=prelude,
        loop_layers=loop_layers,
        loop_cycles=cycles,
        loop_coda_layers=coda,
        loop_swa_window=128,
        num_hidden_layers=physical,
        q_lora_rank=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_attention_heads=16,
        hidden_size=4,
        vocab_size=8,
        rms_norm_eps=1e-5,
    )
    if indexer_types is not None:
        text.indexer_types = indexer_types
    value.scheduler_config = SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2)
    value.parallel_config.enable_eplb = False
    value.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=0)
    value.compilation_config.static_forward_context = {}
    value.compilation_config.static_all_moe_layers = []
    return value


def expanded_slots_config():
    """A model with 8 execution slots and one shared indexer after each full one."""
    return loop_model_config(2, 2, 2, 2, ["full", "shared"] * 3)


def build_model_on_cpu(monkeypatch, pp_rank=0, pp_size=1, layer=PhysicalLayer, norm=nn.Identity):
    monkeypatch.setattr(glm54_model, "DeepseekV2DecoderLayer", layer)
    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=pp_rank, world_size=pp_size)
    )
    monkeypatch.setattr(offloader, "get_offloader", lambda: SimpleNamespace(wrap_modules=list))
    monkeypatch.setattr(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(deepseek_v2, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(deepseek_v2, "get_fused_shared_expert_layers", lambda *args, **kwargs: [])
    monkeypatch.setattr(deepseek_v2, "RMSNorm", lambda *args, **kwargs: norm())


@pytest.mark.parametrize("partition", ["2,6", "6,2", "2,4,2", "1,1,4,2", "1,6,1", "1,1,6", "7,1", "1,7"])
def test_pipeline_stages_hand_off_the_state_the_next_stage_consumes(partition):
    class Layer(nn.Module):
        use_sequence_parallel_moe = False

        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, positions, hidden, residual, scaling):
            inputs = hidden if residual is None else hidden + residual
            return torch.full_like(inputs, self.index + 1), inputs

    class Norm(nn.Module):
        def forward(self, hidden, residual=None):
            return hidden if residual is None else (hidden + residual, residual)

    def build(start, end):
        model = Glm54Model.__new__(Glm54Model)
        nn.Module.__init__(model)
        model.loop_layout = Glm54Layout(2, 2, 2, 6)
        model.rope_frequency = model.rope_axes = None
        model.rope_layer_names = ()
        model.start_layer, model.end_layer = start, end
        model.layers = nn.ModuleList(Layer(index) for index in [0, 1, 2, 3, 2, 3, 4, 5])
        model.damp_gates = nn.ModuleList(DampGate(4) for _ in range(2))
        for gate in model.damp_gates:
            with torch.no_grad():
                gate.proj.weight.zero_()
                gate.proj.bias.zero_()
        model.norm = Norm()
        return model

    inputs, positions = torch.randn(3, 4), torch.arange(3)
    reference = build(0, 8)
    expected = reference.forward(None, positions, inputs_embeds=inputs)
    torch.testing.assert_close(expected, inputs + 21)
    sizes = [int(size) for size in partition.split(",")]
    starts = [sum(sizes[:index]) for index in range(len(sizes))]
    state = None
    for start, size in zip(starts, sizes):
        stage = build(start, start + size)
        output = stage.forward(
            None, positions, intermediate_tensors=state, inputs_embeds=inputs if start == 0 else None
        )
        if start + size < 8:
            assert isinstance(output, IntermediateTensors)
            assert sorted(output.tensors) == sorted(glm54_handoff_keys(reference.loop_layout, start + size))
            state = output
    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    ("rank", "owned", "first", "last", "keys", "moe_calls"),
    [
        (0, (0, 2), True, False, ["hidden_states", "residual"], (0, 1)),
        (1, (2, 6), False, False, ["hidden_states"], (2, 3, 2, 3)),
        (2, (6, 8), False, True, ["hidden_states"], (6, 7)),
    ],
)
def test_pipeline_stage_builds_only_its_own_layers(monkeypatch, rank, owned, first, last, keys, moe_calls):
    value = expanded_slots_config()
    value.parallel_config.pipeline_parallel_size = 3
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,2")
    build_model_on_cpu(monkeypatch, pp_rank=rank, pp_size=3)
    model = Glm54Model(vllm_config=value, prefix="model")
    assert (model.start_layer, model.end_layer) == owned
    assert [isinstance(layer, PPMissingLayer) for layer in model.layers] == [
        not owned[0] <= slot < owned[1] for slot in range(8)
    ]
    assert isinstance(model.embed_tokens, PPMissingLayer) is not first
    assert isinstance(model.norm, PPMissingLayer) is not last
    # Every stage starts on its full-indexer layer, whose top-k buffer the shared layers reuse.
    implementations = [sfa_impl(layer) for layer in model.layers if not isinstance(layer, PPMissingLayer)]
    assert len(implementations) == owned[1] - owned[0]
    assert len({id(impl.topk_indices_buffer) for impl in implementations}) == 1
    context = value.compilation_config.static_forward_context
    assert {int(name.split(".")[2]) for name in context} == set(range(*owned))
    tensors = model.make_empty_intermediate_tensors(3, torch.float32, "cpu").tensors
    assert list(tensors) == keys and all(tensor.shape == (3, 4) for tensor in tensors.values())
    assert value.compilation_config.static_all_moe_layers == [f"model.layers.{slot}.mlp.experts" for slot in moe_calls]


def test_stage_plans_give_each_stage_whole_cycles_of_the_loop():
    layout = Glm54Layout(26, 28, 2, 78)
    first = Glm54StagePlan((0, 0), (0, 16), (0, 0), 2, 0, 1)
    second = Glm54StagePlan((0, 0), (16, 28), (0, 0), 2, 1, 1)
    prelude, coda = Glm54StagePlan((0, 26), None, (0, 0), 2, 0, 1), Glm54StagePlan((0, 0), None, (82, 106), 2, 0, 1)
    assert glm54_stage_plans(layout, [26, 32, 24, 24]) == [prelude, first, second, coda]
    # Slots are counted in execution order, so the prelude may share the loop's first layers ...
    assert glm54_stage_plans(layout, [34, 24, 24, 24]) == [
        Glm54StagePlan((0, 26), (0, 4), (0, 0), 3, 0, 0),
        Glm54StagePlan((0, 0), (4, 16), (0, 0), 3, 1, 0),
        Glm54StagePlan((0, 0), (16, 28), (0, 0), 3, 2, 0),
        Glm54StagePlan((0, 0), None, (82, 106), 3, 0, 0),
    ]
    # ... and the last stage sharing the loop may run the coda.
    assert glm54_stage_plans(layout, [26, 32, 48]) == [
        prelude,
        first,
        Glm54StagePlan((0, 0), (16, 28), (82, 106), 2, 1, 1),
    ]
    assert first.slots(layout) == (*range(26, 42), *range(54, 70))
    assert second.slots(layout) == (*range(42, 54), *range(70, 82))
    assert [glm54_handoff_keys(layout, cut) for cut in (26, 42, 82)] == [
        ["hidden_states"],
        ["hidden_states", "residual", "cycle_input"],
        ["hidden_states"],
    ]
    with pytest.raises(ValueError, match="stage 0 runs 1 of the 56 loop executions"):
        glm54_stage_plans(layout, [27, 79])
    with pytest.raises(ValueError, match=r"Pipeline partition \[26, 32, 24\] does not cover the 106 execution slots"):
        glm54_stage_plans(layout, [26, 32, 24])


@pytest.mark.parametrize(
    ("rank", "owned", "first", "last", "keys", "moe_calls", "regions"),
    [
        (0, (0, 2), True, False, ["hidden_states", "residual"], (0, 1), ((0, 2), None, (0, 0), 0)),
        (1, (2, 8), False, False, ["hidden_states"], (2, 3, 2, 3), ((0, 0), (0, 2), (0, 0), 0)),
        (
            2,
            (4, 10),
            False,
            False,
            ["hidden_states", "residual", "cycle_input"],
            (4, 5, 4, 5),
            ((0, 0), (2, 4), (0, 0), 1),
        ),
        (3, (10, 12), False, True, ["hidden_states"], (10, 11), ((0, 0), None, (10, 12), 0)),
    ],
)
def test_stages_that_share_the_loop_build_both_cycles_of_their_loop_layers(
    monkeypatch, rank, owned, first, last, keys, moe_calls, regions
):
    value = loop_model_config(2, 4, 2, 2)
    value.parallel_config.pipeline_parallel_size = 4
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    build_model_on_cpu(monkeypatch, pp_rank=rank, pp_size=4)
    model = Glm54Model(vllm_config=value, prefix="model")
    prelude, loop, coda, loop_index = regions
    plan = Glm54StagePlan(prelude, loop, coda, 2, loop_index, 1)
    # Only the stages that enter the loop leave the ordinary forward.
    assert model.stage_plan == (plan if loop is not None else None)
    assert (model.start_layer, model.end_layer) == owned
    built = [slot for slot, layer in enumerate(model.layers) if not isinstance(layer, PPMissingLayer)]
    assert built == list(plan.slots(model.loop_layout))
    if loop is not None:
        for layer in range(*loop):
            # The second cycle reuses this stage's own first-cycle layers.
            assert model.layers[6 + layer].mlp is model.layers[2 + layer].mlp
    assert isinstance(model.embed_tokens, PPMissingLayer) is not first
    assert isinstance(model.norm, PPMissingLayer) is not last
    # The later cycles' slots are the first cycle's layers under another name, down to their attention.
    implementations = [sfa_impl(layer) for layer in model.layers if not isinstance(layer, PPMissingLayer)]
    assert len(implementations) == len(built)
    context = value.compilation_config.static_forward_context
    assert {int(name.split(".")[2]) for name in context} == set(built)
    tensors = model.make_empty_intermediate_tensors(3, torch.float32, "cpu").tensors
    assert list(tensors) == keys and all(tensor.shape == (3, 4) for tensor in tensors.values())
    assert value.compilation_config.static_all_moe_layers == [f"model.layers.{slot}.mlp.experts" for slot in moe_calls]


def indexer_group_config():
    """Eight slots: two prelude layers, four loop layers of which the first selects for the other three."""
    value = loop_model_config(2, 4, 2, 2, ["full", "full", "full", "shared", "shared", "shared", "full", "full"])
    value.parallel_config.pipeline_parallel_size = 4
    return value


def test_a_stage_starting_inside_an_indexer_group_receives_the_groups_table(monkeypatch):
    value = indexer_group_config()
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    tables = []
    for rank in range(4):
        build_model_on_cpu(monkeypatch, pp_rank=rank, pp_size=4)
        model = Glm54Model(vllm_config=value, prefix="model")
        # Loop layers 2 and 3 of the first cycle, which the cut separates from their indexer.
        readers = [model.layers[slot] for slot in (4, 5) if not isinstance(model.layers[slot], PPMissingLayer)]
        buffer = sfa_impl(readers[0]).topk_indices_buffer if readers else None
        assert all(sfa_impl(layer).topk_indices_buffer is buffer for layer in readers)
        tables.append((model, buffer))
    first, second = tables[1][0], tables[2][0]
    # The stage before the cut sends the table its full indexer selected; the stage after it
    # owns a buffer for that table, shared by the layers of both cycles that read it.
    assert first.inbound_topk is None
    assert first.outbound_topk is sfa_impl(first.layers[2]).topk_indices_buffer
    assert second.inbound_topk is tables[2][1]
    assert second.outbound_topk is None
    assert second.inbound_topk is not first.outbound_topk
    assert second.inbound_topk.shape == (8, 2048) and not second.inbound_topk.any()
    assert tables[0][0].inbound_topk is tables[3][0].inbound_topk is None
    assert tables[0][0].outbound_topk is tables[3][0].outbound_topk is None


class TableLayer(ComputingLayer):
    """A stand-in whose output depends on the top-k table its slot reads; full indexers select one."""

    selects: dict[int, bool] = {}
    # Every slot with its own full indexer selects; a stage before the cut is then the only writer.

    def forward(self, positions, hidden, residual, scaling):
        inputs = hidden if residual is None else hidden + residual
        output = self.mlp(inputs) * (self.layer_idx + 1)
        table = sfa_impl(self).topk_indices_buffer
        if TableLayer.selects.get(self.layer_idx, False):
            table[: hidden.shape[0]].fill_(self.layer_idx)
        return output + table[: hidden.shape[0], :1].to(output.dtype), inputs


def test_a_cut_inside_an_indexer_group_sends_the_groups_table_with_the_hand_off(monkeypatch):
    inputs, positions = torch.randn(3, 4), torch.arange(3)
    value = indexer_group_config()
    TableLayer.selects = {slot: slot in (0, 1, 2, 10, 11) for slot in range(12)}
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", TableLayer.forward)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    whole = indexer_group_config()
    whole.parallel_config.pipeline_parallel_size = 1
    build_model_on_cpu(monkeypatch, layer=TableLayer, norm=Norm)
    reference = Glm54Model(vllm_config=whole, prefix="model")
    expected = reference.forward(None, positions, inputs_embeds=inputs)

    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    stages = []
    for rank in range(4):
        build_model_on_cpu(monkeypatch, layer=TableLayer, norm=Norm, pp_rank=rank, pp_size=4)
        stage = Glm54Model(vllm_config=value, prefix="model")
        stage.load_state_dict(reference.state_dict(), strict=False)
        stages.append(stage)

    pipeline = ThreadPipeline(4)
    monkeypatch.setattr(parallel_state, "get_pp_group", pipeline.group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)
    outputs: list = []
    errors: list = []

    def run(rank):
        try:
            pipeline.rank.value = rank
            state = HandOff(pipeline.wires[(rank - 1, rank)]) if rank else None
            output = stages[rank].forward(
                None, positions, intermediate_tensors=state, inputs_embeds=inputs if rank == 0 else None
            )
            if rank < 3:
                pipeline.pass_on(output.tensors, rank + 1)
            else:
                outputs.append(output)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors, errors[0]
    torch.testing.assert_close(outputs[0], expected)
    # The table travels once per microbatch, as a message right after the first cycle's hand-off.
    # The stage before the cut sends the table its full indexer selected with the first cycle's hand-off.
    assert sorted(pipeline.sent) == [
        (0, 1, ["hidden_states"]),
        (1, 2, ["cycle_input", "hidden_states", "residual"]),
        (1, 2, ["cycle_input", "hidden_states", "residual"]),
        (1, 2, ["topk_indices"]),
        (2, 1, ["cycle_input"]),
        (2, 3, ["hidden_states"]),
    ]
    sent = stages[1].outbound_topk
    torch.testing.assert_close(sent[:3], torch.full((3, sent.shape[1]), 2, dtype=sent.dtype))


class Wire:
    """A rendezvous between two directions' calls, kept in order like a point-to-point channel.

    As with HCCL, a message is taken when the peer asks for it: a send returns once its own
    message has been taken, a posted send returns at once, and a posted receive returns at once
    and is waited for later. What is asked for first is answered first, and what is sent first
    is taken first, whichever threads make the calls.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.messages: collections.deque = collections.deque()  # sent and not yet asked for: (tensors, taken, notice)
        self.places: collections.deque = collections.deque()  # asked for and not yet sent
        self.history = []  # what went each way, in order, for the error message
        self.label = None  # "0>1": set by the pipeline, for the error message

    def send(self, tensors, wait=True, notice=False):
        taken = threading.Event()
        kind = "notice" if notice else "microbatch"
        with self.lock:
            self.history.append(("sent", kind))
            if self.places:
                place = self.places.popleft()
                place["tensors"], place["notice"] = tensors, notice
                place["filled"].set()
                taken.set()
            else:
                self.messages.append((tensors, taken, notice))
        if wait:
            assert taken.wait(timeout=30), "the next stage never asked for this message"
        return taken

    def ask(self):
        """Takes what was sent first, or leaves a place for it: ``(tensors, notice, None)`` or a ``place``."""
        with self.lock:
            if self.messages:
                tensors, taken, notice = self.messages.popleft()
                taken.set()
                return tensors, notice, None
            self.places.append(place := {"filled": threading.Event()})
            return None, None, place

    @staticmethod
    def filled(place):
        assert place["filled"].wait(timeout=30), "the previous stage never sent this message"
        return place["tensors"], place["notice"]

    def receive(self, notice=False):
        # As on the hardware, a notice and a microbatch are read from one stream in order, but
        # only by the reader meant for them: taking the other kind is a protocol error.
        tensors, is_notice, place = self.ask()
        if place is not None:
            tensors, is_notice = self.filled(place)
        self.history.append(("took", "notice" if is_notice else "microbatch"))
        assert is_notice == notice, "the previous stage sent a {} where a {} was expected".format(
            "notice" if is_notice else "microbatch", "notice" if notice else "microbatch"
        )
        return tensors


class ThreadPipeline:
    """Carries the send and receive calls of stages that run in parallel threads."""

    def __init__(self, size):
        self.wires = {(src, dst): Wire() for src in range(size) for dst in range(size) if src != dst}
        for (src, dst), wire in self.wires.items():
            wire.label = f"{src}>{dst}"
        self.sent = []
        self.rank = threading.local()

    def group(self):
        rank, wires = self.rank.value, self.wires

        def send(tensors, dst, wait=True, notice=False, **kwargs):
            self.sent.append((rank, dst, sorted(tensors)))
            return wires[(rank, dst)].send(tensors, wait=wait, notice=notice)

        return SimpleNamespace(
            send_tensor_dict=lambda tensors, dst, **kwargs: send(tensors, dst, **kwargs),
            isend_tensor_dict=lambda tensors, dst, **kwargs: send(tensors, dst, wait=False, **kwargs),
            recv_tensor_dict=lambda src, **kwargs: wires[(src, rank)].receive(notice=False),
            isend_object=lambda obj, dst: send(obj, dst, wait=False, notice=True),
            recv_object=lambda src: wires[(src, rank)].receive(notice=True),
        )

    def bare(self):
        """A stage's side of moving one tensor without metadata, as the loop's gate goes."""
        pipeline = self

        class Posted:
            """A posted call: ``wait`` returns once the other stage has matched it."""

            def __init__(self, done):
                self.done = done

            def wait(self):
                assert self.done(), "the other stage never matched this tensor"

        def receive(group, buffer, src):
            # A posted receive: the asking stage's own thread takes its place in the wire's order at once
            # and the buffer is filled when the tensor has come, which ``wait`` waits for.
            tensors, _, place = pipeline.wires[(src, pipeline.rank.value)].ask()
            if tensors is not None:
                buffer.copy_(tensors["cycle_input"])
                return Posted(lambda: True)

            def done():
                if not place["filled"].wait(timeout=30):
                    return False
                buffer.copy_(place["tensors"]["cycle_input"])
                return True

            return Posted(done)

        def send(group, tensor, dst):
            rank = pipeline.rank.value
            pipeline.sent.append((rank, dst, ["cycle_input"]))
            taken = pipeline.wires[(rank, dst)].send({"cycle_input": tensor}, wait=False)
            return Posted(taken.wait)

        return receive, send

    def pass_on(self, tensors, dst):
        """What the worker does with a stage's return value."""
        rank = self.rank.value
        self.sent.append((rank, dst, sorted(tensors)))
        self.wires[(rank, dst)].send(tensors)

    def abort(self):
        for _ in range(3):
            for wire in self.wires.values():
                with wire.lock:
                    wire.messages.append(({}, threading.Event(), False))
                    for place in list(wire.places):
                        place["tensors"], place["notice"] = {}, False
                        place["filled"].set()


class HandOff:
    """The previous stage's output, received when the forward first reads it, as in the worker."""

    def __init__(self, wire):
        self.wire, self.state = wire, None

    @property
    def tensors(self):
        if self.state is None:
            self.state = self.wire.receive()
        return self.state

    def __getitem__(self, key):
        return self.tensors[key]


@pytest.mark.parametrize(
    ("shape", "partition", "messages"),
    [
        # Prelude | loop layers 0-1 | loop layers 2-3 | coda.
        (
            (2, 4, 2, 2),
            "2,4,4,2",
            [
                (0, 1, ["hidden_states"]),
                # The first cycle goes on the loop's own channel with the loop's input; the second,
                # which the stage hands on as its result, with the loop's input again, unused.
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (2, 1, ["cycle_input"]),
                (2, 3, ["hidden_states"]),
            ],
        ),
        # Prelude | one loop layer each; the last stage sharing the loop also runs the coda.
        (
            (1, 3, 2, 2),
            "1,2,2,4",
            [
                (0, 1, ["hidden_states"]),
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (2, 3, ["cycle_input", "hidden_states", "residual"]),
                (2, 3, ["cycle_input", "hidden_states", "residual"]),
                (3, 1, ["cycle_input"]),
                (3, 2, ["cycle_input"]),
            ],
        ),
        # Three cycles, crossed twice in each.
        (
            (1, 3, 3, 1),
            "1,3,7",
            [
                (0, 1, ["hidden_states"]),
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (1, 2, ["hidden_states", "residual"]),
                (1, 2, ["cycle_input", "hidden_states", "residual"]),
                (2, 1, ["cycle_input"]),
                (2, 1, ["cycle_input"]),
            ],
        ),
    ],
)
def test_stages_that_share_the_loop_reproduce_the_unsplit_model(monkeypatch, shape, partition, messages):
    inputs, positions = torch.randn(3, 4), torch.arange(3)
    # Later-cycle layers are the first cycle's layers under another name.
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", ComputingLayer.forward)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    build_model_on_cpu(monkeypatch, layer=ComputingLayer, norm=Norm)
    reference = Glm54Model(vllm_config=loop_model_config(*shape), prefix="model")
    expected = reference.forward(None, positions, inputs_embeds=inputs)

    sizes = [int(size) for size in partition.split(",")]
    value = loop_model_config(*shape)
    value.parallel_config.pipeline_parallel_size = len(sizes)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    stages = []
    for rank in range(len(sizes)):
        build_model_on_cpu(monkeypatch, layer=ComputingLayer, norm=Norm, pp_rank=rank, pp_size=len(sizes))
        stage = Glm54Model(vllm_config=value, prefix="model")
        stage.load_state_dict(reference.state_dict(), strict=False)
        stages.append(stage)

    pipeline = ThreadPipeline(len(sizes))
    monkeypatch.setattr(parallel_state, "get_pp_group", pipeline.group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)
    outputs, errors = [], []

    def run(rank):
        try:
            pipeline.rank.value = rank
            state = HandOff(pipeline.wires[(rank - 1, rank)]) if rank else None
            output = stages[rank].forward(
                None, positions, intermediate_tensors=state, inputs_embeds=inputs if rank == 0 else None
            )
            if rank < len(sizes) - 1:
                pipeline.pass_on(output.tensors, rank + 1)
            else:
                outputs.append(output)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(len(sizes))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors, errors[0]
    assert all(not thread.is_alive() for thread in threads)
    assert len(outputs) == 1
    torch.testing.assert_close(outputs[0], expected)
    assert sorted(pipeline.sent) == sorted(messages)


class State(dict):
    """A hand-off the runner built itself, for a forward that takes its input another way."""

    @property
    def tensors(self):
        return self


_call_ids = itertools.count()


def next_call_id():
    """What vLLM's engine numbers each call it sends to the workers."""
    return next(_call_ids)


class Calls(queue.Queue):
    """The engine's queue of calls for one worker.

    A call is queued as vLLM's worker wrapper queues it: ``(call_id, method, args, kwargs, output_rank)``.
    """

    def readable(self):
        return not self.empty()

    def dequeue(self):
        return self.get()


class SampleRing:
    """Upstream's ring of sampled tokens on a stage but the last, with the waiting left out.

    A forward takes the oldest place (``take``). The step's sampling call reserves the last place
    for what the step samples and has the oldest reserved place posted (``reserve``). A forward
    must not take a place that is only reserved: upstream stops the worker there. A loop stage's
    ring keeps ``pp_size - 1`` places; see ``NPUWorker._shorten_sample_ring``.
    """

    def __init__(self, places, distance):
        self.places: collections.deque = collections.deque([None] * places)
        self.distance = distance  # pp_size: a forward may need what was sampled this many steps before
        self.reserved, self.applied = [], []  # steps whose sampling reserved a place; whose tokens a forward got
        self.trace = []  # what happened, in order: for the message of a failed assertion

    def take(self, step, early, second):
        self.trace.append(("take", step, early))
        oldest = self.places.popleft()
        assert oldest is None or oldest[0] == "posted", (
            "a forward took a place the step before did not have posted",
            self.trace,
        )
        self.places.append(None)
        if oldest is not None:
            # Places are taken in the order they were reserved, each once.
            assert oldest[1] == self.reserved[len(self.applied)], (step, early, oldest[1], self.trace)
            self.applied.append(oldest[1])
        # A request is not run again sooner than ``distance`` steps after it sampled, and no later:
        # by its next forward the tokens it sampled then are written back.
        needed = step - self.distance
        assert needed not in self.reserved or needed in self.applied, (
            "a forward ran before the tokens it needs were written back",
            step,
            early,
            needed,
            self.trace,
        )

    def reserve(self, step):
        self.trace.append(("reserve", step))
        assert self.places[-1] is None, (
            "two sampling calls reserved one place: an engine step took no place",
            self.trace,
        )
        self.reserved.append(step)
        self.places[-1] = ["reserved", step]
        if self.places[0] is not None and self.places[0][0] == "reserved":
            self.places[0][0] = "posted"


class StageWorker:
    """Stands in for the worker of a loop stage, the way ``NPUWorker`` runs it."""

    def __init__(self, stage, chunks, positions, wire):
        self.stage, self.chunks, self.positions, self.wire = stage, chunks, positions, wire
        # As the real worker sees it: the runner's model is the registered model, the loop pipeline
        # is kept by the model inside it.
        self.registered = SimpleNamespace(model=stage)
        self.loop: LoopStageDriver | None = None
        self.stopped = False
        self.handed, self.sampled, self.events, self.seconds = [], [], [], []
        self.ring = SampleRing(places=3, distance=4)

    def stop(self):
        self.stopped = True

    @property
    def pipeline(self):
        return loop_model(self.registered).loop_pipeline

    def execute_model(self, scheduler_output):
        assert self.loop is not None
        return self.loop.execute(scheduler_output)

    def sample_tokens(self, grammar_output):
        assert self.loop is not None
        self.loop.finish_ahead()
        # As the model runner: sampled from the batch its last forward prepared, so that forward
        # must be the second trip of this very step.
        assert self.events[-1] == ("hand", grammar_output.step), (self.events[-4:], grammar_output.step)
        self.sampled.append(grammar_output.step)
        self.ring.reserve(grammar_output.step)

    def take_handoff(self):
        return HandOff(self.wire.wires[(self.wire.rank.value - 1, self.wire.rank.value)])

    def blank_handoff(self):
        return State(hidden_states=torch.zeros(3, 4))

    def forward_step(self, scheduler_output, intermediate_tensors, hand_off=True, early=False, second=False, ring=True):
        # As the model runner: every forward takes a place in the ring, a step without tokens too.
        if ring:
            self.ring.take(scheduler_output.index, early, second)
        chunk = self.chunks[scheduler_output.index]
        if chunk is None:
            return  # as the model runner: a step without tokens does not reach the model
        if second:
            self.seconds.append(scheduler_output.index)
        rank = self.wire.rank.value
        self.events.append(("start" if early else "hand", scheduler_output.index))
        output = self.stage.forward(None, self.positions, intermediate_tensors=intermediate_tensors, inputs_embeds=None)
        if hand_off:
            self.handed.append(scheduler_output.index)
            self.wire.pass_on(output.tensors, rank + 1)


@pytest.mark.parametrize("cut_inside_group", [False, True])
@pytest.mark.parametrize("policy", ["eager", "none", "random", "gaps"])
def test_loop_stages_start_the_next_microbatch_before_finishing_the_current_one(monkeypatch, cut_inside_group, policy):
    """With the engine issuing steps ahead, a loop stage starts the next microbatch's first trip
    before the current microbatch's second trip, and still hands on the step's own microbatch."""
    random.seed(7)
    positions = torch.arange(3)
    # "gaps": steps that bring no tokens between ones that do.
    chunks = [None if policy == "gaps" and step % 3 == 1 else torch.randn(3, 4) for step in range(6)]
    value = indexer_group_config() if cut_inside_group else loop_model_config(2, 4, 2, 2)
    whole = indexer_group_config() if cut_inside_group else loop_model_config(2, 4, 2, 2)
    whole.parallel_config.pipeline_parallel_size = 1
    value.parallel_config.pipeline_parallel_size = 4
    monkeypatch.setattr(glm54_config, "overlap_loop_stages", lambda *_: True)
    layer = ComputingLayer if not cut_inside_group else TableLayer
    if cut_inside_group:
        TableLayer.selects = {slot: slot in (0, 1, 2, 10, 11) for slot in range(12)}
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", layer.forward)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    build_model_on_cpu(monkeypatch, layer=layer, norm=Norm)
    reference = Glm54Model(vllm_config=whole, prefix="model")
    expected = [reference.forward(None, positions, inputs_embeds=chunk) for chunk in chunks if chunk is not None]

    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    stages = []
    for rank in range(4):
        build_model_on_cpu(monkeypatch, layer=layer, norm=Norm, pp_rank=rank, pp_size=4)
        stage = Glm54Model(vllm_config=value, prefix="model")
        stage.load_state_dict(reference.state_dict(), strict=False)
        stages.append(stage)
    # Only the two stages sharing the loop keep a microbatch between steps.
    assert [stage.loop_pipeline is not None for stage in stages] == [False, True, True, False]

    pipeline = ThreadPipeline(4)
    monkeypatch.setattr(parallel_state, "get_pp_group", pipeline.group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)

    steps = [
        SimpleNamespace(index=step, total_num_scheduled_tokens=0 if chunk is None else 3)
        for step, chunk in enumerate(chunks)
    ]
    grammars = [SimpleNamespace(step=step) for step in range(len(chunks))]
    queues = [Calls() for _ in stages]
    workers = [StageWorker(stages[rank], chunks, positions, pipeline) for rank in (1, 2)]
    for rank, worker in zip((1, 2), workers):
        worker.loop = LoopStageDriver(
            worker,
            queues[rank],
            lambda tensors, dst: pipeline.group().send_tensor_dict(tensors, dst=dst),
            lambda src: pipeline.group().recv_tensor_dict(src=src),
            first_rank=1,
            rank=rank,
            loop_stages=2,
            post=lambda obj, dst: pipeline.group().isend_object(obj, dst=dst),
            take=lambda src: pipeline.group().recv_object(src=src),
        )
    receive_gate, send_gate = pipeline.bare()
    # The loop's gate goes as a bare tensor: it is posted when the microbatch's first trip runs, on both sides.
    monkeypatch.setattr(glm54_model, "receive_tensor", receive_gate)
    monkeypatch.setattr(glm54_model, "send_tensor", send_gate)
    outputs, errors = [], []

    def plain(rank):
        # The stages before and after the loop run every step in turn, as upstream's worker does.
        try:
            pipeline.rank.value = rank
            for step in steps:
                if step.total_num_scheduled_tokens == 0:
                    continue
                state = None if rank == 0 else HandOff(pipeline.wires[(rank - 1, rank)])
                output = stages[rank].forward(
                    None, positions, intermediate_tensors=state, inputs_embeds=chunks[step.index] if rank == 0 else None
                )
                if rank < 3:
                    pipeline.pass_on(output.tensors, rank + 1)
                else:
                    outputs.append(output)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    def serve(rank):
        # The engine's calls for a loop stage, one at a time, as its worker's loop takes them.
        try:
            pipeline.rank.value = rank
            worker = workers[rank - 1]
            # As vLLM's worker wrapper runs a call: _execute_worker_rpc unpacks the five places.
            while not worker.stopped and (request := queues[rank].dequeue())[1] != "stop":
                _call_id, method, args, kwargs, _output_rank = request
                getattr(worker, method)(*args, **kwargs)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    def engine():
        try:
            due = 0
            for step in steps:
                for calls in queues:
                    calls.put((next_call_id(), "execute_model", (step,), {}, None))
                if step.total_num_scheduled_tokens:
                    for calls in queues:
                        calls.put((next_call_id(), "sample_tokens", (grammars[step.index],), {}, None))
                due += step.total_num_scheduled_tokens > 0
                if (
                    step.total_num_scheduled_tokens
                    and policy in ("none", "random")
                    and (policy == "none" or random.random() < 0.5)
                ):
                    # This step is not issued ahead: the next one only once this one is out of the last stage.
                    while len(outputs) < due and not errors:
                        time.sleep(0.001)
        finally:
            for calls in queues:
                calls.put((next_call_id(), "stop", (), {}, None))

    threads = [threading.Thread(target=plain, args=(rank,)) for rank in (0, 3)]
    threads += [threading.Thread(target=serve, args=(rank,)) for rank in (1, 2)]
    threads.append(threading.Thread(target=engine))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors, errors[0]
    assert all(not thread.is_alive() for thread in threads)
    run = [step.index for step in steps if step.total_num_scheduled_tokens]
    for output, want in zip(outputs, expected):
        torch.testing.assert_close(output, want)
    assert len(outputs) == len(expected)
    # Each loop stage hands on the step's own microbatch, once per step and in step order, and samples each step once.
    for worker in workers:
        assert worker.handed == run
        # Every step goes through the runner's second trip exactly once: that trip leaves out what the first did.
        assert worker.seconds == run
        assert sorted(worker.sampled) == run
    messages = [
        (0, 1, ["hidden_states"]),
        (1, 2, ["cycle_input", "hidden_states", "residual"]),
        (2, 1, ["cycle_input"]),
        (1, 2, ["cycle_input", "hidden_states", "residual"]),
        (2, 3, ["hidden_states"]),
    ]
    if cut_inside_group:
        messages.append((1, 2, ["topk_indices"]))
    look_aheads = [message for message in pipeline.sent if message[2] == ["look_ahead"]]
    # A microbatch costs the same hand-offs as a relayed one; the stages only add the first stage's look-ahead notices.
    assert sorted(message for message in pipeline.sent if message[2] != ["look_ahead"]) == sorted(messages * len(run))
    first, last = workers
    if policy in ("eager", "gaps"):
        assert look_aheads
        # The first stage started the next microbatch before handing on the current one.
        events = first.events
        assert any(
            events.index(("start", ahead)) < events.index(("hand", step))
            for step, ahead in zip(run, run[1:])
            if ("start", ahead) in events and ("hand", step) in events
        )
    # Nothing is left of the microbatches the loop stages kept between their trips.
    assert all(stage.loop_pipeline is None or not stage.loop_pipeline.states for stage in stages)


@pytest.mark.parametrize(
    ("overlapped", "policy"),
    [(True, "eager"), (True, "none"), (True, "gaps"), (False, "eager")],
)
@pytest.mark.parametrize(
    ("prelude", "loop_stages", "coda", "shares_tables"),
    [
        (2, 3, 2, False),
        (2, 3, 2, True),
        (2, 4, 2, False),
        (2, 4, 2, True),
        # Eight stages, as on eight cards: the prelude and the coda are cut too.
        (4, 4, 4, False),
        (4, 4, 4, True),
    ],
)
def test_loop_stages_share_the_loop_three_and_four_ways(
    monkeypatch, prelude, loop_stages, coda, shares_tables, overlapped, policy
):
    """With the loop on three or four stages, relayed or overlapped, the outputs match the whole model's.
    Overlapped, every loop stage starts the next microbatch's first trip before the current one's second
    trip, and only the first stage is sent the gate it starts the second cycle from. As in the checkpoint,
    the stages after the first start inside a group of layers sharing one indexer, so each of them is sent
    the table the stage before selected."""
    random.seed(7)
    positions = torch.arange(3)
    chunks = [None if policy == "gaps" and step % 3 == 1 else torch.randn(3, 4) for step in range(6)]
    # Two loop layers per stage, so the cuts fall after loop layers 2, 4, ...: with a full indexer at loop
    # layers 0, 3, 7, ..., every cut lies inside a group of layers that read one indexer.
    kinds = ["full"] * (prelude + 2 * loop_stages + coda)
    if shares_tables:
        kinds[prelude : prelude + 2 * loop_stages] = [
            "full" if layer == 0 or layer % 4 == 3 else "shared" for layer in range(2 * loop_stages)
        ]
    before, after = prelude // 2, coda // 2  # stages before the loop and after it
    size = before + loop_stages + after
    first, last = before, before + loop_stages - 1  # the pipeline ranks sharing the loop
    value = loop_model_config(prelude, 2 * loop_stages, 2, coda, kinds)
    value.parallel_config.pipeline_parallel_size = size
    whole = loop_model_config(prelude, 2 * loop_stages, 2, coda, kinds)
    whole.parallel_config.pipeline_parallel_size = 1
    monkeypatch.setattr(glm54_config, "overlap_loop_stages", lambda *_: overlapped)
    layer = TableLayer if shares_tables else ComputingLayer
    if shares_tables:
        layout = Glm54Layout(prelude, 2 * loop_stages, 2, prelude + 2 * loop_stages + coda)
        pattern = expanded_index_pattern(kinds, layout)
        TableLayer.selects = {slot: role == "F" for slot, role in enumerate(pattern)}
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", layer.forward)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
    build_model_on_cpu(monkeypatch, layer=layer, norm=Norm)
    reference = Glm54Model(vllm_config=whole, prefix="model")
    expected = [reference.forward(None, positions, inputs_embeds=chunk) for chunk in chunks if chunk is not None]

    partition = ",".join(["2"] * before + ["4"] * loop_stages + ["2"] * after)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", partition)
    stages = []
    for rank in range(size):
        build_model_on_cpu(monkeypatch, layer=layer, norm=Norm, pp_rank=rank, pp_size=size)
        stage = Glm54Model(vllm_config=value, prefix="model")
        stage.load_state_dict(reference.state_dict(), strict=False)
        stages.append(stage)
    keeps = [first <= rank <= last for rank in range(size)]
    assert [stage.loop_pipeline is not None for stage in stages] == [kept and overlapped for kept in keeps]

    pipeline = ThreadPipeline(size)
    monkeypatch.setattr(parallel_state, "get_pp_group", pipeline.group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)

    steps = [
        SimpleNamespace(index=step, total_num_scheduled_tokens=0 if chunk is None else 3)
        for step, chunk in enumerate(chunks)
    ]
    grammars = [SimpleNamespace(step=step) for step in range(len(chunks))]
    queues = [Calls() for _ in stages]
    driven = list(range(first, last + 1)) if overlapped else []  # loop stages run a step ahead
    workers = [StageWorker(stages[rank], chunks, positions, pipeline) for rank in driven]
    for worker, rank in zip(workers, driven):
        worker.loop = LoopStageDriver(
            worker,
            queues[rank],
            lambda tensors, dst: pipeline.group().send_tensor_dict(tensors, dst=dst),
            lambda src: pipeline.group().recv_tensor_dict(src=src),
            first_rank=first,
            rank=rank,
            loop_stages=loop_stages,
            post=lambda obj, dst: pipeline.group().isend_object(obj, dst=dst),
            take=lambda src: pipeline.group().recv_object(src=src),
        )
    receive_gate, send_gate = pipeline.bare()
    # The loop's gate goes as a bare tensor from the last stage to the first.
    monkeypatch.setattr(glm54_model, "receive_tensor", receive_gate)
    monkeypatch.setattr(glm54_model, "send_tensor", send_gate)
    outputs, errors = [], []

    def plain(rank):
        # A stage that runs every step in turn, as upstream's worker does.
        try:
            pipeline.rank.value = rank
            for step in steps:
                if step.total_num_scheduled_tokens == 0:
                    continue
                state = None if rank == 0 else HandOff(pipeline.wires[(rank - 1, rank)])
                output = stages[rank].forward(
                    None,
                    positions,
                    intermediate_tensors=state,
                    inputs_embeds=chunks[step.index] if rank == 0 else None,
                )
                if rank < size - 1:
                    pipeline.pass_on(output.tensors, rank + 1)
                else:
                    outputs.append(output)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    def serve(rank):
        # The engine's calls for a loop stage, one at a time, as its worker's loop takes them.
        try:
            pipeline.rank.value = rank
            worker = workers[rank - first]
            # As vLLM's worker wrapper runs a call: _execute_worker_rpc unpacks the five places.
            while not worker.stopped and (request := queues[rank].dequeue())[1] != "stop":
                _call_id, method, args, kwargs, _output_rank = request
                getattr(worker, method)(*args, **kwargs)
        except BaseException as err:
            errors.append(err)
            pipeline.abort()

    def engine():
        try:
            due = 0
            for step in steps:
                for rank in driven:
                    queues[rank].put((next_call_id(), "execute_model", (step,), {}, None))
                if step.total_num_scheduled_tokens:
                    for rank in driven:
                        queues[rank].put((next_call_id(), "sample_tokens", (grammars[step.index],), {}, None))
                due += step.total_num_scheduled_tokens > 0
                if step.total_num_scheduled_tokens and policy == "none":
                    # This step is not issued ahead: the next one only once this one is out of the last stage.
                    while len(outputs) < due and not errors:
                        time.sleep(0.001)
        finally:
            for rank in driven:
                queues[rank].put((next_call_id(), "stop", (), {}, None))

    threads = [threading.Thread(target=plain, args=(rank,)) for rank in range(size) if rank not in driven]
    threads += [threading.Thread(target=serve, args=(rank,)) for rank in driven]
    threads.append(threading.Thread(target=engine))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors, errors[0]
    assert all(not thread.is_alive() for thread in threads)
    run = [step.index for step in steps if step.total_num_scheduled_tokens]
    for output, want in zip(outputs, expected):
        torch.testing.assert_close(output, want)
    assert len(outputs) == len(expected)
    # Outside the loop a stage hands on what the one after it continues; the stage that ends the prelude and
    # the one that ends the loop hand on one folded tensor, like the model output.
    messages = []
    for rank in (*range(first), *range(last, size - 1)):
        unfused = rank < first - 1 or last < rank <= size - 2
        messages.append((rank, rank + 1, ["hidden_states", "residual"] if unfused else ["hidden_states"]))
    # The first cycle goes stage by stage with the loop's input and the last stage folds it: overlapped, it
    # sends the gate to the first stage alone; relayed, to every stage before it. The later cycles go stage
    # by stage the same way. What a loop stage hands on as its result carries the loop's input as well:
    # every message to a stage continuing the loop has the keys that stage declares.
    messages += [(rank, rank + 1, ["cycle_input", "hidden_states", "residual"]) for rank in range(first, last)] * 2
    messages += [(last, rank, ["cycle_input"]) for rank in ((first,) if overlapped else range(first, last))]
    if shares_tables:
        messages += [(rank, rank + 1, ["topk_indices"]) for rank in range(first, last)]
    look_aheads = [message for message in pipeline.sent if message[2] == ["look_ahead"]]
    assert sorted(message for message in pipeline.sent if message[2] != ["look_ahead"]) == sorted(messages * len(run))
    # Nothing is left of the microbatches a loop stage kept between its trips, nor of the gates it asked for.
    assert all(
        stage.loop_pipeline is None or not (stage.loop_pipeline.states or stage.loop_pipeline.gates) for stage in stages
    )
    if not overlapped or policy == "none":
        return
    # The first stage tells every other loop stage what it found ahead: each of them gets as many notices.
    told = collections.Counter(dst for _src, dst, _keys in look_aheads)
    assert all(told[rank] == told[first + 1] > 0 for rank in range(first + 1, last + 1))
    # Each loop stage hands on the step's own microbatch, once per step and in step order, and samples each
    # step once; every step goes through the runner's second trip exactly once.
    for worker in workers:
        assert worker.handed == run
        assert worker.seconds == run
        assert sorted(worker.sampled) == run
    # Upstream's ring has a place per engine step. Every step with tokens reserved one place and none
    # of the ring's rules was broken: the stand-in would have failed on a place taken twice, a step that
    # took none, or a forward that ran before the tokens it needs were written back.
    for worker in workers:
        assert worker.ring.reserved == run
        assert worker.ring.applied == run[: len(worker.ring.applied)]
    # Every loop stage started the next microbatch before handing on the current one.
    for worker in workers:
        assert worker.loop is not None
        events = worker.events
        assert any(
            events.index(("start", ahead)) < events.index(("hand", step))
            for step, ahead in zip(run, run[1:])
            if ("start", ahead) in events and ("hand", step) in events
        ), worker.loop.rank


def test_the_loop_pipeline_is_found_inside_the_registered_model():
    """The worker must not take a stage for a plain one: the pipeline is not on the runner's model itself."""
    pipeline = LoopPipeline.__new__(LoopPipeline)  # the worker only asks what it is; nothing of it is read here
    stage = SimpleNamespace(loop_pipeline=pipeline)
    assert loop_model(SimpleNamespace(model=stage)) is stage
    assert loop_model(stage) is stage
    assert loop_model(SimpleNamespace(model=SimpleNamespace())) is None
    assert loop_model(SimpleNamespace()) is None
    assert loop_model(SimpleNamespace(loop_pipeline="pipeline")) is None  # named like one, but not the pipeline


def test_a_worker_whose_runner_is_a_stand_in_is_not_a_loop_stage():
    """Other tests of this suite hand ``NPUWorker`` a mock for its runner, and a mock answers to any name.

    Such a worker has no queue of calls to read ahead of; it must take the plain path.
    """
    from vllm_ascend.worker.worker import NPUWorker

    worker = NPUWorker.__new__(NPUWorker)
    worker.model_runner = Mock()
    assert worker._loop_stage() is None
    assert worker._loop_stage() is None  # asked again on every call: the answer is kept, not asked of the mock


def test_a_forward_outside_the_ring_takes_no_sampled_tokens_and_keeps_the_rest(monkeypatch):
    """A forward that is not the first of its turn must leave the ring of sampled tokens alone and still
    go through the pipeline handler for everything else."""
    from vllm_ascend.worker import worker as worker_module
    from vllm_ascend.worker.worker import NPUWorker

    monkeypatch.setattr(worker_module, "get_ascend_config", lambda: SimpleNamespace(msmonitor_use_daemon=False))
    step = SimpleNamespace(total_num_scheduled_tokens=3, finished_req_ids=set(), preempted_req_ids=None)
    handler = SimpleNamespace(
        get_prev_sampled_outputs=Mock(return_value="tokens of an earlier step"),
        receive=Mock(return_value=True),
        on_req_idx_freed=Mock(),
    )
    seen: list = []

    def forward(scheduler_output, intermediate_tensors):
        current = runner.pp_handler
        seen.append((current.get_prev_sampled_outputs(), current.receive, current is handler))
        current.on_req_idx_freed(3)
        return None

    runner = SimpleNamespace(pp_handler=handler, execute_model=forward, is_pooling_model=False)
    worker = NPUWorker.__new__(NPUWorker)
    worker.model_runner, worker.profiler, worker._pp_transport = runner, None, None
    worker.log_memory_stats = Mock()

    worker.forward_step(step, None, hand_off=False)
    worker.forward_step(step, None, hand_off=False, ring=False)
    assert seen == [("tokens of an earlier step", handler.receive, True), (None, handler.receive, False)]
    handler.get_prev_sampled_outputs.assert_called_once()
    assert runner.pp_handler is handler

    def failing(scheduler_output, intermediate_tensors):
        raise ValueError("the forward failed")

    runner.execute_model = failing
    with pytest.raises(ValueError, match="the forward failed"):
        worker.forward_step(step, None, hand_off=False, ring=False)
    assert runner.pp_handler is handler  # put back on the way out of a failed forward too


@pytest.mark.parametrize("is_last_rank, handler", [(False, True), (True, True), (False, False)])
def test_a_loop_stage_ring_keeps_one_place_fewer(is_last_rank, handler):
    """A loop stage's first forward of a step is the next step's: it needs the tokens sampled one step
    sooner than any other stage, so its ring is one place shorter. The last stage has no ring."""
    from vllm_ascend.worker.worker import NPUWorker

    ring = collections.deque([None] * 4) if handler else None
    worker = NPUWorker.__new__(NPUWorker)
    worker.model_runner = SimpleNamespace(
        pp_handler=None if ring is None else SimpleNamespace(queue=ring, is_last_rank=is_last_rank)
    )
    worker._shorten_sample_ring()
    if ring is not None:
        assert len(ring) == (4 if is_last_rank else 3)


def test_a_loop_stage_finds_the_next_step_in_the_calls_the_engine_queues():
    """The first loop stage finds the next step's call on its queue by the call's name, which is not
    where the call starts: the wrapper queues ``(call_id, method, args, kwargs, output_rank)``. Read
    from the first place, the name never is the method's, and the stage takes every call on its
    queue for the current step's."""
    step, following = (SimpleNamespace(index=index, total_num_scheduled_tokens=3) for index in (0, 1))
    calls = Calls()
    for number, method, arguments in [
        (11, "sample_tokens", (step,)),
        (12, "execute_model", (following,)),
        (13, "stop", ()),
    ]:
        calls.put((number, method, arguments, {}, None))
    stage = LoopStageDriver(
        SimpleNamespace(pipeline=None),
        calls,
        lambda tensors, dst: None,
        lambda src: {},
        post=lambda obj, dst: None,
        take=lambda src: {},
        first_rank=1,
        rank=1,
        loop_stages=2,
    )

    stage._announce(sampled=True)

    assert stage._following is following  # and the step after it stays on the queue
    assert [call[0] for call in stage._held] == [11]
    assert calls.get()[0] == 13


def test_a_loop_stage_refuses_to_run_ahead_when_sampling_is_deferred():
    """The engine sends a step's sampling call right after its forward call unless structured output
    defers it; a step started ahead then could not be paired with its own sampling."""
    step = SimpleNamespace(index=0, total_num_scheduled_tokens=3, finished_req_ids=set(), preempted_req_ids=None)
    calls = Calls()
    calls.put((next_call_id(), "execute_model", (step,), {}, None))
    calls.put((next_call_id(), "execute_model", (SimpleNamespace(index=1, total_num_scheduled_tokens=3),), {}, None))
    worker = SimpleNamespace(pipeline=None)
    stage = LoopStageDriver(
        worker,
        calls,
        lambda tensors, dst: None,
        lambda src: {},
        post=lambda obj, dst: None,
        take=lambda src: {},
        first_rank=1,
        rank=1,
        loop_stages=2,
    )
    monkey = pytest.MonkeyPatch()
    monkey.setattr(LoopStageDriver, "_start", lambda self, scheduler_output: None)
    with pytest.raises(RuntimeError, match="deferred sampling"):
        stage.execute(step)
    monkey.undo()


def test_dummy_runs_of_stages_that_share_the_loop_do_not_talk_to_their_peers(monkeypatch):
    inputs, positions = torch.randn(3, 4), torch.arange(3)
    value = loop_model_config(2, 4, 2, 2)
    value.parallel_config.pipeline_parallel_size = 4
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "2,4,4,2")
    monkeypatch.setattr(glm54_model.Glm54LaterCycleLayer, "forward", ComputingLayer.forward)
    monkeypatch.setattr(glm54_model, "enable_sp", lambda config: False)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: None)
    for rank in range(4):
        build_model_on_cpu(monkeypatch, layer=ComputingLayer, norm=Norm, pp_rank=rank, pp_size=4)
        model = Glm54Model(vllm_config=value, prefix="model")
        group = SimpleNamespace(
            send_tensor_dict=Mock(side_effect=AssertionError("a dummy run must not send")),
            recv_tensor_dict=Mock(side_effect=AssertionError("a dummy run must not receive")),
        )
        monkeypatch.setattr(parallel_state, "get_pp_group", Mock(return_value=group))
        state = None if rank == 0 else model.make_empty_intermediate_tensors(3, torch.float32, "cpu")
        with override_mrv2_in_dummy_run(True):
            output = model.forward(
                None, positions, intermediate_tensors=state, inputs_embeds=inputs if rank == 0 else None
            )
        group.send_tensor_dict.assert_not_called()
        group.recv_tensor_dict.assert_not_called()
        if rank < 3:
            assert isinstance(output, IntermediateTensors)
        else:
            torch.testing.assert_close(output, torch.zeros(3, 4))

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, MagicMock, Mock, call

import pytest
import torch
import torch_npu
from torch import nn
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.config.compilation import CompilationMode
from vllm.distributed import parallel_state
from vllm.forward_context import override_forward_context
from vllm.model_executor import offloader
from vllm.model_executor.layers.quantization import dequant_linear
from vllm.model_executor.models import deepseek_v2
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

from vllm_ascend.attention import indexer as indexer_module
from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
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
from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.loop import (
    DampGate,
    LoopAttention,
    LoopKVCache,
    interleaved_rope,
    mrope_axis_map,
    use_model_rope,
)
from vllm_ascend.models.glm54.model import Glm54Model, expand_loop_moe_calls
from vllm_ascend.models.glm54.quantization import configure_indexer_wk
from vllm_ascend.ops import mla
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.ops.mla import mla_forward
from vllm_ascend.patch.worker.patch_deepseek_v2 import _should_skip_indexer_init
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod
from vllm_ascend.utils import should_reuse_topk, vllm_version_is


@pytest.fixture(autouse=True)
def standard_device_profile(monkeypatch):
    monkeypatch.setattr(glm54_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))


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


@pytest.mark.parametrize("field", ["enforce_eager", "pp", "tp_heads", "quant", "spec", "pd", "dtype", "cache", "dbo"])
def test_unsupported_execution_is_rejected(field):
    value = config()
    if field == "enforce_eager":
        value.model_config.enforce_eager = False
    elif field == "pp":
        value.parallel_config.pipeline_parallel_size = 2
    elif field == "tp_heads":
        value.parallel_config.tensor_parallel_size = 3
    elif field == "quant":
        value.quant_config = object()
    elif field == "spec":
        value.speculative_config = object()
    elif field == "pd":
        value.kv_transfer_config = KVTransferConfig(kv_connector="OtherConnector", kv_role="kv_both")
    elif field == "cache":
        value.cache_config.cache_dtype = "turboquant_4bit_nc"
    elif field == "dbo":
        value.parallel_config.enable_dbo = True
    else:
        value.model_config.dtype = torch.float16
    with pytest.raises(ValueError, match="PP=1" if field == "pp" else None):
        validate_glm54_config(value)


@pytest.mark.parametrize("mode", ["hisparse", "eagle", "pd"])
def test_text_model_rejects_unsupported_runtime_modes(mode):
    value = config()
    if mode == "hisparse":
        value.attention_config = SimpleNamespace(hisparse_config=object())
    elif mode == "eagle":
        value.speculative_config = SimpleNamespace(method="eagle")
    else:
        value.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_both")
    with pytest.raises(ValueError, match="GLM-5.4"):
        validate_glm54_config(value)


def test_catlass_pcp_producer_requires_compatible_layout_and_roles(monkeypatch):
    value = config()
    value.parallel_config.prefill_context_parallel_size = 8
    value.model_config.hf_config.num_attention_heads = 64
    value.model_config.hf_config.index_n_heads = 32
    value.model_config.hf_config.index_head_dim = 128
    value.cache_config.cache_dtype = "fp8"
    value.cache_config.block_size = 128
    value.attention_config.indexer_kv_dtype = "mxfp8"
    children = [
        {"kv_connector": name, "kv_role": "kv_producer"} for name in ("MooncakeConnectorV2", "AscendStoreConnector")
    ]
    value.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector", kv_role="kv_both", kv_connector_extra_config={"connectors": children}
    )
    profile = SimpleNamespace(device_adaptor_family=glm54_config.DeviceAdaptorFamily.FP8_OPTIMIZED)
    monkeypatch.setattr(glm54_config, "get_current_hardware_profile", lambda: profile)
    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)
    value.cache_config.block_size = 64
    with pytest.raises(ValueError, match="128-token"):
        validate_glm54_config(value)
    value.cache_config.block_size = 128
    value.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP=1"):
        validate_glm54_config(value)
    value.parallel_config.decode_context_parallel_size = 1
    children = value.kv_transfer_config.kv_connector_extra_config["connectors"]
    children[1]["kv_connector"] = "MooncakeConnectorV2"
    with pytest.raises(ValueError, match="MooncakeConnectorV2"):
        validate_glm54_config(value)
    children[1]["kv_connector"] = "AscendStoreConnector"
    children[0]["kv_role"] = "kv_consumer"
    value.kv_transfer_config.kv_role = "kv_producer"
    assert not glm54_config.uses_catlass_producer(value)


def test_empty_pcp_rank_still_publishes_its_window(monkeypatch):
    impl = Glm54SFAImpl.__new__(Glm54SFAImpl)
    impl.is_pcp_decode_sharded = False
    impl._parallel_o_proj = None
    impl.preprocess_type = PreprocessType.PROLOG_V3
    q = torch.ones(2, 1, 2)
    impl._sfa_preprocess_prolog_v3 = Mock(return_value=(None, q, q, None))
    impl._sync_pcp_kv_cache = Mock()
    impl._attend_window = Mock(side_effect=AssertionError("no query on this rank"))
    impl._v_up_proj = lambda t: t.flatten(1)
    impl.o_proj = lambda t: (t, None)
    cache = (torch.empty(1),)
    slots = torch.IntTensor([-1, -1])
    meta = SimpleNamespace(
        pcp_partitioned=True,
        num_prefills=0,
        pcp_has_global_prefill=True,
        num_actual_tokens=0,
        num_input_tokens=2,
        pcp_prolog_local_slots=slots,
        cos=q,
        sin=q,
    )
    layer = glm54_attention.LoopAttentionImpl(SimpleNamespace(impl=impl, layer_name="main", kv_cache=cache), 128)
    wait, save = Mock(), Mock()
    monkeypatch.setattr(attention_utils, "maybe_save_kv_layer_to_connector", save)
    monkeypatch.setattr(attention_utils, "wait_for_kv_layer_from_connector", wait)
    with override_forward_context(SimpleNamespace(attn_metadata={"main": meta})):
        result = layer.forward("window", torch.ones(2, 2), cache, meta, torch.ones(2, 2))
    torch.testing.assert_close(result, torch.zeros_like(result))
    wait.assert_called_once_with("window")
    impl._sync_pcp_kv_cache.assert_called_once_with(cache, meta)
    save.assert_called_once_with("window", list(cache))


def test_mtp_is_supported():
    value = config()
    value.speculative_config = SimpleNamespace(method="mtp")
    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)


@pytest.mark.parametrize("mode,cache_dtype", [("implicit", "int8"), ("explicit", "fp8"), ("multi", "int8")])
def test_local_hisparse_transfer(mode, cache_dtype):
    value = config()
    value.cache_config.cache_dtype = cache_dtype
    value.attention_config.hisparse_config = object() if mode == "explicit" else None
    child = {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"}
    extra_config: dict[str, Any] = {"connectors": [child]} if mode == "multi" else {"host_pool_gib": 8}
    value.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector" if mode == "multi" else "HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    validate_glm54_config(value)
    if mode == "multi":
        value.kv_transfer_config.kv_connector_extra_config["connectors"][0]["kv_role"] = "kv_consumer"
    else:
        value.kv_transfer_config.kv_role = "kv_producer"
    with pytest.raises(ValueError, match="kv_both"):
        validate_glm54_config(value)


def test_explicit_hisparse_requires_packed_kv_and_matching_connector():
    value = config()
    value.attention_config.hisparse_config = object()
    with pytest.raises(ValueError, match="packed C8"):
        validate_glm54_config(value)
    value.cache_config.cache_dtype = "int8"
    validate_glm54_config(value)
    value.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_consumer")
    with pytest.raises(ValueError, match="requires HiSparseConnector"):
        validate_glm54_config(value)


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
def test_hisparse_pd_consumer_requires_packed_kv(connector):
    value = config()
    value.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_role": "kv_consumer"},
                {"kv_connector": connector, "kv_role": "kv_consumer"},
            ]
        },
    )
    with pytest.raises(ValueError, match="packed C8"):
        validate_glm54_config(value)
    value.cache_config.cache_dtype = "int8"
    validate_glm54_config(value)


@pytest.mark.parametrize(
    "connector,role,cache_dtype,layerwise",
    [
        ("MooncakeConnectorV2", "kv_producer", "fp8", True),
        ("MooncakePullConnector", "kv_producer", "bfloat16", False),
        ("MooncakePullConnector", "kv_consumer", "int8", False),
    ],
)
def test_pd_accepts_mooncake_and_c8_cache_dtypes(connector, role, cache_dtype, layerwise):
    value = config()
    value.cache_config.cache_dtype = cache_dtype
    value.kv_transfer_config = KVTransferConfig(
        kv_connector=connector, kv_role=role, kv_connector_extra_config={"use_layerwise": layerwise}
    )

    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)


def test_pd_rejects_missing_transfer_role():
    value = config()
    value.cache_config.cache_dtype = "int8"
    value.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_both")
    value.kv_transfer_config.kv_role = None

    with pytest.raises(ValueError, match="exactly one KV transfer role"):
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


@pytest.mark.parametrize(
    ("tp_size", "dp_size", "enable_eplb"),
    [(1, 1, False), (8, 1, False), (4, 2, False), (8, 2, False), (8, 2, True)],
)
def test_supported_config(tp_size, dp_size, enable_eplb):
    value = config()
    value.parallel_config.tensor_parallel_size = tp_size
    value.parallel_config.data_parallel_size = dp_size
    value.parallel_config.enable_expert_parallel = True
    value.parallel_config.enable_eplb = enable_eplb
    value.cache_config.enable_prefix_caching = True
    value.quant_config = SimpleNamespace(get_name=lambda: "fp8")
    assert validate_glm54_config(value) == Glm54Layout(2, 2, 2, 6)


@pytest.mark.parametrize("cache_dtype", ["fp8", "int8"])
def test_decode_graph_with_mtp_and_c8_cache_is_accepted(cache_dtype):
    value = config()
    value.parallel_config.tensor_parallel_size = 4
    value.parallel_config.data_parallel_size = 2
    value.parallel_config.enable_expert_parallel = True
    value.parallel_config.enable_eplb = True
    value.model_config.enforce_eager = False
    value.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    value.cache_config.cache_dtype = cache_dtype
    value.speculative_config = SimpleNamespace(method="mtp")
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
    value = config()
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
    monkeypatch.setattr(
        sfa_v1.AscendSFABackend, "get_builder_cls", staticmethod(lambda: sfa_v1.AscendSFAMetadataBuilder)
    )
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
    impl.is_pcp_decode_sharded = False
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
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_indexer_wk_load_and_reload_preserve_fused_bf16_rows(monkeypatch, scale_dtype, hisparse):
    scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 32
    wk = nn.Module()
    wk.params_dtype = torch.bfloat16
    wk.quant_method = dequant_linear.DequantLinearMethod(AscendLinearMethod(scheme))
    wk.quant_method.bf16_method = Mock()  # Skip platform-specific GEMM packing.
    monkeypatch.setattr(dequant_linear, "_dequantize", Mock(side_effect=AssertionError("unsupported E8M0 cast")))
    monkeypatch.setattr(indexer_module.AscendSFAIndexerBackend, "__init__", lambda self, *_: nn.Module.__init__(self))
    backend = glm54_attention.Glm54HiSparseIndexerBackend if hisparse else glm54_attention.Glm54IndexerBackend
    backend(SimpleNamespace(wk=wk), 64)

    # Core loads FP8 bytes at offset zero. The last row belongs to weights_proj.
    fused = torch.full((3, 64), 7, dtype=torch.bfloat16)
    scales = torch.tensor([[126, 128], [127, 255]], dtype=torch.uint8)
    wk.weight_scale = nn.Parameter(scales.view(scale_dtype), requires_grad=False)
    for value in (1.5, -2.0):
        fp8 = fused.view(torch.float8_e4m3fn).reshape(-1, 64)[:2]
        fp8.copy_(torch.full((2, 64), value).to(fp8.dtype))
        wk.weight = nn.Parameter(fp8, requires_grad=False)
        wk.quant_method.process_weights_after_loading(wk)
        expected = value * scales.view(torch.float8_e8m0fnu).float().repeat_interleave(32, dim=1)
        torch.testing.assert_close(fused[:2], expected.bfloat16(), equal_nan=True)
        torch.testing.assert_close(fused[2], torch.full_like(fused[2], 7))
        assert wk.weight.data_ptr() == fused.data_ptr() and wk.weight.dtype == torch.bfloat16
        assert wk.weight_scale.retired


def test_indexer_wk_keeps_other_checkpoint_methods():
    base = AscendLinearMethod(AscendFp8BlockLinearMethod.__new__(AscendFp8BlockLinearMethod))
    wrapped = dequant_linear.DequantLinearMethod(base)
    for method in (wrapped, AscendUnquantizedLinearMethod()):
        wk = SimpleNamespace(quant_method=method)
        configure_indexer_wk(SimpleNamespace(wk=wk))
        assert wk.quant_method is method
    assert wrapped.base is base


def make_sfa_impl(monkeypatch, vllm_config, kv_b_proj, *, hisparse=False):
    def init(self):
        self.vllm_config = vllm_config
        self.kv_b_proj = kv_b_proj
        self.use_index_cache = False
        self.c8_cache_dtype = torch.float8_e4m3fn
        self.num_heads = 1

    base = AscendHiSparseImpl if hisparse else sfa_v1.AscendSFAImpl
    monkeypatch.setattr(base, "__init__", init)
    return glm54_attention.Glm54HiSparseSFABackend.get_impl_cls()() if hisparse else Glm54SFAImpl()


@pytest.mark.parametrize(
    "draft,share,hisparse", [(True, True, False), (True, True, True), (True, False, False), (False, True, False)]
)
def test_only_mtp_retains_topk_for_iteration_sharing(monkeypatch, draft, share, hisparse):
    cfg = config()
    text = cfg.model_config.hf_config
    text.index_share_for_mtp_iteration = share
    if draft:
        cfg.model_config.hf_config = glm54_config.get_glm54_mtp_config(text)
    impl = make_sfa_impl(monkeypatch, cfg, nn.Module(), hisparse=hisparse)
    assert impl.use_index_cache == (draft and share)


@pytest.mark.parametrize("excluded", [True, False])
@pytest.mark.parametrize("hisparse", [False, True])
def test_mxfp8_kv_b_proj_is_dense_before_sfa_absorption(monkeypatch, excluded, hisparse):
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
    impl = make_sfa_impl(monkeypatch, config(), layer, hisparse=hisparse)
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
    metadata = SimpleNamespace(
        pcp_partitioned=False, slot_mapping=torch.arange(3), cos=torch.ones(3, 2), sin=torch.zeros(3, 2)
    )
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

    metadata = SimpleNamespace(
        pcp_partitioned=False, slot_mapping=torch.arange(2), cos=torch.ones(2, 2), sin=torch.zeros(2, 2)
    )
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
    impl.is_pcp_decode_sharded = False
    impl.qk_rope_head_dim, impl.scale = 2, 1.0
    impl.enable_sparse_sfa_c8, impl.enable_sparse_sfa_turboquant = packed, False
    impl.is_kimi_k31 = False
    impl._parallel_o_proj = None
    saved = torch.tensor([[2, -1, 2, 5], [1, -1, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    impl.topk_indices_buffer = saved.clone()
    q = torch.ones(3, 1, 2)
    events = Mock()
    events.preprocess.return_value = q, q
    impl._preprocess_window = events.preprocess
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
        num_actual_tokens=3,
        pcp_partitioned=False,
        block_table=torch.tensor([[1], [2]]),
        cum_query_lens=torch.tensor([1, 3]),
        seq_lens=torch.tensor([5, 2]),
    )
    local = SimpleNamespace(
        pcp_partitioned=False,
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

    connector = SimpleNamespace(
        has_connector_metadata=lambda: True, wait_for_layer_load=events.wait, save_kv_layer=events.save
    )
    monkeypatch.setattr(attention_utils, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(attention_utils, "is_v1_kv_transfer_group", lambda: True)
    monkeypatch.setattr(attention_utils, "get_kv_transfer_group", lambda: connector)

    def attend(**kwargs):
        history = kwargs["key"] is source.kv_cache[0]
        events.attend("main" if history else "window")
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
        local.num_actual_tokens = 0
        torch.testing.assert_close(layer(local.positions, hidden), torch.zeros_like(hidden))
        ctx.attn_metadata = None
        torch.testing.assert_close(layer(local.positions, hidden), torch.zeros_like(hidden))
    name = layer.mla_attn.layer_name
    assert events.method_calls == [
        call.wait(name),
        call.preprocess(ANY, ANY, ANY),
        call.attend("main"),
        call.attend("window"),
        call.save(name, list(window), metadata),
    ]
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
    indexer_slots = []

    class PhysicalLayer(nn.Module):
        def __init__(self, *, vllm_config, prefix, topk_indices_buffer, index_group_builder, config=None):
            super().__init__()
            config = config if config is not None else vllm_config.model_config.hf_config
            slot = int(prefix.rsplit(".", 1)[-1])
            if not _should_skip_indexer_init(config, f"{prefix}.self_attn", should_reuse_topk(config, slot)):
                indexer_slots.append(slot)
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
    assert indexer_slots == [0, anchor, coda]
    assert len(text.indexer_types) == 6
    # Only positional dispatch expands the physical registrations per cycle.
    order = [0, 1] + [2, 3] * (cycles if vllm_version_is("0.36.0") else 1) + [coda, coda + 1]
    assert value.compilation_config.static_all_moe_layers == [f"model.layers.{index}.mlp.experts" for index in order]


@pytest.mark.parametrize("fail_second_pass", [False, True])
def test_loop_reuses_layers_materializes_residuals_and_clears_step_state(fail_second_pass):
    model = Glm54Model.__new__(Glm54Model)
    nn.Module.__init__(model)
    model.loop_layout = Glm54Layout(2, 2, 2, 6)
    model.end_layer = 8
    metadata, _ = make_metadata(3)
    original = {"layer": metadata}
    ctx = SimpleNamespace(attn_metadata=original, additional_kwargs={})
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
    model.end_layer = 2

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

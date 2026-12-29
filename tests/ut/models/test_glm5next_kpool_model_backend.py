# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from vllm.config import KVTransferConfig
from vllm.config.compilation import CUDAGraphMode

import vllm_ascend.attention.indexer_kpool as backend_module
import vllm_ascend.ops.keypool as keypool_module
import vllm_ascend.ops.linear as linear_module
import vllm_ascend.utils as utils_module
from vllm_ascend.attention.indexer_kpool import (
    AscendIndexerKPoolMetadata,
    AscendIndexerKPoolTailMetadata,
    Glm5NextKPoolIndexerBackend,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm5next.attention import Indexer
from vllm_ascend.ops import cann_keypool
from vllm_ascend.ops.keypool import CANNKeyPoolOp, TileLangKeyPoolOp, TritonFusedKeyPoolOp
from vllm_ascend.ops.mla import IndexerWrapper
from vllm_ascend.ops.tilelang.pool_key_indexer.pool_key_indexer import PoolWarmupLayout


def test_glm_indexer_rejects_unsupported_cache_dtype_before_constructing_layers():
    config = SimpleNamespace(attention_config=SimpleNamespace(indexer_kv_dtype="mxfp4"))
    with pytest.raises(ValueError, match="indexer_kv_dtype must be auto, bf16, fp8 or int8"):
        Indexer(config, None, 8, 8, None, None, None)


@pytest.mark.parametrize("connector", ["OffloadingConnector", "PreemptOffloadConnector"])
@pytest.mark.parametrize("multi_connector", [False, True])
def test_glm_fp8_indexer_rejects_kv_offload_before_constructing_layers(connector, multi_connector):
    config = SimpleNamespace(
        attention_config=SimpleNamespace(indexer_kv_dtype="fp8"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector" if multi_connector else connector,
            kv_role="kv_both",
            kv_connector_extra_config={"connectors": [{"kv_connector": connector, "kv_role": "kv_both"}]}
            if multi_connector
            else {},
        ),
    )
    with pytest.raises(NotImplementedError, match="FP8 LI cache does not support KV offloading"):
        Indexer(config, None, 8, 8, None, None, None)


def test_cache_metadata_import_does_not_require_indexer_operators() -> None:
    module_name = f"{backend_module.__name__}_import_test"
    spec = importlib.util.spec_from_file_location(module_name, backend_module.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        "sys.modules",
        {
            module_name: module,
            "vllm_ascend.attention.indexer": None,
            "vllm_ascend.ops.cann_keypool": None,
            "vllm_ascend.ops.triton.glm5_next_cann_keypool": None,
        },
    ):
        spec.loader.exec_module(module)

    assert module.AscendIndexerKPoolBackend.get_builder_cls() is module.AscendIndexerKPoolMetadataBuilder
    assert module.AscendIndexerKPoolTailBackend.get_builder_cls() is module.AscendIndexerKPoolTailMetadataBuilder


def _indexer_metadata(num_tokens: int = 8) -> AscendIndexerKPoolMetadata:
    return AscendIndexerKPoolMetadata(
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        slot_mapping=torch.tensor(
            [-1, -1, -1, 0, -1, -1, -1, 2, -1, -1],
            dtype=torch.int64,
        )[:num_tokens],
        seq_lens=torch.tensor([1, 1], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([1, 1], dtype=torch.int32),
        positions=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 0])[:num_tokens],
        block_size=2,
        compress_ratio=4,
        cum_query_lens=torch.tensor([4, 8], dtype=torch.int32),
        raw_seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        num_actual_tokens=8,
    )


def _tail_metadata() -> AscendIndexerKPoolTailMetadata:
    return AscendIndexerKPoolTailMetadata(
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        slot_mapping=torch.full((8,), -1, dtype=torch.int64),
        block_size=4,
    )


def test_kpool_cache_backends_support_pcp() -> None:
    assert backend_module.AscendIndexerKPoolBackend.supports_pcp()
    assert backend_module.AscendIndexerKPoolTailBackend.supports_pcp()


@pytest.mark.parametrize("weight_nz_mode", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_kpool_weight_postprocessing_keeps_nd_before_fp32_cast(monkeypatch, weight_nz_mode, dtype):
    profile = get_hardware_profile(AscendDeviceType.A5)
    for module in (backend_module, linear_module, utils_module):
        monkeypatch.setattr(module, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(utils_module, "get_ascend_config", lambda: SimpleNamespace(weight_nz_mode=weight_nz_mode))
    monkeypatch.setattr(Glm5NextKPoolIndexerBackend, "_init_cann_ops", lambda self: None)

    source = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1)
        ),
        n_head=2,
        head_dim=4,
        topk_tokens=8,
        q_lora_rank=4,
        index_kpool=4,
        wq_b=nn.Linear(4, 8, bias=False, dtype=dtype),
        wk_weights_proj=nn.Linear(8, 6, bias=False, dtype=dtype),
        k_norm=nn.LayerNorm(4, dtype=torch.float32),
        softmax_scale=0.5,
        index_kpool_compress_ape=nn.Parameter(torch.zeros(4, 4, dtype=dtype)),
        index_kpool_compress_gate=nn.Parameter(torch.randn(4, 8, dtype=dtype)),
        k_cache=SimpleNamespace(prefix="indexer.k_cache", dtype=torch.bfloat16),
        tail_cache=SimpleNamespace(prefix="indexer.tail"),
        topk_indices_buffer=None,
    )
    source.wk_weights_proj.prefix = "model.layers.0.indexer.wk_weights_proj"
    source.wq_b.prefix = "model.layers.0.indexer.wq_b"
    backend = Glm5NextKPoolIndexerBackend(source, qk_rope_head_dim=0)
    original_weight = source.wk_weights_proj.weight.detach().clone()
    nz_weights = []

    def format_cast(weight, fmt, **kwargs):
        # Fail at the device boundary if Linear tries to convert the source
        # before KPool can derive its FP32 head weights (the A5 failure path).
        if weight.data_ptr() == source.wk_weights_proj.weight.data_ptr():
            raise AssertionError("KPool source converted to NZ before FP32 head-weight extraction")
        nz_weights.append(weight.data_ptr())
        return weight

    monkeypatch.setattr(utils_module.torch_npu, "npu_format_cast", format_cast)
    method = linear_module.AscendUnquantizedLinearMethod()
    # Match the loader's ordering: Linear hooks first, then attention hooks.
    for layer in (source.wk_weights_proj, source.wq_b):
        method.process_weights_after_loading(layer)
    expected_nz_weights = [source.wq_b.weight.data_ptr()] if weight_nz_mode == 2 else []
    assert nz_weights == expected_nz_weights

    backend.process_weights_after_loading()
    captured = backend._head_weight_f32
    assert captured is not None
    assert not captured.requires_grad
    assert "_head_weight_f32" not in dict(backend.named_buffers(recurse=False))
    assert "_head_weight_f32" not in dict(backend.named_parameters(recurse=False))
    pointer = captured.data_ptr()
    assert source.k_norm.weight.dtype == source.k_norm.bias.dtype == torch.float32

    # Only the head projection needs a derived copy. Exercise both ordinary
    # writes and storage replacement while retaining its graph-owned address.
    for value in (1.0, 2.0):
        with torch.no_grad():
            parameters = (
                source.wk_weights_proj.weight,
                source.index_kpool_compress_gate,
                source.k_norm.weight,
                source.k_norm.bias,
            )
            updated = (
                original_weight + value,
                torch.full_like(parameters[1], value),
                torch.full_like(parameters[2], value + 1),
                torch.full_like(parameters[3], value + 2),
            )
            for parameter, weight in zip(parameters, updated):
                if value == 1.0:
                    parameter.copy_(weight)
                else:
                    parameter.data = weight
        backend.process_weights_after_loading()
        assert nz_weights == expected_nz_weights
        assert backend._head_weight_f32.dtype == torch.float32
        assert backend._head_weight_f32.is_contiguous()
        torch.testing.assert_close(backend._head_weight_f32, source.wk_weights_proj.weight[source.head_dim :].float())
        assert backend._head_weight_f32 is captured
        assert captured.data_ptr() == pointer
        assert not any(
            hasattr(backend, name) for name in ("_key_weight", "_gate_weight", "_norm_weight_f32", "_norm_bias_f32")
        )


@pytest.mark.parametrize(
    "device,dcp_size,dtype,warmup,eager,enabled",
    [
        (AscendDeviceType.A2, 1, torch.float8_e4m3fn, True, False, False),
        (AscendDeviceType.A3, 1, torch.float8_e4m3fn, True, False, False),
        (AscendDeviceType.A5, 8, torch.float8_e4m3fn, True, False, False),
        (AscendDeviceType.A5, 1, torch.float8_e4m3fn, True, False, True),
        (AscendDeviceType.A5, 1, torch.float8_e4m3fn, False, False, False),
        (AscendDeviceType.A5, 1, torch.float8_e4m3fn, False, True, False),
        (AscendDeviceType.A5, 1, torch.float8_e4m3fn, True, True, True),
        (AscendDeviceType.A5, 1, torch.bfloat16, True, False, False),
    ],
)
def test_pool_backend_selects_tilelang_automatically(monkeypatch, device, dcp_size, dtype, warmup, eager, enabled):
    source = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(enable_jit_warmup=warmup),
            kv_transfer_config=None,
            model_config=SimpleNamespace(enforce_eager=eager),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=dcp_size),
        ),
        n_head=32,
        head_dim=128,
        topk_tokens=2048,
        q_lora_rank=128,
        index_kpool=4,
        wq_b=nn.Identity(),
        wk_weights_proj=nn.Identity(),
        k_norm=nn.Identity(),
        softmax_scale=1.0,
        index_kpool_compress_ape=torch.zeros(4, 128),
        index_kpool_compress_gate=torch.zeros(128, 128),
        k_cache=SimpleNamespace(dtype=dtype),
        tail_cache=SimpleNamespace(),
        topk_indices_buffer=None,
    )
    family = get_hardware_profile(device).attention_backend_family
    hardware = SimpleNamespace(attention_backend_family=family, supports=MagicMock())
    monkeypatch.setattr(backend_module, "get_current_hardware_profile", lambda: hardware)
    monkeypatch.setattr(backend_module.vllm_envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(backend_module, "is_ascend_tilelang_available", lambda: device == AscendDeviceType.A5)
    with (
        patch.object(backend_module, "import_module") as load_ops,
        patch.object(Glm5NextKPoolIndexerBackend, "_init_cann_ops") as init,
    ):
        backend = Glm5NextKPoolIndexerBackend(source, qk_rope_head_dim=0)
    assert backend.k_cache is source.k_cache
    assert backend.topk_output_width == 2051
    assert isinstance(backend._keypool_op, TileLangKeyPoolOp) == enabled
    assert load_ops.called == enabled
    assert backend._tilelang_pool_ops is (load_ops.return_value if enabled else None)
    register = load_ops.return_value.pool_key_kernel.return_value.register_warmup
    if enabled:
        register.assert_called_once_with(backend._bound_pool_layout, source.vllm_config)
    else:
        register.assert_not_called()
    init.assert_called_once_with()
    hardware.supports.assert_not_called()


@pytest.mark.parametrize(
    "cache_dtype,batch_invariant,offload,expected",
    [
        (torch.float8_e4m3fn, False, False, TritonFusedKeyPoolOp),
        (torch.bfloat16, True, False, CANNKeyPoolOp),
        (torch.float8_e4m3fn, False, True, CANNKeyPoolOp),
    ],
)
def test_decode_projection_packing_follows_cache_dtype_and_batch_invariance(
    cache_dtype, batch_invariant, offload, expected
):
    config = SimpleNamespace(uva=SimpleNamespace(cpu_offload_gb=1)) if offload else None
    with patch("vllm.envs.VLLM_BATCH_INVARIANT", batch_invariant):
        op = keypool_module.build_keypool_op(
            **dict(
                head_dim=128,
                pool_size=4,
                cache_dtype=cache_dtype,
                offload_config=config,
                tilelang_ops=MagicMock() if offload else None,
                num_heads=32,
                wk_weights_proj=nn.Identity(),
                compress_gate=torch.zeros(1),
                compress_ape=torch.zeros(1),
                k_norm=nn.Identity(),
            )
        )
    assert isinstance(op, expected)


@pytest.fixture
def pool_backend(monkeypatch):
    monkeypatch.setattr(keypool_module.vllm_envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        keypool_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    op = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(op)
    op.n_head, op.head_dim, op.index_kpool, op.topk_tokens = 32, 128, 4, 2048
    op.topk_indices_buffer = None
    op._tilelang_pool_ops = MagicMock()
    op._head_weight_f32 = None
    op.wk_weights_proj = SimpleNamespace(weight=torch.zeros(160, 3, dtype=torch.bfloat16))
    op.index_kpool_compress_gate = torch.ones(128, 3, dtype=torch.bfloat16)
    op.index_kpool_compress_ape = torch.zeros(4, 128)
    op.k_norm = nn.LayerNorm(128)
    key = torch.empty(2, 128, 1, 128, dtype=torch.float8_e4m3fn)
    op.k_cache = SimpleNamespace(kv_cache=(key, torch.ones(2, 128, 1, 1)))
    op.tail_cache = SimpleNamespace(prefix="tail", kv_cache=torch.empty(2, 8, 256), ring_capacity=8, compress_ratio=4)
    op._keypool_op = keypool_module.build_keypool_op(
        head_dim=op.head_dim,
        pool_size=op.index_kpool,
        cache_dtype=key.dtype,
        offload_config=None,
        wk_weights_proj=op.wk_weights_proj,
        compress_gate=op.index_kpool_compress_gate,
        compress_ape=op.index_kpool_compress_ape,
        k_norm=op.k_norm,
        tail_cache=op.tail_cache,
        tilelang_ops=op._tilelang_pool_ops,
        num_heads=op.n_head,
    )
    return op


@pytest.mark.parametrize(
    "mode,pcp,width",
    [(CUDAGraphMode.FULL_DECODE_ONLY, 1, 5), (CUDAGraphMode.PIECEWISE, 4, 5), (CUDAGraphMode.NONE, 1, 1)],
)
def test_pool_warmup_uses_ready_weights_and_bound_pages(pool_backend, mode, pcp, width):
    op = pool_backend
    op.k_cache.prefix = "model.mtp.layers.0.indexer.k_cache" if width > 1 else "model.layers.0.indexer.k_cache"
    op.k_cache.get_kv_cache_config = MagicMock()
    op._tilelang_pool_ops.PoolWarmupLayout = PoolWarmupLayout
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=192),
        model_config=SimpleNamespace(
            enforce_eager=not mode, max_model_len=16384, hf_config=SimpleNamespace(num_hidden_layers=2)
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp, pcp_shard_decode_requests=pcp > 1),
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            decode_cudagraph_capture_request_sizes=[1, 7, 32],
            prefill_cudagraph_capture_token_sizes=[8, 64],
            max_cudagraph_capture_size=192,
            max_decode_cudagraph_capture_tokens=192,
        ),
        kv_transfer_config=SimpleNamespace(is_kv_producer=pcp > 1, is_kv_consumer=pcp == 1),
        speculative_config=SimpleNamespace(enable_adaptive_verification=False, enforce_eager=False)
        if width > 1
        else None,
        get_decode_cudagraph_query_lens=lambda q: {q: 32},
        get_draft_decode_cudagraph_request_sizes=lambda: [11],
        uniform_decode_query_len=width,
    )
    with patch.object(backend_module.KVCacheGroup, "from_layers") as group:
        group.return_value.block_size = 2048
        group.return_value.block_table_width.return_value = 8
        assert op._bound_pool_layout(config).tail is None
        op.process_weights_after_loading()
        layout = op._bound_pool_layout(config)
    assert layout.key is op.k_cache.kv_cache[0] and layout.tail is op.tail_cache.kv_cache
    assert layout.scales.data_ptr() == op.k_cache.kv_cache[1].data_ptr() and layout.columns == 32
    assert layout.projected_widths == ({0, 1, width} if pcp > 1 else set())
    assert (width * 32, 32, False) in layout.batches
    if mode == CUDAGraphMode.FULL_DECODE_ONLY:
        assert {(35, 7, True), (11, 11, True)} <= layout.batches
    else:
        assert not any(full for _, _, full in layout.batches)
    assert ((64, 32, False) in layout.batches) == (mode == CUDAGraphMode.PIECEWISE)


@pytest.mark.parametrize("rollback", [True, False])
def test_pool_reuses_packed_weights_on_reload(pool_backend, rollback):
    op = pool_backend
    op.tail_cache.ring_capacity = 8 if rollback else 4
    op.process_weights_after_loading()
    packed = op._keypool_op._key_gate_weight
    if rollback:
        assert packed is op._keypool_op._fallback._kg_weight
    weight = op.wk_weights_proj.weight.add_(3)
    gate = op.index_kpool_compress_gate.add_(4)
    op.process_weights_after_loading()
    assert op._keypool_op._key_gate_weight is packed
    torch.testing.assert_close(packed, torch.cat((weight[:128], gate)), rtol=0, atol=0)


def test_bound_cache_resolves_complete_tuple_for_virtual_engine(monkeypatch):
    key = torch.empty(2, 4, 1, 128, dtype=torch.float8_e4m3fn)
    scale = torch.ones(2, 4, 1, 1)
    layer = SimpleNamespace(prefix="indexer.cache", kv_cache=[(), (key, scale)])
    monkeypatch.setattr(backend_module, "get_forward_context", lambda: SimpleNamespace(virtual_engine=1))
    caches = Glm5NextKPoolIndexerBackend._bound_caches(layer)
    assert caches[0] is key and caches[1] is scale
    layer.kv_cache[1] = (key,)
    with pytest.raises(TypeError, match="one scale tensor"):
        Glm5NextKPoolIndexerBackend._bound_caches(layer)
    layer.kv_cache = []
    with pytest.raises(IndexError, match="virtual engine"):
        Glm5NextKPoolIndexerBackend._bound_caches(layer)


class _Projection(nn.Module):
    def forward(self, q_c):
        return q_c.repeat(1, 2), None


class _RecordingKPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.args = None
        self.kwargs = None

    def forward(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        if kwargs["compute_topk"]:
            return torch.zeros(args[1].shape[0], 1, 5, dtype=torch.int32)
        return None


@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("pcp", [False, True])
def test_backend_uses_normalized_q_c_and_separate_tail_metadata(
    monkeypatch,
    graph_mode,
    pcp,
) -> None:
    backend = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(backend)
    backend.kpool_int8 = False
    backend.n_head = 2
    backend.head_dim = 2
    backend.topk_tokens = 2
    backend.index_kpool = 4
    backend.wq_b = _Projection()
    backend.wk_weights_proj = nn.Linear(3, 4, bias=False)
    backend.k_norm = nn.LayerNorm(2)
    backend.index_kpool_compress_ape = nn.Parameter(torch.zeros(4, 2))
    backend.index_kpool_compress_gate = nn.Parameter(torch.zeros(2, 3))
    backend.k_cache = SimpleNamespace(
        prefix="indexer.k_cache",
        kv_cache=torch.zeros(2, 2, 1, 2, dtype=torch.bfloat16),
    )
    backend.tail_cache = SimpleNamespace(
        prefix="indexer.tail",
        kv_cache=torch.zeros(2, 4, 4, dtype=torch.float32),
    )
    backend.topk_indices_buffer = torch.empty(64, 16, dtype=torch.int32)
    backend.softmax_scale = 0.5
    backend._head_weight_f32 = None
    recorder = _RecordingKPool()
    backend._forward_cann = recorder.forward
    tail_metadata = _tail_metadata()
    monkeypatch.setattr(
        backend_module,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"indexer.tail": tail_metadata},
            cudagraph_runtime_mode=graph_mode,
            virtual_engine=0,
        ),
    )

    input_rows = 64 if pcp or graph_mode == CUDAGraphMode.FULL else 8
    normalized_q_c = torch.arange(2 * input_rows, dtype=torch.float32).reshape(input_rows, 2)
    hidden = torch.ones(input_rows, 3)
    metadata = _indexer_metadata()
    metadata.cum_query_lens = torch.arange(1, 9, dtype=torch.int32)
    metadata.raw_seq_lens = torch.ones(8, dtype=torch.int32)
    metadata.seq_lens = torch.zeros(8, dtype=torch.int32)
    metadata.block_table = torch.zeros(8, 1, dtype=torch.int32)
    metadata.positions = torch.zeros(64, dtype=torch.int64)
    metadata.slot_mapping = torch.full((64,), -1, dtype=torch.int64)

    result = backend.forward(
        hidden,
        normalized_q_c,
        hidden + 3,
        metadata,
        compute_topk=True,
    )

    assert result is not None
    assert recorder.args is not None
    assert recorder.kwargs is not None
    expected_rows = input_rows
    assert result.shape[0] == expected_rows
    torch.testing.assert_close(recorder.args[1], normalized_q_c[:expected_rows].repeat(1, 2).view(expected_rows, 2, 2))
    torch.testing.assert_close(recorder.args[0], hidden[:expected_rows] + 3)
    assert backend._head_weight_f32 is not None
    torch.testing.assert_close(backend._head_weight_f32, backend.wk_weights_proj.weight[2:].float())
    assert backend._head_weight_f32.untyped_storage().data_ptr() != backend.wk_weights_proj.weight.data_ptr()
    expected_weights = torch.nn.functional.linear(hidden[:expected_rows], backend.wk_weights_proj.weight[2:]) * (
        0.5 * 2**-0.5
    )
    torch.testing.assert_close(recorder.args[2], expected_weights)
    assert recorder.args[-1] is tail_metadata
    assert recorder.kwargs["compute_topk"] is True


@pytest.mark.parametrize("missing", ["cann_ops_transformer", "vllm_ascend.ops.triton.glm5_next_cann_keypool"])
def test_cann_backend_reports_missing_operator_dependencies(monkeypatch, missing):
    def load(name):
        if name == missing:
            raise ImportError(name)
        return MagicMock()

    loader = MagicMock(side_effect=load)
    monkeypatch.setattr(backend_module, "import_module", loader)
    with pytest.raises(RuntimeError, match="CANN ops-transformer operator package and Triton cache/index adapters"):
        Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)._init_cann_ops()
    assert missing in [call.args[0] for call in loader.call_args_list]


@pytest.fixture
def fp8_pool_backend(monkeypatch, pool_backend):
    op = pool_backend
    op.wq_b = MagicMock(return_value=(torch.ones(8, op.n_head * op.head_dim), None))
    op.softmax_scale = 0.5
    op._prepare_keypool_state = MagicMock()
    op._key_pool = MagicMock()
    op._write_keypool_caches = MagicMock()
    op._fused_write = MagicMock()
    op._keypool_op.bind_ops(
        prepare_keypool_state=op._prepare_keypool_state,
        key_pool=op._key_pool,
        gather_retained_hidden=MagicMock(),
        write_keypool_caches=op._write_keypool_caches,
        fused_keypool_and_write_caches=op._fused_write,
    )
    op._pool_key_indexer = MagicMock(return_value=(None, None))
    op._pool_key_indexer_quantized = MagicMock(return_value=(None, None))
    op._pack_keypool_indices = MagicMock()
    tail = _tail_metadata()
    tail.block_size = op.tail_cache.kv_cache.shape[1]
    tail.cann_inputs = SimpleNamespace(
        history_indices=torch.arange(8).view(2, 4),
        write_indices=torch.tensor([[0, 1], [8, 9]]),
        retained_indices=None,
        page_rows=tail.block_size,
    )
    context = SimpleNamespace(attn_metadata={"tail": tail}, additional_kwargs={})
    monkeypatch.setattr(backend_module, "get_forward_context", lambda: context)
    metadata = _indexer_metadata()
    metadata.block_size = op.k_cache.kv_cache[0].shape[1]
    metadata.query_start_loc = torch.tensor([0, 4, 8])
    metadata.cum_query_lens = metadata.query_start_loc[1:]
    metadata.start_pos = metadata.pool_tail = torch.zeros(2, dtype=torch.int64)
    metadata.pooled_slot_mapping = torch.tensor([0, metadata.block_size])
    return op, metadata, context


@pytest.mark.parametrize(
    "mode,bound,page_rows,writer",
    [
        (CUDAGraphMode.FULL, 5, 8, "triton"),
        (CUDAGraphMode.FULL, 0, 8, "tilelang"),
        (CUDAGraphMode.NONE, 0, 4, "cann"),
    ],
)
def test_pool_capture_resolves_selection_before_cache_writes(fp8_pool_backend, mode, bound, page_rows, writer):
    op, metadata, context = fp8_pool_backend
    context.cudagraph_runtime_mode = mode
    context.additional_kwargs["capturing"] = mode == CUDAGraphMode.NONE
    tail = context.attn_metadata["tail"]
    tail.decode_query_bound = bound
    tail.cann_inputs.page_rows = page_rows
    op._pcp_producer = True
    metadata.max_visible_pools = 1
    metadata.uniform_score_tiles = torch.empty(4, dtype=torch.int64)
    hidden = torch.ones(8, 3, dtype=torch.bfloat16)
    tiled = op._tilelang_pool_ops
    tiled.prepare_pool_selection.side_effect = RuntimeError("selector unavailable")
    with pytest.raises(RuntimeError, match="selector unavailable"):
        op(hidden, hidden, hidden, metadata)
    writers = {"triton": op._fused_write, "tilelang": tiled.prepare_pool_update, "cann": op._write_keypool_caches}
    assert not any(write.called for write in writers.values())
    op._prepare_keypool_state.assert_not_called()

    tiled.prepare_pool_selection.side_effect = None
    output = op(hidden, hidden, hidden, metadata)
    assert output is tiled.pool_key_indexer_from_supported_layout.return_value
    writers[writer].assert_called_once()
    assert sum(write.call_count for write in writers.values()) == 1
    assert tiled.supports_pool_score_workspace.call_args.kwargs["full_graph"]
    assert tiled.prepare_pool_selection.call_args.kwargs["pcp_producer"]
    launch = tiled.pool_key_indexer_from_supported_layout.call_args.kwargs
    assert launch["prepared"] is (tiled.prepare_pool_update.return_value if writer == "tilelang" else None)
    assert launch["plan"] is tiled.prepare_pool_selection.return_value
    assert launch["uniform_score_tiles"] is metadata.uniform_score_tiles
    assert launch["max_visible_pools"] is None


def test_pool_misses_fall_back_before_any_write(fp8_pool_backend):
    op, metadata, context = fp8_pool_backend
    context.cudagraph_runtime_mode = CUDAGraphMode.NONE
    tiled = op._tilelang_pool_ops
    tiled.prepare_pool_selection.return_value = None
    tiled.prepare_pool_update.return_value = NotImplemented
    hidden = torch.ones(8, 3, dtype=torch.bfloat16)
    op(hidden, hidden, hidden, metadata)
    assert tiled.prepare_pool_update.call_args.kwargs["query"] is None
    op._write_keypool_caches.assert_called_once()
    op._fused_write.assert_not_called()
    op._pool_key_indexer.assert_called_once()
    tiled.pool_key_indexer_from_supported_layout.assert_not_called()


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE])
def test_replicated_decode_scores_only_live_rows(fp8_pool_backend, mode):
    op, metadata, context = fp8_pool_backend
    context.cudagraph_runtime_mode = mode
    context.attn_metadata["tail"].decode_query_bound = 3
    metadata.num_actual_tokens = 6
    metadata.positions = torch.tensor([0, 1, 2, 0, 1, 2, -1, -1])
    metadata.query_start_loc = torch.tensor([0, 3, 6], dtype=torch.int32)
    metadata.cum_query_lens = metadata.query_start_loc[1:].long()
    metadata.uniform_score_tiles = torch.tensor([0, 0, 2, 4])
    op.wq_b.return_value = (torch.ones(6, op.n_head * op.head_dim), None)
    hidden = torch.ones(6, 3, dtype=torch.bfloat16)
    op(hidden, hidden, hidden, metadata)

    op._fused_write.assert_called_once()
    tiled = op._tilelang_pool_ops
    tiled.prepare_pool_update.assert_not_called()
    op._write_keypool_caches.assert_not_called()
    launch = tiled.pool_key_indexer_from_supported_layout.call_args
    assert metadata.positions.shape == (8,) and torch.equal(launch.args[6], metadata.positions[:6])
    hint = tiled.prepare_pool_selection.call_args.args[8]
    assert torch.equal(hint, torch.tensor([0])) and launch.kwargs["uniform_score_tiles"] is hint


@pytest.mark.parametrize("compute_topk,tiled_score", [(False, False), (True, False), (True, True)])
def test_projected_pcp_update_uses_global_rows_and_native_rounding(fp8_pool_backend, compute_topk, tiled_score):
    op, metadata, context = fp8_pool_backend
    context.cudagraph_runtime_mode = CUDAGraphMode.NONE
    starts = torch.tensor([0, 8, 16], dtype=torch.int32)
    metadata.write_metadata = replace(
        metadata, query_start_loc=starts, cum_query_lens=starts[1:].long(), slot_mapping=torch.arange(16)
    )
    metadata.pcp_hidden_restore_indices = torch.arange(16)
    context.attn_metadata["tail"].decode_query_bound = 5
    inputs = context.attn_metadata["tail"].cann_inputs
    inputs.retained_indices = torch.tensor([[6, 7], [14, 15]])
    tiled = op._tilelang_pool_ops
    tiled.supports_pool_score_workspace.return_value = tiled_score
    hidden = torch.ones(8, 3, dtype=torch.bfloat16)
    gathered = backend_module._ProjectedPoolGather(lambda: torch.ones(16, 256, dtype=torch.bfloat16))
    op(hidden, hidden, gathered, metadata, compute_topk=compute_topk)
    update = tiled.prepare_pool_update.call_args
    assert update.kwargs["pairwise_prob_sum"] == (not tiled_score)
    assert update.args[9:12] == (starts, metadata.write_metadata.start_pos, metadata.write_metadata.slot_mapping)
    assert update.args[12:15] == (inputs.history_indices, inputs.write_indices, inputs.retained_indices)


@pytest.mark.parametrize("mode,hisparse", [(CUDAGraphMode.NONE, False), (CUDAGraphMode.PIECEWISE, True)])
def test_pcp_rechecks_visibility_and_padding_in_one_bucket(fp8_pool_backend, mode, hisparse):
    op, metadata, context = fp8_pool_backend
    context.cudagraph_runtime_mode = mode
    metadata.is_pcp_prefill = True
    metadata.pcp_queries_cover_pool = True
    global_starts = torch.tensor([0, 8, 16])
    metadata.write_metadata = replace(metadata, query_start_loc=global_starts, cum_query_lens=global_starts[1:])
    hidden = torch.ones(8, 3)

    def pack(indices, scoring, topk, pool, output):
        width = topk + pool - 1
        output[:, width:].fill_(-1)
        return output[:, :width].unsqueeze(1)

    if hisparse:
        op.use_hisparse = True
        op.topk_indices_buffer = torch.zeros(8, 2176, dtype=torch.int32)
        op._pack_keypool_indices.side_effect = pack

    def step(bound, *, compute_topk=True):
        metadata.max_visible_pools = bound
        result = op(hidden, hidden, lambda: torch.ones(16, 3), metadata, compute_topk=compute_topk)
        if hisparse and compute_topk:
            assert result.shape == (8, 1, 2176) and result.data_ptr() == op.topk_indices_buffer.data_ptr()
            assert (result[..., 2051:] == -1).all()
        return result

    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected device synchronization")):
        step(511)
        op.wq_b.assert_not_called()
        ids, scoring, _, _, output = op._pack_keypool_indices.call_args.args
        assert scoring is metadata and output.shape == (8, 2176 if hisparse else 2051)
        assert ids.stride(0) == 0 and torch.equal(ids, torch.arange(2048).expand(8, -1))

        step(512)
        op._pool_key_indexer_quantized.assert_called_once()
        metadata.num_actual_tokens = 4
        metadata.query_start_loc = metadata.query_start_loc[:2]
        metadata.cum_query_lens = metadata.cum_query_lens[:1]
        metadata.block_table = metadata.block_table[:1]
        metadata.seq_lens = metadata.seq_lens[:1]
        metadata.pool_tail = metadata.pool_tail[:1]
        step(32768)
        op._pool_key_indexer.assert_called_once()
        assert step(511, compute_topk=False) is None

    writes = op._write_keypool_caches.call_args_list
    assert len(writes) == 4 and all(write.args[5] is metadata.write_metadata for write in writes)
    op._tilelang_pool_ops.prepare_pool_selection.assert_not_called()


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE])
def test_pcp_keeps_sentinel_for_capture_or_unproven_work(fp8_pool_backend, mode):
    op, metadata, context = fp8_pool_backend
    context.cudagraph_runtime_mode = mode
    context.additional_kwargs["capturing"] = mode == CUDAGraphMode.NONE
    metadata.is_pcp_prefill = True
    metadata.pcp_queries_cover_pool = mode != CUDAGraphMode.PIECEWISE
    metadata.max_visible_pools = 1 if metadata.pcp_queries_cover_pool else None
    hidden = torch.ones(8, 3)
    op(hidden, hidden, hidden, metadata)
    op._pool_key_indexer.assert_called_once()


def test_fp8_pool_score_table_uses_physical_pages():
    table = torch.tensor([[20, 21, 22, 23, -1, -1, -1, -1]], dtype=torch.int32)
    assert backend_module._pool_score_block_table(table, 32, 32) is table
    pages = backend_module._pool_score_block_table(table, 32, 128)
    torch.testing.assert_close(pages, torch.tensor([[5, -1]], dtype=torch.int32))


@pytest.mark.parametrize("compute_topk", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize(
    "actual_query_tokens,runtime_mode,query_rows",
    [
        (8, CUDAGraphMode.NONE, 8),
        (4, CUDAGraphMode.NONE, 4),
        (3, CUDAGraphMode.NONE, 4),
        (0, CUDAGraphMode.NONE, 4),
        (0, CUDAGraphMode.PIECEWISE, 4),
        (0, CUDAGraphMode.FULL, 4),
        (0, CUDAGraphMode.NONE, 0),
        (0, CUDAGraphMode.FULL, 0),
    ],
)
@pytest.mark.parametrize("reuse_output", [False, True])
@pytest.mark.parametrize("pcp", [False, True])
def test_cann_indexer_writes_caches_before_optional_selection(
    monkeypatch, compute_topk, quantized, actual_query_tokens, runtime_mode, query_rows, reuse_output, pcp
):
    """Preserve cache writes when a rank skips selection or uses padded graph queries."""
    monkeypatch.setattr(
        backend_module, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=runtime_mode)
    )
    op = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(op)
    op.topk_tokens, op.head_dim, op.index_kpool = 4, 2, 4
    op.wk_weights_proj = nn.Linear(3, 4, bias=False, dtype=torch.bfloat16)
    op.index_kpool_compress_gate = nn.Parameter(torch.empty(2, 3, dtype=torch.bfloat16))
    op.k_norm = nn.LayerNorm(2, eps=1e-6, dtype=torch.float32)
    parameters = (
        op.wk_weights_proj.weight,
        op.index_kpool_compress_gate,
        op.k_norm.weight,
        op.k_norm.bias,
    )
    # Keep old storages alive so address checks detect a stale cached view.
    old_parameters = [parameter.detach() for parameter in parameters]
    for value, parameter in enumerate(parameters, start=1):
        parameter.data = torch.full_like(parameter, value)
    op.index_kpool_compress_ape = torch.empty(4, 2)
    op._cann_pool_key_indexer = MagicMock()
    if pcp:
        op._tilelang_pool_ops = MagicMock()
    storage = torch.full((20, 22), 77, dtype=torch.int32)
    op.topk_indices_buffer = storage[::2, :11] if reuse_output else None
    pooled = torch.empty(2, 2, dtype=torch.bfloat16)
    state = torch.empty(5, 4, 4)
    packed = torch.empty(query_rows, 1, 7, dtype=torch.int32)
    calls = MagicMock()
    for name, result in (
        ("prepare_keypool_state", state),
        ("key_pool", pooled),
        ("write_keypool_caches", None),
        ("pool_key_indexer", (torch.empty(query_rows, 7, dtype=torch.int32), None)),
        ("pack_keypool_indices", packed),
    ):
        mock = MagicMock(return_value=result)
        setattr(op, "_" + name, mock)
        calls.attach_mock(mock, name)
    op._keypool_op = CANNKeyPoolOp(
        head_dim=op.head_dim,
        pool_size=op.index_kpool,
        wk_weights_proj=op.wk_weights_proj,
        compress_gate=op.index_kpool_compress_gate,
        compress_ape=op.index_kpool_compress_ape,
        k_norm=op.k_norm,
        prepare_keypool_state=op._prepare_keypool_state,
        key_pool=op._key_pool,
        gather_retained_hidden=MagicMock(),
        write_keypool_caches=op._write_keypool_caches,
    )
    new_gate = nn.Parameter(torch.full_like(op.index_kpool_compress_gate, 9.0))
    new_ape = nn.Parameter(torch.full((op.index_kpool, op.head_dim), 2.0))
    op.index_kpool_compress_gate = new_gate
    op.index_kpool_compress_ape = new_ape
    metadata = _indexer_metadata()
    metadata.query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32)
    metadata.start_pos = torch.zeros(2, dtype=torch.int32)
    metadata.pool_tail = torch.zeros(2, dtype=torch.int64)
    metadata.pooled_slot_mapping = torch.tensor([0, 2], dtype=torch.int64)
    metadata.keypool_state_table = torch.empty(2, 2, dtype=torch.int32)
    metadata.keypool_start_offsets = torch.empty(2, dtype=torch.int32)
    if pcp:
        metadata.is_pcp_prefill = True
        metadata.write_metadata = replace(
            metadata,
            query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
            start_pos=torch.zeros(1, dtype=torch.int32),
            keypool_state_table=torch.empty(1, 3, dtype=torch.int32),
        )
    cache_metadata = metadata.write_metadata or metadata
    metadata.positions = metadata.positions[:query_rows]
    metadata.num_actual_tokens = actual_query_tokens
    use_dcp = compute_topk and quantized and actual_query_tokens == 8 and reuse_output and not pcp
    if use_dcp:
        metadata.dcp_selection = MagicMock(spec=backend_module._DCPPoolSelection)
        # Each four-token request completes its first pool on the last row.
        merged_ids = torch.tensor([[-1], [-1], [-1], [0]] * 2, dtype=torch.int32)
        op._select_dcp_pools = MagicMock(return_value=merged_ids)
        calls.attach_mock(op._select_dcp_pools, "select_dcp_pools")
    tail_metadata = _tail_metadata()
    tail_metadata.cann_inputs = SimpleNamespace(retained_indices=None)
    cache = torch.empty(2, 2, 1, 2, dtype=torch.float8_e4m3fn if quantized else torch.bfloat16)
    scale_cache = torch.empty(2, 2, 1, 1) if quantized else None
    tail = torch.empty(2, 4, 4)
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected device synchronization")):
        result = op._forward_cann(
            torch.empty(8, 3, dtype=torch.bfloat16),
            torch.empty(query_rows, 1, 2, dtype=torch.float16 if quantized else torch.bfloat16),
            torch.empty(query_rows, 1, dtype=torch.bfloat16),
            cache,
            tail,
            metadata,
            tail_metadata,
            compute_topk=compute_topk,
            indexer_scale_cache=scale_cache,
        )
    names = [call[0] for call in calls.mock_calls]
    assert names[:3] == ["prepare_keypool_state", "key_pool", "write_keypool_caches"]
    key_weight, gate_weight = op._key_pool.call_args.args[1:3]
    torch.testing.assert_close(key_weight, op.wk_weights_proj.weight[: op.head_dim])
    assert key_weight.is_contiguous()
    assert key_weight.data_ptr() == op.wk_weights_proj.weight.data_ptr()
    assert gate_weight is new_gate
    assert op._key_pool.call_args.args[3] is new_ape
    assert op._key_pool.call_args.kwargs["norm_weight"] is op.k_norm.weight
    assert op._key_pool.call_args.kwargs["norm_bias"] is op.k_norm.bias
    for parameter, old_parameter in zip(parameters, old_parameters):
        assert parameter.data_ptr() != old_parameter.data_ptr()

    assert op._key_pool.call_args.kwargs["cu_seqlens"] is cache_metadata.query_start_loc
    assert op._key_pool.call_args.args[5] is cache_metadata.keypool_state_table
    assert op._prepare_keypool_state.call_args.args[1] is cache_metadata.start_pos
    assert op._write_keypool_caches.call_args.args[:2] == (tail, cache)
    assert op._write_keypool_caches.call_args.args[4] is pooled
    assert op._write_keypool_caches.call_args.kwargs["scale_cache"] is scale_cache
    assert op._write_keypool_caches.call_args.args[5] is cache_metadata
    skip_empty_query = query_rows == 0 or (actual_query_tokens == 0 and runtime_mode != CUDAGraphMode.FULL)
    if compute_topk and skip_empty_query:
        assert result.shape == (query_rows, 1, 7)
        assert result.dtype == torch.int32
        assert torch.all(result == -1)
        assert names[3:] == []
        op._pool_key_indexer.assert_not_called()
        op._pack_keypool_indices.assert_not_called()
        if reuse_output:
            assert result.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
            assert torch.all(op.topk_indices_buffer[:query_rows] == -1)
            assert torch.all(op.topk_indices_buffer[query_rows:] == 77)
            assert torch.all(storage[1::2] == 77)
            assert torch.all(storage[:, 11:] == 77)
    elif use_dcp:
        assert result is packed
        assert names[3:] == ["select_dcp_pools", "pack_keypool_indices"]
        call = op._select_dcp_pools.call_args
        assert call.args[0] is op._pool_key_indexer
        assert call.args[4] is metadata.dcp_selection
        assert call.args[5] == op._pool_key_indexer_quantized
        assert call.kwargs["k_descale"].data_ptr() == scale_cache.data_ptr()
        pack = op._pack_keypool_indices.call_args
        torch.testing.assert_close(pack.args[0], merged_ids)
        assert pack.args[1] is metadata
        assert pack.args[4] is op.topk_indices_buffer
        assert pack.kwargs["pooled_indices"] is True
    elif compute_topk:
        assert result is packed
        assert names[3:] == ["pool_key_indexer", "pack_keypool_indices"]
        assert op._pool_key_indexer.call_args.args[2] is cache
        assert op._pool_key_indexer.call_args.kwargs["block_table"] is metadata.block_table
        assert op._pool_key_indexer.call_args.kwargs["actual_seq_q"] is metadata.cum_query_lens
        assert op._pool_key_indexer.call_args.kwargs["actual_seq_k"] is metadata.seq_lens
        assert op._pool_key_indexer.call_args.args[4] is metadata.pool_tail
        assert op._pack_keypool_indices.call_args.args[1] is metadata
        assert op._pack_keypool_indices.call_args.args[0].shape[0] == query_rows
        if quantized:
            assert op._pool_key_indexer.call_args.args[0] == op._pool_key_indexer_quantized
            assert op._pool_key_indexer.call_args.kwargs["k_descale"].data_ptr() == scale_cache.data_ptr()
        else:
            assert op._pool_key_indexer.call_args.args[0] is op._cann_pool_key_indexer
        assert op._pool_key_indexer.call_args.args[1].shape == (query_rows, 1, 2)
        assert op._pool_key_indexer.call_args.args[1].dtype == (torch.float16 if quantized else torch.bfloat16)
    else:
        assert result is None
        op._pool_key_indexer.assert_not_called()
        op._pack_keypool_indices.assert_not_called()


@pytest.mark.parametrize(
    ("pcp_local_token_count", "query_tokens", "actual_tokens"), [(2, 0, 0), (2, 2, 2), (4, 2, 2), (4, 4, 0)]
)
@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("compute_topk", [False, True])
def test_backend_restores_pcp_keys_before_kpool_cache_write(
    monkeypatch, pcp_local_token_count, query_tokens, actual_tokens, prefetch, compute_topk
) -> None:
    backend = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(backend)
    backend.kpool_int8 = False
    backend.n_head = 2
    backend.head_dim = 2
    backend.topk_tokens = 2
    backend.index_kpool = 4
    backend.wq_b = _Projection()
    backend.wk_weights_proj = nn.Linear(3, 4, bias=False)
    backend.k_norm = nn.LayerNorm(2)
    backend.index_kpool_compress_ape = nn.Parameter(torch.zeros(4, 2))
    backend.index_kpool_compress_gate = nn.Parameter(torch.zeros(2, 3))
    backend.k_cache = SimpleNamespace(
        prefix="indexer.k_cache",
        kv_cache=torch.zeros(2, 2, 1, 2, dtype=torch.bfloat16),
    )
    backend.tail_cache = SimpleNamespace(
        prefix="indexer.tail",
        kv_cache=torch.zeros(2, 4, 4, dtype=torch.float32),
    )
    backend.topk_indices_buffer = None
    backend.softmax_scale = 0.5
    backend._head_weight_f32 = None
    recorder = _RecordingKPool()
    backend._forward_cann = recorder.forward
    tail_metadata = _tail_metadata()
    metadata = _indexer_metadata(num_tokens=2)
    metadata.num_actual_tokens = actual_tokens
    metadata.cum_query_lens = torch.tensor([actual_tokens], dtype=torch.int32)
    metadata.raw_seq_lens = torch.tensor([4], dtype=torch.int32)
    metadata.seq_lens = torch.tensor([1], dtype=torch.int32)
    metadata.positions = torch.tensor([0, 2])
    metadata.slot_mapping = torch.tensor([-1, -1])
    metadata.pcp_local_token_count = pcp_local_token_count
    metadata.pcp_hidden_restore_indices = torch.tensor([0, pcp_local_token_count, 1, pcp_local_token_count + 1])
    metadata.write_metadata = _indexer_metadata(num_tokens=4)
    tail_metadata.write_slot_mapping = torch.arange(4)

    pcp_group = MagicMock()
    pcp_group.all_gather.side_effect = lambda tensor, dim: torch.cat((tensor, tensor + 10), dim=dim)
    monkeypatch.setattr(backend_module, "get_pcp_group", lambda: pcp_group)
    events = []
    handle = MagicMock()

    def gather_async(tensor, group):
        assert group is pcp_group
        events.append("launch")
        result = torch.full((tensor.shape[0] * 2, tensor.shape[1]), float("nan"))

        def wait():
            events.append("wait")
            result.copy_(torch.cat((tensor, tensor + 10)))

        handle.wait.side_effect = wait
        return result, handle

    gather = MagicMock(side_effect=gather_async)
    monkeypatch.setattr(backend_module, "all_gather_async", gather)
    backend.wq_b.register_forward_hook(lambda *args: events.append("query"))
    monkeypatch.setattr(
        backend_module,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"indexer.tail": tail_metadata},
            cudagraph_runtime_mode=None,
            virtual_engine=0,
        ),
    )

    k_hidden = torch.full((query_tokens, 3), 2.0)
    runner = backend
    if prefetch:
        # Exercise the actual model-facing wrapper, not only the backend.
        runner = IndexerWrapper.__new__(IndexerWrapper)
        nn.Module.__init__(runner)
        runner.impl = backend
        k_hidden = runner.prepare_pcp_hidden(k_hidden, metadata)
        handle.wait.assert_not_called()
    result = runner.forward(
        torch.ones(query_tokens, 3),
        torch.ones(query_tokens, 2),
        k_hidden,
        metadata,
        compute_topk=compute_topk,
    )

    gather.assert_called_once()
    pcp_group.all_gather.assert_not_called()
    handle.wait.assert_called_once()
    assert events == (["launch", "query", "wait"] if compute_topk else ["launch", "wait"])
    recorded_args = recorder.args
    recorded_kwargs = recorder.kwargs
    assert recorded_args is not None
    assert recorded_kwargs is not None
    expected_tokens = query_tokens
    local_hidden = torch.full((expected_tokens, 3), 2.0)
    padding = pcp_local_token_count - expected_tokens
    padded_hidden = torch.nn.functional.pad(local_hidden, (0, 0, 0, padding))
    restore = metadata.pcp_hidden_restore_indices
    assert restore is not None
    gather_call = gather.call_args
    assert gather_call.args[0].shape[0] == pcp_local_token_count
    torch.testing.assert_close(
        recorded_args[0],
        torch.cat((padded_hidden, padded_hidden + 10), dim=0)[restore],
    )
    assert recorded_args[-2] is metadata
    if compute_topk:
        assert result.shape[0] == recorded_args[1].shape[0] == expected_tokens
    else:
        assert result is None


def test_pending_gather_retains_contiguous_send_until_wait(monkeypatch):
    value = torch.arange(12).view(3, 4).T
    assert not value.is_contiguous()
    group = SimpleNamespace(world_size=2)
    monkeypatch.setattr(backend_module, "get_pcp_group", lambda: group)

    def launch(send, actual_group):
        assert actual_group is group and send.is_contiguous()
        send_ref = weakref.ref(send)
        result = torch.empty(8, 3, dtype=send.dtype)

        def wait():
            retained = send_ref()
            assert retained is not None, "Communication still needs the contiguous send buffer."
            result.copy_(torch.cat((retained, retained)))

        return result, SimpleNamespace(wait=wait)

    monkeypatch.setattr(backend_module, "all_gather_async", launch)
    backend = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    metadata = SimpleNamespace(
        pcp_hidden_restore_indices=torch.arange(8), pcp_local_token_count=4, is_pcp_prefill=False
    )
    finish = backend.prepare_pcp_hidden(value, metadata)
    assert callable(finish)
    torch.testing.assert_close(finish(), torch.cat((value, value)))


@pytest.mark.parametrize(
    "local_rows,prefill,page_rows,ready,projected",
    [
        (2, False, 8, True, True),
        (0, False, 8, True, True),
        (2, False, 4, True, False),
        (2, True, 8, True, False),
        (2, False, 8, False, False),
    ],
)
def test_tilelang_pcp_gather_dispatch_with_padding(
    monkeypatch, pool_backend, local_rows, prefill, page_rows, ready, projected
):
    pool_backend.process_weights_after_loading()
    pool_backend._tilelang_pool_ops.projected_update_ready.return_value = ready
    tail = SimpleNamespace(cann_inputs=SimpleNamespace(page_rows=page_rows, retained_indices=None, write_indices=None))
    monkeypatch.setattr(backend_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"tail": tail}))
    monkeypatch.setattr(backend_module, "get_pcp_group", lambda: None)
    local = torch.arange(local_rows * 3).view(local_rows, 3).bfloat16()
    send = nn.functional.linear(local, pool_backend._keypool_op._key_gate_weight) if projected else local
    expected = nn.functional.pad(send, (0, 0, 0, 3 - local_rows))
    remote = torch.full_like(expected, 2)
    monkeypatch.setattr(backend_module, "all_gather_async", lambda rows, group: (torch.cat((rows, remote)), None))
    restore = torch.tensor([3, 0, 4, 1, 2])
    metadata = SimpleNamespace(pcp_hidden_restore_indices=restore, pcp_local_token_count=3, is_pcp_prefill=prefill)
    finish = pool_backend.prepare_pcp_hidden(local, metadata)
    assert isinstance(finish, backend_module._ProjectedPoolGather) == projected
    torch.testing.assert_close(finish(), torch.cat((expected, remote))[restore])


def test_segmented_pcp_gather_restores_rank_order_for_a_short_last_slice(monkeypatch):
    monkeypatch.setattr(backend_module, "_PCP_PROJECTED_ROWS_PER_GATHER", 4)
    original = torch.arange(3 * 10 * 2).view(3, 10, 2)
    chunks = iter(original.split(4, dim=1))
    waits = []

    def gather(send, group, output):
        chunk = next(chunks)
        torch.testing.assert_close(send, chunk[0])

        def wait():
            output.copy_(chunk.flatten(0, 1))
            waits.append(len(send))

        return output, SimpleNamespace(wait=wait)

    monkeypatch.setattr(backend_module, "all_gather_async", gather)
    order = torch.tensor([29, 8, 18, 4, 0, 20, 17, 9, 19])
    finish = backend_module._gather_projected_pool_rows(original[0], order, SimpleNamespace(world_size=3))
    assert not waits
    torch.testing.assert_close(finish(), original.view(-1, 2)[order])
    assert waits == [4, 4, 2]


def test_pcp_hidden_prefetch_leaves_non_pcp_layout_unchanged(monkeypatch):
    monkeypatch.setattr(
        backend_module, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    )
    backend = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    hidden = torch.ones(2, 3)
    metadata = _indexer_metadata(2)
    gather = MagicMock()
    monkeypatch.setattr(backend_module, "all_gather_async", gather)
    assert backend.prepare_pcp_hidden(hidden, metadata) is hidden
    gather.assert_not_called()


def test_dcp_int8_indexer_returns_native_scores():
    backend = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(backend)
    indices = torch.tensor([[1, 0]], dtype=torch.int32)
    scores = torch.tensor([[7.0, -3.0]])
    backend._cann_pool_key_indexer = MagicMock(return_value=(indices, scores))
    selected, values = backend._pool_key_indexer_quantized(
        torch.ones(1, 1, 2, dtype=torch.bfloat16),
        torch.ones(1, 2, 1, 2, dtype=torch.int8),
        torch.ones(1, 1, dtype=torch.float16),
        torch.zeros(1, dtype=torch.int32),
        k_descale=torch.ones(1, 2, 1),
        return_value=True,
    )
    kwargs = backend._cann_pool_key_indexer.call_args.kwargs
    assert kwargs["quant_mode"] == 2 and kwargs["return_value"] is True
    assert selected is indices and values is scores


@pytest.mark.parametrize("return_value", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("tokens", [0, 3])
def test_glm_nonempty_indexer_quantizes_fp8_after_padding(monkeypatch, quantized, tokens, return_value):
    heads, dim = 2, 4
    pool_size, tail = (1, 0) if return_value else (4, 2)
    query = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
    quantized_query = torch.zeros(tokens + 1, heads, dim, dtype=torch.float8_e4m3fn)
    weights = torch.ones(tokens, heads, dtype=torch.bfloat16)
    ends, lengths, tails = torch.tensor([0, min(2, tokens)]), torch.tensor([0, 1]), torch.tensor([0, tail])
    table = torch.zeros(2, 1, dtype=torch.int32)
    padded = (
        torch.zeros(tokens + 1, heads, dim, dtype=query.dtype),
        torch.zeros(tokens + 1, heads, dtype=weights.dtype),
        torch.tensor([0, min(2, tokens), tokens + 1]),
        torch.tensor([1, 1, 1]),
        torch.tensor([0, tail, 0]),
        torch.zeros(3, 1, dtype=table.dtype),
    )
    prepare = MagicMock(return_value=padded)
    monkeypatch.setattr(cann_keypool, "prepare_nonempty_keypool_inputs", prepare)
    width = 4 + pool_size - 1
    native_indices = torch.arange((tokens + 1) * width, dtype=torch.int32).view(tokens + 1, width)
    native_scores = native_indices.float().neg() if return_value else None
    native = MagicMock(return_value=(native_indices, native_scores))
    q_descale = torch.arange(1, (tokens + 1) * heads * 2 + 1, dtype=torch.float32).view(tokens + 1, heads * 2)[:, ::2]
    q_descale[0].zero_()
    q_descale[-1].zero_()
    expected_descales = q_descale.clone()
    expected_descales[0].fill_(1)
    expected_descales[-1].fill_(1)
    quantize = MagicMock(return_value=(quantized_query, q_descale))
    monkeypatch.setattr(backend_module.torch_npu, "npu_dynamic_quant", quantize)
    k_descale = torch.ones(2, 4, 1)
    cache = torch.empty(2, 4, 1, dim, dtype=quantized_query.dtype if quantized else query.dtype)

    backend = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(backend)
    backend.k_cache = SimpleNamespace(dtype=cache.dtype)
    modules = {
        "cann_ops_transformer": SimpleNamespace(),
        "vllm_ascend.ops.cann_keypool": cann_keypool,
        "vllm_ascend.ops.triton.glm5_next_cann_keypool": MagicMock(),
    }
    loader = MagicMock(side_effect=modules.__getitem__)
    monkeypatch.setattr(backend_module, "import_module", loader)
    monkeypatch.setattr(
        torch.ops, "cann_ops_transformer", SimpleNamespace(key_pool=MagicMock(), pool_key_indexer=native)
    )
    backend._init_cann_ops()
    select = backend._pool_key_indexer_quantized if quantized else native

    with pytest.MonkeyPatch.context() as sync_guard:
        sync_guard.setattr(torch.Tensor, "item", MagicMock(side_effect=AssertionError("unexpected synchronization")))
        indices, scores = backend._pool_key_indexer(
            select,
            query,
            cache,
            weights,
            tails,
            actual_seq_q=ends,
            actual_seq_k=lengths,
            block_table=table,
            topk=4,
            pool_size=pool_size,
            return_value=return_value,
            k_descale=k_descale if quantized else None,
        )

    prepare.assert_called_once_with(query, weights, ends, lengths, tails, table)
    assert native.call_count == 1
    assert native.call_args.args == (quantized_query if quantized else padded[0], cache, padded[1], padded[4])
    assert native.call_args.kwargs["actual_seq_q"] is padded[2]
    assert native.call_args.kwargs["actual_seq_k"] is padded[3]
    assert native.call_args.kwargs["block_table"] is padded[5]
    torch.testing.assert_close(indices, native_indices[:tokens])
    assert indices.untyped_storage().data_ptr() == native_indices.untyped_storage().data_ptr()
    if return_value:
        assert native.call_args.kwargs["return_value"] is True
        torch.testing.assert_close(scores, native_scores[:tokens])
        assert scores.untyped_storage().data_ptr() == native_scores.untyped_storage().data_ptr()
    else:
        assert "return_value" not in native.call_args.kwargs
        assert scores is None
    if quantized:
        quantize.assert_called_once_with(padded[0], dst_type=torch.float8_e4m3fn)
        scales = native.call_args.kwargs["q_descale"]
        torch.testing.assert_close(scales, expected_descales)
        assert scales.shape == (tokens + 1, heads)
        assert native.call_args.kwargs["k_descale"] is k_descale
        assert native.call_args.kwargs["quant_mode"] == 0
    else:
        quantize.assert_not_called()
        assert not {"q_descale", "k_descale", "quant_mode"} & native.call_args.kwargs.keys()

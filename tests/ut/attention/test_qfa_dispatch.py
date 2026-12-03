# SPDX-License-Identifier: Apache-2.0
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport

import vllm_ascend.attention.attention_a3_qfa as qfa
import vllm_ascend.platform as platform
from vllm_ascend.device.hardware_profile import HardwareCapability


def _config(architecture="Qwen3_5ForConditionalGeneration", pcp=1, dcp=1):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="int8_qfa"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp),
        model_config=SimpleNamespace(architecture=architecture),
    )


def _profile(monkeypatch, supported):
    profile = Mock()
    profile.supports.return_value = supported
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: profile)
    return profile


def test_qfa_dense_route_and_graph_contract(monkeypatch):
    profile = _profile(monkeypatch, True)
    selector = SimpleNamespace(use_sparse=False, use_mla=False, kv_cache_dtype="int8_qfa")
    assert platform.NPUPlatform._select_attn_backend_cls(selector).endswith(".AscendQFAInt8Backend")
    profile.supports.assert_called_with(HardwareCapability.QFA_INT8_GQA)
    for flag in ("use_sparse", "use_mla", "use_compress", "use_pcp", "use_dcp", "use_mm_prefix", "use_rswa"):
        with pytest.raises(ValueError, match="local dense"):
            platform.NPUPlatform._select_attn_backend_cls(SimpleNamespace(**(vars(selector) | {flag: True})))
    _profile(monkeypatch, False)
    with pytest.raises(ValueError, match="A2/A3"):
        platform.NPUPlatform._select_attn_backend_cls(selector)
    assert qfa.AscendQFAInt8Backend.get_builder_cls().get_cudagraph_support(None, None) == (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )


def test_qfa_rejects_sparse_next_and_context_parallel(monkeypatch):
    _profile(monkeypatch, True)
    platform._validate_qfa_int8_config(_config())
    with pytest.raises(ValueError, match="sparse QSA"):
        platform._validate_qfa_int8_config(_config("Qwen4ExpForConditionalGeneration"))
    with pytest.raises(ValueError, match="PCP=1"):
        platform._validate_qfa_int8_config(_config(pcp=2))
    with pytest.raises(ValueError, match="DCP=1"):
        platform._validate_qfa_int8_config(_config(dcp=2))


@pytest.fixture
def operator(monkeypatch):
    ops = ModuleType("cann_ops_transformer.ops")
    package = ModuleType("cann_ops_transformer")
    package.ops = ops
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", package)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    monkeypatch.setattr(qfa.AscendQFA3Int8Impl, "_paged_metadata_mode", None)
    impl = object.__new__(qfa.AscendQFA3Int8Impl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = 4, 2, 128
    impl.scale = impl.head_size**-0.5
    impl.kv_sharing_target_layer_name = None
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=1024))
    return impl, ops


def _read(impl, ops, monkeypatch, max_q=1):
    q = torch.zeros(4, 4, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(qfa.torch_npu, "npu_dynamic_quant", lambda x, **kw: (x.to(torch.int8), torch.ones(x.shape[:2])))
    monkeypatch.setattr(impl, "_capture_safe_constants", lambda _: torch.tensor([127.0]))
    impl.key_cache = torch.empty(1, 2, 4, 256, 32, device="meta")
    meta = SimpleNamespace(
        max_query_len=max_q,
        query_start_loc_gpu=torch.tensor([0, 1, 2, 3, 4]),
        seq_lens_gpu=torch.tensor([11, 12, 13]),
        block_tables=torch.tensor([[2, 3], [4, 5], [6, 7]]),
        qfa_table_block_size=128,
        qfa_int8_current_layer=SimpleNamespace(v_cache_scale=torch.ones(2)),
    )
    impl._read_qfa(q, meta, (impl.key_cache, None, None), torch.empty_like(q), q.shape[0])
    kw = ops.quant_flash_attn.call_args.kwargs
    assert kw["seqused_kv"].tolist() == [11, 12, 13, 1]
    assert kw["block_table"].tolist() == [[1], [2], [3], [0]]
    assert kw["mask_mode"] == (0 if max_q == 1 else 3)
    assert kw["max_seqlen_q"] == max_q


def _output():
    return torch.zeros(4, 4, 128, dtype=torch.bfloat16), None


def test_legacy_and_v6_paged_contracts(operator, monkeypatch):
    impl, ops = operator
    ops.quant_flash_attn = Mock(return_value=_output())
    _read(impl, ops, monkeypatch)
    assert impl._paged_metadata_mode == "none"
    assert ops.quant_flash_attn.call_args.kwargs["metadata"] is None
    monkeypatch.setattr(type(impl), "_paged_metadata_mode", None)
    plan = torch.tensor([6])
    ops.quant_flash_attn_metadata = Mock(return_value=plan)
    _read(impl, ops, monkeypatch, max_q=2)
    assert ops.quant_flash_attn.call_args.kwargs["metadata"] is plan
    assert impl._paged_metadata_mode == "metadata"
    ops.quant_flash_attn_metadata.side_effect = RuntimeError("unsupported quant_mode 12")
    with pytest.raises(RuntimeError, match="quant_mode"):
        _read(impl, ops, monkeypatch)
    assert impl._paged_metadata_mode == "metadata"


def test_only_explicit_legacy_error_retries(operator, monkeypatch):
    impl, ops = operator
    ops.quant_flash_attn_metadata = Mock(return_value=torch.tensor([6]))
    ops.quant_flash_attn = Mock(side_effect=[RuntimeError("A2/A3 paged INT8 QFA does not support metadata"), _output()])
    _read(impl, ops, monkeypatch)
    assert impl._paged_metadata_mode == "none"
    assert ops.quant_flash_attn.call_count == 2
    monkeypatch.setattr(type(impl), "_paged_metadata_mode", None)
    ops.quant_flash_attn_metadata.side_effect = RuntimeError("out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        _read(impl, ops, monkeypatch)
    assert impl._paged_metadata_mode is None


def test_shared_cache_uses_owners_scale(operator):
    impl, _ = operator
    owner = SimpleNamespace(v_cache_scale=torch.tensor([0.125, 0.25]))
    consumer = SimpleNamespace(v_cache_scale=torch.tensor([1.0, 2.0]))
    impl.kv_sharing_target_layer_name = "owner"
    impl.vllm_config.compilation_config = SimpleNamespace(static_forward_context={"owner": owner})
    assert torch.equal(impl._layer_v_scale(SimpleNamespace(qfa_int8_current_layer=consumer)), owner.v_cache_scale)


def test_planner_shape_error_and_capture_never_downgrade(operator, monkeypatch):
    impl, _ = operator
    assert not impl._legacy_metadata_error(RuntimeError("unsupported head dimension 512 for quant_mode 12"))
    rejected_mode = RuntimeError("quant_mode=12 is not supported")
    assert impl._legacy_metadata_error(rejected_mode)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    assert not impl._legacy_metadata_error(rejected_mode)

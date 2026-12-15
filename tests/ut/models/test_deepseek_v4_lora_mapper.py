# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behavioral tests for DeepSeek-V4 text/VL LoRA mapping and indexer wq_b LoRA guards."""

from types import SimpleNamespace as _NS
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
from vllm.lora import utils as vllm_lora_utils
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.models import interfaces

from vllm_ascend.models.deepseek_v4 import indexer as dsv4_idx
from vllm_ascend.models.deepseek_v4.model import AscendDeepseekV4ForCausalLM as _C
from vllm_ascend.models.deepseek_v4.vl_model import AscendDeepseekV4ForConditionalGeneration as _V
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod

_B, _M, _L, _P = "base_model.model.", "model.layers.", "language_model.", ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
_X, _Y = "ffn.experts.12.", "mlp.experts.12."
_E = (("w1", "gate_proj", "A"), ("w2", "down_proj", "B"), ("w3", "up_proj", "A"))
_CASES = [
    (_C, f"{_B}{_M}7.attn.wq_a.lora_A.weight", f"{_M}7.self_attn.wq_a", True),
    *[(_C, f"{_B}{_M}3.attn.{p}.lora_B.weight", f"{_M}3.self_attn.{p}", False) for p in _P],
    (_C, f"{_B}{_M}3.attn.compressor.wkv.lora_A.weight", f"{_M}3.self_attn.compressor.wkv", True),
    (_C, f"{_M}1.self_attn.wkv.lora_A.weight", f"{_M}1.self_attn.wkv", True),
    *[(_C, f"{_B}{_M}5.{_X}{k}.lora_{ab}.weight", f"{_M}5.{_Y}{v}", ab == "A") for k, v, ab in _E],
    (_C, f"{_B}{_M}5.ffn.shared_experts.w1.lora_A.weight", f"{_M}5.mlp.shared_experts.gate_proj", True),
    (_C, f"{_B}layers.5.attn.wq_a.lora_A.weight", f"{_M}5.self_attn.wq_a", True),
    (_C, "layers.5.ffn.experts.3.w1.lora_B.weight", f"{_M}5.mlp.experts.3.gate_proj", False),
    (_C, "embed_tokens.lora_A.weight", "model.embed_tokens", True),
    (_C, "model.embed_tokens.lora_B.weight", "model.embed_tokens", False),
    (_C, f"{_B}lm_head.lora_A.weight", "lm_head", True),
    (_V, f"{_B}{_M}7.attn.wq_a.lora_A.weight", f"{_L}{_M}7.self_attn.wq_a", True),
    (_V, f"{_B}layers.3.attn.wo_b.lora_B.weight", f"{_L}{_M}3.self_attn.wo_b", False),
    (_V, f"{_B}{_M}3.attn.compressor.wgate.lora_B.weight", f"{_L}{_M}3.self_attn.compressor.wgate", False),
    *[(_V, f"{_B}{_M}5.{_X}{k}.lora_{ab}.weight", f"{_L}{_M}5.{_Y}{v}", ab == "A") for k, v, ab in _E[:2]],
    (_V, f"{_B}{_M}5.ffn.shared_experts.w3.lora_B.weight", f"{_L}{_M}5.mlp.shared_experts.up_proj", False),
    (_V, f"{_B}lm_head.lora_A.weight", f"{_L}lm_head", True),
    (_V, f"{_L}{_M}1.self_attn.wkv.lora_A.weight", f"{_L}{_M}1.self_attn.wkv", True),
]


@pytest.mark.parametrize(("cls", "raw_key", "expected_module", "expected_is_a"), _CASES)
def test_lora_weights_mapper(cls: type[_C] | type[_V], raw_key: str, expected_module: str, expected_is_a: bool) -> None:
    mapper = cls.build_lora_weights_mapper().get_rename_mapper()
    assert vllm_lora_utils.parse_fine_tuned_lora_name(raw_key, mapper) == (expected_module, expected_is_a)


def test_vl_wrapper_exposes_lora_contract_with_independent_mapping() -> None:
    assert interfaces.supports_lora(_V) and _V.packed_modules_mapping == {"gate_up_proj": ["gate_proj", "up_proj"]}
    assert _V.packed_modules_mapping is not _C.packed_modules_mapping
    assert all(getattr(_V, a) == getattr(_C, a) for a in ("embedding_modules", "is_3d_moe_weight", "is_non_gated_moe"))
    assert {"vision.", "aligner."}.issubset(_V.lora_skip_prefixes) and not hasattr(_V, "hf_to_vllm_mapper")


def test_dsv4_indexer_wq_b_lora_bypasses_multistream_and_w8a8_direct_matmul() -> None:
    class _StubLoRA(BaseLayerWithLoRA):
        seen_inputs: list[torch.Tensor]

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            self.seen_inputs.append(x.clone())
            # Base identity projection + non-zero LoRA delta (+2.0) to verify both
            # dequantized pre-projection values and active LoRA output.
            return x + 2.0

    bf = torch.bfloat16
    seen: list[str] = []
    overlap: list[str] = []
    t0, t1 = torch.zeros((2, 1), dtype=torch.int32), torch.ones((2, 1), dtype=torch.int32)
    ckv0 = (torch.zeros((0, 4), dtype=bf), t0[:0, 0])
    wq_b = object.__new__(_StubLoRA)
    indexer = object.__new__(dsv4_idx.DeepseekV4Indexer)
    torch.nn.Module.__init__(wq_b)
    torch.nn.Module.__init__(indexer)
    wq_b.seen_inputs = []
    cast(Any, wq_b).quant_method = _NS(quant_method=object.__new__(AscendW8A8DynamicLinearMethod))
    idx_any = cast(Any, indexer)
    idx_any.wq_b, idx_any.n_heads, idx_any.head_dim, idx_any.rope_head_dim = wq_b, 2, 4, 2
    idx_any.softmax_scale, idx_any.skip_topk = 0.5, False
    idx_any.use_index_cache, idx_any.topk_indices_buffer = False, None
    idx_any.cv_wq_b = _NS(matmul=lambda *_: (_ for _ in ()).throw(AssertionError("no cv_wq_b")))
    idx_any.weights_proj = lambda hs: torch.ones((hs.shape[0], 2), dtype=hs.dtype)
    idx_any.compressor = type("_C", (), {"rotate": False, "__call__": lambda *_, **__: ckv0})()

    def _select_topk(*_: Any) -> torch.Tensor:
        seen.append("select_topk")
        return t0

    def _quant_select(*_: Any) -> torch.Tensor:
        seen.append("quant_select")
        return t1

    idx_any.ops = _NS(
        unpack_dsa_indexer_kv_cache=lambda _kv: ("k", "s", "sc", "f"),
        quantize_query=lambda q: (q, "qs"),
        select_topk=_select_topk,
        quantize_update_cache_and_select_topk=_quant_select,
    )
    cos, sin = torch.ones((2, 2), dtype=bf), torch.zeros((2, 2), dtype=bf)
    cache = _NS(req_metadata=_NS(cos={"layer0": cos}, sin={"layer0": sin}), hadamard=torch.eye(4, dtype=bf))
    meta = dsv4_idx.AscendIndexerMetadata(compressor=cast(Any, _NS(cache=cache)))
    hs = torch.ones((2, 8), dtype=bf)
    qr_int8 = torch.full((2, 8), 4, dtype=torch.int8)
    scale_1d = torch.tensor([0.25, 0.5], dtype=torch.float32)
    scale_2d = scale_1d.unsqueeze(-1)
    expected_pre = torch.stack([torch.full((8,), 1.0, dtype=bf), torch.full((8,), 2.0, dtype=bf)])
    expected_q = (expected_pre + 2.0).view(2, 2, 4)

    def _compute_ckv() -> tuple[str, str]:
        overlap.append("compute")
        return ("ckv", "slot")

    def _scatter_ckv(ckv: str, slot: str) -> None:
        overlap.append(f"scatter:{ckv}:{slot}")

    plan_serial = dsv4_idx.IndexerOverlapPlan(cast(Any, _compute_ckv), cast(Any, _scatter_ckv), None)
    plan_ms = dsv4_idx.IndexerOverlapPlan(cast(Any, _compute_ckv), cast(Any, _scatter_ckv), cast(Any, object()))
    with (
        patch.object(torch.ops, "_C_ascend", _NS(inplace_partial_rotary_mul=lambda *_, **__: None), create=True),
        patch.object(dsv4_idx.torch_npu, "npu_quant_matmul", side_effect=AssertionError("no w8a8")),
        patch.object(dsv4_idx, "rotate_activation", side_effect=lambda q, *_: q),
        patch.object(indexer, "_cv_compute_query_and_update_cache_multistream", side_effect=AssertionError("no ms")),
    ):
        # 1. Pre-process entry with INT8 qr + 1D scale -> dequantized to [1.0, 2.0] before LoRA (+2.0 -> [3.0, 4.0]).
        q_int8, *_ = indexer._indexer_qkv_prepare(
            hs, qr_int8, (), meta, cos, sin, qr_pertoken_scale=scale_1d, write_cache=False
        )
        # 2. Normal serial forward entry (aux_stream=None) with INT8 qr + 2D scale.
        out_serial = indexer.forward(
            "layer0", hs, qr_int8, (), meta, plan_serial, qr_pertoken_scale=scale_2d, write_cache=False
        )
        # 3. Multistream forward entry (aux_stream!=None) falls back to serial and dequantizes INT8 qr.
        out_ms = indexer.forward("layer0", hs, qr_int8, (), meta, plan_ms, qr_pertoken_scale=scale_1d, write_cache=True)
        # 4. Floating-point qr must pass through unchanged even when qr_pertoken_scale is present (no double-scaling).
        q_fp, *_ = indexer._indexer_qkv_prepare(
            hs, expected_pre, (), meta, cos, sin, qr_pertoken_scale=scale_1d, write_cache=False
        )

        assert len(wq_b.seen_inputs) == 4
        for inp in wq_b.seen_inputs:
            assert inp.dtype == bf and torch.equal(inp, expected_pre)
        assert torch.equal(q_int8, expected_q) and torch.equal(q_fp, expected_q)
        assert seen == ["select_topk", "quant_select"]
        assert overlap == ["compute", "scatter:ckv:slot"]
        assert torch.equal(out_serial, t0) and torch.equal(out_ms, t1)

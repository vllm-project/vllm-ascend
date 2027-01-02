# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from vllm.config import LoRAConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.lora import layers, lora_model, model_manager, peft_helper, utils
from vllm.lora.punica_wrapper.punica_cpu import PunicaWrapperCPU
from vllm.model_executor.layers import linear, logits_processor, vocab_parallel_embedding
from vllm.model_executor.models.interfaces import supports_lora

from vllm_ascend.attention import dsa_v1
from vllm_ascend.models.deepseek_v4 import indexer, model, vl_model
from vllm_ascend.ops import dsa as dsa_ops
from vllm_ascend.ops.linear import unquantized_gemm

_S: Any = SimpleNamespace
_C, _V = model.AscendDeepseekV4ForCausalLM, vl_model.AscendDeepseekV4ForConditionalGeneration
_B, _M, _L = "base_model.model.", "model.layers.", "language_model."
_PROJS = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "compressor.wkv", "compressor.wgate", "indexer.wq_b")
_FFN = (("experts.1.w1", "experts.1.gate", "A"), ("w2", "down", "B"), ("shared_experts.w3", "shared_experts.up", "A"))
_EMB, _HEAD = ("embed_tokens", "embed", "model.embed"), ("lm_head", "head", "model.lm_head", "model.head")
_VP, _VEMB = (_M, "layers.", f"{_L}layers.", f"{_L}{_M}"), ("model.embed_tokens", *_EMB, *(f"{_L}{p}" for p in _EMB))
_CASES = [
    *[(_C, f"{_B}{_M}3.attn.{p}.lora_B.weight", f"{_M}3.self_attn.{p}", False) for p in _PROJS],
    (_C, f"{_M}1.self_attn.wkv.lora_A.weight", f"{_M}1.self_attn.wkv", True),
    *[(_C, f"layers.5.ffn.{k}.lora_{s}.weight", f"{_M}5.mlp.{v}_proj", s == "A") for k, v, s in _FFN],
    *[(_C, f"{p}.lora_embedding_A", "model.embed_tokens", True) for p in _EMB],
    *[(_C, f"{_B}{p}.lora_A.weight", "lm_head", True) for p in _HEAD],
    *[(_V, f"{_B}{p}1.attn.wq_b.lora_A.weight", f"{_L}{_M}1.self_attn.wq_b", True) for p in _VP],
    *[(_V, f"{_B}{_M}5.ffn.{k}.lora_{s}.weight", f"{_L}{_M}5.mlp.{v}_proj", s == "A") for k, v, s in _FFN],
    *[(_V, f"{_B}{p}.lora_embedding_A", f"{_L}model.embed_tokens", True) for p in _VEMB],
    *[(_V, f"{_B}{q}{p}.lora_A.weight", f"{_L}lm_head", True) for q in ("", _L) for p in _HEAD],
]


@pytest.fixture(autouse=True)
def _cpu_tp1_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel_state, "_TP", _S(rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr("vllm_ascend.ops.linear.get_parallel_op", lambda *_: (None, 0, 1))
    monkeypatch.setattr("vllm_ascend.ops.linear.get_replicated_op", lambda *_: (None, 0, 1))
    monkeypatch.setattr(torch.ops.vllm, "unquantized_gemm", unquantized_gemm)
    monkeypatch.setattr(torch.ops, "_C_ascend", _S(inplace_partial_rotary_mul=lambda *_, **__: None), raising=False)
    for op in ("npu_dynamic_quant", "npu_quant_matmul"):
        monkeypatch.setattr(dsa_v1.torch_npu, op, MagicMock(side_effect=AssertionError("no w8a8")), raising=False)
    monkeypatch.setattr(dsa_v1, "oproj_tp_enable", lambda: False)
    monkeypatch.setattr(dsa_v1.DeviceOperator, "apply_dsa_q_rms", lambda q, *_: q)
    monkeypatch.setattr(indexer, "rotate_activation", lambda q, *_: q)


def _lin(cls: type[nn.Module], dim: int, *, dtype: torch.dtype = torch.float32, w8a8: bool = False) -> Any:
    m: Any = cls(dim, dim, bias=False, params_dtype=dtype, return_bias=False)
    m.weight.data.copy_(torch.eye(dim, dtype=dtype))
    if w8a8:
        qm = _S(quant_method=object.__new__(dsa_v1.AscendW8A8DynamicLinearMethod), apply=m.quant_method.apply)
        m.weight_scale, m.quant_method = nn.Parameter(torch.ones(dim), requires_grad=False), qm
    return m


def _activate_lora(m: Any, cfg: LoRAConfig, t: dict[str, torch.Tensor], tgts: list[str], idx: list[int]) -> Any:
    m.forward, m.embed_input_ids = ((lambda i, _: i) if type(m) is nn.Module else m.forward), (lambda i: i)
    m.config, m.packed_modules_mapping = _S(vocab_size=16, hidden_size=4), getattr(m, "packed_modules_mapping", {})
    vcfg = _S(parallel_config=_S(enable_expert_parallel=False))
    with patch("vllm.lora.model_manager.get_punica_wrapper", return_value=PunicaWrapperCPU(8, 4, "cpu")):
        mgr = model_manager.LoRAModelManager(m, len(idx), 8, 16, cfg, torch.device("cpu"), vcfg)
    peft = peft_helper.PEFTHelper.from_dict({"r": 2, "lora_alpha": 2, "target_modules": tgts})
    rmap = m.hf_to_vllm_mapper.get_rename_mapper() if hasattr(m, "hf_to_vllm_mapper") else None
    kw: Any = {"device": "cpu", "dtype": cfg.lora_dtype, "model_vocab_size": 16, "weights_mapper": rmap}
    kw.update(skip_prefixes=getattr(m, "lora_skip_prefixes", None), expected_lora_modules={*mgr.supported_lora_modules})
    mgr.add_adapter(lora_model.LoRAModel.from_lora_tensors(1, t, peft, **kw))
    assert mgr.activate_adapter(1)
    mgr.set_adapter_mapping(layers.LoRAMapping(index_mapping=idx, prompt_mapping=idx, is_prefill=False))
    return mgr


@pytest.mark.parametrize(("cls", "raw_key", "expected_module", "expected_is_a"), _CASES)
def test_lora_weights_mapper(cls: Any, raw_key: str, expected_module: str, expected_is_a: bool) -> None:
    mapper = (_C.hf_to_vllm_mapper if cls is _C else _V.build_lora_weights_mapper()).get_rename_mapper()
    assert utils.parse_fine_tuned_lora_name(raw_key, mapper) == (expected_module, expected_is_a)


def test_base_checkpoint_mapping_and_vl_lora_contract_and_shared_moe_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    tm = _C.hf_to_vllm_mapper._map_name
    assert tm("model.layers.0.ffn.w1.scale") == "model.layers.0.mlp.gate_proj.weight_scale"
    assert tm("model.embed.weight") == "model.embed_tokens.weight" and tm("head.weight") == "lm_head.weight"
    assert supports_lora(_C) and supports_lora(_V) and {"vision.", "aligner."}.issubset(_V.lora_skip_prefixes)
    assert _C.embedding_modules == {"embed_tokens": "input_embeddings", "lm_head": "output_embeddings"}
    for k in ("embedding_modules", "packed_modules_mapping", "is_3d_moe_weight", "is_non_gated_moe"):
        assert getattr(_V, k) == getattr(_C, k) and (k[0] == "i" or getattr(_V, k) is not getattr(_C, k))

    for tgt, attr in ((_C, "model_cls"), (_C, "set_moe_parameters"), (model, "LogitsProcessor")):
        monkeypatch.setattr(tgt, attr, MagicMock())
    monkeypatch.setattr(model, "get_pp_group", lambda: _S(is_last_rank=False))
    mm = _S(get_limit_per_prompt=lambda _m: 0, limit_per_prompt={"image": 0}, mm_encoder_only=False)
    mc = _S(hf_config=_S(vocab_size=8, num_hidden_layers=1, vision_n_layers=0), multimodal_config=mm, dtype=torch.half)
    mc.get_multimodal_config = lambda: mm
    bad, ok = (LoRAConfig(max_loras=1, max_lora_rank=8, enable_moe_shared_loras=s) for s in (True, False))
    for model_cls in (_C, _V):
        with pytest.raises(NotImplementedError, match="enable-moe-shared-loras"):
            model_cls(vllm_config=_S(lora_config=bad, model_config=mc, quant_config=None))
    vl_ok = _V(vllm_config=_S(lora_config=ok, model_config=mc, quant_config=None))
    assert "hf_to_vllm_mapper" not in vars(_V) and type(vl_ok.hf_to_vllm_mapper) is type(_C.hf_to_vllm_mapper)


def test_real_manager_vl_dsa_projections_and_embeddings_apply_lora_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    dim, id_mod, r, cos, sin = 4, nn.Identity(), cast(dict[str, Any], {}), torch.ones((2, 2)), torch.zeros((2, 2))
    owner, rep = cast(Any, nn.Module()), linear.ReplicatedLinear
    owner.wq_a, owner.wkv, owner.wo_a = _lin(rep, dim, w8a8=True), _lin(rep, dim, w8a8=True), id_mod
    owner.wq_b, owner.wo_b = _lin(linear.ColumnParallelLinear, dim, w8a8=True), _lin(linear.RowParallelLinear, dim)
    owner.wo_b.custom_op = _S(apply_into=MagicMock(side_effect=AssertionError("no wo_b bypass")))
    impl: Any = object.__new__(dsa_v1.AscendDSAImpl)
    impl.__dict__.update(wq_a=owner.wq_a, wq_b=owner.wq_b, wkv=owner.wkv, wo_a=id_mod, wo_b=owner.wo_b, eps=1e-6)
    impl.__dict__.update(q_norm=id_mod, q_norm_without_weight=id_mod, kv_norm=id_mod, support_fp8_attention=False)
    impl.__dict__.update(n_local_heads=1, head_dim=dim, nope_head_dim=2, rope_head_dim=2, n_local_groups=1)
    impl._wo_a_bmm, impl._write_kv_cache = (lambda x: x), (lambda _c, kv, _s, **_k: r.__setitem__("kv", kv.clone()))
    prolog = lambda x: r.update(zip(("q", "r", "s"), impl._mla_prolog_single_stream(x, cos, sin, None, None, True)))
    impl.forward = lambda _n, x, _k, _m, o: prolog(x) or impl._forward_o_proj(r["q"], o)
    dl = _S(_output_projection_owner_ref=lambda: owner, dsa_attn=_S(impl=impl, layer_name="a"), wq_a=id_mod)

    vl, lm, l1 = (cast(Any, nn.Module()) for _ in range(3))
    vl.packed_modules_mapping, vl.embedding_modules = dict(_V.packed_modules_mapping), dict(_V.embedding_modules)
    vl.lora_skip_prefixes, vl.hf_to_vllm_mapper = list(_V.lora_skip_prefixes), _V.build_lora_weights_mapper()
    vl.vision, vl.aligner, vl.language_model = nn.Linear(4, 4), nn.Linear(4, 4), lm
    lm.model, l1.self_attn, lm.model.layers = nn.Module(), owner, nn.ModuleList([nn.Module(), l1])
    ekw, vpe = cast(Any, {"padding_size": 4, "disable_tp": True}), vocab_parallel_embedding
    lm.model.embed_tokens, lm.lm_head = vpe.VocabParallelEmbedding(16, 4, **ekw), vpe.ParallelLMHead(16, 4, **ekw)
    with set_current_vllm_config(_S(model_config=_S(head_dtype=None, max_logprobs=20))):
        lm.logits_processor = logits_processor.LogitsProcessor(16)

    a, b, projs = torch.full((2, dim), 0.5), torch.full((dim, 2), 0.25), ["wq_a", "wq_b", "wkv", "wo_b"]
    ts = {f"{_B}{_M}1.attn.{p}.lora_{k}.weight": (a if k == "A" else b).clone() for p in projs for k in ("A", "B")}
    ts.update({"vision.w": a, "aligner.w": a, f"{_B}head.lora_A.weight": a, f"{_L}embed_tokens.lora_embedding_B": b})
    ts.update({f"{_L}model.lm_head.lora_B.weight": b.repeat(4, 1), f"{_B}model.embed.lora_embedding_A": a.repeat(1, 4)})
    lcfg = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.float32, enable_embedding_modules=True)
    mgr = _activate_lora(vl, lcfg, ts, [*projs, "embed_tokens", "lm_head"], [1, 0])
    for st in (mgr.modules[f"{_L}model.embed_tokens"].lora_a_stacked, mgr.modules[f"{_L}lm_head"].lora_a_stacked):
        assert torch.count_nonzero((st[0] if isinstance(st, (tuple, list)) else st)[0]) > 0

    x, out = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 0.0, -1.0]]), torch.empty((2, dim))
    monkeypatch.setattr(dsa_ops, "get_forward_context", lambda: _S(no_compile_layers={"l": dl}, attn_metadata=None))
    dsa_ops.dsa_forward(x, out, "l")
    assert all(isinstance(getattr(impl, p), layers.BaseLayerWithLoRA) for p in projs) and r["s"] is None
    d, u = a.T @ b.T, (lambda r0: torch.stack([r0, x[1]]).unsqueeze(1))
    q0 = (x[0] + x[0] @ d) @ (torch.eye(dim) + d)
    torch.testing.assert_close((r["q"], r["kv"], out), (u(q0), u(x[0] + x[0] @ d), torch.stack([q0 + q0 @ d, x[1]])))
    pairs = ((impl.wq_a, raw := _lin(rep, dim, w8a8=True)), (raw, impl.wkv))
    for impl.wq_a, impl.wkv in pairs:
        impl._mla_prolog_single_stream(x, cos, sin, None, None, True)


def test_dsv4_indexer_wq_b_lora_bypasses_multistream_and_w8a8_direct_matmul() -> None:
    bf, dim, t0 = torch.bfloat16, 8, torch.ones((2, 1), dtype=torch.int32)
    idx: Any = object.__new__(indexer.DeepseekV4Indexer)
    nn.Module.__init__(idx)
    idx.wq_b = _lin(linear.ReplicatedLinear, dim, dtype=bf, w8a8=True)
    idx.__dict__.update(n_heads=2, head_dim=4, rope_head_dim=2, skip_topk=False, use_index_cache=False, compressor=True)
    idx.ops, idx._select_topk_serial = _S(unpack_dsa_indexer_kv_cache=lambda _: (0,) * 4), MagicMock(return_value=t0)
    idx._cv_compute_query_and_update_cache_multistream = MagicMock(side_effect=AssertionError("no ms"))
    a, b = torch.full((2, dim), 0.5, dtype=bf), torch.full((dim, 2), 0.25, dtype=bf)
    lcfg = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=bf)
    _activate_lora(idx, lcfg, {"wq_b.lora_A.weight": a, "wq_b.lora_B.weight": b}, ["wq_b"], [1, 0])

    cos, sin, h4 = torch.ones((2, 2), dtype=bf), torch.zeros((2, 2), dtype=bf), torch.eye(4, dtype=bf)
    meta = indexer.AscendIndexerMetadata(_S(cache=_S(req_metadata=_S(cos={"l": cos}, sin={"l": sin}), hadamard=h4)))
    hs, qr_i8, sc = torch.ones((2, dim), dtype=bf), torch.full((2, dim), 4, dtype=torch.int8), torch.tensor([0.25, 0.5])
    pre = torch.stack([torch.full((dim,), 1.0, dtype=bf), torch.full((dim,), 2.0, dtype=bf)])
    exp_q = torch.stack([pre[0] + pre[0] @ (a.T @ b.T), pre[1]]).view(2, 2, 4)
    for qr_arg, sc_arg in ((qr_i8, sc), (qr_i8, sc.unsqueeze(-1)), (pre, sc)):
        q_act = idx._indexer_qkv_prepare(hs, qr_arg, (), meta, cos, sin, qr_pertoken_scale=sc_arg, write_cache=False)[0]
        torch.testing.assert_close(q_act, exp_q)
    c_cb, s_cb = MagicMock(return_value=("k", "s")), MagicMock()
    for aux, wc in ((None, False), (1, True)):
        plan = indexer.IndexerOverlapPlan(c_cb, s_cb, aux)
        assert torch.equal(idx.forward("l", hs, qr_i8, (), meta, plan, qr_pertoken_scale=sc, write_cache=wc), t0)
    assert (idx._select_topk_serial.call_count, c_cb.call_count, s_cb.call_args_list) == (2, 1, [(("k", "s"), {})])

    seen, idx.wq_b = [], nn.Identity()
    idx.wq_b.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    idx._indexer_qkv_prepare(hs, qr_i8, (), meta, cos, sin, qr_pertoken_scale=sc, write_cache=False)
    assert len(seen) == 1 and seen[0].dtype == torch.int8 and torch.equal(seen[0], qr_i8)

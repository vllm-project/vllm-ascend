# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import _merge_legacy_layouts
from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_MIN,
    QSAInt8C8Spec,
    QSAStaticInt8VParameters,
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
    quantize_qsa_values,
    uses_qsa_int8_c8_quantization,
)
from vllm_ascend.ops.triton.qwen4_exp.c8 import store_qsa_c8_kv_rows, store_qsa_c8_rows
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig


def test_exact_owner_metadata_and_invalid_modes():
    config = SimpleNamespace(
        quant_description={
            "fa_quant_type": "INT8",
            "kv_cache_type": "C8",
            "model.layers.11.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            "model.layers.11.self_attn.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    assert uses_qsa_int8_c8_quantization(config, "model.layers.11.self_attn")
    assert uses_qsa_int8_c8_quantization(config, "model.layers.11.self_attn.indexer", indexer=True)
    for prefix in ("model.layers.1.self_attn", "model.mtp.layers.11.self_attn", "model.layers.11.self_attn.attn"):
        assert not uses_qsa_int8_c8_quantization(config, prefix)
    assert not uses_qsa_int8_c8_quantization(None, "model.layers.11.self_attn")
    for bad_mode in ("INT8_DYNAMIC", "QK_INT8_DYNAMIC", ""):
        with pytest.raises(ValueError, match="model.layers.11.self_attn"):
            uses_qsa_int8_c8_quantization(
                SimpleNamespace(quant_description={"model.layers.11.self_attn.quant_type": bad_mode}),
                "model.layers.11.self_attn",
            )


def test_dynamic_and_static_v_quantization_and_indexer_views():
    rows = torch.tensor(
        [[[127.0, -127.0, 0.5, 1.5], [254.0, -254.0, -1.0, -3.0]], [[0.0, 0.0, 0.0, 0.0], [1e-9, 0.0, 0.0, 0.0]]],
        dtype=torch.bfloat16,
    )
    codes, scales = quantize_qsa_rows(rows)
    assert codes.tolist()[0] == [[127, -127, 0, 2], [127, -127, 0, -2]]
    torch.testing.assert_close(scales[0], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(scales[1], torch.full((2,), INT8_C8_SCALE_MIN))
    assert not codes[1].any()

    v_rows = torch.tensor([[[0.5, 3.0, -512.0, 512.0]], [[1.5, -3.0, 0.0, 0.0]]])
    v_scale = torch.tensor([[1.0, 2.0, 2.0, 2.0]])
    assert quantize_qsa_values(v_rows, v_scale).tolist() == [[[0, 2, -128, 127]], [[2, -2, 0, 0]]]

    raw = torch.full((3, 2, 8, 1, 132), 42, dtype=torch.int8)
    cache = raw[:, 1]
    idx_codes, idx_scales = qsa_int8_c8_indexer_cache_views(cache)
    idx_codes.copy_(torch.arange(3 * 8 * 128).view_as(idx_codes).to(torch.int8))
    idx_scales.copy_(torch.arange(24).view_as(idx_scales) * 0.125)
    expected_codes, expected_scales = idx_codes[0].clone(), idx_scales[0].clone()
    cache[2].copy_(cache[0])
    torch.testing.assert_close(idx_codes[2], expected_codes)
    torch.testing.assert_close(idx_scales[2], expected_scales)
    assert (raw[:, 0] == 42).all()

    # Verify halfway and near-halfway tie-to-even parity for KV and indexer stores.
    k_ties = torch.zeros((2, 1, 128), dtype=torch.bfloat16)
    k_ties[0, 0, :6] = torch.tensor([127.0, -127.0, 0.5, 1.5, 2.5, 3.5], dtype=torch.bfloat16)
    k_ties[1, 0, :6] = torch.tensor([254.0, 1.0, 3.0, 5.0, 0.9961, 1.0078], dtype=torch.bfloat16)
    v_ties = torch.zeros_like(k_ties)
    v_ties[0, 0, :4] = torch.tensor([0.5, 1.5, 2.5, -3.5], dtype=torch.bfloat16)
    v_sc = torch.ones((1, 128), dtype=torch.float32)
    kc_page = torch.zeros((1, 128, 1, 128), dtype=torch.int8)
    vc_page = torch.zeros_like(kc_page)
    ks_page = torch.zeros((1, 1, 128, 1), dtype=torch.float32)
    store_qsa_c8_kv_rows(kc_page, vc_page, ks_page, torch.tensor([0, 1]), k_ties, v_ties, v_sc)
    ref_kc, ref_ks = quantize_qsa_rows(k_ties)
    torch.testing.assert_close(kc_page[0, :2], ref_kc, rtol=0, atol=0)
    torch.testing.assert_close(ks_page[0, :, :2, 0], ref_ks.T)
    torch.testing.assert_close(vc_page[0, :2], quantize_qsa_values(v_ties, v_sc), rtol=0, atol=0)

    idx_page = torch.zeros((1, 32, 1, 132), dtype=torch.int8)
    store_qsa_c8_rows(idx_page, torch.tensor([0, 1]), k_ties)
    stored_idx_codes, stored_idx_scales = qsa_int8_c8_indexer_cache_views(idx_page)
    torch.testing.assert_close(stored_idx_codes[0, :2], ref_kc, rtol=0, atol=0)
    torch.testing.assert_close(stored_idx_scales[0, :2, 0], ref_ks[:, 0].half())


def test_int8_c8_spec_and_hybrid_block_alignment(monkeypatch):
    spec = QSAInt8C8Spec(block_size=256, num_kv_heads=2, head_size=128, head_size_v=128, dtype=torch.int8)
    assert spec.page_size_bytes == 2 * 256 * 2 * 132
    assert isinstance(_merge_legacy_layouts([spec, replace(spec)]), QSAInt8C8Spec)
    assert qsa.AscendQSABackend.customize_spec(spec) == spec

    mla_probe = MLAAttentionSpec(block_size=1, num_kv_heads=1, head_size=132, dtype=torch.int8, tokens_per_state=4)
    assert qsa.QSAIndexerBackend.customize_spec(mla_probe) is mla_probe

    gdn_spec = MambaSpec(shapes=((31488,), (24, 128, 128)), dtypes=(torch.bfloat16, torch.bfloat16), block_size=143360)
    model_class = SimpleNamespace(get_mamba_specs_from_config=lambda _cfg: [gdn_spec])
    monkeypatch.setattr(ModelRegistry, "resolve_model_cls", lambda *args, **kwargs: (model_class, "test"))

    def align_block(quant_desc, backend_cls):
        monkeypatch.setattr(
            NPUPlatform,
            "_find_non_ssm_backends",
            classmethod(lambda cls, _cfg: [backend_cls, qsa.AscendQSABackend]),
        )
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                use_mla=False,
                hf_text_config=SimpleNamespace(indexer_compress_ratio=4),
                architecture="Qwen4ExpForConditionalGeneration",
                dtype=torch.bfloat16,
                max_model_len=143360,
                get_num_kv_heads=lambda _p: 1,
                get_head_size=lambda: 256,
                get_mamba_chunk_size=lambda: 64,
            ),
            cache_config=SimpleNamespace(
                cache_dtype="auto",
                block_size=128,
                mamba_cache_mode="none",
                enable_prefix_caching=False,
                mamba_block_size=None,
                user_specified_mamba_block_size=False,
                mamba_page_size_padded=None,
                kv_cache_dtype_skip_layers=[],
            ),
            quant_config=SimpleNamespace(quant_description=quant_desc) if quant_desc else None,
            speculative_config=None,
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            compilation_config=SimpleNamespace(static_forward_context={}),
        )
        NPUPlatform._align_hybrid_block_size(cfg, backend_cls)
        return cfg.cache_config

    c8_desc = {f"model.layers.{i}.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL" for i in range(3, 48, 4)}
    for indexer_backend in (qsa.QSAIndexerBackend, qsa.AscendQSACompressedKeyBackend):
        bf16_cache = align_block(None, indexer_backend)
        assert (bf16_cache.block_size, bf16_cache.mamba_page_size_padded) == (896, 896 * 1024)
        c8_cache = align_block(c8_desc, indexer_backend)
        assert (c8_cache.block_size, c8_cache.mamba_page_size_padded) == (1664, 1664 * 520)


def test_modelslim_static_v_mapper_sharding_and_validation():
    config = AscendModelSlimConfig(
        {
            "fa_quant_type": "FAKQuant",
            "model.language_model.layers.3.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            "model.language_model.layers.3.self_attn.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    assert not config.enable_fa_quant
    config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"model.language_model.": "layers_root."}))
    assert not config.enable_fa_quant
    assert uses_qsa_int8_c8_quantization(config, "layers_root.layers.3.self_attn")
    assert uses_qsa_int8_c8_quantization(config, "layers_root.layers.3.self_attn.indexer", indexer=True)
    name = "layers_root.layers.3.self_attn.fa_v.scale"
    assert config.get_cache_scale_mapper().map_name(name) == name

    model = torch.nn.Module()
    model.quant_config = config
    model.add_module("self_attn", torch.nn.Module())
    model.self_attn.add_module("fa_v", QSAStaticInt8VParameters(2, 4, 4, 3))
    values = torch.arange(1, 9, dtype=torch.float32).reshape(-1, 1)
    loaded = AutoWeightsLoader(model).load_weights(
        [
            ("self_attn.fa_v.scale", values),
            ("self_attn.fa_v.offset", torch.zeros_like(values, dtype=torch.int8)),
        ]
    )
    assert loaded == {"self_attn.fa_v.scale", "self_attn.fa_v.offset"}
    model.self_attn.fa_v.process_weights_after_loading()
    torch.testing.assert_close(model.self_attn.fa_v.scale, torch.tensor([[5.0, 6.0, 7.0, 8.0]]))

    bad_module = QSAStaticInt8VParameters(1, 4, 1, 0)
    with pytest.raises(ValueError, match="Missing"):
        bad_module.process_weights_after_loading()
    with pytest.raises(ValueError, match="finite and positive"):
        bad_module.load_scale(bad_module.scale, torch.zeros((4, 1)))
    with pytest.raises(ValueError, match="zero offset"):
        bad_module.load_offset(bad_module.offset, torch.ones(4, 1, dtype=torch.int8))


def test_c8_triton_kernels_keep_inner_unit_strides_specialized():
    import ast
    from pathlib import Path

    triton_dir = Path(__file__).resolve().parents[4] / "vllm_ascend" / "ops" / "triton" / "qwen4_exp"
    expected = {
        ("c8.py", "_store_c8_kv_rows"): ({"num_rows", "capacity"}, {"k_dim_stride", "v_dim_stride"}),
        ("c8.py", "_store_c8_rows"): ({"num_rows", "capacity"}, {"dim_stride"}),
        ("union_cache.py", "_scatter_current"): ({"num_rows", "max_dest"}, {"kc", "vc"}),
    }
    for (filename, func_name), (required_dynamic, forbidden_unit_strides) in expected.items():
        tree = ast.parse((triton_dir / filename).read_text(encoding="utf-8"))
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == func_name)
        jit_call = next(dec for dec in fn.decorator_list if isinstance(dec, ast.Call))
        dns = set(next(ast.literal_eval(kw.value) for kw in jit_call.keywords if kw.arg == "do_not_specialize"))
        assert required_dynamic <= dns
        assert dns.isdisjoint(forbidden_unit_strides)

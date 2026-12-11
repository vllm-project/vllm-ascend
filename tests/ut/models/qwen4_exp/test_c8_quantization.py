# SPDX-License-Identifier: Apache-2.0
import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper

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
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig


def test_int8_c8_metadata_and_quantization():
    config = SimpleNamespace(
        quant_description={
            "model.layers.11.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            "model.layers.11.self_attn.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    assert uses_qsa_int8_c8_quantization(config, "model.layers.11.self_attn")
    assert uses_qsa_int8_c8_quantization(config, "model.layers.11.self_attn.indexer", indexer=True)
    assert not uses_qsa_int8_c8_quantization(config, "model.mtp.layers.11.self_attn")
    with pytest.raises(ValueError, match="model.layers.11.self_attn"):
        uses_qsa_int8_c8_quantization(
            SimpleNamespace(quant_description={"model.layers.11.self_attn.quant_type": "INT8_DYNAMIC"}),
            "model.layers.11.self_attn",
        )

    rows = torch.tensor(
        [[[127.0, -127.0, 0.5, 1.5], [254.0, -254.0, -1.0, -3.0]], [[0.0, 0.0, 0.0, 0.0], [1e-9, 0.0, 0.0, 0.0]]],
        dtype=torch.bfloat16,
    )
    codes, scales = quantize_qsa_rows(rows)
    assert codes[0].tolist() == [[127, -127, 0, 2], [127, -127, 0, -2]] and not codes[1].any()
    torch.testing.assert_close(scales[1], torch.full((2,), INT8_C8_SCALE_MIN))

    v_rows = torch.tensor([[[0.5, 3.0, -512.0, 512.0]], [[1.5, -3.0, 0.0, 0.0]]])
    v_scale = torch.tensor([[1.0, 2.0, 2.0, 2.0]])
    assert quantize_qsa_values(v_rows, v_scale).tolist() == [[[0, 2, -128, 127]], [[2, -2, 0, 0]]]

    raw = torch.full((2, 2, 8, 1, 132), 42, dtype=torch.int8)
    idx_codes, idx_scales = qsa_int8_c8_indexer_cache_views(raw[:, 1])
    idx_codes.zero_()
    idx_scales.fill_(1.5)
    assert (raw[:, 0] == 42).all() and idx_scales[0, 0, 0].item() == 1.5

    kc_page = torch.zeros((1, 128, 1, 4), dtype=torch.int8)
    ks_page = torch.zeros((1, 1, 128, 1), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="requires NPU and Triton"):
        store_qsa_c8_kv_rows(kc_page, kc_page, ks_page, torch.tensor([0]), rows[:1, :1], v_rows[:1].bfloat16(), v_scale)
    with pytest.raises(RuntimeError, match="requires NPU and Triton"):
        store_qsa_c8_rows(
            torch.zeros((1, 32, 1, 132), dtype=torch.int8), torch.tensor([0]), rows[:1, :1].repeat(1, 1, 32)
        )


def test_int8_c8_spec_and_static_v_loader():
    spec = QSAInt8C8Spec(block_size=256, num_kv_heads=2, head_size=128, head_size_v=128, dtype=torch.int8)
    assert spec.page_size_bytes == 2 * 256 * 2 * 132
    assert isinstance(_merge_legacy_layouts([spec, replace(spec)]), QSAInt8C8Spec)
    assert qsa.AscendQSABackend.customize_spec(spec) == spec

    config = AscendModelSlimConfig(
        {
            "fa_quant_type": "FAKQuant",
            "model.language_model.layers.3.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            "model.language_model.layers.3.self_attn.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"model.language_model.": "root."}))
    assert not config.enable_fa_quant and uses_qsa_int8_c8_quantization(config, "root.layers.3.self_attn")

    model = torch.nn.Module()
    model.quant_config = config
    model.add_module("fa_v", QSAStaticInt8VParameters(2, 4, 4, 3))
    values = torch.arange(1, 9, dtype=torch.float32).reshape(-1, 1)
    AutoWeightsLoader(model).load_weights(
        [("fa_v.scale", values), ("fa_v.offset", torch.zeros_like(values, dtype=torch.int8))]
    )
    model.fa_v.process_weights_after_loading()
    torch.testing.assert_close(model.fa_v.scale, torch.tensor([[5.0, 6.0, 7.0, 8.0]]))

    bad = QSAStaticInt8VParameters(1, 4, 1, 0)
    with pytest.raises(ValueError, match="finite and positive"):
        bad.load_scale(bad.scale, torch.zeros((4, 1)))


def test_c8_triton_kernels_keep_inner_unit_strides_specialized():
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
        assert required_dynamic <= dns and dns.isdisjoint(forbidden_unit_strides)

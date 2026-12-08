# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

from tests.ut.models.test_qwen4_exp_cache_config import _groups
from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.models.qwen4_exp.cache_config import (
    build_qwen4_kv_cache_layout,
    make_qsa_c8_kernel_page_cache,
)
from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_MIN as C8_SCALE_MIN,
    QSAC8Spec,
    QSAStaticInt8VParameters as QSAStaticVParameters,
    qsa_int8_c8_indexer_cache_views as qsa_c8_indexer_cache_views,
    quantize_qsa_rows,
    quantize_qsa_values,
    uses_qsa_int8_c8_quantization as uses_qsa_c8_quantization,
)
from vllm_ascend.ops.triton.qwen4_exp.c8 import quantize_qsa_query, store_qsa_c8_rows


def test_exact_owner_metadata_and_draft_isolation():
    config = SimpleNamespace(
        quant_description={
            "fa_quant_type": "INT8",
            "kv_cache_type": "C8",
            "model.layers.11.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            "model.layers.11.self_attn.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    assert uses_qsa_c8_quantization(config, "model.layers.11.self_attn")
    assert uses_qsa_c8_quantization(config, "model.layers.11.self_attn.indexer", indexer=True)
    for prefix in ("model.layers.1.self_attn", "model.mtp.layers.11.self_attn", "model.layers.11.self_attn.attn"):
        assert not uses_qsa_c8_quantization(config, prefix)
    assert not uses_qsa_c8_quantization(None, "model.layers.11.self_attn")


@pytest.mark.parametrize("mode", ["INT8_DYNAMIC", "INT8", "QK_INT8_DYNAMIC", "INT4_DYNAMIC", "", None])
def test_unsupported_metadata_fails_at_owner(mode):
    with pytest.raises(ValueError, match="model.layers.11.self_attn"):
        uses_qsa_c8_quantization(
            SimpleNamespace(quant_description={"model.layers.11.self_attn.quant_type": mode}),
            "model.layers.11.self_attn",
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_dynamic_rounding_zero_rows_and_per_head_scales(dtype):
    rows = torch.tensor(
        [[[127.0, -127.0, 0.5, 1.5], [254.0, -254.0, -1.0, -3.0]], [[0.0, 0.0, 0.0, 0.0], [1e-9, 0.0, 0.0, 0.0]]],
        dtype=dtype,
    )
    codes, scales = quantize_qsa_rows(rows)
    assert codes.tolist()[0] == [[127, -127, 0, 2], [127, -127, 0, -2]]
    torch.testing.assert_close(scales[0], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(scales[1], torch.full((2,), C8_SCALE_MIN))
    assert not codes[1].any()
    restored = codes.float() * scales.unsqueeze(-1)
    assert ((restored - rows.float()).abs() <= scales.unsqueeze(-1) * 0.5001).all()
    empty, empty_scale = quantize_qsa_rows(torch.empty(0, 2, 128, dtype=dtype))
    assert empty.shape == (0, 2, 128) and empty_scale.shape == (0, 2)


def test_indexer_strided_codes_and_scales_roundtrip_and_page_copy():
    raw = torch.full((5, 2, 8, 1, 132), 42, dtype=torch.int8)
    cache = raw[:, 1]
    codes, scales = qsa_c8_indexer_cache_views(cache)
    codes.copy_(torch.arange(5 * 8 * 128).view_as(codes).to(torch.int8))
    scales.copy_(torch.arange(40).view_as(scales) * 0.125)
    assert codes.stride()[1:] == (128, 128, 1)
    assert scales.stride()[1:] == (1, 1)
    assert scales.dtype == torch.float16
    expected_codes, expected_scales = codes[0].clone(), scales[0].clone()
    cache[4].copy_(cache[0])
    torch.testing.assert_close(codes[4], expected_codes)
    torch.testing.assert_close(scales[4], expected_scales)
    assert (raw[:, 0] == 42).all()


def test_c8_spec_counts_scales_and_preserves_logical_dim_through_merge():
    spec = QSAC8Spec(
        block_size=256, num_kv_heads=2, head_size=128, dtype=torch.int8, num_head_slots=2, state_content_bytes=264
    )
    assert spec.page_size_bytes == 2 * 256 * 2 * 132
    assert spec.head_size == 128
    merged = QSAC8Spec.merge([spec, replace(spec)])
    assert isinstance(merged, QSAC8Spec)
    assert qsa.AscendQSABackend.customize_spec(spec) == spec


def test_mixed_c8_bf16_layout_has_bounded_padding_and_disjoint_views():
    groups = _groups()
    main = groups[0]
    bf16_draft = main.kv_cache_spec
    # Keep the same logical geometry as the draft, but charge C8 scales.
    c8 = QSAC8Spec(
        block_size=256, num_kv_heads=1, head_size=64, dtype=torch.int8, num_head_slots=2, state_content_bytes=68
    )
    main.kv_cache_spec = UniformTypeKVCacheSpecs(
        block_size=256,
        kv_cache_specs={name: c8 if i < 2 else bf16_draft for i, name in enumerate(main.layer_names)},
    )
    layout = build_qwen4_kv_cache_layout(groups, 3)
    assert layout is not None
    region = layout.region("r0")
    # Skipped BF16 draft gets its own private bank instead of bloating every C8 target slot.
    assert region.block_stride == 34816
    assert main.layer_names[2] in layout.private_qsa_regions
    assert layout.private_qsa_regions[main.layer_names[2]].page_size_bytes == 65536
    backing = torch.full((layout.backing_size,), 37, dtype=torch.int8)
    k, v, scales = make_qsa_c8_kernel_page_cache(
        backing,
        spec=c8,
        num_blocks=3,
        storage_offset=region.offset,
        block_stride=region.block_stride,
    )
    assert k.shape == v.shape == (6, 128, 1, 64)
    assert k.stride(0) == region.block_stride // 2
    assert scales.shape == (6, 1, 128) and scales[0].is_contiguous() and not scales.is_contiguous()
    assert scales.stride(0) == region.block_stride // 2 // 4
    k.fill_(3)
    scales.fill_(0.5)
    assert (v == 37).all()
    # Both subpages of one manager block retain the exact virtual page IDs.
    assert k[2].data_ptr() - k[0].data_ptr() == region.block_stride
    assert scales[-1, 0, -1] == 0.5


def test_c8_hybrid_block_alignment_unlocks_full_d_side_capacity(monkeypatch):
    from vllm.model_executor.models import ModelRegistry
    from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        KVCacheGroupSpec,
        MambaSpec,
        MLAAttentionSpec,
    )

    from vllm_ascend.models.qwen4_exp.cache_config import get_qwen4_exp_kv_cache_config
    from vllm_ascend.platform import NPUPlatform

    # Exact A3 D-side TP=2 BF16 GDN state: 62,976 B conv + 786,432 B SSM = 849,408 B.
    gdn_spec = MambaSpec(
        shapes=((31488,), (24, 128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        block_size=143360,
    )
    model_class = SimpleNamespace(get_mamba_specs_from_config=lambda _cfg: [gdn_spec])
    monkeypatch.setattr(ModelRegistry, "resolve_model_cls", lambda *args, **kwargs: (model_class, "test"))
    monkeypatch.setattr(
        NPUPlatform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, _cfg: [qsa.AscendQSABackend]),
    )

    def align_block(quant_desc):
        cache = SimpleNamespace(
            cache_dtype="auto",
            block_size=128,
            mamba_cache_mode="none",
            enable_prefix_caching=False,
            mamba_block_size=None,
            user_specified_mamba_block_size=False,
            mamba_page_size_padded=None,
            kv_cache_dtype_skip_layers=[],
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
            cache_config=cache,
            quant_config=SimpleNamespace(quant_description=quant_desc) if quant_desc else None,
            speculative_config=None,
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            compilation_config=SimpleNamespace(static_forward_context={}),
        )
        NPUPlatform._align_hybrid_block_size(cfg, qsa.AscendQSABackend)
        return cfg

    w4a8_cfg = align_block(None)
    assert w4a8_cfg.cache_config.block_size == 896
    assert w4a8_cfg.cache_config.mamba_page_size_padded == 896 * 1024

    c8_cfg = align_block(
        {
            f"model.layers.{i}.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL"
            for i in range(3, 48, 4)
        }
    )
    assert c8_cfg.cache_config.block_size == 1664
    assert c8_cfg.cache_config.mamba_page_size_padded == 1664 * 520

    def plan_d_pool(block_size: int, c8: bool, available: int):
        qsa_names = [f"model.layers.{i}.self_attn.attn" for i in range(3, 48, 4)] + ["mtp.layers.0.self_attn.attn"]
        comp_names = [n.replace(".attn", ".indexer.compressed_key_cache") for n in qsa_names]
        raw_names = [n.replace(".attn", ".indexer.raw_key_cache") for n in qsa_names]
        main_spec = (
            QSAC8Spec(block_size=block_size, num_kv_heads=1, head_size=256, head_size_v=256, dtype=torch.int8)
            if c8
            else FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.bfloat16,
                num_head_slots=2,
                state_content_bytes=512,
            )
        )
        comp_spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=132 if c8 else 128,
            dtype=torch.int8 if c8 else torch.bfloat16,
            tokens_per_state=4,
        )
        raw_spec = CircularBufferSpec(block_size=8, num_kv_heads=1, head_size=128, head_size_v=0, dtype=torch.bfloat16)
        ple_spec = MambaSpec(shapes=((124128,),), dtypes=(torch.bfloat16,), block_size=143360)
        specs0 = {n: main_spec for n in qsa_names} | {n: comp_spec for n in comp_names}
        groups = [
            KVCacheGroupSpec(list(specs0), UniformTypeKVCacheSpecs.from_specs(specs0)),
            KVCacheGroupSpec(raw_names, UniformTypeKVCacheSpecs.from_specs(dict.fromkeys(raw_names, raw_spec))),
            *(
                KVCacheGroupSpec([f"model.layers.{i}.gdn" for i in range(s, s + 12)], gdn_spec)
                for s in (0, 12, 24)
            ),
            KVCacheGroupSpec(["model.ple"], ple_spec),
        ]
        vcfg = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=143360),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=None,
                prefix_cache_retention_interval=None,
                mamba_cache_mode="none",
                enable_prefix_caching=False,
            ),
        )
        kv_cfg = get_qwen4_exp_kv_cache_config(vcfg, groups, available)
        assert kv_cfg is not None
        # Add 13 speculative/MTP state blocks matching live 17-state-block budget on D.
        extra_state = [KVCacheGroupSpec([f"mtp.state.{i}"], ple_spec) for i in range(12)]
        sched_cfg = replace(kv_cfg, kv_cache_groups=[*kv_cfg.kv_cache_groups, *extra_state])
        return kv_cfg.num_blocks, get_max_concurrency_for_kv_cache_config(vcfg, sched_cfg)

    w4a8_blocks, w4a8_conc = plan_d_pool(896, False, 36966265920)
    c8_896_blocks, c8_896_conc = plan_d_pool(896, True, 35713185536)
    c8_1664_blocks, c8_1664_conc = plan_d_pool(1664, True, 35713185536)
    c8_1792_blocks, c8_1792_conc = plan_d_pool(1792, True, 35713185536)
    assert (w4a8_blocks, round(w4a8_conc, 2)) == (2855, 16.13)
    assert (c8_896_blocks, round(c8_896_conc, 2)) == (3052, 17.24)
    assert (c8_1664_blocks, round(c8_1664_conc, 2)) == (2918, 28.06)
    assert (c8_1792_blocks, round(c8_1792_conc, 2)) == (2714, 27.98)




def test_modelslim_mapper_preserves_dynamic_owner_keys():
    from vllm.model_executor.models.utils import WeightsMapper

    from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

    config = AscendModelSlimConfig(
        {
            "model.language_model.layers.11.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
            "model.language_model.layers.11.self_attn.indexer.quant_type": "QK_INT8_DYNAMIC",
        }
    )
    config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"model.language_model.": "language_model.model."}))
    assert uses_qsa_c8_quantization(config, "language_model.model.layers.11.self_attn")
    assert uses_qsa_c8_quantization(config, "language_model.model.layers.11.self_attn.indexer", indexer=True)
    assert not uses_qsa_c8_quantization(config, "mtp.layers.48.self_attn")




@pytest.mark.parametrize("total_heads,tp_size", [(8, 1), (8, 4), (2, 8), (1, 8)])
def test_static_v_tp_shards_and_replica_groups(total_heads, tp_size):
    values = torch.arange(1, total_heads * 4 + 1, dtype=torch.float32).reshape(-1, 1)
    for rank in range(tp_size):
        module = QSAStaticVParameters(total_heads, 4, tp_size, rank)
        module.scale.weight_loader(module.scale, values)
        module.offset.weight_loader(module.offset, torch.zeros_like(values, dtype=torch.int8))
        module.process_weights_after_loading()
        local = max(1, total_heads // tp_size)
        start = (rank // max(1, tp_size // total_heads)) * local
        expected = values.reshape(total_heads, 4)[start : start + local]
        torch.testing.assert_close(module.scale, expected)
        assert module.scale.is_contiguous()
        assert module.scale.dtype == torch.float32


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_static_v_rejects_invalid_or_missing_scales(bad):
    module = QSAStaticVParameters(1, 4, 1, 0)
    with pytest.raises(ValueError, match="Missing"):
        module.process_weights_after_loading()
    with pytest.raises(ValueError, match="finite and positive"):
        module.load_scale(module.scale, torch.full((4, 1), bad))
    with pytest.raises(ValueError, match="zero offset"):
        module.load_offset(module.offset, torch.ones(4, 1, dtype=torch.int8))
    with pytest.raises(ValueError, match="global KV"):
        module.load_scale(module.scale, torch.ones(3))
    with pytest.raises(ValueError, match="FP32"):
        module.load_scale(module.scale, torch.ones(4, dtype=torch.uint8))


def test_static_v_quantization_uses_channel_scales_and_saturates():
    rows = torch.tensor([[[0.5, 3.0, -512.0, 512.0]], [[1.5, -3.0, 0.0, 0.0]]])
    scale = torch.tensor([[1.0, 2.0, 2.0, 2.0]])
    assert quantize_qsa_values(rows, scale).tolist() == [[[0, 2, -128, 127]], [[2, -2, 0, 0]]]


def test_modelslim_static_v_mapper_and_actual_auto_loader():
    from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper

    from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

    config = AscendModelSlimConfig(
        {
            "fa_quant_type": "FAKQuant",
            "model.language_model.layers.3.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
        }
    )
    config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"model.language_model.": "layers_root."}))
    config.register_native_fa_parameters("layers_root.layers.3.self_attn")
    config.register_native_fa_parameters("self_attn")
    name = "layers_root.layers.3.self_attn.fa_v.scale"
    assert config.get_cache_scale_mapper().map_name(name) == name
    model = torch.nn.Module()
    model.quant_config = config
    model.add_module("self_attn", torch.nn.Module())
    model.self_attn.add_module("fa_v", QSAStaticVParameters(2, 4, 4, 3))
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

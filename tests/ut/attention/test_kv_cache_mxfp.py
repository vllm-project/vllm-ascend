# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from dataclasses import replace

import pytest
import torch
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

from vllm_ascend.attention.attention_c8_mxfp import (
    AscendC8MXFPAttentionBackend,
    is_mxfp_cache_spec,
    mxfp_cache_spec,
    mxfp_cache_views_for_spec,
    mxfp_packet_section_sizes,
    mxfp_packet_size_bytes,
    mxfp_paged_cache_views,
)
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace


def _spec(ratio=1, heads=1, v_dim=256, padding=0):
    spec = mxfp_cache_spec(
        FullAttentionSpec(
            block_size=512 * ratio,
            num_kv_heads=heads,
            head_size=256,
            head_size_v=v_dim,
            dtype=torch.float16,
        )
    )
    return replace(spec, page_size_padded=spec.page_size_bytes + padding * ratio)


@pytest.mark.parametrize("ratio", [1, 2, 8])
@pytest.mark.parametrize("heads", [1, 3])
@pytest.mark.parametrize("v_dim", [128, 256])
@pytest.mark.parametrize("padding", [0, 256])
def test_page_views_partition_payload_and_preserve_padding(ratio, heads, v_dim, padding):
    spec = _spec(ratio, heads, v_dim, padding)
    offset, num_pages, guard = 137, 2, 97
    backing = torch.full((offset + num_pages * spec.page_size_bytes + guard,), 93, dtype=torch.int8)
    raw = backing[offset:-guard]
    k, v, ks, vs = mxfp_cache_views_for_spec(raw, spec, 512)
    pitch = spec.page_size_bytes // ratio
    k_bytes, ks_bytes, v_bytes, vs_bytes = mxfp_packet_section_sizes(heads, 512, 256, v_dim)
    assert k.shape == (num_pages * ratio, heads, 8, 512, 32)
    assert ks.shape == (num_pages * ratio, heads, 32, 4, 16, 2)
    assert vs.shape == (num_pages * ratio, heads, v_dim // 16, 8, 16, 2)
    assert [t.storage_offset() for t in (k, ks, v, vs)] == [
        offset,
        offset + k_bytes,
        offset + k_bytes + ks_bytes,
        offset + k_bytes + ks_bytes + v_bytes,
    ]
    for marker, view in enumerate((k, ks, v, vs), start=1):
        assert view.stride(0) == pitch
        assert view[0].is_contiguous()
        view.view(torch.uint8).fill_(marker)
    pages = raw.view(num_pages * ratio, pitch)
    start = 0
    for marker, size in enumerate((k_bytes, ks_bytes, v_bytes, vs_bytes), start=1):
        assert (pages[:, start : start + size] == marker).all()
        start += size
    assert (pages[:, start:] == 93).all()
    assert (backing[:offset] == 93).all()
    assert (backing[-guard:] == 93).all()


def test_spec_keeps_real_head_dimensions_and_metadata():
    original = FullAttentionSpec(
        block_size=512, num_kv_heads=1, head_size=256, head_size_v=128, dtype=torch.float16, non_causal=True
    )
    spec = mxfp_cache_spec(original)
    assert type(spec) is FullAttentionSpec
    assert (spec.head_size, spec.head_size_v) == (256, 128)
    assert spec.non_causal is True
    assert spec.state_content_bytes == 396
    assert spec.page_size_bytes == 512 * 396
    assert original.state_content_bytes is None


def test_d256_page_budget_includes_both_scales_once():
    assert mxfp_packet_size_bytes(1, 512, 256, 256) == 270336
    assert _spec().page_size_bytes == 270336


@pytest.mark.parametrize("ratio", [1, 2, 8])
def test_cyclic_copy_moves_all_four_payloads_with_nonzero_offset(ratio):
    spec = _spec(ratio, padding=256)
    offset, guard = 128, 256
    backing = torch.full((offset + 3 * spec.page_size_bytes + guard,), 91, dtype=torch.int8)
    raw = backing[offset:-guard]
    views = mxfp_cache_views_for_spec(raw, spec, 512)
    pitch = spec.page_size_bytes // ratio
    for section, view in enumerate(views):
        for block in range(3 * ratio):
            view[block].view(torch.uint8).fill_(section * 17 + block + 1)
    before = [t.view(torch.uint8).clone().unflatten(0, (3, ratio)) for t in views]
    copies = [KVCacheBlockCopy(src_block_id=0, dst_block_id=2), KVCacheBlockCopy(src_block_id=2, dst_block_id=0)]
    # Duplicated entries catch repeated copies of an aliased region in a cycle.
    copy_kv_cache_blocks_inplace([views, views], 3, copies)
    for view, snapshot in zip(views, before):
        pages = view.view(torch.uint8).unflatten(0, (3, ratio))
        assert torch.equal(pages[0], snapshot[2])
        assert torch.equal(pages[2], snapshot[0])
        assert torch.equal(pages[1], snapshot[1])
    payload = mxfp_packet_size_bytes(1, 512, 256, 256)
    assert (raw.view(3 * ratio, pitch)[:, payload:] == 91).all()
    assert (backing[:offset] == 91).all() and (backing[-guard:] == 91).all()


@pytest.mark.parametrize("case", ["raw_short", "pitch_short", "raw_stride", "bad_v_dim", "bad_k_dim"])
def test_invalid_views_fail_before_as_strided(case):
    raw = torch.zeros(2 * 270336, dtype=torch.int8)
    kwargs = dict(num_kernel_blocks=2, num_kv_heads=1, k_dim=256, v_dim=256, block_size=512)
    if case == "raw_short":
        raw = raw[:-1]
    elif case == "pitch_short":
        kwargs["page_stride_bytes"] = 270335
    elif case == "raw_stride":
        raw = raw[::2]
    elif case == "bad_v_dim":
        kwargs["v_dim"] = 129
    else:
        kwargs["k_dim"] = 255
    with pytest.raises(ValueError):
        mxfp_paged_cache_views(raw, **kwargs)


def test_invalid_scheduler_geometry_is_rejected():
    with pytest.raises(ValueError, match="whole number"):
        mxfp_cache_views_for_spec(torch.empty(1, dtype=torch.int8), _spec(), 1024)
    with pytest.raises(ValueError, match="whole pages"):
        mxfp_cache_views_for_spec(torch.empty(1, dtype=torch.int8), _spec(), 512)
    with pytest.raises(ValueError, match="smaller"):
        mxfp_cache_spec(replace(_spec(), page_size_padded=1))


@pytest.mark.parametrize("block_size", [1, 512])
def test_mxfp_backend_customize_spec_supports_real_and_per_token_probe(block_size):
    original = FullAttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=64, head_size_v=128, dtype=torch.float8_e4m3fn
    )
    customized = AscendC8MXFPAttentionBackend.customize_spec(original)
    expected_state_bytes = 64 + 128 + (64 + 128) // 32
    assert is_mxfp_cache_spec(customized)
    assert customized.dtype == torch.float8_e4m3fn
    assert customized.state_content_bytes == expected_state_bytes
    assert customized.page_size_bytes == 2 * block_size * expected_state_bytes

    bf16_skip = replace(original, dtype=torch.bfloat16)
    assert AscendC8MXFPAttentionBackend.customize_spec(bf16_skip) is bf16_skip
    assert not is_mxfp_cache_spec(bf16_skip)
    assert not is_mxfp_cache_spec(original)

    swa = SlidingWindowSpec(block_size=512, num_kv_heads=2, head_size=64, dtype=torch.bfloat16, sliding_window=128)
    assert AscendC8MXFPAttentionBackend.customize_spec(swa) is swa
    assert not is_mxfp_cache_spec(swa)

    from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs

    assert is_mxfp_cache_spec(
        UniformTypeKVCacheSpecs(
            block_size=block_size,
            kv_cache_specs={"mxfp": customized, "bf16": bf16_skip},
        )
    )
    assert not is_mxfp_cache_spec(
        UniformTypeKVCacheSpecs(
            block_size=block_size,
            kv_cache_specs={"bf16": bf16_skip},
        )
    )


def test_modelslim_skips_mxfp_quant_for_kv_cache_dtype_skip_layers(monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.layers.attention import Attention

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl
    from vllm_ascend.quantization.configs import modelslim_config as modelslim_config_mod
    from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3")),
        cache_config=SimpleNamespace(cache_dtype="mxfp8"),
    )
    monkeypatch.setattr(modelslim_config_mod, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(modelslim_config_mod, "get_current_vllm_config_or_none", lambda: vllm_config)

    config = AscendModelSlimConfig({"kv_cache_type": modelslim_config_mod._MXFP_C8_KV_CACHE_TYPE})
    config.is_fa_quant_layer = lambda _p: False
    config.is_indexer_quant_layer = lambda _p: False
    config.is_c8_quant_layer = lambda _p: False
    config.is_hif8_quant_layer = lambda _p: False

    def _make_attention(kv_cache_dtype: str, torch_dtype: torch.dtype) -> Attention:
        layer = Attention.__new__(Attention)
        torch.nn.Module.__init__(layer)
        layer.kv_cache_dtype = kv_cache_dtype
        layer.kv_cache_torch_dtype = torch_dtype
        layer.attn_backend = AscendAttentionBackend
        layer.impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
        layer.num_kv_heads = 2
        layer.head_size = 64
        layer.head_size_v = 64
        return layer

    skip_layer = _make_attention("auto", torch.bfloat16)
    assert config.get_quant_method(skip_layer, prefix="model.layers.3.self_attn.attn") is None
    assert skip_layer.kv_cache_torch_dtype == torch.bfloat16
    assert skip_layer.attn_backend is AscendAttentionBackend

    mxfp_layer = _make_attention("mxfp8", torch.float8_e4m3fn)
    method = config.get_quant_method(mxfp_layer, prefix="model.layers.0.self_attn.attn")
    assert method is not None
    method.create_weights(mxfp_layer)
    assert mxfp_layer.kv_cache_torch_dtype == torch.float8_e4m3fn
    assert mxfp_layer.attn_backend is AscendC8MXFPAttentionBackend
    assert mxfp_layer.impl.__class__.__name__ == "AscendC8MXFPAttentionBackendImpl"


@pytest.mark.parametrize("skip_layer", ["0", "1"])
def test_platform_heterogeneous_alignment_preserves_bf16_skip_page_size(skip_layer):
    from types import SimpleNamespace

    from vllm.config import CacheConfig
    from vllm.model_executor.layers.attention import Attention

    import vllm_ascend.core.kv_cache_dtype_handlers  # noqa: F401
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
    from vllm_ascend.platform import NPUPlatform

    def _make_discovered_layer(backend_cls):
        layer = Attention.__new__(Attention)
        torch.nn.Module.__init__(layer)
        layer.attn_backend = backend_cls
        return layer

    # Exercise real _find_non_ssm_backends discovery in both layer orders:
    # skipping layer 0 places AscendAttentionBackend first in backend_classes.
    static_forward_context = {
        f"model.layers.{idx}.self_attn.attn": _make_discovered_layer(
            AscendAttentionBackend if str(idx) == skip_layer else AscendC8MXFPAttentionBackend
        )
        for idx in range(2)
    }

    cache_config = CacheConfig(block_size=512, cache_dtype="mxfp8", kv_cache_dtype_skip_layers=[skip_layer])
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        compilation_config=SimpleNamespace(static_forward_context=static_forward_context),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=False,
            is_hybrid=False,
            architecture="Qwen3ForCausalLM",
            hf_config=SimpleNamespace(model_type="qwen3"),
            hf_text_config=SimpleNamespace(model_type="qwen3"),
            max_model_len=32768,
            get_num_kv_heads=lambda _pc: 2,
            get_head_size=lambda: 256,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=None,
    )

    NPUPlatform.update_block_size_for_backend(vllm_config)

    # Primary MXFP8 page is 1056 B/token (540672 B at block 512), while BF16 skip is
    # 2048 B/token (1048576 B at block 512); primary block bumps to 1024 and shared page
    # is 1024 * 1056 = 1081344 B.
    assert cache_config.block_size == 1024
    assert cache_config.skip_page_size_padded == mxfp_packet_size_bytes(2, 1024, 256, 256)


def test_platform_heterogeneous_alignment_still_rejects_unconverted_mxfp_layers():
    from types import SimpleNamespace

    from vllm.config import CacheConfig
    from vllm.model_executor.layers.attention import Attention

    import vllm_ascend.core.kv_cache_dtype_handlers  # noqa: F401
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
    from vllm_ascend.platform import NPUPlatform

    def _make_plain_layer():
        layer = Attention.__new__(Attention)
        torch.nn.Module.__init__(layer)
        layer.attn_backend = AscendAttentionBackend
        return layer

    cache_config = CacheConfig(block_size=512, cache_dtype="mxfp8", kv_cache_dtype_skip_layers=["0"])
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        compilation_config=SimpleNamespace(
            static_forward_context={
                "model.layers.0.self_attn.attn": _make_plain_layer(),
                "model.layers.1.self_attn.attn": _make_plain_layer(),
            }
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=False,
            is_hybrid=False,
            architecture="Qwen3ForCausalLM",
            hf_config=SimpleNamespace(model_type="qwen3"),
            hf_text_config=SimpleNamespace(model_type="qwen3"),
            max_model_len=32768,
            get_num_kv_heads=lambda _pc: 2,
            get_head_size=lambda: 256,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=None,
    )

    with pytest.raises(ValueError, match="requires AscendC8MXFPAttentionBackend"):
        NPUPlatform.update_block_size_for_backend(vllm_config)


def test_modelslim_cache_scale_loader_discards_skipped_layer_and_loads_mxfp_layer(monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.models.utils import AutoWeightsLoader

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl
    from vllm_ascend.quantization.configs import modelslim_config as modelslim_config_mod
    from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
    from vllm_ascend.quantization.methods.kv_cache import mxfp_c8 as mxfp_c8_mod

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3")),
        cache_config=SimpleNamespace(cache_dtype="mxfp8", kv_cache_dtype_skip_layers=["0"]),
    )
    monkeypatch.setattr(modelslim_config_mod, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(modelslim_config_mod, "get_current_vllm_config_or_none", lambda: vllm_config)
    monkeypatch.setattr(mxfp_c8_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mxfp_c8_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    config = AscendModelSlimConfig({"kv_cache_type": modelslim_config_mod._MXFP_C8_KV_CACHE_TYPE})
    config.is_fa_quant_layer = lambda _p: False
    config.is_indexer_quant_layer = lambda _p: False
    config.is_c8_quant_layer = lambda _p: False
    config.is_hif8_quant_layer = lambda _p: False

    def _make_attention(kv_cache_dtype: str, torch_dtype: torch.dtype) -> Attention:
        layer = Attention.__new__(Attention)
        torch.nn.Module.__init__(layer)
        layer.kv_cache_dtype = kv_cache_dtype
        layer.kv_cache_torch_dtype = torch_dtype
        layer.attn_backend = AscendAttentionBackend
        layer.impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
        layer.num_kv_heads = 2
        layer.head_size = 4
        layer.head_size_v = 4
        return layer

    class _SelfAttn(torch.nn.Module):
        def __init__(self, attn: Attention):
            super().__init__()
            self.attn = attn

    class _DecoderLayer(torch.nn.Module):
        def __init__(self, attn: Attention):
            super().__init__()
            self.self_attn = _SelfAttn(attn)

    class _InnerModel(torch.nn.Module):
        def __init__(self, layers: list[_DecoderLayer]):
            super().__init__()
            self.layers = torch.nn.ModuleList(layers)

    class _TwoLayerModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layer0_attn = _make_attention("auto", torch.bfloat16)
            layer1_attn = _make_attention("mxfp8", torch.float8_e4m3fn)
            assert config.get_quant_method(layer0_attn, prefix="model.layers.0.self_attn.attn") is None
            method1 = config.get_quant_method(layer1_attn, prefix="model.layers.1.self_attn.attn")
            assert method1 is not None
            method1.create_weights(layer1_attn)
            self.model = _InnerModel([_DecoderLayer(layer0_attn), _DecoderLayer(layer1_attn)])

        def load_weights(self, weights):
            params_dict = dict(self.named_parameters())
            loaded = set()
            for name, loaded_weight in weights:
                if name not in params_dict:
                    raise ValueError(f"Unexpected parameter {name}")
                param = params_dict[name]
                param.weight_loader(param, loaded_weight)
                loaded.add(name)
            return loaded

    model = _TwoLayerModel()
    skipped_scale = torch.full((8, 1), 120, dtype=torch.uint8)
    mxfp_scale = torch.arange(121, 129, dtype=torch.uint8).unsqueeze(-1)
    weights = [
        ("model.layers.0.self_attn.fa_v.scale", skipped_scale),
        ("model.layers.1.self_attn.fa_v.scale", mxfp_scale),
    ]

    loader = AutoWeightsLoader(model)
    loaded = loader.load_weights(weights, mapper=config.get_cache_scale_mapper())

    assert "model.layers.1.self_attn.attn.v_cache_scale" in loaded
    assert not hasattr(model.model.layers[0].self_attn.attn, "v_cache_scale")
    assert torch.equal(model.model.layers[1].self_attn.attn.v_cache_scale, mxfp_scale.squeeze(-1))


@pytest.mark.parametrize("mamba_bytes", [262144, 532480])
def test_platform_hybrid_alignment_uses_mxfp_customized_page_size(monkeypatch, mamba_bytes):
    from types import SimpleNamespace

    from vllm.config import CacheConfig
    from vllm.model_executor.models import ModelRegistry

    import vllm_ascend.core.kv_cache_dtype_handlers  # noqa: F401
    from vllm_ascend.platform import NPUPlatform

    class _FakeHybridModel:
        @staticmethod
        def get_mamba_state_shape_from_config(_cfg):
            return ((mamba_bytes // 2,),)

        @staticmethod
        def get_mamba_state_dtype_from_config(_cfg):
            return (torch.bfloat16,)

    from vllm_ascend.utils import vllm_version_is

    cache_config = CacheConfig(
        block_size=512,
        cache_dtype="mxfp8",
        **({"mamba_cache_mode": "none"} if vllm_version_is("0.34.0") else {}),
    )
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=False,
            is_hybrid=True,
            architecture="Qwen3_5ForCausalLM",
            hf_config=SimpleNamespace(model_type="qwen3_5"),
            hf_text_config=SimpleNamespace(model_type="qwen3_5"),
            max_model_len=32768,
            get_num_kv_heads=lambda _pc: 2,
            get_head_size=lambda: 256,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=None,
        speculative_config=None,
        use_flashinfer_replayssm=False,
    )
    monkeypatch.setattr(
        NPUPlatform, "_find_non_ssm_backends", classmethod(lambda cls, _cfg: [AscendC8MXFPAttentionBackend])
    )
    monkeypatch.setattr(ModelRegistry, "resolve_model_cls", lambda *_args, **_kwargs: (_FakeHybridModel, "FakeHybrid"))

    NPUPlatform.update_block_size_for_backend(vllm_config)

    expected_page = mxfp_packet_size_bytes(2, 512, 256, 256)
    assert cache_config.block_size == 512
    assert cache_config.mamba_page_size_padded == expected_page

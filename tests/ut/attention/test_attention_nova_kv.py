# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType

import vllm_ascend.core.kv_cache_dtype_handlers  # noqa: F401
from vllm_ascend.attention import attention_v1, nova_kv
from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec as AttentionSpec
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import NovaKVGQACacheSpec


def test_selector_uses_native_backend_lookup():
    selector = SimpleNamespace(kv_cache_dtype=NOVA_KV_CACHE_DTYPE, use_mla=False, use_sparse=False, use_pcp=False)
    with (
        patch("vllm_ascend.platform.get_ascend_config") as config,
        patch("vllm_ascend.platform.get_current_hardware_profile") as profile,
    ):
        config.return_value.rl_config.enabled = False
        profile.return_value.supports.return_value = False
        backend = NPUPlatform.get_attn_backend_cls("CUSTOM", selector)
        assert backend == "vllm_ascend.attention.attention_v1.AscendAttentionBackend"


@pytest.mark.parametrize("flag", ["use_mla", "use_sparse", "use_compress", "use_pcp"])
def test_selector_rejects_incompatible_layouts_before_lookup(flag):
    selector = SimpleNamespace(kv_cache_dtype=NOVA_KV_CACHE_DTYPE, **{flag: True})
    with pytest.raises(ValueError, match="dense decoder"):
        NPUPlatform.get_attn_backend_cls(None, selector)


def test_selector_uses_effective_layer_dtype(monkeypatch):
    selector = SimpleNamespace(kv_cache_dtype=NOVA_KV_CACHE_DTYPE, use_mla=False, use_sparse=False, use_pcp=False)
    monkeypatch.delitem(sys.modules, "vllm_ascend.ops.tilelang.nova_kv", raising=False)
    backend = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"
    with patch.object(NPUPlatform, "_select_attn_backend_cls", return_value=backend) as select:
        assert NPUPlatform.get_attn_backend_cls(None, selector) == backend
        assert "vllm_ascend.ops.tilelang.nova_kv" not in sys.modules
        with pytest.raises(ValueError, match="explicitly selected"):
            NPUPlatform.get_attn_backend_cls("FLASH_ATTN", selector)
        # Inheriting AscendAttentionBackend does not opt a different kernel into packed KV.
        select.return_value = "vllm_ascend.attention.fa_v1.AscendFlashAttentionBackend"
        with pytest.raises(ValueError, match="native Ascend GQA"):
            NPUPlatform.get_attn_backend_cls(None, selector)
        with (
            patch("vllm.utils.import_utils.resolve_obj_by_qualname", side_effect=ImportError("missing kernel")),
            pytest.raises(ImportError, match="missing kernel"),
        ):
            NPUPlatform.get_attn_backend_cls(None, selector)
        selector.kv_cache_dtype = "bfloat16"
        assert NPUPlatform.get_attn_backend_cls(None, selector) == select.return_value


@pytest.fixture
def layer_args(monkeypatch):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pcp_shard_decode_requests=False),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        quant_config=SimpleNamespace(enable_c8_quant=True),
        kv_transfer_config=None,
    )
    monkeypatch.setattr(attention_v1, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attention_v1, "needs_layer_aware_fia_graph_replay", lambda: False)
    return dict(
        num_heads=6,
        num_kv_heads=1,
        head_size=256,
        scale=1 / 16,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=NOVA_KV_CACHE_DTYPE,
        logits_soft_cap=None,
        attn_type=AttentionType.DECODER,
        kv_sharing_target_layer_name=None,
    )


def test_packed_layer_uses_registered_dtype_and_owns_cache_write(layer_args):
    impl = attention_v1.AscendAttentionBackendImpl(**layer_args)
    assert impl.kv_cache_dtype == torch.uint8
    assert not impl.enable_c8_quant
    with pytest.raises(NotImplementedError, match="inside forward"):
        impl.do_kv_cache_update(None, None, None, [], None)

    layer_args["kv_cache_dtype"] = "int8"
    c8 = attention_v1.AscendAttentionBackendImpl(**layer_args)
    assert c8.kv_cache_dtype == torch.int8
    assert c8.enable_c8_quant


@pytest.mark.parametrize(
    "override, error",
    [
        ({"attn_type": AttentionType.ENCODER_DECODER}, "full decoder"),
        ({"kv_sharing_target_layer_name": "other"}, "KV sharing"),
        ({"sliding_window": 128}, "sliding windows"),
        ({"alibi_slopes": [0.1] * 6}, "ALiBi"),
        ({"sinks": torch.zeros(6)}, "sinks"),
        ({"logits_soft_cap": 1.0}, "soft capping"),
        ({"head_size": 128}, "D256"),
        ({"num_heads": 7}, "1 to 6"),
    ],
)
def test_packed_layer_rejects_unsupported_attention(layer_args, override, error):
    with pytest.raises(ValueError, match=error):
        attention_v1.AscendAttentionBackendImpl(**(layer_args | override))


def test_cache_type_validation():
    with pytest.raises(ValueError, match="D256"):
        NovaKVGQACacheSpec.from_spec(
            AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, head_size_v=128, dtype=torch.uint8)
        )


def test_packed_cache_only_captures_single_token_decode():
    config = SimpleNamespace(speculative_config=None)
    base = AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    spec = NovaKVGQACacheSpec.from_spec(base)
    assert AscendAttentionMetadataBuilder.get_cudagraph_support(config, base) == AttentionCGSupport.ALWAYS
    assert (
        AscendAttentionMetadataBuilder.get_cudagraph_support(config, spec)
        == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )


def test_packed_spec_preserves_allocator_padding():
    dense = AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16, page_size_padded=262144)
    result = NovaKVGQACacheSpec.from_spec(dense)
    assert result.dtype == torch.uint8
    assert result.state_content_bytes == 134
    assert result.page_size_padded == 262144
    assert result.real_page_size_bytes == 128 * 2 * 134
    assert isinstance(result.copy_with_new_block_size(128), NovaKVGQACacheSpec)


def test_prepare_binds_only_full_attention_and_shares_decoder(tmp_path, monkeypatch):
    class Decoder:
        def __init__(self, tokens, capacity, *args, **kwargs):
            self.capacity = capacity
            self.bindings = []

        def register_warmup(self, views, sizes):
            self.bindings.append((views, sizes))

    def owner():
        impl = SimpleNamespace(_uses_nova_kv=True, num_kv_heads=1, num_queries_per_kv=6, scale=1 / 16)
        return SimpleNamespace(impl=impl, kv_cache_dtype=NOVA_KV_CACHE_DTYPE, kv_cache=object())

    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.nova_kv", SimpleNamespace(NovaKVDecode=Decoder))
    monkeypatch.setattr(nova_kv, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(nova_kv, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(nova_kv, "_bounds", lambda *args: None)
    model = SimpleNamespace(
        model=str(tmp_path),
        max_model_len=4096,
        get_total_num_kv_heads=lambda: 1,
        hf_text_config=SimpleNamespace(full_attention_interval=4, num_hidden_layers=8),
    )
    config = SimpleNamespace(
        model_config=model,
        scheduler_config=SimpleNamespace(max_num_seqs=3),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"), cudagraph_capture_sizes=[1, 4]
        ),
    )
    first, last = owner(), owner()
    layers = {"model.layers.0.linear_attn": object(), "model.layers.7.self_attn.attn": last}
    with pytest.raises(ValueError, match="coverage"):
        nova_kv.prepare_nova_kv(layers, config, torch.device("cpu"))
    layers["model.layers.3.self_attn.attn"] = first
    with patch.object(nova_kv.GQACodebooks, "load", side_effect=lambda path, *args, **kw: path) as load:
        nova_kv.prepare_nova_kv(layers, config, torch.device("cpu"))
        nova_kv.register_nova_kv(layers, (1, 4))
    a, b = first.impl.nova_gqa, last.impl.nova_gqa
    assert load.call_count == 2
    assert a.codec.books.endswith("layer_03.pt") and b.codec.books.endswith("layer_07.pt")
    assert a.decoder is b.decoder and a.decoder.capacity == 4
    assert a.decoder.bindings == [(last.kv_cache, (1, 4)), (first.kv_cache, (1, 4))]


def test_missing_decode_rows_fail_before_launch():
    owner = nova_kv.NovaKVAttention(None, None, 1, 1, 1 / 16)
    q = torch.randn(2, 1, 1, 256)
    rows = torch.ones(2, dtype=torch.int32)
    with pytest.raises(ValueError, match="one sequence length"):
        owner._decode(q, None, None, rows[:1], rows)
    with pytest.raises(ValueError, match="scale views"):
        owner.forward(q, q, q, (q, q), SimpleNamespace(causal=True), q, decode_only=True)


def test_decode_skips_fia_padding_rows(monkeypatch):
    def store(key, value, views, slots):
        assert len(key) == len(value) == len(slots) == 2

    def decode(self, query, views, table, seq_lens, slots):
        assert len(table) == len(query) == len(seq_lens) == len(slots) == 2
        return torch.ones_like(query)

    monkeypatch.setattr(nova_kv.NovaKVAttention, "_decode", decode)
    owner = nova_kv.NovaKVAttention(SimpleNamespace(store=store), None, 1, 1, 1 / 16)
    metadata = SimpleNamespace(
        causal=True,
        seq_lens_list=[3, 5, 1],
        seq_lens_gpu=torch.tensor([3, 5], dtype=torch.int32),
        slot_mapping=torch.tensor([2, 132, -1]),
        block_tables=torch.tensor([[0], [1], [0]]),
    )
    q = torch.randn(3, 1, 256)
    actual = owner.forward(q, q, q, (q, q, q), metadata, torch.empty_like(q), decode_only=True)
    torch.testing.assert_close(actual[:2], torch.ones_like(q[:2]))
    torch.testing.assert_close(actual[2], torch.zeros_like(q[2]))


def test_tiled_history_merges_mean_corrected_scores(monkeypatch):
    # Two historical tiles, plus one current segment with a different key mean.
    query = torch.ones(17, 1, 1, 256)
    tiles = []

    def read(views, table, start, stop):
        tiles.append((start, stop))
        return torch.ones(stop - start, 1, 256), None

    def fia(q, key, value, scale, mask=None):
        result = torch.zeros_like(q) if mask is not None else torch.ones_like(q)
        return result, torch.zeros(q.shape[:-1])

    def merge(a, la, b, lb):
        weights = torch.stack((la, lb)).softmax(0)
        return a * weights[0, ..., None] + b * weights[1, ..., None], torch.logaddexp(la, lb)

    monkeypatch.setattr(nova_kv, "MAX_PREFILL_TOKENS", 3)
    monkeypatch.setattr(nova_kv, "merge_history", merge)
    monkeypatch.setattr(nova_kv, "_fia", fia)
    codec = SimpleNamespace(
        read=read, project_query=lambda q: (q, torch.full(q.shape[:-1], 2.0)), restore_output=lambda y: y
    )
    attention = nova_kv.NovaKVAttention(codec, None, 1, 1, 0.5)
    result = attention._prefill(query, None, None, None, [None], 5, True)
    assert tiles == [(0, 3), (3, 5)]
    weights = torch.tensor([1.0, 1.0, 0.0])
    torch.testing.assert_close(result, weights.softmax(0)[:2].sum().expand_as(result))

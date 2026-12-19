# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Tests for the D != 128 GDN fast path in gdn_attn_builder: models whose GDN
# head dim is not 128 cannot run the AscendC prefill ops, so the builder must
# skip building the prebuilt chunk tensors (and the associated device->host
# syncs) and attach an all-None GDNChunkedPrefillMetadata instead.

from types import SimpleNamespace

import torch

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionMetadataBuilder,
    GDNChunkedPrefillMetadata,
    _empty_non_spec_chunked_prefill_metadata,
    _gdn_uses_forced_triton_prefill,
)


def _builder_stub(skip: bool, tp_size: int = 1):
    """Bypass the heavy engine init; keep only what the dispatch path reads."""
    b = object.__new__(AscendGDNAttentionMetadataBuilder)
    b._skip_chunk_metadata = skip
    b._ascend_gdn_checkpoints = False
    b.build_device_chunk_metadata = True
    b.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(linear_num_value_heads=4),
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )
    return b


class TestGate:
    def test_d32_dict_config(self):
        cfg = SimpleNamespace(
            linear_attn_config={
                "num_heads": 128,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
            }
        )
        assert _gdn_uses_forced_triton_prefill(cfg) is True

    def test_d128_dict_config(self):
        cfg = SimpleNamespace(
            linear_attn_config={
                "num_heads": 128,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
            }
        )
        assert _gdn_uses_forced_triton_prefill(cfg) is False

    def test_asymmetric_dims(self):
        cfg = SimpleNamespace(
            linear_attn_config={"linear_key_head_dim": 32, "linear_value_head_dim": 128}
        )
        assert _gdn_uses_forced_triton_prefill(cfg) is True
        cfg2 = SimpleNamespace(
            linear_attn_config={"linear_key_head_dim": 128, "linear_value_head_dim": 32}
        )
        assert _gdn_uses_forced_triton_prefill(cfg2) is True

    def test_d32_attr_config(self):
        cfg = SimpleNamespace(linear_key_head_dim=32, linear_value_head_dim=32)
        assert _gdn_uses_forced_triton_prefill(cfg) is True

    def test_d128_attr_config(self):
        cfg = SimpleNamespace(linear_key_head_dim=128, linear_value_head_dim=128)
        assert _gdn_uses_forced_triton_prefill(cfg) is False

    def test_dict_without_dim_keys_defaults_to_no_skip(self):
        assert _gdn_uses_forced_triton_prefill(SimpleNamespace(linear_attn_config={"num_heads": 128})) is False

    def test_missing_config_defaults_to_no_skip(self):
        assert _gdn_uses_forced_triton_prefill(None) is False
        assert _gdn_uses_forced_triton_prefill(SimpleNamespace(linear_attn_config={})) is False


class TestEmptyMetadata:
    def test_all_tensors_none_and_host_tuples_empty(self):
        meta = _empty_non_spec_chunked_prefill_metadata()
        assert isinstance(meta, GDNChunkedPrefillMetadata)
        for field in (
            "chunk_indices_chunk64",
            "chunk_offsets_chunk64",
            "update_chunk_offsets_chunk64",
            "final_chunk_indices_chunk64",
            "chunk_indices_large_block",
            "block_indices_cumsum",
            "keep_meta",
        ):
            assert getattr(meta, field) is None
        assert meta.cu_seqlens_host == ()
        assert meta.chunk_indices_chunk64_host == ()
        assert meta.cu_seqlens_kern is None
        assert meta.num_decodes == 0


class TestDispatch:
    def test_skip_returns_empty_metadata(self):
        b = _builder_stub(skip=True)
        cu = torch.tensor([0, 100, 300], dtype=torch.int64)
        meta = b._build_or_skip_chunked_prefill_metadata(cu, torch.device("cpu"))
        assert meta.chunk_indices_chunk64 is None
        assert meta.block_indices_cumsum is None
        assert meta.cu_seqlens_host == ()

    def test_no_skip_builds_device_metadata(self):
        b = _builder_stub(skip=False)
        cu = torch.tensor([0, 100, 300], dtype=torch.int64)
        meta = b._build_or_skip_chunked_prefill_metadata(cu, torch.device("cpu"))
        # ceil(100/64) + ceil(200/64) = 2 + 4 chunk rows.
        assert meta.chunk_indices_chunk64 is not None
        assert meta.chunk_indices_chunk64.shape == (6, 2)
        assert meta.block_indices_cumsum is not None
        assert meta.chunk_indices_large_block is not None
        assert meta.chunk_offsets_chunk64 is not None
        assert meta.cu_seqlens_host == (0, 100, 300)
        assert meta.chunk_indices_chunk64_host == (0, 0, 0, 1, 1, 0, 1, 1, 1, 2, 1, 3)

    def test_host_only_mode_unchanged(self):
        """AscendGDNHostMetadataBuilder (Qwen fused-op path) keeps its
        host-only behaviour: device tensors None, host tuples still built."""
        b = _builder_stub(skip=False)
        b.build_device_chunk_metadata = False
        cu = torch.tensor([0, 128], dtype=torch.int64)
        meta = b._build_or_skip_chunked_prefill_metadata(cu, torch.device("cpu"))
        assert meta.chunk_indices_chunk64 is None
        assert meta.block_indices_cumsum is None
        assert meta.cu_seqlens_host == (0, 128)
        # 128 tokens = 2 chunk rows in seq 0: (seq, chunk) pairs (0,0),(0,1).
        assert meta.chunk_indices_chunk64_host == (0, 0, 0, 1)

    def test_skip_wins_over_host_only_mode(self):
        """A D != 128 model in host-metadata mode skips everything, not just
        the device tensors."""
        b = _builder_stub(skip=True)
        b.build_device_chunk_metadata = False
        cu = torch.tensor([0, 128], dtype=torch.int64)
        meta = b._build_or_skip_chunked_prefill_metadata(cu, torch.device("cpu"))
        assert meta.chunk_indices_chunk64 is None
        assert meta.cu_seqlens_host == ()
        assert meta.chunk_indices_chunk64_host == ()

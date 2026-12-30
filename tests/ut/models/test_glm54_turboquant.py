# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from vllm_ascend.models.glm54.attention import Glm54SFAImpl, _build_unified_tq4_pool
from vllm_ascend.quantization.methods.kv_cache.turboquant import TURBOQUANT_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.turboquant.config import validate_turboquant


def _make_glm54_vllm_config(*, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.bfloat16):
    hf_text_config = SimpleNamespace(
        model_type="glm_loop_text",
        index_topk=2048,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=TURBOQUANT_CACHE_DTYPE),
        model_config=SimpleNamespace(
            dtype=dtype,
            hf_text_config=hf_text_config,
            hf_config=SimpleNamespace(text_config=hf_text_config),
        ),
        additional_config={},
    )


def test_validate_turboquant_accepts_glm54_sfa_path(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.quantization.methods.kv_cache.turboquant.config.get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _cap: True),
    )
    validate_turboquant(_make_glm54_vllm_config())


def test_build_unified_tq4_pool_zero_copy_on_shared_backing():
    # Simulate LBNHC backing: [4 layers, 6 blocks, 128 tokens, 1 head, 386 bytes]
    backing = torch.arange(4 * 6 * 128 * 1 * 386, dtype=torch.int8).view(4, 6, 128, 1, 386)
    main_kv = backing[1]
    win_kv = backing[3]

    unified, main_off, win_off = _build_unified_tq4_pool(main_kv, win_kv)
    assert unified.untyped_storage().data_ptr() == backing.untyped_storage().data_ptr()
    assert main_off == 0
    assert win_off == 12  # (3 - 1) * 6 blocks
    assert unified.shape == (18, 128, 1, 386)
    assert torch.equal(unified[main_off + 2], main_kv[2])
    assert torch.equal(unified[win_off + 4], win_kv[4])

    # Reversed pointer order (win_kv before main_kv)
    unified_rev, main_off_rev, win_off_rev = _build_unified_tq4_pool(win_kv, main_kv)
    assert unified_rev.untyped_storage().data_ptr() == backing.untyped_storage().data_ptr()
    assert main_off_rev == 12
    assert win_off_rev == 0
    assert torch.equal(unified_rev[main_off_rev + 4], win_kv[4])
    assert torch.equal(unified_rev[win_off_rev + 2], main_kv[2])


def test_attend_window_uses_single_call_unified_pool_turboquant():
    impl = object.__new__(Glm54SFAImpl)
    impl.enable_sparse_sfa_turboquant = True
    impl.uses_packed_sfa_main_cache = True
    impl.turboquant = MagicMock()
    impl.turboquant.inverse.side_effect = lambda x: x

    q_latent = torch.randn(2, 4, 512, dtype=torch.bfloat16)
    q_rope = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    tq_query = torch.randn(2, 4, 576, dtype=torch.bfloat16)
    impl._tq_rotate_query = MagicMock(return_value=tq_query)
    impl.topk_indices_buffer = torch.tensor([[0, 1, -1, -1], [0, 1, 2, -1]], dtype=torch.int32)
    impl.get_loop_topk = MagicMock(return_value=impl.topk_indices_buffer)

    sfa_out = torch.ones(2, 4, 512, dtype=torch.bfloat16)
    impl._turboquant_sfa = MagicMock(return_value=(sfa_out, None, None))

    backing = torch.zeros(2, 4, 128, 1, 386, dtype=torch.int8)
    main_cache = (backing[0],)
    win_cache = (backing[1],)

    main_meta = SimpleNamespace(
        num_actual_tokens=2,
        positions=torch.tensor([2, 3], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        cum_query_lens=torch.tensor([2], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
    )
    win_meta = SimpleNamespace(
        num_actual_tokens=2,
        positions=torch.tensor([2, 3], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        cum_query_lens=torch.tensor([2], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
    )

    latent = impl._attend_window(
        q_latent, q_rope, main_cache, win_cache, main_meta, win_meta, window_size=128
    )

    impl._tq_rotate_query.assert_called_once_with(q_latent, q_rope)
    impl._turboquant_sfa.assert_called_once()
    args = impl._turboquant_sfa.call_args.args
    kwargs = impl._turboquant_sfa.call_args.kwargs
    assert kwargs["sparse_mode"] == 0
    assert kwargs["return_softmax_lse"] is False

    # Unified block table: main [0, 1] + (win [0] + 4) = [0, 1, 4]
    unified_kv, unified_indices, unified_bt, _, seq_kv_unified = args[1:6]
    assert unified_kv.untyped_storage().data_ptr() == backing.untyped_storage().data_ptr()
    assert torch.equal(unified_bt, torch.tensor([[0, 1, 4]], dtype=torch.int32))
    # Main table has 2 blocks * 128 = 256 slots; window positions [0, 1, 2] become [256, 257, 258]
    row0 = unified_indices[0, 0]
    assert torch.equal(row0[:5], torch.tensor([0, 1, 256, 257, 258], dtype=torch.int32))
    assert torch.all(row0[5:] == -1)
    assert seq_kv_unified.item() == 256 + 4
    impl.turboquant.inverse.assert_called_once()
    assert torch.equal(latent, sfa_out)

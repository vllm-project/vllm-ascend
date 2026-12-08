# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Pure-CPU unit tests for the Ascend 910C direct Key-Pool bridge and backend guards."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention import indexer_kpool
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm5next.kv_cache import Glm5NextIndexerCache, Glm5NextTailCache
from vllm_ascend.ops import kpool_direct_a3


def _make_backend(*, direct_enabled: bool = False, backend_cls=None):
    cls = backend_cls or indexer_kpool.Glm5NextKPoolIndexerBackend
    backend = cls.__new__(cls)
    torch.nn.Module.__init__(backend)
    if backend_cls is None:
        backend._kpool_direct_enabled = direct_enabled
    if direct_enabled:
        backend._forward_cann = backend._forward_cann_direct
    backend.topk_tokens = 2048
    backend.index_kpool = 4
    backend.head_dim = 128
    backend.topk_indices_buffer = None
    backend.k_norm = SimpleNamespace(eps=1e-6, weight=None, bias=None)
    backend.k_cache = None
    backend.tail_cache = None
    backend.index_kpool_compress_ape = torch.zeros((4, 128), dtype=torch.float32)
    backend._key_weight = torch.zeros((128, 16), dtype=torch.bfloat16)
    backend._gate_weight = torch.zeros((128, 16), dtype=torch.bfloat16)
    backend._head_weight_f32 = torch.zeros((64, 16), dtype=torch.float32)
    backend._norm_weight_f32 = None
    backend._norm_bias_f32 = None
    return backend


def _make_sample_metadata(num_reqs: int = 2, num_tokens: int = 8):
    qsl = torch.arange(0, num_tokens + 1, num_tokens // num_reqs, dtype=torch.int32)
    start_offsets = torch.zeros(num_reqs, dtype=torch.int32)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64)
    idx_meta = indexer_kpool.AscendIndexerKPoolMetadata(
        block_table=torch.tensor([[0, 1]] * num_reqs, dtype=torch.int32),
        slot_mapping=slot_mapping,
        seq_lens=torch.full((num_reqs,), 4, dtype=torch.int64),
        positions=torch.arange(num_tokens, dtype=torch.int64),
        block_size=32,
        compress_ratio=4,
        cum_query_lens=qsl[1:].to(torch.int64),
        raw_seq_lens=torch.full((num_reqs,), 16, dtype=torch.int32),
        num_actual_tokens=num_tokens,
        query_start_loc=qsl,
        start_pos=torch.zeros(num_reqs, dtype=torch.int32),
        pool_tail=torch.zeros(num_reqs, dtype=torch.int64),
        pooled_slot_mapping=torch.arange(num_reqs, dtype=torch.int64),
        keypool_state_table=torch.ones((num_reqs, 2), dtype=torch.int32),
        keypool_start_offsets=start_offsets,
        query_metadata=None,
    )
    tail_meta = indexer_kpool.AscendIndexerKPoolTailMetadata(
        block_table=idx_meta.block_table[:, :1],
        slot_mapping=slot_mapping,
        block_size=7,
        cann_inputs=SimpleNamespace(
            history_indices=torch.full((num_reqs, 4), -1, dtype=torch.int64),
            write_indices=torch.zeros((num_reqs, 4), dtype=torch.int64),
            page_rows=8,
            retained_indices=None,
        ),
    )
    return idx_meta, tail_meta


def test_kpool_direct_off_path_zero_bridge_and_zero_env_lookup():
    """OFF path must enter stock _forward_cann directly with zero flag read, zero extra dispatch, and zero os.getenv."""
    assert not hasattr(indexer_kpool, "try_direct_keypool_compress_and_write")
    assert not hasattr(indexer_kpool, "prepare_kpool_direct_ready")

    class _NoFlagReadBackend(indexer_kpool.Glm5NextKPoolIndexerBackend):
        @property
        def _kpool_direct_enabled(self) -> bool:
            raise AssertionError("OFF _forward_cann must not read _kpool_direct_enabled")

    backend = _make_backend(direct_enabled=False, backend_cls=_NoFlagReadBackend)
    assert backend._forward_cann.__func__ is indexer_kpool.Glm5NextKPoolIndexerBackend._forward_cann
    assert not hasattr(backend, "_compress_and_write_keypool")
    calls: list[str] = []
    fake_indices = torch.full((8, 1, 2051), 5, dtype=torch.int32)
    backend._prepare_keypool_state = lambda *a, **kw: calls.append("prepare") or torch.zeros(1)
    backend._key_pool = lambda *a, **kw: calls.append("key_pool") or torch.zeros(1)
    backend._write_keypool_caches = lambda *a, **kw: calls.append("write")
    backend._pool_key_indexer = lambda *a, **kw: calls.append("indexer") or (fake_indices, None)
    backend._pack_keypool_indices = lambda indices, *a, **kw: indices

    idx_meta, tail_meta = _make_sample_metadata()
    hidden = torch.zeros((8, 16), dtype=torch.bfloat16)
    q_values = torch.zeros((8, 64, 128), dtype=torch.bfloat16)
    weights = torch.zeros((8, 64), dtype=torch.float32)
    idx_cache = torch.zeros((4, 32, 1, 128), dtype=torch.bfloat16)
    tail_cache = torch.zeros((4, 7, 256), dtype=torch.float32)

    orig_getenv = os.getenv

    def _forbid_kpool_getenv(key: str, default=None):
        if key == "VLLM_ASCEND_INDEXER_KPOOL_DIRECT":
            raise AssertionError("OFF path must not call os.getenv per layer/step")
        return orig_getenv(key, default)

    with (
        patch.object(os, "getenv", side_effect=_forbid_kpool_getenv),
        patch.object(
            kpool_direct_a3,
            "try_direct_keypool_compress_and_write",
            side_effect=AssertionError("OFF path must not invoke direct bridge"),
        ),
        patch.object(
            indexer_kpool,
            "get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=indexer_kpool.CUDAGraphMode.NONE),
        ),
    ):
        out = backend._forward_cann(
            hidden, q_values, weights, idx_cache, tail_cache, idx_meta, tail_meta, compute_topk=True
        )

    assert out is fake_indices
    assert calls == ["prepare", "key_pool", "write", "indexer"]


def test_kpool_direct_on_path_keeps_stock_nonempty_indexer_and_zero_env_lookup(monkeypatch):
    """VLLM_ASCEND_INDEXER_KPOOL_DIRECT=1 accelerates Part A write only and keeps stock nonempty top-k."""
    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")

    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
    from vllm_ascend.ops import cann_keypool as cann_adapters

    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=4),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=()),
        model_config=SimpleNamespace(max_model_len=512),
    )
    kv_spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        model_version="glm5_next",
        tokens_per_state=4,
    )
    with patch.object(indexer_kpool, "enable_dsa_cp", return_value=False):
        builder = indexer_kpool.AscendIndexerKPoolMetadataBuilder(
            kv_spec, ["model.layers.0.indexer.k_cache"], config, torch.device("cpu")
        )

    common = SimpleNamespace(
        num_reqs=2,
        num_input_tokens=8,
        num_actual_tokens=8,
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        seq_lens=torch.tensor([16, 20], dtype=torch.int32),
        positions=torch.arange(8, dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int32),
        block_table_tensor=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
    )

    def _fake_build_keypool_metadata(common_meta, buffers, num_cache_tokens, *_args, **_kwargs):
        n = common_meta.num_reqs
        return (
            buffers.positions[:num_cache_tokens],
            buffers.slot_mapping[:num_cache_tokens],
            buffers.seq_lens[:n].fill_(4),
            buffers.raw_seq_lens[:n].fill_(16),
            buffers.query_start_loc[: n + 1].copy_(common_meta.query_start_loc),
            buffers.cum_query_lens[:n].copy_(torch.tensor([4, 8], dtype=torch.int64)),
            buffers.start_pos[:n].zero_(),
            buffers.pool_tail[:n].zero_(),
        )

    fake_triton_mod = SimpleNamespace(
        build_keypool_metadata=_fake_build_keypool_metadata,
        pack_keypool_indices=lambda indices, *a, **kw: indices,
        write_keypool_caches=lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("stock write_keypool_caches must be bypassed when Part A succeeds")
        ),
    )

    with patch(
        "vllm_ascend.ops.triton.glm5_next_cann_keypool.build_keypool_metadata",
        side_effect=_fake_build_keypool_metadata,
    ) as mock_build_meta:
        meta = builder.build(0, common)
    mock_build_meta.assert_called_once()

    for attr in ("safe_cum_query_lens", "safe_seq_lens", "safe_tails", "safe_block_table"):
        assert not hasattr(meta, attr)

    backend = _make_backend(direct_enabled=True)
    fake_ops_ns = SimpleNamespace(
        key_pool=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("stock key_pool must be bypassed")),
        pool_key_indexer=lambda *a, **kw: (torch.zeros((8, 1, 2051), dtype=torch.int32), None),
    )

    def _fake_import(name: str):
        if name == "cann_ops_transformer":
            return SimpleNamespace()
        if name == "vllm_ascend.ops.cann_keypool":
            return cann_adapters
        if name == "vllm_ascend.ops.triton.glm5_next_cann_keypool":
            return fake_triton_mod
        raise AssertionError(f"unexpected import: {name}")

    with (
        patch.object(indexer_kpool, "import_module", side_effect=_fake_import),
        patch.object(torch.ops, "cann_ops_transformer", fake_ops_ns, create=True),
    ):
        backend._init_cann_ops()

    assert not hasattr(backend, "_pool_key_indexer_raw")
    assert isinstance(backend._pool_key_indexer, functools.partial)
    assert backend._pool_key_indexer.func is cann_adapters.pool_key_indexer_nonempty
    assert backend._pool_key_indexer.args == (fake_ops_ns.pool_key_indexer,)

    nonempty_calls: list[tuple] = []
    fake_indices = torch.full((8, 1, 2051), 7, dtype=torch.int32)
    backend._pool_key_indexer = lambda *a, **kw: (nonempty_calls.append((a, kw)) or (fake_indices, None))
    backend._prepare_keypool_state = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("stock prepare_keypool_state must be bypassed")
    )

    hidden = torch.zeros((8, 16), dtype=torch.bfloat16)
    q_values = torch.zeros((8, 64, 128), dtype=torch.bfloat16)
    weights = torch.zeros((8, 64), dtype=torch.float32)
    idx_cache = torch.zeros((4, 32, 1, 128), dtype=torch.bfloat16)
    tail_cache = torch.zeros((4, 7, 256), dtype=torch.float32)
    tail_meta = indexer_kpool.AscendIndexerKPoolTailMetadata(
        block_table=common.block_table_tensor[:, :1],
        slot_mapping=common.slot_mapping,
        block_size=7,
        cann_inputs=SimpleNamespace(),
    )

    orig_getenv = os.getenv

    def _forbid_kpool_getenv(key: str, default=None):
        if key == "VLLM_ASCEND_INDEXER_KPOOL_DIRECT":
            raise AssertionError("ON hot path must use cached _kpool_direct_enabled instead of os.getenv")
        return orig_getenv(key, default)

    with (
        patch.object(os, "getenv", side_effect=_forbid_kpool_getenv),
        patch.object(kpool_direct_a3, "try_direct_keypool_compress_and_write", return_value=True) as mock_direct,
        patch.object(
            indexer_kpool,
            "get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=indexer_kpool.CUDAGraphMode.NONE),
        ),
    ):
        out = backend._forward_cann(
            hidden, q_values, weights, idx_cache, tail_cache, meta, tail_meta, compute_topk=True
        )

    assert mock_direct.call_count == 1
    assert mock_direct.call_args.kwargs["enabled"] is True
    assert mock_direct.call_args.kwargs["allow_shared_page_backing"] is False
    assert len(nonempty_calls) == 1
    assert out is fake_indices


def test_kpool_direct_runtime_a3_detection_ignores_build_info_a2():
    """Runtime A3 check uses device_type_from_runtime_soc directly and ignores stale _build_info='A2'."""
    fake_torch_npu_a3 = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 255))
    fake_torch_npu_a2 = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 223))
    fake_torch_npu_unknown = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 999))

    with (
        patch.object(kpool_direct_a3, "_IS_A3_CACHE", {}),
        patch.object(kpool_direct_a3, "torch_npu", fake_torch_npu_a3),
        patch(
            "vllm_ascend.device.device_config.get_ascend_device_type",
            return_value=AscendDeviceType.A2,
        ),
    ):
        # Cold device during capture must not query runtime SoC.
        assert kpool_direct_a3._is_a3_device(0, capturing=True) is False
        assert 0 not in kpool_direct_a3._IS_A3_CACHE
        # Eager probe resolves runtime SoC 255 -> A3 even though _build_info reports A2.
        assert kpool_direct_a3._is_a3_device(0, capturing=False) is True
        assert kpool_direct_a3._IS_A3_CACHE[0] is True
        # Cached hit works during capture as well.
        assert kpool_direct_a3._is_a3_device(0, capturing=True) is True

    with (
        patch.object(kpool_direct_a3, "_IS_A3_CACHE", {}),
        patch.object(kpool_direct_a3, "torch_npu", fake_torch_npu_a2),
    ):
        assert kpool_direct_a3._is_a3_device(0, capturing=False) is False

    with (
        patch.object(kpool_direct_a3, "_IS_A3_CACHE", {}),
        patch.object(kpool_direct_a3, "torch_npu", fake_torch_npu_unknown),
    ):
        assert kpool_direct_a3._is_a3_device(0, capturing=False) is False


def test_kpool_direct_shared_page_authorization_and_fallback_preserves_separate_projections():
    """Shared-page opt-in requires Glm5NextIndexerCache + Glm5NextTailCache; C++ rejection falls back cleanly."""
    backend = _make_backend(direct_enabled=True)
    backend.k_cache = Glm5NextIndexerCache.__new__(Glm5NextIndexerCache)
    backend.tail_cache = Glm5NextTailCache.__new__(Glm5NextTailCache)

    fallback_events: list[str] = []
    backend._prepare_keypool_state = lambda *a, **kw: fallback_events.append("prepare") or torch.zeros(1)
    backend._key_pool = lambda *a, **kw: fallback_events.append("key_pool") or torch.zeros(1)
    backend._gather_retained_hidden = lambda h, r: fallback_events.append("gather") or h[:2]
    backend._write_keypool_caches = lambda tail_c, idx_c, tk, tg, *a, **kw: fallback_events.append(
        f"write:{tk is tg}:{tuple(tk.shape)}"
    )
    backend._pool_key_indexer = lambda *a, **kw: (torch.zeros((8, 1, 2051), dtype=torch.int32), None)
    backend._pack_keypool_indices = lambda indices, *a, **kw: indices

    idx_meta, tail_meta = _make_sample_metadata()
    tail_meta.cann_inputs.retained_indices = torch.tensor([0, 1], dtype=torch.int64)
    hidden = torch.zeros((8, 16), dtype=torch.bfloat16)
    q_values = torch.zeros((8, 64, 128), dtype=torch.bfloat16)
    weights = torch.zeros((8, 64), dtype=torch.float32)
    idx_cache = torch.zeros((4, 32, 1, 128), dtype=torch.bfloat16)
    tail_cache = torch.zeros((4, 7, 256), dtype=torch.float32)

    with (
        patch.object(kpool_direct_a3, "try_direct_keypool_compress_and_write", return_value=False) as mock_direct,
        patch.object(
            indexer_kpool,
            "get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=indexer_kpool.CUDAGraphMode.NONE),
        ),
    ):
        backend._forward_cann(hidden, q_values, weights, idx_cache, tail_cache, idx_meta, tail_meta, compute_topk=True)

    assert mock_direct.call_count == 1
    assert mock_direct.call_args.kwargs["allow_shared_page_backing"] is True
    assert fallback_events == ["prepare", "key_pool", "gather", "write:False:(2, 128)"]


def test_kpool_direct_capture_and_readiness_guards(monkeypatch):
    """Capture probe fails closed; cold capture and readiness failures reject before F.linear."""
    fake_npu = SimpleNamespace(
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("probe fail")),
    )
    with patch.object(torch, "npu", fake_npu, create=True):
        assert kpool_direct_a3._is_capturing(torch.device("cpu")) is False
        assert kpool_direct_a3._is_capturing(SimpleNamespace(type="npu", index=0)) is True

    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")
    hidden = torch.zeros((4, 16), dtype=torch.bfloat16)
    key_w = torch.zeros((128, 16), dtype=torch.bfloat16)
    gate_w = torch.zeros((128, 16), dtype=torch.bfloat16)
    ape = torch.zeros((4, 128), dtype=torch.float32)
    tail_cache = torch.zeros((4, 7, 256), dtype=torch.float32)
    idx_cache = torch.zeros((4, 32, 1, 128), dtype=torch.bfloat16)
    idx_meta, tail_meta = _make_sample_metadata(num_reqs=1, num_tokens=4)
    overflow = torch.zeros((16,), dtype=torch.float32)
    fake_dev = SimpleNamespace(type="npu", index=0)

    captured_calls: list[tuple] = []
    ready_op = Mock(side_effect=[RuntimeError("ACL runtime not ready"), RuntimeError("ACL runtime not ready"), None])

    def _fake_op_run(*args):
        captured_calls.append(args)
        return True

    with (
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(kpool_direct_a3, "_is_a3_device", return_value=True),
        patch.object(kpool_direct_a3, "_get_registered_ops", return_value=(_fake_op_run, ready_op)),
        patch.object(kpool_direct_a3, "_READY_DEVICES", set()),
        patch.object(kpool_direct_a3, "_AIV_CORES_CACHE", {}),
        patch.object(kpool_direct_a3, "get_vectorcore_num", return_value=48) as mock_vcores,
        patch.object(kpool_direct_a3, "_get_overflow_buf", return_value=overflow) as mock_ovf,
    ):
        # Cold devices reject capture before querying readiness or launching projections.
        with (
            patch.object(kpool_direct_a3, "_is_capturing", return_value=True),
            patch.object(kpool_direct_a3.F, "linear") as mock_linear,
        ):
            assert (
                kpool_direct_a3.try_direct_keypool_compress_and_write(
                    hidden,
                    key_w,
                    gate_w,
                    ape,
                    None,
                    None,
                    tail_cache,
                    idx_cache,
                    idx_meta,
                    tail_meta,
                    pool_size=4,
                    head_dim=128,
                    norm_eps=1e-6,
                )
                is False
            )
        mock_linear.assert_not_called()
        mock_vcores.assert_not_called()
        mock_ovf.assert_not_called()
        ready_op.assert_not_called()

        # 2. Eager readiness failure returns False before F.linear and stays retryable.
        with patch.object(kpool_direct_a3, "_is_capturing", return_value=False):
            assert kpool_direct_a3.prepare_kpool_direct_ready(0) is False
            assert ready_op.call_count == 1
            assert not kpool_direct_a3._READY_DEVICES
            assert kpool_direct_a3._AIV_CORES_CACHE[0] == 48
            assert mock_vcores.call_count == 1

            with patch.object(kpool_direct_a3.F, "linear") as mock_linear:
                assert (
                    kpool_direct_a3.try_direct_keypool_compress_and_write(
                        hidden,
                        key_w,
                        gate_w,
                        ape,
                        None,
                        None,
                        tail_cache,
                        idx_cache,
                        idx_meta,
                        tail_meta,
                        pool_size=4,
                        head_dim=128,
                        norm_eps=1e-6,
                        allow_shared_page_backing=True,
                    )
                    is False
                )
            mock_linear.assert_not_called()
            assert ready_op.call_count == 2
            assert mock_vcores.call_count == 1  # cached from readiness
            assert not captured_calls

            # 3. Retry succeeds and forwards vector_core_num=48, allow_shared_page_backing + large B=96, T=384 cleanly.
            assert (
                kpool_direct_a3.try_direct_keypool_compress_and_write(
                    hidden,
                    key_w,
                    gate_w,
                    ape,
                    None,
                    None,
                    tail_cache,
                    idx_cache,
                    idx_meta,
                    tail_meta,
                    pool_size=4,
                    head_dim=128,
                    norm_eps=1e-6,
                    allow_shared_page_backing=True,
                )
                is True
            )
            assert len(captured_calls) == 1
            assert captured_calls[0][-5] == 48  # vector_core_num from triton_utils.get_vectorcore_num()
            assert captured_calls[0][-4] is False  # has_norm
            assert captured_calls[0][-3] is False  # speculative
            assert captured_calls[0][-1] is True
            assert 0 in kpool_direct_a3._READY_DEVICES

            big_idx_meta, big_tail_meta = _make_sample_metadata(num_reqs=96, num_tokens=384)
            big_hidden = torch.zeros((384, 16), dtype=torch.bfloat16)
            assert (
                kpool_direct_a3.try_direct_keypool_compress_and_write(
                    big_hidden,
                    key_w,
                    gate_w,
                    ape,
                    None,
                    None,
                    tail_cache,
                    idx_cache,
                    big_idx_meta,
                    big_tail_meta,
                    pool_size=4,
                    head_dim=128,
                    norm_eps=1e-6,
                    allow_shared_page_backing=False,
                )
                is True
            )
            assert len(captured_calls) == 2
            assert captured_calls[1][-5] == 48
            assert captured_calls[1][-1] is False


def test_kpool_direct_python_fallback_guards(monkeypatch):
    """Invalid Python-level arguments fall back cleanly before F.linear or native op."""
    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")
    hidden = torch.zeros((4, 16), dtype=torch.bfloat16)
    key_w = torch.zeros((128, 16), dtype=torch.bfloat16)
    gate_w = torch.zeros((128, 16), dtype=torch.bfloat16)
    ape = torch.zeros((4, 128), dtype=torch.float32)
    tail_cache = torch.zeros((4, 7, 256), dtype=torch.float32)
    idx_cache = torch.zeros((4, 32, 1, 128), dtype=torch.bfloat16)
    idx_meta, tail_meta = _make_sample_metadata(num_reqs=1, num_tokens=4)

    # CPU tensor never probes NPU capture state.
    with patch.object(kpool_direct_a3, "_is_capturing", side_effect=AssertionError("CPU path must not probe capture")):
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden,
                key_w,
                gate_w,
                ape,
                None,
                None,
                tail_cache,
                idx_cache,
                idx_meta,
                tail_meta,
                pool_size=4,
                head_dim=128,
                norm_eps=1e-6,
            )
            is False
        )

    fake_dev = SimpleNamespace(type="npu", index=0)
    with (
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(kpool_direct_a3.F, "linear", side_effect=AssertionError("must reject before F.linear")),
    ):
        # Flag disabled via explicit override
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden,
                key_w,
                gate_w,
                ape,
                None,
                None,
                tail_cache,
                idx_cache,
                idx_meta,
                tail_meta,
                pool_size=4,
                head_dim=128,
                norm_eps=1e-6,
                enabled=False,
            )
            is False
        )
        # Wrong pool_size / head_dim / bool norm_eps / mismatched norm pair / DSA-CP query_metadata
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden,
                key_w,
                gate_w,
                ape,
                None,
                None,
                tail_cache,
                idx_cache,
                idx_meta,
                tail_meta,
                pool_size=8,
                head_dim=128,
                norm_eps=1e-6,
            )
            is False
        )
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden,
                key_w,
                gate_w,
                ape,
                None,
                None,
                tail_cache,
                idx_cache,
                idx_meta,
                tail_meta,
                pool_size=4,
                head_dim=64,
                norm_eps=1e-6,
            )
            is False
        )
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden,
                key_w,
                gate_w,
                ape,
                None,
                None,
                tail_cache,
                idx_cache,
                idx_meta,
                tail_meta,
                pool_size=4,
                head_dim=128,
                norm_eps=True,
            )
            is False
        )
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden,
                key_w,
                gate_w,
                ape,
                torch.ones(128),
                None,
                tail_cache,
                idx_cache,
                idx_meta,
                tail_meta,
                pool_size=4,
                head_dim=128,
                norm_eps=1e-6,
            )
            is False
        )
        idx_meta.query_metadata = SimpleNamespace()
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden,
                key_w,
                gate_w,
                ape,
                None,
                None,
                tail_cache,
                idx_cache,
                idx_meta,
                tail_meta,
                pool_size=4,
                head_dim=128,
                norm_eps=1e-6,
            )
            is False
        )


def test_kpool_backend_unscaled_head_weight_and_inplace_reload_contract():
    """Keep exact head-weight rounding, zero excluded helpers, and stable reload addresses when ON."""
    src_path = Path(indexer_kpool.__file__)
    content = src_path.read_text(encoding="utf-8")
    assert "_head_weight_scaled_f32" not in content
    assert "_pool_key_indexer_raw" not in content
    assert "build_safe_nonempty_metadata" not in content

    backend = _make_backend(direct_enabled=True)
    backend.wk_weights_proj = SimpleNamespace(weight=torch.randn((192, 16), dtype=torch.bfloat16))
    backend.index_kpool_compress_gate = torch.randn((128, 16), dtype=torch.bfloat16)
    backend.k_norm = SimpleNamespace(
        eps=1e-6,
        weight=torch.randn((128,), dtype=torch.float32),
        bias=torch.randn((128,), dtype=torch.float32),
    )
    for attr in ("_key_weight", "_gate_weight", "_head_weight_f32", "_norm_weight_f32", "_norm_bias_f32"):
        setattr(backend, attr, None)

    with patch.object(kpool_direct_a3, "prepare_kpool_direct_ready") as mock_ready:
        backend.process_weights_after_loading()
        ptrs_first = {
            attr: getattr(backend, attr).data_ptr()
            for attr in ("_key_weight", "_gate_weight", "_head_weight_f32", "_norm_weight_f32", "_norm_bias_f32")
        }
        backend.wk_weights_proj.weight.fill_(1.5)
        backend.index_kpool_compress_gate.fill_(2.5)
        backend.process_weights_after_loading()
        ptrs_second = {attr: getattr(backend, attr).data_ptr() for attr in ptrs_first}

    assert ptrs_first == ptrs_second
    assert torch.all(backend._key_weight == 1.5)
    assert torch.all(backend._gate_weight == 2.5)
    assert mock_ready.call_count == 2

    # OFF path must never invoke prepare_kpool_direct_ready or .contiguous() on norm tensors.
    backend._kpool_direct_enabled = False
    non_contig_w = torch.randn((256,), dtype=torch.float32)[::2]
    non_contig_b = torch.randn((256,), dtype=torch.float32)[::2]
    assert not non_contig_w.is_contiguous()
    backend.k_norm = SimpleNamespace(eps=1e-6, weight=non_contig_w, bias=non_contig_b)
    with patch.object(kpool_direct_a3, "prepare_kpool_direct_ready") as mock_ready_off:
        backend.process_weights_after_loading()
    mock_ready_off.assert_not_called()
    assert not backend._norm_weight_f32.is_contiguous()
    assert not backend._norm_bias_f32.is_contiguous()


def test_vector_core_count_initializes_triton_on_first_use(monkeypatch):
    get_count = Mock(side_effect=[AssertionError, 48])
    initialize = Mock()
    monkeypatch.setattr(kpool_direct_a3, "get_vectorcore_num", get_count)
    monkeypatch.setattr(kpool_direct_a3, "init_device_properties_triton", initialize)
    monkeypatch.setattr(kpool_direct_a3, "_AIV_CORES_CACHE", {})

    assert kpool_direct_a3._get_cached_vector_core_num(0, capturing=False) == 48
    assert kpool_direct_a3._get_cached_vector_core_num(0, capturing=True) == 48
    initialize.assert_called_once()
    assert get_count.call_count == 2


def test_optional_library_loads_only_on_enabled_uncaptured_lookup(monkeypatch):
    run = object()
    ready = object()
    ops = SimpleNamespace(_C_ascend=SimpleNamespace())

    def load_library(path):
        assert path.endswith("libglm5next_kpool_direct_ops.so")
        ops._C_ascend.glm5next_direct_keypool_compress_and_write = run
        ops._C_ascend.glm5next_direct_keypool_ensure_ready = ready

    ops.load_library = Mock(side_effect=load_library)
    monkeypatch.setattr(kpool_direct_a3.torch, "ops", ops)
    monkeypatch.setattr(kpool_direct_a3, "enable_custom_op", lambda: True)
    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "0")
    assert kpool_direct_a3._get_registered_ops(capturing=False) is None
    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")
    assert kpool_direct_a3._get_registered_ops(capturing=True) is None
    ops.load_library.assert_not_called()

    assert kpool_direct_a3._get_registered_ops(capturing=False) == (run, ready)
    assert kpool_direct_a3._get_registered_ops(capturing=False) == (run, ready)
    ops.load_library.assert_called_once()

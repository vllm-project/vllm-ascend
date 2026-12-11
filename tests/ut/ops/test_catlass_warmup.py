# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CUDAGraphMode


def test_run_sharded_warmup_tasks_partitions_and_rotates():
    from vllm_ascend.ops.catlass.warmup import run_sharded_warmup_tasks

    visited_by_rank: dict[int, list[int]] = {}
    completed: set[int] = set()

    for rank in range(4):
        order: list[int] = []

        def make_task(task_idx: int, log: list[int]):
            def _task() -> bool:
                log.append(task_idx)
                is_first = task_idx not in completed
                completed.add(task_idx)
                return is_first

            return _task

        tasks = [make_task(i, order) for i in range(10)]
        p1, p2, _, _ = run_sharded_warmup_tasks(tasks, shard_rank=rank, num_shards=4)
        visited_by_rank[rank] = order
        assert sorted(order) == list(range(10))
        assert len(order) == 10
        if rank == 0:
            # Rank 0 runs first in this serial simulation: Pass 1 owns [0, 4, 8], Pass 2 owns remaining 7.
            assert order[:3] == [0, 4, 8]
            assert (p1, p2) == (3, 7)
        else:
            # Subsequent ranks find tasks already completed.
            assert p1 + p2 == 0

    # First-pass slices across the 4 shards must be pairwise disjoint and cover 0..9.
    pass1_slices = [[idx for idx in range(10) if idx % 4 == rank] for rank in range(4)]
    for rank, expected in enumerate(pass1_slices):
        assert visited_by_rank[rank][: len(expected)] == expected


def test_enumerate_qli_shapes_pcp_and_decode(monkeypatch):
    from vllm_ascend.ops.catlass.warmup import _enumerate_qli_shapes

    monkeypatch.setenv("VLLM_CATLASS_WARMUP_MAX_PCP_BATCH", "16")
    pcp_worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=500, max_num_batched_tokens=16384),
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.NONE,
                cudagraph_capture_sizes=[],
                compile_sizes=[],
            ),
            model_config=SimpleNamespace(enforce_eager=True),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
            speculative_config=SimpleNamespace(num_speculative_tokens=1),
        ),
        model_runner=None,
    )
    pcp_shapes = _enumerate_qli_shapes(pcp_worker, use_pcp=True)
    assert pcp_shapes == [
        (64, 8),
        (64, 16),
        (128, 8),
        (128, 16),
        (256, 8),
        (256, 16),
        (512, 8),
        (512, 16),
        (1024, 8),
        (1024, 16),
        (2048, 8),
        (2048, 16),
        (4096, 8),
        (4096, 16),
    ]

    # Single-sequence PCP (max_num_seqs=1) cannot accumulate multi-request ceiling slack.
    single_seq_pcp_worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=16384),
            compilation_config=pcp_worker.vllm_config.compilation_config,
            model_config=pcp_worker.vllm_config.model_config,
            parallel_config=pcp_worker.vllm_config.parallel_config,
            speculative_config=pcp_worker.vllm_config.speculative_config,
        ),
        model_runner=None,
    )
    assert max(r for r, _ in _enumerate_qli_shapes(single_seq_pcp_worker, use_pcp=True)) == 2048

    decode_worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=60, max_num_batched_tokens=360),
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_capture_sizes=[6, 12, 18, 360],
                compile_sizes=[],
            ),
            model_config=SimpleNamespace(enforce_eager=False),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
            speculative_config=SimpleNamespace(num_speculative_tokens=5),
            uniform_decode_query_len=6,
            get_decode_cudagraph_query_lens=lambda q: [q],
        ),
        model_runner=None,
    )
    decode_shapes = _enumerate_qli_shapes(decode_worker, use_pcp=False)
    assert decode_shapes == [(6, 1), (12, 2), (18, 3), (360, 60)]


def test_enumerate_qsfa_constants_covers_all_wave_regimes():
    pytest.importorskip("catlass.tla")
    from vllm_ascend.ops.catlass.warmup import _enumerate_qsfa_constants

    constants = _enumerate_qsfa_constants(cores=36, kv_pages=3033, max_rows=2048)
    # Must cover single-wave split, single-wave full, 2-wave light/pair, 2-wave light, 2-wave mixed, and >=3-wave.
    assert len(constants) == 6
    assert len(set(constants)) == 6


def test_fast_signature_hash_and_lock_free_hit(monkeypatch, tmp_path: Path):
    catlass_exec = pytest.importorskip("catlass.execution")
    from vllm_ascend.ops.catlass import compile_cache

    fake_opt = SimpleNamespace(
        cache_dir=tmp_path,
        cache_enabled=True,
        force_recompile=False,
        arch_scope="3510",
        kernel_mode="mix",
    )
    monkeypatch.setattr(
        catlass_exec,
        "compile_option_from_kwargs",
        lambda kwargs: fake_opt,
    )
    monkeypatch.setattr(
        catlass_exec,
        "compile_option_for_launch",
        lambda opt: fake_opt,
    )

    def dummy_kernel(x, flag):
        return x

    # Boolean True vs integer 1 must produce distinct specialization hashes.
    h_bool = compile_cache.compute_catlass_signature_hash(
        dummy_kernel, (True,), options="--npu-arch 3510", compile_options=fake_opt
    )
    h_int = compile_cache.compute_catlass_signature_hash(
        dummy_kernel, (1,), options="--npu-arch 3510", compile_options=fake_opt
    )
    assert h_bool != h_int

    # Typed runtime scalar value changes must NOT change specialization hash,
    # while scalar dtype changes MUST change specialization hash.
    s_i32_a = SimpleNamespace(dtype="i32", width=32, signed=True)
    s_i32_b = SimpleNamespace(dtype="i32", width=32, signed=True)
    s_f32 = SimpleNamespace(dtype="f32", width=32, signed=True)
    assert compile_cache.compute_catlass_signature_hash(
        dummy_kernel, (s_i32_a,), options="--npu-arch 3510", compile_options=fake_opt
    ) == compile_cache.compute_catlass_signature_hash(
        dummy_kernel, (s_i32_b,), options="--npu-arch 3510", compile_options=fake_opt
    )
    assert compile_cache.compute_catlass_signature_hash(
        dummy_kernel, (s_i32_a,), options="--npu-arch 3510", compile_options=fake_opt
    ) != compile_cache.compute_catlass_signature_hash(
        dummy_kernel, (s_f32,), options="--npu-arch 3510", compile_options=fake_opt
    )

    # First call invokes tla.compile and writes fast-index entry; second call
    # hits fast-index without invoking tla.compile.
    compiled_sentinel = SimpleNamespace(artifacts=SimpleNamespace(cache_key="abc123key"))
    fast_sentinel = MagicMock(name="fast_loaded_fn")
    compile_calls = []

    def fake_tla_compile(kernel, *args, options):
        compile_calls.append((kernel, args, options))
        return compiled_sentinel

    monkeypatch.setattr(compile_cache.tla, "compile", fake_tla_compile)
    monkeypatch.setattr(
        compile_cache,
        "_try_load_fast_indexed_artifact",
        lambda kernel, *, cache_dir, index_path, compile_options: (
            fast_sentinel
            if index_path.exists() and json.loads(index_path.read_text(encoding="utf-8"))["cache_key"] == "abc123key"
            else None
        ),
    )

    res1 = compile_cache.compile_catlass_kernel(dummy_kernel, True, options="--npu-arch 3510")
    assert res1 is compiled_sentinel
    assert len(compile_calls) == 1

    res2 = compile_cache.compile_catlass_kernel(dummy_kernel, True, options="--npu-arch 3510")
    assert res2 is fast_sentinel
    assert len(compile_calls) == 1


def test_resolve_local_shard_topology(monkeypatch):
    from vllm_ascend.ops.catlass.warmup import _resolve_local_shard_topology

    monkeypatch.setattr(torch.npu, "device_count", lambda: 8)
    # PCP=8, TP=1, DP=1 -> 8 local shards
    pcp_worker = SimpleNamespace(
        local_rank=5,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(world_size=8, data_parallel_size_local=1)),
    )
    assert _resolve_local_shard_topology(pcp_worker) == (5, 8)

    # DP=8 (local=8), TP=1 with pre-offset local_rank -> 8 local shards
    dp_worker = SimpleNamespace(
        local_rank=3,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(world_size=1, data_parallel_size_local=8)),
    )
    assert _resolve_local_shard_topology(dp_worker) == (3, 8)

    # DP=8 (local=8), TP=1 where each DP engine exposes local_rank=0 + data_parallel_rank_local
    for dp_idx in range(8):
        dp_engine_worker = SimpleNamespace(
            local_rank=0,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    world_size=1,
                    data_parallel_size_local=8,
                    data_parallel_rank_local=dp_idx,
                )
            ),
        )
        assert _resolve_local_shard_topology(dp_engine_worker) == (dp_idx, 8)

    # External DP launcher (e.g. 2D dp_size=16, ASCEND_RT_VISIBLE_DEVICES=<single_card>, dp_rank=8..15)
    import glob as glob_mod

    monkeypatch.setattr(torch.npu, "device_count", lambda: 1)
    monkeypatch.setattr(glob_mod, "glob", lambda pat: [f"/dev/davinci{i}" for i in range(8)])
    for dp_rank in range(8, 16):
        ext_dp_worker = SimpleNamespace(
            local_rank=0,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    world_size=1,
                    data_parallel_size=16,
                    data_parallel_size_local=1,
                    data_parallel_rank=dp_rank,
                    data_parallel_rank_local=0,
                )
            ),
        )
        assert _resolve_local_shard_topology(ext_dp_worker) == (dp_rank % 8, 8)


def test_is_catlass_warmup_enabled_handles_enforce_eager_and_env(monkeypatch):
    from vllm_ascend.ops.catlass.warmup import _is_catlass_warmup_enabled

    monkeypatch.delenv("VLLM_CATLASS_WARMUP", raising=False)
    # Prefill with --enforce-eager auto-clears enable_jit_warmup=False in vLLM,
    # but CATLASS CPU precompilation should still run by default.
    eager_prefill = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            kernel_config=SimpleNamespace(enable_jit_warmup=False),
        )
    )
    assert _is_catlass_warmup_enabled(eager_prefill) is True

    # Non-eager worker respects explicit enable_jit_warmup=False unless overridden by env.
    non_eager_disabled = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            kernel_config=SimpleNamespace(enable_jit_warmup=False),
        )
    )
    assert _is_catlass_warmup_enabled(non_eager_disabled) is False

    monkeypatch.setenv("VLLM_CATLASS_WARMUP", "1")
    assert _is_catlass_warmup_enabled(non_eager_disabled) is True

    monkeypatch.setenv("VLLM_CATLASS_WARMUP", "0")
    assert _is_catlass_warmup_enabled(eager_prefill) is False


def test_enumerate_mla_prolog_tokens_pcp_and_decode():
    from vllm_ascend.ops.catlass.warmup import _enumerate_mla_prolog_tokens

    pcp_worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=500, max_num_batched_tokens=16384),
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.NONE,
                cudagraph_capture_sizes=[],
                compile_sizes=[],
            ),
            model_config=SimpleNamespace(enforce_eager=True),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
            speculative_config=SimpleNamespace(num_speculative_tokens=1),
        ),
        model_runner=None,
    )
    assert _enumerate_mla_prolog_tokens(pcp_worker, long_d192_supported=True) == [
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
    ]
    single_seq_pcp_worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=16384),
            compilation_config=pcp_worker.vllm_config.compilation_config,
            model_config=pcp_worker.vllm_config.model_config,
            parallel_config=pcp_worker.vllm_config.parallel_config,
            speculative_config=pcp_worker.vllm_config.speculative_config,
        ),
        model_runner=None,
    )
    assert _enumerate_mla_prolog_tokens(single_seq_pcp_worker, long_d192_supported=True)[-1] == 2048
    assert _enumerate_mla_prolog_tokens(pcp_worker, long_d192_supported=False) == [
        8,
        16,
        32,
        64,
        128,
        256,
        512,
    ]

    decode_worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=60, max_num_batched_tokens=360),
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_capture_sizes=[6, 12, 18, 360],
                compile_sizes=[],
            ),
            model_config=SimpleNamespace(enforce_eager=False),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
            speculative_config=SimpleNamespace(num_speculative_tokens=5),
            uniform_decode_query_len=6,
            get_decode_cudagraph_query_lens=lambda q: [q],
        ),
        model_runner=None,
    )
    assert _enumerate_mla_prolog_tokens(decode_worker, long_d192_supported=True) == [
        6,
        8,
        12,
        16,
        18,
        32,
        64,
        128,
        256,
        360,
        512,
    ]

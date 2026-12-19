# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Two-card multi-rank TP E2E tests for fused Triton VocabParallelEmbedding.

Exercises the base/added vocabulary boundary across real HCCL TP=2 ranks on
Atlas A2, A3, and A5 hardware, including:
- Asymmetric added vocabulary owned by only one rank (rank 0 owns all added
  tokens while rank 1 has no added vocabulary and non-zero org vocab padding).
- Pure base vocabulary with no added vocabulary on either rank.
- Split added vocabulary where rank 1 owns both padded base vocab and added
  vocab rows.
"""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch_npu  # noqa: F401
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.triton_utils import HAS_TRITON
from vllm.utils.network_utils import get_open_port

import vllm_ascend.ops.triton.vocab_parallel_embedding as triton_vpe
import vllm_ascend.ops.vocab_parallel_embedding as vpe_mod
from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.ops.triton.vocab_parallel_embedding import (
    _pytorch_vocab_parallel_embedding,
    fused_vocab_parallel_embedding,
)
from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding

_WORLD_SIZE = 2
_POISON_VALUE = 77.0
_TIMEOUT = 180


def _reference_embedding(input_ids: torch.Tensor, full_weight: torch.Tensor) -> torch.Tensor:
    num_embeddings = full_weight.shape[0]
    ids_long = input_ids.long()
    in_bounds = (ids_long >= 0) & (ids_long < num_embeddings)
    safe_ids = torch.where(in_bounds, ids_long, torch.zeros_like(ids_long))
    out = F.embedding(safe_ids, full_weight)
    return out.masked_fill((~in_bounds).unsqueeze(-1), 0)


def _load_sharded_weight_with_poisoned_padding(
    layer: AscendVocabParallelEmbedding,
    full_weight: torch.Tensor,
    org_vocab_size: int,
) -> None:
    """Populate valid org/added shard rows and poison all unused padding slots."""
    layer.weight_loader(layer.weight, full_weight[:org_vocab_size])
    si = layer.shard_indices
    org_count = si.org_vocab_end_index - si.org_vocab_start_index
    added_count = si.added_vocab_end_index - si.added_vocab_start_index
    layer.weight.data[org_count:].fill_(_POISON_VALUE)
    local_added_offset = org_count + si.num_org_vocab_padding
    if added_count > 0:
        layer.weight.data[local_added_offset : local_added_offset + added_count].copy_(
            full_weight[si.added_vocab_start_index : si.added_vocab_end_index]
        )
    if si.num_org_vocab_padding > 0:
        org_pad = layer.weight.data[org_count:local_added_offset]
        assert torch.equal(org_pad, torch.full_like(org_pad, _POISON_VALUE))
    added_pad_start = local_added_offset + added_count
    if added_pad_start < layer.weight.shape[0]:
        added_pad = layer.weight.data[added_pad_start:]
        assert torch.equal(added_pad, torch.full_like(added_pad, _POISON_VALUE))


def _forbid_pytorch_fallback(*_args, **_kwargs) -> torch.Tensor:
    raise AssertionError("Unexpected fallback to _pytorch_vocab_parallel_embedding in fused Triton TP=2 test")


def _verify_tp2_layer(
    *,
    rank: int,
    org_vocab_size: int,
    num_embeddings: int,
    padding_size: int,
    embedding_dim: int,
    dtype: torch.dtype,
    boundary_ids_list: list[int],
    expect_rank0_added: tuple[int, int],
    expect_rank1_added: tuple[int, int],
) -> None:
    device = torch.device(f"npu:{rank}")
    gen = torch.Generator(device="cpu").manual_seed(20260408 + num_embeddings + embedding_dim)
    full_weight = torch.randn((num_embeddings, embedding_dim), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )

    layer = AscendVocabParallelEmbedding(
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        params_dtype=dtype,
        org_num_embeddings=org_vocab_size,
        padding_size=padding_size,
        prefix="model.embed_tokens",
    ).to(device)
    _load_sharded_weight_with_poisoned_padding(layer, full_weight, org_vocab_size)

    si = layer.shard_indices
    expected_added = expect_rank0_added if rank == 0 else expect_rank1_added
    actual_added = (si.added_vocab_start_index, si.added_vocab_end_index)
    assert actual_added == expected_added, f"rank={rank} unexpected added range {actual_added} != {expected_added}"

    base_ids_i64 = torch.tensor(boundary_ids_list, dtype=torch.int64, device=device)
    unaligned_i64 = torch.cat([torch.tensor([0], dtype=torch.int64, device=device), base_ids_i64])[1:]
    base_ids_i32 = torch.tensor(boundary_ids_list, dtype=torch.int32, device=device)

    for input_ids in (base_ids_i64, unaligned_i64, base_ids_i32):
        # 1. Compute reference before forbidding silent fallback to PyTorch.
        local_expected = _pytorch_vocab_parallel_embedding(
            input_ids,
            layer.weight,
            si.org_vocab_start_index,
            si.org_vocab_end_index,
            si.num_org_vocab_padding,
            si.added_vocab_start_index,
            si.added_vocab_end_index,
        )
        fused_forward_calls = 0
        orig_fused = vpe_mod.fused_vocab_parallel_embedding

        def _count_fused(*args, _orig=orig_fused, **kwargs):
            nonlocal fused_forward_calls
            fused_forward_calls += 1
            return _orig(*args, **kwargs)

        with (
            patch.object(triton_vpe, "_pytorch_vocab_parallel_embedding", _forbid_pytorch_fallback),
            patch.object(vpe_mod, "fused_vocab_parallel_embedding", _count_fused),
        ):
            local_actual = fused_vocab_parallel_embedding(
                input_ids,
                layer.weight,
                si.org_vocab_start_index,
                si.org_vocab_end_index,
                si.num_org_vocab_padding,
                si.added_vocab_start_index,
                si.added_vocab_end_index,
            )
            all_reduced_actual = layer(input_ids)

        assert fused_forward_calls == 1, f"rank={rank} layer.forward did not invoke fused_vocab_parallel_embedding"
        assert torch.equal(local_actual, local_expected), (
            f"rank={rank} local fused output mismatch for dtype={dtype}, id_dtype={input_ids.dtype}"
        )

        # Explicitly verify that a rank with no added vocabulary emits exact zeros
        # for every added-vocab token (no out-of-bounds read into poisoned padding).
        ids_long = input_ids.long()
        if si.added_vocab_start_index == si.added_vocab_end_index:
            added_token_mask = (ids_long >= org_vocab_size) & (ids_long < num_embeddings)
            if added_token_mask.any():
                assert torch.equal(
                    local_actual[added_token_mask],
                    torch.zeros_like(local_actual[added_token_mask]),
                ), f"rank={rank} with no added vocab must emit exact zeros for added token IDs"

        # Verify out-of-range tokens never read poisoned padding on either rank.
        oob_mask = (ids_long < 0) | (ids_long >= num_embeddings)
        if oob_mask.any():
            assert torch.equal(
                local_actual[oob_mask],
                torch.zeros_like(local_actual[oob_mask]),
            ), f"rank={rank} emitted non-zero values for OOB token IDs"

        # 2. Verify full AscendVocabParallelEmbedding.forward including real HCCL all-reduce.
        all_reduced_expected = _reference_embedding(input_ids, full_weight)
        assert torch.equal(all_reduced_actual, all_reduced_expected), (
            f"rank={rank} all-reduced output mismatch across base/added boundary "
            f"(dtype={dtype}, id_dtype={input_ids.dtype})"
        )


def _worker(rank: int, port: int) -> None:
    torch.npu.set_device(rank)
    init_device_properties_triton()
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_ascend_config(config)
        try:
            init_distributed_environment(_WORLD_SIZE, rank, f"tcp://127.0.0.1:{port}", rank, backend="hccl")
            initialize_model_parallel(tensor_model_parallel_size=_WORLD_SIZE, backend="hccl")
            with torch.inference_mode():
                # Case 1: Asymmetric base/added boundary (org=1010, added=16, pad=64, TP=2).
                # Rank 0 owns base [0, 512) + ALL added tokens [1010, 1026).
                # Rank 1 owns base [512, 1010) (14 base padding rows) + NO added vocab [1026, 1026).
                for dtype in (torch.bfloat16, torch.float16):
                    _verify_tp2_layer(
                        rank=rank,
                        org_vocab_size=1010,
                        num_embeddings=1026,
                        padding_size=64,
                        embedding_dim=512,
                        dtype=dtype,
                        boundary_ids_list=[
                            -1,
                            0,
                            1,
                            510,
                            511,
                            512,
                            513,
                            1008,
                            1009,
                            1010,
                            1011,
                            1024,
                            1025,
                            1026,
                            1088,
                        ],
                        expect_rank0_added=(1010, 1026),
                        expect_rank1_added=(1026, 1026),
                    )

                # Case 2: Zero added vocabulary on both ranks (org=1010, num_embeddings=1010, pad=64).
                _verify_tp2_layer(
                    rank=rank,
                    org_vocab_size=1010,
                    num_embeddings=1010,
                    padding_size=64,
                    embedding_dim=512,
                    dtype=torch.bfloat16,
                    boundary_ids_list=[-1, 0, 511, 512, 1008, 1009, 1010, 1023, 1024],
                    expect_rank0_added=(1010, 1010),
                    expect_rank1_added=(1010, 1010),
                )

                # Case 3: Split added vocabulary where rank 1 has both num_org_vocab_padding=14
                # and added vocab rows [1042, 1070) (org=1010, added=60, pad=64).
                _verify_tp2_layer(
                    rank=rank,
                    org_vocab_size=1010,
                    num_embeddings=1070,
                    padding_size=64,
                    embedding_dim=1024,
                    dtype=torch.bfloat16,
                    boundary_ids_list=[-1, 0, 511, 512, 1009, 1010, 1041, 1042, 1069, 1070, 1088],
                    expect_rank0_added=(1010, 1042),
                    expect_rank1_added=(1042, 1070),
                )
            torch.npu.synchronize()
            dist.barrier()
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.skipif(not HAS_TRITON, reason="Requires Triton")
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_fused_vpe_tp2_base_added_vocab_boundary() -> None:
    """Verify multi-rank TP=2 all-reduced outputs across base/added vocab boundaries."""
    if torch.npu.device_count() < _WORLD_SIZE:
        pytest.skip(f"requires {_WORLD_SIZE} NPU devices")
    workers = mp.spawn(_worker, args=(get_open_port(),), nprocs=_WORLD_SIZE, join=False)
    deadline = time.monotonic() + _TIMEOUT
    try:
        while not workers.join(timeout=5):
            assert time.monotonic() < deadline, "VocabParallelEmbedding TP=2 workers timed out"
    finally:
        for proc in workers.processes:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=10)

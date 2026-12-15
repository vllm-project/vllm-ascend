# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/model_runner.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
from contextlib import nullcontext
from dataclasses import fields
from inspect import signature
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode, ParallelConfig
from vllm.config.utils import replace
from vllm.v1.kv_cache_interface import KVCacheConfig, MLAAttentionSpec
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu import cudagraph_utils, dp_utils
from vllm.v1.worker.gpu import model_runner as vllm_model_runner
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.context_parallel.common_cp import (
    build_pcp_ordered_slot_mapping,
    get_cp_max_num_reqs,
    get_pcp_num_replicated_tokens,
)
from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSAPCPMetadataBuilder
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.models.deepseek_v41.engram import model_state as engram_state
from vllm_ascend.models.glm5next.kda import Glm5NextGDNHostMetadataBuilder
from vllm_ascend.worker.v2 import states as states_module
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext, AscendPCPManager
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar import aclgraph as aclgraph_module
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import AutoRegressiveAclGraphManager
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


def _input_batch_fields(batch):
    return {field.name: getattr(batch, field.name) for field in fields(InputBatch)}


def _mock_async_copy_to_cpu(value, out=None, device=None):
    """Copy PCP metadata without requiring device hooks in CPU-only UTs."""
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value)
    elif not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)

    if out is not None:
        out.copy_(value)
        return out

    return value.to(device="cpu")


def _make_pcp_config(
    cudagraph_mode: CUDAGraphMode,
    *,
    sparse_mla: bool = True,
    pipeline_parallel_size: int = 1,
    data_parallel_size: int = 1,
    speculative_config=None,
):
    hf_text_config = SimpleNamespace(index_topk=2048) if sparse_mla else SimpleNamespace()
    return SimpleNamespace(
        parallel_config=ParallelConfig(
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            pipeline_parallel_size=pipeline_parallel_size,
            data_parallel_size=data_parallel_size,
        ),
        model_config=SimpleNamespace(
            use_mla=True,
            runner_type="generate",
            is_encoder_decoder=False,
            hf_text_config=hf_text_config,
        ),
        lora_config=None,
        speculative_config=speculative_config,
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
    )


def _partition_batch(manager, batch, *, batch_desc=None):
    """Use the batch descriptor API without token/request padding by default."""
    if batch_desc is None:
        batch_desc = BatchExecutionDescriptor(
            CUDAGraphMode.NONE,
            int(getattr(batch, "num_tokens", 0)),
            None,
        )
    return manager.partition_batch(batch, batch_desc)


def _make_factory_pcp_manager(config, rank, *, batch_capacity=64, multimodal=False, block_tables=None):
    config.scheduler_config = SimpleNamespace(
        enable_chunked_prefill=True,
        max_num_seqs=8,
        max_num_batched_tokens=batch_capacity,
    )
    with (
        patch("vllm.v1.worker.gpu.pcp_manager.get_pcp_group", return_value=SimpleNamespace(rank_in_group=rank)),
        patch("vllm.v1.worker.gpu.pcp_manager.get_dcp_group", return_value=SimpleNamespace(rank_in_group=0)),
    ):
        manager = vllm_model_runner.pcp.maybe_build_pcp_manager(
            config, torch.device("cpu"), supports_mm_inputs=multimodal, block_tables=block_tables, cls=AscendPCPManager
        )
    manager.vllm_config = config
    return manager


def _make_policy_batch(counts, prefilling):
    counts = np.array(counts, dtype=np.int32)
    total = int(counts.sum())
    buffers = AscendInputBuffers(max_num_reqs=8, max_num_tokens=max(64, total), device=torch.device("cpu"))
    # make_dummy requires at least one token per request. Materialize the
    # scheduled zero-token rows after allocating a valid seed batch.
    batch = InputBatch.make_dummy(num_reqs=len(counts), num_tokens=max(len(counts), total), input_buffers=buffers)
    batch.num_tokens = batch.num_tokens_after_padding = total
    batch.input_ids = buffers.input_ids[:total]
    batch.positions = buffers.positions[:total]
    batch.is_padding = buffers.is_padding[:total]
    batch.num_scheduled_tokens = counts
    batch.query_start_loc_np = np.concatenate(([0], counts.cumsum())).astype(np.int32)
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.num_computed_tokens_np = np.full(len(counts), 10, dtype=np.int32)
    batch.is_prefilling_np = np.array(prefilling, dtype=np.bool_)
    batch.has_prefill = bool(batch.is_prefilling_np.any())
    batch.seq_lens.copy_(torch.from_numpy(counts + 10))
    batch.seq_lens_cpu_upper_bound = torch.from_numpy(counts + 10)
    batch.input_ids.copy_(torch.arange(batch.num_tokens, dtype=torch.int32) + 100)
    batch.positions.copy_(torch.from_numpy(np.concatenate([np.arange(n) + 10 for n in counts])))
    return AscendInputBatch(**_input_batch_fields(batch), seq_lens_np=counts + 10, attn_state="global-state")


def _cpu_block_tables(slot_dtype=torch.int64, capacity=64):
    # Stub only the block-table kernel/device boundary, not partitioning,
    # prepare_slot_mappings, gather indices, writer masking or refresh.
    block_tables = SimpleNamespace(
        cp_interleave=1,
        input_block_tables=tuple(torch.arange(32, dtype=torch.int32).view(8, 4) + offset for offset in (0, 32)),
        num_kv_cache_groups=2,
        slot_mappings=torch.empty((2, capacity), dtype=slot_dtype),
        num_blocks=SimpleNamespace(np=np.arange(16, dtype=np.int32).reshape(2, 8)),
    )
    block_tables.gather_block_tables = lambda idx, n: tuple(table[:n] for table in block_tables.input_block_tables)
    return block_tables


@pytest.mark.parametrize("dcp_size", [1, 2])
def test_partition_refreshes_restore_and_write_indices_across_steps(dcp_size):
    config = _make_pcp_config(
        CUDAGraphMode.NONE, speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=5)
    )
    config.parallel_config.decode_context_parallel_size = dcp_size
    managers = [_make_factory_pcp_manager(config, rank, block_tables=_cpu_block_tables()) for rank in range(2)]
    # Reuse the same buffers as the batch shrinks, empties and fills again.
    for counts, prefilling in (
        ([6, 1, 3], [False] * 3),
        ([0, 1], [False, False]),
        ([0, 0], [False, False]),
        ([1, 0, 32, 1, 3], [False, False, True, False, True]),
    ):
        batch = _make_policy_batch(counts, prefilling)
        batch.num_draft_tokens_per_req = np.where(
            batch.is_prefilling_np, 0, np.maximum(batch.num_scheduled_tokens - 1, 0)
        )
        batch.num_draft_tokens = int(batch.num_draft_tokens_per_req.sum())
        with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
            partitions = [_partition_batch(manager, batch) for manager in managers]
        gathered = torch.cat([local.input_ids for local in partitions])
        for manager, local in zip(managers, partitions, strict=True):
            context = manager.build_attention_context()
            torch.testing.assert_close(gathered[context.hidden_restore_idx], batch.input_ids)
            torch.testing.assert_close(gathered[context.gathered_kv_write_mask].sort().values, batch.input_ids)
            if not local.num_tokens:
                assert not local.seq_lens.any()
                assert not local.seq_lens_cpu_upper_bound.any()


@pytest.mark.parametrize(
    "length,expected_chunks,expected_charge,expected_peak",
    [(16, 2, 2, 2), (17, 1, 17, 17), (23, 1, 23, 23), (24, 2, 4, 3), (225, 2, 30, 29), (226, 2, 30, 30)],
)
def test_dcp_prefill_chunks_keep_indexer_charge_rank_invariant(length, expected_chunks, expected_charge, expected_peak):
    config = _make_pcp_config(CUDAGraphMode.NONE)
    config.parallel_config = ParallelConfig(prefill_context_parallel_size=8, decode_context_parallel_size=8)
    batch = _make_policy_batch([length], [True])
    for rank in range(8):
        manager = _make_factory_pcp_manager(config, rank, batch_capacity=length)
        assert manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np) == expected_peak
        with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
            local = _partition_batch(manager, batch)
        assert local.num_tokens_after_padding == expected_peak
        lengths = local.num_scheduled_tokens.tolist()
        assert len(lengths) == expected_chunks
        assert min(lengths) > 0
        assert lengths[0] == max(lengths)
        assert len(lengths) * max(lengths) == expected_charge


def test_dcp_short_prefill_partition_restores_mixed_batch_and_writes_kv_once():
    config = _make_pcp_config(CUDAGraphMode.NONE)
    config.parallel_config = ParallelConfig(prefill_context_parallel_size=8, decode_context_parallel_size=8)
    # Both decode and the 23-token prefill are replicated. The 225-token
    # prefill is split into eight 15-token heads, one 14-token tail and seven 13-token tails.
    batch = _make_policy_batch([1, 23, 225], [False, True, True])
    scheduled_prefills = np.where(batch.is_prefilling_np, batch.num_scheduled_tokens, 0)
    batch.prefill_len_np = batch.num_computed_tokens_np + scheduled_prefills
    local_ids = []
    for rank in range(8):
        manager = _make_factory_pcp_manager(
            config, rank, batch_capacity=batch.num_tokens, block_tables=_cpu_block_tables(capacity=batch.num_tokens)
        )
        with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
            local = _partition_batch(manager, batch)
        tail_number = 7 - rank
        tail_start = 120 + 13 * tail_number + min(tail_number, 1)
        tail_length = 14 if tail_number == 0 else 13
        rows = [*range(24), *range(24 + 15 * rank, 24 + 15 * (rank + 1))]
        rows.extend(range(24 + tail_start, 24 + tail_start + tail_length))
        assert local.num_tokens == len(rows)
        assert local.num_tokens_after_padding == 53
        torch.testing.assert_close(local.input_ids[: local.num_tokens], batch.input_ids[rows])
        torch.testing.assert_close(local.positions[: local.num_tokens], batch.positions[rows])
        local_ids.append(local.input_ids.clone())

    gathered = torch.cat(local_ids)
    context = manager.build_attention_context()
    torch.testing.assert_close(gathered[context.gathered_kv_write_mask].sort().values, batch.input_ids)
    with patch("vllm.v1.worker.gpu.pcp_manager.get_pcp_group") as group:
        group.return_value.all_gather.return_value = gathered
        torch.testing.assert_close(manager.restore_hidden_states(local_ids[-1]), batch.input_ids)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("query_len", [1, 6])
def test_kpool_decode_capture_permutations_are_refreshed_by_partition(rank, query_len):
    config = _make_pcp_config(CUDAGraphMode.FULL_DECODE_ONLY)
    config.model_config.hf_text_config.index_kpool = 4
    manager = AscendPCPManager(
        2, rank, torch.device("cpu"), shard_decode_requests=True, max_num_reqs=3, max_num_tokens=32
    )
    manager.vllm_config = config
    manager.global_input_buffers = AscendInputBuffers(3, 32, torch.device("cpu"))
    manager._block_tables = SimpleNamespace(
        get_dummy_block_tables=lambda num_reqs: (torch.zeros(num_reqs, 1, dtype=torch.int32),)
    )
    manager._global_batch_slot_mappings = torch.full((1, 32), -1, dtype=torch.int64)
    with (
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch("vllm_ascend.worker.v2.pcp_manager.update_cos_sin"),
    ):
        dummy = AscendInputBatch.make_dummy(2, 2 * query_len, manager.input_buffers, max_query_len=query_len)
        captured = manager.build_attention_context(dummy, (), torch.empty(1, 4 * query_len, dtype=torch.int64))
        batch = AscendInputBatch.make_dummy(3, 3 * query_len, manager.global_input_buffers, max_query_len=query_len)
    batch.is_dummy = False
    batch.is_prefilling_np[:] = False
    batch.has_prefill = False
    batch.input_ids.copy_(torch.arange(1, 3 * query_len + 1, dtype=torch.int32))
    assert captured.padded_gather_idx is None
    builder = Glm5NextGDNHostMetadataBuilder.__new__(Glm5NextGDNHostMetadataBuilder)
    builder._pcp_size = 2
    builder._is_pcp_decode_sharded = True
    builder._pcp_gather_indices = torch.empty(64, dtype=torch.int64)
    captured = builder._attach_pcp_permutation(SimpleNamespace(pcp_context=captured)).pcp_context
    assert captured.global_batch.num_tokens == 3 * query_len
    assert captured.padded_gather_idx.numel() == 4 * query_len
    # The global capacity is capped at three requests, so rank padding must
    # never index a fourth request, even during capture.
    assert int(captured.padded_gather_idx.max()) < 3 * query_len
    with (
        patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
    ):
        local = manager.partition_batch(
            batch, BatchExecutionDescriptor(CUDAGraphMode.FULL, 2 * query_len, 2, query_len)
        )
    assert captured.hidden_restore_idx.data_ptr() == manager._hidden_restore_idx.data_ptr()
    live = replace(
        captured,
        global_batch=batch,
        hidden_restore_idx=manager._hidden_restore_idx,
        padded_gather_idx=manager._padded_gather_idx,
    )
    metadata = builder._attach_pcp_permutation(SimpleNamespace(pcp_context=live))
    assert captured.padded_gather_idx.data_ptr() == metadata.pcp_context.padded_gather_idx.data_ptr()
    assert captured.padded_gather_idx.data_ptr() != manager._padded_gather_idx.data_ptr()
    expected_mapping = torch.cat(
        [
            torch.arange(query_len),
            torch.arange(2 * query_len, 3 * query_len),
            torch.arange(query_len, 2 * query_len),
            torch.zeros(query_len, dtype=torch.int64),
        ]
    )
    torch.testing.assert_close(captured.padded_gather_idx, expected_mapping)
    valid_rows = batch.input_ids[captured.padded_gather_idx].view(2, -1)[rank, : local.num_tokens]
    torch.testing.assert_close(local.input_ids[: local.num_tokens], valid_rows)
    gathered = batch.input_ids[captured.padded_gather_idx]
    torch.testing.assert_close(gathered[captured.hidden_restore_idx], batch.input_ids)


class TestPCPConfiguration(TestCase):
    def test_attention_capacity_and_replicated_decode_prefix(self):
        for pcp, dcp, rows, replicated in ((1, 1, 9, 6), (2, 1, 17, 0), (2, 2, 17, 6)):
            with self.subTest(pcp=pcp, dcp=dcp):
                config = _make_pcp_config(CUDAGraphMode.NONE)
                config.parallel_config = ParallelConfig(
                    prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
                )
                config.scheduler_config = SimpleNamespace(max_num_seqs=8)
                # Two prefill segments per request under PCP, plus a padding row.
                self.assertEqual(get_cp_max_num_reqs(config), rows)
                self.assertEqual(
                    get_pcp_num_replicated_tokens(6, config.parallel_config.pcp_shard_decode_requests), replicated
                )

    def test_factory_dispatch_across_supported_modes(self):
        for mode, model, method, pp, dp, dcp in (
            (CUDAGraphMode.NONE, "gqa", None, 1, 1, 1),
            (CUDAGraphMode.PIECEWISE, "dense", "mtp", 1, 2, 1),
            (CUDAGraphMode.FULL_DECODE_ONLY, "sparse", "eagle3", 2, 1, 1),
            (CUDAGraphMode.FULL_AND_PIECEWISE, "dense", "dspark", 1, 2, 1),
            (CUDAGraphMode.FULL_DECODE_ONLY, "hisparse", "dflash", 1, 1, 1),
            (CUDAGraphMode.NONE, "kpool", None, 1, 1, 1),
            (CUDAGraphMode.NONE, "kpool", "mtp", 1, 1, 2),
        ):
            with self.subTest(mode=mode, model=model, method=method, dcp=dcp):
                config = _make_pcp_config(
                    mode, sparse_mla=model not in ("gqa", "dense"), pipeline_parallel_size=pp, data_parallel_size=dp
                )
                config.parallel_config.decode_context_parallel_size = dcp
                config.model_config.use_mla = model != "gqa"
                if method:
                    config.speculative_config = SimpleNamespace(method=method, num_speculative_tokens=3)
                if model == "kpool":
                    config.model_config.hf_text_config.index_kpool = 4
                if model == "hisparse":
                    config.attention_config = SimpleNamespace(hisparse_config={})
                manager = _make_factory_pcp_manager(config, 1, multimodal=model == "kpool")
                self.assertEqual(manager.shard_decode_requests, dcp == 1)
                width = 4 if method else 1
                self.assertEqual(
                    manager.get_num_tokens_for_dispatch(np.full(3, width), np.zeros(3, dtype=bool)),
                    (2 if dcp == 1 else 3) * width,
                )

    def test_factory_rejects_unsupported_configurations(self):
        for option, message in (
            ("encoder", "encoder-decoder"),
            ("lora", "LoRA"),
            ("draft_model", "speculative decoding"),
            ("ngram", "speculative decoding"),
            ("full", "FULL CUDA graphs"),
            ("sparse_full", "FULL CUDA graphs"),
        ):
            with self.subTest(option=option):
                mode = CUDAGraphMode.FULL if option.endswith("full") else CUDAGraphMode.NONE
                config = _make_pcp_config(mode, sparse_mla=option == "sparse_full")
                if option in ("draft_model", "ngram"):
                    config.speculative_config = SimpleNamespace(method=option)
                if option == "lora":
                    config.lora_config = object()
                config.model_config.is_encoder_decoder = option == "encoder"
                with self.assertRaisesRegex(NotImplementedError, message):
                    _make_factory_pcp_manager(config, 0)

    def test_local_buffers_and_global_graph_capacity(self):
        device = torch.device("cpu")
        buffers = AscendInputBuffers(max_num_reqs=7, max_num_tokens=16, device=device)
        for dcp, mode, local_reqs, width, expected in (
            (1, CUDAGraphMode.FULL, 2, 1, 4),
            (1, CUDAGraphMode.FULL, 4, 1, 7),
            (1, CUDAGraphMode.FULL, 4, 4, 4),
            (1, CUDAGraphMode.PIECEWISE, 2, 1, None),
            (2, CUDAGraphMode.FULL, 2, 1, None),
        ):
            with self.subTest(dcp=dcp, mode=mode, local_reqs=local_reqs, width=width):
                config = _make_pcp_config(CUDAGraphMode.FULL_AND_PIECEWISE)
                config.parallel_config.decode_context_parallel_size = dcp
                manager = AscendPCPManager(
                    2, 0, device, shard_decode_requests=dcp == 1, max_num_reqs=7, max_num_tokens=16, dcp_world_size=dcp
                )
                manager.set_runner_state(config, KVCacheConfig(0, [], []), buffers)
                local = manager.input_buffers
                self.assertIsInstance(local, AscendInputBuffers)
                self.assertEqual(local.max_num_reqs, 14)
                self.assertEqual(local.seq_lens_np.shape, (14,))
                self.assertEqual(local.query_start_loc.shape, (15,))
                desc = BatchExecutionDescriptor(mode, local_reqs * width, local_reqs, width)
                self.assertEqual(manager.get_global_graph_num_reqs(desc), expected)


def _make_global_pcp_batch():
    """Build the global batch that is passed into PCPManager.partition_batch."""
    input_buffers = AscendInputBuffers(
        max_num_reqs=4,
        max_num_tokens=32,
        device=torch.device("cpu"),
    )
    base_batch = InputBatch.make_dummy(
        num_reqs=1,
        num_tokens=18,
        input_buffers=input_buffers,
    )
    base_batch.req_ids = ["global-req"]
    base_batch.idx_mapping = torch.tensor([3], dtype=torch.int32)
    base_batch.idx_mapping_np = np.array([3], dtype=np.int32)
    base_batch.expanded_idx_mapping = base_batch.idx_mapping
    base_batch.num_scheduled_tokens = np.array([18], dtype=np.int32)
    base_batch.query_start_loc_np = np.array([0, 18], dtype=np.int32)
    base_batch.query_start_loc.copy_(torch.tensor([0, 18], dtype=torch.int32))
    base_batch.num_computed_tokens_np = np.array([0], dtype=np.int32)
    base_batch.prefill_len_np = np.array([18], dtype=np.int32)
    base_batch.num_computed_prefill_tokens_np = np.array([0], dtype=np.int32)
    base_batch.is_prefilling_np = np.array([True])
    base_batch.seq_lens.copy_(torch.tensor([18], dtype=torch.int32))
    base_batch.seq_lens_cpu_upper_bound = torch.tensor([18], dtype=torch.int32)
    base_batch.input_ids.copy_(torch.arange(18, dtype=torch.int32))
    base_batch.positions.copy_(torch.arange(18, dtype=torch.int64))
    base_batch.is_padding.fill_(False)

    return AscendInputBatch(
        **_input_batch_fields(base_batch),
        seq_lens_np=np.array([18], dtype=np.int32),
        attn_state="global-attn-state",
    )


def test_partition_batch_refreshes_local_ascend_input_batch_metadata():
    """Refresh Ascend metadata after the real PCP local-batch rewrite."""
    global_batch = _make_global_pcp_batch()
    manager = AscendPCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        max_num_reqs=1,
        max_num_tokens=18,
    )
    manager.vllm_config = _make_pcp_config(CUDAGraphMode.NONE)
    local_attn_state = object()

    with (
        # Upstream main (#56888) moved the device copy to async_tensor_h2d and
        # no longer imports prepare_pos_seq_lens / combine_sampled_and_draft_tokens
        # into pcp_manager. Stub only the CPU-incompatible copy;
        # AscendPCPManager.partition_batch and PCPManager.partition_batch both
        # execute unmocked below.
        patch(
            "vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d",
            side_effect=_mock_async_copy_to_cpu,
        ),
        patch(
            "vllm_ascend.worker.v2.pcp_manager.build_attn_state",
            return_value=local_attn_state,
        ) as build_attn_state,
    ):
        result = _partition_batch(
            manager,
            global_batch,
            batch_desc=BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 12, None),
        )

    assert isinstance(result, AscendInputBatch)
    assert result is not global_batch
    assert manager.global_batch is global_batch
    np.testing.assert_array_equal(global_batch.seq_lens_np, np.array([18], dtype=np.int32))
    assert global_batch.attn_state == "global-attn-state"

    # PCP=2 rank 0 owns the head chunk then the tail chunk; the real base
    # implementation produces this canonical local row order and pads to rank
    # 1's size.
    assert result.req_ids == ["global-req", "global-req"]
    np.testing.assert_array_equal(result.idx_mapping_np, np.array([3, 3], dtype=np.int32))
    np.testing.assert_array_equal(result.num_scheduled_tokens, np.array([5, 3], dtype=np.int32))
    np.testing.assert_array_equal(result.query_start_loc_np, np.array([0, 5, 8], dtype=np.int32))
    assert result.num_tokens == 8
    expected_num_tokens_after_padding = 12
    assert result.num_tokens_after_padding == expected_num_tokens_after_padding
    assert torch.equal(result.input_ids[:8], torch.tensor([0, 1, 2, 3, 4, 15, 16, 17], dtype=torch.int32))

    # dataclasses.replace() retains the global Ascend-only fields by default;
    # the override must refresh them from real PCP-local CPU rows.
    expected_seq_lens = np.array([5, 18], dtype=np.int32)
    np.testing.assert_array_equal(result.seq_lens_np, expected_seq_lens)
    assert result.attn_state is local_attn_state
    build_attn_state.assert_called_once()
    args = build_attn_state.call_args.args
    assert args[0] is manager.vllm_config
    np.testing.assert_array_equal(args[1], expected_seq_lens)
    assert args[2] == result.num_reqs
    np.testing.assert_array_equal(args[3], result.num_scheduled_tokens)
    np.testing.assert_array_equal(args[4], result.num_scheduled_tokens)


@pytest.mark.parametrize("pcp_rank,expected_num_tokens", [(0, 1), (1, 0)])
def test_partition_batch_assigns_mla_short_prefill_as_sharded_decode(pcp_rank, expected_num_tokens):
    global_batch = _make_global_pcp_batch()
    global_batch.num_scheduled_tokens = np.array([1], dtype=np.int32)
    global_batch.num_tokens = 1
    global_batch.num_tokens_after_padding = 1
    global_batch.query_start_loc_np = np.array([0, 1], dtype=np.int32)
    global_batch.query_start_loc[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    global_batch.num_computed_tokens_np = np.array([127], dtype=np.int32)
    global_batch.prefill_len_np = np.array([128], dtype=np.int32)
    global_batch.num_computed_prefill_tokens_np = np.array([127], dtype=np.int32)
    global_batch.is_prefilling_np = np.array([True])
    global_batch.has_prefill = True
    global_batch.prefill_runs_as_decode_np = np.array([True])
    global_batch.decode_graph_eligible = True
    global_batch.seq_lens[:1].fill_(128)
    global_batch.seq_lens_cpu_upper_bound = torch.tensor([128], dtype=torch.int32)
    global_batch.seq_lens_np = np.array([128], dtype=np.int32)
    global_batch.positions[:1].fill_(127)
    global_batch.attn_state = "global-decode-state"

    manager = AscendPCPManager(
        pcp_world_size=2,
        pcp_rank=pcp_rank,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        max_num_reqs=1,
        max_num_tokens=4,
    )
    manager.vllm_config = _make_pcp_config(CUDAGraphMode.NONE)

    with (
        patch(
            "vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d",
            side_effect=_mock_async_copy_to_cpu,
        ),
        patch(
            "vllm_ascend.worker.v2.pcp_manager.build_attn_state",
            side_effect=AssertionError("decode-only short prefill must retain the global attention state"),
        ),
    ):
        local_batch = _partition_batch(manager, global_batch)

    assert manager.global_batch is global_batch
    assert global_batch.is_prefilling_np.tolist() == [True]
    assert local_batch.num_tokens == expected_num_tokens
    assert local_batch.is_prefilling_np.tolist() == [True]
    assert local_batch.prefill_runs_as_decode_np.tolist() == [True]
    assert local_batch.decode_graph_eligible is True
    assert local_batch.attn_state == "global-decode-state"


class TestReplicatedDecodeGraph(TestCase):
    def test_padded_tokens_and_request_metadata(self):
        # Both a token-only descriptor and an already request-padded FULL
        # descriptor must lead to the same replay offsets in FULL_DECODE_ONLY.
        for mode, full_desc, width, short_prefill, expected_rows in (
            (CUDAGraphMode.FULL_DECODE_ONLY, False, 1, False, 4),
            (CUDAGraphMode.FULL_DECODE_ONLY, True, 1, False, 4),
            (CUDAGraphMode.FULL_DECODE_ONLY, True, 1, True, 4),
            (CUDAGraphMode.FULL_DECODE_ONLY, True, 3, False, 4),
            (CUDAGraphMode.PIECEWISE, False, 1, False, 3),
        ):
            with self.subTest(mode=mode, full_desc=full_desc, width=width, short_prefill=short_prefill):
                config = _make_pcp_config(mode)
                config.parallel_config.decode_context_parallel_size = 2
                config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=2)
                manager = AscendPCPManager(
                    2, 0, torch.device("cpu"), max_num_reqs=8, max_num_tokens=32, dcp_world_size=2
                )
                manager.vllm_config = config
                batch = _make_policy_batch([width] * 3, [short_prefill] * 3)
                if short_prefill:
                    batch.prefill_runs_as_decode_np = np.ones(3, dtype=bool)
                batch.num_draft_tokens = 3 * (width - 1)
                batch.num_draft_tokens_per_req = np.full(3, width - 1, dtype=np.int32)
                batch.num_tokens_after_padding = 4 * width
                batch.num_reqs_after_padding = 4 if full_desc else 3
                batch.query_start_loc_np = np.arange(expected_rows + 1, dtype=np.int32) * width
                batch.query_start_loc = torch.from_numpy(batch.query_start_loc_np.copy())
                desc = (
                    BatchExecutionDescriptor(CUDAGraphMode.FULL, 4 * width, 4, width)
                    if full_desc
                    else BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 4 * width, None)
                )
                with (
                    patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
                    patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
                ):
                    local = manager.partition_batch(batch, desc)
                self.assertEqual((local.num_reqs, local.num_reqs_after_padding), (3, expected_rows))
                self.assertEqual((local.num_tokens, local.num_tokens_after_padding), (3 * width, 4 * width))
                self.assertEqual(local.query_start_loc.tolist(), list(range(0, (expected_rows + 1) * width, width)))
                self.assertEqual(local.query_start_loc_np.tolist(), local.query_start_loc.tolist())
                lengths = [10 + width] * 3 + [0] * (expected_rows - 3)
                for view in (local.seq_lens, local.seq_lens_np, local.seq_lens_cpu_upper_bound):
                    self.assertEqual(view.tolist(), lengths)
                for field in ("positions", "input_ids"):
                    self.assertEqual(getattr(local, field).tolist(), getattr(batch, field).tolist() + [0] * width)
                self.assertEqual(local.is_padding.tolist(), [False] * (3 * width) + [True] * width)
                self.assertEqual(local.attn_state, batch.attn_state)

    def test_replicated_graph_rejects_oversized_layout(self):
        config = _make_pcp_config(CUDAGraphMode.FULL_DECODE_ONLY)
        config.parallel_config.decode_context_parallel_size = 2
        manager = _make_factory_pcp_manager(config, 0, batch_capacity=32)
        for extent, error in (
            (manager.input_buffers.max_num_reqs + 1, "request count"),
            (manager.input_buffers.max_num_tokens + 1, "token count"),
        ):
            with self.subTest(extent=extent):
                batch = _make_policy_batch([1, 1], [False, False])
                batch.num_tokens_after_padding = extent
                batch.query_start_loc_np = np.arange(extent + 1, dtype=np.int32)
                with (
                    patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
                    self.assertRaisesRegex(RuntimeError, error),
                ):
                    _partition_batch(manager, batch)


def _make_slot_mapping_case(dcp_size, batch_kind, mode, slot_dtype):
    config = _make_pcp_config(CUDAGraphMode.FULL_DECODE_ONLY if mode == CUDAGraphMode.FULL else mode)
    config.parallel_config.decode_context_parallel_size = dcp_size
    # Fixed global token IDs make the expected rank order independent of
    # upstream's PCP partition algorithm. DCP replicates short prefills.
    query_len = 1
    if batch_kind == "mixed":
        batch = _make_policy_batch([1, 32, 3, 1], [False, True, True, False])
        outer = [*range(1, 9), *range(25, 33)]
        inner = list(range(9, 25))
        if dcp_size > 1:
            tokens_by_rank = [[0, 36, *chunk, 33, 34, 35] for chunk in (outer, inner)]
        else:
            tokens_by_rank = [[0, *outer, 33], [36, *inner, 34, 35]]
    elif batch_kind == "empty-owner":
        query_len = 3
        batch = _make_policy_batch([query_len], [False])
        config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=2)
        batch.num_draft_tokens_per_req = np.array([2], dtype=np.int32)
        batch.num_draft_tokens = 2
        tokens_by_rank = [[0, 1, 2], []]
    else:
        batch = _make_policy_batch([1, 1, 1], [False] * 3)
        tokens_by_rank = [[0, 1, 2], [0, 1, 2]] if dcp_size > 1 else [[0, 2], [1]]

    stride = (
        max(map(len, tokens_by_rank))
        if mode == CUDAGraphMode.NONE
        else (32 if batch_kind == "mixed" else 8 * query_len)
    )
    desc = BatchExecutionDescriptor(
        mode,
        stride,
        8 if mode == CUDAGraphMode.FULL else None,
        uniform_token_count=query_len if mode == CUDAGraphMode.FULL else None,
    )
    if mode != CUDAGraphMode.NONE:
        batch.num_tokens_after_padding = max(batch.num_tokens, stride)
    if mode == CUDAGraphMode.FULL:
        batch.num_reqs_after_padding = 8
        batch.query_start_loc_np = np.arange(9, dtype=np.int32) * query_len
        batch.query_start_loc = torch.from_numpy(batch.query_start_loc_np.copy())

    block_tables = _cpu_block_tables(slot_dtype)
    global_slots = torch.stack([torch.arange(batch.num_tokens) + offset for offset in (100, 200)]).to(slot_dtype)

    def compute_slots(idx_mapping, query_start_loc, positions, num_tokens, *, out):
        assert idx_mapping is batch.idx_mapping
        assert query_start_loc is batch.query_start_loc
        assert positions is batch.positions
        assert num_tokens == batch.num_tokens
        out[:, :num_tokens].copy_(global_slots)
        return out[:, :num_tokens]

    block_tables.compute_slot_mappings = compute_slots
    return config, batch, desc, block_tables, global_slots, tokens_by_rank, stride


def _expected_gathered_slots(global_slots, tokens_by_rank, stride):
    expected = global_slots.new_full((global_slots.shape[0], stride * len(tokens_by_rank)), -1)
    seen = set()
    for rank, tokens in enumerate(tokens_by_rank):
        for local_idx, token in enumerate(tokens):
            if token not in seen:
                expected[:, rank * stride + local_idx] = global_slots[:, token]
                seen.add(token)
    return expected


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "dcp_size,mode,batch_kind",
    [
        (1, CUDAGraphMode.NONE, "empty-owner"),
        (1, CUDAGraphMode.PIECEWISE, "mixed"),
        (2, CUDAGraphMode.PIECEWISE, "mixed"),
        (1, CUDAGraphMode.FULL, "decode"),
        (2, CUDAGraphMode.FULL, "decode"),
    ],
)
def test_partition_slot_mappings_and_refresh(dcp_size, mode, batch_kind, slot_dtype):
    config, batch, desc, tables, global_slots, tokens_by_rank, stride = _make_slot_mapping_case(
        dcp_size, batch_kind, mode, slot_dtype
    )
    # Non-monotonic state IDs distinguish request order from physical table rows.
    batch.idx_mapping_np[:] = [7, 3, 5, 1][: batch.num_reqs]
    batch.idx_mapping.copy_(torch.from_numpy(batch.idx_mapping_np))
    expected = _expected_gathered_slots(global_slots, tokens_by_rank, stride)
    for rank, tokens in enumerate(tokens_by_rank):
        # Exercise both constructor binding and the runner's deferred KV cache initialization.
        deferred = rank == 1
        manager = _make_factory_pcp_manager(config, rank, block_tables=None if deferred else tables)
        if deferred:
            assert manager._global_batch_slot_mappings is None
            assert manager._gathered_kv_slot_mappings is None
            manager.set_block_tables(tables)
        assert manager._pad_slot_id.dtype == slot_dtype
        with (
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
            patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        ):
            local = manager.partition_batch(batch, desc)
        assert local.num_tokens == len(tokens)
        torch.testing.assert_close(local.input_ids[: local.num_tokens], batch.input_ids[tokens])
        torch.testing.assert_close(local.positions[: local.num_tokens], batch.positions[tokens])
        assert local.num_tokens_after_padding == stride
        slots = manager.prepare_slot_mappings()
        context = manager.build_attention_context()
        assert context.global_batch is batch
        assert context.local_num_tokens == stride
        assert context.local_token_indices.tolist() == tokens
        assert context.global_slot_mappings.shape == (2, batch.num_tokens_after_padding)
        torch.testing.assert_close(context.global_slot_mappings[:, : batch.num_tokens], global_slots)
        for table, source in zip(context.global_block_tables, tables.input_block_tables, strict=True):
            torch.testing.assert_close(table, source[: batch.num_reqs_after_padding])
        if dcp_size > 1 and batch.has_prefill:
            # Decode rows precede both chunks of the long prefill and the replicated tail.
            assert context.local_to_global_req_indices == (0, 3, 1, 1, 2)
            snapshot = context.global_block_table_num_blocks
            tables.num_blocks.np.fill(0)
            assert snapshot.tolist() == [[7, 3, 5, 1], [15, 11, 13, 9]]
            tables.num_blocks.np[:] = np.arange(16).reshape(2, 8)
        else:
            assert context.local_to_global_req_indices is None
            assert context.global_block_table_num_blocks is None
        torch.testing.assert_close(slots, expected)
        # The indexer consumes the same ordering into caller-owned storage.
        buffer = slots.new_full((slots.shape[1] + 1,), -9)
        ordered = build_pcp_ordered_slot_mapping(global_slots[0], context, buffer)
        torch.testing.assert_close(ordered, expected[0])
        assert ordered.data_ptr() == buffer.data_ptr()
        assert buffer[-1] == -9
        storage_ptr, before_stride = slots.data_ptr(), slots.stride()
        global_ptr = context.global_slot_mappings.data_ptr()
        updated_slots = global_slots.clone()
        updated_slots[:, 0] = -1
        context.global_slot_mappings[:, : batch.num_tokens].copy_(updated_slots)
        manager.refresh_gathered_slot_mappings(slots)
        torch.testing.assert_close(slots, _expected_gathered_slots(updated_slots, tokens_by_rank, stride))
        assert slots.data_ptr() == storage_ptr
        assert slots.stride() == before_stride
        assert manager.build_attention_context().global_slot_mappings.data_ptr() == global_ptr
        external = torch.full_like(slots, -9)
        manager.refresh_gathered_slot_mappings(external)
        torch.testing.assert_close(external, slots)
        dummy = manager.get_dummy_slot_mappings(stride)
        assert dummy.data_ptr() == storage_ptr
        assert dummy.dtype == slot_dtype
        torch.testing.assert_close(dummy, torch.full_like(slots, -1))
        if deferred:
            manager.set_block_tables(None)
            assert manager._global_batch_slot_mappings is None
            assert manager._gathered_kv_slot_mappings is None


def test_eager_dp_keeps_real_local_pcp_slot_stride():
    config, batch, _, tables, global_slots, tokens_by_rank, stride = _make_slot_mapping_case(
        2, "decode", CUDAGraphMode.NONE, torch.int32
    )

    def all_reduce(tensor):
        # The other DP rank has eleven tokens. Without DBO/ubatching, ordinary
        # eager DP retains this rank's three tokens rather than padding to eleven.
        tensor[:, 1] = torch.tensor([11, CUDAGraphMode.NONE.value, 1, 1, 0, 11, 0])

    with (
        patch.object(dp_utils, "should_skip_dp_coordination", return_value=False),
        patch.object(dp_utils, "get_dp_group", return_value=SimpleNamespace(cpu_all_reduce_=all_reduce)),
    ):
        desc, sync = dp_utils.sync_cudagraph_and_dp_padding(
            None,
            BatchExecutionDescriptor(CUDAGraphMode.NONE, 3, None),
            num_tokens=3,
            num_reqs=3,
            uniform_token_count=1,
            dp_size=2,
            dp_rank=0,
            allow_ubatching=False,
        )
    assert desc.num_tokens == batch.num_tokens_after_padding == stride == 3
    assert sync.eager and sync.num_tokens_across_dp.tolist() == [3, 11]
    manager = AscendPCPManager(
        2,
        1,
        torch.device("cpu"),
        max_num_reqs=8,
        max_num_tokens=64,
        block_tables=tables,
        dcp_world_size=2,
    )
    manager.vllm_config = config
    with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
        local = manager.partition_batch(batch, desc)
    assert local.num_tokens_after_padding == stride
    torch.testing.assert_close(
        manager.prepare_slot_mappings(), _expected_gathered_slots(global_slots, tokens_by_rank, stride)
    )


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    "dcp_size,mode,slot_dtype",
    [
        (1, CUDAGraphMode.NONE, torch.int32),
        (1, CUDAGraphMode.PIECEWISE, torch.int64),
        (2, CUDAGraphMode.NONE, torch.int64),
        (2, CUDAGraphMode.PIECEWISE, torch.int32),
    ],
)
def test_engram_refresh_preserves_parent_slot_layout(rank, dcp_size, mode, slot_dtype):
    config, batch, desc, tables, global_slots, tokens_by_rank, stride = _make_slot_mapping_case(
        dcp_size, "mixed", mode, slot_dtype
    )
    manager = _make_factory_pcp_manager(config, rank, block_tables=tables)
    with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
        local = manager.partition_batch(batch, desc)
    slots = manager.prepare_slot_mappings()
    torch.testing.assert_close(slots, _expected_gathered_slots(global_slots, tokens_by_rank, stride))
    original_ptr, original_stride = slots.data_ptr(), slots.stride()
    global_ptr = manager.build_attention_context().global_slot_mappings.data_ptr()
    # Initialize only the replay state; execute Engram's actual prepare_attn
    # branch, its real PCP context builder and its actual refresh call.
    state = object.__new__(engram_state.EngramModelState)
    state.pcp_manager = manager
    state._replay_groups = (2, torch.tensor([0], dtype=torch.int32))
    state._replay_start_np = np.array([0, 10, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    state._replay_start = CpuGpuBuffer(16, dtype=torch.int32, device="cpu", pin_memory=False)
    state._global_replay_start = CpuGpuBuffer(8, dtype=torch.int32, device="cpu", pin_memory=False)
    state.decoder_replay_state = None
    updated = global_slots.clone()
    updated[0, 1:3] = -1
    expected = _expected_gathered_slots(updated, tokens_by_rank, stride)

    def pad_replayed_slots(global_mapping, group_stride, groups, query, positions, replay, window, pad, **kwargs):
        assert global_mapping.data_ptr() == global_ptr
        assert group_stride == global_mapping.stride(0)
        assert query is batch.query_start_loc and positions is batch.positions
        # CPU equivalent of the replay kernel, the only attention-kernel
        # boundary replaced here. Its writes must reach the existing slots.
        for req in range(batch.num_reqs):
            start = int(replay[req])
            if start <= 0:
                continue
            for token in range(int(query[req]), int(query[req + 1])):
                if start <= int(positions[token]) < start + window:
                    global_mapping[groups.long(), token] = pad

    kernel = MagicMock()
    kernel.__getitem__.return_value.side_effect = pad_replayed_slots

    def consume_attn(input_batch, cg_mode, blocks, mapping, *args, **kwargs):
        assert input_batch is local and cg_mode == mode
        assert mapping is slots
        torch.testing.assert_close(mapping, expected)
        return {"slots": mapping}

    with (
        patch.object(engram_state, "_pad_v2_replayed_slots_kernel", kernel),
        patch.object(AscendModelState, "prepare_attn", side_effect=consume_attn),
    ):
        metadata = state.prepare_attn(local, mode, (), slots, [], SimpleNamespace())
    kernel.__getitem__.assert_called_once_with((batch.num_reqs,))
    assert metadata["slots"] is slots
    torch.testing.assert_close(slots, expected)
    assert slots.data_ptr() == original_ptr
    assert slots.stride() == original_stride
    assert manager.build_attention_context().global_slot_mappings.data_ptr() == global_ptr


def test_partition_batch_preserves_fia_dummy_layout() -> None:
    global_batch = _make_global_pcp_batch()
    global_batch.req_ids = ["decode-req"]
    global_batch.num_scheduled_tokens = np.array([1], dtype=np.int32)
    global_batch.num_tokens = 1
    global_batch.num_reqs_after_padding = 2
    global_batch.num_tokens_after_padding = 4
    global_batch.query_start_loc_np = np.array([0, 1, 4], dtype=np.int32)
    global_batch.query_start_loc = torch.tensor(
        [0, 1, 4],
        dtype=torch.int32,
    )
    global_batch.num_computed_tokens_np = np.array([10], dtype=np.int32)
    global_batch.prefill_len_np = np.array([10], dtype=np.int32)
    global_batch.num_computed_prefill_tokens_np = np.array(
        [10],
        dtype=np.int32,
    )
    global_batch.is_prefilling_np = np.array([False])
    global_batch.seq_lens = torch.tensor([11, 999], dtype=torch.int32)
    global_batch.seq_lens_cpu_upper_bound = torch.tensor(
        [11],
        dtype=torch.int32,
    )
    global_batch.input_ids[:4].copy_(torch.tensor([101, 999, 999, 999], dtype=torch.int32))
    global_batch.positions[:4].copy_(torch.tensor([10, 999, 999, 999], dtype=torch.int64))
    global_batch.is_padding[:4].fill_(False)

    manager = AscendPCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        max_num_reqs=2,
        max_num_tokens=4,
    )
    # PIECEWISE pads tokens without padding requests, so the request-shaped
    # metadata must stay at the global batch's request extent.
    manager.vllm_config = _make_pcp_config(
        CUDAGraphMode.PIECEWISE,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    input_buffers = manager.input_buffers
    assert input_buffers is not None
    input_buffers.positions[0] = 10
    input_buffers.seq_lens[0] = 11

    with (
        patch(
            "vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d",
            side_effect=_mock_async_copy_to_cpu,
        ),
        patch(
            "vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d",
            side_effect=_mock_async_copy_to_cpu,
        ),
        patch(
            "vllm_ascend.worker.v2.pcp_manager.build_attn_state",
            return_value=object(),
        ),
    ):
        local_batch = _partition_batch(manager, global_batch)

    assert local_batch.num_reqs == 1
    assert local_batch.num_reqs_after_padding == 2
    assert local_batch.num_tokens == 1
    assert local_batch.num_tokens_after_padding == 4
    expected_query_start_loc = np.array([0, 1, 4], dtype=np.int32)
    np.testing.assert_array_equal(
        local_batch.query_start_loc_np,
        expected_query_start_loc,
    )
    torch.testing.assert_close(
        local_batch.query_start_loc,
        torch.from_numpy(expected_query_start_loc),
    )
    assert local_batch.input_ids.tolist() == [101, 0, 0, 0]
    assert local_batch.positions.tolist() == [10, 0, 0, 0]
    assert local_batch.seq_lens.tolist() == [11, 0]
    np.testing.assert_array_equal(
        local_batch.seq_lens_np,
        np.array([11, 0], dtype=np.int32),
    )
    assert local_batch.seq_lens_cpu_upper_bound.tolist() == [11, 0]
    assert local_batch.is_padding.tolist() == [False, True, True, True]
    assert manager._hidden_restore_idx is not None
    assert manager._hidden_restore_idx[1:4].tolist() == [0, 0, 0]


@pytest.mark.parametrize("pcp_rank", [0, 1])
def test_partition_batch_preserves_speculative_target_inputs(pcp_rank) -> None:
    from vllm_ascend.attention.attention_v1 import AscendAttentionState
    from vllm_ascend.worker.v2.attn_utils import build_attn_state

    config = _make_pcp_config(CUDAGraphMode.NONE)
    config.speculative_config = SimpleNamespace(method="mtp")
    config.model_config.runner_type = "generate"
    config.scheduler_config = SimpleNamespace(enable_chunked_prefill=False)
    buffers = AscendInputBuffers(2, 5, torch.device("cpu"))
    base = InputBatch.make_dummy(2, 5, buffers, max_query_len=3)
    global_batch = AscendInputBatch(**_input_batch_fields(base), seq_lens_np=np.array([12, 23], dtype=np.int32))
    global_batch.is_dummy = False
    global_batch.req_ids = ["spec-a", "spec-b"]
    global_batch.input_ids.copy_(torch.tensor([101, 102, 201, 202, 203], dtype=torch.int32))
    global_batch.positions.copy_(torch.tensor([10, 11, 20, 21, 22], dtype=torch.int64))
    global_batch.num_scheduled_tokens = np.array([2, 3], dtype=np.int32)
    global_batch.query_start_loc_np = np.array([0, 2, 5], dtype=np.int32)
    global_batch.query_start_loc.copy_(torch.tensor([0, 2, 5], dtype=torch.int32))
    global_batch.num_computed_tokens_np = np.array([10, 20], dtype=np.int32)
    global_batch.prefill_len_np = np.array([10, 20], dtype=np.int32)
    global_batch.num_computed_prefill_tokens_np = np.array([10, 20], dtype=np.int32)
    global_batch.is_prefilling_np = np.array([False, False])
    global_batch.has_prefill = False
    global_batch.seq_lens.copy_(torch.tensor([12, 23], dtype=torch.int32))
    global_batch.num_draft_tokens = 3
    global_batch.num_draft_tokens_per_req = np.array([1, 2], dtype=np.int32)
    global_batch.attn_state = build_attn_state(
        config, global_batch.seq_lens_np, 2, global_batch.num_scheduled_tokens, np.ones(2, dtype=np.int32)
    )
    manager = AscendPCPManager(2, pcp_rank, torch.device("cpu"), max_num_reqs=2, max_num_tokens=5)
    manager.vllm_config = config

    with (
        patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        patch("vllm_ascend.worker.v2.pcp_manager.build_attn_state") as recompute,
    ):
        result = _partition_batch(manager, global_batch)

    assert manager.global_batch is global_batch
    assert global_batch.num_draft_tokens == 3
    np.testing.assert_array_equal(global_batch.num_draft_tokens_per_req, np.array([1, 2], dtype=np.int32))
    assert result.req_ids == global_batch.req_ids
    torch.testing.assert_close(result.input_ids, global_batch.input_ids)
    torch.testing.assert_close(result.positions, global_batch.positions)
    np.testing.assert_array_equal(result.num_scheduled_tokens, np.array([2, 3], dtype=np.int32))
    np.testing.assert_array_equal(result.seq_lens_np, np.array([12, 23], dtype=np.int32))
    assert result.num_draft_tokens == 0
    assert result.num_draft_tokens_per_req is None
    assert result.attn_state == global_batch.attn_state == AscendAttentionState.ChunkedPrefill
    recompute.assert_not_called()


def test_request_state_cpu_and_numpy_tokens_share_storage() -> None:
    def init_base_state(
        state,
        max_num_reqs,
        max_model_len,
        max_num_batched_tokens,
        num_speculative_steps,
        vocab_size,
        device,
        use_dense_all_token_ids=False,
    ) -> None:
        state.max_num_reqs = max_num_reqs
        state.num_computed_tokens_np = np.zeros(max_num_reqs, dtype=np.int32)

    with patch.object(
        states_module.RequestState,
        "__init__",
        init_base_state,
    ):
        state = states_module.AscendRequestState(
            max_num_reqs=2,
            max_model_len=16,
            max_num_batched_tokens=16,
            num_speculative_steps=1,
            vocab_size=32,
            device=torch.device("cpu"),
        )

    assert state.num_computed_tokens_cpu.data_ptr() == state.num_computed_tokens_np.ctypes.data
    state.num_computed_tokens_np[0] = 17
    assert state.num_computed_tokens_cpu[0].item() == 17
    state.num_computed_tokens_cpu[1] = 23
    assert state.num_computed_tokens_np[1] == 23


class TestPCPSampling(TestCase):
    def test_restore_across_padding_and_draft_layouts(self):
        for padded, draft_pcp, strided in (
            (False, None, False),
            (True, None, True),
            (True, 1, False),
            (True, 2, True),
        ):
            with self.subTest(padded=padded, draft_pcp=draft_pcp, strided=strided):
                config = _make_pcp_config(CUDAGraphMode.NONE, pipeline_parallel_size=2)
                if draft_pcp:
                    config.speculative_config = SimpleNamespace(
                        method="eagle3" if draft_pcp == 2 else "dspark", num_speculative_tokens=3
                    )
                manager = _make_factory_pcp_manager(config, 0)
                if draft_pcp:
                    draft_config = _make_pcp_config(CUDAGraphMode.NONE)
                    draft_config.parallel_config.prefill_context_parallel_size = draft_pcp
                    manager.set_speculator(SimpleNamespace(draft_attn_layer_names=set(), vllm_config=draft_config))
                batch = _make_policy_batch([1] * 6, [False] * 6)
                batch.is_dummy = False
                if padded:
                    batch.num_tokens_after_padding = 8
                    batch.query_start_loc_np = np.arange(9, dtype=np.int32)
                    batch.query_start_loc = torch.from_numpy(batch.query_start_loc_np.copy())
                with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
                    local = _partition_batch(manager, batch)
                hidden = torch.arange(24).reshape(3, 8)[:, ::2]
                if not strided:
                    hidden = hidden.contiguous()
                self.assertEqual(local.num_tokens, len(hidden))
                aux = [hidden + 1000] if draft_pcp else None

                def gather(value, dim, hidden=hidden):
                    self.assertTrue(value.is_contiguous())
                    if hidden.is_contiguous() and value[0, 0] == 0:
                        self.assertEqual(value.data_ptr(), hidden.data_ptr())
                    return torch.cat([value, value + 100], dim=dim)

                with patch(
                    "vllm.v1.worker.gpu.pcp_manager.get_pcp_group", return_value=SimpleNamespace(all_gather=gather)
                ):
                    restored, restored_aux, sampling = manager.restore_for_sampling(hidden, aux)
                # Decode requests alternate between the two ranks.
                expected = torch.stack([hidden, hidden + 100], dim=1).flatten(0, 1)
                if padded and not draft_pcp:
                    expected = torch.cat([expected, hidden.new_zeros((2, 4))])
                torch.testing.assert_close(restored, expected)
                self.assertEqual(sampling.num_tokens_after_padding, len(expected))
                self.assertEqual(sampling.query_start_loc.tolist(), list(range(len(expected) + 1)))
                self.assertEqual(sampling.query_start_loc_np.tolist(), sampling.query_start_loc.tolist())
                self.assertIs(manager.global_batch, batch)
                self.assertEqual(batch.num_tokens_after_padding, 8 if padded else 6)
                self.assertEqual(batch.query_start_loc.tolist(), list(range(batch.num_tokens_after_padding + 1)))
                if draft_pcp == 1:
                    torch.testing.assert_close(restored_aux[0], expected + 1000)
                else:
                    self.assertIs(restored_aux, aux)


def test_main2main_v2_overrides_accept_new_upstream_keywords() -> None:
    """Lock the keyword contracts added by vLLM #53694 and #53869."""
    # vLLM #60754 renamed `dp_sync` -> `dp_sync_state` on main.
    dp_sync_param = "dp_sync_state"
    for speculator_cls in (
        AscendTargetDependentARSpeculator,
        AscendDFlashSpeculator,
        AscendDSparkSpeculator,
    ):
        assert dp_sync_param in signature(speculator_cls.propose).parameters
    assert "pcp_manager" in signature(ModelAclGraphManager.capture).parameters


@pytest.mark.parametrize("pcp_rank", [0, 1])
@pytest.mark.parametrize("has_stale_batch", [False, True])
def test_dummy_attention_context_uses_current_batch(pcp_rank, has_stale_batch):
    manager = AscendPCPManager(2, pcp_rank, torch.device("cpu"))
    # Exercise the replicated dummy layout explicitly.
    manager.vllm_config = _make_pcp_config(
        CUDAGraphMode.NONE,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    saved_batch = _make_global_pcp_batch() if has_stale_batch else None
    manager._global_batch = saved_batch
    manager._hidden_restore_idx = torch.tensor([99]) if has_stale_batch else None
    saved_indices = manager._hidden_restore_idx
    manager._block_tables = SimpleNamespace(gather_block_tables=MagicMock())
    manager._global_batch_slot_mappings = torch.full((2, 32), 99, dtype=torch.int64)
    dummy = _make_policy_batch([2, 4], [True, True])
    dummy.is_dummy = True
    dummy.num_tokens = 4  # Exercise padding: the layout stride must still be 6.
    block_tables = (torch.zeros((2, 1), dtype=torch.int32),) * 2
    slot_mappings = torch.arange(24, dtype=torch.int64).reshape(2, 12)

    context = manager.build_attention_context(dummy, block_tables, slot_mappings)

    assert context.global_batch is dummy
    assert context.global_block_tables is block_tables
    start = pcp_rank * 6
    torch.testing.assert_close(context.global_slot_mappings, slot_mappings[:, start : start + 6])
    gathered_hidden = torch.arange(12).reshape(12, 1)
    torch.testing.assert_close(gathered_hidden[context.hidden_restore_idx], gathered_hidden[start : start + 6])
    assert manager._global_batch is saved_batch
    assert manager._hidden_restore_idx is saved_indices
    manager._block_tables.gather_block_tables.assert_not_called()


@pytest.mark.parametrize("query_len", [1, 4])
def test_hisparse_sharded_dummy_preserves_local_request_states(query_len):
    config = _make_pcp_config(CUDAGraphMode.FULL_DECODE_ONLY)
    config.attention_config = SimpleNamespace(hisparse_config={})
    manager = _make_factory_pcp_manager(config, 0)
    manager.global_input_buffers = AscendInputBuffers(8, 64, torch.device("cpu"))
    manager._block_tables = SimpleNamespace(get_dummy_block_tables=MagicMock(return_value=()))
    manager._global_batch_slot_mappings = torch.empty(1, 64, dtype=torch.int64)
    local_buffers = AscendInputBuffers(8, 64, torch.device("cpu"))
    with (
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch("vllm_ascend.worker.v2.pcp_manager.update_cos_sin"),
    ):
        dummy = AscendInputBatch.make_dummy(2, 2 * query_len, local_buffers, max_query_len=query_len)
        context = manager.build_attention_context(dummy, (), manager._global_batch_slot_mappings)
    assert context.local_request_state_indices is dummy.idx_mapping
    assert context.global_batch.num_reqs == 4
    assert context.local_num_tokens == 2 * query_len


def test_sharded_dummy_and_replay_share_the_restore_buffer():
    device = torch.device("cpu")
    manager = AscendPCPManager(2, 0, device, max_num_reqs=4, max_num_tokens=4)
    manager.global_input_buffers = AscendInputBuffers(4, 4, device)
    manager._global_batch_slot_mappings = torch.empty((1, 4), dtype=torch.long)
    manager._block_tables = SimpleNamespace(
        get_dummy_block_tables=lambda num_reqs: (torch.zeros((num_reqs, 1), dtype=torch.int32),)
    )

    with (
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch("vllm_ascend.worker.v2.pcp_manager.update_cos_sin"),
    ):
        local_batch = AscendInputBatch.make_dummy(2, 2, manager.input_buffers)
        capture = manager._build_sharded_dummy_attention_context(local_batch, query_len=1)

    torch.testing.assert_close(capture.hidden_restore_idx, torch.arange(4))
    manager._hidden_restore_idx = torch.tensor([2, 0])
    manager._pad_hidden_restore_idx(SimpleNamespace(num_tokens=2, num_tokens_after_padding=4))

    assert capture.hidden_restore_idx.data_ptr() == manager._hidden_restore_idx.data_ptr()
    torch.testing.assert_close(capture.hidden_restore_idx, torch.tensor([2, 0, 0, 0]))


def _make_startup_prefill_runner(num_tokens, pcp_rank):
    """Keep real runner/PCP methods while substituting CPU-owned KV storage."""
    sizes = (32, 128)
    num_blocks = 1 + sum((num_tokens + size - 1) // size for size in sizes)
    tables = tuple(torch.full((4, num_tokens), 9, dtype=torch.int32) for _ in sizes)
    block_tables = SimpleNamespace(
        cp_interleave=1,
        num_kv_cache_groups=len(sizes),
        block_sizes=sizes,
        input_block_tables=tables,
        slot_mappings=torch.full((len(sizes), num_tokens), 99, dtype=torch.int32),
    )
    inputs = AscendInputBuffers(4, num_tokens, torch.device("cpu"))
    inputs.input_ids.fill_(5)
    inputs.positions.fill_(7)
    inputs.is_padding.fill_(True)
    groups = [SimpleNamespace(block_size=size, layer_names=[str(i)]) for i, size in enumerate(sizes)]
    cache = torch.arange(num_blocks * 4, dtype=torch.int32).reshape(num_blocks, 4)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pcp_shard_decode_requests=True),
        model_config=SimpleNamespace(runner_type="generate"),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        req_states=SimpleNamespace(req_id_to_index={}),
        execute_model_state=None,
        max_num_tokens=num_tokens,
        max_model_len=num_tokens,
        model_config=SimpleNamespace(get_vocab_size=lambda: 257),
        model_state=SimpleNamespace(
            attn_metadata=object(), pcp_context=object(), block_tables=object(), slot_mappings=object()
        ),
        kv_cache_config=SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=groups),
        compilation_config=SimpleNamespace(
            static_forward_context={str(i): SimpleNamespace(kv_cache=cache) for i in range(len(sizes))}
        ),
        attn_groups=[],
        block_tables=block_tables,
        input_buffers=inputs,
    )
    runner._prepare_w2a8_prefill_batch = lambda batch: NPUModelRunner._prepare_w2a8_prefill_batch(runner, batch)
    manager = AscendPCPManager(
        4,
        pcp_rank,
        runner.device,
        shard_decode_requests=True,
        max_num_reqs=4,
        max_num_tokens=num_tokens,
        block_tables=block_tables,
        moe_gathers_tokens=True,
    )
    manager.set_runner_state(config, runner.kv_cache_config, inputs)
    runner.pcp_manager = manager
    return runner, cache


@pytest.mark.parametrize("num_tokens", [8192, 8193, 3, 1])
@pytest.mark.parametrize("failure_stage", [None, "partition", "metadata"])
def test_w2a8_startup_prefill_partitions_valid_kv_and_restores_owners(num_tokens, failure_stage):
    """Exercise W2A8 borrowing -> real PCP partition -> actual DSA slot slicing.

    Each token must retain its position and exactly one non-null cache writer;
    merely expanding the old dummy slot tensor cannot satisfy these assertions.
    """
    local_positions, local_token_ids, written_slots = [], [], []
    for rank in range(4):
        runner, cache = _make_startup_prefill_runner(num_tokens, rank)
        manager = runner.pcp_manager
        # A prior completed batch may still own these persistent PCP views even
        # though the runner has no active requests. Preserve both owner and data.
        with (
            patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        ):
            previous_batch = AscendInputBatch.make_dummy(1, min(num_tokens, 3), runner.input_buffers)
            manager.partition_batch(previous_batch, BatchExecutionDescriptor(CUDAGraphMode.NONE, 3, None))
        owners = vars(manager).copy()
        null_page = cache[0].clone()
        persistent = [
            *runner.block_tables.input_block_tables,
            runner.block_tables.slot_mappings,
            *(value for value in vars(runner.input_buffers).values() if isinstance(value, torch.Tensor)),
            *(value for value in vars(manager.input_buffers).values() if isinstance(value, torch.Tensor)),
            *(value for value in owners.values() if isinstance(value, torch.Tensor)),
        ]
        original = [tensor.clone() for tensor in persistent]
        old_metadata = runner.model_state.attn_metadata
        old_context = runner.model_state.pcp_context
        old_tables = runner.model_state.block_tables
        old_slots = runner.model_state.slot_mappings
        expected_error = (
            pytest.raises(RuntimeError, match="injected warmup failure") if failure_stage else nullcontext()
        )
        with (
            patch("vllm_ascend.worker.v2.model_runner.torch.npu.synchronize"),
            patch("vllm_ascend.worker.v2.model_runner.get_group_layout", side_effect=lambda group: group),
            patch("vllm_ascend.worker.v2.model_runner.update_cos_sin"),
            patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
            patch("vllm_ascend.worker.v2.pcp_manager.update_cos_sin"),
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
            expected_error,
            NPUModelRunner._w2a8_prefill_warmup(runner, num_tokens) as warmed_tokens,
        ):
            assert warmed_tokens == num_tokens
            dummy = AscendInputBatch.make_dummy(1, warmed_tokens, runner.input_buffers)
            local = manager.prepare_inputs_for_capture_or_profile(dummy)
            assert dummy.is_dummy and not local.is_dummy
            assert manager.global_batch.has_prefill and not manager.global_batch.is_dummy
            assert manager.global_batch.num_computed_tokens_np.tolist() == [0]
            width = (num_tokens + 7) // 8
            expected_positions = [
                token
                for chunk in (rank, 7 - rank)
                for token in range(chunk * width, min((chunk + 1) * width, num_tokens))
            ]
            assert local.num_tokens == len(expected_positions)
            assert local.positions[: local.num_tokens].tolist() == expected_positions
            assert local.input_ids[: local.num_tokens].tolist() == [token % 257 for token in expected_positions]
            if num_tokens == 8192:
                assert local.num_tokens_after_padding == 2048
            if not expected_positions:
                assert not local.seq_lens.any()
            if failure_stage == "partition":
                raise RuntimeError("injected warmup failure")

            tables, gathered = NPUModelRunner.prepare_dummy_attn(runner, local)
            context = manager.build_attention_context(local, tables, gathered)
            builder = SimpleNamespace(
                _pcp_world_size=4,
                _pcp_rank=rank,
                _is_decode_sharded=True,
                _hidden_restore_idx_buffer=torch.empty(num_tokens, dtype=torch.int64),
            )
            context = AscendDSAPCPMetadataBuilder._prepare_graph_pcp_context(builder, context, full_graph_mode=False)
            assert (context.global_slot_mappings >= 0).all()
            runner.model_state.pcp_context = context
            runner.model_state.attn_metadata = "startup"
            runner.model_state.block_tables = tables
            runner.model_state.slot_mappings = gathered
            assert context.global_batch is manager.global_batch
            assert context.local_num_tokens == local.num_tokens_after_padding
            assert gathered.shape[1] == 4 * local.num_tokens_after_padding
            torch.testing.assert_close(gathered[0] >= 0, ~local.is_padding)
            first = 1
            rank_slots = []
            for group_id, size in enumerate(runner.block_tables.block_sizes):
                torch.testing.assert_close(tables[group_id], context.global_block_tables[group_id][local.idx_mapping])
                common = SimpleNamespace(
                    num_input_tokens=local.num_tokens_after_padding,
                    slot_mapping=gathered[group_id],
                    replace=lambda **kwargs: SimpleNamespace(**kwargs),
                )
                metadata = AscendDSAPCPMetadataBuilder._build_local_common_attn_metadata(
                    builder, context, common, group_id, True
                )
                expected_slots = torch.full_like(metadata.slot_mapping, -1)
                expected_slots[: local.num_tokens] = torch.tensor(expected_positions, dtype=torch.int32) + first * size
                torch.testing.assert_close(metadata.slot_mapping, expected_slots)
                rank_slots.append(metadata.slot_mapping[metadata.slot_mapping >= 0].clone())
                # Model cache writes use only the borrowed non-null pages.
                cache[metadata.slot_mapping[metadata.slot_mapping >= 0].long() // size] = rank + 100
                first += (num_tokens + size - 1) // size
            local_positions.append(local.positions.clone())
            local_token_ids.append(local.input_ids.clone())
            written_slots.append(rank_slots)
            restore_indices = context.hidden_restore_idx.clone()
            if failure_stage == "metadata":
                raise RuntimeError("injected warmup failure")

        assert all(getattr(manager, name) is value for name, value in owners.items())
        assert manager._startup_prefill_scope is None
        assert runner.model_state.attn_metadata is old_metadata
        assert runner.model_state.pcp_context is old_context
        assert runner.model_state.block_tables is old_tables
        assert runner.model_state.slot_mappings is old_slots
        assert runner.execute_model_state is None and not runner._w2a8_prefill_warmup_active
        torch.testing.assert_close(cache[0], null_page)
        for actual, expected in zip(persistent, original):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
            ordinary = AscendInputBatch.make_dummy(1, min(num_tokens, 3), runner.input_buffers)
        staged = manager.prepare_inputs_for_capture_or_profile(ordinary)
        assert staged.is_dummy and staged.num_tokens == ordinary.num_tokens
        assert manager._global_batch is owners["_global_batch"]
        assert manager._local_batch is owners["_local_batch"]
        assert (manager.get_dummy_slot_mappings(staged.num_tokens_after_padding) == -1).all()
    if failure_stage != "partition":
        torch.testing.assert_close(torch.cat(local_positions)[restore_indices], torch.arange(num_tokens))
        torch.testing.assert_close(
            torch.cat(local_token_ids)[restore_indices], torch.arange(num_tokens, dtype=torch.int32) % 257
        )
        first = 1
        for group_id, size in enumerate((32, 128)):
            actual_slots = torch.cat([slots[group_id] for slots in written_slots]).sort().values
            torch.testing.assert_close(actual_slots, torch.arange(num_tokens, dtype=torch.int32) + first * size)
            first += (num_tokens + size - 1) // size


@pytest.mark.parametrize("invalid_scope", ["capacity", "nested", "input_layout"])
def test_startup_prefill_scope_rejects_invalid_layout_without_changing_owners(invalid_scope):
    runner, _ = _make_startup_prefill_runner(8, 0)
    manager = runner.pcp_manager
    owners = vars(manager).copy()
    kwargs = dict(
        block_tables=tuple(table[:1] for table in runner.block_tables.input_block_tables),
        slot_mappings=runner.block_tables.slot_mappings,
        prepare_batch=runner._prepare_w2a8_prefill_batch,
    )
    if invalid_scope == "capacity":
        kwargs["slot_mappings"] = torch.ones((2, 9), dtype=torch.int32)
        with pytest.raises(ValueError, match="input capacity"), manager.startup_prefill_warmup(**kwargs):
            pytest.fail("invalid capacity must fail before entering the warmup scope")
    elif invalid_scope == "nested":
        with manager.startup_prefill_warmup(**kwargs):
            active = manager._startup_prefill_scope
            with pytest.raises(RuntimeError, match="cannot be nested"), manager.startup_prefill_warmup(**kwargs):
                pytest.fail("nested startup scopes must fail before changing owners")
            assert manager._startup_prefill_scope is active
    else:
        with (
            patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
            pytest.raises(ValueError, match="borrowed global KV layout"),
            manager.startup_prefill_warmup(**kwargs),
        ):
            wrong_batch = AscendInputBatch.make_dummy(1, 4, runner.input_buffers)
            manager.prepare_inputs_for_capture_or_profile(wrong_batch)
    assert manager._startup_prefill_scope is None
    assert all(getattr(manager, name) is value for name, value in owners.items())


@pytest.mark.parametrize("pcp_rank", [0, 7])
def test_speculative_decode_keeps_draft_tokens_on_pcp_ranks(pcp_rank):
    computed = 127
    batch = _make_global_pcp_batch()
    batch.num_tokens = batch.num_tokens_after_padding = 4
    batch.num_scheduled_tokens = np.array([4], dtype=np.int32)
    batch.query_start_loc_np = np.array([0, 4], dtype=np.int32)
    batch.query_start_loc.copy_(torch.tensor([0, 4], dtype=torch.int32))
    batch.num_computed_tokens_np = np.array([computed], dtype=np.int32)
    batch.prefill_len_np = np.array([computed], dtype=np.int32)
    batch.num_computed_prefill_tokens_np = np.array([computed], dtype=np.int32)
    batch.is_prefilling_np = np.array([False])
    batch.input_ids = torch.tensor([101, 0, 0, 0], dtype=torch.int32)
    batch.positions = torch.arange(computed, computed + 4, dtype=torch.int64)
    batch.is_padding = torch.zeros(4, dtype=torch.bool)
    batch.num_draft_tokens = 3
    batch.num_draft_tokens_per_req = np.array([3], dtype=np.int32)
    manager = AscendPCPManager(8, pcp_rank, torch.device("cpu"), max_num_reqs=1, max_num_tokens=32)
    manager.vllm_config = _make_pcp_config(CUDAGraphMode.FULL_DECODE_ONLY)
    manager.vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    with (
        patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        patch("vllm_ascend.worker.v2.pcp_manager.build_attn_state"),
    ):
        local = _partition_batch(manager, batch)
    assert manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np) == 4
    # Replicated layouts keep the target verification tokens on every rank.
    assert local.num_tokens == 4
    assert local.req_ids == batch.req_ids
    assert batch.num_draft_tokens_per_req.tolist() == [3]
    assert batch.num_draft_tokens == 3
    assert local.num_draft_tokens_per_req is None
    assert local.num_draft_tokens == 0
    assert local.input_ids.tolist() == batch.input_ids.tolist()
    assert local.positions.tolist() == batch.positions.tolist()
    assert local.is_prefilling_np.tolist() == [False]
    assert manager._hidden_restore_idx[:4].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("num_prefill_tokens", [1, 3, 7])
def test_short_prefill_uses_decode_request_ownership(num_prefill_tokens):
    manager = AscendPCPManager(8, 0, torch.device("cpu"), shard_decode_requests=True)
    manager.vllm_config = _make_pcp_config(CUDAGraphMode.NONE)
    manager.vllm_config.parallel_config.prefill_context_parallel_size = 8
    counts = np.array([4, 4, 4, num_prefill_tokens], dtype=np.int32)
    prefilling = np.array([False, False, False, True])
    draft_tokens = np.array([3, 3, 3, num_prefill_tokens - 1], dtype=np.int32)
    batch_state = vllm_model_runner.BatchReqState(
        req_ids=[f"req-{index}" for index in range(4)],
        num_scheduled_tokens=counts,
        num_tokens=int(counts.sum()),
        num_draft_tokens_np=draft_tokens,
        idx_mapping_np=np.arange(4, dtype=np.intp),
        prefill_len_np=np.array([4, 4, 4, 128], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([4, 4, 4, 127], dtype=np.int32),
        is_prefilling_np=prefilling,
        has_prefill=True,
        max_seq_len_np=None,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=False,
    )
    batch_state = manager.prepare_pcp_batch_req_state(batch_state)
    manager.set_dispatch_batch_req_state(batch_state)
    assert batch_state.prefill_runs_as_decode_np.tolist() == [False, False, False, True]
    assert batch_state.decode_graph_eligible
    assert manager.get_num_tokens_for_dispatch(counts, prefilling) == max(4, num_prefill_tokens)


@pytest.mark.parametrize("next_step", ["dummy", "decode", "fresh", "dcp"])
def test_pcp_short_prefill_dispatch_mask_does_not_leak_between_steps(next_step):
    manager = AscendPCPManager(2, 0, torch.device("cpu"), shard_decode_requests=True)
    manager.vllm_config = _make_pcp_config(CUDAGraphMode.NONE)
    batch_state = vllm_model_runner.BatchReqState(
        req_ids=["tail", "decode"],
        num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
        num_tokens=2,
        num_draft_tokens_np=None,
        idx_mapping_np=np.arange(2, dtype=np.intp),
        prefill_len_np=np.array([128, 128], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([127, 128], dtype=np.int32),
        is_prefilling_np=np.array([True, False]),
        has_prefill=True,
        max_seq_len_np=None,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=False,
    )
    classified = manager.prepare_pcp_batch_req_state(batch_state)
    np.testing.assert_array_equal(classified.prefill_runs_as_decode_np, [True, False])
    assert manager._dispatch_prefill_runs_as_decode_np is None
    manager.set_dispatch_batch_req_state(classified)

    if next_step == "dummy":
        batch_state = None
    elif next_step == "decode":
        batch_state = batch_state._replace(is_prefilling_np=np.array([False, False]), has_prefill=False)
    elif next_step == "fresh":
        batch_state = batch_state._replace(num_computed_prefill_tokens_np=np.array([0, 128], dtype=np.int32))
    elif next_step == "dcp":
        manager.vllm_config.parallel_config.decode_context_parallel_size = 2
        manager.shard_decode_requests = False

    result = manager.prepare_pcp_batch_req_state(batch_state)
    assert result is batch_state
    manager.set_dispatch_batch_req_state(result)
    assert manager._dispatch_prefill_runs_as_decode_np is None
    if result is not None:
        assert result.prefill_runs_as_decode_np is None
        assert result.decode_graph_eligible is False
    if next_step == "fresh":
        assert manager.get_num_tokens_for_dispatch(result.num_scheduled_tokens, result.is_prefilling_np) == 2


def test_dispatch_rejects_override_with_different_request_shape():
    manager = AscendPCPManager(2, 0, torch.device("cpu"), shard_decode_requests=True)
    manager.set_dispatch_batch_req_state(SimpleNamespace(prefill_runs_as_decode_np=np.array([True, False, False])))

    with pytest.raises(RuntimeError, match="Prefill-as-decode mask must match the request phase mask"):
        manager.get_num_tokens_for_dispatch(np.array([1, 1]), np.array([True, False]))


def _hook_manager() -> AscendPCPManager:
    manager = AscendPCPManager.__new__(AscendPCPManager)
    manager.vllm_config = SimpleNamespace(
        parallel_config=ParallelConfig(prefill_context_parallel_size=2),
        speculative_config=SimpleNamespace(method="mtp"),
    )
    manager._staged_draft_inputs = None
    manager._sampling_global_batch = None
    manager.draft_prefill_batch = None
    return manager


@pytest.mark.parametrize("use_sampling_batch", [True, False])
def test_prepare_draft_prefill_accepts_unpadded_sampling_batch(use_sampling_batch: bool) -> None:
    manager = _hook_manager()
    manager._global_batch = object()
    manager._sampling_global_batch = object()
    batch = manager._sampling_global_batch if use_sampling_batch else object()
    input_ids = torch.arange(4)
    with patch.object(PCPManager, "prepare_draft_prefill") as parent:
        manager.prepare_draft_prefill(batch, input_ids)
    expected = manager._global_batch if use_sampling_batch else batch
    parent.assert_called_once_with(expected, input_ids)


@pytest.mark.parametrize("draft_pcp_size", [1, 2], ids=["replicated", "sharded"])
def test_is_target_attn_groups_excludes_draft_only_groups(draft_pcp_size) -> None:
    manager = _hook_manager()
    group = lambda *names: SimpleNamespace(layer_names=list(names))  # noqa: E731
    # Before a speculator is set, every group is a target group.
    assert manager.is_target_attn_groups([[group("mtp.layers.0")]])
    speculator = SimpleNamespace(
        draft_attn_layer_names={"mtp.layers.0"},
        vllm_config=SimpleNamespace(parallel_config=ParallelConfig(prefill_context_parallel_size=draft_pcp_size)),
    )
    manager.set_speculator(speculator)
    assert manager._is_draft_prefill_sharded == (draft_pcp_size > 1)
    # Target forwards and draft prefill capture use (possibly filtered) target groups.
    assert manager.is_target_attn_groups([[group("model.layers.0", "mtp.layers.0")], [group("model.layers.1")]])
    assert manager.is_target_attn_groups([[group("model.layers.1")]])
    # Draft decode metadata covers draft-only layers on the global batch.
    assert not manager.is_target_attn_groups([[group("mtp.layers.0")]])


def _get_draft_input_buffers(manager, buffers, num_tokens):
    """Both supported upstream versions return the MoE padding mask."""
    return manager.get_draft_input_buffers(buffers, num_tokens)[0]


def test_sharded_draft_prefill_handoff_across_pcp_ranks() -> None:
    """partition -> target -> restore_for_sampling -> draft prefill hooks.

    Two PCP ranks run the real upstream partition. The fake target and draft
    emit each token's global position, so restoration must recover the global
    order, and the staged draft inputs must be exactly the rank-local tokens.
    """
    world = 2
    managers, local_batches = [], []
    for rank in range(world):
        manager = AscendPCPManager(world, rank, torch.device("cpu"), max_num_reqs=4, max_num_tokens=32)
        manager.vllm_config = _make_pcp_config(CUDAGraphMode.NONE, speculative_config=SimpleNamespace(method="mtp"))
        global_batch = _make_global_pcp_batch()
        global_batch.is_dummy = False
        with (
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
            patch("vllm_ascend.worker.v2.pcp_manager.build_attn_state"),
        ):
            local_batches.append(_partition_batch(manager, global_batch))
        managers.append(manager)
    num_local_padded = local_batches[0].num_tokens_after_padding
    assert all(batch.num_tokens_after_padding == num_local_padded for batch in local_batches)

    def gather_from(per_rank):
        return SimpleNamespace(all_gather=lambda tensor, dim=0: torch.cat(per_rank, dim=0))

    # Target forward: hidden row = global position (padding rows are -1).
    target_hidden = [
        torch.where(batch.is_padding[:num_local_padded], -1, batch.positions[:num_local_padded]).float()[:, None]
        for batch in local_batches
    ]
    sampling_batches = []
    with patch("vllm.v1.worker.gpu.pcp_manager.get_pcp_group", return_value=gather_from(target_hidden)):
        for manager, hidden in zip(managers, target_hidden):
            restored, _, batch = manager.restore_for_sampling(hidden, None)
            assert restored[:, 0].tolist() == list(range(18))
            sampling_batches.append(batch)

    draft_outputs = []
    staged_buffers = []
    for manager, batch, local in zip(managers, sampling_batches, local_batches):
        # Upstream propose: global draft inputs, then rank-local prefill.
        buffers = AscendInputBuffers(max_num_reqs=4, max_num_tokens=32, device=torch.device("cpu"))
        buffers.input_ids[:18].copy_(torch.arange(1000, 1018, dtype=buffers.input_ids.dtype))
        buffers.positions[:18].copy_(torch.arange(18, dtype=buffers.positions.dtype))
        assert _get_draft_input_buffers(manager, buffers, 18) is buffers
        global_ids, global_positions = buffers.input_ids.clone(), buffers.positions.clone()
        global_padding = buffers.is_padding.clone()
        ids_ptr = buffers.input_ids.data_ptr()
        manager.prepare_draft_prefill(batch, buffers.input_ids[: batch.num_tokens_after_padding])
        assert manager.draft_prefill_batch is local
        assert manager.draft_prefill_batch.num_tokens_after_padding == num_local_padded
        staged = _get_draft_input_buffers(manager, buffers, num_local_padded)
        assert staged is buffers
        assert staged.input_ids.data_ptr() == ids_ptr
        assert torch.equal(staged.is_padding[:num_local_padded], local.is_padding[:num_local_padded])
        real = ~local.is_padding[:num_local_padded]
        assert (staged.input_ids[:num_local_padded][real] - 1000).tolist() == (
            local.positions[:num_local_padded][real].tolist()
        )
        assert staged.positions[:num_local_padded].tolist() == local.positions[:num_local_padded].tolist()
        draft_outputs.append(staged.input_ids[:num_local_padded].float()[:, None].clone())
        staged_buffers.append((buffers, global_ids, global_positions, global_padding))

    with patch("vllm.v1.worker.gpu.pcp_manager.get_pcp_group", return_value=gather_from(draft_outputs)):
        for manager, output, (buffers, global_ids, global_positions, global_padding) in zip(
            managers, draft_outputs, staged_buffers
        ):
            last, hidden = manager.restore_draft_prefill(output, output)
            assert last is hidden
            assert last[:, 0].tolist() == [float(1000 + i) for i in range(18)]
            assert manager.draft_prefill_batch is None
            # Draft decode reads the global positions again after prefill.
            assert torch.equal(buffers.input_ids, global_ids)
            assert torch.equal(buffers.positions, global_positions)
            assert torch.equal(buffers.is_padding, global_padding)
            assert manager._staged_draft_inputs is None


@pytest.mark.parametrize(
    ("dcp_size", "num_reqs"),
    [(2, 2), (1, 3)],
    ids=["pcp2_dcp2_replicated", "pcp2_dcp1_nonuniform_dummy"],
)
def test_draft_prefill_capture_accepts_draft_slot_mappings(dcp_size: int, num_reqs: int):
    """Draft-prefill capture stages its dummy through the PCP manager.

    The capture builds a target-group PCP context. Without the manager its
    slots would come from BlockTables as [G, T], which the dummy context
    path (replicated DCP>1 decode, or a non-uniform PIECEWISE dummy) views
    as [G, PCP, T] and fails on.
    """
    vllm_config = _make_pcp_config(CUDAGraphMode.PIECEWISE, speculative_config=SimpleNamespace(method="mtp"))
    vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    manager = _make_factory_pcp_manager(vllm_config, 0, batch_capacity=16)
    manager._draft_layer_names = frozenset({"draft.attn"})
    manager._local_block_tables = (torch.full((8, 4), 7, dtype=torch.int32),)
    manager._gathered_kv_slot_mappings = torch.full((1, 32), 5, dtype=torch.int64)
    state = AscendModelState.__new__(AscendModelState)
    state.pcp_manager = manager
    state.prepare_attn = lambda batch, _mode, tables, slots, groups, _kv, for_capture: (
        manager.build_attention_context(batch, tables, slots) if manager.is_target_attn_groups(groups) else None
    )
    target_attn_groups = [[SimpleNamespace(layer_names=["target.attn"])]]
    target_input_buffers = AscendInputBuffers(max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu"))
    # The runner's BlockTables would hand out [G, T] dummy slots.
    block_tables = SimpleNamespace(cp_size=1, get_dummy_block_tables=MagicMock(), get_dummy_slot_mappings=MagicMock())
    graph_manager = AutoRegressiveAclGraphManager.__new__(AutoRegressiveAclGraphManager)
    graph_manager.is_draft_model_prefill = True
    graph_manager.speculator = None
    graph_manager.max_num_reqs = 4
    graph_manager.vllm_config = vllm_config
    forward_fn = MagicMock()
    desc = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 8, num_reqs)

    def capture_one(self, create_forward_fn, progress_bar_desc):
        create_forward_fn(desc, False)(CUDAGraphMode.PIECEWISE)

    with (
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch.object(aclgraph_module, "communicator_switch", nullcontext),
        patch.object(aclgraph_module, "model_capture_wrapper", lambda *_: nullcontext()),
        patch.object(aclgraph_module.CudaGraphManager, "capture", capture_one),
        patch.object(cudagraph_utils, "build_slot_mappings_by_layer", side_effect=lambda slots, _: slots),
    ):
        graph_manager.capture(
            forward_fn,
            state,
            target_input_buffers,
            block_tables,
            target_attn_groups,
            None,
            pcp_manager=manager,
        )

    block_tables.get_dummy_slot_mappings.assert_not_called()
    block_tables.get_dummy_block_tables.assert_not_called()
    num_reqs_arg, num_tokens_arg, context, slot_mappings, num_tokens_across_dp, cg_mode = forward_fn.call_args.args
    assert (num_reqs_arg, num_tokens_arg, num_tokens_across_dp, cg_mode) == (
        num_reqs,
        8,
        None,
        CUDAGraphMode.PIECEWISE,
    )
    assert slot_mappings.shape == (1, 16)
    assert context.global_slot_mappings.shape == (1, 8)
    assert context.global_block_tables[0].data_ptr() == manager._local_block_tables[0].data_ptr()


@pytest.mark.parametrize("kernel_block_size", [128, 640])
def test_pcp_global_table_uses_attention_group_mapping(kernel_block_size):
    raw = torch.tensor([[7, 11, 0], [9, 0, 0]], dtype=torch.int32)
    counts = torch.tensor([[2, 1], [1, 0]], dtype=torch.int32)
    factor = 640 // kernel_block_size
    spec = MLAAttentionSpec(block_size=640, num_kv_heads=1, head_size=8, dtype=torch.float16)
    group = AttentionGroup(
        backend=AscendMLABackend,
        layer_names=["layer.0"],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        kernel_block_size=kernel_block_size if factor > 1 else None,
        kernel_block_table=torch.empty((1, 4, 3 * factor), dtype=torch.int32),
        kernel_block_offsets=torch.arange(factor, dtype=torch.int32),
    )
    context = AscendPCPAttentionContext(
        global_batch=_make_policy_batch([1, 1], [False, False]),
        global_block_tables=(raw, raw.clone()),
        global_slot_mappings=torch.empty(0),
        hidden_restore_idx=torch.empty(0),
        global_block_table_num_blocks=counts,
    )

    view = context.for_attention_group(group)

    expected = (raw.unsqueeze(-1) * factor + torch.arange(factor, dtype=torch.int32)).flatten(1)
    torch.testing.assert_close(view.global_block_tables[0], expected)
    torch.testing.assert_close(view.global_block_table_num_blocks[0], counts[0] * factor)
    torch.testing.assert_close(view.global_block_table_num_blocks[1], counts[1])
    torch.testing.assert_close(context.global_block_tables[0], raw)
    torch.testing.assert_close(context.global_block_table_num_blocks, counts)
    if factor == 1:
        assert view is context
        return
    assert view.global_block_tables[0].data_ptr() != group.kernel_block_table.data_ptr()
    # Updating local metadata must not overwrite the global dictionary.
    group.map_to_kernel_block_table(raw[1:])
    torch.testing.assert_close(view.global_block_tables[0], expected)
    # Fresh step contexts share storage and start from Manager counts again.
    second = replace(context, global_block_tables=(raw[:1], raw[:1]), global_block_table_num_blocks=counts[:, :1])
    refreshed = second.for_attention_group(group)
    assert refreshed.global_block_tables[0].data_ptr() == view.global_block_tables[0].data_ptr()
    torch.testing.assert_close(refreshed.global_block_table_num_blocks[0], counts[0, :1] * factor)

    without_counts = replace(context, global_block_table_num_blocks=None).for_attention_group(group)
    assert without_counts.global_block_table_num_blocks is None
    torch.testing.assert_close(without_counts.global_block_tables[0], expected)
    for shape in ((5, 3), (2, 4)):
        oversized = replace(context, global_block_tables=(raw.new_zeros(shape),))
        with pytest.raises(RuntimeError, match="mapping capacity"):
            oversized.for_attention_group(group)

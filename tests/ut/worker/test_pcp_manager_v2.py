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
from unittest.mock import MagicMock, call, patch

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
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers, set_dummy_context
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.context_parallel.common_cp import (
    build_pcp_ordered_slot_mapping,
    get_cp_max_num_reqs,
    get_pcp_num_replicated_tokens,
)
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFAPCPDCPMetadataBuilder
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.models.deepseek_v41.engram import model_state as engram_state
from vllm_ascend.models.glm5next.kda import Glm5NextGDNHostMetadataBuilder
from vllm_ascend.worker.v2 import states as states_module
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext, AscendPCPManager
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.dspine.speculator import AscendDSpineSpeculator
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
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


def _make_policy_batch(counts, prefilling, *, computed=10):
    counts = np.array(counts, dtype=np.int32)
    computed = np.broadcast_to(np.asarray(computed, dtype=np.int32), counts.shape).copy()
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
    batch.num_computed_tokens_np = computed
    batch.is_prefilling_np = np.array(prefilling, dtype=np.bool_)
    batch.num_computed_prefill_tokens_np = computed.copy()
    batch.prefill_len_np = computed + np.where(batch.is_prefilling_np, counts, 0)
    batch.is_padding.fill_(False)
    batch.has_prefill = bool(batch.is_prefilling_np.any())
    batch.seq_lens.copy_(torch.from_numpy(counts + computed))
    batch.seq_lens_cpu_upper_bound = torch.from_numpy(counts + computed)
    batch.input_ids.copy_(torch.arange(batch.num_tokens, dtype=torch.int32) + 100)
    batch.positions.copy_(
        torch.from_numpy(np.concatenate([np.arange(n) + start for start, n in zip(computed, counts, strict=True)]))
    )
    return AscendInputBatch(**_input_batch_fields(batch), seq_lens_np=counts + computed, attn_state="global-state")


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


@pytest.mark.parametrize("length", [1, 3, 8, 16, 17, 23, 24, 225, 226])
def test_dcp_prefill_matches_upstream_pcp_partition(length):
    config = _make_pcp_config(CUDAGraphMode.NONE)
    config.parallel_config = ParallelConfig(prefill_context_parallel_size=8, decode_context_parallel_size=8)
    batch = _make_policy_batch([length], [True])
    batch.prefill_len_np = batch.seq_lens_np.copy()
    # DCP must follow the installed PCP partitioner, including its tail policy.
    pcp = PCPManager(8, 0, torch.device("cpu"), shard_decode_requests=True)
    inputs = batch.num_scheduled_tokens, batch.is_prefilling_np
    peak = pcp.get_num_tokens_for_dispatch(*inputs)
    for rank in range(8):
        manager = _make_factory_pcp_manager(config, rank, batch_capacity=length)
        assert manager.get_num_tokens_for_dispatch(*inputs) == peak
        with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
            local = _partition_batch(manager, batch)
        rows = [i for _, start, size in pcp._iter_rank_chunks(rank, *inputs) for i in range(start, start + size)]
        assert local.num_tokens_after_padding == peak
        assert local.num_tokens == len(rows)
        torch.testing.assert_close(local.input_ids[: local.num_tokens], batch.input_ids[rows])
        if rows:
            assert min(local.num_scheduled_tokens) > 0
        else:
            assert not local.seq_lens.any()
            assert not local.input_ids.any()


def test_dcp_short_prefill_partition_restores_mixed_batch_and_writes_kv_once():
    config = _make_pcp_config(CUDAGraphMode.NONE)
    config.parallel_config = ParallelConfig(prefill_context_parallel_size=8, decode_context_parallel_size=8)
    # Replicate only decode, regardless of how upstream splits the prefill tails.
    batch = _make_policy_batch([1, 23, 225], [False, True, True])
    local_ids = []
    prefill_ids = []
    for rank in range(8):
        manager = _make_factory_pcp_manager(
            config, rank, batch_capacity=batch.num_tokens, block_tables=_cpu_block_tables(capacity=batch.num_tokens)
        )
        with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
            local = _partition_batch(manager, batch)
        assert local.input_ids[0] == batch.input_ids[0]
        assert local.num_tokens_after_padding == manager.get_num_tokens_for_dispatch(
            batch.num_scheduled_tokens, batch.is_prefilling_np
        )
        rows = manager.build_attention_context().local_token_indices
        torch.testing.assert_close(local.positions[: local.num_tokens], batch.positions[rows])
        local_ids.append(local.input_ids.clone())
        prefill_ids.append(local.input_ids[1 : local.num_tokens])

    torch.testing.assert_close(torch.cat(prefill_ids).sort().values, batch.input_ids[1:])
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
        np.testing.assert_array_equal(dummy.seq_lens_np, [query_len, query_len])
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


def test_make_dummy_accepts_upstream_input_buffers():
    buffers = InputBuffers(max_num_reqs=4, max_num_tokens=8, device=torch.device("cpu"))

    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(2, 4, buffers)

    np.testing.assert_array_equal(batch.seq_lens_np, [2, 2])
    np.testing.assert_array_equal(batch.seq_lens_np, batch.seq_lens_cpu_upper_bound.numpy())
    torch.testing.assert_close(batch.seq_lens, torch.tensor([2, 2], dtype=torch.int32))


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
                self.assertEqual(local.max_num_reqs, 14)
                self.assertEqual(local.query_start_loc.shape, (15,))
                desc = BatchExecutionDescriptor(mode, local_reqs * width, local_reqs, width)
                shape = (expected, expected * width) if expected is not None else None
                self.assertEqual(manager.get_global_graph_shape(desc), shape)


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
    global_batch = _make_policy_batch([1], [True], computed=127)
    global_batch.prefill_runs_as_decode_np = np.array([True])
    global_batch.decode_graph_eligible = True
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

    with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", _mock_async_copy_to_cpu):
        local_batch = _partition_batch(manager, global_batch)

    assert manager.global_batch is global_batch
    assert global_batch.is_prefilling_np.tolist() == [True]
    assert local_batch.num_tokens == expected_num_tokens
    assert local_batch.is_prefilling_np.tolist() == [True]
    assert local_batch.prefill_runs_as_decode_np.tolist() == [True]
    assert local_batch.decode_graph_eligible is True
    assert local_batch.attn_state == "global-decode-state"


@pytest.mark.parametrize("counts", [[1, 1], [2, 2], [6, 2]])
def test_replicated_graph_request_capacity_comes_from_descriptor(counts):
    """Zero retained drafts must not turn variable graph slots into token slots."""
    manager, batch, desc = _make_adaptive_pcp_batch(counts, [8, 8], [False, False], 2, CUDAGraphMode.FULL_DECODE_ONLY)
    with (
        patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
    ):
        local = manager.partition_batch(batch, desc)
    assert local.num_reqs_after_padding == desc.num_reqs == 4
    assert local.num_tokens_after_padding == desc.num_tokens == 8
    assert local.query_start_loc[:3].tolist() == [0, counts[0], sum(counts)]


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
    # upstream's PCP partition algorithm. DCP replicates only the two decode rows.
    query_len = 1
    if batch_kind == "mixed":
        batch = _make_policy_batch([1, 32, 3, 1], [False, True, True, False])
        outer = [*range(1, 9), *range(25, 33)]
        inner = list(range(9, 25))
        if dcp_size > 1:
            tokens_by_rank = [[0, 36, *outer, 33], [0, 36, *inner, 34, 35]]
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
            # Decode rows precede both chunks of the long prefill and the short prefill.
            assert context.local_to_global_req_indices == (0, 3, 1, 1, 2) + (2,) * rank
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


class TestReplicatedSpeculativeDecode(TestCase):
    def test_replicated_verification_preserves_inputs_and_draft_counts(self):
        from vllm_ascend.attention.attention_v1 import AscendAttentionState
        from vllm_ascend.worker.v2.attn_utils import build_attn_state

        for size, mode, counts, starts, ids in (
            (2, CUDAGraphMode.NONE, [2, 3], [10, 20], [101, 102, 201, 202, 203]),
            (8, CUDAGraphMode.FULL_DECODE_ONLY, [4], [127], [101, 0, 0, 0]),
        ):
            config = _make_pcp_config(mode, speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3))
            config.parallel_config.prefill_context_parallel_size = size
            config.scheduler_config = SimpleNamespace(enable_chunked_prefill=False)
            batch = _make_policy_batch(counts, [False] * len(counts), computed=starts)
            batch.is_dummy = False
            batch.input_ids.copy_(torch.tensor(ids, dtype=torch.int32))
            drafts = np.array(counts, dtype=np.int32) - 1
            batch.num_draft_tokens = int(drafts.sum())
            batch.num_draft_tokens_per_req = drafts.copy()
            batch.attn_state = build_attn_state(
                config, batch.seq_lens_np, len(counts), batch.num_scheduled_tokens, np.ones(len(counts), dtype=np.int32)
            )
            for rank in (0, size - 1):
                with (
                    self.subTest(size=size, rank=rank),
                    patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", _mock_async_copy_to_cpu),
                ):
                    manager = AscendPCPManager(
                        size, rank, torch.device("cpu"), max_num_reqs=len(counts), max_num_tokens=len(ids)
                    )
                    manager.set_block_tables(_cpu_block_tables())
                    manager.vllm_config = config
                    local = _partition_batch(manager, batch)
                    self.assertIs(manager.global_batch, batch)
                    self.assertEqual(
                        manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np),
                        len(ids),
                    )
                    self.assertEqual(local.num_tokens, len(ids))
                    self.assertEqual(local.req_ids, batch.req_ids)
                    self.assertEqual(local.input_ids.tolist(), ids)
                    torch.testing.assert_close(local.positions, batch.positions)
                    np.testing.assert_array_equal(local.num_scheduled_tokens, counts)
                    np.testing.assert_array_equal(local.seq_lens_np, np.add(starts, counts))
                    self.assertFalse(local.is_prefilling_np.any())
                    self.assertEqual(batch.num_draft_tokens, 3)
                    np.testing.assert_array_equal(batch.num_draft_tokens_per_req, drafts)
                    # Ascend restores the target verification width on every PCP
                    # rank; v0.36.0's upstream partition resets it, so the
                    # manager copies it back from the global batch.
                    self.assertEqual(local.num_draft_tokens, batch.num_draft_tokens)
                    np.testing.assert_array_equal(local.num_draft_tokens_per_req, drafts)
                    self.assertEqual(local.attn_state, batch.attn_state)
                    self.assertEqual(local.attn_state, AscendAttentionState.ChunkedPrefill)
                    self.assertEqual(
                        manager.build_attention_context().hidden_restore_idx.tolist(), list(range(len(ids)))
                    )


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
        for padded, speculator_cls, method, strided in (
            (False, None, None, False),
            (True, None, None, True),
            (True, AscendDFlashSpeculator, "dflash", False),
            (True, AscendDFlash2Speculator, "dflash", True),
            (True, AscendDSparkSpeculator, "dspark", True),
            (True, AscendDSpineSpeculator, "dflash", False),
            (True, AscendEagleSpeculator, "eagle3", True),
            (True, AscendMTPSpeculator, "mtp", False),
        ):
            with self.subTest(padded=padded, speculator=speculator_cls, strided=strided):
                config = _make_pcp_config(CUDAGraphMode.NONE, pipeline_parallel_size=2)
                if method:
                    config.speculative_config = SimpleNamespace(method=method, num_speculative_tokens=3)
                manager = _make_factory_pcp_manager(config, 0)
                if speculator_cls:
                    # Target and draft have the same physical PCP group in every case.
                    speculator = speculator_cls.__new__(speculator_cls)
                    speculator.vllm_config = config
                    speculator.draft_attn_layer_names = {"draft.attn"}
                    manager.set_speculator(speculator)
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
                aux = [hidden + 1000] if method else None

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
                if padded and not method:
                    expected = torch.cat([expected, hidden.new_zeros((2, 4))])
                torch.testing.assert_close(restored, expected)
                self.assertEqual(sampling.num_tokens_after_padding, len(expected))
                self.assertEqual(sampling.query_start_loc.tolist(), list(range(len(expected) + 1)))
                self.assertEqual(sampling.query_start_loc_np.tolist(), sampling.query_start_loc.tolist())
                self.assertIs(manager.global_batch, batch)
                self.assertEqual(batch.num_tokens_after_padding, 8 if padded else 6)
                self.assertEqual(batch.query_start_loc.tolist(), list(range(batch.num_tokens_after_padding + 1)))
                if method in ("dflash", "dspark"):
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


@pytest.mark.parametrize(
    "tokens,local_reqs,expected",
    [(4, 4, (8, 8)), (11, 8, (8, 22)), (24, 8, (8, 48)), (32, 8, (8, 48))],
)
def test_sharded_adaptive_graph_capacity_matches_dummy_capture(tokens, local_reqs, expected):
    device = torch.device("cpu")
    manager = AscendPCPManager(2, 0, device, max_num_reqs=8, max_num_tokens=64, shard_decode_requests=True)
    manager.vllm_config = _make_pcp_config(
        CUDAGraphMode.FULL_DECODE_ONLY, speculative_config=SimpleNamespace(enable_adaptive_verification=True)
    )
    manager.global_input_buffers = AscendInputBuffers(8, 64, device)
    manager._global_batch_slot_mappings = torch.empty((1, 64), dtype=torch.long)
    manager._block_tables = SimpleNamespace(get_dummy_block_tables=MagicMock(return_value=()))
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, tokens, local_reqs, max_query_len=6)
    assert manager.get_global_graph_shape(desc) == expected
    with (
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch("vllm_ascend.worker.v2.pcp_manager.update_cos_sin"),
    ):
        local = AscendInputBatch.make_dummy(local_reqs, tokens, manager.input_buffers, max_query_len=6)
        context = manager.build_attention_context(local, (), manager._global_batch_slot_mappings)
    assert (context.global_batch.num_reqs_after_padding, context.global_batch.num_tokens_after_padding) == expected
    assert context.hidden_restore_idx.numel() == expected[1]
    assert (context.global_slot_mappings == -1).all()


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


class TestShortPrefillDispatch(TestCase):
    @staticmethod
    def batch(counts, computed, prefilling, drafts=None):
        counts = np.array(counts, dtype=np.int32)
        computed = np.array(computed, dtype=np.int32)
        prefilling = np.array(prefilling, dtype=bool)
        return vllm_model_runner.BatchReqState(
            req_ids=[f"req-{i}" for i in range(len(counts))],
            num_scheduled_tokens=counts,
            num_tokens=int(counts.sum()),
            num_draft_tokens_np=None if drafts is None else np.array(drafts, dtype=np.int32),
            idx_mapping_np=np.arange(len(counts), dtype=np.intp),
            prefill_len_np=computed + np.where(prefilling, counts if drafts is None else 1, 0),
            num_computed_prefill_tokens_np=computed,
            is_prefilling_np=prefilling,
            has_prefill=bool(prefilling.any()),
            max_seq_len_np=None,
            prefill_runs_as_decode_np=None,
            decode_graph_eligible=False,
        )

    def test_cached_tail_uses_decode_ownership_without_changing_request_phase(self):
        manager = AscendPCPManager(8, 0, torch.device("cpu"), shard_decode_requests=True)
        manager.vllm_config = _make_pcp_config(CUDAGraphMode.NONE)
        manager.vllm_config.parallel_config.prefill_context_parallel_size = 8
        for tail in (1, 3, 7):
            with self.subTest(tail=tail):
                batch = self.batch([4, 4, 4, tail], [4, 4, 4, 127], [False, False, False, True], [3, 3, 3, tail - 1])
                classified = manager.prepare_pcp_batch_req_state(batch)
                self.assertEqual(classified.prefill_runs_as_decode_np.tolist(), [False, False, False, True])
                self.assertEqual(classified.is_prefilling_np.tolist(), [False, False, False, True])
                self.assertTrue(classified.decode_graph_eligible)
                manager.set_dispatch_batch_req_state(classified)
                self.assertEqual(
                    manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np),
                    max(4, tail),
                )

    def test_pd_recompute_replicates_cached_tail_with_draft_tokens(self):
        config = _make_pcp_config(CUDAGraphMode.NONE)
        config.parallel_config = ParallelConfig(prefill_context_parallel_size=8, decode_context_parallel_size=8)
        manager = _make_factory_pcp_manager(config, 0)
        for tail in (1, 3, 7):
            with self.subTest(tail=tail):
                batch = self.batch([4, 4, 4, tail], [4, 4, 4, 127], [False, False, False, True], [3, 3, 3, tail - 1])
                with patch(
                    "vllm_ascend.worker.v2.pcp_manager.is_pd_decode_recompute_scheduler_enabled", return_value=True
                ):
                    classified = manager.prepare_pcp_batch_req_state(batch)
                self.assertEqual(classified.prefill_runs_as_decode_np.tolist(), [False, False, False, True])
                self.assertEqual(classified.is_prefilling_np.tolist(), [False, False, False, True])
                self.assertTrue(classified.decode_graph_eligible)
                manager.set_dispatch_batch_req_state(classified)
                self.assertEqual(
                    manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np),
                    batch.num_tokens,
                )

    def test_dispatch_uses_only_the_published_batch(self):
        batch = self.batch([1, 1], [127, 128], [True, False])
        for step, next_batch in (
            ("dummy", None),
            ("decode", self.batch([1, 1], [128, 128], [False, False])),
            ("fresh", self.batch([1, 1], [0, 128], [True, False])),
            ("multi_token", self.batch([2, 1], [126, 128], [True, False])),
            ("dcp", batch),
        ):
            with self.subTest(step=step):
                manager = AscendPCPManager(2, 0, torch.device("cpu"), shard_decode_requests=True)
                manager.vllm_config = _make_pcp_config(CUDAGraphMode.NONE)
                probe = (batch.num_scheduled_tokens, batch.is_prefilling_np)
                classified = manager.prepare_pcp_batch_req_state(batch)
                self.assertEqual(classified.prefill_runs_as_decode_np.tolist(), [True, False])
                # Until publication, the first rank receives both the prefill chunk and decode.
                self.assertEqual(manager.get_num_tokens_for_dispatch(*probe), 2)
                manager.set_dispatch_batch_req_state(classified)
                self.assertEqual(manager.get_num_tokens_for_dispatch(*probe), 1)
                if step == "dcp":
                    manager.vllm_config.parallel_config.decode_context_parallel_size = 2
                    manager.shard_decode_requests = False
                result = manager.prepare_pcp_batch_req_state(next_batch)
                self.assertIs(result, next_batch)
                if result is not None:
                    self.assertIsNone(result.prefill_runs_as_decode_np)
                    self.assertFalse(result.decode_graph_eligible)
                manager.set_dispatch_batch_req_state(result)
                # A stale two-request mask would either change sizing or reject a new request count.
                self.assertEqual(manager.get_num_tokens_for_dispatch(*probe), 2)
                self.assertEqual(manager.get_num_tokens_for_dispatch(np.array([1]), np.array([True])), 1)

    def test_partial_tail_batch_cannot_use_decode_graph_or_a_different_dispatch_shape(self):
        manager = AscendPCPManager(2, 0, torch.device("cpu"), shard_decode_requests=True)
        batch = self.batch([1, 2, 1], [127, 126, 0], [True, True, True])
        classified = manager.prepare_pcp_batch_req_state(batch)
        self.assertEqual(classified.prefill_runs_as_decode_np.tolist(), [True, False, False])
        self.assertFalse(classified.decode_graph_eligible)
        manager.set_dispatch_batch_req_state(classified)
        with self.assertRaisesRegex(RuntimeError, "Prefill-as-decode mask must match the request phase mask"):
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


def test_is_target_attn_groups_excludes_draft_only_groups() -> None:
    manager = _hook_manager()
    group = lambda *names: SimpleNamespace(layer_names=list(names))  # noqa: E731
    # Before a speculator is set, every group is a target group.
    assert manager.is_target_attn_groups([[group("mtp.layers.0")]])
    speculator = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    speculator.draft_attn_layer_names = {"mtp.layers.0"}
    speculator.vllm_config = manager.vllm_config
    manager.set_speculator(speculator)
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


@pytest.mark.parametrize(
    "widths,pcp_size,expected_peak",
    [
        ([6, 1, 6, 1], 2, 7),  # round-robin would need 12 rows on rank 0
        ([4, 4, 2, 2], 2, 6),  # keep round-robin when already balanced
        ([1, 1, 1], 4, 1),  # zero budget and an empty rank
        ([6, 6, 6], 2, 12),  # full budget
        ([6, 5, 2, 1, 1], 2, 8),
    ],
)
def test_sharded_adaptive_dispatch_preserves_rows_and_balances_real_widths(widths, pcp_size, expected_peak):
    n = len(widths)
    upper = [6] * n
    manager, batch, _ = _make_adaptive_pcp_batch(widths, upper, [False] * n, pcp_size, CUDAGraphMode.NONE)
    manager.shard_decode_requests = True
    state = SimpleNamespace(
        num_scheduled_tokens=batch.num_scheduled_tokens,
        num_draft_tokens_np=batch.num_draft_tokens_per_req,
        num_tokens=batch.num_tokens,
        is_prefilling_np=batch.is_prefilling_np,
    )
    budget = sum(widths) - n
    partial = 0 < budget < sum(upper) - n
    admitted = MagicMock()
    admitted.wait.return_value = np.asarray(widths, dtype=np.int32) - 1
    allocation = (batch.cu_num_logits, batch.query_start_loc, budget, admitted if partial else None)
    manager.set_sharded_adaptive_dispatch(state, batch.idx_mapping, allocation)
    assert manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np) == expected_peak
    assert admitted.wait.call_count == int(partial)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, max(4, expected_peak + 1), 4, max_query_len=6)
    assert manager.get_global_graph_shape(desc) == (8, min(pcp_size * desc.num_tokens, 48))
    rows = []
    seen = []
    for rank in range(pcp_size):
        manager.pcp_rank = rank
        with (
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
            patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        ):
            local = manager.partition_batch(batch, desc)
        rows.append(local.input_ids.clone())
        ids = [batch.req_ids.index(r) for r in local.req_ids] if local.num_tokens else []
        assert len(ids) <= (n + pcp_size - 1) // pcp_size
        assert ids == sorted(ids)
        seen.extend(ids)
        assert local.query_start_loc_np[-1] == desc.num_tokens
        np.testing.assert_array_equal(np.diff(local.query_start_loc_np)[: len(ids)], [widths[i] for i in ids])
        np.testing.assert_array_equal(local.query_start_loc.numpy(), local.query_start_loc_np)
        assert local.is_padding[local.num_tokens :].all()
        if not local.num_tokens:
            assert not local.seq_lens.any()
    assert sorted(seen) == list(range(n))
    assert manager._gathered_kv_write_mask.sum() == sum(widths)
    torch.testing.assert_close(torch.cat(rows)[manager._hidden_restore_idx], batch.input_ids)
    np.testing.assert_array_equal(batch.num_scheduled_tokens, upper)
    assert admitted.wait.call_count == int(partial)


def test_sharded_adaptive_mixed_prefill_uses_actual_decode_lengths():
    manager, batch, _ = _make_adaptive_pcp_batch([5, 2, 12], [6, 6, 12], [False, False, True], 2, CUDAGraphMode.NONE)
    manager.shard_decode_requests = True
    manager.kv_cache_config = None
    state = SimpleNamespace(
        num_scheduled_tokens=batch.num_scheduled_tokens,
        num_draft_tokens_np=batch.num_draft_tokens_per_req,
        num_tokens=batch.num_tokens,
        is_prefilling_np=batch.is_prefilling_np,
    )
    admitted = SimpleNamespace(wait=lambda: np.array([4, 1, 0], dtype=np.int32))
    allocation = (batch.cu_num_logits, batch.query_start_loc, 5, admitted)
    manager.set_sharded_adaptive_dispatch(state, batch.idx_mapping, allocation)
    assert manager.sharded_av.chunks_by_rank is None
    peak = manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np)
    assert peak == 11  # Five decode tokens and two prefill chunks of three.
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, peak, None)
    for rank, width in enumerate([5, 2]):
        manager.pcp_rank = rank
        with (
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
            patch("vllm_ascend.worker.v2.pcp_manager.build_attn_state", return_value=batch.attn_state),
        ):
            local = manager.partition_batch(batch, desc)
        assert local.num_tokens == width + 6
        assert local.req_ids[0] == batch.req_ids[rank]
        assert local.num_scheduled_tokens[0] == width


def test_sharded_adaptive_partial_budget_requires_valid_counts():
    manager, batch, _ = _make_adaptive_pcp_batch([2, 3], [6, 6], [False, False], 2, CUDAGraphMode.NONE)
    manager.shard_decode_requests = True
    state = SimpleNamespace(
        num_scheduled_tokens=batch.num_scheduled_tokens,
        num_draft_tokens_np=batch.num_draft_tokens_per_req,
        num_tokens=batch.num_tokens,
        is_prefilling_np=batch.is_prefilling_np,
    )
    allocation = (batch.cu_num_logits, batch.query_start_loc, 3)
    with pytest.raises(RuntimeError, match="admitted draft counts"):
        manager.set_sharded_adaptive_dispatch(state, batch.idx_mapping, (*allocation, None))
    invalid = SimpleNamespace(wait=lambda: np.array([-1, 4], dtype=np.int32))
    with pytest.raises(ValueError, match="per-request"):
        manager.set_sharded_adaptive_dispatch(state, batch.idx_mapping, (*allocation, invalid))
    assert manager.sharded_av is None


def _update_adaptive_dispatch(manager, batch, num_tokens=None):
    manager.set_adaptive_dispatch(
        num_tokens_after_av=batch.num_tokens if num_tokens is None else num_tokens,
        num_scheduled_tokens=batch.num_scheduled_tokens,
        num_draft_tokens=batch.num_draft_tokens_per_req,
        is_prefilling=batch.is_prefilling_np,
    )


def _make_adaptive_pcp_batch(counts, upper, prefilling, pcp_size, graph_mode):
    """Build real query rows with independent scheduling bounds and graph padding."""
    counts = np.asarray(counts, dtype=np.int32)
    upper = np.asarray(upper, dtype=np.int32)
    prefilling = np.asarray(prefilling, dtype=np.bool_)
    num_reqs = counts.size
    num_tokens = int(counts.sum())
    buffers = AscendInputBuffers(8, 64, torch.device("cpu"))
    base = InputBatch.make_dummy(num_reqs, num_tokens, buffers, max_query_len=int(counts.max()))
    batch = AscendInputBatch(
        **{f.name: getattr(base, f.name) for f in fields(InputBatch)}, seq_lens_np=np.zeros(num_reqs, dtype=np.int32)
    )
    config = _make_pcp_config(graph_mode)
    config.model_config.use_mla = False
    config.speculative_config = SimpleNamespace(method="eagle3", enable_adaptive_verification=True)
    config.parallel_config.prefill_context_parallel_size = pcp_size
    manager = AscendPCPManager(pcp_size, 0, torch.device("cpu"), max_num_reqs=8, max_num_tokens=64)
    manager.vllm_config = config
    manager.global_input_buffers = buffers
    batch.is_dummy = False
    batch.req_ids = [f"request-{i}" for i in range(num_reqs)]
    batch.num_scheduled_tokens = upper.copy()
    batch.num_computed_tokens_np = np.arange(1, num_reqs + 1, dtype=np.int32) * 10
    batch.prefill_len_np = batch.num_computed_tokens_np + np.where(prefilling, counts, 0)
    batch.num_computed_prefill_tokens_np = batch.num_computed_tokens_np.copy()
    batch.is_prefilling_np = prefilling
    batch.has_prefill = bool(prefilling.any())
    batch.attn_state = 0
    batch.num_draft_tokens_per_req = np.where(prefilling, 0, upper - 1)
    batch.num_draft_tokens = int(np.where(prefilling, 0, counts - 1).sum())
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, num_tokens, None)
    token_capacity, request_capacity = num_tokens, num_reqs
    if graph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
        token_capacity, request_capacity = ((num_tokens + 7) // 8) * 8, max(num_reqs, 4)
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, token_capacity, request_capacity, max_query_len=8)
    batch.num_tokens = num_tokens
    batch.num_tokens_after_padding = token_capacity
    batch.num_reqs_after_padding = request_capacity
    boundaries = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    batch.query_start_loc_np = np.pad(boundaries, (0, request_capacity - num_reqs), constant_values=num_tokens)
    # A global FIA tail is not a real request and must not enter the splitter.
    if request_capacity > num_reqs:
        batch.query_start_loc_np[-1] = token_capacity
    batch.query_start_loc = torch.from_numpy(batch.query_start_loc_np.copy())
    batch.input_ids = buffers.input_ids[:token_capacity]
    batch.input_ids.zero_()
    batch.input_ids[:num_tokens] = torch.arange(100, 100 + num_tokens, dtype=torch.int32)
    batch.positions = buffers.positions[:token_capacity]
    batch.positions.zero_()
    batch.positions[:num_tokens] = torch.cat(
        [torch.arange(start, start + count) for start, count in zip(batch.num_computed_tokens_np, counts)]
    )
    batch.is_padding = buffers.is_padding[:token_capacity]
    batch.is_padding.fill_(True)
    batch.is_padding[:num_tokens] = False
    batch.seq_lens = buffers.seq_lens[:request_capacity]
    batch.seq_lens.zero_()
    batch.seq_lens[:num_reqs] = torch.from_numpy(batch.num_computed_tokens_np + counts)
    batch.seq_lens_np = batch.seq_lens.numpy().copy()
    batch.seq_lens_cpu_upper_bound = torch.from_numpy(
        np.pad(batch.num_computed_tokens_np + upper, (0, request_capacity - num_reqs))
    )
    _update_adaptive_dispatch(manager, batch)
    return manager, batch, desc


@pytest.mark.parametrize("pcp_size,dcp_size", [(2, 1), (4, 1), (2, 2)])
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY])
@pytest.mark.parametrize("actual_cpu", [False, True], ids=["placeholder-cpu", "fia-cpu"])
@pytest.mark.parametrize("counts,upper", [([6, 2], [8, 8]), ([1, 1], [8, 8]), ([1, 3], [2, 8]), ([8, 8], [8, 8])])
def test_adaptive_replicated_prefix_preserves_inputs_and_restoration(
    pcp_size, dcp_size, graph_mode, actual_cpu, counts, upper
):
    manager, batch, desc = _make_adaptive_pcp_batch(counts, upper, [False] * len(counts), pcp_size, graph_mode)
    manager.dcp_world_size = dcp_size
    manager.vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    num_reqs = batch.num_reqs
    if not actual_cpu:
        # compact_batch distributes the draft budget evenly on the host.
        draft_budget = sum(counts) - num_reqs
        placeholder = np.array(
            [1 + draft_budget // num_reqs + int(i < draft_budget % num_reqs) for i in range(num_reqs)],
            dtype=np.int32,
        )
        batch.query_start_loc_np[: num_reqs + 1] = np.r_[0, np.cumsum(placeholder)]
    original_cpu = batch.query_start_loc_np.copy()
    device_boundaries = batch.query_start_loc[: num_reqs + 1].clone()
    seq_lens = batch.seq_lens[:num_reqs].clone()
    expected = batch.input_ids[: batch.num_tokens].clone()
    assert not manager.shard_decode_requests
    for rank in range(pcp_size):
        manager.pcp_rank = rank
        with (
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
            patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        ):
            local = manager.partition_batch(batch, desc)
        assert local.req_ids == batch.req_ids
        assert local.num_tokens == batch.num_tokens
        torch.testing.assert_close(local.input_ids[: batch.num_tokens], expected)
        torch.testing.assert_close(local.query_start_loc[: num_reqs + 1], device_boundaries)
        torch.testing.assert_close(local.seq_lens[:num_reqs], seq_lens)
        np.testing.assert_array_equal(local.query_start_loc_np[: num_reqs + 1], original_cpu[: num_reqs + 1])
        np.testing.assert_array_equal(local.num_scheduled_tokens, upper)
        rows = batch.input_ids[manager._padded_gather_idx].unsqueeze(1).clone()
        with (
            patch(
                "vllm.v1.worker.gpu.pcp_manager.get_pcp_group",
                return_value=SimpleNamespace(all_gather=lambda *args, rows=rows, **kwargs: rows),
            ),
        ):
            restored = manager.restore_hidden_states(local.input_ids.unsqueeze(1))
        torch.testing.assert_close(restored[: batch.num_tokens, 0], expected)
        assert not restored[batch.num_tokens :].any()
        np.testing.assert_array_equal(batch.query_start_loc_np, original_cpu)
        np.testing.assert_array_equal(batch.num_scheduled_tokens, upper)


@pytest.mark.parametrize("pcp_size,dcp_size", [(2, 1), (4, 1), (2, 2)])
@pytest.mark.parametrize("prefill_tokens", [1, 2, 12, 13])
def test_adaptive_replicated_prefix_with_partitioned_prefill(pcp_size, dcp_size, prefill_tokens):
    manager, batch, desc = _make_adaptive_pcp_batch(
        [6, 2, prefill_tokens], [8, 8, prefill_tokens], [False, False, True], pcp_size, CUDAGraphMode.NONE
    )
    manager.dcp_world_size = dcp_size
    manager.vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    batch.query_start_loc_np[:4] = [0, 4, 8, 8 + prefill_tokens]
    original_positions = batch.positions.clone()
    for rank in range(pcp_size):
        manager.pcp_rank = rank
        with (
            patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
            patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
            patch("vllm_ascend.worker.v2.pcp_manager.build_attn_state", return_value=0),
        ):
            local = manager.partition_batch(batch, desc)
        assert local.req_ids[:2] == batch.req_ids[:2]
        assert local.query_start_loc[:3].tolist() == [0, 6, 8]
        assert local.query_start_loc_np[:3].tolist() == [0, 4, 8]
        torch.testing.assert_close(
            local.positions[: local.num_tokens],
            original_positions[manager._local_gather_idx[: local.num_tokens]],
        )
        for index, req_id in enumerate(local.req_ids[2:], start=2):
            assert req_id == batch.req_ids[2]
            assert local.num_computed_tokens_np[index] >= batch.num_computed_tokens_np[2]
            assert local.num_scheduled_tokens[index] <= prefill_tokens


@pytest.mark.parametrize(
    "pcp_size,dcp_size,av,expected",
    [(2, 1, True, True), (2, 1, False, True), (2, 2, True, False), (1, 1, True, False)],
)
def test_adaptive_policy_is_shared_with_attention(pcp_size, dcp_size, av, expected):
    config = _make_pcp_config(CUDAGraphMode.FULL_DECODE_ONLY)
    config.parallel_config.prefill_context_parallel_size = pcp_size
    config.parallel_config.decode_context_parallel_size = dcp_size
    config.speculative_config = SimpleNamespace(method="dspark", enable_adaptive_verification=av)
    assert config.parallel_config.pcp_shard_decode_requests is expected


def test_adaptive_graph_capacity_uses_replicated_batch_and_compacted_dispatch():
    manager, batch, _ = _make_adaptive_pcp_batch([6, 2], [8, 8], [False, False], 2, CUDAGraphMode.NONE)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 2, max_query_len=8)
    assert manager.get_global_graph_shape(desc) is None
    _update_adaptive_dispatch(manager, batch)
    assert manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np) == 8
    manager.clear_adaptive_dispatch()
    assert manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np) == 16


@pytest.mark.parametrize(
    "drafts,prefilling,error",
    [([0, 7], [False, False], "contiguous prefix"), ([7, 7], [True, False], "disable prefill draft placeholders")],
)
def test_adaptive_pcp_rejects_invalid_dispatch_contract(drafts, prefilling, error):
    manager, batch, _ = _make_adaptive_pcp_batch([6, 2], [8, 8], [False, False], 2, CUDAGraphMode.NONE)
    batch.num_draft_tokens_per_req = np.array(drafts, dtype=np.int32)
    batch.is_prefilling_np = np.array(prefilling)
    with pytest.raises(ValueError, match=error):
        _update_adaptive_dispatch(manager, batch)
    assert not manager._uses_adaptive_layout(batch)


@pytest.mark.parametrize("pcp_size,dcp_size", [(2, 1), (4, 1), (2, 2)])
@pytest.mark.parametrize("retained_drafts", [0, 1, 7, 14])
def test_adaptive_dispatch_budget_preserves_prefill_partition(pcp_size, dcp_size, retained_drafts):
    manager, batch, _ = _make_adaptive_pcp_batch(
        [8, 8, 13], [8, 8, 13], [False, False, True], pcp_size, CUDAGraphMode.NONE
    )
    manager.dcp_world_size = dcp_size
    manager.vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    assert manager.shard_decode_requests is False
    num_tokens = 2 + retained_drafts + 13
    _update_adaptive_dispatch(manager, batch, num_tokens)
    expected_counts = np.array([1 + retained_drafts // 2, 1 + (retained_drafts + 1) // 2, 13])
    expected = max(
        sum(n for _, _, n in manager._iter_rank_chunks(rank, expected_counts, batch.is_prefilling_np))
        for rank in range(pcp_size)
    )
    assert manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np) == expected


@pytest.mark.parametrize("num_tokens", [1, 17])
def test_adaptive_dispatch_rejects_invalid_budget(num_tokens):
    manager, batch, _ = _make_adaptive_pcp_batch([6, 2], [8, 8], [False, False], 2, CUDAGraphMode.NONE)
    with pytest.raises(ValueError, match="non-draft"):
        _update_adaptive_dispatch(manager, batch, num_tokens)


@pytest.mark.parametrize("query_len", [None, 2])
def test_query_padding_uses_selected_graph_width(query_len):
    local = SimpleNamespace(
        num_reqs_after_padding=4,
        query_start_loc_np=np.array([0, 2, 4, 4, 4], dtype=np.int32),
        query_start_loc=torch.tensor([0, 2, 4, 4, 4], dtype=torch.int32),
    )
    with patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu) as copy:
        AscendPCPManager._pad_uniform_query_start_loc(local, query_len)
    expected = [0, 2, 4, 4, 4] if query_len is None else [0, 2, 4, 6, 8]
    assert local.query_start_loc.tolist() == expected
    assert local.query_start_loc_np.tolist() == expected
    assert copy.call_count == int(query_len is not None)


def test_adaptive_layout_requires_current_budget_and_excludes_dummy():
    manager, batch, _ = _make_adaptive_pcp_batch([1, 1], [8, 8], [False, False], 2, CUDAGraphMode.NONE)
    # Zero admitted drafts still need device metadata, while paused AV does not.
    assert manager._uses_adaptive_layout(batch)
    batch.is_dummy = True
    assert not manager._uses_adaptive_layout(batch)
    batch.is_dummy = False
    manager.clear_adaptive_dispatch()
    assert not manager._uses_adaptive_layout(batch)
    _update_adaptive_dispatch(manager, batch)
    assert manager._uses_adaptive_layout(batch)
    batch.num_draft_tokens_per_req = None
    assert not manager._uses_adaptive_layout(batch)


def test_adaptive_dispatch_can_clear_and_replace_previous_budget():
    manager, batch, _ = _make_adaptive_pcp_batch([6, 2], [8, 8], [False, False], 2, CUDAGraphMode.NONE)
    manager.clear_adaptive_dispatch()
    assert manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np) == 16
    _update_adaptive_dispatch(manager, batch)
    assert manager.get_num_tokens_for_dispatch(batch.num_scheduled_tokens, batch.is_prefilling_np) == 8


def test_partition_resets_selected_graph_width_between_steps():
    manager, batch, _ = _make_adaptive_pcp_batch([4, 4], [4, 4], [False, False], 2, CUDAGraphMode.NONE)
    descriptions = [
        BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 2, uniform_token_count=4),
        BatchExecutionDescriptor(CUDAGraphMode.NONE, 8, None),
        BatchExecutionDescriptor(CUDAGraphMode.FULL, 8, 2, max_query_len=8),
    ]
    with (
        patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
        patch("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu),
    ):
        for desc, expected in zip(descriptions, [4, None, None]):
            local = manager.partition_batch(batch, desc)
            assert manager._graph_uniform_query_len == expected
            assert local.query_start_loc[:3].tolist() == [0, 4, 8]


@pytest.mark.parametrize("pcp_rank", [0, 1])
@pytest.mark.parametrize("context_len", [0, 128, 8192])
@pytest.mark.parametrize("num_tokens,max_query_len", [(192, 6), (288, 9), (287, 9), (288, 16)])
def test_dummy_pcp_dcp_counts_cover_initialized_blocks(pcp_rank, context_len, num_tokens, max_query_len):
    # Reproduce the AV profiling transition from 192/32 to 288/32 queries.
    # Also cover a nonuniform split and a graph's larger promised query width.
    num_reqs = 32
    device = torch.device("cpu")
    buffers = AscendInputBuffers(num_reqs, num_tokens, device)
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(num_reqs, num_tokens, buffers, max_query_len=max_query_len)
    tables = tuple(torch.zeros((num_reqs, width), dtype=torch.int32) for width in (16, 32, 64))
    block_tables = SimpleNamespace(block_sizes=(128, 128, 64), input_block_tables=tables)
    # vLLM main sizes each KV cache group separately, v0.35 uses one shared limit.
    limits = [347] * len(tables) if "num_kv_blocks_per_group" in signature(set_dummy_context).parameters else 347
    set_dummy_context(batch, block_tables, context_len, limits, max_model_len=4096)
    manager = AscendPCPManager(2, pcp_rank, device, dcp_world_size=2)
    manager.vllm_config = _make_pcp_config(CUDAGraphMode.FULL_DECODE_ONLY)
    manager.vllm_config.parallel_config.decode_context_parallel_size = 2
    manager.shard_decode_requests = False
    manager._block_tables = block_tables
    slots = torch.full((3, 2 * num_tokens), -1, dtype=torch.int32)

    context = manager.build_attention_context(batch, tables, slots)

    expected_counts = {0: (1, 1, 1), 128: (2, 2, 3), 8192: (16, 32, 64)}[context_len]
    assert context.global_block_table_num_blocks is not None
    torch.testing.assert_close(
        context.global_block_table_num_blocks,
        torch.tensor(expected_counts, dtype=torch.int32).unsqueeze(1).expand(-1, num_reqs),
    )
    builder = AscendSFAPCPDCPMetadataBuilder.__new__(AscendSFAPCPDCPMetadataBuilder)
    builder.device = device
    builder.arange_buffer = torch.arange(128, dtype=torch.int32)
    builder.dcp_size = 2
    builder.dcp_collective_rank_order = torch.arange(2, dtype=torch.int32)
    for group, (table, count) in enumerate(zip(tables, expected_counts)):
        # Poison unused columns: neither stale tails nor block 0's numeric
        # value may decide which entries the real SFA consumer gathers.
        table[:, count:] = 999
        builder.kernel_block_size = block_tables.block_sizes[group]
        builder.cp_kv_cache_interleave_size = builder.kernel_block_size
        ids, compact = builder._build_compact_kv_gather_metadata(
            table,
            global_dcp_block_table=context.global_block_tables[group],
            global_dcp_num_blocks=context.global_block_table_num_blocks[group],
        )
        expected_ids = torch.arange(min(num_reqs * count, 347), dtype=torch.int32)
        if context_len == 0:
            expected_ids = torch.tensor([0], dtype=torch.int32)
        torch.testing.assert_close(ids, expected_ids)
        # Verify both DCP copies point back to the original valid block IDs.
        restored = compact.reshape(num_reqs, -1, 2)[:, :count]
        for rank in range(2):
            torch.testing.assert_close(ids[restored[:, :, rank] - rank * len(ids)], table[:, :count])


@pytest.mark.parametrize(
    "mode,dummy,draft_extent",
    [
        (CUDAGraphMode.NONE, False, 5),
        (CUDAGraphMode.PIECEWISE, False, 5),
        (CUDAGraphMode.PIECEWISE, True, 8),
        (CUDAGraphMode.FULL, True, 8),
    ],
)
def test_draft_uses_own_padding_and_slots_but_keeps_global_kvpp_history(mode, dummy, draft_extent):
    from vllm_ascend.worker.v2.model_states import default

    config = _make_pcp_config(CUDAGraphMode.NONE, speculative_config=SimpleNamespace(method="dspark"))
    config.model_config.max_model_len = 128
    manager = _make_factory_pcp_manager(config, 0, block_tables=_cpu_block_tables())
    draft = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    draft.draft_attn_layer_names = {"draft.attn"}
    draft.vllm_config = config
    manager.set_speculator(draft)
    state = AscendModelState.__new__(AscendModelState)
    state.vllm_config = config
    state.model_config = config.model_config
    state.pcp_manager = manager
    state.decoder_replay = None
    state.kvpp_runtime = MagicMock()
    target = _make_policy_batch([1] * 5, [False] * 5)
    target.is_dummy = False
    with patch("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", side_effect=_mock_async_copy_to_cpu):
        local = _partition_batch(manager, target)
    local.num_tokens_after_padding = 4
    batch = _make_policy_batch([2, 3], [True, True])
    batch.num_computed_tokens_np.fill(0)
    batch.num_tokens_after_padding = 8
    batch.is_dummy = dummy
    target_slots = torch.zeros((1, 8), dtype=torch.int64)
    draft_slots = torch.arange(draft_extent).view(1, -1)
    with patch.object(default, "build_attn_metadata", return_value={}) as build:
        state.prepare_attn(
            local, CUDAGraphMode.NONE, (), target_slots, [[SimpleNamespace(layer_names=["target", "draft.attn"])]], None
        )
        assert build.call_args.kwargs["num_input_tokens"] == 4
        assert build.call_args.kwargs["pcp_context"].global_batch is target
        assert build.call_args.kwargs["slot_mappings"] is target_slots
        state.kvpp_is_dummy_run = dummy
        state.prepare_attn(batch, mode, (), draft_slots, [[SimpleNamespace(layer_names=["draft.attn"])]], None)
    kwargs = build.call_args.kwargs
    assert kwargs["pcp_context"] is state.pcp_context is None
    assert kwargs["num_actual_tokens"] == 5
    assert kwargs["num_input_tokens"] == draft_extent
    assert kwargs["slot_mappings"] is draft_slots
    assert state.kvpp_runtime.prepare_forward.call_args_list == [call(True), call(not dummy)]

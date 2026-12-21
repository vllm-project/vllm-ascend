from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from vllm.triton_utils import HAS_TRITON
from vllm.utils.network_utils import get_open_port

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan, prepare_qsa_union_batches
from vllm_ascend.models.qwen4_exp.indexer_tp import prepare_tp_indexer
from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

pytestmark = [
    pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
        reason="Requires Ascend A2/A3",
    ),
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
]


@torch.inference_mode()
def test_qsa_pack_supports_non_power_of_two_output_width() -> None:
    groups, ratio = 512, 4
    block_indices = torch.arange(groups, dtype=torch.int32).repeat(2, 1).npu()
    query_positions = torch.tensor([2048, 4094], dtype=torch.int64).npu()
    sequence_lengths = torch.tensor([4096, 4096], dtype=torch.int32).npu()
    token_to_req = torch.tensor([0, 1], dtype=torch.int32).npu()

    actual = pack_qsa_group_indices_npu(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        token_topk=2048,
        compress_ratio=ratio,
    )

    expected = torch.full((2, groups + ratio - 1), -1, dtype=torch.int32)
    expected[0, :512] = torch.arange(512, dtype=torch.int32)
    expected[0, 512] = 2048
    expected[1, :512] = torch.arange(512, dtype=torch.int32)
    expected[1, 512:515] = torch.arange(4092, 4095, dtype=torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_qsa_gbsa_preparation_ragged_noncontiguous_table() -> None:
    compact = torch.tensor(
        [[0, 2, -1, 4, -1, -1, -1, -1, 16, 17, 18], [0, 1, 2, 3, 4, 5, 6, 7, 99, 99, 99]],
        dtype=torch.int32,
        device="npu",
    )
    positions = torch.tensor([18, 31], dtype=torch.int64, device="npu")
    lengths = torch.tensor([19, 32], dtype=torch.int32, device="npu")
    token_to_req = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    table_storage = torch.arange(24, dtype=torch.int32, device="npu").reshape(2, 12)
    block_table = table_storage[:, ::2]

    sparse, counts, visible, cu_query, row_table = prepare_qsa_gbsa_inputs(
        compact, positions, lengths, token_to_req, block_table, num_kv_heads=2
    )

    sparse_cpu = sparse.cpu()
    for head in range(2):
        torch.testing.assert_close(sparse_cpu[head, 0, :2], torch.tensor([0, 2], dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(sparse_cpu[head, 1, :8], torch.arange(8, dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(counts.cpu(), torch.tensor([[2, 8], [2, 8]], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(visible.cpu(), torch.tensor([19, 32], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(cu_query.cpu(), torch.tensor([0, 1, 2], dtype=torch.int64), rtol=0, atol=0)
    torch.testing.assert_close(row_table.cpu(), block_table.cpu(), rtol=0, atol=0)


@torch.inference_mode()
def _check_sharded_qsa(rank: int, port: int) -> None:
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        group = SimpleNamespace(world_size=2, rank_in_group=rank, device_group=dist.group.WORLD)
        # The one-row request belongs to only one rank. The odd total
        # exercises output-only padding before the collective.
        sizes = [3585, 1, 63, 3838]
        prefixes = [16385, 4096, 101, 9837]
        rows = sum(sizes)
        starts = torch.tensor([0, *sizes], dtype=torch.int32).cumsum(0, dtype=torch.int32)
        lengths = torch.tensor(sizes, dtype=torch.int32) + torch.tensor(prefixes, dtype=torch.int32)
        pages = (int(lengths.max()) + 127) // 128
        table = torch.arange(len(sizes) * pages, dtype=torch.int32).view(len(sizes), pages).npu()
        # Encode distinct positive scores as two exactly representable BF16 digits.
        # This makes a different selection a genuine indexing error, even at top-k.
        codes = torch.arange(table.numel() * 32) + 1
        keys = torch.zeros(codes.numel(), 128, dtype=torch.bfloat16)
        keys[:, 0], keys[:, 1] = codes // 256, codes % 256
        keys = keys.view(-1, 32, 1, 128).npu()
        query = torch.zeros(rows, 4, 128, dtype=torch.bfloat16)
        query[:, 0, 0], query[:, 0, 1] = 256, 1
        query = query.npu()
        positions = torch.cat([torch.arange(n) + prefix for n, prefix in zip(sizes, prefixes)])
        req_ids = torch.arange(len(sizes), dtype=torch.int32)
        metadata = SimpleNamespace(
            seq_lens=lengths.npu(),
            query_start_loc=starts.npu(),
            block_table=table,
            logical_positions=positions.npu(),
            token_to_req=torch.repeat_interleave(req_ids, torch.tensor(sizes)).npu(),
            num_actual_tokens=rows,
        )
        plan = build_qsa_request_plan(starts, rows, torch.ones(len(sizes), dtype=torch.bool))
        plan = prepare_qsa_union_batches(plan, metadata.seq_lens, table, candidate_slots=512)
        reference = qsa_select_paged_tokens_lightning_v2(query, keys, metadata, 2048, 4)
        tp = prepare_tp_indexer(plan, table, rows, group, 4, 128, 512, 4)
        assert tp is not None and tp.gather_rows == (rows + 1) // 2
        assert tp.shard.rows.numel() == (rows + 1 - rank) // 2
        metadata.qsa_tp_indexer = tp
        actual = qsa_select_paged_tokens_lightning_v2(query, keys, metadata, 2048, 4)
        torch.testing.assert_close(actual.cpu(), reference.cpu(), atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires A3 TP prefill")
def test_qsa_sharded_indexer_matches_unsharded_selection() -> None:
    torch.multiprocessing.spawn(_check_sharded_qsa, args=(get_open_port(),), nprocs=2)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_ascend.distributed.device_communicators import npu_communicator as nc

WORLD_SIZE = 2


def _communicator(rank, world_size):
    comm = nc.NPUCommunicator.__new__(nc.NPUCommunicator)
    comm.rank_in_group = rank
    comm.world_size = world_size
    comm.cpu_group = comm.device_group = dist.group.WORLD
    return comm


def test_asymmetric_dp_disables_uneven_with_both_apis(monkeypatch):
    backend = SimpleNamespace(all_gather_into_tensor_uneven=MagicMock(), reduce_scatter_tensor_uneven=MagicMock())
    monkeypatch.setattr(nc.torch_npu, "distributed", backend, raising=False)
    monkeypatch.setattr(nc, "in_the_same_node_as", lambda group, source: [True, True, True, False])
    comm = _communicator(0, 4)
    assert not comm._check_uneven_dp_support()


def test_uniform_collectives_do_not_require_uneven_support():
    comm = _communicator(0, WORLD_SIZE)
    comm.supports_uneven_dp = False
    comm.all_gather = MagicMock()
    comm.reduce_scatter = MagicMock()
    x = torch.ones(2, 4)
    comm.all_gatherv(x, dim=0, sizes=[2, 2])
    comm.reduce_scatterv(x, dim=0, sizes=[1, 1])
    comm.all_gather.assert_called_once_with(x, 0)
    comm.reduce_scatter.assert_called_once_with(x, 0)


def _gloo_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, world_size=WORLD_SIZE, rank=rank, timeout=timedelta(seconds=45)
    )
    try:
        comm = _communicator(rank, WORLD_SIZE)

        # Emulate the two HCCL primitives with real CPU collectives.
        def gather(out, x, output_split_sizes, group):
            chunks = out.split(output_split_sizes)
            chunks[rank].copy_(x)
            for src, chunk in enumerate(chunks):
                dist.broadcast(chunk, src, group=group)

        def scatter(out, x, input_split_sizes, group):
            for dst, chunk in enumerate(x.clone().split(input_split_sizes)):
                dist.reduce(chunk, dst, group=group)
                if dst == rank:
                    out.copy_(chunk)

        backend = SimpleNamespace(all_gather_into_tensor_uneven=gather, reduce_scatter_tensor_uneven=scatter)
        with patch.object(nc.torch_npu, "distributed", backend, create=True):
            comm.supports_uneven_dp = comm._check_uneven_dp_support()
            assert comm.supports_uneven_dp
            for sizes in ([7, 6], [1, 32]):
                width = max(sizes)
                x = torch.arange(sizes[rank], dtype=torch.float32) + 100 * rank
                hidden, logits = comm.all_gatherv([x[:, None], x], dim=0, sizes=sizes)
                padded = torch.nn.functional.pad(x, (0, width - len(x)))
                peers = [torch.empty_like(padded) for _ in sizes]
                dist.all_gather(peers, padded)
                expected = torch.cat([peer[:n] for peer, n in zip(peers, sizes, strict=True)])
                torch.testing.assert_close(hidden[:, 0], expected)
                torch.testing.assert_close(logits, expected)

                actual = comm.reduce_scatterv(logits + rank, dim=0, sizes=sizes)
                reference = torch.stack(peers) + rank
                dist.all_reduce(reference)
                torch.testing.assert_close(actual, reference[rank, : sizes[rank]])

            # A missing API on one rank must disable the optimization on all ranks.
            if rank == 0:
                del backend.reduce_scatter_tensor_uneven
            assert not comm._check_uneven_dp_support()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="fork inherits the CPU test dependency mocks")
def test_uneven_gloo_parity(tmp_path):
    mp.start_processes(
        _gloo_worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=WORLD_SIZE,
        start_method="fork",
    )

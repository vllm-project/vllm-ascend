# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from tests.ut.kvpp_utils import ManualExecutor
from vllm_ascend.distributed import kvpp


class TestBroadcastKVPPTransport(TestCase):
    def test_packed_broadcast_preserves_inactive_rows_and_refreshes_live_bytes(self):
        ranks = [4, 9, 12]
        device_group = object()
        ids = torch.tensor([1, 3])
        source = torch.arange(24, dtype=torch.int8)
        receiver = torch.full_like(source, -1)

        def transport(rank, raw):
            group = SimpleNamespace(ranks=ranks, rank_in_group=rank, device_group=device_group)
            planes = [raw[:16].view(4, 4), raw[16:].view(4, 2)]
            result = kvpp.BroadcastKVPPTransport(group, {"k": 1}, {"k": raw}, {"k": planes}, packed_blocks=2)
            self.assertEqual(result._packed.numel(), 12)
            result.block_ids = ids
            return result

        sender = transport(1, source)
        peer = transport(2, receiver)
        wire: list[torch.Tensor] = []

        def broadcast(payload, *, src, group, async_op):
            self.assertEqual(src, 9)
            self.assertIs(group, device_group)
            self.assertTrue(async_op)
            self.assertEqual(payload.numel(), 12)
            if not wire:
                wire.append(payload.clone())
            else:
                payload.copy_(wire.pop())
            return Mock()

        def scatter(view, indices, updates):
            view.index_copy_(0, indices.squeeze(1), updates)

        with (
            patch.object(torch.npu, "stream", nullcontext),
            patch.object(torch.npu, "Event"),
            patch.object(kvpp.dist, "broadcast", broadcast),
            patch.object(kvpp.torch_npu, "npu_scatter_nd_update_", scatter, create=True),
        ):
            for _ in range(2):
                source.add_(1)
                sender.prefetch("k", Mock(), Mock())
                peer.prefetch("k", Mock(), Mock())
                expected = torch.full_like(source, -1)
                for start, end in ((4, 8), (12, 16), (18, 20), (22, 24)):
                    expected[start:end] = source[start:end]
                torch.testing.assert_close(receiver, expected)

    def test_full_layer_broadcast_completes_before_future(self):
        for owner, source in ((0, 4), (1, 9)):
            with self.subTest(owner=owner, source=source):
                self.check_broadcast(owner, source)

    def check_broadcast(self, owner, source):
        events: list[object] = []
        group = SimpleNamespace(ranks=[4, 9], rank_in_group=1, device_group=object())
        backing = torch.zeros(40, dtype=torch.int8)
        payload = backing[2:38]
        ready = object()
        transfer = Mock()
        transfer.wait_event.side_effect = lambda event: events.append(("wait_ready", event))
        work = Mock()
        work.wait.side_effect = lambda: events.append("work_wait")
        done = Mock()
        done.record.side_effect = lambda stream: events.append(("record_done", stream))
        executor = ManualExecutor()

        def broadcast(tensor, *, src, group, async_op):
            assert tensor is payload
            assert tensor.numel() == 36
            assert src == source
            assert group is device_group
            assert async_op is True
            events.append("broadcast")
            return work

        def synchronize():
            assert not future.done()
            events.append("synchronize")
            payload.fill_(17)

        device_group = group.device_group
        done.synchronize.side_effect = synchronize

        def use_stream(stream):
            assert stream is transfer
            return nullcontext(stream)

        transport = kvpp.BroadcastKVPPTransport(group, {"layer": owner}, {"layer": payload})
        with (
            patch.object(torch.npu, "stream", use_stream),
            patch.object(torch.npu, "Event", return_value=done),
            patch.object(kvpp.dist, "broadcast", broadcast),
        ):
            future = executor.submit(transport.prefetch, "layer", ready, transfer)
            executor.run_next()
        assert future.done()
        assert future.result() is None
        assert events == [("wait_ready", ready), "broadcast", "work_wait", ("record_done", transfer), "synchronize"]
        assert torch.all(payload == 17)
        assert torch.count_nonzero(backing[:2]) == 0
        assert torch.count_nonzero(backing[38:]) == 0

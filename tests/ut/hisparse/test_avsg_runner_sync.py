from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.hisparse.avsg import runner


@pytest.mark.parametrize("tp_size,rank", [(1, 0), (8, 0), (8, 7)])
def test_decode_sync_before_copy_only_for_tp_peers(tp_size, rank):
    hot = torch.empty(2, 4, 4)
    ends = torch.tensor([4])
    group = NS(table=torch.zeros(1, 1), attention_args=(None, ends, None), copy_args=(None, None))
    h = Mock(is_group_leader=False, host_pool=NS(registered=NS(_hisparse_registration=None)))
    h.runtime = NS(layers={}, groups={id(h.index_group): group})
    impl = Mock(avsg_layer=h, avsg_hot=hot)
    binding = NS(group=group, empty_dst=None, hot=hot, empty_src=None, source=None)
    events = []
    impl._attention_hot_pages.side_effect = lambda *args: events.append("sfa")
    tp = NS(world_size=tp_size, rank_in_group=rank, device_group=object())
    with (
        patch.object(runner, "get_tp_group", return_value=tp),
        patch.object(runner, "ReceivedKV", return_value=binding),
        patch.object(runner.dist, "all_reduce", side_effect=lambda *a, **k: events.append("publish")),
        patch.object(torch.ops.custom, "npu_avsg_copy", create=True, side_effect=lambda *a: events.append("copy")),
    ):
        runner.run(impl, None, None, None, NS(num_prefills=0), ends, None)
    assert events == (["publish"] if tp_size > 1 else []) + ["copy", "sfa"]
    assert binding.writer == (rank == 0)
    assert (binding.marker is None) == (tp_size == 1)

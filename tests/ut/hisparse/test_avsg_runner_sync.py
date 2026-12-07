from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.hisparse.avsg import runner


@pytest.mark.parametrize("tp_size,rank", [(1, 0), (8, 0), (8, 7)])
def test_decode_sync_before_copy_only_for_tp_peers(tp_size, rank):
    hot = torch.empty(2, 4, 4)
    ends = torch.tensor([4])
    group = NS(table=torch.zeros(1, 1), attention_args=(None, ends), copy_args=(None, None))
    h = Mock(binding=None, hot=hot, is_group_leader=False, host_pool=NS(registered=NS(_hisparse_registration=None)))
    h.runtime = NS(groups={id(h.index_group): group})
    impl = Mock(avsg_layer=h)
    binding = NS(group=group, empty_dst=None, hot=hot, empty_src=None, copy_hot=hot, copy_source=None)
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


def test_layers_share_plan_and_reuse_their_own_binding():
    group = NS(previous=torch.tensor([5]))
    index_group = object()
    runtime = NS(groups={id(index_group): group})
    def layer():
        return NS(binding=None, hot=torch.zeros(3, 4, 4), index_group=index_group,
                  is_group_leader=False, runtime=runtime, avsg_host_rows=None,
                  host_pool=NS(registered=NS(_hisparse_registration=None)))

    first, second = layer(), layer()
    tp = NS(world_size=1, rank_in_group=0)
    with patch.object(runner, "get_tp_group", return_value=tp), patch.object(
        runner, "ReceivedKV", side_effect=lambda rows, reg, hot, plan: NS(hot=hot, group=plan)
    ) as create:
        original = runner.bind(first)
        other = runner.bind(second)
        assert original is not other and original.group is other.group is group
        assert runner.bind(first) is original and group.previous.item() == 5
        assert original.hot is first.hot and other.hot is second.hot
        assert runner.bind(second) is other and create.call_count == 2

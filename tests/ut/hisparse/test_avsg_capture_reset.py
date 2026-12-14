from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401 - registers torch.npu

from vllm_ascend.hisparse.avsg import runner
from vllm_ascend.hisparse.avsg.worker import AVSGConnectorWorker


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("replay", [False, True], ids=["eager", "graph"])
def test_capture_reset_survives_small_then_large_batch(replay):
    size, page = 8, 128
    states = torch.arange(size, dtype=torch.int32, device="npu")
    table = states[:, None].contiguous()
    hot = torch.empty((size, page, 1), dtype=torch.int8, device="npu")
    handle = runner.DirectLayer(object(), True, size, page, 1, torch.int8)
    handle.hot = hot
    handle.hot_block_table = handle.source_block_table = table
    handle.request_state_indices = states
    handle.host_pool = NS(registered=NS(_hisparse_registration=None))
    handle.avsg_host_rows = torch.empty((size * page, 1), dtype=torch.int8)
    impl = NS(
        avsg_layer=handle,
        _attention_hot_pages=lambda *args: None,
        enable_sparse_sfa_c8=True,
        preprocess_type=runner.PreprocessType.PROLOG_V3,
        pcp_enabled=False,
        topk=1,
    )
    config = NS(
        speculative_config=None,
        model_config=NS(enforce_eager=True),
        parallel_config=NS(tensor_parallel_size=1),
        compilation_config=NS(),
    )
    worker = object.__new__(AVSGConnectorWorker)
    with patch.object(runner, "max_decode_query_len", return_value=1):
        worker.runtime = runner.configure_direct([handle], [impl], config)
    worker._group_leaders = [("layer", handle)]
    observed = []
    seen = torch.empty_like(states)
    lengths = {n: torch.full_like(states[:n], 15) for n in (2, 8)}

    def match(table, status, selected, *args, **kwargs):
        seen[: status.size(0)].copy_(status[:, 0])
        status.fill_(37)
        return None, None, selected.new_zeros((selected.size(0), 1))

    def step(n):
        owners = states[:n]
        meta = NS(num_prefills=0, num_actual_tokens=n, req_id_per_token=owners)
        runner.run(impl, hot[:n, :1], None, owners.new_zeros((n, 1)), meta, owners + 1, lengths[n])

    with (
        patch.object(torch.ops, "load_library"),
        patch.object(runner, "get_tp_group", return_value=NS(rank_in_group=0, world_size=1)),
        patch("vllm_ascend.hisparse.avsg.kv.mapped_source", return_value=hot),
        patch.object(torch.ops.custom, "npu_avsg_match", match, create=True),
        patch.object(torch.ops.custom, "npu_avsg_copy", create=True),
    ):
        graphs = {}
        if replay:
            step(8)
            for n in (8, 2):
                graphs[n] = torch.npu.NPUGraph()
                with torch.npu.graph(graphs[n]):
                    step(n)
            worker.reset_hot_state()
        for n, length in ((8, 16), (2, 17), (8, 18)):
            if length == 17:
                worker.reset_hot_state()
            lengths[n].fill_(length)
            if replay:
                graphs[n].replay()
            else:
                step(n)
            observed.append(seen[:n].tolist())

    assert observed == [[-1] * 8, [-1] * 2, [37, 37] + [-1] * 6]

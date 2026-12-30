# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheGroup, ManagerConfig, MLAAttentionSpec, SparseCacheRole

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.worker.v2.tree_spec_manager import TreeCommitCoordinator


@pytest.mark.parametrize("graph,budget", [(True, 3), (False, 7), (True, 15), (False, 15), (False, 31), (True, 63)])
def test_glm_commit_keeps_packed_bytes_and_skips_inactive_rows(graph, budget, monkeypatch):
    """A remapped slot crosses an actual 128-token page, preserving FP8/scales."""

    def npu(data, dtype=torch.int32):
        return torch.tensor(data, dtype=dtype, device="npu")

    torch.manual_seed(5)
    # The packed MLA record includes 512 FP8 bytes, 64 BF16 RoPE values
    # and four FP32 scales. Only the indexer owns extra private pages.
    raw = torch.randint(0, 256, (6, 128, 1, 656), dtype=torch.uint8)
    keys = torch.randint(0, 256, (262, 128, 1, 128), dtype=torch.uint8)
    scales = torch.rand(262, 128, 1, 1)
    width = budget + 1
    hidden = torch.randn(2 * width, 6144, dtype=torch.bfloat16)
    aux = torch.randn_like(hidden)
    mla = raw.npu().view(torch.float8_e4m3fn)
    index = keys.npu().view(torch.float8_e4m3fn)
    gains = scales.npu()
    main, extra = hidden.npu(), aux.npu()
    cfg = SimpleNamespace(
        additional_config={"tree_spec_config": {"budget": budget, "candidate_size": 16, "draft_lm_head": "test"}},
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_hidden_layers=1, indexer_types=["full"])),
    )
    layout = dict(block_size=128, num_kv_heads=1, dtype=torch.float8_e4m3fn)
    group = KVCacheGroup(
        block_size=128,
        manager_config=MagicMock(spec=ManagerConfig),
        kv_cache_specs={
            "attention": MLAAttentionSpec(**layout, cache_role=SparseCacheRole.SPARSE, head_size=656),
            "indexer.k_cache": AscendSFAIndexerCacheSpec(
                **layout, cache_role=SparseCacheRole.INDEXER, head_size=128, cache_sparse_li_c8=True
            ),
        },
    )
    runner = SimpleNamespace(
        vllm_config=cfg,
        num_speculative_steps=budget,
        max_model_len=256,
        kernel_block_sizes=[128],
        compilation_config=SimpleNamespace(
            static_forward_context={
                "attention": SimpleNamespace(kv_cache=(mla,)),
                "indexer.k_cache": SimpleNamespace(kv_cache=(index, gains)),
            }
        ),
        req_states=SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=npu([80, 126]))),
        speculator=SimpleNamespace(draft_attn_layer_names=(), num_speculative_steps=min(budget, 15)),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[group]),
        block_tables=SimpleNamespace(block_tables=[SimpleNamespace(gpu=npu([[1, 3], [4, 2]]))], block_sizes=[128]),
        cudagraph_manager=SimpleNamespace(hidden_states=main, aux_hidden_states=[extra]),
    )
    committer = TreeCommitCoordinator(runner)
    # Eager outputs move between steps. Keep the FULL outputs live as
    # independent canaries so use of their stale pointers is observable.
    graph_main, graph_extra = main, extra
    if not graph:
        main, extra = hidden.npu(), aux.npu()
    old_move = MagicMock(side_effect=AssertionError("packed GLM must use the fused commit"))
    monkeypatch.setattr("vllm_ascend.worker.v2.tree_spec_manager.compact_draft_inputs", old_move)
    positions = torch.tensor([126] + [999] * budget + list(range(80, 80 + width)), dtype=torch.int64)
    batch = SimpleNamespace(
        tree_target_graph_desc=SimpleNamespace(cg_mode=CUDAGraphMode.FULL) if graph else None,
        query_start_loc=npu([0, width, 2 * width]),
        num_tokens=2 * width,
        positions=positions.npu(),
    )
    # The last node can be far beyond the number of accepted draft levels.
    accepted = [n for n in (2, 4, 7) if n < budget] + [budget]
    count = len(accepted)
    batch.idx_mapping = npu([1, 0])
    batch.spec_tree_path = npu([[0, *accepted] + [-1] * (budget - count), [-1] * width])
    step = SimpleNamespace(
        input_batch=batch, hidden_states=main if not graph else None, aux_hidden_states=[extra] if not graph else None
    )
    with committer.sampling(step):
        committer.commit(batch)
    old_move.assert_not_called()
    if not graph:
        assert torch.equal(hidden, graph_main.cpu())
        assert torch.equal(aux, graph_extra.cpu())
        assert committer._query_tables is None
    positions[1 : count + 1] = torch.arange(127, 127 + count)
    assert torch.equal(batch.positions.cpu(), positions)
    for before, after in ((raw, mla.view(torch.uint8)), (keys, index.view(torch.uint8)), (scales, gains)):
        expected = before.clone()
        expected[4, 127] = before[2, 0]
        expected[2, : count - 1] = before[2, [node - 2 for node in accepted[1:]]]
        assert torch.equal(expected, after.cpu())
    for before, after in ((hidden, main), (aux, extra)):
        expected = before.clone()
        expected[1 : count + 1] = before[accepted]
        assert torch.equal(expected, after.cpu())

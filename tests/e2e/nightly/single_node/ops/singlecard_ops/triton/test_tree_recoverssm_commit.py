# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_recoverssm_test_utils import ragged_verification
from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
    TreeCommitAddressCache,
    TreeRecoverPool,
    tree_recoverssm_commit,
)
from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState


def _reference_commit(pool, records, pages, roots, paths, accepted, tree_rows):
    """Apply accepted rank-one updates in forward order to a host snapshot."""
    snapshot = pool.cpu().double()
    expected = snapshot.clone()
    records = records.cpu().double()
    dv, dk = snapshot.shape[-2:]
    pages, roots, paths, accepted = (x.cpu() for x in (pages, roots, paths, accepted))
    for row, live in enumerate(tree_rows.cpu().tolist()):
        if not live:
            continue
        state = snapshot[roots[row].item()]
        path = [0, *paths[row, : accepted[row].item() - 1].tolist()]
        for slot in path:
            correction, key, decay = records[row, :, slot].split([dv, dk, 1], dim=-1)
            state = state * decay.unsqueeze(-1) + correction.unsqueeze(-1) * key.unsqueeze(-2)
        expected[pages[row, path[-1]].item()] = state
    return expected


def _commit(pools, replays, groups, paths, accepted):
    # Choose a distinct cache group for each layer to catch shared-table bugs.
    names = [f"layer_{i}" for i in range(len(pools))]
    addresses = TreeCommitAddressCache().get(names, pools, replays, list(range(len(pools))), groups)
    pages, roots, mask = groups[0]
    tree_recoverssm_commit(
        checkpoint_state=pools[0],
        replay_cache=replays[0],
        state_pages=pages,
        root_state_indices=roots,
        path_node_ids=paths,
        accepted_records=accepted,
        tree_rows=mask,
        **addresses,
    )


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@pytest.mark.parametrize("prefill_first", [False, True])
def test_recoverssm_model_commit_preserves_each_layers_records(prefill_first):
    device = torch.device("npu")
    workspace = TreeRecoverPool().reserve(["a", "b"], 1, 3, (1, 32, 16), device)
    state = AscendTreeMambaHybridModelState.__new__(AscendTreeMambaHybridModelState)
    state._tree_commit_addresses = TreeCommitAddressCache()
    layers = {}
    state.attn_metadata = {}
    for i, name in enumerate(("a", "b")):
        checkpoint = torch.zeros(5, 1, 32, 16, device=device)
        checkpoint[i].fill_(i + 1)
        layers[name] = SimpleNamespace(kv_cache=(None, checkpoint))
        spec = SimpleNamespace(
            tree_recoverssm=True,
            tree_recover_workspace=workspace,
            tree_state_pages=torch.tensor([[2, 1, 3 + i]], dtype=torch.int32, device=device),
            tree_root_state_indices=torch.tensor([i], dtype=torch.int32, device=device),
            tree_row_mask=torch.ones(1, dtype=torch.bool, device=device),
        )
        state.attn_metadata[name] = SimpleNamespace(
            spec_decode_metadata=spec,
            spec_sequence_indices=torch.tensor([int(prefill_first)], dtype=torch.long, device=device),
        )
        # Unit decay and unit key. Only the root and the second child are accepted.
        replay = workspace.replays[name].fill_(1)
        replay[:, :, 0, :32].fill_(i + 1)
        replay[:, :, 1, :32].fill_(99)
        replay[:, :, 2, :32].fill_(i + 2)

    state.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=layers))
    acceptance = SimpleNamespace(
        path_node_ids=torch.tensor(
            [[-1, -1], [2, -1]] if prefill_first else [[2, -1]], dtype=torch.long, device=device
        ),
        num_sampled=torch.tensor([0, 2] if prefill_first else [2], dtype=torch.int32, device=device),
    )
    state.commit_tree_recoverssm(acceptance)
    for i, name in enumerate(("a", "b")):
        expected = torch.zeros(5, 1, 32, 16)
        expected[i].fill_(i + 1)
        expected[3 + i].fill_(3 * i + 4)
        torch.testing.assert_close(layers[name].kv_cache[1].cpu(), expected, rtol=0, atol=0)


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
@pytest.mark.parametrize("layers", [1, 2])
def test_commit_updates_only_the_accepted_page_in_each_cache_group(layers):
    device = torch.device("npu")
    rows, heads, slots, dv, dk = 4, 2, 4, 32, 16
    # Two different depths, a root-only acceptance, then a padded row.
    paths = torch.tensor([[1, 3], [1, -1], [-1, -1], [-1, -1]], dtype=torch.int32, device=device)
    accepted = torch.tensor([3, 2, 1, 0], dtype=torch.int32, device=device)
    live = torch.tensor([True, True, True, False], dtype=torch.bool, device=device)
    pools, replays, groups, expected = [], [], [], []
    generator = torch.Generator().manual_seed(23324)
    for layer in range(layers):
        # Different physical tables and records catch accidental reuse of layer 0.
        pool = torch.randn(24, heads, dv, dk, generator=generator).to(device)
        replay = torch.randn(rows, heads, slots, dv + dk + 1, generator=generator)
        replay[..., -1].sigmoid_()
        replay = replay.to(device)
        state_pages = torch.arange(rows * slots, dtype=torch.int32, device=device).view(rows, slots) + layer
        checkpoint = torch.tensor([20, 21, 22, 23], dtype=torch.int32, device=device) - layer
        pools.append(pool)
        replays.append(replay)
        groups.append((state_pages, checkpoint, live))
        expected.append(_reference_commit(pool, replay, state_pages, checkpoint, paths, accepted, live))

    _commit(pools, replays, groups, paths, accepted)
    for actual, reference in zip(pools, expected, strict=True):
        torch.testing.assert_close(actual.cpu().double(), reference, rtol=1e-3, atol=1e-3)


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
def test_commit_uses_verified_sibling_after_skipped_descendants():
    case = ragged_verification()
    _, replay = case.run(snapshots=True)
    rows, _, slots, _ = replay.shape
    clipped = case.widths.index(3)
    # Slot 2 follows two dead descendants in DFS. A missed record commits the sentinel.
    pages = case.roots[:, None].repeat(1, slots)
    pages[clipped, 2] = rows
    paths = torch.zeros((rows, slots - 1), dtype=torch.int32, device=replay.device)
    paths[clipped, 0] = 2
    accepted = torch.ones_like(case.roots)
    accepted[clipped] = 2
    tree_rows = case.roots == clipped
    expected = _reference_commit(case.pool, case.records, pages, case.roots, paths, accepted, tree_rows)
    _commit([case.pool], [replay], [(pages, case.roots, tree_rows)], paths, accepted)
    torch.testing.assert_close(case.pool.cpu().double(), expected, rtol=1e-3, atol=1e-3)

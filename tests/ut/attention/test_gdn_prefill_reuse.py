# SPDX-License-Identifier: Apache-2.0
"""Exercise GDN batch-local reuse without allocating accelerator storage."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.attention import gdn_prefill as gp


def _batch(rows):
    return SimpleNamespace(
        prefill_state_indices=torch.arange(rows, dtype=torch.int32),
        prefill_has_initial_state=torch.ones(rows, dtype=torch.bool),
    )


def test_per_batch_workspace_refreshes_each_layer():
    a = torch.zeros((32, 32), dtype=torch.bfloat16)
    state = torch.zeros((4, 32, 8, 8), dtype=torch.bfloat16)
    other = state.clone()
    first = _batch(2)
    with patch.object(gp, "get_vectorcore_num", return_value=24) as cores, patch.object(gp, "_launch") as launch:
        before = gp._prepare_inputs(first, state, a, a, a, a)
        after = gp._prepare_inputs(first, other, a, a, a, a)
        assert all(x is y for x, y in zip(before, after))
        cores.assert_called_once()
        assert launch.call_count == 4
        assert launch.call_args_list[2].args[1] == (24, 1)
        assert launch.call_args.args[3] is other
        assert launch.call_args.args[4] is first.prefill_state_indices
        separate = gp._prepare_inputs(_batch(1), state, a, a, a, a)
        assert all(x is not y for x, y in zip(separate, after))
        assert separate[2].shape[0] == 1
        assert after[2].shape[0] == 2


def test_launch_uses_current_arguments_and_specializes_grid():
    fn = MagicMock()
    compiled = fn.__getitem__.return_value.return_value
    runner = compiled.__getitem__.return_value
    x = torch.empty(16)
    y = torch.empty(16)
    with patch.object(gp, "_launchers", {}):
        gp._launch(fn, (1,), 1, x, 32, BLOCK_SIZE=64, num_warps=8)
        gp._launch(fn, (1,), 1, x, 32, BLOCK_SIZE=64, num_warps=8)
        runner.assert_called_once_with(x, 32, 64)
        gp._launch(fn, (2,), 1, y, 32, BLOCK_SIZE=64, num_warps=8)
        gp._launch(fn, (2,), 1, y, 64, BLOCK_SIZE=64, num_warps=8)
        assert fn.__getitem__.call_count == 3


def test_incompatible_selection_keeps_export_fallback():
    layer = SimpleNamespace(kv_cache=(None, None), conv_kernel_size=4)
    metadata = _batch(1)
    metadata.checkpoint = object()
    metadata.non_spec_prefill_metadata = SimpleNamespace(fla_checkpoint_selection=None)
    with patch.object(gp, "export_fla_checkpoint_states", return_value=False) as export:
        assert not gp._store_states(layer, metadata, None, None, None)
        export.assert_called_once_with(layer, metadata, None, None, None)
        assert not hasattr(metadata, "_gdn_store_layout")


def test_indexed_pages_reuse_descriptors_but_address_each_layer_storage():
    batch = _batch(2)
    batch.prefill_query_start_loc = torch.tensor([0, 64, 128], dtype=torch.int32)
    batch.prefill_state_indices = torch.tensor([1, 2], dtype=torch.int32)
    batch.checkpoint = SimpleNamespace(
        offsets=[32, 0],
        query_lens=[64, 64],
        checkpoint_offsets=torch.tensor([32, 0], dtype=torch.int32),
        state_indices=torch.tensor([3, 0], dtype=torch.int32),
    )
    raw = torch.empty(128, 16)
    layer = SimpleNamespace(kv_cache=(torch.empty(5, 3, 16),), conv_kernel_size=4)
    for dtype in (torch.bfloat16, torch.float32):

        def state(dtype=dtype):
            # A layer can start at a nonzero offset and contain padding between pages.
            return torch.empty(6, 33, 128, 128, dtype=dtype)[1:, :32]

        first, second = state(), state()
        with patch.object(gp, "_pack_gdn_pages") as pack:
            desc, view = gp._indexed_checkpoint_plan(layer, batch, raw, first)
            other_desc, other_view = gp._indexed_checkpoint_plan(layer, batch, raw, second)
            assert desc.shape == (5, 4) and desc is other_desc
            assert view.data_ptr() == first.data_ptr() and other_view.data_ptr() == second.data_ptr()
            assert other_view.numel() == 4 * second.stride(0) + second[0].numel()
            assert pack.__getitem__.call_count == 1
            batch.checkpoint.state_indices = torch.tensor([4, 0], dtype=torch.int32)
            assert gp._indexed_checkpoint_plan(layer, batch, raw, second)[0] is not desc
            assert pack.__getitem__.return_value.call_args.args[2] is batch.checkpoint.state_indices

    for offset in (1, 31, 64, 96):
        batch.checkpoint.offsets[0] = offset
        assert gp._indexed_checkpoint_plan(layer, batch, raw, first) is None


def test_indexed_gather_bypass_does_not_leak_into_the_next_prefill():
    batch = _batch(2)
    state = torch.empty((4, 32, 8, 8), dtype=torch.bfloat16)
    a = torch.empty((32, 32), dtype=torch.bfloat16)
    with patch.object(gp, "get_vectorcore_num", return_value=24), patch.object(gp, "_launch") as launch:
        gp._prepare_inputs(batch, state, a, a, a, a, indexed=True)
        assert launch.call_count == 1
        assert launch.call_args.args[0] is gp.fused_gdn_gating_kernel
        gp._prepare_inputs(batch, state, a, a, a, a)
        assert launch.call_args.args[0] is gp._gather_ssm_states_kernel

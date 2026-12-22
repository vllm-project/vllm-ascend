# SPDX-License-Identifier: Apache-2.0
"""Check FP32 checkpoint selection for direct and compacted FLA batches."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention import gdn_prefill as gp


@pytest.mark.parametrize(
    "compact,export,decode",
    [(False, True, 0), (True, True, 0), (False, False, 0), (False, True, 2), (True, False, 2)],
)
def test_fp32_stays_native(compact, export, decode):
    state = torch.zeros((4, 32, 128, 128), dtype=torch.float32)
    init = state[:1].clone()
    last = init.clone().fill_(1.001)
    layer = SimpleNamespace(
        kv_cache=(None, state),
        _ascend_checkpoint_workspace=torch.empty_like(init),
        conv1d=SimpleNamespace(bias=None),
        activation=True,
        num_k_heads=16,
        num_v_heads=32,
        A_log=None,
        dt_bias=None,
        prefix="test",
    )
    chunk = SimpleNamespace(
        keep_meta=object() if compact else None, cu_seqlens_host=(0, 64), chunk_indices_chunk32_host=(0, 0, 0, 1)
    )
    cp = SimpleNamespace(checkpoint_offsets=torch.tensor([32])) if export else None
    m = SimpleNamespace(
        num_actual_tokens=64 + decode,
        num_decode_tokens=decode,
        _gdn_conv_plan=((None, None, None, None), None, None, None),
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunk),
        checkpoint=cp,
        prefill_state_indices=torch.tensor([3]),
    )
    y = torch.zeros((64, 64, 128), dtype=torch.bfloat16)
    x = torch.zeros((64 + decode, 8192), dtype=torch.bfloat16)
    a = torch.zeros((64 + decode, 32), dtype=torch.bfloat16)
    out = torch.full((65 + decode, 32, 128), -1, dtype=torch.bfloat16)
    decoded = torch.full_like(out[:decode], 2)
    if compact:
        out = out.transpose(0, 1).contiguous().transpose(0, 1)

    def fla(*args, **kw):
        assert kw["initial_state"].dtype == torch.float32
        assert not kw.get("return_intermediate_states")
        if export:
            assert kw["checkpoint_offsets"] is cp.checkpoint_offsets
            kw["checkpoint_state"].fill_(1.001)
        else:
            assert "checkpoint_state" not in kw
        return torch.ones((1, 64, 32, 128), dtype=out.dtype), last

    with (
        patch.object(gp.g, "_get_packed_conv_weights"),
        patch.object(gp.g, "causal_conv1d_fn", return_value=y),
        patch.object(gp.g, "causal_conv1d_update", return_value=x[:decode]),
        patch.object(gp.g, "recurrent_gated_delta_rule", return_value=decoded),
        patch.object(torch, "cat", wraps=torch.cat) as cat,
        patch.object(gp, "_prepare_inputs", return_value=(a, a, init)),
        patch.object(gp, "fla_prefill", side_effect=fla),
        patch.object(gp.g.DeviceOperator, "fla_gdn_prefill", side_effect=fla),
        patch.object(gp, "export_fla_fp32_checkpoint") as writer,
        patch.object(gp.g, "scatter_ssm_states_") as scatter,
        patch.object(gp.g, "maybe_save_kv_layer_to_connector"),
    ):
        gp.run_prefill(layer, m, x, a, a, out)
        assert torch.equal(out[:decode], decoded)
        assert (out[decode:-1] == 1).all()
        assert (out[-1] == -1).all()
        if decode:
            target = cat.call_args.kwargs.get("out")
            if compact:
                assert target is None
            else:
                assert target.data_ptr() == out.data_ptr()
        if export:
            assert torch.equal(writer.call_args.args[3], last)
            assert not torch.equal(writer.call_args.args[3], last.bfloat16().float())
        else:
            writer.assert_not_called()
        assert scatter.call_args.args[2] is last


def test_fp32_joint_write_uses_current_pages_and_rechecks_boundaries():
    layer = SimpleNamespace(conv_kernel_size=4, kv_cache=(torch.empty(8, 3, 16), torch.empty(8, 2, 4, 4)))
    cp = SimpleNamespace(
        offsets=[32, 0],
        query_lens=[64, 32],
        checkpoint_offsets=torch.tensor([32, 0]),
        state_indices=torch.tensor([5, 0]),
    )
    m = SimpleNamespace(
        checkpoint=cp, prefill_state_indices=torch.tensor([1, 2]), prefill_query_start_loc=torch.tensor([0, 64, 96])
    )
    raw = torch.empty(96, 16)
    snapshot = torch.empty(2, 2, 4, 4)
    last = torch.empty_like(snapshot)
    with patch.object(gp, "_launch") as launch:
        assert gp._store_fp32_states(layer, m, raw, snapshot, last)
        args = launch.call_args.args
        assert args[5] is snapshot and args[7] is last
        assert args[10] is cp.state_indices and args[12] is m.prefill_state_indices
        assert args[11].tolist() == [0, 1]
        cp.state_indices = torch.tensor([6, 0])
        assert gp._store_fp32_states(layer, m, raw, snapshot, last)
        assert launch.call_args.args[10] is cp.state_indices
        assert launch.call_args.args[11] is args[11]
        assert not gp._store_fp32_states(layer, m, raw, snapshot.transpose(2, 3), last)
        for offset in (64, 2):
            cp.offsets[0] = offset
            cp.checkpoint_offsets[0] = offset
            assert not gp._store_fp32_states(layer, m, raw, snapshot, last)
        assert launch.call_count == 2


def test_checkpoint_view_tracks_workspace_and_batch_size():
    m = SimpleNamespace()
    workspace = torch.zeros(3, 2, 4, 4)
    view = gp._checkpoint_view(m, workspace, 2)
    assert gp._checkpoint_view(m, workspace, 2) is view
    assert gp._checkpoint_view(m, workspace, 1).shape[0] == 1
    other = torch.ones_like(workspace)
    assert gp._checkpoint_view(m, other, 1).data_ptr() == other.data_ptr()

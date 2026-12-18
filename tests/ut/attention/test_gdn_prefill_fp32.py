# SPDX-License-Identifier: Apache-2.0
"""Check FP32 checkpoint selection for direct and compacted FLA batches."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention import gdn_prefill as gp


@pytest.mark.parametrize("compact,export", [(False, True), (True, True), (False, False)])
def test_fp32_stays_native(compact, export):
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
        num_actual_tokens=64,
        num_decode_tokens=0,
        _gdn_conv_plan=(None, None, None, None),
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunk),
        checkpoint=cp,
        prefill_state_indices=torch.tensor([3]),
    )
    y = torch.zeros((64, 64, 128), dtype=torch.bfloat16)
    x = torch.zeros((64, 8192), dtype=torch.bfloat16)
    a = torch.zeros((64, 32), dtype=torch.bfloat16)
    out = torch.zeros((64, 32, 128), dtype=torch.bfloat16)

    def fla(*args, **kw):
        assert kw["initial_state"].dtype == torch.float32
        assert not kw.get("return_intermediate_states")
        if export:
            assert kw["checkpoint_offsets"] is cp.checkpoint_offsets
            kw["checkpoint_state"].fill_(1.001)
        else:
            assert "checkpoint_state" not in kw
        return torch.zeros_like(out).unsqueeze(0), last

    with (
        patch.object(gp.g, "_get_packed_conv_weights"),
        patch.object(gp.g, "causal_conv1d_fn", return_value=y),
        patch.object(gp, "_prepare_inputs", return_value=(a, a, init)),
        patch.object(gp, "fla_prefill", side_effect=fla),
        patch.object(gp.g.DeviceOperator, "fla_gdn_prefill", side_effect=fla),
        patch.object(gp, "export_fla_fp32_checkpoint") as writer,
        patch.object(gp.g, "scatter_ssm_states_") as scatter,
        patch.object(gp.g, "maybe_save_kv_layer_to_connector"),
    ):
        gp.run_prefill(layer, m, x, a, a, out)
        if export:
            assert torch.equal(writer.call_args.args[3], last)
            assert not torch.equal(writer.call_args.args[3], last.bfloat16().float())
        else:
            writer.assert_not_called()
        assert scatter.call_args.args[2] is last
